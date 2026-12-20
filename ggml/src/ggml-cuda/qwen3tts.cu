// GGML_OP_QWEN3TTS_FRAME: one Qwen3-TTS frame (cb0 sampling, the code predictor, one talker step) in one
// persistent cooperative kernel, see ggml_qwen3tts_frame() in ggml.h for the semantics
//
// every phase is grid-stride and every reduction has a fixed order, so the result does not depend on the grid size
// and is the same from run to run; phases that depend on each other are separated by grid.sync(), and every block
// takes the same branches (they depend on data that every block reads the same way)

#include "qwen3tts.cuh"

// the kernel is written for 32 lane warps (32 bit ballot masks, 32 wide scans, a 32 x 8 bin histogram) and needs a
// cooperative launch: CUDA only, HIP (64 lane waves on GFX8/GFX9) and MUSA builds report the op as unsupported
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cooperative_groups.h>

#include <atomic>
#include <climits>
#include <cstdlib>
#include <mutex>

namespace cg = cooperative_groups;

static_assert(WARP_SIZE == 32, "QWEN3TTS_FRAME needs 32 lane warps");

#define Q3T_NTHREADS            256
#define Q3T_NWARPS              (Q3T_NTHREADS/WARP_SIZE)
#define Q3T_MAX_HD              256                      // a lane holds the RoPE pairs (j, j + hd/2), j = lane + 32*i
#define Q3T_NPAIR               (Q3T_MAX_HD/(2*WARP_SIZE))
#define Q3T_DEFAULT_SMEM_FLOATS 8192                     // staging budget when the plan was not readable at graph build
#define Q3T_MAX_BLOCKS_PER_SM   4

struct q3t_params {
    const int32_t * plan;
    const float   * u;
    const float   * embd_add;
    float         * dst;
    char          * arena[GGML_QWEN3TTS_MAX_ARENAS];
    int64_t         arena_size[GGML_QWEN3TTS_MAX_ARENAS];
    int64_t         plan_n;
    int             n_arenas;
    int             top_k;
    float           temp;
    int             top_k_cp;
    float           temp_cp;
    float           penalty;
    int             min_frames;
    int             eos;
    int             suppress_lo;
    int             suppress_hi;
    int             n_cb;      // from the result shape
    int             n_embd;
    int             n_vocab_t;
    int             smem_floats;
};

// plan header
struct q3t_hp {
    int   n_layer_t;
    int   n_layer_cp;
    int   n_embd;
    int   n_head;
    int   n_head_kv;
    int   hd;
    int   n_ff;
    int   n_head_cp;
    int   n_head_kv_cp;
    int   hd_cp;
    int   n_ff_cp;
    int   n_vocab_t;
    int   n_vocab_cp;
    int   n_cb;
    int   kv_size;
    int   n_desc;
    float eps;
    float theta_t;
    float theta_cp;
};

// a region located by a plan descriptor
struct q3t_mat {
    const char * data;
    int64_t      nb1;
    int64_t      nb2;
    int          type;
    int          ne0;
    int          ne1;
    int          ne2;
    bool         vec; // 16 byte aligned rows of a multiple of 16 bytes: vector loads
};

// state scratch, one layout for every backend (see ggml_qwen3tts_frame_state_size)
struct q3t_scratch {
    float * x;       // [2][n_embd]          residual stream
    float * qkv;     // [2][n_q + 2*n_kv]    q, k, v of the current model
    float * attn;    // [2][n_q]             attention output
    float * gu;      // [2][2*n_ff]          gate, up
    float * logits;  // [n_vocab_cp]         CP head
    float * rope_t;  // [hd]                 cos/sin at the talker position
    float * rope_cp; // [n_cb][hd_cp]        cos/sin at the CP positions
    float * cp_kv;   // [n_layer_cp][2][n_cb][n_kv_cp]
    float * part;    // [n_head][GGML_QWEN3TTS_MAX_CHUNKS][hd + 2] split-K partials: max, sum, o
};

// block shared bookkeeping
struct q3t_shared {
    q3t_hp   hp;
    q3t_mat  mats[3];
    char   * arena[GGML_QWEN3TTS_MAX_ARENAS];
    int      codes[GGML_QWEN3TTS_MAX_CB];
    float    red[Q3T_NWARPS];
    uint32_t red_key[Q3T_NWARPS];
    int      red_idx[Q3T_NWARPS];
    int      cnt[2*Q3T_NWARPS];
    int      hist[256];
    int      bcast[4];
};

static __device__ __forceinline__ int64_t q3t_i64(int32_t lo, int32_t hi) {
    return (int64_t) (((uint64_t) (uint32_t) hi << 32) | (uint32_t) lo);
}

static __device__ __forceinline__ int q3t_ceil_div(int a, int b) {
    return (a + b - 1)/b;
}

static __device__ q3t_mat q3t_get(const q3t_params & p, const q3t_shared & s, int i) {
    const int32_t * d = p.plan + GGML_QWEN3TTS_HDR_SIZE + GGML_QWEN3TTS_DESC_SIZE*i;

    q3t_mat m;
    m.data = s.arena[d[0]] + q3t_i64(d[6], d[7]);
    m.nb1  = q3t_i64(d[8],  d[9]);
    m.nb2  = q3t_i64(d[10], d[11]);
    m.type = d[1];
    m.ne0  = d[2];
    m.ne1  = d[3];
    m.ne2  = d[4];
    m.vec  = ((uintptr_t) m.data % 16 == 0) && m.nb1 % 16 == 0 && m.nb2 % 16 == 0 &&
             (m.type == GGML_TYPE_F32 ? m.ne0 % 4 == 0 : m.ne0 % 8 == 0);
    return m;
}

// descriptor indices, see ggml_qwen3tts_desc_index
static __device__ __forceinline__ int q3t_desc_layer(const q3t_hp & hp, bool cp, int il, int kind) {
    return (cp ? GGML_QWEN3TTS_N_LAYER_DESC*hp.n_layer_t + 2 : 0) + GGML_QWEN3TTS_N_LAYER_DESC*il + kind;
}

static __device__ __forceinline__ int q3t_desc_glb(const q3t_hp & hp, int kind) {
    const int i_out = GGML_QWEN3TTS_N_LAYER_DESC*hp.n_layer_t;
    const int i_glb = i_out + 2 + GGML_QWEN3TTS_N_LAYER_DESC*hp.n_layer_cp;
    switch (kind) {
        case GGML_QWEN3TTS_DESC_OUTPUT_NORM: return i_out;
        case GGML_QWEN3TTS_DESC_OUTPUT:      return i_out + 1;
        case GGML_QWEN3TTS_DESC_STATE:       return i_glb + 4 + 2*hp.n_layer_t;
        default:                             return i_glb + kind - GGML_QWEN3TTS_DESC_CP_OUTPUT_NORM;
    }
}

static __device__ __forceinline__ int q3t_desc_kv(const q3t_hp & hp, int il, bool v) {
    return q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_CP_HEAD) + 1 + 2*il + v;
}

// floats of the state region, the same as ggml_qwen3tts_frame_state_size()
static __device__ int64_t q3t_state_size(const q3t_hp & hp) {
    const int64_t n_q  = max(hp.n_head*hp.hd,    hp.n_head_cp*hp.hd_cp);
    const int64_t n_kv = max(hp.n_head_kv*hp.hd, hp.n_head_kv_cp*hp.hd_cp);
    const int64_t n_ff = max(hp.n_ff, hp.n_ff_cp);

    return GGML_QWEN3TTS_STATE_H + hp.n_embd + 2*(int64_t) hp.n_vocab_t +
        2*hp.n_embd + 2*(n_q + 2*n_kv) + 2*n_q + 2*2*n_ff + hp.n_vocab_cp + hp.hd + hp.n_cb*hp.hd_cp +
        (int64_t) hp.n_layer_cp*2*hp.n_cb*hp.n_head_kv_cp*hp.hd_cp +
        (int64_t) hp.n_head*GGML_QWEN3TTS_MAX_CHUNKS*(hp.hd + 2);
}

static __device__ q3t_scratch q3t_scratch_layout(const q3t_hp & hp, float * st) {
    const int64_t n_q  = max(hp.n_head*hp.hd,    hp.n_head_cp*hp.hd_cp);
    const int64_t n_kv = max(hp.n_head_kv*hp.hd, hp.n_head_kv_cp*hp.hd_cp);
    const int64_t n_ff = max(hp.n_ff, hp.n_ff_cp);

    q3t_scratch sc;
    sc.x       = st + GGML_QWEN3TTS_STATE_H + hp.n_embd + 2*(int64_t) hp.n_vocab_t;
    sc.qkv     = sc.x       + 2*hp.n_embd;
    sc.attn    = sc.qkv     + 2*(n_q + 2*n_kv);
    sc.gu      = sc.attn    + 2*n_q;
    sc.logits  = sc.gu      + 2*2*n_ff;
    sc.rope_t  = sc.logits  + hp.n_vocab_cp;
    sc.rope_cp = sc.rope_t  + hp.hd;
    sc.cp_kv   = sc.rope_cp + hp.n_cb*hp.hd_cp;
    sc.part    = sc.cp_kv   + (int64_t) hp.n_layer_cp*2*hp.n_cb*hp.n_head_kv_cp*hp.hd_cp;
    return sc;
}

static __device__ int q3t_max_vec(const q3t_hp & hp) {
    int n = max(hp.n_embd, max(hp.n_head*hp.hd, hp.n_ff));
    n = max(n, 2*max(hp.n_embd, max(hp.n_head_cp*hp.hd_cp, hp.n_ff_cp)));
    n = max(n, 2*max(hp.n_vocab_t, hp.n_vocab_cp));
    return n;
}

// plan checks, every block gets the same answer
static __device__ bool q3t_check_plan(const q3t_params & p, const q3t_shared & s) {
    const q3t_hp & hp = s.hp;

    bool ok = hp.n_layer_t > 0 && hp.n_layer_cp > 0 && hp.n_embd > 0 && hp.kv_size > 0 &&
        hp.n_head    > 0 && hp.n_head_kv    > 0 && hp.n_head    % hp.n_head_kv    == 0 &&
        hp.n_head_cp > 0 && hp.n_head_kv_cp > 0 && hp.n_head_cp % hp.n_head_kv_cp == 0 &&
        hp.hd    > 0 && hp.hd    % 2 == 0 && hp.hd    <= Q3T_MAX_HD &&
        hp.hd_cp > 0 && hp.hd_cp % 2 == 0 && hp.hd_cp <= Q3T_MAX_HD &&
        hp.n_ff > 0 && hp.n_ff_cp > 0 && hp.n_vocab_t > 0 && hp.n_vocab_cp > 0 &&
        hp.n_cb >= 2 && hp.n_cb <= GGML_QWEN3TTS_MAX_CB &&
        hp.n_cb == p.n_cb && hp.n_embd == p.n_embd && hp.n_vocab_t == p.n_vocab_t &&
        q3t_max_vec(hp) <= p.smem_floats;

    const int n_desc = GGML_QWEN3TTS_N_LAYER_DESC*(hp.n_layer_t + hp.n_layer_cp) + 6 + 2*hp.n_layer_t + 1;
    ok = ok && hp.n_desc == n_desc && p.plan_n >= GGML_QWEN3TTS_HDR_SIZE + (int64_t) GGML_QWEN3TTS_DESC_SIZE*n_desc;

    if (!__syncthreads_and(ok)) {
        return false;
    }

    // expected class and shape of every descriptor
    const int i_cp  = GGML_QWEN3TTS_N_LAYER_DESC*hp.n_layer_t + 2;
    const int i_glb = i_cp + GGML_QWEN3TTS_N_LAYER_DESC*hp.n_layer_cp;
    const int i_kv  = i_glb + 4;

    for (int i = threadIdx.x; i < n_desc; i += Q3T_NTHREADS) {
        const int32_t * d = p.plan + GGML_QWEN3TTS_HDR_SIZE + GGML_QWEN3TTS_DESC_SIZE*i;

        enum { LIN, NORM, KV, STATE } cls;
        int64_t ne0 = 0, ne1 = 1, ne2 = 1;

        if (i < i_cp - 2 || (i >= i_cp && i < i_glb)) {
            const bool cp   = i >= i_cp;
            const int  slot = (cp ? i - i_cp : i) % GGML_QWEN3TTS_N_LAYER_DESC;
            const int  hd   = cp ? hp.hd_cp : hp.hd;
            const int  n_q  = (cp ? hp.n_head_cp    : hp.n_head)*hd;
            const int  n_kv = (cp ? hp.n_head_kv_cp : hp.n_head_kv)*hd;
            const int  n_ff = cp ? hp.n_ff_cp : hp.n_ff;
            cls = LIN;
            switch (slot) {
                case GGML_QWEN3TTS_DESC_ATTN_NORM:
                case GGML_QWEN3TTS_DESC_FFN_NORM: cls = NORM; ne0 = hp.n_embd;          break;
                case GGML_QWEN3TTS_DESC_Q_NORM:
                case GGML_QWEN3TTS_DESC_K_NORM:   cls = NORM; ne0 = hd;                 break;
                case GGML_QWEN3TTS_DESC_Q:        ne0 = hp.n_embd; ne1 = n_q;           break;
                case GGML_QWEN3TTS_DESC_K:
                case GGML_QWEN3TTS_DESC_V:        ne0 = hp.n_embd; ne1 = n_kv;          break;
                case GGML_QWEN3TTS_DESC_O:        ne0 = n_q;       ne1 = hp.n_embd;     break;
                case GGML_QWEN3TTS_DESC_GATE:
                case GGML_QWEN3TTS_DESC_UP:       ne0 = hp.n_embd; ne1 = n_ff;          break;
                default:                          ne0 = n_ff;      ne1 = hp.n_embd;     break;
            }
        } else if (i == i_cp - 2 || i == i_glb) {
            cls = NORM; ne0 = hp.n_embd;
        } else if (i == i_cp - 1 || i == i_glb + 1) {
            cls = LIN; ne0 = hp.n_embd; ne1 = hp.n_vocab_t;
        } else if (i < i_kv) {
            cls = LIN; ne0 = hp.n_embd; ne1 = hp.n_vocab_cp; ne2 = hp.n_cb - 1;
        } else if (i < i_kv + 2*hp.n_layer_t) {
            cls = KV; ne0 = hp.n_head_kv*hp.hd; ne1 = hp.kv_size;
        } else {
            cls = STATE;
        }

        const int     type = d[1];
        const int64_t offs = q3t_i64(d[6], d[7]);
        const int64_t nb1  = q3t_i64(d[8], d[9]);
        const int64_t nb2  = q3t_i64(d[10], d[11]);

        bool okd = d[0] >= 0 && d[0] < p.n_arenas && offs >= 0 && d[2] > 0 && d[3] > 0 && d[4] > 0 && d[5] == 0;
        switch (cls) {
            case LIN:   okd = okd && (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
                                      (type == GGML_TYPE_Q8_0 && d[2] % QK8_0 == 0)); break;
            case NORM:  okd = okd && type == GGML_TYPE_F32; break;
            case KV:    okd = okd && type == GGML_TYPE_F16; break;
            case STATE: okd = okd && type == GGML_TYPE_F32 && d[3] == 1 && d[4] == 1;
                        ne0 = d[2]; break;
        }
        okd = okd && d[2] == ne0 && d[3] == ne1 && d[4] == ne2;

        if (okd) {
            // the region must be inside its arena
            const int64_t row = type == GGML_TYPE_Q8_0 ? (int64_t) (d[2]/QK8_0)*sizeof(block_q8_0) :
                                type == GGML_TYPE_F32  ? (int64_t) d[2]*sizeof(float) : (int64_t) d[2]*sizeof(half);
            const int64_t size = (int64_t) (d[4] - 1)*nb2 + (int64_t) (d[3] - 1)*nb1 + row;
            okd = nb1 >= 0 && nb2 >= 0 && offs + size <= p.arena_size[d[0]];

            // f32 data is read 4 bytes at a time, f16, bf16 and q8_0 data 2 bytes at a time: a misaligned region would
            // fault (a sticky error) instead of taking the invalid plan path
            const int64_t align = type == GGML_TYPE_F32 ? 4 : 2;
            okd = okd && (int64_t) (((uintptr_t) p.arena[d[0]] + (uint64_t) offs) % align) == 0 &&
                nb1 % align == 0 && nb2 % align == 0;
        }
        ok = ok && okd;
    }

    if (!__syncthreads_and(ok)) {
        return false;
    }

    // the state region holds the persistent part and the scratch
    const int32_t * ds = p.plan + GGML_QWEN3TTS_HDR_SIZE + GGML_QWEN3TTS_DESC_SIZE*q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_STATE);
    return q3t_state_size(hp) <= ds[2];
}

// sum over the block, every thread of every block gets the same value
static __device__ float q3t_block_sum(float v, q3t_shared & s) {
    v = warp_reduce_sum(v);
    __syncthreads();
    if (threadIdx.x % WARP_SIZE == 0) {
        s.red[threadIdx.x/WARP_SIZE] = v;
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < Q3T_NWARPS; ++w) {
        sum += s.red[w];
    }
    return sum;
}

// element i of row r of slice z
static __device__ __forceinline__ float q3t_elem(const q3t_mat & m, int z, int r, int i) {
    const char * row = m.data + z*m.nb2 + (int64_t) r*m.nb1;
    switch (m.type) {
        case GGML_TYPE_F32:
            return ((const float *) row)[i];
        case GGML_TYPE_F16:
            return __half2float(((const half *) row)[i]);
        case GGML_TYPE_BF16:
            return __uint_as_float((uint32_t) ((const uint16_t *) row)[i] << 16);
        default: {
            const char * b = row + (i/QK8_0)*sizeof(block_q8_0);
            const float  d = __half2float(__ushort_as_half(*(const uint16_t *) b));
            return (float) ((const int8_t *) b)[2 + i % QK8_0]*d;
        }
    }
}

// xs[t*n + i] = rmsnorm(src_t)[i]*w[i], src_t = src + t*n; src may be xs
template <int NT>
static __device__ void q3t_stage_norm(float * xs, const float * src, int n, const float * w, float eps, q3t_shared & s) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += Q3T_NTHREADS) {
            const float v = src[t*n + i];
            xs[t*n + i] = v;
            ss += v*v;
        }
        ss = q3t_block_sum(ss, s);
        const float scale = 1.0f/sqrtf(ss/(float) n + eps);
        for (int i = threadIdx.x; i < n; i += Q3T_NTHREADS) {
            xs[t*n + i] = (xs[t*n + i]*scale)*w[i];
        }
    }
    __syncthreads();
}

// gemv row dots: the lanes split the row in a fixed pattern, the warp sums in a fixed order

template <int NT>
static __device__ __forceinline__ void q3t_dot_f32(const char * row, int n, bool vec, const float * xs, float (&acc)[NT]) {
    const int lane = threadIdx.x % WARP_SIZE;
    if (vec) {
        const float4 * w4 = (const float4 *) row;
        for (int i = lane; i < n/4; i += WARP_SIZE) {
            const float4 w = __ldg(w4 + i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 x = ((const float4 *) (xs + t*n))[i];
                acc[t] += w.x*x.x + w.y*x.y + w.z*x.z + w.w*x.w;
            }
        }
    } else {
        const float * w = (const float *) row;
        for (int i = lane; i < n; i += WARP_SIZE) {
            const float wi = __ldg(w + i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[t] += wi*xs[t*n + i];
            }
        }
    }
}

// f16 (bf16 = false) or bf16 rows
template <int NT, bool bf16>
static __device__ __forceinline__ void q3t_dot_16(const char * row, int n, bool vec, const float * xs, float (&acc)[NT]) {
    const int lane = threadIdx.x % WARP_SIZE;
    const uint16_t * w16 = (const uint16_t *) row;
    auto cvt = [](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((uint16_t) h));
    };
    if (vec) {
        for (int i = lane; i < n/8; i += WARP_SIZE) {
            const uint4 raw = __ldg((const uint4 *) row + i);
            const uint32_t r[4] = { raw.x, raw.y, raw.z, raw.w };
            float w[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[2*j + 0] = cvt(r[j] & 0xFFFF);
                w[2*j + 1] = cvt(r[j] >> 16);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 x0 = ((const float4 *) (xs + t*n))[2*i + 0];
                const float4 x1 = ((const float4 *) (xs + t*n))[2*i + 1];
                acc[t] += w[0]*x0.x + w[1]*x0.y + w[2]*x0.z + w[3]*x0.w + w[4]*x1.x + w[5]*x1.y + w[6]*x1.z + w[7]*x1.w;
            }
        }
    } else {
        for (int i = lane; i < n; i += WARP_SIZE) {
            const float wi = cvt(__ldg(w16 + i));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[t] += wi*xs[t*n + i];
            }
        }
    }
}

// q8_0 rows: 4 lanes per block, 8 quants per lane; blocks are 34 bytes and only 2 byte aligned, so 16 bit loads
template <int NT>
static __device__ __forceinline__ void q3t_dot_q8_0(const char * row, int n, const float * xs, float (&acc)[NT]) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int sub  = lane % 4;
    const int nb   = n/QK8_0;
    for (int b = lane/4; b < nb; b += WARP_SIZE/4) {
        const uint16_t * q16 = (const uint16_t *) (row + b*sizeof(block_q8_0));
        const float d  = __half2float(__ushort_as_half(__ldg(q16)));
        const int   q0 = (int) __ldg(q16 + 1 + 4*sub + 0) | ((int) __ldg(q16 + 1 + 4*sub + 1) << 16);
        const int   q1 = (int) __ldg(q16 + 1 + 4*sub + 2) | ((int) __ldg(q16 + 1 + 4*sub + 3) << 16);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 x0 = *(const float4 *) (xs + t*n + b*QK8_0 + 8*sub + 0);
            const float4 x1 = *(const float4 *) (xs + t*n + b*QK8_0 + 8*sub + 4);
            float sum = (float) (int8_t) (q0      )*x0.x;
            sum      += (float) (int8_t) (q0 >>  8)*x0.y;
            sum      += (float) (int8_t) (q0 >> 16)*x0.z;
            sum      += (float) (int8_t) (q0 >> 24)*x0.w;
            sum      += (float) (int8_t) (q1      )*x1.x;
            sum      += (float) (int8_t) (q1 >>  8)*x1.y;
            sum      += (float) (int8_t) (q1 >> 16)*x1.z;
            sum      += (float) (int8_t) (q1 >> 24)*x1.w;
            acc[t] += d*sum;
        }
    }
}

// y = W*x over the stacked rows of mats[0..n_mats) (slice z), one warp per row, NT input vectors of n floats in xs;
// out(vr, acc) gets every row in every lane
template <int NT, typename F>
static __device__ void q3t_gemv(const q3t_mat * mats, int n_mats, int z, const float * xs, int n, F out) {
    const int gw = blockIdx.x*Q3T_NWARPS + threadIdx.x/WARP_SIZE;
    const int nw = gridDim.x*Q3T_NWARPS;

    int n_rows = 0;
    for (int i = 0; i < n_mats; ++i) {
        n_rows += mats[i].ne1;
    }

    for (int vr = gw; vr < n_rows; vr += nw) {
        int mi = 0;
        int r  = vr;
        while (r >= mats[mi].ne1) {
            r -= mats[mi].ne1;
            ++mi;
        }
        const q3t_mat & m = mats[mi];
        const char * row = m.data + z*m.nb2 + (int64_t) r*m.nb1;

        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = 0.0f;
        }
        switch (m.type) {
            case GGML_TYPE_F32:  q3t_dot_f32<NT>       (row, n, m.vec, xs, acc); break;
            case GGML_TYPE_F16:  q3t_dot_16<NT, false> (row, n, m.vec, xs, acc); break;
            case GGML_TYPE_BF16: q3t_dot_16<NT, true>  (row, n, m.vec, xs, acc); break;
            default:             q3t_dot_q8_0<NT>      (row, n, xs, acc);        break;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
        }
        out(vr, acc);
    }
}

// one head held by a warp: lane holds the RoPE pairs (j, j + hd/2), j = lane + 32*i
struct q3t_head {
    float lo[Q3T_NPAIR];
    float hi[Q3T_NPAIR];
};

template <typename T>
static __device__ __forceinline__ float q3t_ld(const T * x, int i) {
    if constexpr (std::is_same_v<T, half>) {
        return __half2float(x[i]);
    } else {
        return x[i];
    }
}

template <typename T>
static __device__ __forceinline__ void q3t_head_load(q3t_head & v, const T * src, int hd) {
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        const int j = lane + WARP_SIZE*i;
        v.lo[i] = j < hd/2 ? q3t_ld(src, j)        : 0.0f;
        v.hi[i] = j < hd/2 ? q3t_ld(src, j + hd/2) : 0.0f;
    }
}

// per head rmsnorm times w, then NeoX RoPE with the cos/sin pairs cs
static __device__ __forceinline__ void q3t_head_norm_rope(q3t_head & v, int hd, const float * w, float eps, const float * cs) {
    const int lane = threadIdx.x % WARP_SIZE;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        ss += v.lo[i]*v.lo[i] + v.hi[i]*v.hi[i];
    }
    ss = warp_reduce_sum(ss);
    const float scale = 1.0f/sqrtf(ss/(float) hd + eps);
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        const int j = lane + WARP_SIZE*i;
        if (j < hd/2) {
            const float a = (v.lo[i]*scale)*w[j];
            const float b = (v.hi[i]*scale)*w[j + hd/2];
            const float c = cs[2*j + 0];
            const float s = cs[2*j + 1];
            v.lo[i] = a*c - b*s;
            v.hi[i] = a*s + b*c;
        }
    }
}

// round to f16 in place, the cache keeps the rounded values
static __device__ __forceinline__ void q3t_head_round(q3t_head & v) {
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        v.lo[i] = __half2float(__float2half(v.lo[i]));
        v.hi[i] = __half2float(__float2half(v.hi[i]));
    }
}

template <typename T>
static __device__ __forceinline__ void q3t_head_store(const q3t_head & v, T * dst, int hd) {
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        const int j = lane + WARP_SIZE*i;
        if (j < hd/2) {
            if constexpr (std::is_same_v<T, half>) {
                dst[j]        = __float2half(v.lo[i]);
                dst[j + hd/2] = __float2half(v.hi[i]);
            } else {
                dst[j]        = v.lo[i];
                dst[j + hd/2] = v.hi[i];
            }
        }
    }
}

static __device__ __forceinline__ float q3t_head_dot(const q3t_head & a, const q3t_head & b) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        sum += a.lo[i]*b.lo[i] + a.hi[i]*b.hi[i];
    }
    return warp_reduce_sum(sum);
}

// online softmax over the rows in a fixed order
struct q3t_attn_acc {
    float    m;
    float    l;
    q3t_head o;
};

static __device__ __forceinline__ void q3t_attn_init(q3t_attn_acc & a) {
    a.m = -INFINITY;
    a.l = 0.0f;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        a.o.lo[i] = 0.0f;
        a.o.hi[i] = 0.0f;
    }
}

static __device__ __forceinline__ void q3t_attn_add(q3t_attn_acc & a, float s, const q3t_head & v) {
    const float m  = fmaxf(a.m, s);
    const float c  = expf(a.m - m);
    const float pw = expf(s - m);
    a.m = m;
    a.l = a.l*c + pw;
#pragma unroll
    for (int i = 0; i < Q3T_NPAIR; ++i) {
        a.o.lo[i] = a.o.lo[i]*c + pw*v.lo[i];
        a.o.hi[i] = a.o.hi[i]*c + pw*v.hi[i];
    }
}

// cached rows [r0, r1) of one kv head: row r of K at k + r*k_stride (elements), same for V
template <typename T>
static __device__ void q3t_attn_rows(q3t_attn_acc & a, const q3t_head & q, const T * k, int64_t k_stride,
        const T * v, int64_t v_stride, int r0, int r1, int hd, float kq_scale) {
    q3t_head kr;
    q3t_head vr;
    for (int r = r0; r < r1; ++r) {
        q3t_head_load(kr, k + r*k_stride, hd);
        q3t_head_load(vr, v + r*v_stride, hd);
        q3t_attn_add(a, q3t_head_dot(q, kr)*kq_scale, vr);
    }
}

// the order preserving key of a logit; -inf and NaN give 0 (never a candidate), -0 counts as +0
static __device__ __forceinline__ uint32_t q3t_key(float v) {
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u || b == 0xFF800000u) {
        return 0;
    }
    if ((b & 0x7FFFFFFFu) == 0) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static __device__ __forceinline__ float q3t_key_val(uint32_t key) {
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key);
}

// the sampling of GGML_OP_QWEN3TTS_FRAME (see ggml.h); every block samples the same logits with the same code,
// so every thread of every block returns the same id; keys and ids hold n entries in shared memory
template <typename F>
static __device__ int q3t_sample(F logit, int n, int top_k, float temp, float u, uint32_t * keys, int * ids, q3t_shared & s) {
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    // keys, number of candidates, argmax with the lowest id on ties
    uint32_t bk = 0;
    int      bi = INT_MAX;
    int      nf = 0;
    for (int i = tid; i < n; i += Q3T_NTHREADS) {
        const uint32_t key = q3t_key(logit(i));
        keys[i] = key;
        nf += key != 0;
        if (key > bk || bi == INT_MAX) {
            bk = key;
            bi = i;
        }
    }
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xFFFFFFFF, bk, off);
        const int      oi = __shfl_xor_sync(0xFFFFFFFF, bi, off);
        if (ok > bk || (ok == bk && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    nf = warp_reduce_sum(nf);
    if (lane == 0) {
        s.red_key[warp] = bk;
        s.red_idx[warp] = bi;
        s.cnt[warp]     = nf;
    }
    __syncthreads();
    bk = 0;
    bi = INT_MAX;
    nf = 0;
#pragma unroll
    for (int w = 0; w < Q3T_NWARPS; ++w) {
        const uint32_t ok = s.red_key[w];
        const int      oi = s.red_idx[w];
        if (ok > bk || (ok == bk && oi < bi)) {
            bk = ok;
            bi = oi;
        }
        nf += s.cnt[w];
    }
    __syncthreads();

    if (temp <= 0.0f || nf == 0) {
        return bi;
    }

    // the threshold key T: members are the keys above T and the first `need` keys equal to T in id order
    const int kk   = top_k <= 0 || top_k >= nf ? nf : top_k;
    uint32_t  T    = 0;
    int       need = 0;
    if (kk < nf) {
        // radix select of the kk-th largest key, 8 bits at a time
        uint32_t prefix = 0;
        int      rem    = kk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += Q3T_NTHREADS) {
                s.hist[b] = 0;
            }
            __syncthreads();
            const uint32_t mask = shift == 24 ? 0u : 0xFFFFFFFFu << (shift + 8);
            for (int i = tid; i < n; i += Q3T_NTHREADS) {
                const uint32_t key = keys[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&s.hist[(key >> shift) & 0xFF], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                // lane l owns bins 8l..8l+7, find the bin where the count from the top reaches rem
                int c[8];
                int sum = 0;
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    c[b] = s.hist[8*lane + b];
                    sum += c[b];
                }
                int suf = sum;
#pragma unroll
                for (int off = 1; off < WARP_SIZE; off <<= 1) {
                    const int o = __shfl_down_sync(0xFFFFFFFF, suf, off);
                    if (lane + off < WARP_SIZE) {
                        suf += o;
                    }
                }
                const uint32_t hit = __ballot_sync(0xFFFFFFFF, suf >= rem);
                if (lane == 31 - __clz(hit)) {
                    int cum = suf - sum;
                    for (int b = 7; b >= 0; --b) {
                        if (cum + c[b] >= rem) {
                            s.bcast[0] = 8*lane + b;
                            s.bcast[1] = rem - cum;
                            break;
                        }
                        cum += c[b];
                    }
                }
            }
            __syncthreads();
            prefix |= (uint32_t) s.bcast[0] << shift;
            rem     = s.bcast[1];
        }
        T    = prefix;
        need = rem;
    }

    // members in ascending id order: position = keys above T before i + min(keys equal to T before i, need)
    {
        int carry_gt = 0;
        int carry_eq = 0;
        const uint32_t lt = (1u << lane) - 1;
        for (int base = 0; base < n; base += Q3T_NTHREADS) {
            const int      i   = base + tid;
            const uint32_t key = i < n ? keys[i] : 0;
            const bool     gt  = key > T;
            const bool     eq  = T != 0 && key == T;
            const uint32_t bgt = __ballot_sync(0xFFFFFFFF, gt);
            const uint32_t beq = __ballot_sync(0xFFFFFFFF, eq);
            if (lane == 0) {
                s.cnt[warp]              = __popc(bgt);
                s.cnt[Q3T_NWARPS + warp] = __popc(beq);
            }
            __syncthreads();
            int pgt = __popc(bgt & lt);
            int peq = __popc(beq & lt);
            int tgt = 0;
            int teq = 0;
#pragma unroll
            for (int w = 0; w < Q3T_NWARPS; ++w) {
                const int ng = s.cnt[w];
                const int ne = s.cnt[Q3T_NWARPS + w];
                pgt += w < warp ? ng : 0;
                peq += w < warp ? ne : 0;
                tgt += ng;
                teq += ne;
            }
            __syncthreads();
            const int req = carry_eq + peq;
            if (gt || (eq && req < need)) {
                ids[carry_gt + pgt + min(req, need)] = i;
            }
            carry_gt += tgt;
            carry_eq += teq;
        }
    }
    __syncthreads();

    // the walk in ascending id order by warp 0: 32 wide inclusive scans with a running carry
    if (warp == 0) {
        const float m = q3t_key_val(bk);
        auto weight = [&](int j) {
            return j < kk ? expf(__fdiv_rn(q3t_key_val(keys[ids[j]]) - m, temp)) : 0.0f;
        };
        auto scan = [&](float w) {
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const float o = __shfl_up_sync(0xFFFFFFFF, w, off);
                if (lane >= off) {
                    w += o;
                }
            }
            return w;
        };

        float sum = 0.0f;
        for (int base = 0; base < kk; base += WARP_SIZE) {
            sum += __shfl_sync(0xFFFFFFFF, scan(weight(base + lane)), WARP_SIZE - 1);
        }

        const float thr = u*sum;
        float cum = 0.0f;
        int   res = ids[kk - 1];
        for (int base = 0; base < kk; base += WARP_SIZE) {
            const float    cs  = scan(weight(base + lane));
            const uint32_t hit = __ballot_sync(0xFFFFFFFF, base + lane < kk && cum + cs > thr);
            if (hit) {
                res = ids[base + __ffs(hit) - 1];
                break;
            }
            cum += __shfl_sync(0xFFFFFFFF, cs, WARP_SIZE - 1);
        }
        if (lane == 0) {
            s.bcast[2] = res;
        }
    }
    __syncthreads();
    const int res = s.bcast[2];
    __syncthreads();
    return res;
}

struct q3t_ctx {
    const q3t_params & p;
    q3t_shared       & s;
    const q3t_scratch  sc;
    float            * xs;
    int                pos;      // talker position
};

// one transformer layer for NT tokens: the CP at positions pos_first.. or the talker at c.pos (NT = 1);
// fresh: xs already holds the raw input, else it is read from the residual stream
template <int NT, bool cp>
static __device__ void q3t_layer(q3t_ctx & c, cg::grid_group & grid, int il, int pos_first, bool fresh) {
    const q3t_params  & p  = c.p;
    q3t_shared        & s  = c.s;
    const q3t_hp      & hp = s.hp;
    const q3t_scratch & sc = c.sc;
    float             * xs = c.xs;

    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int gw     = blockIdx.x*Q3T_NWARPS + tid/WARP_SIZE;
    const int nw     = gridDim.x*Q3T_NWARPS;
    const int n_embd = hp.n_embd;
    const int n_head = cp ? hp.n_head_cp    : hp.n_head;
    const int n_hkv  = cp ? hp.n_head_kv_cp : hp.n_head_kv;
    const int hd     = cp ? hp.hd_cp        : hp.hd;
    const int n_ff   = cp ? hp.n_ff_cp      : hp.n_ff;
    const int n_q    = n_head*hd;
    const int n_kv   = n_hkv*hd;
    const int n_qkv  = n_q + 2*n_kv;
    const int n_gqa  = n_head/n_hkv;

    const float kq_scale = 1.0f/sqrtf((float) hd);

    auto desc = [&](int kind) {
        return q3t_get(p, s, q3t_desc_layer(hp, cp, il, kind));
    };

    // (A) norm, q k v
    if (tid == 0) {
        s.mats[0] = desc(GGML_QWEN3TTS_DESC_Q);
        s.mats[1] = desc(GGML_QWEN3TTS_DESC_K);
        s.mats[2] = desc(GGML_QWEN3TTS_DESC_V);
    }
    q3t_stage_norm<NT>(xs, fresh ? xs : sc.x, n_embd, (const float *) desc(GGML_QWEN3TTS_DESC_ATTN_NORM).data, hp.eps, s);
    q3t_gemv<NT>(s.mats, 3, 0, xs, n_embd, [&](int vr, const float (&acc)[NT]) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sc.qkv[t*n_qkv + vr] = acc[t];
            }
        }
    });
    grid.sync();

    // (B) q/k norm, RoPE, KV rows, attention
    {
        const float * q_norm = (const float *) desc(GGML_QWEN3TTS_DESC_Q_NORM).data;
        const float * k_norm = (const float *) desc(GGML_QWEN3TTS_DESC_K_NORM).data;

        if constexpr (cp) {
            // one warp per (token, q head), cached rows [0, pos_first) from the f32 scratch, rows pos_first.. computed here
            float * kc = sc.cp_kv + (int64_t) il*2*hp.n_cb*n_kv;
            float * vc = kc + (int64_t) hp.n_cb*n_kv;
            for (int it = gw; it < NT*n_head; it += nw) {
                const int t = it/n_head;
                const int h = it % n_head;
                const int g = h/n_gqa;

                q3t_head q;
                q3t_head_load(q, sc.qkv + t*n_qkv + h*hd, hd);
                q3t_head_norm_rope(q, hd, q_norm, hp.eps, sc.rope_cp + (pos_first + t)*hd);

                q3t_attn_acc a;
                q3t_attn_init(a);
                q3t_attn_rows(a, q, kc + g*hd, n_kv, vc + g*hd, n_kv, 0, pos_first, hd, kq_scale);
                for (int tc = 0; tc <= t; ++tc) {
                    q3t_head kr;
                    q3t_head vr;
                    q3t_head_load(kr, sc.qkv + tc*n_qkv + n_q + g*hd, hd);
                    q3t_head_load(vr, sc.qkv + tc*n_qkv + n_q + n_kv + g*hd, hd);
                    q3t_head_norm_rope(kr, hd, k_norm, hp.eps, sc.rope_cp + (pos_first + tc)*hd);
                    if (tc == t && h % n_gqa == 0) {
                        q3t_head_store(kr, kc + (int64_t) (pos_first + tc)*n_kv + g*hd, hd);
                        q3t_head_store(vr, vc + (int64_t) (pos_first + tc)*n_kv + g*hd, hd);
                    }
                    q3t_attn_add(a, q3t_head_dot(q, kr)*kq_scale, vr);
                }

                const float inv = 1.0f/a.l;
                for (int i = 0; i < Q3T_NPAIR; ++i) {
                    a.o.lo[i] *= inv;
                    a.o.hi[i] *= inv;
                }
                q3t_head_store(a.o, sc.attn + t*n_q + h*hd, hd);
            }
            grid.sync();
        } else {
            // split-K over (q head, chunk of rows), the chunk with row pos computes it and its owner writes the f16 cache
            const q3t_mat km = q3t_get(p, s, q3t_desc_kv(hp, il, false));
            const q3t_mat vm = q3t_get(p, s, q3t_desc_kv(hp, il, true));
            const half * kc = (const half *) km.data;
            const half * vc = (const half *) vm.data;
            const int64_t ks = km.nb1/sizeof(half);
            const int64_t vs = vm.nb1/sizeof(half);

            // as many chunks as the partials hold (a warp walks its rows serially, so any rows per chunk works);
            // the chunking depends on n_rows only, never on the grid
            const int n_rows   = c.pos + 1;
            const int rpc      = q3t_ceil_div(n_rows, GGML_QWEN3TTS_MAX_CHUNKS);
            const int n_chunks = q3t_ceil_div(n_rows, rpc);

            for (int it = gw; it < n_head*n_chunks; it += nw) {
                const int h  = it/n_chunks;
                const int ck = it % n_chunks;
                const int g  = h/n_gqa;
                const int r0 = ck*rpc;
                const int r1 = min(n_rows, r0 + rpc);

                q3t_head q;
                q3t_head_load(q, sc.qkv + h*hd, hd);
                q3t_head_norm_rope(q, hd, q_norm, hp.eps, sc.rope_t);

                q3t_attn_acc a;
                q3t_attn_init(a);
                q3t_attn_rows(a, q, kc + g*hd, ks, vc + g*hd, vs, r0, min(r1, c.pos), hd, kq_scale);
                if (r1 == n_rows) {
                    q3t_head kr;
                    q3t_head vr;
                    q3t_head_load(kr, sc.qkv + n_q + g*hd, hd);
                    q3t_head_load(vr, sc.qkv + n_q + n_kv + g*hd, hd);
                    q3t_head_norm_rope(kr, hd, k_norm, hp.eps, sc.rope_t);
                    q3t_head_round(kr);
                    q3t_head_round(vr);
                    if (h % n_gqa == 0) {
                        q3t_head_store(kr, (half *) kc + c.pos*ks + g*hd, hd);
                        q3t_head_store(vr, (half *) vc + c.pos*vs + g*hd, hd);
                    }
                    q3t_attn_add(a, q3t_head_dot(q, kr)*kq_scale, vr);
                }

                float * pt = sc.part + ((int64_t) h*GGML_QWEN3TTS_MAX_CHUNKS + ck)*(hd + 2);
                if (lane == 0) {
                    pt[0] = a.m;
                    pt[1] = a.l;
                }
                q3t_head_store(a.o, pt + 2, hd);
            }
            grid.sync();

            // combine the chunks in a fixed order
            for (int e = blockIdx.x*Q3T_NTHREADS + tid; e < n_q; e += gridDim.x*Q3T_NTHREADS) {
                const int h = e/hd;
                const int j = e % hd;
                const float * pt = sc.part + (int64_t) h*GGML_QWEN3TTS_MAX_CHUNKS*(hd + 2);
                float m = -INFINITY;
                for (int ck = 0; ck < n_chunks; ++ck) {
                    m = fmaxf(m, pt[ck*(hd + 2)]);
                }
                float l = 0.0f;
                float o = 0.0f;
                for (int ck = 0; ck < n_chunks; ++ck) {
                    const float w = expf(pt[ck*(hd + 2)] - m);
                    l += w*pt[ck*(hd + 2) + 1];
                    o += w*pt[ck*(hd + 2) + 2 + j];
                }
                sc.attn[e] = o/l;
            }
            grid.sync();
        }
    }

    // (C) o + residual
    if (tid == 0) {
        s.mats[0] = desc(GGML_QWEN3TTS_DESC_O);
    }
    for (int i = tid; i < NT*n_q; i += Q3T_NTHREADS) {
        xs[i] = sc.attn[i];
    }
    __syncthreads();
    q3t_gemv<NT>(s.mats, 1, 0, xs, n_q, [&](int vr, const float (&acc)[NT]) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sc.x[t*n_embd + vr] += acc[t];
            }
        }
    });
    grid.sync();

    // (D) norm, gate up
    if (tid == 0) {
        s.mats[0] = desc(GGML_QWEN3TTS_DESC_GATE);
        s.mats[1] = desc(GGML_QWEN3TTS_DESC_UP);
    }
    q3t_stage_norm<NT>(xs, sc.x, n_embd, (const float *) desc(GGML_QWEN3TTS_DESC_FFN_NORM).data, hp.eps, s);
    q3t_gemv<NT>(s.mats, 2, 0, xs, n_embd, [&](int vr, const float (&acc)[NT]) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sc.gu[t*2*n_ff + vr] = acc[t];
            }
        }
    });
    grid.sync();

    // (E) silu(gate)*up, down + residual
    if (tid == 0) {
        s.mats[0] = desc(GGML_QWEN3TTS_DESC_DOWN);
    }
    for (int i = tid; i < NT*n_ff; i += Q3T_NTHREADS) {
        const int   t = i/n_ff;
        const float g = sc.gu[t*2*n_ff + i % n_ff];
        const float u = sc.gu[t*2*n_ff + n_ff + i % n_ff];
        xs[i] = (g/(1.0f + expf(-g)))*u;
    }
    __syncthreads();
    q3t_gemv<NT>(s.mats, 1, 0, xs, n_ff, [&](int vr, const float (&acc)[NT]) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sc.x[t*n_embd + vr] += acc[t];
            }
        }
    });
    grid.sync();
}

static __global__ void __launch_bounds__(Q3T_NTHREADS, 2) qwen3tts_frame_kernel(const q3t_params p) {
    extern __shared__ float4 q3t_smem4[];
    float * xs = (float *) q3t_smem4;

    __shared__ q3t_shared s;

    cg::grid_group grid = cg::this_grid();

    const int tid  = threadIdx.x;
    const int gtid = blockIdx.x*Q3T_NTHREADS + tid;
    const int gnt  = gridDim.x*Q3T_NTHREADS;

    if (tid == 0) {
        const int32_t * h = p.plan;
        q3t_hp & hp = s.hp;
        hp.n_layer_t    = h[GGML_QWEN3TTS_HDR_N_LAYER_T];
        hp.n_layer_cp   = h[GGML_QWEN3TTS_HDR_N_LAYER_CP];
        hp.n_embd       = h[GGML_QWEN3TTS_HDR_N_EMBD];
        hp.n_head       = h[GGML_QWEN3TTS_HDR_N_HEAD];
        hp.n_head_kv    = h[GGML_QWEN3TTS_HDR_N_HEAD_KV];
        hp.hd           = h[GGML_QWEN3TTS_HDR_HEAD_DIM];
        hp.n_ff         = h[GGML_QWEN3TTS_HDR_N_FF_T];
        hp.n_head_cp    = h[GGML_QWEN3TTS_HDR_N_HEAD_CP];
        hp.n_head_kv_cp = h[GGML_QWEN3TTS_HDR_N_HEAD_KV_CP];
        hp.hd_cp        = h[GGML_QWEN3TTS_HDR_HEAD_DIM_CP];
        hp.n_ff_cp      = h[GGML_QWEN3TTS_HDR_N_FF_CP];
        hp.n_vocab_t    = h[GGML_QWEN3TTS_HDR_N_VOCAB_T];
        hp.n_vocab_cp   = h[GGML_QWEN3TTS_HDR_N_VOCAB_CP];
        hp.n_cb         = h[GGML_QWEN3TTS_HDR_N_CB];
        hp.kv_size      = h[GGML_QWEN3TTS_HDR_KV_SIZE];
        hp.n_desc       = h[GGML_QWEN3TTS_HDR_N_DESC];
        hp.eps          = __int_as_float(h[GGML_QWEN3TTS_HDR_EPS]);
        hp.theta_t      = __int_as_float(h[GGML_QWEN3TTS_HDR_THETA_T]);
        hp.theta_cp     = __int_as_float(h[GGML_QWEN3TTS_HDR_THETA_CP]);
        if (h[GGML_QWEN3TTS_HDR_VERSION] != GGML_QWEN3TTS_VERSION) {
            hp.n_desc = -1;
        }
#pragma unroll
        for (int i = 0; i < GGML_QWEN3TTS_MAX_ARENAS; ++i) {
            s.arena[i] = p.arena[i];
        }
    }
    __syncthreads();

    const q3t_hp & hp = s.hp;

    if (!q3t_check_plan(p, s)) {
        if (gtid == 0) {
            p.dst[0] = -1.0f;
            printf("%s: invalid plan\n", __func__);
        }
        return;
    }

    float * st      = (float *) q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_STATE)).data;
    float * h       = st + GGML_QWEN3TTS_STATE_H;
    float * logits0 = h + hp.n_embd;
    float * pen     = logits0 + hp.n_vocab_t;

    q3t_ctx c = { p, s, q3t_scratch_layout(hp, st), xs, 0 };

    const int k = (int) st[GGML_QWEN3TTS_STATE_K];
    c.pos = (int) st[GGML_QWEN3TTS_STATE_P0] + k;

    float * out   = p.dst;
    float * out_h = out + 4 + hp.n_cb;
    float * out_l = out_h + hp.n_embd;

    // cb0
    int flag = 0;
    int c0   = p.eos;
    if (st[GGML_QWEN3TTS_STATE_EOS] != 0.0f) {
        flag = 1;
    } else {
        c0 = q3t_sample([&](int i) {
            float l = logits0[i];
            if (pen[i] != 0.0f) {
                l = l < 0.0f ? l*p.penalty : __fdiv_rn(l, p.penalty);
            }
            if ((i >= p.suppress_lo && i < p.suppress_hi && i != p.eos) || (i == p.eos && k < p.min_frames)) {
                l = -INFINITY;
            }
            return l;
        }, hp.n_vocab_t, p.top_k, p.temp, p.u[0], (uint32_t *) xs, (int *) xs + hp.n_vocab_t, s);

        flag = c0 == p.eos ? 1 : c.pos >= hp.kv_size || c.pos < 0 ? 2 : 0;
    }

    if (flag != 0) {
        // eos or a full KV cache: the result echoes the state; every block has read the state before it changes
        grid.sync();
        if (gtid == 0) {
            out[0] = (float) flag;
            out[1] = (float) k;
            out[2] = flag == 1 ? (float) p.eos : 0.0f;
            out[3] = 0.0f;
            for (int i = 0; i < hp.n_cb; ++i) {
                out[4 + i] = i == 0 && flag == 1 ? (float) p.eos : 0.0f;
            }
            if (flag == 1) {
                st[GGML_QWEN3TTS_STATE_EOS] = 1.0f;
            }
        }
        for (int i = gtid; i < hp.n_embd; i += gnt) {
            out_h[i] = h[i];
        }
        for (int i = gtid; i < hp.n_vocab_t; i += gnt) {
            out_l[i] = logits0[i];
        }
        return;
    }

    if (tid == 0) {
        s.codes[0] = c0;
    }

    const q3t_scratch & sc = c.sc;
    const q3t_mat e0      = q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_E0));
    const q3t_mat cp_embd = q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_CP_EMBD));
    const int     n_embd  = hp.n_embd;

    // RoPE cos/sin: talker position, CP positions 0..n_cb-1; in double precision, close to the CPU libm values
    for (int e = gtid; e < hp.hd/2 + hp.n_cb*(hp.hd_cp/2); e += gnt) {
        const bool  tlk  = e < hp.hd/2;
        const int   e2   = e - hp.hd/2;
        const int   ps   = tlk ? c.pos : e2/(hp.hd_cp/2);
        const int   j    = tlk ? e : e2 % (hp.hd_cp/2);
        const int   hdx  = tlk ? hp.hd : hp.hd_cp;
        float     * cs   = tlk ? sc.rope_t : sc.rope_cp + ps*hp.hd_cp;
        const float pw   = (float) pow((double) (tlk ? hp.theta_t : hp.theta_cp), (double) __fdiv_rn(-2.0f*(float) j, (float) hdx));
        const float th   = __fmul_rn((float) ps, pw);
        cs[2*j + 0] = (float) cos((double) th);
        cs[2*j + 1] = (float) sin((double) th);
    }

    // CP pass 0: h at position 0 and E0[c0] at position 1
    for (int i = tid; i < n_embd; i += Q3T_NTHREADS) {
        xs[i]          = h[i];
        xs[n_embd + i] = q3t_elem(e0, 0, c0, i);
    }
    for (int i = gtid; i < n_embd; i += gnt) {
        sc.x[i]          = h[i];
        sc.x[n_embd + i] = q3t_elem(e0, 0, c0, i);
    }
    __syncthreads();

    const q3t_mat cp_norm = q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_CP_OUTPUT_NORM));

    for (int g = 0; g < hp.n_cb - 1; ++g) {
        if (g > 0) {
            // CP_EMBD[g-1][c_g] at position g+1
            const int code = s.codes[g];
            for (int i = tid; i < n_embd; i += Q3T_NTHREADS) {
                xs[i] = q3t_elem(cp_embd, g - 1, code, i);
            }
            for (int i = gtid; i < n_embd; i += gnt) {
                sc.x[i] = q3t_elem(cp_embd, g - 1, code, i);
            }
            __syncthreads();
        }

        for (int il = 0; il < hp.n_layer_cp; ++il) {
            if (g == 0) {
                q3t_layer<2, true>(c, grid, il, 0, il == 0);
            } else {
                q3t_layer<1, true>(c, grid, il, g + 1, il == 0);
            }
        }

        // this pass's head on its last token
        if (tid == 0) {
            s.mats[0] = q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_CP_HEAD));
        }
        q3t_stage_norm<1>(xs, sc.x + (g == 0 ? n_embd : 0), n_embd, (const float *) cp_norm.data, hp.eps, s);
        q3t_gemv<1>(s.mats, 1, g, xs, n_embd, [&](int vr, const float (&acc)[1]) {
            if (tid % WARP_SIZE == 0) {
                sc.logits[vr] = acc[0];
            }
        });
        grid.sync();

        const float * lg = sc.logits;
        const int code = q3t_sample([&](int i) { return lg[i]; }, hp.n_vocab_cp, p.top_k_cp, p.temp_cp, p.u[g + 1],
                (uint32_t *) xs, (int *) xs + hp.n_vocab_cp, s);
        if (tid == 0) {
            s.codes[g + 1] = code;
        }
        __syncthreads();
    }

    // talker input: E0[c0] + sum_g CP_EMBD[g-1][c_g] + embd_add, summed in that order
    auto embd = [&](int i) {
        float v = q3t_elem(e0, 0, s.codes[0], i);
        for (int g = 1; g < hp.n_cb; ++g) {
            v += q3t_elem(cp_embd, g - 1, s.codes[g], i);
        }
        return v + p.embd_add[i];
    };
    for (int i = tid; i < n_embd; i += Q3T_NTHREADS) {
        xs[i] = embd(i);
    }
    for (int i = gtid; i < n_embd; i += gnt) {
        sc.x[i] = embd(i);
    }
    __syncthreads();

    for (int il = 0; il < hp.n_layer_t; ++il) {
        q3t_layer<1, false>(c, grid, il, 0, il == 0);
    }

    // h = output_norm(x), logits = OUTPUT*h, into the state and the result
    if (tid == 0) {
        s.mats[0] = q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_OUTPUT));
    }
    q3t_stage_norm<1>(xs, sc.x, n_embd, (const float *) q3t_get(p, s, q3t_desc_glb(hp, GGML_QWEN3TTS_DESC_OUTPUT_NORM)).data, hp.eps, s);
    for (int i = gtid; i < n_embd; i += gnt) {
        h[i]     = xs[i];
        out_h[i] = xs[i];
    }
    q3t_gemv<1>(s.mats, 1, 0, xs, n_embd, [&](int vr, const float (&acc)[1]) {
        if (tid % WARP_SIZE == 0) {
            logits0[vr] = acc[0];
            out_l[vr]   = acc[0];
        }
    });

    if (gtid == 0) {
        out[0] = 0.0f;
        out[1] = (float) k;
        out[2] = (float) c0;
        out[3] = 0.0f;
        for (int i = 0; i < hp.n_cb; ++i) {
            out[4 + i] = (float) s.codes[i];
            st[GGML_QWEN3TTS_STATE_CODES + i] = (float) s.codes[i];
        }
        pen[c0] = 1.0f;
        st[GGML_QWEN3TTS_STATE_K] = (float) (k + 1);
    }
}

static int q3t_smem_floats(const ggml_tensor * op) {
    const int max_vec = ggml_get_op_params_i32(op, 10);
    return max_vec > 0 ? max_vec : Q3T_DEFAULT_SMEM_FLOATS;
}

// dynamic shared memory a block can get next to the static part
static size_t q3t_smem_max(int device) {
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;
    const size_t stat  = GGML_PAD(sizeof(q3t_shared), 128) + 128;
    return smpbo > stat ? smpbo - stat : 0;
}

bool ggml_cuda_qwen3tts_frame_supported(int device, const ggml_tensor * op) {
    const auto & info = ggml_cuda_info().devices[device];
    if (!info.supports_cooperative_launch) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_I32 ||
        op->src[1]->type != GGML_TYPE_F32 || op->src[2]->type != GGML_TYPE_F32) {
        return false;
    }
    const int n_arenas = ggml_get_op_params_i32(op, 0);
    if (n_arenas < 1 || n_arenas > GGML_QWEN3TTS_MAX_ARENAS) {
        return false;
    }
    return (size_t) q3t_smem_floats(op)*sizeof(float) <= q3t_smem_max(device);
}

void ggml_cuda_op_qwen3tts_frame(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * plan     = dst->src[0];
    const ggml_tensor * u        = dst->src[1];
    const ggml_tensor * embd_add = dst->src[2];

    q3t_params p = {};
    p.plan        = (const int32_t *) plan->data;
    p.plan_n      = ggml_nelements(plan);
    p.u           = (const float *) u->data;
    p.embd_add    = (const float *) embd_add->data;
    p.dst         = (float *) dst->data;
    p.n_arenas    = ggml_get_op_params_i32(dst, 0);
    p.top_k       = ggml_get_op_params_i32(dst, 1);
    p.temp        = ggml_get_op_params_f32(dst, 2);
    p.top_k_cp    = ggml_get_op_params_i32(dst, 3);
    p.temp_cp     = ggml_get_op_params_f32(dst, 4);
    p.penalty     = ggml_get_op_params_f32(dst, 5);
    p.min_frames  = ggml_get_op_params_i32(dst, 6);
    p.eos         = ggml_get_op_params_i32(dst, 7);
    p.suppress_lo = ggml_get_op_params_i32(dst, 8);
    p.suppress_hi = ggml_get_op_params_i32(dst, 9);
    p.n_cb        = (int) ggml_nelements(u);
    p.n_embd      = (int) ggml_nelements(embd_add);
    p.n_vocab_t   = (int) (ggml_nelements(dst) - 4 - p.n_cb - p.n_embd);
    p.smem_floats = q3t_smem_floats(dst);

    GGML_ASSERT(p.n_arenas >= 1 && p.n_arenas <= GGML_QWEN3TTS_MAX_ARENAS);
    for (int i = 0; i < p.n_arenas; ++i) {
        const ggml_tensor * a = dst->src[4 + i];
        p.arena[i]      = (char *) a->data;
        p.arena_size[i] = ggml_nbytes(a);
    }

    const int    id   = ggml_cuda_get_device();
    const auto & info = ggml_cuda_info().devices[id];
    const size_t smem = (size_t) p.smem_floats*sizeof(float);
    GGML_ASSERT(info.supports_cooperative_launch && smem <= q3t_smem_max(id));

    // per device launch setup, shared by every thread that launches the op:
    // the dynamic shared memory limit is raised once to what the static part leaves,
    // grid = SMs x resident blocks per SM, cached per staging size
    int n_blocks;
    {
        static std::mutex mutex;
        static bool smem_raised[GGML_CUDA_MAX_DEVICES] = { false };
        static int  occ_smem   [GGML_CUDA_MAX_DEVICES] = { 0 };
        static int  occ_blocks [GGML_CUDA_MAX_DEVICES] = { 0 };

        std::lock_guard<std::mutex> lock(mutex);
        if (!smem_raised[id]) {
            CUDA_CHECK(cudaFuncSetAttribute((const void *) qwen3tts_frame_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q3t_smem_max(id)));
            smem_raised[id] = true;
        }
        if (occ_smem[id] != p.smem_floats) {
            int nb = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, qwen3tts_frame_kernel, Q3T_NTHREADS, smem));
            GGML_ASSERT(nb > 0);
            occ_blocks[id] = std::min(nb, Q3T_MAX_BLOCKS_PER_SM);
            occ_smem[id]   = p.smem_floats;
        }
        n_blocks = info.nsm*occ_blocks[id];
    }

    // debug: GGML_CUDA_QWEN3TTS_GRID=n uses min(n, max) blocks, n < 0 cycles through grid sizes launch by launch
    static const int grid_env = [] {
        const char * e = getenv("GGML_CUDA_QWEN3TTS_GRID");
        return e ? atoi(e) : 0;
    }();
    if (grid_env > 0) {
        n_blocks = std::min(grid_env, n_blocks);
    } else if (grid_env < 0) {
        static std::atomic<int> n_launch { 0 };
        const int sizes[] = { n_blocks, 1, 3, info.nsm, 7, n_blocks - 1 };
        n_blocks = std::max(1, std::min(sizes[n_launch++ % 6], n_blocks));
    }

    void * args[] = { (void *) &p };
    CUDA_CHECK(cudaLaunchCooperativeKernel((const void *) qwen3tts_frame_kernel, dim3(n_blocks), dim3(Q3T_NTHREADS), args, smem, ctx.stream()));
}

#else

bool ggml_cuda_qwen3tts_frame_supported(int device, const ggml_tensor * op) {
    GGML_UNUSED(device);
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_op_qwen3tts_frame(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("QWEN3TTS_FRAME is not supported on this backend");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
