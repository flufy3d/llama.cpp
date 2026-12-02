#include "kernels.cuh"

#include <cmath>
#include <stdexcept>
#include <string>

namespace backbone_llama {

namespace {

constexpr int QK4_0 = 32;
constexpr int QK8_0 = 32;
constexpr int QK_K  = 256;

constexpr int BLOCK_Q4_0_SIZE = 2 + QK4_0 / 2;
constexpr int BLOCK_Q8_0_SIZE = 2 + QK8_0;
constexpr int BLOCK_Q2_0_SIZE = 2 + QK2_0 / 4;
// ql[QK_K/2], qh[QK_K/4], scales[QK_K/16], d
constexpr int BLOCK_Q6_K_SIZE = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;

void check_launch(const char * what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

int grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return (int) (blocks < 65535 * 16 ? (blocks > 0 ? blocks : 1) : 65535 * 16);
}

__device__ __forceinline__ float load_half(const uint8_t * p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
}

__device__ __forceinline__ float dequant_elem(const uint8_t * row, int64_t e, int type) {
    switch (type) {
        case GGML_TYPE_F32:
            return reinterpret_cast<const float *>(row)[e];
        case GGML_TYPE_F16:
            return __half2float(reinterpret_cast<const __half *>(row)[e]);
        case GGML_TYPE_BF16:
            return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(row)[e]);
        case GGML_TYPE_Q2_0: {
            const uint8_t * b = row + (e / QK2_0) * BLOCK_Q2_0_SIZE;
            const int j = (int) (e % QK2_0);
            const int c = (b[2 + (j >> 2)] >> ((j & 3) << 1)) & 0x3;
            return (float) (c - 1) * load_half(b);
        }
        case GGML_TYPE_Q4_0: {
            const uint8_t * b = row + (e / QK4_0) * BLOCK_Q4_0_SIZE;
            const int j = (int) (e % QK4_0);
            const int q = b[2 + (j & 15)];
            const int nib = j < 16 ? (q & 0xF) : (q >> 4);
            return (float) (nib - 8) * load_half(b);
        }
        case GGML_TYPE_Q8_0: {
            const uint8_t * b = row + (e / QK8_0) * BLOCK_Q8_0_SIZE;
            const int j = (int) (e % QK8_0);
            return (float) reinterpret_cast<const int8_t *>(b + 2)[j] * load_half(b);
        }
        case GGML_TYPE_Q6_K: {
            const uint8_t * b  = row + (e / QK_K) * BLOCK_Q6_K_SIZE;
            const uint8_t * ql = b;
            const uint8_t * qh = b + QK_K / 2;
            const int8_t  * sc = reinterpret_cast<const int8_t *>(b + QK_K / 2 + QK_K / 4);
            const float     d  = load_half(b + QK_K / 2 + QK_K / 4 + QK_K / 16);
            const int j  = (int) (e % QK_K);
            const int n  = j / 128;
            const int r  = j % 128;
            const int q  = r / 32;
            const int l  = r % 32;
            const int is = l / 16;
            const int qlv  = ql[64 * n + l + 32 * (q & 1)];
            const int low  = q >= 2 ? (qlv >> 4) : (qlv & 0xF);
            const int high = (qh[32 * n + l] >> (2 * q)) & 3;
            return d * (float) sc[8 * n + is + 2 * q] * (float) ((low | (high << 4)) - 32);
        }
        default:
            return 0.0f;
    }
}

__global__ void k_dequant_rows(const uint8_t * w, int type, size_t row_stride, const int32_t * ids, int64_t row0, int64_t n_rows, int64_t K, int64_t n_rows_total, float * out) {
    const int64_t n = n_rows * K;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / K;
        const int64_t e = i % K;
        const int64_t src_row = ids ? (int64_t) ids[r] : row0 + r;
        if (src_row < 0 || src_row >= n_rows_total) {
            out[i] = 0.0f;
            continue;
        }
        out[i] = dequant_elem(w + src_row * row_stride, e, type);
    }
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__global__ void k_hadamard(const T * in, float * out, const float * signs, int64_t n_embd, int block_size, int n_blk, bool forward, float scale) {
    extern __shared__ float s[];
    const int64_t row = blockIdx.x / n_blk;
    const int     blk = blockIdx.x % n_blk;
    const int64_t base = row * n_embd + (int64_t) blk * block_size;
    const int64_t col0 = (int64_t) blk * block_size;

    for (int k = threadIdx.x; k < block_size; k += blockDim.x) {
        float v = to_f32<T>(in[base + k]);
        if (forward && signs) {
            v *= signs[col0 + k];
        }
        s[k] = v;
    }
    __syncthreads();

    const int half = block_size / 2;
    for (int h = 1; h < block_size; h <<= 1) {
        for (int p = threadIdx.x; p < half; p += blockDim.x) {
            const int i = (p / h) * 2 * h + (p % h);
            const int j = i + h;
            const float a = s[i];
            const float b = s[j];
            s[i] = a + b;
            s[j] = a - b;
        }
        __syncthreads();
    }

    for (int k = threadIdx.x; k < block_size; k += blockDim.x) {
        float v = s[k] * scale;
        if (!forward && signs) {
            v *= signs[col0 + k];
        }
        out[base + k] = v;
    }
}

// one warp per output row: lanes 0-15 take block ib, lanes 16-31 take block ib + 1, 4 elements (one qs byte) per lane
template <int WARPS>
__global__ void k_q2_0_gemv(const uint8_t * w, size_t row_stride, const float * x, int64_t V, int64_t K, float * out) {
    const int lane = threadIdx.x & 31;
    const int64_t v = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (v >= V) {
        return;
    }
    const uint8_t * row = w + v * row_stride;
    const int64_t nb = K / QK2_0;
    const int j = lane & 15;

    float sum = 0.0f;
    for (int64_t ib0 = 0; ib0 < nb; ib0 += 2) {
        const int64_t ib = ib0 + (lane >> 4);
        if (ib < nb) {
            const uint8_t * b = row + ib * BLOCK_Q2_0_SIZE;
            const float d = load_half(b);
            const int q = b[2 + j];
            const float4 xv = *reinterpret_cast<const float4 *>(x + ib * QK2_0 + j * 4);
            const float acc = (float) (((q     ) & 3) - 1) * xv.x
                            + (float) (((q >> 2) & 3) - 1) * xv.y
                            + (float) (((q >> 4) & 3) - 1) * xv.z
                            + (float) (((q >> 6) & 3) - 1) * xv.w;
            sum += d * acc;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    }
    if (lane == 0) {
        out[v] = sum;
    }
}

__global__ void k_cast_f32_to_bf16(const float * src, __nv_bfloat16 * dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void k_cast_bf16_to_f32(const __nv_bfloat16 * src, float * dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void k_cast_bf16_to_f32_2d(const __nv_bfloat16 * src, int64_t ld_src, float * dst, int64_t ld_dst, int64_t rows, int64_t cols) {
    const int64_t n = rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / cols;
        const int64_t c = i % cols;
        dst[r * ld_dst + c] = __bfloat162float(src[r * ld_src + c]);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__global__ void k_scatter_rows(const float * src, int64_t n_rows, int64_t D, const int32_t * dst_rows, T * dst) {
    const int64_t n = n_rows * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / D;
        const int32_t dr = dst_rows[r];
        if (dr < 0) {
            continue;
        }
        dst[(int64_t) dr * D + (i % D)] = from_f32<T>(src[i]);
    }
}

template <typename T>
__global__ void k_gather_rows(const T * src, int64_t D, const int32_t * rows, int64_t K, float * dst) {
    const int64_t n = K * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t k = i / D;
        dst[i] = to_f32<T>(src[(int64_t) rows[k] * D + (i % D)]);
    }
}

__device__ __forceinline__ float block_reduce_sum(float v, float * shm) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) {
        shm[wid] = v;
    }
    __syncthreads();
    const int n_warps = (blockDim.x + 31) / 32;
    v = threadIdx.x < n_warps ? shm[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            shm[0] = v;
        }
    }
    __syncthreads();
    return shm[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float * shm) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) {
        shm[wid] = v;
    }
    __syncthreads();
    const int n_warps = (blockDim.x + 31) / 32;
    v = threadIdx.x < n_warps ? shm[threadIdx.x] : -INFINITY;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        }
        if (lane == 0) {
            shm[0] = v;
        }
    }
    __syncthreads();
    return shm[0];
}

__global__ void k_rms_norm(const float * x, const float * w, float * y, int64_t D, float eps) {
    __shared__ float shm[32];
    const float * xr = x + (int64_t) blockIdx.x * D;
    float       * yr = y + (int64_t) blockIdx.x * D;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        ss += xr[i] * xr[i];
    }
    ss = block_reduce_sum(ss, shm);
    const float scale = rsqrtf(ss / (float) D + eps);
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * scale * (w ? w[i] : 1.0f);
    }
}

__global__ void k_cross_entropy_nll(const float * logits, int64_t V, const int32_t * targets, float * out_nll) {
    __shared__ float shm[32];
    const float * lr = logits + (int64_t) blockIdx.x * V;
    float mx = -INFINITY;
    for (int64_t i = threadIdx.x; i < V; i += blockDim.x) {
        mx = fmaxf(mx, lr[i]);
    }
    mx = block_reduce_max(mx, shm);
    float se = 0.0f;
    for (int64_t i = threadIdx.x; i < V; i += blockDim.x) {
        se += expf(lr[i] - mx);
    }
    se = block_reduce_sum(se, shm);
    if (threadIdx.x == 0) {
        const int32_t t = targets[blockIdx.x];
        out_nll[blockIdx.x] = (t >= 0 && t < V) ? (logf(se) + mx - lr[t]) : NAN;
    }
}

} // namespace

bool bb_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

void bb_dequant_rows_f32(const void * w, ggml_type type, size_t row_stride, int64_t row0, int64_t n_rows, int64_t K, float * out, cudaStream_t stream) {
    if (!bb_type_supported(type)) {
        throw std::invalid_argument(std::string("bb_dequant_rows_f32: unsupported type ") + ggml_type_name(type));
    }
    if (n_rows <= 0) {
        return;
    }
    k_dequant_rows<<<grid_for(n_rows * K, 256), 256, 0, stream>>>((const uint8_t *) w, (int) type, row_stride, nullptr, row0, n_rows, K, row0 + n_rows, out);
    check_launch("bb_dequant_rows_f32");
}

void bb_gather_dequant_rows_f32(const void * w, ggml_type type, size_t row_stride, const int32_t * ids, int64_t T, int64_t K, int64_t n_rows_total, float * out, cudaStream_t stream) {
    if (!bb_type_supported(type)) {
        throw std::invalid_argument(std::string("bb_gather_dequant_rows_f32: unsupported type ") + ggml_type_name(type));
    }
    if (T <= 0) {
        return;
    }
    k_dequant_rows<<<grid_for(T * K, 256), 256, 0, stream>>>((const uint8_t *) w, (int) type, row_stride, ids, 0, T, K, n_rows_total, out);
    check_launch("bb_gather_dequant_rows_f32");
}

void bb_hadamard_transform(const void * in, bool in_is_bf16, float * out, const float * d_signs, int64_t n_rows, int64_t n_embd, int block_size, bool forward, cudaStream_t stream) {
    if (block_size <= 0 || (block_size & (block_size - 1)) != 0 || block_size > 4096) {
        throw std::invalid_argument("bb_hadamard_transform: block_size must be a power of 2 <= 4096");
    }
    if (n_embd % block_size != 0) {
        throw std::invalid_argument("bb_hadamard_transform: n_embd must be divisible by block_size");
    }
    if (n_rows <= 0) {
        return;
    }
    const int n_blk = (int) (n_embd / block_size);
    const int64_t n_cta = n_rows * n_blk;
    if (n_cta > 0x7fffffff) {
        throw std::invalid_argument("bb_hadamard_transform: too many rows");
    }
    const int threads = block_size / 2 < 32 ? 32 : (block_size / 2 > 512 ? 512 : block_size / 2);
    const size_t shm = (size_t) block_size * sizeof(float);
    const float scale = 1.0f / sqrtf((float) block_size);
    if (in_is_bf16) {
        k_hadamard<__nv_bfloat16><<<(unsigned) n_cta, threads, shm, stream>>>((const __nv_bfloat16 *) in, out, d_signs, n_embd, block_size, n_blk, forward, scale);
    } else {
        k_hadamard<float><<<(unsigned) n_cta, threads, shm, stream>>>((const float *) in, out, d_signs, n_embd, block_size, n_blk, forward, scale);
    }
    check_launch("bb_hadamard_transform");
}

void bb_q2_0_gemv_f32(const void * w, size_t row_stride, const float * x, int64_t V, int64_t K, float * out, cudaStream_t stream) {
    if (K % QK2_0 != 0) {
        throw std::invalid_argument("bb_q2_0_gemv_f32: K must be a multiple of 64");
    }
    if (V <= 0) {
        return;
    }
    constexpr int WARPS = 8;
    const int64_t blocks = (V + WARPS - 1) / WARPS;
    k_q2_0_gemv<WARPS><<<(unsigned) blocks, WARPS * 32, 0, stream>>>((const uint8_t *) w, row_stride, x, V, K, out);
    check_launch("bb_q2_0_gemv_f32");
}

void bb_cast_f32_to_bf16(const float * src, __nv_bfloat16 * dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    k_cast_f32_to_bf16<<<grid_for(n, 256), 256, 0, stream>>>(src, dst, n);
    check_launch("bb_cast_f32_to_bf16");
}

void bb_cast_bf16_to_f32(const __nv_bfloat16 * src, float * dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    k_cast_bf16_to_f32<<<grid_for(n, 256), 256, 0, stream>>>(src, dst, n);
    check_launch("bb_cast_bf16_to_f32");
}

void bb_cast_bf16_to_f32_2d(const __nv_bfloat16 * src, int64_t ld_src, float * dst, int64_t ld_dst, int64_t rows, int64_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    k_cast_bf16_to_f32_2d<<<grid_for(rows * cols, 256), 256, 0, stream>>>(src, ld_src, dst, ld_dst, rows, cols);
    check_launch("bb_cast_bf16_to_f32_2d");
}

void bb_scatter_rows_f32(const float * src, int64_t n_rows, int64_t D, const int32_t * dst_rows, float * dst, cudaStream_t stream) {
    if (n_rows <= 0) {
        return;
    }
    k_scatter_rows<float><<<grid_for(n_rows * D, 256), 256, 0, stream>>>(src, n_rows, D, dst_rows, dst);
    check_launch("bb_scatter_rows_f32");
}

void bb_scatter_rows_f32_to_bf16(const float * src, int64_t n_rows, int64_t D, const int32_t * dst_rows, __nv_bfloat16 * dst, cudaStream_t stream) {
    if (n_rows <= 0) {
        return;
    }
    k_scatter_rows<__nv_bfloat16><<<grid_for(n_rows * D, 256), 256, 0, stream>>>(src, n_rows, D, dst_rows, dst);
    check_launch("bb_scatter_rows_f32_to_bf16");
}

void bb_gather_rows_f32(const void * src, bool src_is_bf16, int64_t D, const int32_t * rows, int64_t K, float * dst, cudaStream_t stream) {
    if (K <= 0) {
        return;
    }
    if (src_is_bf16) {
        k_gather_rows<__nv_bfloat16><<<grid_for(K * D, 256), 256, 0, stream>>>((const __nv_bfloat16 *) src, D, rows, K, dst);
    } else {
        k_gather_rows<float><<<grid_for(K * D, 256), 256, 0, stream>>>((const float *) src, D, rows, K, dst);
    }
    check_launch("bb_gather_rows_f32");
}

void bb_rms_norm_f32(const float * x, const float * w, float * y, int64_t n_rows, int64_t D, float eps, cudaStream_t stream) {
    if (n_rows <= 0) {
        return;
    }
    k_rms_norm<<<(unsigned) n_rows, 256, 0, stream>>>(x, w, y, D, eps);
    check_launch("bb_rms_norm_f32");
}

void bb_cross_entropy_nll_f32(const float * logits, int64_t B, int64_t V, const int32_t * targets, float * out_nll, cudaStream_t stream) {
    if (B <= 0) {
        return;
    }
    k_cross_entropy_nll<<<(unsigned) B, 1024, 0, stream>>>(logits, V, targets, out_nll);
    check_launch("bb_cross_entropy_nll_f32");
}

} // namespace backbone_llama
