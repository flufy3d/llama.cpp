// PTQ1_0 multi-column matmul parity.
//
// ggml_mul_mat on a block of N tokens uses the multi-column PTQ1_0 kernel, which decodes a
// 128-weight block once and dots it with every token. Calling the same matmul once per token
// uses the single-column path. This test compares the two, and both against a double reference
// built from the stored PTQ1_0 trits and the Q8_0 quantised activations.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define QK_PTQ1_0 128

struct ref_block_ptq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    uint16_t d;
};

struct ref_block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

static_assert(sizeof(ref_block_ptq1_0) == 28, "unexpected PTQ1_0 block size");
static_assert(sizeof(ref_block_q8_0) == 34, "unexpected Q8_0 block size");

// element order of dequantize_row_ptq1_0
static void ref_decode_trits(const uint8_t * blk, int8_t * q) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};

    const uint8_t * qs = blk + 0;
    const uint8_t * qh = blk + 24;

    int o = 0;
    size_t j = 0;
    for (size_t st = 0; st < 3; ++st) {
        const size_t c = stages[st];
        for (; j + c <= 24; j += c) {
            for (size_t nn = 0; nn < 5; ++nn) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t v = (uint8_t) (qs[j + m] * pow3[nn]);
                    q[o++] = (int8_t) ((((uint16_t) v * 3) >> 8) - 1);
                }
            }
        }
    }
    for (size_t nn = 0; nn < 4; ++nn) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t v = (uint8_t) (qh[h] * pow3[nn]);
            q[o++] = (int8_t) ((((uint16_t) v * 3) >> 8) - 1);
        }
    }
}

static void ref_dequantize_ptq1_0(const std::vector<uint8_t> & src, int64_t rows, int64_t k, std::vector<float> & dst) {
    const int64_t nb = k / QK_PTQ1_0;
    dst.resize(rows * k);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src.data() + (r * nb + b) * sizeof(ref_block_ptq1_0);
            int8_t q[QK_PTQ1_0];
            ref_decode_trits(blk, q);

            uint16_t h;
            memcpy(&h, blk + 26, sizeof(h));
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) h);
            for (int64_t j = 0; j < QK_PTQ1_0; ++j) {
                dst[r * k + b * QK_PTQ1_0 + j] = d * (float) q[j];
            }
        }
    }
}

static void ref_dequantize_q8_0(const std::vector<uint8_t> & src, int64_t rows, int64_t k, std::vector<float> & dst) {
    const int64_t nb = k / 32;
    dst.resize(rows * k);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const ref_block_q8_0 * blk = (const ref_block_q8_0 *) (src.data() + (r * nb + b) * sizeof(ref_block_q8_0));
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) blk->d);
            for (int64_t j = 0; j < 32; ++j) {
                dst[r * k + b * 32 + j] = d * (float) blk->qs[j];
            }
        }
    }
}

static uint64_t g_rng = 0x0ddc0ffeeULL;

static uint32_t rng_next() {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t) (g_rng >> 32);
}

static float rng_unit() {
    return (float) (rng_next() & 0xffffff) / (float) 0x800000 - 1.0f;
}

// dst layout of ggml_mul_mat: ne0 = rows, ne1 = tokens, so element (r, c) is at c*rows + r
static std::vector<float> run_mul_mat(const std::vector<uint8_t> & wq, int64_t k, int64_t rows,
                                      const float * act, int64_t ncols, int nthreads) {
    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 64 << 20,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, k, rows);
    memcpy(w->data, wq.data(), wq.size());

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, ncols);
    memcpy(a->data, act, (size_t) k * ncols * sizeof(float));

    struct ggml_tensor * c = ggml_mul_mat(ctx, w, a);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_graph_compute_with_ctx(ctx, gf, nthreads);

    std::vector<float> out((size_t) rows * ncols);
    memcpy(out.data(), c->data, out.size() * sizeof(float));

    ggml_free(ctx);
    return out;
}

// same tile, but one single-column matmul per token: this is the path the multi-column kernel replaces
static std::vector<float> run_mul_mat_old(const std::vector<uint8_t> & wq, int64_t k, int64_t rows,
                                          const float * act, int64_t ncols, int nthreads) {
    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 64 << 20,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, k, rows);
    memcpy(w->data, wq.data(), wq.size());

    std::vector<struct ggml_tensor *> cols(ncols);
    for (int64_t c = 0; c < ncols; ++c) {
        struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        memcpy(a->data, act + c * k, (size_t) k * sizeof(float));
        cols[c] = ggml_mul_mat(ctx, w, a);
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int64_t c = 0; c < ncols; ++c) {
        ggml_build_forward_expand(gf, cols[c]);
    }
    ggml_graph_compute_with_ctx(ctx, gf, nthreads);

    std::vector<float> out((size_t) rows * ncols);
    for (int64_t c = 0; c < ncols; ++c) {
        memcpy(out.data() + c * rows, cols[c]->data, (size_t) rows * sizeof(float));
    }

    ggml_free(ctx);
    return out;
}

struct err_stats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

// compares against a reference laid out like the matmul output, relative to the max |ref| of each row
static err_stats compare(const std::vector<float> & got, const std::vector<float> & ref, int64_t rows, int64_t ncols) {
    err_stats st;

    for (int64_t r = 0; r < rows; ++r) {
        double row_max = 0.0;
        for (int64_t c = 0; c < ncols; ++c) {
            row_max = std::max(row_max, std::fabs((double) ref[c * rows + r]));
        }
        for (int64_t c = 0; c < ncols; ++c) {
            const double ad = std::fabs((double) got[c * rows + r] - (double) ref[c * rows + r]);
            st.max_abs = std::max(st.max_abs, ad);
            st.max_rel = std::max(st.max_rel, ad / std::max(row_max, 1e-30));
        }
    }
    return st;
}

int main() {
    const int64_t k       = 5120;
    const int64_t rows    = 2048;
    const int64_t maxcols = 16;
    const int     nthreads = 4;

    // ternary weights with a per-128-block scale, so the packed trits carry real data
    std::vector<float> wf((size_t) rows * k);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < k / QK_PTQ1_0; ++b) {
            const float scale = 0.25f + 0.75f * (float) ((r + b) % 7) / 6.0f;
            for (int64_t j = 0; j < QK_PTQ1_0; ++j) {
                const uint32_t v = rng_next() % 4;
                const float w = v == 0 ? 1.0f : (v == 1 ? -1.0f : 0.0f);
                wf[r * k + b * QK_PTQ1_0 + j] = scale * w;
            }
        }
    }

    std::vector<uint8_t> wq((size_t) ggml_row_size(GGML_TYPE_PTQ1_0, k) * rows);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), wq.data(), 0, rows, k, NULL);

    // token rows share a strong common direction, so no row is dominated by cancellation
    std::vector<float> base((size_t) k);
    for (auto & v : base) {
        v = rng_unit();
    }
    std::vector<float> af((size_t) k * maxcols);
    for (int64_t c = 0; c < maxcols; ++c) {
        for (int64_t i = 0; i < k; ++i) {
            af[c * k + i] = 0.8f * base[i] + 0.2f * rng_unit();
        }
    }

    std::vector<uint8_t> aq8((size_t) ggml_row_size(GGML_TYPE_Q8_0, k) * maxcols);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, af.data(), aq8.data(), 0, maxcols, k, NULL);

    // double reference from the stored bytes
    std::vector<float> w_deq;
    std::vector<float> a_deq;
    ref_dequantize_ptq1_0(wq, rows, k, w_deq);
    ref_dequantize_q8_0(aq8, maxcols, k, a_deq);

    std::vector<float> ref((size_t) rows * maxcols);
    for (int64_t c = 0; c < maxcols; ++c) {
        for (int64_t r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                acc += (double) w_deq[r * k + i] * (double) a_deq[c * k + i];
            }
            ref[c * rows + r] = (float) acc;
        }
    }

    int fails = 0;
    double worst_rel_new = 0.0;
    double worst_rel_old = 0.0;

    double ref_absmax = 0.0;
    for (int64_t c = 0; c < maxcols; ++c) {
        for (int64_t r = 0; r < rows; ++r) {
            ref_absmax = std::max(ref_absmax, std::fabs((double) ref[c * rows + r]));
        }
    }

    printf("  %5s  %12s  %12s  %12s  %12s\n", "ncols", "new-ref abs", "new-ref rel", "old-new abs", "old-new rel");
    for (int64_t ncols = 1; ncols <= maxcols; ++ncols) {
        const std::vector<float> res_new = run_mul_mat(wq, k, rows, af.data(), ncols, nthreads);
        const std::vector<float> res_old = run_mul_mat_old(wq, k, rows, af.data(), ncols, nthreads);

        const std::vector<float> ref_n(ref.begin(), ref.begin() + (size_t) rows * ncols);
        const err_stats s_new = compare(res_new, ref_n, rows, ncols);
        const err_stats s_old = compare(res_new, res_old, rows, ncols);

        worst_rel_new = std::max(worst_rel_new, s_new.max_rel);
        worst_rel_old = std::max(worst_rel_old, s_old.max_rel);

        // both paths differ from the double reference only by float32 accumulation order;
        // use one budget for the whole tile, as rows whose true dot nearly cancels cannot
        // be judged relative to their own tiny maximum
        const bool ok = s_old.max_abs <= 1e-4 * ref_absmax && s_new.max_abs <= 1e-4 * ref_absmax;
        if (!ok) {
            ++fails;
        }

        printf("  %5d  %12.3e  %12.3e  %12.3e  %12.3e  %s\n",
               (int) ncols, s_new.max_abs, s_new.max_rel, s_old.max_abs, s_old.max_rel, ok ? "ok" : "FAIL");
    }

    printf("\n  worst new-vs-reference relative error to the row max: %.3e\n", worst_rel_new);
    printf("  worst new-vs-old relative error to the row max:       %.3e\n", worst_rel_old);
    printf("  max |reference|: %.3e, absolute budget %.3e\n", ref_absmax, 1e-4 * ref_absmax);
    printf("  %s\n", fails == 0 ? "PTQ1_0 multi-column parity PASS" : "PTQ1_0 multi-column parity FAIL");

    return fails == 0 ? 0 : 1;
}
