#pragma once

#include "ggml.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace backbone_llama {

constexpr int QK2_0 = 64;

// same layout as block_q2_0 in ggml-common.h
struct bb_block_q2_0 {
    __half  d;
    uint8_t qs[QK2_0 / 4];
};
static_assert(sizeof(bb_block_q2_0) == 18, "wrong bb_block_q2_0 size");

// types accepted by the dequant kernels
bool bb_type_supported(ggml_type type);

// out[r, :] = dequant(W[row0 + r, :]) for r in [0, n_rows), out is [n_rows, K] f32
void bb_dequant_rows_f32(const void * w, ggml_type type, size_t row_stride, int64_t row0, int64_t n_rows, int64_t K, float * out, cudaStream_t stream);

// out[t, :] = dequant(W[ids[t], :]), ids on device; ids outside [0, n_rows_total) give a zero row
void bb_gather_dequant_rows_f32(const void * w, ggml_type type, size_t row_stride, const int32_t * ids, int64_t T, int64_t K, int64_t n_rows_total, float * out, cudaStream_t stream);

// block-wise normalized Sylvester Walsh-Hadamard transform over the last dim, one CUDA block per (row, blk)
// forward: y = H * (D * x), inverse: y = D * (H * x), D = diag(d_signs) or identity when d_signs is null
// in may alias out when in is f32
void bb_hadamard_transform(const void * in, bool in_is_bf16, float * out, const float * d_signs, int64_t n_rows, int64_t n_embd, int block_size, bool forward, cudaStream_t stream);

// out[v] = dot(W[v, :], x) for Q2_0 W [V, K], no dequant scratch
void bb_q2_0_gemv_f32(const void * w, size_t row_stride, const float * x, int64_t V, int64_t K, float * out, cudaStream_t stream);

void bb_cast_f32_to_bf16(const float * src, __nv_bfloat16 * dst, int64_t n, cudaStream_t stream);
void bb_cast_bf16_to_f32(const __nv_bfloat16 * src, float * dst, int64_t n, cudaStream_t stream);

// dst[r, c] = src[r, c] for a [rows, cols] slice with leading dims ld_src / ld_dst
void bb_cast_bf16_to_f32_2d(const __nv_bfloat16 * src, int64_t ld_src, float * dst, int64_t ld_dst, int64_t rows, int64_t cols, cudaStream_t stream);

// dst[dst_rows[i], :] = src[i, :] for i in [0, n_rows), rows with dst_rows[i] < 0 are skipped
void bb_scatter_rows_f32(const float * src, int64_t n_rows, int64_t D, const int32_t * dst_rows, float * dst, cudaStream_t stream);
void bb_scatter_rows_f32_to_bf16(const float * src, int64_t n_rows, int64_t D, const int32_t * dst_rows, __nv_bfloat16 * dst, cudaStream_t stream);

// dst[k, :] = src[rows[k], :], src is [*, D] f32 or bf16, dst is [K, D] f32
void bb_gather_rows_f32(const void * src, bool src_is_bf16, int64_t D, const int32_t * rows, int64_t K, float * dst, cudaStream_t stream);

// y = x * rsqrt(mean(x^2) + eps) * w, w may be null
void bb_rms_norm_f32(const float * x, const float * w, float * y, int64_t n_rows, int64_t D, float eps, cudaStream_t stream);

// out_nll[b] = logsumexp(logits[b, :]) - logits[b, targets[b]], NaN for targets outside [0, V)
void bb_cross_entropy_nll_f32(const float * logits, int64_t B, int64_t V, const int32_t * targets, float * out_nll, cudaStream_t stream);

} // namespace backbone_llama
