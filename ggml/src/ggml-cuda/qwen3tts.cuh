#pragma once

#include "common-context.cuh"
#include "common-reduce.cuh"

// the device can run the op (cooperative launch, input types, staging budget)
bool ggml_cuda_qwen3tts_frame_supported(int device, const ggml_tensor * op);

void ggml_cuda_op_qwen3tts_frame(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
