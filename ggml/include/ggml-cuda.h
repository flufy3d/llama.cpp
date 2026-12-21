#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);
GGML_BACKEND_API void * ggml_backend_cuda_get_stream(ggml_backend_t backend);
// Set CUDA stream priority level for ggml-cuda compute streams:
//   < 0 : low / background priority (least CUDA stream priority)
//     0 : default / normal priority
//   > 0 : high priority (greatest CUDA stream priority)
GGML_BACKEND_API void ggml_backend_cuda_set_stream_priority(int priority_level);
GGML_BACKEND_API int  ggml_backend_cuda_get_stream_priority(void);

// Per-backend hardware CUDA stream priority API.
// Returns 0 on success with *least >= *greatest (lower numeric value = higher priority in CUDA).
GGML_BACKEND_API int  ggml_backend_cuda_get_stream_priority_range(int device, int * least, int * greatest);
// Bind this CUDA backend instance to a stream created with cudaStreamCreateWithPriority (clamped to [greatest, least]).
// Streams are cached per priority on the backend context so switching priority does not destroy streams or flush CUDA graphs.
GGML_BACKEND_API void ggml_backend_cuda_set_backend_stream_priority(ggml_backend_t backend, int cuda_prio);
// Query the active hardware CUDA stream priority via cudaStreamGetPriority (0 if non-CUDA or error).
GGML_BACKEND_API int  ggml_backend_cuda_get_backend_stream_priority(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
