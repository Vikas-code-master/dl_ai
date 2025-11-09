#ifndef KERNELS_H
#define KERNELS_H

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>
#include <vector>

// Half precision (FP16) type
typedef __half half;

// CUDA error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t err = call; \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, err); \
            exit(1); \
        } \
    } while(0)

// RMSNorm kernel
void rmsnorm_kernel(
    half* output,
    const half* input,
    const half* scale,
    uint32_t n_elements,
    uint32_t n_dims,
    float eps,
    cudaStream_t stream = nullptr
);

// RoPE (Rotary Positional Embeddings) kernel
void rope_kernel(
    half* q,
    half* k,
    const half* cos_sin_table,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    uint32_t pos,
    cudaStream_t stream = nullptr
);

// Causal mask kernel
void causal_mask_kernel(
    half* scores,
    uint32_t seq_len,
    uint32_t pos,
    float mask_value,
    cudaStream_t stream = nullptr
);

// Stable softmax kernel
void softmax_kernel(
    half* output,
    const half* input,
    uint32_t n_elements,
    cudaStream_t stream = nullptr
);

// SwiGLU activation kernel
void swiglu_kernel(
    half* output,
    const half* gate,
    const half* up,
    uint32_t n_elements,
    cudaStream_t stream = nullptr
);

// Initialize cuBLAS handle
cublasHandle_t create_cublas_handle();

// GEMM wrapper for FP16
void gemm_fp16(
    cublasHandle_t handle,
    bool trans_a, bool trans_b,
    int m, int n, int k,
    const half* A, int lda,
    const half* B, int ldb,
    half* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr
);

// Batched GEMM for attention
void batched_gemm_fp16(
    cublasHandle_t handle,
    int m, int n, int k,
    const half* A, int lda, int stride_a,
    const half* B, int ldb, int stride_b,
    half* C, int ldc, int stride_c,
    int batch_count,
    float alpha = 1.0f, float beta = 0.0f,
    cudaStream_t stream = nullptr
);

// Precompute RoPE cos/sin tables
void precompute_rope_tables(
    half* cos_table,
    half* sin_table,
    uint32_t max_seq_len,
    uint32_t head_dim,
    float freq_base,
    cudaStream_t stream = nullptr
);

#endif // KERNELS_H

