#include "kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <cstdio>

// RMSNorm kernel - optimized version
__global__ void rmsnorm_kernel_impl(
    half* output,
    const half* input,
    const half* scale,
    uint32_t n_rows,
    uint32_t n_dims,
    float eps
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    
    const half* row_input = input + row * n_dims;
    half* row_output = output + row * n_dims;
    
    // Shared memory for reduction
    __shared__ float sdata[256];
    
    // Compute sum of squares
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_dims; i += blockDim.x) {
        float val = __half2float(row_input[i]);
        sum_sq += val * val;
    }
    sdata[threadIdx.x] = sum_sq;
    __syncthreads();
    
    // Reduce sum
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    float mean_sq = sdata[0] / n_dims;
    float rms = sqrtf(mean_sq + eps);
    
    // Normalize and scale
    for (uint32_t i = threadIdx.x; i < n_dims; i += blockDim.x) {
        float val = __half2float(row_input[i]);
        float scale_val = __half2float(scale[i]);
        row_output[i] = __float2half(val * scale_val / rms);
    }
}

void rmsnorm_kernel(
    half* output,
    const half* input,
    const half* scale,
    uint32_t n_elements,
    uint32_t n_dims,
    float eps,
    cudaStream_t stream
) {
    uint32_t n_rows = n_elements / n_dims;
    dim3 block(256);
    dim3 grid(n_rows);
    
    rmsnorm_kernel_impl<<<grid, block, 0, stream>>>(
        output, input, scale, n_rows, n_dims, eps
    );
    CUDA_CHECK(cudaGetLastError());
}

// RoPE kernel
__global__ void rope_kernel_impl(
    half* q,
    half* k,
    const half* cos_table,
    const half* sin_table,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    uint32_t pos
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_elements = n_heads * head_dim;
    if (idx >= total_elements) return;
    
    uint32_t head = idx / head_dim;
    uint32_t dim = idx % head_dim;
    
    // RoPE: interleave dimensions into complex pairs
    uint32_t dim_pair = dim / 2;
    uint32_t dim_offset = dim % 2;
    
    float cos_val = __half2float(cos_table[pos * head_dim + dim_pair]);
    float sin_val = __half2float(sin_table[pos * head_dim + dim_pair]);
    
    // Apply rotation to Q
    float q0 = __half2float(q[head * head_dim + dim_pair * 2]);
    float q1 = __half2float(q[head * head_dim + dim_pair * 2 + 1]);
    float q_rot0 = q0 * cos_val - q1 * sin_val;
    float q_rot1 = q0 * sin_val + q1 * cos_val;
    q[head * head_dim + dim_pair * 2] = __float2half(q_rot0);
    q[head * head_dim + dim_pair * 2 + 1] = __float2half(q_rot1);
    
    // Apply rotation to K
    float k0 = __half2float(k[head * head_dim + dim_pair * 2]);
    float k1 = __half2float(k[head * head_dim + dim_pair * 2 + 1]);
    float k_rot0 = k0 * cos_val - k1 * sin_val;
    float k_rot1 = k0 * sin_val + k1 * cos_val;
    k[head * head_dim + dim_pair * 2] = __float2half(k_rot0);
    k[head * head_dim + dim_pair * 2 + 1] = __float2half(k_rot1);
}

void rope_kernel(
    half* q,
    half* k,
    const half* cos_sin_table,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    uint32_t pos,
    cudaStream_t stream
) {
    uint32_t total_elements = n_heads * head_dim;
    dim3 block(256);
    dim3 grid((total_elements + block.x - 1) / block.x);
    
    // Split cos_sin_table into cos and sin
    const half* cos_table = cos_sin_table;
    const half* sin_table = cos_sin_table + seq_len * head_dim;
    
    rope_kernel_impl<<<grid, block, 0, stream>>>(
        q, k, cos_table, sin_table, n_heads, head_dim, seq_len, pos
    );
    CUDA_CHECK(cudaGetLastError());
}

// Causal mask kernel
__global__ void causal_mask_kernel_impl(
    half* scores,
    uint32_t seq_len,
    uint32_t pos,
    float mask_value
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;
    
    // Mask future positions
    if (idx > pos) {
        scores[idx] = __float2half(mask_value);
    }
}

void causal_mask_kernel(
    half* scores,
    uint32_t seq_len,
    uint32_t pos,
    float mask_value,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((seq_len + block.x - 1) / block.x);
    
    causal_mask_kernel_impl<<<grid, block, 0, stream>>>(
        scores, seq_len, pos, mask_value
    );
    CUDA_CHECK(cudaGetLastError());
}

// Stable softmax kernel - per-row softmax
__global__ void softmax_kernel_impl(
    half* output,
    const half* input,
    uint32_t n_elements
) {
    // This kernel processes a single row of n_elements
    // Each thread processes one element
    
    __shared__ float sdata[256];
    
    uint32_t tid = threadIdx.x;
    uint32_t idx = tid;
    
    // Find max - use reduction instead of atomic
    if (idx < n_elements) {
        float val = __half2float(input[idx]);
        sdata[tid] = val;
    } else {
        sdata[tid] = -1e30f;
    }
    __syncthreads();
    
    // Reduction to find max
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] > sdata[tid]) {
                sdata[tid] = sdata[tid + s];
            }
        }
        __syncthreads();
    }
    
    float max_val = sdata[0];
    
    // Compute exp and sum
    float exp_val = 0.0f;
    if (idx < n_elements) {
        float val = __half2float(input[idx]);
        exp_val = expf(val - max_val);
        output[idx] = __float2half(exp_val);
    }
    __syncthreads();
    
    // Sum reduction
    sdata[tid] = (idx < n_elements) ? exp_val : 0.0f;
    __syncthreads();
    
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    float sum_exp = sdata[0];
    
    // Normalize
    if (idx < n_elements) {
        float val = __half2float(output[idx]);
        output[idx] = __float2half(val / sum_exp);
    }
}

void softmax_kernel(
    half* output,
    const half* input,
    uint32_t n_elements,
    cudaStream_t stream
) {
    // Single block for small sequences (typical for single-token inference)
    dim3 block(256);
    dim3 grid(1);
    
    softmax_kernel_impl<<<grid, block, 0, stream>>>(
        output, input, n_elements
    );
    CUDA_CHECK(cudaGetLastError());
}

// SwiGLU activation kernel
__global__ void swiglu_kernel_impl(
    half* output,
    const half* gate,
    const half* up,
    uint32_t n_elements
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    float gate_val = __half2float(gate[idx]);
    float up_val = __half2float(up[idx]);
    
    // Swish activation: x * sigmoid(x)
    float sigmoid_gate = 1.0f / (1.0f + expf(-gate_val));
    float swish = gate_val * sigmoid_gate;
    
    // SwiGLU: swish(gate) * up
    output[idx] = __float2half(swish * up_val);
}

void swiglu_kernel(
    half* output,
    const half* gate,
    const half* up,
    uint32_t n_elements,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((n_elements + block.x - 1) / block.x);
    
    swiglu_kernel_impl<<<grid, block, 0, stream>>>(
        output, gate, up, n_elements
    );
    CUDA_CHECK(cudaGetLastError());
}

// cuBLAS handle creation
cublasHandle_t create_cublas_handle() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
    return handle;
}

// FP16 GEMM wrapper
void gemm_fp16(
    cublasHandle_t handle,
    bool trans_a, bool trans_b,
    int m, int n, int k,
    const half* A, int lda,
    const half* B, int ldb,
    half* C, int ldc,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        op_a, op_b,
        m, n, k,
        &alpha,
        A, CUDA_R_16F, lda,
        B, CUDA_R_16F, ldb,
        &beta,
        C, CUDA_R_16F, ldc,
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT
    ));
}

// Batched GEMM for attention
void batched_gemm_fp16(
    cublasHandle_t handle,
    int m, int n, int k,
    const half* A, int lda, int stride_a,
    const half* B, int ldb, int stride_b,
    half* C, int ldc, int stride_c,
    int batch_count,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_T,
        m, n, k,
        &alpha,
        A, CUDA_R_16F, lda, stride_a,
        B, CUDA_R_16F, ldb, stride_b,
        &beta,
        C, CUDA_R_16F, ldc, stride_c,
        batch_count,
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT
    ));
}

// Precompute RoPE tables
__global__ void precompute_rope_tables_impl(
    half* cos_table,
    half* sin_table,
    uint32_t max_seq_len,
    uint32_t head_dim,
    float freq_base
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = max_seq_len * head_dim;
    if (idx >= total) return;
    
    uint32_t pos = idx / head_dim;
    uint32_t dim = idx % head_dim;
    
    // Compute frequency
    float freq = 1.0f / powf(freq_base, 2.0f * dim / head_dim);
    float angle = pos * freq;
    
    cos_table[idx] = __float2half(cosf(angle));
    sin_table[idx] = __float2half(sinf(angle));
}

void precompute_rope_tables(
    half* cos_table,
    half* sin_table,
    uint32_t max_seq_len,
    uint32_t head_dim,
    float freq_base,
    cudaStream_t stream
) {
    uint32_t total = max_seq_len * head_dim;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);
    
    precompute_rope_tables_impl<<<grid, block, 0, stream>>>(
        cos_table, sin_table, max_seq_len, head_dim, freq_base
    );
    CUDA_CHECK(cudaGetLastError());
}

