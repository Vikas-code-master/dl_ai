#ifndef LLAMA_MODEL_H
#define LLAMA_MODEL_H

#include "model_loader.h"
#include "kernels.h"
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <string>

// GPU buffer wrapper
struct GPUBuffer {
    void* data;
    size_t size_bytes;
    
    GPUBuffer() : data(nullptr), size_bytes(0) {}
    ~GPUBuffer() {
        if (data) {
            cudaFree(data);
        }
    }
    
    bool allocate(size_t bytes) {
        if (data) cudaFree(data);
        cudaError_t err = cudaMalloc(&data, bytes);
        if (err != cudaSuccess) return false;
        size_bytes = bytes;
        return true;
    }
};

// Transformer layer weights
struct LayerWeights {
    // Attention
    GPUBuffer attn_norm;          // RMSNorm scale [d_model]
    GPUBuffer wqkv;                // Combined QKV [d_model, 3 * n_heads * head_dim]
    GPUBuffer wo;                  // Attention output [n_heads * head_dim, d_model]
    
    // MLP
    GPUBuffer ffn_norm;            // RMSNorm scale [d_model]
    GPUBuffer w1;                  // MLP gate [d_model, intermediate_dim]
    GPUBuffer w2;                  // MLP output [intermediate_dim, d_model]
    GPUBuffer w3;                  // MLP up [d_model, intermediate_dim]
};

// LLaMA model
class LlamaModel {
public:
    LlamaModel();
    ~LlamaModel();
    
    // Load model from GGUF file
    bool load(const std::string& model_path, uint32_t max_seq_len = 2048);
    
    // Get hyperparameters
    const ModelHyperparams& get_hyperparams() const { return hyperparams_; }
    
    // Get GPU buffers
    const GPUBuffer& get_token_embedding() const { return token_embedding_; }
    const GPUBuffer& get_output_weight() const { return output_weight_; }
    const GPUBuffer& get_norm() const { return norm_; }
    const std::vector<LayerWeights>& get_layers() const { return layers_; }
    
    // KV cache management
    GPUBuffer* get_k_cache(uint32_t layer_idx) { return &kv_cache_[layer_idx * 2]; }
    GPUBuffer* get_v_cache(uint32_t layer_idx) { return &kv_cache_[layer_idx * 2 + 1]; }
    
    // RoPE tables
    const GPUBuffer& get_rope_cos() const { return rope_cos_; }
    const GPUBuffer& get_rope_sin() const { return rope_sin_; }
    
    // Activation buffer
    GPUBuffer& get_activation_buffer() { return activation_buffer_; }
    
    // cuBLAS handle
    cublasHandle_t get_cublas_handle() const { return cublas_handle_; }
    
    uint32_t get_max_seq_len() const { return max_seq_len_; }

private:
    bool load_weights();
    bool allocate_kv_cache();
    bool precompute_rope_tables();
    
    std::unique_ptr<GGUFModelLoader> loader_;
    ModelHyperparams hyperparams_;
    uint32_t max_seq_len_;
    
    // Model weights
    GPUBuffer token_embedding_;    // [vocab_size, d_model]
    GPUBuffer output_weight_;      // [vocab_size, d_model] or [d_model, vocab_size]
    GPUBuffer norm_;               // Final RMSNorm [d_model]
    std::vector<LayerWeights> layers_;
    
    // KV cache: [layer][K/V][max_seq_len, n_heads, head_dim]
    std::vector<GPUBuffer> kv_cache_;
    
    // RoPE tables
    GPUBuffer rope_cos_;           // [max_seq_len, head_dim]
    GPUBuffer rope_sin_;           // [max_seq_len, head_dim]
    
    // Activation buffer (reused across layers)
    GPUBuffer activation_buffer_;  // [d_model]
    
    // cuBLAS handle
    cublasHandle_t cublas_handle_;
    
    // Helper: upload tensor to GPU
    bool upload_tensor(const std::string& tensor_name, GPUBuffer& buffer, bool transpose = false);
};

#endif // LLAMA_MODEL_H

