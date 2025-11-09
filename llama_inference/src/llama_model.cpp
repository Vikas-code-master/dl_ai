#include "llama_model.h"
#include "kernels.h"
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

LlamaModel::LlamaModel() 
    : max_seq_len_(2048), cublas_handle_(nullptr) {
    cublas_handle_ = create_cublas_handle();
}

LlamaModel::~LlamaModel() {
    if (cublas_handle_) {
        cublasDestroy(cublas_handle_);
    }
}

bool LlamaModel::load(const std::string& model_path, uint32_t max_seq_len) {
    max_seq_len_ = max_seq_len;
    
    // Load GGUF file
    loader_ = std::make_unique<GGUFModelLoader>();
    if (!loader_->load(model_path)) {
        return false;
    }
    
    hyperparams_ = loader_->get_hyperparams();
    
    // Override max_seq_len if model has different context length
    if (hyperparams_.n_ctx > 0 && hyperparams_.n_ctx < max_seq_len_) {
        max_seq_len_ = hyperparams_.n_ctx;
    }
    
    // Load weights
    if (!load_weights()) {
        return false;
    }
    
    // Allocate KV cache
    if (!allocate_kv_cache()) {
        return false;
    }
    
    // Precompute RoPE tables
    if (!precompute_rope_tables()) {
        return false;
    }
    
    // Allocate activation buffer
    size_t activation_size = hyperparams_.n_embd * sizeof(half);
    if (!activation_buffer_.allocate(activation_size)) {
        return false;
    }
    
    return true;
}

bool LlamaModel::load_weights() {
    // Load token embedding
    std::string emb_name = "tok_embeddings.weight";
    if (!upload_tensor(emb_name, token_embedding_, false)) {
        return false;
    }
    
    // Load output weight (lm_head)
    std::string output_name = "output.weight";
    if (loader_->get_tensor(output_name) == nullptr) {
        output_name = "lm_head.weight";
    }
    if (!upload_tensor(output_name, output_weight_, true)) { // Transpose for efficient GEMM
        return false;
    }
    
    // Load final norm
    std::string norm_name = "norm.weight";
    if (loader_->get_tensor(norm_name) == nullptr) {
        norm_name = "output_norm.weight";
    }
    if (!upload_tensor(norm_name, norm_, false)) {
        return false;
    }
    
    // Load layer weights
    layers_.resize(hyperparams_.n_layer);
    for (uint32_t i = 0; i < hyperparams_.n_layer; ++i) {
        LayerWeights& layer = layers_[i];
        
        // Attention norm
        std::string attn_norm_name = "layers." + std::to_string(i) + ".attention_norm.weight";
        if (loader_->get_tensor(attn_norm_name) == nullptr) {
            attn_norm_name = "layers." + std::to_string(i) + ".input_layernorm.weight";
        }
        if (!upload_tensor(attn_norm_name, layer.attn_norm, false)) {
            return false;
        }
        
        // QKV weights (try combined first, then separate)
        std::string qkv_name = "layers." + std::to_string(i) + ".attention.wqkv.weight";
        if (loader_->get_tensor(qkv_name) != nullptr) {
            if (!upload_tensor(qkv_name, layer.wqkv, true)) {
                return false;
            }
        } else {
            // Separate Q, K, V weights - need to concatenate
            // For now, return error (can implement concatenation later)
            return false;
        }
        
        // Attention output
        std::string wo_name = "layers." + std::to_string(i) + ".attention.wo.weight";
        if (!upload_tensor(wo_name, layer.wo, true)) {
            return false;
        }
        
        // FFN norm
        std::string ffn_norm_name = "layers." + std::to_string(i) + ".ffn_norm.weight";
        if (loader_->get_tensor(ffn_norm_name) == nullptr) {
            ffn_norm_name = "layers." + std::to_string(i) + ".post_attention_layernorm.weight";
        }
        if (!upload_tensor(ffn_norm_name, layer.ffn_norm, false)) {
            return false;
        }
        
        // MLP weights
        std::string w1_name = "layers." + std::to_string(i) + ".feed_forward.w1.weight";
        if (!upload_tensor(w1_name, layer.w1, true)) {
            return false;
        }
        
        std::string w2_name = "layers." + std::to_string(i) + ".feed_forward.w2.weight";
        if (!upload_tensor(w2_name, layer.w2, true)) {
            return false;
        }
        
        std::string w3_name = "layers." + std::to_string(i) + ".feed_forward.w3.weight";
        if (!upload_tensor(w3_name, layer.w3, true)) {
            return false;
        }
    }
    
    return true;
}

bool LlamaModel::upload_tensor(const std::string& tensor_name, GPUBuffer& buffer, bool transpose) {
    const TensorInfo* tensor = loader_->get_tensor(tensor_name);
    if (!tensor) {
        return false;
    }
    
    // Calculate size
    uint64_t num_elements = 1;
    for (uint64_t dim : tensor->shape) {
        num_elements *= dim;
    }
    
    size_t element_size = 0;
    switch (tensor->dtype) {
        case GGUFType::F16:
            element_size = sizeof(half);
            break;
        case GGUFType::F32:
            element_size = sizeof(float);
            break;
        default:
            return false; // Unsupported type
    }
    
    size_t size_bytes = num_elements * element_size;
    
    // Allocate host buffer
    std::vector<uint8_t> host_buffer(size_bytes);
    
    // Read from file
    if (!loader_->read_tensor_data(tensor_name, host_buffer.data(), size_bytes)) {
        return false;
    }
    
    // Convert F32 to F16 if needed
    if (tensor->dtype == GGUFType::F32) {
        std::vector<half> f16_buffer(num_elements);
        const float* f32_data = reinterpret_cast<const float*>(host_buffer.data());
        for (uint64_t i = 0; i < num_elements; ++i) {
            f16_buffer[i] = __float2half(f32_data[i]);
        }
        host_buffer.resize(num_elements * sizeof(half));
        memcpy(host_buffer.data(), f16_buffer.data(), host_buffer.size());
        size_bytes = host_buffer.size();
    }
    
    // Handle transpose if needed
    if (transpose && tensor->shape.size() == 2) {
        uint64_t rows = tensor->shape[0];
        uint64_t cols = tensor->shape[1];
        std::vector<half> transposed(num_elements);
        const half* src = reinterpret_cast<const half*>(host_buffer.data());
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < cols; ++j) {
                transposed[j * rows + i] = src[i * cols + j];
            }
        }
        memcpy(host_buffer.data(), transposed.data(), size_bytes);
    }
    
    // Allocate GPU buffer
    if (!buffer.allocate(size_bytes)) {
        return false;
    }
    
    // Upload to GPU
    cudaError_t err = cudaMemcpy(buffer.data, host_buffer.data(), size_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        return false;
    }
    
    return true;
}

bool LlamaModel::allocate_kv_cache() {
    uint32_t n_layers = hyperparams_.n_layer;
    uint32_t n_heads = hyperparams_.n_head;
    uint32_t head_dim = hyperparams_.n_embd_head_k;
    
    // Allocate K and V cache for each layer
    kv_cache_.resize(n_layers * 2);
    
    size_t cache_size = max_seq_len_ * n_heads * head_dim * sizeof(half);
    
    for (uint32_t i = 0; i < n_layers; ++i) {
        // K cache
        if (!kv_cache_[i * 2].allocate(cache_size)) {
            return false;
        }
        
        // V cache
        if (!kv_cache_[i * 2 + 1].allocate(cache_size)) {
            return false;
        }
    }
    
    return true;
}

bool LlamaModel::precompute_rope_tables() {
    uint32_t head_dim = hyperparams_.n_embd_head_k;
    float freq_base = hyperparams_.rope_freq_base;
    
    size_t table_size = max_seq_len_ * head_dim * sizeof(half);
    
    if (!rope_cos_.allocate(table_size)) {
        return false;
    }
    
    if (!rope_sin_.allocate(table_size)) {
        return false;
    }
    
    // Precompute on GPU
    // Combine cos and sin into single buffer for kernel
    GPUBuffer rope_combined;
    if (!rope_combined.allocate(table_size * 2)) {
        return false;
    }
    
    precompute_rope_tables(
        static_cast<half*>(rope_combined.data),
        static_cast<half*>(rope_combined.data) + max_seq_len_ * head_dim,
        max_seq_len_,
        head_dim,
        freq_base,
        nullptr
    );
    
    // Split into separate buffers
    cudaError_t err1 = cudaMemcpy(rope_cos_.data, rope_combined.data, table_size, cudaMemcpyDeviceToDevice);
    if (err1 != cudaSuccess) return false;
    
    cudaError_t err2 = cudaMemcpy(rope_sin_.data, static_cast<half*>(rope_combined.data) + max_seq_len_ * head_dim, table_size, cudaMemcpyDeviceToDevice);
    if (err2 != cudaSuccess) return false;
    
    return true;
}

