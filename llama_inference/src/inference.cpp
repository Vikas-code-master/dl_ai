#include "inference.h"
#include "kernels.h"
#include <algorithm>
#include <random>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

LlamaInference::LlamaInference() : current_position_(0) {
}

LlamaInference::~LlamaInference() {
}

bool LlamaInference::load(const std::string& model_path, const std::string& tokenizer_path, uint32_t max_seq_len) {
    // Load model
    model_ = std::make_unique<LlamaModel>();
    if (!model_->load(model_path, max_seq_len)) {
        return false;
    }
    
    // Load tokenizer
    tokenizer_ = create_tokenizer(tokenizer_path);
    if (!tokenizer_) {
        return false;
    }
    
    // Allocate temporary buffers
    const ModelHyperparams& hp = model_->get_hyperparams();
    uint32_t d_model = hp.n_embd;
    uint32_t n_heads = hp.n_head;
    uint32_t head_dim = hp.n_embd_head_k;
    uint32_t intermediate_dim = hp.n_ff;
    
    // QKV buffer: [3, n_heads, head_dim]
    size_t qkv_size = 3 * n_heads * head_dim * sizeof(half);
    temp_qkv_.allocate(qkv_size);
    temp_q_.allocate(n_heads * head_dim * sizeof(half));
    temp_k_.allocate(n_heads * head_dim * sizeof(half));
    temp_v_.allocate(n_heads * head_dim * sizeof(half));
    
    // Attention scores: [n_heads, seq_len]
    size_t scores_size = n_heads * model_->get_max_seq_len() * sizeof(half);
    temp_scores_.allocate(scores_size);
    temp_attn_out_.allocate(n_heads * head_dim * sizeof(half));
    
    // MLP buffers
    temp_mlp_gate_.allocate(intermediate_dim * sizeof(half));
    temp_mlp_up_.allocate(intermediate_dim * sizeof(half));
    temp_mlp_out_.allocate(intermediate_dim * sizeof(half));
    
    // Logits buffer
    temp_logits_.allocate(hp.n_vocab * sizeof(half));
    
    return true;
}

bool LlamaInference::forward_step(uint32_t token_id, uint32_t position, half* logits_out) {
    const ModelHyperparams& hp = model_->get_hyperparams();
    uint32_t d_model = hp.n_embd;
    
    // Get embedding
    half* x = static_cast<half*>(model_->get_activation_buffer().data);
    const half* embedding = static_cast<const half*>(model_->get_token_embedding().data);
    
    // Copy embedding for this token
    CUDA_CHECK(cudaMemcpy(x, embedding + token_id * d_model, d_model * sizeof(half), cudaMemcpyDeviceToDevice));
    
    // Forward through all layers
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (!forward_layer(i, x, position)) {
            return false;
        }
    }
    
    // Final RMSNorm
    const half* norm_scale = static_cast<const half*>(model_->get_norm().data);
    rmsnorm_kernel(
        x, x, norm_scale,
        d_model, d_model,
        hp.f_norm_rms_eps,
        nullptr
    );
    
    // Project to logits
    const half* output_weight = static_cast<const half*>(model_->get_output_weight().data);
    gemm_fp16(
        model_->get_cublas_handle(),
        false, false,
        hp.n_vocab, 1, d_model,
        output_weight, d_model,
        x, d_model,
        logits_out, hp.n_vocab,
        1.0f, 0.0f,
        nullptr
    );
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return true;
}

bool LlamaInference::forward_layer(uint32_t layer_idx, half* x, uint32_t position) {
    const ModelHyperparams& hp = model_->get_hyperparams();
    const LayerWeights& layer = model_->get_layers()[layer_idx];
    
    uint32_t d_model = hp.n_embd;
    uint32_t n_heads = hp.n_head;
    uint32_t head_dim = hp.n_embd_head_k;
    uint32_t intermediate_dim = hp.n_ff;
    
    // Attention block
    {
        // RMSNorm
        half* x_norm = static_cast<half*>(temp_qkv_.data); // Reuse buffer
        const half* attn_norm = static_cast<const half*>(layer.attn_norm.data);
        rmsnorm_kernel(
            x_norm, x, attn_norm,
            d_model, d_model,
            hp.f_norm_rms_eps,
            nullptr
        );
        
        // QKV projection
        const half* wqkv = static_cast<const half*>(layer.wqkv.data);
        gemm_fp16(
            model_->get_cublas_handle(),
            false, false,
            3 * n_heads * head_dim, 1, d_model,
            wqkv, 3 * n_heads * head_dim,
            x_norm, d_model,
            static_cast<half*>(temp_qkv_.data), 3 * n_heads * head_dim,
            1.0f, 0.0f,
            nullptr
        );
        
        // Split QKV
        half* qkv = static_cast<half*>(temp_qkv_.data);
        half* q = static_cast<half*>(temp_q_.data);
        half* k = static_cast<half*>(temp_k_.data);
        half* v = static_cast<half*>(temp_v_.data);
        
        CUDA_CHECK(cudaMemcpy(q, qkv, n_heads * head_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(k, qkv + n_heads * head_dim, n_heads * head_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(v, qkv + 2 * n_heads * head_dim, n_heads * head_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        
        // Apply RoPE
        const half* rope_cos = static_cast<const half*>(model_->get_rope_cos().data);
        const half* rope_sin = static_cast<const half*>(model_->get_rope_sin().data);
        // Combine cos/sin for kernel
        GPUBuffer rope_combined;
        rope_combined.allocate(model_->get_max_seq_len() * head_dim * 2 * sizeof(half));
        CUDA_CHECK(cudaMemcpy(rope_combined.data, rope_cos, model_->get_max_seq_len() * head_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(static_cast<half*>(rope_combined.data) + model_->get_max_seq_len() * head_dim, rope_sin, model_->get_max_seq_len() * head_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        
        rope_kernel(
            q, k,
            static_cast<half*>(rope_combined.data),
            n_heads, head_dim,
            model_->get_max_seq_len(),
            position,
            nullptr
        );
        
        // Append to KV cache
        // KV cache layout: [n_heads, max_seq_len, head_dim] (per-head contiguous)
        GPUBuffer* k_cache = model_->get_k_cache(layer_idx);
        GPUBuffer* v_cache = model_->get_v_cache(layer_idx);
        
        // Store K and V for each head at the current position
        for (uint32_t head = 0; head < n_heads; ++head) {
            size_t offset = head * model_->get_max_seq_len() * head_dim + position * head_dim;
            cudaError_t err1 = cudaMemcpy(
                static_cast<half*>(k_cache->data) + offset,
                k + head * head_dim,
                head_dim * sizeof(half),
                cudaMemcpyDeviceToDevice
            );
            if (err1 != cudaSuccess) return false;
            
            cudaError_t err2 = cudaMemcpy(
                static_cast<half*>(v_cache->data) + offset,
                v + head * head_dim,
                head_dim * sizeof(half),
                cudaMemcpyDeviceToDevice
            );
            if (err2 != cudaSuccess) return false;
        }
        
        // Attention: Q @ K^T / sqrt(head_dim)
        
        half* scores = static_cast<half*>(temp_scores_.data);
        const half* k_past = static_cast<const half*>(k_cache->data);
        
        // Compute attention scores per head
        // Q shape: [n_heads, head_dim], K shape: [position+1, n_heads, head_dim]
        // Output: [n_heads, position+1]
        for (uint32_t head = 0; head < n_heads; ++head) {
            // Q for this head: [1, head_dim]
            const half* q_head = q + head * head_dim;
            // K for this head across all positions: [position+1, head_dim]
            const half* k_head = k_past + head * head_dim * model_->get_max_seq_len();
            
            gemm_fp16(
                model_->get_cublas_handle(),
                false, true,
                1, position + 1, head_dim,
                q_head, head_dim,
                k_head, head_dim,
                scores + head * (position + 1), position + 1,
                1.0f / sqrtf(static_cast<float>(head_dim)), 0.0f,
                nullptr
            );
        }
        
        // Causal mask: mask future positions (already handled by position limit, but ensure)
        // Softmax per head
        for (uint32_t head = 0; head < n_heads; ++head) {
            softmax_kernel(
                scores + head * (position + 1),
                scores + head * (position + 1),
                position + 1,
                nullptr
            );
        }
        
        // Attention output: scores @ V
        // scores: [n_heads, position+1], V: [position+1, n_heads, head_dim]
        // Output: [n_heads, head_dim]
        half* attn_out = static_cast<half*>(temp_attn_out_.data);
        const half* v_past = static_cast<const half*>(v_cache->data);
        
        for (uint32_t head = 0; head < n_heads; ++head) {
            // V for this head: [position+1, head_dim]
            const half* v_head = v_past + head * head_dim * model_->get_max_seq_len();
            // Scores for this head: [position+1]
            const half* scores_head = scores + head * (position + 1);
            
            gemm_fp16(
                model_->get_cublas_handle(),
                false, false,
                head_dim, 1, position + 1,
                v_head, head_dim,
                scores_head, position + 1,
                attn_out + head * head_dim, head_dim,
                1.0f, 0.0f,
                nullptr
            );
        }
        
        // Project attention output
        const half* wo = static_cast<const half*>(layer.wo.data);
        half* attn_proj = static_cast<half*>(temp_qkv_.data); // Reuse
        gemm_fp16(
            model_->get_cublas_handle(),
            false, false,
            d_model, 1, n_heads * head_dim,
            wo, d_model,
            attn_out, n_heads * head_dim,
            attn_proj, d_model,
            1.0f, 0.0f,
            nullptr
        );
        
        // Residual connection: x = x + attn_proj
        // Use simple element-wise addition kernel (or cuBLAS axpy)
        // For now, use host-side addition (inefficient but correct)
        std::vector<half> x_host(d_model);
        std::vector<half> attn_proj_host(d_model);
        CUDA_CHECK(cudaMemcpy(x_host.data(), x, d_model * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(attn_proj_host.data(), attn_proj, d_model * sizeof(half), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < d_model; ++i) {
            x_host[i] = __hadd(x_host[i], attn_proj_host[i]);
        }
        CUDA_CHECK(cudaMemcpy(x, x_host.data(), d_model * sizeof(half), cudaMemcpyHostToDevice));
    }
    
    // MLP block
    {
        // RMSNorm
        half* mlp_norm = static_cast<half*>(temp_mlp_gate_.data); // Reuse
        const half* ffn_norm = static_cast<const half*>(layer.ffn_norm.data);
        rmsnorm_kernel(
            mlp_norm, x, ffn_norm,
            d_model, d_model,
            hp.f_norm_rms_eps,
            nullptr
        );
        
        // MLP: gate and up projections
        const half* w1 = static_cast<const half*>(layer.w1.data);
        const half* w3 = static_cast<const half*>(layer.w3.data);
        half* gate = static_cast<half*>(temp_mlp_gate_.data);
        half* up = static_cast<half*>(temp_mlp_up_.data);
        
        gemm_fp16(
            model_->get_cublas_handle(),
            false, false,
            intermediate_dim, 1, d_model,
            w1, intermediate_dim,
            mlp_norm, d_model,
            gate, intermediate_dim,
            1.0f, 0.0f,
            nullptr
        );
        
        gemm_fp16(
            model_->get_cublas_handle(),
            false, false,
            intermediate_dim, 1, d_model,
            w3, intermediate_dim,
            mlp_norm, d_model,
            up, intermediate_dim,
            1.0f, 0.0f,
            nullptr
        );
        
        // SwiGLU
        half* mlp_intermediate = static_cast<half*>(temp_mlp_out_.data);
        swiglu_kernel(mlp_intermediate, gate, up, intermediate_dim, nullptr);
        
        // MLP output projection
        const half* w2 = static_cast<const half*>(layer.w2.data);
        half* mlp_out = static_cast<half*>(temp_mlp_gate_.data); // Reuse
        gemm_fp16(
            model_->get_cublas_handle(),
            false, false,
            d_model, 1, intermediate_dim,
            w2, d_model,
            mlp_intermediate, intermediate_dim,
            mlp_out, d_model,
            1.0f, 0.0f,
            nullptr
        );
        
        // Residual connection
        std::vector<half> x_host(d_model);
        std::vector<half> mlp_out_host(d_model);
        CUDA_CHECK(cudaMemcpy(x_host.data(), x, d_model * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mlp_out_host.data(), mlp_out, d_model * sizeof(half), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < d_model; ++i) {
            x_host[i] = __hadd(x_host[i], mlp_out_host[i]);
        }
        CUDA_CHECK(cudaMemcpy(x, x_host.data(), d_model * sizeof(half), cudaMemcpyHostToDevice));
    }
    
    return true;
}

std::string LlamaInference::generate(const std::string& prompt, const SamplingParams& params, uint32_t max_tokens) {
    // Encode prompt
    std::vector<uint32_t> tokens = tokenizer_->encode(prompt);
    
    // Prefill: process all prompt tokens
    half* logits = static_cast<half*>(temp_logits_.data);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!forward_step(tokens[i], i, logits)) {
            return "";
        }
        current_position_ = i + 1;
    }
    
    // Generate tokens
    std::vector<uint32_t> generated_tokens;
    for (uint32_t i = 0; i < max_tokens; ++i) {
        // Sample next token
        uint32_t next_token = sample_token(logits, params);
        generated_tokens.push_back(next_token);
        
        // Check for EOS
        if (next_token == tokenizer_->eos_token_id()) {
            break;
        }
        
        // Forward step with new token
        if (!forward_step(next_token, current_position_, logits)) {
            break;
        }
        current_position_++;
    }
    
    // Decode
    return tokenizer_->decode(generated_tokens);
}

uint32_t LlamaInference::sample_token(const half* logits, const SamplingParams& params) {
    if (params.greedy) {
        return greedy_sample(logits);
    } else if (params.temperature > 0.0f) {
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            return top_p_sample(logits, params.top_p);
        } else if (params.top_k > 0) {
            return top_k_sample(logits, params.top_k);
        } else {
            return greedy_sample(logits);
        }
    } else {
        return greedy_sample(logits);
    }
}

uint32_t LlamaInference::greedy_sample(const half* logits) {
    const ModelHyperparams& hp = model_->get_hyperparams();
    std::vector<half> logits_half(hp.n_vocab);
    CUDA_CHECK(cudaMemcpy(logits_half.data(), logits, hp.n_vocab * sizeof(half), cudaMemcpyDeviceToHost));
    
    uint32_t max_idx = 0;
    float max_val = __half2float(logits_half[0]);
    for (uint32_t i = 1; i < hp.n_vocab; ++i) {
        float val = __half2float(logits_half[i]);
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    return max_idx;
}

uint32_t LlamaInference::top_k_sample(const half* logits, uint32_t k) {
    const ModelHyperparams& hp = model_->get_hyperparams();
    std::vector<half> logits_half(hp.n_vocab);
    CUDA_CHECK(cudaMemcpy(logits_half.data(), logits, hp.n_vocab * sizeof(half), cudaMemcpyDeviceToHost));
    
    // Get top-k indices
    std::vector<std::pair<float, uint32_t>> logits_with_idx;
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        logits_with_idx.push_back({__half2float(logits_half[i]), i});
    }
    std::partial_sort(logits_with_idx.begin(), logits_with_idx.begin() + k, logits_with_idx.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // Sample from top-k
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, k - 1);
    return logits_with_idx[dis(gen)].second;
}

uint32_t LlamaInference::top_p_sample(const half* logits, float p) {
    const ModelHyperparams& hp = model_->get_hyperparams();
    std::vector<half> logits_half(hp.n_vocab);
    CUDA_CHECK(cudaMemcpy(logits_half.data(), logits, hp.n_vocab * sizeof(half), cudaMemcpyDeviceToHost));
    
    // Convert to float
    std::vector<float> logits_host(hp.n_vocab);
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        logits_host[i] = __half2float(logits_half[i]);
    }
    
    // Softmax
    float max_logit = *std::max_element(logits_host.begin(), logits_host.end());
    float sum_exp = 0.0f;
    std::vector<float> probs(hp.n_vocab);
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        probs[i] = expf(logits_host[i] - max_logit);
        sum_exp += probs[i];
    }
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        probs[i] /= sum_exp;
    }
    
    // Sort by probability
    std::vector<std::pair<float, uint32_t>> probs_with_idx;
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        probs_with_idx.push_back({probs[i], i});
    }
    std::sort(probs_with_idx.begin(), probs_with_idx.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // Cumulative probability
    float cum_prob = 0.0f;
    uint32_t n = 0;
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        cum_prob += probs_with_idx[i].first;
        n++;
        if (cum_prob >= p) break;
    }
    
    // Sample from top-p set
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, cum_prob);
    float r = dis(gen);
    cum_prob = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        cum_prob += probs_with_idx[i].first;
        if (r <= cum_prob) {
            return probs_with_idx[i].second;
        }
    }
    return probs_with_idx[0].second;
}

void LlamaInference::reset_kv_cache() {
    current_position_ = 0;
    // Clear KV cache (set to zero)
    const ModelHyperparams& hp = model_->get_hyperparams();
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        GPUBuffer* k_cache = model_->get_k_cache(i);
        GPUBuffer* v_cache = model_->get_v_cache(i);
        CUDA_CHECK(cudaMemset(k_cache->data, 0, k_cache->size_bytes));
        CUDA_CHECK(cudaMemset(v_cache->data, 0, v_cache->size_bytes));
    }
}

std::vector<float> LlamaInference::get_logits(uint32_t token_id, uint32_t position) {
    half* logits = static_cast<half*>(temp_logits_.data);
    if (!forward_step(token_id, position, logits)) {
        return {};
    }
    
    const ModelHyperparams& hp = model_->get_hyperparams();
    std::vector<half> logits_half(hp.n_vocab);
    CUDA_CHECK(cudaMemcpy(logits_half.data(), logits, hp.n_vocab * sizeof(half), cudaMemcpyDeviceToHost));
    
    // Convert half to float
    std::vector<float> logits_host(hp.n_vocab);
    for (uint32_t i = 0; i < hp.n_vocab; ++i) {
        logits_host[i] = __half2float(logits_half[i]);
    }
    
    return logits_host;
}

