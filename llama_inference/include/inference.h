#ifndef INFERENCE_H
#define INFERENCE_H

#include "llama_model.h"
#include "tokenizer.h"
#include <vector>
#include <string>
#include <memory>

// Sampling parameters
struct SamplingParams {
    float temperature = 0.7f;
    uint32_t top_k = 50;
    float top_p = 0.9f;
    bool greedy = false;
};

// Inference engine
class LlamaInference {
public:
    LlamaInference();
    ~LlamaInference();
    
    // Load model and tokenizer
    bool load(const std::string& model_path, const std::string& tokenizer_path, uint32_t max_seq_len = 2048);
    
    // Single token forward pass
    bool forward_step(uint32_t token_id, uint32_t position, half* logits_out);
    
    // Generate text
    std::string generate(const std::string& prompt, const SamplingParams& params, uint32_t max_tokens = 512);
    
    // Get logits for a token
    std::vector<float> get_logits(uint32_t token_id, uint32_t position);
    
    // Reset KV cache
    void reset_kv_cache();

private:
    // Forward pass through one layer
    bool forward_layer(uint32_t layer_idx, half* x, uint32_t position);
    
    // Sampling functions
    uint32_t sample_token(const half* logits, const SamplingParams& params);
    uint32_t greedy_sample(const half* logits);
    uint32_t top_k_sample(const half* logits, uint32_t k);
    uint32_t top_p_sample(const half* logits, float p);
    
    std::unique_ptr<LlamaModel> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    uint32_t current_position_;
    
    // Temporary buffers
    GPUBuffer temp_qkv_;
    GPUBuffer temp_q_;
    GPUBuffer temp_k_;
    GPUBuffer temp_v_;
    GPUBuffer temp_scores_;
    GPUBuffer temp_attn_out_;
    GPUBuffer temp_mlp_gate_;
    GPUBuffer temp_mlp_up_;
    GPUBuffer temp_mlp_out_;
    GPUBuffer temp_logits_;
};

#endif // INFERENCE_H

