#ifndef MODEL_LOADER_H
#define MODEL_LOADER_H

#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <memory>

// GGUF data types
enum class GGUFType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 4,
    Q5_1 = 5,
    Q8_0 = 6,
    Q8_1 = 7,
    Q2_K = 8,
    Q3_K = 9,
    Q4_K = 10,
    Q5_K = 11,
    Q6_K = 12,
    Q8_K = 13,
    I8 = 14,
    I16 = 15,
    I32 = 16,
    COUNT = 17
};

// Tensor information
struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape;
    GGUFType dtype;
    uint64_t file_offset;
    uint64_t size_bytes;
    
    TensorInfo() : dtype(GGUFType::F32), file_offset(0), size_bytes(0) {}
};

// Model hyperparameters
struct ModelHyperparams {
    uint32_t n_vocab = 32000;
    uint32_t n_embd = 4096;      // d_model
    uint32_t n_mult = 0;
    uint32_t n_head = 32;
    uint32_t n_head_kv = 32;
    uint32_t n_layer = 32;
    uint32_t n_rot = 128;        // head_dim for RoPE
    uint32_t n_ff = 0;           // intermediate_dim for MLP
    float f_norm_eps = 1e-6f;
    float f_norm_rms_eps = 1e-6f;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    uint32_t n_ctx = 2048;       // max_seq_len
    uint32_t n_embd_head_k = 128;
    uint32_t n_embd_head_v = 128;
    uint32_t n_gqa = 1;          // group query attention
    uint32_t n_text_ctx = 2048;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    
    // LLaMA-specific
    uint32_t f_rope_freq_base = 0;
    bool f_rope_scaling_type = false;
    float f_rope_scaling_factor = 1.0f;
};

// GGUF model loader
class GGUFModelLoader {
public:
    GGUFModelLoader();
    ~GGUFModelLoader();
    
    // Load GGUF model file
    bool load(const std::string& model_path);
    
    // Get hyperparameters
    const ModelHyperparams& get_hyperparams() const { return hyperparams_; }
    
    // Get tensor information
    const std::map<std::string, TensorInfo>& get_tensors() const { return tensors_; }
    const TensorInfo* get_tensor(const std::string& name) const;
    
    // Read tensor data from file
    bool read_tensor_data(const std::string& tensor_name, void* buffer, size_t buffer_size) const;
    
    // Get file handle for memory mapping
    int get_file_handle() const { return file_handle_; }
    
    // Get file size
    size_t get_file_size() const { return file_size_; }

private:
    bool parse_header();
    bool parse_kv_section();
    bool parse_tensor_section();
    uint64_t read_u64();
    uint32_t read_u32();
    uint16_t read_u16();
    uint8_t read_u8();
    float read_f32();
    double read_f64();
    std::string read_string();
    void skip_bytes(size_t n);
    
    int file_handle_;
    size_t file_size_;
    size_t file_offset_;
    void* mmap_addr_;
    size_t mmap_size_;
    
    ModelHyperparams hyperparams_;
    std::map<std::string, TensorInfo> tensors_;
    
    // GGUF metadata
    uint32_t version_;
    uint64_t n_kv_;
    uint64_t n_tensors_;
};

#endif // MODEL_LOADER_H

