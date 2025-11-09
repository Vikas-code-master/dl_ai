#include "model_loader.h"
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <cstdint>

// GGUF magic constants
constexpr uint32_t GGUF_MAGIC = 0x46554747; // "GGUF"
constexpr uint32_t GGUF_VERSION = 3;

GGUFModelLoader::GGUFModelLoader() 
    : file_handle_(-1), file_size_(0), file_offset_(0), 
      mmap_addr_(MAP_FAILED), mmap_size_(0), version_(0), 
      n_kv_(0), n_tensors_(0) {
}

GGUFModelLoader::~GGUFModelLoader() {
    if (mmap_addr_ != MAP_FAILED) {
        munmap(mmap_addr_, mmap_size_);
    }
    if (file_handle_ >= 0) {
        close(file_handle_);
    }
}

bool GGUFModelLoader::load(const std::string& model_path) {
    // Open file
    file_handle_ = open(model_path.c_str(), O_RDONLY);
    if (file_handle_ < 0) {
        return false;
    }
    
    // Get file size
    struct stat st;
    if (fstat(file_handle_, &st) < 0) {
        close(file_handle_);
        file_handle_ = -1;
        return false;
    }
    file_size_ = st.st_size;
    
    // Memory map the file
    mmap_size_ = file_size_;
    mmap_addr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, file_handle_, 0);
    if (mmap_addr_ == MAP_FAILED) {
        close(file_handle_);
        file_handle_ = -1;
        return false;
    }
    
    file_offset_ = 0;
    
    // Parse header
    if (!parse_header()) {
        return false;
    }
    
    // Parse KV section
    if (!parse_kv_section()) {
        return false;
    }
    
    // Parse tensor section
    if (!parse_tensor_section()) {
        return false;
    }
    
    return true;
}

bool GGUFModelLoader::parse_header() {
    // Read magic
    uint32_t magic = read_u32();
    if (magic != GGUF_MAGIC) {
        return false;
    }
    
    // Read version
    version_ = read_u32();
    if (version_ > GGUF_VERSION) {
        return false; // Unsupported version
    }
    
    // Read tensor count and KV count
    n_tensors_ = read_u64();
    n_kv_ = read_u64();
    
    return true;
}

bool GGUFModelLoader::parse_kv_section() {
    for (uint64_t i = 0; i < n_kv_; ++i) {
        // Read key
        std::string key = read_string();
        
        // Read value type
        uint8_t value_type = read_u8();
        
        // Read value based on type
        switch (value_type) {
            case 0x08: { // UINT8
                uint8_t val = read_u8();
                if (key == "general.architecture") {
                    // Architecture name (skip for now)
                }
                break;
            }
            case 0x09: { // INT8
                int8_t val = static_cast<int8_t>(read_u8());
                break;
            }
            case 0x0A: { // UINT16
                uint16_t val = read_u16();
                break;
            }
            case 0x0B: { // INT16
                int16_t val = static_cast<int16_t>(read_u16());
                break;
            }
            case 0x0C: { // UINT32
                uint32_t val = read_u32();
                if (key == "llama.context_length") {
                    hyperparams_.n_ctx = val;
                } else if (key == "llama.embedding_length") {
                    hyperparams_.n_embd = val;
                } else if (key == "llama.block_count") {
                    hyperparams_.n_layer = val;
                } else if (key == "llama.attention.head_count") {
                    hyperparams_.n_head = val;
                } else if (key == "llama.attention.head_count_kv") {
                    hyperparams_.n_head_kv = val;
                } else if (key == "llama.rope.dimension_count") {
                    hyperparams_.n_rot = val;
                } else if (key == "llama.feed_forward_length") {
                    hyperparams_.n_ff = val;
                } else if (key == "llama.vocab_size") {
                    hyperparams_.n_vocab = val;
                }
                break;
            }
            case 0x0D: { // INT32
                int32_t val = static_cast<int32_t>(read_u32());
                break;
            }
            case 0x0E: { // UINT64
                uint64_t val = read_u64();
                break;
            }
            case 0x0F: { // INT64
                int64_t val = static_cast<int64_t>(read_u64());
                break;
            }
            case 0x10: { // FLOAT32
                float val = read_f32();
                if (key == "llama.attention.layer_norm_rms_epsilon") {
                    hyperparams_.f_norm_rms_eps = val;
                } else if (key == "llama.rope.freq_base") {
                    hyperparams_.rope_freq_base = val;
                } else if (key == "llama.rope.scale_linear") {
                    hyperparams_.rope_freq_scale = val;
                }
                break;
            }
            case 0x11: { // FLOAT64
                double val = read_f64();
                break;
            }
            case 0x12: { // BOOL
                bool val = read_u8() != 0;
                break;
            }
            case 0x13: { // STRING
                std::string val = read_string();
                break;
            }
            case 0x14: { // ARRAY
                uint8_t array_type = read_u8();
                uint64_t array_len = read_u64();
                // Skip array data for now
                for (uint64_t j = 0; j < array_len; ++j) {
                    switch (array_type) {
                        case 0x08: skip_bytes(1); break;
                        case 0x09: skip_bytes(1); break;
                        case 0x0A: skip_bytes(2); break;
                        case 0x0B: skip_bytes(2); break;
                        case 0x0C: skip_bytes(4); break;
                        case 0x0D: skip_bytes(4); break;
                        case 0x0E: skip_bytes(8); break;
                        case 0x0F: skip_bytes(8); break;
                        case 0x10: skip_bytes(4); break;
                        case 0x11: skip_bytes(8); break;
                        case 0x12: skip_bytes(1); break;
                        case 0x13: {
                            std::string s = read_string();
                            break;
                        }
                        default:
                            return false;
                    }
                }
                break;
            }
            default:
                return false;
        }
    }
    
    // Set derived parameters
    if (hyperparams_.n_ff == 0) {
        // Default: 4 * n_embd for LLaMA
        hyperparams_.n_ff = hyperparams_.n_embd * 4;
    }
    if (hyperparams_.n_embd_head_k == 0) {
        hyperparams_.n_embd_head_k = hyperparams_.n_embd / hyperparams_.n_head;
    }
    if (hyperparams_.n_embd_head_v == 0) {
        hyperparams_.n_embd_head_v = hyperparams_.n_embd / hyperparams_.n_head;
    }
    
    return true;
}

bool GGUFModelLoader::parse_tensor_section() {
    for (uint64_t i = 0; i < n_tensors_; ++i) {
        TensorInfo tensor;
        
        // Read tensor name
        tensor.name = read_string();
        
        // Read dimensions
        uint32_t n_dims = read_u32();
        tensor.shape.resize(n_dims);
        for (uint32_t j = 0; j < n_dims; ++j) {
            tensor.shape[j] = read_u64();
        }
        
        // Read type
        uint32_t type_id = read_u32();
        tensor.dtype = static_cast<GGUFType>(type_id);
        
        // Read offset
        tensor.file_offset = read_u64();
        
        // Calculate size
        uint64_t element_size = 0;
        switch (tensor.dtype) {
            case GGUFType::F32: element_size = 4; break;
            case GGUFType::F16: element_size = 2; break;
            case GGUFType::Q4_0: 
            case GGUFType::Q4_1:
            case GGUFType::Q5_0:
            case GGUFType::Q5_1:
            case GGUFType::Q8_0:
            case GGUFType::Q2_K:
            case GGUFType::Q3_K:
            case GGUFType::Q4_K:
            case GGUFType::Q5_K:
            case GGUFType::Q6_K:
            case GGUFType::Q8_K:
                // Quantized formats - size calculation is complex
                // For now, approximate
                element_size = 1;
                break;
            default:
                return false;
        }
        
        uint64_t num_elements = 1;
        for (uint64_t dim : tensor.shape) {
            num_elements *= dim;
        }
        tensor.size_bytes = num_elements * element_size;
        
        tensors_[tensor.name] = tensor;
    }
    
    return true;
}

const TensorInfo* GGUFModelLoader::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return &it->second;
}

bool GGUFModelLoader::read_tensor_data(const std::string& tensor_name, void* buffer, size_t buffer_size) const {
    const TensorInfo* tensor = get_tensor(tensor_name);
    if (!tensor) {
        return false;
    }
    
    if (buffer_size < tensor->size_bytes) {
        return false;
    }
    
    // Copy from memory-mapped file
    const uint8_t* src = static_cast<const uint8_t*>(mmap_addr_) + tensor->file_offset;
    memcpy(buffer, src, tensor->size_bytes);
    
    return true;
}

// Helper functions for reading from memory-mapped file
uint64_t GGUFModelLoader::read_u64() {
    if (file_offset_ + 8 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    uint64_t val = *reinterpret_cast<const uint64_t*>(ptr);
    file_offset_ += 8;
    return val;
}

uint32_t GGUFModelLoader::read_u32() {
    if (file_offset_ + 4 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    uint32_t val = *reinterpret_cast<const uint32_t*>(ptr);
    file_offset_ += 4;
    return val;
}

uint16_t GGUFModelLoader::read_u16() {
    if (file_offset_ + 2 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    uint16_t val = *reinterpret_cast<const uint16_t*>(ptr);
    file_offset_ += 2;
    return val;
}

uint8_t GGUFModelLoader::read_u8() {
    if (file_offset_ + 1 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    uint8_t val = *ptr;
    file_offset_ += 1;
    return val;
}

float GGUFModelLoader::read_f32() {
    if (file_offset_ + 4 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    float val = *reinterpret_cast<const float*>(ptr);
    file_offset_ += 4;
    return val;
}

double GGUFModelLoader::read_f64() {
    if (file_offset_ + 8 > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + file_offset_;
    double val = *reinterpret_cast<const double*>(ptr);
    file_offset_ += 8;
    return val;
}

std::string GGUFModelLoader::read_string() {
    uint64_t len = read_u64();
    if (file_offset_ + len > file_size_) {
        throw std::runtime_error("Read beyond file size");
    }
    const char* ptr = static_cast<const char*>(mmap_addr_) + file_offset_;
    std::string str(ptr, len);
    file_offset_ += len;
    return str;
}

void GGUFModelLoader::skip_bytes(size_t n) {
    file_offset_ += n;
    if (file_offset_ > file_size_) {
        throw std::runtime_error("Skip beyond file size");
    }
}

