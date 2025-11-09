#include "tokenizer.h"
#include <fstream>
#include <sstream>
#include <algorithm>

// Simple factory - try SentencePiece first, fallback to BPE
std::unique_ptr<Tokenizer> create_tokenizer(const std::string& tokenizer_path) {
    // Try SentencePiece first
    auto sp_tokenizer = std::make_unique<SentencePieceTokenizer>();
    if (sp_tokenizer->load(tokenizer_path)) {
        return sp_tokenizer;
    }
    
    // Fallback to BPE
    // For now, return nullptr - BPE implementation can be added later
    // In production, would implement BPE tokenizer here
    return nullptr;
}

// SentencePiece tokenizer (stub - would need actual SentencePiece library)
SentencePieceTokenizer::SentencePieceTokenizer() : sp_processor_(nullptr), vocab_size_(0) {
}

SentencePieceTokenizer::~SentencePieceTokenizer() {
    // Cleanup SentencePiece processor if allocated
}

bool SentencePieceTokenizer::load(const std::string& model_path) {
    // Stub implementation - would use SentencePiece C++ API
    // For now, return false to trigger fallback
    return false;
}

std::vector<uint32_t> SentencePieceTokenizer::encode(const std::string& text) {
    return {};
}

std::string SentencePieceTokenizer::decode(const std::vector<uint32_t>& token_ids) {
    return "";
}

uint32_t SentencePieceTokenizer::vocab_size() const {
    return vocab_size_;
}

// BPE tokenizer implementation
bool BPETokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    // Load vocabulary
    std::ifstream vocab_file(vocab_path);
    if (!vocab_file.is_open()) {
        return false;
    }
    
    std::string line;
    uint32_t idx = 0;
    while (std::getline(vocab_file, line)) {
        vocab_[line] = idx;
        id_to_token_[idx] = line;
        idx++;
    }
    
    // Load merges
    std::ifstream merges_file(merges_path);
    if (!merges_file.is_open()) {
        return false;
    }
    
    std::getline(merges_file, line); // Skip first line (version info)
    while (std::getline(merges_file, line)) {
        std::istringstream iss(line);
        std::string token1, token2;
        if (iss >> token1 >> token2) {
            merges_.push_back({token1, token2});
        }
    }
    
    return true;
}

std::vector<uint32_t> BPETokenizer::encode(const std::string& text) {
    // Simple BPE encoding (simplified version)
    std::vector<std::string> tokens;
    for (char c : text) {
        tokens.push_back(std::string(1, c));
    }
    
    std::vector<std::string> bpe_tokens = bpe_tokenize(text);
    std::vector<uint32_t> token_ids;
    for (const auto& token : bpe_tokens) {
        auto it = vocab_.find(token);
        if (it != vocab_.end()) {
            token_ids.push_back(it->second);
        } else {
            token_ids.push_back(0); // UNK token
        }
    }
    
    return token_ids;
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& token_ids) {
    std::string result;
    for (uint32_t id : token_ids) {
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) {
            result += it->second;
        }
    }
    return result;
}

std::vector<std::string> BPETokenizer::bpe_tokenize(const std::string& text) {
    // Simplified BPE tokenization
    // Full implementation would apply merges iteratively
    std::vector<std::string> tokens;
    for (char c : text) {
        tokens.push_back(std::string(1, c));
    }
    return tokens;
}

std::string BPETokenizer::apply_merges(const std::vector<std::string>& tokens) {
    // Apply BPE merges
    // Simplified - full implementation would iterate through merges
    return "";
}

