#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <string>
#include <vector>
#include <map>
#include <memory>

// Tokenizer interface
class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    
    // Encode text to token IDs
    virtual std::vector<uint32_t> encode(const std::string& text) = 0;
    
    // Decode token IDs to text
    virtual std::string decode(const std::vector<uint32_t>& token_ids) = 0;
    
    // Get vocabulary size
    virtual uint32_t vocab_size() const = 0;
    
    // Get special tokens
    virtual uint32_t bos_token_id() const { return 1; }
    virtual uint32_t eos_token_id() const { return 2; }
    virtual uint32_t pad_token_id() const { return 0; }
};

// SentencePiece tokenizer (primary)
class SentencePieceTokenizer : public Tokenizer {
public:
    SentencePieceTokenizer();
    ~SentencePieceTokenizer();
    
    bool load(const std::string& model_path);
    
    std::vector<uint32_t> encode(const std::string& text) override;
    std::string decode(const std::vector<uint32_t>& token_ids) override;
    uint32_t vocab_size() const override;

private:
    void* sp_processor_; // Opaque pointer to SentencePiece processor
    uint32_t vocab_size_;
};

// BPE tokenizer (fallback)
class BPETokenizer : public Tokenizer {
public:
    bool load(const std::string& vocab_path, const std::string& merges_path);
    
    std::vector<uint32_t> encode(const std::string& text) override;
    std::string decode(const std::vector<uint32_t>& token_ids) override;
    uint32_t vocab_size() const override { return vocab_.size(); }

private:
    std::map<std::string, uint32_t> vocab_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::map<uint32_t, std::string> id_to_token_;
    
    std::vector<std::string> bpe_tokenize(const std::string& text);
    std::string apply_merges(const std::vector<std::string>& tokens);
};

// Factory function
std::unique_ptr<Tokenizer> create_tokenizer(const std::string& tokenizer_path);

#endif // TOKENIZER_H

