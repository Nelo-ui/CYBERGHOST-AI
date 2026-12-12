// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_transformer.hpp
//  Minimal LLaMA-style decoder: RMSNorm, RoPE, SwiGLU MLP, grouped-query
//  causal attention. Weights live in a TensorStore filled from a GGUF file.
// ============================================================================
#pragma once
#include "te_tensor.hpp"
#include "te_attention.hpp"
#include "te_gguf.hpp"

namespace cg {
namespace te {

struct ModelConfig {
    usize n_layers = 8;
    usize n_heads = 8;
    usize n_kv_heads = 8;
    usize head_dim = 64;
    usize d_model = 512;      // n_heads * head_dim
    usize d_ff = 1376;        // hidden dim of the SwiGLU MLP
    usize vocab_size = 2048;
    usize max_seq = 512;
    f32 rms_eps = 1e-5f;
    f32 rope_theta = 10000.0f;
    // RoPE convention of the stored Q/K weights:
    //   false = interleaved pairs (GGUF writers that permute: llama, ...)
    //   true  = half-split (NeoX / HF rotate_half: qwen2, qwen3, phi, falcon, ...)
    // Verified against llama.cpp (rope type NORM vs NEOX) on SmolLM2 and
    // Qwen2.5-0.5B; the wrong style silently degrades generation from the
    // second token onwards.
    bool rope_neox = false;
    bool share_input_output_emb = true;
};

// Sampling decoder: temperature + top-k + top-p (nucleus) + repeat penalty.
struct Sampler {
    f32    temperature = 0.8f;
    usize  top_k = 40;
    f32    top_p = 0.95f;
    f32    repeat_penalty = 1.1f;
    usize  repeat_last_n = 64;
    u64    rng_state = 0x9E3779B97F4A7C15ull;

    void seed(u64 s) { rng_state = s ? s : 0x9E3779B97F4A7C15ull; }
    // Picks the next token from `logits` (vocab entries). `recent` holds the
    // last tokens of the context (penalized), `n_recent` may be 0.
    u32 sample(const f32* logits, usize vocab,
               const u32* recent, usize n_recent);
};

// Runtime state for one loaded model.
class TransformerModel {
public:
    ~TransformerModel() { unload(); }
    bool load_gguf(const char* path, Str* err);
    void unload();

    // Runs one decode step. `token` is the next input id; caches are advanced.
    // Returns the logits row (vocab_size); the caller picks argmax/sampling.
    const f32* forward(u32 token);

    const ModelConfig& config() const { return cfg_; }
    usize generated() const { return pos_; }

    // Clears the KV cache and position counter (start of a new generation).
    void reset() {
        if (!loaded_) return;
        cache_.reset(cfg_.n_layers,
                     AttentionConfig{cfg_.n_heads, cfg_.head_dim, cfg_.n_kv_heads},
                     cfg_.max_seq);
        pos_ = 0;
    }

    // Shrinks the KV cache reservation to `max_seq` positions. A 0.5B model
    // with a 32k context would otherwise reserve ~800 MB of RAM for cache
    // data the chat layer never touches. Call immediately after load_gguf
    // (before any forward): cached positions are discarded.
    void limit_context(usize max_seq) {
        if (!loaded_ || max_seq == 0 || max_seq >= cfg_.max_seq || pos_ != 0)
            return;
        cfg_.max_seq = max_seq;
        cache_.reallocate(cfg_.n_layers,
                          AttentionConfig{cfg_.n_heads, cfg_.head_dim,
                                          cfg_.n_kv_heads},
                          cfg_.max_seq);
    }

private:
    ModelConfig cfg_;
    KvCache cache_;
    // Weights are borrowed views into the GGUF mmap (zero-copy): the file
    // mapping below must outlive every forward() call. RAM cost is the mapped
    // file itself, not a 4x f32 heap copy.
    GgufFile file_;
    QTensor tok_emb_;
    Vec<f32> out_norm_;
    QTensor out_proj_;          // output head (optional when shared)
    Vec<Vec<f32>> layer_norm1_; // attention norm (dequantized, tiny)
    Vec<Vec<f32>> layer_norm2_; // post-attention norm
    Vec<QTensor> layer_wq_;
    Vec<QTensor> layer_wk_;
    Vec<QTensor> layer_wv_;
    Vec<QTensor> layer_wo_;
    Vec<QTensor> layer_w1_;     // gate
    Vec<QTensor> layer_w2_;     // down
    Vec<QTensor> layer_w3_;     // up

    // scratch buffers sized once at load
    f32* x_ = nullptr;
    f32* xn_ = nullptr;
    f32* xq_ = nullptr;   // rotated q (d_model)
    f32* xk_ = nullptr;   // rotated k (n_kv_heads*head_dim)
    f32* xv_ = nullptr;
    f32* attn_ = nullptr;
    f32* attn_out_ = nullptr;
    f32* scores_ = nullptr;
    f32* ff_ = nullptr;
    f32* ff2_ = nullptr;
    f32* logits_ = nullptr;
    f32* inv_freq_ = nullptr;
    Vec<Vec<f32>> layer_bq_;    // optional QKV biases (Qwen2 family)
    Vec<Vec<f32>> layer_bk_;
    Vec<Vec<f32>> layer_bv_;
    usize pos_ = 0;
    bool loaded_ = false;

    void rope(f32* v, usize n_rot, usize position);
    bool load_q(QTensor& dst, const char* name, usize rows, usize cols, Str* err);
    bool load_vec(Vec<f32>& dst, const char* name, usize n, Str* err);
};

} // namespace te
} // namespace cg
