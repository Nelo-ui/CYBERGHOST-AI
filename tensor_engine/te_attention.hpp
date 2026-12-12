// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_attention.hpp
//  Causal multi-head attention with an explicit KV cache. Decoding operates
//  one token at a time (M=1), so scores are computed row-wise against the
//  cached keys with the engine dot-product kernel.
// ============================================================================
#pragma once
#include "te_tensor.hpp"

namespace cg {
namespace te {

struct AttentionConfig {
    usize n_heads = 8;
    usize head_dim = 64;     // d_model = n_heads * head_dim
    usize n_kv_heads = 8;    // grouped-query attention support
};

class KvCache {
public:
    ~KvCache() { free(k_); free(v_); }
    void reset(usize n_layers, const AttentionConfig& cfg, usize max_seq);
    // Frees and re-allocates the cache at a new size (used to shrink an
    // oversized allocation after load; invalidates all cached positions).
    void reallocate(usize n_layers, const AttentionConfig& cfg, usize max_seq) {
        free(k_); free(v_);
        k_ = nullptr; v_ = nullptr;
        capacity_ = 0;
        reset(n_layers, cfg, max_seq);
    }
    usize length() const { return len_; }
    // Layer accessors: k[l] row t has n_kv_heads*head_dim floats.
    f32* k(usize layer, usize t) { return k_ + (layer * max_seq_ + t) * kv_dim_; }
    f32* v(usize layer, usize t) { return v_ + (layer * max_seq_ + t) * kv_dim_; }
    usize kv_dim() const { return kv_dim_; }
    void advance() { ++len_; }

private:
    f32* k_ = nullptr;
    f32* v_ = nullptr;
    usize max_seq_ = 0, len_ = 0, kv_dim_ = 0, n_layers_ = 0;
    usize capacity_ = 0;
};

// out[head_dim*n_heads] = softmax(x_q K^T / sqrt(d)) V over cache[0..len).
// q points to n_heads*head_dim query values for the current token.
// k_base/v_base point to the layer's cache rows (t=0..len-1).
void causal_attention(const AttentionConfig& cfg,
                      const f32* q,
                      const f32* k_base, const f32* v_base,
                      usize seq_len,
                      f32* scores,   // scratch: n_heads * seq_len
                      f32* out);

} // namespace te
} // namespace cg
