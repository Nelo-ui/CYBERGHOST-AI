// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_transformer.cpp
//  Decode-step forward pass. Tensor naming follows GGUF conventions
//  (token_embd, blk.N.attn_q, blk.N.ffn_gate, output_norm, ...).
// ============================================================================
#include "te_transformer.hpp"
#include "te_matmul.hpp"
#include "te_simd.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>

namespace cg {
namespace te {

void TransformerModel::rope(f32* v, usize n_rot, usize position) {
    const usize hd = cfg_.head_dim;
    for (usize i = 0; i < n_rot; i += 2) {
        const f32 freq = inv_freq_[(i % hd) / 2];
        const f32 ang = (f32)position * freq;
        const f32 c = cosf(ang), s = sinf(ang);
        const f32 v0 = v[i], v1 = v[i + 1];
        v[i]     = v0 * c - v1 * s;
        v[i + 1] = v0 * s + v1 * c;
    }
}

bool TransformerModel::load_layer(Tensor& dst, const char* name,
                                  usize rows, usize cols,
                                  GgufFile& f, Str* err) {
    dst = f.load_tensor(name, err);
    if (!dst.data()) return false;
    if (dst.rows() != rows || dst.cols() != cols) {
        if (err) err->append(": bad shape", 11);
        return false;
    }
    return true;
}

bool TransformerModel::load_gguf(const char* path, Str* err) {
    unload();
    GgufFile f;
    if (!f.open(path, err)) return false;

    auto kv_u64 = [&](const char* k, u64 def) {
        const GgufKv* v = f.kv(k);
        return v ? (u64)v->i : def;
    };
    cfg_.n_layers   = (usize)kv_u64("llama.block_count", 8);
    cfg_.n_heads    = (usize)kv_u64("llama.attention.head_count", 8);
    cfg_.n_kv_heads = (usize)kv_u64("llama.attention.head_count_kv", cfg_.n_heads);
    const u64 emb_len = kv_u64("llama.embedding_length", 512);
    cfg_.d_model      = (usize)emb_len;
    cfg_.head_dim     = cfg_.d_model / cfg_.n_heads;
    cfg_.vocab_size = (usize)kv_u64("llama.vocab_size", 2048);
    cfg_.max_seq    = (usize)kv_u64("llama.context_length", 512);
    if (const GgufKv* e = f.kv("llama.attention.layer_norm_rms_epsilon"))
        cfg_.rms_eps = (f32)e->f;
    if (const GgufKv* th = f.kv("llama.rope.freq_base"))
        cfg_.rope_theta = (f32)th->f;
    cfg_.d_ff = (usize)kv_u64("llama.feed_forward_length", cfg_.d_model * 8 / 3);
    cfg_.share_input_output_emb = f.tensor_info("output.weight") == nullptr;

    if (cfg_.n_layers == 0 || cfg_.n_heads == 0 || cfg_.n_kv_heads == 0 ||
        cfg_.d_model == 0 || cfg_.d_ff == 0 || cfg_.vocab_size == 0 ||
        cfg_.head_dim == 0 || cfg_.d_model % cfg_.n_heads != 0) {
        if (err) *err = "GGUF: invalid architecture metadata";
        return false;
    }

    // Embeddings and final norm.
    tok_emb_ = f.load_tensor("token_embd", err);
    if (!tok_emb_.data() || tok_emb_.cols() != cfg_.d_model ||
        tok_emb_.rows() < cfg_.vocab_size) {
        if (err) *err = "GGUF: bad token_embd";
        return false;
    }
    out_norm_ = f.load_tensor("output_norm", err);
    if (!out_norm_.data() || out_norm_.size() != cfg_.d_model) {
        if (err) *err = "GGUF: bad output_norm";
        return false;
    }
    if (!cfg_.share_input_output_emb) {
        out_proj_ = f.load_tensor("output", err);
        if (!out_proj_.data()) return false;
    }

    const usize L = cfg_.n_layers;
    layer_norm1_.resize(L); layer_norm2_.resize(L);
    layer_wq_.resize(L); layer_wk_.resize(L); layer_wv_.resize(L);
    layer_wo_.resize(L);
    layer_w1_.resize(L); layer_w2_.resize(L); layer_w3_.resize(L);

    char name[64];
    for (usize l = 0; l < L; ++l) {
        snprintf(name, sizeof name, "blk.%zu.attn_norm", l);
        layer_norm1_[l] = f.load_tensor(name, err);
        if (!layer_norm1_[l].data()) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_norm", l);
        layer_norm2_[l] = f.load_tensor(name, err);
        if (!layer_norm2_[l].data()) return false;

        const usize kv_rows = cfg_.n_kv_heads * cfg_.head_dim;
        snprintf(name, sizeof name, "blk.%zu.attn_q", l);
        if (!load_layer(layer_wq_[l], name, cfg_.d_model, cfg_.d_model, f, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_k", l);
        if (!load_layer(layer_wk_[l], name, kv_rows, cfg_.d_model, f, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_v", l);
        if (!load_layer(layer_wv_[l], name, kv_rows, cfg_.d_model, f, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_output", l);
        if (!load_layer(layer_wo_[l], name, cfg_.d_model, cfg_.d_model, f, err)) return false;

        snprintf(name, sizeof name, "blk.%zu.ffn_gate", l);
        if (!load_layer(layer_w1_[l], name, cfg_.d_ff, cfg_.d_model, f, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_down", l);
        if (!load_layer(layer_w2_[l], name, cfg_.d_model, cfg_.d_ff, f, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_up", l);
        if (!load_layer(layer_w3_[l], name, cfg_.d_ff, cfg_.d_model, f, err)) return false;
    }

    // Scratch buffers.
    const usize DM = cfg_.d_model, KV = cfg_.n_kv_heads * cfg_.head_dim;
    x_        = (f32*)malloc(DM * sizeof(f32));
    xn_       = (f32*)malloc(DM * sizeof(f32));
    xq_       = (f32*)malloc(DM * sizeof(f32));
    xk_       = (f32*)malloc(KV * sizeof(f32));
    xv_       = (f32*)malloc(KV * sizeof(f32));
    attn_     = (f32*)malloc(DM * sizeof(f32));
    attn_out_ = (f32*)malloc(DM * sizeof(f32));
    scores_   = (f32*)malloc(cfg_.n_heads * cfg_.max_seq * sizeof(f32));
    ff_       = (f32*)malloc(cfg_.d_ff * sizeof(f32));
    ff2_      = (f32*)malloc(cfg_.d_ff * sizeof(f32));
    logits_   = (f32*)malloc(cfg_.vocab_size * sizeof(f32));
    inv_freq_ = (f32*)malloc((cfg_.head_dim / 2) * sizeof(f32));
    if (!x_ || !xn_ || !xq_ || !xk_ || !xv_ || !attn_ || !attn_out_ ||
        !scores_ || !ff_ || !ff2_ || !logits_ || !inv_freq_) {
        if (err) *err = "GGUF: out of memory";
        return false;
    }
    for (usize i = 0; i < cfg_.head_dim / 2; ++i)
        inv_freq_[i] = 1.0f / powf(cfg_.rope_theta, (f32)(2 * i) / (f32)cfg_.head_dim);

    cache_.reset(L, AttentionConfig{cfg_.n_heads, cfg_.head_dim, cfg_.n_kv_heads},
                 cfg_.max_seq);
    pos_ = 0;
    loaded_ = true;
    return true;
}

void TransformerModel::unload() {
    tok_emb_ = Tensor();
    out_norm_ = Tensor();
    out_proj_ = Tensor();
    layer_norm1_.clear(); layer_norm2_.clear();
    layer_wq_.clear(); layer_wk_.clear(); layer_wv_.clear(); layer_wo_.clear();
    layer_w1_.clear(); layer_w2_.clear(); layer_w3_.clear();
    free(x_); free(xn_); free(xq_); free(xk_); free(xv_);
    free(attn_); free(attn_out_); free(scores_);
    free(ff_); free(ff2_); free(logits_); free(inv_freq_);
    x_ = xn_ = xq_ = xk_ = xv_ = attn_ = attn_out_ = nullptr;
    scores_ = ff_ = ff2_ = logits_ = inv_freq_ = nullptr;
    pos_ = 0;
    loaded_ = false;
}

const f32* TransformerModel::forward(u32 token) {
    CG_ASSERT(loaded_);
    CG_ASSERT(pos_ < cfg_.max_seq);
    const usize DM = cfg_.d_model;
    const usize KV = cfg_.n_kv_heads * cfg_.head_dim;
    const usize L = cfg_.n_layers;

    memcpy(x_, tok_emb_.row(token), DM * sizeof(f32));

    for (usize l = 0; l < L; ++l) {
        // RMSNorm (attention path).
        const f32 inv = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
        for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * inv * layer_norm1_[l].data()[i];

        // QKV projections (weights are row-major [out x in]).
        matvec(layer_wq_[l].data(), DM, DM, xn_, xq_);
        matvec(layer_wk_[l].data(), KV, DM, xn_, xk_);
        matvec(layer_wv_[l].data(), KV, DM, xn_, xv_);

        // RoPE on the current q/k, then append to the cache.
        rope(xq_, DM, pos_);
        rope(xk_, KV, pos_);
        memcpy(cache_.k(l, pos_), xk_, KV * sizeof(f32));
        memcpy(cache_.v(l, pos_), xv_, KV * sizeof(f32));

        causal_attention(AttentionConfig{cfg_.n_heads, cfg_.head_dim, cfg_.n_kv_heads},
                         xq_, cache_.k(l, 0), cache_.v(l, 0), pos_ + 1,
                         scores_, attn_);
        matvec(layer_wo_[l].data(), DM, DM, attn_, attn_out_);
        simd_add(x_, attn_out_, DM);

        // RMSNorm (MLP path) + SwiGLU.
        const f32 inv2 = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
        for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * inv2 * layer_norm2_[l].data()[i];
        matvec(layer_w1_[l].data(), cfg_.d_ff, DM, xn_, ff_);
        matvec(layer_w3_[l].data(), cfg_.d_ff, DM, xn_, ff2_);
        simd_silu(ff_, ff_, cfg_.d_ff);
        for (usize i = 0; i < cfg_.d_ff; ++i) ff_[i] *= ff2_[i];
        matvec(layer_w2_[l].data(), DM, cfg_.d_ff, ff_, attn_out_);
        simd_add(x_, attn_out_, DM);
    }
    ++pos_;

    // Final norm + head.
    const f32 invf = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
    for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * invf * out_norm_.data()[i];
    if (cfg_.share_input_output_emb) {
        matvec(tok_emb_.data(), cfg_.vocab_size, DM, xn_, logits_);
    } else {
        matvec(out_proj_.data(), cfg_.vocab_size, DM, xn_, logits_);
    }
    return logits_;
}

} // namespace te
} // namespace cg
