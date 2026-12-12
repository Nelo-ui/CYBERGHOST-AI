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
    if (cfg_.rope_neox) {
        // Half-split (NeoX / HF rotate_half): rotate (v[i], v[i+hd/2]).
        for (usize h = 0; h < n_rot; h += hd) {
            for (usize i = 0; i < hd / 2; ++i) {
                const f32 ang = (f32)position * inv_freq_[i];
                const f32 c = cosf(ang), s = sinf(ang);
                f32* lo = v + h + i;
                f32* hi = v + h + i + hd / 2;
                const f32 a = *lo, b = *hi;
                *lo = a * c - b * s;
                *hi = b * c + a * s;
            }
        }
        return;
    }
    // Interleaved (GPT-J / llama.cpp NORM): rotate (v[i], v[i+1]).
    for (usize i = 0; i < n_rot; i += 2) {
        const f32 freq = inv_freq_[(i % hd) / 2];
        const f32 ang = (f32)position * freq;
        const f32 c = cosf(ang), s = sinf(ang);
        const f32 v0 = v[i], v1 = v[i + 1];
        v[i]     = v0 * c - v1 * s;
        v[i + 1] = v0 * s + v1 * c;
    }
}

bool TransformerModel::load_q(QTensor& dst, const char* name,
                              usize rows, usize cols, Str* err) {
    GgufView v;
    if (!file_.tensor_view(name, &v, err)) return false;
    // rows == 0 accepts any row count (used for token_embd, whose row count
    // defines the real vocabulary).
    if ((rows != 0 && v.rows != rows) || v.cols != cols) {
        if (err) err->append(": bad shape", 11);
        return false;
    }
    dst = QTensor(v.data, v.dtype, v.rows, v.cols);
    return true;
}

bool TransformerModel::load_vec(Vec<f32>& dst, const char* name,
                                usize n, Str* err) {
    GgufView v;
    if (!file_.tensor_view(name, &v, err)) return false;
    if (v.rows * v.cols != n) {
        if (err) err->append(": bad shape", 11);
        return false;
    }
    dst.resize(n);
    QTensor qt(v.data, v.dtype, v.rows, v.cols);
    for (usize r = 0; r < v.rows; ++r)
        qt.dequant_row(r, dst.data() + r * v.cols);
    return true;
}

bool TransformerModel::load_gguf(const char* path, Str* err) {
    unload();
    if (!file_.open(path, err)) return false;
    GgufFile& f = file_;

    auto kv_u64 = [&](const char* k, u64 def) {
        const GgufKv* v = f.kv(k);
        return v ? (u64)v->i : def;
    };
    // Architecture prefix: llama (default) or whatever the writer declared
    // (qwen2, qwen3, ... all reuse the same tensor naming scheme).
    char arch[32] = "llama";
    if (const GgufKv* a = f.kv("general.architecture")) {
        if (a->vt == GgufKv::VT::Str && !a->s.empty() && a->s.size() < sizeof(arch) - 1) {
            memcpy(arch, a->s.c_str(), a->s.size());
            arch[a->s.size()] = 0;
        }
    }
    // RoPE convention per family: writers of these GGUF architectures store
    // Q/K unpermuted, so the half-split (NeoX) rotation must be applied.
    // Everything else (llama, gemma, ...) uses the interleaved rotation.
    static const char* kNeoxArcs[] = {
        "qwen2", "qwen3", "phi2", "phi3", "falcon", "stablelm",
        "olmo", "granite", "cohere", "dbrx", "starcoder2",
    };
    for (usize i = 0; i < sizeof(kNeoxArcs) / sizeof(kNeoxArcs[0]); ++i)
        if (strcmp(arch, kNeoxArcs[i]) == 0) cfg_.rope_neox = true;

    char key[96];
    auto akv = [&](const char* suffix, u64 def) {
        snprintf(key, sizeof key, "%s.%s", arch, suffix);
        return kv_u64(key, def);
    };
    cfg_.n_layers   = (usize)akv("block_count", 8);
    cfg_.n_heads    = (usize)akv("attention.head_count", 8);
    cfg_.n_kv_heads = (usize)akv("attention.head_count_kv", cfg_.n_heads);
    const u64 emb_len = akv("embedding_length", 512);
    cfg_.d_model      = (usize)emb_len;
    cfg_.head_dim     = cfg_.d_model / cfg_.n_heads;
    cfg_.vocab_size = (usize)akv("vocab_size", 2048);
    cfg_.max_seq    = (usize)akv("context_length", 512);
    snprintf(key, sizeof key, "%s.attention.layer_norm_rms_epsilon", arch);
    if (const GgufKv* e = f.kv(key))
        cfg_.rms_eps = (f32)e->f;
    snprintf(key, sizeof key, "%s.rope.freq_base", arch);
    if (const GgufKv* th = f.kv(key))
        cfg_.rope_theta = (f32)th->f;
    cfg_.d_ff = (usize)akv("feed_forward_length", cfg_.d_model * 8 / 3);
    cfg_.share_input_output_emb = f.tensor_info("output.weight") == nullptr;

    if (cfg_.n_layers == 0 || cfg_.n_heads == 0 || cfg_.n_kv_heads == 0 ||
        cfg_.d_model == 0 || cfg_.d_ff == 0 || cfg_.vocab_size == 0 ||
        cfg_.head_dim == 0 || cfg_.d_model % cfg_.n_heads != 0) {
        if (err) *err = "GGUF: invalid architecture metadata";
        return false;
    }

    // Embeddings and final norm.
    if (!load_q(tok_emb_, "token_embd", 0, cfg_.d_model, err)) {
        if (err && err->empty()) *err = "GGUF: bad token_embd";
        return false;
    }
    if (tok_emb_.cols() != cfg_.d_model || tok_emb_.rows() < cfg_.vocab_size) {
        if (err) *err = "GGUF: bad token_embd";
        return false;
    }
    // Some writers omit <arch>.vocab_size (e.g. Qwen2.5-0.5B); the real
    // vocabulary is the embedding row count. The sampler and logits both
    // index this, so a stale default here corrupts generation.
    if (tok_emb_.rows() > cfg_.vocab_size)
        cfg_.vocab_size = tok_emb_.rows();
    if (!load_vec(out_norm_, "output_norm", cfg_.d_model, err)) {
        if (err && err->empty()) *err = "GGUF: bad output_norm";
        return false;
    }
    if (!cfg_.share_input_output_emb) {
        if (!load_q(out_proj_, "output", cfg_.vocab_size, cfg_.d_model, err))
            return false;
    }

    const usize L = cfg_.n_layers;
    layer_norm1_.resize(L); layer_norm2_.resize(L);
    layer_wq_.resize(L); layer_wk_.resize(L); layer_wv_.resize(L);
    layer_wo_.resize(L);
    layer_w1_.resize(L); layer_w2_.resize(L); layer_w3_.resize(L);
    layer_bq_.resize(L); layer_bk_.resize(L); layer_bv_.resize(L);

    char name[64];
    for (usize l = 0; l < L; ++l) {
        snprintf(name, sizeof name, "blk.%zu.attn_norm", l);
        if (!load_vec(layer_norm1_[l], name, cfg_.d_model, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_norm", l);
        if (!load_vec(layer_norm2_[l], name, cfg_.d_model, err)) return false;

        const usize kv_rows = cfg_.n_kv_heads * cfg_.head_dim;
        snprintf(name, sizeof name, "blk.%zu.attn_q", l);
        if (!load_q(layer_wq_[l], name, cfg_.d_model, cfg_.d_model, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_k", l);
        if (!load_q(layer_wk_[l], name, kv_rows, cfg_.d_model, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_v", l);
        if (!load_q(layer_wv_[l], name, kv_rows, cfg_.d_model, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.attn_output", l);
        if (!load_q(layer_wo_[l], name, cfg_.d_model, cfg_.d_model, err)) return false;

        snprintf(name, sizeof name, "blk.%zu.ffn_gate", l);
        if (!load_q(layer_w1_[l], name, cfg_.d_ff, cfg_.d_model, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_down", l);
        if (!load_q(layer_w2_[l], name, cfg_.d_model, cfg_.d_ff, err)) return false;
        snprintf(name, sizeof name, "blk.%zu.ffn_up", l);
        if (!load_q(layer_w3_[l], name, cfg_.d_ff, cfg_.d_model, err)) return false;

        // Optional QKV biases (present in the Qwen2 family, absent in llama).
        snprintf(name, sizeof name, "blk.%zu.attn_q.bias", l);
        if (f.tensor_info(name)) {
            if (!load_vec(layer_bq_[l], name, cfg_.d_model, err)) return false;
            snprintf(name, sizeof name, "blk.%zu.attn_k.bias", l);
            if (!load_vec(layer_bk_[l], name, kv_rows, err)) return false;
            snprintf(name, sizeof name, "blk.%zu.attn_v.bias", l);
            if (!load_vec(layer_bv_[l], name, kv_rows, err)) return false;
        }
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
    // QTensor views borrow from file_; closing the mapping first makes any
    // stale pointer unusable, so clear them in the same breath.
    file_.close();
    tok_emb_ = QTensor();
    out_proj_ = QTensor();
    out_norm_.clear();
    layer_norm1_.clear(); layer_norm2_.clear();
    layer_wq_.clear(); layer_wk_.clear(); layer_wv_.clear(); layer_wo_.clear();
    layer_w1_.clear(); layer_w2_.clear(); layer_w3_.clear();
    layer_bq_.clear(); layer_bk_.clear(); layer_bv_.clear();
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

    tok_emb_.dequant_row(token, x_);

    for (usize l = 0; l < L; ++l) {
        // RMSNorm (attention path).
        const f32 inv = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
        const f32* n1 = layer_norm1_[l].data();
        for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * inv * n1[i];

        // QKV projections (weights are row-major [out x in]).
        matvec_q(layer_wq_[l], xn_, xq_);
        matvec_q(layer_wk_[l], xn_, xk_);
        matvec_q(layer_wv_[l], xn_, xv_);
        if (!layer_bq_[l].empty()) {
            simd_add(xq_, layer_bq_[l].data(), DM);
            simd_add(xk_, layer_bk_[l].data(), KV);
            simd_add(xv_, layer_bv_[l].data(), KV);
        }

        // RoPE on the current q/k, then append to the cache.
        rope(xq_, DM, pos_);
        rope(xk_, KV, pos_);
        memcpy(cache_.k(l, pos_), xk_, KV * sizeof(f32));
        memcpy(cache_.v(l, pos_), xv_, KV * sizeof(f32));

        causal_attention(AttentionConfig{cfg_.n_heads, cfg_.head_dim, cfg_.n_kv_heads},
                         xq_, cache_.k(l, 0), cache_.v(l, 0), pos_ + 1,
                         scores_, attn_);
        matvec_q(layer_wo_[l], attn_, attn_out_);
        simd_add(x_, attn_out_, DM);

        // RMSNorm (MLP path) + SwiGLU.
        const f32 inv2 = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
        const f32* n2 = layer_norm2_[l].data();
        for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * inv2 * n2[i];
        matvec_q(layer_w1_[l], xn_, ff_);
        matvec_q(layer_w3_[l], xn_, ff2_);
        simd_silu(ff_, ff_, cfg_.d_ff);
        for (usize i = 0; i < cfg_.d_ff; ++i) ff_[i] *= ff2_[i];
        matvec_q(layer_w2_[l], ff_, attn_out_);
        simd_add(x_, attn_out_, DM);
    }
    ++pos_;

    // Final norm + head.
    const f32 invf = simd_rms_norm_factor(x_, DM, cfg_.rms_eps);
    for (usize i = 0; i < DM; ++i) xn_[i] = x_[i] * invf * out_norm_[i];
    if (cfg_.share_input_output_emb) {
        matvec_q(tok_emb_, xn_, logits_);
    } else {
        matvec_q(out_proj_, xn_, logits_);
    }
    return logits_;
}

} // namespace te
} // namespace cg

namespace cg {
namespace te {

// --- Sampler -----------------------------------------------------------------
static u32 sm_rand(u64* st) {
    u64 x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *st = x;
    return (u32)(x >> 32);
}

u32 Sampler::sample(const f32* logits, usize vocab,
                    const u32* recent, usize n_recent) {
    // Scratch: work in a fixed stack buffer for small vocabs, heap otherwise.
    f32 tmp_stack[4096];
    Vec<f32> tmp_heap;
    f32* work = tmp_stack;
    if (vocab > 4096) {
        tmp_heap.resize(vocab);
        work = tmp_heap.data();
    }
    // Repeat penalty via a membership bitmap: with a 150k vocab and a 64-token
    // window the naive per-token scan costs ~10M compares per generated token
    // (measurably halving decode speed on phones); this costs one memset.
    static thread_local Vec<u8> penal;
    if (penal.size() < vocab) penal.resize(vocab);
    memset(penal.data(), 0, vocab);
    if (repeat_penalty > 0.0f && n_recent) {
        for (usize r = 0; r < n_recent; ++r)
            if (recent[r] < vocab) penal[recent[r]] = 1;
    }
    for (usize i = 0; i < vocab; ++i) {
        f32 v = logits[i];
        if (penal[i])
            v = v > 0.0f ? v / repeat_penalty : v * repeat_penalty;
        work[i] = v / (temperature > 1e-6f ? temperature : 1e-6f);
    }

    // Top-k filter (partial selection sort; vocab is small enough on-device).
    usize k = top_k && top_k < vocab ? top_k : vocab;
    if (k < vocab) {
        // Threshold = k-th largest value.
        Vec<f32> sel;
        sel.resize(k);
        for (usize i = 0; i < k; ++i) sel[i] = work[i];
        for (usize i = k; i < vocab; ++i) {
            usize mi = 0;
            for (usize j = 1; j < k; ++j) if (sel[j] < sel[mi]) mi = j;
            if (work[i] > sel[mi]) sel[mi] = work[i];
        }
        f32 thr = sel[0];
        for (usize j = 1; j < k; ++j) if (sel[j] < thr) thr = sel[j];
        for (usize i = 0; i < vocab; ++i) if (work[i] < thr) work[i] = -3.0e38f;
    }

    // Softmax over the surviving set.
    f32 mx = -3.0e38f;
    for (usize i = 0; i < vocab; ++i) if (work[i] > mx) mx = work[i];
    f32 sum = 0.0f;
    for (usize i = 0; i < vocab; ++i) {
        work[i] = work[i] <= -3.0e37f ? 0.0f : expf(work[i] - mx);
        sum += work[i];
    }
    if (sum <= 0.0f) sum = 1.0f;

    // Top-p (nucleus) restricted to the top-k survivors: sort the surviving
    // probabilities descending, keep the smallest prefix whose cumulative
    // mass reaches top_p, zero the rest.
    if (top_p < 1.0f && k < vocab) {
        // Count survivors first: tied logits at the top-k threshold can
        // produce more than k survivors, and a fixed k-sized buffer would
        // overflow (heap corruption found by the audit).
        usize m = 0;
        for (usize i = 0; i < vocab; ++i) if (work[i] > 0.0f) ++m;
        Vec<f32> pv; Vec<u32> pi;
        pv.resize(m); pi.resize(m);
        usize w = 0;
        for (usize i = 0; i < vocab; ++i) {
            if (work[i] > 0.0f) { pv[w] = work[i] / sum; pi[w] = (u32)i; ++w; }
        }
        for (usize i = 1; i < m; ++i) {
            f32 v = pv[i]; u32 ix = pi[i]; usize j = i;
            while (j && pv[j - 1] < v) { pv[j] = pv[j - 1]; pi[j] = pi[j - 1]; --j; }
            pv[j] = v; pi[j] = ix;
        }
        f32 cum = 0.0f;
        usize keep = m;
        for (usize i = 0; i < m; ++i) {
            cum += pv[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        for (usize i = keep; i < m; ++i) work[pi[i]] = 0.0f;
    }

    // Categorical draw.
    f32 r = (f32)(sm_rand(&rng_state) >> 8) / (f32)(1 << 24);
    f32 acc = 0.0f;
    u32 last_valid = 0;
    for (usize i = 0; i < vocab; ++i) {
        f32 p = work[i] / sum;
        if (p <= 0.0f) continue;
        acc += p;
        last_valid = (u32)i;
        if (r <= acc) return (u32)i;
    }
    return last_valid;
}

} // namespace te
} // namespace cg

