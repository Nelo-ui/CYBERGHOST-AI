// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_attention.cpp
// ============================================================================
#include "te_attention.hpp"
#include "te_simd.hpp"
#include <cmath>
#include <cstring>

namespace cg {
namespace te {

void KvCache::reset(usize n_layers, const AttentionConfig& cfg, usize max_seq) {
    const usize kv_dim = (cfg.n_kv_heads * cfg.head_dim);
    const usize need = n_layers * max_seq * kv_dim;
    if (need > capacity_) {
        free(k_);
        free(v_);
        k_ = (f32*)malloc(need * sizeof(f32));
        v_ = (f32*)malloc(need * sizeof(f32));
        CG_ASSERT(k_ && v_);
        capacity_ = need;
    }
    n_layers_ = n_layers;
    max_seq_ = max_seq;
    kv_dim_ = kv_dim;
    len_ = 0;
}

void causal_attention(const AttentionConfig& cfg,
                      const f32* q,
                      const f32* k_base, const f32* v_base,
                      usize seq_len,
                      f32* scores,
                      f32* out) {
    const usize H = cfg.n_heads;
    const usize D = cfg.head_dim;
    const usize KVH = cfg.n_kv_heads;
    const usize group = H / KVH;          // queries per kv head (GQA)
    const f32 scale = 1.0f / sqrtf((f32)D);
    const usize kv_stride = KVH * D;      // row stride of cache layout

    for (usize h = 0; h < H; ++h) {
        const usize kvh = h / group;
        const f32* qh = q + h * D;
        f32* sh = scores + h * seq_len;
        for (usize t = 0; t < seq_len; ++t) {
            const f32* kt = k_base + t * kv_stride + kvh * D;
            sh[t] = simd_dot(qh, kt, D) * scale;
        }
        simd_softmax(sh, seq_len);
        f32* oh = out + h * D;
        memset(oh, 0, D * sizeof(f32));
        for (usize t = 0; t < seq_len; ++t) {
            const f32* vt = v_base + t * kv_stride + kvh * D;
            simd_axpy(sh[t], vt, oh, D);
        }
    }
}

} // namespace te
} // namespace cg
