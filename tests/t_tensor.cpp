// Validation for tensor_engine: f16/Q8_0, matmul, attention (MHA + GQA),
// GGUF synthetic writer/parser, TransformerModel forward.
#include "../tensor_engine/te_transformer.hpp"
#include "../tensor_engine/te_matmul.hpp"
#include "../tensor_engine/te_gguf.hpp"
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace cg;
using namespace cg::te;

static int fails = 0;
#define CHECK(cond, msg) do { if(!(cond)) { printf("FAIL: %s\n", msg); ++fails; } } while(0)

static u16 f32_to_f16(f32 v) {
    u32 bits; memcpy(&bits, &v, 4);
    u32 s = (bits >> 16) & 0x8000u;
    i32 e = (i32)((bits >> 23) & 0xffu) - 127 + 15;
    u32 m = bits & 0x7fffffu;
    if (e <= 0) return (u16)s;
    if (e >= 31) return (u16)(s | 0x7c00u);
    return (u16)(s | ((u32)e << 10) | (m >> 13));
}

static f32 emb0_ref() {
    return ((f32)((0 * 37) % 13) - 6.0f) / 8.0f;
}

int main() {
    // ---- f16 conversion ----
    CHECK(f16_to_f32(0x3c00) == 1.0f, "f16 1.0");
    CHECK(f16_to_f32(0xbc00) == -1.0f, "f16 -1.0");
    CHECK(f16_to_f32(0x0000) == 0.0f, "f16 0");
    CHECK(fabs(f16_to_f32(0x4900) - 10.0f) < 1e-6, "f16 10");

    // ---- Q8_0 round trip (error bound: d/2 quantization + f16 scale rounding) ----
    f32 vals[32]; for (int i = 0; i < 32; ++i) vals[i] = (f32)(i - 16) * 0.25f;
    f32 mx = 0; for (int i = 0; i < 32; ++i) if (fabs(vals[i]) > mx) mx = fabs(vals[i]);
    f32 d = mx / 127.0f;
    u8 raw[34];
    u16 dh = f32_to_f16(d);
    memcpy(raw, &dh, 2);
    for (int i = 0; i < 32; ++i) raw[2 + i] = (u8)(i8)lrintf(vals[i] / d);
    Tensor t = Tensor::from_raw("q", DType::Q8_0, raw, 34, 1, 32);
    f32 maxerr = 0; for (int i = 0; i < 32; ++i) maxerr = fmaxf(maxerr, fabsf(t.data()[i] - vals[i]));
    CHECK(maxerr < 0.02f, "q8_0 roundtrip");

    // ---- matmul vs naive ----
    const usize M = 3, K = 64, N = 32;
    Tensor x = Tensor::create("x", M, K), w = Tensor::create("w", N, K), out = Tensor::create("o", M, N);
    for (usize i = 0; i < M * K; ++i) x.data()[i] = sinf((f32)i);
    for (usize i = 0; i < N * K; ++i) w.data()[i] = cosf((f32)(i * 3));
    matmul(x.data(), M, K, w.data(), N, out.data());
    f32 err = 0;
    for (usize m = 0; m < M; ++m) for (usize n = 0; n < N; ++n) {
        f32 ref = 0; for (usize k = 0; k < K; ++k) ref += x.data()[m * K + k] * w.data()[n * K + k];
        err = fmaxf(err, fabsf(out.data()[m * N + n] - ref));
    }
    CHECK(err < 1e-3f, "matmul vs naive");

    // ---- attention: 2 heads, head_dim 4, 2 kv heads, 2 cache rows ----
    {
        AttentionConfig cfg{2, 4, 2};
        f32 q[8] = {1,0,0,0,  0,1,0,0};
        f32 kc[16] = {1,0,0,0, 0,1,0,0,   0,1,0,0, 1,0,0,0};
        f32 vc[16] = {5,6,7,8,   9,10,11,12,   13,14,15,16,  17,18,19,20};
        f32 sc[4], o[8];
        causal_attention(cfg, q, kc, vc, 2, sc, o);
        f32 w0 = expf(0.5f) / (expf(0.5f) + 1.0f), w1 = 1.0f - w0;
        CHECK(fabsf(o[0] - (w0 * 5 + w1 * 13)) < 1e-3f, "attn head0 out");
        CHECK(fabsf(o[3] - (w0 * 8 + w1 * 16)) < 1e-3f, "attn head0 out3");
        CHECK(fabsf(o[4] - (w0 * 9 + w1 * 17)) < 1e-3f, "attn head1 out");
        CHECK(fabsf(o[7] - (w0 * 12 + w1 * 20)) < 1e-3f, "attn head1 out3");
    }

    // ---- attention: GQA (2 query heads share 1 kv head) ----
    {
        AttentionConfig cfg{2, 4, 1};
        f32 q[8] = {1,0,0,0,  0,1,0,0};
        f32 kc[8] = {1,0,0,0,  0,1,0,0};
        f32 vc[8] = {5,6,7,8,  9,10,11,12};
        f32 sc[4], o[8];
        causal_attention(cfg, q, kc, vc, 2, sc, o);
        f32 w0 = expf(0.5f) / (expf(0.5f) + 1.0f), w1 = 1.0f - w0;
        CHECK(fabsf(o[0] - (w0 * 5 + w1 * 9)) < 1e-3f, "gqa head0");
        CHECK(fabsf(o[4] - (w0 * 9 + w1 * 5)) < 1e-3f, "gqa head1 swapped scores");
    }

    // ---- attention: single-token step returns exact V row ----
    {
        AttentionConfig cfg{2, 4, 2};
        KvCache cache;
        cache.reset(1, cfg, 8);
        f32 krow[8] = {1,0,0,0, 0,1,0,0};
        f32 vrow[8] = {5,6,7,8, 9,10,11,12};
        memcpy(cache.k(0, 0), krow, sizeof krow);
        memcpy(cache.v(0, 0), vrow, sizeof vrow);
        cache.advance();
        f32 q[8] = {1,0,0,0, 0,1,0,0};
        f32 sc[2], o[8];
        causal_attention(cfg, q, cache.k(0, 0), cache.v(0, 0), 1, sc, o);
        CHECK(fabsf(o[0] - 5.0f) < 1e-5f && fabsf(o[6] - 11.0f) < 1e-5f, "single token = V row");
    }

    // ---- GGUF synthetic file (GGML order: ne[0]=cols/fastest axis) ----
    FILE* fp = fopen("/tmp/test_model.gguf", "wb");
    CHECK(fp != nullptr, "create gguf");
    if (fp) {
        const u64 NL = 1, NH = 2, HD = 4, DM = 8, VS = 4, KVH = 2, DFF = 12;
        const u32 ver = 3;
        u64 nt = 11, nkv = 8;
        fwrite("GGUF", 4, 1, fp);
        fwrite(&ver, 4, 1, fp);
        fwrite(&nt, 8, 1, fp);
        fwrite(&nkv, 8, 1, fp);
        auto wstr = [&](const char* s) {
            u64 n = strlen(s);
            fwrite(&n, 8, 1, fp);
            fwrite(s, 1, (usize)n, fp);
        };
        auto wkv_i64 = [&](const char* k, i64 v) {
            wstr(k);
            u32 ty = 11;  // I64
            fwrite(&ty, 4, 1, fp);
            fwrite(&v, 8, 1, fp);
        };
        wkv_i64("llama.block_count", (i64)NL);
        wkv_i64("llama.attention.head_count", (i64)NH);
        wkv_i64("llama.attention.head_count_kv", (i64)KVH);
        wkv_i64("llama.embedding_length", (i64)DM);
        wkv_i64("llama.vocab_size", (i64)VS);
        wkv_i64("llama.context_length", 16);
        wkv_i64("llama.feed_forward_length", (i64)DFF);
        {
            wstr("general.alignment");
            u32 ty = 4, v = 32;  // U32
            fwrite(&ty, 4, 1, fp);
            fwrite(&v, 4, 1, fp);
        }

        static f32 emb[VS * DM], nrm[DM], q[NL * DM * DM], kk[NL * KVH * HD * DM],
                    vv[NL * KVH * HD * DM], oo[NL * DM * DM], n1[DM], n2[DM],
                    g1[NL * DFF * DM], g2[NL * DM * DFF], g3[NL * DFF * DM];
        for (usize i = 0; i < VS * DM; ++i) emb[i] = ((f32)((i * 37) % 13) - 6.0f) / 8.0f;
        for (usize i = 0; i < DM; ++i) nrm[i] = n1[i] = n2[i] = 1.0f;
        for (usize i = 0; i < NL * DM * DM; ++i) q[i] = oo[i] = 0.02f * sinf((f32)i);
        for (usize i = 0; i < NL * KVH * HD * DM; ++i) { kk[i] = 0.02f * cosf((f32)i); vv[i] = 0.02f * sinf((f32)(i + 7)); }
        for (usize i = 0; i < NL * DFF * DM; ++i) g1[i] = g3[i] = 0.01f * sinf((f32)(i * 2));
        for (usize i = 0; i < NL * DM * DFF; ++i) g2[i] = 0.01f * cosf((f32)(i * 5));

        struct Ent { const char* nm; u32 nd; u64 ne0, ne1; u32 ty; const void* dat; u64 nb; };
        Ent ents[] = {
            {"token_embd",       2, DM, VS,           0, emb, VS * DM * 4},
            {"output_norm",      1, DM, 1,            0, nrm, DM * 4},
            {"blk.0.attn_norm",  1, DM, 1,            0, n1,  DM * 4},
            {"blk.0.ffn_norm",   1, DM, 1,            0, n2,  DM * 4},
            {"blk.0.attn_q",     2, DM, DM,           0, q,   DM * DM * 4},
            {"blk.0.attn_k",     2, DM, KVH * HD,     0, kk,  KVH * HD * DM * 4},
            {"blk.0.attn_v",     2, DM, KVH * HD,     0, vv,  KVH * HD * DM * 4},
            {"blk.0.attn_output",2, DM, DM,           0, oo,  DM * DM * 4},
            {"blk.0.ffn_gate",   2, DM, DFF,          0, g1,  DFF * DM * 4},
            {"blk.0.ffn_down",   2, DFF, DM,          0, g2,  DM * DFF * 4},
            {"blk.0.ffn_up",     2, DM, DFF,          0, g3,  DFF * DM * 4},
        };
        u64 nent = sizeof(ents) / sizeof(ents[0]);
        u64 cursor = 0;
        for (u64 i = 0; i < nent; ++i) {
            const Ent& e = ents[i];
            wstr(e.nm);
            fwrite(&e.nd, 4, 1, fp);
            fwrite(&e.ne0, 8, 1, fp);
            if (e.nd > 1) fwrite(&e.ne1, 8, 1, fp);
            fwrite(&e.ty, 4, 1, fp);
            fwrite(&cursor, 8, 1, fp);
            cursor += e.nb;
            if (cursor % 32) cursor += 32 - (cursor % 32);
        }
        while (ftell(fp) % 32) fputc(0, fp);
        for (u64 i = 0; i < nent; ++i) {
            const Ent& e = ents[i];
            fwrite(e.dat, 1, (usize)e.nb, fp);
            u64 pad = e.nb % 32 ? 32 - (e.nb % 32) : 0;
            for (u64 p = 0; p < pad; ++p) fputc(0, fp);
        }
        fclose(fp);
    }

    GgufFile gf;
    Str gerr;
    CHECK(gf.open("/tmp/test_model.gguf", &gerr), gerr.c_str());
    if (gf.tensor_count()) {
        printf("gguf tensors=%llu version=%u align=%llu\n",
            (unsigned long long)gf.tensor_count(), gf.version(), (unsigned long long)gf.alignment());
        Tensor e2 = gf.load_tensor("token_embd", &gerr);
        CHECK(e2.data() && e2.rows() == 4 && e2.cols() == 8, "load token_embd");
        if (e2.data()) CHECK(fabsf(e2.data()[0] - emb0_ref()) < 1e-6, "emb val");
    }

    TransformerModel model;
    CHECK(model.load_gguf("/tmp/test_model.gguf", &gerr), gerr.c_str());
    if (model.config().n_layers == 1) {
        const f32* lgp = model.forward(0);
        f32 lg[4]; memcpy(lg, lgp, sizeof lg);
        f32 sum = 0; for (int i = 0; i < 4; ++i) sum += lg[i];
        CHECK(std::isfinite(sum), "forward produces finite logits");
        const f32* lg2 = model.forward(1);
        CHECK(std::isfinite(lg2[0]), "second step finite");
        bool differ = false;
        for (int i = 0; i < 4; ++i) if (fabsf(lg[i] - lg2[i]) > 1e-6f) { differ = true; break; }
        CHECK(differ, "second step differs (kv cache active)");
        printf("logits step0: %.4f %.4f %.4f %.4f\n", lg[0], lg[1], lg[2], lg[3]);
        printf("logits step1: %.4f %.4f %.4f %.4f\n", lg2[0], lg2[1], lg2[2], lg2[3]);
    }
    printf(fails ? "FAILURES: %d\n" : "ALL OK (%d)\n", fails);
    return fails ? 1 : 0;
}
