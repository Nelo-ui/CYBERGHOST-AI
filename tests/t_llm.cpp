// ============================================================================
//  CYBERGHOST AI -- tests/t_llm.cpp
//  End-to-end validation of the native LLM path with a SYNTHETIC llama
//  GGUF written byte-by-byte in this test:
//    GGUF v3 + ARRAY kvs (tokenizer vocab) -> GgufFile reader,
//    SPM unigram tokenizer (encode/decode round trip),
//    TransformerModel::load_gguf + forward + argmax generation.
//  No external files, no network, no dependencies.
// ============================================================================
#include "../tensor_engine/te_transformer.hpp"
#include "../tensor_engine/te_gguf.hpp"
#include "../platform_android/cg_spm_tokenizer.hpp"
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>

using namespace cg;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++g_fail; } \
} while (0)

// --- GGUF writer helpers ----------------------------------------------------
static void w_u32(FILE* f, u32 v) { fwrite(&v, 4, 1, f); }
static void w_u64(FILE* f, u64 v) { fwrite(&v, 8, 1, f); }
static void w_f32(FILE* f, f32 v) { fwrite(&v, 4, 1, f); }
static void w_i32(FILE* f, i32 v) { fwrite(&v, 4, 1, f); }
static void w_str(FILE* f, const char* s) {
    const u64 n = strlen(s);
    w_u64(f, n);
    fwrite(s, 1, n, f);
}
static void w_kv_u32(FILE* f, const char* k, u32 v) {
    w_str(f, k); w_u32(f, 4); w_u32(f, v);
}
static void w_kv_f32(FILE* f, const char* k, f32 v) {
    w_str(f, k); w_u32(f, 8); w_f32(f, v);
}
static void w_kv_str(FILE* f, const char* k, const char* v) {
    w_str(f, k); w_u32(f, 11); w_str(f, v);
}
static void w_kv_arr_str(FILE* f, const char* k, const Vec<Str>& v) {
    w_str(f, k); w_u32(f, 12); w_u32(f, 11); w_u64(f, v.size());
    for (usize i = 0; i < v.size(); ++i) w_str(f, v[i].c_str());
}
static void w_kv_arr_f32(FILE* f, const char* k, const Vec<f32>& v) {
    w_str(f, k); w_u32(f, 12); w_u32(f, 8); w_u64(f, v.size());
    for (usize i = 0; i < v.size(); ++i) w_f32(f, v[i]);
}
static void w_kv_arr_i32(FILE* f, const char* k, const Vec<i32>& v) {
    w_str(f, k); w_u32(f, 12); w_u32(f, 5); w_u64(f, v.size());
    for (usize i = 0; i < v.size(); ++i) w_i32(f, v[i]);
}

int main() {
    printf("[1] synthetic llama GGUF + tokenizer + transformer\n");

    // Tiny llama config: 2 layers, 2 heads, d_model 16, d_ff 32, vocab 16.
    const usize VOCAB = 16, DM = 16, DFF = 32, LAYERS = 2, HEADS = 2;
    const char* kPieces[16] = {
        "<unk>", "<s>", "</s>", "\xE2\x96\x81" "hello", "\xE2\x96\x81" "world",
        "\xE2\x96\x81" "a", "\xE2\x96\x81" "b", "\xE2\x96\x81" "c", "\xE2\x96\x81" "d",
        "\xE2\x96\x81" "e", "\xE2\x96\x81" "f", "\xE2\x96\x81" "g", "\xE2\x96\x81" "h",
        "\xE2\x96\x81" "i", "\xE2\x96\x81" "j", "."
    };

    Str path = "/tmp/cgllm_test.gguf";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { printf("  FAIL cannot create test file\n"); return 1; }

    const u64 N_KV = 14, N_TENSORS = 2 + LAYERS * 9;
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);            // version
    w_u64(f, N_TENSORS);
    w_u64(f, N_KV);

    w_kv_u32(f, "general.alignment", 32);
    w_kv_u32(f, "llama.block_count", (u32)LAYERS);
    w_kv_u32(f, "llama.attention.head_count", (u32)HEADS);
    w_kv_u32(f, "llama.attention.head_count_kv", (u32)HEADS);
    w_kv_u32(f, "llama.embedding_length", (u32)DM);
    w_kv_u32(f, "llama.vocab_size", (u32)VOCAB);
    w_kv_u32(f, "llama.context_length", 64);
    w_kv_u32(f, "llama.feed_forward_length", (u32)DFF);
    w_kv_f32(f, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    w_kv_f32(f, "llama.rope.freq_base", 10000.0f);
    w_kv_str(f, "tokenizer.ggml.model", "llama");

    Vec<Str> tok; Vec<f32> sco; Vec<i32> tty;
    for (usize i = 0; i < VOCAB; ++i) {
        tok.push(Str(kPieces[i]));
        sco.push(i < 3 ? 0.0f : -3.0f - 0.1f * (f32)i);
        tty.push(i == 0 ? 2 : (i < 3 ? 3 : 1));
    }
    w_kv_arr_str(f, "tokenizer.ggml.tokens", tok);
    w_kv_arr_f32(f, "tokenizer.ggml.scores", sco);
    w_kv_arr_i32(f, "tokenizer.ggml.token_type", tty);

    // Tensors (rows x cols in engine order; GGUF stores ne0=cols fastest).
    auto fill = [](usize rows, usize cols, usize salt) {
        Vec<f32> d; d.resize(rows * cols);
        for (usize i = 0; i < d.size(); ++i)
            d[i] = ((f32)((i * 7 + salt * 13) % 9) - 4.0f) * 0.05f;
        return d;
    };
    u64 off = 0;
    struct Rec { Str name; u64 ne0, ne1; u64 off; Vec<f32> data; };
    Vec<Rec> recs;
    auto add = [&](const char* name, usize rows, usize cols, usize salt) {
        Rec r; r.name = name; r.ne0 = cols; r.ne1 = rows; r.off = off;
        r.data = fill(rows, cols, salt);
        off += rows * cols * 4;
        off = (off + 31) & ~(u64)31;
        recs.push((Rec&&)r);
    };
    add("token_embd", VOCAB, DM, 1);
    add("output_norm", 1, DM, 2);
    for (usize l = 0; l < LAYERS; ++l) {
        char nm[48];
        snprintf(nm, sizeof nm, "blk.%zu.attn_norm", l); add(nm, 1, DM, 3 + l);
        snprintf(nm, sizeof nm, "blk.%zu.ffn_norm", l);  add(nm, 1, DM, 4 + l);
        snprintf(nm, sizeof nm, "blk.%zu.attn_q", l);    add(nm, DM, DM, 5 + l);
        snprintf(nm, sizeof nm, "blk.%zu.attn_k", l);    add(nm, DM, DM, 7 + l);
        snprintf(nm, sizeof nm, "blk.%zu.attn_v", l);    add(nm, DM, DM, 9 + l);
        snprintf(nm, sizeof nm, "blk.%zu.attn_output", l); add(nm, DM, DM, 11 + l);
        snprintf(nm, sizeof nm, "blk.%zu.ffn_gate", l);  add(nm, DFF, DM, 13 + l);
        snprintf(nm, sizeof nm, "blk.%zu.ffn_down", l);  add(nm, DM, DFF, 15 + l);
        snprintf(nm, sizeof nm, "blk.%zu.ffn_up", l);    add(nm, DFF, DM, 17 + l);
    }
    for (usize i = 0; i < recs.size(); ++i) {
        const Rec& r = recs[i];
        w_str(f, r.name.c_str());
        w_u32(f, r.ne1 ? 2 : 1);
        w_u64(f, r.ne0);
        if (r.ne1) w_u64(f, r.ne1);
        w_u32(f, 0);          // F32
        w_u64(f, r.off);
    }
    // Pad to 32, then tensor payloads at their recorded offsets.
    const long pos = ftell(f);
    const long pad = (32 - (pos % 32)) % 32;
    for (long i = 0; i < pad; ++i) fputc(0, f);
    for (usize i = 0; i < recs.size(); ++i) {
        const Rec& r = recs[i];
        const long want = (long)r.off;
        const long cur = ftell(f) - (pos + pad);
        for (long j = cur; j < want; ++j) fputc(0, f);
        fwrite(r.data.data(), 4, r.data.size(), f);
    }
    fclose(f);

    // --- Reader + array KVs -------------------------------------------------
    Str err;
    te::GgufFile gf;
    if (!gf.open(path.c_str(), &err)) { printf("  FAIL open: %s\n", err.c_str()); return 1; }
    printf("  OK  GgufFile opens synthetic GGUF\n");
    const te::GgufKv* toks = gf.kv("tokenizer.ggml.tokens");
    CHECK(toks && toks->vt == te::GgufKv::VT::Arr && toks->arr.size() == VOCAB,
          "array KV read back (tokens)");
    const te::GgufKv* scs = gf.kv("tokenizer.ggml.scores");
    CHECK(scs && scs->arr.size() == VOCAB && scs->arr[3].f < -2.0f,
          "array KV read back (scores)");

    // --- Tokenizer round trip ----------------------------------------------
    spm::Tokenizer tk;
    CHECK(tk.load(gf, &err), "SPM tokenizer loads from GGUF arrays");
    Vec<u32> ids;
    tk.encode("hello world", &ids);
    CHECK(ids.size() == 3 && ids[0] == tk.bos() && ids[1] == 3 && ids[2] == 4,
          "encode 'hello world' -> [bos, _hello, _world]");
    Str dec;
    tk.decode(ids, &dec);
    CHECK(dec == "hello world", "decode round trip");

    // --- Transformer inference ---------------------------------------------
    te::TransformerModel model;
    CHECK(model.load_gguf(path.c_str(), &err), "TransformerModel::load_gguf");
    if (err.size()) printf("  err: %s\n", err.c_str());

    bool finite = true;
    const f32* lg = model.forward(tk.bos());
    for (usize i = 0; i < model.config().vocab_size; ++i)
        if (!std::isfinite(lg[i])) finite = false;
    CHECK(finite, "forward(BOS) logits finite");

    // Greedy generation of up to 8 tokens; ids decode to text.
    Vec<u32> gen;
    gen.push(tk.bos());
    u32 last = tk.bos();
    for (int s = 0; s < 8; ++s) {
        const f32* l2 = model.forward(last);
        u32 best = 0;
        for (usize i = 1; i < model.config().vocab_size; ++i)
            if (l2[i] > l2[best]) best = (u32)i;
        if (best == tk.eos()) break;
        gen.push(best);
        last = best;
    }
    CHECK(gen.size() >= 2 && gen.size() <= 9, "greedy generation runs");
    Str out;
    tk.decode(gen, &out);
    CHECK(!out.empty(), "generation detokenizes to text");

    // --- Sampler -------------------------------------------------------------
    // top_k=1 + tiny temperature must be equivalent to argmax.
    const f32* lg3 = model.forward(tk.bos());
    u32 sbest = 0;
    for (usize i = 1; i < model.config().vocab_size; ++i)
        if (lg3[i] > lg3[sbest]) sbest = (u32)i;
    te::Sampler sm;
    sm.temperature = 0.001f; sm.top_k = 1; sm.top_p = 1.0f;
    sm.seed(12345);
    u32 s1 = sm.sample(lg3, model.config().vocab_size, nullptr, 0);
    u32 s2 = sm.sample(lg3, model.config().vocab_size, nullptr, 0);
    // Ties are legal draws, so require max-logit equivalence, not id equality.
    CHECK(lg3[s1] >= lg3[sbest] - 1e-6f && lg3[s2] >= lg3[sbest] - 1e-6f,
          "Sampler top_k=1 matches argmax (tie-safe)");
    // Repeat penalty: penalize the argmax token and ensure the draw changes.
    sm.temperature = 1.0f; sm.top_k = 4; sm.top_p = 1.0f; sm.repeat_penalty = 50.0f;
    u32 recent[1] = { sbest };
    bool changed = false;
    for (int t = 0; t < 16 && !changed; ++t)
        changed = sm.sample(lg3, model.config().vocab_size, recent, 1) != sbest;
    CHECK(changed, "Sampler repeat penalty shifts distribution");

    // Context reset + second generation (KV cache reuse safety).
    model.reset();
    const f32* lg2 = model.forward(tk.bos());
    CHECK(std::isfinite(lg2[0]), "reset() clears context");

    remove(path.c_str());

    if (g_fail) { printf("FAILURES: %d\n", g_fail); return 1; }
    printf("ALL OK\n");
    return 0;
}
