// ============================================================================
//  CYBERGHOST AI -- tests/t_chat.cpp
//  End-to-end smoke test of the conversational engine (cg_chat_engine.hpp):
//  loads the synthetic llama GGUF, runs one async generate() turn and one
//  follow-up turn (history reuse), asserts streaming text appears.
// ============================================================================
#include "../platform_android/cg_chat_engine.hpp"
#include "../tensor_engine/te_gguf.hpp"
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstring>
#include <unistd.h>

using namespace cg;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++g_fail; } \
} while (0)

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

static f32 rnd(u32* st) {
    *st = *st * 1103515245u + 12345u;
    return ((f32)((*st >> 16) & 0x7FFF) / 16384.0f - 1.0f) * 0.5f;
}
static Vec<f32> fill(usize rows, usize cols, u32 salt) {
    u32 st = salt * 7919u + 13u;
    Vec<f32> v;
    v.resize(rows * cols);
    for (usize i = 0; i < v.size(); ++i) v[i] = rnd(&st);
    return v;
}

int main() {
    printf("[1] chat engine: load + async generation\n");
    const usize VOCAB = 16, DM = 16, DFF = 32, LAYERS = 2, HEADS = 2;
    const char* kPieces[16] = {
        "<unk>", "<s>", "</s>", "▁hello", "▁world",
        "▁a", "▁b", "▁c", "▁d", "▁e", "▁f", "▁g", "▁h", "▁i", "▁j", "."
    };
    Str path = "/tmp/cgchat_test.gguf";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { printf("  FAIL cannot create test file\n"); return 1; }
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);
    w_u64(f, 2 + LAYERS * 9);
    w_u64(f, 14);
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
        w_u32(f, 0);
        w_u64(f, r.off);
    }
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

    chat::Engine eng;
    Str err;
    CHECK(eng.load(path.c_str(), &err), "Engine::load (SPM + llama)");
    CHECK(eng.loaded(), "engine reports loaded");
    CHECK(eng.state() == chat::ST_IDLE, "state IDLE after load");

    eng.generate("hello", 12);
    CHECK(eng.state() == chat::ST_GENERATING, "async generation starts");

    // Wait up to 10 s for completion.
    int waited = 0;
    while (eng.state() == chat::ST_GENERATING && waited < 10000) {
        usleep(20000);
        waited += 20;
    }
    CHECK(eng.state() == chat::ST_IDLE, "generation completes");
    Str reply(eng.reply_text());
    CHECK(!reply.empty(), "reply text is non-empty");
    CHECK(eng.history_count() == 2, "history has user+assistant turns");

    // Second turn (exercises history re-encode + reset).
    eng.generate("world", 12);
    waited = 0;
    while (eng.state() == chat::ST_GENERATING && waited < 10000) {
        usleep(20000);
        waited += 20;
    }
    CHECK(eng.state() == chat::ST_IDLE, "second turn completes");
    CHECK(eng.history_count() == 4, "history accumulates");

    eng.clear_history();
    CHECK(eng.history_count() == 0, "clear_history empties context");

    eng.unload();
    CHECK(!eng.loaded(), "unload releases tokenizer/model");

    remove(path.c_str());
    if (g_fail) { printf("FAILURES: %d\n", g_fail); return 1; }
    printf("ALL OK\n");
    return 0;
}
