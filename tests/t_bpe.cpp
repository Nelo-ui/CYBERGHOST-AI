// ============================================================================
//  CYBERGHOST AI -- tests/t_bpe.cpp
//  Validates the GPT-2 byte-level BPE tokenizer with a synthetic GGUF:
//    vocab of byte pieces + merged pieces, merges by rank, one control token.
//  Checks: merge ordering, leading-space (Ġ) mapping, round trip, specials.
//  No external files, no network, no dependencies.
// ============================================================================
#include "../platform_android/cg_bpe_tokenizer.hpp"
#include "../tensor_engine/te_gguf.hpp"
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstring>

using namespace cg;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++g_fail; } \
} while (0)

static void w_u32(FILE* f, u32 v) { fwrite(&v, 4, 1, f); }
static void w_u64(FILE* f, u64 v) { fwrite(&v, 8, 1, f); }
static void w_i32(FILE* f, i32 v) { fwrite(&v, 4, 1, f); }
static void w_str(FILE* f, const char* s) {
    const u64 n = strlen(s);
    w_u64(f, n);
    fwrite(s, 1, n, f);
}
static void w_kv_str(FILE* f, const char* k, const char* v) {
    w_str(f, k); w_u32(f, 11); w_str(f, v);
}
static void w_kv_arr_str(FILE* f, const char* k, const Vec<Str>& v) {
    w_str(f, k); w_u32(f, 12); w_u32(f, 11); w_u64(f, v.size());
    for (usize i = 0; i < v.size(); ++i) w_str(f, v[i].c_str());
}
static void w_kv_arr_i32(FILE* f, const char* k, const Vec<i32>& v) {
    w_str(f, k); w_u32(f, 12); w_u32(f, 5); w_u64(f, v.size());
    for (usize i = 0; i < v.size(); ++i) w_i32(f, v[i]);
}

int main() {
    printf("[1] synthetic gpt2 BPE GGUF + tokenizer\n");

    // Vocab: single bytes (self-mapped) + merged pieces + one control token.
    const char* pieces[] = {
        "h", "e", "l", "o", "\xC4\xA0" /* GPT-2 space = U+0120 */,
        "he", "hel", "hell", "hello", "\xC4\xA0" "hello",
        "<|im_end|>"
    };
    const i32 types[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3};
    const char* merges[] = {
        "h e", "he l", "hel l", "hell o",
        "\xC4\xA0 hello"
    };
    const usize N = sizeof(pieces) / sizeof(pieces[0]);

    Str path = "/tmp/cgbpe_test.gguf";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { printf("  FAIL cannot create test file\n"); return 1; }
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);                 // version
    w_u64(f, 0);                 // tensors
    w_u64(f, 4);                 // kvs
    w_kv_str(f, "tokenizer.ggml.model", "gpt2");
    Vec<Str> tp; Vec<i32> tt;
    for (usize i = 0; i < N; ++i) { tp.push(Str(pieces[i])); tt.push(types[i]); }
    w_kv_arr_str(f, "tokenizer.ggml.tokens", tp);
    w_kv_arr_i32(f, "tokenizer.ggml.token_type", tt);
    Vec<Str> mg;
    for (usize i = 0; i < sizeof(merges) / sizeof(merges[0]); ++i)
        mg.push(Str(merges[i]));
    w_kv_arr_str(f, "tokenizer.ggml.merges", mg);
    // Pad so the aligned data section stays inside the file (0 tensors).
    const long pos = ftell(f);
    for (long i = pos; i < (long)((pos + 31) & ~31L); ++i) fputc(0, f);
    fclose(f);

    Str err;
    te::GgufFile gf;
    if (!gf.open(path.c_str(), &err)) {
        printf("  FAIL open: %s\n", err.c_str());
        return 1;
    }
    printf("  OK  GgufFile opens synthetic GGUF\n");

    bpe::Tokenizer tk;
    CHECK(tk.load(gf, &err), "BPE tokenizer loads from GGUF arrays");
    if (!tk.loaded()) return 1;

    // ids
    u32 id_hello = 8, id_gspace_hello = 9, id_he = 5, id_eos = 10;
    CHECK(tk.piece_of(id_hello) == "hello", "vocab id sanity");

    // encode without leading space: full merge chain to "hello".
    Vec<u32> ids;
    tk.encode("hello", &ids);
    CHECK(ids.size() == 1 && ids[0] == id_hello, "encode 'hello' -> [hello]");

    // encode with leading space: byte ' ' -> U+0120 then merged with hello.
    tk.encode(" hello", &ids);
    CHECK(ids.size() == 1 && ids[0] == id_gspace_hello, "encode ' hello' -> [Ġhello]");

    // partial word "he" merges via rank 0 only.
    tk.encode("he", &ids);
    CHECK(ids.size() == 1 && ids[0] == id_he, "encode 'he' -> [he]");

    // 'l' repeated: "hell" chain; single chars when no merge applies.
    tk.encode("l", &ids);
    CHECK(ids.size() == 1 && ids[0] == 2, "encode 'l' -> [l]");

    // Special token is emitted directly as one id.
    tk.encode("<|im_end|>", &ids);
    CHECK(ids.size() == 1 && ids[0] == id_eos && tk.eos() == id_eos,
          "special token encodes as control id");

    // Round trip.
    tk.encode("hello hello", &ids);
    Str dec;
    tk.decode(ids, &dec);
    CHECK(dec == "hello hello", "decode round trip 'hello hello'");

    // Control tokens are not detokenized into text.
    Vec<u32> with_eos;
    with_eos.push(id_hello);
    with_eos.push(id_eos);
    tk.decode(with_eos, &dec);
    CHECK(dec == "hello", "control token dropped on decode");

    // Determinism.
    Vec<u32> a, b;
    tk.encode("hello hello", &a);
    tk.encode("hello hello", &b);
    CHECK(a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * 4) == 0,
          "encode is deterministic");

    remove(path.c_str());

    if (g_fail) { printf("FAILURES: %d\n", g_fail); return 1; }
    printf("ALL OK\n");
    return 0;
}
