// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_spm_tokenizer.hpp
//  SentencePiece Unigram tokenizer (LLaMA-style) implemented from scratch on
//  top of the engine's GGUF reader. Loads the vocabulary from the standard
//  GGUF metadata keys (tokenizer.ggml.tokens / .scores / .token_type),
//  segments text with the classic Viterbi decode over piece scores, and
//  detokenizes with byte-fallback reconstruction. Zero dependencies.
//
//  NOTA (pt-PT): suporta modelos GGUF llama-architecture (F32/F16/Q8_0).
//  As especializacoes Q4_K etc. nao sao desquantizadas pelo motor nativo.
// ============================================================================
#pragma once
#include "../tensor_engine/te_gguf.hpp"
#include "../kernel/cg_stl.hpp"
#include <cstdio>
#include <cstring>

namespace cg {
namespace spm {

static const u32 kTokTypeNormal  = 1;
static const u32 kTokTypeUnknown = 2;
static const u32 kTokTypeControl = 3;
static const u32 kTokTypeByte    = 6;
static constexpr f32 kByteFallbackScore = -15.0f;

class Tokenizer {
public:
    bool load(const te::GgufFile& f, Str* err) {
        pieces_.clear(); scores_.clear(); types_.clear();

        const te::GgufKv* model = f.kv("tokenizer.ggml.model");
        if (!model || model->s != "llama") {
            if (err) *err = "tokenizer: unsupported tokenizer.ggml.model";
            return false;
        }
        const te::GgufKv* toks = f.kv("tokenizer.ggml.tokens");
        const te::GgufKv* scs  = f.kv("tokenizer.ggml.scores");
        const te::GgufKv* tts  = f.kv("tokenizer.ggml.token_type");
        if (!toks || toks->vt != te::GgufKv::VT::Arr ||
            !scs || scs->vt != te::GgufKv::VT::Arr ||
            !tts || tts->vt != te::GgufKv::VT::Arr) {
            if (err) *err = "tokenizer: missing vocab arrays in GGUF";
            return false;
        }
        const usize n = toks->arr.size();
        if (n == 0 || n != scs->arr.size() || n != tts->arr.size()) {
            if (err) *err = "tokenizer: vocab array size mismatch";
            return false;
        }
        pieces_.resize(n);
        scores_.resize(n);
        types_.resize(n);
        for (usize i = 0; i < n; ++i) {
            if (toks->arr[i].vt != te::GgufKv::VT::Str ||
                scs->arr[i].vt != te::GgufKv::VT::F32) {
                if (err) *err = "tokenizer: bad vocab element type";
                return false;
            }
            pieces_[i] = toks->arr[i].s;
            scores_[i] = (f32)scs->arr[i].f;
            types_[i]  = (u8)(u64)tts->arr[i].u;
            if (types_[i] == kTokTypeUnknown) unk_ = (u32)i;
            if (types_[i] == kTokTypeControl && pieces_[i] == "<s>") bos_ = (u32)i;
            if (types_[i] == kTokTypeControl && pieces_[i] == "</s>") eos_ = (u32)i;
        }
        // Exact-match map: open addressing over fnv1a64(piece).
        usize cap = 16;
        while (cap < n * 2) cap <<= 1;
        map_cap_ = cap;
        map_state_.resize(map_cap_);
        for (usize i = 0; i < map_cap_; ++i) map_state_[i] = 0;
        map_idx_.resize(map_cap_);
        for (usize i = 0; i < n; ++i) map_insert(pieces_[i], (u32)i);
        return true;
    }

    usize vocab_size() const { return pieces_.size(); }
    u32 bos() const { return bos_; }
    u32 eos() const { return eos_; }
    const Str& piece(u32 id) const { return pieces_[id]; }

    // SentencePiece unigram segmentation with byte fallback.
    void encode(const char* text, Vec<u32>* out) const {
        out->clear();
        // Normalize: prefix with U+2581, inner spaces -> U+2581.
        Str norm;
        norm.append("\xE2\x96\x81", 3);
        for (const char* p = text; *p; ++p) {
            if (*p == ' ') norm.append("\xE2\x96\x81", 3);
            else norm.append(p, 1);
        }
        const usize n = norm.size();
        Vec<f32> dp; Vec<i32> back;
        dp.resize(n + 1); back.resize(n + 1);
        for (usize i = 0; i <= n; ++i) { dp[i] = -1e30f; back[i] = -1; }
        dp[0] = 0.0f;
        for (usize i = 0; i < n; ++i) {
            if (dp[i] <= -1e29f) continue;
            usize max_len = n - i;
            if (max_len > 48) max_len = 48;
            for (usize len = 1; len <= max_len; ++len) {
                const i32 idx = map_find(norm.c_str() + i, len);
                if (idx < 0) continue;
                const f32 cand = dp[i] + scores_[idx];
                if (cand > dp[i + len]) { dp[i + len] = cand; back[i + len] = (i32)i; }
            }
            // Byte fallback: single byte, penalized (guarantees full coverage).
            const f32 cand = dp[i] + kByteFallbackScore;
            if (cand > dp[i + 1]) { dp[i + 1] = cand; back[i + 1] = (i32)i; }
        }
        if (dp[n] <= -1e29f) return;
        Vec<u32> rev;
        usize pos = n;
        while (pos > 0) {
            const i32 prev = back[pos];
            if (prev < 0) break;
            const i32 idx = map_find(norm.c_str() + prev, pos - (usize)prev);
            if (idx >= 0) rev.push((u32)idx);
            else rev.push(byte_fallback_((u8)norm.c_str()[prev]));
            pos = (usize)prev;
        }
        out->push(bos_);
        for (usize i = rev.size(); i-- > 0;) out->push(rev[i]);
    }

    void decode(const Vec<u32>& ids, Str* out) const {
        out->clear();
        bool first = true;
        for (usize i = 0; i < ids.size(); ++i) {
            const u32 id = ids[i];
            if (id >= pieces_.size()) continue;
            if (id == bos_ || id == eos_) continue;
            if (types_[id] == kTokTypeControl || types_[id] == kTokTypeUnknown) continue;
            const Str& pc = pieces_[id];
            if (types_[id] == kTokTypeByte && pc.size() == 6 &&
                pc.c_str()[0] == '<' && pc.c_str()[1] == '0' && pc.c_str()[2] == 'x') {
                const int hi = hexval(pc.c_str()[3]), lo = hexval(pc.c_str()[4]);
                if (hi >= 0 && lo >= 0) {
                    const char b = (char)((hi << 4) | lo);
                    out->append(&b, 1);
                }
                first = false;
                continue;
            }
            // Replace U+2581 with space; strip a leading one.
            for (usize k = 0; k < pc.size();) {
                if (k + 3 <= pc.size() && pc.c_str()[k] == '\xE2' &&
                    pc.c_str()[k+1] == '\x96' && pc.c_str()[k+2] == '\x81') {
                    if (!first) out->append(" ", 1);
                    k += 3;
                    continue;
                }
                out->append(pc.c_str() + k, 1);
                first = false;
                k += 1;
            }
        }
    }

private:
    static int hexval(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    u32 byte_fallback_(u8 b) const {
        char pat[8];
        snprintf(pat, sizeof pat, "<0x%02X>", b);
        const i32 idx = map_find(pat, strlen(pat));
        if (idx >= 0) return (u32)idx;
        return unk_;
    }

    static u64 fnv1a64(const char* s, usize n) {
        u64 h = 0xcbf29ce484222325ull;
        for (usize i = 0; i < n; ++i) { h ^= (u8)s[i]; h *= 0x100000001b3ull; }
        return h;
    }

    void map_insert(const Str& s, u32 idx) {
        u64 h = fnv1a64(s.c_str(), s.size()) & (map_cap_ - 1);
        while (map_state_[h] != 0) h = (h + 1) & (map_cap_ - 1);
        map_state_[h] = 1;
        map_idx_[h] = idx;
    }
    i32 map_find(const char* s, usize n) const {
        u64 h = fnv1a64(s, n) & (map_cap_ - 1);
        while (map_state_[h] != 0) {
            const u32 id = map_idx_[h];
            if (pieces_[id].size() == n && memcmp(pieces_[id].c_str(), s, n) == 0)
                return (i32)id;
            h = (h + 1) & (map_cap_ - 1);
        }
        return -1;
    }

    Vec<Str> pieces_;
    Vec<f32> scores_;
    Vec<u8> types_;
    u32 unk_ = 0, bos_ = 1, eos_ = 2;
    usize map_cap_ = 0;
    Vec<u8> map_state_;
    Vec<u32> map_idx_;
};

} // namespace spm
} // namespace cg
