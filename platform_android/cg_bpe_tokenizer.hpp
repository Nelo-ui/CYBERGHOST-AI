// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_bpe_tokenizer.hpp
//  GPT-2 style byte-level BPE tokenizer (Qwen2 / Qwen3 family) implemented
//  from scratch on top of the engine's GGUF reader. Loads the vocabulary from
//  the standard GGUF metadata keys (tokenizer.ggml.tokens / .merges /
//  .token_type), pre-tokenizes with an ASCII approximation of the GPT-2
//  pattern, applies byte-to-unicode mapping, then greedily merges by rank.
//  Zero dependencies.
//
//  NOTA (pt-PT): usado para modelos GGUF com tokenizer "gpt2" (Qwen2/3).
//  O pre-tokenizador e uma aproximacao ASCII; a segmentacao de texto com
//  acentos/pontuacao Unicode pode diferir ligeiramente do original.
// ============================================================================
#pragma once
#include "../tensor_engine/te_gguf.hpp"
#include "../kernel/cg_stl.hpp"
#include <cstring>

namespace cg {
namespace bpe {

static const u32 kTokTypeNormal  = 1;
static const u32 kTokTypeControl = 3;
static const u32 kTokTypeByte    = 6;

// GPT-2 byte -> unicode char (UTF-8) table, computed per the original recipe:
// printable/latin ranges map to themselves, the rest to 0x100 + n.
static usize byte_to_unicode(u8 b, char out[4]) {
    u32 cp;
    if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
        cp = b;
    } else {
        static u8 table[256];
        static bool init = false;
        if (!init) {
            u8 n = 0;
            for (int i = 0; i < 256; ++i) {
                u8 c = (u8)i;
                if ((c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) ||
                    (c >= 0xAE && c <= 0xFF)) continue;
                table[c] = n++;
            }
            init = true;
        }
        cp = 0x100 + table[b];
    }
    // UTF-8 encode cp.
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

// Inverse map: unicode codepoint -> original byte, or 0xFF.. none.
static u32 unicode_to_byte(u32 cp) {
    if ((cp >= '!' && cp <= '~') || (cp >= 0xA1 && cp <= 0xAC) || (cp >= 0xAE && cp <= 0xFF))
        return cp;
    if (cp >= 0x100 && cp < 0x100 + 256) {
        static u8 table[256];
        static bool init = false;
        if (!init) {
            u8 n = 0;
            for (int i = 0; i < 256; ++i) {
                u8 c = (u8)i;
                if ((c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) ||
                    (c >= 0xAE && c <= 0xFF)) continue;
                table[c] = n++;
            }
            init = true;
        }
        for (int i = 0; i < 256; ++i) {
            u8 c = (u8)i;
            if ((c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) ||
                (c >= 0xAE && c <= 0xFF)) continue;
            if (table[c] == (u8)(cp - 0x100)) return (u32)c;
        }
    }
    return 0xFFFFFFFFu;
}

static u64 str_hash(const char* s, usize n) {
    u64 h = 1469598103934665603ull;
    for (usize i = 0; i < n; ++i) { h ^= (u8)s[i]; h *= 1099511628211ull; }
    return h;
}

class Tokenizer {
public:
    bool load(const te::GgufFile& f, Str* err) {
        const te::GgufKv* model = f.kv("tokenizer.ggml.model");
        if (!model || model->s != "gpt2") {
            if (err) *err = "tokenizer: not a gpt2 BPE model";
            return false;
        }
        const te::GgufKv* toks = f.kv("tokenizer.ggml.tokens");
        const te::GgufKv* mrg  = f.kv("tokenizer.ggml.merges");
        const te::GgufKv* tts  = f.kv("tokenizer.ggml.token_type");
        if (!toks || toks->vt != te::GgufKv::VT::Arr ||
            !mrg || mrg->vt != te::GgufKv::VT::Arr) {
            if (err) *err = "tokenizer: missing BPE metadata";
            return false;
        }
        const usize n = toks->arr.size();
        pieces_.clear(); types_.clear();
        for (usize i = 0; i < n; ++i) pieces_.push(toks->arr[i].s);
        types_.resize(n);
        for (usize i = 0; i < n; ++i)
            types_[i] = (tts && tts->vt == te::GgufKv::VT::Arr && i < tts->arr.size())
                        ? (u32)tts->arr[i].i : (u32)kTokTypeNormal;

        // token string -> id map (hash; verified by string compare).
        tok_map_.clear();
        for (usize i = 0; i < n; ++i) {
            u64 h = str_hash(pieces_[i].c_str(), pieces_[i].size());
            bool fresh = false;
            u32& slot = tok_map_.get_or_insert(h, &fresh);
            if (fresh) slot = (u32)i;
            // On hash collision keep the first; encode() verifies via
            // piece compare and falls back to byte-by-byte otherwise.
        }

        // merges: "a b" -> rank. Keyed by (id_a << 32 | id_b).
        merge_rank_.clear();
        for (usize i = 0; i < mrg->arr.size(); ++i) {
            const Str& m = mrg->arr[i].s;
            usize space = find_space(m);
            if (space == (usize)-1 || space == 0 || space + 1 >= m.size()) continue;
            u64 ha = str_hash(m.c_str(), space);
            u64 hb = str_hash(m.c_str() + space + 1, m.size() - space - 1);
            const u32* ia = tok_map_.find(ha);
            const u32* ib = tok_map_.find(hb);
            if (!ia || !ib) continue;
            u64 key = ((u64)*ia << 32) | (u64)*ib;
            bool fresh = false;
            u32& rank = merge_rank_.get_or_insert(key, &fresh);
            if (fresh) rank = (u32)i;
        }

        // Special tokens: first control = BOS-ish, we also scan for eos-like
        // "<|im_end|>" / "</s>" / "<|endoftext|>".
        bos_ = 0xFFFFFFFFu; eos_ = 0xFFFFFFFFu;
        for (usize i = 0; i < n; ++i) {
            if (types_[i] != kTokTypeControl) continue;
            const Str& s = pieces_[i];
            if (eos_ == 0xFFFFFFFFu &&
                (s == "<|im_end|>" || s == "</s>" || s == "<|endoftext|>" ||
                 s == "<|end|>" || s == "<|eot_id|>"))
                eos_ = (u32)i;
            if (bos_ == 0xFFFFFFFFu && s == "<|im_start|>") bos_ = (u32)i;
        }
        // Fallback: first control token as eos anchor.
        if (eos_ == 0xFFFFFFFFu) {
            for (usize i = 0; i < n; ++i)
                if (types_[i] == kTokTypeControl) { eos_ = (u32)i; break; }
        }
        loaded_ = true;
        return true;
    }

    usize vocab_size() const { return pieces_.size(); }
    u32 bos() const { return bos_; }
    u32 eos() const { return eos_; }
    bool loaded() const { return loaded_; }
    u32 type_of(u32 id) const { return id < types_.size() ? types_[id] : 0; }
    const Str& piece_of(u32 id) const { return pieces_[id]; }

    // Splits text into special-token ids and raw segments, encodes each
    // segment with BPE. Output is a flat id stream.
    void encode(const char* text, Vec<u32>* out) const {
        out->clear();
        if (!loaded_) return;
        const usize len = strlen(text);
        usize i = 0;
        Str seg;
        auto flush = [&]() {
            if (!seg.empty()) { bpe_segment(seg.c_str(), seg.size(), out); seg.clear(); }
        };
        while (i < len) {
            // Longest special token match at this position.
            i32 hit = -1;
            usize hit_len = 0;
            for (usize t = 0; t < pieces_.size(); ++t) {
                if (types_[t] != kTokTypeControl) continue;
                usize pl = pieces_[t].size();
                if (pl > hit_len && i + pl <= len &&
                    memcmp(text + i, pieces_[t].c_str(), pl) == 0) {
                    hit = (i32)t; hit_len = pl;
                }
            }
            if (hit >= 0) {
                flush();
                out->push((u32)hit);
                i += hit_len;
                continue;
            }
            // Pre-tokenizer: accumulate one GPT-2-ish chunk.
            usize start = i;
            if (text[i] == ' ' && i + 1 < len && is_word(text[i + 1])) {
                ++i;
                while (i < len && is_word(text[i])) ++i;
            } else if (is_word(text[i])) {
                while (i < len && is_word(text[i])) ++i;
            } else if (is_digit(text[i])) {
                while (i < len && is_digit(text[i])) ++i;
            } else if (text[i] == ' ') {
                while (i < len && text[i] == ' ') ++i;
            } else {
                while (i < len && !is_word(text[i]) && !is_digit(text[i]) &&
                       text[i] != ' ')
                    ++i;
                if (i == start) ++i;   // safety
            }
            seg.append(text + start, i - start);
        }
        flush();
    }

    void decode(const Vec<u32>& ids, Str* out) const {
        out->clear();
        if (!loaded_) return;
        for (usize i = 0; i < ids.size(); ++i) {
            const u32 id = ids[i];
            if (id >= pieces_.size()) continue;
            if (types_[id] == kTokTypeControl) continue;   // no literal specials
            const Str& p = pieces_[id];
            // Walk UTF-8 codepoints of the piece, map back to raw bytes.
            usize j = 0;
            while (j < p.size()) {
                u8 c = (u8)p.c_str()[j];
                u32 cp;
                usize adv;
                if (c < 0x80) { cp = c; adv = 1; }
                else if ((c >> 5) == 0x6) {
                    cp = ((u32)(c & 0x1F)) << 6;
                    if (j + 1 < p.size()) cp |= (u8)p.c_str()[j + 1] & 0x3F;
                    adv = 2;
                } else {
                    cp = ((u32)(c & 0x0F)) << 12;
                    if (j + 1 < p.size()) cp |= ((u32)((u8)p.c_str()[j + 1] & 0x3F)) << 6;
                    if (j + 2 < p.size()) cp |= (u8)p.c_str()[j + 2] & 0x3F;
                    adv = 3;
                }
                u32 b = unicode_to_byte(cp);
                if (b != 0xFFFFFFFFu) out->append_char((char)b);
                else out->append(p.c_str() + j, adv);   // raw passthrough (UTF-8 text pieces)
                j += adv;
            }
        }
    }

private:
    static bool is_word(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (u8)c >= 0x80;
    }
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    static usize find_space(const Str& s) {
        for (usize i = 0; i < s.size(); ++i)
            if (s.c_str()[i] == ' ') return i;
        return (usize)-1;
    }

    const u32* lookup(const char* s, usize n) const {
        u64 h = str_hash(s, n);
        const u32* id = tok_map_.find(h);
        if (id && *id < pieces_.size() &&
            pieces_[*id].size() == n &&
            memcmp(pieces_[*id].c_str(), s, n) == 0)
            return id;
        return nullptr;
    }

    // BPE over one pre-token: bytes -> unicode chars -> initial ids -> merges.
    void bpe_segment(const char* text, usize n, Vec<u32>* out) const {
        // Byte-level unicode mapping.
        Str uni;
        for (usize i = 0; i < n; ++i) {
            char buf[4];
            usize k = byte_to_unicode((u8)text[i], buf);
            uni.append(buf, k);
        }
        // Initial symbols: single unicode chars resolved to token ids.
        Vec<u32> sym;
        usize i = 0;
        while (i < uni.size()) {
            u8 c = (u8)uni.c_str()[i];
            usize adv = c < 0x80 ? 1 : ((c >> 5) == 0x6 ? 2 : 3);
            const u32* id = lookup(uni.c_str() + i, adv);
            if (!id) { ++i; continue; }   // skip unmappable char
            sym.push(*id);
            i += adv;
        }
        if (!sym.size()) return;

        // Greedy pair merging by rank.
        while (sym.size() >= 2) {
            u32 best_rank = 0xFFFFFFFFu;
            usize best_at = 0;
            for (usize j = 0; j + 1 < sym.size(); ++j) {
                u64 key = ((u64)sym[j] << 32) | (u64)sym[j + 1];
                const u32* r = merge_rank_.find(key);
                if (r && *r < best_rank) { best_rank = *r; best_at = j; }
            }
            if (best_rank == 0xFFFFFFFFu) break;
            u32 right_id = sym[best_at + 1];
            Str merged = pieces_[sym[best_at]];
            merged.append(pieces_[right_id]);
            const u32* mid = lookup(merged.c_str(), merged.size());
            if (!mid) break;
            sym[best_at] = *mid;
            for (usize j = best_at + 1; j + 1 < sym.size(); ++j) sym[j] = sym[j + 1];
            sym.resize(sym.size() - 1);
        }
        for (usize j = 0; j < sym.size(); ++j) out->push(sym[j]);
    }

    Vec<Str> pieces_;
    Vec<u32> types_;
    HashMap<u32> tok_map_;
    HashMap<u32> merge_rank_;
    u32 bos_ = 0xFFFFFFFFu;
    u32 eos_ = 0xFFFFFFFFu;
    bool loaded_ = false;
};

} // namespace bpe
} // namespace cg
