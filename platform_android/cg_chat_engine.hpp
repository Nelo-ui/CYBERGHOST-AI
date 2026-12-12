// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_chat_engine.hpp
//  On-device conversational assistant: wraps the native transformer runtime
//  with an SPM (llama) or BPE (qwen2) tokenizer, a ChatML prompt template,
//  and a background generation thread. Zero dependencies (pthreads only).
//
//  NOTA (pt-PT): a geracao corre numa thread de trabalho; a UI consulta
//  apenas o estado (mutex + flags). Nunca chamar generate() de duas threads.
// ============================================================================
#pragma once
#include "../tensor_engine/te_transformer.hpp"
#include "../tensor_engine/te_gguf.hpp"
#include "cg_spm_tokenizer.hpp"
#include "cg_bpe_tokenizer.hpp"
#include <pthread.h>
#include <cstring>
#include <cstdio>

namespace cg {
namespace chat {

enum State : u32 {
    ST_IDLE = 0,
    ST_LOADING,
    ST_GENERATING,
    ST_ERROR,
};

struct ChatMsg {
    bool user;
    Str text;
};

class Engine {
public:
    ~Engine() { unload(); }

    // ---- Model lifecycle ----------------------------------------------------
    bool load(const char* path, Str* err) {
        pthread_mutex_lock(&mu_);
        state_ = ST_LOADING;
        last_error_.clear();
        pthread_mutex_unlock(&mu_);

        te::GgufFile f;
        if (!f.open(path, err)) { set_error(err ? err->c_str() : "open failed"); return false; }
        const te::GgufKv* tkv = f.kv("tokenizer.ggml.model");
        Str tmodel = tkv ? tkv->s : Str("llama");

        Vec<Msg> empty;
        (void)empty;
        if (tmodel == "gpt2") {
            bpe::Tokenizer* t = new bpe::Tokenizer();
            if (!t->load(f, err)) {
                delete t;
                set_error(err ? err->c_str() : "BPE load failed");
                return false;
            }
            unload();
            bpe_ = t;
            spm_ = nullptr;
        } else {
            spm::Tokenizer* t = new spm::Tokenizer();
            if (!t->load(f, err)) {
                delete t;
                set_error(err ? err->c_str() : "SPM load failed");
                return false;
            }
            unload();
            spm_ = t;
            bpe_ = nullptr;
        }
        if (!model_.load_gguf(path, err)) {
            // Leave a consistent state: no tokenizer without a model.
            delete spm_; spm_ = nullptr;
            delete bpe_; bpe_ = nullptr;
            set_error(err ? err->c_str() : "model load failed");
            return false;
        }
        // Practical on-device context cap (KV cache is f32): shrink the cache
        // reservation (a 0.5B model with a 32k context would otherwise hold
        // ~800 MB of RAM) and bound the prompt budget.
        model_.limit_context(2048);
        ctx_cap_ = model_.config().max_seq < 2048 ? model_.config().max_seq : 2048;
        // Sampling tuned for small on-device instruct models: coherent,
        // low-noise answers instead of scattered tokens.
        sampler_.temperature = 0.7f;
        sampler_.top_k = 20;
        sampler_.top_p = 0.9f;
        sampler_.repeat_penalty = 1.15f;
        sampler_.seed((u64)now_ns_());
        path_.assign(path);
        pthread_mutex_lock(&mu_);
        state_ = ST_IDLE;
        pthread_mutex_unlock(&mu_);
        return true;
    }

    void unload() {
        model_.unload();
        delete spm_; spm_ = nullptr;
        delete bpe_; bpe_ = nullptr;
        hist_.clear();
        path_.clear();
        reply_.clear();
    }

    bool loaded() const { return spm_ || bpe_; }
    const char* path() const { return path_.c_str(); }

    // ---- Conversation -------------------------------------------------------
    void clear_history() {
        pthread_mutex_lock(&mu_);
        hist_.clear();
        reply_.clear();
        pthread_mutex_unlock(&mu_);
    }

    // Starts async generation of an answer to `text`.
    void generate(const char* text, u32 max_new_tokens) {
        pthread_mutex_lock(&mu_);
        if (state_ != ST_IDLE || !loaded()) { pthread_mutex_unlock(&mu_); return; }
        state_ = ST_GENERATING;
        reply_.clear();
        stop_flag_ = false;
        push_msg(true, text);
        pthread_mutex_unlock(&mu_);

        max_new_ = max_new_tokens ? max_new_tokens : 256;
        pthread_create(&th_, nullptr, tramp, this);
        pthread_detach(th_);
    }

    void request_stop() { stop_flag_ = true; }

    // Free-form context injected into the system prompt (e.g. web fetches).
    void set_context_note(const char* note) {
        pthread_mutex_lock(&mu_);
        ctx_note_.assign(note);
        pthread_mutex_unlock(&mu_);
    }

    // ---- State snapshot (UI-safe) -------------------------------------------
    u32 state() {
        pthread_mutex_lock(&mu_);
        u32 s = state_;
        pthread_mutex_unlock(&mu_);
        return s;
    }
    const char* reply_text() {
        pthread_mutex_lock(&mu_);
        reply_snap_.assign(reply_.c_str());
        pthread_mutex_unlock(&mu_);
        return reply_snap_.c_str();
    }
    // History access for the UI (copies out under the lock).
    usize history_count() {
        pthread_mutex_lock(&mu_);
        usize n = hist_.size();
        pthread_mutex_unlock(&mu_);
        return n;
    }
    void history_at(usize i, bool* user, Str* out) {
        pthread_mutex_lock(&mu_);
        if (i < hist_.size()) { *user = hist_[i].user; out->assign(hist_[i].text.c_str()); }
        else { *user = true; out->clear(); }
        pthread_mutex_unlock(&mu_);
    }
    const char* last_error() {
        pthread_mutex_lock(&mu_);
        err_snap_.assign(last_error_.c_str());
        pthread_mutex_unlock(&mu_);
        return err_snap_.c_str();
    }
    usize tokens_per_sec() {
        pthread_mutex_lock(&mu_);
        usize t = tps_;
        pthread_mutex_unlock(&mu_);
        return t;
    }
    usize generated_tokens() {
        pthread_mutex_lock(&mu_);
        usize t = gen_count_;
        pthread_mutex_unlock(&mu_);
        return t;
    }

private:
    struct Msg { bool user; Str text; };

    static void* tramp(void* p) { static_cast<Engine*>(p)->run(); return nullptr; }

    static u64 now_ns_() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec;
    }

    void set_error(const char* e) {
        pthread_mutex_lock(&mu_);
        last_error_.assign(e);
        state_ = ST_ERROR;
        pthread_mutex_unlock(&mu_);
    }

    usize encode_text(const char* s, Vec<u32>* out) const {
        if (bpe_) bpe_->encode(s, out);
        else spm_->encode(s, out);
        return out->size();
    }

    u32 eos_id() const { return bpe_ ? bpe_->eos() : spm_->eos(); }
    bool is_control(u32 id) const {
        return bpe_ ? bpe_->type_of(id) == bpe::kTokTypeControl : false;
    }
    void detok(const Vec<u32>& ids, Str* out) const {
        if (bpe_) bpe_->decode(ids, out);
        else spm_->decode(ids, out);
    }

    void push_msg(bool user, const char* text) {
        Msg m; m.user = user; m.text.assign(text);
        hist_.push((Msg&&)m);
    }

    void run() {
        // Snapshot the injected context under the lock: the UI may replace it
        // (new web fetch) while this worker is running.
        Str ctx_note;
        pthread_mutex_lock(&mu_);
        ctx_note.assign(ctx_note_.c_str());
        pthread_mutex_unlock(&mu_);

        // Build the prompt from history (already includes the new user turn).
        Str prompt;
        if (bpe_) {
            // ChatML (Qwen2 family).
            prompt.append("<|im_start|>system\n");
            prompt.append("You are CYBERGHOST AI, a friendly, knowledgeable "
                          "assistant running fully offline on this phone. "
                          "Answer the user directly, naturally and concisely. "
                          "Never invent tool names or menus.");
            if (ctx_note.size()) {
                prompt.append("\nContext: ");
                prompt.append(ctx_note);
            }
            prompt.append("<|im_end|>\n");
            pthread_mutex_lock(&mu_);
            for (usize i = 0; i < hist_.size(); ++i) {
                prompt.append("<|im_start|>");
                prompt.append(hist_[i].user ? "user" : "assistant");
                prompt.append("\n");
                prompt.append(hist_[i].text);
                prompt.append("<|im_end|>\n");
            }
            pthread_mutex_unlock(&mu_);
            prompt.append("<|im_start|>assistant\n");
        } else {
            // Plain template (llama-family without known control tokens).
            prompt.append("Conversation:\n");
            pthread_mutex_lock(&mu_);
            for (usize i = 0; i < hist_.size(); ++i) {
                prompt.append(hist_[i].user ? "User: " : "Assistant: ");
                prompt.append(hist_[i].text);
                prompt.append("\n");
            }
            pthread_mutex_unlock(&mu_);
            prompt.append("Assistant:");
        }

        // Tokenize with budget: drop older tokens if over the context cap.
        Vec<u32> ctx;
        encode_text(prompt.c_str(), &ctx);
        usize room = ctx_cap_ > max_new_ + 8 ? ctx_cap_ - max_new_ - 8 : 256;
        if (ctx.size() > room) {
            Vec<u32> trimmed;
            for (usize i = ctx.size() - room; i < ctx.size(); ++i) trimmed.push(ctx[i]);
            ctx.clear();
            for (usize i = 0; i < trimmed.size(); ++i) ctx.push(trimmed[i]);
        }
        if (!ctx.size()) { set_error("empty prompt"); return; }

        model_.reset();
        sampler_.seed((u64)now_ns_() & 0xFFFFFFFFFFFFull);
        u64 t0 = now_ns_() / 1000000ull;
        usize n_gen = 0;
        Vec<u32> out_ids;
        Vec<u32> recent;
        const f32* lg = nullptr;
        for (usize i = 0; i < ctx.size(); ++i)
            lg = model_.forward(ctx[i]);

        while (n_gen < max_new_) {
            if (stop_flag_ || !lg) break;
            if (model_.generated() >= ctx_cap_) break;
            recent.clear();
            usize start = out_ids.size() > sampler_.repeat_last_n
                              ? out_ids.size() - sampler_.repeat_last_n : 0;
            for (usize i = start; i < out_ids.size(); ++i) recent.push(out_ids[i]);
            u32 next = sampler_.sample(lg, model_.config().vocab_size,
                                       recent.data(), recent.size());
            if (next == eos_id()) break;
            if (bpe_ && is_control(next)) {
                const Str& p = bpe_->piece_of(next);
                if (p == "<|im_end|>" || p == "<|im_start|>") break;
            }
            out_ids.push(next);
            ++n_gen;
            Vec<u32> one;
            one.push(next);
            Str part;
            detok(one, &part);
            pthread_mutex_lock(&mu_);
            reply_.append(part);
            // Text-level stop: small models often emit the ChatML markers (or
            // a new "User:" turn) as plain text; cut the reply there.
            const char* rp = reply_.c_str();
            const char* cut = nullptr;
            const char* stops[3];
            int n_stops = 0;
            if (bpe_) {
                stops[n_stops++] = "<|im_end|>";
                stops[n_stops++] = "<|im_start|>";
            } else {
                stops[n_stops++] = "\nUser:";
            }
            stops[n_stops] = nullptr;
            for (int si = 0; si < n_stops; ++si) {
                const char* h = strstr(rp, stops[si]);
                if (h && (!cut || h < cut)) cut = h;
            }
            if (cut) {
                usize k = (usize)(cut - rp);
                while (k > 0 && (rp[k - 1] == '\n' || rp[k - 1] == ' ' ||
                                 rp[k - 1] == '\r' || rp[k - 1] == '\t')) --k;
                Str trimmed;
                trimmed.assign(rp, k);
                reply_.clear();
                reply_.append(trimmed);
            }
            u64 dt = now_ns_() / 1000000ull - t0;
            if (dt > 0) tps_ = (usize)((u64)n_gen * 1000ull / dt);
            gen_count_ = n_gen;
            bool stop_now = (cut != nullptr);
            pthread_mutex_unlock(&mu_);
            if (stop_now) break;
            lg = model_.forward(next);
        }

        pthread_mutex_lock(&mu_);
        if (reply_.empty()) reply_.assign("...");
        push_msg(false, reply_.c_str());
        state_ = ST_IDLE;
        pthread_mutex_unlock(&mu_);
    }

    pthread_mutex_t mu_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_t th_{};
    volatile bool stop_flag_ = false;

    te::TransformerModel model_;
    te::Sampler sampler_;
    spm::Tokenizer* spm_ = nullptr;
    bpe::Tokenizer* bpe_ = nullptr;
    usize ctx_cap_ = 2048;
    Str path_;

    Vec<Msg> hist_;
    Str reply_;
    Str user_in_;
    Str last_error_;
    Str reply_snap_;
    Str err_snap_;
    Str ctx_note_;
    usize tps_ = 0;
    usize gen_count_ = 0;
    u32 max_new_ = 256;
    u32 state_ = ST_IDLE;
};

} // namespace chat
} // namespace cg
