// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_jni_main.cpp
//  JNI glue between the native Android UI (MainActivity, plain android.*
//  Views) and the zero-dependency engine:
//    - chat::Engine      GGUF transformer inference + streaming replies,
//    - phone telemetry   battery/RAM/storage/thermal from /proc + /sys,
//    - ON-DEVICE EVOLUTION: a live neural model (XOR MLP) trains with SGD;
//      every weight mutation is a signed Evolution Proposal Bundle verified
//      by the Gatekeeper (Ed25519, replay-proof), benchmarked before/after
//      and automatically rolled back on degradation.
//
//  NOTA CRITICA (pt-PT): a auto-compilacao de mutacoes requer dlopen de
//  libraries geradas em runtime; no Android isto exige targetSdk <= 28
//  (instalacao por sideload). Em targetSdk >= 29 o Android bloqueia a
//  execucao de codigo em diretorias gravaveis da app. A assinatura do Owner
//  no device e uma simulacao de desenvolvimento (equivalente a CG_OWNER_SIM);
//  em producao, assinar offline com a chave fria.
// ============================================================================
#include <jni.h>
#include <pthread.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <strings.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>

#include "../kernel/cg_base.hpp"
#include "../kernel/cg_log.hpp"
#include "../kernel/cg_sha256.hpp"
#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include "../evolution_compiler/ev_abi.hpp"
#include "../evolution_compiler/ev_proposal.hpp"
#include "cg_chat_engine.hpp"
#include "cg_sysinfo.hpp"

using namespace cg;

static chat::Engine g_chat;
static Str g_data_dir;

// ---------------------------------------------------------------------------
// JNI helpers.
// ---------------------------------------------------------------------------
static Str jstr_in(JNIEnv* env, jstring s) {
    Str out;
    if (!s) return out;
    const char* p = env->GetStringUTFChars(s, nullptr);
    if (p) {
        out.assign(p);
        env->ReleaseStringUTFChars(s, p);
    }
    return out;
}

// NewStringUTF requires well-formed modified UTF-8 and aborts on malformed
// input on several Android versions; model output can contain truncated
// multi-byte sequences. Coerce invalid bytes to '?' before crossing JNI.
static Str utf8_sanitize(const Str& s) {
    Str out;
    const u8* p = (const u8*)s.c_str();
    const usize n = s.size();
    out.reserve(n + 1);
    usize i = 0;
    while (i < n) {
        const u8 c = p[i];
        usize cont = 0;                 // expected continuation bytes
        u32 min_cp = 0;
        if (c < 0x80) {
            out.append_char((char)c);
            ++i;
            continue;
        } else if ((c & 0xE0) == 0xC0) { cont = 1; min_cp = 0x80; }
        else if ((c & 0xF0) == 0xE0) { cont = 2; min_cp = 0x800; }
        else if ((c & 0xF8) == 0xF0) { cont = 3; min_cp = 0x10000; }
        bool ok = cont != 0 && i + cont < n;
        if (ok) {
            u32 cp = c & (cont == 1 ? 0x1Fu : (cont == 2 ? 0x0Fu : 0x07u));
            for (usize k = 1; k <= cont && ok; ++k) {
                const u8 cc = p[i + k];
                if ((cc & 0xC0) != 0x80) ok = false;
                else cp = (cp << 6) | (cc & 0x3Fu);
            }
            if (cp < min_cp || cp > 0x10FFFF ||
                (cp >= 0xD800 && cp <= 0xDFFF)) ok = false;
        }
        if (ok) {
            out.append((const char*)p + i, cont + 1);
            i += cont + 1;
            continue;
        }
        out.append_char('?');
        ++i;
    }
    return out;
}

static jstring jstr_out(JNIEnv* env, const Str& s) {
    Str safe = utf8_sanitize(s);
    return env->NewStringUTF(safe.c_str());
}

static const char* basename_of(const char* p) {
    const char* slash = p ? strrchr(p, '/') : nullptr;
    return slash ? slash + 1 : (p ? p : "");
}

// ---------------------------------------------------------------------------
// On-device evolving model: XOR MLP (2-8-1), trained with full-batch SGD.
// Weight vector layout: w1[8][2] | b1[8] | w2[8] | b2[1]  (33 f32 values).
// ---------------------------------------------------------------------------
static const usize kW1 = 16, kB1 = 8, kW2 = 8, kB2 = 1, kWSIZE = 33;
static const f32 kXorIn[4][2] = {{0,0},{0,1},{1,0},{1,1}};
static const f32 kXorY[4]     = {0,1,1,0};

static u64 g_rng = 0x9e3779b97f4a7c15ull;
static u64 rng_next() {
    u64 x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return x;
}

static void model_init_random(Vec<f32>& w) {
    w.resize(kWSIZE);
    for (usize i = 0; i < kWSIZE; ++i) {
        w[i] = ((f32)((i64)(rng_next() % 2001) - 1000)) / 1000.0f * 1.5f;
    }
}

static f32 model_forward(const Vec<f32>& w, const f32 in[2], f32 h[8]) {
    for (usize j = 0; j < 8; ++j)
        h[j] = tanhf(w[j * 2] * in[0] + w[j * 2 + 1] * in[1] + w[16 + j]);
    f32 out = w[32];
    for (usize j = 0; j < 8; ++j) out += w[24 + j] * h[j];
    return out;
}

static f32 model_loss(const Vec<f32>& w) {
    f32 h[8], ss = 0.0f;
    for (usize p = 0; p < 4; ++p) {
        const f32 o = model_forward(w, kXorIn[p], h);
        const f32 e = o - kXorY[p];
        ss += e * e;
    }
    return ss / 4.0f;
}

static f32 model_train(Vec<f32>& w, u32 steps, f32 lr) {
    f32 h[8];
    for (u32 s = 0; s < steps; ++s) {
        f32 gw1[16] = {0}, gb1[8] = {0}, gw2[8] = {0}, gb2 = 0;
        for (usize p = 0; p < 4; ++p) {
            const f32 o = model_forward(w, kXorIn[p], h);
            const f32 do_ = 2.0f * (o - kXorY[p]);
            for (usize j = 0; j < 8; ++j) {
                gw2[j] += do_ * h[j];
                const f32 hd = do_ * w[24 + j] * (1.0f - h[j] * h[j]);
                gw1[j * 2]     += hd * kXorIn[p][0];
                gw1[j * 2 + 1] += hd * kXorIn[p][1];
                gb1[j] += hd;
            }
            gb2 += do_;
        }
        for (usize i = 0; i < 16; ++i) w[i] -= lr * gw1[i] / 4.0f;
        for (usize i = 0; i < 8; ++i) { w[16 + i] -= lr * gb1[i] / 4.0f;
                                        w[24 + i] -= lr * gw2[i] / 4.0f; }
        w[32] -= lr * gb2 / 4.0f;
    }
    return model_loss(w);
}

static f32 model_bench_ns(const Vec<f32>& w) {
    f32 h[8];
    const u64 t0 = (u64)now_ns();
    const u32 iters = 20000;
    f32 acc = 0;
    for (u32 i = 0; i < iters; ++i) acc += model_forward(w, kXorIn[i & 3], h);
    if (acc == 12345.678f) CG_LOG_DEBUG("MODEL", "impossible");
    return (f32)(((u64)now_ns() - t0) / iters);
}

static Vec<f32> g_model_w;      // live weights
static Vec<f32> g_prev_w;       // last good weights (rollback target)
static u32 g_generation = 0;
static f32 g_loss = 0.0f;
static f32 g_bench_ns = 0.0f;
static u32 g_mutations_ok = 0, g_mutations_rolled = 0;

static bool model_save() {
    Str p(g_data_dir);
    p.append("/ondev_model.bin");
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) return false;
    const u8 magic[8] = {'C','G','M','D',1,0,0,0};
    fwrite(magic, 1, 8, f);
    fwrite(&g_generation, 4, 1, f);
    fwrite(&g_loss, 4, 1, f);
    fwrite(g_model_w.data(), 4, g_model_w.size(), f);
    u8 h[32];
    sha256(g_model_w.data(), g_model_w.size() * 4, h);
    fwrite(h, 1, 32, f);
    fclose(f);
    return true;
}

static bool model_load() {
    Str p(g_data_dir);
    p.append("/ondev_model.bin");
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false;
    u8 magic[8];
    u32 gen = 0; f32 loss = 0;
    bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "CGMD", 4) == 0 &&
              fread(&gen, 4, 1, f) == 1 && fread(&loss, 4, 1, f) == 1;
    if (ok) {
        g_model_w.resize(kWSIZE);
        ok = fread(g_model_w.data(), 4, kWSIZE, f) == kWSIZE;
    }
    if (ok) {
        u8 h[32], hc[32];
        sha256(g_model_w.data(), kWSIZE * 4, hc);
        ok = fread(h, 1, 32, f) == 32 && memcmp(h, hc, 32) == 0;
    }
    fclose(f);
    if (!ok) return false;
    g_generation = gen;
    g_loss = loss;
    return true;
}

// ---------------------------------------------------------------------------
// Evolution state: pending signed bundle (propose -> sign -> Gatekeeper).
// ---------------------------------------------------------------------------
template <typename T>
static void vec_copy(Vec<T>& dst, const Vec<T>& src) {
    dst.clear();
    for (usize i = 0; i < src.size(); ++i) dst.push(src[i]);
}

static Str g_evo_status;
static Vec<f32> g_evo_candidate;
static f32 g_evo_loss_before = 0.0f, g_evo_loss_candidate = 0.0f;
static u64 g_evo_nonce = 0;
static Vec<u8> g_evo_payload;
static Vec<u8> g_evo_sig;
static bool g_evo_signed = false;

static void sha256_hex(const u8* data, usize n, char* out66) {
    u8 h[32];
    sha256(data, n, h);
    for (int i = 0; i < 32; ++i) snprintf(out66 + i * 2, 3, "%02x", h[i]);
}

static void evo_propose() {
    if (g_evo_payload.size()) { g_evo_status.assign("PROPOSAL PENDING (sign/apply first)"); return; }
    vec_copy(g_prev_w, g_model_w);
    vec_copy(g_evo_candidate, g_model_w);
    const usize idx = (usize)(rng_next() % kWSIZE);
    const f32 delta = ((f32)((i64)(rng_next() % 1000) - 500)) / 1000.0f * 0.6f;
    g_evo_candidate[idx] += delta;
    g_evo_loss_before = g_loss;
    g_evo_loss_candidate = model_loss(g_evo_candidate);
    g_evo_nonce = (u64)now_ns();

    ev::EvolutionProposal p;
    p.nonce = g_evo_nonce;
    p.epoch = CG_ABI_EPOCH;
    p.target = "ondevice/xor_mlp";
    p.op = "mutate_weights";
    char wsha[66];
    sha256_hex(g_evo_candidate.data(), kWSIZE * 4, wsha);
    char src[256];
    snprintf(src, sizeof src,
             "{\"mut\":\"w[%zu]+=%.4f\",\"gen\":%u,\"w_sha256\":\"%s\"}",
             idx, delta, g_generation, wsha);
    p.source = src;
    p.impact = "single-weight stochastic mutation; auto-rollback on degradation";
    p.benchmark.type = Json::Type::Obj;
    Json& vb = p.benchmark.set("loss_before");
    vb.type = Json::Type::Num; vb.number = (double)g_evo_loss_before;
    Json& vc = p.benchmark.set("loss_candidate");
    vc.type = Json::Type::Num; vc.number = (double)g_evo_loss_candidate;
    Json& vn = p.benchmark.set("ns_per_iter");
    vn.type = Json::Type::Num; vn.number = (double)g_bench_ns;

    if (!build_payload(p, &g_evo_payload)) {
        g_evo_status.assign("PROPOSE FAILED (serialize)");
        g_evo_payload.clear();
        return;
    }
    g_evo_sig.clear();
    g_evo_signed = false;
    char line[160];
    snprintf(line, sizeof line, "PROPOSED w[%zu] %+.3f (loss %.4f -> %.4f)",
             idx, delta, g_evo_loss_before, g_evo_loss_candidate);
    g_evo_status.assign(line);
}

static void evo_sign() {
    if (!g_evo_payload.size()) { g_evo_status.assign("NOTHING TO SIGN (propose first)"); return; }
    if (g_evo_signed) { g_evo_status.assign("ALREADY SIGNED"); return; }
    u8 seed[32];
    const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
    sha256(dom, strlen(dom), seed);
    u8 pub[32], priv[64], sig[64];
    if (!owner_tool::keypair_from_seed(seed, pub, priv)) { g_evo_status.assign("KEYPAIR FAILED"); return; }
    const u64 epoch = CG_ABI_EPOCH;
    Vec<u8> msg;
    msg.push_bytes("CG-EVOPROP-V1", 13);
    msg.push_bytes(&g_evo_nonce, 8);
    msg.push_bytes(&epoch, 8);
    u64 plen = g_evo_payload.size();
    msg.push_bytes(&plen, 8);
    msg.push_bytes(g_evo_payload.data(), g_evo_payload.size());
    if (!owner_tool::sign_message(priv, msg.data(), msg.size(), sig)) { g_evo_status.assign("SIGN FAILED"); return; }
    for (usize i = 0; i < 64; ++i) g_evo_sig.push(sig[i]);
    g_evo_signed = true;
    g_evo_status.assign("SIGNED by CYBERGHOST (dev owner sim)");
}

static void evo_apply() {
    if (!g_evo_payload.size() || !g_evo_signed) { g_evo_status.assign("NEED SIGNED PROPOSAL"); return; }
    Gatekeeper& gk = Gatekeeper::instance();
    EvolutionDecision d = gk.evaluate_proposal(g_evo_payload.data(), g_evo_payload.size(),
                                               g_evo_nonce, CG_ABI_EPOCH, g_evo_sig.data());
    if (d.code != EvolutionDecision::Code::Approved) {
        char line[192];
        snprintf(line, sizeof line, "GATEKEEPER DENIED (%d): %s", (int)d.code, d.reason);
        g_evo_status.assign(line);
        g_evo_payload.clear(); g_evo_sig.clear(); g_evo_signed = false;
        return;
    }
    u8 bh[32];
    ev::bundle_hash(g_evo_payload, bh);
    if (!gk.consume_token(d.token, bh)) { g_evo_status.assign("TOKEN REJECTED"); return; }

    vec_copy(g_model_w, g_evo_candidate);
    g_generation++;
    g_loss = model_loss(g_model_w);
    g_bench_ns = model_bench_ns(g_model_w);
    model_save();
    g_evo_payload.clear(); g_evo_sig.clear(); g_evo_signed = false;

    if (g_loss > g_evo_loss_before * 1.05f + 1e-7f) {
        vec_copy(g_model_w, g_prev_w);
        g_generation--;
        g_loss = model_loss(g_model_w);
        model_save();
        g_mutations_rolled++;
        g_evo_status.assign("APPLIED -> AUTO-ROLLBACK (degraded)");
    } else {
        g_mutations_ok++;
        char line[160];
        snprintf(line, sizeof line, "MUTATION %u APPLIED (loss %.4f, gen %u)",
                 g_mutations_ok, g_loss, g_generation);
        g_evo_status.assign(line);
    }
}

// ---------------------------------------------------------------------------
// Async model loading (GGUF parsing + tokenizers can take tens of seconds).
// ---------------------------------------------------------------------------
static pthread_mutex_t g_load_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile bool g_load_busy = false;
static Str g_load_path;
static Str g_load_error;

static void* load_thread(void*) {
    Str err;
    if (!g_chat.load(g_load_path.c_str(), &err)) {
        pthread_mutex_lock(&g_load_mu);
        g_load_error.assign(err.c_str());
        pthread_mutex_unlock(&g_load_mu);
    }
    pthread_mutex_lock(&g_load_mu);
    g_load_busy = false;
    pthread_mutex_unlock(&g_load_mu);
    return nullptr;
}

static bool start_load(const char* path) {
    pthread_mutex_lock(&g_load_mu);
    if (g_load_busy) { pthread_mutex_unlock(&g_load_mu); return false; }
    if (g_chat.state() == chat::ST_GENERATING) { pthread_mutex_unlock(&g_load_mu); return false; }
    g_load_busy = true;
    g_load_error.clear();
    g_load_path.assign(path);
    pthread_mutex_unlock(&g_load_mu);
    pthread_t th;
    if (pthread_create(&th, nullptr, load_thread, nullptr) != 0) {
        pthread_mutex_lock(&g_load_mu);
        g_load_busy = false;
        pthread_mutex_unlock(&g_load_mu);
        return false;
    }
    pthread_detach(th);
    return true;
}

// ---------------------------------------------------------------------------
// Boot.
// ---------------------------------------------------------------------------
static void mkdirs(const char* path) {
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char* p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = 0;
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
    mkdir(tmp, 0700);
}

static Str boot_report(const char* state_dir) {
    g_data_dir.assign(state_dir);
    mkdirs(state_dir);

    if (!model_load()) {
        model_init_random(g_model_w);
        g_generation = 0;
        g_loss = model_loss(g_model_w);
        model_save();
    }
    g_bench_ns = model_bench_ns(g_model_w);

    char line[192];
    snprintf(line, sizeof line,
             "v0.1.0 ready · owner CYBERGHOST · abi epoch %u · evo gen %u (loss %.4f)",
             CG_ABI_EPOCH, g_generation, g_loss);
    Str out(line);
    return out;
}

// ---------------------------------------------------------------------------
// Exported JNI functions (class com.cybergost.ai.Engine).
// ---------------------------------------------------------------------------
extern "C" JNIEXPORT jstring JNICALL
Java_com_cybergost_ai_Engine_boot(JNIEnv* env, jclass, jstring stateDir) {
    Str dir = jstr_in(env, stateDir);
    Str report = boot_report(dir.c_str());
    return jstr_out(env, report);
}

extern "C" JNIEXPORT jobjectArray JNICALL
Java_com_cybergost_ai_Engine_scanModels(JNIEnv* env, jclass, jobjectArray dirs) {
    Vec<Str> found;
    const jsize nd = env->GetArrayLength(dirs);
    for (jsize i = 0; i < nd; ++i) {
        jstring jd = (jstring)env->GetObjectArrayElement(dirs, i);
        Str dir = jstr_in(env, jd);
        env->DeleteLocalRef(jd);
        DIR* d = opendir(dir.c_str());
        if (!d) continue;
        struct dirent* e;
        while ((e = readdir(d)) != nullptr) {
            const char* n = e->d_name;
            const usize len = strlen(n);
            if (len < 6 || strlen(dir.c_str()) + 1 + len >= 480) continue;
            if (strcasecmp(n + len - 5, ".gguf") != 0) continue;
            Str full(dir);
            full.append("/");
            full.append(n);
            struct stat st;
            if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            if (st.st_size < 1024 * 1024) continue;
            bool dup = false;
            for (usize k = 0; k < found.size(); ++k)
                if (found[k] == full) { dup = true; break; }
            if (!dup) found.push((Str&&)full);
        }
        closedir(d);
    }
    jclass strCls = env->FindClass("java/lang/String");
    jobjectArray out = env->NewObjectArray((jsize)found.size(), strCls, nullptr);
    for (usize i = 0; i < found.size(); ++i) {
        jstring s = jstr_out(env, found[i]);
        env->SetObjectArrayElement(out, (jsize)i, s);
        env->DeleteLocalRef(s);
    }
    env->DeleteLocalRef(strCls);
    return out;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_cybergost_ai_Engine_loadModel(JNIEnv* env, jclass, jstring path) {
    Str p = jstr_in(env, path);
    struct stat st;
    if (stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return JNI_FALSE;
    return start_load(p.c_str()) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_cybergost_ai_Engine_poll(JNIEnv* env, jclass) {
    const u32 st = g_chat.state();
    const char* phase;
    if (g_load_busy || st == chat::ST_LOADING) phase = "loading";
    else if (st == chat::ST_GENERATING) phase = "generating";
    else if (st == chat::ST_ERROR) phase = "error";
    else phase = g_chat.loaded() ? "ready" : "empty";

    Str modelField;
    if (st == chat::ST_ERROR) {
        modelField.assign(g_chat.last_error());
    } else if (g_chat.loaded()) {
        modelField.assign(basename_of(g_chat.path()));
    } else {
        modelField.assign("-");
    }

    char meta[128];
    snprintf(meta, sizeof meta, "%s\t%s\t%zu\t%zu\t",
             phase, modelField.c_str(),
             g_chat.tokens_per_sec(), g_chat.history_count());
    Str out(meta);
    out.append(g_chat.reply_text());
    return jstr_out(env, out);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_cybergost_ai_Engine_send(JNIEnv* env, jclass, jstring msg) {
    Str m = jstr_in(env, msg);
    if (!m.size()) return JNI_FALSE;
    if (g_chat.state() != chat::ST_IDLE || !g_chat.loaded()) return JNI_FALSE;
    g_chat.generate(m.c_str(), 512);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_cybergost_ai_Engine_stop(JNIEnv*, jclass) {
    g_chat.request_stop();
}

extern "C" JNIEXPORT void JNICALL
Java_com_cybergost_ai_Engine_clear(JNIEnv*, jclass) {
    g_chat.clear_history();
}

extern "C" JNIEXPORT void JNICALL
Java_com_cybergost_ai_Engine_injectContext(JNIEnv* env, jclass, jstring text) {
    Str t = jstr_in(env, text);
    if (!t.size()) return;
    if (t.size() > 6000) t.assign(t.c_str(), 6000);
    g_chat.set_context_note(t.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_cybergost_ai_Engine_evolve(JNIEnv* env, jclass, jint action) {
    switch (action) {
        case 1: {
            g_loss = model_train(g_model_w, 2000, 0.5f);
            g_bench_ns = model_bench_ns(g_model_w);
            model_save();
            char line[160];
            snprintf(line, sizeof line,
                     "TRAINED 2000 steps (loss %.5f, gen %u, bench %.0f ns/iter)",
                     g_loss, g_generation, g_bench_ns);
            g_evo_status.assign(line);
            break;
        }
        case 2: evo_propose(); break;
        case 3: evo_sign(); break;
        case 4: evo_apply(); break;
        default: break;
    }
    if (!g_evo_status.size()) g_evo_status.assign("IDLE");
    return jstr_out(env, g_evo_status);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_cybergost_ai_Engine_telemetry(JNIEnv* env, jclass, jstring storageRoot) {
    Str root = jstr_in(env, storageRoot);
    phone::Info info = phone::collect(root.c_str());
    Str out;
    phone::summarize(info, &out);
    return jstr_out(env, out);
}
