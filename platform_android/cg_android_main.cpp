// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_android_main.cpp
//  Native Android entry point (pure NDK, no Java, no Gradle). The engine
//  boots inside a NativeActivity:
//    - Gatekeeper boot self-test (sovereignty check on device start),
//    - Watchdog journal in the app's internal data directory,
//    - supervisor heartbeat loop,
//    - ON-DEVICE EVOLUTION: a live neural model (XOR MLP) trains with SGD;
//      every weight mutation is a signed Evolution Proposal Bundle verified
//      by the Gatekeeper (Ed25519, replay-proof), benchmarked before/after
//      and automatically rolled back on degradation. The full C/C++ patch
//      compile path stays available on Linux/Windows hosts (no on-device
//      compiler exists on Android); weight evolution runs natively here.
//    - status dashboard rendered with imgui_lite into the ANativeWindow
//      through a software framebuffer (pixel-doubled for readability).
//
//  NOTA CRITICA (pt-PT): a auto-compilacao de mutacoes requer dlopen de
//  libraries geradas em runtime; no Android isto exige targetSdk <= 28
//  (instalacao por sideload). Em targetSdk >= 29 o Android bloqueia a
//  execucao de codigo em diretorias gravaveis da app. O APK plug-and-play
//  usa targetSdk 28 exatamente por isso. A assinatura do Owner no device e
//  uma simulacao de desenvolvimento (equivalente a CG_OWNER_SIM) ativada
//  explicitamente na UI; em producao, assinar offline com a chave fria.
// ============================================================================
#include <android_native_app_glue.h>
#include <android/native_window.h>
#include <android/log.h>
#include <android/input.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <dlfcn.h>

#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include "../security_cybergost/cg_watchdog.hpp"
#include "../evolution_compiler/ev_proposal.hpp"
#include "../kernel/cg_log.hpp"
#include "../ui/imgui_lite.hpp"

using namespace cg;
using namespace cg::ui;
// ===========================================================================
//  ASSISTANT: on-device chat, model manager, web fetch, phone telemetry.
//  Native core + minimal Java bridge (TLS networking, text input).
// ===========================================================================
#include <jni.h>
#include <dirent.h>
#include <pthread.h>
#include <time.h>
#include "cg_chat_engine.hpp"
#include "cg_sysinfo.hpp"
#include "cg_web.hpp"

static JavaVM* g_vm = nullptr;
static jobject g_activity = nullptr;
static struct android_app* g_app_ptr = nullptr;

static chat::Engine g_chat;

// Dialog (Java -> native callback) state.
static pthread_mutex_t g_dlg_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile bool g_dlg_done = false;
static volatile int g_dlg_id = 0;
static Str g_dlg_text;
enum { DLG_NONE = 0, DLG_CHAT = 1, DLG_DLURL = 2, DLG_WEBURL = 3 };

// Model manager state.
static Str g_model_paths[6];
static i64 g_model_sizes[6];
static int g_model_count = 0;
static Str g_models_status;
static int g_loading_model = -1;
static volatile bool g_load_busy = false;

// Download state.
static volatile u64 g_dl_done = 0, g_dl_total = 0;
static volatile bool g_dl_active = false;
static Str g_dl_status;
static Str g_dl_url;

// Web fetch state.
static volatile bool g_web_active = false;
static Str g_web_status;
static Str g_web_result;

// Phone telemetry line for the dashboard.
static Str g_sysline;

extern "C" JNIEXPORT void JNICALL
Java_com_cybergost_ai_CgBridge_nativeOnText(JNIEnv* env, jclass, jint id, jstring text) {
    const char* p = env->GetStringUTFChars(text, nullptr);
    pthread_mutex_lock(&g_dlg_mu);
    g_dlg_id = (int)id;
    g_dlg_text.assign(p ? p : "");
    g_dlg_done = true;
    pthread_mutex_unlock(&g_dlg_mu);
    if (p) env->ReleaseStringUTFChars(text, p);
}

extern "C" JNIEXPORT void JNICALL
Java_com_cybergost_ai_CgBridge_nativeOnProgress(JNIEnv*, jclass, jint, jlong done, jlong total) {
    g_dl_done = (u64)done;
    g_dl_total = (u64)total;
}

static JNIEnv* jni_env() {
    if (!g_vm) return nullptr;
    JNIEnv* env = nullptr;
    if (g_vm->GetEnv((void**)&env, JNI_VERSION_1_6) == JNI_OK && env) return env;
    if (g_vm->AttachCurrentThread(&env, nullptr) == JNI_OK && env) return env;
    return nullptr;
}

static bool jni_method(const char* name, const char* sig, jmethodID* out, jclass* cls_out) {
    JNIEnv* env = jni_env();
    if (!env || !g_activity) return false;
    jclass cls = env->FindClass("com/cybergost/ai/CgBridge");
    if (!cls) { env->ExceptionClear(); return false; }
    jmethodID mid = env->GetStaticMethodID(cls, name, sig);
    if (!mid) { env->ExceptionClear(); return false; }
    *out = mid;
    *cls_out = cls;
    return true;
}

// Opens the single-line input dialog. Result arrives via nativeOnText.
static bool jni_ask_text(const char* title, int id, const char* preset) {
    jmethodID mid; jclass cls;
    if (!jni_method("askText",
                    "(Landroid/app/Activity;Ljava/lang/String;ILjava/lang/String;)V",
                    &mid, &cls))
        return false;
    JNIEnv* env = jni_env();
    jstring jtitle = env->NewStringUTF(title);
    jstring jpre = env->NewStringUTF(preset ? preset : "");
    env->CallStaticVoidMethod(cls, mid, g_activity, jtitle, (jint)id, jpre);
    env->ExceptionClear();
    env->DeleteLocalRef(jtitle);
    env->DeleteLocalRef(jpre);
    return true;
}

// TLS-capable GET through the platform stack (worker threads only).
static bool jni_http_get(const char* url, Str* out) {
    jmethodID mid; jclass cls;
    if (!jni_method("httpGet", "(Ljava/lang/String;I)Ljava/lang/String;", &mid, &cls))
        return false;
    JNIEnv* env = jni_env();
    jstring jurl = env->NewStringUTF(url);
    jstring res = (jstring)env->CallStaticObjectMethod(cls, mid, jurl, (jint)20000);
    env->ExceptionClear();
    if (!res) { env->DeleteLocalRef(jurl); return false; }
    const char* p = env->GetStringUTFChars(res, nullptr);
    out->assign(p ? p : "");
    env->ReleaseStringUTFChars(res, p);
    env->DeleteLocalRef(res);
    env->DeleteLocalRef(jurl);
    return true;
}

// Streaming download with progress callbacks (worker threads only).
static bool jni_download(const char* url, const char* dest, Str* out) {
    jmethodID mid; jclass cls;
    if (!jni_method("downloadFile",
                    "(Ljava/lang/String;Ljava/lang/String;II)Ljava/lang/String;",
                    &mid, &cls))
        return false;
    JNIEnv* env = jni_env();
    jstring jurl = env->NewStringUTF(url);
    jstring jdest = env->NewStringUTF(dest);
    jstring res = (jstring)env->CallStaticObjectMethod(cls, mid, jurl, jdest,
                                                       (jint)DLG_NONE, (jint)30000);
    env->ExceptionClear();
    if (!res) { env->DeleteLocalRef(jurl); env->DeleteLocalRef(jdest); return false; }
    const char* p = env->GetStringUTFChars(res, nullptr);
    out->assign(p ? p : "");
    env->ReleaseStringUTFChars(res, p);
    env->DeleteLocalRef(res);
    env->DeleteLocalRef(jurl);
    env->DeleteLocalRef(jdest);
    return true;
}

// --- Model manager ----------------------------------------------------------
static bool str_ends_with(const Str& s, const char* suffix) {
    usize n = strlen(suffix);
    return s.size() >= n && strcmp(s.c_str() + s.size() - n, suffix) == 0;
}

static void scan_dir_for_models(const char* dir) {
    DIR* d = opendir(dir);
    if (!d) return;
    struct dirent* e;
    while ((e = readdir(d)) && g_model_count < 6) {
        if (!str_ends_with(Str(e->d_name), ".gguf")) continue;
        Str full;
        full.assign(dir);
        full.append("/");
        full.append(e->d_name);
        struct stat st;
        if (stat(full.c_str(), &st) != 0 || st.st_size < 1024) continue;
        bool dup = false;
        for (int i = 0; i < g_model_count; ++i)
            if (g_model_paths[i] == full) { dup = true; break; }
        if (dup) continue;
        g_model_paths[g_model_count].assign(full.c_str());
        g_model_sizes[g_model_count] = (i64)st.st_size;
        ++g_model_count;
    }
    closedir(d);
}

static void scan_models(const char* data_dir) {
    g_model_count = 0;
    scan_dir_for_models(data_dir);
    scan_dir_for_models("/sdcard/Download");
    scan_dir_for_models("/storage/emulated/0/Download");
    scan_dir_for_models("/sdcard/Documents");
    scan_dir_for_models("/storage/emulated/0/Documents");
    char buf[128];
    snprintf(buf, sizeof buf, "%d model file(s) found", g_model_count);
    g_models_status.assign(buf);
}

static void* load_model_thread(void* p) {
    Str* path = (Str*)p;
    Str err;
    CG_LOG_INFO("HOST", "loading model %s", path->c_str());
    bool ok = g_chat.load(path->c_str(), &err);
    delete path;
    g_load_busy = false;
    g_loading_model = -1;
    if (!ok) {
        g_models_status.assign("LOAD FAILED: ");
        g_models_status.append(err.c_str());
        CG_LOG_ERROR("HOST", "model load failed: %s", err.c_str());
    } else {
        g_models_status.assign("MODEL LOADED");
        CG_LOG_INFO("HOST", "model loaded");
    }
    return nullptr;
}

static void start_model_load(int idx) {
    if (g_load_busy || idx < 0 || idx >= g_model_count) return;
    g_load_busy = true;
    g_loading_model = idx;
    g_models_status.assign("loading...");
    Str* copy = new Str(g_model_paths[idx]);
    pthread_t t;
    pthread_create(&t, nullptr, load_model_thread, copy);
    pthread_detach(t);
}

static const char* kDefaultModelUrl =
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/"
    "qwen2.5-0.5b-instruct-q8_0.gguf";

static void* download_model_thread(void*) {
    Str dest;
    dest.assign(g_app_ptr ? g_app_ptr->activity->internalDataPath : "/data/local/tmp");
    dest.append("/model-download.gguf");
    g_dl_status.assign("downloading...");
    Str res;
    bool ok = jni_download(g_dl_url.c_str(), dest.c_str(), &res);
    g_dl_active = false;
    if (ok && res.size() >= 2 && strncmp(res.c_str(), "OK", 2) == 0) {
        g_dl_status.assign("download OK");
        scan_models(g_app_ptr ? g_app_ptr->activity->internalDataPath : "");
    } else {
        g_dl_status.assign("download failed: ");
        g_dl_status.append(ok ? res.c_str() : "bridge unavailable");
    }
    return nullptr;
}

static void* web_fetch_thread(void* p) {
    Str* url = (Str*)p;
    Str body;
    if (jni_http_get(url->c_str(), &body)) {
        if (body.size() >= 3 && strncmp(body.c_str(), "ERR", 3) == 0) {
            g_web_status.assign("fetch error (see log)");
            CG_LOG_ERROR("HOST", "web fetch: %s", body.c_str());
        } else {
            g_web_status.assign("fetched ok");
            g_web_result.clear();
            usize cap = body.size() < 4000 ? body.size() : 4000;
            g_web_result.assign(body.c_str(), cap);
            g_chat.set_context_note(g_web_result.c_str());
        }
    } else {
        g_web_status.assign("bridge unavailable");
    }
    delete url;
    g_web_active = false;
    return nullptr;
}

enum {
    ACT_PAGE_CHAT = 4, ACT_PAGE_MODELS = 5,
    ACT_CHAT_SAY = 40, ACT_CHAT_CLEAR = 41, ACT_CHAT_STOP = 42,
    ACT_MODEL_LOAD0 = 50, ACT_MODEL_SCAN = 54, ACT_MODEL_DL = 55,
    ACT_WEB_FETCH = 56,
};



// ---------------------------------------------------------------------------
// Colors (alpha in the high byte; the rasterizer blends with it).
// ---------------------------------------------------------------------------
static const u32 kColorBg     = 0xff101014u;
static const u32 kColorPanel  = 0xff1a1a24u;
static const u32 kColorFrame  = 0xff3d3d58u;
static const u32 kColorText   = 0xffe6e6f0u;
static const u32 kColorDim    = 0xff8a8aa8u;
static const u32 kColorAccent = 0xff00d0a0u;
static const u32 kColorWarn   = 0xffe0b030u;
static const u32 kColorError  = 0xffe05050u;
static const u32 kColorBtn    = 0xff252540u;

struct HostState {
    bool   booted = false;
    bool   safe_mode = false;
    u32    abi_epoch = CG_ABI_EPOCH;
    u32    crashes = 0;
    char   data_dir[256] = {};
    // On-screen diagnostics (no-PC debugging): shown on the dashboard.
    bool   diag_gk = false;   // Gatekeeper boot self-test result
    bool   diag_wd = false;   // Watchdog init result
    i32    diag_fmt = 0;      // ANativeWindow buffer format
    i32    diag_w = 0, diag_h = 0;
};

// ---------------------------------------------------------------------------
// View orientation: the compositor may hand the buffer a transform on some
// devices, mirroring/rotating the CPU-rendered content. Tapping the screen
// cycles the correction applied at copy time, so the user can fix the view
// directly on the device (no PC required).
// ---------------------------------------------------------------------------
static volatile int g_view_mode = 0;   // 0 normal, 1 H-mirror, 2 V-flip, 3 180
static volatile usize g_vw = 1, g_vh = 1;   // last rendered virtual size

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
        // Full-batch gradients.
        f32 gw1[16] = {0}, gb1[8] = {0}, gw2[8] = {0}, gb2 = 0;
        for (usize p = 0; p < 4; ++p) {
            const f32 o = model_forward(w, kXorIn[p], h);
            const f32 do_ = 2.0f * (o - kXorY[p]);     // dMSE/dout (linear out)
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

static const char* g_data_dir = "";
static Vec<f32> g_model_w;      // live weights
static Vec<f32> g_prev_w;       // last good weights (rollback target)
static u32 g_generation = 0;
static f32 g_loss = 0.0f;
static f32 g_bench_ns = 0.0f;

static bool model_save() {
    Str p(g_data_dir);
    p.append("/ondev_model.bin", 15);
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
    p.append("/ondev_model.bin", 15);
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
// Evolution state: pending signed bundle + auto-evolution loop.
// ---------------------------------------------------------------------------
static Str g_status;                    // last evolution event (UI)
static Vec<f32> g_evo_candidate;        // candidate weights
static f32 g_evo_loss_before = 0.0f, g_evo_loss_candidate = 0.0f;
static u64 g_evo_nonce = 0;
static Vec<u8> g_evo_payload;
static Vec<u8> g_evo_sig;

template <typename T>
static void vec_copy(Vec<T>& dst, const Vec<T>& src) {
    dst.clear();
    for (usize i = 0; i < src.size(); ++i) dst.push(src[i]);
}
static bool str_contains(const Str& s, const char* needle) {
    return strstr(s.c_str(), needle) != nullptr;
}
static bool g_evo_signed = false;
static bool g_auto = false;
static u64 g_auto_last_ns = 0;
static u32 g_mutations_ok = 0, g_mutations_rolled = 0;

static char* sig_hex(const u8 h[32]) {
    static char hex[65];
    for (int i = 0; i < 32; ++i) snprintf(hex + i * 2, 3, "%02x", h[i]);
    return hex;
}

static void evo_propose() {
    if (g_evo_payload.size()) { g_status = "PROPOSAL PENDING (sign/apply first)"; return; }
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
    char src[256];
    snprintf(src, sizeof src,
             "{\"mut\":\"w[%zu]+=%.4f\",\"gen\":%u,\"w_sha256\":\"%s\"}",
             idx, delta, g_generation,
             sig_hex(([] { static u8 t[32]; sha256(g_evo_candidate.data(), kWSIZE * 4, t); return t; })()));
    p.source = src;
    p.impact = "single-weight stochastic mutation; auto-rollback on degradation";
    p.benchmark.type = Json::Type::Obj;
    Json& vb = p.benchmark.set("loss_before");
    vb.type = Json::Type::Num; vb.number = (double)g_evo_loss_before;
    Json& vc = p.benchmark.set("loss_candidate");
    vc.type = Json::Type::Num; vc.number = (double)g_evo_loss_candidate;
    Json& vn = p.benchmark.set("ns_per_iter");
    vn.type = Json::Type::Num; vn.number = (double)g_bench_ns;

    Str err;
    if (!build_payload(p, &g_evo_payload)) { g_status = "PROPOSE FAILED (serialize)"; g_evo_payload.clear(); return; }
    g_evo_sig.clear();
    g_evo_signed = false;
    (void)err;
    char line[128];
    snprintf(line, sizeof line, "PROPOSED w[%zu] %+.3f (loss %.4f -> %.4f)",
             idx, delta, g_evo_loss_before, g_evo_loss_candidate);
    g_status = line;
}

static void evo_sign() {
    if (!g_evo_payload.size()) { g_status = "NOTHING TO SIGN (propose first)"; return; }
    if (g_evo_signed) { g_status = "ALREADY SIGNED"; return; }
    u8 seed[32];
    const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
    sha256(dom, strlen(dom), seed);
    u8 pub[32], priv[64], sig[64];
    if (!owner_tool::keypair_from_seed(seed, pub, priv)) { g_status = "KEYPAIR FAILED"; return; }
    const u64 epoch = CG_ABI_EPOCH;
    Vec<u8> msg;
    msg.push_bytes("CG-EVOPROP-V1", 13);
    msg.push_bytes(&g_evo_nonce, 8);
    msg.push_bytes(&epoch, 8);
    u64 plen = g_evo_payload.size();
    msg.push_bytes(&plen, 8);
    msg.push_bytes(g_evo_payload.data(), g_evo_payload.size());
    if (!owner_tool::sign_message(priv, msg.data(), msg.size(), sig)) { g_status = "SIGN FAILED"; return; }
    for (usize i = 0; i < 64; ++i) g_evo_sig.push(sig[i]);
    g_evo_signed = true;
    g_status = "SIGNED by CYBERGHOST (dev owner sim)";
}

static void evo_apply() {
    if (!g_evo_payload.size() || !g_evo_signed) { g_status = "NEED SIGNED PROPOSAL"; return; }
    Gatekeeper& gk = Gatekeeper::instance();
    EvolutionDecision d = gk.evaluate_proposal(g_evo_payload.data(), g_evo_payload.size(),
                                               g_evo_nonce, CG_ABI_EPOCH, g_evo_sig.data());
    if (d.code != EvolutionDecision::Code::Approved) {
        char line[160];
        snprintf(line, sizeof line, "GATEKEEPER DENIED (%d): %s", (int)d.code, d.reason);
        g_status = line;
        g_evo_payload.clear(); g_evo_sig.clear(); g_evo_signed = false;
        return;
    }
    u8 bh[32];
    ev::bundle_hash(g_evo_payload, bh);
    if (!gk.consume_token(d.token, bh)) { g_status = "TOKEN REJECTED"; return; }

    vec_copy(g_model_w, g_evo_candidate);
    g_generation++;
    g_loss = model_loss(g_model_w);
    g_bench_ns = model_bench_ns(g_model_w);
    model_save();
    g_evo_payload.clear(); g_evo_sig.clear(); g_evo_signed = false;

    if (g_loss > g_evo_loss_before * 1.05f + 1e-7f) {
        // Degradation -> automatic rollback to the last good weights.
        vec_copy(g_model_w, g_prev_w);
        g_generation--;
        g_loss = model_loss(g_model_w);
        model_save();
        g_mutations_rolled++;
        g_status = "APPLIED -> AUTO-ROLLBACK (degraded)";
    } else {
        g_mutations_ok++;
        char line[128];
        snprintf(line, sizeof line, "MUTATION %u APPLIED (loss %.4f, gen %u)",
                 g_mutations_ok, g_loss, g_generation);
        g_status = line;
    }
}

static void evo_rollback() {
    if (!g_prev_w.size()) { g_status = "NO LAST-GOOD WEIGHTS"; return; }
    vec_copy(g_model_w, g_prev_w);
    g_loss = model_loss(g_model_w);
    if (g_generation) g_generation--;
    model_save();
    g_status = "MANUAL ROLLBACK DONE";
}

static void evo_auto_chain() {
    evo_propose();
    if (!g_evo_payload.size()) return;
    evo_sign();
    if (!g_evo_signed) return;
    evo_apply();
}

// ---------------------------------------------------------------------------
// Boot / teardown.
// ---------------------------------------------------------------------------
static void host_boot(struct android_app* app, HostState* hs) {
    g_app_ptr = app;
    g_vm = app->activity->vm;
    g_activity = app->activity->clazz;
    const char* dir = app->activity->internalDataPath;
    if (!dir || !*dir) dir = "/data/local/tmp";
    snprintf(hs->data_dir, sizeof hs->data_dir, "%s/cg_state", dir);
    // mkdir -p equivalent: single level is enough (data dir exists).
    mkdir(hs->data_dir, 0700);
    g_data_dir = hs->data_dir;

    CG_LOG_INFO("HOST", "CYBERGHOST AI boot (data: %s)", hs->data_dir);
    hs->safe_mode = !Gatekeeper::instance().boot_self_test();
    hs->diag_gk = !hs->safe_mode;
    if (hs->safe_mode) {
        Gatekeeper::instance().enter_safe_mode("boot self-test failed");
        CG_LOG_ERROR("HOST", "SAFE MODE: evolucao desativada por omissao");
    }
    hs->diag_wd = watchdog::init(hs->data_dir);
    if (!hs->diag_wd) {
        CG_LOG_ERROR("HOST", "watchdog init failed");
    }
    watchdog::register_slot(0, 2000000000LL);
    hs->crashes = watchdog::total_crashes();

    g_rng ^= (u64)now_ns() | 1ull;
    if (!model_load()) {
        model_init_random(g_model_w);
        g_generation = 0;
        g_loss = model_loss(g_model_w);
        model_save();
        CG_LOG_INFO("MODEL", "fresh model initialized (loss %.4f)", g_loss);
    }
    vec_copy(g_prev_w, g_model_w);
    g_bench_ns = model_bench_ns(g_model_w);

    // Phone telemetry (battery/RAM/storage) for the dashboard.
    {
        phone::Info si = phone::collect(dir);
        phone::summarize(si, &g_sysline);
    }
    // Model manager initial scan.
    scan_models(dir);
    hs->booted = true;
}

static void host_teardown() {
    watchdog::shutdown();
}

// ---------------------------------------------------------------------------
// UI: buttons, pages, dashboard. All immediate-mode on imgui_lite.
// ---------------------------------------------------------------------------
struct UiButton { f32 x, y, w, h; int id; const char* label; };
static Vec<UiButton> g_buttons;

static void draw_button(DrawList& dl, f32 x, f32 y, f32 w, f32 h, int id, const char* label) {
    dl.rect(x, y, w, h, kColorBtn);
    dl.frame(x, y, w, h, kColorFrame, 1.0f);
    const f32 tw = 8.0f * (f32)strlen(label);
    dl.text(x + (w - tw) / 2.0f, y + h / 2.0f - 4.0f, label, kColorText);
    UiButton b;
    b.x = x; b.y = y; b.w = w; b.h = h; b.id = id; b.label = label;
    g_buttons.push(b);
}


// --- Assistant pages ---------------------------------------------------------
static void wrap_text(DrawList& dl, f32 x, f32* y, f32 max_chars,
                      const char* text, u32 color) {
    const usize len = strlen(text);
    usize pos = 0;
    char buf[128];
    while (pos < len) {
        usize n = len - pos;
        if (n > (usize)max_chars) n = (usize)max_chars;
        // Try to break at a space within the chunk.
        if (pos + n < len) {
            for (usize j = n; j > 1; --j) {
                if (text[pos + j - 1] == ' ') { n = j - 1; break; }
            }
        }
        if (n > 120) n = 120;
        memcpy(buf, text + pos, n);
        buf[n] = 0;
        dl.text(x, *y, buf, color);
        *y += 11.0f;
        pos += n;
        while (pos < len && text[pos] == ' ') ++pos;
    }
}

static void draw_chat_page(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    (void)hs;
    f32 y = 30;
    if (!g_chat.loaded()) {
        dl.text(6, y, "NO MODEL LOADED", kColorWarn); y += 14;
        dl.text(6, y, "Open MODEL page and load a .gguf file", kColorDim); y += 14;
    } else {
        Str name(g_chat.path());
        // Show just the file name.
        usize slash = 0;
        for (usize i = 0; i < name.size(); ++i)
            if (name.c_str()[i] == '/') slash = i + 1;
        dl.text(6, y, name.c_str() + slash, kColorDim); y += 14;
    }
    dl.frame(4, y - 10, w - 8, h - y - 52, kColorFrame, 1.0f);
    f32 ty = y + 2;
    const f32 bottom = h - 92;
    const usize hist = g_chat.history_count();
    const u32 st = g_chat.state();
    if (hist == 0 && st != chat::ST_GENERATING) {
        dl.text(6, ty, "Say something (keyboard opens on SAY)", kColorDim);
    }
    for (usize i = 0; i < hist; ++i) {
        bool user = false;
        Str txt;
        g_chat.history_at(i, &user, &txt);
        if (ty > bottom - 22) {
            dl.text(6, ty, "...", kColorDim); ty += 11; continue;
        }
        dl.text(6, ty, user ? "U:" : "A:", user ? kColorAccent : kColorWarn);
        wrap_text(dl, 24, &ty, (w - 36) / 8.0f, txt.c_str(),
                  user ? kColorAccent : kColorText);
    }
    if (st == chat::ST_GENERATING) {
        Str cur(g_chat.reply_text());
        if (cur.size()) wrap_text(dl, 24, &ty, (w - 36) / 8.0f, cur.c_str(), kColorWarn);
        else dl.text(24, ty, "thinking...", kColorDim);
        char spd[96];
        snprintf(spd, sizeof spd, "gen %zu tok | %zu tok/s",
                 g_chat.generated_tokens(), g_chat.tokens_per_sec());
        dl.text(w - 150, h - 88, spd, kColorDim);
    }
    const f32 bw = (w - 36) / 3.0f;
    f32 by = h - 88;
    draw_button(dl, 8, by, bw, 24, ACT_CHAT_SAY, "SAY");
    draw_button(dl, 18 + bw, by, bw, 24, ACT_CHAT_STOP, "STOP");
    draw_button(dl, 28 + bw * 2, by, bw, 24, ACT_CHAT_CLEAR, "CLEAR");
    if (st == chat::ST_ERROR) {
        dl.text(6, h - 108, g_chat.last_error(), kColorError);
    }
}

static const char* size_str(i64 bytes) {
    static char buf[32];
    if (bytes >= (1 << 30)) snprintf(buf, sizeof buf, "%.1f GB", (f64)bytes / (1 << 30));
    else snprintf(buf, sizeof buf, "%.0f MB", (f64)bytes / (1 << 20));
    return buf;
}

static void draw_models_page(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    (void)hs;
    f32 y = 30;
    dl.text(6, y, "MODELS (.gguf)", kColorText); y += 14;
    dl.text(6, y, g_models_status.c_str(), kColorDim); y += 16;

    const f32 bw = (w - 24) / 2.0f;
    for (int i = 0; i < g_model_count; ++i) {
        const Str& p = g_model_paths[i];
        usize slash = 0;
        for (usize j = 0; j < p.size(); ++j)
            if (p.c_str()[j] == '/') slash = j + 1;
        dl.text(6, y, p.c_str() + slash, kColorText);
        dl.text(w - 80, y, size_str(g_model_sizes[i]), kColorDim);
        y += 12;
        if (g_loading_model == i) dl.text(6, y, "loading...", kColorWarn);
        else draw_button(dl, 6, y, bw, 22, ACT_MODEL_LOAD0 + i, "LOAD");
        y += 28;
    }
    if (!g_model_count) {
        dl.text(6, y, "Put a .gguf in Download, or use", kColorDim); y += 12;
        dl.text(6, y, "DOWNLOAD below (Qwen2 0.5B, ~400 MB)", kColorDim); y += 14;
    }

    y += 4;
    draw_button(dl, 8, y, w - 16, 24, ACT_MODEL_DL, "DOWNLOAD MODEL (URL)"); y += 30;
    if (g_dl_active) {
        char pb[128];
        if (g_dl_total)
            snprintf(pb, sizeof pb, "  %llu / %llu MB (%d%%)",
                     (unsigned long long)(g_dl_done >> 20),
                     (unsigned long long)(g_dl_total >> 20),
                     (int)(g_dl_done * 100 / (g_dl_total ? g_dl_total : 1)));
        else
            snprintf(pb, sizeof pb, "  %llu MB", (unsigned long long)(g_dl_done >> 20));
        dl.text(6, y, pb, kColorWarn); y += 14;
    } else if (g_dl_status.size()) {
        dl.text(6, y, g_dl_status.c_str(), kColorDim); y += 14;
    }

    y += 4;
    draw_button(dl, 8, y, w - 16, 24, ACT_WEB_FETCH, "WEB FETCH (URL -> context)"); y += 30;
    if (g_web_active) dl.text(6, y, "fetching...", kColorWarn);
    else if (g_web_status.size()) {
        dl.text(6, y, g_web_status.c_str(),
                g_web_status == Str("fetched ok") ? kColorAccent : kColorDim);
    }
}



enum { PAGE_STATUS = 0, PAGE_TRAIN = 1, PAGE_EVOLVE = 2, PAGE_CHAT = 3, PAGE_MODELS = 4 };
static int g_page = PAGE_STATUS;

enum {
    ACT_NONE = -1,
    ACT_PAGE_STATUS = 1, ACT_PAGE_TRAIN = 2, ACT_PAGE_EVOLVE = 3,
    ACT_TRAIN_500 = 10, ACT_TRAIN_5000 = 11, ACT_RESET = 12,
    ACT_PROPOSE = 20, ACT_SIGN = 21, ACT_APPLY = 22, ACT_ROLLBACK = 23,
    ACT_AUTO = 30,
};
static volatile int g_tap_action = ACT_NONE;

static void draw_status_page(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    (void)w; (void)h;
    f32 y = 30;
    dl.text(6, y, "SOVEREIGN OWNER: CYBERGHOST", kColorText); y += 14;
    if (g_sysline.size()) {
        wrap_text(dl, 6, &y, 44.0f, g_sysline.c_str(), kColorDim);
        y += 3;
    }

    char line[128];
    snprintf(line, sizeof line, "ABI EPOCH   : %u", hs.abi_epoch);
    dl.text(6, y, line, kColorDim); y += 14;
    snprintf(line, sizeof line, "SAFE MODE   : %s", hs.safe_mode ? "YES" : "no");
    dl.text(6, y, line, hs.safe_mode ? kColorError : kColorDim); y += 14;
    snprintf(line, sizeof line, "WATCHDOG    : crashes=%u", hs.crashes);
    dl.text(6, y, line, kColorDim); y += 14;

    snprintf(line, sizeof line, "MODEL       : gen=%u loss=%.4f", g_generation, g_loss);
    dl.text(6, y, line, kColorAccent); y += 14;
    snprintf(line, sizeof line, "BENCH       : %.0f ns/iter | mut ok=%u rolled=%u",
             g_bench_ns, g_mutations_ok, g_mutations_rolled);
    dl.text(6, y, line, kColorDim); y += 14;

    // On-screen diagnostics: report what the phone reports, no PC needed.
    snprintf(line, sizeof line, "DIAG        : fmt=%d win=%dx%d gk=%d wd=%d",
             hs.diag_fmt, hs.diag_w, hs.diag_h,
             (int)hs.diag_gk, (int)hs.diag_wd);
    dl.text(6, y, line, kColorDim); y += 14;

    dl.text(6, y, "TAP BACKGROUND: ROTATE/MIRROR VIEW", kColorDim); y += 14;
}

static void draw_train_page(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    (void)hs;
    f32 y = 30;
    dl.text(6, y, "LIVE TRAINING (XOR 2-8-1, SGD)", kColorText); y += 14;
    char line[128];
    snprintf(line, sizeof line, "loss        : %.6f", g_loss);
    dl.text(6, y, line, kColorAccent); y += 14;
    snprintf(line, sizeof line, "generation  : %u", g_generation);
    dl.text(6, y, line, kColorDim); y += 14;
    snprintf(line, sizeof line, "bench       : %.0f ns/iter", g_bench_ns);
    dl.text(6, y, line, kColorDim); y += 14;
    y += 8;
    draw_button(dl, 8, y, (w - 24) / 2, 26, ACT_TRAIN_500, "TRAIN 500");
    draw_button(dl, 16 + (w - 24) / 2, y, (w - 24) / 2, 26, ACT_TRAIN_5000, "TRAIN 5000");
    y += 34;
    draw_button(dl, 8, y, w - 16, 26, ACT_RESET, "RESET MODEL (random)");
    y += 34;
    dl.text(6, y, "training is free; mutations need OWNER signature", kColorDim);
}

static void draw_evolve_page(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    f32 y = 30;
    dl.text(6, y, "EVOLUTION (Gatekeeper-gated)", kColorText); y += 14;
    char line[160];
    snprintf(line, sizeof line, "loss=%.4f gen=%u nonce=%llu",
             g_loss, g_generation, (unsigned long long)g_evo_nonce);
    dl.text(6, y, line, kColorDim); y += 14;
    if (!g_status.empty()) {
        dl.text(6, y, g_status.c_str(),
                str_contains(g_status, "DENIED") ? kColorError : kColorWarn);
        y += 14;
    }
    if (hs.safe_mode) {
        dl.text(6, y, "SAFE MODE: MUTATIONS BLOCKED", kColorError); y += 14;
        return;
    }
    y += 4;
    draw_button(dl, 8, y, w - 16, 26, ACT_PROPOSE, "1. PROPOSE MUTATION");
    y += 32;
    draw_button(dl, 8, y, w - 16, 26, ACT_SIGN, "2. SIGN AS OWNER (CYBERGHOST)");
    y += 32;
    draw_button(dl, 8, y, w - 16, 26, ACT_APPLY, "3. APPLY (GATEKEEPER VERIFIES)");
    y += 32;
    draw_button(dl, 8, y, (w - 24) / 2, 26, ACT_AUTO,
                g_auto ? "AUTO-EVOLVE: ON" : "AUTO-EVOLVE: OFF");
    draw_button(dl, 16 + (w - 24) / 2, y, (w - 24) / 2, 26, ACT_ROLLBACK, "ROLLBACK");
    y += 32;
    dl.text(6, y, "auto-rollback on degradation; nonce burned per apply", kColorDim);
}

static void draw_ui(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    g_buttons.clear();
    dl.rect(0, 0, w, h, kColorBg);

    // Header panel.
    dl.rect(0, 0, w, 22, kColorPanel);
    dl.frame(0, 0, w, 22, kColorFrame, 1.0f);
    dl.text(6, 7, "CYBERGHOST AI", kColorAccent);

    if (g_page == PAGE_STATUS)      draw_status_page(dl, w, h, hs);
    else if (g_page == PAGE_TRAIN)  draw_train_page(dl, w, h, hs);
    else if (g_page == PAGE_EVOLVE) draw_evolve_page(dl, w, h, hs);
    else if (g_page == PAGE_CHAT)   draw_chat_page(dl, w, h, hs);
    else if (g_page == PAGE_MODELS) draw_models_page(dl, w, h, hs);

    // Bottom navigation.
    const f32 nav_y = h - 30;
    const f32 nbw = (w - 44) / 5.0f;
    draw_button(dl, 4, nav_y, nbw, 24, ACT_PAGE_CHAT, "CHAT");
    draw_button(dl, 12 + nbw, nav_y, nbw, 24, ACT_PAGE_MODELS, "MODEL");
    draw_button(dl, 20 + nbw * 2, nav_y, nbw, 24, ACT_PAGE_STATUS, "STATUS");
    draw_button(dl, 28 + nbw * 3, nav_y, nbw, 24, ACT_PAGE_TRAIN, "TRAIN");
    draw_button(dl, 36 + nbw * 4, nav_y, nbw, 24, ACT_PAGE_EVOLVE, "EVOLVE");
}

// ---------------------------------------------------------------------------
// Rendering. Virtual framebuffer at half resolution, pixel-doubled into the
// ANativeWindow buffer.
// ---------------------------------------------------------------------------
static void render(struct android_app* app, const HostState& hs, bool booted) {
    ANativeWindow* win = (ANativeWindow*)app->window;
    if (!win) return;

    // Force RGBA_8888: some devices default to RGB_565 (or another layout)
    // and the fast u32 path would then never trigger (permanent black screen).
    static ANativeWindow* configured = nullptr;
    if (configured != win) {
        const i32 rc = ANativeWindow_setBuffersGeometry(win, 0, 0,
                                                        WINDOW_FORMAT_RGBA_8888);
        CG_LOG_INFO("HOST", "render: setBuffersGeometry(RGBA_8888) = %d", rc);
        // Identity buffer transform: a stale compositor transform (from device
        // rotation at surface creation) mirrors/rotates CPU-rendered content.
        using set_transform_fn = int32_t (*)(ANativeWindow*, int32_t);
        if (auto f = (set_transform_fn)dlsym(RTLD_DEFAULT,
                                             "ANativeWindow_setBuffersTransform")) {
            const i32 trc = f(win, 0);   // NATIVE_WINDOW_TRANSFORM_IDENTITY
            CG_LOG_INFO("HOST", "render: setBuffersTransform(IDENTITY) = %d", trc);
        }
        configured = win;
    }

    ANativeWindow_Buffer buf;
    if (ANativeWindow_lock(win, &buf, nullptr) != 0) {
        CG_LOG_ERROR("HOST", "render: ANativeWindow_lock failed");
        return;
    }
    static bool logged_format = false;
    if (!logged_format) {
        CG_LOG_INFO("HOST", "render: buffer %dx%d stride=%d format=%d",
                    buf.width, buf.height, buf.stride, (int)buf.format);
        logged_format = true;
    }
    // Mirror the window geometry into the dashboard diagnostics.
    const_cast<HostState&>(hs).diag_fmt = buf.format;
    const_cast<HostState&>(hs).diag_w = buf.width;
    const_cast<HostState&>(hs).diag_h = buf.height;

    // Virtual framebuffer at half resolution, then pixel-doubled.
    const usize vw = (usize)buf.width / 2 ? (usize)buf.width / 2 : 1;
    const usize vh = (usize)buf.height / 2 ? (usize)buf.height / 2 : 1;
    g_vw = vw; g_vh = vh;
    Vec<u32> vfb;
    vfb.resize(vw * vh);

    DrawList dl;
    if (booted) {
        draw_ui(dl, (f32)vw, (f32)vh, hs);
    } else {
        dl.rect(0, 0, (f32)vw, (f32)vh, kColorBg);
        dl.text((f32)(vw / 2 - 52), (f32)(vh / 2 - 8), "CYBERGHOST AI", kColorAccent);
        dl.text((f32)(vw / 2 - 44), (f32)(vh / 2 + 8), "BOOTING ENGINE...", kColorDim);
    }
    rasterize(dl, vfb.data(), vw, vh, vw);

    const int mode = g_view_mode;
    const bool rgba = buf.format == WINDOW_FORMAT_RGBA_8888;
    if (rgba) {
        u32* dst = (u32*)buf.bits;
        const i64 stride = buf.stride;
        for (i64 y = 0; y < (i64)buf.height; ++y) {
            u32* row = dst + y * stride;
            for (i64 x = 0; x < (i64)buf.width; ++x) {
                usize sx = (usize)x / 2, sy = (usize)y / 2;
                if (mode & 1) sx = vw - 1 - sx;
                if (mode & 2) sy = vh - 1 - sy;
                const u32 px = vfb[sy * vw + sx];
                // Rasterizer emits 0x00RRGGBB; the window wants 0xAABBGGRR.
                row[x] = 0xff000000u
                       | ((px & 0x0000ffu) << 16)
                       | (px & 0x00ff00u)
                       | ((px & 0xff0000u) >> 16);
            }
        }
    } else {
        // RGB_565 fallback (draws correctly on legacy 16-bit windows).
        u16* dst = (u16*)buf.bits;
        const i64 stride = buf.stride;
        for (i64 y = 0; y < (i64)buf.height; ++y) {
            u16* row = dst + y * stride;
            for (i64 x = 0; x < (i64)buf.width; ++x) {
                usize sx = (usize)x / 2, sy = (usize)y / 2;
                if (mode & 1) sx = vw - 1 - sx;
                if (mode & 2) sy = vh - 1 - sy;
                const u32 px = vfb[sy * vw + sx];
                const u32 r = (px >> 16) & 0xffu, g = (px >> 8) & 0xffu, b = px & 0xffu;
                row[x] = (u16)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
            }
        }
    }
    ANativeWindow_unlockAndPost(win);
}

// ---------------------------------------------------------------------------
// Glue callbacks + main loop.
// ---------------------------------------------------------------------------
static int32_t on_input(struct android_app* app, AInputEvent* event) {
    (void)app;
    if (AMotionEvent_getAction(event) != AMOTION_EVENT_ACTION_DOWN) return 0;
    const f32 wx = AMotionEvent_getX(event, 0);
    const f32 wy = AMotionEvent_getY(event, 0);
    usize sx = (usize)(wx / 2.0f), sy = (usize)(wy / 2.0f);
    if (g_vw > 1 && sx >= g_vw) sx = g_vw - 1;
    if (g_vh > 1 && sy >= g_vh) sy = g_vh - 1;
    // Inverse of the view transform applied at copy time.
    const int mode = g_view_mode;
    if (mode & 1) sx = g_vw - 1 - sx;
    if (mode & 2) sy = g_vh - 1 - sy;
    for (usize i = 0; i < g_buttons.size(); ++i) {
        const UiButton& b = g_buttons[i];
        if ((f32)sx >= b.x && (f32)sx < b.x + b.w &&
            (f32)sy >= b.y && (f32)sy < b.y + b.h) {
            g_tap_action = b.id;
            CG_LOG_INFO("HOST", "button %d tapped", b.id);
            return 1;
        }
    }
    g_view_mode = (mode + 1) & 3;
    CG_LOG_INFO("HOST", "view mode -> %d", (mode + 1) & 3);
    return 1;
}

static void handle_cmd(struct android_app* app, int32_t cmd) {
    (void)app;
    switch (cmd) {
        case APP_CMD_INIT_WINDOW:
            CG_LOG_INFO("HOST", "APP_CMD_INIT_WINDOW");
            break;
        case APP_CMD_TERM_WINDOW:
            CG_LOG_INFO("HOST", "APP_CMD_TERM_WINDOW");
            break;
        case APP_CMD_START:
            CG_LOG_INFO("HOST", "APP_CMD_START");
            break;
        case APP_CMD_RESUME:
        case APP_CMD_PAUSE:
        case APP_CMD_STOP:
            break;
        case APP_CMD_DESTROY:
            CG_LOG_INFO("HOST", "APP_CMD_DESTROY");
            break;
        default:
            break;
    }
}

static void process_action(int action, HostState* hs) {
    switch (action) {
        case ACT_PAGE_STATUS: g_page = PAGE_STATUS; break;
        case ACT_PAGE_TRAIN:  g_page = PAGE_TRAIN; break;
        case ACT_PAGE_EVOLVE: g_page = PAGE_EVOLVE; break;
        case ACT_TRAIN_500:  g_loss = model_train(g_model_w, 500, 0.5f); model_save(); break;
        case ACT_TRAIN_5000: g_loss = model_train(g_model_w, 5000, 0.5f); model_save(); break;
        case ACT_RESET:
            model_init_random(g_model_w);
            g_generation = 0;
            g_loss = model_loss(g_model_w);
            vec_copy(g_prev_w, g_model_w);
            g_evo_payload.clear(); g_evo_sig.clear(); g_evo_signed = false;
            model_save();
            g_status = "MODEL RESET";
            break;
        case ACT_PROPOSE:  evo_propose(); break;
        case ACT_SIGN:     evo_sign(); break;
        case ACT_APPLY:    evo_apply(); break;
        case ACT_ROLLBACK: evo_rollback(); break;
        case ACT_AUTO:
            g_auto = !g_auto;
            g_auto_last_ns = 0;
            g_status = g_auto ? "AUTO-EVOLVE ENABLED" : "AUTO-EVOLVE DISABLED";
            break;
        case ACT_PAGE_CHAT:   g_page = PAGE_CHAT; break;
        case ACT_PAGE_MODELS: g_page = PAGE_MODELS; scan_models(hs->data_dir); break;
        case ACT_CHAT_SAY:
            if (g_chat.loaded()) {
                if (!jni_ask_text("Message", DLG_CHAT, "")) {
                    g_models_status.assign("input dialog unavailable");
                }
            } else {
                g_models_status.assign("load a model first (MODEL page)");
            }
            break;
        case ACT_CHAT_STOP:   g_chat.request_stop(); break;
        case ACT_CHAT_CLEAR:  g_chat.clear_history(); break;
        case ACT_MODEL_DL:
            if (!g_dl_active) {
                if (jni_ask_text("Model URL", DLG_DLURL, kDefaultModelUrl))
                    g_dl_status.assign("waiting for URL...");
            }
            break;
        case ACT_WEB_FETCH:
            if (!g_web_active) {
                if (jni_ask_text("URL to fetch", DLG_WEBURL, "http://example.com"))
                    g_web_status.assign("waiting for URL...");
            }
            break;
        case ACT_MODEL_SCAN: scan_models(hs->data_dir); break;
        default:
            if (action >= ACT_MODEL_LOAD0 && action < ACT_MODEL_LOAD0 + 6) {
                start_model_load(action - ACT_MODEL_LOAD0);
            }
            break;
    }
    hs->crashes = watchdog::total_crashes();
}

void android_main(struct android_app* app) {
    HostState hs;
    app->onAppCmd = handle_cmd;
    app->onInputEvent = on_input;

    int events;
    struct android_poll_source* source;
    while (app->destroyRequested == 0) {
        while (ALooper_pollAll(hs.booted ? 100 : 100, nullptr, &events,
                               (void**)&source) >= 0) {
            if (source != nullptr) source->process(app, source);
        }
        if (app->window == nullptr) continue;
        if (!hs.booted) {
            render(app, hs, false);   // visible splash while the engine boots
            host_boot(app, &hs);
            CG_LOG_INFO("HOST", "engine boot complete (safe_mode=%d)",
                        (int)hs.safe_mode);
        }
        if (g_tap_action != ACT_NONE) {
            const int a = g_tap_action;
            g_tap_action = ACT_NONE;
            process_action(a, &hs);
        }
        // Dialog results (Java -> native).
        if (g_dlg_done) {
            pthread_mutex_lock(&g_dlg_mu);
            const int dlg = g_dlg_id;
            Str text;
            text.assign(g_dlg_text.c_str());
            g_dlg_done = false;
            g_dlg_id = DLG_NONE;
            pthread_mutex_unlock(&g_dlg_mu);
            if (dlg == DLG_CHAT && text.size() && g_chat.state() == chat::ST_IDLE)
                g_chat.generate(text.c_str(), 384);
            else if (dlg == DLG_DLURL && text.size() && !g_dl_active) {
                g_dl_url.assign(text.c_str());
                g_dl_active = true;
                g_dl_done = 0;
                g_dl_total = 0;
                pthread_t t;
                pthread_create(&t, nullptr, download_model_thread, nullptr);
                pthread_detach(t);
            } else if (dlg == DLG_WEBURL && text.size() && !g_web_active) {
                g_web_active = true;
                g_web_status.assign("fetching...");
                Str* u = new Str(text.c_str());
                pthread_t t;
                pthread_create(&t, nullptr, web_fetch_thread, u);
                pthread_detach(t);
            }
        }
        if (g_auto && !hs.safe_mode) {
            const u64 now = (u64)now_ns();
            if (g_auto_last_ns == 0 || now - g_auto_last_ns > 2000000000ull) {
                g_auto_last_ns = now;
                evo_auto_chain();
            }
        }
        watchdog::heartbeat(0);
        hs.crashes = watchdog::total_crashes();
        render(app, hs, true);
    }
    host_teardown();
}
