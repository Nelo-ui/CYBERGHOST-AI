// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_hotswap.cpp
//  NOTA CRITICA (pt-PT): o hot-swap so acontece apos decisao Approved do
//  Gatekeeper e validacao do sandbox. O Watchdog (cg_watchdog) mantem o
//  journal que permite o rollback automatico em caso de crash.
// ============================================================================
#include "ev_hotswap.hpp"
#include "../security_cybergost/cg_watchdog.hpp"
#include "../security_cybergost/cybergost_gatekeeper.hpp"

#include <cstdio>
#include <cstring>

#if defined(CG_PLATFORM_WINDOWS)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cg {
namespace ev {

static bool file_sha256(const char* path, u8 out[32]) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    Sha256 s;
    sha256_init(&s);
    u8 buf[65536];
    usize n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) sha256_update(&s, buf, n);
    fclose(f);
    sha256_final(&s, out);
    return true;
}

bool HotSwapper::open_library(const char* path, uptr* handle_out,
                              cg_module_table_fn* fn_out, Str* err) {
#if defined(CG_PLATFORM_WINDOWS)
    HMODULE h = LoadLibraryA(path);
    if (!h) { if (err) *err = "hotswap: LoadLibrary failed"; return false; }
    *handle_out = (uptr)h;
    *fn_out = (cg_module_table_fn)(void*)GetProcAddress(h, CG_EV_ABI_SYMBOL);
#else
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        if (err) { *err = "hotswap: dlopen: "; err->append(dlerror()); }
        return false;
    }
    *handle_out = (uptr)h;
    *fn_out = (cg_module_table_fn)dlsym(h, CG_EV_ABI_SYMBOL);
#endif
    if (!*fn_out) {
        if (err) *err = "hotswap: module table symbol missing";
#if defined(CG_PLATFORM_WINDOWS)
        FreeLibrary((HMODULE)h);
#else
        dlclose(h);
#endif
        return false;
    }
    return true;
}

bool HotSwapper::load_candidate(const char* lib_path, u64 proposal_nonce, Str* err) {
    if (!lib_path) return false;
    uptr handle = 0;
    cg_module_table_fn fn = nullptr;
    if (!open_library(lib_path, &handle, &fn, err)) return false;

    cg_module_v1* t = const_cast<cg_module_v1*>(fn());
    if (!t) {
        if (err) *err = "hotswap: null module table";
#if defined(CG_PLATFORM_WINDOWS)
        FreeLibrary((HMODULE)handle);
#else
        dlclose((void*)handle);
#endif
        return false;
    }
    if (t->abi_epoch != CG_ABI_EPOCH) {
        if (err) *err = "hotswap: ABI epoch mismatch";
#if defined(CG_PLATFORM_WINDOWS)
        FreeLibrary((HMODULE)handle);
#else
        dlclose((void*)handle);
#endif
        return false;
    }

    // The previous candidate (if any) goes to the grace list.
    if (candidate_) {
        Retired r;
        r.handle = 0;  // candidate handle is not tracked separately; the lib
                       // stays mapped until shutdown(full) on POSIX because
                       // dlclose of in-use code is avoided by design.
        r.path = candidate_path_;
        retired_.push((Retired&&)r);
    }
    candidate_ = t;
    candidate_nonce_ = proposal_nonce;
    candidate_path_ = lib_path;
    if (!file_sha256(lib_path, candidate_hash_)) {
        memset(candidate_hash_, 0, 32);
    }
    return true;
}

bool HotSwapper::promote_candidate() {
    if (!candidate_) return false;

    // Previous active module to the grace list (code may still be executing
    // on other threads; never unmap it while the process runs).
    if (active_) {
        Retired r;
        r.handle = 0;
        r.path = active_path_;
        retired_.push((Retired&&)r);
    }

    active_ = candidate_;
    active_path_ = candidate_path_;
    candidate_ = nullptr;
    candidate_path_.clear();

    // Watchdog journal: new Candidate under probation; rollback pointer is
    // the last Good record. mark_swapped persists both paths + hash.
    return watchdog::mark_swapped(active_path_.c_str(), candidate_hash_,
                                  candidate_nonce_);
}

bool HotSwapper::rollback(Str* err) {
    char path[256];
    if (!watchdog::rollback(path, sizeof path)) {
        if (err) *err = "hotswap: no rollback target";
        return false;
    }
    uptr handle = 0;
    cg_module_table_fn fn = nullptr;
    if (!open_library(path, &handle, &fn, err)) return false;
    cg_module_v1* t = const_cast<cg_module_v1*>(fn());
    if (!t || t->abi_epoch != CG_ABI_EPOCH) {
        if (err) *err = "hotswap: rollback target rejected";
        return false;
    }
    active_ = t;
    active_path_ = path;
    candidate_ = nullptr;
    return true;
}

void HotSwapper::shutdown(bool full) {
    if (full) {
        retired_.clear();
        active_ = nullptr;
        candidate_ = nullptr;
        active_path_.clear();
        candidate_path_.clear();
    } else {
        retired_.clear();
        candidate_ = nullptr;
        candidate_path_.clear();
    }
}

} // namespace ev
} // namespace cg
