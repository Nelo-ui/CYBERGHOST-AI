// ============================================================================
//  CYBERGHOST AI -- security_cybergost/cg_watchdog.cpp
//  NOTE (pt-PT): o handler de sinais e' async-signal-safe por construcao
//  (apenas write(2) num fd pre-aberto + _exit). A reescrita do journal e
//  o rollback real sao feitos pela thread monitora ou pelo relancador.
// ============================================================================
#include "cg_watchdog.hpp"
#include "cybergost_gatekeeper.hpp"
#include "../kernel/cg_log.hpp"
#include <atomic>
#include <mutex>
#include <cstring>
#include <cstdio>

#if defined(CG_PLATFORM_WINDOWS)
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>
#endif

namespace cg {
namespace watchdog {

static std::mutex g_mu;
static Str g_state_dir;
static std::atomic<u32> g_total_crashes{0};
static std::atomic<bool> g_running{false};

static JournalRecord g_active{};
static JournalRecord g_previous{};
static bool g_has_previous = false;

// Heartbeat slots: 16 monitored execution lanes.
constexpr u32 MAX_SLOTS = 16;
static std::atomic<i64> g_last_beat[MAX_SLOTS];
static std::atomic<i64> g_deadline[MAX_SLOTS];

#if !defined(CG_PLATFORM_WINDOWS)
static int g_signal_pipe_w = -1;  // async-signal-safe crash channel
#endif

// ---------------------------------------------------------------------------
// Journal persistence (plain binary, sha256 sealed tail).
// ---------------------------------------------------------------------------
static Str journal_path() {
    Str p(g_state_dir.c_str());
    p.append("/watchdog.journal");
    return p;
}

static bool journal_load() {
    FILE* f = fopen(journal_path().c_str(), "rb");
    if (!f) return false;
    JournalRecord recs[2];
    usize got = fread(recs, sizeof(recs), 1, f);
    u8 stored[32];
    bool have_tail = fread(stored, 32, 1, f) == 1;
    fclose(f);
    if (got != 1 || !have_tail) return false;
    // recs[0] (previous) may legitimately be an empty record; the active
    // record must always carry the journal magic.
    if (memcmp(recs[1].magic, "CGWDJB01", 8) != 0) return false;

    u8 tail_input[sizeof(recs) + 9];
    memcpy(tail_input, recs, sizeof(recs));
    memcpy(tail_input + sizeof(recs), "CGWD-TAIL", 9);
    u8 calc[32];
    sha256(tail_input, sizeof(tail_input), calc);
    if (memcmp(calc, stored, 32) != 0) return false;

    g_previous = recs[0];
    g_active = recs[1];
    g_has_previous = recs[0].state == (u32)EntryState::Good &&
                     recs[0].module_path[0] != 0;
    return true;
}

static void journal_save_locked() {
    JournalRecord recs[2] = {g_previous, g_active};
    u8 tail_input[sizeof(recs) + 9];
    memcpy(tail_input, recs, sizeof(recs));
    memcpy(tail_input + sizeof(recs), "CGWD-TAIL", 9);
    u8 calc[32];
    sha256(tail_input, sizeof(tail_input), calc);

    FILE* f = fopen(journal_path().c_str(), "wb");
    if (!f) return;
    fwrite(recs, sizeof(recs), 1, f);
    fwrite(calc, 32, 1, f);
    fclose(f);
}

// ---------------------------------------------------------------------------
// Crash handling
// ---------------------------------------------------------------------------
#if defined(CG_PLATFORM_WINDOWS)

static const char* g_crash_pipe = nullptr;

static LONG WINAPI vectored_crash(PEXCEPTION_POINTERS ep) {
    const char* reason = "UNKNOWN";
    switch (ep->ExceptionRecord->ExceptionCode) {
        case EXCEPTION_ACCESS_VIOLATION:     reason = "ACCESS_VIOLATION"; break;
        case EXCEPTION_ILLEGAL_INSTRUCTION:  reason = "ILLEGAL_INSTRUCTION"; break;
        case EXCEPTION_STACK_OVERFLOW:       reason = "STACK_OVERFLOW"; break;
        case EXCEPTION_FLT_DIVIDE_BY_ZERO:   reason = "FLT_DIV0"; break;
        case EXCEPTION_INT_DIVIDE_BY_ZERO:   reason = "INT_DIV0"; break;
        default: break;
    }
    g_total_crashes.fetch_add(1, std::memory_order_relaxed);
    if (g_crash_pipe) {
        HANDLE h = CreateFileA(g_crash_pipe, GENERIC_WRITE, 0, nullptr,
                               OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD wr = 0;
            WriteFile(h, reason, (DWORD)strlen(reason), &wr, nullptr);
            FlushFileBuffers(h);
            CloseHandle(h);
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

#else

static void posix_crash_handler(int sig) {
    g_total_crashes.fetch_add(1, std::memory_order_relaxed);
    const char* reason =
        sig == SIGSEGV ? "SIGSEGV" :
        sig == SIGBUS  ? "SIGBUS"  :
        sig == SIGFPE  ? "SIGFPE"  : "SIGABRT";
    if (g_signal_pipe_w >= 0) {
        ssize_t rc = write(g_signal_pipe_w, reason, strlen(reason));
        CG_UNUSED(rc);
    }
    // Restore-and-die: the relauncher (cg_main supervisor loop) reloads the
    // journal and rolls back to the last Good module before respawning.
    _exit(70);
}

#endif

// ---------------------------------------------------------------------------
// Heartbeat monitor thread
// ---------------------------------------------------------------------------
static void monitor_loop() {
    while (g_running.load(std::memory_order_relaxed)) {
        sleep_ms(100);
        i64 now = now_ns();
        for (u32 s = 0; s < MAX_SLOTS; ++s) {
            i64 dl = g_deadline[s].load(std::memory_order_relaxed);
            if (dl <= 0) continue;
            i64 beat = g_last_beat[s].load(std::memory_order_relaxed);
            if (beat > 0 && now - beat > dl) {
                CG_LOG_ERROR("WATCHDOG",
                             "slot %u missed heartbeat deadline (%lld ns); degradation rollback",
                             s, (long long)(now - beat));
                g_deadline[s].store(0, std::memory_order_relaxed);
                char path[256];
                if (rollback(path, sizeof(path))) {
                    CG_LOG_WARN("WATCHDOG", "rollback target: %s", path);
                    // The hot-swap layer subscribes to rollback via
                    // hotswap::reload_from(path); the monitor only records.
                }
            }
        }
    }
}

#if defined(CG_PLATFORM_WINDOWS)
static DWORD WINAPI monitor_thread(LPVOID) { monitor_loop(); return 0; }
#else
static void* monitor_thread(void*) { monitor_loop(); return nullptr; }
#endif

static uptr g_thread = 0;

// ---------------------------------------------------------------------------
bool init(const char* state_dir) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_state_dir.assign(state_dir);
    for (u32 s = 0; s < MAX_SLOTS; ++s) {
        g_last_beat[s].store(0);
        g_deadline[s].store(0);
    }
    journal_load();

#if defined(CG_PLATFORM_WINDOWS)
    AddVectoredExceptionHandler(1, &vectored_crash);
#else
    int fds[2];
    if (pipe(fds) == 0) {
        fcntl(fds[0], F_SETFL, O_NONBLOCK);
        g_signal_pipe_w = fds[1];
    }
    struct sigaction sa{};
    sa.sa_handler = posix_crash_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_ONSTACK;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
#endif

    g_running.store(true);
#if defined(CG_PLATFORM_WINDOWS)
    g_thread = (uptr)CreateThread(nullptr, 0, monitor_thread, nullptr, 0, nullptr);
#else
    pthread_t t;
    if (pthread_create(&t, nullptr, monitor_thread, nullptr) == 0)
        g_thread = (uptr)t;
#endif
    CG_LOG_INFO("WATCHDOG", "initialized (state dir: %s)", state_dir);
    return true;
}

void shutdown() {
    g_running.store(false);
    sleep_ms(150);
    std::lock_guard<std::mutex> lk(g_mu);
    journal_save_locked();
}

bool mark_swapped(const char* module_path, const u8 module_hash[32],
                  u64 proposal_nonce) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_active.state == (u32)EntryState::Good) {
        g_previous = g_active;
        g_has_previous = true;
    }
    secure_zero(&g_active, sizeof(g_active));
    memcpy(g_active.magic, "CGWDJB01", 8);
    g_active.version = 1;
    g_active.state = (u32)EntryState::Candidate;
    g_active.nonce = proposal_nonce;
    g_active.applied_ns = (u64)now_ns();
    g_active.abi_epoch = CG_ABI_EPOCH;
    memcpy(g_active.module_hash, module_hash, 32);
    snprintf(g_active.module_path, sizeof(g_active.module_path), "%s", module_path);
    if (g_has_previous)
        snprintf(g_active.previous_path, sizeof(g_active.previous_path), "%s",
                 g_previous.module_path);
    journal_save_locked();
    CG_LOG_INFO("WATCHDOG", "candidate marked: %s", module_path);
    return true;
}

bool promote_candidate() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_active.state != (u32)EntryState::Candidate) return false;
    g_active.state = (u32)EntryState::Good;
    g_previous = g_active;
    g_has_previous = true;
    journal_save_locked();
    CG_LOG_INFO("WATCHDOG", "candidate promoted to GOOD");
    return true;
}

bool last_good(char* out_path, usize out_len) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_has_previous) return false;
    if (out_path) snprintf(out_path, out_len, "%s", g_previous.module_path);
    return true;
}

bool active_module(char* out_path, usize out_len, u64* nonce_out) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_active.magic[0] == 0) return false;
    if (g_active.state != (u32)EntryState::Candidate &&
        g_active.state != (u32)EntryState::Good) return false;
    if (out_path) snprintf(out_path, out_len, "%s", g_active.module_path);
    if (nonce_out) *nonce_out = g_active.nonce;
    return true;
}

bool rollback(char* out_path, usize out_len) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_has_previous) {
        CG_LOG_WARN("WATCHDOG", "no signed-good module to roll back to");
        return false;
    }
    g_active.state = (u32)EntryState::Retired;
    g_active.crash_count += 1;
    char retired[256];
    snprintf(retired, sizeof(retired), "%s", g_active.module_path);
    journal_save_locked();
    snprintf(out_path, out_len, "%s", g_previous.module_path);
    CG_LOG_WARN("WATCHDOG", "rollback: %s -> %s", retired, g_previous.module_path);
    return true;
}

u32 total_crashes() { return g_total_crashes.load(std::memory_order_relaxed); }

void heartbeat(u32 slot) {
    if (slot < MAX_SLOTS) g_last_beat[slot].store(now_ns(), std::memory_order_relaxed);
}

void register_slot(u32 slot, i64 deadline_ns) {
    if (slot < MAX_SLOTS) {
        g_deadline[slot].store(deadline_ns, std::memory_order_relaxed);
        g_last_beat[slot].store(now_ns(), std::memory_order_relaxed);
    }
}

} // namespace watchdog
} // namespace cg
