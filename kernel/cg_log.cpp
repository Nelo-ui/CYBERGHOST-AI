// ============================================================================
//  CYBERGOST AI -- kernel/cg_log.cpp
// ============================================================================
#include "cg_log.hpp"
#include "cg_base.hpp"

#include <cstdarg>
#include <mutex>
#if !defined(CG_PLATFORM_WINDOWS)
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#else
#include <windows.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace cg {

i64 now_ns() {
#if defined(CG_PLATFORM_WINDOWS)
    static LARGE_INTEGER freq = []{ LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (i64)((c.QuadPart * 1000000000ull) / (u64)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (i64)ts.tv_sec * 1000000000ll + (i64)ts.tv_nsec;
#endif
}

void sleep_ms(u32 ms) {
#if defined(CG_PLATFORM_WINDOWS)
    Sleep(ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, nullptr);
#endif
}

void fatal(const char* file, int line, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[CYBERGHOST][FATAL] %s:%d %s\n", file, line, buf);
    fflush(stderr);
    abort();
}

// ---------------------------------------------------------------------------
static std::mutex g_log_mu;
static LogLevel g_level = LogLevel::Info;
static FILE* g_journal = nullptr;
static Str g_journal_path;

static const char* lvl_name(LogLevel l) {
    switch (l) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
        default:              return "FATAL";
    }
}

void log_init(const char* journal_path) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_journal_path.assign(journal_path);
    if (g_journal) fclose(g_journal);
    g_journal = fopen(journal_path, "a");
}

void log_set_level(LogLevel lvl) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_level = lvl;
}

LogLevel log_get_level() {
    std::lock_guard<std::mutex> lk(g_log_mu);
    return g_level;
}

static void log_line(LogLevel lvl, const char* tag, char* buf, usize n) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    if ((u32)lvl < (u32)g_level && lvl != LogLevel::Fatal) return;
    i64 ns = now_ns();
    i64 ms = ns / 1000000;
    time_t sec = (time_t)(ms / 1000);
    int frac = (int)(ms % 1000);
    struct tm tmv{};
#if defined(CG_PLATFORM_WINDOWS)
    localtime_s(&tmv, &sec);
#else
    localtime_r(&sec, &tmv);
#endif
    fprintf(stderr, "%04d-%02d-%02d %02d:%02d:%02d.%03d [%s][%s] %.*s\n",
            tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
            tmv.tm_hour, tmv.tm_min, tmv.tm_sec, frac,
            lvl_name(lvl), tag, (int)n, buf);
    fflush(stderr);
#if defined(__ANDROID__)
    // Native stderr is invisible on Android; mirror to logcat (tag: CG).
    __android_log_print(
        lvl == LogLevel::Error || lvl == LogLevel::Fatal ? ANDROID_LOG_ERROR
        : lvl == LogLevel::Warn ? ANDROID_LOG_WARN : ANDROID_LOG_INFO,
        "CG", "[%s] %.*s", tag, (int)n, buf);
#endif
    if (g_journal) {
        fprintf(g_journal, "%04d-%02d-%02d %02d:%02d:%02d.%03d [%s][%s] %.*s\n",
                tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                tmv.tm_hour, tmv.tm_min, tmv.tm_sec, frac,
                lvl_name(lvl), tag, (int)n, buf);
        fflush(g_journal);
    }
}

void log_write(LogLevel lvl, const char* tag, const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((usize)n >= sizeof(buf)) n = (int)sizeof(buf) - 1;
    log_line(lvl, tag, buf, (usize)n);
}

} // namespace cg
