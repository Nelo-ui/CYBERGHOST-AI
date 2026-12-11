// ============================================================================
//  CYBERGHOST AI -- kernel/cg_base.hpp
//  Fundamental fixed-width types, atomics, time, assertions, platform macros.
//  Zero external dependencies. C++20 / C11. English identifiers only.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cassert>

#if defined(_WIN32) || defined(_WIN64)
#  define CG_PLATFORM_WINDOWS 1
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#else
#  define CG_PLATFORM_POSIX 1
#  if defined(__ANDROID__)
#    define CG_PLATFORM_ANDROID 1
#  elif defined(__linux__)
#    define CG_PLATFORM_LINUX 1
#  endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  define CG_ARCH_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define CG_ARCH_ARM64 1
#endif

#if defined(__AVX512F__)
#  define CG_SIMD_LEVEL 3
#elif defined(__AVX2__)
#  define CG_SIMD_LEVEL 2
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#  define CG_SIMD_LEVEL 2
#else
#  define CG_SIMD_LEVEL 1
#endif

#define CG_COUNTOF(a) (sizeof(a) / sizeof((a)[0]))
#define CG_OFFSETOF(t, m) ((size_t) & ((t*)0)->m)
#define CG_UNUSED(x) ((void)(x))
#define CG_LIKELY(x) (__builtin_expect(!!(x), 1))
#define CG_UNLIKELY(x) (__builtin_expect(!!(x), 0))

namespace cg {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8  = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using f32 = float;
using f64 = double;
using usize = size_t;
using uptr  = uintptr_t;
using iptr  = intptr_t;

constexpr u64 KB = 1024ull;
constexpr u64 MB = 1024ull * KB;
constexpr u64 GB = 1024ull * MB;

// Non-copyable CRTP-free base for engine singletons / subsystem handles.
class NonCopyable {
protected:
    NonCopyable() = default;
    ~NonCopyable() = default;
    NonCopyable(const NonCopyable&) = delete;
    NonCopyable& operator=(const NonCopyable&) = delete;
};

inline u64 rotl64(u64 x, int r) { return (x << r) | (x >> (64 - r)); }

// FNV-1a 64-bit; used as the canonical in-process hash for identifiers.
inline u64 fnv1a64(const void* data, usize len, u64 seed = 0xcbf29ce484222325ull) {
    const u8* p = (const u8*)data;
    u64 h = seed;
    for (usize i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

inline u64 fnv1a64_str(const char* s, u64 seed = 0xcbf29ce484222325ull) {
    return s ? fnv1a64(s, strlen(s), seed) : seed;
}

inline u64 mix64(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// Constant-time memory comparison (for tag/mac comparisons in the Gatekeeper).
inline int ct_memcmp(const void* a, const void* b, usize n) {
    const u8* pa = (const u8*)a;
    const u8* pb = (const u8*)b;
    u8 d = 0;
    for (usize i = 0; i < n; ++i) d |= (u8)(pa[i] ^ pb[i]);
    return (int)d;
}

inline void secure_zero(void* p, usize n) {
    volatile u8* v = (volatile u8*)p;
    while (n--) *v++ = 0;
}

// Monotonic clock in nanoseconds (performance counters only; wall clock lives
// in the platform layers where the OS APIs are already available).
i64 now_ns();
void sleep_ms(u32 ms);

// Tiny deterministic PRNG (splitmix64). Used for sandbox/benchmark seeding;
// never for key material.
struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9e3779b97f4a7c15ull) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 next_u32() { return (u32)(next() >> 32); }
    f32 next_f32() { return (f32)((next() >> 40) * (1.0 / 16777216.0)); }
};

// ---------------------------------------------------------------------------
// Fatal error: log and abort. Used only where recovery is impossible by
// design (e.g. Gatekeeper detects immutable-core tampering).
// ---------------------------------------------------------------------------
[[noreturn]] void fatal(const char* file, int line, const char* fmt, ...);

#define CG_FATAL(...) ::cg::fatal(__FILE__, __LINE__, __VA_ARGS__)
#define CG_ASSERT(cond) do { if (CG_UNLIKELY(!(cond))) { \
    CG_FATAL("assert failed: %s", #cond); } } while (0)

} // namespace cg
