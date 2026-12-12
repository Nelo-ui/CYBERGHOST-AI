// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_simd.cpp
//  See te_simd.hpp. Kernels are written twice: a best-effort auto-vectorized
//  portable loop (safe under -O2 on every target) and explicit intrinsics
//  paths guarded by compile-time + runtime feature checks.
// ============================================================================
#include "te_simd.hpp"
#include <cmath>

#if CG_ARCH_X86_64
#  include <immintrin.h>
#endif

#if CG_PLATFORM_WINDOWS && CG_ARCH_X86_64
#  include <intrin.h>
#elif CG_ARCH_X86_64
#  include <cpuid.h>
#endif

#if CG_PLATFORM_POSIX && CG_ARCH_ARM64
#  include <sys/auxv.h>
#endif

namespace cg {
namespace te {

static CpuFeatures g_feats;
static bool g_feats_ready = false;

// mingw-gcc declares _xgetbv as always_inline requiring the xsave target;
// MSVC accepts a plain call. The wrapper keeps both toolchains happy.
#if CG_PLATFORM_WINDOWS && CG_ARCH_X86_64
#  if defined(__GNUC__)
__attribute__((target("xsave")))
#  endif
static unsigned long long read_xcr0(unsigned int idx) {
    return _xgetbv(idx);
}
#endif

static void detect_features() {
    CpuFeatures& f = g_feats;
#if CG_ARCH_X86_64
    u32 regs[4] = {0, 0, 0, 0};
#  if CG_PLATFORM_WINDOWS
    __cpuid((int*)regs, 1);
    bool osxsave = (regs[2] & (1u << 27)) != 0;
    f.fma = (regs[2] & (1u << 12)) != 0;
    bool avx = (regs[2] & (1u << 28)) != 0;
    if (osxsave && avx) {
        unsigned long long xcr0 = read_xcr0(0);
        bool ymm = (xcr0 & 0x6ull) == 0x6ull;
        if (ymm) {
            __cpuid((int*)regs, 7);
            f.avx2 = (regs[1] & (1u << 5)) != 0;
            if ((xcr0 & 0xe0ull) == 0xe0ull) {
                __cpuid((int*)regs, 7);
                f.avx512f = (regs[1] & (1u << 16)) != 0;
            }
        }
    }
#  else
    if (__get_cpuid(1, &regs[0], &regs[1], &regs[2], &regs[3])) {
        bool osxsave = (regs[2] & (1u << 27)) != 0;
        f.fma = (regs[2] & (1u << 12)) != 0;
        bool avx = (regs[2] & (1u << 28)) != 0;
        if (osxsave && avx) {
            u32 a, b, c, d;
            if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
                f.avx2 = (b & (1u << 5)) != 0;
                f.avx512f = (b & (1u << 16)) != 0;
            }
        }
    }
#  endif
    if (f.avx512f) f.level = SimdLevel::Avx512;
    else if (f.avx2) f.level = SimdLevel::Avx2;
#elif CG_ARCH_ARM64
    f.neon = true;  // NEON is mandatory on AArch64.
#  if CG_PLATFORM_POSIX
    unsigned long hw = getauxval(AT_HWCAP);
    f.neon_dotprod = (hw & (1ul << 20)) != 0;  // HWCAP_ASIMDDHP
#  endif
    f.level = SimdLevel::Neon;
#endif
    g_feats_ready = true;
}

const CpuFeatures& cpu_features() {
    if (!g_feats_ready) detect_features();
    return g_feats;
}

// ---------------------------------------------------------------------------
// Portable kernels (auto-vectorize cleanly; correct on every target).
// ---------------------------------------------------------------------------
static f32 dot_portable(const f32* a, const f32* b, usize n) {
    f32 sum = 0.0f;
    for (usize i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

#if CG_ARCH_X86_64
__attribute__((target("avx2,fma"))) f32 dot_avx2(const f32* a, const f32* b, usize n) {
    __m256 acc = _mm256_setzero_ps();
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    f32 tail = dot_portable(a + i, b + i, n - i);
    alignas(16) f32 tmp[4];
    _mm_store_ps(tmp, lo);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tail;
}

__attribute__((target("avx512f"))) f32 dot_avx512(const f32* a, const f32* b, usize n) {
    __m512 acc = _mm512_setzero_ps();
    usize i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    f32 tail = 0.0f;
    for (; i < n; ++i) tail += a[i] * b[i];
    return _mm512_reduce_add_ps(acc) + tail;
}
#endif

f32 simd_dot(const f32* a, const f32* b, usize n) {
#if CG_ARCH_X86_64
    const CpuFeatures& f = cpu_features();
    if (f.avx512f && n >= 32) return dot_avx512(a, b, n);
    if (f.avx2 && n >= 16) return dot_avx2(a, b, n);
#endif
    return dot_portable(a, b, n);
}

void simd_axpy(f32 alpha, const f32* x, f32* y, usize n) {
    for (usize i = 0; i < n; ++i) y[i] += alpha * x[i];
}

void simd_scale(f32 s, f32* y, usize n) {
    for (usize i = 0; i < n; ++i) y[i] *= s;
}

void simd_add(f32* dst, const f32* src, usize n) {
    for (usize i = 0; i < n; ++i) dst[i] += src[i];
}

f32 simd_rms_norm_factor(const f32* x, usize n, f32 eps) {
    f32 ss = 0.0f;
    for (usize i = 0; i < n; ++i) ss += x[i] * x[i];
    f32 inv = 1.0f / sqrtf(ss / (f32)n + eps);
    return inv;
}

void simd_softmax(f32* v, usize n) {
    f32 mx = v[0];
    for (usize i = 1; i < n; ++i) if (v[i] > mx) mx = v[i];
    f32 sum = 0.0f;
    for (usize i = 0; i < n; ++i) {
        v[i] = expf(v[i] - mx);
        sum += v[i];
    }
    f32 inv = 1.0f / sum;
    for (usize i = 0; i < n; ++i) v[i] *= inv;
}

void simd_silu(const f32* x, f32* y, usize n) {
    for (usize i = 0; i < n; ++i) {
        f32 v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

} // namespace te
} // namespace cg
