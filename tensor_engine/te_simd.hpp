// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_simd.hpp
//  Runtime CPU feature detection and SIMD micro-kernels (f32).
//  x86_64: AVX-512F / AVX2 / FMA via cpuid. ARM64: NEON + DotProd via
//  getauxval( HWCAP ). Portable scalar fallback everywhere. Zero deps.
//
//  NOTA (pt-PT): A deteccao em runtime permite um unico binario por OS
//  (Windows x64/ARM64, Linux x64/ARM64, Android ARM64). Nao compilar este
//  header com -mavx2 global: os caminhos SIMD sao ativados por funcao via
//  target pragmas quando disponivel.
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"

namespace cg {
namespace te {

enum class SimdLevel : u32 {
    Scalar = 1,
    Neon   = 2,
    Avx2   = 2,
    Avx512 = 3,
};

// ---------------------------------------------------------------------------
// Runtime feature flags (detected once, thread-safe).
// ---------------------------------------------------------------------------
struct CpuFeatures {
    bool fma = false;
    bool avx2 = false;
    bool avx512f = false;
    bool neon = false;
    bool neon_dotprod = false;
    SimdLevel level = SimdLevel::Scalar;
};

const CpuFeatures& cpu_features();

// ---------------------------------------------------------------------------
// Micro-kernels. All operate on contiguous f32 buffers.
//   dot    : sum(a[0..n]) * b[0..n)
//   axpy   : y[i] += alpha * x[i]
//   scale  : y[i] *= s
// ---------------------------------------------------------------------------
f32 simd_dot(const f32* a, const f32* b, usize n);
void simd_axpy(f32 alpha, const f32* x, f32* y, usize n);
void simd_scale(f32 s, f32* y, usize n);
void simd_add(f32* dst, const f32* src, usize n);

// y[i] = x[i] * (1 / sqrt(mean(x^2) + eps))  -- RMSNorm normalization factor.
f32 simd_rms_norm_factor(const f32* x, usize n, f32 eps);

// Softmax in place over n elements (numerically stable).
void simd_softmax(f32* v, usize n);

// silu(x) = x * sigmoid(x), elementwise.
void simd_silu(const f32* x, f32* y, usize n);

#if CG_ARCH_X86_64
// Runtime-targeted AVX2/FMA kernel (never compiled into the default path).
f32 dot_avx2(const f32* a, const f32* b, usize n);
f32 dot_avx512(const f32* a, const f32* b, usize n);
#endif

} // namespace te
} // namespace cg
