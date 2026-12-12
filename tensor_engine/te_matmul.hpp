// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_matmul.hpp
//  Blocked SGEMM/GEMV on the engine's own SIMD kernels. Row-major A (M x K),
//  with B stored row-major as (N x K) so the inner loop is a dot product over
//  contiguous memory (GGUF row-major weights fit this form directly).
// ============================================================================
#pragma once
#include "te_tensor.hpp"

namespace cg {
namespace te {

// out[M x N] = x[M x K] * w[N x K]^T   (w row-major N x K, out row-major M x N).
void matmul(const f32* x, usize M, usize K,
            const f32* w, usize N,
            f32* out);

// y[N] = w[N x K] * x[K]   (row-major weight matrix times dense vector).
void matvec(const f32* w, usize N, usize K, const f32* x, f32* y);

// Same contract as matvec, but the weight rows are quantized views (F32/F16/
// Q8_0 over an mmap): rows are dequantized on the fly into a thread-local
// scratch buffer before the dot product. F32 payloads take the dense path.
void matvec_q(const QTensor& w, const f32* x, f32* y);

// C[M x N] += alpha * A[M x K] * B[K x N], all row-major.
void gemm_accum(f32 alpha, const f32* A, usize M, usize K,
                const f32* B, usize N, f32* C);

} // namespace te
} // namespace cg
