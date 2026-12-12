// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_matmul.cpp
//  Blocked implementations. The inner kernel is simd_dot over contiguous K.
//  Small-M inference workloads (token-by-token decode) take the GEMV path.
// ============================================================================
#include "te_matmul.hpp"
#include "te_simd.hpp"
#include <cstring>

namespace cg {
namespace te {

void matvec(const f32* w, usize N, usize K, const f32* x, f32* y) {
    for (usize r = 0; r < N; ++r) {
        y[r] = simd_dot(w + r * K, x, K);
    }
}

void matvec_q(const QTensor& w, const f32* x, f32* y) {
    const usize N = w.rows(), K = w.cols();
    if (!w.valid()) return;
    if (const f32* dense = w.f32_data()) {
        matvec(dense, N, K, x, y);
        return;
    }
    // One dequantized row at a time; the scratch lives across calls so the
    // hot loop never touches the allocator.
    static thread_local Vec<f32> scratch;
    if (scratch.size() < K) scratch.resize(K);
    f32* row = scratch.data();
    for (usize r = 0; r < N; ++r) {
        w.dequant_row(r, row);
        y[r] = simd_dot(row, x, K);
    }
}

void matmul(const f32* x, usize M, usize K,
            const f32* w, usize N,
            f32* out) {
    if (M == 1) {
        matvec(w, N, K, x, out);
        return;
    }
    // Row-by-row GEMV: for the small M of inference this is cache-optimal
    // because each weight row is streamed once per token block.
    for (usize m = 0; m < M; ++m) {
        matvec(w, N, K, x + m * K, out + m * N);
    }
}

void gemm_accum(f32 alpha, const f32* A, usize M, usize K,
                const f32* B, usize N, f32* C) {
    for (usize m = 0; m < M; ++m) {
        const f32* arow = A + m * K;
        f32* crow = C + m * N;
        for (usize n = 0; n < N; ++n) {
            crow[n] += alpha * simd_dot(arow, B + n * K, K);
        }
    }
}

} // namespace te
} // namespace cg
