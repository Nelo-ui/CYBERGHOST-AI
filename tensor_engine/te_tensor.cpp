// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_tensor.cpp
// ============================================================================
#include "te_tensor.hpp"
#include <cmath>

namespace cg {
namespace te {

usize dtype_block_size(DType t) {
    switch (t) {
        case DType::Q8_0: return 32;
        case DType::F32:
        case DType::F16:
        default: return 1;
    }
}

usize dtype_bytes_per_block(DType t) {
    switch (t) {
        case DType::F32:  return 4;
        case DType::F16:  return 2;
        case DType::Q8_0: return 34;  // 32 x i8 + f16 scale
        default: return 4;
    }
}

f32 f16_to_f32(u16 h) {
    const u32 sign = (u32)(h & 0x8000u) << 16;
    const u32 exp  = (h >> 10) & 0x1fu;
    const u32 man  = h & 0x3ffu;
    u32 bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            u32 e = 0;
            u32 m = man;
            while (!(m & 0x400u)) { m <<= 1; ++e; }
            m &= 0x3ffu;
            bits = sign | ((127u - 15u - e - 1u) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    f32 out;
    memcpy(&out, &bits, 4);
    return out;
}

Tensor Tensor::create(const char* name, usize rows, usize cols) {
    Tensor t;
    t.name_ = name;
    t.rows_ = rows;
    t.cols_ = cols;
    if (rows && cols) {
        t.data_ = (f32*)malloc(rows * cols * sizeof(f32));
        CG_ASSERT(t.data_);
    }
    return t;
}

Tensor Tensor::from_raw(const char* name, DType t,
                        const u8* raw, usize n_raw_bytes,
                        usize rows, usize cols) {
    Tensor out = create(name, rows, cols);
    const usize total = rows * cols;
    if (!total) return out;
    switch (t) {
        case DType::F32: {
            CG_ASSERT(n_raw_bytes == total * 4);
            memcpy(out.data_, raw, n_raw_bytes);
            break;
        }
        case DType::F16: {
            CG_ASSERT(n_raw_bytes == total * 2);
            for (usize i = 0; i < total; ++i) {
                u16 h;
                memcpy(&h, raw + i * 2, 2);
                out.data_[i] = f16_to_f32(h);
            }
            break;
        }
        case DType::Q8_0: {
            const usize bs = 32;
            CG_ASSERT(total % bs == 0);
            const usize nblocks = total / bs;
            CG_ASSERT(n_raw_bytes == nblocks * (bs + 2));
            const u8* p = raw;
            for (usize b = 0; b < nblocks; ++b) {
                u16 sh;
                memcpy(&sh, p, 2);
                const f32 scale = f16_to_f32(sh);
                p += 2;
                f32* dst = out.data_ + b * bs;
                for (usize i = 0; i < bs; ++i) {
                    dst[i] = scale * (f32)(i8)p[i];
                }
                p += bs;
            }
            break;
        }
    }
    return out;
}

void QTensor::dequant_row(usize r, f32* out) const {
    CG_ASSERT(r < rows_);
    const u8* p = row_ptr(r);
    const usize n = cols_;
    switch (dtype_) {
        case DType::F32:
            memcpy(out, p, n * sizeof(f32));
            break;
        case DType::F16:
            for (usize i = 0; i < n; ++i) {
                u16 h;
                memcpy(&h, p + i * 2, 2);
                out[i] = f16_to_f32(h);
            }
            break;
        case DType::Q8_0: {
            const usize bs = 32;
            const usize nblocks = n / bs;
            for (usize b = 0; b < nblocks; ++b) {
                u16 sh;
                memcpy(&sh, p + b * (bs + 2), 2);
                const f32 scale = f16_to_f32(sh);
                const i8* q = (const i8*)(p + b * (bs + 2) + 2);
                f32* dst = out + b * bs;
                for (usize i = 0; i < bs; ++i) dst[i] = scale * (f32)q[i];
            }
            break;
        }
    }
}

} // namespace te
} // namespace cg
