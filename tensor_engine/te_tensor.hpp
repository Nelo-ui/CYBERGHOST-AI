// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_tensor.hpp
//  Dense f32 tensor with row-major contiguous layout. Owns its buffer through
//  the engine allocator. Quantized payloads (F16 / Q8_0) are dequantized on
//  load into dense f32 for the compute path.
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace te {

enum class DType : u32 {
    F32  = 0,
    F16  = 1,
    Q8_0 = 2,   // GGUF Q8_0: 32 weights + 1 f16 scale per block.
};

usize dtype_block_size(DType t);          // elements per quant block (1 for F32/F16)
usize dtype_bytes_per_block(DType t);     // raw bytes per block in the file

class Tensor {
public:
    Tensor() = default;
    ~Tensor() { free(data_); }
    Tensor(Tensor&& o) noexcept
        : data_(o.data_), name_((Str&&)o.name_),
          rows_(o.rows_), cols_(o.cols_) {
        o.data_ = nullptr; o.rows_ = 0; o.cols_ = 0;
    }
    Tensor& operator=(Tensor&& o) noexcept {
        if (this != &o) {
            free(data_);
            data_ = o.data_; name_ = (Str&&)o.name_;
            rows_ = o.rows_; cols_ = o.cols_;
            o.data_ = nullptr; o.rows_ = 0; o.cols_ = 0;
        }
        return *this;
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    // Allocate a rows x cols dense f32 tensor (uninitialized).
    static Tensor create(const char* name, usize rows, usize cols);
    // Dequantize `raw` (n_raw_bytes) of `t` into a rows x cols f32 tensor.
    // n_raw_bytes must match the encoded size of rows*cols elements.
    static Tensor from_raw(const char* name, DType t,
                           const u8* raw, usize n_raw_bytes,
                           usize rows, usize cols);

    usize rows() const { return rows_; }
    usize cols() const { return cols_; }
    usize size() const { return rows_ * cols_; }
    const Str& name() const { return name_; }
    f32* data() { return data_; }
    const f32* data() const { return data_; }
    f32* row(usize r) { return data_ + r * cols_; }
    const f32* row(usize r) const { return data_ + r * cols_; }

private:
    f32* data_ = nullptr;
    Str name_;
    usize rows_ = 0, cols_ = 0;
};

// f16 -> f32 (IEEE 754 half precision, bit-exact).
f32 f16_to_f32(u16 h);

// Non-owning row-major view over a quantized tensor payload (the bytes stay
// in the GGUF mmap). Zero heap cost per weight: F32/F16/Q8_0 rows are
// dequantized on the fly by the GEMV kernel, so a 0.5B Q8_0 model costs only
// its mapped-file footprint instead of 4x that in heap f32 copies.
class QTensor {
public:
    QTensor() = default;
    QTensor(const u8* data, DType dtype, usize rows, usize cols)
        : data_(data), dtype_(dtype), rows_(rows), cols_(cols) {}

    bool valid() const { return data_ != nullptr && rows_ != 0 && cols_ != 0; }
    usize rows() const { return rows_; }
    usize cols() const { return cols_; }
    usize size() const { return rows_ * cols_; }
    DType dtype() const { return dtype_; }
    usize row_bytes() const { return cols_ * dtype_bytes_per_block(dtype_) / dtype_block_size(dtype_); }
    const u8* row_ptr(usize r) const { return data_ + r * row_bytes(); }
    // Raw f32 pointer, only when the payload is already F32 (fast path).
    const f32* f32_data() const {
        return dtype_ == DType::F32 ? (const f32*)data_ : nullptr;
    }
    // Dequantizes row `r` into `out` (cols_ f32 values, caller-owned).
    void dequant_row(usize r, f32* out) const;

private:
    const u8* data_ = nullptr;
    DType dtype_ = DType::F32;
    usize rows_ = 0, cols_ = 0;
};

} // namespace te
} // namespace cg
