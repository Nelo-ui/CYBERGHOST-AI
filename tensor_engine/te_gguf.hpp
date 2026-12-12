// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_gguf.hpp
//  Native GGUF container reader. Parses the header, key/value metadata and
//  tensor directory from a memory-mapped file, then dequantizes requested
//  tensors into dense f32. Supports F32, F16 and Q8_0 payloads. Zero deps.
// ============================================================================
#pragma once
#include "te_tensor.hpp"
#include "../kernel/cg_mmap.hpp"

namespace cg {
namespace te {

struct GgufKv {
    Str key;
    // Value variants (subset of GGUF spec used by LLM weights).
    enum class VT : u8 { U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, Bool, Str, Arr };
    VT vt = VT::U32;
    u64   u = 0;      // unsigned / int slots (i values stored two's complement)
    i64   i = 0;
    f64   f = 0.0;
    bool  b = false;
    Str   s;
    Vec<GgufKv> arr;  // VT::Arr: flat array of scalar/string elements
};

struct GgufTensorInfo {
    Str name;
    u32 n_dims = 0;
    u64 dims[4] = {0, 0, 0, 0};
    u32 type = 0;       // GGUF enum: 0=F32, 1=F16, 8=Q8_0
    u64 offset = 0;     // relative to data section
    u64 n_bytes = 0;    // raw payload size
};

struct GgufView {
    const u8* data = nullptr;
    DType dtype = DType::F32;
    usize rows = 0, cols = 0;
};

class GgufFile {
public:
    ~GgufFile() { close(); }
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // Maps and parses the file. Returns false (and fills err) on failure.
    bool open(const char* path, Str* err);
    void close();

    const GgufKv* kv(const char* key) const;
    const GgufTensorInfo* tensor_info(const char* name) const;

    // Dequantizes tensor `name` into a dense Tensor. Returns a null Tensor on
    // failure. The file must stay open for the lifetime of the call only.
    Tensor load_tensor(const char* name, Str* err) const;

    // Zero-copy alternative: returns a borrowed view over the raw payload,
    // which stays valid while the file stays open. No heap allocation.
    bool tensor_view(const char* name, GgufView* out, Str* err) const;

    u64 tensor_count() const { return n_tensors_; }
    u64 kv_count() const { return n_kv_; }
    u32 version() const { return version_; }
    u64 alignment() const { return alignment_; }

private:
    MappedFile map_{};
    Vec<GgufKv> kvs_;
    Vec<GgufTensorInfo> infos_;
    u64 n_tensors_ = 0;
    u64 n_kv_ = 0;
    u32 version_ = 0;
    u64 alignment_ = 32;
    u64 data_off_ = 0;
    bool open_ = false;
};

} // namespace te
} // namespace cg
