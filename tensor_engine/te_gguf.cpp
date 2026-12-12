// ============================================================================
//  CYBERGHOST AI -- tensor_engine/te_gguf.cpp
//  GGUF v2/v3 little-endian reader. All reads bounds-checked against the
//  mapping; malformed input yields a clean error, never a crash.
// ============================================================================
#include "te_gguf.hpp"
#include <cstring>

namespace cg {
namespace te {

namespace {

struct Cursor {
    const u8* base;
    usize size;
    usize off = 0;
    Str* err;

    bool take(usize n, const void** out) {
        if (off + n > size || off + n < off) {
            if (err) *err = "GGUF: truncated file";
            return false;
        }
        *out = base + off;
        off += n;
        return true;
    }
    bool u8_(u8* v)  { const void* p; if (!take(1, &p)) return false; *v = *(const u8*)p; return true; }
    bool u16_(u16* v){ const void* p; if (!take(2, &p)) return false; memcpy(v, p, 2); return true; }
    bool u32_(u32* v){ const void* p; if (!take(4, &p)) return false; memcpy(v, p, 4); return true; }
    bool u64_(u64* v){ const void* p; if (!take(8, &p)) return false; memcpy(v, p, 8); return true; }
    bool f32_(f32* v){ return u32_((u32*)v); }
    bool f64_(f64* v){ return u64_((u64*)v); }
    bool i64_(i64* v){ return u64_((u64*)v); }
    bool str(Str* s) {
        u64 n = 0;
        if (!u64_(&n)) return false;
        if (n > (1ull << 24)) { if (err) *err = "GGUF: string too long"; return false; }
        const void* p;
        if (!take((usize)n, &p)) return false;
        s->assign((const char*)p, (usize)n);
        return true;
    }
};

u64 ggml_elem_count(const GgufTensorInfo& ti) {
    u64 n = 1;
    for (u32 i = 0; i < ti.n_dims; ++i) n *= ti.dims[i];
    return n;
}

u64 ggml_n_bytes(const GgufTensorInfo& ti) {
    const u64 n = ggml_elem_count(ti);
    switch (ti.type) {
        case 0: return n * 4;           // F32
        case 1: return n * 2;           // F16
        case 8: return (n / 32) * 34;   // Q8_0
        default: return 0;
    }
}

DType map_dtype(u32 gguf_type, bool* ok) {
    *ok = true;
    switch (gguf_type) {
        case 0: return DType::F32;
        case 1: return DType::F16;
        case 8: return DType::Q8_0;
        default: *ok = false; return DType::F32;
    }
}

} // namespace

bool GgufFile::open(const char* path, Str* err) {
    close();
    map_ = map_file_read(path);
    if (!map_.data) {
        if (err) *err = "GGUF: cannot map file";
        return false;
    }
    Cursor c{(const u8*)map_.data, map_.size, 0, err};

    const void* magic_p;
    if (!c.take(4, &magic_p)) return false;
    if (memcmp(magic_p, "GGUF", 4) != 0) {
        if (err) *err = "GGUF: bad magic";
        return false;
    }
    if (!c.u32_(&version_)) return false;
    if (version_ != 2 && version_ != 3) {
        if (err) *err = "GGUF: unsupported version";
        return false;
    }
    if (!c.u64_(&n_tensors_) || !c.u64_(&n_kv_)) return false;

    for (u64 i = 0; i < n_kv_; ++i) {
        GgufKv kv;
        if (!c.str(&kv.key)) return false;
        u32 vt = 0;
        if (!c.u32_(&vt)) return false;
        switch (vt) {
            // GGUF spec metadata value types:
            // 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool,
            // 8 string, 9 array, 10 u64, 11 i64, 12 f64.
            case 0: { u8 v;  if (!c.u8_(&v))  return false; kv.vt = GgufKv::VT::U8;  kv.u = v; kv.i = (i64)(i8)v; break; }
            case 1: { u8 v;  if (!c.u8_(&v))  return false; kv.vt = GgufKv::VT::I8;  kv.i = (i64)(i8)v; kv.u = (u64)kv.i; break; }
            case 2: { u16 v; if (!c.u16_(&v)) return false; kv.vt = GgufKv::VT::U16; kv.u = v; kv.i = (i64)(i16)v; break; }
            case 3: { u16 v; if (!c.u16_(&v)) return false; kv.vt = GgufKv::VT::I16; kv.i = (i64)(i16)v; kv.u = (u64)kv.i; break; }
            case 4: { u32 v; if (!c.u32_(&v)) return false; kv.vt = GgufKv::VT::U32; kv.u = v; kv.i = (i64)(i32)v; break; }
            case 5: { u32 v; if (!c.u32_(&v)) return false; kv.vt = GgufKv::VT::I32; kv.i = (i64)(i32)v; kv.u = (u64)kv.i; break; }
            case 6: { f32 v; if (!c.f32_(&v)) return false; kv.vt = GgufKv::VT::F32; kv.f = v; break; }
            case 7: { u8 v;  if (!c.u8_(&v))  return false; kv.vt = GgufKv::VT::Bool; kv.b = v != 0; break; }
            case 8: {          if (!c.str(&kv.s)) return false; kv.vt = GgufKv::VT::Str; break; }
            case 10:{ u64 v; if (!c.u64_(&v)) return false; kv.vt = GgufKv::VT::U64; kv.u = v; kv.i = (i64)v; break; }
            case 11:{ u64 v; if (!c.u64_(&v)) return false; kv.vt = GgufKv::VT::I64; kv.i = (i64)v; kv.u = (u64)kv.i; break; }
            case 12:{ f64 v; if (!c.f64_(&v)) return false; kv.vt = GgufKv::VT::F64; kv.f = v; break; }
            case 9: {
                // Array: u32 elem type, u64 count, then flat elements. Nested
                // arrays are not produced by any known writer and are rejected.
                kv.vt = GgufKv::VT::Arr;
                u32 evt = 0;
                if (!c.u32_(&evt)) return false;
                u64 count = 0;
                if (!c.u64_(&count)) return false;
                if (count > (1ull << 24)) {
                    if (err) *err = "GGUF: array too large";
                    return false;
                }
                for (u64 e = 0; e < count; ++e) {
                    GgufKv el;
                    switch (evt) {
                        case 0: { u8 v;  if (!c.u8_(&v))  return false; el.vt = GgufKv::VT::U8;  el.u = v; el.i = (i64)(i8)v; break; }
                        case 1: { u8 v;  if (!c.u8_(&v))  return false; el.vt = GgufKv::VT::I8;  el.i = (i64)(i8)v; el.u = (u64)el.i; break; }
                        case 2: { u16 v; if (!c.u16_(&v)) return false; el.vt = GgufKv::VT::U16; el.u = v; el.i = (i64)(i16)v; break; }
                        case 3: { u16 v; if (!c.u16_(&v)) return false; el.vt = GgufKv::VT::I16; el.i = (i64)(i16)v; el.u = (u64)el.i; break; }
                        case 4: { u32 v; if (!c.u32_(&v)) return false; el.vt = GgufKv::VT::U32; el.u = v; el.i = (i64)(i32)v; break; }
                        case 5: { u32 v; if (!c.u32_(&v)) return false; el.vt = GgufKv::VT::I32; el.i = (i64)(i32)v; el.u = (u64)el.i; break; }
                        case 6: { f32 v; if (!c.f32_(&v)) return false; el.vt = GgufKv::VT::F32; el.f = v; break; }
                        case 7: { u8 v;  if (!c.u8_(&v))  return false; el.vt = GgufKv::VT::Bool; el.b = v != 0; break; }
                        case 8: {          if (!c.str(&el.s)) return false; el.vt = GgufKv::VT::Str; break; }
                        case 10:{ u64 v; if (!c.u64_(&v)) return false; el.vt = GgufKv::VT::U64; el.u = v; el.i = (i64)v; break; }
                        case 11:{ u64 v; if (!c.u64_(&v)) return false; el.vt = GgufKv::VT::I64; el.i = (i64)v; el.u = (u64)el.i; break; }
                        case 12:{ f64 v; if (!c.f64_(&v)) return false; el.vt = GgufKv::VT::F64; el.f = v; break; }
                        default:
                            if (err) *err = "GGUF: unsupported array element type";
                            return false;
                    }
                    kv.arr.push((GgufKv&&)el);
                }
                break;
            }
            default:
                if (err) *err = "GGUF: unsupported kv type";
                return false;
        }
        kvs_.push((GgufKv&&)kv);
    }

    for (u64 t = 0; t < n_tensors_; ++t) {
        GgufTensorInfo ti;
        if (!c.str(&ti.name)) return false;
        if (!c.u32_(&ti.n_dims)) return false;
        if (ti.n_dims > 4) {
            if (err) *err = "GGUF: too many dimensions";
            return false;
        }
        for (u32 d = 0; d < ti.n_dims; ++d)
            if (!c.u64_(&ti.dims[d])) return false;
        if (!c.u32_(&ti.type)) return false;
        if (!c.u64_(&ti.offset)) return false;
        ti.n_bytes = ggml_n_bytes(ti);
        if (ti.n_bytes == 0) {
            if (err) *err = "GGUF: unsupported tensor dtype";
            return false;
        }
        infos_.push((GgufTensorInfo&&)ti);
    }

    // Align to the data section.
    const GgufKv* al = kv("general.alignment");
    if (al && al->u) alignment_ = al->u;
    data_off_ = (c.off + alignment_ - 1) & ~(alignment_ - 1);
    if (data_off_ > map_.size) {
        if (err) *err = "GGUF: data section out of range";
        return false;
    }
    open_ = true;
    return true;
}

void GgufFile::close() {
    if (open_ || map_.data) unmap_file(&map_);
    kvs_.clear();
    infos_.clear();
    n_tensors_ = n_kv_ = 0;
    open_ = false;
}

const GgufKv* GgufFile::kv(const char* key) const {
    for (usize i = 0; i < kvs_.size(); ++i)
        if (kvs_[i].key == key) return &kvs_[i];
    return nullptr;
}

const GgufTensorInfo* GgufFile::tensor_info(const char* name) const {
    for (usize i = 0; i < infos_.size(); ++i)
        if (infos_[i].name == name) return &infos_[i];
    // Real-world GGUF writers suffix tensor names with ".weight"; the engine
    // asks for the bare logical name (token_embd, blk.N.attn_q, ...).
    char with_weight[160];
    snprintf(with_weight, sizeof with_weight, "%s.weight", name);
    for (usize i = 0; i < infos_.size(); ++i)
        if (infos_[i].name == with_weight) return &infos_[i];
    return nullptr;
}

Tensor GgufFile::load_tensor(const char* name, Str* err) const {
    const GgufTensorInfo* ti = tensor_info(name);
    if (!ti) {
        if (err) *err = "GGUF: tensor not found";
        return Tensor();
    }
    const u64 abs = data_off_ + ti->offset;
    if (abs + ti->n_bytes > map_.size) {
        if (err) *err = "GGUF: tensor payload out of range";
        return Tensor();
    }
    bool ok = false;
    DType dt = map_dtype(ti->type, &ok);
    if (!ok) {
        if (err) *err = "GGUF: unsupported dtype";
        return Tensor();
    }
    // GGUF stores ne[0] as the fastest axis; 2-D weights are (cols, rows).
    const usize cols = (usize)ti->dims[0];
    const usize rows = ti->n_dims >= 2 ? (usize)ti->dims[1] : 1;
    return Tensor::from_raw(name, dt,
                            (const u8*)map_.data + abs,
                            (usize)ti->n_bytes, rows, cols);
}

bool GgufFile::tensor_view(const char* name, GgufView* out, Str* err) const {
    const GgufTensorInfo* ti = tensor_info(name);
    if (!ti) {
        if (err) *err = "GGUF: tensor not found";
        return false;
    }
    const u64 abs = data_off_ + ti->offset;
    if (abs + ti->n_bytes > map_.size) {
        if (err) *err = "GGUF: tensor payload out of range";
        return false;
    }
    bool ok = false;
    DType dt = map_dtype(ti->type, &ok);
    if (!ok) {
        if (err) *err = "GGUF: unsupported dtype";
        return false;
    }
    out->data = (const u8*)map_.data + abs;
    out->dtype = dt;
    out->cols = (usize)ti->dims[0];
    out->rows = ti->n_dims >= 2 ? (usize)ti->dims[1] : 1;
    return true;
}

} // namespace te
} // namespace cg
