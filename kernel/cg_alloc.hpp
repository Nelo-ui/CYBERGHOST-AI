// ============================================================================
//  CYBERGHOST AI -- kernel/cg_alloc.hpp
//  Arena allocator for per-frame / per-inference scratch memory.
//  All allocations are 64-byte aligned to match SIMD line requirements.
// ============================================================================
#pragma once
#include "cg_stl.hpp"

namespace cg {

class Arena : public NonCopyable {
public:
    explicit Arena(usize bytes) : size_(bytes) {
        base_ = (u8*)malloc(bytes);
        CG_ASSERT(base_);
        secure_zero(base_, bytes);
    }
    ~Arena() { free(base_); }

    void* alloc(usize bytes, usize align = 64) {
        usize p = (head_ + (align - 1)) & ~(align - 1);
        CG_ASSERT(p + bytes <= size_ && "arena exhausted");
        if (p + bytes > size_) return nullptr;
        head_ = p + bytes;
        return base_ + p;
    }
    template <typename T>
    T* alloc_array(usize n) { return (T*)alloc(sizeof(T) * n, alignof(T) < 64 ? 64 : alignof(T)); }

    usize used() const { return head_; }
    usize capacity() const { return size_; }
    void reset() {
        head_ = 0;
        secure_zero(base_, size_); // scratch never leaks between inferences
    }

private:
    u8* base_ = nullptr;
    usize size_ = 0, head_ = 0;
};

// Track total resident bytes allocated by the engine (for the Watchdog and
// the Evolution metrics).
void mem_track_add(i64 delta);
i64  mem_track_get();

} // namespace cg
