// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_store.hpp
//  Persistent, file-mapped key->blob store. Append-only log layout:
//
//    [header: magic(8) | u32 version | u64 entry_count | u64 pad]
//    entry*:  [u64 key][u64 len][u32 flags][u32 rsv][u64 rsv2][bytes(len)]
//
//  The index (key -> absolute offset, len, newest wins) is rebuilt by
//  scanning the log on open. Storage itself is a memory-mapped file
//  (mmap on POSIX/Android, CreateFileMapping on Windows).
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"
#include "../kernel/cg_mmap.hpp"
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace me {

class MemoryStore {
public:
    static constexpr u64 kDefaultCapacity = 4ull << 20;   // 4 MiB initial file
    static constexpr u64 kMaxValueBytes   = 256ull << 20; // per-blob sanity cap

    MemoryStore() = default;
    ~MemoryStore() { close(); }
    MemoryStore(const MemoryStore&) = delete;
    MemoryStore& operator=(const MemoryStore&) = delete;

    // Opens (creating if absent) `path` and rebuilds the index from the log.
    bool open(const char* path, Str* err);
    void close();
    bool is_open() const { return map_.data != nullptr; }

    // Appends a new version of `key`. Returns false on I/O failure or when
    // `len` exceeds kMaxValueBytes. The bytes are copied into the log.
    bool put(u64 key, const void* data, usize len);

    // Latest value for `key`; nullptr when absent. Pointer stays valid until
    // the next put() (remap) or close().
    const u8* get(u64 key, usize* len) const;

    bool has(u64 key) const { return get(key, nullptr) != nullptr; }
    u64  entry_count() const { return entries_; }

    // Persists dirty pages (msync / FlushViewOfFile).
    void flush();

private:
    struct Slot {
        u64   offset = 0;   // absolute file offset of the value bytes
        u64   len = 0;
        u32   flags = 0;
        u32   seq = 0;      // higher seq = newer version
    };

    bool ensure_capacity(u64 needed);
    void rebuild_index();
    static const Slot* pick_newest(const Vec<Slot>& v);

    MappedFile map_{};
    Str path_;
    u64 write_off_ = 0;     // next append position
    u64 entries_ = 0;       // log records (incl. superseded versions)
    mutable HashMap<Slot> index_;
};

} // namespace me
} // namespace cg
