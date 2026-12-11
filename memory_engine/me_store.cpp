// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_store.cpp
// ============================================================================
#include "me_store.hpp"
#include <cstring>
#include <cstdio>

namespace cg {
namespace me {

static constexpr char kMagic[8] = {'C','G','M','S','T','O','R','1'};
static constexpr u32 kVersion = 1;
static constexpr usize kHeaderBytes = 32;
static constexpr usize kRecordFixedBytes = 32;   // key + len + flags + rsv
static constexpr u32 kFlagDeleted = 1u;

static void wr32(u8* p, u32 v) { memcpy(p, &v, 4); }
static void wr64(u8* p, u64 v) { memcpy(p, &v, 8); }
static u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
static u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }

void MemoryStore::close() {
    if (map_.data) unmap_file(&map_);
    index_.clear();
    path_.clear();
    write_off_ = 0;
    entries_ = 0;
}

bool MemoryStore::open(const char* path, Str* err) {
    close();
    map_ = map_file_rw(path, kDefaultCapacity);
    if (!map_.data) {
        if (err) *err = "store: cannot map file";
        return false;
    }
    path_.assign(path, strlen(path));

    u8* base = (u8*)map_.data;
    if (map_.size < kHeaderBytes) {
        if (err) *err = "store: file too small";
        close();
        return false;
    }
    if (memcmp(base, kMagic, 8) != 0) {
        // Fresh store: write the header.
        memset(base, 0, kHeaderBytes);
        memcpy(base, kMagic, 8);
        wr32(base + 8, kVersion);
        wr64(base + 16, 0);
        map_flush(&map_);
        write_off_ = kHeaderBytes;
        entries_ = 0;
        return true;
    }
    if (rd32(base + 8) != kVersion) {
        if (err) *err = "store: unsupported version";
        close();
        return false;
    }
    rebuild_index();
    return true;
}

void MemoryStore::rebuild_index() {
    index_.clear();
    entries_ = 0;
    write_off_ = kHeaderBytes;
    const u8* base = (const u8*)map_.data;
    u32 seq = 0;
    u64 off = kHeaderBytes;
    while (off + kRecordFixedBytes <= map_.size) {
        const u64 key  = rd64(base + off);
        const u64 len  = rd64(base + off + 8);
        const u32 fl   = rd32(base + off + 16);
        if (key == 0 || len > kMaxValueBytes) break;             // end of log
        const u64 total = kRecordFixedBytes + len;
        if (off + total > map_.size) break;                      // torn tail
        Slot s;
        s.offset = off + kRecordFixedBytes;
        s.len = len;
        s.flags = fl;
        s.seq = ++seq;
        bool inserted = false;
        Slot& slot = index_.get_or_insert(key, &inserted);
        if (inserted || s.seq >= slot.seq) slot = s;
        ++entries_;
        off += total;
    }
    write_off_ = off;
}

bool MemoryStore::ensure_capacity(u64 needed) {
    if (needed <= map_.size) return true;
    const u64 next = needed + (kDefaultCapacity - 1);
    unmap_file(&map_);
    map_ = map_file_rw(path_.c_str(), next);
    return map_.data != nullptr;
}

bool MemoryStore::put(u64 key, const void* data, usize len) {
    if (!map_.data || key == 0 || len > kMaxValueBytes) return false;
    const u64 total = kRecordFixedBytes + (u64)len;
    if (!ensure_capacity(write_off_ + total)) return false;

    u8* base = (u8*)map_.data;
    wr64(base + write_off_, key);
    wr64(base + write_off_ + 8, (u64)len);
    wr32(base + write_off_ + 16, 0);
    memset(base + write_off_ + 20, 0, 12);
    if (len) memcpy(base + write_off_ + kRecordFixedBytes, data, len);

    const u64 value_off = write_off_ + kRecordFixedBytes;
    write_off_ += total;
    ++entries_;

    bool inserted = false;
    Slot& slot = index_.get_or_insert(key, &inserted);
    if (inserted) {
        slot.offset = value_off;
        slot.len = len;
        slot.flags = 0;
        slot.seq = (u32)entries_;
    } else if ((u32)entries_ >= slot.seq) {
        slot.offset = value_off;
        slot.len = len;
        slot.flags = 0;
        slot.seq = (u32)entries_;
    }
    return true;
}

const u8* MemoryStore::get(u64 key, usize* len) const {
    const Slot* s = index_.find(key);
    if (!s || (s->flags & kFlagDeleted)) {
        if (len) *len = 0;
        return nullptr;
    }
    if (len) *len = (usize)s->len;
    return (const u8*)map_.data + s->offset;
}

void MemoryStore::flush() {
    if (map_.data) map_flush(&map_);
}

} // namespace me
} // namespace cg
