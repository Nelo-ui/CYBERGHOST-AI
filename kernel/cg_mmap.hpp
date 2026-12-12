// ============================================================================
//  CYBERGOST AI -- kernel/cg_mmap.hpp
//  Portable memory-mapped file abstraction.
//    POSIX  : open/mmap/munmap  (Android + Linux)
//    Windows: CreateFileMappingW/MapViewOfFile (x86_64 / ARM64)
// ============================================================================
#pragma once
#include "cg_base.hpp"

namespace cg {

struct MappedFile {
    void*   data = nullptr;   // mapped base (nullptr on failure)
    usize   size = 0;         // file size in bytes
    uptr    handle = 0;       // OS file handle
    uptr    mapping = 0;      // OS mapping handle (Windows only)
};

// Open (read-only, shared) mapping of `path`. Returns zeroed struct on error.
MappedFile map_file_read(const char* path);

// Open mapping with read+write access; file is grown to `min_size` first.
MappedFile map_file_rw(const char* path, u64 min_size);

// Remove mapping (idempotent).
void unmap_file(MappedFile* mf);

// Flush dirty pages to storage (msync/FlushViewOfFile).
void map_flush(MappedFile* mf);

} // namespace cg
