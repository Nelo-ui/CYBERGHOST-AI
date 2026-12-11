// ============================================================================
//  CYBERGHOST AI -- kernel/cg_mmap.cpp
// ============================================================================
#include "cg_mmap.hpp"
#include "cg_log.hpp"

#if defined(CG_PLATFORM_WINDOWS)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#endif

namespace cg {

#if defined(CG_PLATFORM_WINDOWS)

MappedFile map_file_read(const char* path) {
    MappedFile mf;
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return mf;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) { CloseHandle(f); return mf; }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); return mf; }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); return mf; }
    mf.data = p; mf.size = (usize)sz.QuadPart;
    mf.handle = (uptr)f; mf.mapping = (uptr)m;
    return mf;
}

MappedFile map_file_rw(const char* path, u64 min_size) {
    MappedFile mf;
    HANDLE f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return mf;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { CloseHandle(f); return mf; }
    if (sz.QuadPart < (LONGLONG)min_size) {
        LARGE_INTEGER end; end.QuadPart = (LONGLONG)min_size;
        if (!SetFilePointerEx(f, end, nullptr, FILE_BEGIN) || !SetEndOfFile(f)) {
            CloseHandle(f); return mf;
        }
        sz.QuadPart = (LONGLONG)min_size;
    }
    if (sz.QuadPart <= 0) { CloseHandle(f); return mf; }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!m) { CloseHandle(f); return mf; }
    void* p = MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); return mf; }
    mf.data = p; mf.size = (usize)sz.QuadPart;
    mf.handle = (uptr)f; mf.mapping = (uptr)m;
    return mf;
}

void unmap_file(MappedFile* mf) {
    if (!mf || !mf->data) return;
    UnmapViewOfFile((LPCVOID)mf->data);
    if (mf->mapping) CloseHandle((HANDLE)mf->mapping);
    if (mf->handle) CloseHandle((HANDLE)mf->handle);
    *mf = MappedFile{};
}

void map_flush(MappedFile* mf) {
    if (!mf || !mf->data) return;
    FlushViewOfFile(mf->data, mf->size);
}

#else // POSIX

MappedFile map_file_read(const char* path) {
    MappedFile mf;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return mf;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return mf; }
    void* p = mmap(nullptr, (usize)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return mf; }
    mf.data = p; mf.size = (usize)st.st_size; mf.handle = (uptr)fd;
    return mf;
}

MappedFile map_file_rw(const char* path, u64 min_size) {
    MappedFile mf;
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return mf;
    struct stat st{};
    if (fstat(fd, &st) != 0) { close(fd); return mf; }
    if ((u64)st.st_size < min_size) {
        if (ftruncate(fd, (off_t)min_size) != 0) { close(fd); return mf; }
        st.st_size = (off_t)min_size;
    }
    if (st.st_size <= 0) { close(fd); return mf; }
    void* p = mmap(nullptr, (usize)st.st_size, PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return mf; }
    mf.data = p; mf.size = (usize)st.st_size; mf.handle = (uptr)fd;
    return mf;
}

void unmap_file(MappedFile* mf) {
    if (!mf || !mf->data) return;
    munmap(mf->data, mf->size);
    if (mf->handle) close((int)mf->handle);
    *mf = MappedFile{};
}

void map_flush(MappedFile* mf) {
    if (!mf || !mf->data) return;
    msync(mf->data, mf->size, MS_SYNC);
}

#endif

} // namespace cg
