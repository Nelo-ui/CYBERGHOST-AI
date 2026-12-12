// ============================================================================
//  CYBERGHOST AI -- kernel/cg_stl.hpp
//  Minimal container library replacing std::vector/std::string/unordered_map.
//  No exceptions, no RTTI dependency, POD growth via realloc.
// ============================================================================
#pragma once
#include "cg_base.hpp"
#include <new>

namespace cg {

// ---------------------------------------------------------------------------
// Str: owning byte string, null-terminated for C interop.
// ---------------------------------------------------------------------------
class Str {
public:
    Str() = default;
    Str(const char* s) { assign(s, strlen(s)); }
    Str(const char* s, usize n) { assign(s, n); }

    usize size() const { return len_; }
    const char* c_str() const { return buf_ ? (const char*)buf_ : ""; }
    char* data() { return buf_; }
    const char* data() const { return c_str(); }
    bool empty() const { return len_ == 0; }

    void reserve(usize cap) {
        if (cap >= (usize)~(usize)0 - 1) CG_FATAL("str reserve overflow");
        if (cap + 1 <= cap_) return;
        usize nc = cap_ ? cap_ : 16;
        while (nc < cap + 1) nc *= 2;
        char* nb = (char*)realloc(buf_, nc);
        CG_ASSERT(nb);
        buf_ = nb;
        cap_ = nc;
    }
    void assign(const char* s, usize n) {
        reserve(n);
        memcpy(buf_, s, n);
        buf_[n] = 0;
        len_ = n;
    }
    void assign(const char* s) { assign(s, strlen(s)); }
    void append(const char* s, usize n) {
        reserve(len_ + n);
        memcpy(buf_ + len_, s, n);
        len_ += n;
        buf_[len_] = 0;
    }
    void append(const char* s) { append(s, strlen(s)); }
    void append(const Str& o) { append(o.c_str(), o.size()); }
    void append_char(char c) { append(&c, 1); }
    void append_u64(u64 v) {
        char tmp[24];
        int n = 0;
        if (!v) { append_char('0'); return; }
        while (v) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
        reserve(len_ + (usize)n);
        while (n--) buf_[len_++] = tmp[n];
        buf_[len_] = 0;
    }
    void append_i64(i64 v) {
        if (v < 0) { append_char('-'); append_u64((u64)(-(v + 1)) + 1); }
        else append_u64((u64)v);
    }
    void append_hex(const u8* bytes, usize n) {
        static const char* hx = "0123456789abcdef";
        reserve(len_ + n * 2);
        for (usize i = 0; i < n; ++i) {
            buf_[len_++] = hx[bytes[i] >> 4];
            buf_[len_++] = hx[bytes[i] & 15];
        }
        buf_[len_] = 0;
    }
    void clear() { len_ = 0; if (buf_) buf_[0] = 0; }

    bool operator==(const Str& o) const {
        return len_ == o.len_ && (len_ == 0 || memcmp(data(), o.data(), len_) == 0);
    }
    bool operator==(const char* o) const { return strcmp(c_str(), o) == 0; }
    bool operator!=(const char* o) const { return !(*this == o); }

    ~Str() { free(buf_); }
    Str& operator=(const char* s) { assign(s, strlen(s)); return *this; }
    Str(Str&& o) noexcept : buf_(o.buf_), len_(o.len_), cap_(o.cap_) {
        o.buf_ = nullptr; o.len_ = 0; o.cap_ = 0;
    }
    Str& operator=(Str&& o) noexcept {
        if (this != &o) { free(buf_); buf_ = o.buf_; len_ = o.len_; cap_ = o.cap_;
            o.buf_ = nullptr; o.len_ = 0; o.cap_ = 0; }
        return *this;
    }
    Str(const Str& o) {
        if (o.len_) {
            reserve(o.len_);
            memcpy(buf_, o.buf_, o.len_);
            buf_[o.len_] = 0;
            len_ = o.len_;
        }
    }
    Str& operator=(const Str& o) {
        if (this != &o) {
            if (o.len_) assign(o.buf_, o.len_);
            else clear();
        }
        return *this;
    }

private:
    char* buf_ = nullptr;
    usize len_ = 0, cap_ = 0;
};

// ---------------------------------------------------------------------------
// Vec<T>: growable array for trivially-relocatable types (all engine types).
// ---------------------------------------------------------------------------
template <typename T>
class Vec {
public:
    Vec() = default;
    ~Vec() {
        for (usize i = 0; i < n_; ++i) data_[i].~T();
        free(data_);
    }
    Vec(Vec&& o) noexcept : data_(o.data_), n_(o.n_), cap_(o.cap_) {
        o.data_ = nullptr; o.n_ = 0; o.cap_ = 0;
    }
    Vec& operator=(Vec&& o) noexcept {
        if (this != &o) {
            for (usize i = 0; i < n_; ++i) data_[i].~T();
            free(data_);
            data_ = o.data_; n_ = o.n_; cap_ = o.cap_;
            o.data_ = nullptr; o.n_ = 0; o.cap_ = 0;
        }
        return *this;
    }
    Vec(const Vec&) = delete;
    Vec& operator=(const Vec&) = delete;

    usize size() const { return n_; }
    usize capacity() const { return cap_; }
    bool empty() const { return n_ == 0; }
    T* data() { return data_; }
    const T* data() const { return data_; }
    T& operator[](usize i) { CG_ASSERT(i < n_); return data_[i]; }
    const T& operator[](usize i) const { CG_ASSERT(i < n_); return data_[i]; }
    T& back() { CG_ASSERT(n_); return data_[n_ - 1]; }
    const T& back() const { CG_ASSERT(n_); return data_[n_ - 1]; }
    T* begin() { return data_; }
    T* end() { return data_ + n_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + n_; }

    void reserve(usize c) {
        if (c <= cap_) return;
        usize nc = cap_ ? cap_ : 8;
        while (nc < c) nc *= 2;
        T* nd = (T*)malloc(nc * sizeof(T));
        CG_ASSERT(nd);
        for (usize i = 0; i < n_; ++i) {
            new (&nd[i]) T((T&&)data_[i]);
            data_[i].~T();
        }
        free(data_);
        data_ = nd;
        cap_ = nc;
    }
    void push(T&& v) {
        reserve(n_ + 1);
        new (&data_[n_]) T((T&&)v);
        ++n_;
    }
    void push(const T& v) {
        reserve(n_ + 1);
        new (&data_[n_]) T(v);
        ++n_;
    }
    template <typename... Args>
    T& emplace(Args&&... args) {
        reserve(n_ + 1);
        T* p = new (&data_[n_]) T((Args&&)args...);
        ++n_;
        return *p;
    }
    T& push_uninit() {
        reserve(n_ + 1);
        ++n_;
        return data_[n_ - 1];
    }
    void pop() { CG_ASSERT(n_); --n_; }
    // Insert before position i (types must be trivially relocatable).
    T& insert(usize i, T&& v) {
        CG_ASSERT(i <= n_);
        reserve(n_ + 1);
        if (i < n_) memmove(data_ + i + 1, data_ + i, (n_ - i) * sizeof(T));
        new (&data_[i]) T((T&&)v);
        ++n_;
        return data_[i];
    }
    // Append raw bytes (Vec<u8> byte-buffer use).
    void push_bytes(const void* p, usize n) {
        if (!p || !n) return;
        reserve(n_ + n);
        memcpy(data_ + n_, p, n);
        n_ += n;
    }
    void resize(usize n) {
        reserve(n);
        for (usize i = n_; i < n; ++i) new (&data_[i]) T();
        n_ = n;
    }
    void clear() {
        for (usize i = 0; i < n_; ++i) data_[i].~T();
        n_ = 0;
    }
    void erase_swap(usize i) {
        CG_ASSERT(i < n_);
        data_[i].~T();
        new (&data_[i]) T((T&&)data_[n_ - 1]);
        --n_;
    }

private:
    T* data_ = nullptr;
    usize n_ = 0, cap_ = 0;
};

// ---------------------------------------------------------------------------
// HashMap: open-addressing, u64-keyed, tombstone-free (deletes rebuild rare).
// ---------------------------------------------------------------------------
template <typename V>
class HashMap {
public:
    HashMap() = default;
    ~HashMap() {
        for (usize i = 0; i < cap_; ++i)
            if (state_ && state_[i] == 1) vals_[i].~V();
        free(keys_); free(vals_); free(state_);
    }
    HashMap(HashMap&& o) noexcept
        : keys_(o.keys_), vals_(o.vals_), state_(o.state_),
          cap_(o.cap_), n_(o.n_) {
        o.keys_ = nullptr; o.vals_ = nullptr; o.state_ = nullptr;
        o.cap_ = 0; o.n_ = 0;
    }
    HashMap& operator=(HashMap&& o) noexcept {
        if (this != &o) {
            clear();
            free(keys_); free(vals_); free(state_);
            keys_ = o.keys_; vals_ = o.vals_; state_ = o.state_;
            cap_ = o.cap_; n_ = o.n_;
            o.keys_ = nullptr; o.vals_ = nullptr; o.state_ = nullptr;
            o.cap_ = 0; o.n_ = 0;
        }
        return *this;
    }
    HashMap(const HashMap&) = delete;
    HashMap& operator=(const HashMap&) = delete;

    usize size() const { return n_; }

    V* find(u64 key) {
        if (!cap_) return nullptr;
        usize i = (usize)(mix64(key) & (cap_ - 1));
        for (usize probe = 0; probe < cap_; ++probe) {
            if (state_[i] == 0) return nullptr;
            if (state_[i] == 1 && keys_[i] == key) return &vals_[i];
            i = (i + 1) & (cap_ - 1);
        }
        return nullptr;
    }
    const V* find(u64 key) const {
        return const_cast<HashMap*>(this)->find(key);
    }

    V& get_or_insert(u64 key, bool* inserted = nullptr) {
        if (n_ * 2 >= cap_) grow();
        usize i = (usize)(mix64(key) & (cap_ - 1));
        while (state_[i] == 1 && keys_[i] != key) i = (i + 1) & (cap_ - 1);
        if (state_[i] == 1) { if (inserted) *inserted = false; return vals_[i]; }
        state_[i] = 1;
        keys_[i] = key;
        new (&vals_[i]) V{};
        ++n_;
        if (inserted) *inserted = true;
        return vals_[i];
    }

    bool erase(u64 key) {
        if (!cap_) return false;
        usize i = (usize)(mix64(key) & (cap_ - 1));
        for (usize probe = 0; probe < cap_; ++probe) {
            if (state_[i] == 0) return false;
            if (state_[i] == 1 && keys_[i] == key) {
                vals_[i].~V();
                state_[i] = 2; // tombstone
                --n_;
                return true;
            }
            i = (i + 1) & (cap_ - 1);
        }
        return false;
    }

    void clear() {
        for (usize i = 0; i < cap_; ++i) {
            if (state_[i] == 1) vals_[i].~V();
            state_[i] = 0;
        }
        n_ = 0;
    }

    // Iteration helper: visit(key, value) for each live slot.
    template <typename Fn>
    void for_each(Fn&& fn) {
        for (usize i = 0; i < cap_; ++i)
            if (state_[i] == 1) fn(keys_[i], vals_[i]);
    }

private:
    void grow() {
        usize ncap = cap_ ? cap_ * 2 : 64;
        u64* nk = (u64*)calloc(ncap, sizeof(u64));
        u8* ns = (u8*)calloc(ncap, 1);
        V* nv = (V*)malloc(ncap * sizeof(V));
        CG_ASSERT(nk && ns && nv);
        for (usize i = 0; i < cap_; ++i) {
            if (state_[i] != 1) continue;
            usize j = (usize)(mix64(keys_[i]) & (ncap - 1));
            while (ns[j] == 1) j = (j + 1) & (ncap - 1);
            ns[j] = 1; nk[j] = keys_[i];
            new (&nv[j]) V((V&&)vals_[i]);
        }
        free(keys_); free(vals_); free(state_);
        keys_ = nk; vals_ = nv; state_ = ns; cap_ = ncap;
    }

    u64* keys_ = nullptr;
    V* vals_ = nullptr;
    u8* state_ = nullptr; // 0 = empty, 1 = used, 2 = tombstone
    usize n_ = 0, cap_ = 0;
};

} // namespace cg
