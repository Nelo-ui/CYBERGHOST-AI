// ============================================================================
//  CYBERGOST AI -- kernel/cg_sha256.cpp
// ============================================================================
#include "cg_sha256.hpp"

namespace cg {

static const u32 K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

static inline u32 ror32(u32 x, int r) { return (x >> r) | (x << (32 - r)); }

static void sha256_block(Sha256* s, const u8* p) {
    u32 w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((u32)p[i*4] << 24) | ((u32)p[i*4+1] << 16) |
               ((u32)p[i*4+2] << 8) | (u32)p[i*4+3];
    for (int i = 16; i < 64; ++i) {
        u32 s0 = ror32(w[i-15], 7) ^ ror32(w[i-15], 18) ^ (w[i-15] >> 3);
        u32 s1 = ror32(w[i-2], 17) ^ ror32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    u32 a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    u32 e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; ++i) {
        u32 S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        u32 t1 = h + S1 + ch + K256[i] + w[i];
        u32 S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

void sha256_init(Sha256* s) {
    static const u32 IV[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    };
    memcpy(s->h, IV, sizeof(IV));
    s->bits = 0;
    s->buf_len = 0;
}

void sha256_update(Sha256* s, const void* data, usize len) {
    const u8* p = (const u8*)data;
    s->bits += (u64)len * 8;
    if (s->buf_len) {
        usize take = 64 - s->buf_len;
        if (take > len) take = len;
        memcpy(s->buf + s->buf_len, p, take);
        s->buf_len += (u32)take;
        p += take; len -= take;
        if (s->buf_len == 64) { sha256_block(s, s->buf); s->buf_len = 0; }
    }
    while (len >= 64) { sha256_block(s, p); p += 64; len -= 64; }
    if (len) { memcpy(s->buf, p, len); s->buf_len = (u32)len; }
}

void sha256_final(Sha256* s, u8 out[32]) {
    u64 bits = s->bits;
    u8 pad = 0x80;
    sha256_update(s, &pad, 1);
    u8 z = 0;
    while (s->buf_len != 56) sha256_update(s, &z, 1);
    u8 lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = (u8)(bits >> (56 - i * 8));
    // Length block: append without recounting bits.
    memcpy(s->buf + 56, lenb, 8);
    sha256_block(s, s->buf);
    s->buf_len = 0;
    for (int i = 0; i < 8; ++i) {
        out[i*4]   = (u8)(s->h[i] >> 24);
        out[i*4+1] = (u8)(s->h[i] >> 16);
        out[i*4+2] = (u8)(s->h[i] >> 8);
        out[i*4+3] = (u8)(s->h[i]);
    }
}

void sha256(const void* data, usize len, u8 out[32]) {
    Sha256 s;
    sha256_init(&s);
    sha256_update(&s, data, len);
    sha256_final(&s, out);
}

void sha256_hex(const void* data, usize len, char out[65]) {
    static const char* hx = "0123456789abcdef";
    u8 d[32];
    sha256(data, len, d);
    for (int i = 0; i < 32; ++i) {
        out[i*2]   = hx[d[i] >> 4];
        out[i*2+1] = hx[d[i] & 15];
    }
    out[64] = 0;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool sha256_hex_verify(const void* data, usize len, const char* hex) {
    u8 d[32];
    sha256(data, len, d);
    for (int i = 0; i < 32; ++i) {
        int hi = hexval(hex[i*2]);
        int lo = hexval(hex[i*2+1]);
        if (hi < 0 || lo < 0) return false;
        if (d[i] != (u8)((hi << 4) | lo)) return false;
    }
    return hex[64] == 0;
}

} // namespace cg
