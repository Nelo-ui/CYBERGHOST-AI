// ============================================================================
//  CYBERGHOST AI -- security_cybergost/ed25519.cpp
//  Ed25519 verify + SHA-512, ref-implementation style (limb arrays over
//  Z/2^255-19). Portable to every supported target; no assembler, no libs.
//  Not constant-time: acceptable here because it only verifies signatures
//  produced by the Sovereign Owner against public data.
// ============================================================================
#include "ed25519.hpp"
#include <cstring>

namespace cg {
namespace ed25519 {

typedef i64 Gf[16];

static const Gf D = {
    0x78a3,0x1359,0x4dca,0x75eb,0xd8ab,0x4141,0x0a4d,0x0070,
    0xe898,0x7779,0x4079,0x8cc7,0xfe73,0x2b6f,0x6cee,0x5203};
static const Gf D2 = {
    0xf159,0x26b2,0x9b94,0xebd6,0xb156,0x8283,0x149a,0x00e0,
    0xd130,0xeef3,0x80f2,0x198e,0xfce7,0x56df,0xd9dc,0x2406};
static const Gf GX = {
    0xd51a,0x8f25,0x2d60,0xc956,0xa7b2,0x9525,0xc760,0x692c,
    0xdc5c,0xfdd6,0xe231,0xc0a4,0x53fe,0xcd6e,0x36d3,0x2169};
static const Gf GY = {
    0x6658,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,
    0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666};
static const Gf SQRTM1 = {
    0xa0b0,0x4a0e,0x1b27,0xc4ee,0xe478,0xad2f,0x1806,0x2f43,
    0xd7a7,0x3dfb,0x0099,0x2b4d,0xdf0b,0x4fc1,0x2480,0x2b83};

// Group order L = 2^252 + 27742317777372353535851937790883648493 (LE bytes).
static const u8 ORDER_L[32] = {
    0xed,0xd3,0xf5,0x5c,0x1a,0x63,0x12,0x58,
    0xd6,0x9c,0xf7,0xa2,0xde,0xf9,0xde,0x14,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10};

static const Gf GF0 = {0};
static const Gf GF1 = {1};

static void gf_set(Gf r, const Gf a) { for (int i = 0; i < 16; ++i) r[i] = a[i]; }

static void gf_add(Gf o, const Gf a, const Gf b) { for (int i = 0; i < 16; ++i) o[i] = a[i] + b[i]; }
static void gf_sub(Gf o, const Gf a, const Gf b) { for (int i = 0; i < 16; ++i) o[i] = a[i] - b[i]; }

static void car25519(Gf o) {
    for (int i = 0; i < 16; ++i) {
        o[i] += (i64)1 << 16;
        i64 c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15 ? 1 : 0);
        o[i] -= c << 16;
    }
}

static void gf_mul(Gf o, const Gf a, const Gf b) {
    i64 t[31];
    for (int i = 0; i < 31; ++i) t[i] = 0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; ++i) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; ++i) o[i] = t[i];
    car25519(o);
    car25519(o);
}

static void gf_sq(Gf o, const Gf a) { gf_mul(o, a, a); }

static void gf_inv(Gf o, const Gf a) {
    Gf c;
    gf_set(c, a);
    for (int i = 253; i >= 0; --i) {
        gf_sq(c, c);
        if (i != 2 && i != 4) gf_mul(c, c, a);
    }
    gf_set(o, c);
}

// x^(2^252 - 3)
static void pow2523(Gf o, const Gf a) {
    Gf c;
    gf_set(c, a);
    for (int i = 250; i >= 0; --i) {
        gf_sq(c, c);
        if (i != 1) gf_mul(c, c, a);
    }
    gf_set(o, c);
}

static void gf_from_bytes(Gf o, const u8* n) {
    for (int i = 0; i < 16; ++i) o[i] = (i64)n[2 * i] + ((i64)n[2 * i + 1] << 8);
    o[15] &= 0x7fff;
}

static void gf_select16(Gf a, Gf b, int c) {
    i64 t = ~(c - 1);
    for (int i = 0; i < 16; ++i) {
        i64 s = t & (a[i] ^ b[i]);
        a[i] ^= s;
        b[i] ^= s;
    }
}

static void gf_to_bytes(u8* o, const Gf n) {
    Gf t, m;
    gf_set(t, n);
    car25519(t);
    car25519(t);
    car25519(t);
    for (int j = 0; j < 2; ++j) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        int b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        gf_select16(t, m, 1 - b);
    }
    for (int i = 0; i < 16; ++i) {
        o[2 * i]     = (u8)(t[i] & 0xff);
        o[2 * i + 1] = (u8)(t[i] >> 8);
    }
}
static int gf_neq(const Gf a, const Gf b) {
    u8 c[32], d[32];
    gf_to_bytes(c, a);
    gf_to_bytes(d, b);
    return ct_memcmp(c, d, 32) != 0;
}

static u8 gf_parity(const Gf a) {
    u8 d[32];
    gf_to_bytes(d, a);
    return d[0] & 1;
}

static void gf_neg(Gf o, const Gf a) {
    for (int i = 0; i < 16; ++i) o[i] = -a[i];
}


// Conditional swap between p and q (used inside the Montgomery-ladder-like
// double-and-add over signed extended coordinates).
static void gf_select(Gf p[4], Gf q[4], int b) {
    i64 t = ~(b - 1);
    for (int k = 0; k < 4; ++k)
    for (int i = 0; i < 16; ++i) {
        i64 s = t & (p[k][i] ^ q[k][i]);
        p[k][i] ^= s;
        q[k][i] ^= s;
    }
}

// Unified addition on extended twisted-Edwards points; q is updated to the
// sum, p stays the accumulator helper (both are mutated as in the reference).
static void ge_add(Gf p[4], Gf q[4]) {
    Gf a, b, c, d, e, f, g, h, t;
    gf_sub(a, p[1], p[0]);
    gf_sub(t, q[1], q[0]);
    gf_mul(a, a, t);
    gf_add(b, p[0], p[1]);
    gf_add(t, q[0], q[1]);
    gf_mul(b, b, t);
    gf_mul(c, p[3], q[3]);
    gf_mul(c, c, D2);
    gf_mul(d, p[2], q[2]);
    gf_add(d, d, d);
    gf_sub(e, b, a);
    gf_sub(f, d, c);
    gf_add(g, d, c);
    gf_add(h, b, a);
    gf_mul(p[0], e, f);
    gf_mul(p[1], h, g);
    gf_mul(p[2], g, f);
    gf_mul(p[3], e, h);
}

static void ge_scalarmult(Gf p[4], Gf q[4], const u8* s) {
    int b;
    gf_set(p[0], GF0);
    gf_set(p[1], GF1);
    gf_set(p[2], GF1);
    gf_set(p[3], GF0);
    for (int i = 255; i >= 0; --i) {
        b = (s[i / 8] >> (i & 7)) & 1;
        gf_select(p, q, b);
        ge_add(q, p);   // q := q + p
        ge_add(p, p);   // p := 2p
        gf_select(p, q, b);
    }
}

static void ge_scalarbase(Gf p[4], const u8* s) {
    Gf q[4];
    gf_set(q[0], GX);
    gf_set(q[1], GY);
    gf_set(q[2], GF1);
    gf_mul(q[3], GX, GY);
    ge_scalarmult(p, q, s);
}

static void ge_pack(u8* r, Gf p[4]) {
    Gf tx, ty, zi;
    gf_inv(zi, p[2]);
    gf_mul(tx, p[0], zi);
    gf_mul(ty, p[1], zi);
    gf_to_bytes(r, ty);
    r[31] ^= (u8)(gf_parity(tx) << 7);
}

// Decode a compressed point into extended coords r[4] (reference algorithm).
// Returns 0 on success, -1 when p is not a valid curve point encoding.
static int ge_unpackneg(Gf r[4], const u8 p[32]) {
    Gf t, chk, num, den, den2, den4, den6;
    gf_set(r[2], GF1);
    gf_from_bytes(r[1], p);

    gf_sq(num, r[1]);
    gf_mul(den, num, D);
    gf_sub(num, num, r[2]);
    gf_add(den, r[2], den);

    gf_sq(den2, den);
    gf_sq(den4, den2);
    gf_mul(den6, den4, den2);
    gf_mul(t, den6, num);
    gf_mul(t, t, den);

    pow2523(t, t);
    gf_mul(t, t, num);
    gf_mul(t, t, den);
    gf_mul(t, t, den);
    gf_mul(r[0], t, den);

    gf_sq(chk, r[0]);
    gf_mul(chk, chk, den);
    if (gf_neq(chk, num)) gf_mul(r[0], r[0], SQRTM1);

    gf_sq(chk, r[0]);
    gf_mul(chk, chk, den);
    if (gf_neq(chk, num)) return -1;

    if ((int)gf_parity(r[0]) == (int)(p[31] >> 7)) gf_neg(r[0], r[0]);

    gf_mul(r[3], r[0], r[1]);
    return 0;
}

// ---------------------------------------------------------------------------
// SHA-512
// ---------------------------------------------------------------------------
static const u64 K512[80] = {
    0x428a2f98d728ae22ull,0x7137449123ef65cdull,0xb5c0fbcfec4d3b2full,0xe9b5dba58189dbbcull,
    0x3956c25bf348b538ull,0x59f111f1b605d019ull,0x923f82a4af194f9bull,0xab1c5ed5da6d8118ull,
    0xd807aa98a3030242ull,0x12835b0145706fbeull,0x243185be4ee4b28cull,0x550c7dc3d5ffb4e2ull,
    0x72be5d74f27b896full,0x80deb1fe3b1696b1ull,0x9bdc06a725c71235ull,0xc19bf174cf692694ull,
    0xe49b69c19ef14ad2ull,0xefbe4786384f25e3ull,0x0fc19dc68b8cd5b5ull,0x240ca1cc77ac9c65ull,
    0x2de92c6f592b0275ull,0x4a7484aa6ea6e483ull,0x5cb0a9dcbd41fbd4ull,0x76f988da831153b5ull,
    0x983e5152ee66dfabull,0xa831c66d2db43210ull,0xb00327c898fb213full,0xbf597fc7beef0ee4ull,
    0xc6e00bf33da88fc2ull,0xd5a79147930aa725ull,0x06ca6351e003826full,0x142929670a0e6e70ull,
    0x27b70a8546d22ffcull,0x2e1b21385c26c926ull,0x4d2c6dfc5ac42aedull,0x53380d139d95b3dfull,
    0x650a73548baf63deull,0x766a0abb3c77b2a8ull,0x81c2c92e47edaee6ull,0x92722c851482353bull,
    0xa2bfe8a14cf10364ull,0xa81a664bbc423001ull,0xc24b8b70d0f89791ull,0xc76c51a30654be30ull,
    0xd192e819d6ef5218ull,0xd69906245565a910ull,0xf40e35855771202aull,0x106aa07032bbd1b8ull,
    0x19a4c116b8d2d0c8ull,0x1e376c085141ab53ull,0x2748774cdf8eeb99ull,0x34b0bcb5e19b48a8ull,
    0x391c0cb3c5c95a63ull,0x4ed8aa4ae3418acbull,0x5b9cca4f7763e373ull,0x682e6ff3d6b2b8a3ull,
    0x748f82ee5defb2fcull,0x78a5636f43172f60ull,0x84c87814a1f0ab72ull,0x8cc702081a6439ecull,
    0x90befffa23631e28ull,0xa4506cebde82bde9ull,0xbef9a3f7b2c67915ull,0xc67178f2e372532bull,
    0xca273eceea26619cull,0xd186b8c721c0c207ull,0xeada7dd6cde0eb1eull,0xf57d4f7fee6ed178ull,
    0x06f067aa72176fbaull,0x0a637dc5a2c898a6ull,0x113f9804bef90daeull,0x1b710b35131c471bull,
    0x28db77f523047d84ull,0x32caab7b40c72493ull,0x3c9ebe0a15c9bebcull,0x431d67c49c100d4cull,
    0x4cc5d4becb3e42b6ull,0x597f299cfc657e2aull,0x5fcb6fab3ad6faecull,0x6c44198c4a475817ull,
};

static u64 ror64(u64 x, int r) { return (x >> r) | (x << (64 - r)); }

static void sha512_init(Sha512Ctx* s) {
    static const u64 IV[8] = {
        0x6a09e667f3bcc908ull,0xbb67ae8584caa73bull,0x3c6ef372fe94f82bull,0xa54ff53a5f1d36f1ull,
        0x510e527fade682d1ull,0x9b05688c2b3e6c1full,0x1f83d9abfb41bd6bull,0x5be0cd19137e2179ull,
    };
    memcpy(s->h, IV, sizeof(IV));
    s->bits = 0;
    s->buf_len = 0;
}

static void sha512_block(Sha512Ctx* s, const u8* p) {
    u64 w[80];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((u64)p[i*8] << 56) | ((u64)p[i*8+1] << 48) | ((u64)p[i*8+2] << 40) |
               ((u64)p[i*8+3] << 32) | ((u64)p[i*8+4] << 24) | ((u64)p[i*8+5] << 16) |
               ((u64)p[i*8+6] << 8) | (u64)p[i*8+7];
    }
    for (int i = 16; i < 80; ++i) {
        u64 s0 = ror64(w[i-15], 1) ^ ror64(w[i-15], 8) ^ (w[i-15] >> 7);
        u64 s1 = ror64(w[i-2], 19) ^ ror64(w[i-2], 61) ^ (w[i-2] >> 6);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    u64 a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    u64 e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 80; ++i) {
        u64 S1 = ror64(e, 14) ^ ror64(e, 18) ^ ror64(e, 41);
        u64 ch = (e & f) ^ (~e & g);
        u64 t1 = h + S1 + ch + K512[i] + w[i];
        u64 S0 = ror64(a, 28) ^ ror64(a, 34) ^ ror64(a, 39);
        u64 maj = (a & b) ^ (a & c) ^ (b & c);
        u64 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void sha512_update(Sha512Ctx* s, const void* data, usize len) {
    if (!len) return;                 // also avoids memcpy(dst, nullptr, 0)
    CG_ASSERT(data);
    const u8* p = (const u8*)data;
    s->bits += (u64)len * 8;
    if (s->buf_len) {
        usize take = 128 - s->buf_len;
        if (take > len) take = len;
        memcpy(s->buf + s->buf_len, p, take);
        s->buf_len += (u32)take;
        p += take; len -= take;
        if (s->buf_len == 128) { sha512_block(s, s->buf); s->buf_len = 0; }
    }
    while (len >= 128) { sha512_block(s, p); p += 128; len -= 128; }
    if (len) { memcpy(s->buf, p, len); s->buf_len = (u32)len; }
}

static void sha512_final(Sha512Ctx* s, u8 out[64]) {
    u64 bits = s->bits;
    u8 pad = 0x80;
    sha512_update(s, &pad, 1);
    u8 z = 0;
    while (s->buf_len != 112) sha512_update(s, &z, 1);
    u8 lenb[16];
    for (int i = 0; i < 8; ++i) lenb[i] = 0;
    for (int i = 0; i < 8; ++i) lenb[8 + i] = (u8)(bits >> (56 - i * 8));
    memcpy(s->buf + 112, lenb, 16);
    sha512_block(s, s->buf);
    s->buf_len = 0;
    for (int i = 0; i < 8; ++i) {
        out[i*8]   = (u8)(s->h[i] >> 56);
        out[i*8+1] = (u8)(s->h[i] >> 48);
        out[i*8+2] = (u8)(s->h[i] >> 40);
        out[i*8+3] = (u8)(s->h[i] >> 32);
        out[i*8+4] = (u8)(s->h[i] >> 24);
        out[i*8+5] = (u8)(s->h[i] >> 16);
        out[i*8+6] = (u8)(s->h[i] >> 8);
        out[i*8+7] = (u8)(s->h[i]);
    }
}

void sha512(const void* data, usize len, u8 out[64]) {
    Sha512Ctx s;
    sha512_init(&s);
    sha512_update(&s, data, len);
    sha512_final(&s, out);
}

void sha512_stream_init(Sha512Ctx* s) { sha512_init(s); }
void sha512_stream_update(Sha512Ctx* s, const void* data, usize len) {
    sha512_update(s, data, len);
}
void sha512_stream_final(Sha512Ctx* s, u8 out[64]) { sha512_final(s, out); }

// ---------------------------------------------------------------------------
// Reduce a 64-byte value modulo the group order into 32 bytes (modL).
// ---------------------------------------------------------------------------
static void mod_l(u8 out[32], i64 x[64]) {
    i64 carry;
    int i, j;
    for (i = 63; i >= 32; --i) {
        carry = 0;
        for (j = i - 32; j < i - 12; ++j) {
            x[j] += carry - 16 * x[i] * ORDER_L[j - (i - 32)];
            carry = (x[j] + 128) >> 8;
            x[j] -= carry << 8;
        }
        x[j] += carry;
        x[i] = 0;
    }
    carry = 0;
    for (j = 0; j < 32; ++j) {
        x[j] += carry - ((x[31] >> 4) * ORDER_L[j]);
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for (j = 0; j < 32; ++j) x[j] -= carry * ORDER_L[j];
    for (i = 0; i < 32; ++i) {
        x[i + 1] += x[i] >> 8;
        out[i] = (u8)(x[i] & 255);
    }
}

bool verify(const u8 sig[SIG_LEN], const u8* msg, usize msg_len,
            const u8 pub_key[PUB_LEN]) {
    u8 h[64];
    Gf p[4], q[4];
    if (ge_unpackneg(q, pub_key) != 0) return false;

    // H(R || A || M)
    Sha512Ctx st;
    sha512_init(&st);
    sha512_update(&st, sig, 32);
    sha512_update(&st, pub_key, PUB_LEN);
    sha512_update(&st, msg, msg_len);
    sha512_final(&st, h);

    u8 rdec[32];
    detail::mod_l_bytes(rdec, h);

    ge_scalarmult(p, q, rdec);   // [h](-A)
    ge_scalarbase(q, sig + 32);  // [s]B
    ge_add(p, q);                // [s]B - [h]A

    u8 t[32];
    ge_pack(t, p);
    return ct_memcmp(t, sig, 32) == 0;
}

bool self_test() {
    // RFC 8032 section 7.1 TEST 1: empty message.
    static const u8 PK[32] = {
        0xd7,0x5a,0x98,0x01,0x82,0xb1,0x0a,0xb7,0xd5,0x4b,0xfe,0xd3,0xc9,0x64,0x07,0x3a,
        0x0e,0xe1,0x72,0xf3,0xda,0xa6,0x23,0x25,0xaf,0x02,0x1a,0x68,0xf7,0x07,0x51,0x1a};
    static const u8 SIG[64] = {
        0xe5,0x56,0x43,0x00,0xc3,0x60,0xac,0x72,
        0x90,0x86,0xe2,0xcc,0x80,0x6e,0x82,0x8a,
        0x84,0x87,0x7f,0x1e,0xb8,0xe5,0xd9,0x74,
        0xd8,0x73,0xe0,0x65,0x22,0x49,0x01,0x55,
        0x5f,0xb8,0x82,0x15,0x90,0xa3,0x3b,0xac,
        0xc6,0x1e,0x39,0x70,0x1c,0xf9,0xb4,0x6b,
        0xd2,0x5b,0xf5,0xf0,0x59,0x5b,0xbe,0x24,
        0x65,0x51,0x41,0x43,0x8e,0x7a,0x10,0x0b};
    if (!verify(SIG, nullptr, 0, PK)) return false;

    // Tampered message must fail.
    static const u8 one = 1;
    if (verify(SIG, &one, 1, PK)) return false;

    // RFC 8032 section 7.1 TEST 2: single byte 0x72.
    static const u8 PK2[32] = {
        0x3d,0x40,0x17,0xc3,0xe8,0x43,0x89,0x5a,
        0x92,0xb7,0x0a,0xa7,0x4d,0x1b,0x7e,0xbc,
        0x9c,0x98,0x2c,0xcf,0x2e,0xc4,0x96,0x8c,
        0xc0,0xcd,0x55,0xf1,0x2a,0xf4,0x66,0x0c};
    static const u8 MSG2[1] = {0x72};
    static const u8 SIG2[64] = {
        0x92,0xa0,0x09,0xa9,0xf0,0xd4,0xca,0xb8,
        0x72,0x0e,0x82,0x0b,0x5f,0x64,0x25,0x40,
        0xa2,0xb2,0x7b,0x54,0x16,0x50,0x3f,0x8f,
        0xb3,0x76,0x22,0x23,0xeb,0xdb,0x69,0xda,
        0x08,0x5a,0xc1,0xe4,0x3e,0x15,0x99,0x6e,
        0x45,0x8f,0x36,0x13,0xd0,0xf1,0x1d,0x8c,
        0x38,0x7b,0x2e,0xae,0xb4,0x30,0x2a,0xee,
        0xb0,0x0d,0x29,0x16,0x12,0xbb,0x0c,0x00};
    if (!verify(SIG2, MSG2, 1, PK2)) return false;
    static const u8 MSG2B[1] = {0x73};
    if (verify(SIG2, MSG2B, 1, PK2)) return false;

    // RFC 8032 section 7.1 TEST 3: two bytes af82.
    static const u8 PK3[32] = {
        0xfc,0x51,0xcd,0x8e,0x62,0x18,0xa1,0xa3,
        0x8d,0xa4,0x7e,0xd0,0x02,0x30,0xf0,0x58,
        0x08,0x16,0xed,0x13,0xba,0x33,0x03,0xac,
        0x5d,0xeb,0x91,0x15,0x48,0x90,0x80,0x25};
    static const u8 MSG3[2] = {0xaf,0x82};
    static const u8 SIG3[64] = {
        0x62,0x91,0xd6,0x57,0xde,0xec,0x24,0x02,
        0x48,0x27,0xe6,0x9c,0x3a,0xbe,0x01,0xa3,
        0x0c,0xe5,0x48,0xa2,0x84,0x74,0x3a,0x44,
        0x5e,0x36,0x80,0xd7,0xdb,0x5a,0xc3,0xac,
        0x18,0xff,0x9b,0x53,0x8d,0x16,0xf2,0x90,
        0xae,0x67,0xf7,0x60,0x98,0x4d,0xc6,0x59,
        0x4a,0x7c,0x15,0xe9,0x71,0x6e,0xd2,0x8d,
        0xc0,0x27,0xbe,0xce,0xea,0x1e,0xc4,0x0a};
    if (!verify(SIG3, MSG3, 2, PK3)) return false;

    // Truncated and cross-key checks must be rejected.
    if (verify(SIG3, MSG3, 2, PK2)) return false;
    static const u8 SIG_ZERO[64] = {0};
    if (verify(SIG_ZERO, MSG2, 1, PK2)) return false;

    // SHA-512 known answer: sha512("abc")
    static const u8 expect[64] = {
        0xdd,0xaf,0x35,0xa1,0x93,0x61,0x7a,0xba,0xcc,0x41,0x73,0x49,0xae,0x20,0x41,0x31,
        0x12,0xe6,0xfa,0x4e,0x89,0xa9,0x7e,0xa2,0x0a,0x9e,0xee,0xe6,0x4b,0x55,0xd3,0x9a,
        0x21,0x92,0x99,0x2a,0x27,0x4f,0xc1,0xa8,0x36,0xba,0x3c,0x23,0xa3,0xfe,0xeb,0xbd,
        0x45,0x4d,0x44,0x23,0x64,0x3c,0xe8,0x0e,0x2a,0x9a,0xc9,0x4f,0xa5,0x4c,0xa4,0x9f};
    u8 got[64];
    sha512("abc", 3, got);
    if (memcmp(got, expect, 64) != 0) return false;
    return true;
}

namespace detail {

void scalarbase_pack(u8 out[32], const u8 scalar_le[32]) {
    Gf p[4];
    ge_scalarbase(p, scalar_le);
    ge_pack(out, p);
}

void mod_l_bytes(u8 out[32], const u8 in64[64]) {
    i64 x[64];
    for (int i = 0; i < 64; ++i) x[i] = (i64)in64[i];
    mod_l(out, x);
}

} // namespace detail

} // namespace ed25519
} // namespace cg
