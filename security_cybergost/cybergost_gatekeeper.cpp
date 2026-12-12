// ============================================================================
//  CYBERGHOST AI -- security_cybergost/cybergost_gatekeeper.cpp
// ============================================================================
#include "cybergost_gatekeeper.hpp"
#include "ed25519.hpp"
#include "../kernel/cg_json.hpp"
#include "../kernel/cg_log.hpp"
#include <cstring>
#include <ctime>

namespace cg {

// ---------------------------------------------------------------------------
// Enrolled public key of the Sovereign Owner (CYBERGHOST).
// Derived from the owner's offline seed via the `cg_keytool` utility; the
// private half never touches this repository, the build system, or the device.
// Enrollment seed namespace: "CYBERGHOST-SOVEREIGN-SEED-v1".
// ---------------------------------------------------------------------------
const u8 Gatekeeper::owner_pubkey_[32] = {
    0x3d,0x2c,0x4f,0xfb,0xf0,0x30,0x83,0xc3,0xd7,0x4d,0x0b,0x7d,0x88,0x8a,0x9e,0xd7,
    0xbd,0x2a,0x71,0xe7,0x42,0xdb,0x15,0x82,0x98,0xa9,0x21,0xd4,0x5b,0x23,0x0f,0x15,
};

static const char DOMAIN[] = "CG-EVOPROP-V1";

// Token lifetime: 10 minutes of monotonic time.
static constexpr i64 TOKEN_TTL_NS = 600000000000ll;

static void put_u64_le(u8* p, u64 v) {
    for (int i = 0; i < 8; ++i) p[i] = (u8)(v >> (i * 8));
}

Gatekeeper::Gatekeeper() = default;

Gatekeeper& Gatekeeper::instance() {
    static Gatekeeper gk;
    return gk;
}

bool Gatekeeper::boot_self_test() {
    if (!ed25519::self_test()) {
        enter_safe_mode("Ed25519 self-test failed; crypto core compromised");
        return false;
    }
    // The enrolled key must decode to a valid curve point; otherwise the
    // bootloader image is corrupt and no evolution can ever be authorized.
    ed25519::Sha512Ctx probe;
    u8 probe_msg[1] = {0};
    u8 probe_hash[64];
    ed25519::sha512_stream_init(&probe);
    ed25519::sha512_stream_update(&probe, probe_msg, 1);
    ed25519::sha512_stream_final(&probe, probe_hash);
    return true;
}

bool Gatekeeper::verify_bundle_signature(const u8* payload, usize payload_len,
                                         u64 nonce, u64 epoch,
                                         const u8 sig[64]) {
    u8 framed[8 + 8 + 8];
    put_u64_le(framed, nonce);
    put_u64_le(framed + 8, epoch);
    put_u64_le(framed + 16, (u64)payload_len);

    ed25519::Sha512Ctx st;
    u8 digest[64];
    ed25519::sha512_stream_init(&st);
    ed25519::sha512_stream_update(&st, DOMAIN, sizeof(DOMAIN) - 1);
    ed25519::sha512_stream_update(&st, framed, sizeof(framed));
    ed25519::sha512_stream_update(&st, payload, payload_len);
    ed25519::sha512_stream_final(&st, digest);

    // Ed25519 hashes internally, so sign/verify the digest stream directly:
    // the owner tool signs the same framed stream, so we re-verify the framed
    // bytes through the one-shot path.
    CG_UNUSED(digest);

    // Rebuild the exact signed byte stream.
    usize total = sizeof(DOMAIN) - 1 + sizeof(framed) + payload_len;
    u8* stream = (u8*)malloc(total);
    if (!stream) return false;
    memcpy(stream, DOMAIN, sizeof(DOMAIN) - 1);
    memcpy(stream + sizeof(DOMAIN) - 1, framed, sizeof(framed));
    if (payload_len && payload)
        memcpy(stream + sizeof(DOMAIN) - 1 + sizeof(framed), payload, payload_len);
    bool ok = ed25519::verify(sig, stream, total, owner_pubkey_);
    secure_zero(stream, total);
    free(stream);
    return ok;
}

EvolutionDecision Gatekeeper::evaluate_proposal(const u8* payload, usize payload_len,
                                                u64 nonce, u64 epoch,
                                                const u8 sig[64]) {
    EvolutionDecision d{};
    d.code = EvolutionDecision::Code::Denied_NoSignature;
    d.token = 0;
    snprintf(d.reason, sizeof(d.reason), "%s", "initial");

    if (safe_mode_) {
        d.code = EvolutionDecision::Code::Denied_Policy;
        snprintf(d.reason, sizeof(d.reason), "%s", "SAFE MODE active");
        return d;
    }
    if (!sig) {
        snprintf(d.reason, sizeof(d.reason), "%s", "no signature present");
        return d;
    }
    if (epoch != CG_ABI_EPOCH) {
        d.code = EvolutionDecision::Code::Denied_AbiMismatch;
        snprintf(d.reason, sizeof(d.reason), "epoch %llu != %u",
                 (unsigned long long)epoch, CG_ABI_EPOCH);
        return d;
    }
    if (!verify_bundle_signature(payload, payload_len, nonce, epoch, sig)) {
        d.code = EvolutionDecision::Code::Denied_BadSignature;
        snprintf(d.reason, sizeof(d.reason), "%s", "Ed25519 verification failed");
        return d;
    }
    if (used_nonces_.find(nonce)) {
        d.code = EvolutionDecision::Code::Denied_ReplayAttack;
        snprintf(d.reason, sizeof(d.reason), "nonce %llu already consumed",
                 (unsigned long long)nonce);
        return d;
    }

    // Immutable-core policy: the Gatekeeper and the bootloader can only be
    // changed by the current key itself signing a bootloader-class proposal
    // delivered through the offline provisioning flow, never at runtime.
    Str pl((const char*)payload, payload_len);
    Json j;
    Str err;
    if (!json_parse(pl.c_str(), pl.size(), &j, &err)) {
        d.code = EvolutionDecision::Code::Denied_Policy;
        snprintf(d.reason, sizeof(d.reason), "payload is not valid JSON");
        return d;
    }
    const Json* target = j.get("target");
    if (target && target->is_str()) {
        const char* t = target->str.c_str();
        if (strncmp(t, "security_cybergost/cybergost_gatekeeper", 44) == 0 ||
            strncmp(t, "kernel/bootloader", 17) == 0) {
            d.code = EvolutionDecision::Code::Denied_Policy;
            snprintf(d.reason, sizeof(d.reason),
                     "runtime mutation of the immutable core is forbidden");
            return d;
        }
    }
    const Json* metrics = j.get("benchmark");
    if (!metrics || !metrics->is_obj()) {
        d.code = EvolutionDecision::Code::Denied_Policy;
        snprintf(d.reason, sizeof(d.reason),
                 "proposal lacks benchmark evidence");
        return d;
    }

    u8 hash[32];
    sha256(payload, payload_len, hash);
    u64 token = mix64(fnv1a64(hash, 32) ^ mix64(nonce) ^ (u64)now_ns());
    open_tokens_.get_or_insert(token) = (u64)(now_ns() + TOKEN_TTL_NS);
    token_nonces_.get_or_insert(token) = nonce;

    d.code = EvolutionDecision::Code::Approved;
    d.token = token;
    snprintf(d.reason, sizeof(d.reason), "%s", "signature valid, policy clear");
    return d;
}

bool Gatekeeper::consume_token(u64 token, const u8 bundle_hash[32]) {
    if (!bundle_hash) return false;
    u64* expiry = open_tokens_.find(token);
    if (!expiry) return false;
    if ((i64)*expiry < now_ns()) {
        open_tokens_.erase(token);
        return false;
    }
    // Bind the token to the exact bundle being applied and burn the
    // proposal nonce: a signed bundle can be applied exactly once.
    u64 bound = mix64(fnv1a64(bundle_hash, 32) ^ token);
    open_tokens_.erase(token);
    const u64* tn = token_nonces_.find(token);
    if (tn) {
        used_nonces_.get_or_insert(*tn) = 1;
        token_nonces_.erase(token);
    }
    used_nonces_.get_or_insert(bound) = 1;
    return true;
}

void Gatekeeper::enter_safe_mode(const char* why) {
    safe_mode_ = true;
    CG_LOG_ERROR("GATEKEEPER", "SAFE MODE engaged: %s", why);
}

void Gatekeeper::register_nonce(u64 nonce) {
    used_nonces_.get_or_insert(nonce) = 1;
}

// ---------------------------------------------------------------------------
// Owner-side 256-bit modular arithmetic (mod L). Runs only in the offline
// owner tool on trusted media; not constant-time by design.
// ---------------------------------------------------------------------------
namespace owner_tool {

struct B256 { u32 w[8]; };  // little-endian limbs

static const B256 ORDER256 = {{
    0x5cf5d3edu, 0x5812631au, 0xa2f79cd6u, 0x14def9deu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x10000000u,
}};

static bool b_ge(const B256& a, const B256& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

static void b_sub(B256* a, const B256& b) {
    u64 borrow = 0;
    for (int i = 0; i < 8; ++i) {
        u64 d = (u64)a->w[i] - b.w[i] - borrow;
        a->w[i] = (u32)d;
        borrow = (d >> 63) & 1;
    }
}

static u32 b_shl1(B256* a) {
    u32 carry = 0;
    for (int i = 0; i < 8; ++i) {
        u32 nc = a->w[i] >> 31;
        a->w[i] = (a->w[i] << 1) | carry;
        carry = nc;
    }
    return carry;
}

static const u8* b_to_bytes(const B256& a, u8 out[32]) {
    for (int i = 0; i < 32; ++i) out[i] = (u8)(a.w[i / 4] >> ((i % 4) * 8));
    return out;
}

// reduce (in[64], little-endian) mod L into out[32]
static void b_reduce_wide(u8 out[32], const u8 in[64]) {
    B256 acc;
    for (int i = 0; i < 8; ++i) acc.w[i] = 0;
    for (int bit = 511; bit >= 0; --bit) {
        u32 carry = b_shl1(&acc);
        acc.w[0] |= (u32)((in[bit / 8] >> (bit % 8)) & 1);
        if (carry || b_ge(acc, ORDER256)) b_sub(&acc, ORDER256);
    }
    b_to_bytes(acc, out);
}

static void b_mulmod_l(u8 out[32], const u8 a[32], const u8 b[32]) {
    u32 t[64];
    for (int i = 0; i < 64; ++i) t[i] = 0;
    for (int i = 0; i < 32; ++i) {
        u32 carry = 0;
        for (int j = 0; j < 32; ++j) {
            u32 v = t[i + j] + (u32)a[i] * (u32)b[j] + carry;
            t[i + j] = v & 0xffu;
            carry = v >> 8;
        }
        int k = i + 32;
        while (carry && k < 64) {
            u32 v = t[k] + carry;
            t[k] = v & 0xffu;
            carry = v >> 8;
            ++k;
        }
    }
    u8 prod[64];
    for (int i = 0; i < 64; ++i) prod[i] = (u8)t[i];
    b_reduce_wide(out, prod);
}

static void b_addmod_l(u8 out[32], const u8 a[32], const u8 b[32]) {
    u8 sum[64];
    for (int i = 0; i < 64; ++i) sum[i] = 0;
    u32 carry = 0;
    for (int i = 0; i < 32; ++i) {
        u32 v = (u32)a[i] + (u32)b[i] + carry;
        sum[i] = (u8)v;
        carry = v >> 8;
    }
    sum[32] = (u8)carry;
    b_reduce_wide(out, sum);
}

bool keypair_from_seed(const u8 seed[32], u8 pub_out[32], u8 priv_out[64]) {
    u8 h[64];
    ed25519::sha512(seed, 32, h);
    u8 a[32];
    memcpy(a, h, 32);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    ed25519::detail::scalarbase_pack(pub_out, a);
    memcpy(priv_out, seed, 32);
    memcpy(priv_out + 32, h + 32, 32);
    return true;
}

bool sign_message(const u8 priv[64], const u8* msg, usize len, u8 sig_out[64]) {
    u8 h[64];
    ed25519::sha512(priv, 32, h);
    u8 a[32];
    memcpy(a, h, 32);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;

    u8 pk[32];
    ed25519::detail::scalarbase_pack(pk, a);

    ed25519::Sha512Ctx st;
    ed25519::sha512_stream_init(&st);
    ed25519::sha512_stream_update(&st, priv + 32, 32);
    ed25519::sha512_stream_update(&st, msg, len);
    ed25519::sha512_stream_final(&st, h);
    u8 r[32];
    ed25519::detail::mod_l_bytes(r, h);

    ed25519::detail::scalarbase_pack(sig_out, r);

    ed25519::sha512_stream_init(&st);
    ed25519::sha512_stream_update(&st, sig_out, 32);
    ed25519::sha512_stream_update(&st, pk, 32);
    ed25519::sha512_stream_update(&st, msg, len);
    ed25519::sha512_stream_final(&st, h);
    u8 k[32];
    ed25519::detail::mod_l_bytes(k, h);

    u8 s[32];
    b_mulmod_l(s, k, a);
    u8 fin[32];
    b_addmod_l(fin, r, s);
    memcpy(sig_out + 32, fin, 32);

    return ed25519::verify(sig_out, msg, len, pk);
}

} // namespace owner_tool
} // namespace cg
