// ============================================================================
//  CYBERGHOST AI -- security_cybergost/ed25519.hpp
//  Self-contained Ed25519 signature VERIFICATION (RFC 8032).
//  Includes an internal SHA-512 (FIPS 180-4) implementation.
//  Verify-only by design: the Sovereign Owner (CYBERGHOST) holds the private
//  key in cold storage; the engine can never mint mutations itself.
//
//  Targets: Windows (x86_64/ARM64), Linux (x86_64/ARM64), Android (ARM64).
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"

namespace cg {
namespace ed25519 {

constexpr usize SIG_LEN  = 64;
constexpr usize PUB_LEN  = 32;
constexpr usize SEED_LEN = 32;

// Verify a detached signature. Returns true iff valid.
bool verify(const u8 sig[SIG_LEN], const u8* msg, usize msg_len,
            const u8 pub_key[PUB_LEN]);

// SHA-512 exposed for the Gatekeeper's domain-separated proposal hashing.
void sha512(const void* data, usize len, u8 out[64]);

// Streaming SHA-512 (proposal bundles are hashed piecewise).
struct Sha512Ctx {
    u64 h[8];
    u64 bits;
    u8  buf[128];
    u32 buf_len;
};
void sha512_stream_init(Sha512Ctx* s);
void sha512_stream_update(Sha512Ctx* s, const void* data, usize len);
void sha512_stream_final(Sha512Ctx* s, u8 out[64]);

// Fixed test vector (RFC 8032 §7.1 TEST 1) used by the boot self-test.
bool self_test();

// Internals shared with the offline owner tool (cg_keytool). The engine
// itself never calls these.
namespace detail {
void scalarbase_pack(u8 out[32], const u8 scalar_le[32]);
void mod_l_bytes(u8 out[32], const u8 in64[64]);
} // namespace detail

} // namespace ed25519
} // namespace cg
