// ============================================================================
//  CYBERGOST AI -- kernel/cg_sha256.hpp
//  FIPS 180-4 SHA-256, self-contained. Used for integrity sealing of the
//  immutable core, evolution proposals, and HNSW graph snapshots.
// ============================================================================
#pragma once
#include "cg_base.hpp"

namespace cg {

struct Sha256 {
    u32 h[8];
    u64 bits;
    u8  buf[64];
    u32 buf_len;
};

void sha256_init(Sha256* s);
void sha256_update(Sha256* s, const void* data, usize len);
void sha256_final(Sha256* s, u8 out[32]);

// One-shot helpers.
void sha256(const void* data, usize len, u8 out[32]);
void sha256_hex(const void* data, usize len, char out[65]); // lower-case hex + NUL
bool sha256_hex_verify(const void* data, usize len, const char* hex);

} // namespace cg
