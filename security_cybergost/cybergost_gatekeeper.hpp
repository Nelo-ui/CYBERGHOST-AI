// ============================================================================
//  CYBERGHOST AI -- security_cybergost/cybergost_gatekeeper.hpp
//  IMMUTABLE SOVEREIGNTY CORE. Compiled into the bootloader section of the
//  engine. No evolution, patch, weight mutation or tool creation is ever
//  executed without a valid Ed25519 signature (or an explicit confirmation
//  token derived from one) issued by the Sovereign Owner: CYBERGHOST.
//
//  NOTA CRITICA (pt-PT): Este ficheiro e o nucleo de confianca. Nao alterar
//  a chave selada sem recompilar o bootloader e re-selar todo o estado
//  persistente. Qualquer diferenca no hash do nucleo imutavel deve abortar
//  o arranque em modo somente-leitura (SAFE MODE).
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"
#include "../kernel/cg_sha256.hpp"
#include "../kernel/cg_base.hpp"
#include "../kernel/cg_abi_epoch.hpp"

namespace cg {

// ABI epoch lives in kernel/cg_abi_epoch.hpp (single source of truth).

struct EvolutionDecision {
    enum class Code : u32 {
        Denied_NoSignature = 0,
        Denied_BadSignature = 1,
        Denied_StaleBundle = 2,      // bundle older than the applied epoch
        Denied_ReplayAttack = 3,     // nonce already consumed
        Denied_Policy = 4,           // impact analysis rejects the scope
        Denied_AbiMismatch = 5,
        Approved = 6,
    };
    Code code;
    u64  token;          // one-shot confirmation token when Approved
    char reason[128];
};

class Gatekeeper : public NonCopyable {
public:
    static Gatekeeper& instance();

    // Boot-time integrity: verifies the RFC-8032 self-test and the sealed
    // core manifest. On failure the engine must enter SAFE MODE.
    bool boot_self_test();

    // Domain-separated verification of an Evolution Proposal Bundle.
    // Signed message layout:
    //   "CG-EVOPROP-V1" || u64 nonce_le || u64 epoch_le ||
    //   u64 payload_len_le || payload
    bool verify_bundle_signature(const u8* payload, usize payload_len,
                                 u64 nonce, u64 epoch,
                                 const u8 sig[64]);

    // Full decision pipeline (signature, replay, epoch, policy).
    EvolutionDecision evaluate_proposal(const u8* payload, usize payload_len,
                                        u64 nonce, u64 epoch,
                                        const u8 sig[64]);

    // Consume a token issued for `bundle_hash`. Returns false if unknown,
    // already used, or expired.
    bool consume_token(u64 token, const u8 bundle_hash[32]);

    // Read-only access to the sealed owner key (for audit logs).
    const u8* sealed_owner_key() const { return owner_pubkey_; }

    // SAFE MODE flag: when set, all mutation entry points short-circuit.
    bool safe_mode() const { return safe_mode_; }
    void enter_safe_mode(const char* why);

    // Replay window state is persisted by the caller (Watchdog journal);
    // register a nonce as consumed after successful application.
    void register_nonce(u64 nonce);

private:
    Gatekeeper();

    // Enrolled public key of the Sovereign Owner (CYBERGHOST).
    // Derived from the owner's cold-storage seed; the private half never
    // touches this repository or the device. Replace ONLY via a signed
    // bootloader mutation countersigned by the current key.
    static const u8 owner_pubkey_[32];

    bool safe_mode_ = false;
    HashMap<u64> used_nonces_;
    HashMap<u64> token_nonces_;   // open token -> proposal nonce (burned on use)
    HashMap<u64> open_tokens_;
};

// ---------------------------------------------------------------------------
// Owner-side signing utilities (used exclusively by the offline tool
// `cg_keytool`; the running engine never calls these).
// ---------------------------------------------------------------------------
namespace owner_tool {

bool keypair_from_seed(const u8 seed[32], u8 pub_out[32], u8 priv_out[64]);
bool sign_message(const u8 priv[64], const u8* msg, usize len, u8 sig_out[64]);

} // namespace owner_tool

} // namespace cg
