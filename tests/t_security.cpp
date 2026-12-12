// ============================================================================
//  CYBERGHOST AI -- tests/t_security.cpp
//  Validation for the sovereignty core: Ed25519 (RFC 8032) self-test,
//  sign/verify round-trip, tamper rejection, Gatekeeper boot + replay/token
//  pipeline.
// ============================================================================
#include "../security_cybergost/ed25519.cpp"
#include "../security_cybergost/cybergost_gatekeeper.cpp"
#include <cstdio>
#include <cstring>

using namespace cg;

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++fails; } \
} while (0)

int main() {
    printf("[1] Ed25519 RFC 8032 self-test\n");
    CHECK(ed25519::self_test(), "ed25519 self test");

    printf("[2] sign/verify round-trip + tamper\n");
    {
        u8 seed[32], pub[32], priv[64], sig[64];
        const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
        sha256(dom, strlen(dom), seed);
        CHECK(owner_tool::keypair_from_seed(seed, pub, priv), "keypair from seed");
        const char* msg = "CG-EVOPROP-V1 test message";
        CHECK(owner_tool::sign_message(priv, (const u8*)msg, strlen(msg), sig), "sign");
        CHECK(ed25519::verify(sig, (const u8*)msg, strlen(msg), pub), "verify ok");
        u8 bad[64];
        memcpy(bad, sig, 64);
        bad[10] ^= 0x01;
        CHECK(!ed25519::verify(bad, (const u8*)msg, strlen(msg), pub), "tampered sig rejected");
        CHECK(!ed25519::verify(sig, (const u8*)msg, strlen(msg) - 1, pub), "tampered message rejected");
        u8 pub2[32];
        seed[0] ^= 0x01;
        CHECK(owner_tool::keypair_from_seed(seed, pub2, priv), "second keypair");
        CHECK(memcmp(pub, pub2, 32) != 0, "different seeds -> different keys");
    }

    printf("[3] Gatekeeper boot\n");
    {
        Gatekeeper& gk = Gatekeeper::instance();
        CHECK(gk.boot_self_test(), "boot self test");
        CHECK(!gk.safe_mode(), "not in safe mode");
        CHECK(gk.sealed_owner_key() != nullptr, "sealed owner key present");
    }

    printf("[4] Bundle verification + replay window\n");
    {
        // Build a minimal canonical payload by hand.
        Str payload = "{\"v\":1,\"nonce\":777,\"epoch\":1,\"target\":\"core.echo\","
                      "\"op\":\"replace_source\",\"source\":\"//x\",\"impact\":\"test\","
                      "\"benchmark\":{\"ns\":1.0}}";
        u8 seed[32], pub[32], priv[64], sig[64];
        const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
        sha256(dom, strlen(dom), seed);
        owner_tool::keypair_from_seed(seed, pub, priv);
        Vec<u8> msg;
        msg.push_bytes("CG-EVOPROP-V1", 13);
        u64 nonce = 777, epoch = CG_ABI_EPOCH, plen = payload.size();
        msg.push_bytes(&nonce, 8);
        msg.push_bytes(&epoch, 8);
        msg.push_bytes(&plen, 8);
        msg.push_bytes(payload.c_str(), payload.size());
        CHECK(owner_tool::sign_message(priv, msg.data(), msg.size(), sig), "sign bundle");
        Gatekeeper& gk = Gatekeeper::instance();
        EvolutionDecision d = gk.evaluate_proposal((const u8*)payload.c_str(), payload.size(),
                                                   nonce, (u32)epoch, sig);
        CHECK(d.code == EvolutionDecision::Code::Approved, d.reason);
        u8 bh[32];
        sha256(payload.c_str(), payload.size(), bh);
        CHECK(gk.consume_token(d.token, bh), "token consumes once");
        CHECK(!gk.consume_token(d.token, bh), "replayed token rejected");
        EvolutionDecision d2 = gk.evaluate_proposal((const u8*)payload.c_str(), payload.size(),
                                                    nonce, (u32)epoch, sig);
        CHECK(d2.code == EvolutionDecision::Code::Denied_ReplayAttack,
              "replayed bundle denied");
    }

    if (fails == 0) { printf("ALL OK\n"); return 0; }
    printf("FAILURES: %d\n", fails);
    return 1;
}
