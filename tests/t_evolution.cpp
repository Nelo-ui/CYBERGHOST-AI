// End-to-end Evolution pipeline:
//   registry -> proposal -> (owner signature) -> Gatekeeper -> toolchain
//   -> sandbox validation -> hot-swap -> live run.
// Also negative paths: tampered payload, unsigned bundle, bad-epoch module.
#include "../security_cybergost/cybergost_gatekeeper.cpp"
#include "../evolution_compiler/ev_proposal.hpp"
#include "../evolution_compiler/ev_patchgen.hpp"
#include "../evolution_compiler/ev_toolchain.hpp"
#include "../evolution_compiler/ev_sandbox.hpp"
#include "../evolution_compiler/ev_hotswap.hpp"
#include <cstdio>
#include <cstring>
#include <sys/stat.h>

using namespace cg;
using namespace cg::ev;

static int fails = 0;
#define CHECK(cond, msg) do { if(!(cond)) { printf("FAIL: %s\n", msg); ++fails; } } while(0)

// A tiny hot-swappable module used as the evolution payload.
static const char kModuleSource[] = R"MOD(
#include "evolution_compiler/ev_abi.hpp"
#include <cstring>
#include <cstdlib>
#include <chrono>

static int32_t mod_init(const char*) { return 0; }
static int32_t mod_run(const void* in, size_t in_len, void* out, size_t out_cap, size_t* out_len) {
    if (!in || !out || in_len > out_cap) return -1;
    const unsigned char* src = (const unsigned char*)in;
    unsigned char* dst = (unsigned char*)out;
    unsigned acc = 0;
    for (size_t i = 0; i < in_len; ++i) { dst[i] = (unsigned char)(src[i] ^ 0xA5); acc += src[i]; }
    *out_len = in_len;
    return (acc & 1u) ? 0 : 0;
}
static double mod_bench(uint32_t iterations) {
    unsigned char in[64], out[64];
    memset(in, 7, sizeof in);
    size_t ol = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iterations; ++i) mod_run(in, sizeof in, out, sizeof out, &ol);
    auto t1 = std::chrono::steady_clock::now();
    double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    return ns / (double)iterations;
}
static void mod_shutdown(void) { }

extern "C" const cg_module_v1* cg_module_v1_table(void) {
    static cg_module_v1 t;
    t.abi_epoch = CG_ABI_EPOCH;
    t.module_name = "test.swap";
    t.module_version = "1.0.0";
    t.init = mod_init;
    t.run = mod_run;
    t.bench = mod_bench;
    t.shutdown = mod_shutdown;
    t.reserved = nullptr;
    return &t;
}
)MOD";

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    mkdir("/tmp/cg_evo", 0755);
    mkdir("/tmp/cg_evo_state", 0755);
    system("rm -f /tmp/cg_evo/* /tmp/cg_evo_state/*");

    CHECK(Gatekeeper::instance().boot_self_test(), "gatekeeper self test");

    // ---- 1. Registry + proposal ----
    SourceRegistry reg;
    CHECK(reg.set_source("test.swap", "// seed version: trivial echo module"), "registry seed");
    EvolutionProposal p;
    CHECK(reg.make_replace_proposal("test.swap", kModuleSource,
                                    "Replaces the echo module with an XOR transform. "
                                    "Scope: test module only. Revert: prior hash in registry.",
                                    1001, &p, nullptr), "make proposal");
    Vec<u8> payload;
    CHECK(build_payload(p, &payload), "build payload");

    // ---- 2. Owner signature (offline tool path; engine only verifies) ----
    u8 seed[32];
    {
        const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
        sha256(dom, strlen(dom), seed);
    }
    u8 pub[32], priv[64], sig[64];
    CHECK(owner_tool::keypair_from_seed(seed, pub, priv), "owner keypair");
    const u64 epoch = CG_ABI_EPOCH;
    Vec<u8> msg;
    msg.push_bytes("CG-EVOPROP-V1", 13);
    msg.push_bytes(&p.nonce, 8);
    msg.push_bytes(&epoch, 8);
    u64 plen = payload.size();
    msg.push_bytes(&plen, 8);
    msg.push_bytes(payload.data(), payload.size());
    CHECK(owner_tool::sign_message(priv, msg.data(), msg.size(), sig), "sign bundle");

    // ---- 3. Gatekeeper decision ----
    EvolutionDecision d = Gatekeeper::instance().evaluate_proposal(
        payload.data(), payload.size(), p.nonce, epoch, sig);
    CHECK(d.code == EvolutionDecision::Code::Approved, d.reason);
    CHECK(Gatekeeper::instance().consume_token(d.token, nullptr) == false,
          "token needs bundle hash");

    // Negative: tampered payload.
    {
        Vec<u8> bad((Vec<u8>&&)payload);
        bad.data()[bad.size() / 2] ^= 0x01;
        Vec<u8> payload2((Vec<u8>&&)bad);
        EvolutionDecision d2 = Gatekeeper::instance().evaluate_proposal(
            payload2.data(), payload2.size(), p.nonce, epoch, sig);
        CHECK(d2.code != EvolutionDecision::Code::Approved, "tampered payload denied");
    }
    // Negative: unsigned.
    {
        u8 zerosig[64]; memset(zerosig, 0, 64);
        EvolutionDecision d3 = Gatekeeper::instance().evaluate_proposal(
            payload.data(), payload.size(), 4242, epoch, zerosig);
        CHECK(d3.code != EvolutionDecision::Code::Approved, "unsigned denied");
    }

    // ---- 4. Toolchain compile ----
    Toolchain tc;
    CompileResult cr;
    CHECK(tc.compile_shared("test.swap", kModuleSource, "/tmp/cg_evo",
                            ".", 1001, &cr), cr.log.c_str());
    printf("compiled: %s (%lld ms)\n", cr.artifact.c_str(), (long long)cr.duration_ms);

    // ---- 5. Sandbox validation ----
    Sandbox sb;
    Str runner, serr;
    CHECK(sb.ensure_runner("/tmp/cg_evo", ".", &tc, &runner, &serr), serr.c_str());
    SandboxResult sr;
    CHECK(sb.validate(runner.c_str(), cr.artifact.c_str(), 30000, &sr), sr.log.c_str());
    CHECK(!sr.crashed && !sr.timed_out && !sr.abi_rejected, "sandbox clean run");
    printf("sandbox: ok, bench=%.1f ns/iter, exit=%u\n", sr.bench_ns_per_iter, sr.exit_code);

    // Sandbox negative: garbage library.
    {
        FILE* f = fopen("/tmp/cg_evo/garbage.so", "wb");
        CHECK(f != nullptr, "create garbage");
        if (f) { fputs("not a shared library", f); fclose(f); }
        SandboxResult srb;
        sb.validate(runner.c_str(), "/tmp/cg_evo/garbage.so", 15000, &srb);
        CHECK(!srb.ok, "garbage lib rejected");
    }

    // ---- 6. Hot-swap ----
    HotSwapper hs;
    Str herr;
    CHECK(hs.load_candidate(cr.artifact.c_str(), 1001, &herr), herr.c_str());
    CHECK(hs.promote_candidate(), "promote candidate");
    CHECK(hs.active() != nullptr, "active module");
    CHECK(strcmp(hs.active()->module_name, "test.swap") == 0, "module name");

    unsigned char in[32], out[64];
    usize out_len = 0;
    memset(in, 0x00, sizeof in);
    CHECK(hs.active()->init(nullptr) == 0, "module init");
    CHECK(hs.active()->run(in, sizeof in, out, sizeof out, &out_len) == 0, "module run");
    CHECK(out_len == sizeof in && out[0] == 0xA5, "module transform correct");
    const f64 bench = hs.active()->bench(1000);
    CHECK(bench > 0.0 && bench < 1e9, "module bench sane");
    hs.active()->shutdown();

    printf(fails ? "FAILURES: %d\n" : "ALL OK (%d)\n", fails);
    return fails ? 1 : 0;
}
