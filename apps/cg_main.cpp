// ============================================================================
//  CYBERGHOST AI -- apps/cg_main.cpp
//  Sovereign host: supervisor loop + operator CLI. Every mutation path is
//  gated by the Gatekeeper; nothing is applied without a valid Owner
//  (CYBERGHOST) Ed25519 signature over the canonical proposal payload.
//
//  NOTA CRITICA (pt-PT): O comando `owner-sign` e uma SIMULACAO de
//  desenvolvimento, desativada por omissao (env CG_OWNER_SIM=1). Em
//  producao, a assinatura e feita offline com a chave privada do Owner
//  e o binario deve ser compilado sem este comando (CG_NO_OWNER_SIM).
// ============================================================================
#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include "../security_cybergost/cg_watchdog.hpp"
#include "../kernel/cg_log.hpp"
#include "../evolution_compiler/ev_proposal.hpp"
#include "../evolution_compiler/ev_patchgen.hpp"
#include "../evolution_compiler/ev_toolchain.hpp"
#include "../evolution_compiler/ev_sandbox.hpp"
#include "../evolution_compiler/ev_hotswap.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <sys/stat.h>
#include <sys/types.h>
#if defined(_WIN32)
#include <direct.h>
#endif
#if !defined(_WIN32)
#include "../platform_linux/cg_linux_service.hpp"
#else
#include "../platform_win32/cg_win_service.hpp"
#endif

using namespace cg;
using namespace cg::ev;

// ---------------------------------------------------------------------------
// Embedded seed sources: the registry boots with these and every applied
// mutation replaces them version by version. This is the self-hosted source
// of truth for hot-swappable modules.
// ---------------------------------------------------------------------------
static const char kSeedEcho[] = R"SEED(
#include "evolution_compiler/ev_abi.hpp"
#include <cstring>
#include <chrono>

static int32_t mod_init(const char*) { return 0; }
static int32_t mod_run(const void* in, size_t in_len, void* out, size_t out_cap, size_t* out_len) {
    if (!in || !out || in_len > out_cap) return -1;
    memcpy(out, in, in_len);
    *out_len = in_len;
    return 0;
}
static double mod_bench(uint32_t iterations) {
    unsigned char in[64], out[64];
    memset(in, 3, sizeof in);
    size_t ol = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iterations; ++i) mod_run(in, sizeof in, out, sizeof out, &ol);
    auto t1 = std::chrono::steady_clock::now();
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
           / (double)(iterations ? iterations : 1);
}
static void mod_shutdown(void) { }

extern "C" const cg_module_v1* cg_module_v1_table(void) {
    static cg_module_v1 t;
    t.abi_epoch = CG_ABI_EPOCH;
    t.module_name = "core.echo";
    t.module_version = "1.0.0";
    t.init = mod_init;
    t.run = mod_run;
    t.bench = mod_bench;
    t.shutdown = mod_shutdown;
    t.reserved = nullptr;
    return &t;
}
)SEED";

static const char kSeedXor[] = R"SEED(
#include "evolution_compiler/ev_abi.hpp"
#include <cstring>
#include <chrono>

static int32_t mod_init(const char*) { return 0; }
static int32_t mod_run(const void* in, size_t in_len, void* out, size_t out_cap, size_t* out_len) {
    if (!in || !out || in_len > out_cap) return -1;
    const unsigned char* src = (const unsigned char*)in;
    unsigned char* dst = (unsigned char*)out;
    for (size_t i = 0; i < in_len; ++i) dst[i] = (unsigned char)(src[i] ^ 0xA5);
    *out_len = in_len;
    return 0;
}
static double mod_bench(uint32_t iterations) {
    unsigned char in[64], out[64];
    memset(in, 7, sizeof in);
    size_t ol = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iterations; ++i) mod_run(in, sizeof in, out, sizeof out, &ol);
    auto t1 = std::chrono::steady_clock::now();
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
           / (double)(iterations ? iterations : 1);
}
static void mod_shutdown(void) { }

extern "C" const cg_module_v1* cg_module_v1_table(void) {
    static cg_module_v1 t;
    t.abi_epoch = CG_ABI_EPOCH;
    t.module_name = "core.xor";
    t.module_version = "1.0.0";
    t.init = mod_init;
    t.run = mod_run;
    t.bench = mod_bench;
    t.shutdown = mod_shutdown;
    t.reserved = nullptr;
    return &t;
}
)SEED";

// ---------------------------------------------------------------------------
// Small file helpers (self-contained; no external deps).
// ---------------------------------------------------------------------------
static bool read_all(const char* path, Vec<u8>* out) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return false; }
    out->resize((usize)n);
    const usize got = n ? fread(out->data(), 1, (usize)n, f) : 0;
    fclose(f);
    return got == (usize)n;
}

static bool write_all(const char* path, const void* data, usize len) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    const bool ok = len ? fwrite(data, 1, len, f) == len : true;
    fclose(f);
    return ok;
}

static void ensure_dir(const char* path) {
#if !defined(_WIN32)
    mkdir(path, 0755);
#else
    (void)_mkdir(path);
#endif
}

static Str hash_hex(const u8 h[32]) {
    char hex[65];
    sha256_hex(h, 32, hex);
    Str s;
    s.append(hex);
    return s;
}

static bool sha256_file(const char* path, u8 out[32]) {
    Vec<u8> data;
    if (!read_all(path, &data)) return false;
    sha256(data.data(), data.size(), out);
    return true;
}

// ---------------------------------------------------------------------------
// Engine host state.
// ---------------------------------------------------------------------------
struct Host {
    Str         state_dir;
    Str         work_dir;
    SourceRegistry registry;
    Toolchain      toolchain;
    Sandbox        sandbox;
    HotSwapper     swapper;
    Str            runner_path;
    bool           runner_ready = false;
    u64            next_nonce = 0;

    bool init(const char* state);
    void restore_active();
    void cmd_status();
    void cmd_modules();
    bool cmd_propose(const Str& module, const char* source_path, const Str& impact,
                     Str* payload_path_out, Str* err);
    bool cmd_owner_sign(const char* payload_path, Str* sig_path_out, Str* err);
    bool cmd_apply(const char* payload_path, const char* sig_path, Str* err);
    bool cmd_run(const char* data_path, Str* err);
    bool cmd_rollback(Str* err);
    void cmd_promote();
};

bool Host::init(const char* state) {
    state_dir = state;
    work_dir = state;
    work_dir.append("/work");
    ensure_dir(state_dir.c_str());
    ensure_dir(work_dir.c_str());
    if (!watchdog::init(state_dir.c_str())) return false;
    watchdog::register_slot(0, 2000000000LL);
    if (!registry.set_source("core.echo", kSeedEcho)) return false;
    if (!registry.set_source("core.xor", kSeedXor)) return false;
    next_nonce = (u64)now_ns();
    return true;
}

void Host::restore_active() {
    char path[256];
    u64 nonce = 0;
    if (!watchdog::active_module(path, sizeof path, &nonce)) return;
    FILE* f = fopen(path, "rb");
    if (!f) return;
    fclose(f);
    Str err;
    if (!swapper.load_candidate(path, nonce, &err) || !swapper.promote_candidate()) {
        printf("WARN: cannot restore active module %s (%s)\n", path, err.c_str());
        return;
    }
    printf("restored    : %s (module '%s')\n", path, swapper.active()->module_name);
}

void Host::cmd_status() {
    Gatekeeper& gk = Gatekeeper::instance();
    printf("engine        : CYBERGHOST AI supervisor\n");
    printf("abi epoch     : %u\n", CG_ABI_EPOCH);
    printf("safe mode     : %s\n", gk.safe_mode() ? "YES (mutations blocked)" : "no");
    printf("watchdog      : crashes=%u\n", watchdog::total_crashes());
    printf("registry      : %zu module(s)\n", registry.size());
    for (usize i = 0; i < registry.size(); ++i) {
        const SourceEntry* e = registry.entry_at(i);
        if (!e) continue;
        printf("  %-12s v%-3u %s\n", e->name.c_str(), e->version, hash_hex(e->hash).c_str());
    }
    if (swapper.active()) {
        printf("active module : %s (%s) [%s]\n", swapper.active()->module_name,
               swapper.active()->module_version, swapper.active_path());
    } else {
        printf("active module : (none -- immutable core only)\n");
    }
    if (watchdog::last_good(nullptr, 0)) {
        char p[256];
        if (watchdog::last_good(p, sizeof p)) printf("last good     : %s\n", p);
    }
}

void Host::cmd_modules() {
    for (usize i = 0; i < registry.size(); ++i) {
        const SourceEntry* e = registry.entry_at(i);
        if (!e) continue;
        u32 v = registry.version_of(e->name.c_str());
        printf("%s v%u (%zu bytes)\n", e->name.c_str(), v, e->code.size());
    }
}

bool Host::cmd_propose(const Str& module, const char* source_path, const Str& impact,
                       Str* payload_path_out, Str* err) {
    Vec<u8> src;
    if (!read_all(source_path, &src)) {
        err->append("cannot read source file: ");
        err->append(source_path);
        return false;
    }
    src.push((u8)0);
    EvolutionProposal p;
    const u64 nonce = next_nonce++;
    if (!registry.make_replace_proposal(module.c_str(), (const char*)src.data(),
                                        impact.c_str(), nonce, &p, err)) {
        return false;
    }
    Vec<u8> payload;
    if (!build_payload(p, &payload)) {
        err->append("payload serialization failed");
        return false;
    }
    Str path = state_dir;
    path.append("/proposal_");
    path.append_u64(nonce);
    path.append(".payload");
    if (!write_all(path.c_str(), payload.data(), payload.size())) {
        err->append("cannot write payload file");
        return false;
    }
    u8 bh[32];
    bundle_hash(payload, bh);
    printf("proposal created\n");
    printf("  nonce : %llu\n", (unsigned long long)nonce);
    printf("  epoch : %u\n", CG_ABI_EPOCH);
    printf("  target: %s\n", module.c_str());
    printf("  hash  : %s\n", hash_hex(bh).c_str());
    printf("  bundle: %s\n", path.c_str());
    printf("sign this bundle OFFLINE with the CYBERGHOST owner key, then `apply`.\n");
    if (payload_path_out) *payload_path_out = path;
    return true;
}

// DEV-ONLY owner signing simulation. Disabled unless CG_OWNER_SIM=1 and not
// compiled out with CG_NO_OWNER_SIM.
bool Host::cmd_owner_sign(const char* payload_path, Str* sig_path_out, Str* err) {
#if defined(CG_NO_OWNER_SIM)
    (void)payload_path; (void)sig_path_out;
    err->append("owner-sign unavailable: binary compiled with CG_NO_OWNER_SIM");
    return false;
#else
    if (strcmp(getenv("CG_OWNER_SIM") ? getenv("CG_OWNER_SIM") : "", "1") != 0) {
        err->append("owner-sign blocked: set CG_OWNER_SIM=1 (DEV ONLY)");
        return false;
    }
    Vec<u8> payload;
    if (!read_all(payload_path, &payload)) {
        err->append("cannot read payload");
        return false;
    }
    EvolutionProposal p;
    Str perr;
    if (!parse_payload(payload.data(), payload.size(), &p, &perr)) {
        err->append("invalid payload: ");
        err->append(perr);
        return false;
    }
    u8 seed[32];
    const char* dom = "CYBERGHOST-SOVEREIGN-SEED-v1";
    sha256(dom, strlen(dom), seed);
    u8 pub[32], priv[64], sig[64];
    if (!owner_tool::keypair_from_seed(seed, pub, priv)) {
        err->append("keypair derivation failed");
        return false;
    }
    const u64 epoch = CG_ABI_EPOCH;
    Vec<u8> msg;
    msg.push_bytes("CG-EVOPROP-V1", 13);
    msg.push_bytes(&p.nonce, 8);
    msg.push_bytes(&epoch, 8);
    u64 plen = payload.size();
    msg.push_bytes(&plen, 8);
    msg.push_bytes(payload.data(), payload.size());
    if (!owner_tool::sign_message(priv, msg.data(), msg.size(), sig)) {
        err->append("signing failed");
        return false;
    }
    Str sig_path = payload_path;
    sig_path.append(".sig");
    if (!write_all(sig_path.c_str(), sig, 64)) {
        err->append("cannot write signature file");
        return false;
    }
    printf("signature written: %s\n", sig_path.c_str());
    printf("  ATENCAO (pt-PT): assinatura DEV gerada localmente. Nao usar em producao.\n");
    if (sig_path_out) *sig_path_out = sig_path;
    return true;
#endif
}

bool Host::cmd_apply(const char* payload_path, const char* sig_path, Str* err) {
    Vec<u8> payload;
    if (!read_all(payload_path, &payload)) {
        err->append("cannot read payload");
        return false;
    }
    Vec<u8> sig;
    if (!read_all(sig_path, &sig) || sig.size() != 64) {
        err->append("cannot read 64-byte signature");
        return false;
    }
    EvolutionProposal p;
    Str perr;
    if (!parse_payload(payload.data(), payload.size(), &p, &perr)) {
        err->append("invalid payload: ");
        err->append(perr);
        return false;
    }
    Gatekeeper& gk = Gatekeeper::instance();
    EvolutionDecision d = gk.evaluate_proposal(payload.data(), payload.size(),
                                               p.nonce, p.epoch, sig.data());
    if (d.code != EvolutionDecision::Code::Approved) {
        err->append("gatekeeper denied: ");
        err->append(d.reason);
        return false;
    }
    u8 bh[32];
    bundle_hash(payload, bh);
    if (!gk.consume_token(d.token, bh)) {
        err->append("confirmation token rejected");
        return false;
    }
    printf("gatekeeper: APPROVED (token %llu consumed)\n", (unsigned long long)d.token);

    CompileResult cr;
    if (!toolchain.compile_shared(p.target.c_str(), p.source.c_str(), work_dir.c_str(),
                                  ".", p.nonce, &cr)) {
        err->append("compile failed:\n");
        err->append(cr.log);
        return false;
    }
    printf("compiled   : %s (%lld ms)\n", cr.artifact.c_str(), (long long)cr.duration_ms);

    if (!runner_ready) {
        if (!sandbox.ensure_runner(work_dir.c_str(), ".", &toolchain, &runner_path, err)) {
            Str e2("sandbox runner: ");
            e2.append(*err);
            *err = e2;
            return false;
        }
        runner_ready = true;
    }
    SandboxResult sr;
    if (!sandbox.validate(runner_path.c_str(), cr.artifact.c_str(), 30000, &sr)) {
        err->append("sandbox validation failed:\n");
        err->append(sr.log);
        return false;
    }
    printf("sandbox    : ok, bench=%.1f ns/iter\n", sr.bench_ns_per_iter);

    Str herr;
    if (!swapper.load_candidate(cr.artifact.c_str(), p.nonce, &herr)) {
        err->append("hot-swap load failed: ");
        err->append(herr);
        return false;
    }
    if (!swapper.promote_candidate()) {
        err->append("hot-swap promote failed");
        return false;
    }
    u8 lib_hash[32];
    sha256_file(cr.artifact.c_str(), lib_hash);
    if (!watchdog::mark_swapped(cr.artifact.c_str(), lib_hash, p.nonce)) {
        err->append("watchdog journaling failed");
        return false;
    }
    registry.set_source(p.target.c_str(), p.source.c_str());
    printf("hot-swapped: %s is now ACTIVE (module '%s')\n",
           cr.artifact.c_str(), swapper.active()->module_name);
    printf("watchdog   : candidate under probation; `rollback` restores the last Good.\n");
    return true;
}

bool Host::cmd_run(const char* data_path, Str* err) {
    if (!swapper.active()) {
        err->append("no active module (propose+apply one first)");
        return false;
    }
    Vec<u8> data;
    if (!read_all(data_path, &data)) {
        err->append("cannot read input");
        return false;
    }
    if (swapper.active()->init(nullptr) != 0) {
        err->append("module init failed");
        return false;
    }
    Vec<u8> out;
    out.resize(data.size() ? data.size() : 1);
    usize out_len = 0;
    const int32_t rc = swapper.active()->run(data.data(), data.size(),
                                             out.data(), out.size(), &out_len);
    if (rc != 0) {
        err->append("module run failed");
        return false;
    }
    fwrite(out.data(), 1, out_len, stdout);
    fputc('\n', stdout);
    watchdog::heartbeat(0);
    return true;
}

void Host::cmd_promote() {
    if (watchdog::promote_candidate())
        printf("watchdog   : active candidate promoted to GOOD\n");
    else
        printf("watchdog   : no candidate to promote\n");
}

bool Host::cmd_rollback(Str* err) {
    char path[256];
    if (!watchdog::rollback(path, sizeof path)) {
        err->append("nothing to roll back to (no last Good module)");
        return false;
    }
    printf("watchdog   : rollback to %s\n", path);
    Str herr;
    if (!swapper.load_candidate(path, 0, &herr) || !swapper.promote_candidate()) {
        err->append("reload failed: ");
        err->append(herr);
        return false;
    }
    printf("hot-swapped: %s is ACTIVE again\n", path);
    return true;
}

// ---------------------------------------------------------------------------
// CLI dispatch.
// ---------------------------------------------------------------------------
static void print_help() {
    printf("commands:\n"
           "  status                          engine state, modules, watchdog\n"
           "  modules                         list registry entries\n"
           "  propose <module> <src> [impact] create an Evolution Proposal Bundle\n"
           "  owner-sign <payload>            DEV-ONLY local signing (CG_OWNER_SIM=1)\n"
           "  apply <payload> <sig>           gatekeeper -> compile -> sandbox -> hot-swap\n"
           "  run <file>                      run active module over file bytes\n"
           "  bench [iters]                   benchmark the active module\n"
           "  rollback                        restore the last Good module\n"
           "  promote                         end probation: candidate -> Good\n"
           "  help                            this text\n"
           "  quit                            shutdown\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool daemon_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (Str(argv[i]) == "--daemon") daemon_mode = true;
    }
    platform::install_termination_handlers();
    const char* state = getenv("CG_STATE_DIR");
    if (!state || !*state) state = "cg_state";

    printf("CYBERGHOST AI -- sovereign evolution host\n");
    if (!Gatekeeper::instance().boot_self_test()) {
        Gatekeeper::instance().enter_safe_mode("boot self-test failed");
        printf("FATAL (pt-PT): integridade do nucleo falhou; a entrar em SAFE MODE.\n");
    }
    Host host;
    if (!host.init(state)) {
        printf("FATAL: watchdog/state init failed\n");
        return 2;
    }
    host.restore_active();
    if (Gatekeeper::instance().safe_mode()) {
        printf("SAFE MODE: evolucao desativada por omissao. Apenas `status`/`run`/`quit`.\n");
    }

    // Detached daemon: supervision loop with heartbeat, no stdin REPL.
    if (daemon_mode) {
        Str derr;
        if (!platform::daemonize(&derr)) {
            printf("FATAL: %s\n", derr.c_str());
            return 2;
        }
        CG_LOG_INFO("HOST", "supervisor daemon active (state: %s)", state);
        while (!platform::stop_requested()) {
            watchdog::heartbeat(0);
            sleep_ms(500);
        }
        CG_LOG_INFO("HOST", "termination signal; clean shutdown");
        watchdog::shutdown();
        host.swapper.shutdown(true);
        return 0;
    }

    // Single-command mode: cg_main <command> [args...]
    if (argc > 1) {
        Str err;
        bool ok = true;
        bool known = true;
        const Str cmd(argv[1]);
        if (cmd == "status") host.cmd_status();
        else if (cmd == "modules") host.cmd_modules();
        else if (cmd == "propose" && argc >= 4) {
            Str impact = argc > 4 ? Str(argv[4]) : Str("no impact analysis provided");
            Str pp;
            ok = host.cmd_propose(argv[2], argv[3], impact, &pp, &err);
        }
        else if (cmd == "owner-sign" && argc == 3) {
            Str sp;
            ok = host.cmd_owner_sign(argv[2], &sp, &err);
        }
        else if (cmd == "apply" && argc == 4) {
            ok = host.cmd_apply(argv[2], argv[3], &err);
        }
        else if (cmd == "run" && argc == 3) {
            ok = host.cmd_run(argv[2], &err);
        }
        else if (cmd == "bench") {
            const u32 iters = argc > 2 ? (u32)strtoul(argv[2], nullptr, 10) : 100000u;
            if (host.swapper.active()) {
                const f64 ns = host.swapper.active()->bench(iters);
                printf("bench: %.1f ns/iter (%u iterations)\n", ns, iters);
            } else {
                err.append("no active module");
                ok = false;
            }
        }
        else if (cmd == "rollback") {
            ok = host.cmd_rollback(&err);
        }
        else if (cmd == "promote") {
            host.cmd_promote();
        }
        else if (cmd == "help") {
            print_help();
            return 0;
        }
        else {
            known = false;
            err.append("unknown command");
        }
        if (!ok || !known) {
            printf("error: %s\n", err.c_str());
            if (!known) print_help();
            return 1;
        }
        return 0;
    }

    print_help();
    char line[2048];
    while (true) {
        if (platform::stop_requested()) break;
        watchdog::heartbeat(0);
        printf("\ncg> ");
        if (!fgets(line, sizeof line, stdin)) break;
        Str arg[4];
        int nargs = 0;
        for (char* tok = strtok(line, " \t\r\n"); tok && nargs < 4;
             tok = strtok(nullptr, " \t\r\n")) {
            arg[nargs++].append(tok);
        }
        if (nargs == 0) continue;
        Str err;
        bool ok = true;
        if (arg[0] == "quit" || arg[0] == "exit") break;
        else if (arg[0] == "help") print_help();
        else if (arg[0] == "status") host.cmd_status();
        else if (arg[0] == "modules") host.cmd_modules();
        else if (arg[0] == "propose" && nargs >= 3) {
            Str impact = nargs >= 4 ? arg[3] : Str("no impact analysis provided");
            Str pp;
            ok = host.cmd_propose(arg[1].c_str(), arg[2].c_str(), impact, &pp, &err);
        }
        else if (arg[0] == "owner-sign" && nargs == 2) {
            Str sp;
            ok = host.cmd_owner_sign(arg[1].c_str(), &sp, &err);
        }
        else if (arg[0] == "apply" && nargs == 3) {
            ok = host.cmd_apply(arg[1].c_str(), arg[2].c_str(), &err);
        }
        else if (arg[0] == "run" && nargs == 2) {
            ok = host.cmd_run(arg[1].c_str(), &err);
        }
        else if (arg[0] == "bench") {
            const u32 iters = nargs > 1 ? (u32)strtoul(arg[1].c_str(), nullptr, 10) : 100000u;
            if (host.swapper.active()) {
                const f64 ns = host.swapper.active()->bench(iters);
                printf("bench: %.1f ns/iter (%u iterations)\n", ns, iters);
            } else {
                err.append("no active module");
                ok = false;
            }
        }
        else if (arg[0] == "rollback") {
            ok = host.cmd_rollback(&err);
        }
        else if (arg[0] == "promote") {
            host.cmd_promote();
        }
        else {
            err.append("unknown command (try `help`)");
            ok = false;
        }
        if (!ok) printf("error: %s\n", err.c_str());
    }
    watchdog::shutdown();
    host.swapper.shutdown(true);
    printf("shutdown clean.\n");
    return 0;
}
