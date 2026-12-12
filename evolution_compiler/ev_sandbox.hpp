// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_sandbox.hpp
//  Isolated validation of candidate modules. The candidate .so/.dll is loaded
//  by a throwaway child process (the "runner", itself compiled on demand from
//  an embedded source template). A crash, ABI mismatch, or timeout in the
//  child can never touch the engine process. Results: exit status, crash flag,
//  benchmark (ns/iteration) and the child's log.
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"
#include "ev_toolchain.hpp"

namespace cg {
namespace ev {

struct SandboxResult {
    bool ok = false;             // ran to completion with CGSANDBOX_OK
    bool crashed = false;        // killed by a signal (SIGSEGV/SIGBUS/...)
    bool timed_out = false;
    bool abi_rejected = false;   // module epoch != CG_ABI_EPOCH
    u32  exit_code = 0;
    f64  bench_ns_per_iter = 0.0;
    Str  log;
};

class Sandbox {
public:
    // Ensures the runner executable exists in `work_dir`, compiling it from
    // the embedded template if absent. Returns the runner path via `out`.
    bool ensure_runner(const char* work_dir, const char* include_dir,
                       Toolchain* tc, Str* out_runner, Str* err);

    // Runs `lib_path` inside a fresh child with `timeout_ms` budget.
    bool validate(const char* runner_exe, const char* lib_path,
                  i64 timeout_ms, SandboxResult* out);

private:
    bool runner_ready_ = false;
    Str  runner_path_;
};

} // namespace ev
} // namespace cg
