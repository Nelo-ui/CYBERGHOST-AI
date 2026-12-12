// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_toolchain.hpp
//  Dynamic self-compilation. Writes module sources to a working directory and
//  spawns the system C++ compiler (gcc/clang/cc on POSIX, cl on Windows) to
//  produce a shared library (.so/.dll) or a standalone executable. No external
//  build systems: a direct process spawn per compilation.
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace ev {

struct CompileResult {
    bool ok = false;
    Str  log;          // compiler stdout+stderr
    Str  artifact;     // absolute-ish path of the produced binary
    i64  duration_ms = 0;
};

class Toolchain {
public:
    // Compiles `source` into a shared library
    // `<work_dir>/<module>_<nonce>.so|.dll`. The nonce suffix makes every
    // mutation a distinct artifact so the Watchdog rollback target always
    // holds the exact previous binary.
    // `include_dir` is the engine root for #include resolution.
    bool compile_shared(const char* module, const char* source,
                        const char* work_dir, const char* include_dir,
                        u64 nonce, CompileResult* out);

    // Compiles `source` into an executable (used for the sandbox runner).
    bool compile_exe(const char* name, const char* source,
                     const char* work_dir, const char* include_dir,
                     CompileResult* out);

    // Resolves the compiler once (env CG_CC > cc > gcc > clang / cl).
    static bool find_compiler(Str* out_cc, Str* out_extra_flags);

private:
    bool run_compiler(const Str& cc, const Str& extra,
                      const Vec<Str>& args, Str* log,
                      const char* artifact, CompileResult* out);
};

} // namespace ev
} // namespace cg
