// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_sandbox.cpp
//  The runner source below is the ONLY code that ever executes an unverified
//  mutation, and it always runs in a disposable child process.
// ============================================================================
#include "ev_sandbox.hpp"
#include "ev_abi.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>

#if defined(CG_PLATFORM_WINDOWS)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>
#include <errno.h>
#endif

namespace cg {
namespace ev {

// ---------------------------------------------------------------------------
// Embedded runner: dlopen/LoadLibrary + ABI check + smoke run + benchmark.
// ---------------------------------------------------------------------------
static const char kRunnerSource[] = R"CG_RUNNER(
// Auto-generated CYBERGHOST sandbox runner. Do not edit; regenerate instead.
#include "evolution_compiler/ev_abi.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int main(int argc, char** argv) {
    if (argc < 2) { printf("CGSANDBOX_ERR no module path\n"); return 3; }
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(argv[1]);
    if (!h) { printf("CGSANDBOX_ERR load failed\n"); return 4; }
    cg_module_table_fn table_fn =
        (cg_module_table_fn)(void*)GetProcAddress(h, CG_EV_ABI_SYMBOL);
#else
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("CGSANDBOX_ERR %s\n", dlerror()); return 4; }
    cg_module_table_fn table_fn =
        (cg_module_table_fn)dlsym(h, CG_EV_ABI_SYMBOL);
#endif
    if (!table_fn) { printf("CGSANDBOX_ERR symbol missing\n"); return 5; }
    const cg_module_v1* t = table_fn();
    if (!t) { printf("CGSANDBOX_ERR null table\n"); return 5; }
    if (t->abi_epoch != CG_ABI_EPOCH) {
        printf("CGSANDBOX_EPOCH %u\n", (unsigned)t->abi_epoch);
        return 6;
    }
    if (t->init && t->init(nullptr) != 0) {
        printf("CGSANDBOX_ERR init failed\n"); return 7;
    }
    unsigned char in[64], out[256];
    size_t out_len = 0;
    memset(in, 0x5a, sizeof in);
    if (t->run) {
        for (int i = 0; i < 8; ++i) {
            if (t->run(in, sizeof in, out, sizeof out, &out_len) != 0) {
                printf("CGSANDBOX_ERR run failed\n");
                return 8;
            }
        }
    }
    double ns_per_iter = 0.0;
    if (t->bench) ns_per_iter = t->bench(2000);
    if (t->shutdown) t->shutdown();
    if (ns_per_iter != ns_per_iter || ns_per_iter < 0.0) ns_per_iter = 0.0;
    printf("CGSANDBOX_OK %.3f\n", ns_per_iter);
    return 0;
}
)CG_RUNNER";

bool Sandbox::ensure_runner(const char* work_dir, const char* include_dir,
                            Toolchain* tc, Str* out_runner, Str* err) {
    if (runner_ready_) {
        *out_runner = runner_path_;
        return true;
    }
    Str exe;
#if defined(CG_PLATFORM_WINDOWS)
    exe = work_dir; exe.append("\\cg_runner.exe", 15);
#else
    exe = work_dir; exe.append("/cg_runner", 10);
#endif
    // Reuse a previously compiled runner when present.
    if (FILE* f = fopen(exe.c_str(), "rb")) { fclose(f); runner_ready_ = true; runner_path_ = exe; *out_runner = exe; return true; }

    CompileResult cr;
    if (!tc->compile_exe("cg_runner", kRunnerSource, work_dir, include_dir, &cr)) {
        if (err) { *err = "sandbox: runner compile failed: "; err->append(cr.log.c_str()); }
        return false;
    }
    runner_ready_ = true;
    runner_path_ = exe;
    *out_runner = exe;
    return true;
}

bool Sandbox::validate(const char* runner_exe, const char* lib_path,
                       i64 timeout_ms, SandboxResult* out) {
    if (!runner_exe || !lib_path || !out) return false;
    *out = SandboxResult{};

#if defined(CG_PLATFORM_WINDOWS)
    Str cmd = runner_exe;
    cmd.append(" ", 1);
    cmd.append(lib_path, strlen(lib_path));
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { out->log = "pipe failed"; return false; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    Vec<char> cmdbuf;
    cmdbuf.push_bytes(cmd.data(), cmd.size() + 1);
    const u64 t0 = (u64)now_ns();
    if (!CreateProcessA(nullptr, (LPSTR)cmdbuf.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(rd); CloseHandle(wr);
        out->log = "CreateProcess failed";
        return false;
    }
    CloseHandle(wr);
    char buf[1024]; DWORD n = 0;
    while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n) out->log.append(buf, n);
    CloseHandle(rd);
    const u64 budget = (u64)timeout_ms * 1000000ull;
    DWORD code = STILL_ACTIVE;
    while ((u64)now_ns() - t0 < budget) {
        if (GetExitCodeProcess(pi.hProcess, &code) && code != STILL_ACTIVE) break;
        Sleep(10);
    }
    if (code == STILL_ACTIVE) {
        out->timed_out = true;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        GetExitCodeProcess(pi.hProcess, &code);
    }
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    out->exit_code = (u32)code;
    out->ok = (code == 0);
#else
    int fds[2];
    if (pipe(fds) != 0) { out->log = "pipe failed"; return false; }
    const u64 t0 = (u64)now_ns();
    pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); out->log = "fork failed"; return false; }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        for (int fd = 3; fd < 64; ++fd) close(fd);
        alarm((unsigned)((timeout_ms + 999) / 1000));
        execl(runner_exe, runner_exe, lib_path, (char*)nullptr);
        _exit(127);
    }
    close(fds[1]);
    char buf[1024];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out->log.append(buf, (usize)n);
    close(fds[0]);

    int status = 0;
    bool done = false;
    const u64 budget = (u64)timeout_ms * 1000000ull;
    while ((u64)now_ns() - t0 < budget) {
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) { done = true; break; }
        usleep(10000);
    }
    if (!done) {
        out->timed_out = true;
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    } else if (WIFSIGNALED(status)) {
        out->crashed = true;
        out->exit_code = 128 + (u32)WTERMSIG(status);
    } else if (WIFEXITED(status)) {
        out->exit_code = (u32)WEXITSTATUS(status);
        out->ok = out->exit_code == 0;
    }
    if (out->exit_code == 6) out->abi_rejected = true;
#endif

    // Parse "CGSANDBOX_OK <ns_per_iter>" from the child log.
    const char* marker = strstr(out->log.c_str(), "CGSANDBOX_OK ");
    if (marker) out->bench_ns_per_iter = strtod(marker + 13, nullptr);
    out->ok = (out->exit_code == 0 && marker != nullptr);
    return out->ok && !out->crashed && !out->timed_out;
}

} // namespace ev
} // namespace cg
