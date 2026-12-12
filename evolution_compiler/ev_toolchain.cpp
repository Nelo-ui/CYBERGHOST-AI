// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_toolchain.cpp
//  NOTA CRITICA (pt-PT): a compilacao dinamica e o passo mais sensivel do
//  ciclo de evolucao. So corre depois de decisao Approved do Gatekeeper e
//  sempre dentro do diretorio de trabalho do sandbox.
// ============================================================================
#include "ev_toolchain.hpp"
#include "../kernel/cg_log.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(CG_PLATFORM_WINDOWS)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <cerrno>
#endif

namespace cg {
namespace ev {

static bool write_text_file(const char* path, const char* data, usize len) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    const usize n = fwrite(data, 1, len, f);
    fclose(f);
    return n == len;
}

bool Toolchain::find_compiler(Str* out_cc, Str* out_extra) {
    out_cc->clear();
    out_extra->clear();
    if (const char* env = getenv("CG_CC")) {
        if (env[0]) { *out_cc = env; return true; }
    }
#if defined(CG_PLATFORM_WINDOWS)
    // cl.exe from an active developer environment.
    if (const char* path = getenv("PATH")) {
        Str p = path;
        usize start = 0;
        for (usize i = 0; i <= p.size(); ++i) {
            if (i == p.size() || p.c_str()[i] == ';') {
                if (i > start) {
                    Str dir; dir.assign(p.c_str() + start, i - start);
                    Str cand = dir;
                    cand.append("\\cl.exe", 7);
                    FILE* f = fopen(cand.c_str(), "rb");
                    if (f) { fclose(f); *out_cc = "cl"; *out_extra = "/nologo"; return true; }
                }
                start = i + 1;
            }
        }
    }
    *out_cc = "cl";
    return true;
#else
    const char* candidates[] = {"cc", "gcc", "clang"};
    const char* path = getenv("PATH");
    if (!path) return false;
    const char* p = path;
    while (*p) {
        const char* sep = strchr(p, ':');
        const usize n = sep ? (usize)(sep - p) : strlen(p);
        if (n) {
            for (const char* c : candidates) {
                const usize clen = strlen(c);
                Vec<char> cand;
                cand.push_bytes(p, n);
                cand.push_bytes("/", 1);
                cand.push_bytes(c, clen + 1);
                if (access(cand.data(), X_OK) == 0) { *out_cc = c; return true; }
            }
        }
        if (!sep) break;
        p = sep + 1;
    }
    return false;
#endif
}

bool Toolchain::run_compiler(const Str& cc, const Str& extra,
                             const Vec<Str>& args, Str* log,
                             const char* artifact, CompileResult* out) {
    out->ok = false;
    out->artifact = artifact;
    out->duration_ms = 0;

#if defined(CG_PLATFORM_WINDOWS)
    // Build a command line: cc extra args...
    Str cmd = cc;
    if (extra.size()) { cmd.append(" ", 1); cmd.append(extra.c_str(), extra.size()); }
    for (usize i = 0; i < args.size(); ++i) {
        cmd.append(" ", 1);
        cmd.append(args[i].c_str(), args[i].size());
    }
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { if (log) *log = "pipe failed"; return false; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    const u64 t0 = (u64)now_ns();
    Vec<char> cmdbuf;
    cmdbuf.push_bytes(cmd.data(), cmd.size() + 1);
    BOOL created = CreateProcessA(nullptr, (LPSTR)cmdbuf.data(), nullptr, nullptr, TRUE,
                                  CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!created) {
        CloseHandle(rd);
        if (log) *log = "CreateProcess failed";
        return false;
    }
    char buf[4096];
    DWORD n = 0;
    while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n) {
        if (log) log->append(buf, n);
    }
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, 300000);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    out->duration_ms = (i64)(((u64)now_ns() - t0) / 1000000ull);
    out->ok = (code == 0);
    if (log) out->log = *log;
    return out->ok;
#else
    // argv for execv (execvp does not modify its arguments).
    Vec<char*> argv;
    argv.push(const_cast<char*>(cc.c_str()));
    if (extra.size()) argv.push(const_cast<char*>(extra.c_str()));
    for (usize i = 0; i < args.size(); ++i)
        argv.push(const_cast<char*>(args[i].c_str()));
    argv.push(nullptr);

    int fds[2];
    if (pipe(fds) != 0) { if (log) *log = "pipe failed"; return false; }
    const u64 t0 = (u64)now_ns();
    pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); if (log) *log = "fork failed"; return false; }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        for (int fd = 3; fd < 64; ++fd) close(fd);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(fds[1]);
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) {
        if (log) log->append(buf, (usize)n);
    }
    close(fds[0]);
    int status = 0;
    // Bounded wait: 300 s, then SIGKILL.
    for (int i = 0; i < 3000; ++i) {
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) break;
        if (i == 2999) { kill(pid, SIGKILL); waitpid(pid, &status, 0); }
        usleep(100000);
    }
    out->duration_ms = (i64)(((u64)now_ns() - t0) / 1000000ull);
    out->ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (log) out->log = *log;
    return out->ok;
#endif
}

static Str shared_suffix(const char* work_dir, const char* module, u64 nonce) {
    Str s = work_dir;
#if defined(CG_PLATFORM_WINDOWS)
    s.append("\\", 1);
#else
    s.append("/", 1);
#endif
    s.append(module, strlen(module));
    s.append("_", 1);
    s.append_u64(nonce);
#if defined(CG_PLATFORM_WINDOWS)
    s.append(".dll", 4);
#else
    s.append(".so", 3);
#endif
    return s;
}

static Str exe_path(const char* work_dir, const char* name) {
    Str s = work_dir;
#if defined(CG_PLATFORM_WINDOWS)
    s.append("\\", 1);
    s.append(name, strlen(name));
    s.append(".exe", 4);
#else
    s.append("/", 1);
    s.append(name, strlen(name));
#endif
    return s;
}

bool Toolchain::compile_shared(const char* module, const char* source,
                               const char* work_dir, const char* include_dir,
                               u64 nonce, CompileResult* out) {
    if (!module || !source || !work_dir || !out) return false;
    Str cc, extra;
    if (!find_compiler(&cc, &extra)) { out->log = "toolchain: no compiler found"; return false; }

    Str src_path = work_dir;
#if defined(CG_PLATFORM_WINDOWS)
    src_path.append("\\", 1);
#else
    src_path.append("/", 1);
#endif
    src_path.append(module, strlen(module));
    src_path.append(".cpp", 4);
#if defined(CG_PLATFORM_WINDOWS)
    Str incflag;
    if (include_dir) { incflag = "/I"; incflag.append(include_dir, strlen(include_dir)); }
#else
    Str incflag;
    if (include_dir) { incflag = "-I"; incflag.append(include_dir, strlen(include_dir)); }
#endif

    if (!write_text_file(src_path.c_str(), source, strlen(source))) {
        out->log = "toolchain: cannot write source";
        return false;
    }
    const Str artifact = shared_suffix(work_dir, module, nonce);
#if defined(CG_PLATFORM_WINDOWS)
    Vec<Str> args;
    args.push("/LD");
    args.push("/O2");
    args.push("/std:c++20");
    args.push("/EHsc");
    args.push(incflag);
        Str fe = "/Fe";
    fe.append(artifact.c_str(), artifact.size());
    args.push(fe);
    args.push(src_path);
    return run_compiler(cc, extra, args, &out->log, artifact.c_str(), out);
#else
    Vec<Str> args;
    args.push("-std=c++20");
    args.push("-O2");
    args.push("-fPIC");
    args.push("-shared");
    args.push("-fno-rtti");

    args.push(incflag);
    args.push("-o");
    args.push(artifact);
    args.push(src_path);
    args.push("-lstdc++");
    return run_compiler(cc, extra, args, &out->log, artifact.c_str(), out);
#endif
}

bool Toolchain::compile_exe(const char* name, const char* source,
                            const char* work_dir, const char* include_dir,
                            CompileResult* out) {
    if (!name || !source || !work_dir || !out) return false;
    Str cc, extra;
    if (!find_compiler(&cc, &extra)) { out->log = "toolchain: no compiler found"; return false; }

    Str src_path = work_dir;
#if defined(CG_PLATFORM_WINDOWS)
    src_path.append("\\", 1);
#else
    src_path.append("/", 1);
#endif
    src_path.append(name, strlen(name));
    src_path.append(".cpp", 4);

#if defined(CG_PLATFORM_WINDOWS)
    Str incflag;
    if (include_dir) { incflag = "/I"; incflag.append(include_dir, strlen(include_dir)); }
#else
    Str incflag;
    if (include_dir) { incflag = "-I"; incflag.append(include_dir, strlen(include_dir)); }
#endif

    if (!write_text_file(src_path.c_str(), source, strlen(source))) {
        out->log = "toolchain: cannot write source";
        return false;
    }
    const Str artifact = exe_path(work_dir, name);
#if defined(CG_PLATFORM_WINDOWS)
    Vec<Str> args;
    args.push("/O2");
    args.push("/std:c++20");
    args.push("/EHsc");
    args.push(incflag);
        Str fe = "/Fe";
    fe.append(artifact.c_str(), artifact.size());
    args.push(fe);
    args.push(src_path);
    return run_compiler(cc, extra, args, &out->log, artifact.c_str(), out);
#else
    Vec<Str> args;
    args.push("-std=c++20");
    args.push("-O2");
    args.push("-fno-rtti");
    args.push(incflag);
    args.push("-o");
    args.push(artifact);
    args.push(src_path);
    args.push("-lpthread");
    return run_compiler(cc, extra, args, &out->log, artifact.c_str(), out);
#endif
}

} // namespace ev
} // namespace cg
