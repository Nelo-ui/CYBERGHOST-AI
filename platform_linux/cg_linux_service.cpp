// ============================================================================
//  CYBERGHOST AI -- platform_linux/cg_linux_service.cpp
// ============================================================================
#include "cg_linux_service.hpp"
#include "../kernel/cg_log.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>

namespace cg {
namespace platform {

static volatile sig_atomic_t g_stop = 0;

extern "C" void cg_linux_term_handler(int) {
    g_stop = 1;
}

void install_termination_handlers() {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = cg_linux_term_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);
}

bool stop_requested() {
    return g_stop != 0;
}

bool daemonize(Str* err) {
    pid_t pid = fork();
    if (pid < 0) {
        if (err) err->append("fork failed");
        return false;
    }
    if (pid > 0) {
        // Parent: the detached child continues; parent leaves quietly.
        _exit(0);
    }
    if (setsid() < 0) {
        if (err) err->append("setsid failed");
        return false;
    }
    // Second fork: the session leader exits so the daemon can never regain
    // a controlling terminal.
    pid = fork();
    if (pid < 0) {
        if (err) err->append("second fork failed");
        return false;
    }
    if (pid > 0) _exit(0);

    umask(027);
    if (chdir("/") != 0) {
        if (err) err->append("chdir / failed");
        return false;
    }
    const int fd = open("/dev/null", O_RDWR);
    if (fd < 0) {
        if (err) err->append("cannot open /dev/null");
        return false;
    }
    dup2(fd, STDIN_FILENO);
    dup2(fd, STDOUT_FILENO);
    dup2(fd, STDERR_FILENO);
    if (fd > STDERR_FILENO) close(fd);

    // Re-apply handler dispositions after the forks; SIGPIPE must stay
    // ignored for the journal/IPC paths.
    install_termination_handlers();
    CG_LOG_INFO("PLATFORM", "daemonized (pid %d)", (int)getpid());
    return true;
}

} // namespace platform
} // namespace cg
