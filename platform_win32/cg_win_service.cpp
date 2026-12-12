// ============================================================================
//  CYBERGHOST AI -- platform_win32/cg_win_service.cpp
// ============================================================================
#include "cg_win_service.hpp"
#include "../kernel/cg_log.hpp"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace cg {
namespace platform {

static volatile LONG g_stop = 0;

static BOOL WINAPI console_ctrl_handler(DWORD type) {
    switch (type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            InterlockedExchange(&g_stop, 1);
            return TRUE;          // handle it; the supervisor loop exits clean
        default:
            return FALSE;
    }
}

void install_termination_handlers() {
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
}

bool stop_requested() {
    return InterlockedCompareExchange(&g_stop, 0, 0) != 0;
}

bool daemonize(Str* err) {
    // No fork on Windows: detach the console and keep running. The
    // supervision loop continues without stdin; logs go to the log file.
    if (!FreeConsole()) {
        // Already detached (e.g. started by the Task Scheduler) -- fine.
        const DWORD e = GetLastError();
        if (e != ERROR_INVALID_PARAMETER && e != ERROR_ACCESS_DENIED) {
            if (err) err->append("FreeConsole failed");
            return false;
        }
    }
    install_termination_handlers();
    CG_LOG_INFO("PLATFORM", "daemon mode active (console detached)");
    return true;
}

} // namespace platform
} // namespace cg
