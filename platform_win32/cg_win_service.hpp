// ============================================================================
//  CYBERGHOST AI -- platform_win32/cg_win_service.hpp
//  Native Windows service shell for the sovereign host. Pure Win32 API
//  (windows.h), zero dependencies. Same interface as the Linux service shell
//  (platform_linux/cg_linux_service.hpp) so apps/cg_main.cpp runs unchanged
//  on both operating systems.
//
//  NOTA (pt-PT): o modo daemon liberta a consola (FreeConsole) e corre o
//  ciclo de supervisao sem stdin. O watchdog usa SEH/vectored exception
//  handlers para capturar access violations e fazer rollback automatico.
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace platform {

// Detaches the console window (daemon mode). Returns true on Windows.
bool daemonize(Str* err);

// Installs console control handlers: CTRL_C_EVENT, CTRL_BREAK_EVENT and
// console close map to a clean stop request.
void install_termination_handlers();

// True after a stop request (Ctrl+C, console close, shutdown).
bool stop_requested();

} // namespace platform
} // namespace cg
