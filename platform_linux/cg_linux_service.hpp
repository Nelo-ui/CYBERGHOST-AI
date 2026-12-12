// ============================================================================
//  CYBERGOST AI -- platform_linux/cg_linux_service.hpp
//  Native Linux service shell for the sovereign host. Zero dependencies:
//  fork/setsid/signals from POSIX. The supervisor process can run as a
//  detached daemon (or a systemd-style service in foreground mode) while the
//  Watchdog keeps its rollback authority over every hot-swapped module.
//
//  NOTA (pt-PT): O daemon corre no mesmo UID do operador. Nao correr como
//  root: o Gatekeeper nao precisa de privilegios e o historico de evolucao
//  deve ficar protegido por permissoes de ficheiro (0700 no state dir).
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace platform {

// Detach from the controlling terminal: fork, setsid, fork again, chdir("/"),
// umask(027), reopen stdin/stdout/stderr on /dev/null (log file optional).
// In the parent this exits the process; the child returns true.
bool daemonize(Str* err);

// Fork-safe daemonization that keeps stdin/stdout attached (foreground
// service mode, e.g. under systemd/s6): only resets signal dispositions.
void install_termination_handlers();

// True after SIGTERM/SIGINT was received. The supervisor loop checks this
// every iteration and shuts down cleanly (journal flush, library release).
bool stop_requested();

} // namespace platform
} // namespace cg
