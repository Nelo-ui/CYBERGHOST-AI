// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_abi.hpp
//  The C ABI contract every hot-swappable module must export. Modules are
//  compiled to .so/.dll by the Evolution toolchain and validated in the
//  sandbox before the Gatekeeper-approved hot-swap installs them.
//
//  NOTA CRITICA (pt-PT): o campo abi_epoch e verificado em tempo de carga.
//  Um modulo com epoch != CG_ABI_EPOCH e rejeitado antes de qualquer chamada.
// ============================================================================
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "../kernel/cg_abi_epoch.hpp"

#define CG_EV_ABI_SYMBOL "cg_module_v1_table"

typedef struct cg_module_v1 {
    uint32_t    abi_epoch;      // must equal CG_ABI_EPOCH at load time
    const char* module_name;    // stable module identifier
    const char* module_version; // module-local semver string
    // Returns 0 on success. `config_json` may be null.
    int32_t (*init)(const char* config_json);
    // One unit of work. Returns 0 on success; out_len receives bytes written.
    int32_t (*run)(const void* in, size_t in_len, void* out, size_t out_cap, size_t* out_len);
    // Executes `iterations` internal work units; returns nanoseconds per
    // iteration (used by the Evolution analyzer and the Watchdog budget).
    double (*bench)(uint32_t iterations);
    void (*shutdown)(void);
    void (*reserved)(void);
} cg_module_v1;

// Modules define:  extern "C" const cg_module_v1* cg_module_v1_table(void);
// and the symbol is resolved with dlsym/GetProcAddress.
typedef const cg_module_v1* (*cg_module_table_fn)(void);

namespace cg {
namespace ev {

// Fills `t` with a compliant table template (used by generated module
// sources and by the sandbox validator for signature checking).
void abi_template(cg_module_v1* t);

} // namespace ev
} // namespace cg
