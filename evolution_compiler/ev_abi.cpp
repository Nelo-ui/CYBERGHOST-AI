// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_abi.cpp
// ============================================================================
#include "ev_abi.hpp"
#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include <cstring>

namespace cg {
namespace ev {

void abi_template(cg_module_v1* t) {
    if (!t) return;
    memset(t, 0, sizeof(*t));
    t->abi_epoch = CG_ABI_EPOCH;
    t->module_name = "";
    t->module_version = "0.0.0";
}

} // namespace ev
} // namespace cg
