// ============================================================================
//  CYBERGOST AI -- kernel/cg_base.cpp
//  Global memory telemetry (consumed by the Watchdog and Evolution metrics).
// ============================================================================
#include "cg_alloc.hpp"
#include <atomic>

namespace cg {

static std::atomic<i64> g_resident_bytes{0};

void mem_track_add(i64 delta) {
    g_resident_bytes.fetch_add(delta, std::memory_order_relaxed);
}

i64 mem_track_get() {
    return g_resident_bytes.load(std::memory_order_relaxed);
}

} // namespace cg
