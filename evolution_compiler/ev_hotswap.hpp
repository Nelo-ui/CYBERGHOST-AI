// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_hotswap.hpp
//  Live function-pointer hot-swap of validated modules. The active module
//  table is swapped atomically only after:
//    1. Gatekeeper decision == Approved (verified by the caller),
//    2. sandbox validation passed (caller),
//    3. ABI epoch matches CG_ABI_EPOCH (checked here at load time).
//  The previous module stays mapped (grace list) so in-flight calls on other
//  threads never touch freed code; retired libraries are released on shutdown.
//  Every swap is journaled through the Watchdog for automatic rollback.
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"
#include "../kernel/cg_sha256.hpp"
#include "ev_abi.hpp"

namespace cg {
namespace ev {

class HotSwapper {
public:
    HotSwapper() = default;
    ~HotSwapper() { shutdown(); }
    HotSwapper(const HotSwapper&) = delete;
    HotSwapper& operator=(const HotSwapper&) = delete;

    // Loads `lib_path`, resolves the module table and checks the ABI epoch.
    // On success the module becomes the candidate (not yet active).
    bool load_candidate(const char* lib_path, u64 proposal_nonce, Str* err);

    // Atomically promotes the candidate to active and journals the swap with
    // the Watchdog (Candidate state, rollback pointer = previous active).
    bool promote_candidate();

    // Re-activates the last Good module recorded by the Watchdog journal.
    bool rollback(Str* err);

    const cg_module_v1* active() const { return active_; }
    const char* active_path() const { return active_path_.c_str(); }
    bool has_candidate() const { return candidate_ != nullptr; }
    u64  candidate_nonce() const { return candidate_nonce_; }

    // Releases candidate + grace-list handles (never the active module
    // unless `full`).
    void shutdown(bool full = false);

private:
    bool open_library(const char* path, uptr* handle_out, cg_module_table_fn* fn_out, Str* err);

    cg_module_v1* candidate_ = nullptr;
    u64  candidate_nonce_ = 0;
    Str  candidate_path_;
    u8   candidate_hash_[32] = {};

    cg_module_v1* active_ = nullptr;
    Str  active_path_;

    // Grace list: handles of replaced libraries kept mapped until shutdown.
    struct Retired {
        uptr handle = 0;
        Str  path;
    };
    Vec<Retired> retired_;
};

} // namespace ev
} // namespace cg
