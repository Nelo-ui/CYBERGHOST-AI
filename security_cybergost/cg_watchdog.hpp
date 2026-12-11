// ============================================================================
//  CYBERGHOST AI -- security_cybergost/cg_watchdog.hpp
//  Process/hardware watchdog with automatic rollback to the last signed-good
//  mutation. Survives SIGSEGV/SIGBUS/SIGFPE/SIGABRT (POSIX) and access
//  violations (Windows SEH/vectored exceptions).
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"
#include "../kernel/cg_sha256.hpp"
#include "../kernel/cg_base.hpp"

namespace cg {
namespace watchdog {

enum class EntryState : u32 {
    Candidate = 0,   // loaded, under probation
    Good      = 1,   // survived the probation window; rollback target
    Retired   = 2,   // rolled back after a crash or degradation
};

struct JournalRecord {
    u8  magic[8];        // "CGWDJB01"
    u32 version;         // 1
    u32 state;           // EntryState
    u64 nonce;           // proposal nonce that produced this module
    u64 applied_ns;      // monotonic timestamp of hot-swap
    u32 abi_epoch;
    u32 crash_count;     // crashes while this record was active
    u8  module_hash[32]; // SHA-256 of the .so/.dll payload
    char module_path[256];
    char previous_path[256];
};

// Install handlers, open the journal, and start the heartbeat monitor thread.
bool init(const char* state_dir);

// Stop the monitor thread and flush the journal.
void shutdown();

// Called right after a successful hot-swap. Marks the new module as the
// active Candidate and remembers the previous Good module for rollback.
bool mark_swapped(const char* module_path, const u8 module_hash[32],
                  u64 proposal_nonce);

// Promote the active Candidate to Good (called after the probation window).
bool promote_candidate();

// Retrieve the last Good module path (empty string when none exists).
bool last_good(char* out_path, usize out_len);

// Current active record (Candidate or Good); false when no module was ever
// hot-swapped in this state dir. Returns the path and the proposal nonce.
bool active_module(char* out_path, usize out_len, u64* nonce_out);

// Force rollback: active Candidate is retired, previous Good is restored.
// Returns the path to reload. Returns false when there is nothing to roll
// back to (engine continues on the immutable core only).
bool rollback(char* out_path, usize out_len);

// Crash telemetry for the Evolution analyzer.
u32 total_crashes();

// Heartbeat: worker threads call this every loop; a missed deadline on any
// registered slot triggers the degradation rollback path.
void heartbeat(u32 slot);
void register_slot(u32 slot, i64 deadline_ns);

} // namespace watchdog
} // namespace cg
