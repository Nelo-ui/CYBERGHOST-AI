// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_patchgen.hpp
//  Embedded source registry and patch generation. The engine keeps its own
//  module sources in memory (seeded at boot from the embedded manifest);
//  every mutation produces an EvolutionProposal whose `source` field is the
//  full new text for the target module. Old/new hashes give the audit trail
//  and the rollback target.
// ============================================================================
#pragma once
#include "ev_proposal.hpp"
#include "../kernel/cg_sha256.hpp"

namespace cg {
namespace ev {

struct SourceEntry {
    Str  name;         // module id, e.g. "tensor_engine/te_matmul"
    Str  code;         // current source text
    u32  version = 1;  // bumped on every applied mutation
    u8   hash[32];     // SHA-256 of `code`
};

class SourceRegistry {
public:
    // Registers (or overwrites) the source of `module`; version resets to 1
    // on first registration and bumps on overwrite.
    bool set_source(const char* module, const char* code);
    bool set_source(const char* module, const Str& code);

    const Str* source(const char* module) const;
    u32  version_of(const char* module) const;
    bool hash_of(const char* module, u8 out[32]) const;
    const SourceEntry* entry(const char* module) const;
    const SourceEntry* entry_at(usize index) const {
        return index < entries_.size() ? &entries_[index] : nullptr;
    }
    usize size() const { return entries_.size(); }

    // Produces a "replace_source" proposal. The proposal embeds the full new
    // source; `impact` is stored verbatim for the Gatekeeper policy check.
    bool make_replace_proposal(const char* module, const char* new_code,
                               const char* impact, u64 nonce,
                               EvolutionProposal* out, Str* err) const;

private:
    Vec<SourceEntry> entries_;
};

} // namespace ev
} // namespace cg
