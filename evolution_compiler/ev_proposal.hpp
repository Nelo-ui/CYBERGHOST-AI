// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_proposal.hpp
//  Evolution Proposal Bundle: the canonical, signable description of any
//  self-modification (source replacement, tool creation, weight mutation).
//
//  Canonical payload (exactly what the Owner signs and the Gatekeeper
//  verifies): a JSON object with fields in fixed order --
//    { "v":1, "nonce":u64, "epoch":u32, "target":str, "op":str,
//      "source":str, "impact":str, "benchmark":obj }
//  The bundle hash is SHA-256(domain || nonce || epoch || payload).
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"
#include "../kernel/cg_json.hpp"

namespace cg {
namespace ev {

struct EvolutionProposal {
    u64 nonce = 0;
    u32 epoch = 0;
    Str target;        // module identifier, e.g. "tensor_engine/te_matmul"
    Str op;            // "replace_source" | "add_tool" | "mutate_weights"
    Str source;        // full new source text for `target`
    Str impact;        // impact analysis text (scope, blast radius, revert plan)
    Json benchmark;    // measured metrics (must be an object for the policy)
};

// Serializes the proposal to its canonical payload bytes.
bool build_payload(const EvolutionProposal& p, Vec<u8>* payload_out);

// Parses and re-serializes to verify canonicality; fills `out` on success.
bool parse_payload(const u8* data, usize len, EvolutionProposal* out, Str* err);

// SHA-256 over the bundle (hash the payload bytes; the Gatekeeper binds the
// confirmation token to this value).
void bundle_hash(const Vec<u8>& payload, u8 out_hash[32]);

} // namespace ev
} // namespace cg
