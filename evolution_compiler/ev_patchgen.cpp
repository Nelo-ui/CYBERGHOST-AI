// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_patchgen.cpp
// ============================================================================
#include "ev_patchgen.hpp"
#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include <cstring>
#include <cstdio>

namespace cg {
namespace ev {

bool SourceRegistry::set_source(const char* module, const char* code) {
    return set_source(module, Str(code));
}

bool SourceRegistry::set_source(const char* module, const Str& code) {
    if (!module || code.empty()) return false;
    for (usize i = 0; i < entries_.size(); ++i) {
        if (entries_[i].name == module) {
            entries_[i].code = code;
            entries_[i].version += 1;
            sha256(code.data(), code.size(), entries_[i].hash);
            return true;
        }
    }
    SourceEntry e;
    e.name = module;
    e.code = code;
    e.version = 1;
    sha256(code.data(), code.size(), e.hash);
    entries_.push((SourceEntry&&)e);
    return true;
}

const SourceEntry* SourceRegistry::entry(const char* module) const {
    if (!module) return nullptr;
    for (usize i = 0; i < entries_.size(); ++i)
        if (entries_[i].name == module) return &entries_[i];
    return nullptr;
}

const Str* SourceRegistry::source(const char* module) const {
    const SourceEntry* e = entry(module);
    return e ? &e->code : nullptr;
}

u32 SourceRegistry::version_of(const char* module) const {
    const SourceEntry* e = entry(module);
    return e ? e->version : 0;
}

bool SourceRegistry::hash_of(const char* module, u8 out[32]) const {
    const SourceEntry* e = entry(module);
    if (!e) return false;
    memcpy(out, e->hash, 32);
    return true;
}

bool SourceRegistry::make_replace_proposal(const char* module, const char* new_code,
                                           const char* impact, u64 nonce,
                                           EvolutionProposal* out, Str* err) const {
    const SourceEntry* e = entry(module);
    if (!e) { if (err) *err = "patchgen: unknown module"; return false; }
    if (!new_code || !strlen(new_code)) { if (err) *err = "patchgen: empty source"; return false; }

    out->nonce = nonce;
    out->epoch = CG_ABI_EPOCH;
    out->target = module;
    out->op = "replace_source";
    out->source = new_code;
    out->impact = impact ? impact : "";
    out->benchmark.type = Json::Type::Obj;
    // Measured metrics are attached by the sandbox before signing; the
    // policy requires the object to exist, so seed it with registry facts.
    Json& vnew = out->benchmark.set("new_sha256");
    vnew.type = Json::Type::Str;
    char hex[65];
    sha256_hex(new_code, strlen(new_code), hex);
    vnew.str = hex;
    Json& vold = out->benchmark.set("old_sha256");
    vold.type = Json::Type::Str;
    char hexold[65];
    for (int i = 0; i < 32; ++i) snprintf(hexold + i * 2, 3, "%02x", e->hash[i]);
    vold.str = hexold;
    Json& vver = out->benchmark.set("old_version");
    vver.type = Json::Type::Num;
    vver.number = (double)e->version;
    return true;
}

} // namespace ev
} // namespace cg
