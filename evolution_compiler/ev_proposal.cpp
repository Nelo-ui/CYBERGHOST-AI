// ============================================================================
//  CYBERGHOST AI -- evolution_compiler/ev_proposal.cpp
// ============================================================================
#include "ev_proposal.hpp"
#include "../kernel/cg_sha256.hpp"
#include <cstring>

namespace cg {
namespace ev {

// Deep clone (Json holds move-only containers).
static Json json_clone(const Json& src) {
    Json j;
    j.type = src.type;
    j.boolean = src.boolean;
    j.number = src.number;
    j.str = src.str;
    for (usize i = 0; i < src.arr.size(); ++i)
        j.arr.push(json_clone(src.arr[i]));
    for (usize i = 0; i < src.keys.size(); ++i)
        j.keys.push(src.keys[i]);
    for (usize i = 0; i < src.vals.size(); ++i)
        j.vals.push(json_clone(src.vals[i]));
    return j;
}

static Json to_json(const EvolutionProposal& p) {
    Json j;
    j.type = Json::Type::Obj;
    j.set("v").type = Json::Type::Num;
    j.set("v").number = 1.0;
    j.set("nonce").type = Json::Type::Num;
    j.set("nonce").number = (double)p.nonce;
    j.set("epoch").type = Json::Type::Num;
    j.set("epoch").number = (double)p.epoch;
    j.set("target").type = Json::Type::Str;
    j.set("target").str = p.target;
    j.set("op").type = Json::Type::Str;
    j.set("op").str = p.op;
    j.set("source").type = Json::Type::Str;
    j.set("source").str = p.source;
    j.set("impact").type = Json::Type::Str;
    j.set("impact").str = p.impact;
    j.set("benchmark") = json_clone(p.benchmark);
    return j;
}

static bool from_json(const Json& j, EvolutionProposal* out, Str* err) {
    if (!j.is_obj()) { if (err) *err = "proposal: not an object"; return false; }
    const Json* v = j.get("v");
    const Json* nonce = j.get("nonce");
    const Json* epoch = j.get("epoch");
    const Json* target = j.get("target");
    const Json* op = j.get("op");
    const Json* source = j.get("source");
    const Json* impact = j.get("impact");
    const Json* bench = j.get("benchmark");
    if (!v || !v->is_num() || v->number != 1.0) { if (err) *err = "proposal: bad version"; return false; }
    if (!nonce || !nonce->is_num() || nonce->number < 0.0) { if (err) *err = "proposal: bad nonce"; return false; }
    if (!epoch || !epoch->is_num()) { if (err) *err = "proposal: bad epoch"; return false; }
    if (!target || !target->is_str() || target->str.empty()) { if (err) *err = "proposal: bad target"; return false; }
    if (!op || !op->is_str() || op->str.empty()) { if (err) *err = "proposal: bad op"; return false; }
    if (!source || !source->is_str()) { if (err) *err = "proposal: bad source"; return false; }
    if (!impact || !impact->is_str()) { if (err) *err = "proposal: bad impact"; return false; }
    if (!bench || !bench->is_obj()) { if (err) *err = "proposal: benchmark must be an object"; return false; }
    out->nonce = (u64)nonce->number;
    out->epoch = (u32)epoch->number;
    out->target = target->str;
    out->op = op->str;
    out->source = source->str;
    out->impact = impact->str;
    out->benchmark = json_clone(*bench);
    return true;
}

bool build_payload(const EvolutionProposal& p, Vec<u8>* payload_out) {
    const Str s = to_json(p).dump(0);
    payload_out->clear();
    payload_out->push_bytes(s.data(), s.size());
    return true;
}

bool parse_payload(const u8* data, usize len, EvolutionProposal* out, Str* err) {
    Str text;
    text.assign((const char*)data, len);
    Json j;
    if (!json_parse(text.c_str(), len, &j, err)) {
        if (err && err->empty()) *err = "proposal: json parse failure";
        return false;
    }
    if (!from_json(j, out, err)) return false;
    // Canonicality check: re-serialize and require identical bytes.
    Vec<u8> canon;
    build_payload(*out, &canon);
    if (canon.size() != len || memcmp(canon.data(), data, len) != 0) {
        if (err) *err = "proposal: payload is not canonical";
        return false;
    }
    return true;
}

void bundle_hash(const Vec<u8>& payload, u8 out_hash[32]) {
    sha256(payload.data(), payload.size(), out_hash);
}

} // namespace ev
} // namespace cg
