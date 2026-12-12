// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_kgraph.cpp
// ============================================================================
#include "me_kgraph.hpp"
#include <cstring>
#include <cstdlib>

namespace cg {
namespace me {

static void wr32(Vec<u8>* o, u32 v)  { u8 b[4]; memcpy(b, &v, 4); o->push_bytes(b, 4); }
static void wr64(Vec<u8>* o, u64 v)  { u8 b[8]; memcpy(b, &v, 8); o->push_bytes(b, 8); }
static void wrf32(Vec<u8>* o, f32 v) { u8 b[4]; memcpy(b, &v, 4); o->push_bytes(b, 4); }
static void wrstr(Vec<u8>* o, const Str& s) {
    wr64(o, (u64)s.size());
    if (s.size()) o->push_bytes(s.data(), s.size());
}
struct Rd {
    const u8* p; usize n; usize off = 0;
    bool take(usize c, const u8** out) {
        if (off + c > n || off + c < off) return false;
        *out = p + off; off += c; return true;
    }
    bool u32_(u32* v) { const u8* q; if (!take(4, &q)) return false; memcpy(v, q, 4); return true; }
    bool u64_(u64* v) { const u8* q; if (!take(8, &q)) return false; memcpy(v, q, 8); return true; }
    bool f32_(f32* v) { const u8* q; if (!take(4, &q)) return false; memcpy(v, q, 4); return true; }
    bool str_(Str* s) {
        u64 len = 0;
        if (!u64_(&len) || len > (1ull << 24)) return false;
        const u8* q;
        if (!take((usize)len, &q)) return false;
        s->assign((const char*)q, (usize)len);
        return true;
    }
    bool blob_(Vec<u8>* b, u64 count) {
        if (count > (1ull << 28)) return false;
        b->clear();
        const u8* q;
        if (count && !take((usize)count, &q)) return false;
        b->push_bytes(q, (usize)count);
        return true;
    }
};

void KnowledgeGraph::clear() {
    nodes_.clear();
    edges_.clear();
    id_to_idx_.clear();
    name_to_idx_.clear();
    out_adj_.clear();
    emb_dim_ = 0;
}

bool KnowledgeGraph::upsert_node(u64 id, u32 kind, const char* name,
                                 const f32* emb, u32 emb_dim,
                                 const void* props, usize props_len) {
    if (!id || !name) return false;
    if (emb_dim && !emb) return false;
    if (nodes_.size() && emb_dim_ != 0 && emb_dim != 0 && emb_dim != emb_dim_) return false;

    u32 idx;
    bool inserted = false;
    u32& slot = id_to_idx_.get_or_insert(id, &inserted);
    if (inserted) {
        idx = (u32)nodes_.size();
        KgNode& nd = nodes_.emplace();
        nd.id = id;
        nd.name.assign(name, strlen(name));
        nd.name_hash = fnv1a64_str(name);
        nd.kind = kind;
        nd.emb_dim = emb_dim;
        if (emb_dim) {
            nd.embedding.resize(emb_dim);
            memcpy(nd.embedding.data(), emb, emb_dim * sizeof(f32));
        }
        if (props && props_len) {
            nd.props.push_bytes(props, props_len);
        }
        slot = idx;
        u32& nslot = name_to_idx_.get_or_insert(nd.name_hash, &inserted);
        nslot = idx;
    } else {
        idx = slot;
        KgNode& nd = nodes_[idx];
        nd.kind = kind;
        nd.name.clear();
        nd.name.assign(name, strlen(name));
        nd.name_hash = fnv1a64_str(name);
        if (emb_dim == 0 && emb_dim_ != 0) {
            // keep existing embedding
        } else if (emb_dim) {
            if (emb_dim_ == 0) emb_dim_ = emb_dim;
            nd.emb_dim = emb_dim;
            nd.embedding.clear();
            nd.embedding.resize(emb_dim);
            memcpy(nd.embedding.data(), emb, emb_dim * sizeof(f32));
        }
        nd.props.clear();
        if (props && props_len) nd.props.push_bytes(props, props_len);
        u32& nslot = name_to_idx_.get_or_insert(nd.name_hash, &inserted);
        nslot = idx;
    }
    if (emb_dim && emb_dim_ == 0) emb_dim_ = emb_dim;
    return true;
}

bool KnowledgeGraph::add_edge(u64 src, u64 dst, u64 rel, f32 weight) {
    if (!src || !dst) return false;
    if (!id_to_idx_.find(src) || !id_to_idx_.find(dst)) return false;
    KgEdge e;
    e.src = src; e.dst = dst; e.rel = rel; e.weight = weight;
    const u32 ei = (u32)edges_.size();
    edges_.push((KgEdge&&)e);
    bool inserted = false;
    Vec<u32>& adj = out_adj_.get_or_insert(src, &inserted);
    adj.push(ei);
    return true;
}

const KgNode* KnowledgeGraph::node(u64 id) const {
    const u32* idx = id_to_idx_.find(id);
    return idx ? &nodes_[*idx] : nullptr;
}

const KgNode* KnowledgeGraph::node_by_name(const char* name) const {
    if (!name) return nullptr;
    const u32* idx = name_to_idx_.find(fnv1a64_str(name));
    return idx ? &nodes_[*idx] : nullptr;
}

usize KnowledgeGraph::edges_from(u64 id, Vec<const KgEdge*>* out, u64 rel_filter) const {
    out->clear();
    const Vec<u32>* adj = out_adj_.find(id);
    if (!adj) return 0;
    for (usize i = 0; i < adj->size(); ++i) {
        const KgEdge& e = edges_[(*adj)[i]];
        if (rel_filter && e.rel != rel_filter) continue;
        out->push(&e);
    }
    return out->size();
}

usize KnowledgeGraph::neighbor_ids(u64 id, Vec<u64>* out, u64 rel_filter) const {
    out->clear();
    const Vec<u32>* adj = out_adj_.find(id);
    if (!adj) return 0;
    for (usize i = 0; i < adj->size(); ++i) {
        const KgEdge& e = edges_[(*adj)[i]];
        if (rel_filter && e.rel != rel_filter) continue;
        out->push(e.dst);
    }
    return out->size();
}

bool KnowledgeGraph::serialize(Vec<u8>* out) const {
    out->clear();
    const u64 magic = 0x4b475231ull;   // "KGR1"
    wr64(out, magic);
    wr32(out, emb_dim_);
    wr32(out, (u32)nodes_.size());
    wr32(out, (u32)edges_.size());
    for (usize i = 0; i < nodes_.size(); ++i) {
        const KgNode& nd = nodes_[i];
        wr64(out, nd.id);
        wr64(out, nd.name_hash);
        wr32(out, nd.kind);
        wr32(out, nd.emb_dim);
        wrstr(out, nd.name);
        if (nd.emb_dim) out->push_bytes(nd.embedding.data(), nd.emb_dim * sizeof(f32));
        wr64(out, (u64)nd.props.size());
        if (nd.props.size()) out->push_bytes(nd.props.data(), nd.props.size());
    }
    for (usize i = 0; i < edges_.size(); ++i) {
        const KgEdge& e = edges_[i];
        wr64(out, e.src);
        wr64(out, e.dst);
        wr64(out, e.rel);
        wrf32(out, e.weight);
    }
    return true;
}

bool KnowledgeGraph::deserialize(const u8* data, usize len) {
    Rd r{data, len};
    u64 magic = 0;
    u32 emb_dim = 0, nn = 0, ne = 0;
    if (!r.u64_(&magic) || magic != 0x4b475231ull) return false;
    if (!r.u32_(&emb_dim) || !r.u32_(&nn) || !r.u32_(&ne)) return false;
    if (nn > (1u << 24) || ne > (1u << 26)) return false;

    clear();
    emb_dim_ = emb_dim;
    for (u32 i = 0; i < nn; ++i) {
        u64 id = 0, name_hash = 0;
        u32 kind = 0, ndim = 0;
        Str name;
        if (!r.u64_(&id) || !r.u64_(&name_hash) || !r.u32_(&kind) || !r.u32_(&ndim) ||
            !r.str_(&name)) { clear(); return false; }
        if (id == 0 || (ndim && ndim != emb_dim)) { clear(); return false; }
        KgNode& nd = nodes_.emplace();
        nd.id = id; nd.name_hash = name_hash; nd.kind = kind;
        nd.emb_dim = ndim;
        nd.name = (Str&&)name;
        if (ndim) {
            nd.embedding.resize(ndim);
            const u8* q = nullptr;
            if (!r.take((usize)ndim * sizeof(f32), &q)) { clear(); return false; }
            memcpy(nd.embedding.data(), q, (usize)ndim * sizeof(f32));
        }
        u64 plen = 0;
        if (!r.u64_(&plen) || !r.blob_(&nd.props, plen)) { clear(); return false; }
        bool inserted = false;
        id_to_idx_.get_or_insert(id, &inserted) = i;
        name_to_idx_.get_or_insert(name_hash, &inserted) = i;
    }
    for (u32 i = 0; i < ne; ++i) {
        u64 src = 0, dst = 0, rel = 0;
        f32 w = 0;
        if (!r.u64_(&src) || !r.u64_(&dst) || !r.u64_(&rel) || !r.f32_(&w)) { clear(); return false; }
        if (!id_to_idx_.find(src) || !id_to_idx_.find(dst)) { clear(); return false; }
        KgEdge e;
        e.src = src; e.dst = dst; e.rel = rel; e.weight = w;
        const u32 ei = (u32)edges_.size();
        edges_.push((KgEdge&&)e);
        out_adj_.get_or_insert(src, nullptr).push(ei);
    }
    return true;
}

} // namespace me
} // namespace cg
