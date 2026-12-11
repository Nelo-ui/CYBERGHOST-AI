// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_hnsw.cpp
// ============================================================================
#include "me_hnsw.hpp"
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace cg {
namespace me {

static void wr32(Vec<u8>* o, u32 v)  { u8 b[4]; memcpy(b, &v, 4); o->push_bytes(b, 4); }
static void wr64(Vec<u8>* o, u64 v)  { u8 b[8]; memcpy(b, &v, 8); o->push_bytes(b, 8); }
struct Rd {
    const u8* p; usize n; usize off = 0;
    bool take(usize c, const u8** out) {
        if (off + c > n || off + c < off) return false;
        *out = p + off; off += c; return true;
    }
    bool u32_(u32* v) { const u8* q; if (!take(4, &q)) return false; memcpy(v, q, 4); return true; }
    bool u64_(u64* v) { const u8* q; if (!take(8, &q)) return false; memcpy(v, q, 8); return true; }
};

bool HnswIndex::init(u32 dim) { return init(dim, Params{}); }

bool HnswIndex::init(u32 dim, const Params& p) {
    clear();
    if (dim == 0 || dim > 4096 || p.m == 0 || p.m0 < p.m) return false;
    dim_ = dim;
    params_ = p;
    return true;
}

void HnswIndex::clear() {
    free(vectors_); free(nodes_); free(links_);
    vectors_ = nullptr; nodes_ = nullptr; links_ = nullptr;
    n_ = cap_ = 0; entry_ = kInvalidNode; top_level_ = 0;
    dim_ = 0;
}

u32 HnswIndex::sample_level() {
    // Deterministic splitmix64; level ~ floor(-ln(u) * (1/ln(m))).
    rng_state_ += 0x9e3779b97f4a7c15ull;
    u64 z = rng_state_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    const f64 u = (f64)(z >> 11) * (1.0 / 9007199254740992.0);   // [0,1)
    if (u <= 0.0) return 0;
    const f64 mL = 1.0 / log((f64)params_.m);
    i64 lvl = (i64)(-log(u) * mL);
    if (lvl < 0) lvl = 0;
    if (lvl > (i64)params_.max_level - 1) lvl = params_.max_level - 1;
    return (u32)lvl;
}

f32 HnswIndex::dist(u32 a, u32 b) const {
    const f32* va = vectors_ + (usize)a * dim_;
    const f32* vb = vectors_ + (usize)b * dim_;
    f32 s = 0;
    for (u32 i = 0; i < dim_; ++i) { const f32 d = va[i] - vb[i]; s += d * d; }
    return s;
}

f32 HnswIndex::dist_query(u32 a, const f32* q) const {
    const f32* va = vectors_ + (usize)a * dim_;
    f32 s = 0;
    for (u32 i = 0; i < dim_; ++i) { const f32 d = va[i] - q[i]; s += d * d; }
    return s;
}

void HnswIndex::search_layer(const f32* q, u32 entry, u32 ef, u32 level,
                             Vec<u32>* out_ids, Vec<f32>* out_dists,
                             u8* visited, u32 visit_epoch) const {
    out_ids->clear();
    out_dists->clear();
    if (entry == kInvalidNode || ef == 0) return;

    struct Cand { u32 id; f32 d; };
    Vec<Cand> candidates;      // frontier, kept sorted ascending by d
    Vec<Cand> results;         // ef closest so far, sorted ascending by d
    candidates.reserve(64);
    results.reserve(ef);

    auto sorted_push = [](Vec<Cand>* v, Cand c, usize limit) {
        usize lo = 0, hi = v->size();
        while (lo < hi) {
            const usize mid = (lo + hi) / 2;
            if ((*v)[mid].d < c.d) lo = mid + 1; else hi = mid;
        }
        if (lo >= limit) return;
        v->insert(lo, (Cand&&)c);
        if (v->size() > limit) v->resize(limit);
    };

    visited[entry] = (u8)visit_epoch;
    const f32 d0 = dist_query(entry, q);
    sorted_push(&candidates, {entry, d0}, (usize)-1);
    sorted_push(&results, {entry, d0}, ef);

    const usize stride = params_.m0;
    const usize lstride = (usize)params_.max_level * stride;
    while (candidates.size()) {
        const Cand c = candidates[0];
        if (results.size() >= ef && c.d > results[results.size() - 1].d) break;
        candidates.erase_swap(0);
        const u32* adj = links_ + (usize)c.id * lstride + (usize)level * stride;
        for (u32 i = 0; i < stride; ++i) {
            const u32 nb = adj[i];
            if (nb == kInvalidNode) break;
            if (visited[nb] == (u8)visit_epoch) continue;
            visited[nb] = (u8)visit_epoch;
            const f32 dn = dist_query(nb, q);
            if (results.size() < ef || dn < results[results.size() - 1].d) {
                sorted_push(&candidates, {nb, dn}, (usize)-1);
                sorted_push(&results, {nb, dn}, ef);
            }
        }
    }
    for (usize i = 0; i < results.size(); ++i) {
        out_ids->push((u32&&)results[i].id);
        out_dists->push((f32&&)results[i].d);
    }
}

void HnswIndex::greedy_descend(const f32* q, u32* cur, f32* cur_dist, u32 top_level) const {
    const usize stride = params_.m0;
    const usize lstride = (usize)params_.max_level * stride;
    for (i64 level = (i64)top_level; level >= 1; --level) {
        bool improved = true;
        while (improved) {
            improved = false;
            const u32* adj = links_ + (usize)*cur * lstride + (usize)level * stride;
            for (u32 i = 0; i < stride; ++i) {
                const u32 nb = adj[i];
                if (nb == kInvalidNode) break;
                const f32 dn = dist_query(nb, q);
                if (dn < *cur_dist) { *cur = nb; *cur_dist = dn; improved = true; }
            }
        }
    }
}

void HnswIndex::shrink_links(u32 node, u32 level, u32 max_links) {
    const usize stride = params_.m0;
    const usize base = (usize)node * params_.max_level * stride + (usize)level * stride;
    u32 kept = 0;
    for (u32 i = 0; i < stride; ++i) {
        if (links_[base + i] == kInvalidNode) break;
        if (kept < max_links) { ++kept; continue; }
        links_[base + i] = kInvalidNode;
    }
}

u32 HnswIndex::add(u64 external_id, const f32* vec) {
    if (!dim_ || !vec) return kInvalidNode;
    if (n_ == cap_) {
        const u32 next_cap = cap_ ? cap_ * 2 : 256;
        const usize lstride = (usize)params_.max_level * params_.m0;
        f32*  nv = (f32*)realloc(vectors_, (usize)next_cap * dim_ * sizeof(f32));
        Node* nn = (Node*)realloc(nodes_, (usize)next_cap * sizeof(Node));
        u32*  nl = (u32*)realloc(links_, (usize)next_cap * lstride * sizeof(u32));
        if (!nv || !nn || !nl) return kInvalidNode;
        vectors_ = nv; nodes_ = nn; links_ = nl;
        cap_ = next_cap;
    }
    const u32 id = n_;
    const u32 level = sample_level();
    memcpy(vectors_ + (usize)id * dim_, vec, dim_ * sizeof(f32));
    nodes_[id].external_id = external_id;
    nodes_[id].level = level;
    const usize lstride = (usize)params_.max_level * params_.m0;
    u32* adj = links_ + (usize)id * lstride;
    for (usize i = 0; i < lstride; ++i) adj[i] = kInvalidNode;
    ++n_;

    if (entry_ == kInvalidNode) {
        entry_ = id;
        top_level_ = level;
        return id;
    }

    u32 cur = entry_;
    f32 cur_dist = dist_query(cur, vec);
    if (level < top_level_) greedy_descend(vec, &cur, &cur_dist, top_level_);

    Vec<u32> found; Vec<f32> fd;
    found.reserve(params_.ef_construction);
    fd.reserve(params_.ef_construction);
    u8* visited = (u8*)calloc(cap_, 1);
    if (!visited) return kInvalidNode;

    const u32 top = level < top_level_ ? level : top_level_;
    u32 connect_entry = cur;
    const usize stride = params_.m0;
    for (i64 lv = (i64)top; lv >= 0; --lv) {
        search_layer(vec, connect_entry, params_.ef_construction, (u32)lv,
                     &found, &fd, visited, ++visit_clock_);
        if (found.size()) connect_entry = found[0];
        const u32 max_links = (lv == 0) ? params_.m0 : params_.m;
        for (usize i = 0; i < found.size() && i < max_links; ++i) {
            const u32 nb = found[i];
            if (nb == id) continue;
            {   // id -> nb
                u32* a = links_ + (usize)id * lstride + (usize)lv * stride;
                for (u32 s = 0; s < stride; ++s)
                    if (a[s] == kInvalidNode) { a[s] = nb; break; }
            }
            {   // nb -> id (bidirectional; evict the farthest link when full)
                u32* a = links_ + (usize)nb * lstride + (usize)lv * stride;
                bool placed = false;
                for (u32 s = 0; s < stride; ++s)
                    if (a[s] == kInvalidNode) { a[s] = id; placed = true; break; }
                if (!placed) {
                    u32 far_i = 0; f32 far_d = 0;
                    for (u32 s = 0; s < stride; ++s) {
                        const f32 d = dist(nb, a[s]);
                        if (d > far_d) { far_d = d; far_i = s; }
                    }
                    if (dist(nb, id) < far_d) a[far_i] = id;
                }
            }
        }
        shrink_links(id, (u32)lv, max_links);
        for (usize i = 0; i < found.size(); ++i) shrink_links(found[i], (u32)lv, max_links);
    }
    free(visited);

    if (level > top_level_) { top_level_ = level; entry_ = id; }
    return id;
}

usize HnswIndex::search(const f32* query, usize k, u64* out_external, f32* out_dist) const {
    if (!n_ || !query || !k) return 0;
    u32 cur = entry_;
    f32 cur_dist = dist_query(cur, query);
    greedy_descend(query, &cur, &cur_dist, top_level_);

    Vec<u32> found; Vec<f32> fd;
    u8* visited = (u8*)calloc(n_, 1);
    if (!visited) return 0;
    const u32 ef = params_.ef_search > (u32)k ? params_.ef_search : (u32)k;
    search_layer(query, cur, ef, 0, &found, &fd, visited, ++visit_clock_);
    free(visited);
    const usize out = found.size() < k ? found.size() : k;
    for (usize i = 0; i < out; ++i) {
        out_external[i] = nodes_[found[i]].external_id;
        out_dist[i] = fd[i];
    }
    return out;
}

bool HnswIndex::serialize(Vec<u8>* out) const {
    if (!dim_) return false;
    out->clear();
    const u64 magic = 0x48535731ull;   // "HSW1"
    wr64(out, magic);
    wr32(out, dim_);
    wr32(out, n_);
    wr32(out, entry_);
    wr32(out, top_level_);
    wr32(out, params_.m);
    wr32(out, params_.m0);
    wr32(out, params_.ef_construction);
    wr32(out, params_.ef_search);
    wr32(out, params_.max_level);
    wr64(out, rng_state_);
    const usize vbytes = (usize)n_ * dim_ * sizeof(f32);
    if (vbytes) out->push_bytes(vectors_, vbytes);
    for (u32 i = 0; i < n_; ++i) {
        wr64(out, nodes_[i].external_id);
        wr32(out, nodes_[i].level);
    }
    const usize lbytes = (usize)n_ * params_.max_level * params_.m0 * sizeof(u32);
    if (lbytes) out->push_bytes(links_, lbytes);
    return true;
}

bool HnswIndex::deserialize(const u8* data, usize len) {
    Rd r{data, len};
    u64 magic = 0;
    u32 dim = 0, n = 0, entry = 0, top = 0;
    if (!r.u64_(&magic) || magic != 0x48535731ull) return false;
    if (!r.u32_(&dim) || !r.u32_(&n) || !r.u32_(&entry) || !r.u32_(&top)) return false;
    Params p;
    if (!r.u32_(&p.m) || !r.u32_(&p.m0) || !r.u32_(&p.ef_construction) ||
        !r.u32_(&p.ef_search) || !r.u32_(&p.max_level)) return false;
    u64 rng = 0;
    if (!r.u64_(&rng)) return false;
    if (dim == 0 || dim > 4096 || n > (1u << 24) || p.m == 0 || p.m0 < p.m) return false;

    clear();
    dim_ = dim; params_ = p; entry_ = entry; top_level_ = top; rng_state_ = rng;
    cap_ = n ? n : 1;
    vectors_ = (f32*)malloc((usize)cap_ * dim * sizeof(f32));
    nodes_ = (Node*)malloc((usize)cap_ * sizeof(Node));
    links_ = (u32*)malloc((usize)cap_ * params_.max_level * params_.m0 * sizeof(u32));
    if (!vectors_ || !nodes_ || !links_) { clear(); return false; }

    const u8* q = nullptr;
    const usize vbytes = (usize)n * dim * sizeof(f32);
    if (vbytes && !r.take(vbytes, &q)) { clear(); return false; }
    if (vbytes) memcpy(vectors_, q, vbytes);
    for (u32 i = 0; i < n; ++i) {
        if (!r.u64_(&nodes_[i].external_id) || !r.u32_(&nodes_[i].level)) { clear(); return false; }
    }
    const usize lbytes = (usize)n * params_.max_level * params_.m0 * sizeof(u32);
    if (lbytes && !r.take(lbytes, &q)) { clear(); return false; }
    if (lbytes) memcpy(links_, q, lbytes);
    n_ = n;
    return true;
}

} // namespace me
} // namespace cg
