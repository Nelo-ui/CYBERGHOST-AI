// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_hnsw.hpp
//  Native HNSW approximate nearest-neighbour index over dense f32 vectors.
//  Hierarchical greedy descent with ef-bounded best-first search per layer,
//  L2-squared distance. Serializes to a flat binary blob (persisted through
//  the MemoryStore). Zero dependencies.
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace me {

class HnswIndex {
public:
    struct Params {
        u32 m = 8;               // max links per node, upper layers
        u32 m0 = 16;             // max links per node, layer 0
        u32 ef_construction = 64;
        u32 ef_search = 48;
        u32 max_level = 16;
    };

    HnswIndex() = default;
    ~HnswIndex() { clear(); }
    HnswIndex(const HnswIndex&) = delete;
    HnswIndex& operator=(const HnswIndex&) = delete;

    // Resets the index. `dim` vectors; external ids are caller-chosen u64s.
    bool init(u32 dim);
    bool init(u32 dim, const Params& p);
    void clear();

    // Adds a vector. Returns the internal node id (== slot index), or
    // kInvalidNode on failure. `external_id` is returned by search().
    u32 add(u64 external_id, const f32* vec);

    // k approximate nearest neighbours of `query`. `out_external`/`out_dist`
    // receive at most `k` entries; returns the number written.
    usize search(const f32* query, usize k, u64* out_external, f32* out_dist) const;

    usize size() const { return n_; }
    u32 dim() const { return dim_; }
    const Params& params() const { return params_; }

    // ---- serialization (flat little-endian blob) ----
    // Appends the serialized index to `out`. Returns false on OOM.
    bool serialize(Vec<u8>* out) const;
    // Replaces the index content from a serialized blob.
    bool deserialize(const u8* data, usize len);

    static constexpr u32 kInvalidNode = 0xffffffffu;

private:
    struct Node {
        u64 external_id = 0;
        u32 level = 0;
        // adjacency: node * max_level * m0 slots (u32), kInvalidNode = empty
    };

    f32 dist(u32 a, u32 b) const;
    f32 dist_query(u32 a, const f32* q) const;
    u32 sample_level();
    void shrink_links(u32 node, u32 level, u32 max_links);
    // Best-first search on one layer. `entry` seeds the frontier. Results are
    // the ef closest nodes, sorted by distance (in `out_ids`).
    void search_layer(const f32* q, u32 entry, u32 ef, u32 level,
                      Vec<u32>* out_ids, Vec<f32>* out_dists,
                      u8* visited, u32 visit_epoch) const;
    void greedy_descend(const f32* q, u32* cur, f32* cur_dist, u32 top_level) const;

    Params params_{};
    u32 dim_ = 0;
    u32 n_ = 0;
    u32 cap_ = 0;
    u32 entry_ = kInvalidNode;
    u32 top_level_ = 0;
    u64 rng_state_ = 0x243f6a8885a308d3ull;

    f32*   vectors_ = nullptr;        // n_ * dim_
    Node*  nodes_ = nullptr;          // n_
    u32*   links_ = nullptr;          // n_ * max_level * m0
    mutable u32 visit_clock_ = 0;     // visited-mark epoch for scratch maps
};

} // namespace me
} // namespace cg
