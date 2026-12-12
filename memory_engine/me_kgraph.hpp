// ============================================================================
//  CYBERGHOST AI -- memory_engine/me_kgraph.hpp
//  Persistent binary knowledge graph. Nodes carry a name, a kind tag, a dense
//  f32 embedding (indexed by HnswIndex) and an opaque property blob; edges are
//  directed (src -> dst) with a relation id and weight. The whole graph
//  serializes to one flat blob persisted through the MemoryStore. Zero deps.
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace me {

struct KgNode {
    u64  id = 0;
    u64  name_hash = 0;      // fnv1a64(name)
    u32  kind = 0;
    u32  emb_dim = 0;        // 0 = no embedding
    Str  name;
    Vec<f32> embedding;      // normalized by the caller if cosine is wanted
    Vec<u8>  props;          // opaque JSON/binary property payload
};

struct KgEdge {
    u64 src = 0;
    u64 dst = 0;
    u64 rel = 0;             // relation id (caller-defined vocabulary)
    f32 weight = 1.0f;
};

class KnowledgeGraph {
public:
    KnowledgeGraph() = default;
    ~KnowledgeGraph() = default;
    KnowledgeGraph(const KnowledgeGraph&) = delete;
    KnowledgeGraph& operator=(const KnowledgeGraph&) = delete;

    void clear();

    // Inserts or replaces the node with `id`. Returns false on allocation
    // failure. Embedding dimension must stay consistent across nodes.
    bool upsert_node(u64 id, u32 kind, const char* name,
                     const f32* emb, u32 emb_dim,
                     const void* props, usize props_len);
    bool add_edge(u64 src, u64 dst, u64 rel, f32 weight);

    const KgNode* node(u64 id) const;
    const KgNode* node_by_name(const char* name) const;

    // Outgoing edges of `id` (optionally filtered by relation).
    usize edges_from(u64 id, Vec<const KgEdge*>* out, u64 rel_filter = 0) const;
    usize neighbor_ids(u64 id, Vec<u64>* out, u64 rel_filter = 0) const;

    usize node_count() const { return nodes_.size(); }
    usize edge_count() const { return edges_.size(); }
    u32   emb_dim() const { return emb_dim_; }

    // ---- persistence (flat little-endian blob, stored via MemoryStore) ----
    bool serialize(Vec<u8>* out) const;
    bool deserialize(const u8* data, usize len);

private:
    u32 emb_dim_ = 0;
    Vec<KgNode> nodes_;
    Vec<KgEdge> edges_;
    HashMap<u32> id_to_idx_;       // node id -> index in nodes_
    HashMap<u32> name_to_idx_;     // name hash -> index
    HashMap<Vec<u32>> out_adj_;    // node id -> edge indices
};

} // namespace me
} // namespace cg
