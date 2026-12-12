// Validation for memory_engine: MemoryStore (mmap log), HnswIndex, KnowledgeGraph.
#include "../memory_engine/me_store.hpp"
#include "../memory_engine/me_hnsw.hpp"
#include "../memory_engine/me_kgraph.hpp"
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace cg;
using namespace cg::me;

static int fails = 0;
#define CHECK(cond, msg) do { if(!(cond)) { printf("FAIL: %s\n", msg); ++fails; } } while(0)

int main() {
    // ---- MemoryStore ----
    {
        remove("/tmp/cg_test.store");
        MemoryStore st;
        Str err;
        CHECK(st.open("/tmp/cg_test.store", &err), err.c_str());
        const char* a = "alpha-value";
        const char* b = "beta";
        CHECK(st.put(0x1111, a, strlen(a)), "put A");
        CHECK(st.put(0x2222, b, strlen(b)), "put B");
        CHECK(st.put(0x1111, "alpha-v2", 8), "put A v2");
        usize len = 0;
        const u8* va = st.get(0x1111, &len);
        CHECK(va && len == 8 && memcmp(va, "alpha-v2", 8) == 0, "get latest A");
        CHECK(st.get(0x3333, nullptr) == nullptr, "get missing");
        CHECK(st.put(0, "x", 1) == false, "put key=0 rejected");
        st.flush();
        st.close();
        // Reopen: index must rebuild from the log.
        CHECK(st.open("/tmp/cg_test.store", &err), err.c_str());
        va = st.get(0x1111, &len);
        CHECK(va && len == 8 && memcmp(va, "alpha-v2", 8) == 0, "reopen get A");
        va = st.get(0x2222, &len);
        CHECK(va && len == 4 && memcmp(va, "beta", 4) == 0, "reopen get B");
        st.close();
    }

    // ---- HnswIndex: exact recall on clustered data ----
    {
        Str err;
        HnswIndex h;
        CHECK(h.init(8), "hnsw init");
        Rng rng(42);
        const u32 N = 400;
        f32 centers[4][8];
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < 8; ++i) centers[c][i] = (c == 0) ? 5.0f : (c == 1) ? -5.0f : (c == 2) ? 0.1f : 9.0f;
        for (u32 i = 0; i < N; ++i) {
            f32 v[8];
            const u32 c = i % 4;
            for (int j = 0; j < 8; ++j) v[j] = centers[c][j] + (f32)((i64)(rng.next() % 100) - 50) * 0.001f;
            CHECK(h.add(1000 + i, v) != HnswIndex::kInvalidNode, "hnsw add");
        }
        CHECK(h.size() == N, "hnsw size");
        // Query near cluster 1 -> external ids 1000 + i where i % 4 == 1.
        f32 q[8];
        for (int j = 0; j < 8; ++j) q[j] = centers[1][j] + 0.01f;
        u64 ids[10]; f32 ds[10];
        const usize got = h.search(q, 10, ids, ds);
        CHECK(got == 10, "hnsw search count");
        u32 cluster1 = 0;
        for (usize i = 0; i < got; ++i) if ((ids[i] - 1000) % 4 == 1) ++cluster1;
        CHECK(cluster1 >= 8, "hnsw cluster recall");
        CHECK(ds[0] < ds[got - 1], "hnsw distances sorted");
        CHECK(ds[0] < 0.05f, "hnsw nearest distance small");

        // Serialization round-trip through MemoryStore.
        Vec<u8> blob;
        CHECK(h.serialize(&blob), "hnsw serialize");
        remove("/tmp/cg_test_h.store");
        MemoryStore st;
        CHECK(st.open("/tmp/cg_test_h.store", &err), err.c_str());
        CHECK(st.put(0x48535731, blob.data(), blob.size()), "store hnsw blob");
        st.flush(); st.close();
        CHECK(st.open("/tmp/cg_test_h.store", &err), err.c_str());
        usize blen = 0;
        const u8* bb = st.get(0x48535731, &blen);
        CHECK(bb && blen == blob.size(), "store hnsw get");
        HnswIndex h2;
        CHECK(h2.deserialize(bb, blen), "hnsw deserialize");
        u64 ids2[10]; f32 ds2[10];
        CHECK(h2.search(q, 10, ids2, ds2) == 10, "hnsw2 search");
        bool same = true;
        for (int i = 0; i < 10; ++i) if (ids2[i] != ids[i]) { same = false; break; }
        CHECK(same, "hnsw2 identical results");
        CHECK(h2.deserialize(bb, blen - 4) == false, "hnsw truncated blob rejected");
        st.close();
    }

    // ---- KnowledgeGraph ----
    {
        KnowledgeGraph kg;
        f32 e1[4] = {1, 0, 0, 0};
        f32 e2[4] = {0, 1, 0, 0};
        CHECK(kg.upsert_node(1, 1, "fire", e1, 4, "{\"hot\":true}", 12), "kg node 1");
        CHECK(kg.upsert_node(2, 1, "water", e2, 4, nullptr, 0), "kg node 2");
        CHECK(kg.upsert_node(3, 2, "steam", nullptr, 0, nullptr, 0), "kg node 3");
        CHECK(kg.upsert_node(3, 2, "steam", nullptr, 0, nullptr, 0), "kg upsert idempotent");
        CHECK(kg.upsert_node(0, 1, "bad", nullptr, 0, nullptr, 0) == false, "kg id=0 rejected");
        CHECK(kg.add_edge(1, 3, 77, 0.5f), "kg edge 1->3");
        CHECK(kg.add_edge(2, 3, 77, 0.9f), "kg edge 2->3");
        CHECK(kg.add_edge(1, 999, 1, 1) == false, "kg edge to missing node rejected");
        CHECK(kg.node_count() == 3, "kg node count");
        CHECK(kg.edge_count() == 2, "kg edge count");
        CHECK(kg.node(1) && kg.node(1)->name == "fire", "kg node by id");
        CHECK(kg.node_by_name("water") && kg.node_by_name("water")->id == 2, "kg node by name");
        CHECK(kg.node_by_name("nope") == nullptr, "kg missing by name");
        Vec<const KgEdge*> ev;
        CHECK(kg.edges_from(1, &ev) == 1 && ev[0]->dst == 3, "kg edges_from");
        CHECK(kg.edges_from(1, &ev, 99) == 0, "kg edges_from rel filter");
        Vec<u64> nb;
        CHECK(kg.neighbor_ids(1, &nb) == 1 && nb[0] == 3, "kg neighbors");

        Vec<u8> blob;
        CHECK(kg.serialize(&blob), "kg serialize");
        KnowledgeGraph kg2;
        CHECK(kg2.deserialize(blob.data(), blob.size()), "kg deserialize");
        CHECK(kg2.node_count() == 3 && kg2.edge_count() == 2, "kg2 counts");
        CHECK(kg2.node(2) && kg2.node(2)->embedding.size() == 4 && kg2.node(2)->embedding[1] == 1.0f, "kg2 embedding");
        CHECK(kg2.node(1) && kg2.node(1)->props.size() == 12, "kg2 props");
        Vec<u64> nb2;
        CHECK(kg2.neighbor_ids(2, &nb2) == 1 && nb2[0] == 3, "kg2 neighbors");
        CHECK(kg2.deserialize(blob.data(), blob.size() - 3) == false, "kg truncated rejected");
    }

    printf(fails ? "FAILURES: %d\n" : "ALL OK (%d)\n", fails);
    return fails ? 1 : 0;
}
