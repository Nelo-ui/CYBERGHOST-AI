// ============================================================================
//  CYBERGHOST AI -- tests/t_kernel.cpp
//  Validation for the kernel base layer: Str/Vec, SHA-256 known vectors,
//  JSON round-trip, constant-time compare.
// ============================================================================
#include "../kernel/cg_stl.hpp"
#include "../kernel/cg_sha256.hpp"
#include "../kernel/cg_json.hpp"
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstring>

using namespace cg;

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++fails; } \
} while (0)

int main() {
    printf("[1] Str semantics\n");
    {
        Str s;
        s.append("CYBER");
        s.append_char('-');
        s.append("GHOST");
        CHECK(s == "CYBER-GHOST", "append chain");
        CHECK(s.size() == 11, "size");
        Str c(s);
        CHECK(c == s, "copy ctor");
        Str m((Str&&)c);
        CHECK(m == "CYBER-GHOST" && c.empty(), "move ctor empties source");
        m.append_u64(18446744073709551615ull);
        CHECK(m == "CYBER-GHOST18446744073709551615", "append_u64 max");
        m.clear();
        CHECK(m.empty() && m.c_str()[0] == 0, "clear");
        const u8 dead[4] = {0xDE, 0xAD, 0xBE, 0xEF};
        s.append_hex(dead, 4);
        CHECK(s == "CYBER-GHOSTdeadbeef", "append_hex");
    }

    printf("[2] SHA-256 known vectors\n");
    {
        u8 h[32]; char hex[65];
        sha256_hex("", 0, hex);
        CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
              "empty string");
        sha256_hex("abc", 3, hex);
        CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
              "'abc'");
        Sha256 s;
        sha256_init(&s);
        char buf[1000];
        memset(buf, 'a', sizeof buf);
        for (int i = 0; i < 1000; ++i) sha256_update(&s, buf, sizeof buf);
        sha256_final(&s, h);
        for (int i = 0; i < 32; ++i) sprintf(hex + i * 2, "%02x", h[i]);
        CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
              "1M x 'a' streamed");
        CHECK(sha256_hex_verify("abc", 3,
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
              "hex_verify accepts");
        CHECK(!sha256_hex_verify("abd", 3,
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
              "hex_verify rejects");
    }

    printf("[3] JSON parse/serialize round-trip\n");
    {
        Str err;
        Json j;
        const char* doc =
            "{\"v\":1,\"nonce\":9000,\"target\":\"core.echo\","
            "\"metrics\":{\"ns\":12.5,\"ok\":true},\"tags\":[\"a\",\"b\"]}";
        CHECK(json_parse(doc, strlen(doc), &j, &err), err.c_str());
        CHECK(j.is_obj(), "parsed object");
        const Json* nonce = j.get("nonce");
        CHECK(nonce && nonce->is_num() && nonce->number == 9000.0, "integer field");
        const Json* target = j.get("target");
        CHECK(target && target->is_str() && target->str == "core.echo", "string field");
        const Json* m = j.get("metrics");
        CHECK(m && m->is_obj(), "nested object");
        const Json* ns = m ? m->get("ns") : nullptr;
        CHECK(ns && ns->is_num() && ns->number == 12.5, "nested float");
        const Json* ok = m ? m->get("ok") : nullptr;
        CHECK(ok && ok->type == Json::Type::Bool && ok->boolean, "nested bool");
        const Json* arr = j.get("tags");
        CHECK(arr && arr->is_arr() && arr->arr.size() == 2, "array");
        CHECK(arr && arr->arr[0].is_str() && arr->arr[0].str == "a", "array element");
        Str dumped = j.dump();
        Json j2;
        CHECK(json_parse(dumped.c_str(), dumped.size(), &j2, &err), err.c_str());
        const Json* nonce2 = j2.get("nonce");
        CHECK(nonce2 && nonce2->number == 9000.0, "round-trip integer");
        CHECK(j.get("missing") == nullptr, "missing key returns null");
    }

    printf("[4] Vec semantics\n");
    {
        Vec<u32> v;
        for (u32 i = 0; i < 100; ++i) v.push(i);
        CHECK(v.size() == 100 && v.data()[99] == 99, "push growth");
        v.resize(10);
        CHECK(v.size() == 10 && v.data()[9] == 9, "resize shrink keeps head");
        v.resize(20);
        CHECK(v.size() == 20, "resize grow");
        Vec<u32> w((Vec<u32>&&)v);
        CHECK(w.size() == 20 && v.data() == nullptr, "move transfers buffer");
    }

    printf("[5] constant-time compare\n");
    {
        const u8 a[16] = {0}, b[16] = {0}, c[16] = {1};
        CHECK(ct_memcmp(a, b, 16) == 0, "equal buffers");
        CHECK(ct_memcmp(a, c, 16) != 0, "differing buffers");
    }

    if (fails == 0) { printf("ALL OK\n"); return 0; }
    printf("FAILURES: %d\n", fails);
    return 1;
}
