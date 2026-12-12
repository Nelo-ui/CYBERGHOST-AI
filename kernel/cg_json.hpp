// ============================================================================
//  CYBERGOST AI -- kernel/cg_json.hpp
//  Self-contained JSON parser + serializer (Evolution Proposal Bundles,
//  Gatekeeper manifests, Watchdog journals).
// ============================================================================
#pragma once
#include "cg_stl.hpp"

namespace cg {

struct Json {
    enum class Type : u8 { Null, Bool, Num, Str, Arr, Obj };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    Str str;
    Vec<Json> arr;

    // Object storage: parallel key/value lists (keys hashed on access).
    Vec<Str> keys;
    Vec<Json> vals;

    bool is_null() const { return type == Type::Null; }
    bool is_num()  const { return type == Type::Num; }
    bool is_str()  const { return type == Type::Str; }
    bool is_arr()  const { return type == Type::Arr; }
    bool is_obj()  const { return type == Type::Obj; }

    const Json* get(const char* key) const {
        for (usize i = 0; i < keys.size(); ++i)
            if (keys[i] == key) return &vals[i];
        return nullptr;
    }
    Json& set(const char* key) {
        for (usize i = 0; i < keys.size(); ++i)
            if (keys[i] == key) return vals[i];
        keys.push(Str(key));
        vals.push(Json());
        return vals.back();
    }

    void write(Str& out, int indent = 0) const;
    Str dump(int indent = 0) const { Str s; write(s, indent); return s; }
};

// Parses `text` (length `len`). Returns false and fills `err` on failure.
bool json_parse(const char* text, usize len, Json* out, Str* err);

} // namespace cg
