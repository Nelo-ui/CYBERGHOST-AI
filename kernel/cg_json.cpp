// ============================================================================
//  CYBERGOST AI -- kernel/cg_json.cpp
// ============================================================================
#include "cg_json.hpp"
#include <cmath>

namespace cg {

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------
static void write_escaped(Str& out, const char* s, usize n) {
    out.append_char('"');
    for (usize i = 0; i < n; ++i) {
        char c = s[i];
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if ((u8)c < 0x20) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", (u8)c);
                    out.append(tmp);
                } else {
                    out.append_char(c);
                }
        }
    }
    out.append_char('"');
}

static void write_num(Str& out, double v) {
    if (std::isnan(v) || std::isinf(v)) { out.append("null"); return; }
    char tmp[40];
    if (v == (double)(i64)v && std::fabs(v) < 9.0e15)
        snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    else
        snprintf(tmp, sizeof(tmp), "%.17g", v);
    out.append(tmp);
}

void Json::write(Str& out, int indent) const {
    switch (type) {
        case Type::Null: out.append("null"); break;
        case Type::Bool: out.append(boolean ? "true" : "false"); break;
        case Type::Num:  write_num(out, number); break;
        case Type::Str:  write_escaped(out, str.data(), str.size()); break;
        case Type::Arr: {
            out.append_char('[');
            for (usize i = 0; i < arr.size(); ++i) {
                if (i) out.append_char(',');
                arr[i].write(out, indent);
            }
            out.append_char(']');
            break;
        }
        case Type::Obj: {
            out.append("{");
            if (indent >= 0) out.append_char('\n');
            for (usize i = 0; i < keys.size(); ++i) {
                if (i) { out.append_char(','); if (indent >= 0) out.append_char('\n'); }
                if (indent > 0) for (int k = 0; k < indent; ++k) out.append("  ");
                write_escaped(out, keys[i].data(), keys[i].size());
                out.append_char(':');
                if (indent >= 0) out.append_char(' ');
                vals[i].write(out, indent > 0 ? indent + 1 : indent);
            }
            if (indent >= 0) out.append_char('\n');
            if (indent > 1) for (int k = 0; k < indent - 1; ++k) out.append("  ");
            out.append_char('}');
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
namespace {

struct Parser {
    const char* p;
    const char* end;
    Str* err;

    bool fail(const char* msg) {
        if (err && err->empty()) {
            err->assign(msg);
            char tmp[40];
            snprintf(tmp, sizeof(tmp), " (at byte %d)", (int)(p - (end - (end - p))));
            err->append(tmp);
        }
        return false;
    }

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_value(Json* out, int depth) {
        if (depth > 64) return fail("nesting too deep");
        skip_ws();
        if (p >= end) return fail("unexpected end of input");
        char c = *p;
        if (c == '{') return parse_obj(out, depth);
        if (c == '[') return parse_arr(out, depth);
        if (c == '"') { out->type = Json::Type::Str; return parse_string(&out->str); }
        if (c == 't') return parse_lit(out, "true", true);
        if (c == 'f') return parse_lit(out, "false", false);
        if (c == 'n') { if (match("null")) { out->type = Json::Type::Null; return true; } return fail("bad literal"); }
        return parse_num(out);
    }

    bool match(const char* lit) {
        usize n = strlen(lit);
        if ((usize)(end - p) < n || memcmp(p, lit, n) != 0) return false;
        p += n;
        return true;
    }

    bool parse_lit(Json* out, const char* lit, bool val) {
        if (!match(lit)) return fail("bad literal");
        out->type = Json::Type::Bool;
        out->boolean = val;
        return true;
    }

    bool parse_num(Json* out) {
        char* endp = nullptr;
        double v = strtod(p, &endp);
        if (endp == p) return fail("invalid number");
        p = endp;
        out->type = Json::Type::Num;
        out->number = v;
        return true;
    }

    static int hex4(const char* q) {
        int v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = q[i];
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else return -1;
            v = (v << 4) | d;
        }
        return v;
    }

    bool parse_string(Str* out) {
        if (*p != '"') return fail("expected string");
        ++p;
        out->clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return fail("truncated escape");
                char e = *p++;
                switch (e) {
                    case '"':  out->append_char('"');  break;
                    case '\\': out->append_char('\\'); break;
                    case '/':  out->append_char('/');  break;
                    case 'b':  out->append_char('\b'); break;
                    case 'f':  out->append_char('\f'); break;
                    case 'n':  out->append_char('\n'); break;
                    case 'r':  out->append_char('\r'); break;
                    case 't':  out->append_char('\t'); break;
                    case 'u': {
                        if (end - p < 4) return fail("bad \\u escape");
                        int cp = hex4(p);
                        if (cp < 0) return fail("bad \\u escape");
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 &&
                            p[0] == '\\' && p[1] == 'u') {
                            int lo = hex4(p + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                p += 6;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                        }
                        // UTF-8 encode
                        if (cp < 0x80) out->append_char((char)cp);
                        else if (cp < 0x800) {
                            out->append_char((char)(0xC0 | (cp >> 6)));
                            out->append_char((char)(0x80 | (cp & 0x3F)));
                        } else if (cp < 0x10000) {
                            out->append_char((char)(0xE0 | (cp >> 12)));
                            out->append_char((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out->append_char((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out->append_char((char)(0xF0 | (cp >> 18)));
                            out->append_char((char)(0x80 | ((cp >> 12) & 0x3F)));
                            out->append_char((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out->append_char((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else {
                out->append_char(c);
            }
        }
        return fail("unterminated string");
    }

    bool parse_arr(Json* out, int depth) {
        ++p; // '['
        out->type = Json::Type::Arr;
        skip_ws();
        if (p < end && *p == ']') { ++p; return true; }
        while (true) {
            Json item;
            if (!parse_value(&item, depth + 1)) return false;
            out->arr.push((Json&&)item);
            skip_ws();
            if (p >= end) return fail("unterminated array");
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            return fail("expected ',' or ']'");
        }
    }

    bool parse_obj(Json* out, int depth) {
        ++p; // '{'
        out->type = Json::Type::Obj;
        skip_ws();
        if (p < end && *p == '}') { ++p; return true; }
        while (true) {
            skip_ws();
            Str key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (p >= end || *p != ':') return fail("expected ':'");
            ++p;
            Json val;
            if (!parse_value(&val, depth + 1)) return false;
            out->keys.push((Str&&)key);
            out->vals.push((Json&&)val);
            skip_ws();
            if (p >= end) return fail("unterminated object");
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            return fail("expected ',' or '}'");
        }
    }
};

} // namespace

bool json_parse(const char* text, usize len, Json* out, Str* err) {
    Parser ps{text, text + len, err};
    if (err) err->clear();
    if (!ps.parse_value(out, 0)) return false;
    ps.skip_ws();
    if (ps.p != ps.end) return ps.fail("trailing characters");
    return true;
}

} // namespace cg
