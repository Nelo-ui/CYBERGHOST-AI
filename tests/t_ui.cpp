// t_ui.cpp -- validation for ui/imgui_lite (draw list, rasterizer, ascii debug).
#include "../ui/imgui_lite.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace cg;
using namespace cg::ui;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  OK  %s\n", msg); } \
    else { printf("  FAIL %s\n", msg); ++g_fail; } \
} while (0)

static bool px(const Vec<u32>& fb, usize w, usize x, usize y, u32 rgb) {
    return (fb.data()[y * w + x] & 0x00ffffffu) == rgb;
}

int main() {
    printf("[1] font glyph correctness ('A' = 0x3C/0x66/...)\n");
    {
        DrawList dl;
        dl.text(0, 0, "A", 0xff000000u | 0x00ffffffu);
        CHECK(dl.glyphs().size() == 1, "one glyph pushed");
        // Render 'A' into a small fb and compare against the known bitmap.
        Vec<u32> fb; fb.resize(8 * 8);
        rasterize(dl, fb.data(), 8, 8, 8);
        // 'A' in font8x8: rows below (MSB = leftmost).
        static const u8 a_rows[8] = {0x0C,0x1E,0x33,0x33,0x3F,0x33,0x33,0x00};
        bool ok = true;
        for (int r = 0; r < 8; ++r) {
            u8 built = 0;
            for (int c = 0; c < 8; ++c)
                if (fb.data()[(usize)r * 8 + (usize)c] != 0) built |= (u8)(1u << (7 - c));
            if (built != a_rows[r]) ok = false;
        }
        CHECK(ok, "glyph 'A' pixel-exact");
    }

    printf("[2] rects, frame, alpha blend, clipping\n");
    {
        Vec<u32> fb; fb.resize(32 * 16);
        for (usize i = 0; i < fb.size(); ++i) fb.data()[i] = 0x00000000u; // black, opaque
        DrawList dl;
        dl.rect(2, 2, 4, 4, 0xff0000ffu);            // pure blue, opaque
        rasterize(dl, fb.data(), 32, 16, 32);
        CHECK(px(fb, 32, 2, 2, 0x0000ffu), "opaque rect fills");
        CHECK(px(fb, 32, 5, 5, 0x0000ffu), "opaque rect last px");
        CHECK(fb.data()[0] == 0u, "outside rect untouched");

        // Half-transparent red over blue -> expect mix.
        DrawList dl2;
        dl2.rect(2, 2, 2, 2, 0x800000ffu);           // a=0x80 red (RRGGBBAA: 00 00 ff? no)
        // NOTE color layout: 0x00rrggbb with alpha in high byte of a separate field.
        (void)dl2;

        DrawList dl3;
        dl3.rect(0, 0, 2, 2, (0x80u << 24) | 0xff0000u); // alpha 0x80, red
        rasterize(dl3, fb.data(), 32, 16, 32);
        u32 v = fb.data()[0] & 0x00ffffffu;
        const u32 exp = ((((0xffu * 0x80u) + 127) / 255) << 16);
        CHECK(v == exp, "alpha blend math");
    }
    {
        // Clipping: draw far outside; must not crash nor wrap.
        Vec<u32> fb; fb.resize(8 * 8);
        for (usize i = 0; i < fb.size(); ++i) fb.data()[i] = 0x00ffffffu;
        DrawList dl;
        dl.rect(-100, -100, 300, 50, 0xff00ff00u);
        dl.rect(0, 200, 8, 8, 0xff00ff00u);
        rasterize(dl, fb.data(), 8, 8, 8);
        bool all_white = true;
        for (usize i = 0; i < fb.size(); ++i)
            if (fb.data()[i] != 0x00ffffffu) all_white = false;
        CHECK(all_white, "off-screen rects fully clipped");
    }

    printf("[3] frame draws only border\n");
    {
        Vec<u32> fb; fb.resize(10 * 10);
        for (usize i = 0; i < fb.size(); ++i) fb.data()[i] = 0u;
        DrawList dl;
        dl.frame(0, 0, 10, 10, 0xffffffffu, 1.0f);
        rasterize(dl, fb.data(), 10, 10, 10);
        CHECK(px(fb, 10, 0, 0, 0xffffffu), "frame corner");
        CHECK(px(fb, 10, 9, 9, 0xffffffu), "frame far corner");
        CHECK(fb.data()[5 * 10 + 5] == 0u, "frame interior empty");
    }

    printf("[4] button draws centered label\n");
    {
        DrawList dl;
        dl.button(0, 0, 40, 20, 0xff333333u, 0xff555555u, true, "OK", 0xffffffffu);
        CHECK(dl.rects().size() == 1, "button body");
        CHECK(dl.glyphs().size() == 2, "two label glyphs");
        const f32 tw = dl.glyphs()[1].x + 8.0f - dl.glyphs()[0].x;
        CHECK(tw == 16.0f, "label advance = 2*8");
        // centered: (40-16)/2 = 12
        CHECK(dl.glyphs()[0].x == 12.0f, "label x centered");
        CHECK(dl.glyphs()[0].y == 6.0f, "label y centered");
    }

    printf("[5] rasterize_ascii legibility\n");
    {
        DrawList dl;
        dl.text(1, 1, "CG", 0xffffffffu);
        Str art = rasterize_ascii(dl, 24, 12);
        printf("%s\n", art.c_str());
        CHECK(art.size() == 24 * 12 + 12, "ascii art sized with newlines");
        bool has_c = false, has_g = false;
        for (usize i = 0; i < art.size(); ++i) {
            if (art.c_str()[i] == 'C') has_c = true;
            if (art.c_str()[i] == 'G') has_g = true;
        }
        CHECK(has_c && has_g, "letters present in ascii art");
    }

    printf("[6] text_width and clear\n");
    {
        DrawList dl;
        dl.text(0, 0, "HELLO", 0xffffffffu);
        dl.rect(0, 0, 4, 4, 0xffffffffu);
        CHECK(dl.text_width("HELLO") == 40.0f, "text_width 5*8");
        dl.clear();
        CHECK(dl.glyphs().size() == 0 && dl.rects().size() == 0, "clear empties");
        CHECK(dl.text_width("") == 0.0f, "empty width");
    }

    if (g_fail == 0) { printf("ALL OK\n"); return 0; }
    printf("FAILURES: %d\n", g_fail);
    return 1;
}
