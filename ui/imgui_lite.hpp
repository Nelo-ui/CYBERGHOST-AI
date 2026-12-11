// ============================================================================
//  CYBERGHOST AI -- ui/imgui_lite.hpp
//  Minimal immediate-mode UI: draw list of solid rects + 8x8 bitmap-font
//  glyphs, plus a software rasterizer used by the headless platforms and the
//  self-tests. GPU backends (D3D11/GLES/Vulkan) consume the same draw list.
//  Font: public-domain 8x8 VGA-derived bitmap (font8x8, D. Hepper / IBM).
// ============================================================================
#pragma once
#include "../kernel/cg_stl.hpp"

namespace cg {
namespace ui {

struct UiRect {
    f32 x = 0, y = 0, w = 0, h = 0;
    u32 color = 0xffffffffu;   // RGBA
};

struct UiGlyph {
    u32 codepoint = 0;         // 0 = skip
    f32 x = 0, y = 0;
    u32 color = 0xffffffffu;
};

class DrawList {
public:
    void clear() { rects_.clear(); glyphs_.clear(); }
    void rect(f32 x, f32 y, f32 w, f32 h, u32 color);
    void frame(f32 x, f32 y, f32 w, f32 h, u32 color, f32 thickness = 1.0f);
    void text(f32 x, f32 y, const char* s, u32 color);
    // Returns the clicked state handled by the caller; draw + hover only.
    void button(f32 x, f32 y, f32 w, f32 h, u32 base, u32 hot, bool hovered,
                const char* label, u32 label_color);

    f32 text_width(const char* s) const { return (f32)(strlen(s) * 8); }
    static constexpr f32 kLineHeight = 10.0f;
    static constexpr u32 kFontFirst = 32;    // U+0020
    static constexpr u32 kFontLast  = 126;   // U+007E

    const Vec<UiRect>& rects() const { return rects_; }
    const Vec<UiGlyph>& glyphs() const { return glyphs_; }

private:
    Vec<UiRect> rects_;
    Vec<UiGlyph> glyphs_;
};

// Software rasterizer into an RGBA8 framebuffer (row-major, `stride` bytes).
// Colors are blended with alpha; coordinates are rounded inward.
void rasterize(const DrawList& dl, u32* fb, usize fb_w, usize fb_h, usize stride_px);

// ASCII-art debugging aid: renders the draw list as text (used in tests).
Str rasterize_ascii(const DrawList& dl, usize cols, usize rows);

} // namespace ui
} // namespace cg
