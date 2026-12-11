// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_android_main.cpp
//  Native Android entry point (pure NDK, no Java, no Gradle). The engine
//  boots inside a NativeActivity:
//    - Gatekeeper boot self-test (sovereignty check on device start),
//    - Watchdog journal in the app's internal data directory,
//    - supervisor heartbeat loop,
//    - status dashboard rendered with imgui_lite into the ANativeWindow
//      through a software framebuffer (pixel-doubled for readability).
//
//  NOTA CRITICA (pt-PT): a auto-compilacao de mutacoes requer dlopen de
//  libraries geradas em runtime; no Android isto exige targetSdk <= 28
//  (instalacao por sideload). Em targetSdk >= 29 o Android bloqueia a
//  execucao de codigo em diretorias gravaveis da app. O APK plug-and-play
//  usa targetSdk 28 exatamente por isso.
// ============================================================================
#include <android_native_app_glue.h>
#include <android/native_window.h>
#include <android/log.h>
#include <android/input.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstdio>
#include <dlfcn.h>

#include "../security_cybergost/cybergost_gatekeeper.hpp"
#include "../security_cybergost/cg_watchdog.hpp"
#include "../kernel/cg_log.hpp"
#include "../ui/imgui_lite.hpp"

using namespace cg;
using namespace cg::ui;

// ---------------------------------------------------------------------------
// Colors (0x00RRGGBB; alpha applied by the rasterizer).
// ---------------------------------------------------------------------------
static const u32 kColorBg     = 0xff101014u;
static const u32 kColorPanel  = 0xff1a1a24u;
static const u32 kColorFrame  = 0xff3d3d58u;
static const u32 kColorText   = 0xffe6e6f0u;
static const u32 kColorDim    = 0xff8a8aa8u;
static const u32 kColorAccent = 0xff00d0a0u;
static const u32 kColorWarn   = 0xffe0b030u;
static const u32 kColorError  = 0xffe05050u;

// View orientation: the compositor may hand the buffer a transform on some
// devices, mirroring/rotating the CPU-rendered content. Tapping the screen
// cycles the correction applied at copy time, so the user can fix the view
// directly on the device (no PC required).
static volatile int g_view_mode = 0;   // 0 normal, 1 H-mirror, 2 V-flip, 3 180

struct HostState {
    bool   booted = false;
    bool   safe_mode = false;
    u32    abi_epoch = CG_ABI_EPOCH;
    u32    crashes = 0;
    char   data_dir[256] = {};
    // On-screen diagnostics (no-PC debugging): shown on the dashboard.
    bool   diag_gk = false;   // Gatekeeper boot self-test result
    bool   diag_wd = false;   // Watchdog init result
    i32    diag_fmt = 0;      // ANativeWindow buffer format
    i32    diag_w = 0, diag_h = 0;
};

// ---------------------------------------------------------------------------
// Boot / teardown.
// ---------------------------------------------------------------------------
static void host_boot(struct android_app* app, HostState* hs) {
    const char* dir = app->activity->internalDataPath;
    if (!dir || !*dir) dir = "/data/local/tmp";
    snprintf(hs->data_dir, sizeof hs->data_dir, "%s/cg_state", dir);
    // mkdir -p equivalent: single level is enough (data dir exists).
    mkdir(hs->data_dir, 0700);

    CG_LOG_INFO("HOST", "CYBERGHOST AI boot (data: %s)", hs->data_dir);
    hs->safe_mode = !Gatekeeper::instance().boot_self_test();
    if (hs->safe_mode) {
        Gatekeeper::instance().enter_safe_mode("boot self-test failed");
        CG_LOG_ERROR("HOST", "SAFE MODE: evolucao desativada por omissao");
    }
    hs->diag_gk = !hs->safe_mode;
    hs->diag_wd = watchdog::init(hs->data_dir);
    if (!hs->diag_wd) {
        CG_LOG_ERROR("HOST", "watchdog init failed");
    }
    watchdog::register_slot(0, 2000000000LL);
    hs->crashes = watchdog::total_crashes();
    hs->booted = true;
}

static void host_teardown() {
    watchdog::shutdown();
}

// ---------------------------------------------------------------------------
// Dashboard rendering. Virtual framebuffer at half resolution, pixel-doubled
// into the ANativeWindow buffer.
// ---------------------------------------------------------------------------
static void draw_dashboard(DrawList& dl, f32 w, f32 h, const HostState& hs) {
    dl.rect(0, 0, w, h, kColorBg);

    // Header panel.
    dl.rect(0, 0, w, 22, kColorPanel);
    dl.frame(0, 0, w, 22, kColorFrame, 1.0f);
    dl.text(6, 7, "CYBERGHOST AI", kColorAccent);

    f32 y = 30;
    dl.text(6, y, "SOVEREIGN OWNER: CYBERGHOST", kColorText);
    y += 14;

    char line[96];
    snprintf(line, sizeof line, "ABI EPOCH   : %u", hs.abi_epoch);
    dl.text(6, y, line, kColorDim); y += 14;

    snprintf(line, sizeof line, "SAFE MODE   : %s", hs.safe_mode ? "YES" : "no");
    dl.text(6, y, line, hs.safe_mode ? kColorError : kColorDim); y += 14;

    snprintf(line, sizeof line, "WATCHDOG    : crashes=%u", hs.crashes);
    dl.text(6, y, line, kColorDim); y += 14;

    // On-screen diagnostics: report what the phone reports, no PC needed.
    snprintf(line, sizeof line, "DIAG        : fmt=%d win=%dx%d gk=%d wd=%d",
             hs.diag_fmt, hs.diag_w, hs.diag_h,
             (int)hs.diag_gk, (int)hs.diag_wd);
    dl.text(6, y, line, kColorDim); y += 14;

    dl.text(6, y, "TAP SCREEN: ROTATE/MIRROR VIEW", kColorAccent); y += 14;

    snprintf(line, sizeof line, "STATE DIR   : %s", hs.data_dir);
    dl.text(6, y, line, kColorDim); y += 14;

    // Status panel.
    const f32 panel_h = h - y - 12;
    if (panel_h > 40) {
        dl.frame(6, y, w - 12, panel_h, kColorFrame, 1.0f);
        dl.text(12, y + 8, hs.safe_mode
                ? "MUTATIONS BLOCKED (SAFE MODE)"
                : "EVOLUTION GATE: OWNER SIGNATURE REQUIRED",
                hs.safe_mode ? kColorError : kColorWarn);
        dl.text(12, y + 24, "propose -> sign -> apply -> hot-swap", kColorDim);
    }
}

static void render(struct android_app* app, const HostState& hs, bool booted) {
    ANativeWindow* win = (ANativeWindow*)app->window;
    if (!win) return;

    // Force RGBA_8888: some devices default to RGB_565 (or another layout)
    // and the fast u32 path would then never trigger (permanent black screen).
    static ANativeWindow* configured = nullptr;
    if (configured != win) {
        const i32 rc = ANativeWindow_setBuffersGeometry(win, 0, 0,
                                                        WINDOW_FORMAT_RGBA_8888);
        CG_LOG_INFO("HOST", "render: setBuffersGeometry(RGBA_8888) = %d", rc);
        // Identity buffer transform: a stale compositor transform (from device
        // rotation at surface creation) mirrors/rotates CPU-rendered content.
        using set_transform_fn = int32_t (*)(ANativeWindow*, int32_t);
        if (auto f = (set_transform_fn)dlsym(RTLD_DEFAULT,
                                             "ANativeWindow_setBuffersTransform")) {
            const i32 trc = f(win, 0);   // NATIVE_WINDOW_TRANSFORM_IDENTITY
            CG_LOG_INFO("HOST", "render: setBuffersTransform(IDENTITY) = %d", trc);
        }
        configured = win;
    }

    ANativeWindow_Buffer buf;
    if (ANativeWindow_lock(win, &buf, nullptr) != 0) {
        CG_LOG_ERROR("HOST", "render: ANativeWindow_lock failed");
        return;
    }
    static bool logged_format = false;
    if (!logged_format) {
        CG_LOG_INFO("HOST", "render: buffer %dx%d stride=%d format=%d",
                    buf.width, buf.height, buf.stride, (int)buf.format);
        logged_format = true;
    }
    // Mirror the window geometry into the dashboard diagnostics.
    const_cast<HostState&>(hs).diag_fmt = buf.format;
    const_cast<HostState&>(hs).diag_w = buf.width;
    const_cast<HostState&>(hs).diag_h = buf.height;

    // Virtual framebuffer at half resolution, then pixel-doubled.
    const usize vw = (usize)buf.width / 2 ? (usize)buf.width / 2 : 1;
    const usize vh = (usize)buf.height / 2 ? (usize)buf.height / 2 : 1;
    Vec<u32> vfb;
    vfb.resize(vw * vh);

    DrawList dl;
    if (booted) {
        draw_dashboard(dl, (f32)vw, (f32)vh, hs);
    } else {
        dl.rect(0, 0, (f32)vw, (f32)vh, kColorBg);
        dl.text((f32)(vw / 2 - 52), (f32)(vh / 2 - 8), "CYBERGHOST AI", kColorAccent);
        dl.text((f32)(vw / 2 - 44), (f32)(vh / 2 + 8), "BOOTING ENGINE...", kColorDim);
    }
    rasterize(dl, vfb.data(), vw, vh, vw);

    const int mode = g_view_mode;
    const bool rgba = buf.format == WINDOW_FORMAT_RGBA_8888;
    if (rgba) {
        u32* dst = (u32*)buf.bits;
        const i64 stride = buf.stride;
        for (i64 y = 0; y < (i64)buf.height; ++y) {
            u32* row = dst + y * stride;
            for (i64 x = 0; x < (i64)buf.width; ++x) {
                usize sx = (usize)x / 2, sy = (usize)y / 2;
                if (mode & 1) sx = vw - 1 - sx;
                if (mode & 2) sy = vh - 1 - sy;
                const u32 px = vfb[sy * vw + sx];
                // Rasterizer emits 0x00RRGGBB; the window wants 0xAABBGGRR.
                row[x] = 0xff000000u
                       | ((px & 0x0000ffu) << 16)
                       | (px & 0x00ff00u)
                       | ((px & 0xff0000u) >> 16);
            }
        }
    } else {
        // RGB_565 fallback (draws correctly on legacy 16-bit windows).
        u16* dst = (u16*)buf.bits;
        const i64 stride = buf.stride;
        for (i64 y = 0; y < (i64)buf.height; ++y) {
            u16* row = dst + y * stride;
            for (i64 x = 0; x < (i64)buf.width; ++x) {
                usize sx = (usize)x / 2, sy = (usize)y / 2;
                if (mode & 1) sx = vw - 1 - sx;
                if (mode & 2) sy = vh - 1 - sy;
                const u32 px = vfb[sy * vw + sx];
                const u32 r = (px >> 16) & 0xffu, g = (px >> 8) & 0xffu, b = px & 0xffu;
                row[x] = (u16)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
            }
        }
    }
    ANativeWindow_unlockAndPost(win);
}

// ---------------------------------------------------------------------------
// Glue callbacks + main loop.
// ---------------------------------------------------------------------------
static int32_t on_input(struct android_app* app, AInputEvent* event) {
    (void)app;
    if (AMotionEvent_getAction(event) == AMOTION_EVENT_ACTION_DOWN) {
        const int m = g_view_mode;
        g_view_mode = (m + 1) & 3;
        CG_LOG_INFO("HOST", "view mode -> %d", (m + 1) & 3);
        return 1;
    }
    return 0;
}

static void handle_cmd(struct android_app* app, int32_t cmd) {
    (void)app;
    switch (cmd) {
        case APP_CMD_INIT_WINDOW:
            CG_LOG_INFO("HOST", "APP_CMD_INIT_WINDOW");
            break;
        case APP_CMD_TERM_WINDOW:
            CG_LOG_INFO("HOST", "APP_CMD_TERM_WINDOW");
            break;
        case APP_CMD_START:
            CG_LOG_INFO("HOST", "APP_CMD_START");
            break;
        case APP_CMD_RESUME:
        case APP_CMD_PAUSE:
        case APP_CMD_STOP:
            break;
        case APP_CMD_DESTROY:
            CG_LOG_INFO("HOST", "APP_CMD_DESTROY");
            break;
        default:
            break;
    }
}

void android_main(struct android_app* app) {
    HostState hs;
    app->onAppCmd = handle_cmd;
    app->onInputEvent = on_input;

    int events;
    struct android_poll_source* source;
    while (app->destroyRequested == 0) {
        while (ALooper_pollAll(hs.booted ? 500 : 100, nullptr, &events,
                               (void**)&source) >= 0) {
            if (source != nullptr) source->process(app, source);
        }
        if (app->window == nullptr) continue;
        if (!hs.booted) {
            render(app, hs, false);   // visible splash while the engine boots
            host_boot(app, &hs);
            CG_LOG_INFO("HOST", "engine boot complete (safe_mode=%d)",
                        (int)hs.safe_mode);
        }
        watchdog::heartbeat(0);
        hs.crashes = watchdog::total_crashes();
        render(app, hs, true);
    }
    host_teardown();
}
