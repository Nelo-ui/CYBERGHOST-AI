// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_sysinfo.hpp
//  Phone telemetry, read directly from /proc and /sys (no Java, no APIs).
//  Battery, RAM, storage, uptime, thermal. Zero dependencies.
// ============================================================================
#pragma once
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/statvfs.h>
#include <sys/sysinfo.h>

namespace cg {
namespace phone {

struct Info {
    int  battery_pct = -1;         // -1 = unknown
    bool charging = false;
    usize ram_total_mb = 0;
    usize ram_avail_mb = 0;
    usize storage_free_mb = 0;
    usize uptime_s = 0;
    int  thermal_c = -1;
};

static int read_int_file(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int v = -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static bool read_line_starting(FILE* f, const char* key, char* out, usize cap) {
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            const char* p = line + strlen(key);
            while (*p == ' ' || *p == ':') ++p;
            usize n = 0;
            while (p[n] && p[n] != '\n' && n + 1 < cap) { out[n] = p[n]; ++n; }
            out[n] = 0;
            return true;
        }
    }
    return false;
}

inline Info collect(const char* storage_root) {
    Info in;

    // Battery: try standard paths.
    static const char* cap_paths[] = {
        "/sys/class/power_supply/battery/capacity",
        "/sys/class/power_supply/BAT0/capacity",
        "/sys/class/power_supply/bms/capacity",
    };
    for (const char* p : cap_paths) {
        int v = read_int_file(p);
        if (v >= 0 && v <= 100) { in.battery_pct = v; break; }
    }
    static const char* st_paths[] = {
        "/sys/class/power_supply/battery/status",
        "/sys/class/power_supply/BAT0/status",
    };
    for (const char* p : st_paths) {
        FILE* f = fopen(p, "r");
        if (!f) continue;
        char buf[32] = {0};
        if (fgets(buf, sizeof buf, f)) {
            in.charging = strstr(buf, "Charging") || strstr(buf, "Full") ||
                          strstr(buf, "CHARGING") || strstr(buf, "Full");
        }
        fclose(f);
        break;
    }

    // RAM.
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        in.ram_total_mb = (usize)(si.totalram * si.mem_unit >> 20);
        in.ram_avail_mb = (usize)(si.freeram * si.mem_unit >> 20);
        in.uptime_s = (usize)si.uptime;
    }

    // Storage.
    struct statvfs vfs;
    if (storage_root && statvfs(storage_root, &vfs) == 0)
        in.storage_free_mb = (usize)((u64)vfs.f_bavail * vfs.f_frsize >> 20);

    // Thermal (zone 0; many devices expose it).
    in.thermal_c = read_int_file("/sys/class/thermal/thermal_zone0/temp");
    if (in.thermal_c > 1000) in.thermal_c /= 1000;   // millidegrees
    return in;
}

// One-line summary for the model context / dashboard.
inline void summarize(const Info& in, Str* out) {
    char line[192];
    snprintf(line, sizeof line, "Battery: %s%d%% %s | RAM: %zu/%zu MB free | Storage free: %zu MB | Uptime: %zus",
             in.battery_pct < 0 ? "" : "", in.battery_pct,
             in.charging ? "(charging)" : "",
             in.ram_avail_mb, in.ram_total_mb,
             in.storage_free_mb, in.uptime_s);
    out->assign(line);
}

} // namespace phone
} // namespace cg
