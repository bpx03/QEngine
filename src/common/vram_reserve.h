#pragma once
// VRAM a card keeps free beside an engine's pool. The 27B's convention (q27/kv_plan.inc): QE_RESERVE_GB is "1.5" for
// every card or a list per card in CUDA order, "1.5,3,1.5" (more room on the card driving the desktop); a short list
// repeats its last value; GB = 1e9 bytes. Without it every card gets the engine's default, and a card that drives a
// display (NVML: display active, display mode or graphics processes; the desktop, a browser) gets the larger desktop default.
// (The 27B and Flash-Next parse their own lists inline, same rule; this header is the shared form for new engines.)
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "env.h"

namespace qe_reserve {
// Does a card drive the desktop? Three NVML signals, any one is enough (2026-12-21: with the monitor asleep "display active" was 0 on
// every card, and the desktop card got the plain reserve): display active (shown now), display mode (a monitor is connected; "deprecated"
// in nvidia-smi but still answered by the library), graphics processes (kwin / Xorg / plasmashell ...) holding at least GFX_MIN bytes on
// the card (a compositor opens every card but holds a few MiB on the ones it does not draw on: 4 MiB on card 0 here, 478 on card 1)
constexpr unsigned long long GFX_MIN = 64ull << 20;
struct Display {
    int on = -1;          // 1: drives a display, 0: it does not, -1: NVML cannot tell (no library, no answer)
    std::string why;      // the signal that decided
};
// the decision from the raw answers (rc 0 = NVML answered); a pure function so a host test can feed it the answers of any night
inline Display decide(int active_rc, int active, int mode_rc, int mode, int gfx_rc, unsigned long long gfx_bytes) {
    char b[96];
    if (active_rc == 0 && active) return {1, "display active"};
    if (mode_rc == 0 && mode) return {1, "monitor connected"};
    if (gfx_rc == 0 && gfx_bytes >= GFX_MIN) {
        snprintf(b, sizeof b, "graphics processes hold %llu MiB", gfx_bytes >> 20);
        return {1, b};
    }
    if (active_rc == 0 || mode_rc == 0 || gfx_rc == 0) return {0, ""};
    return {-1, ""};
}
inline Display display_of(int dev) {
    struct Gfx { unsigned pid; unsigned long long mem; unsigned gi, ci; };   // nvmlProcessInfo_v2_t (the _v3 call's element)
    static void* h = nullptr;
    static int (*by_bus)(const char*, void**) = nullptr, (*active)(void*, int*) = nullptr, (*mode)(void*, int*) = nullptr;
    static int (*gfx)(void*, unsigned*, Gfx*) = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h) return;
        auto init = (int (*)())dlsym(h, "nvmlInit_v2");
        by_bus = (int (*)(const char*, void**))dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
        active = (int (*)(void*, int*))dlsym(h, "nvmlDeviceGetDisplayActive");
        mode = (int (*)(void*, int*))dlsym(h, "nvmlDeviceGetDisplayMode");
        gfx = (int (*)(void*, unsigned*, Gfx*))dlsym(h, "nvmlDeviceGetGraphicsRunningProcesses_v3");
        if (!init || !by_bus || init() != 0) by_bus = nullptr;
    });
    if (!by_bus) return {};
    char bus[32] = "";
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) { (void)cudaGetLastError(); return {}; }
    void* d = nullptr;
    if (by_bus(bus, &d) != 0) return {};
    int a = 0, m = 0, ra = -1, rm = -1, rg = -1;
    unsigned long long bytes = 0;
    if (active) ra = active(d, &a);
    if (mode) rm = mode(d, &m);
    if (gfx) {
        Gfx p[64];
        unsigned n = 64;
        rg = gfx(d, &n, p);
        if (rg == 7) rg = 0, n = 64;   // NVML_ERROR_INSUFFICIENT_SIZE: more than 64 processes, the first 64 are filled
        for (unsigned i = 0; rg == 0 && i < n && i < 64; i++)
            if (p[i].mem != ~0ull) bytes += p[i].mem;   // NVML_VALUE_NOT_AVAILABLE
    }
    return decide(ra, a, rm, m, rg, bytes);
}
// 1: card `dev` (CUDA ordinal) drives a display, 0: it does not, -1: NVML cannot tell
inline int display_active(int dev) { return display_of(dev).on; }
struct Reserve {
    std::vector<double> bytes;       // per card
    std::vector<std::string> from;   // per card: where the value came from
    std::string line() const {       // "card 0 0.75 GiB (default), card 1 1.25 GiB (default, drives a display), ..."
        std::string s;
        char b[160];
        for (size_t i = 0; i < bytes.size(); i++) {
            snprintf(b, sizeof b, "%scard %zu %.2f GiB (%s)", i ? ", " : "", i, bytes[i] / 1073741824., from[i].c_str());
            s += b;
        }
        return s;
    }
};
// the reserve of cards 0 .. n-1: `set` (the GB list, env_str of the switch named `env`, read at the caller so the switch inventory
// tools/switches.py sees it) when not null, else plain_b bytes, display_b on a card that drives a display
inline Reserve per_card(int n, double plain_b, double display_b, const char* set, const char* env) {
    Reserve r;
    if (const char* e = set) {
        std::stringstream ss(e);
        double last = plain_b / 1e9;
        int i = 0;
        for (std::string x; std::getline(ss, x, ',') && i < n; i++) {
            last = std::max(0., atof(x.c_str()));
            r.bytes.push_back(last * 1e9), r.from.push_back(env);
        }
        for (; i < n; i++) r.bytes.push_back(last * 1e9), r.from.push_back(std::string(env) + ", last value repeated");
        return r;
    }
    for (int i = 0; i < n; i++) {
        const Display d = display_of(i);
        r.bytes.push_back(d.on == 1 ? display_b : plain_b);
        r.from.push_back(d.on == 1 ? "default, drives a display: " + d.why : d.on == 0 ? "default" : "default, NVML cannot tell about a display");
    }
    return r;
}
}  // namespace qe_reserve
