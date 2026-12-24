// Host-only parts of Glimmer's image tower (src/models/glimmer/vision_{resize,layout,cache}.h); driven by test_glimmer_vision.py.
//   glimmer_vision_unit resize W H OW OH < rgb > rgb     glimmer_vision_unit cells W H MAX     glimmer_vision_unit self
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include "../src/models/glimmer/vision_cache.h"
#include "../src/models/glimmer/vision_layout.h"
#include "../src/models/glimmer/vision_resize.h"
using namespace glv;
static int bad = 0;
static void is(bool ok, const char* what) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }

int main(int ac, char** av) {
    if (ac == 6 && !strcmp(av[1], "resize")) {
        const int w = atoi(av[2]), h = atoi(av[3]), ow = atoi(av[4]), oh = atoi(av[5]);
        std::vector<uint8_t> a((size_t)w * h * 3), b((size_t)ow * oh * 3);
        if (fread(a.data(), 1, a.size(), stdin) != a.size()) return 2;
        resize(a.data(), w, h, b.data(), ow, oh, 6);
        fwrite(b.data(), 1, b.size(), stdout);
        return 0;
    }
    if (ac == 5 && !strcmp(av[1], "cells")) { int r, c; cells(atoi(av[2]), atoi(av[3]), abs(atoi(av[4])), r, c, atoi(av[4]) < 0 ? 56 : 28); printf("%d %d\n", r, c); return 0; }
    std::mt19937 rng(3);
    // ---- layouts: every weight can be read back the way a warp lane reads it
    {
        const int N = 256, K = 128;
        std::vector<uint8_t> q((size_t)N * K / 2), q8((size_t)N * K);
        std::vector<uint16_t> s(N * K / 32), o(N * K / 32), d((size_t)N * K);
        for (auto* v : {&q, &q8}) for (auto& x : *v) x = (uint8_t)rng();
        for (auto* v : {&s, &o}) for (auto& x : *v) x = (uint16_t)rng();
        for (auto& x : d) x = (uint16_t)(0x3c00 + (rng() & 0x80ff));                     // bf16 that fp16 holds
        Src a; a.q = q.data(), a.s = s.data(), a.o = o.data();
        Src b; b.q = q8.data(), b.s = s.data();
        Src c; c.bf = d.data();
        int e4 = 0, e8 = 0, ef = 0;
        for (int wt : {W_I4, W_I8, W_F16}) {
            std::vector<char> w(mat_bytes(wt, N, K));
            pack_tiles(wt, wt == W_I4 ? a : wt == W_I8 ? b : c, K, 0, N / 16, wide_col, w.data());
            for (int r = 0; r < N; r++) for (int k = 0; k < K; k++) {
                const int src = wide_col(r), x = k & 63, t = x >> 4, st = x >> 2 & 3, h = x >> 1 & 1, e = x & 1, g = r & 7, half = r >> 3 & 1;
                const char* tl = w.data() + ((size_t)(r / 128 * (K / 64) + k / 64) * 8 + r / 16 % 8) * tile_bytes(wt);
                const char* l = tl + (g * 4 + t) * code_lane(wt);
                const uint16_t* z = (const uint16_t*)(tl + code_bytes(wt) + (g * 2 + (t >> 1)) * scale_lane(wt));
                if (wt == W_I4) {
                    uint32_t v; memcpy(&v, l + st * 4, 4);
                    e4 += (int)(v >> 4 * (half + 2 * h + 4 * e) & 15) != (q[(size_t)src * K / 2 + k / 2] >> 4 * (k & 1) & 15) || z[half * 2] != s[src * K / 32 + k / 32] || z[half * 2 + 1] != o[src * K / 32 + k / 32];
                } else if (wt == W_I8) e8 += (int8_t)((uint8_t)l[st * 8 + h * 4 + 2 * e + half] ^ 0x80) != (int8_t)q8[(size_t)src * K + k] || z[half] != s[src * K / 32 + k / 32];
                else ef += h2f(((const uint16_t*)l)[st * 8 + (half + 2 * h) * 2 + e]) != bf2f(d[(size_t)src * K + k]);
            }
        }
        is(!e4, "INT4 tiles"), is(!e8, "INT8 tiles"), is(!ef, "fp16 tiles");
        std::set<int> u, p, pc;
        for (int r = 0; r < 1536; r++) u.insert(wide_col(r)), p.insert(pair_row(r)), pc.insert(pair_col(r));
        is(u.size() == 1536 && p.size() == 1536 && pc.size() == 1536 && *u.rbegin() == 1535 && *p.rbegin() == 1535 && *pc.rbegin() == 1535, "row orders are permutations");
        bool pr = true;
        for (int r = 0; r < 1536; r++) if (!(r & 8)) pr &= pair_row(r + 8) == pair_row(r) + 48 && pair_row(r) % 96 < 48 && pair_col(r + 8) == pair_col(r) + 1;
        is(pr, "rotary pairs: rows g, g + 8 are dimensions j, j + 48, side by side in memory");
        std::set<size_t> vs;
        for (int i = 0; i < 128; i++) for (int k = 0; k < 1536; k++) vs.insert(val_pos(i, k));
        bool run = true;
        for (int n = 0; n < 8; n++) for (int t = 0; t < 4; t++) for (int e = 0; e < 2; e++) run &= val_pos(8 * n + 2 * t + e, 13) == val_pos(2 * t, 13) + 2 * n + e;
        is(vs.size() == 128 * 1536 && *vs.rbegin() == 128 * 1536 - 1 && run, "values: a permutation, a thread's 16 patches side by side");
        int eh = 0;
        for (int i = 0; i < 65536; i++) if ((i >> 10 & 31) != 31) eh += f2h(h2f((uint16_t)i)) != i;
        is(!eh && f2h(1e-8f) == 0 && f2h(65535.f) == 0x7c00 && f2h(1.00048828125f) == 0x3c00 && f2h(1.00146484375f) == 0x3c02, "fp16 conversion, ties to even");
    }
    // ---- a pair of video frames: every patch once, window by window, the 16 patches of a row together and in the order its mean and its merge want
    {
        bool once = true, rows = true, wins = true;
        for (auto [gh, gw] : {std::pair{32, 32}, {18, 56}, {2, 2}, {2, 40}, {34, 6}}) {
            std::vector<std::pair<int, int>> at;
            video_order(gh, gw, [&](int y, int x) { at.push_back({y, x}); });
            std::set<std::pair<int, int>> s(at.begin(), at.end());
            once &= (int)at.size() == gh * gw * 4 && s.size() == at.size() && s.rbegin()->first == 2 * gh - 1;
            for (size_t p = 0; p < at.size(); p++) {
                const auto [y0, x0] = at[p / 16 * 16];
                const int c = p % 16 / 4, a = p % 4;
                rows &= !(y0 % 4) && !(x0 % 4) && at[p] == std::pair{y0 + 2 * (c >> 1) + (a >> 1), x0 + 2 * (c & 1) + (a & 1)};
                if (p) { const auto w = [&](size_t q) { return at[q].first / 32 * 1000 + at[q].second / 32; }; wins &= w(p) >= w(p - 1); }
            }
        }
        is(once, "video: every patch of a pair once"), is(rows, "video: a row's four cells, a cell's four patches"), is(wins, "video: window after window");
    }
    // ---- threads
    {
        std::vector<int> hit(1000);
        on_threads(7, 1000, [&](int a, int b) { for (int i = a; i < b; i++) hit[i]++; });
        is(std::count(hit.begin(), hit.end(), 1) == 1000, "every item once");
        bool caught = false;
        try { on_threads(4, 100, [](int a, int) { if (a >= 50) throw std::bad_alloc(); }); } catch (const std::bad_alloc&) { caught = true; }
        is(caught, "no memory in a thread: an exception for the caller, not the end of the process");
    }
    // ---- keys of images: the product in parts (a compiler without 128-bit integers) gives the same key
#ifdef __SIZEOF_INT128__
    {
        std::mt19937_64 r(9);
        int wrong = 0;
        for (int i = 0; i < 200000; i++) { const uint64_t x = r() >> (i % 64), y = i % 5 ? r() : ~0ull >> (i % 64); wrong += mul_fold(x, y) != mul_fold_parts(x, y); }
        is(!wrong, "keys: 128-bit products in parts");
    }
#endif
    // ---- cache
    {
        int slabs = 0, most = 99;
        Cache c(2);
        auto place = [&](const Key& k, int n) {                                         // as Vision::submit: a slab more, or an image less
            for (;;) {
                if (auto e = c.add(k, n)) return e;
                if (slabs < most) c.grow(), slabs++;
                else if (!c.evict()) return std::shared_ptr<Entry>();
            }
        };
        auto mk = [&](uint64_t k, int n, Entry::State st = Entry::Ready) { auto e = place({k, 1}, n); if (e) e->st = st; return e; };
        auto a = mk(1, 4000), b = mk(2, 4000), d = mk(3, 4096);
        is(slabs == 2 && a->slab == 0 && b->slab == 0 && d->slab == 1, "images fill a slab before the next one is taken");
        c.find({1, 1});
        auto e = mk(4, 4096);                                                           // fits beside d
        auto f = mk(5, 3000);                                                           // no place: image 2 is the oldest
        is(slabs == 2 && e->slab == 1 && !c.find({2, 1}) && c.find({1, 1}) && f->slab == 0 && f->at >= 4000, "the least recently used image leaves first");
        for (int k : {1, 3, 4, 5}) c.find({(uint64_t)k, 1})->refs = 1;
        auto g = mk(6, 4096);
        is(slabs == 3 && g && c.find({1, 1}) && c.find({3, 1}), "images in use never leave: the limit gives way");
        for (int k : {1, 3, 4, 5}) c.find({(uint64_t)k, 1})->refs = 0;
        most = 3;
        std::vector<std::shared_ptr<Entry>> v;
        for (int i = 0; i < 40; i++) v.push_back(mk(100 + i, 1 + (int)(rng() % 4096)));
        std::set<std::pair<int, int>> used;
        bool over = false;
        for (auto& x : v) if (c.find(x->key) == x) for (int i = 0; i < x->n; i++) over |= !used.insert({x->slab, x->at + i}).second || x->at + x->n > SLAB;
        is(!over && slabs == 3, "places never overlap or cross a slab");
        {
            Cache w(1);
            w.grow();
            auto p = w.add({1, 1}, 256, 362), q = w.add({2, 1}, 256, 362), r = w.add({3, 1}, 4096);
            const bool apart = p->n == 256 && q->at == 362 && r->at == 724;
            for (auto& x : {p, q, r}) x->st = Entry::Ready, x->place = x->n;
            auto s = w.add({4, 1}, 106);
            is(apart && s && s->at == 256 && w.add({5, 1}, 3000), "a pair keeps room for its pixels, and gives it back with its rows");
        }
        for (auto& x : v) x->st = Entry::Running;
        for (int i = 0; i < 9; i++) if (auto x = place({500 + (uint64_t)i, 1}, 4096)) x->refs = 1;
        is(!place({900, 1}, 4096), "no host memory and nothing to remove: null, not a crash");
    }
    {
        Cache c(1);
        std::vector<std::shared_ptr<Entry>> v;
        for (uint64_t k = 1; k <= 6; k++) { auto e = c.add({k, 1}, 4096); if (!e) c.grow(), e = c.add({k, 1}, 4096); e->refs = 1, e->st = Entry::Ready, v.push_back(e); }
        is(c.slabs() == 3 && c.shrink() < 0, "over the limit with every image in use: nothing leaves");
        v[2]->refs = v[3]->refs = v[4]->refs = 0;
        is(c.shrink() == 1 && c.slabs() == 2 && c.shrink() < 0 && !c.find({3, 1}) && c.find({5, 1}), "a slab that no job needs leaves, one with an image in use stays");
        is(c.grow() == 1 && c.add({7, 1}, 4096)->slab == 1 && v[5]->slab == 2, "its number is given again, the others keep theirs");
        for (auto& e : v) e->refs = 0;
        auto old = c.find({7, 1});
        old->st = Entry::Failed;
        c.drop(old);
        auto now = c.add({8, 1}, 4096);
        c.drop(old);
        is(now->slab == old->slab && now->at == old->at && c.find({8, 1}) == now && c.add({9, 1}, 4096)->at != now->at, "an image that left twice does not take the next one's place with it");
        c.find({8, 1})->refs = 1;
        while (c.shrink() >= 0) {}
        is(c.slabs() == 1 && c.find({8, 1}), "down to the limit");
    }
    printf("%d failed\n", bad);
    return bad != 0;
}
