#pragma once
// [d14-200-i1-link] link lane, host logic (no CUDA; unit test tests/test_linklane.cpp). The engine (engine.cu,
// DSV4_LINKLANE=dev) predicts layer l's experts at layer l-1's MoE (early router GEMV, ridge weights), and a host thread
// picks the most likely cold experts of the pass (this file: calibration head, union probability, pick, card
// assignment, ring of pull slots), pulls them host -> card into ring slots and publishes the list; the device patches
// the card's pool table for the layer, so the pool kernels compute them and the CPU lane skips them.
// Everything here depends only on ids, logits and counters (never on timing): the pick, the cards and the ring slots
// of a run are reproducible.
//
// Predictor file (tools/dsv4/predict/link_export.py): "LKP1", int32 version 1, NL, NE, D; per layer t = 1..NL-1:
// int32 t, float ridge_head[35], float raw_head[35] (w[34], p_out), float gb[NE], bf16 W[NE * D], float bias[NE].
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace linklane {
constexpr int NE = 384, NL = 40, D = 5120, TOP = 32, MAXN = 4, MAXC = 3;
constexpr int IW = 32;      // intent words per layer: [0] seq, [1] n, then n x {e, card, lidx, ring, use}
constexpr int IE = 5;
static_assert(2 + MAXN * IE <= IW, "intent words");

// R8 review M4: the link lane aborts in its first passes (a device wait for the predicted ids traps, registry
// [d14-200-i1-link]), so a plain DSV4_LINKLANE=1 no longer turns it on. Value of DSV4_LINKLANE: 0 = off (unset, "",
// "0"), 1 = asked for but refused (any other value: the engine warns at start and runs with it off), 2 = on ("dev":
// development runs only, until the abort is fixed)
inline int env_mode(const char* v) {
    if (!v || !*v || !strcmp(v, "0")) return 0;
    return strcmp(v, "dev") ? 1 : 2;
}

struct Head {
    double w[34] = {};   // rank 0..31, margin, margin^2
    double p_out = 0.0;  // P(chosen) outside the top 32
};
struct PredFile {
    bool has[NL] = {};
    Head ridge[NL], raw[NL];
    std::vector<float> gb[NL], bias[NL];
    std::vector<uint16_t> W[NL];   // bf16 [NE][D] (empty when not loaded)
};
// read the file; weights = also the ridge matrices (else only heads / gb); false + err on any format problem
inline bool load(const char* path, PredFile& P, bool weights, std::string* err) {
    FILE* f = fopen(path, "rb");
    if (!f) { if (err) *err = std::string("cannot open ") + path; return false; }
    auto fail = [&](const char* m) { if (err) *err = m; fclose(f); return false; };
    char mg[4];
    int32_t h[4];
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "LKP1", 4) || fread(h, 4, 4, f) != 4) return fail("bad magic / header");
    if (h[0] != 1 || h[1] != NL || h[2] != NE || h[3] != D) return fail("unexpected version or shape");
    for (int k = 1; k < NL; k++) {
        int32_t t;
        float hr[35], hw[35];
        if (fread(&t, 4, 1, f) != 1 || t != k) return fail("layer order");
        if (fread(hr, 4, 35, f) != 35 || fread(hw, 4, 35, f) != 35) return fail("short heads");
        for (int i = 0; i < 34; i++) { P.ridge[t].w[i] = hr[i]; P.raw[t].w[i] = hw[i]; }
        P.ridge[t].p_out = hr[34];
        P.raw[t].p_out = hw[34];
        P.gb[t].resize(NE);
        if (fread(P.gb[t].data(), 4, NE, f) != (size_t)NE) return fail("short gb");
        if (weights) {
            P.W[t].resize((size_t)NE * D);
            if (fread(P.W[t].data(), 2, (size_t)NE * D, f) != (size_t)NE * D) return fail("short weights");
        } else if (fseek(f, (long)NE * D * 2, SEEK_CUR)) {
            return fail("short weights");
        }
        P.bias[t].resize(NE);
        if (fread(P.bias[t].data(), 4, NE, f) != (size_t)NE) return fail("short bias");
        P.has[t] = true;
    }
    fclose(f);
    return true;
}

inline double softplus(double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); }
// one row of logits z (the router's pre-activation): p[e] = calibrated P(e among the row's 6 choices); intop[e] = 1 for
// the top 32 by choice score (sqrt(softplus(z)) + gb, descending, ties by lower id)
inline void row_probs(const float* z, const float* gb, const Head& h, double* p, uint8_t* intop) {
    double c[NE];
    int ord[NE];
    for (int e = 0; e < NE; e++) {
        c[e] = std::sqrt(softplus((double)z[e])) + (double)gb[e];
        if (c[e] != c[e]) c[e] = -INFINITY;   // NaN last
        ord[e] = e;
    }
    std::partial_sort(ord, ord + TOP, ord + NE, [&](int a, int b) { return c[a] > c[b] || (c[a] == c[b] && a < b); });
    for (int e = 0; e < NE; e++) { p[e] = h.p_out; intop[e] = 0; }
    const double v5 = c[ord[5]];
    for (int k = 0; k < TOP; k++) {
        const double mg = c[ord[k]] - v5;
        const double a = h.w[k] + h.w[32] * mg + h.w[33] * mg * mg;
        p[ord[k]] = 1.0 / (1.0 + std::exp(-a));
        intop[ord[k]] = 1;
    }
}
// the pick of a pass: rows z [R][NE]; candidates = experts in some row's top 32 with ok[e] (pullable); union
// probability pu = 1 - prod_r (1 - p_r); the best N by (pu desc, id asc) with pu >= pmin. Returns the count.
inline int pick(const float* z, int R, const float* gb, const Head& h, const uint8_t* ok, int N, double pmin, int* ids,
                double* pu_out) {
    double q[NE], p[NE];
    uint8_t it[NE], cand[NE] = {};
    for (int e = 0; e < NE; e++) q[e] = 1.0;
    for (int r = 0; r < R; r++) {
        row_probs(z + (size_t)r * NE, gb, h, p, it);
        for (int e = 0; e < NE; e++) {
            q[e] *= 1.0 - p[e];
            cand[e] |= it[e];
        }
    }
    int c[NE], n = 0;
    double pu[NE];
    for (int e = 0; e < NE; e++) {
        pu[e] = 1.0 - q[e];
        if (cand[e] && ok[e] && pu[e] >= pmin) c[n++] = e;
    }
    std::sort(c, c + n, [&](int a, int b) { return pu[a] > pu[b] || (pu[a] == pu[b] && a < b); });
    n = std::min(n, std::min(N, MAXN));
    for (int i = 0; i < n; i++) {
        ids[i] = c[i];
        if (pu_out) pu_out[i] = pu[c[i]];
    }
    return n;
}
// cards for n new pulls: rotation over the eligible cards from the running counter, at most cap[j] per card (free ring
// slots of the card for this layer). Returns how many got a card (the first ones, in pick order); ctr += that count.
inline int assign(int n, const int* elig, int nelig, const int* cap, long& ctr, int* card) {
    int used[MAXC] = {}, k = 0;
    for (int i = 0; i < n && nelig > 0; i++) {
        int got = -1;
        for (int t = 0; t < nelig; t++) {
            const int j = elig[(ctr + k + t) % nelig];
            if (used[j] < cap[j]) { got = j; break; }
        }
        if (got < 0) break;
        used[got]++;
        card[i] = got;
        k++;
    }
    ctr += k;
    return k;
}

// ring geometry on one card: the slots are pool bytes from offset a0 on (stolen pool slots of the last layer, so a0 >=
// every layer's region start ploff[l]); the pool kernels address base_l + lidx * xb[l], so layer l's copy of ring slot r
// sits at the first multiple of xb[l] past ploff[l] at or after the start of window r. Windows are disjoint (each one
// spans the largest layer's placement). Fills lidx / off [nr][nl] (off from the pool start); returns the bytes used
// from a0, or 0 when a0 lies below some layer's region.
inline size_t geom(const size_t* ploff, const size_t* xb, int nl, size_t a0, int nr, std::vector<long long>& lidx,
                   std::vector<size_t>& off) {
    lidx.assign((size_t)nr * nl, -1);
    off.assign((size_t)nr * nl, 0);
    size_t w = a0;
    for (int r = 0; r < nr; r++) {
        size_t span = 0;
        for (int l = 0; l < nl; l++) {
            if (w < ploff[l] || xb[l] == 0) return 0;
            const size_t k = (w - ploff[l] + xb[l] - 1) / xb[l];
            const size_t o = ploff[l] + k * xb[l];
            lidx[(size_t)r * nl + l] = (long long)k;
            off[(size_t)r * nl + l] = o;
            span = std::max(span, o + xb[l] - w);
        }
        w += span;
    }
    return w - a0;
}

// review M3 / H3: who computes a published pull. A card patches its table (k_link_apply / k_link_revert run on it) iff
// it has a ring (rok) and, for the layer's owner card, pool slots of its own (the owner runs no pool GEMV without them);
// the same rule gives the cards pulls (lk_init elig), so every published entry has exactly one patching card.
inline bool card_patches(bool rok, bool owner, bool owner_ndyn) { return rok && (!owner || owner_ndyn); }
// entries of a published list it (IW words) that card `card` enters into its table (as k_link_apply), -> e[], count
inline int patch_set(const int* it, int card, int* e) {
    const int n = std::min(it[1], MAXN);
    int k = 0;
    for (int i = 0; i < n; i++)
        if (it[2 + i * IE + 1] == card) e[k++] = it[2 + i * IE];
    return k;
}
// experts the decode thread leaves off the lane (as lk_list)
inline int skip_set(const int* it, int* e) {
    const int n = std::min(it[1], MAXN);
    for (int i = 0; i < n; i++) e[i] = it[2 + i * IE];
    return n;
}

// ring of pull slots: nr per card. A use = one copy of (layer, expert) into a slot; it is "issued" once its copy and
// landing record are enqueued. A slot is taken in cursor order, skipping the slots that hold this layer's pulls of the
// same pass (a re-used pull of an earlier pass that the layer picks again keeps its slot, no new copy).
struct Use {
    int l = -1, e = -1, seq = -1;   // seq = the last pass that published it (release = that pass's revert)
    int use = 0;                    // id of the copy (device landing flag value)
    bool issued = false;
    uint8_t d2d = 0;                // engine: cards with a VRAM -> VRAM copy out of this slot not yet waited for
};
struct Ring {
    int nc = 0, nr = 0;
    std::vector<Use> u;   // [card][ring]
    std::vector<int> cur;
    int uses = 0;
    void init(int ncards, int nring) {
        nc = ncards;
        nr = nring;
        u.assign((size_t)nc * nr, Use{});
        cur.assign(nc, 0);
        uses = 0;
    }
    Use& at(int j, int r) { return u[(size_t)j * nr + r]; }
    const Use& at(int j, int r) const { return u[(size_t)j * nr + r]; }
    // the slot of (l, e) with an issued copy (latest), -1 none
    int find(int l, int e, int* j) const {
        for (int c = 0; c < nc; c++)
            for (int r = 0; r < nr; r++) {
                const Use& x = at(c, r);
                if (x.issued && x.l == l && x.e == e) { *j = c; return r; }
            }
        return -1;
    }
    // slots of card j held by (l, seq) = this layer's pulls of this pass
    int held(int j, int l, int seq) const {
        int n = 0;
        for (int r = 0; r < nr; r++) n += at(j, r).l == l && at(j, r).seq == seq;
        return n;
    }
    // the slot holding (l, e), issued or not yet (its copy may still be queued), -1 none
    int find_any(int l, int e, int* j) const {
        for (int c = 0; c < nc; c++)
            for (int r = 0; r < nr; r++) {
                const Use& x = at(c, r);
                if (x.l == l && x.e == e) { *j = c; return r; }
            }
        return -1;
    }
    // re-publish (l, e) in pass seq if a slot holds it (issued or queued: the device waits for its landing word either
    // way), so the pick and the ring depend only on earlier picks, never on how far the copies are (review M2)
    int renew(int l, int e, int seq, int* j) {
        const int r = find_any(l, e, j);
        if (r >= 0) at(*j, r).seq = seq;
        return r;
    }
    // a new use of card j for (l, e) in pass seq. Slots held by this layer in this pass are never taken. Among the
    // others (review L5): empty first, then dead contents (an older pass's pull of a layer <= l, which this pass did not
    // keep), then this pass's pulls of earlier layers (a release wait), last an older pass's pull of a later layer (it
    // may still be kept when this pass reaches that layer); ties in cursor order. *prev = the occupant before (the new
    // copy waits for its release); -1 when no slot is free
    static int take_rank(const Use& x, int l, int seq) {
        if (x.l < 0) return 0;
        if (x.seq < seq && x.l <= l) return 1;
        if (x.seq == seq) return 2;
        return 3;
    }
    int take(int j, int l, int e, int seq, Use* prev) {
        int best = -1, bk = 99;
        for (int t = 0; t < nr; t++) {
            const int r = (cur[j] + t) % nr;
            const Use& x = at(j, r);
            if (x.l == l && x.seq == seq) continue;
            const int k = take_rank(x, l, seq);
            if (k < bk) { bk = k; best = r; }
        }
        for (int t = 0; t < nr && best >= 0; t++) {
            const int r = best;
            Use& x = at(j, r);
            if (prev) *prev = x;
            const uint8_t d2d = x.d2d;
            x = Use{};
            x.l = l;
            x.e = e;
            x.seq = seq;
            x.use = ++uses;
            x.d2d = d2d;
            cur[j] = (r + 1) % nr;
            return r;
        }
        return -1;
    }
    void clear() {   // the slots' bytes are no longer the experts (tier reset wrote them): forget the contents
        for (Use& x : u) {
            const uint8_t d = x.d2d;
            x = Use{};
            x.d2d = d;
        }
    }
};
}  // namespace linklane
