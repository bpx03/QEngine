#pragma once
// [d14-200-seedtier] prompt-seeded tier (DSV4_SEEDTIER, default on since [d14-defaults]): host-only pieces, unit-tested in
// tests/test_seedtier.cpp. The engine (engine.cu moe_prefill / prefill) calls them; nothing here touches the GPU.
//
// plan(): which non-resident prompt experts take which pool slots of one layer. Key of an expert = its prompt routing
// count (cumulative over the prompt so far, including a restored prefix), the LFU score breaks ties. Rank order =
// (count desc, score desc, id asc). Seeds = candidates in rank order; victims = replaceable slots, free ones first,
// then residents in reverse rank order (count asc, score asc, id desc; slot asc). Seed i takes the first remaining
// victim it may use (card rule) whose (count, score) is strictly lower (a free slot always): equal keys keep the
// resident. A full rebuild equals the predictor sim's stable top-cap set (seed = prompt count, the score as the tie
// break; seedtier_test replay). Depends only on its inputs (counts, scores, tier state), never on timing.
//
// Blob: the per-layer histograms (current + the prompt-end snapshot's) as a trailer of seq_save's blob.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace seedtier {

// an on / off knob: unset, empty or a number 0 = off (review N3: DSV4_SEEDTIER_LOG=0 meant on)
inline bool env_on(const char* v) { return v && *v && atoi(v) != 0; }
// [d14-defaults] a default-on switch's value (also used for DSV4_CP1 / DSV4_X1A / DSV4_GQ8): unset, empty or blank =
// def; "0", "off", "false", "no" (any case) = off (review dsv4_defaults L1); any other value = on
inline bool env_switch(const char* v, bool def) {
    if (!v) return def;
    while (*v == ' ' || *v == '\t') v++;
    if (!*v) return def;
    char w[8] = {};
    for (int i = 0; i < 7 && v[i] && v[i] != ' ' && v[i] != '\t'; i++) w[i] = (char)((v[i] >= 'A' && v[i] <= 'Z') ? v[i] + 32 : v[i]);
    if (!strcmp(w, "off") || !strcmp(w, "false") || !strcmp(w, "no")) return false;
    if (w[0] >= '0' && w[0] <= '9') return atoi(v) != 0;
    return true;
}

struct Slot {
    int e = -1;            // expert in the slot (-1: free)
    bool ok = false;       // may be (re)filled now: free, or a resident that may be evicted
    int card = 0;          // card the slot lives on
};
struct Pair {
    int e = -1;            // seed expert
    int j = -1;            // index into the layer's slots
};

// ne experts; cnt[ne] prompt counts; score[ne] (nullable) decayed LFU scores (victim tie break); cand[ne] != 0: e may
// be seeded now; scard[ne] (nullable): card that holds e's bytes (-1 any); same_card: a seed only takes a slot on its
// own card (no P2P); mincnt: a seed needs at least this count (>= 1); maxn: at most this many pairs (< 0: no cap)
inline std::vector<Pair> plan(int ne, const int* cnt, const float* score, const uint8_t* cand, const int* scard,
                              const std::vector<Slot>& slots, bool same_card, int mincnt = 1, int maxn = -1) {
    std::vector<Pair> out;
    mincnt = std::max(1, mincnt);
    std::vector<int> seeds;
    for (int e = 0; e < ne; e++)
        if (cand[e] && cnt[e] >= mincnt) seeds.push_back(e);
    std::sort(seeds.begin(), seeds.end(), [&](int a, int b) {
        if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
        const float sa = score ? score[a] : 0.f, sb = score ? score[b] : 0.f;
        if (sa != sb) return sa > sb;
        return a < b;
    });
    std::vector<int> vic;
    for (size_t j = 0; j < slots.size(); j++)
        if (slots[j].ok) vic.push_back((int)j);
    auto vkey_less = [&](int a, int b) {
        const int ea = slots[a].e, eb = slots[b].e;
        if ((ea < 0) != (eb < 0)) return ea < 0;   // free slots first
        if (ea >= 0) {
            if (cnt[ea] != cnt[eb]) return cnt[ea] < cnt[eb];
            const float sa = score ? score[ea] : 0.f, sb = score ? score[eb] : 0.f;
            if (sa != sb) return sa < sb;
            if (ea != eb) return ea > eb;   // the rank order is (count desc, score desc, id asc): victims reverse it
        }
        return a < b;
    };
    std::sort(vic.begin(), vic.end(), vkey_less);
    // a seed replaces a resident only with a strictly higher (count, score): equal keys keep the resident
    auto hotter = [&](int a, int b) {
        if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
        return (score ? score[a] : 0.f) > (score ? score[b] : 0.f);
    };
    std::vector<char> used(vic.size(), 0);
    size_t first = 0;   // first unused victim (all victims before it are used)
    for (int s : seeds) {
        if (maxn >= 0 && (int)out.size() >= maxn) break;
        while (first < vic.size() && used[first]) first++;
        if (first >= vic.size()) break;
        // the coldest victim this seed may use; victims are ascending, so the first usable one is the best
        int pick = -1;
        for (size_t i = first; i < vic.size(); i++) {
            if (used[i]) continue;
            const Slot& v = slots[vic[i]];
            if (v.e >= 0 && !hotter(s, v.e)) break;   // no colder victim left for this seed (nor for later seeds)
            if (same_card && scard && scard[s] >= 0 && v.card != scard[s]) continue;
            pick = (int)i;
            break;
        }
        if (pick < 0) {
            // without the card rule nothing colder is left for any later (colder or equal) seed either
            if (!same_card || !scard) break;
            continue;
        }
        used[pick] = 1;
        out.push_back({s, vic[pick]});
    }
    return out;
}

// ---- histogram trailer of the sequence blob (only written / accepted with DSV4_SEEDTIER on)
constexpr uint32_t BLOB_MAGIC = 0x31544453u;   // "SDT1"
struct BlobHdr {
    uint32_t magic = BLOB_MAGIC;
    int32_t nl = 0, ne = 0, has_snap = 0;
};
inline size_t blob_bytes(int nl, int ne) { return sizeof(BlobHdr) + (size_t)2 * nl * ne * sizeof(int32_t); }
// cur / snap: [nl * ne] (snap may be empty: written as zeros, has_snap 0)
inline void blob_write(uint8_t* o, int nl, int ne, const std::vector<int>& cur, const std::vector<int>& snap) {
    BlobHdr h;
    h.nl = nl;
    h.ne = ne;
    h.has_snap = (int)snap.size() == nl * ne;
    memcpy(o, &h, sizeof h);
    o += sizeof h;
    const size_t n = (size_t)nl * ne;
    for (size_t i = 0; i < n; i++) {
        const int32_t v = i < cur.size() ? cur[i] : 0;
        memcpy(o + i * 4, &v, 4);
    }
    o += n * 4;
    for (size_t i = 0; i < n; i++) {
        const int32_t v = h.has_snap ? snap[i] : 0;
        memcpy(o + i * 4, &v, 4);
    }
}
// false: not a trailer of this shape (the caller keeps its histograms empty)
inline bool blob_read(const uint8_t* p, size_t n, int nl, int ne, std::vector<int>& cur, std::vector<int>& snap) {
    if (n != blob_bytes(nl, ne)) return false;
    BlobHdr h;
    memcpy(&h, p, sizeof h);
    if (h.magic != BLOB_MAGIC || h.nl != nl || h.ne != ne) return false;
    p += sizeof h;
    const size_t m = (size_t)nl * ne;
    cur.resize(m);
    for (size_t i = 0; i < m; i++) memcpy(&cur[i], p + i * 4, 4);
    p += m * 4;
    if (h.has_snap) {
        snap.resize(m);
        for (size_t i = 0; i < m; i++) memcpy(&snap[i], p + i * 4, 4);
    } else
        snap.clear();
    return true;
}

}  // namespace seedtier
