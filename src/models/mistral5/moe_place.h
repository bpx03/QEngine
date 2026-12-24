// The routed experts by place (one card; a test build of three cards: -DM5_XTAB). No CUDA here: tests/mistral5_place_unit.cpp compiles it.
// A HALF is w1 or w2 of one expert of one MoE layer (the MTP layer's are the last layer): both have the same bytes, so one range of equal PLACES holds them all. A place is a
// card slot or a home in pinned host memory that the card can read where it lies; a kernel gets to a half by `base + place x bytes`, and the place comes from a table of 16-bit
// numbers that the router's job reads (kernels/moe_tab.cuh). No kernel computes an address from an expert's id, and the order of the places means nothing.
// The rule that keeps every text right whatever a policy does: every half has at least one COMPLETE place, and the table points at one of them. So a slot is
//   free, or
//   sole: its half has no home. To give it up: copy it into a spare home (out_begin), move the table when the copy has landed (out_done), only then use the slot again;
//   copy: its half's home stays valid. Dropped at once (drop): table back to the home; the slot may be written again behind the last launch that could read it.
// A half comes onto the card by in_begin (copy home -> a free slot) and in_done (table to the slot; as sole its home becomes a spare one).
// One host thread calls these, at step and block boundaries; what it has to copy and which table words changed it gets back, and it orders both by streams
// (a table word is sent behind the copy that makes its place complete, and a place is overwritten only behind the table word that leads away from it).
#pragma once
#include <cstdint>
#include <vector>

namespace m5 {
constexpr int XP_NONE = 0xffff;                           // no place (a table never holds it)
enum XKind : unsigned char { XK_NONE, XK_SLOT, XK_HOME }; // of a place: not mapped (lent to the driver), on the card, in host memory
enum XState : unsigned char { XS_FREE, XS_SOLE, XS_COPY, XS_IN, XS_OUT };   // of a slot; IN: a copy is filling it, OUT: its sole half is on its way to a home
struct XCopy { int from, to; };                           // places: the bytes of `from` go to `to`
struct XMap {
    int halves = 0;
    std::vector<uint16_t> at;                             // [half] the place the table points at: what the card's table holds (the host mirror)
    std::vector<int> home, slot;                          // [half] its home, its slot; -1: none. A half that is IN or OUT has both, but only the one `at` names is complete
    std::vector<int> who;                                 // [place] the half that lies or lands there, -1: nobody
    std::vector<unsigned char> kind, st;                  // [place] XKind; XState (slots)
    std::vector<int> free_slot, spare_home;               // places without a half
    std::vector<int> changed;                             // halves whose table word changed since take_changed()
    int places() const { return (int)who.size(); }
    int count(XState s) const { int n = 0; for (int p = 0; p < places(); p++) n += kind[p] == XK_SLOT && st[p] == s; return n; }
    // `slots` card slots (places 0 ..), then homes. order: halves, the most wanted first: the first slots - copies of them lie sole on the card, the next `copies` have a slot and a home,
    // the others a home; `spare` homes more. The table is complete from the start: the loader writes every half to the place(s) this names
    bool init(int n, int slots, int copies, int spare, const std::vector<int>& order, int gap = 0) {   // gap: places between the slots and the homes that are not used (the homes begin at a chunk of the range)
        if ((int)order.size() != n || slots < 0 || copies < 0 || copies > slots || spare < 0) return false;
        const int on = slots < n ? slots : n, cp = copies < on ? copies : on, sole = on - cp, homes = n - sole + spare;
        if (slots + gap + homes >= XP_NONE || gap < 0) return false;
        halves = n, at.assign(n, XP_NONE), home.assign(n, -1), slot.assign(n, -1);
        who.assign(slots + gap + homes, -1), kind.assign(slots + gap + homes, XK_HOME), st.assign(slots + gap + homes, XS_FREE);
        free_slot.clear(), spare_home.clear(), changed.clear();
        for (int p = 0; p < slots + gap; p++) kind[p] = p < slots ? XK_SLOT : XK_NONE;
        int h = slots + gap;
        for (int i = 0; i < n; i++) {
            const int x = order[i];
            if (x < 0 || x >= n || at[x] != XP_NONE) return false;
            if (i < on) slot[x] = i, who[i] = x, st[i] = i < sole ? XS_SOLE : XS_COPY, at[x] = (uint16_t)i;
            if (i >= sole) { home[x] = h, who[h] = x; if (i >= on) at[x] = (uint16_t)h; h++; }
        }
        for (int p = slots - 1; p >= on; p--) free_slot.push_back(p);
        for (int p = slots + gap + homes - 1; p >= h; p--) spare_home.push_back(p);
        return true;
    }
    std::vector<int> take_changed() { std::vector<int> v; v.swap(changed); return v; }
    // ---- a half comes onto the card
    bool in_begin(int x, XCopy& c) {                      // false: it has a slot already, or no slot is free
        if (slot[x] >= 0 || home[x] < 0 || free_slot.empty()) return false;
        const int s = free_slot.back();
        free_slot.pop_back();
        slot[x] = s, who[s] = x, st[s] = XS_IN, c = {home[x], s};
        return true;
    }
    void in_done(int x, bool sole) {                      // its copy has landed
        const int s = slot[x];
        st[s] = sole ? XS_SOLE : XS_COPY, at[x] = (uint16_t)s, changed.push_back(x);
        if (sole) who[home[x]] = -1, spare_home.push_back(home[x]), home[x] = -1;   // (the home may be written again behind this table word)
    }
    // ---- a half leaves the card
    bool drop(int x) {                                    // a copy: at once. The slot is free; write it only behind this table word and the last launch that read the old one
        const int s = slot[x];
        if (s < 0 || st[s] != XS_COPY) return false;
        at[x] = (uint16_t)home[x], changed.push_back(x), slot[x] = -1, who[s] = -1, st[s] = XS_FREE, free_slot.push_back(s);
        return true;
    }
    bool out_begin(int x, XCopy& c) {                     // a sole one: into a spare home first. false: not sole, or no spare home (pin more: add_homes)
        const int s = slot[x];
        if (s < 0 || st[s] != XS_SOLE || spare_home.empty()) return false;
        const int h = spare_home.back();
        spare_home.pop_back();
        home[x] = h, who[h] = x, st[s] = XS_OUT, c = {s, h};
        return true;
    }
    void out_done(int x) {                                // its copy has landed in the home
        const int s = slot[x];
        at[x] = (uint16_t)home[x], changed.push_back(x), slot[x] = -1, who[s] = -1, st[s] = XS_FREE, free_slot.push_back(s);
    }
    // a sole half gets a home and keeps its slot (it becomes a copy, which can be given up at once): the same copy as out_begin
    void keep_done(int x) { st[slot[x]] = XS_COPY; }
    // ---- the range changes
    int add_homes(int n) {                                // n more places behind the last, as spare homes; the first of them, -1: the numbers are used up
        const int p0 = places();
        if (p0 + n >= XP_NONE) return -1;
        who.resize(p0 + n, -1), kind.resize(p0 + n, XK_HOME), st.resize(p0 + n, XS_FREE);
        for (int p = p0 + n - 1; p >= p0; p--) spare_home.push_back(p);
        return p0;
    }
    bool lend(int p) {                                    // a free slot leaves the range (its memory goes to the driver); false: not free
        if (kind[p] != XK_SLOT || st[p] != XS_FREE || who[p] >= 0) return false;
        for (size_t i = 0; i < free_slot.size(); i++) if (free_slot[i] == p) { free_slot.erase(free_slot.begin() + i); kind[p] = XK_NONE; return true; }
        return false;
    }
    void give_back(int p) { if (kind[p] == XK_NONE) kind[p] = XK_SLOT, st[p] = XS_FREE, free_slot.push_back(p); }
    // ---- what must hold between any two calls; 0: all of it, else the number of the broken rule (the unit test)
    int broken() const {
        std::vector<int> seen(places(), 0);
        for (int x = 0; x < halves; x++) {
            const int p = at[x], s = slot[x], h = home[x];
            if (p == XP_NONE || p >= places() || who[p] != x || kind[p] == XK_NONE) return 1;          // the table points at a place of this half
            if (p != s && p != h) return 2;
            if (s >= 0 && (kind[s] != XK_SLOT || who[s] != x || st[s] == XS_FREE)) return 3;
            if (h >= 0 && (kind[h] != XK_HOME || who[h] != x)) return 4;
            if (s < 0 && h < 0) return 5;                                                              // a half without a place
            if (s >= 0 && st[s] == XS_IN && p != h) return 6;                                          // the table points at a complete place: not at a slot that is being filled,
            if (s >= 0 && st[s] == XS_OUT && p != s) return 7;                                         // nor at a home that is being written
            if (s >= 0 && st[s] == XS_SOLE && h >= 0) return 8;
            if (s >= 0 && st[s] == XS_COPY && h < 0) return 9;
            if (s >= 0) seen[s]++;
            if (h >= 0) seen[h]++;
        }
        for (int p : free_slot) { if (kind[p] != XK_SLOT || st[p] != XS_FREE || who[p] >= 0) return 10; seen[p]++; }
        for (int p : spare_home) { if (kind[p] != XK_HOME || who[p] >= 0) return 11; seen[p]++; }
        for (int p = 0; p < places(); p++) if (seen[p] != (kind[p] == XK_NONE ? 0 : 1)) return 12;    // every place has one owner or stands in one list
        return 0;
    }
};
// A half's number: layer (MoE layers in their order, the MTP layer's last), expert, w1 or w2
constexpr int xhalf(int layer, int expert, int w2, int nexp) { return (layer * nexp + expert) * 2 + w2; }
}  // namespace m5
