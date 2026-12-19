// [dsv4-vram-headroom] the DSV4 VRAM guard gives pool memory back again after a context loan returned (memory_guard.h, the
// code vram_guard and lz_shrink run). Zones of 3 layers, 6 slots each, 1 chunk per slot: the context borrows the top chunks,
// the guard takes the rest and has nothing left, the loan returns (lz_shrink: chunks back, slots kept evicted from the
// lowest lost chunk up, lz_keep_n), and the next guard call must release the returned chunks although free VRAM has not
// moved and every zone slot is still evicted. CPU only (ctest).
#include "models/dsv4/memory_guard.h"

#include <cstdio>
#include <vector>

constexpr int L = 3, Z = 6, kLost = 1 << 20;
constexpr size_t MB = 1 << 20, CH = 2 * MB, FLOOR = 128 * MB;
struct Chunk { int user = -1; };
struct Card {
    std::vector<Chunk> lzc;
    int lz_n[L] = {}, lz_nmax[L] = {}, lz_c0[L] = {}, lz_c1[L] = {};
    bool vg_said = false;
};
static int g_static = -1;   // layer whose next slot holds a static expert

// vram_guard's frame: floor test, mark, pass. Chunks given back; -1: the card was skipped
static int guard(Card& c, size_t& fr) {
    if (fr >= FLOOR) { c.vg_said = false; return 0; }
    if (c.vg_said) return -1;
    int nev = 0, nrel = 0;
    fr += dsv4::vg_release(c, L, FLOOR + 256 * MB - fr, CH, kLost, [&](int l) { return c.lz_n[l]; },
                           [&](int l) { return l != g_static; }, [](Chunk&) { return true; }, nev, nrel);
    if (!nrel) c.vg_said = true;
    return nrel;
}
// lz_shrink's end: lent chunks back, then the slots below the lowest chunk that is not in the pool leave the zone
static void loan_back(Card& c) {
    for (int x = 0; x < (int)c.lzc.size(); x++)
        if (c.lzc[x].user >= 0 && c.lzc[x].user != kLost) dsv4::vg_chunk_back(c, x);
    for (int l = 0; l < L; l++) {
        int keep = 0;
        for (int i = 0; i < c.lz_n[l]; i++)
            if (c.lzc[c.lz_c0[l] + i].user >= 0) keep = i + 1;
        c.lz_n[l] = keep;
    }
}

int main() {
    int bad = 0, n = 0;
    auto check = [&](bool ok, const char* what) { n++; if (!ok) { printf("FAIL: %s\n", what); bad++; } };
    Card c;
    c.lzc.resize(L * Z);
    for (int l = 0; l < L; l++) {
        c.lz_nmax[l] = Z, c.lz_c0[l] = l * Z, c.lz_c1[l] = (l + 1) * Z;
        c.lz_n[l] = 4;                                            // a long context: 4 slots evicted, 4 chunks lent
        for (int i = 0; i < 4; i++) c.lzc[l * Z + i].user = 5;
    }
    size_t fr = 40 * MB;
    check(guard(c, fr) == 2 * L, "the chunks not lent are given back (2 per layer)");
    check(guard(c, fr) == 0 && c.vg_said, "nothing left: marked");
    check(guard(c, fr) == -1, "marked: skipped, no quiesce on every call");
    loan_back(c);
    check(c.lz_n[0] == Z && !c.vg_said && c.lzc[0].user == -1, "loan returned: the zone stays evicted (lost chunks below), mark cleared");
    const size_t f0 = fr;
    check(guard(c, fr) == 4 * L && fr == f0 + 4 * L * CH, "the returned chunks are given back (4 per layer)");
    check(guard(c, fr) == 0 && c.vg_said, "used up: marked again");

    Card h;   // a loan still held: free chunks under evicted slots go, the lent ones beside them stay
    h.lzc.resize(L * Z);
    for (int l = 0; l < L; l++) h.lz_nmax[l] = h.lz_n[l] = Z, h.lz_c0[l] = l * Z, h.lz_c1[l] = (l + 1) * Z;
    for (int i = 0; i < L * Z; i += 2) h.lzc[i].user = 7;
    size_t fh = 40 * MB;
    bool lent = guard(h, fh) == L * Z / 2;
    for (int i = 0; i < L * Z; i++) lent = lent && h.lzc[i].user == (i % 2 ? kLost : 7);
    check(lent, "loan held: only the chunks not lent are given back");

    Card d;   // a static expert ends a zone; want is respected; a zone of no slots is left alone
    d.lzc.resize(L * Z);
    for (int l = 0; l < L; l++) d.lz_nmax[l] = l == 2 ? 0 : Z, d.lz_c0[l] = l * Z, d.lz_c1[l] = (l + 1) * Z;
    g_static = 1;
    int nev = 0, nrel = 0;
    const size_t got = dsv4::vg_release(d, L, 3 * CH, CH, kLost, [&](int l) { return d.lz_n[l]; }, [&](int l) { return l != g_static; },
                                        [](Chunk&) { return true; }, nev, nrel);
    check(got == 3 * CH && nrel == 3 && nev == 3 && d.lz_n[0] == 3 && d.lz_nmax[1] == 0 && d.lz_n[2] == 0, "stops at want; static expert ends the zone");
    printf(bad ? "FAIL: %d of %d checks\n" : "PASS: %d failed of %d checks\n", bad, n);
    return bad != 0;
}
