#pragma once
// [dsv4-vram-headroom] what the VRAM guard gives back of one card (no CUDA: tests/dsv4_vguard_unit.cpp runs the same code).
// C: the engine's Card (state.cuh) or the test's stand-in, with lzc[].user (>= 0: lent or lost), lz_n / lz_nmax / lz_c0 /
// lz_c1 per layer and vg_said.
#include <cstddef>

namespace dsv4 {

// a zone chunk the context had borrowed is mapped in the pool again (lz_shrink): the guard can release it, so a "nothing
// left to give back" mark set while it was lent no longer holds. Free VRAM does not move here (pool memory, not the
// driver's), so the guard's own reset (free VRAM above the floor) never came
template <class C>
inline void vg_chunk_back(C& c, int x) {
    c.lzc[x].user = -1;
    c.vg_said = false;
}

// releases zone chunks until `want` bytes are given back or nothing is left. First the chunks that already lie under
// evicted slots and are in the pool: after a context loan came back over a partly lost zone those slots stay evicted
// (lz_keep_n), so the eviction rounds below never reach their layer again. Then one more slot per layer and round, from
// the zone tops down. avail(l): chunks under layer l's evicted slots; evict(l): the next slot of the zone (false: a
// static expert, the zone ends there); drop(chunk): unmap + release (false: it stays). Returns the bytes given back
template <class C, class Avail, class Evict, class Drop>
inline size_t vg_release(C& c, int nl, size_t want, size_t chunk_bytes, int lost, Avail&& avail, Evict&& evict, Drop&& drop,
                         int& nev, int& nrel) {
    size_t got = 0;
    auto free_chunks = [&](int l) {
        const int av = avail(l);
        for (int y = c.lz_c0[l]; y < c.lz_c0[l] + av && y < c.lz_c1[l] && got < want; y++) {
            auto& ch = c.lzc[y];
            if (ch.user >= 0 || !drop(ch)) continue;   // lent to the context, or lost already
            ch.user = lost;
            got += chunk_bytes;
            nrel++;
        }
    };
    for (int l = 0; l < nl && got < want; l++)
        if (c.lz_n[l] > 0) free_chunks(l);
    for (bool more = true; got < want && more;) {
        more = false;
        for (int l = 0; l < nl && got < want; l++) {
            if (!c.lz_nmax[l] || c.lz_n[l] >= c.lz_nmax[l]) continue;
            if (!evict(l)) {
                c.lz_nmax[l] = c.lz_n[l];
                continue;
            }
            c.lz_n[l]++;
            nev++;
            more = true;
            free_chunks(l);
        }
    }
    return got;
}

}  // namespace dsv4
