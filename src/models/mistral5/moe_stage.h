// Prompts on one card: a layer's routed experts that lie in host RAM are copied onto the card ahead of the layer's products, by the copy engine, while the block in front computes
// (the hooks of prefill_stage.cuh). No CUDA here: tests/mistral5_stage_unit.cpp compiles it and replays the order of the streams.
// Why by layer and without the routing: a chunk of 8,192 tokens uses 465 of a layer's 512 experts, and the copy engine carries 26 GB/s beside the card's work for 2 to 7 % of it, while a
// kernel that reads host memory itself makes the card's other work 3.6 times slower (bench/results/mistral5/one_card_runs.md). Short chunks use few experts: below STAGE_MIN tokens nothing is
// brought and the kernels read a missing half where it lies, as the base does.
// A brought half is a COPY (moe_place.h): its home stays valid, so it leaves its slot with no write-back. Nothing here changes a bit: the products read the same bytes at another place.
// The order that keeps every read right, with S the policy's own stream and K the stream of the experts' launches (replayed by the unit test, with two planted faults that it must find):
//   before(layer): the table words of the layer's brought halves go on S behind their copies, and K waits for S there (else the launches would read the homes: right, but the copies
//                  were for nothing); then copies for the next layer start into the slots that are free now
//   after(layer):  S waits for the last launch on K that reads the layer; behind it the table words go back to the homes, and only behind those the slots are written again
//   the last layer of a chunk: K waits for S once more, so that nothing later reads a table word that is still on its way. A chunk that an error of the host breaks off never gets there:
//                  the host then waits for both streams, and broke() gives every slot back, before anything else is issued (Prefill::stage_broke)
// One host thread calls these, in the order of the blocks; it is the one that owns the map while a chunk runs.
#pragma once
#include <vector>
#include "moe_place.h"

namespace m5 {
constexpr int STAGE_MIN = 4096;                           // tokens of a chunk from which a layer is brought as a whole (M5_STAGE_MIN)
constexpr int STAGE_TOP = 448;                            // experts of a layer, in the order of their use, that are brought at most (M5_STAGE_TOP): 8,192 tokens 5,423 tok/s against 5,190 with all 512
struct Stage {
    XMap* m = nullptr;
    int nexp = 0, layers = 0;                             // experts of a layer; layers that are brought (the MoE layers of the blocks, not the MTP layer's)
    const unsigned short* heat = nullptr; int heat_layers = 0;   // [layer][rank]: the experts of a layer, the most routed first (moe_heat.h); layers beyond it: by id
    bool on = false, used = false;                        // this chunk brings; S has had work since the start
    int top = STAGE_TOP;                                  // of a layer's experts in the order of their use only the first `top` are brought (M5_STAGE_TOP): the last ones a chunk seldom uses
    int fault = 0;                                        // test only: 1: the slots are written again without the wait for the layer's last launch, 2: K never waits for S, 3: K does not wait for S at the chunk's end
    std::vector<std::vector<int>> in;                     // [layer] the halves that were brought and have not left
    std::vector<int> rank;                                // [layer] where fill() goes on
    long long copied = 0, left = 0;                       // halves, since the start
    void init(XMap* map, int nl, int ne, const unsigned short* h, int hl) { m = map, layers = nl, nexp = ne, heat = h, heat_layers = hl, in.assign(nl, {}), rank.assign(nl, 0), on = used = false; }
    int expert(int layer, int r) const { return heat && layer < heat_layers ? heat[(size_t)layer * nexp + r] : r; }
    // Copies home -> free slot for the layer's halves that are not on the card, whole experts, the most routed first, as far as slots are free. Goes on where the call before stopped
    std::vector<XCopy> fill(int layer) {
        std::vector<XCopy> v;
        if (layer < 0 || layer >= layers) return v;
        for (int& r = rank[layer]; r < nexp && r < top; r++) {
            const int x0 = xhalf(layer, expert(layer, r), 0, nexp);
            const int need = (m->slot[x0] < 0) + (m->slot[x0 + 1] < 0);
            if ((int)m->free_slot.size() < need) break;
            for (int x : {x0, x0 + 1}) { XCopy c; if (m->slot[x] < 0 && m->in_begin(x, c)) v.push_back(c), in[layer].push_back(x); }
        }
        copied += (long long)v.size();
        return v;
    }
    // the copies of the layer's halves are issued: the table may lead to their slots (the caller sends the changed words behind the copies). Halves made ready
    int ready(int layer) {
        int n = 0;
        for (int x : in[layer]) if (m->st[m->slot[x]] == XS_IN) m->in_done(x, false), n++;
        return n;
    }
    // the layer's halves leave their slots: the table goes back to the homes (the caller sends the words behind the layer's last launch and writes the slots only behind the words)
    int leave(int layer) {
        const int n = (int)in[layer].size();
        for (int x : in[layer]) { if (m->st[m->slot[x]] == XS_IN) m->in_done(x, false); m->drop(x); }
        in[layer].clear(), rank[layer] = 0, left += n;
        return n;
    }
    // ---- the calls of the hooks. D gives the streams: copies(v) issues v on S; words() sends the map's changed table words on S; k_waits_s(): K waits for what S has so far; s_waits_k(): the reverse
    template <class D> void chunk(D& d, int tokens, int least, int first) {
        for (int l = 0; l < layers; l++) if (!in[l].empty()) { d.s_waits_k(); leave(l); d.words(); }   // a layer whose block was not issued in the chunk before
        on = tokens >= least && !m->free_slot.empty();
        if (on) put(d, first);
    }
    // An error of the host ended the chunk between two of these calls, and both streams are through. Every half leaves and its slot is free again, before anybody else looks at the map: the exchange
    // would take a brought expert for one of its own and drop it, and the next chunk would then let it leave a second time
    template <class D> void broke(D& d) {
        for (int l = 0; l < layers; l++) leave(l);        // (the ranks of all layers begin at 0 again, too)
        on = false, d.words();
        if (used) d.k_waits_s();
    }
    template <class D> void before(D& d, int layer, int next) {
        if (used) { ready(layer); d.words(); if (fault != 2) d.k_waits_s(); }
        if (on) put(d, next);
    }
    template <class D> void after(D& d, int layer, int next) {
        if (!in[layer].empty()) { if (fault != 1) d.s_waits_k(); leave(layer); d.words(); }
        rank[layer] = 0;                                  // (also when nothing was brought: the map may have changed by the next chunk)
        if (on) put(d, next);
        if (next < 0 && used && fault != 2 && fault != 3) d.k_waits_s();
    }
    template <class D> void put(D& d, int layer) {
        const std::vector<XCopy> v = fill(layer);
        if (!v.empty()) used = true, d.copies(v);
    }
};
}  // namespace m5
