// The start on ONE card (Shape::places): what the card holds beside the routed experts, and how many slots for their halves are left. No CUDA here: tests/mistral5_one_plan_unit.cpp prints the table for
// cards of 24, 16 and 12 GB. On one card nothing has to give way for a start: the slots are what is left, and with none every half is read at its home (slow, right). So the order is: the tensors
// that are no routed experts, the buffers of rows and of a prompt chunk, the pool for the context that was asked for, the reserve; the rest are slots. The loader (load_place.cuh) takes the free
// memory it finds after the other tensors and subtracts one_after (what comes behind it); a guess that is too small ends in a shorter context (pool_init), never in a failed start.
// A pool that was asked for (M5_KV_RAM_TOKENS) keeps its room before the experts take the rest, as far as one_grant() lets it: ONE_LEAST slots stay, and host RAM for the homes and the K/V rows.
// The tensors and the buffers are counted (memory_need.cuh: their allocations run on paper) and come in with the ask. Measured are only the two parts of the driver's own memory.
#pragma once
#include <algorithm>

#include "state_split.h"

namespace m5 {
constexpr double ONE_GIB = 1073741824., ONE_PLACE = 1671168.;            // a half of an expert, bytes (step_vram.cuh expert_bytes(4096) / 2)
// GiB of the one card that no tensor and no buffer explains: CUDA's context, the rounding of its allocations, the graphs of the steps. They depend on the driver and the card, so they are measured, not counted: 0.38
// on an RTX 3090 (m5_run). ONE_LATE: what of it comes behind the load (the graphs)
constexpr double ONE_OWN = 0.40, ONE_LATE = 0.10;
constexpr int ONE_LIVE = 9;                                               // conversations with a state at once that the plan leaves room for beside a context (more take positions of the pool). With 8, 24 GB held 15 short
                                                                          // conversations at once where 2.7.2 held 16, and the last one waited for a whole reply: 349 instead of 400 tok/s together
constexpr int ONE_LEAST = 960;                                            // slots that a pool which was asked for leaves the experts: the exchange takes its victims among so many (load_place.cuh XCOPY_DEF)
constexpr double ONE_LOAD = 2 * 32 * ONE_PLACE / ONE_GIB + 1 / 256.;       // GiB of the loader's own while the experts go in: two packs of 32 halves (load_place.cuh)
struct OneAsk { double tensors = 0, later = 0;   // GiB of everything in front of the routed experts and of the buffers behind them, for this context (CardNeed)
    long long ctx = 262144; int seqs = 1, rows = 8, chunk = 8192, cache = 32768; bool ram = true, gdp8 = true, mtp = true, shared = false; double spare = 0.75; int copies = 960, homes_spare = 128; int kvb = 528; long long tokens = 0;   // tokens: positions of the shared pool that were asked for, 0: none. shared: the server's one pool for all conversations: room for ONE context, and the states of up to ONE_LIVE conversations
    double freed = 0, host_more = 0.0625; };   // steps behind their own switches that move tensors off the card or pin host memory (the head and the doubled w2 in host RAM, the processor lanes): GiB they free on the card, GiB they pin. 12-23: the head stays on the card (0 freed); the lanes pin result buffers only, 64 MB until their authors give the sum
struct OnePlan { double tensors, bufs, pool, left; int halves, slots, sole, homes; double pinned; };
// Bytes of a page of the pool with the K/V rows on the card, 1,024 positions (pool_init): FP8 660 B a row of 9 layers. Counted with 9 layers also without the MTP layer
constexpr double one_page(int kvb = KVB8, bool mtp = true) { return std::max<double>(1024. * 9 * (kvb + IXB8), kv_page_bytes(1024 * (8 + mtp), kvb, IXB8, shape_of(1).state_page())); }
// Bytes of a position there; with the K/V rows in host RAM 136 a row: index rows and the map of the row cache. In host RAM then: one_host_row. kvb: bytes of a K/V row (kv_form.h)
constexpr double one_row(bool ram, int kvb = KVB8, bool mtp = true) { return ram ? 9. * 136 : one_page(kvb, mtp) / 1024.; }
constexpr double one_host_row(int kvb = KVB8) { return 9. * kvb; }
// a conversation's recurrent state: 16 pages of 2 layers (with K/V in host RAM 4 index pages each; with 4-bit rows and no MTP layer on the card two pages each)
constexpr int one_span(int kvb, bool mtp = true) { return shape_of(1).state_page() > kv_page_bytes(1024 * (8 + mtp), kvb, IXB8, shape_of(1).state_page()) ? 2 : 1; }
constexpr double one_state(bool ram, int kvb = KVB8, bool mtp = true) { return (ram ? 16 * 4 * 1081344. : 16 * one_span(kvb, mtp) * one_page(kvb, mtp)) / ONE_GIB; }
constexpr double one_live(const OneAsk& a) { return ((a.shared ? std::min(a.seqs, ONE_LIVE) : a.seqs) + 1) * one_state(a.ram, a.kvb, a.mtp); }   // GiB of the states that have room beside a context
constexpr int one_fixed(bool ram, int kvb = KVB8, bool mtp = true) { return (ram ? 8 : 2 * one_span(kvb, mtp)) * 1024; }         // positions of the pool's fixed pages (pool_init)
// GiB that a pool of so many positions takes beyond the room that every start keeps: one context and those states. Its states lie in its positions
constexpr double one_more(const OneAsk& a, long long tokens) {
    if (!a.shared || tokens <= 0) return 0.;
    return std::max(0., ((double)(tokens + one_fixed(a.ram, a.kvb, a.mtp)) * one_row(a.ram, a.kvb, a.mtp) - (double)a.ctx * one_row(a.ram, a.kvb, a.mtp)) / ONE_GIB - one_live(a));
}
// GiB that come behind the experts on the card: buffers, pool, states, the reserve
constexpr double one_after(const OneAsk& a) {
    const int ctxs = a.shared ? 1 : a.seqs;
    return ONE_LATE + a.spare + a.later + one_live(a) + (a.ram ? 9. * a.cache * (a.kvb + 8.) / ONE_GIB : 0.) + (double)a.ctx * ctxs * one_row(a.ram, a.kvb, a.mtp) / ONE_GIB + one_more(a, a.tokens);
}
// The positions of a.tokens that a start gives. slots: what the experts have with nothing asked; host: GiB of host RAM that are free then, behind the homes, the embeddings, the rows of one context and what stays free
constexpr long long one_grant(const OneAsk& a, int slots, double host) {
    if (one_more(a, a.tokens) <= 0) return a.tokens;       // there is room for it anyway
    const double row = one_row(a.ram, a.kvb, a.mtp), base = (double)a.ctx * row + one_live(a) * ONE_GIB, lost = std::max(0, slots - ONE_LEAST) * ONE_PLACE;
    double most = (base + lost) / row - one_fixed(a.ram, a.kvb, a.mtp);
    if (a.ram) {                                           // a position beyond the context costs its K/V rows there, and one beyond the base also the homes of the experts that leave the card
        const double h = std::max(host, 0.) * ONE_GIB, free = (double)a.ctx + h / one_host_row(a.kvb);
        most = std::min(most, (free + one_fixed(true)) * row <= base ? free : (h + (double)a.ctx * one_host_row(a.kvb) + base - one_fixed(true) * row) / (one_host_row(a.kvb) + row));
    }
    return std::min(a.tokens, std::max(0ll, (long long)most));
}
// free: GiB free on the card before anything is loaded; host: as one_grant
constexpr OnePlan one_plan(double free, OneAsk a, double host = 1e6) {
    if (a.tokens > 0) { OneAsk b = a; b.tokens = 0; a.tokens = one_grant(a, one_plan(free, b).slots, host); }
    OnePlan p{};
    p.halves = (28 + a.mtp) * 512 * 2, p.tensors = a.tensors, p.bufs = one_after(a);
    p.left = free - (ONE_OWN - ONE_LATE) - p.tensors - p.bufs - ONE_LOAD + a.freed;
    p.slots = (int)std::clamp(p.left * ONE_GIB / ONE_PLACE, 0., (double)p.halves) & ~1;      // pairs: an expert's w1 and w2
    p.sole = p.slots - std::min(a.copies, p.slots), p.homes = p.halves - p.sole + a.homes_spare, p.pinned = p.homes * ONE_PLACE / ONE_GIB;
    return p;
}
// Host RAM that a start pins: the homes, the embeddings (1.5 GiB), with the K/V rows in host RAM 9 rows a position of the pool (FP8: 4,752 B); and what the machine should have beside it
constexpr double one_host_gib(const OnePlan& p, const OneAsk& a) { return p.pinned + a.host_more + 1.5 + (a.ram ? (double)std::max(a.ctx * a.seqs, a.tokens) * one_host_row(a.kvb) / ONE_GIB : 0.); }
constexpr double ONE_HOST_FREE = 4.;                                      // GiB of host RAM that stay free behind the pins (load_pins.h guard)
}  // namespace m5
