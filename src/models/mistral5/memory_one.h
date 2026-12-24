// The start on ONE card (NG = 1): what the card holds beside the routed experts, and how many slots for their halves are left. No CUDA here: tests/mistral5_one_plan_unit.cpp prints the table for
// cards of 24, 16 and 12 GB. On one card nothing has to give way for a start: the slots are what is left, and with none every half is read at its home (slow, right). So the order is: the tensors
// that are no routed experts, the buffers of rows and of a prompt chunk, the pool for the context that was asked for, the reserve; the rest are slots. The loader (load_place.cuh) takes the free
// memory it finds after the other tensors and subtracts ONE_AFTER (what comes behind it); a guess that is too small ends in a shorter context (pool_init), never in a failed start.
// M = measured on the first one-card build (bench/results/mistral5/one_card_runs.md rows 10, 16, 35), C = counted from the code's sizes.
#pragma once
#include <algorithm>

namespace m5 {
constexpr double ONE_GIB = 1073741824., ONE_PLACE = 1671168.;            // a half of an expert, bytes (step_vram.cuh expert_bytes(4096) / 2)
constexpr double ONE_TENSORS[2] = {5.94, 7.74};                           // GiB of everything but the routed experts, with the control blocks and one row: fast mode (M: engine 18.45 less 12.51 of slots), original mode (C: GDP in bf16 + 1.80)
constexpr double ONE_OWN = 0.40;                                          // CUDA's context and the graphs (M: 0.38 without the server; with it 0.6 to 1.06 on three cards: the reserve beside the pool covers the rest)
constexpr double ONE_CHUNK_KB = 160.;                                     // buffers of a prompt chunk, KB a token of the chunk (M: 1.31 GiB at 8,192 with the two pieces of the experts' rows)
constexpr double ONE_ROW = 0.004;                                         // GiB of a row's buffers of a step (M: the server's start with 32 rows left its pool 2.3 GiB more than planned with 0.044 a row; what grows with the context is counted by the position)
constexpr double ONE_GRAPHS = 0.10;                                       // of ONE_OWN, what comes behind the load (the graphs of the steps): the loader sees the context's own bytes as taken already
constexpr int ONE_LIVE = 8;                                               // conversations with a state at once that the plan leaves room for beside a context (more take positions of the pool)
constexpr double ONE_LOAD = 0.30;                                         // the loader's own while the experts go in: two packs of 32 halves and the INT8 row scales (C)
struct OneAsk { long long ctx = 262144; int seqs = 1, rows = 8, chunk = 8192, cache = 32768; bool ram = true, gdp8 = true, mtp = true, shared = false; double spare = 0.75; int copies = 960, homes_spare = 128;   // shared: the server's one pool for all conversations: room for ONE context, and the states of up to ONE_LIVE conversations
    double freed = 0, host_more = 0.0625; };   // steps behind their own switches that move tensors off the card or pin host memory (the head and the doubled w2 in host RAM, the processor lanes): GiB they free on the card, GiB they pin. 12-23: the head stays on the card (0 freed); the lanes pin result buffers only, 64 MB until their authors give the sum
struct OnePlan { double tensors, bufs, pool, left; int halves, slots, sole, homes; double pinned; };
// bytes of the pool and of what grows with the context, a position: K/V and index rows of 9 layers (660 B; with the K/V rows in host RAM 136), a row's scores (4 B a row of a step), the sample of
// the selection (66 B), the prefill's window of the history's rows (528 B, up to 264K positions, only with chunks)
constexpr double one_pos_bytes(bool ram, int rows, bool chunks) { return 9. * (ram ? 136 : 660) + rows * 4. + 66. + (chunks ? 528. : 0.); }
// GiB that come behind the experts on the card: buffers, pool, states, the reserve. state: a conversation's recurrent state, 16 pages of 2 layers (with K/V in host RAM 4 index pages each)
constexpr double one_after(const OneAsk& a) {
    const double state = (a.ram ? 16 * 4 * 1081344. : 16 * 6082560.) / ONE_GIB, win = a.chunk ? std::min<double>((double)a.ctx, 264192.) * 528. : 0.;
    const int live = a.shared ? std::min(a.seqs, ONE_LIVE) : a.seqs, ctxs = a.shared ? 1 : a.seqs;
    return ONE_GRAPHS + a.spare + a.chunk * ONE_CHUNK_KB * 1024. / ONE_GIB + (a.rows - 1) * ONE_ROW + (live + 1) * state + (a.ram ? 9. * a.cache * 536. / ONE_GIB : 0.) +
           ((double)a.ctx * ctxs * (one_pos_bytes(a.ram, a.rows, false)) + win) / ONE_GIB;
}
// free: GiB free on the card before anything is loaded
constexpr OnePlan one_plan(double free, const OneAsk& a) {
    OnePlan p{};
    p.halves = (28 + a.mtp) * 512 * 2, p.tensors = ONE_TENSORS[!a.gdp8], p.bufs = one_after(a);
    p.left = free - (ONE_OWN - ONE_GRAPHS) - p.tensors - p.bufs - ONE_LOAD + a.freed;
    p.slots = (int)std::clamp(p.left * ONE_GIB / ONE_PLACE, 0., (double)p.halves) & ~1;      // pairs: an expert's w1 and w2
    p.sole = p.slots - std::min(a.copies, p.slots), p.homes = p.halves - p.sole + a.homes_spare, p.pinned = p.homes * ONE_PLACE / ONE_GIB;
    return p;
}
// Host RAM that a start pins: the homes, the embeddings (1.5 GiB), with the K/V rows in host RAM 4,752 B a position of the pool; and what the machine should have beside it
constexpr double one_host_gib(const OnePlan& p, const OneAsk& a) { return p.pinned + a.host_more + 1.5 + (a.ram ? (double)a.ctx * a.seqs * 4752. / ONE_GIB : 0.); }
constexpr double ONE_HOST_FREE = 4.;                                      // GiB of host RAM that stay free behind the pins (load_pins.h guard)
}  // namespace m5
