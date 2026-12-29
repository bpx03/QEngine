// What every card holds of the tensor-parallel split, and all sizes that follow from it, as ONE function of the number of cards and the model's sizes: shape_of(ng), 1 to MAXCARDS cards. No CUDA here: the
// unit tests compile it too (tests/mistral5_layout_unit.cpp holds the shares against those that were written down by number until 2.7.2).
// The engine keeps a Shape as a plain value (Engine::Impl::sh); the kernels that depend on the number of cards are compiled for each number and take the same Shape as a constant (engine_cards.cuh).
// Another split is a change of this function, and one that a kernel cannot run does not compile. The kernels' own forms of it (GEMV shapes, polls of the peers): engine_cards.cuh, kernels/exchange_ar.cuh.
#pragma once
#include "kv_form.h"
#include "kv_split.h"

namespace m5 {
constexpr int H = 3072, VOCAB = 262144;
constexpr int NEXP = 512, TOPK = 10, LAT = 768;         // routed experts, selected per token, latent width
constexpr int XROWS = 4096, XHEADS = 16;                // rows of an expert and of a shared one, MQA query heads
constexpr int DROWS = 12288;                            // rows of a dense FFN
constexpr int GHEADS = 24, GK = 128, GV = 64;           // GDP heads, key and value size
constexpr int GDP_LAYERS = 32;                          // blocks with a recurrent state
constexpr int HRING = 16;                               // tokens in the ring of raw projections: rows of a step that are taken back do not overwrite what the conv needs
constexpr int ARW = 640, ARV = 5;                       // residual records (threads of the all-reduce), values per record

constexpr int sp_up(int n, int unit) { return (n + unit - 1) / unit * unit; }
constexpr int max_c(int a, int b) { return a > b ? a : b; }
// Where the share of card g begins (g = ng: where the last one ends): `all` in whole units, as equal as they come. What the units do not divide goes to the first cards (up) or to the last ones
constexpr int share_at(int all, int unit, int g, int ng, bool up) { const int n = all / unit; return (up ? (n * g + ng - 1) / ng : n * g / ng) * unit; }

struct Shape {
    int ng;
    // the shares: rows of the experts and shared experts, MQA query heads, router rows, head rows of a card, and the first of each; the units each is a multiple of: shape_of
    int ER[MAXCARDS], ER0[MAXCARDS], NHQ[MAXCARDS], NHQ0[MAXCARDS], RTR[MAXCARDS], RTR0[MAXCARDS], VR[MAXCARDS], VR0[MAXCARDS];
    int LATR, GHC;                                        // the same on every card: latents (down rows, up columns), GDP heads
    bool EVEN;                                            // every card has the same share of everything
    int ERM, HEADM, RTRM, VRM;                            // the most that a card has
    int EPC;                                              // pieces of 32 expert rows
    // rows of a card: projections of the GDP with a conv (q, k x 3, v x 3), q, gate (= wo's inputs), dense FFN; MTP input columns
    int NCONV, GQR, GOR, DFR, MTC;
    // per-row strides of the work vectors (elements)
    int SSS, YS, RDS, XOS, ASS, A1S;
    // K/V cache: positions of a page; pages of a recurrent state and the layers in each
    int KVPG, SPG, SLY;
    unsigned long long SBYTES, RBYTES;                    // of a layer: recurrent state, ring of raw projections
    int KWIN;                                             // positions that the prefill's window of the history's K/V rows holds (prefill.cuh)
    // bytes of the exchanges per row of a step (kernels/exchange_ar.cuh, attention_split.cuh): where the all-reduces, router rows, latents, heads, and the sampler's second set of heads lie; all; of the split attention
    unsigned long long RB0, RB1, RB2, RB3, RB4, RBT, HXB;
    int NGRP;                                             // groups of heads of the split attention's partials (Attn<SP>, AttnW, MergeS)
    int NPS;                                              // partial sums of the shared or dense w2 (psh)
    int EXH, EXR, EXPC, EX8;                              // INT8 experts of a prompt: pieces of an expert's rows, the rows of one, its pieces of 32 rows, bytes of a row of w1's output
    // Properties of the kernels that hang on what the cards can hold, not on how many there are for its own sake
    bool places;                                          // the routed experts lie by a table of places (moe_place.h): the one card has room for a part of them only and exchanges them
    bool swaps;                                           // experts in host RAM change places with those in VRAM and stay a while after their use (moe_promote.h, kernels/moe_keep.cuh)
    int cards() const { return ng; }
    constexpr long long state_page() const { return (long long)SLY * (long long)(SBYTES + RBYTES); }   // bytes of the state in one of its pages
};
constexpr int NSL = 4;                                    // receive slots of a kind, used in turn
constexpr int LW = LAT / 3;                               // words of the latent all-reduce
constexpr int HXW = 52;                                   // words of a head that travels: 256 values, normaliser, largest logit in two halves
constexpr int KV_WINDOW = 132096;                         // positions of the prefill's K/V window that a card brings along (Shape::KWIN)

constexpr Shape shape_of(int ng) {
    Shape s{};
    s.ng = ng;
    // pieces of 32 rows (the GEMVs' tiles of w2 by column), whole heads, router rows by 4 and head rows by 4 (rows of a tile). Card 0 has the most of the first three: buffers are made for its share. The
    // rest of the head's rows goes to the last card
    for (int g = 0; g < ng; g++) {
        auto cut = [&](int (&n)[MAXCARDS], int (&at)[MAXCARDS], int all, int unit, bool up) { at[g] = share_at(all, unit, g, ng, up), n[g] = share_at(all, unit, g + 1, ng, up) - at[g]; };
        cut(s.ER, s.ER0, XROWS, 32, true), cut(s.NHQ, s.NHQ0, XHEADS, 1, true), cut(s.RTR, s.RTR0, NEXP, 4, true), cut(s.VR, s.VR0, VOCAB, 4, false);
    }
    s.LATR = LAT / ng, s.GHC = GHEADS / ng;
    s.EVEN = true;
    for (int g = 0; g < ng; g++) {
        s.EVEN = s.EVEN && s.ER[g] == s.ER[0] && s.NHQ[g] == s.NHQ[0] && s.RTR[g] == s.RTR[0] && s.VR[g] == s.VR[0];
        s.ERM = max_c(s.ERM, s.ER[g]), s.HEADM = max_c(s.HEADM, s.NHQ[g]), s.RTRM = max_c(s.RTRM, s.RTR[g]), s.VRM = max_c(s.VRM, s.VR[g]);
    }
    s.EPC = (s.ERM + 31) / 32;
    s.NCONV = s.GHC * (4 * GK + 3 * GV), s.GQR = s.GHC * GK, s.GOR = s.GHC * GV, s.DFR = DROWS / ng, s.MTC = 2 * H / ng;
    s.SSS = sp_up(max_c(s.GHC * 16, 96), 128), s.YS = 4 * s.GQR + 4 * s.GOR, s.RDS = sp_up(s.RTRM + s.LATR, 128), s.XOS = s.HEADM * 256, s.ASS = s.DFR, s.A1S = TOPK * sp_up(s.ERM, 64);
    s.KVPG = kv_page(ng);
    // a page of the pool holds as many layers of a state (state, ring of raw projections) as fit the smallest page there is, with 8 layers of K/V (without the MTP layer), and at most a card's quarter of them
    s.SBYTES = (unsigned long long)s.GHC * GV * GK * 4, s.RBYTES = (unsigned long long)HRING * s.NCONV * 4;
    const int layer = (int)(s.SBYTES + s.RBYTES), page = KVCR * 8 * (KVB8 + IXB8);
    s.SLY = page / layer, s.SPG = (GDP_LAYERS + s.SLY - 1) / s.SLY;
    // whole pages, at least two and at most three cards' worth of positions: a third of a long context costs 70 MB a card for the peers' rows, and one card reads its own rows where they lie
    s.KWIN = sp_up(KV_WINDOW * (ng < 2 ? 2 : ng > 3 ? 3 : ng), s.KVPG);
#ifdef M5_KWIN                                            // test builds: smaller windows, whole pages of at least 34,816 positions in all
    s.KWIN = sp_up(M5_KWIN, s.KVPG);
#endif
    const unsigned long long gw = (s.RTRM + s.LATR + 2) / 3;
    s.RB0 = 0, s.RB1 = s.RB0 + (unsigned long long)NSL * ng * ARW * 16, s.RB2 = s.RB1 + NSL * ng * gw * 16, s.RB3 = s.RB2 + (unsigned long long)NSL * ng * LW * 16;
    s.RB4 = s.RB3 + 2 * ng * 16, s.RBT = s.RB3 + 5 * ng * 16;   // RB3: head, two slots; RB4: three of kernels/head_sample.cuh
    s.HXB = 2ull * (ng - 1) * s.HEADM * HXW * 16;
    s.places = ng == 1, s.swaps = ng == 2;
    // a card's own heads where that is more than 4 and at most the 6 that an attention block holds (3 cards: 6, 5, 5 heads), else groups of 4
    s.NGRP = s.HEADM > 4 && s.HEADM <= 6 ? ng : XHEADS / 4;
    s.NPS = ng == 1 ? 12 : 8;                             // 6 on two cards; one card: 11 (shared, 128 blocks of columns) and 12 (dense, 384). Asserted in engine_cards.cuh
    s.EXH = s.ERM > 2048 ? s.ERM / 2048 : 1, s.EXR = s.ERM / s.EXH, s.EXPC = s.EPC / s.EXH, s.EX8 = sp_up(s.ERM, 64);   // the kernels hold for 2,048 rows
    return s;
}
// the shares lie side by side, are whole units and add up; what the buffers rely on
constexpr bool sp_whole(const int (&n)[MAXCARDS], const int (&at)[MAXCARDS], int ng, int all, int unit) {
    int s = 0;
    for (int g = 0; g < ng; g++) { if (n[g] <= 0 || n[g] % unit || at[g] != s) return false; s += n[g]; }
    return s == all;
}
constexpr bool shape_ok(const Shape& s) {
    const int n = s.ng;
    return sp_whole(s.ER, s.ER0, n, XROWS, 32) && sp_whole(s.NHQ, s.NHQ0, n, XHEADS, 1) && sp_whole(s.RTR, s.RTR0, n, NEXP, 4) && sp_whole(s.VR, s.VR0, n, VOCAB, 4) &&
           s.LATR * n == LAT && s.LATR % 64 == 0 && s.GHC * n == GHEADS && s.ERM == s.ER[0] && s.HEADM == s.NHQ[0] &&      // latents: whole pairs of blocks of 32; card 0 has the most: buffers are made for its share
           s.YS >= s.HEADM * 256 + 1024 && s.XOS >= s.GOR && s.ASS >= s.ERM &&                                              // the vectors of the GDP, MQA and FFN blocks share their places
           s.SPG * s.SLY >= GDP_LAYERS && s.KWIN % s.KVPG == 0 && s.KWIN % 1024 == 0 && s.KWIN >= 34816;
}
constexpr bool shapes_ok() { for (int n = 1; n <= MAXCARDS; n++) if (!shape_ok(shape_of(n))) return false; return true; }
static_assert(shapes_ok(), "the split of 1, 2, 3 or 4 cards");
constexpr int SPG_MOST = shape_of(1).SPG;                 // of all numbers of cards (one card has the largest states)
}  // namespace m5
