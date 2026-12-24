// The tensor-parallel split: what every card holds, and the sizes that follow from it. No CUDA here: the unit tests compile it too.
// Everything that depends on the number of cards comes from these tables or is derived from them and checked here: another split is a change of the tables, and one that a kernel
// cannot run does not compile. The kernels' own forms of it (GEMV shapes, polls of the peers): kernels.cuh, exchange_ar.cuh.
#pragma once
#include "kv_split.h"

namespace m5 {
constexpr int SP_ROWS = 4096, SP_HEADS = 16, SP_EXPERTS = 512, SP_LAT = 768, SP_VOCAB = 262144;   // of the model: rows of an expert, MQA query heads, router rows, latents, head rows
#if M5_NG == 3
constexpr int ER[NG] = {1376, 1376, 1344}, ER0[NG] = {0, 1376, 2752};     // intermediate rows of the experts and shared experts
constexpr int NHQ[NG] = {6, 5, 5}, NHQ0[NG] = {0, 6, 11};                 // MQA query heads
constexpr int RTR[NG] = {172, 172, 168}, RTR0[NG] = {0, 172, 344}, LATR = 256;   // router rows, the first of a card; latent down rows, latent up columns
constexpr int VR[NG] = {87380, 87380, 87384}, VR0[NG] = {0, 87380, 174760};
#elif M5_NG == 2
constexpr int ER[NG] = {2048, 2048}, ER0[NG] = {0, 2048};
constexpr int NHQ[NG] = {8, 8}, NHQ0[NG] = {0, 8};
constexpr int RTR[NG] = {256, 256}, RTR0[NG] = {0, 256}, LATR = 384;
constexpr int VR[NG] = {131072, 131072}, VR0[NG] = {0, 131072};
#elif M5_NG == 1                                          // one card has everything; nothing is exchanged (the routed experts lie where the expert table says)
constexpr int ER[NG] = {4096}, ER0[NG] = {0};
constexpr int NHQ[NG] = {16}, NHQ0[NG] = {0};
constexpr int RTR[NG] = {512}, RTR0[NG] = {0}, LATR = 768;
constexpr int VR[NG] = {262144}, VR0[NG] = {0};
#elif M5_NG == 4
constexpr int ER[NG] = {1024, 1024, 1024, 1024}, ER0[NG] = {0, 1024, 2048, 3072};
constexpr int NHQ[NG] = {4, 4, 4, 4}, NHQ0[NG] = {0, 4, 8, 12};
constexpr int RTR[NG] = {128, 128, 128, 128}, RTR0[NG] = {0, 128, 256, 384}, LATR = 192;
constexpr int VR[NG] = {65536, 65536, 65536, 65536}, VR0[NG] = {0, 65536, 131072, 196608};
#endif
// the shares lie side by side, are whole units and add up
constexpr bool sp_whole(const int (&n)[NG], const int (&at)[NG], int all, int unit) {
    int s = 0;
    for (int g = 0; g < NG; g++) { if (n[g] <= 0 || n[g] % unit || at[g] != s) return false; s += n[g]; }
    return s == all;
}
constexpr int sp_most(const int (&n)[NG]) { int m = 0; for (int x : n) m = x > m ? x : m; return m; }
constexpr bool sp_equal(const int (&n)[NG]) { for (int x : n) if (x != n[0]) return false; return true; }
static_assert(sp_whole(ER, ER0, SP_ROWS, 32), "rows of the experts: pieces of 32");
static_assert(sp_whole(NHQ, NHQ0, SP_HEADS, 1) && sp_whole(RTR, RTR0, SP_EXPERTS, 4) && sp_whole(VR, VR0, SP_VOCAB, 4), "heads, router rows, head rows");
static_assert(LATR * NG == SP_LAT && LATR % 64 == 0, "latents: whole pairs of blocks of 32");
static_assert(24 % NG == 0, "GDP heads");
constexpr bool EVEN = sp_equal(ER) && sp_equal(NHQ) && sp_equal(RTR) && sp_equal(VR);   // every card has the same share of everything
constexpr int ERM = sp_most(ER), HEADM = sp_most(NHQ), RTRM = sp_most(RTR), VRM = sp_most(VR);   // the most that a card has
static_assert(ERM == ER[0] && HEADM == NHQ[0], "card 0 has the most: buffers are made for its share");
constexpr int EPC = (ERM + 31) / 32;                       // pieces of 32 expert rows
constexpr int sp_up(int n, int unit) { return (n + unit - 1) / unit * unit; }
constexpr int max_c(int a, int b) { return a > b ? a : b; }
}  // namespace m5
