// VRAM of a card before anything is loaded: bytes of the tensors, counted as load_card (load.cuh) allocates them, and what a position takes. Piece of engine.cu, no CUDA calls; also compiled by
// tests/mistral5_layout_unit.cpp (vram), which holds the sums against measured cards. The buffers besides the tensors are not written down here: memory_need.cuh runs their allocations on paper.
// It is a guess: pool_init takes what is really free after the load, and a guess that is too large ends in a smaller pool or context.
constexpr double GIB = 1073741824.;
constexpr u64 tiles_of(int fmt, int rows, int nb) { return (u64)rows / 16 * tc_tile(fmt, nb); }
constexpr u64 expert_bytes(int er) { return (u64)er * (LAT / 2 + LAT / 32) + (u64)LAT * (er / 2 + er / 32); }   // of one routed expert's w1 and w2 on a card with er of its rows (load_card: per)
constexpr int MOE_LAYERS = 28;                            // blocks with routed experts, without the MTP layer
// all tensors of card r but the routed experts. gdp8: the fast mode, in which a card also has the other cards' router, latent and decay rows (load_owner) and row scales of the experts
constexpr u64 other_bytes(const Shape& s, int r, bool gdp8, bool mtp) {
    const int fmt = gdp8 ? I8 : BF, er = s.ER[r], heads = s.NHQ[r], nmoe = MOE_LAYERS + mtp, nmqa = 8 + mtp, own = gdp8 ? 1 : s.ng;   // own: the divisor of what the owner of a token has whole
    const u64 gdp = tiles_of(fmt, 4 * s.GHC * (GK + GV), H / 32) + tiles_of(fmt, H, s.GOR / 32) + (u64)4 * s.GHC * s.ng / own * H * 2;   // q k v gate, wo, decay and beta rows
    const u64 mqa = tiles_of(F8, heads * 256 + 512, H / 32) + tiles_of(F8, 512, H / 32) + (u64)132 * H * 2 + tiles_of(F8, H, heads * 8);
    const u64 moe = (u64)(NEXP + LAT) / own * H * 2 + (u64)H * s.LATR * 2 + tiles_of(F8, er, H / 32) + tiles_of(F8, H, er / 32) + (u64)H / 128 * (er / 32) * cpiece(F8) + (gdp8 ? (u64)NEXP * (er + LAT) : 0);   // router and latent down, up, shared w1, w2 twice, row scales
    const u64 dense = tiles_of(F8, s.DFR, H / 32) + tiles_of(F8, 2 * H, s.DFR / 64) + (u64)H / 128 * (s.DFR / 32) * cpiece(F8);
    const u64 head = (u64)s.VR[r] * H * 2 + (u64)s.VR[r] / 4 * HT4 + (mtp ? (u64)(s.VR[r] + 7) / 8 * DT8 + (u64)DR * H * 2 + tiles_of(F8, H, s.MTC / 32) : 0);   // with the draft head, its directions and mtp_linear
    return GDP_LAYERS * gdp + nmqa * mqa + nmoe * moe + 4 * dense + head;
}
constexpr u64 tensor_bytes(const Shape& s, int r, bool gdp8, bool mtp) { return other_bytes(s, r, gdp8, mtp) + (u64)(MOE_LAYERS + mtp) * NEXP * expert_bytes(s.ER[r]); }
constexpr double layer_expert_gib(int er) { return (double)MOE_LAYERS * expert_bytes(er) / GIB; }   // one expert of every layer
// bytes of a position of the pool: 9 layers: K/V and index rows; K/V rows in host RAM: index rows and the map of the row cache
constexpr double pool_bytes(int ng, bool ram, int kvb = KVB8) { return 9. * (ram ? IXB8 + 4 : kvb + IXB8) / ng; }   // kvb: bytes of a K/V row (kv_form.h)
constexpr double cache_gib(bool ram, int cache, int kvb = KVB8) { return ram ? 9. * cache * (kvb + 8) / GIB : 0.; }   // the row cache of a card (M5_KV=ram)
// bytes that a position of the context takes besides the pool: a row's scores of the card's own positions (4 B), the peers' index rows in the prefill, the sample of its selection (66 B, and only above
// 400K positions). 3 cards, 32 rows: 43 + 88 + 66 = 197 B; 632 until [m5-vram-scores] (every card had room for all scores of all rows)
constexpr double grows_bytes(int ng, int rows) { return rows * 4. / ng + (ng - 1.) * IXB8 / ng + 66.; }
// Two cards, K/V rows in host RAM by default (capi.cpp): GiB that the experts leave free on a card, so that the pool has PLAN2 positions, more for a longer context, for what M5_KV_RAM_TOKENS asks for
// and for the largest image (its encoder borrows index pages, 612 B a position, while conversations hold others). later: GiB of the buffers that come behind the experts and do not grow with the context
// (memory_need.cuh).
// PLAN2: a page holds index rows alone, so the recurrent state of a conversation takes 28 pages (ST2 positions), not 7. 32 short conversations run at once, as with the rows on the cards, and few of them have
// more positions each than that pool (1,202,176) gave them. An expert a layer in VRAM is 76,000 positions. Windows pins the rows of the whole pool at the start, so it is smaller there: 21 at once
#ifdef _WIN32
constexpr long long PLAN2 = 5 << 18;
#else
constexpr long long PLAN2 = 15 << 17;
#endif
constexpr double ST2 = 28. * kv_page(2);
constexpr double keep2_ram(double later, int ctx, int rows, int cache, double tokens, double image, int kvb = KVB8) {
    const double one = ctx + ST2, b = pool_bytes(2, true) / GIB, base = later + cache_gib(true, cache, kvb) + ctx * grows_bytes(2, rows) / GIB, asked = base + tokens * b;
    double n = (double)PLAN2;
    for (double x : {one, image > 0 ? image / pool_bytes(2, true) + one : 0.}) n = x > n ? x : n;
    const double k = base + n * b;
    return asked > k ? (asked < 4. ? asked : k > 4. ? k : 4.) : k;   // the pool that somebody asks for costs at most the 4 GiB that M5_KV=ram has
}
constexpr double pool2_ram(double later, double keep, int ctx, int rows, int cache, int kvb = KVB8) { return ((keep - later - cache_gib(true, cache, kvb)) * GIB - ctx * grows_bytes(2, rows)) / pool_bytes(2, true); }   // the positions that it was reckoned for
