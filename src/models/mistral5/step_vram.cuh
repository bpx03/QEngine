// VRAM of a card before anything is loaded, for the first guess of the context (context_that_fits) on four cards, where nothing has been measured, and on two with M5_COLD set. Piece of engine.cu, no CUDA calls; also compiled by
// tests/mistral5_layout_unit.cpp (vram), which holds the sums against the measured cards of the 3- and 2-card builds.
// The tensors are counted as load_card (load.cuh) allocates them. What a card holds besides (vectors of the rows, prefill buffers, CUDA's own) is taken from the 3-card measurement: that total less
// the 3-card tensors. It is a guess: pool_init takes what is really free after the load, and a guess that is too large ends in a smaller pool or context.
struct Share { int er, heads, ghc, latr, vr, ng; };       // of a card: expert rows, MQA heads, GDP heads, latents, head rows; cards
constexpr Share SHARE3{1376, 6, 8, 256, 87380, 3}, SHARE4{1024, 4, 6, 192, 65536, 4};   // the fullest card of the 3-card build, a card of the 4-card build
constexpr double GIB = 1073741824.;
constexpr u64 tiles_of(int fmt, int rows, int nb) { return (u64)rows / 16 * tc_tile(fmt, nb); }
constexpr u64 expert_bytes(int er) { return (u64)er * (LAT / 2 + LAT / 32) + (u64)LAT * (er / 2 + er / 32); }   // of one routed expert's w1 and w2 on a card (load_card: per)
constexpr u64 tensor_bytes(const Share& s, bool gdp8, bool mtp) {   // gdp8: the fast mode, in which a card also has the other cards' router, latent and decay rows (load_owner) and row scales of the experts
    const int fmt = gdp8 ? I8 : BF, gor = s.ghc * GV, nmoe = 28 + mtp, nmqa = 8 + mtp, dfr = 12288 / s.ng, own = gdp8 ? 1 : s.ng;
    const u64 gdp = tiles_of(fmt, 4 * s.ghc * (GK + GV), H / 32) + tiles_of(fmt, H, gor / 32) + (u64)4 * s.ghc * s.ng / own * H * 2;   // q k v gate, wo, decay and beta rows
    const u64 mqa = tiles_of(F8, s.heads * 256 + 512, H / 32) + tiles_of(F8, 512, H / 32) + (u64)132 * H * 2 + tiles_of(F8, H, s.heads * 8);
    const u64 moe = (u64)(NEXP + LAT) / own * H * 2 + (u64)H * s.latr * 2 + tiles_of(F8, s.er, H / 32) + tiles_of(F8, H, s.er / 32) + (u64)H / 128 * (s.er / 32) * cpiece(F8) + (gdp8 ? (u64)NEXP * (s.er + LAT) : 0);   // router and latent down, up, shared w1, w2 twice, row scales
    const u64 dense = tiles_of(F8, dfr, H / 32) + tiles_of(F8, 2 * H, dfr / 64) + (u64)H / 128 * (dfr / 32) * cpiece(F8);
    const u64 head = (u64)s.vr * H * 2 + (u64)s.vr / 4 * HT4 + (mtp ? (u64)(s.vr + 7) / 8 * DT8 : 0);
    return 32 * gdp + nmqa * mqa + nmoe * (moe + NEXP * expert_bytes(s.er)) + 4 * dense + head;
}
constexpr double FIX3[2] = {18.73, 19.20};                // GiB of the fullest card of the 3-card build without the bytes that grow with the context: fast, original mode (context_that_fits, measured with 32 rows and the MTP layer)
constexpr double beside_gib(bool gdp8) { return FIX3[!gdp8] - tensor_bytes(SHARE3, gdp8, true) / GIB; }   // what a card holds besides the tensors, for 32 rows
constexpr double ROWS_GIB = 0.35 / 24;                    // of a row's vectors: 32 rows less 8 of the same measurement
// bytes a position of the context takes on a card. The pool's pages; then what grows with Config::ctx: a row's scores of the card's own positions (4 B), the peers' index rows in the prefill, the sample of its
// selection (66 B, and only above 400K positions). 3 cards, 32 rows: 43 + 88 + 66 = 197 B; 632 until [m5-vram-scores] (every card had room for all scores of all rows)
constexpr double grows_bytes(int ng, int rows) { return rows * 4. / ng + (ng - 1.) * 132. / ng + 66.; }
constexpr Share SHARE2{2048, 8, 12, 384, 131072, 2};       // a card of the 2-card build
constexpr double FIXED2 = 21.0;                           // GiB: what the 2-card build took for a card's fixed bytes with M5_COLD set, whatever its value. The upper bound: with few experts in host RAM a start gets the context it had
// GiB of a card of the 2-card build before the pool, 32 rows, with `cold` experts a layer in host RAM (M5_COLD) and the place for `ahead` of them (Prefill::bring). The tensors are counted; 0.3: measured less
// counted (512 cold, 8 rows: 5.0 GiB against 4.7)
constexpr double fixed2_gib(bool gdp8, int cold, int ahead) {
    const double x = beside_gib(gdp8) + 0.3 + (tensor_bytes(SHARE2, gdp8, true) - (28. * (cold < NEXP ? cold : NEXP) - ahead) * expert_bytes(SHARE2.er)) / GIB;
    return x < FIXED2 ? x : FIXED2;
}
// The context of the 2-card build (context_that_fits): GiB of the vectors that at most 8 rows do not need, KiB per token of the context, GiB of the row cache (M5_KV=ram)
constexpr double rows2_gib(int rows) { return rows > 8 ? 0. : 0.35; }
constexpr double token2_kib(int rows, bool ram) { return (ram ? 0.783 : 3.092) - (rows > 8 ? 0. : 0.047); }
constexpr double cache2_gib(bool ram, int cache) { return ram ? 9. * cache * 536 / 1073741824. : 0.; }
// Tokens that fit a card with M5_COLD set; room: GiB free before the load, less the reserve and what the prefill's owner is given
constexpr double context2(double room, bool gdp8, int rows, int cold, int ahead, bool ram, int cache) {
    return (room + rows2_gib(rows) - fixed2_gib(gdp8, cold, ahead) - cache2_gib(ram, cache)) * 1048576. / token2_kib(rows, ram);
}
constexpr double pool_bytes(int ng, bool ram) { return 9. * (ram ? 132 + 4 : 660) / ng; }   // 9 layers: index rows (and the map of the row cache), or K/V and index rows
// Two cards, K/V rows in host RAM by default (capi.cpp): GiB that the experts leave free on a card, so that the pool has PLAN2 positions, more for a longer context, for what M5_KV_RAM_TOKENS asks for
// and for the largest image (its encoder borrows index pages, 612 B a position, while conversations hold others). 0.68: buffers that do not depend on the context, as in context_that_fits.
// PLAN2: a page holds index rows alone, so the recurrent state of a conversation takes 28 pages (ST2 positions), not 7. 32 short conversations run at once, as with the rows on the cards, and few of them have
// more positions each than that pool (1,202,176) gave them. An expert a layer in VRAM is 76,000 positions. Windows pins the rows of the whole pool at the start, so it is smaller there: 21 at once
#ifdef _WIN32
constexpr long long PLAN2 = 5 << 18;
#else
constexpr long long PLAN2 = 15 << 17;
#endif
constexpr double ST2 = 28. * KVPG;
constexpr double keep2_ram(int ctx, int rows, int cache, double tokens, double image) {
    const double one = ctx + ST2, b = pool_bytes(2, true) / GIB, base = 0.68 - rows2_gib(rows) + cache2_gib(true, cache) + ctx * grows_bytes(2, rows) / GIB, asked = base + tokens * b;
    double n = (double)PLAN2;
    for (double x : {one, image > 0 ? image / pool_bytes(2, true) + one : 0.}) n = x > n ? x : n;
    const double k = base + n * b;
    return asked > k ? (asked < 4. ? asked : k > 4. ? k : 4.) : k;   // the pool that somebody asks for costs at most the 4 GiB that M5_KV=ram has
}
constexpr double pool2_ram(double keep, int ctx, int rows, int cache) { return ((keep - 0.68 + rows2_gib(rows) - cache2_gib(true, cache)) * GIB - ctx * grows_bytes(2, rows)) / pool_bytes(2, true); }   // the positions that it was reckoned for
// GiB that a card needs free for all experts and 4 GiB beside them: then the rows stay on the cards
constexpr double all2_gib(bool gdp8) { return beside_gib(gdp8) + tensor_bytes(SHARE2, gdp8, true) / GIB + 4.; }
