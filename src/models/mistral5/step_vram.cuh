// VRAM of a card before anything is loaded, for the first guess of the context (context_that_fits) on four cards, where nothing has been measured. Piece of engine.cu, no CUDA calls; also compiled by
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
constexpr double pool_bytes(int ng, bool ram) { return 9. * (ram ? 132 + 4 : 660) / ng; }   // 9 layers: index rows (and the map of the row cache), or K/V and index rows
