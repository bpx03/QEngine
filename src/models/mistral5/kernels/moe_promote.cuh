// Routed experts change places between two steps: one from host RAM that the router picks often against one in VRAM that it picks rarely (moe_promote.cuh decides which). Piece of engine_cards.cuh.
// The kernels for two cards alone have it (PROMO, Shape::swaps): an expert's number is its place there, so everything that lies by the number moves with it. Nothing else changes: the router breaks ties by the
// number an expert had at the start (tie), and a token's sum runs in the order of its top 10. So the bits stay.
constexpr bool PROMO = S.swaps;
#ifdef M5_SWAPS_MEMBER                                    // engine_cards2.cu: GatherP has the counts of the picks (card 0, else 0) and the first numbers of the experts (0: they never moved)
static_assert(PROMO);
#else
static_assert(!PROMO);
#define M5_SWAPS_MEMBER
#endif
template <class P> DI int first_no(const P& p, int e) { if constexpr (requires { p.tie; }) return p.tie ? p.tie[e] : e; else return e; }
template <class P> DI unsigned* hits_of(const P& p) { if constexpr (requires { p.hits; }) return p.hits; else return nullptr; }
template <class T> DI void promo_swap(T* a, T* b) { const T x = *a, y = *b; *a = y, *b = x; }
// Blocks [0, 32 n): the weights, both ways at once over the link; [32 n, 33 n): what is small; then one a layer for the counts: halved first, then those of the layer's pairs
template <int C> __global__ void k_promote(const __grid_constant__ PromoP p) {
    const int t = threadIdx.x, b = blockIdx.x;
    if (b < p.n * PROMO_B) {
        const PromoPair q = p.v[b / PROMO_B];
        const PromoL& l = p.L[q.layer];
        const int n1 = (int)(p.b1 / 16), n = n1 + (int)(p.b2 / 16);
        for (int i = (b % PROMO_B) * PROMO_T + t; i < n; i += PROMO_B * PROMO_T) {
            const bool one = i < n1;
            char* w = one ? l.w1 + (u64)i * 16 : l.w2 + (u64)(i - n1) * 16;
            const u64 s = one ? p.b1 : p.b2;
            promo_swap((uint4*)(w + q.hot * s), (uint4*)(w + q.cold * s));
        }
        return;
    }
    if (b < p.n * (PROMO_B + 1)) {
        const PromoPair q = p.v[b - p.n * PROMO_B];
        const PromoL& l = p.L[q.layer];
        const int h = q.hot, c = q.cold;
        if (l.lo1) {
            for (int i = t; i < p.er / 4; i += PROMO_T) promo_swap((unsigned*)(l.lo1 + (u64)h * p.er) + i, (unsigned*)(l.lo1 + (u64)c * p.er) + i);
            for (int i = t; i < LAT / 4; i += PROMO_T) promo_swap((unsigned*)(l.lo2 + (u64)h * LAT) + i, (unsigned*)(l.lo2 + (u64)c * LAT) + i);
        }
        const int th = l.tie[h], tc = l.tie[c];            // place h gets the expert whose first number is tc
        __syncthreads();
        for (int j = 0; j < 2; j++) {
            const int at = j ? c : h, from = j ? th : tc, own = at / RTRM == p.rank;
            if (!own && !p.all) continue;
            bf16* d = l.rd + (u64)(at % RTRM + (own ? 0 : RTRM + LATR_C)) * H;
            for (int i = t; i < H / 8; i += PROMO_T) ((uint4*)d)[i] = ((const uint4*)(l.rows + (u64)from * H))[i];
        }
        if (t == 0) {
            promo_swap(l.bias + h, l.bias + c);
            l.tie[h] = (unsigned short)tc, l.tie[c] = (unsigned short)th, l.inv[tc] = (unsigned short)h, l.inv[th] = (unsigned short)c;
            if (l.keep) keep_drop(*l.keep, c);
        }
        return;
    }
    const int y = b - p.n * (PROMO_B + 1);
    unsigned* hits = p.L[y].hits;
    if (!hits) return;
    if (p.shift) for (int i = t; i < NEXP; i += PROMO_T) hits[i] >>= p.shift;
    __syncthreads();
    if (t == 0) for (int i = 0; i < p.n; i++) if (p.v[i].layer == y) promo_swap(hits + p.v[i].hot, hits + p.v[i].cold);
}
