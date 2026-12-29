// Experts in host RAM that a decode step has just used stay in VRAM: a few places a layer hold their w1 slices, the last used go first. Piece of kernels.cuh; tests/mistral5_cold_unit.cpp runs keep_pick
// with a thread per thread. Only the build for two cards has it (KEEP); the places are the scratch of the prompts, which is idle between them (Prefill::keep_init), so a prompt chunk empties them.
// Why w1 alone: a step reads all of it, but of w2 only the columns with a non-zero input, 18 %. And the job that reads a slice from host RAM has every byte of it in its registers: it stores them on the
// way, no second trip over the link.
// The places lie behind the 512 experts of the layer's w1, at the same stride. So for the products an expert is a number as before: id below 512 where it always lies, 512 + place, or
// id | (place + 1) << 16: read it where it lies and store it there. w2 keeps the router's numbers
constexpr bool KEEP = ng_pick(false, true, false, false);
constexpr int KEEPS = 24;                                // places of a layer at most
struct KeepL { int at[NEXP], who[KEEPS], last[KEEPS], now; };   // place of an expert, expert of a place (-1: none), when it was used last; calls so far. All bytes 255: empty
struct KeepP { KeepL* k; int* to; int hot, np; };        // to: where the numbers for w1 go; hot: the first expert that lies in host RAM; np: places of the layer (k = 0: nothing is kept)
struct KeepNo { static constexpr KeepL* k = nullptr; static constexpr int* to = nullptr; };
using KeepOf = std::conditional_t<KEEP, KeepP, KeepNo>;  // (an empty member behind an int does not change the size of a job)
template <class K = KeepOf> K keep_of(const KeepP& p) { if constexpr (KEEP) return p; else return {}; }
// One block. v[n]: the experts of a step, below 512; they become the numbers for w1. An expert can stand there twice, side by side (UnionJ: more than 8 users): the second one is read where it lies.
// lt, od [KEEPS]: shared memory for the order of the places. n <= 3 threads of the block
template <class K> DI void keep_pick(const K& p, int* v, int* lt, int* od, int n) {
    KeepL& k = *p.k;
    const int t = threadIdx.x, T = blockDim.x, now = k.now + 1, never = 0x7fffffff;
    if (t < p.np) lt[t] = k.last[t];
    __syncthreads();
    for (int i = t; i < n; i += T) {                     // those that are there
        const int s = v[i] >= p.hot ? k.at[v[i]] : -1;
        if (s >= 0) lt[s] = never, k.last[s] = now, v[i] = NEXP + s;
    }
    __syncthreads();
    int free = 0;                                        // places that this step does not read, the one that was used longest ago first
    for (int j = 0; j < p.np; j++) free += lt[j] != never;
    if (t < p.np) {
        int r = 0;
        for (int j = 0; j < p.np; j++) r += lt[j] < lt[t] || (lt[j] == lt[t] && j < t);
        od[r] = t;
    }
    __syncthreads();
    auto miss = [&](int i) { return v[i] >= p.hot && v[i] < NEXP && !(i && v[i - 1] == v[i]); };
    int to[3] = {-1, -1, -1};
#pragma unroll
    for (int q = 0; q < 3; q++) {
        const int i = t + q * T;
        if (i >= n || !miss(i)) continue;
        int m = 0;                                       // misses before this one
        for (int j = 0; j < i; j++) m += miss(j);
        if (m < free) to[q] = od[m];
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 3; q++) if (to[q] >= 0) {
        const int i = t + q * T, s = to[q], e = v[i], old = k.who[s];
        if (old >= 0) k.at[old] = -1;                    // nobody asks for it in this step: it would have been found
        k.who[s] = e, k.at[e] = s, k.last[s] = now, v[i] = e | (s + 1) << 16;
    }
    if (t == 0) k.now = now;
    __syncthreads();
}
// Expert e leaves its place (moe_promote.cuh: another expert has its number now); the place is the next one to be given out
DI void keep_drop(KeepL& k, int e) { const int s = k.at[e]; if (s >= 0) k.at[e] = k.who[s] = k.last[s] = -1; }
// Where w1 of a number is read; how far behind that it goes besides (0: nowhere). 32 bits: one register in the loops of the products, which are at the limit of blocks an SM
DI const char* w1_from(const GemvP& p, int id) { return p.w + (u64)(KEEP ? id & 0xffff : id) * p.estride; }
DI unsigned w1_to(const GemvP& p, int id) { return KEEP && id >> 16 > 0 ? (unsigned)(NEXP - 1 + (id >> 16) - (id & 0xffff)) * (unsigned)p.estride : 0u; }
