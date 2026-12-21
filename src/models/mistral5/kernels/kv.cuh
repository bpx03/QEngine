// K/V and index-key rows of the sparse MQA layers. Piece of kernels.cuh.
// FP8 (the vendor's cache format): a K/V row is 256 + 256 E4M3 codes, then two words {K scale, V scale} of the two
// 128-value halves (528 B); index keys sit in tiles of 4 rows x 128 codes, then a scale word per row (132 B per row).
// RAW (activation rounding off, test only): the same values in bf16, 1,024 and 256 B per row.
template <bool RAW> struct KvF {
    static constexpr int kvb = RAW ? 1024 : 528, ixb = RAW ? 256 : 132;
    static constexpr float qf = RAW ? 1.f : 0x1p60f;   // the query side of dec8's 2^-120; the scale takes the other half
    DI static float sc(unsigned s) { return RAW ? 1.f : e8(s & 255u, 60); }
};
// N lanes x V values of the new index key: LayerNorm(wk x), eps 1e-6, then block FP8 of 128 (returns the scale)
template <int N, int V> DI float index_key(const float* y, const bf16* w, const bf16* b, int i0, int fq, float (&v)[V]) {
    float m = 0.f, q = 0.f, mx = 0.f;
#pragma unroll
    for (int i = 0; i < V; i++) v[i] = y[i0 + i], m += v[i];
    m = wsum(m, N) * (1.f / 128.f);
#pragma unroll
    for (int i = 0; i < V; i++) v[i] -= m, q += v[i] * v[i];
    q = rsqrtf(wsum(q, N) * (1.f / 128.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < V; i++) v[i] = fmaf(v[i] * q, lo(w[i0 + i]), lo(b[i0 + i])), mx = fmaxf(mx, fabsf(v[i]));
    return fq ? fp8_scale(wmax(mx, N)) : 1.f;
}
struct KvP { char *kv, *ik; const float *y, *db; const bf16 *iw, *ib; const Ctl* ctl; int nh; Pages pg; int* inv = nullptr; };   // inv: K/V in host memory, the map of the layer's row cache (KvC)
struct KvSP : KvP { int turn; };     // split cache (attention_split.cuh): kv, ik hold the rows of one card
template <bool RAW, bool SP = false> struct KvPut {   // append the current token's K, V and index key. One block
    std::conditional_t<SP, KvSP, KvP> p;
    DI void run(int, int row, u64*) const {
        __shared__ unsigned sb[8];
        const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
        int pos = (int)p.ctl->pos[row];
        if constexpr (SP) { if (kv_turn_of(pos) != p.turn) return; pos = kv_place(pos); }
        const int q = (int)p.ctl->seq[row];
        char* kv = p.kv + (size_t)p.pg.template at<SP>(q, pos, p.pg.kv) * KvF<RAW>::kvb;
        char* ix = p.ik + (size_t)p.pg.template at<SP>(q, pos & ~3, p.pg.ix) * KvF<RAW>::ixb;
        if (p.inv && threadIdx.x == 0) p.inv[p.pg.template at<SP>(q, pos, p.pg.kv)] = -1;   // a row written again (a rejected draft) leaves the cache
        for (int u = threadIdx.x >> 5; u < 5; u += nw) {   // K halves, V halves, index key
            float v[4], s;
            if (u < 4) {
                float m = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] = p.y[row * YS + p.nh * 256 + u * 128 + lane * 4 + i], m = fmaxf(m, fabsf(v[i]));
                s = RAW ? 1.f : fp8_scale(wmax(m));
            } else s = index_key<32, 4>(p.db + row * DBS, p.iw, p.ib, lane * 4, !RAW, v);
            if (RAW) {
                bf16* o = (u < 4 ? (bf16*)kv + u * 128 : (bf16*)ix + (pos & 3) * 128) + lane * 4;
#pragma unroll
                for (int i = 0; i < 4; i++) o[i] = f2b(v[i]);
                continue;
            }
            const float is = s > 0.f ? 1.f / s : 0.f;
            *(unsigned*)((u < 4 ? kv + u * 128 : ix + (pos & 3) * 128) + lane * 4) = enc8(v[0] * is) | enc8(v[1] * is) << 8 | enc8(v[2] * is) << 16 | enc8(v[3] * is) << 24;
            if (lane == 0) sb[u] = __float_as_uint(s) >> 23;
        }
        if (RAW) return;
        __syncthreads();
        if (threadIdx.x < 2) ((unsigned*)(kv + 512))[threadIdx.x] = sb[threadIdx.x] | sb[2 + threadIdx.x] << 8;
        if (threadIdx.x == 2) ((unsigned*)(ix + 512))[pos & 3] = sb[4];
    }
};

// K/V rows in host memory (Config::kv_ram, Flash-Next's FLASH_KV=ram adapted): the card keeps a cache of P rows per layer. map: pool row -> cache row (-1 none, -2 being
// filled); w: per cache row {call << 32 | pool row}. A call (the step tag) protects the rows it takes: a cache row is taken from another pool row only if its call differs.
// The host row is always the truth: the step writes it, nothing is written back. c: {clock hand, misses, rows read from host}
struct KvC { char* d = nullptr; unsigned long long* w = nullptr; int* map = nullptr; unsigned* c = nullptr; const char* host = nullptr; int P = 0, kvb = 0; };
// a pool row of this call: hit: its cache row (claim < 0); claimed: a free cache row to fill (claim = its old pool row, or -1); else ~row: read from host memory (the
// row is being filled by another block of this call, or no cache row was free in KV_TRIES)
constexpr int KV_TRIES = 64;
DI int kv_find(const KvC& k, int id, unsigned E, int& claim) {
    using U = unsigned long long;
    const U mine = (U)E << 32 | (unsigned)id;
    claim = -2;
    for (;;) {
        const int s = *(volatile int*)(k.map + id);
        if (s >= 0) {
            const U w = *(volatile U*)(k.w + s);
            if ((unsigned)w != (unsigned)id) return ~id;
            if ((unsigned)(w >> 32) == E || atomicCAS(k.w + s, w, mine) == w) return s;
            continue;
        }
        if (s != -1 || atomicCAS(k.map + id, -1, -2) != -1) return ~id;
        for (int t = 0; t < KV_TRIES; t++) {
            const int h = (int)(atomicAdd(k.c, 1u) % (unsigned)k.P);
            const U w = *(volatile U*)(k.w + h);
            if ((unsigned)(w >> 32) == E || atomicCAS(k.w + h, w, mine) != w) continue;
            claim = (int)(unsigned)w;
            return h;
        }
        atomicExch(k.map + id, -1);
        atomicAdd(k.c + 2, 1u);
        return ~id;
    }
}
