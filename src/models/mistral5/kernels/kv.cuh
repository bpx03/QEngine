// K/V and index-key rows of the sparse MQA layers. Piece of engine_cards.cuh.
struct KvP { char *kv, *ik; const float *y, *db; const bf16 *iw, *ib; const Ctl* ctl; int nh; Pages pg; int* inv = nullptr; };   // inv: K/V in host memory, the map of the layer's row cache (KvC)
struct KvSP : KvP { int turn; };     // split cache (attention_split.cuh): kv, ik hold the rows of one card
template <int F, int SP = 0> struct KvPut {   // append the current token's K, V (form F) and index key. One block
    std::conditional_t<SP != 0, KvSP, KvP> p;
    DI void run(int, int row, u64*) const {
        constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
        __shared__ unsigned sb[8];
        const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
        int pos = (int)p.ctl->pos[row];
        if constexpr (SP) { if (at_turn<SP>(pos) != p.turn) return; pos = at_place<SP>(pos); }
        const int q = (int)p.ctl->seq[row];
        char* kv = p.kv + (size_t)at_row<SP>(p.pg, q, pos, p.pg.kv) * KvF<F>::kvb;
        char* ix = p.ik + (size_t)at_row<SP>(p.pg, q, pos & ~3, p.pg.ix) * KvI::ixb;
        if (p.inv && threadIdx.x == 0) p.inv[at_row<SP>(p.pg, q, pos, p.pg.kv)] = -1;   // a row written again (a rejected draft) leaves the cache
        for (int u = threadIdx.x >> 5; u < 5; u += nw) {   // K halves, V halves, index key
            float v[4], s;
            if (u < 4) {
                float m = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] = p.y[row * YS + p.nh * 256 + u * 128 + lane * 4 + i], m = fmaxf(m, fabsf(v[i]));
                if constexpr (K4) { k4_put(v, lane, u & 1, u >> 1, kv); continue; }
                if constexpr (RAW) {
                    bf16* o = (bf16*)kv + u * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; i++) o[i] = f2b(v[i]);
                    continue;
                }
                s = fp8_scale(wmax(m));
            } else s = index_key<32, 4>(p.db + row * DBS, p.iw, p.ib, lane * 4, 1, v);
            const float is = s > 0.f ? 1.f / s : 0.f;
            *(unsigned*)((u < 4 ? kv + u * 128 : ix + (pos & 3) * 128) + lane * 4) = enc8(v[0] * is) | enc8(v[1] * is) << 8 | enc8(v[2] * is) << 16 | enc8(v[3] * is) << 24;
            if (lane == 0) sb[u] = __float_as_uint(s) >> 23;
        }
        __syncthreads();
        if (F == KV_FP8 && threadIdx.x < 2) ((unsigned*)(kv + 512))[threadIdx.x] = sb[threadIdx.x] | sb[2 + threadIdx.x] << 8;
        if (threadIdx.x == 2) ((unsigned*)(ix + 512))[pos & 3] = sb[4];
    }
};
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
