// 27B tensor-core attention: fp8 decode attention. Lines 1519-2288 of attn_prefill.cu before the q27 split.
// Holds: decode / verification attention over the FP8 cache (attn_dec8 kernels, key groups, merge).
// Piece of attn_prefill.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- fp8 decode attention
// Decode / verification attention over an FP8 cache. Block = one (kv head, split); KG key groups
// stream alternate 16-key tiles of the split through their own double-buffered cp.async stage,
// each with RT warps (16 rows each) and its own online-softmax state; the groups merge at the
// end into the same partial format as attn_tc_kernel (so attn_combine is unchanged).
// K fragments come straight from the fp8 tile: one u32 holds dims 16kk + 4t .. +3, used as the
// mma k-indices (2t, 2t+1, 2t+8, 2t+9); Q is loaded with the same dim permutation, which leaves
// q.k unchanged.
constexpr int kDecTile = 16;
constexpr int kDecStages = 3;
template <int RT, int KG>
constexpr size_t dec8_smem() {
    const size_t stage = (size_t)KG * kDecStages * 2 * kDecTile * D;   // [KG][stage][K|V][16][256]
    const size_t merge = (size_t)(KG - 1) * RT * 32 * (32 * 4 + 4) * 4;  // o + (mx, l) per lane
    return stage > merge ? stage : merge;
}

template <int RT, int KG>
__device__ __forceinline__ void attn_dec8_dev(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const AttnShape& s, const SeqView& v, const int* __restrict__ pos, int m, float* __restrict__ work) {
    extern __shared__ __align__(128) uint4 sm[];
    uint8_t* smb = reinterpret_cast<uint8_t*>(sm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kg = warp / RT, rt = warp % RT;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0];
    const int kv = blockIdx.x, split = blockIdx.y;
    const int G = (s.kv_qe[kv] - s.kv_qb[kv]) * m;
    // local key space of this GPU's share of the head (kv-pos-split; a full head: rank = id)
    const PosMap pm = s.kv_pm[kv];
    const int p0l = pm_rank(pm, p0), splitl = pm_rank(pm, v.split);
    const int L = pm_rank(pm, p0 + m);
    const int k0wa = dec8_first(p0, s.win), k0w = pm_rank(pm, k0wa);  // sliding window (MTP drafts)
    const int chunk = dec8_chunk_pm(s, kv, p0l - k0w, p0 - k0wa);
    const int kbeg = k0w + split * chunk, kend = min(L, kbeg + chunk);
    float* wacc = work + ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 256;
    float* wml = work + (size_t)s.nkv * kAttnSplits * kMaxGroup * 256 +
                 ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 2;
    if (kbeg >= kend) {
        for (int r = tid; r < G; r += blockDim.x) {
            wml[r * 2] = -FLT_MAX;
            wml[r * 2 + 1] = 0.f;
        }
        return;
    }
    // rows of this warp: r = rt * 16 + g (+8) -> (head in group, token)
    auto row_q = [&](int r, int& qrow, int& qpos) {
        const int rr = min(r, G - 1);
        const int hl = rr / m, mi = rr % m;
        qrow = mi * s.nq + s.kv_qb[kv] + hl;
        qpos = p0 + mi;
    };
    const int r0 = rt * 16 + g, r1 = r0 + 8;
    int qrow0, qrow1, qpos0, qpos1;
    row_q(r0, qrow0, qpos0);
    row_q(r1, qrow1, qpos1);
    // Q fragments (fp16), dims permuted as described above
    uint32_t qf[D / 16][4];
    {
        const bf16* qa = q + (size_t)qrow0 * D;
        const bf16* qb = q + (size_t)qrow1 * D;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            const int d = kk * 16 + 4 * t;
            auto cv = [](const bf16* p) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(p));
                return pack_f16(f.x, f.y);
            };
            qf[kk][0] = cv(qa + d);
            qf[kk][1] = cv(qb + d);
            qf[kk][2] = cv(qa + d + 2);
            qf[kk][3] = cv(qb + d + 2);
        }
    }
    // this group's stages: [2][K|V][16 keys][256 B]; K chunk c of key r at (c ^ (r & 7)),
    // V chunk c of key r at (c ^ ((r >> 1) & 7)) (conflict-free fragment reads)
    uint8_t* gs = smb + (size_t)kg * kDecStages * 2 * kDecTile * D;
    const int ntiles = (kend - kbeg + kDecTile - 1) / kDecTile;
    const int gthreads = RT * 32, gtid = rt * 32 + lane;
    const uint8_t* kcb = kc + head_rows(s, kv, v.max_t) * D;
    const uint8_t* vcb = vc + head_rows(s, kv, v.max_t) * D;
    const uint8_t* kcb2 = (const uint8_t*)v.kc2 + head_rows(s, kv, v.split) * D;
    const uint8_t* vcb2 = (const uint8_t*)v.vc2 + head_rows(s, kv, v.split) * D;
    auto load_tile = [&](int stage, int tile) {
        const int k0 = kbeg + tile * kDecTile;
        uint8_t* ks = gs + (size_t)stage * 2 * kDecTile * D;
        uint8_t* vs = ks + kDecTile * D;
        for (int i = gtid; i < kDecTile * 16; i += gthreads) {
            const int r = i >> 4, c = i & 15;
            const int key = k0 + r;
            const bool ok = key < kend;
            const int kk = min(key, kend - 1);
            const bool pre = kk < splitl;  // shared prefix region
            const size_t off = (size_t)(pre ? kk : kk - splitl) * D + c * 16;
            cp_async16(ks + r * D + ((c ^ (r & 7)) << 4), (pre ? kcb2 : kcb) + off, ok);
            cp_async16(vs + r * D + ((c ^ ((r >> 1) & 7)) << 4), (pre ? vcb2 : vcb) + off, ok);
        }
    };
    auto group_sync = [&]() {
        if (RT == 1) __syncwarp();
        else asm volatile("bar.sync %0, %1;" ::"r"(1 + kg), "r"(RT * 32));
    };
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mx[2] = {-FLT_MAX, -FLT_MAX}, l[2] = {0.f, 0.f};
    const float kscale = s.ks * 256.f, vscale = s.vs * 256.f;
    const float scale = 0.0625f * 1.4426950408889634f * kscale;

    int it = 0;
#pragma unroll
    for (int sidx = 0; sidx < kDecStages - 1; sidx++) {
        if (kg + sidx * KG < ntiles) load_tile(sidx, kg + sidx * KG);
        cp_commit();
    }
    for (int tile = kg; tile < ntiles; tile += KG, it++) {
        const int nt = tile + (kDecStages - 1) * KG;
        if (nt < ntiles) load_tile((it + kDecStages - 1) % kDecStages, nt);
        cp_commit();
        cp_wait<kDecStages - 1>();
        group_sync();
        const uint8_t* ks = gs + (size_t)(it % kDecStages) * 2 * kDecTile * D;
        const uint8_t* vs = ks + kDecTile * D;
        // S = Q K^T (16 rows x 16 keys), summed as four 64-dim partials in a fixed order so the
        // result is bit-identical to attn_dec8d (which splits the dims across warps): a token's
        // attention does not depend on how many rows are verified with it
        float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int wg = 0; wg < 4; wg++) {
            float pp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (int k4 = 0; k4 < 4; k4++) {
                const int kk = wg * 4 + k4;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int r = j * 8 + g;
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(ks + r * D + ((kk ^ (r & 7)) << 4) + 4 * t);
                    mma_f16(pp[j], qf[kk], e4m3x2_to_f16x2(__byte_perm(w, 0, 0x4140)),
                            e4m3x2_to_f16x2(__byte_perm(w, 0, 0x4342)));
                }
            }
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) sc[j][e] += pp[j][e];
        }
        const int k0 = kbeg + tile * kDecTile;
        const bool tail = k0 + kDecTile > p0l;  // only these tiles need the absolute position
        float tmax[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = k0 + j * 8 + 2 * t + (e & 1);
                const int qp = (e < 2) ? qpos0 : qpos1;
                float v = sc[j][e] * scale;
                if (key >= kend || (tail && pm_unrank(pm, key) > qp)) v = -FLT_MAX;
                sc[j][e] = v;
                tmax[e >> 1] = fmaxf(tmax[e >> 1], v);
            }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 1));
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 2));
            const float nm = fmaxf(mx[r], tmax[r]);
            alpha[r] = (mx[r] == -FLT_MAX) ? 0.f : exp2f(mx[r] - nm);
            mx[r] = nm;
        }
        float rs[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float v = sc[j][e];
                const float p = (v == -FLT_MAX) ? 0.f : exp2f(v - mx[e >> 1]);
                sc[j][e] = p;
                rs[e >> 1] += p;
            }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 1);
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 2);
            l[r] = l[r] * alpha[r] + rs[r];
        }
        uint32_t a[4];
        a[0] = pack_f16(sc[0][0], sc[0][1]);
        a[1] = pack_f16(sc[0][2], sc[0][3]);
        a[2] = pack_f16(sc[1][0], sc[1][1]);
        a[3] = pack_f16(sc[1][2], sc[1][3]);
        // O += P V: B fragment (keys 2t, 2t+1 | 2t+8, 2t+9; dim 8 nd + g) from fp8 bytes
        const int ka = 2 * t, kb2 = 2 * t + 8;
        const uint8_t* va0 = vs + ka * D;
        const uint8_t* va1 = vs + (ka + 1) * D;
        const uint8_t* vb0 = vs + kb2 * D;
        const uint8_t* vb1 = vs + (kb2 + 1) * D;
        const int sa = (ka >> 1) & 7, sb = (kb2 >> 1) & 7;  // keys 2t and 2t+1 share a swizzle
#pragma unroll
        for (int nd = 0; nd < 32; nd++) {
            const int d = nd * 8 + g, c = d >> 4, cb = d & 15;
            const int oa = ((c ^ sa) << 4) + cb, ob = ((c ^ sb) << 4) + cb;
            const uint32_t x0 = (uint32_t)va0[oa] | ((uint32_t)va1[oa] << 16);
            const uint32_t x1 = (uint32_t)vb0[ob] | ((uint32_t)vb1[ob] << 16);
            o[nd][0] *= alpha[0]; o[nd][1] *= alpha[0];
            o[nd][2] *= alpha[1]; o[nd][3] *= alpha[1];
            mma_f16(o[nd], a, e4m3x2_to_f16x2(x0), e4m3x2_to_f16x2(x1));
        }
        group_sync();  // the stage is reloaded next iteration
    }
    cp_wait<0>();
    // merge key groups: groups 1.. write (o, mx, l) to shared memory, group 0 accumulates
    __syncthreads();
    float* mb = reinterpret_cast<float*>(sm);
    if (kg > 0) {
        float* d = mb + ((size_t)((kg - 1) * RT + rt) * 32 + lane) * (32 * 4 + 4);
#pragma unroll
        for (int j = 0; j < 32; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) d[j * 4 + e] = o[j][e];
        d[128] = mx[0]; d[129] = mx[1]; d[130] = l[0]; d[131] = l[1];
    }
    __syncthreads();
    if (kg > 0) return;
#pragma unroll
    for (int og = 1; og < KG; og++) {
        const float* d = mb + ((size_t)((og - 1) * RT + rt) * 32 + lane) * (32 * 4 + 4);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const float om = d[128 + r], ol = d[130 + r];
            const float nm = fmaxf(mx[r], om);
            const float fa = mx[r] == -FLT_MAX ? 0.f : exp2f(mx[r] - nm);
            const float fb = om == -FLT_MAX ? 0.f : exp2f(om - nm);
            l[r] = l[r] * fa + ol * fb;
            mx[r] = nm;
#pragma unroll
            for (int j = 0; j < 32; j++) {
                o[j][r * 2] = o[j][r * 2] * fa + d[j * 4 + r * 2] * fb;
                o[j][r * 2 + 1] = o[j][r * 2 + 1] * fa + d[j * 4 + r * 2 + 1] * fb;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = r == 0 ? r0 : r1;
        if (row >= G) continue;
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int d = j * 8 + 2 * t;
            *reinterpret_cast<float2*>(wacc + (size_t)row * 256 + d) =
                make_float2(o[j][r * 2] * vscale, o[j][r * 2 + 1] * vscale);
        }
        if (t == 0) {
            wml[row * 2] = mx[r] == -FLT_MAX ? -FLT_MAX : mx[r] * 0.6931471805599453f;
            wml[row * 2 + 1] = l[r];
        }
    }
}

// fp8 decode attention for large query groups (G > 32 rows: e.g. 6 heads x 7-8 verified tokens).
// 4 warps split the 256 head dims (64 each): partial Q.K^T over its dims for all MT row tiles
// (each K fragment converted once, reused by every row tile), exchanged through shared memory
// for the full scores; softmax computed (identically) in every warp; P.V for its own 64 dims.
// Fewer registers than attn_dec8 (two blocks per SM) and no per-warp duplicate fp8 conversion.
#ifndef QE_D8TILE
#define QE_D8TILE 32
#endif
#ifndef QE_D8STAGES
#define QE_D8STAGES 2
#endif
// kD8Tile keys per tile: P.V partials of a whole tile accumulate in fp16 before the fp32 update
constexpr int kD8Warps = 4, kD8Stages = QE_D8STAGES, kD8Tile = QE_D8TILE, kD8J = kD8Tile / 8;
template <int MT>
constexpr size_t dec8d_smem() {
    // stages, partial scores (fp16, exactly the MMA results), per row tile P fragments + alpha
    return (size_t)kD8Stages * 2 * kD8Tile * D + (size_t)kD8Warps * MT * kD8J * 32 * 8 +
           (size_t)MT * 32 * (kD8J * 2 + 4) * 4;
}

// K4: the 4-bit cache (AttnShape::kv4): rows of kKv4Row bytes staged as they are; K fragments are converted with
// their group scale, V fragments as plain (n - 8 + kKv4Off) and the scale of V goes onto P (per key and 32-dim group,
// so each warp keeps one scaled P per group of its 64 dims); q and the output are in the rotated basis
template <int MT, bool K4 = false>
__device__ __forceinline__ void attn_dec8d_dev(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const AttnShape& s, const SeqView& v, const int* __restrict__ pos, int m, float* __restrict__ work,
    int split, int rt0, int rs, int leaf = -1) {
    constexpr int RB = K4 ? kKv4Row : D;  // bytes per cache row
    extern __shared__ __align__(128) uint4 sm[];
    uint8_t* stg = reinterpret_cast<uint8_t*>(sm);                       // [stage][K|V][tile][RB]
    uint2* sx = reinterpret_cast<uint2*>(stg + (size_t)kD8Stages * 2 * kD8Tile * RB);  // partial S
    constexpr int PW = kD8J * 2 + 4;  // words per lane: P fragments, alpha (16-byte aligned)
    uint32_t* spa = reinterpret_cast<uint32_t*>(sx + (size_t)kD8Warps * MT * kD8J * 32);  // [MT][32][PW]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0];
    const int kv = blockIdx.x;
    const int G = (s.kv_qe[kv] - s.kv_qb[kv]) * m;
    if (rt0 * 16 >= G) return;
    if (rs) {
        const bool short_ctx = pos[0] + m + 8 <= kD8RsMax;
        if ((rs == 1) != short_ctx) return;
    }
    // local key space of this GPU's share of the head (kv-pos-split; a full head: rank = id)
    const PosMap pm = s.kv_pm[kv];
    const int p0l = pm_rank(pm, p0), splitl = pm_rank(pm, v.split);
    const int L = pm_rank(pm, p0 + m);
    const int k0wa = dec8_first(p0, s.win), k0w = pm_rank(pm, k0wa);
    const int chunk = dec8_chunk_pm(s, kv, p0l - k0w, p0 - k0wa);
    // [q27-sib] tree step: leaf rows (5..7) attend at their tree position p0 + mi - 4; the leaf pass (leaf >= 0) redoes
    // only the split holding leaf j's true position tp, with the key at tp read from the leaf's own slot p0 + 5 + j: the
    // split's partials are then the ones of a linear row at tp (same keys, slots, tiles and order)
    const bool tree = s.sib && s.sib[0] && m == 8;
    const int tp = p0 + 1 + leaf;
    if (leaf >= 0) {
        if (!tree) return;
        split = (pm_rank(pm, tp) - k0w) / chunk;
    }
    const int kbeg = k0w + split * chunk, kend = min(L, kbeg + chunk);
    float* wacc = work + ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 256;
    float* wml = work + (size_t)s.nkv * kAttnSplits * kMaxGroup * 256 +
                 ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 2;
    if (kbeg >= kend) {
        for (int r = rt0 * 16 + tid; r < min(G, (rt0 + MT) * 16); r += blockDim.x) {
            if (leaf >= 0 && r % m != 5 + leaf) continue;
            wml[r * 2] = -FLT_MAX;
            wml[r * 2 + 1] = 0.f;
        }
        return;
    }
    auto row_q = [&](int r, int& qrow, int& qpos) {
        const int rr = min(r, G - 1);
        const int hl = rr / m, mi = rr % m;
        qrow = mi * s.nq + s.kv_qb[kv] + hl;
        qpos = p0 + mi - (tree && mi >= 5 ? 4 : 0);
    };
    const int d0 = warp * 64;  // this warp's dims
    // Q fragments for its 64 dims (4 chunks of 16), dims permuted like attn_dec8
    uint32_t qf[MT][4][4];
    int qpos[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        int qa, qb2;
        row_q((rt0 + mt) * 16 + g, qa, qpos[mt][0]);
        row_q((rt0 + mt) * 16 + g + 8, qb2, qpos[mt][1]);
        const bf16* ra = q + (size_t)qa * D;
        const bf16* rb = q + (size_t)qb2 * D;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int d = d0 + kk * 16 + 4 * t;
            auto cv = [](const bf16* p) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(p));
                return pack_f16(f.x, f.y);
            };
            qf[mt][kk][0] = cv(ra + d);
            qf[mt][kk][1] = cv(rb + d);
            qf[mt][kk][2] = cv(ra + d + 2);
            qf[mt][kk][3] = cv(rb + d + 2);
        }
    }
    const int ntiles = (kend - kbeg + kD8Tile - 1) / kD8Tile;
    const uint8_t* kcb = kc + head_rows(s, kv, v.max_t) * RB;
    const uint8_t* vcb = vc + head_rows(s, kv, v.max_t) * RB;
    const uint8_t* kcb2 = (const uint8_t*)v.kc2 + head_rows(s, kv, v.split) * RB;
    const uint8_t* vcb2 = (const uint8_t*)v.vc2 + head_rows(s, kv, v.split) * RB;
    auto load_tile = [&](int stage, int tile) {
        const int k0 = kbeg + tile * kD8Tile;
        uint8_t* ks = stg + (size_t)stage * 2 * kD8Tile * RB;
        uint8_t* vs = ks + kD8Tile * RB;
        if (K4) {  // 9 chunks of 16 bytes per row, no swizzle (the fragment reads below are conflict-free)
            for (int i = tid; i < kD8Tile * (kKv4Row / 16); i += kD8Warps * 32) {
                const int r = i / (kKv4Row / 16), c = i % (kKv4Row / 16);
                const int key = k0 + r;
                const bool ok = key < kend;
                const int kk = min(key, kend - 1);
                const bool pre = kk < splitl;
                const size_t off = (size_t)(pre ? kk : kk - splitl) * kKv4Row + c * 16;
                cp_async16(ks + r * kKv4Row + c * 16, (pre ? kcb2 : kcb) + off, ok);
                cp_async16(vs + r * kKv4Row + c * 16, (pre ? vcb2 : vcb) + off, ok);
            }
            return;
        }
        for (int i = tid; i < kD8Tile * 16; i += kD8Warps * 32) {
            const int r = i >> 4, c = i & 15;
            const int key = k0 + r;
            const bool ok = key < kend;
            int kk = min(key, kend - 1);
            if (leaf >= 0 && kk == tp) kk = p0 + 5 + leaf;  // [q27-sib] the leaf's own key / value
            const bool pre = kk < splitl;  // shared prefix region
            const size_t off = (size_t)(pre ? kk : kk - splitl) * D + c * 16;
            cp_async16(ks + r * D + ((c ^ (r & 7)) << 4), (pre ? kcb2 : kcb) + off, ok);
            cp_async16(vs + r * D + ((c ^ ((r >> 1) & 7)) << 4), (pre ? vcb2 : vcb) + off, ok);
        }
    };
    float o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    float mx[MT][2], l[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) mx[mt][0] = mx[mt][1] = -FLT_MAX, l[mt][0] = l[mt][1] = 0.f;
    // K4 (review M1): P x V-scale is rounded to fp16 before the PV MMA; a power of two vf lifts it out of the fp16
    // subnormals (P ~1e-6 at long context times scales ~1e-2), sized from the layer's V range (vs x 448) so the operand
    // vf x scale stays <= 16384 / 7.5; divided out with vscale. The K4 PV MMA accumulates in fp32 (re-review N1: a flat
    // tile has P summing to 32, which overflowed the fp16 accumulator at vf up to 4096)
    const float vf = K4 ? fminf(fmaxf(exp2f(floorf(log2f(16384.f / fmaxf(s.vs * 448.f, 1e-3f)))), 1.f), 4096.f) : 1.f;
    const float kscale = K4 ? 1.f : s.ks * 256.f, vscale = K4 ? 1.f / vf : s.vs * 256.f;
    const float scale = 0.0625f * 1.4426950408889634f * kscale;

#pragma unroll
    for (int sidx = 0; sidx < kD8Stages - 1; sidx++) {
        if (sidx < ntiles) load_tile(sidx, sidx);
        cp_commit();
    }
    for (int tile = 0; tile < ntiles; tile++) {
        const int nt = tile + kD8Stages - 1;
        if (nt < ntiles) load_tile(nt % kD8Stages, nt);
        cp_commit();
        cp_wait<kD8Stages - 1>();
        __syncthreads();
        const uint8_t* ks = stg + (size_t)(tile % kD8Stages) * 2 * kD8Tile * RB;
        const uint8_t* vs = ks + kD8Tile * RB;
        // partial scores over this warp's 64 dims (fp16-accumulate MMA: GA102 runs it at twice
        // the fp32-accumulate rate; 64-term partials are summed in fp32 below)
        float sc[MT][kD8J][4];
        uint32_t sh[MT][kD8J][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int j = 0; j < kD8J; j++) sh[mt][j][0] = sh[mt][j][1] = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int c = warp * 4 + kk;  // 16-byte chunk = 16 dims
#pragma unroll
            for (int j = 0; j < kD8J; j++) {
                const int r = j * 8 + g;
                uint32_t b0, b1;
                if (K4) {
                    const uint8_t* kr = ks + r * kKv4Row;
                    const uint32_t w = *reinterpret_cast<const uint16_t*>(kr + c * 8 + 2 * t);
                    const __half2 sc2 = __half2half2(reinterpret_cast<const __half*>(kr + 128)[c >> 1]);
                    kv4_frag(w | (w << 8), sc2, b0, b1);
                } else {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(ks + r * D + ((c ^ (r & 7)) << 4) + 4 * t);
                    b0 = e4m3x2_to_f16x2(__byte_perm(w, 0, 0x4140));
                    b1 = e4m3x2_to_f16x2(__byte_perm(w, 0, 0x4342));
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++) mma_hacc(sh[mt][j], qf[mt][kk], b0, b1);
            }
        }
        // exchange partial scores (fp16 MMA results): sx[warp][mt][j][lane]
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int j = 0; j < kD8J; j++)
                sx[(((size_t)warp * MT + mt) * kD8J + j) * 32 + lane] = make_uint2(sh[mt][j][0], sh[mt][j][1]);
        __syncthreads();
        // row tile mt's softmax is computed once, by warp mt (its owner: keeps mx / l), and its
        // P fragments and rescale factors are shared with the other warps through smem
        const int kt0 = kbeg + tile * kD8Tile;
        const bool tail = kt0 + kD8Tile > p0l;  // only these tiles need the absolute position
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            if (warp != mt) continue;
#pragma unroll
            for (int j = 0; j < kD8J; j++) {
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w2 = 0; w2 < kD8Warps; w2++) {  // fixed order, in fp32
                    const uint2 hb = sx[(((size_t)w2 * MT + mt) * kD8J + j) * 32 + lane];
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&hb.x));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&hb.y));
                    a.x += lo.x; a.y += lo.y; a.z += hi.x; a.w += hi.y;
                }
                sc[mt][j][0] = a.x; sc[mt][j][1] = a.y; sc[mt][j][2] = a.z; sc[mt][j][3] = a.w;
            }
            float tmax[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
            for (int j = 0; j < kD8J; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int key = kt0 + j * 8 + 2 * t + (e & 1);
                    const int qp = (e < 2) ? qpos[mt][0] : qpos[mt][1];
                    float v = sc[mt][j][e] * scale;
                    if (key >= kend || (tail && pm_unrank(pm, key) > qp)) v = -FLT_MAX;
                    sc[mt][j][e] = v;
                    tmax[e >> 1] = fmaxf(tmax[e >> 1], v);
                }
            float al[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 1));
                tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 2));
                const float nm = fmaxf(mx[mt][r], tmax[r]);
                al[r] = (mx[mt][r] == -FLT_MAX) ? 0.f : exp2f(mx[mt][r] - nm);
                mx[mt][r] = nm;
            }
            float rs[2] = {0.f, 0.f};
#pragma unroll
            for (int j = 0; j < kD8J; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float v = sc[mt][j][e];
                    const float pv = (v == -FLT_MAX) ? 0.f : exp2f(v - mx[mt][e >> 1]);
                    sc[mt][j][e] = pv;
                    rs[e >> 1] += pv;
                }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 1);
                rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 2);
                l[mt][r] = l[mt][r] * al[r] + rs[r];
            }
            uint32_t* dst = spa + ((size_t)mt * 32 + lane) * PW;
#pragma unroll
            for (int j = 0; j < kD8J; j++) {
                dst[j * 2] = pack_f16(sc[mt][j][0], sc[mt][j][1]);
                dst[j * 2 + 1] = pack_f16(sc[mt][j][2], sc[mt][j][3]);
            }
            *reinterpret_cast<float2*>(dst + kD8J * 2) = make_float2(al[0], al[1]);
        }
        __syncthreads();
        // A fragments of P per 16-key step: {j=2s (rows g, g+8), j=2s+1}
        uint32_t pa[MT][kD8Tile / 16][4];
        float alpha[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const uint32_t* src = spa + ((size_t)mt * 32 + lane) * PW;
#pragma unroll
            for (int s16 = 0; s16 < kD8Tile / 16; s16++) {
                const uint4 pk = *reinterpret_cast<const uint4*>(src + s16 * 4);
                pa[mt][s16][0] = pk.x; pa[mt][s16][1] = pk.y; pa[mt][s16][2] = pk.z; pa[mt][s16][3] = pk.w;
            }
            const float2 al = *reinterpret_cast<const float2*>(src + kD8J * 2);
            alpha[mt][0] = al.x; alpha[mt][1] = al.y;
        }
        // K4: P x (V scale of the key, per 32-dim group of this warp's dims): pq[grp][mt][s16][4]
        uint32_t pq[K4 ? 2 : 1][MT][kD8Tile / 16][4];
        if (K4) {
#pragma unroll
            for (int gq = 0; gq < 2; gq++)
#pragma unroll
                for (int s16 = 0; s16 < kD8Tile / 16; s16++) {
                    const int k0 = s16 * 16 + 2 * t, grp = warp * 2 + gq;
                    auto vsc = [&](int key) { return reinterpret_cast<const __half*>(vs + key * kKv4Row + 128)[grp]; };
                    // (in fp32, saturating before the fp16 rounding: re-review N4)
                    auto sv = [&](int key) { return __float2half_rn(fminf(__half2float(vsc(key)) * vf, 65504.f)); };
                    const __half2 sa = __halves2half2(sv(k0), sv(k0 + 1)), sb = __halves2half2(sv(k0 + 8), sv(k0 + 9));
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        pq[gq][mt][s16][0] = hmul2u(pa[mt][s16][0], sa);
                        pq[gq][mt][s16][1] = hmul2u(pa[mt][s16][1], sa);
                        pq[gq][mt][s16][2] = hmul2u(pa[mt][s16][2], sb);
                        pq[gq][mt][s16][3] = hmul2u(pa[mt][s16][3], sb);
                    }
                }
        }
        // O += P V over this warp's 64 dims (8 n8 tiles); each V fragment serves all row tiles
#pragma unroll
        for (int nd = 0; nd < 8; nd++) {
            const int d = d0 + nd * 8 + g, c = d >> 4, cb = d & 15;
            uint32_t bv[kD8Tile / 16][2];
            if (K4) {
                const int bo = d >> 1, sh = (d & 1) * 4;
#pragma unroll
                for (int s16 = 0; s16 < kD8Tile / 16; s16++) {
                    const int ka = s16 * 16 + 2 * t, kb2 = ka + 8;
                    auto nib = [&](int key) { return ((uint32_t)vs[key * kKv4Row + bo] >> sh) & 0xFu; };
                    bv[s16][0] = kv4_vpair(nib(ka) | (nib(ka + 1) << 16));
                    bv[s16][1] = kv4_vpair(nib(kb2) | (nib(kb2 + 1) << 16));
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    float c4[4] = {0.f, 0.f, 0.f, 0.f};  // (fp32 accumulate: N1)
#pragma unroll
                    for (int s16 = 0; s16 < kD8Tile / 16; s16++) mma_f16(c4, pq[K4 ? nd >> 2 : 0][mt][s16], bv[s16][0], bv[s16][1]);
                    o[mt][nd][0] = o[mt][nd][0] * alpha[mt][0] + c4[0];
                    o[mt][nd][1] = o[mt][nd][1] * alpha[mt][0] + c4[1];
                    o[mt][nd][2] = o[mt][nd][2] * alpha[mt][1] + c4[2];
                    o[mt][nd][3] = o[mt][nd][3] * alpha[mt][1] + c4[3];
                }
                continue;
            }
#pragma unroll
            for (int s16 = 0; s16 < kD8Tile / 16; s16++) {
                const int ka = s16 * 16 + 2 * t, kb2 = ka + 8;
                const int oa = ((c ^ ((ka >> 1) & 7)) << 4) + cb, ob = ((c ^ ((kb2 >> 1) & 7)) << 4) + cb;
                const uint32_t x0 = (uint32_t)vs[ka * D + oa] | ((uint32_t)vs[(ka + 1) * D + oa] << 16);
                const uint32_t x1 = (uint32_t)vs[kb2 * D + ob] | ((uint32_t)vs[(kb2 + 1) * D + ob] << 16);
                bv[s16][0] = e4m3x2_to_f16x2(x0);
                bv[s16][1] = e4m3x2_to_f16x2(x1);
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {  // o = o * alpha + (P V of this tile, fp16 acc)
                uint32_t c2[2] = {0u, 0u};
#pragma unroll
                for (int s16 = 0; s16 < kD8Tile / 16; s16++) mma_hacc(c2, pa[mt][s16], bv[s16][0], bv[s16][1]);
                const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&c2[0]));
                const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&c2[1]));
                o[mt][nd][0] = o[mt][nd][0] * alpha[mt][0] + lo.x;
                o[mt][nd][1] = o[mt][nd][1] * alpha[mt][0] + lo.y;
                o[mt][nd][2] = o[mt][nd][2] * alpha[mt][1] + hi.x;
                o[mt][nd][3] = o[mt][nd][3] * alpha[mt][1] + hi.y;
            }
        }
        __syncthreads();  // sx and this stage are reused
    }
    cp_wait<0>();
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int row = (rt0 + mt) * 16 + g + r * 8;
            if (row >= G) continue;
            if (leaf >= 0 && row % m != 5 + leaf) continue;  // [q27-sib] the leaf pass writes only its row
#pragma unroll
            for (int nd = 0; nd < 8; nd++) {
                const int d = d0 + nd * 8 + 2 * t;
                *reinterpret_cast<float2*>(wacc + (size_t)row * 256 + d) =
                    make_float2(o[mt][nd][r * 2] * vscale, o[mt][nd][r * 2 + 1] * vscale);
            }
            if (warp == mt && t == 0) {  // the row tile's softmax owner
                wml[row * 2] = mx[mt][r] == -FLT_MAX ? -FLT_MAX : mx[mt][r] * 0.6931471805599453f;
                wml[row * 2 + 1] = l[mt][r];
            }
        }
}

template <int MT, bool K4 = false>
__global__ void __launch_bounds__(kD8Warps * 32, 2) attn_dec8d_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    AttnShape s, const int* __restrict__ pos, int m, float* __restrict__ work, int rs = 0) {
    attn_dec8d_dev<MT, K4>(q, kc, vc, s, seq_view(s), pos, m, work, blockIdx.y % kAttnSplits, (blockIdx.y / kAttnSplits) * MT, rs);
}

// [q27-sib] leaf pass: grid (nkv, row tiles, 3 leaves), MT 1
__global__ void __launch_bounds__(kD8Warps * 32, 2) attn_dec8d_leaf_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    AttnShape s, const int* __restrict__ pos, int m, float* __restrict__ work) {
    attn_dec8d_dev<1, false>(q, kc, vc, s, seq_view(s), pos, m, work, 0, blockIdx.y, 0, blockIdx.z);
}

template <int MT, bool K4 = false>
__global__ void __launch_bounds__(kD8Warps * 32, 2) attn_dec8d_seg_kernel(const AttnSegs gs, const AttnShape s, int rs = 0) {
    const AttnSeg& c = gs.c[blockIdx.z];
    attn_dec8d_dev<MT, K4>(c.q, (const uint8_t*)c.kc, (const uint8_t*)c.vc, s, seq_view(c), c.pos, c.m, c.work,
                       blockIdx.y % kAttnSplits, (blockIdx.y / kAttnSplits) * MT, rs);
}

template <int RT, int KG>
__global__ void __launch_bounds__(RT * KG * 32) attn_dec8_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    AttnShape s, const int* __restrict__ pos, int m, float* __restrict__ work) {
    attn_dec8_dev<RT, KG>(q, kc, vc, s, seq_view(s), pos, m, work);
}

template <int RT, int KG>
__global__ void __launch_bounds__(RT * KG * 32) attn_dec8_seg_kernel(const AttnSegs g, const AttnShape s) {
    const AttnSeg& c = g.c[blockIdx.z];
    attn_dec8_dev<RT, KG>(c.q, (const uint8_t*)c.kc, (const uint8_t*)c.vc, s, seq_view(c), c.pos, c.m, c.work);
}

template <int RT, int KG>
void launch_dec8_seg(const AttnSegs& g, const AttnShape& s, cudaStream_t st) {
    attn_dec8_seg_kernel<RT, KG><<<dim3(s.nkv, kAttnSplits, g.n), RT * KG * 32, dec8_smem<RT, KG>(), st>>>(g, s);
}

template <int RT, int KG>
void launch_dec8(const bf16* q, const void* kc, const void* vc, const AttnShape& s, const int* pos,
                 int m, float* work, cudaStream_t st) {
    attn_dec8_kernel<RT, KG><<<dim3(s.nkv, kAttnSplits), RT * KG * 32, dec8_smem<RT, KG>(), st>>>(
        q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work);
}
template <int RT, int KG>
void set_dec8() {
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8_kernel<RT, KG>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8_smem<RT, KG>()));
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8_seg_kernel<RT, KG>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8_smem<RT, KG>()));
}
constexpr int kDecKG = 2;

template <int NW, bool F8, bool DEC>
constexpr size_t smem_for() { return smem_bytes<NW, F8, bkv_for<F8, DEC>(), !DEC>(); }

template <int NW, bool F8, bool DEC>
void set_attr() {
    CUDA_CHECK(cudaFuncSetAttribute(attn_tc_kernel<NW, F8, DEC>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)smem_for<NW, F8, DEC>()));
}

template <int NW, bool F8, bool DEC>
void launch(dim3 grid, const bf16* q, const void* kc, const void* vc, const AttnShape& s,
            const float* proj, int ld, const int* pos, int m, bf16* out, float* work,
            cudaStream_t st) {
    attn_tc_kernel<NW, F8, DEC><<<grid, threads_for<NW>(), smem_for<NW, F8, DEC>(), st>>>(
        q, kc, vc, s, proj, ld, pos, m, out, work);
}

// Per-key int8 scales of the fp8 K cache for the QK8 prefill kernel, once per call instead of once per
// block: warp per local key row l < rank(pos[0] + m) of each local kv head, max |k| over the 256 dims
// (raw e4m3 bytes, as in attn_pf8_kernel's kscales), out[kv * ld + l] = (127 / max as half2, 1 / that).
// K smoothing: per-channel sums of the call's local key rows (fp16 values of the e4m3 cache * 2^-8) into
// acc[kv][256] (zeroed before), block = 256 channels, keys strided over the grid
__global__ void pattn_kmean_kernel(const uint8_t* __restrict__ kc, AttnShape s, const int* __restrict__ pos, int m,
                                   float* __restrict__ acc) {
    const int kv = blockIdx.y, d = threadIdx.x;
    const PosMap pm = s.kv_pm[kv];
    const int rows = pm_rank(pm, pos[0] + m), splitl = pm_rank(pm, s.split);
    const uint8_t* kb = kc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* kb2 = (const uint8_t*)s.kc2 + head_rows(s, kv, s.split) * D;
    float a = 0.f;
    for (int l = blockIdx.x; l < rows; l += gridDim.x) {
        const uint32_t b = (l < splitl ? kb2 + (size_t)l * D : kb + (size_t)(l - splitl) * D)[d];
        const unsigned short hb = (unsigned short)(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8));
        a += __half2float(__ushort_as_half(hb));
    }
    atomicAdd(acc + kv * D + d, a);
}

__global__ void pattn_kscale_kernel(const uint8_t* __restrict__ kc, AttnShape s, const int* __restrict__ pos, int m,
                                    uint2* __restrict__ out, int ld) {
    const int kv = blockIdx.y, lane = threadIdx.x & 31;
    const PosMap pm = s.kv_pm[kv];
    const int rows = pm_rank(pm, pos[0] + m), splitl = pm_rank(pm, s.split);
    const uint8_t* kb = kc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* kb2 = (const uint8_t*)s.kc2 + head_rows(s, kv, s.split) * D;
    const float kinv_rows = 1.f / (float)max(1, rows);
    for (int l = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); l < rows; l += gridDim.x * (blockDim.x / 32)) {
        const uint8_t* kr = l < splitl ? kb2 + (size_t)l * D : kb + (size_t)(l - splitl) * D;
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(kr) + lane);
        int km;
        if (s.kmu) {  // max |k - mu| with mu as the attention kernel computes it (fp16)
            uint32_t e0, o0, e1, o1;
            f8x4_to_f16(w.x, e0, o0);
            f8x4_to_f16(w.y, e1, o1);
            uint32_t mu[8];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int d = lane * 8 + 4 * j;
                auto mf = [&](int dd) { return __float2half_rn(s.kmu[kv * D + dd] * kinv_rows); };
                const __half2 a2 = __halves2half2(mf(d), mf(d + 2)), b2 = __halves2half2(mf(d + 1), mf(d + 3));
                mu[2 * j] = *reinterpret_cast<const uint32_t*>(&a2);
                mu[2 * j + 1] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            const uint32_t hm = h2_max(h2_max(h2_sub(e0, mu[0]) & 0x7FFF7FFFu, h2_sub(o0, mu[1]) & 0x7FFF7FFFu),
                                       h2_max(h2_sub(e1, mu[2]) & 0x7FFF7FFFu, h2_sub(o1, mu[3]) & 0x7FFF7FFFu));
            km = max((int)(hm & 0xFFFF), (int)(hm >> 16));  // fp16 magnitudes order as integers
        } else {
            const uint32_t hm = h2_max(h2_max(w.x & 0x007F007Fu, (w.x >> 8) & 0x007F007Fu),
                                       h2_max(w.y & 0x007F007Fu, (w.y >> 8) & 0x007F007Fu));
            km = max((int)(hm & 0xFFFF), (int)(hm >> 16)) << 7;  // the byte as fp16 * 2^-8
        }
#pragma unroll
        for (int o2 = 1; o2 < 32; o2 <<= 1) km = max(km, __shfl_xor_sync(0xffffffffu, km, o2));
        if (lane == 0) {
            const float kmax = __half2float(__ushort_as_half((unsigned short)km));
            const __half ih = __float2half_rn(kmax > 0.f ? fminf(127.f / kmax, 65504.f) : 0.f);
            const __half2 ih2 = __halves2half2(ih, ih);
            const float fi = __half2float(ih);
            out[(size_t)kv * ld + l] = make_uint2(*reinterpret_cast<const uint32_t*>(&ih2), __float_as_uint(fi > 0.f ? 1.f / fi : 0.f));
        }
    }
}

