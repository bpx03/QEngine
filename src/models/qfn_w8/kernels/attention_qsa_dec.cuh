// Flash-Next / Qwen4 kernels: QSA attention, decode / verify form and its transposed prefill forms. Lines 4372-5391 of flash_kernels.cuh before the R4 split.
// Holds: k_qsa_dec, k_qsa_rowt / k_qsa_rowp (QE_Q35).
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_qsa_prefill.cuh; not a standalone header.
// Decode / verify attention (m <= 32 rows): block = (kv head, row t, key split z) with 4 warps; the 12 q heads of the
// kv head are the 16-row MMA tile (rows 12..15 zero), so every K / V tile serves all 12 heads. Keys: all owned rows
// <= pos_t (sel == nullptr) or the row's selected blocks + its tail (as k_qsa_attn_b). Each warp walks its own
// 16-key tiles of the block's slice (fp8 -> fp16 in its smem), the 4 warps merge at the end; split z writes its
// partial to dst.o[z] (k_attn_merge combines the splits).
constexpr int QD_KEYS = 16, QD_SROW = HD + 8;
constexpr size_t QD_SMEM = (size_t)4 * 2 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 (prefill rows, FLASH_QD_KV1): one 16-key buffer per warp, K then V of the same tile in it, and the 4 warps merged
// one after another into one 16-row buffer: half the shared memory (2 blocks per SM instead of 1, the 255 registers
// still fit twice), the same tiles, the same order of every sum (bit-identical)
constexpr size_t QD_SMEM1 = (size_t)4 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 merge buffer row stride: HD + 8 floats, so the 8 row groups of a warp's fragment start in different banks (stride HD
// put all 8 on one bank: 8-way conflicts in every merge access, [qfn-qsa-merge-pad])
constexpr int QD_MS = HD + 8;
static_assert((size_t)4 * QD_KEYS * QD_SROW * 2 >= (size_t)16 * QD_MS * 4, "KV1: the merge buffer reuses the K / V area");
// GATE (tools/mb/mb_qsa.cu only, timing, wrong outputs): 1 = a warp loads / widens every second of its tiles (the
// per-row conversion work of two rows sharing each tile), 2 = only its first tile (no load / widening cost at all),
// 3 = 2 + no softmax (scale, max, exp, rescale), 4 = 3 + one ldmatrix per phase (MMA issue only), 5 = 2 + P.V in
// fp16-accumulate MMA added to the fp32 o (lossy candidate, [qfn-qsa-sm-gate]), 6 = no tiles (the
// block's fixed cost: flag wait, q fragments, merge, output), 7 = 6 without the merge / output, 8 = 7 without the
// q-flag wait (launch, setup and the completion count only)
// (GATE != 0 compiles only where QE_MB_GATES is defined: tools/mb/mb_qsa.cu; the engine cannot instantiate a gate)
#ifndef QE_MB_GATES
#define QE_MB_GATES 0
#endif
// K4: 4-bit rows (kv4_mode): a lane's half row is 64 nibble bytes + 4 fp16 group scales, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the key / value scales are 1)
template <bool KV1 = false, int GATE = 0, bool K4 = false, bool K8I = false>
__global__ void __launch_bounds__(128) k_qsa_dec(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                 const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                 const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                 Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                 int lbmax, const int* __restrict__ rpos = nullptr,
                                                 const int* __restrict__ rbase = nullptr, bool q16 = false,
                                                 KvMap km = KvMap(), const int* __restrict__ psel = nullptr, int mint = 0,
                                                 bool qll = false) { QE_IDLE_PROBE_SITE;
    static_assert(GATE == 0 || QE_MB_GATES, "k_qsa_dec GATE variants are timing-only (tools/mb/mb_qsa.cu)");
    static_assert(!(K4 && K8I), "k_qsa_dec: K4 and K8I are mutually exclusive");
    // qll ([q35-xll], 2 ranks, decode): the peer's q rows came as tagged words (k_qxsend16_ll: 6 fp16 + the exchange
    // number s); the block polls its row's words into shared memory instead of waiting on the flag
    __shared__ __align__(16) __half qls[(NQ / NKV) * HD];
    // q16: the peers' q rows arrived as fp16 (k_qxsend16: q / 16, the same values this kernel converts to)
    // mint > 0: the row uses Se = clamp(key tiles / mint, 1, S) of the S key splits (a short key list in 8 splits is
    // mostly per-block overhead: q loads, 16 KB of partials per block, the merge); blocks z >= Se only mark their
    // partial empty (M = -inf, which k_attn_merge skips). Se = S (long lists) gives the same work split as mint = 0.
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    const int kvh = blockIdx.x, t = blockIdx.y, z = blockIdx.z, S0 = gridDim.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int HPG0 = NQ / NKV;
    // the row's key list (batched rows: the row's own position and KV region)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile = (nit + QD_KEYS - 1) / QD_KEYS;
    // mint < 0 (chunks, [qfn-boot-det] M1): the keys are always cut into the S0 ranges of mint = 0 (chunk c = split c of
    // S0) and each of the Se = clamp(tiles / |mint|) blocks computes chunks [z S0 / Se, (z + 1) S0 / Se), one partial per
    // chunk: every partial (and so the merge) is bit-identical to mint = 0 whatever Se the launch size gave
    const bool chunk = mint < 0;
    const int mi = chunk ? -mint : mint;
    const int S = mi > 0 ? max(1, min(S0, ntile / mi)) : S0;
    if (z >= S) {  // unused split of a short key list: empty partial, then the completion count as every block
        if (threadIdx.x < HPG0 && !chunk) {
            float* out = dst.o[z] + ((size_t)t * NQ + kvh * HPG0 + threadIdx.x) * (HD + 2);
            out[HD] = -INFINITY;
            out[HD + 1] = 0.f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned s = *xq.seq + 1;
            __threadfence();
            if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
                *xq.done = 0;
                *xq.seq = s;
                __threadfence();
            }
        }
        return;
    }
    constexpr int NB = KV1 ? 1 : 2;  // K / V buffers per warp
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * NB * QD_KEYS * QD_SROW;
    __half* Vs = KV1 ? Ks : Ks + QD_KEYS * QD_SROW;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * NB * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    constexpr int HPG = NQ / NKV;  // 12 q heads per kv head
    if (qll) {
        // [qfn4-xllq3] per head of this kv group: its owner's tagged words (2 ranks: one owner = kv head kvh; more ranks:
        // a group's HPG heads can span two owners, own heads skipped); qls holds the group's heads in order
        const unsigned s = *xq.seq + 1;
        const int rw = QPC(p) * kQllHW;  // words per row of one owner's slot (as k_qxsend16_ll)
        {  // [qfn4-xll-epoch] the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
            const int nb = gridDim.x * gridDim.y * gridDim.z, bi = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
            const int per = kXllRows * rw;
            for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
                const int g = i / per;
                if (g == p.rank) continue;
                uint4* o = reinterpret_cast<uint4*>(xq.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * qper(p));
                reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
            }
        }
        __shared__ int s_qo[NQ / NKV][2];  // [review L4] per head of the group: owner, word offset in its row
        if (threadIdx.x < HPG) {
            const int h = kvh * HPG + threadIdx.x, ow = qown(p, h);
            s_qo[threadIdx.x][0] = ow;
            s_qo[threadIdx.x][1] = (h - qbeg(p, ow)) * kQllHW;
        }
        __syncthreads();
        for (int w = threadIdx.x; w < HPG * kQllHW; w += blockDim.x) {
            const int hh = w / kQllHW, wj = w % kQllHW, ow = s_qo[hh][0];
            if (ow == p.rank) continue;
            const uint4* src = reinterpret_cast<const uint4*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + ow) * XROWS * qper(p)) +
                               (size_t)t * rw + s_qo[hh][1] + wj;
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
                QE_WD_POLL(ws_, kWdQsaX, ow, s, v.w);
            } while (v.w != xll_tag(s));
            const unsigned u[3] = {v.x, v.y, v.z};
#pragma unroll
            for (int k = 0; k < 3; k++)
                if (6 * wj + 2 * k < HD) *reinterpret_cast<unsigned*>(&qls[hh * HD + 6 * wj + 2 * k]) = u[k];
        }
        if (threadIdx.x == 0) s_s = s;
    } else
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
#ifdef QE_Q35
        for (int ow = qown(p, kvh * HPG); ow < qown(p, kvh * HPG + HPG - 1); ow++)  // (the last owner: below)
            if (GATE != 8 && ow != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        const int ow2 = qown(p, kvh * HPG + HPG - 1);
#else
        for (int hh = kvh * HPG; hh < kvh * HPG + HPG; hh += QPC(p)) {
            const int ow = hh / QPC(p);
            if (GATE != 8 && ow != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        }
        const int ow2 = (kvh * HPG + HPG - 1) / QPC(p);
#endif
        if (GATE != 8 && ow2 != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow2) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow2, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow2)); }
        s_s = s;
    }
    __syncthreads();
    // Q fragments of heads kvh * 12 + g (rows g) and + g + 8 (rows g + 8 < 12)
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int h) -> const float* {
            const int owner = qown(p, h);
            return owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        auto qrow16 = [&](int h) -> const __half* {  // fp16 rows of a peer (nullptr: own head, fp32)
            const int owner = qown(p, h);
            if (qll) return owner == p.rank ? nullptr : qls + (h - kvh * HPG) * HD;  // (shared memory; [qfn4-xllq3] group order)
            return owner == p.rank || !q16 ? nullptr
                 : reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        const int h0 = kvh * HPG + g, h1 = kvh * HPG + g + 8;
        const float* q0 = qrow(h0);
        const float* q1 = g + 8 < HPG ? qrow(h1) : nullptr;
        const __half* q0h = qrow16(h0);
        const __half* q1h = g + 8 < HPG ? qrow16(h1) : nullptr;
        auto ld2 = [&](const float* f, const __half* hp, int c) -> uint32_t {
            if (hp) return qll ? *reinterpret_cast<const unsigned*>(hp + c) : __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            if (!f) return 0u;
            const float2 a = __ldcg(reinterpret_cast<const float2*>(f + c));
            return f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        };
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qa[kk][0] = ld2(q0, q0h, c);
            qa[kk][1] = ld2(q1, q1h, c);
            qa[kk][2] = ld2(q0, q0h, c + 8);
            qa[kk][3] = ld2(q1, q1h, c + 8);
        }
    }
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };
    const int cz0 = chunk ? z * S0 / S : z, cz1 = chunk ? (z + 1) * S0 / S : z + 1;
    for (int cz = cz0; cz < cz1; cz++) {
    if (cz > cz0) __syncthreads();  // the previous chunk's output reads of acc_s (the K / V area) are done
    const int SP = chunk ? S0 : S;
    const int tile0 = cz * ntile / SP, tile1 = GATE >= 6 ? tile0 : (cz + 1) * ntile / SP;  // (GATE 6: no tiles, the fixed cost)
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;  // (KV1: this lane's V half-row, loaded after Q.K)
        bool vok = false;
        uint2 vsc4 = make_uint2(0u, 0u);  // (K4, KV1: the V half-row's 4 group scales)
        const int wti = (tile - tile0 - warp) >> 2;  // (GATE: this warp's tile count)
        const bool gld = GATE == 0 || (GATE == 1 ? (wti & 1) == 0 : wti == 0);
        // 16 keys x 256 fp8 for K and V: lane owns key (lane >> 1), half (lane & 1) of the row = 128 bytes = 8 uint4
        if (gld) {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            if (psel) {  // KV streaming, blocks resolved by the residency pass: entry it / 4 (selection, then the tail)
                constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
                const int bl = ok ? psel[(size_t)(sel ? t : 0) * lbmax + (it >> 2)] : 0;
                const size_t row = bl >= 0 ? (size_t)bl * 4 + (it & 3) : (size_t)(-bl - 1) * 4 + (it & 3);
                const uint8_t* kb_ = bl >= 0 ? kc : km.hk;
                const uint8_t* vb_ = bl >= 0 ? vc : km.hv;
                kr8 = kb_ + (row * NKV + kvh) * HB;
                vr8 = vb_ + (row * NKV + kvh) * HB;
                ksr = (bl >= 0 ? ks : km.hks) + (row * NKV + kvh) * SF;
                vsr = (bl >= 0 ? vs : km.hvs) + (row * NKV + kvh) * SF;
            } else
            kv_rowp<K4>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            if constexpr (K4) {  // half row hf: dims 128 hf .. + 127 = groups 4 hf .. 4 hf + 3 (16 nibble bytes each)
                const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 64);
                const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 64);
                const uint2 ksc = ok ? __ldg(reinterpret_cast<const uint2*>(ksr) + hf) : make_uint2(0u, 0u);
                vsc4 = ok ? __ldg(reinterpret_cast<const uint2*>(vsr) + hf) : make_uint2(0u, 0u);
                vrow = vp;
                vok = ok;
                if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned short sk = (unsigned short)(((c & 2) ? ksc.y : ksc.x) >> (16 * (c & 1)));
                    n4x32_st(ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), sk, Ks + key * QD_SROW + hf * 128 + c * 32);
                    if (!KV1) {
                        const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                        n4x32_st(ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
                    }
                }
                if (hf == 0) {
                    kss[key] = ok ? 1.f : 0.f;
                    vss[key] = ok ? 1.f : 0.f;
                }
            } else {
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));  // V half-row (one 128 B line) during Q.K (review L2)
#pragma unroll
            for (int c = 0; c < 8; c++) {
                if (KV1) {  // K only now; V into the same buffer after Q.K
                    const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                    uint32_t kh[8];
                    kv8x4_h<K8I>(kw.x, kh[0], kh[1]); kv8x4_h<K8I>(kw.y, kh[2], kh[3]); kv8x4_h<K8I>(kw.z, kh[4], kh[5]); kv8x4_h<K8I>(kw.w, kh[6], kh[7]);
                    uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                    kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                    continue;
                }
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), vw = ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8], vh[8];
                kv8x4_h<K8I>(kw.x, kh[0], kh[1]); kv8x4_h<K8I>(kw.y, kh[2], kh[3]); kv8x4_h<K8I>(kw.z, kh[4], kh[5]); kv8x4_h<K8I>(kw.w, kh[6], kh[7]);
                kv8x4_h<K8I>(vw.x, vh[0], vh[1]); kv8x4_h<K8I>(vw.y, vh[2], vh[3]); kv8x4_h<K8I>(vw.z, vh[4], vh[5]); kv8x4_h<K8I>(vw.w, vh[6], vh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * kKv8Scale<K8I> : 0.f;
                vss[key] = ok ? *vsr * kKv8Scale<K8I> : 0.f;
            }
            }  // (fp8)
        }
        __syncwarp();
        float sc[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        uint32_t bq[4];
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t* b = bq;
            if (GATE != 4 || kk == 0) ta_ldsm4(b, Ks + ((lane & 7) + ((lane >> 4) << 3)) * QD_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma16(sc[0], qa[kk], b[0], b[1]);
            mma16(sc[1], qa[kk], b[2], b[3]);
        }
        float c0 = 1.f, c1 = 1.f;
        if constexpr (GATE < 3 || GATE == 5) {
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e;
                const bool ok = k0 + key < nit;
                const float kf = kss[key];
                sc[j][e] = ok ? sc[j][e] * kf : -INFINITY;
                sc[j][2 + e] = ok ? sc[j][2 + e] * kf : -INFINITY;
                mx0 = fmaxf(mx0, sc[j][e]);
                mx1 = fmaxf(mx1, sc[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0);
        c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                sc[j][e] = nm0 == -INFINITY ? 0.f : __expf(sc[j][e] - nm0);
                sc[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(sc[j][2 + e] - nm1);
                ls0 += sc[j][e];
                ls1 += sc[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            sc[j][0] *= va; sc[j][1] *= vb; sc[j][2] *= va; sc[j][3] *= vb;
        }
        }  // (GATE 3 / 4: no softmax)
        if (KV1 && gld && K4) {  // (4-bit) V of the tile into the K buffer
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                n4x32_st(vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
            }
            __syncwarp();
        } else if (KV1 && gld) {  // V of the tile into the K buffer (every lane's Q.K fragments were read: ldmatrix before mma)
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                kv8x4_h<K8I>(vw.x, vh[0], vh[1]); kv8x4_h<K8I>(vw.y, vh[2], vh[3]); kv8x4_h<K8I>(vw.z, vh[4], vh[5]); kv8x4_h<K8I>(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            __syncwarp();
        }
        uint32_t a[4];
        a[0] = f2h2(sc[0][0], sc[0][1]);
        a[1] = f2h2(sc[0][2], sc[0][3]);
        a[2] = f2h2(sc[1][0], sc[1][1]);
        a[3] = f2h2(sc[1][2], sc[1][3]);
        uint32_t bv[4];
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t* b = bv;
            if (GATE != 4 || dp == 0) ta_ldsm4t(b, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + dp * 16 + (lane >> 4) * 8);
            if constexpr (GATE == 5) {  // (spill-free form: the o *= c rescale above stays, only the MMA is swapped)
                uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                xh_mma(h0, a, b[0], b[1]);
                xh_mma(h1, a, b[2], b[3]);
                const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
                const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
                const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
                const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
                o[2 * dp][0] += e0.x; o[2 * dp][1] += e0.y; o[2 * dp][2] += e1.x; o[2 * dp][3] += e1.y;
                o[2 * dp + 1][0] += e2.x; o[2 * dp + 1][1] += e2.y; o[2 * dp + 1][2] += e3.x; o[2 * dp + 1][3] += e3.y;
            } else {
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if constexpr (GATE < 7) {
    // merge the 4 warps: rows g (head g) and g + 8 (head g + 8 < 12)
    if (t4 == 0) { wm[warp][g] = m0; wm[warp][g + 8] = m1; wl[warp][g] = l0; wl[warp][g + 8] = l1; }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { M0 = fmaxf(M0, wm[w][g]); M1 = fmaxf(M1, wm[w][g + 8]); }
    const float f0 = m0 == -INFINITY ? 0.f : __expf(m0 - M0), f1 = m1 == -INFINITY ? 0.f : __expf(m1 - M1);
    float L0 = 0.f, L1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        L0 += wm[w][g] == -INFINITY ? 0.f : __expf(wm[w][g] - M0) * wl[w][g];
        L1 += wm[w][g + 8] == -INFINITY ? 0.f : __expf(wm[w][g + 8] - M1) * wl[w][g + 8];
    }
    // sum the warps' scaled accumulators through shared memory (reuses the K / V area: [4 warps][16 rows][HD])
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);
    if (KV1) {  // one 16-row buffer: warp 0 writes, warps 1..3 add in turn (((a0 + a1) + a2) + a3, as the 4-buffer sum)
        for (int w = 0; w < 4; w++) {
            if (warp == w) {
#pragma unroll
                for (int j = 0; j < HD / 8; j++) {
                    const int c = j * 8 + t4 * 2;
                    float2* r0 = reinterpret_cast<float2*>(acc_s + (size_t)g * QD_MS + c);
                    float2* r1 = reinterpret_cast<float2*>(acc_s + (size_t)(g + 8) * QD_MS + c);
                    // (explicit rounding: the 4-buffer path rounds o * f on its store, then adds; no FMA contraction here)
                    float2 a0 = make_float2(__fmul_rn(o[j][0], f0), __fmul_rn(o[j][1], f0));
                    float2 a1 = make_float2(__fmul_rn(o[j][2], f1), __fmul_rn(o[j][3], f1));
                    if (w != 0) {
                        const float2 p0 = *r0, p1 = *r1;
                        a0 = make_float2(__fadd_rn(p0.x, a0.x), __fadd_rn(p0.y, a0.y));
                        a1 = make_float2(__fadd_rn(p1.x, a1.x), __fadd_rn(p1.y, a1.y));
                    }
                    *r0 = a0;
                    *r1 = a1;
                }
            }
            __syncthreads();
        }
    } else {
#pragma unroll
    for (int j = 0; j < HD / 8; j++) {
        const int c = j * 8 + t4 * 2;
        acc_s[((size_t)warp * 16 + g) * HD + c] = o[j][0] * f0;
        acc_s[((size_t)warp * 16 + g) * HD + c + 1] = o[j][1] * f0;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c] = o[j][2] * f1;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c + 1] = o[j][3] * f1;
    }
    __syncthreads();
    }
    float* out = dst.o[cz];
    for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD;
        const float v = KV1 ? acc_s[(size_t)row * QD_MS + d]
                            : acc_s[(size_t)row * HD + d] + acc_s[((size_t)16 + row) * HD + d] + acc_s[((size_t)32 + row) * HD + d] +
                                  acc_s[((size_t)48 + row) * HD + d];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = v;
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    (void)L0; (void)L1;
    }  // (GATE 7 / 8: no merge / output)
    }  // chunks
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
#ifdef QE_Q35  // [q4pf-rowt] / [q4pf-rowp] assume 8 q heads per kv head (QFN: 12); review H1
// [q4pf2c-rowtp] TP ranks: the q rows of kv head kvh's 8 heads may belong to a peer (the q exchange, as k_qsa_dec):
// thread 0 waits for every owner's flag of exchange s; rp_qrow / rp_qrow16 address a head's row (own: qb fp32; peer: the
// receive slot, fp32 or fp16 = q / 16 as k_qxsend16 sent it). One rank: own rows only (the flag loop is empty).
__device__ __forceinline__ void rp_qwait(const Plan& p, const Xchg& xq, int kvh, unsigned s) {
    constexpr int HPG = NQ / NKV;
    for (int h = kvh * HPG; h < kvh * HPG + HPG; h++) {
        const int ow = qown(p, h);
        if (ow == p.rank || (h > kvh * HPG && qown(p, h - 1) == ow)) continue;
        for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { __nanosleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
    }
}
// Q^T fragments of row t, head kvh * 8 + g (dims kk * 16 + 2 t4 (+1) and + 8): bit-identical to the own-row load for
// fp32 rows; peer fp16 rows hold the same q / 16 values k_qsa_dec reads
__device__ __forceinline__ void rp_qfrag(uint32_t (*qf)[2], const float* qb, const Plan& p, const Xchg& xq, bool q16, unsigned s,
                                         int t, int h, int t4) {
    const int owner = qown(p, h);
    if (owner != p.rank && q16) {
        const __half* hp = reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                           (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qf[kk][0] = __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            qf[kk][1] = __ldcg(reinterpret_cast<const unsigned*>(hp + c + 8));
        }
        return;
    }
    const float* q0 = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                      : xq.recv[p.rank] + (((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++) {
        const int c = kk * 16 + 2 * t4;
        const float2 a = __ldcg(reinterpret_cast<const float2*>(q0 + c));
        const float2 b = __ldcg(reinterpret_cast<const float2*>(q0 + c + 8));
        qf[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        qf[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
    }
}
// [q4pf-rowt] prefill rows from position kPfselMax, one rank, FP8 K / V: k_qsa_dec<true> (KV1) with the MMAs transposed.
// With 8 q heads per kv head (Qwen4-35B) the q rows filled half of each 16-row tile; here S^T = K Q^T (keys as M, the
// 8 heads as N of m16n8k16) and O^T = V^T P^T (dims as M), so every tile is full: half the MMAs, o in 64 registers
// instead of 128. The keys, the per-element softmax (max / exp / scales), the per-thread row-sum order (0 + s_2t +
// s_2t+1 + s_8+2t + s_9+2t per tile, lanes summed (01)(23) at the end), the 4-warp merge and the output are those of
// k_qsa_dec<true>; the MMAs see the same products in the same k order. grid (NKV, m), 128 threads, QD_SMEM1.
// Only HPG == 8 (static_assert), S = 1, own q rows (fp32), no 4-bit K / V, no streaming psel.
template <int GATE = 0, bool F16 = false>  // (GATE: timing-only variants for tools/mb/mb_rowt.cu: 1 = only each warp's first tile loaded / widened, 2 = no MMAs, 3 = K / V bytes loaded but not widened / stored;
// F16: [q4pf-kv16] kc / vc are fp16 copies of the widened K / V ([row][NKV][HD] halves = the fp8 values / 256), loaded by cp.async)
__global__ void __launch_bounds__(128) k_qsa_rowt(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                  const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                  const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                  Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                  int lbmax, const int* __restrict__ rbase, KvMap km, bool q16 = false) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowt: 8 q heads per kv head (the N of m16n8k16)");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][16][8 + 2];  // per warp P^T staging [key][head]
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int pos = *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile = (nit + QD_KEYS - 1) / QD_KEYS;
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();
    // Q^T fragments (B of S^T = K Q^T): head kvh * 8 + g, dims kk * 16 + 2 t4 (+ 1) and + 8 (q / 16 in fp16, as k_qsa_dec)
    uint32_t qf[HD / 16][2];
    rp_qfrag(qf, qb, p, xq, q16, s_s, t, kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };
    // o^T[dp]: dims dp * 16 + g (c0 / c1) and + 8 (c2 / c3), heads 2 t4 (c0 / c2) and 2 t4 + 1 (c1 / c3)
    float o[HD / 16][4];
#pragma unroll
    for (int j = 0; j < HD / 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;  // heads 2 t4 (a), 2 t4 + 1 (b)
    for (int tile = warp; tile < ntile; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;
        bool vok = false;
        const bool gld = GATE != 1 || tile == warp;
        if (gld) {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
if constexpr (F16) {
                const __half* k16 = reinterpret_cast<const __half*>(kc) + ((size_t)r * NKV + kvh) * HD + hf * 128;
                vrow = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(vc) + ((size_t)r * NKV + kvh) * HD + hf * 128);
#pragma unroll
                for (int c = 0; c < 16; c++) {
                    const unsigned sa = (unsigned)__cvta_generic_to_shared(Ks + key * QD_SROW + hf * 128 + c * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(k16 + c * 8), "r"(ok ? 16 : 0));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
            } else if constexpr (GATE == 3) {  // timing: the K bytes loaded, no widening / shared stores
                uint32_t x = 0;
#pragma unroll
                for (int c = 0; c < 8; c++) { const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0); x ^= kw.x ^ kw.y ^ kw.z ^ kw.w; }
                if (x == 0x12345678u) Ks[key] = __float2half(1.f);
            } else
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        float sc[4] = {0.f, 0.f, 0.f, 0.f};  // keys g (0, 1) / g + 8 (2, 3), heads 2 t4 (0, 2) / 2 t4 + 1 (1, 3)
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            if (GATE != 2) mma16(sc, a, qf[kk][0], qf[kk][1]);
        }
        const bool okg = k0 + g < nit, okg8 = k0 + g + 8 < nit;
        {
            const float kg = kss[g], kg8 = kss[g + 8];
            sc[0] = okg ? sc[0] * kg : -INFINITY;
            sc[1] = okg ? sc[1] * kg : -INFINITY;
            sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
            sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
        }
        float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
        }
        const float nma = fmaxf(ma, mxa), nmb = fmaxf(mb, mxb);
        const float ca = nma == -INFINITY ? 1.f : __expf(ma - nma);
        const float cb = nmb == -INFINITY ? 1.f : __expf(mb - nmb);
        sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
        sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
        sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
        sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
        // the tile's row sums in k_qsa_dec's order: the even-g lane (g = 2 u) sums keys 2u, 2u + 1, 8 + 2u, 9 + 2u
        {
            const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
            const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
            float lsa = 0.f, lsb = 0.f;
            lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
            lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
            la = la * ca + lsa;
            lb = lb * cb + lsb;
        }
        ma = nma;
        mb = nmb;
#pragma unroll
        for (int j = 0; j < HD / 16; j++) { o[j][0] *= ca; o[j][1] *= cb; o[j][2] *= ca; o[j][3] *= cb; }
        {
            const float vg = vss[g], vg8 = vss[g + 8];
            ps[warp][g][2 * t4] = __float2half_rn(sc[0] * vg);
            ps[warp][g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
            ps[warp][g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
            ps[warp][g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
        }
        __syncwarp();  // every lane's ldmatrix of K is done (before its mma) and P^T is staged
        if (gld) {  // V of the tile into the K buffer
            const int key = lane >> 1, hf = lane & 1;
if constexpr (F16) {
#pragma unroll
                for (int c = 0; c < 16; c++) {
                    const unsigned sa = (unsigned)__cvta_generic_to_shared(Vs + key * QD_SROW + hf * 128 + c * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(vrow + c), "r"(vok ? 16 : 0));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
            } else if constexpr (GATE == 3) {
                uint32_t x = 0;
#pragma unroll
                for (int c = 0; c < 8; c++) { const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0); x ^= vw.x ^ vw.y ^ vw.z ^ vw.w; }
                if (x == 0x12345678u) Vs[key] = __float2half(1.f);
            } else
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb0, pb1;  // B of O^T = V^T P^T: keys 2 t4 (+1) / 2 t4 + 8 (+9), head g
        {
            const __half2 x0 = __halves2half2(ps[warp][2 * t4][g], ps[warp][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][2 * t4 + 8][g], ps[warp][2 * t4 + 9][g]);
            pb0 = *reinterpret_cast<const uint32_t*>(&x0);
            pb1 = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            if (GATE != 2) mma16(o[dp], a, pb0, pb1);
        }
        __syncwarp();
    }
    // the row sums of the even-g lanes over u = 0..3 in k_qsa_dec's lane order ((u0 + u1) + (u2 + u3))
    la += __shfl_xor_sync(0xffffffffu, la, 8);
    lb += __shfl_xor_sync(0xffffffffu, lb, 8);
    la += __shfl_xor_sync(0xffffffffu, la, 16);
    lb += __shfl_xor_sync(0xffffffffu, lb, 16);
    if (g == 0) { wm[warp][2 * t4] = ma; wm[warp][2 * t4 + 1] = mb; wl[warp][2 * t4] = la; wl[warp][2 * t4 + 1] = lb; }
    __syncthreads();
    float Ma = -INFINITY, Mb = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][2 * t4]); Mb = fmaxf(Mb, wm[w][2 * t4 + 1]); }
    const float fa = ma == -INFINITY ? 0.f : __expf(ma - Ma), fb = mb == -INFINITY ? 0.f : __expf(mb - Mb);
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [head][QD_MS] (reuses the K / V area)
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int d = dp * 16 + g + (e >> 1) * 8, h = 2 * t4 + (e & 1);
                    float* r = acc_s + (size_t)h * QD_MS + d;
                    float a = __fmul_rn(o[dp][e], (e & 1) ? fb : fa);
                    if (w != 0) a = __fadd_rn(*r, a);
                    *r = a;
                }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// [q4pf-rowp] prefill rows in pairs (t0 = 2 blockIdx.y, t1 = t0 + 1) over their selected blocks split in three key
// streams: blocks both rows selected (one K / V load, both rows' MMAs), blocks only row 0 / only row 1 selected (one
// row's MMAs), each row's tail rows (< IDX_R keys) in its own stream. The loads per row drop to (union / 2) of a row's
// keys (unions of 2 rows: x1.37 at 12K, x1.50 at 86K) and the MMAs stay at one row's keys. Per row the arithmetic of
// k_qsa_rowt (transposed tiles, the same softmax per element and row-sum order inside a tile) over its keys in another
// order (stream order): the softmax sums round differently (sum-order). A row whose list does not fit RP_CAP (score
// ties) runs its blocks in its own stream from global memory (no sharing). grid (NKV, ceil(m / 2)), 128 threads, QD_SMEM1.
constexpr int RP_CAP = 640;
struct RpRow {
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    float o[HD / 16][4];
};
__device__ __forceinline__ void rp_tile(RpRow& R, float sc[4], const float* kss, const float* vss, int k0, int nk, int g, int t4,
                                        __half (*ps)[8 + 2]) {
    // sc: S^T of 16 keys (rows g / g + 8) x heads 2 t4 (+1); keys k0 + key valid while < nk
    const bool okg = k0 + g < nk, okg8 = k0 + g + 8 < nk;
    {
        const float kg = kss[g], kg8 = kss[g + 8];
        sc[0] = okg ? sc[0] * kg : -INFINITY;
        sc[1] = okg ? sc[1] * kg : -INFINITY;
        sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
        sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
    }
    float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) {
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
    }
    const float nma = fmaxf(R.ma, mxa), nmb = fmaxf(R.mb, mxb);
    const float ca = nma == -INFINITY ? 1.f : __expf(R.ma - nma);
    const float cb = nmb == -INFINITY ? 1.f : __expf(R.mb - nmb);
    sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
    sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
    sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
    sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
    {
        const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
        const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
        float lsa = 0.f, lsb = 0.f;
        lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
        lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
        R.la = R.la * ca + lsa;
        R.lb = R.lb * cb + lsb;
    }
    R.ma = nma;
    R.mb = nmb;
#pragma unroll
    for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb; }
    const float vg = vss[g], vg8 = vss[g + 8];
    ps[g][2 * t4] = __float2half_rn(sc[0] * vg);
    ps[g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
    ps[g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
    ps[g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
}
__global__ void __launch_bounds__(128, 2) k_qsa_rowp(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                     Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                     int lbmax, int m, const int* __restrict__ rbase, KvMap km, bool q16 = false) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowp: 8 q heads per kv head");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][2][16][8 + 2];
    __shared__ int lst[3][RP_CAP];  // block ids: both, only row 0, only row 1
    __shared__ int s_n[3], s_wc[4], s_full;
    const int kvh = blockIdx.x, t0 = 2 * blockIdx.y;
    const bool two = t0 + 1 < m;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int pos[2], ns[2], nb[2], rc[2], tl[2];
    for (int r = 0; r < 2; r++) {
        const int t = two || r == 0 ? t0 + r : t0;
        pos[r] = *pos0 + t;
        const int nbg = (pos[r] + 1) / IDX_R;
        ns[r] = sel ? nsel[t] : -1;
        rc[r] = owned_upto(p, IDX_R * nbg - 1);
        nb[r] = ns[r] < 0 ? rc[r] / IDX_R : ns[r];  // no selection: every complete block
        tl[r] = owned_upto(p, pos[r]) - rc[r];
    }
    if (!two) { nb[1] = 0; tl[1] = 0; }
    auto blk = [&](int r, int i) { return ns[r] < 0 ? i : sel[(size_t)(t0 + r) * lbmax + i]; };
    const bool fit = nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();
    if (fit) {  // categories, ascending block order (ordered ballot compaction)
        for (int r = 0; r < 2; r++) {
            const int o = 1 - r;
            for (int i0 = 0; i0 < nb[r]; i0 += 128) {
                const int i = i0 + threadIdx.x;
                bool in_o = false;
                int b = 0;
                if (i < nb[r]) {
                    b = blk(r, i);
                    int lo = 0, hi = nb[o];
                    while (lo < hi) { const int mid = (lo + hi) >> 1; if (blk(o, mid) < b) lo = mid + 1; else hi = mid; }
                    in_o = lo < nb[o] && blk(o, lo) == b;
                }
                // row 0 writes "both" (in_o) and "only 0"; row 1 writes only "only 1"
                for (int c = 0; c < 2; c++) {
                    const bool f = i < nb[r] && (r == 0 ? (c == 0 ? in_o : !in_o) : (c == 1 && !in_o));
                    const int cat = r == 0 ? c : 2;
                    if (r == 1 && c == 0) continue;
                    const unsigned bal = __ballot_sync(0xffffffffu, f);
                    if (lane == 0) s_wc[warp] = __popc(bal);
                    __syncthreads();
                    int base = s_n[cat];
                    for (int w = 0; w < warp; w++) base += s_wc[w];
                    if (f) lst[cat][base + __popc(bal & ((1u << lane) - 1u))] = b;
                    __syncthreads();
                    if (threadIdx.x == 0) s_n[cat] += s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
                    __syncthreads();
                }
            }
        }
    }
    // key streams: 0 both, 1 only row 0 (+ its tail), 2 only row 1 (+ its tail)
    const int nbo = fit ? s_n[0] : 0;
    const int nk[3] = {nbo * IDX_R, (fit ? s_n[1] : nb[0]) * IDX_R + tl[0], (fit ? s_n[2] : nb[1]) * IDX_R + tl[1]};
    const int nbs[3] = {nbo, fit ? s_n[1] : nb[0], fit ? s_n[2] : nb[1]};
    auto key_pos = [&](int st, int it) {
        if (it < nbs[st] * IDX_R) {
            const int i = it / IDX_R;
            const int b = fit ? lst[st][i] : blk(st - 1, i);
            return b * IDX_R + it % IDX_R;
        }
        return rc[st - 1] + it - nbs[st] * IDX_R;
    };
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    uint32_t qf[2][HD / 16][2];
#pragma unroll
    for (int r = 0; r < 2; r++) rp_qfrag(qf[r], qb, p, xq, q16, s_s, t0 + (two ? r : 0), kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t0] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    RpRow st[2];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int j = 0; j < HD / 16; j++) st[r].o[j][0] = st[r].o[j][1] = st[r].o[j][2] = st[r].o[j][3] = 0.f;
    const int nt0 = (nk[0] + QD_KEYS - 1) / QD_KEYS, nt1 = (nk[1] + QD_KEYS - 1) / QD_KEYS, nt2 = (nk[2] + QD_KEYS - 1) / QD_KEYS;
    for (int T = warp; T < nt0 + nt1 + nt2; T += 4) {
        const int sm = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int k0 = (T - (sm == 0 ? 0 : sm == 1 ? nt0 : nt0 + nt1)) * QD_KEYS;
        const int nks = nk[sm];
        const uint4* vrow = nullptr;
        bool vok = false;
        {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nks;
            const int r = ok ? key_pos(sm, it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        const bool r0 = sm != 2, r1 = sm != 1;  // rows that use this tile
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            if (r0) mma16(sc0, a, qf[0][kk][0], qf[0][kk][1]);
            if (r1) mma16(sc1, a, qf[1][kk][0], qf[1][kk][1]);
        }
        if (r0) rp_tile(st[0], sc0, kss, vss, k0, nks, g, t4, ps[warp][0]);
        if (r1) rp_tile(st[1], sc1, kss, vss, k0, nks, g, t4, ps[warp][1]);
        __syncwarp();
        {  // V of the tile into the K buffer
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb[2][2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const __half2 x0 = __halves2half2(ps[warp][r][2 * t4][g], ps[warp][r][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][r][2 * t4 + 8][g], ps[warp][r][2 * t4 + 9][g]);
            pb[r][0] = *reinterpret_cast<const uint32_t*>(&x0);
            pb[r][1] = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            if (r0) mma16(st[0].o[dp], a, pb[0][0], pb[0][1]);
            if (r1) mma16(st[1].o[dp], a, pb[1][0], pb[1][1]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 8);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 8);
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 16);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 16);
        if (g == 0) {
            wm[warp][8 * r + 2 * t4] = st[r].ma; wm[warp][8 * r + 2 * t4 + 1] = st[r].mb;
            wl[warp][8 * r + 2 * t4] = st[r].la; wl[warp][8 * r + 2 * t4 + 1] = st[r].lb;
        }
    }
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [row * 8 + head][QD_MS]
    float fa[2], fb[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float Ma = -INFINITY, Mb = -INFINITY;
        for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][8 * r + 2 * t4]); Mb = fmaxf(Mb, wm[w][8 * r + 2 * t4 + 1]); }
        fa[r] = st[r].ma == -INFINITY ? 0.f : __expf(st[r].ma - Ma);
        fb[r] = st[r].mb == -INFINITY ? 0.f : __expf(st[r].mb - Mb);
    }
    __syncthreads();
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = dp * 16 + g + (e >> 1) * 8, h = 8 * r + 2 * t4 + (e & 1);
                        float* q = acc_s + (size_t)h * QD_MS + d;
                        float a = __fmul_rn(st[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
                        if (w != 0) a = __fadd_rn(*q, a);
                        *q = a;
                    }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    for (int idx = threadIdx.x; idx < (two ? 2 : 1) * HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD, r = row / HPG;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < (two ? 2 : 1) * HPG) {
        const int row = threadIdx.x, r = row / HPG;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD] = M;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
    (void)s_full;
}
#endif  // QE_Q35 (k_qsa_rowt / k_qsa_rowp: 8 q heads per kv head)
