// Shared collectives (27B, Flash-Next / Qwen4, GLM): LL16 all-reduce and gathers. Lines 900-1626 of comm.cu before the shared-kernels split.
// Holds: ar1 norm (MODE 0/1), allreduce_ll16_kernel, RS / AGQ forms, allgather, rs_own; the anonymous namespace closes here.
// Piece of comm.cu, included there inside the anonymous namespace (it closes it); not a standalone file.
// MODE 0: all-to-all, the fp32 sum of the three bf16 partials is added to the residual.
// MODE 1: all-to-all, the sum is rounded to bf16 before it is added (the arithmetic of MODE 2).
// MODE 2 (P2P only): reduce-scatter + all-gather over the 16-byte words. Word w of every row is
//   owned by GPU w / ceil(hw / ngpu); the others send it only to its owner, which sums the three
//   partials (same fixed GPU order as MODE 1), rounds the sum to bf16 and pushes it to the peers.
//   Every GPU sends 2/3 of the bytes of the all-to-all (one extra P2P hop). MODE 1 and MODE 2 give
//   bit-identical results, so the protocol may be picked per row count (MTP == greedy holds).
//   Buffers: partials for my words land in pregion(me, sender) at word w; the owner's sum of word
//   w lands in pregion(peer, owner) at word w (a location the reduce-scatter never writes).
// Layer-output steering in the 7-value tail of the LL16 / LLC all-reduces (steer.cuh): the row's values v (already
// residual + sum, stored to rr) get + c w with c = scale (add) or -scale (v . w) (project, a block reduction), are
// stored again and the norm's sum of squares q is recomputed in the same order. Called block-uniformly (a steered row).
template <class IDX>
__device__ __forceinline__ void steer_vals7(const float* __restrict__ w, float sc, int mode, float (&v)[7], IDX cidx,
                                            bool on, int h, float* __restrict__ rr, float& q) {
    float wv[7];
    float d = 0.f;
#pragma unroll
    for (int e = 0; e < 7; e++) {
        const int i = cidx(e);
        const bool ok = on && i < h;
        wv[e] = ok ? w[i] : 0.f;
        if (ok) d += v[e] * wv[e];
    }
    const float c = mode == 1 ? -sc * steer_block_sum<kLL16Threads>(d) : sc;
    q = 0.f;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float r = v[e] + c * wv[e];
            rr[i] = r;
            v[e] = r;
            q += r * r;
        }
}

// [q27-ar1-split] one card, MODE 1 with the fused norm: a row over 8 blocks of 96 threads (768 = kLL16Threads, the same
// word -> thread map), so 64 blocks share the reads instead of 8. Each warp publishes its sum of squares in the Worker's
// own buffer (CommCounters::ar1, zeroed at its creation): word 0 = (idx + 1) << 32 | value, then a fence, word 1 = the
// epoch + 1. A reader waits for word 1 == epoch + 1 and then for word 0's idx: word 1 is written after word 0, so a
// current epoch implies the value is this call's or an earlier idx of this epoch (the idx check rejects those). Every
// block adds the row's 24 sums in warp order: the norm's reduction tree of allreduce_ll16_kernel, bit-identical. The
// blocks of a call must be co-resident: <= 32 rows (the gate) x 8 blocks of 96 threads (review L2)
constexpr int kAr1Threads = 96;
__global__ void __launch_bounds__(kAr1Threads) ar1_norm_kernel(float* __restrict__ resid, const float* __restrict__ partial, int h,
                                                               bool coal, const unsigned* __restrict__ epoch, int idx,
                                                               unsigned long long* __restrict__ wsb,
                                                               const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn,
                                                               __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    __shared__ float s_w[kLL16Threads / 32];
    const int row = blockIdx.x, tid = threadIdx.x, w = blockIdx.y * kAr1Threads + tid;
    const unsigned ep = *epoch;
    const unsigned itag = (unsigned)idx + 1u, etag = ep + 1u;
    const int slot = ((ep & 1) << 1) | (idx & 1);
    const int hw = (h + 6) / 7;
    const bool on = w < hw;
    auto cidx = [&](int e) { return coal ? w + hw * e : 7 * w + e; };
    const float* pr = partial + (size_t)row * h;
    float* rr = resid + (size_t)row * h;
    float rv[7], nwv[7], acc[7];
#pragma unroll
    for (int e = 0; e < 7; e++) {
        const int i = cidx(e);
        const bool ok = on && i < h;
        rv[e] = ok ? rr[i] : 0.f;
        nwv[e] = ok ? __bfloat162float(norm_w[i]) : 0.f;
        acc[e] = ok ? 0.f + round_bf16(round_bf16(pr[i])) : 0.f;  // (the packed word, then MODE 1's sum from 0: -0 -> +0 as there, review L1)
    }
    float q = 0.f;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float r = rv[e] + acc[e];
            rr[i] = r;
            acc[e] = r;
            q += r * r;
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    volatile unsigned long long* ws = wsb + ((size_t)slot * kMaxBatchRows + row) * (kLL16Threads / 32) * 2;
    if ((tid & 31) == 0) {
        ws[2 * (w >> 5)] = ((unsigned long long)itag << 32) | __float_as_uint(q);
        __threadfence();
        ws[2 * (w >> 5) + 1] = etag;
    }
    if (tid < kLL16Threads / 32) {
        unsigned long long v = 0;
        for (unsigned wc = 0;;) {
            if ((unsigned)ws[2 * tid + 1] == etag) {
                v = ws[2 * tid];
                if ((unsigned)(v >> 32) == itag) break;
            }
            QE_WD_POLL(wc, kWdLL16, 0, etag, (unsigned)(v >> 32));
        }
        s_w[tid] = __uint_as_float((unsigned)v);
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int x = 0; x < kLL16Threads / 32; x++) tot += s_w[x];
    const float rs = rsqrtf(tot / h + eps);
    bf16* o = xn + (size_t)row * h;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float v = acc[e] * rs * (1.f + nwv[e]);
            if (xn) o[i] = __float2bfloat16(v);
            if (xh) store_xh(xh + (size_t)row * h, i, v);
        }
}

// NT < kLL16Threads (QE_AR_SPLIT): a row's words over gridDim.y blocks of NT threads (w = blockIdx.y NT + tid), for
// all-reduces without the fused norm and steering (the QFN decode adds into y): more SMs issue the P2P stores and
// polls; the per-word arithmetic is the same (bit-identical).
// TM ([q35-tp2s] timing probe only, QE_AR_PROBE; wrong results): 1 = no poll (one load of the peer word, no wait),
// 2 = local only (no P2P stores, no peer loads: the own partial alone); 4 = the normal kernel (same results) with
// %globaltimer stamps per block (entry, after the own stores, after the peer words): sums printed every 8192 launches
__device__ unsigned long long g_art[4];  // launches, sum send ns, sum wait ns, sum total ns (block 0 of each launch)
__device__ __forceinline__ unsigned long long art_now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int MODE, int NT = kLL16Threads, int TM = 0>
__global__ void __launch_bounds__(NT) allreduce_ll16_kernel(
    float* __restrict__ resid, const float* __restrict__ partial, int h, const __grid_constant__ Comm c, int rank,
    CommCounters ctr, int idx, const bf16* __restrict__ norm_w, float eps,
    bf16* __restrict__ xn, __half* __restrict__ xh, const __grid_constant__ SteerArg sa,
    unsigned* __restrict__ ecnt = nullptr, int enb = 0) { QE_IDLE_PROBE_SITE;
    constexpr bool kFull = NT == kLL16Threads;
    __shared__ float s_w[NT / 32];
    const int row = blockIdx.x, tid = threadIdx.x;
    float ssc = 0.f;
    int smode = 0;
    const float* sdir = kFull ? steer_dir(sa, row, h, ssc, smode) : nullptr;  // layer-output steering of this row (steer.cuh), or null
    const unsigned ep = *ctr.epoch;
    const uint32_t tag = ((ep * 1024u + idx) % 65535u + 1u) << 16;  // never 0
    const int slot = ((ep & 1) << 1) | (idx & 1);
    const int hw = (h + 6) / 7;
    const size_t slot_words = (size_t)kMaxBatchRows * ((c.ll_hidden + 2) / 3);  // uint2 units
    auto region = [&](int g) {  // host path: sender g's words
        return reinterpret_cast<uint4*>(c.ll + ((size_t)g * 4 + slot) * slot_words) + (size_t)row * hw;
    };
    const int hwp = pll_row_words(c.ll_hidden);
    auto pregion = [&](int owner, int sender) {  // P2P path: in `owner`'s memory, from `sender`
        return c.pll[owner] + (((size_t)slot * c.ngpu + sender) * kMaxBatchRows + row) * hwp;
    };
    const float* pr = partial + (size_t)row * h;
    float* rr = resid + (size_t)row * h;
    const int w = blockIdx.y * NT + tid;
    const bool on = w < hw;
    // value e of word w: 7 w + e (master, MODE 0) or w + hw e (QE_AR_COAL: coalesced across the warp)
    const bool coal = MODE != 0 && c.coal;
    auto cidx = [&](int e) { return coal ? w + hw * e : 7 * w + e; };
    float rv[7], nwv[7];  // residual and norm weights, loaded before the polls (latency overlaps the wait)
#pragma unroll
    for (int e = 0; e < 7; e++) {
        const int i = cidx(e);
        const bool ok = on && i < h;
        rv[e] = ok ? rr[i] : 0.f;
        nwv[e] = ok && norm_w ? __bfloat162float(norm_w[i]) : 0.f;
    }
    unsigned long long t_in = 0, t_snd = 0;
    if (TM == 4) t_in = art_now();
    if (TM == 5) {  // [q35-ear] launched beside the producer (no launch since R5.3; kept: other instances' SASS)
        if (tid == 0) {
            unsigned v;
            do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ecnt) : "memory"); } while (v < (unsigned)enb);
            // the last AR block to see it resets both words (the next producer starts after this AR, stream order)
            __threadfence();
            if (atomicAdd(ecnt + 1, 1u) == gridDim.x * gridDim.y - 1) { ecnt[1] = 0u; atomicExch(ecnt, 0u); }
        }
        __syncthreads();
    }
    uint4 mine = make_uint4(0, 0, 0, 0);
    if (on) {
        uint32_t b[7];
#pragma unroll
        for (int e = 0; e < 7; e++) b[e] = cidx(e) < h ? bf16_bits(TM == 5 ? __ldcg(pr + cidx(e)) : pr[cidx(e)]) : 0u;
        mine = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
        if (MODE == 2) {
            const int own = w / ((hw + c.ngpu - 1) / c.ngpu);
            if (own != rank) st_ll16(pregion(own, rank) + w, mine);
        } else if (c.p2p) {
            if (TM != 2)
            for (int g = 0; g < c.ngpu; g++)
                if (g != rank) st_ll16(pregion(g, rank) + w, mine);
        } else if (c.ngpu > 1) {  // (one card: no reader; the words went to pinned host memory, ~94 KB per 8-row call)
            st_ll16(region(rank) + w, mine);
        }
    }
    if (TM == 4) t_snd = art_now();
    float acc[7] = {};
    const int own = MODE == 2 ? w / ((hw + c.ngpu - 1) / c.ngpu) : rank;
    if (MODE != 2 || own == rank)
        for (int g = 0; g < c.ngpu; g++) {  // fixed order -> identical residual on every GPU
            if (!on) continue;
            uint4 u = mine;
            if (g != rank && TM != 2) {
                const uint4* src = c.p2p ? pregion(rank, g) + w : region(g) + w;
                u = ld_ll16(src);
#ifndef QE_LL16_NOWAIT
                if (TM == 0 || TM == 4 || TM == 5)
                for (unsigned ws = 0; (u.w & 0xFFFF0000u) != tag;) { u = ld_ll16(src); QE_WD_POLL(ws, kWdLL16, g, tag, u.w); }
#endif
                if (c.p2p && c.clear && (TM == 0 || TM == 4 || TM == 5)) ll16_consume(src);
            }
            acc[0] += bits_bf16(u.x & 0xFFFFu); acc[1] += bits_bf16(u.x >> 16);
            acc[2] += bits_bf16(u.y & 0xFFFFu); acc[3] += bits_bf16(u.y >> 16);
            acc[4] += bits_bf16(u.z & 0xFFFFu); acc[5] += bits_bf16(u.z >> 16);
            acc[6] += bits_bf16(u.w & 0xFFFFu);
        }
    if (TM == 4) {  // block-wide: the last thread's arrival
        __syncthreads();
        if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
            const unsigned long long t_w = art_now();
            const unsigned long long n = atomicAdd(&g_art[0], 1ull);
            atomicAdd(&g_art[1], t_snd - t_in);
            atomicAdd(&g_art[2], t_w - t_snd);
            atomicAdd(&g_art[3], t_w - t_in);
            if ((n + 1) % 8192 == 0)
                printf("[ar-times] rank %d: %llu launches, per launch send %.2f us, wait %.2f us, total %.2f us\n", rank, n + 1,
                       g_art[1] / 1e3 / (n + 1), g_art[2] / 1e3 / (n + 1), g_art[3] / 1e3 / (n + 1));
        }
    }
    if (MODE >= 1 && on) {
        if (MODE == 1 || own == rank) {
            uint32_t b[7];
#pragma unroll
            for (int e = 0; e < 7; e++) {
                b[e] = bf16_bits(acc[e]);
                acc[e] = bits_bf16(b[e]);
            }
            if (MODE == 2) {  // all-gather: the owner pushes the rounded sums
                const uint4 sw = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) st_ll16(pregion(g, rank) + w, sw);
            }
        } else {  // MODE 2, a word owned by a peer: wait for its sum
            const uint4* src = pregion(rank, own) + w;
            uint4 u = ld_ll16(src);
            for (unsigned ws = 0; (u.w & 0xFFFF0000u) != tag;) { u = ld_ll16(src); QE_WD_POLL(ws, kWdLL16Sum, own, tag, u.w); }
            if (c.clear) ll16_consume(src);
            acc[0] = bits_bf16(u.x & 0xFFFFu); acc[1] = bits_bf16(u.x >> 16);
            acc[2] = bits_bf16(u.y & 0xFFFFu); acc[3] = bits_bf16(u.y >> 16);
            acc[4] = bits_bf16(u.z & 0xFFFFu); acc[5] = bits_bf16(u.z >> 16);
            acc[6] = bits_bf16(u.w & 0xFFFFu);
        }
    }
    float q = 0.f;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float r = rv[e] + acc[e];
            rr[i] = r;
            acc[e] = r;
            q += r * r;
        }
    if constexpr (!kFull) {
        return;
    } else {
    if (sdir) steer_vals7(sdir, ssc, smode, acc, cidx, on, h, rr, q);
    if (!norm_w) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) s_w[tid >> 5] = q;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int x = 0; x < NT / 32; x++) tot += s_w[x];
    const float rs = rsqrtf(tot / h + eps);
    bf16* o = xn + (size_t)row * h;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float v = acc[e] * rs * (1.f + nwv[e]);
            if (xn) o[i] = __float2bfloat16(v);
            if (xh) store_xh(xh + (size_t)row * h, i, v);
        }
    }  // kFull
}


// MODE 3 (P2P, QE_AR_LOSSLESS): the reduce-scatter + all-gather of MODE 2 with a lossless packing of
// the bf16 values: a thread owns 9 consecutive values; when their exponents span <= 8 binades the
// word carries the max exponent (8 b) and per value sign + 3-b exponent delta + 7-b mantissa
// (107 b), otherwise two raw words (7 + 2 bf16). The tag shrinks to 15 bits, bit 16 of .w flags
// the raw form. Sums are staged in shared memory and the residual / norm tail runs in the 7-value
// thread mapping of allreduce_ll16_kernel, so the result is bit-identical to MODE 1 / MODE 2.
constexpr int kCE = 9;
__device__ __forceinline__ bool enc9(const uint32_t (&b)[kCE], uint32_t tagc, uint4& a, uint4& bw) {
    int mx = 0, mn = 255;
#pragma unroll
    for (int e = 0; e < kCE; e++) {
        const int ex = (b[e] >> 7) & 0xFF;
        mx = max(mx, ex);
        mn = min(mn, ex);
    }
    if (mx - mn > 7) {
        a = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tagc | 0x10000u);
        bw = make_uint4(b[7] | (b[8] << 16), 0u, 0u, tagc | 0x10000u);
        return false;
    }
    unsigned long long lo = (unsigned long long)mx, hi = 0ull;
#pragma unroll
    for (int e = 0; e < kCE; e++) {
        const int ex = (b[e] >> 7) & 0xFF;
        const unsigned long long v = ((b[e] >> 15) & 1u) | ((unsigned)(mx - ex) << 1) | ((b[e] & 0x7Fu) << 4);
        const int pos = 8 + 11 * e;
        if (pos + 11 <= 64) lo |= v << pos;
        else if (pos >= 64) hi |= v << (pos - 64);
        else {
            lo |= v << pos;
            hi |= v >> (64 - pos);
        }
    }
    a = make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, ((uint32_t)(hi >> 32) & 0xFFFFu) | tagc);
    return true;
}
__device__ __forceinline__ void dec9(uint4 a, uint32_t (&b)[kCE]) {
    const unsigned long long lo = a.x | ((unsigned long long)a.y << 32);
    const unsigned long long hi = a.z | ((unsigned long long)(a.w & 0xFFFFu) << 32);
    const int mx = (int)(lo & 0xFF);
#pragma unroll
    for (int e = 0; e < kCE; e++) {
        const int pos = 8 + 11 * e;
        unsigned long long v;
        if (pos + 11 <= 64) v = lo >> pos;
        else if (pos >= 64) v = hi >> (pos - 64);
        else v = (lo >> pos) | (hi << (64 - pos));
        const uint32_t vv = (uint32_t)v & 0x7FFu;
        b[e] = ((vv & 1u) << 15) | ((uint32_t)(mx - (int)((vv >> 1) & 7u)) << 7) | ((vv >> 4) & 0x7Fu);
    }
}

__global__ void __launch_bounds__(kLL16Threads) allreduce_llc_kernel(
    float* __restrict__ resid, const float* __restrict__ partial, int h, Comm c, int rank,
    CommCounters ctr, int idx, const bf16* __restrict__ norm_w, float eps,
    bf16* __restrict__ xn, __half* __restrict__ xh, const __grid_constant__ SteerArg sa) { QE_IDLE_PROBE_SITE;
    extern __shared__ float s_sum[];  // [h]
    __shared__ float s_w[kLL16Threads / 32];
    const int row = blockIdx.x, tid = threadIdx.x;
    float ssc = 0.f;
    int smode = 0;
    const float* sdir = steer_dir(sa, row, h, ssc, smode);  // as allreduce_ll16_kernel
    const unsigned ep = *ctr.epoch;
    const uint32_t tagc = ((ep * 1024u + idx) % 32767u + 1u) << 17;
    const int slot = ((ep & 1) << 1) | (idx & 1);
    const int hw9 = (h + kCE - 1) / kCE, per = (hw9 + c.ngpu - 1) / c.ngpu;
    const int hwp = pll_row_words(c.ll_hidden);
    auto pregion = [&](int owner, int sender) {
        return c.pll[owner] + (((size_t)slot * c.ngpu + sender) * kMaxBatchRows + row) * hwp;
    };
    auto poll = [&](const uint4* p, int peer) {
        uint4 u = ld_ll16(p);
        for (unsigned ws = 0; (u.w & 0xFFFE0000u) != tagc;) { u = ld_ll16(p); QE_WD_POLL(ws, kWdLLC, peer, tagc, u.w); }
        if (c.clear) ll16_consume(p);
        return u;
    };
    const float* pr = partial + (size_t)row * h;
    float* rr = resid + (size_t)row * h;
    const int hw = (h + 6) / 7, w = tid;
    const bool on = w < hw;
    auto cidx = [&](int e) { return c.coal ? w + hw * e : 7 * w + e; };  // as allreduce_ll16_kernel
    float rv[7], nwv[7];  // residual and norm weights, loaded before the polls (latency overlaps the wait)
#pragma unroll
    for (int e = 0; e < 7; e++) {
        const int i = cidx(e);
        const bool ok = on && i < h;
        rv[e] = ok ? rr[i] : 0.f;
        nwv[e] = ok && norm_w ? __bfloat162float(norm_w[i]) : 0.f;
    }
    const int t = tid;
    if (t < hw9) {
        const int own = t / per, i0 = kCE * t;
        uint32_t b[kCE];
#pragma unroll
        for (int e = 0; e < kCE; e++) b[e] = i0 + e < h ? bf16_bits(pr[i0 + e]) : 0u;
        uint32_t sb[kCE];
        if (own != rank) {
            uint4 wa, wb;
            uint4* dst = pregion(own, rank);
            if (!enc9(b, tagc, wa, wb)) st_ll16(dst + hw9 + t, wb);
            st_ll16(dst + t, wa);
            const uint4* src = pregion(rank, own);
            const uint4 u = poll(src + t, own);
            if (u.w & 0x10000u) {
                const uint4 u2 = poll(src + hw9 + t, own);
                sb[0] = u.x & 0xFFFFu; sb[1] = u.x >> 16; sb[2] = u.y & 0xFFFFu; sb[3] = u.y >> 16;
                sb[4] = u.z & 0xFFFFu; sb[5] = u.z >> 16; sb[6] = u.w & 0xFFFFu;
                sb[7] = u2.x & 0xFFFFu; sb[8] = u2.x >> 16;
            } else {
                dec9(u, sb);
            }
        } else {
            float acc[kCE] = {};
            for (int g = 0; g < c.ngpu; g++) {  // fixed order -> identical residual on every GPU
                uint32_t v[kCE];
                if (g == rank) {
#pragma unroll
                    for (int e = 0; e < kCE; e++) v[e] = b[e];
                } else {
                    const uint4* src = pregion(rank, g);
                    const uint4 u = poll(src + t, g);
                    if (u.w & 0x10000u) {
                        const uint4 u2 = poll(src + hw9 + t, g);
                        v[0] = u.x & 0xFFFFu; v[1] = u.x >> 16; v[2] = u.y & 0xFFFFu; v[3] = u.y >> 16;
                        v[4] = u.z & 0xFFFFu; v[5] = u.z >> 16; v[6] = u.w & 0xFFFFu;
                        v[7] = u2.x & 0xFFFFu; v[8] = u2.x >> 16;
                    } else {
                        dec9(u, v);
                    }
                }
#pragma unroll
                for (int e = 0; e < kCE; e++) acc[e] += bits_bf16(v[e]);
            }
#pragma unroll
            for (int e = 0; e < kCE; e++) sb[e] = bf16_bits(acc[e]);
            uint4 wa, wb;
            const bool packed = enc9(sb, tagc, wa, wb);
            for (int g = 0; g < c.ngpu; g++)
                if (g != rank) {
                    uint4* dst = pregion(g, rank);
                    if (!packed) st_ll16(dst + hw9 + t, wb);
                    st_ll16(dst + t, wa);
                }
        }
#pragma unroll
        for (int e = 0; e < kCE; e++)
            if (i0 + e < h) s_sum[i0 + e] = bits_bf16(sb[e]);
    }
    __syncthreads();
    // the tail of allreduce_ll16_kernel (7 values per thread, same order of the norm's sums)
    float acc[7];
    float q = 0.f;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float r = rv[e] + s_sum[i];
            rr[i] = r;
            acc[e] = r;
            q += r * r;
        }
    if (sdir) steer_vals7(sdir, ssc, smode, acc, cidx, on, h, rr, q);
    if (!norm_w) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) s_w[tid >> 5] = q;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int x = 0; x < kLL16Threads / 32; x++) tot += s_w[x];
    const float rs = rsqrtf(tot / h + eps);
    bf16* o = xn + (size_t)row * h;
    if (on)
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(e);
            if (i >= h) break;
            const float v = acc[e] * rs * (1.f + nwv[e]);
            if (xn) o[i] = __float2bfloat16(v);
            if (xh) store_xh(xh + (size_t)row * h, i, v);
        }
}

// Experimental compressed payload (QE_AR_Q = 1: reduce-scatter words in INT8, all-gather in bf16;
// QE_AR_Q = 2: both phases INT8). A 16-byte word carries 12 int8 values, their fp16 scale
// (amax / 127) and the tag; a thread owns 12 consecutive elements (427 words per row). Every GPU
// adds dequant(q(partial_g)) in fixed GPU order; the sum is rounded to bf16 (AGQ = 0) or quantized
// again (AGQ = 1) by the owner. RS = false: all-to-all of the quantized words with the identical
// arithmetic (the AG rounding is emulated locally), so both protocols give the same bits for every m.
constexpr int kQE = 12;
__device__ __forceinline__ uint4 q_word(const float (&v)[kQE], uint32_t tag, float (&dq)[kQE]) {
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < kQE; e++) mx = fmaxf(mx, fabsf(v[e]));
    const __half sh = __float2half_rn(mx / 127.f);
    const float sc = __half2float(sh);
    const float inv = sc > 0.f ? 1.f / sc : 0.f;
    uint32_t b[3] = {0, 0, 0};
#pragma unroll
    for (int e = 0; e < kQE; e++) {
        const int q = max(-127, min(127, __float2int_rn(v[e] * inv)));
        dq[e] = (float)q * sc;
        b[e >> 2] |= (uint32_t)(q & 0xFF) << (8 * (e & 3));
    }
    return make_uint4(b[0], b[1], b[2], (uint32_t)__half_as_ushort(sh) | tag);
}
__device__ __forceinline__ void dq_word(uint4 u, float (&dq)[kQE]) {
    const float sc = __half2float(__ushort_as_half((unsigned short)(u.w & 0xFFFFu)));
    const uint32_t b[3] = {u.x, u.y, u.z};
#pragma unroll
    for (int e = 0; e < kQE; e++) dq[e] = (float)(int8_t)((b[e >> 2] >> (8 * (e & 3))) & 0xFF) * sc;
}

template <bool RS, bool AGQ>
__global__ void __launch_bounds__(kLL16Threads) allreduce_llq_kernel(
    float* __restrict__ resid, const float* __restrict__ partial, int h, Comm c, int rank,
    CommCounters ctr, int idx, const bf16* __restrict__ norm_w, float eps,
    bf16* __restrict__ xn, __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    __shared__ float s_w[kLL16Threads / 32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const unsigned ep = *ctr.epoch;
    const uint32_t tag = ((ep * 1024u + idx) % 65535u + 1u) << 16;
    const int slot = ((ep & 1) << 1) | (idx & 1);
    const int hw = (h + kQE - 1) / kQE, per = (hw + c.ngpu - 1) / c.ngpu;
    const int hwp = pll_row_words(c.ll_hidden);
    auto pregion = [&](int owner, int sender) {
        return c.pll[owner] + (((size_t)slot * c.ngpu + sender) * kMaxBatchRows + row) * hwp;
    };
    const float* pr = partial + (size_t)row * h;
    float* rr = resid + (size_t)row * h;
    const int w = tid, i0 = kQE * w;
    const bool on = w < hw;
    const int own = w / per;
    float acc[kQE] = {};
    float v[kQE], dq[kQE];
    uint4 mine = make_uint4(0, 0, 0, 0);
    if (on) {
#pragma unroll
        for (int e = 0; e < kQE; e++) v[e] = i0 + e < h ? pr[i0 + e] : 0.f;
        mine = q_word(v, tag, dq);
        if (RS) {
            if (own != rank) st_ll16(pregion(own, rank) + w, mine);
        } else {
            for (int g = 0; g < c.ngpu; g++)
                if (g != rank) st_ll16(pregion(g, rank) + w, mine);
        }
    }
    if (on && (!RS || own == rank)) {
        for (int g = 0; g < c.ngpu; g++) {
            float d[kQE];
            if (g == rank) {
#pragma unroll
                for (int e = 0; e < kQE; e++) d[e] = dq[e];
            } else {
                const uint4* src = pregion(rank, g) + w;
                uint4 u = ld_ll16(src);
                for (unsigned ws = 0; (u.w & 0xFFFF0000u) != tag;) { u = ld_ll16(src); QE_WD_POLL(ws, kWdLLQ, g, tag, u.w); }
                if (c.clear) ll16_consume(src);
                dq_word(u, d);
            }
#pragma unroll
            for (int e = 0; e < kQE; e++) acc[e] += d[e];
        }
        // the all-gather rounding (applied by the owner in RS, emulated by everyone in all-to-all)
        if (AGQ) {
            const uint4 sw = q_word(acc, tag, acc);
            if (RS)
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) st_ll16(pregion(g, rank) + w, sw);
        } else {
            uint32_t b[kQE];
#pragma unroll
            for (int e = 0; e < kQE; e++) {
                b[e] = bf16_bits(acc[e]);
                acc[e] = bits_bf16(b[e]);
            }
            if (RS) {
                const uint4 wa = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
                const uint4 wb = make_uint4(b[7] | (b[8] << 16), b[9] | (b[10] << 16), b[11], tag);
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) {
                        st_ll16(pregion(g, rank) + w, wa);
                        st_ll16(pregion(g, rank) + hw + (w - rank * per), wb);
                    }
            }
        }
    } else if (on) {  // RS: wait for the owner's sum
        const uint4* src = pregion(rank, own) + w;
        uint4 u = ld_ll16(src);
        for (unsigned ws = 0; (u.w & 0xFFFF0000u) != tag;) { u = ld_ll16(src); QE_WD_POLL(ws, kWdLLQ, own, tag, u.w); }
        if (c.clear) ll16_consume(src);
        if (AGQ) {
            dq_word(u, acc);
        } else {
            const uint4* src2 = pregion(rank, own) + hw + (w - own * per);
            uint4 u2 = ld_ll16(src2);
            for (unsigned ws = 0; (u2.w & 0xFFFF0000u) != tag;) { u2 = ld_ll16(src2); QE_WD_POLL(ws, kWdLLQ, own, tag, u2.w); }
            if (c.clear) ll16_consume(src2);
            acc[0] = bits_bf16(u.x & 0xFFFFu); acc[1] = bits_bf16(u.x >> 16);
            acc[2] = bits_bf16(u.y & 0xFFFFu); acc[3] = bits_bf16(u.y >> 16);
            acc[4] = bits_bf16(u.z & 0xFFFFu); acc[5] = bits_bf16(u.z >> 16);
            acc[6] = bits_bf16(u.w & 0xFFFFu);
            acc[7] = bits_bf16(u2.x & 0xFFFFu); acc[8] = bits_bf16(u2.x >> 16);
            acc[9] = bits_bf16(u2.y & 0xFFFFu); acc[10] = bits_bf16(u2.y >> 16);
            acc[11] = bits_bf16(u2.z & 0xFFFFu);
        }
    }
    float q = 0.f;
    if (on)
#pragma unroll
        for (int e = 0; e < kQE; e++) {
            const int i = i0 + e;
            if (i >= h) break;
            const float r = rr[i] + acc[e];
            rr[i] = r;
            acc[e] = r;
            q += r * r;
        }
    if (!norm_w) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) s_w[tid >> 5] = q;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int x = 0; x < kLL16Threads / 32; x++) tot += s_w[x];
    const float rs = rsqrtf(tot / h + eps);
    bf16* o = xn + (size_t)row * h;
    if (on)
#pragma unroll
        for (int e = 0; e < kQE; e++) {
            const int i = i0 + e;
            if (i >= h) break;
            const float vv = acc[e] * rs * (1.f + __bfloat162float(norm_w[i]));
            if (xn) o[i] = __float2bfloat16(vv);
            if (xh) store_xh(xh + (size_t)row * h, i, vv);
        }
    if (ctr.ready) {  // early consumer: the last row block publishes the tag
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            if (atomicAdd(ctr.ready + 1024 + idx, 1u) == gridDim.x - 1) {
                ctr.ready[1024 + idx] = 0;
                __threadfence();
                st_release_gpu(ctr.ready + idx, ep * 1024u + idx + 1u);
            }
        }
    }
}

__global__ void allgather_kernel(const float* __restrict__ src, int n, float* __restrict__ out,
                                 Comm c, int rank, CommCounters ctr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s = s_seq;
    const int slot = s % kCommSlots;
    if (c.ngpu > 1) {
        float* mine = slot_ptr(c, rank, slot);
        for (int i = threadIdx.x; i < n; i += blockDim.x) mine[i] = src[i];
        exchange(c, rank, ctr, s, false, kWdAllgather);
    }
    for (int g = 0; g < c.ngpu; g++)
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            out[g * n + i] = g == rank ? src[i] : __ldcv(slot_ptr(c, g, slot) + i);
    bump_seq(ctr, s);
}

// P2P form of allgather_kernel (same output): every value goes to each peer as an 8-byte word (bits, tag s), where s
// is the call's sequence number (the same on every rank, never 0, increasing: no clearing needed); the receiver polls
// its own memory. 2 slots (s & 1): a peer reaches call s + 2 only after this rank sent s + 1, i.e. finished reading s.
__global__ void allgather_ll_kernel(const float* __restrict__ src, int n, float* __restrict__ out, const __grid_constant__ Comm c, int rank,
                                    CommCounters ctr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s = s_seq;
    auto reg = [&](int owner, int sender) { return c.pag[owner] + ((size_t)(s & 1u) * c.ngpu + sender) * kAgWords; };
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = src[i];
        for (int g = 0; g < c.ngpu; g++)
            if (g != rank) st_ll(reg(g, rank) + i, __float_as_uint(v), s);
        out[rank * n + i] = v;
    }
    for (int g = 0; g < c.ngpu; g++) {
        if (g == rank) continue;
        const uint2* rb = reg(rank, g);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            uint2 u = ld_ll(rb + i);
            for (unsigned ws = 0; u.y != s;) { u = ld_ll(rb + i); QE_WD_POLL(ws, kWdAllgather, g, s, u.y); }
            out[g * n + i] = __uint_as_float(u.x);
        }
    }
    bump_seq(ctr, s);
}


// GLM row-owner prefill ( round 20): the reduce-scatter half of allreduce_rs_rows_kernel (P2P only, same
// phase-1 packing, same fixed GPU summation order, same bf16 rounding of the sum), the owner writes 0 + bf16(sum) into
// its own rows of out (rows [m * rank / ngpu, m * (rank + 1) / ngpu)); nothing is published. The second exchange keeps
// the next call's phase-1 writes off the receive rows until they are read (as the HC own-rows path).
__global__ void __launch_bounds__(512) rs_own_kernel(float* __restrict__ out, const float* __restrict__ partial, int m,
                                                     int h, Comm c, int rank, CommCounters ctr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s1 = s_seq, s2 = s_seq + 1;
    const int h4 = h >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4* o4 = reinterpret_cast<float4*>(out);
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        if (r >= ob && r < oe) continue;
        int og = 0;
        while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
        uint2* dst = c.prs1[og] + ((size_t)rank * c.rs_own + (r - owner_begin(og))) * h4;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) dst[i] = pack_bf16x4(p4[(size_t)r * h4 + i]);
    }
    exchange(c, rank, ctr, s1, true, kWdArRowsExchange);
    for (int r = ob + blockIdx.x; r < oe; r += gridDim.x)
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const size_t idx = (size_t)r * h4 + i;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < c.ngpu; g++) {
                const uint2* src = c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i;
                const float4 x = g == rank ? unpack_bf16x4(pack_bf16x4(p4[idx])) : unpack_bf16x4(__ldcv(src));
                v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
            }
            const float4 vb = unpack_bf16x4(pack_bf16x4(v));
            o4[idx] = make_float4(0.f + vb.x, 0.f + vb.y, 0.f + vb.z, 0.f + vb.w);  // = the zeroed sum + bf16 sum
        }
    exchange(c, rank, ctr, s2, true, kWdArRowsExchange);
    bump_seq(ctr, s2);
}

}  // namespace
