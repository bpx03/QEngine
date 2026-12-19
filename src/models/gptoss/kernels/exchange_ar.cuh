// gpt-oss kernels: step begin, residual norm and the all-reduce kernels. Lines 198-494 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_begin, k_resnorm, ar_tail, k_ar, warp_xor64, ArKey, ar_key, ar_mix, k_ar_t, k_ar_host.
// A piece of kernels.cuh, included there inside namespace gptoss after format.cuh; not a standalone header.
// ---------------------------------------------------------------- small helpers
__global__ void k_begin(unsigned* step) { *step += 1u; }

// h[row] += p0 + p1 + p2 + p3 (rank order; null = skipped), xn = bf16(nw * h * rsqrt(mean(h^2) + eps)). One block per row.
__global__ void __launch_bounds__(960) k_resnorm(float* h, const float* p0, const float* p1, const float* p2,
                                                 const float* p3, const bf16* nw, bf16* xn, int HH) {
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * HH;
    const int w = threadIdx.x;
    float v[3];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const size_t i = base + 3 * w + j;
        float s = 0.f;
        if (p0) s += p0[i];
        if (p1) s += p1[i];
        if (p2) s += p2[i];
        if (p3) s += p3[i];
        v[j] = h[i] + s;
        h[i] = v[j];
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    if ((w & 31) == 0) red[w >> 5] = ss;
    __syncthreads();
    if (w < 32) {
        float t = w < 30 ? red[w] : 0.f;
        t = warp_sum(t);
        if (w == 0) red[31] = t;
    }
    __syncthreads();
    const float rs = rsqrtf(red[31] / (float)HH + 1e-5f);
#pragma unroll
    for (int j = 0; j < 3; j++) xn[base + 3 * w + j] = __float2bfloat16_rn(bf2f(nw[3 * w + j]) * (v[j] * rs));
}

// residual add + RMSNorm of one row inside a single 960-thread block (thread w owns elements 3w .. 3w+2)
__device__ __forceinline__ void ar_tail(float* h, const bf16* nw, bf16* xn, int w, float s0, float s1, float s2) {
    __shared__ float red[32];
    const float v0 = h[3 * w] + s0, v1 = h[3 * w + 1] + s1, v2 = h[3 * w + 2] + s2;
    h[3 * w] = v0;
    h[3 * w + 1] = v1;
    h[3 * w + 2] = v2;
    float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    if ((w & 31) == 0) red[w >> 5] = ss;
    __syncthreads();
    if (w < 32) {
        float t = w < 30 ? red[w] : 0.f;
        t = warp_sum(t);
        if (w == 0) red[31] = t;
    }
    __syncthreads();
    const float rs = rsqrtf(red[31] / (float)(3 * ARW) + 1e-5f);
    xn[3 * w] = __float2bfloat16_rn(bf2f(nw[3 * w]) * (v0 * rs));
    xn[3 * w + 1] = __float2bfloat16_rn(bf2f(nw[3 * w + 1]) * (v1 * rs));
    xn[3 * w + 2] = __float2bfloat16_rn(bf2f(nw[3 * w + 2]) * (v2 * rs));
}

// Decode all-reduce of one row with the residual add and the next norm fused. Every rank stores its partial as 16-byte
// words (3 fp32 + tag) into every rank's receive words (peer memory over P2P), then each thread waits for the tag of
// all senders and sums in rank order: the sum is bitwise identical on every card. tag = step * 256 + idx + 1, so a
// replayed graph never matches a stale word.
__global__ void __launch_bounds__(960) k_ar(const float* part, float* h, const bf16* nw, bf16* xn,
                                            const __grid_constant__ ArBuf a, int rank, int ngpu, const unsigned* step,
                                            int idx, const void* pf, size_t pfb) {
    const unsigned tag = *step * 256u + (unsigned)idx + 1u;
    const int slot = idx % AR_SLOTS;
    const int w = threadIdx.x;
    const int rr = blockIdx.x;                 // row of the step: its own partial, residual, normed row and words
    part += (size_t)rr * 2880;
    h += (size_t)rr * 2880;
    xn += (size_t)rr * 2880;
    const float p0 = part[3 * w], p1 = part[3 * w + 1], p2 = part[3 * w + 2];
    for (int g = 0; g < a.nw; g++) {
#ifdef GPTOSS_AR_NOSTORE   // timing probe only (wrong output, with -DGPTOSS_NOWAIT): no stores into the peers' words
        if (g != rank) continue;
#endif
        uint4* dst = (uint4*)a.wr[g] + (((size_t)slot * ngpu + rank) * MAXR + rr) * ARW + w;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(__float_as_uint(p0)),
                     "r"(__float_as_uint(p1)), "r"(__float_as_uint(p2)), "r"(tag) : "memory");
    }
    tail_pf(pf, pfb, w, 960);   // while the peers' words travel
    const uint4* rb = (const uint4*)a.rd + ((size_t)slot * ngpu * MAXR + rr) * ARW + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    const unsigned long long t0 = gtimer();
    for (int g = 0; g < ngpu; g++) {
        uint4 x;
        unsigned it = 0;
        do {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(rb + (size_t)g * MAXR * ARW) : "memory");
            if ((++it & 4095u) == 0 && gtimer() - t0 > AR_WAIT_NS) __trap();
        } while (AR_PENDING(x.w != tag));
        s0 += __uint_as_float(x.x);
        s1 += __uint_as_float(x.y);
        s2 += __uint_as_float(x.z);
    }
    ar_tail(h, nw, xn, w, s0, s1, s2);
}

// The same collective with the tags off the payload (round 9; default at every row count: the link's bytes bound
// the collective from 2 rows on, one row is at parity). With GPTOSS_AR_TRAIL > 1 k_ar and k_ar_t share the receive
// words: k_ar's tag field then holds an old fp32 until its own store lands, which never equals a tag in practice. Every rank stores its partial as ARP = 720 words of 4 fp32 into every other rank's receive words.
// A warp (32 words; the last one 16) then stores one trailer word per peer: {checksum lo, checksum hi, 0, tag},
// checksum = xor over the warp's words of a 64-bit value of (word bits, word index). The stores of different threads
// arrive in no known order (measured: a warp's trailer is often there before its words), so a trailer alone proves
// nothing: a receiving warp reads the peers' words and trailers, reduces the words' checksums and reads again while
// a tag is not this collective's or a checksum differs from its trailer's (a mix of stale and new words passes only
// on a 64-bit collision; the senders' checksums are compared in one reduction, each rotated by 21 bits per rank). Nothing in the wait crosses a warp. The own partial is taken from local memory. Sum in
// rank order from 0, then the same residual add and norm (thread w owns elements 3w .. 3w + 2 for the sum of
// squares; the sums pass through shared memory): bitwise k_ar's result, and the same on every card. Link bytes per
// (sender, row, peer): 11.5 KB + 23 trailers (368 B) instead of 15.4 KB. Every card must run the same form.
constexpr int ARP = 720;
constexpr int ARPW = (ARP + 31) / 32;   // warps with payload words; warp k's trailer is word ARP + k
static_assert(ARP * 4 == 3 * ARW && ARP + ARPW <= 800 && ARW >= 808, "payload + trailers fit the 960-word stride (800..807: the timing probe)");
__device__ __forceinline__ unsigned long long warp_xor64(unsigned long long v) {
    unsigned lo = (unsigned)v, hi = (unsigned)(v >> 32);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo ^= __shfl_xor_sync(0xffffffffu, lo, o);
        hi ^= __shfl_xor_sync(0xffffffffu, hi, o);
    }
    return ((unsigned long long)hi << 32) | lo;
}
// a word's checksum term: sum of its four 32-bit parts times four odd multipliers of the word index (mod 2^64), folded
struct ArKey {
    unsigned c0, c1, c2, c3;
};
__device__ __forceinline__ ArKey ar_key(unsigned w) {
    const unsigned b = (w + 1u) * 0x9E3779B1u;
    return {(b ^ 0x85EBCA6Bu) | 1u, (b ^ 0xC2B2AE35u) | 1u, (b ^ 0x27D4EB2Fu) | 1u, (b ^ 0x165667B1u) | 1u};
}
__device__ __forceinline__ unsigned long long ar_mix(const ArKey& k, unsigned x0, unsigned x1, unsigned x2, unsigned x3) {
    const unsigned long long v = ((unsigned long long)x0 * k.c0 + (unsigned long long)x1 * k.c1) +
                                 ((unsigned long long)x2 * k.c2 + (unsigned long long)x3 * k.c3);
    return v ^ (v >> 29);
}
__global__ void __launch_bounds__(960) k_ar_t(const float* part, float* h, const bf16* nw, bf16* xn,
                                              const __grid_constant__ ArBuf a, int rank, int ngpu, const unsigned* step,
                                              int idx, const void* pf, size_t pfb, int pushed) {
    __shared__ __align__(16) float sv[4 * ARP];
    __shared__ float red[32];
#ifdef GPTOSS_AR_TIME   // timing probe: thread 0 of row 0 adds its marks (ns since entry) to spare words of its own row
    unsigned long long tm[6];
    tm[0] = gtimer();
#define AR_MARK(k) tm[k] = gtimer()
#else
#define AR_MARK(k)
#endif
    const unsigned tag = *step * 256u + (unsigned)idx + 1u;
    const int slot = idx % AR_SLOTS;
    const int w = threadIdx.x, warp = w >> 5, lane = w & 31;
    const int rr = blockIdx.x;                 // row of the step: its own partial, residual, normed row and words
    const bool pay = w < ARP;
    part += (size_t)rr * 2880;
    h += (size_t)rr * 2880;
    xn += (size_t)rr * 2880;
    const size_t so = ((size_t)slot * ngpu + rank) * MAXR + rr;   // this rank's words of the row in a receive buffer
    unsigned it = 0;
    if (warp < ARPW) {
        const ArKey key = ar_key((unsigned)w);
        unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (pay) {
            const uint4 pv = *(const uint4*)(part + 4 * w);
            p0 = pv.x, p1 = pv.y, p2 = pv.z, p3 = pv.w;
#ifndef GPTOSS_AR_NOSTORE   // timing probe only (wrong output, with -DGPTOSS_NOWAIT): no stores into the peers' words
            for (int g = 0; g < a.nw; g++)
                if ((g != rank || a.sh) && !pushed)   // pushed: the kernel that made the partial stored the words already
                    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"((uint4*)a.wr[g] + so * ARW + w), "r"(p0),
                                 "r"(p1), "r"(p2), "r"(p3) : "memory");
#endif
        }
        AR_MARK(1);
        {   // the warp's trailer: checksum of its own words, lane g stores it to peer g
            // the tag is part of the stored checksum (review r9 L1): an old checksum under a new tag never validates
            const unsigned long long c = warp_xor64(pay ? ar_mix(key, p0, p1, p2, p3) : 0ull) ^ (tag * 0x9E3779B97F4A7C15ull);
#ifndef GPTOSS_AR_NOSTORE
            if (lane < a.nw && (lane != rank || a.sh))
                asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"((uint4*)a.wr[lane] + so * ARW + ARP + warp),
                             "r"((unsigned)c), "r"((unsigned)(c >> 32)), "r"(0u), "r"(tag) : "memory");
#endif
        }
        tail_pf(pf, pfb, w, 32 * ARPW);   // while the peers' words travel
        float4 hv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pay) hv = *(const float4*)(h + 4 * w);   // the residual: read before the wait
        AR_MARK(2);
        const uint4* rb = (const uint4*)a.rd + ((size_t)slot * ngpu * MAXR + rr) * ARW;   // sender g: + g * MAXR * ARW
        const unsigned long long t0 = gtimer();
        const bool poll = lane < ngpu && lane != rank;   // lane g reads sender g's trailer of this warp
        float s0, s1, s2, s3;
        for (;;) {
            unsigned x[4][4], tl = 0, th = 0, tg = tag;
            // all loads of the pass first (one round trip), then the arithmetic
#pragma unroll
            for (int g = 0; g < 4; g++) {
                x[g][0] = p0, x[g][1] = p1, x[g][2] = p2, x[g][3] = p3;
                if (g < ngpu && g != rank && pay)
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(x[g][0]), "=r"(x[g][1]), "=r"(x[g][2]), "=r"(x[g][3]) : "l"(rb + (size_t)g * MAXR * ARW + w) : "memory");
            }
            if (poll) {
                unsigned z;
                asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(tl), "=r"(th), "=r"(z), "=r"(tg) : "l"(rb + (size_t)lane * MAXR * ARW + ARP + warp) : "memory");
                (void)z;   // (the word's third field is not used here: review r9 L7)
            }
            // a pass without all tags does no arithmetic; with them, one reduction for all senders: xor over the
            // lanes of (sender g's term rotated by 21 g) against the same combination of the trailers' checksums
            if (!AR_PENDING(!__all_sync(0xffffffffu, tg == tag))) {
                unsigned long long c = 0ull, want = (((unsigned long long)th << 32) | tl) ^ (tag * 0x9E3779B97F4A7C15ull);   // lane g: sender g's checksum
                want = poll ? (want << (21 * lane)) | (want >> ((64 - 21 * lane) & 63)) : 0ull;
                s0 = s1 = s2 = s3 = 0.f;
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    if (g >= ngpu) break;
                    if (g != rank && pay) {
                        const unsigned long long m = ar_mix(key, x[g][0], x[g][1], x[g][2], x[g][3]);
                        c ^= g ? (m << (21 * g)) | (m >> (64 - 21 * g)) : m;
                    }
                    s0 += __uint_as_float(x[g][0]);
                    s1 += __uint_as_float(x[g][1]);
                    s2 += __uint_as_float(x[g][2]);
                    s3 += __uint_as_float(x[g][3]);
                }
                if (!AR_PENDING(warp_xor64(c ^ want) != 0ull)) break;   // the same for every lane of the warp
            }
            if ((++it & 1023u) == 0 && gtimer() - t0 > AR_WAIT_NS) __trap();
        }
        AR_MARK(4);
        if (pay) {
            const float4 v = make_float4(hv.x + s0, hv.y + s1, hv.z + s2, hv.w + s3);
            *(float4*)(h + 4 * w) = v;
            *(float4*)(sv + 4 * w) = v;
        }
    }
    const float n0 = bf2f(nw[3 * w]), n1 = bf2f(nw[3 * w + 1]), n2 = bf2f(nw[3 * w + 2]);
    __syncthreads();
    const float v0 = sv[3 * w], v1 = sv[3 * w + 1], v2 = sv[3 * w + 2];
    float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (w < 32) {
        float t = w < 30 ? red[w] : 0.f;
        t = warp_sum(t);
        if (w == 0) red[31] = t;
    }
    __syncthreads();
    const float rs = rsqrtf(red[31] / (float)(3 * ARW) + 1e-5f);
    xn[3 * w] = __float2bfloat16_rn(n0 * (v0 * rs));
    xn[3 * w + 1] = __float2bfloat16_rn(n1 * (v1 * rs));
    xn[3 * w + 2] = __float2bfloat16_rn(n2 * (v2 * rs));
#ifdef GPTOSS_AR_TIME
    if (w == 0 && rr == 0) {
        unsigned long long* acc = (unsigned long long*)((uint4*)a.rd + so * ARW + 800);
        tm[5] = gtimer();
        acc[1] += tm[1] - tm[0], acc[2] += tm[2] - tm[0], acc[4] += tm[4] - tm[0], acc[5] += tm[5] - tm[0];
        acc[0] += 1;
        acc[6] += it;
    }
#endif
}

// The same collective without peer access: 8-byte words (fp32 value, tag) in pinned host memory, one store per
// value by the sender, polled over PCIe by every rank. Same rank-order sum and the same tail: bitwise equal to k_ar.
__global__ void __launch_bounds__(960) k_ar_host(const float* part, float* h, const bf16* nw, bf16* xn,
                                                 const __grid_constant__ ArBuf a, int rank, int ngpu,
                                                 const unsigned* step, int idx) {
    const unsigned tag = *step * 256u + (unsigned)idx + 1u;
    const int slot = idx % AR_SLOTS;
    const int w = threadIdx.x;
    const int rr = blockIdx.x;
    part += (size_t)rr * 2880;
    h += (size_t)rr * 2880;
    xn += (size_t)rr * 2880;
    uint2* dst = (uint2*)a.wr[0] + (((size_t)slot * ngpu + rank) * MAXR + rr) * (3 * ARW) + 3 * w;
#pragma unroll
    for (int j = 0; j < 3; j++)
        asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(dst + j), "r"(__float_as_uint(part[3 * w + j])), "r"(tag) : "memory");
    const uint2* rb = (const uint2*)a.rd + ((size_t)slot * ngpu * MAXR + rr) * (3 * ARW) + 3 * w;
    float s[3] = {0.f, 0.f, 0.f};
    const unsigned long long t0 = gtimer();
    for (int g = 0; g < ngpu; g++) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            uint2 x;
            unsigned it = 0;
            do {
                asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(x.x), "=r"(x.y) : "l"(rb + (size_t)g * MAXR * (3 * ARW) + j) : "memory");
                if ((++it & 255u) == 0 && gtimer() - t0 > AR_WAIT_NS) __trap();
            } while (AR_PENDING(x.y != tag));
            s[j] += __uint_as_float(x.x);
        }
    }
    ar_tail(h, nw, xn, w, s[0], s[1], s[2]);
}

