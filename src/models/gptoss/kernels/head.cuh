// gpt-oss kernels: certified two-stage lm_head (plan D5). Lines 2036-2384 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: ThrBuf, k_lm_screen, k_lm_screen1, s8pair, k_lm_screen_m, k_xmax, k_lm_thr, k_lm_rescore, k_argbest.
// A piece of kernels.cuh, included there inside namespace gptoss after format_d12.cuh; not a standalone header.
// ---------------------------------------------------------------- certified two-stage lm_head (plan D5)
// Screen plane: one byte per weight = sign | 15 - (exponent offset below the row's largest exponent) | top 3 mantissa
// bits (field 0 = offset 15: zero or below the range). With the dropped 4 mantissa bits at their midpoint the screen weight is
// within 2^(e - 4) of the bf16 weight (offset 15: within 2^(base - 14)), so for a head input x
//     s_r = sum w~ x,   B_r = sum err |x|,   exact logit in [s_r - B_r, s_r + B_r].
// Stage 2 computes the exact logit (the same row_dot as the full head: bitwise the same value) only for rows whose
// upper bound reaches the largest lower bound of all cards. The argmax is the full head's argmax.
struct ThrBuf {
    uint2* wr[4];   // every rank's threshold words [ngpu] (value, tag)
    uint2* rd;
    int nw;
};
// lo / hi of 4 rows per warp; lomax[block] = max lo of the block. base[2r] = 2^(largest exponent of row r),
// base[2r + 1] = (number of offset-15 weights of the row) * 2^(largest exponent - 14) = the most they can add per
// unit of |x|. The per-weight error 2^(e - 4) is at most |w~| / 17 (w~ >= 17/16 * 2^e), so the bound is accumulated
// as |w~ x| / 17: one fabs + add per weight instead of a second product.
__global__ void __launch_bounds__(256) k_lm_screen(const uint8_t* S8, const float* base, const bf16* x, const float* xmaxp,
                                                   int N, float* lo, float* hi, float* lomax, int R) {
    __shared__ float bm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float wmax[MAXR];
#pragma unroll
    for (int rr = 0; rr < MAXR; rr++) wmax[rr] = NEG_INF;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = (blockIdx.x * 8 + warp) * 4 + i;
        if (row >= N) break;
        const uint8_t* sr = S8 + (size_t)row * 2880;
        for (int rr = 0; rr < R; rr++) {   // the head row is walked once per row of the step (from L1 after the first)
            const bf16* xr = x + (size_t)rr * 2880;
            float acc = 0.f, bnd = 0.f;
            for (int e0 = lane * 16; e0 < 2880; e0 += 512) {
                const uint4 c = *(const uint4*)(sr + e0);
                const uint4 xa = *(const uint4*)(xr + e0), xb = *(const uint4*)(xr + e0 + 8);
                const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
                const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    const uint32_t b = (cw[j >> 2] >> (8 * (j & 3))) & 255u;
                    const uint32_t xbits = (j & 1) ? (xw[j >> 1] & 0xffff0000u) : (xw[j >> 1] << 16);
                    // byte = sign | (15 - offset) << 3 | m3: bits 6..0 shifted to the fp32 exponent / mantissa, + 112 << 23
                    const uint32_t mb = (((b & 127u) << 20) + 0x38080000u) | ((b & 128u) << 24);
                    const float pr = ((b & 0x78u) ? __uint_as_float(mb) : 0.f) * __uint_as_float(xbits);
                    acc += pr;
                    bnd += fabsf(pr);
                }
            }
            acc = warp_sum(acc);
            bnd = warp_sum(bnd);
            // 1 % on the bound covers the fp32 rounding of both sums (<= 2880 * 2^-24 * sum |w x|, far below B / 100)
            const float sv = acc * base[2 * row];
            const float B = (bnd * base[2 * row] * (1.f / 17.f) + base[2 * row + 1] * xmaxp[rr]) * 1.01f;
            if (lane == 0) {
                lo[(size_t)rr * N + row] = sv - B;
                hi[(size_t)rr * N + row] = sv + B;
            }
            wmax[rr] = fmaxf(wmax[rr], sv - B);
        }
    }
    for (int rr = 0; rr < R; rr++) {
        if (lane == 0) bm[warp] = wmax[rr];
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bm[0];
            for (int k = 1; k < 8; k++) m = fmaxf(m, bm[k]);
            lomax[(size_t)rr * gridDim.x + blockIdx.x] = m;
        }
        __syncthreads();
    }
}
// The single-row form (R = 1 steps): same bounds, tighter code (the row loop above costs 60 us at R = 1). The two
// forms may differ in the last bit of a bound; the step's result does not (it is the exact rescoring).
__global__ void __launch_bounds__(256) k_lm_screen1(const uint8_t* S8, const float* base, const bf16* x, const float* xmaxp,
                                                   int N, float* lo, float* hi, float* lomax) {
    __shared__ float bm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float xmax = *xmaxp;
    float wmax = NEG_INF;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = (blockIdx.x * 8 + warp) * 4 + i;
        if (row >= N) break;
        const uint8_t* sr = S8 + (size_t)row * 2880;
        float acc = 0.f, bnd = 0.f;
        for (int e0 = lane * 16; e0 < 2880; e0 += 512) {
            const uint4 c = *(const uint4*)(sr + e0);
            const uint4 xa = *(const uint4*)(x + e0), xb = *(const uint4*)(x + e0 + 8);
            const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
            const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const uint32_t b = (cw[j >> 2] >> (8 * (j & 3))) & 255u;
                const uint32_t xbits = (j & 1) ? (xw[j >> 1] & 0xffff0000u) : (xw[j >> 1] << 16);
                // byte = sign | (15 - offset) << 3 | m3: bits 6..0 shifted to the fp32 exponent / mantissa, + 112 << 23
                const uint32_t mb = (((b & 127u) << 20) + 0x38080000u) | ((b & 128u) << 24);
                const float pr = ((b & 0x78u) ? __uint_as_float(mb) : 0.f) * __uint_as_float(xbits);
                acc += pr;
                bnd += fabsf(pr);
            }
        }
        acc = warp_sum(acc);
        bnd = warp_sum(bnd);
        // 1 % on the bound covers the fp32 rounding of both sums (<= 2880 * 2^-24 * sum |w x|, far below B / 100)
        const float s = acc * base[2 * row];
        const float B = (bnd * base[2 * row] * (1.f / 17.f) + base[2 * row + 1] * xmax) * 1.01f;
        if (lane == 0) {
            lo[row] = s - B;
            hi[row] = s + B;
        }
        wmax = fmaxf(wmax, s - B);
    }
    if (lane == 0) bm[warp] = wmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = bm[0];
        for (int k = 1; k < 8; k++) m = fmaxf(m, bm[k]);
        lomax[blockIdx.x] = m;
    }
}
// The screen for all rows of a step in one pass (round 7): the R head inputs are the columns of a tensor-core
// product, so the screen plane is read once per step whatever R is. A warp owns 16 head rows; lane (g, t) takes 16
// screen bytes of rows g and g + 8 per 64-byte group and builds their bf16 fragments in registers (the byte's seven
// low bits shifted into exponent / mantissa, the midpoint bit and the exponent offset added, the sign moved to bit
// 15, field 0 -> zero); a second product on the absolute values gives the bound. k index = a fixed permutation
// inside the 16 elements a quad of lanes holds, as in dense_mma.
// The values are the screen sums of k_lm_screen with a different summation order. The bound's 1 % leaves room for
// a relative error of the two sums of ~5e-4 of sum |w~ x| (0.01 / 17 = 5.9e-4). Assumed tensor-core arithmetic:
// exact products, terms aligned to the largest exponent in a >= 24-bit window and truncated: <= ~20 units of 2^-23
// per instruction, 3.9-4.3e-4 over the 180 instructions of a row, so the worst case leaves 25-40 % of the margin
// (review r7 L6); a narrower window on other hardware would need a larger factor. gptoss_kbench d7screen measures
// the slack against sums in double (0.4 % of the margin used on sm_86). The step's result is the exact
// rescoring either way. lomax[rr * blocks + block], blocks = ceil(N / 128).
__device__ __forceinline__ uint32_t s8pair(uint32_t p) {   // two screen bytes (bits 0-7, 16-23) -> two bf16
    const uint32_t nz = ((p & 0x00780078u) + 0x00780078u) & 0x00800080u;
    return ((((p & 0x007f007fu) << 4) + 0x38083808u) | ((p & 0x00800080u) << 8)) & ((nz >> 7) * 0xffffu);
}
template <int NC>
__global__ void __launch_bounds__(256) k_lm_screen_m(const uint8_t* S8, const float* base, const bf16* x, const float* xmaxp,
                                                     int N, float* lo, float* hi, float* lomax, int R) {
    __shared__ float bm[8 * 8 * NC];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * 8 + warp) * 16;
    const int ra = row0 + g, rb = ra + 8;
    const bool ina = ra < N, inb = rb < N;
    const uint4* pa = (const uint4*)(S8 + (size_t)(ina ? ra : N - 1) * 2880) + t;
    const uint4* pb = (const uint4*)(S8 + (size_t)(inb ? rb : N - 1) * 2880) + t;
    const float ba0 = base[2 * (ina ? ra : 0)], ba1 = base[2 * (ina ? ra : 0) + 1];
    const float bb0 = base[2 * (inb ? rb : 0)], bb1 = base[2 * (inb ? rb : 0) + 1];
    const uint4* px[NC];
    bool xon[NC];
    float c[4 * NC], a[4 * NC];
#pragma unroll
    for (int n = 0; n < NC; n++) {
        xon[n] = 8 * n + g < R;
        px[n] = (const uint4*)(x + (size_t)(xon[n] ? 8 * n + g : 0) * 2880) + 2 * t;
    }
#pragma unroll
    for (int i = 0; i < 4 * NC; i++) c[i] = a[i] = 0.f;
    // One group per round: 2 / 3 groups per round, no bound product and no byte conversion all measure the same
    // 380-400 us (gptoss_kbench, card A: 51 % of the bytes' time; the scalar screen reads 4 full lines of one row per
    // round, this one 64 B of each of 16 rows).
    constexpr int SC_UG = 1;
    for (int j0 = 0; j0 < 45; j0 += SC_UG) {
        uint4 wa[SC_UG], wb[SC_UG];
#pragma unroll
        for (int u = 0; u < SC_UG; u++) {
            const int j = min(j0 + u, 44);
            wa[u] = pa[4 * j];
            wb[u] = pb[4 * j];
        }
#pragma unroll
        for (int u = 0; u < SC_UG; u++) {
            const int j = j0 + u;
            if (j >= 45) break;
            const uint32_t ca[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w}, cb[4] = {wb[u].x, wb[u].y, wb[u].z, wb[u].w};
            uint32_t fa[8], fb[8];
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                fa[2 * s4] = s8pair(__byte_perm(ca[s4], 0, 0x4140));
                fa[2 * s4 + 1] = s8pair(__byte_perm(ca[s4], 0, 0x4342));
                fb[2 * s4] = s8pair(__byte_perm(cb[s4], 0, 0x4140));
                fb[2 * s4 + 1] = s8pair(__byte_perm(cb[s4], 0, 0x4342));
            }
#pragma unroll
            for (int n = 0; n < NC; n++) {
                uint4 xa = make_uint4(0, 0, 0, 0), xb = make_uint4(0, 0, 0, 0);
                if (xon[n]) {
                    xa = px[n][8 * j];
                    xb = px[n][8 * j + 1];
                }
                const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int s4 = 0; s4 < 4; s4++) {
                    mma_bf16(c + 4 * n, fa[2 * s4], fb[2 * s4], fa[2 * s4 + 1], fb[2 * s4 + 1], xw[2 * s4], xw[2 * s4 + 1]);
                    mma_bf16(a + 4 * n, fa[2 * s4] & 0x7fff7fffu, fb[2 * s4] & 0x7fff7fffu, fa[2 * s4 + 1] & 0x7fff7fffu,
                             fb[2 * s4 + 1] & 0x7fff7fffu, xw[2 * s4] & 0x7fff7fffu, xw[2 * s4 + 1] & 0x7fff7fffu);
                }
            }
        }
    }
    float wm[2 * NC];
#pragma unroll
    for (int i = 0; i < 2 * NC; i++) {
        const int n = i >> 1, h = i & 1, col = 8 * n + 2 * t + h;
        wm[i] = NEG_INF;
        if (col >= R) continue;
        const float xm = xmaxp[col];
        if (ina) {
            const float sv = c[4 * n + h] * ba0, B = (a[4 * n + h] * ba0 * (1.f / 17.f) + ba1 * xm) * 1.01f;
            lo[(size_t)col * N + ra] = sv - B;
            hi[(size_t)col * N + ra] = sv + B;
            wm[i] = sv - B;
        }
        if (inb) {
            const float sv = c[4 * n + 2 + h] * bb0, B = (a[4 * n + 2 + h] * bb0 * (1.f / 17.f) + bb1 * xm) * 1.01f;
            lo[(size_t)col * N + rb] = sv - B;
            hi[(size_t)col * N + rb] = sv + B;
            wm[i] = fmaxf(wm[i], sv - B);
        }
    }
#pragma unroll
    for (int i = 0; i < 2 * NC; i++) {
        for (int o = 16; o >= 4; o >>= 1) wm[i] = fmaxf(wm[i], __shfl_xor_sync(0xffffffffu, wm[i], o));   // over g
        if (g == 0) bm[(warp * 4 + t) * 2 * NC + i] = wm[i];
    }
    __syncthreads();
    if ((int)threadIdx.x < R) {   // thread = row of the step: column 8 n + 2 t + h
        const int col = threadIdx.x, n = col >> 3, tt = (col & 7) >> 1, h = col & 1;
        float m = NEG_INF;
        for (int w = 0; w < 8; w++) m = fmaxf(m, bm[(w * 4 + tt) * 2 * NC + 2 * n + h]);
        lomax[(size_t)col * gridDim.x + blockIdx.x] = m;
    }
}
// max |x| of the 2880-wide head input
__global__ void __launch_bounds__(960) k_xmax(const bf16* x, float* out) {
    __shared__ float bm[32];
    x += (size_t)blockIdx.x * 2880;   // row of the step
    out += blockIdx.x;
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 3; j++) m = fmaxf(m, fabsf(bf2f(x[3 * threadIdx.x + j])));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) bm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 30; k++) m = fmaxf(m, bm[k]);
        *out = m;
    }
}
// local max of the lower bounds, exchanged with the other cards as tagged words: thr = max over all cards
__global__ void __launch_bounds__(1024) k_lm_thr(const float* lomax, int nb, const __grid_constant__ ThrBuf tb, int rank,
                                                 int ngpu, const unsigned* step, float* thr) {
    __shared__ float bm[32];
    const int rr = blockIdx.x;   // row of the step
    lomax += (size_t)rr * nb;
    thr += rr;
    float m = NEG_INF;
    for (int i = threadIdx.x; i < nb; i += 1024) m = fmaxf(m, lomax[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) bm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x >= 4) return;
    m = bm[0];
    for (int k = 1; k < 32; k++) m = fmaxf(m, bm[k]);
    // (review m2 L4: the words hold thresholds only, so the tag is the step itself, odd = never the zeroed start: a
    // stale word matches after 2^31 steps, not after 2^24 = ~14 h of c = 1 decode)
    const unsigned tag = *step * 2u + 1u;
    if (threadIdx.x == 0)
        for (int g = 0; g < tb.nw; g++) st_tag(tb.wr[g] + rank * MAXR + rr, __float_as_uint(m), tag);
    if (threadIdx.x == 0) {
        const unsigned long long t0 = gtimer();
        float t = NEG_INF;
        for (int g = 0; g < ngpu; g++) t = fmaxf(t, __uint_as_float(wait_tag(tb.rd + g * MAXR + rr, tag, t0)));
        *thr = t;
    }
}
// exact logits of the rows with hi >= thr (32 rows per warp), best per warp -> bv / bi (index within the card, -1: none)
__global__ void __launch_bounds__(256) k_lm_rescore(const bf16* W, const bf16* x, const float* hi, const float* thr, int N,
                                                    float* bv, int* bi) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w = blockIdx.x * 8 + warp;
    const int rr = blockIdx.y;   // row of the step
    hi += (size_t)rr * N;
    x += (size_t)rr * 2880;
    bv += (size_t)rr * gridDim.x * 8;
    bi += (size_t)rr * gridDim.x * 8;
    const float T = thr[rr];
    float best = NEG_INF;
    int bidx = -1;
    const int r0 = w * 32;
    // rows past N never qualify, whatever the threshold (a NaN input makes it NEG_INF: review M1)
    const bool in = r0 + lane < N;
    const float mine = in ? hi[r0 + lane] : NEG_INF;
    unsigned mask = __ballot_sync(0xffffffffu, in && mine >= T);
    while (mask) {
        const int row = r0 + __ffs(mask) - 1;
        mask &= mask - 1;
        const float v = row_dot(W + (size_t)row * 2880, x, 2880, lane);
        if (v > best) {   // rows ascend: the first of equal values (lowest index) stays
            best = v;
            bidx = row;
        }
    }
    if (lane == 0) {
        bv[w] = best;
        bi[w] = bidx;
    }
}
// best of the per-warp candidates (ties: the lowest index); res = {value, index + v0 as int bits}
__global__ void __launch_bounds__(1024) k_argbest(const float* bv, const int* bi, int n, int v0, float* res) {
    __shared__ float sv[32];
    __shared__ int si[32];
    bv += (size_t)blockIdx.x * n;   // row of the step
    bi += (size_t)blockIdx.x * n;
    res += 2 * blockIdx.x;
    float val = NEG_INF;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float x = bv[i];
        const int j = bi[i];
        if (j >= 0 && (x > val || (x == val && j < idx))) {
            val = x;
            idx = j;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = val;
        si[threadIdx.x >> 5] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 32; k++)
            if (sv[k] > val || (sv[k] == val && si[k] < idx)) {
                val = sv[k];
                idx = si[k];
            }
        res[0] = val;   // a card without candidates reports NEG_INF and index 0
        res[1] = __int_as_float((idx == 0x7fffffff ? 0 : idx) + v0);
    }
}

