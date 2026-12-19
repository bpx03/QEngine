// Shared GEMV kernels (27B, Flash-Next / Qwen4): Q8 decode GEMV, quantizers. Lines 1038-1420 of gemv.cu before the shared-kernels split.
// Holds: gemv_q8h / q8, repack_q8, gemv_w8s, quantize_w8 / rtn, glu_rows, prefetch_l2.
// Piece of gemv.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- Q8 decode GEMV (INT8 layer weights, q8_layout.h)
// (q8_h2 / q8_frag_h: q8_layout.h)
// group scale of rows g / g + 8 for the H16 flush of Q8: weights enter as w / 16 and x as x / 16 (exact powers of two)
__device__ __forceinline__ float q8h_scale(bf16 s) { return __bfloat162float(s) * (kXhScale * 16.f); }

// H16 math with Q8 weights: same XH activations, same fp16 partial per 64-k chunk and fp32 flush as gemv_w4h_kernel
// (|w / 16| <= 8 as for INT4, so the chunk bound of gemv_h16.cuh holds), same K slices (pick_warps on the group
// count) and reduction order: every row's result is independent of m (batch == alone). A 64-k chunk is two uint4
// per lane (INT4: one), so NT == 1 prefetches one chunk ahead (the INT4 kernel one group = two chunks: the same
// bytes and registers in flight).
template <int NT, int MAXW, bool PF>
__device__ __forceinline__ void q8h_body(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                         const __half* __restrict__ xh, int ldx, float* __restrict__ y, int ldy,
                                         int m, bool glu, __half* __restrict__ yh, int ldyh) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const int cb = 2 * gb, ce = 2 * ge;  // 64-k chunks of this K slice
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;  // padding rows read row 0 (results discarded)
        xr[j] = reinterpret_cast<const uint4*>(xh + (size_t)tok * ldx + t * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    uint4 w0 = make_uint4(0, 0, 0, 0), w1 = w0;
    bf16 s0 = __float2bfloat16(0.f), s8 = s0;
    if (PF && cb < ce) {
        w0 = ldg_stream(qp + (size_t)(2 * cb) * 32);
        w1 = ldg_stream(qp + (size_t)(2 * cb + 1) * 32);
        s0 = sp[gb * 16 + g];
        s8 = sp[gb * 16 + g + 8];
    }
    float sg = 0.f, sg8 = 0.f;
    for (int ch = cb; ch < ce; ch++) {
        uint4 c0, c1;
        if (PF) {
            c0 = w0; c1 = w1;
            if (!(ch & 1)) { sg = q8h_scale(s0); sg8 = q8h_scale(s8); }
            if (ch + 1 < ce) {
                w0 = ldg_stream(qp + (size_t)(2 * ch + 2) * 32);
                w1 = ldg_stream(qp + (size_t)(2 * ch + 3) * 32);
                if (ch & 1) {  // the next chunk opens a new group
                    s0 = sp[((ch + 1) >> 1) * 16 + g];
                    s8 = sp[((ch + 1) >> 1) * 16 + g + 8];
                }
            }
        } else {
            if (!(ch & 1)) { sg = q8h_scale(sp[(ch >> 1) * 16 + g]); sg8 = q8h_scale(sp[(ch >> 1) * 16 + g + 8]); }
            c0 = ldg_stream(qp + (size_t)(2 * ch) * 32);
            c1 = ldg_stream(qp + (size_t)(2 * ch + 1) * 32);
        }
        uint4 b[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            b[nt][0] = xr[nt][(size_t)ch * 8];
            b[nt][1] = xr[nt][(size_t)ch * 8 + 1];
        }
        uint32_t h[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) h[nt][0] = h[nt][1] = 0u;
#pragma unroll
        for (int j = 0; j < 4; j++) {  // k-steps of the chunk: uint4 j / 2, step j % 2
            uint32_t a[4];
            q8_frag_h(j < 2 ? c0 : c1, j & 1, a);
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const uint4& bb = b[nt][j >> 1];
                xh_mma(h[nt], a, (j & 1) ? bb.z : bb.x, (j & 1) ? bb.w : bb.y);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++) xh_flush(acc[nt], h[nt], sg, sg8);
    }
    reduce_store_nt<NT, MAXW>(acc, nwarps, y, ldy, m, r * 16, glu, yh, ldyh);
}
__global__ void __launch_bounds__(256, 4) gemv_q8h_kernel1(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
        const __half* __restrict__ xh, int ldx, float* __restrict__ y, int ldy, int m, bool glu, __half* __restrict__ yh,
        int ldyh) { QE_IDLE_PROBE_SITE;
    q8h_body<1, kMaxWarps, true>(q, s, K, xh, ldx, y, ldy, m, glu, yh, ldyh);
}
#define QE_Q8H_KERNEL(NT_, ATTR_)                                                                                    \
    __global__ void ATTR_ gemv_q8h_kernel##NT_(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,      \
                                              const __half* __restrict__ xh, int ldx, float* __restrict__ y,      \
                                              int ldy, int m, bool glu, __half* __restrict__ yh, int ldyh) { QE_IDLE_PROBE_SITE;      \
        q8h_body<NT_, kW4hwMaxWarps, false>(q, s, K, xh, ldx, y, ldy, m, glu, yh, ldyh);                           \
    }
QE_Q8H_KERNEL(2, )
QE_Q8H_KERNEL(3, __launch_bounds__(kW4hwMaxWarps * 32, 4))
QE_Q8H_KERNEL(4, __launch_bounds__(kW4hwMaxWarps * 32, 4))
#undef QE_Q8H_KERNEL

// Q8 GEMV on bf16 activations (QE_GEMV_H16=0 off-switch path): exact integer weights in fp16 (byte_perm into
// 1024 + u, minus 1152), x converted to fp16, fp32-accumulate MMA over a 128-k group, then acc += c * scale - the
// numerics of the INT8 lm_head (gemv_w8_kernel). Per-row arithmetic does not depend on m (batch == alone).
__device__ __forceinline__ uint32_t q8_i2(uint32_t wx, uint32_t sel) {
    uint32_t v = __byte_perm(wx, 0x64u, sel);
    const __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <int NT>
__global__ void gemv_q8_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                               const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m, bool glu) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    bool act[NT];
    const bf16* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        act[j] = 8 * j + g < m;
        xr[j] = x + (size_t)(act[j] ? 8 * j + g : 0) * ldx + 2 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int gi = gb; gi < ge; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? w[i].z : w[i].x) ^ 0x80808080u, wb = (st ? w[i].w : w[i].y) ^ 0x80808080u;
                const uint32_t a[4] = {q8_i2(wa, kQ8SelLo), q8_i2(wb, kQ8SelLo), q8_i2(wa, kQ8SelHi), q8_i2(wb, kQ8SelHi)};
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    mma_f16(c[nt], a, load_x2_f16(xr[nt] + k0, act[nt]), load_x2_f16(xr[nt] + k0 + 8, act[nt]));
            }
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            acc[nt][0] += c[nt][0] * sg; acc[nt][1] += c[nt][1] * sg;
            acc[nt][2] += c[nt][2] * sg8; acc[nt][3] += c[nt][3] * sg8;
        }
    }
    reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, glu);
}

// compressed-tensors 8-bit (int32 [N][K/4], u = w + 128 LSB-first) -> Q8; one thread per destination word
__global__ void repack_q8_kernel(const int32_t* __restrict__ src, int N, int K, uint32_t* __restrict__ dst) { QE_IDLE_PROBE_SITE;
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * K / 4) return;
    const int word = idx & 3, lane = (idx >> 2) & 31;
    const size_t rc = idx >> 7;  // r * (K / 32) + c
    const int r = rc / (K >> 5), c = rc % (K >> 5);
    const int g = lane >> 2, t = lane & 3;
    const int row = r * 16 + g + (word & 1) * 8;
    const int kb = c * 32 + (word >> 1) * 16 + 2 * t;
    uint32_t v = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int k = kb + q8_koff(i);
        const uint32_t u = ((uint32_t)src[(size_t)row * (K >> 2) + (k >> 2)] >> (8 * (k & 3))) & 0xFFu;
        v |= (u ^ 0x80u) << (8 * i);
    }
    dst[idx] = v;
}

// INT8 lm_head for 17..32 tokens (one K slice per tile, i.e. pick_warps == 1 as for the 5174-tile vocab
// shard): the per-tile kernel above re-reads the packed activations for every tile (NT x 2 KB per group:
// 1.7 GB per call at m = 32, L2-bound at ~50 % of DRAM). Here a block of WB warps owns WB x TW consecutive
// tiles and stages the packed activations of each 128-k group once in shared memory (cp.async, S stages);
// each warp reads its fragments from there (lane-contiguous 16-byte loads, conflict-free) and prefetches
// the weights of the next group. Per-tile arithmetic and order are exactly gemv_w8p_kernel's (bit-identical).
__device__ __forceinline__ void cp_async16_g(unsigned smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(gmem));
}
template <int NT, int WB, int TW, int S>
__global__ void __launch_bounds__(WB * 32) gemv_w8s_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                           int K, const uint4* __restrict__ xp,
                                                           float* __restrict__ y, int ldy, int m, int tiles) { QE_IDLE_PROBE_SITE;
    constexpr int kStage = NT * 128;                 // uint4 per stage (NT x 4 k-pairs x 32 lanes)
    __shared__ uint4 xs[S][kStage];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, kps = K >> 5;
    auto issue = [&](int gi) {
        if (gi < groups) {
            const int st = gi % S;
            for (int i = threadIdx.x; i < kStage; i += WB * 32) {
                const int nt = i >> 7, r = i & 127;
                cp_async16_g((unsigned)__cvta_generic_to_shared(&xs[st][i]), xp + ((size_t)nt * kps + gi * 4) * 32 + r);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) issue(i);

    const int tile0 = (blockIdx.x * WB + warp) * TW;
    bool ok[TW];
    const uint4* qp[TW];
    const bf16* sp[TW];
#pragma unroll
    for (int tw = 0; tw < TW; tw++) {
        ok[tw] = tile0 + tw < tiles;
        const int r = ok[tw] ? tile0 + tw : 0;
        qp[tw] = q + (size_t)r * (K >> 5) * 32 + lane;
        sp[tw] = s + (size_t)r * groups * 16;
    }
    float acc[TW][NT][4];
#pragma unroll
    for (int tw = 0; tw < TW; tw++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[tw][j][0] = acc[tw][j][1] = acc[tw][j][2] = acc[tw][j][3] = 0.f;
    uint4 wn[TW][4];
#pragma unroll
    for (int tw = 0; tw < TW; tw++)
#pragma unroll
        for (int i = 0; i < 4; i++) wn[tw][i] = ok[tw] ? ldg_stream(qp[tw] + (size_t)i * 32) : make_uint4(0, 0, 0, 0);
    for (int gi = 0; gi < groups; gi++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(S - 2));
        __syncthreads();
        issue(gi + S - 1);
        uint4 w[TW][4];
        float sg[TW], sg8[TW];
#pragma unroll
        for (int tw = 0; tw < TW; tw++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                w[tw][i] = wn[tw][i];
                if (ok[tw] && gi + 1 < groups) wn[tw][i] = ldg_stream(qp[tw] + (size_t)((gi + 1) * 4 + i) * 32);
            }
            sg[tw] = __bfloat162float(sp[tw][gi * 16 + g]);
            sg8[tw] = __bfloat162float(sp[tw][gi * 16 + g + 8]);
        }
        const uint4* xl = &xs[gi % S][lane];
        float c[TW][NT][4];
#pragma unroll
        for (int tw = 0; tw < TW; tw++)
#pragma unroll
            for (int j = 0; j < NT; j++) c[tw][j][0] = c[tw][j][1] = c[tw][j][2] = c[tw][j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 b[NT];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) b[nt] = xl[nt * 128 + i * 32];
#pragma unroll
            for (int tw = 0; tw < TW; tw++) {
                const uint32_t ws[4] = {w[tw][i].x, w[tw][i].y, w[tw][i].z, w[tw][i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                    uint32_t a[4];
                    a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                    a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                    a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                    a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
                        mma_f16(c[tw][nt], a, h ? b[nt].z : b[nt].x, h ? b[nt].w : b[nt].y);
                }
            }
        }
#pragma unroll
        for (int tw = 0; tw < TW; tw++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                acc[tw][nt][0] += c[tw][nt][0] * sg[tw]; acc[tw][nt][1] += c[tw][nt][1] * sg[tw];
                acc[tw][nt][2] += c[tw][nt][2] * sg8[tw]; acc[tw][nt][3] += c[tw][nt][3] * sg8[tw];
            }
    }
    asm volatile("cp.async.wait_group 0;");
#pragma unroll
    for (int tw = 0; tw < TW; tw++) {
        if (!ok[tw]) continue;
        const int row0 = (tile0 + tw) * 16;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t, n1 = n0 + 1;
            if (n0 < m) {
                y[(size_t)n0 * ldy + row0 + g] = acc[tw][j][0];
                y[(size_t)n0 * ldy + row0 + g + 8] = acc[tw][j][2];
            }
            if (n1 < m) {
                y[(size_t)n1 * ldy + row0 + g] = acc[tw][j][1];
                y[(size_t)n1 * ldy + row0 + g + 8] = acc[tw][j][3];
            }
        }
    }
}

// one warp per (row, group of 128): RTN int8 with scale absmax / 127, written in W8 layout.
// Lane L handles 4 consecutive k values of the group.
__global__ void quantize_w8_kernel(const bf16* __restrict__ src, int N, int K,
                                   uint8_t* __restrict__ q, bf16* __restrict__ s) { QE_IDLE_PROBE_SITE;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int groups = K >> 7;
    if (warp >= N * groups) return;
    const int row = warp / groups, gi = warp % groups;
    float v[4], mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = __bfloat162float(src[(size_t)row * K + gi * 128 + lane * 4 + i]);
        mx = fmaxf(mx, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bf16 sb = __float2bfloat16(mx / 127.f);
    const float sc = __bfloat162float(sb);
    const float inv = sc > 0.f ? 1.f / sc : 0.f;
    const int rt = row >> 4, rr = row & 15;
    for (int i = 0; i < 4; i++) {
        const int k = gi * 128 + lane * 4 + i;
        int qi = max(-127, min(127, __float2int_rn(v[i] * inv)));
        // fragment position: k-step ks = k/16, within it col = k%16; row rr: g = rr%8, hi = rr/8
        const int ks = k >> 4, col = k & 15;
        const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
        const int ln = (rr & 7) * 4 + tq;
        // a-index: a0a1 (row g, col 2t..), a2a3 (row g+8), a4a5 (row g, col+8), a6a7 (row g+8, col+8)
        const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
        const size_t base = (((size_t)rt * (K >> 5) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8;
        q[base + ai] = (uint8_t)(int8_t)qi;
    }
    if (lane == 0) s[((size_t)rt * groups + gi) * 16 + rr] = sb;
}

// one warp per (row, group of 128): lane holds 4 consecutive values
__global__ void quantize_rtn_kernel(const bf16* __restrict__ src, int N, int K,
                                    int32_t* __restrict__ q, bf16* __restrict__ s) { QE_IDLE_PROBE_SITE;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int groups = K >> 7;
    if (warp >= N * groups) return;
    const int row = warp / groups, gi = warp % groups;
    const bf16* p = src + (size_t)row * K + gi * 128 + lane * 4;
    float v[4], mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = __bfloat162float(p[i]);
        mx = fmaxf(mx, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bf16 sb = __float2bfloat16(mx / 7.f);
    const float sc = __bfloat162float(sb);
    const float inv = sc > 0.f ? 1.f / sc : 0.f;
    uint32_t nib = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int qi = __float2int_rn(v[i] * inv);
        qi = max(-8, min(7, qi));
        nib |= (uint32_t)(qi + 8) << (4 * i);
    }
    // two lanes form one int32 (8 nibbles, LSB first)
    const uint32_t other = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((lane & 1) == 0)
        q[(size_t)row * (K >> 3) + gi * 16 + (lane >> 1)] = (int32_t)(nib | (other << 16));
    if (lane == 0) s[(size_t)row * groups + gi] = sb;
}

// one block per destination row
// (wpr: int32 words per row, K / 8 for INT4, K / 4 for INT8)
__global__ void glu_rows_kernel(const int32_t* __restrict__ sq, const bf16* __restrict__ ss, int N,
                                int K, int32_t* __restrict__ dq, bf16* __restrict__ ds, int wpr) { QE_IDLE_PROBE_SITE;
    const int dr = blockIdx.x, I = N / 2;
    const int tile = dr / 16, j = dr % 16;
    const int sr = j < 8 ? tile * 8 + j : I + tile * 8 + (j - 8);
    for (int i = threadIdx.x; i < wpr; i += blockDim.x) dq[(size_t)dr * wpr + i] = sq[(size_t)sr * wpr + i];
    for (int i = threadIdx.x; i < K / 128; i += blockDim.x) ds[(size_t)dr * (K / 128) + i] = ss[(size_t)sr * (K / 128) + i];
}

__global__ void prefetch_l2_kernel(const char* __restrict__ p, size_t bytes) { QE_IDLE_PROBE_SITE;
    for (size_t off = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; off < bytes;
         off += (size_t)gridDim.x * blockDim.x * 128)
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p + off));
}

