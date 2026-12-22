// ---------------------------------------------------------------- attention (latent MQA, K = V)

// q [n][64][512] fp32, window keys kvw [pos][512] bf16 (positions p - nw + 1 .. p), selected compressed keys
// ckv [Tc][512] bf16 at sel[i][0..nsel) (-1 = none). Block = (query, group of 8 heads, key split); 256 threads.
// nsplit == 1: final output o [n][64][512]; else partials to part (m, l per head, O [8][512]) for k_attn_comb.
// R10: q_fp8 of a pair (2t, 2t + 1) of a 512-dim head row: a 32-dim block = 16 consecutive threads (k_q_fp8's blocks)
__device__ __forceinline__ void q8_pair(float a, float b, bf16* out) {
    float am = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am = fmaxf(am, 1e-4f);
    const float s8 = pow2ceil_f(am * (1.f / 448.f));
    out[0] = __float2bfloat16(e4m3_rne(fminf(fmaxf(a / s8, -448.f), 448.f)) * s8);
    out[1] = __float2bfloat16(e4m3_rne(fminf(fmaxf(b / s8, -448.f), 448.f)) * s8);
}
constexpr int AT_KT = 32, AT_HG = 8;
constexpr int AT_SMEM = AT_HG * KVW * 4 + AT_KT * KVW * 2;   // 55296: one block per SM, not two
// The MLA score is a dot product over qk_head_dim however wide the absorbed row is: the
// latent half of the row contributes q_nope . k_nope (NOPE dims, folded through kv_b's K
// half at load) and the rope half contributes q_rope . k_rope (RD dims). NOPE + RD is
// QKHD, so the softmax scale is QKHD^-0.5 and has nothing to do with KVW or HD. DSV4
// writes HD^-0.5 because for DSV4 those are the same number (its NOPE is HD - RD); for
// Hy4 the row is 576, the latent 512 and the score 256 wide, so all three differ.
constexpr float AT_SCALE = 0.0625f;   // QKHD^-0.5 = 256^-0.5, exact in binary floating point
static_assert(NOPE + RD == QKHD, "AT_SCALE assumes the score spans NOPE + RD == QKHD dims");
static_assert(SWA_NOPE + SWA_RD == SWA_QKHD && SWA_QKHD == QKHD,
              "both layer kinds share one softmax scale");
// [hy4-dec2-attl] k_attn_o = the R10 kernel (HY4_NOATTL=1, attn_kern() in hy4.cu); k_attn below: same arithmetic and order, fewer
// shared-memory loads (q pairs as float2, P of 4 keys as float4): bit-identical
__global__ void __launch_bounds__(256) k_attn_o(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                              const int* sel, int nsel, int ldsel, const float* sink, float* o,
                                              int nsplit, float* part, int ratio, int kend, int wlen, int hg0 = 0,
                                              int kmask = -1, const float* rcos = nullptr, const float* rsin = nullptr,
                                              bf16* oq = nullptr, int nh = NH) {
    // R10 (rcos != null): q rope on load and the inverse rope on the output (nsplit == 1), the same expressions as
    // k_rope (bit-identical); the caller drops its two k_rope launches
    // hg0 (R8 attention split): this launch covers head groups hg0 .. hg0 + gridDim.y - 1; kmask: kvw is a ring of
    // kmask + 1 rows (a peer card's copy of the window), position p at row p & kmask (-1: plain)
    // ratio > 0: the row's selection holds at most (p + 1) / ratio valid entries (a prefix; review: a pass of
    // several rows must split each row exactly as a one-row decode step would). kend >= 0 (DSpark block): every
    // row sees the keys kend - wlen + 1 .. kend of kvw (window + the whole block, not causal inside the block).
    extern __shared__ __align__(16) char at_sm[];   // dynamic: AT_SMEM bytes
    float (*qs)[KVW] = (float (*)[KVW])at_sm;
    bf16 (*ks)[KVW] = (bf16 (*)[KVW])(at_sm + AT_HG * KVW * 4);
    __shared__ float ps[AT_HG][AT_KT];
    __shared__ float alpha_s[AT_HG];
    const int i = blockIdx.x, hg = blockIdx.y + hg0, sp = blockIdx.z;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int pe = kend >= 0 ? kend : p;
    const int nw = min(wlen, pe + 1);   // [hy4-dsa-full] the caller's window, not the SWA constant
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nsr = si ? (ratio > 0 ? min(nsel, (p + 1) / ratio) : nsel) : 0;
    const int nk = nw + nsr;
    const int ntile = (nk + AT_KT - 1) / AT_KT;
    // the row's own split (what a one-row launch would use); extra splits of the grid write empty partials
    const int nsp = nsplit == 1 ? 1 : min(nsplit, max(1, min(32, ntile)));
    const int t0 = sp < nsp ? (int)((long long)ntile * sp / nsp) : 0;
    const int t1 = sp < nsp ? (int)((long long)ntile * (sp + 1) / nsp) : 0;
    for (int k = t; k < AT_HG * KVW; k += 256) {
        const int hloc = k / KVW, dd = k % KVW, hh = hg * AT_HG + hloc;
        float v = 0.f;
        if (hh < nh) {
            const float* qr = q + ((size_t)i * nh + hh) * KVW;
            v = qr[dd];
            if (rcos && dd >= HD) {   // the rope half of the row
                const int jj = (dd - HD) >> 1, d0 = dd & ~1;
                const float c = rcos[(size_t)p * 32 + jj], sn = rsin[(size_t)p * 32 + jj];
                const float a = qr[d0], b = qr[d0 + 1];
                v = (dd & 1) ? a * sn + b * c : a * c - b * sn;
            }
        }
        qs[hloc][dd] = v;
    }
    const float scale = AT_SCALE;   // QKHD^-0.5: the score's width, not the row's
    float m_run = -INFINITY, l_run = 0.f;        // per head (warp's head) kept by lane 0 logic; all lanes same
    float acc[AT_HG][2];
#pragma unroll
    for (int h = 0; h < AT_HG; h++) acc[h][0] = acc[h][1] = 0.f;
    for (int tile = t0; tile < t1; tile++) {
        __syncthreads();
        // load 32 keys: thread t -> key t / 8, KVW / 8 dims (KVW / 64 x uint4)
        {
            int kk = t >> 3, part8 = t & 7;
            int j = tile * AT_KT + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)((pe - nw + 1 + j) & kmask) * KVW;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * KVW;
            }
            uint4* dst = (uint4*)&ks[kk][part8 * (KVW / 8)];
            if (src) {
                const uint4* s4 = (const uint4*)(src + part8 * (KVW / 8));
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = s4[u];
            } else {
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // scores: warp = head, lane = key; rotated dims (conflict-free)
        int j = tile * AT_KT + lane;
        bool valid = j < nk && (j < nw || si[j - nw] >= 0);
        float s = 0.f;
        for (int d0 = 0; d0 < KVW; d0 += 2) {
            int d = d0 + 2 * lane;
            if (d >= KVW) d -= KVW;   // KVW is not a power of two
            float2 kv = __bfloat1622float2(*(const bf162*)&ks[lane][d]);
            s += qs[warp][d] * kv.x + qs[warp][d + 1] * kv.y;
        }
        s = valid ? s * scale : -INFINITY;
        float tm = warp_max(s);
        float mn = fmaxf(m_run, tm);
        float pv = mn == -INFINITY ? 0.f : expf(s - mn);
        float al = mn == -INFINITY ? 1.f : expf(m_run - mn);
        l_run = l_run * al + warp_sum(pv);
        m_run = mn;
        ps[warp][lane] = pv;
        if (lane == 0) alpha_s[warp] = al;
        __syncthreads();
        // O[h][2t, 2t+1] = alpha * O + sum_k P[h][k] K[k][2t..]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            acc[h][0] *= alpha_s[h];
            acc[h][1] *= alpha_s[h];
        }
        for (int k = 0; k < AT_KT; k++) {
            float2 kv = __bfloat1622float2(*(const bf162*)&ks[k][2 * t]);
#pragma unroll
            for (int h = 0; h < AT_HG; h++) {
                float pp = ps[h][k];
                acc[h][0] += pp * kv.x;
                acc[h][1] += pp * kv.y;
            }
        }
    }
    // share m, l of every head
    __shared__ float ms[AT_HG], ls[AT_HG];
    __syncthreads();
    if (lane == 0) {
        ms[warp] = m_run;
        ls[warp] = l_run;
    }
    __syncthreads();
    if (nsplit == 1) {
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float den = ls[h] + expf(sink[hh] - ms[h]);
            float* op = o + ((size_t)i * nh + hh) * HD + 2 * t;
            float a = acc[h][0] / den, b = acc[h][1] / den;
            // no inverse rope: acc covers the latent (dims 0 .. HD - 1) only, so the output is already in
            // latent space for the absorbed o_proj. The rope half of the row scores and is then dropped.
            op[0] = a;
            op[1] = b;
            if (oq) q8_pair(a, b, oq + ((size_t)i * nh + hh) * HD + 2 * t);
        }
    } else {
        // part layout per (i, head, split): [m, l, O[512]]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float* pp = part + (((size_t)i * nh + hh) * nsplit + sp) * (HD + 2);
            if (t == 0) {
                pp[0] = ms[h];
                pp[1] = ls[h];
            }
            pp[2 + 2 * t] = acc[h][0];
            pp[2 + 2 * t + 1] = acc[h][1];
        }
    }
}

__global__ void __launch_bounds__(256) k_attn(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                              const int* sel, int nsel, int ldsel, const float* sink, float* o,
                                              int nsplit, float* part, int ratio, int kend, int wlen, int hg0 = 0,
                                              int kmask = -1, const float* rcos = nullptr, const float* rsin = nullptr,
                                              bf16* oq = nullptr, int nh = NH) {
    // R10 (rcos != null): q rope on load and the inverse rope on the output (nsplit == 1), the same expressions as
    // k_rope (bit-identical); the caller drops its two k_rope launches
    // hg0 (R8 attention split): this launch covers head groups hg0 .. hg0 + gridDim.y - 1; kmask: kvw is a ring of
    // kmask + 1 rows (a peer card's copy of the window), position p at row p & kmask (-1: plain)
    // ratio > 0: the row's selection holds at most (p + 1) / ratio valid entries (a prefix; review: a pass of
    // several rows must split each row exactly as a one-row decode step would). kend >= 0 (DSpark block): every
    // row sees the keys kend - wlen + 1 .. kend of kvw (window + the whole block, not causal inside the block).
    extern __shared__ __align__(16) char at_sm[];   // dynamic: AT_SMEM bytes
    float (*qs)[KVW] = (float (*)[KVW])at_sm;
    bf16 (*ks)[KVW] = (bf16 (*)[KVW])(at_sm + AT_HG * KVW * 4);
    __shared__ __align__(16) float ps[AT_HG][AT_KT];
    __shared__ float alpha_s[AT_HG];
    const int i = blockIdx.x, hg = blockIdx.y + hg0, sp = blockIdx.z;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int pe = kend >= 0 ? kend : p;
    const int nw = min(wlen, pe + 1);   // [hy4-dsa-full] the caller's window, not the SWA constant
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nsr = si ? (ratio > 0 ? min(nsel, (p + 1) / ratio) : nsel) : 0;
    const int nk = nw + nsr;
    const int ntile = (nk + AT_KT - 1) / AT_KT;
    // the row's own split (what a one-row launch would use); extra splits of the grid write empty partials
    const int nsp = nsplit == 1 ? 1 : min(nsplit, max(1, min(32, ntile)));
    const int t0 = sp < nsp ? (int)((long long)ntile * sp / nsp) : 0;
    const int t1 = sp < nsp ? (int)((long long)ntile * (sp + 1) / nsp) : 0;
    for (int k = t; k < AT_HG * KVW; k += 256) {
        const int hloc = k / KVW, dd = k % KVW, hh = hg * AT_HG + hloc;
        float v = 0.f;
        if (hh < nh) {
            const float* qr = q + ((size_t)i * nh + hh) * KVW;
            v = qr[dd];
            if (rcos && dd >= HD) {   // the rope half of the row
                const int jj = (dd - HD) >> 1, d0 = dd & ~1;
                const float c = rcos[(size_t)p * 32 + jj], sn = rsin[(size_t)p * 32 + jj];
                const float a = qr[d0], b = qr[d0 + 1];
                v = (dd & 1) ? a * sn + b * c : a * c - b * sn;
            }
        }
        qs[hloc][dd] = v;
    }
    const float scale = AT_SCALE;   // QKHD^-0.5: the score's width, not the row's
    float m_run = -INFINITY, l_run = 0.f;        // per head (warp's head) kept by lane 0 logic; all lanes same
    float acc[AT_HG][2];
#pragma unroll
    for (int h = 0; h < AT_HG; h++) acc[h][0] = acc[h][1] = 0.f;
    for (int tile = t0; tile < t1; tile++) {
        __syncthreads();
        // load 32 keys: thread t -> key t / 8, KVW / 8 dims (KVW / 64 x uint4)
        {
            int kk = t >> 3, part8 = t & 7;
            int j = tile * AT_KT + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)((pe - nw + 1 + j) & kmask) * KVW;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * KVW;
            }
            uint4* dst = (uint4*)&ks[kk][part8 * (KVW / 8)];
            if (src) {
                const uint4* s4 = (const uint4*)(src + part8 * (KVW / 8));
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = s4[u];
            } else {
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // scores: warp = head, lane = key; rotated dims (conflict-free)
        int j = tile * AT_KT + lane;
        bool valid = j < nk && (j < nw || si[j - nw] >= 0);
        float s = 0.f;
        for (int d0 = 0; d0 < KVW; d0 += 2) {
            int d = d0 + 2 * lane;
            if (d >= KVW) d -= KVW;   // KVW is not a power of two
            float2 kv = __bfloat1622float2(*(const bf162*)&ks[lane][d]);
            const float2 qv = *(const float2*)&qs[warp][d];   // [hy4-dec2-attl] one 8-byte load (was two)
            s += qv.x * kv.x + qv.y * kv.y;
        }
        s = valid ? s * scale : -INFINITY;
        float tm = warp_max(s);
        float mn = fmaxf(m_run, tm);
        float pv = mn == -INFINITY ? 0.f : expf(s - mn);
        float al = mn == -INFINITY ? 1.f : expf(m_run - mn);
        l_run = l_run * al + warp_sum(pv);
        m_run = mn;
        ps[warp][lane] = pv;
        if (lane == 0) alpha_s[warp] = al;
        __syncthreads();
        // O[h][2t, 2t+1] = alpha * O + sum_k P[h][k] K[k][2t..]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            acc[h][0] *= alpha_s[h];
            acc[h][1] *= alpha_s[h];
        }
        for (int k0 = 0; k0 < AT_KT; k0 += 4) {   // [hy4-dec2-attl] P of 4 keys per 16-byte load (was one per key)
            float2 kv[4];
#pragma unroll
            for (int u = 0; u < 4; u++) kv[u] = __bfloat1622float2(*(const bf162*)&ks[k0 + u][2 * t]);
#pragma unroll
            for (int h = 0; h < AT_HG; h++) {
                const float4 p4 = *(const float4*)&ps[h][k0];
                const float pp[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    acc[h][0] += pp[u] * kv[u].x;
                    acc[h][1] += pp[u] * kv[u].y;
                }
            }
        }
    }
    // share m, l of every head
    __shared__ float ms[AT_HG], ls[AT_HG];
    __syncthreads();
    if (lane == 0) {
        ms[warp] = m_run;
        ls[warp] = l_run;
    }
    __syncthreads();
    if (nsplit == 1) {
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float den = ls[h] + expf(sink[hh] - ms[h]);
            float* op = o + ((size_t)i * nh + hh) * HD + 2 * t;
            float a = acc[h][0] / den, b = acc[h][1] / den;
            // no inverse rope: acc covers the latent (dims 0 .. HD - 1) only, so the output is already in
            // latent space for the absorbed o_proj. The rope half of the row scores and is then dropped.
            op[0] = a;
            op[1] = b;
            if (oq) q8_pair(a, b, oq + ((size_t)i * nh + hh) * HD + 2 * t);
        }
    } else {
        // part layout per (i, head, split): [m, l, O[512]]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float* pp = part + (((size_t)i * nh + hh) * nsplit + sp) * (HD + 2);
            if (t == 0) {
                pp[0] = ms[h];
                pp[1] = ls[h];
            }
            pp[2 + 2 * t] = acc[h][0];
            pp[2 + 2 * t + 1] = acc[h][1];
        }
    }
}

// [hy4-dec3-atts] k_attn_s: k_attn with no static shared memory (P / alpha / m / l in the dead q region, q staged per
// tile), so two blocks fit an SM (k_attn: 48 KB dynamic + 1.1 KB static + 1 KB reserve = one block); same arithmetic
__global__ void __launch_bounds__(256, 2) k_attn_s(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                              const int* sel, int nsel, int ldsel, const float* sink, float* o,
                                              int nsplit, float* part, int ratio, int kend, int wlen, int hg0 = 0,
                                              int kmask = -1, const float* rcos = nullptr, const float* rsin = nullptr,
                                              bf16* oq = nullptr, int nh = NH) {
    // R10 (rcos != null): q rope on load and the inverse rope on the output (nsplit == 1), the same expressions as
    // k_rope (bit-identical); the caller drops its two k_rope launches
    // hg0 (R8 attention split): this launch covers head groups hg0 .. hg0 + gridDim.y - 1; kmask: kvw is a ring of
    // kmask + 1 rows (a peer card's copy of the window), position p at row p & kmask (-1: plain)
    // ratio > 0: the row's selection holds at most (p + 1) / ratio valid entries (a prefix; review: a pass of
    // several rows must split each row exactly as a one-row decode step would). kend >= 0 (DSpark block): every
    // row sees the keys kend - wlen + 1 .. kend of kvw (window + the whole block, not causal inside the block).
    extern __shared__ __align__(16) char at_sm[];   // dynamic: AT_SMEM bytes
    float (*qs)[KVW] = (float (*)[KVW])at_sm;
    bf16 (*ks)[KVW] = (bf16 (*)[KVW])(at_sm + AT_HG * KVW * 4);
    // [hy4-dec3-atts]: P, alpha, m, l live in the q region (dead after a tile's scores): no static shared memory
    float (*ps)[AT_KT] = (float (*)[AT_KT])at_sm;
    float* alpha_s = (float*)at_sm + AT_HG * AT_KT;
    const int i = blockIdx.x, hg = blockIdx.y + hg0, sp = blockIdx.z;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int pe = kend >= 0 ? kend : p;
    const int nw = min(wlen, pe + 1);   // [hy4-dsa-full] the caller's window, not the SWA constant
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nsr = si ? (ratio > 0 ? min(nsel, (p + 1) / ratio) : nsel) : 0;
    const int nk = nw + nsr;
    const int ntile = (nk + AT_KT - 1) / AT_KT;
    // the row's own split (what a one-row launch would use); extra splits of the grid write empty partials
    const int nsp = nsplit == 1 ? 1 : min(nsplit, max(1, min(32, ntile)));
    const int t0 = sp < nsp ? (int)((long long)ntile * sp / nsp) : 0;
    const int t1 = sp < nsp ? (int)((long long)ntile * (sp + 1) / nsp) : 0;
    const float scale = AT_SCALE;   // QKHD^-0.5: the score's width, not the row's
    float m_run = -INFINITY, l_run = 0.f;        // per head (warp's head) kept by lane 0 logic; all lanes same
    float acc[AT_HG][2];
#pragma unroll
    for (int h = 0; h < AT_HG; h++) acc[h][0] = acc[h][1] = 0.f;
    for (int tile = t0; tile < t1; tile++) {
        __syncthreads();
        // q staged per tile (decode: one tile per block; the same values every time)
        for (int k = t; k < AT_HG * KVW; k += 256) {
            const int hloc = k / KVW, dd = k % KVW, hh = hg * AT_HG + hloc;
            float v = 0.f;
            if (hh < nh) {
                const float* qr = q + ((size_t)i * nh + hh) * KVW;
                v = qr[dd];
                if (rcos && dd >= HD) {   // the rope half of the row
                    const int jj = (dd - HD) >> 1, d0 = dd & ~1;
                    const float c = rcos[(size_t)p * 32 + jj], sn = rsin[(size_t)p * 32 + jj];
                    const float a = qr[d0], b = qr[d0 + 1];
                    v = (dd & 1) ? a * sn + b * c : a * c - b * sn;
                }
            }
            qs[hloc][dd] = v;
        }
        // load 32 keys: thread t -> key t / 8, KVW / 8 dims (KVW / 64 x uint4)
        {
            int kk = t >> 3, part8 = t & 7;
            int j = tile * AT_KT + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)((pe - nw + 1 + j) & kmask) * KVW;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * KVW;
            }
            uint4* dst = (uint4*)&ks[kk][part8 * (KVW / 8)];
            if (src) {
                const uint4* s4 = (const uint4*)(src + part8 * (KVW / 8));
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = s4[u];
            } else {
#pragma unroll
                for (int u = 0; u < KVW / 64; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // scores: warp = head, lane = key; rotated dims (conflict-free)
        int j = tile * AT_KT + lane;
        bool valid = j < nk && (j < nw || si[j - nw] >= 0);
        float s = 0.f;
        for (int d0 = 0; d0 < KVW; d0 += 2) {
            int d = d0 + 2 * lane;
            if (d >= KVW) d -= KVW;   // KVW is not a power of two
            float2 kv = __bfloat1622float2(*(const bf162*)&ks[lane][d]);
            const float2 qv = *(const float2*)&qs[warp][d];   // [hy4-dec2-attl] one 8-byte load (was two)
            s += qv.x * kv.x + qv.y * kv.y;
        }
        s = valid ? s * scale : -INFINITY;
        __syncthreads();   // every warp's scores read q before P overwrites it
        float tm = warp_max(s);
        float mn = fmaxf(m_run, tm);
        float pv = mn == -INFINITY ? 0.f : expf(s - mn);
        float al = mn == -INFINITY ? 1.f : expf(m_run - mn);
        l_run = l_run * al + warp_sum(pv);
        m_run = mn;
        ps[warp][lane] = pv;
        if (lane == 0) alpha_s[warp] = al;
        __syncthreads();
        // O[h][2t, 2t+1] = alpha * O + sum_k P[h][k] K[k][2t..]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            acc[h][0] *= alpha_s[h];
            acc[h][1] *= alpha_s[h];
        }
        for (int k0 = 0; k0 < AT_KT; k0 += 4) {   // [hy4-dec2-attl] P of 4 keys per 16-byte load (was one per key)
            float2 kv[4];
#pragma unroll
            for (int u = 0; u < 4; u++) kv[u] = __bfloat1622float2(*(const bf162*)&ks[k0 + u][2 * t]);
#pragma unroll
            for (int h = 0; h < AT_HG; h++) {
                const float4 p4 = *(const float4*)&ps[h][k0];
                const float pp[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    acc[h][0] += pp[u] * kv[u].x;
                    acc[h][1] += pp[u] * kv[u].y;
                }
            }
        }
    }
    // share m, l of every head
    float* ms = (float*)at_sm + AT_HG * AT_KT + AT_HG;
    float* ls = ms + AT_HG;
    __syncthreads();
    if (lane == 0) {
        ms[warp] = m_run;
        ls[warp] = l_run;
    }
    __syncthreads();
    if (nsplit == 1) {
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float den = ls[h] + expf(sink[hh] - ms[h]);
            float* op = o + ((size_t)i * nh + hh) * HD + 2 * t;
            float a = acc[h][0] / den, b = acc[h][1] / den;
            // no inverse rope: acc covers the latent (dims 0 .. HD - 1) only, so the output is already in
            // latent space for the absorbed o_proj. The rope half of the row scores and is then dropped.
            op[0] = a;
            op[1] = b;
            if (oq) q8_pair(a, b, oq + ((size_t)i * nh + hh) * HD + 2 * t);
        }
    } else {
        // part layout per (i, head, split): [m, l, O[512]]
#pragma unroll
        for (int h = 0; h < AT_HG; h++) {
            int hh = hg * AT_HG + h;
            if (hh >= nh) continue;
            float* pp = part + (((size_t)i * nh + hh) * nsplit + sp) * (HD + 2);
            if (t == 0) {
                pp[0] = ms[h];
                pp[1] = ls[h];
            }
            pp[2 + 2 * t] = acc[h][0];
            pp[2 + 2 * t + 1] = acc[h][1];
        }
    }
}

