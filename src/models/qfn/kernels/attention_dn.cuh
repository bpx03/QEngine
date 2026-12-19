// Flash-Next / Qwen4 kernels: Gated DeltaNet (linear attention). Lines 1170-1574 of flash_kernels.cuh before the R4 split.
// Holds: k_dn_conv*, k_dn_rec*, k_dn_qk, deferred commit, k_step_bump, k_dn_out.
// A piece of kernels.cuh, included there inside namespace flash after kernels/hc.cuh; not a standalone header.
// ------------------------------------------------------------------ DeltaNet
// causal conv (k = 4) + silu over ch channels, rows in order; history [3][ch] (oldest first)
__global__ void k_dn_conv(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                          float* __restrict__ hist, float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float x = proj[(size_t)t * ld + c];
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
}
// one block per local value head, 128 threads (thread j = value column j); S [128 k][128 v] in smem.
// cv rows: [q kl*128][k kl*128][v vl*128]; ab rows [b vl][a vl]; o [m][vl][128]
__global__ void __launch_bounds__(128) k_dn_rec(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                const float* __restrict__ dtb, float* __restrict__ S,
                                                float* __restrict__ o, int m) { QE_IDLE_PROBE_SITE;
    extern __shared__ float sm[];
    float* Ss = sm;               // 128 x 128
    float* qs = sm + 128 * 128;   // 128
    float* ks = qs + 128;         // 128
    __shared__ float red[32];
    const int hv = blockIdx.x, j = threadIdx.x;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;  // local key head
    float* Sg = S + (size_t)hv * 128 * 128;
    for (int i = j; i < 128 * 128; i += 128) Ss[i] = Sg[i];
    const float Ah = A[hv], dt = dtb[hv];
    for (int t = 0; t < m; t++) {
        const float* row = cv + (size_t)t * ch;
        const float q = row[kh * 128 + j], k = row[kl * 128 + kh * 128 + j], v = row[2 * kl * 128 + hv * 128 + j];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[j] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[j] = k * rsqrtf(kk + 1e-6f);
        const float b = ab[(size_t)t * dn_ab_ld(vl) + hv], a = ab[(size_t)t * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float sp = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * sp);
        __syncthreads();
        float mem = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] * decay;
            Ss[kk2 * 128 + j] = s;
            mem += s * ks[kk2];
        }
        const float delta = (v - mem) * beta;
        float out = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] + ks[kk2] * delta;
            Ss[kk2 * 128 + j] = s;
            out += s * qs[kk2];
        }
        o[((size_t)t * vl + hv) * 128 + j] = out;
        __syncthreads();
    }
    for (int i = j; i < 128 * 128; i += 128) Sg[i] = Ss[i];
}
// Parallel variant: grid (vl heads, 16 column groups of 8 value columns), 128 threads; thread t holds S rows
// [8 (t % 16), +8) of column cg * 8 + t / 16 in registers. State layout ST[head][v][k] (k contiguous).
__global__ void __launch_bounds__(128) k_dn_rec2(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                 int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                 const float* __restrict__ dtb, float* __restrict__ ST,
                                                 float* __restrict__ o, int m) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[128], ks[128];
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x;
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    float* sp = ST + ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    const float Ah = A[hv], dt = dtb[hv];
    for (int r = 0; r < m; r++) {
        const float* row = cv + (size_t)r * ch;
        const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[t] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[t] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float v = row[2 * kl * 128 + hv * 128 + col];
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kb + i] * delta; out += s[i] * qs[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
    }
    *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
}
// ---- deferred commit (speculative verify): a forward never commits its rows to the recurrent state; the next
// forward first commits the `*pn` accepted rows of the previous one from their saved inputs, then computes its
// own rows from that state. Plain decoding commits every row one step late (no cost).
// conv: hist [3][ch] = state; pend [MAXM][ch] raw inputs of the last forward (per channel: same thread -> no race)
__global__ void k_dn_conv_d(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                            float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                            float* __restrict__ out, int m, bool now = false) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float x = pend[(size_t)r * ch + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float x = proj[(size_t)t * ld + c];
        if (!now) pend[(size_t)t * ch + c] = x;
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    if (now) { hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2; }  // prefill: rows committed at once
}
// row-parallel k_dn_conv_d for prefill chunks (rows committed at once): grid (ceil(ch / 256), ceil(m / 16)); the
// history (after the pending rows of a previous forward) is only read here, k_dn_conv_hist writes the new one after
__device__ __forceinline__ void dn_hist_after_pend(const float* hist, const float* pend, int n, int ch, int c, float& h0,
                                                   float& h1, float& h2) {
    h0 = hist[c]; h1 = hist[ch + c]; h2 = hist[2 * ch + c];
    for (int r = 0; r < n; r++) { const float x = pend[(size_t)r * ch + c]; h0 = h1; h1 = h2; h2 = x; }
}
__global__ void k_dn_conv_par(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                              const float* __restrict__ hist, const float* __restrict__ pend, const int* __restrict__ pn,
                              float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int t0 = blockIdx.y * 16, t1 = min(m, t0 + 16);
    float h0, h1, h2;
    if (t0 >= 3) {
        h0 = proj[(size_t)(t0 - 3) * ld + c]; h1 = proj[(size_t)(t0 - 2) * ld + c]; h2 = proj[(size_t)(t0 - 1) * ld + c];
    } else {
        float a0, a1, a2;
        dn_hist_after_pend(hist, pend, *pn, ch, c, a0, a1, a2);
        float w[6] = {a0, a1, a2, 0.f, 0.f, 0.f};
        for (int t = 0; t < t0; t++) w[3 + t] = proj[(size_t)t * ld + c];
        h0 = w[t0]; h1 = w[t0 + 1]; h2 = w[t0 + 2];
    }
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = t0; t < t1; t++) {
        const float x = proj[(size_t)t * ld + c];
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
}
__global__ void k_dn_conv_hist(const float* __restrict__ proj, int ld, int ch, float* __restrict__ hist,
                               const float* __restrict__ pend, const int* __restrict__ pn, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0, h1, h2;
    if (m >= 3) {
        h0 = proj[(size_t)(m - 3) * ld + c]; h1 = proj[(size_t)(m - 2) * ld + c]; h2 = proj[(size_t)(m - 1) * ld + c];
    } else {
        dn_hist_after_pend(hist, pend, *pn, ch, c, h0, h1, h2);
        for (int t = 0; t < m; t++) { const float x = proj[(size_t)t * ld + c]; h0 = h1; h1 = h2; h2 = x; }
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
}
// inputs of the chunked delta rule (as dn_qk_kernel of the 27B engine, same arithmetic as k_dn_rec_d): per row
// L2-normalized q (/ sqrt(128)) and k of the local key heads -> qk [m][2][kl][128], decay and beta of the local value
// heads -> gb [m][2][vl]. grid (m, kl + 1), 128 threads
__global__ void k_dn_qk(const float* __restrict__ cv, int ch, int kl, int vl, int k_first, int v_first,
                        const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dtb,
                        float* __restrict__ qk, float* __restrict__ gb, int abn = 1, size_t abst = 0) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    if (kh == kl) {
        for (int hv = t; hv < vl; hv += blockDim.x) {
            // [qfn-bdec-abks] abn K-slice partials of the a / b GEMV (stride abst), summed in slice order
            float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
            for (int sp = 1; sp < abn; sp++) { b += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + hv]; a += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + vl + hv]; }
            const float xa = a + dtb[hv];
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            gb[(size_t)r * 2 * vl + hv] = __expf(A[hv] * spl);
            gb[(size_t)r * 2 * vl + vl + hv] = sigm(b);
        }
        return;
    }
    const float* row = cv + (size_t)r * ch;
    const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
    const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
    float* o = qk + (size_t)r * 2 * kl * 128;
    o[kh * 128 + t] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
    o[kl * 128 + kh * 128 + t] = k * rsqrtf(kk + 1e-6f);
}
// recurrence with deferred commit. pend: 2 parity buffers [MAXM][vl][DREC] (k 128, v 128, beta, decay) ; par = this
// forward's parity (the previous forward wrote 1 - par). Blocks of one head share pend, hence the parity buffers.
constexpr int DREC = 2 * 128 + 2;
#define DNP(t) (((t) >> 3) * 12 + ((t) & 7))  // [qfn-gdn-bank] padded index of a q / k entry
constexpr int DNREC_R = 4;  // [q35-dnrec] rows of the barrier-free row loop (4 rows x 2 norms x 4 warps = red[32])
// [q35-dnfuse] OUT: k_dn_out fused in (decode). Each block writes its o columns, the head's last block (ctr[hv], reset by
// it) applies k_dn_out's gated RMSNorm to the head's rows with the same arithmetic (bf16 out to outb); every block
// prefetches its slice of the next weights (pf) as k_dn_out's blocks did
template <bool OUT = false>
__global__ void __launch_bounds__(128) k_dn_rec_d(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                  int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                  const float* __restrict__ dtb, float* __restrict__ ST,
                                                  float* __restrict__ pend, const int* __restrict__ pn,
                                                  const unsigned* __restrict__ step, float* __restrict__ o, int m,
                                                  bool now = false, const float* __restrict__ z = nullptr, int ldz = 0,
                                                  const bf16* __restrict__ nw = nullptr, bf16* __restrict__ outb = nullptr,
                                                  int ldo = 0, unsigned* __restrict__ ctr = nullptr,
                                                  const char* __restrict__ pf = nullptr, size_t pfb = 0) { QE_IDLE_PROBE_SITE;
    // [qfn-gdn-bank] q / k rows padded: lane group (t & 15) reads its 8 entries at a 12-float stride (was 8: a 2-4-way
    // shared-memory bank conflict on the 16 lane groups); same values, same order
    __shared__ __align__(16) float qs[16 * 12], ks[16 * 12];
    __shared__ __align__(16) float qs4[DNREC_R][16 * 12], ks4[DNREC_R][16 * 12];  // [q35-dnrec]
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x;
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8, kbp = (t & 15) * 12;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = *step & 1u;
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    float* sp = ST + ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    // commit the accepted rows of the previous forward
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * pr[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += pr[kb + i] * delta;
    }
    *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    const float Ah = A[hv], dt = dtb[hv];
    // [q35-dnrec] up to 4 rows (decode / verify): every row's q / k / v / a / b loaded and both norms of all rows reduced
    // in one pass (the same shuffle tree and warp order as block_sum<128>: bitwise), q / k rows kept per row in shared
    // memory, so the row loop has no barrier (was 6 per row)
    if (m <= DNREC_R && !now) {
        float qv[DNREC_R], kv[DNREC_R], vv[DNREC_R], bb[DNREC_R], aa[DNREC_R], sq[2 * DNREC_R];
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float* row = cv + (size_t)r * ch;
            qv[r] = row[kh * 128 + t];
            kv[r] = row[kl * 128 + kh * 128 + t];
            vv[r] = row[2 * kl * 128 + hv * 128 + col];
            bb[r] = ab[(size_t)r * dn_ab_ld(vl) + hv];
            aa[r] = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        }
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) { sq[2 * r] = r < m ? qv[r] * qv[r] : 0.f; sq[2 * r + 1] = r < m ? kv[r] * kv[r] : 0.f; }
#pragma unroll
        for (int u = 0; u < 2 * DNREC_R; u++)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off);
        const int w = t >> 5, l = t & 31;
        if (l == 0)
#pragma unroll
            for (int u = 0; u < 2 * DNREC_R; u++) red[u * 4 + w] = sq[u];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            float qq = 0.f, kk = 0.f;
            for (int i = 0; i < 4; i++) qq += red[(2 * r) * 4 + i];
            for (int i = 0; i < 4; i++) kk += red[(2 * r + 1) * 4 + i];
            qs4[r][DNP(t)] = qv[r] * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
            ks4[r][DNP(t)] = kv[r] * rsqrtf(kk + 1e-6f);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float beta = sigm(bb[r]);
            const float xa = aa[r] + dt;
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            const float decay = __expf(Ah * spl);
            const float v = vv[r];
            {
                float* pw = pnew + ((size_t)r * vl + hv) * DREC;
                if (cg == 0) {
                    pw[t] = ks4[r][DNP(t)];
                    if (t == 0) { pw[256] = beta; pw[257] = decay; }
                }
                if ((t & 15) == 0) pw[128 + col] = v;
            }
            float mem = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
            const float delta = (v - mem) * beta;
            float out = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] += ks4[r][kbp + i] * delta; out += s[i] * qs4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
            if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        }
    } else
    for (int r = 0; r < m; r++) {
        const float* row = cv + (size_t)r * ch;
        const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[DNP(t)] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[DNP(t)] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        const float v = row[2 * kl * 128 + hv * 128 + col];
        if (!now) {
            float* pw = pnew + ((size_t)r * vl + hv) * DREC;
            if (cg == 0) {
                pw[t] = ks[DNP(t)];
                if (t == 0) { pw[256] = beta; pw[257] = decay; }
            }
            if ((t & 15) == 0) pw[128 + col] = v;
        }
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kbp + i] * delta; out += s[i] * qs[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        __syncthreads();
    }
    if (now) {  // prefill: the rows are committed at once
        *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
        *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
    if constexpr (OUT) {
        __shared__ unsigned s_last;
        __threadfence();
        __syncthreads();
        if (t == 0) s_last = atomicAdd(ctr + hv, 1u) == gridDim.y - 1;
        __syncthreads();
        if (s_last) {
            if (t == 0) ctr[hv] = 0u;
            for (int r = 0; r < m; r++) {  // = k_dn_out of (hv, r): j = t
                const float v = __ldcg(o + ((size_t)r * vl + hv) * 128 + t);
                const float ss = block_sum<128>(v * v, red);
                const float nn = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
                const float rr = __bfloat162float(nw[t]) * nn * sigm(z[(size_t)r * ldz + hv * 128 + t]);
                outb[(size_t)r * ldo + hv * 128 + t] = __float2bfloat16(rr);
            }
        }
        tail_prefetch_l2(pf, pfb);
    }
}
__global__ void k_step_bump(unsigned* step) { QE_IDLE_PROBE_SITE; *step += 1u; }
// gated RMSNorm per value head: bf16(w * bf16(rms(o))) * sigmoid(z) -> XH (row stride ldo halves)
__global__ void k_dn_out(const float* __restrict__ o, const float* __restrict__ z, int ldz, const bf16* __restrict__ w,
                         int vl, __half* __restrict__ out, int ldo, bf16* __restrict__ outb = nullptr,
                         const char* __restrict__ pf = nullptr, size_t pfb = 0) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float v = o[((size_t)t * vl + hv) * 128 + j];
    const float ss = block_sum<128>(v * v, red);
    const float n = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
    const float r = __bfloat162float(w[j]) * n * sigm(z[(size_t)t * ldz + hv * 128 + j]);
    if (outb) outb[(size_t)t * ldo + hv * 128 + j] = __float2bfloat16(r);
    else store_xh(out + (size_t)t * ldo, hv * 128 + j, r);
    tail_prefetch_l2(pf, pfb);  // [qfn-tailpf]
}

