// Batched speculative steps over several sequence slots (included at the end of engine.cu: the kernels live in its
// translation unit). Rows of segment s (slot bseg[s]) are [srow[s], srow[s + 1]): the slot's pending token + its
// drafts (k MTP drafts, or [q35-lookup] up to MAXP - 1 lookup drafts: segments may differ in rows). Row-independent parts (GEMV, MoE, HC, lm_head) run once over all rows; the sequence parts take per-row
// metadata (position, KV region start row, slot) or per-segment state from device pointer tables, so one graph per
// (segments, drafts, sampling) serves every set of slots.
#pragma once
#include "../../common/idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include "../../common/drafter_lookup.h"

namespace flash {
static_assert(XROWS == PFM, "rbcur_ is sized PFM rows (flash_seq.cu)");

// per-row metadata of a verify step: row t of segment s (srow[s] <= t < srow[s + 1]), draft j = t - srow[s]
__global__ void k_bmeta(const int* __restrict__ segs, int nseg, const int* __restrict__ srow, const int* __restrict__ svp,
                        const int* __restrict__ svt, const int* __restrict__ kvrb, int* __restrict__ rpos, int* __restrict__ rbase,
                        int* __restrict__ rslot, int* __restrict__ bvt, int* __restrict__ bpn, int* __restrict__ rj,
                        const int* __restrict__ fo) { QE_IDLE_PROBE_SITE;
    const int t = threadIdx.x;
    if (t < nseg) bpn[t] = svp[segs[t] * 2 + 1];
    if (t >= srow[nseg]) return;
    int s = 0;
    while (t >= srow[s + 1]) s++;
    const int j = t - srow[s], slot = segs[s];
    rj[t] = j;
    rpos[t] = svp[slot * 2] + j;
    rbase[t] = kvrb[slot];
    rslot[t] = slot;
    // [forced-batch] a forced segment's draft rows: the forced tokens (row j's input = row j - 1's forced output)
    bvt[t] = j >= 1 && fo[t - 1] >= 0 ? fo[t - 1] : svt[slot * (MAXM + 1) + j];
}
// chain rows of draft j (one per segment): position of the slot's next verify row + j - 1
__global__ void k_bmeta_chain(const int* __restrict__ segs, int nseg, const int* __restrict__ svp, const int* __restrict__ kvrb,
                              int j, int* __restrict__ cpos, int* __restrict__ cbase) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    cpos[s] = svp[segs[s] * 2] + j - 1;
    cbase[s] = kvrb[segs[s]];
}
__global__ void k_step_bump_b(unsigned* __restrict__ stepcs, const int* __restrict__ segs, int nseg) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x < nseg) stepcs[segs[threadIdx.x]] += 1u;
}
// n-gram rows of the verify rows (k_ngram per segment)
__global__ void k_ngram_b(const int* __restrict__ vtok, const int* __restrict__ rslot, const int* __restrict__ rj,
                          const int* __restrict__ svh, NgramDev ng, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, tid = threadIdx.x;
    const int j = rj[t];
    const int* hist2 = svh + rslot[t] * 2;
    const long long t0 = vtok[t];
    const long long t1 = j >= 1 ? vtok[t - 1] : hist2[1];
    const long long t2r = j >= 2 ? vtok[t - 2] : (j == 1 ? hist2[1] : hist2[0]);
    const long long s1 = t1, s2 = t1 == EOS ? (long long)EOS : t2r;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(t0, ng.mult[0]) ^ mul(s1, ng.mult[1]);
    const long long tri = big ^ mul(s2, ng.mult[2]);
    const int hd = tid >> 4, sub = tid & 15;
    const long long mixed = hd < 8 ? big : tri;
    long long r = mixed % ng.vsz[hd];
    if (r < 0) r += ng.vsz[hd];
    const long long row = r + ng.voff[hd];
    if (ng.phase == 1) { if (sub == 0) ng.req[t * PLE_HEADS + hd] = row; return; }
    if (ng.phase == 2) { ngram_gather_q8(ng, ng.stage + (size_t)(t * PLE_HEADS + hd) * ngram_row_bytes(ng.fmt), sub, out + (size_t)t * H + hd * PLE_DIM); return; }
    ngram_gather(ng, row, sub, out + (size_t)t * H + hd * PLE_DIM);
}
// k_ple_conv per segment (grid (RW / 256, nseg)): history / pending rows of the segment's slot
__global__ void k_ple_conv_b(const float* __restrict__ gv, const float* __restrict__ gvn, const bf16* __restrict__ cw,
                             float* const* __restrict__ th, float* const* __restrict__ tp, const int* __restrict__ rslot,
                             const int* __restrict__ bpn, const int* __restrict__ srow, float* __restrict__ R) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, r0 = srow[s], rps = srow[s + 1] - r0;
    if (c >= RW) return;
    float* hist = th[rslot[r0]];
    float* pend = tp[rslot[r0]];
    float h[9];
#pragma unroll
    for (int j = 0; j < 9; j++) h[j] = hist[j * RW + c];
    const int n = bpn[s];
    for (int r = 0; r < n; r++) {
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = pend[(size_t)r * RW + c];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
    const float w0 = __bfloat162float(cw[c * 4 + 0]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < rps; t++) {
        const size_t i = (size_t)(r0 + t) * RW + c;
        const float cur = gvn[i];
        pend[(size_t)t * RW + c] = cur;
        const float o = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        R[i] += gv[i] + silu(o);
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = cur;
    }
}
// k_dn_conv_d per segment (grid (ceil(ch / 256), nseg))
__global__ void k_dn_conv_b(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                            float* const* __restrict__ th, float* const* __restrict__ tp, const int* __restrict__ rslot,
                            const int* __restrict__ bpn, const int* __restrict__ srow, float* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, r0 = srow[s], rps = srow[s + 1] - r0;
    if (c >= ch) return;
    float* hist = th[rslot[r0]];
    float* pend = tp[rslot[r0]];
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const int n = bpn[s];
    for (int r = 0; r < n; r++) {
        const float x = pend[(size_t)r * ch + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < rps; t++) {
        const float x = proj[(size_t)(r0 + t) * ld + c];
        pend[(size_t)t * ch + c] = x;
        out[(size_t)(r0 + t) * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
}
// [scale-s16] a thread's 8 state values of a slot: fp32 storage, or fp16 storage (FLASH_STATE16) widened to fp32 here
template <int S16>
__device__ __forceinline__ void s_load8(const float* base, size_t off, float s[8]) {
    if constexpr (S16) {
        const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(base) + off);
        const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; i++) { const float2 f = __half22float2(h[i]); s[2 * i] = f.x; s[2 * i + 1] = f.y; }
    } else {
        const float4 a = *reinterpret_cast<const float4*>(base + off), b = *reinterpret_cast<const float4*>(base + off + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
}
// [scale-s16] stochastic rounding to fp16 (FLASH_STATE16=2): round up with probability (x - down) / (up - down), the
// uniform from a counter hash (bit-exact run to run); slow-decay heads then keep their expected decay instead of
// freezing below half an ulp (review M2)
__device__ __forceinline__ unsigned sr_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
__device__ __forceinline__ __half sr_half(float x, unsigned h) {
    x = s16_sat(x);
    const __half lo = __float2half_rd(x), hi = __float2half_ru(x);
    const float l = __half2float(lo), u = __half2float(hi);
    if (u == l) return lo;
    const float pr = (x - l) / (u - l);
    return (float)(h >> 8) * (1.f / 16777216.f) < pr ? hi : lo;
}
template <int S16>
__device__ __forceinline__ void s_store8(float* base, size_t off, const float s[8], unsigned seed = 0) {
    if constexpr (S16 == 2) {
        uint4 u;
        __half* h = reinterpret_cast<__half*>(&u);
#pragma unroll
        for (int i = 0; i < 8; i++) h[i] = sr_half(s[i], sr_hash(seed ^ (unsigned)(off + i) * 0x9E3779B9u));
        *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(base) + off) = u;
    } else if constexpr (S16) {
        uint4 u;
        __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; i++)  // (review L1: saturate at the fp16 range, never inf)
            h[i] = __floats2half2_rn(s16_sat(s[2 * i]), s16_sat(s[2 * i + 1]));
        *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(base) + off) = u;
    } else {
        *reinterpret_cast<float4*>(base + off) = make_float4(s[0], s[1], s[2], s[3]);
        *reinterpret_cast<float4*>(base + off + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
}
// k_dn_rec_d per segment (grid (vl, 16, nseg)): the slot's state, deferred-commit buffers and step counter
template <int S16 = 0>
__global__ void __launch_bounds__(128) k_dn_rec_b(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                  int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                  const float* __restrict__ dtb, float* const* __restrict__ tS,
                                                  float* const* __restrict__ tp, const int* __restrict__ rslot,
                                                  const int* __restrict__ bpn, const unsigned* __restrict__ stepcs,
                                                  float* __restrict__ o, const int* __restrict__ srow) { QE_IDLE_PROBE_SITE;
    // [qfn-gdn-bank] q / k rows padded: lane group (t & 15) reads its 8 entries at a 12-float stride (was 8: a 2-4-way
    // shared-memory bank conflict on the 16 lane groups); same values, same order
    __shared__ __align__(16) float qs[16 * 12], ks[16 * 12];
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, sg = blockIdx.z, t = threadIdx.x;
    const int r0 = srow[sg], rps = srow[sg + 1] - r0, slot = rslot[r0];
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8, kbp = (t & 15) * 12;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = stepcs[slot] & 1u;
    float* pend = tp[slot];
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    const size_t soff = ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    s_load8<S16>(tS[slot], soff, s);  // [scale-s16]
    const int n = bpn[sg];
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
    s_store8<S16>(tS[slot], soff, s, stepcs[slot] * 0x632BE5ABu ^ (unsigned)((size_t)tS >> 3) * 0x85EBCA77u);  // (review r2 L1: no slot in the seed)
    const float Ah = A[hv], dt = dtb[hv];
    for (int rr = 0; rr < rps; rr++) {
        const int r = r0 + rr;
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
        {
            float* pw = pnew + ((size_t)rr * vl + hv) * DREC;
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
}
// k_dn_rec_b with the per-row q / k normalization, beta and decay precomputed by k_dn_qk (qk [m][2][kl][128], gb [m][2][vl]):
// the row loop needs no block reductions or barriers (same formulas: bit-identical)
template <int S16 = 0>
__global__ void __launch_bounds__(128) k_dn_rec_bq(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                   int v_first, const float* __restrict__ qk, const float* __restrict__ gb,
                                                   float* const* __restrict__ tS, float* const* __restrict__ tp,
                                                   const int* __restrict__ rslot, const int* __restrict__ bpn,
                                                   const unsigned* __restrict__ stepcs, float* __restrict__ o, const int* __restrict__ srow) { QE_IDLE_PROBE_SITE;
    const int hv = blockIdx.x, cg = blockIdx.y, sg = blockIdx.z, t = threadIdx.x;
    const int r0 = srow[sg], rps = srow[sg + 1] - r0, slot = rslot[r0];
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = stepcs[slot] & 1u;
    float* pend = tp[slot];
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    const size_t soff = ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    s_load8<S16>(tS[slot], soff, s);  // [scale-s16]
    const int n = bpn[sg];
    for (int r = 0; r < n; r++) {
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float kv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) kv[i] = pr[kb + i];  // DREC rows are not 16-byte aligned
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * kv[i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += kv[i] * delta;
    }
    s_store8<S16>(tS[slot], soff, s, stepcs[slot] * 0x632BE5ABu ^ (unsigned)((size_t)tS >> 3) * 0x85EBCA77u);  // (review r2 L1: no slot in the seed)
    for (int rr = 0; rr < rps; rr++) {
        const int r = r0 + rr;
        const float* qr = qk + (size_t)r * 2 * kl * 128 + kh * 128;
        const float* kr = qr + kl * 128;
        float qv[8], kv[8];
        *reinterpret_cast<float4*>(qv) = *reinterpret_cast<const float4*>(qr + kb);
        *reinterpret_cast<float4*>(qv + 4) = *reinterpret_cast<const float4*>(qr + kb + 4);
        *reinterpret_cast<float4*>(kv) = *reinterpret_cast<const float4*>(kr + kb);
        *reinterpret_cast<float4*>(kv + 4) = *reinterpret_cast<const float4*>(kr + kb + 4);
        const float decay = gb[(size_t)r * 2 * vl + hv], beta = gb[(size_t)r * 2 * vl + vl + hv];
        const float v = cv[(size_t)r * ch + 2 * kl * 128 + hv * 128 + col];
        {
            float* pw = pnew + ((size_t)rr * vl + hv) * DREC;
            if (cg == 0) {
                pw[t] = kr[t];
                if (t == 0) { pw[256] = beta; pw[257] = decay; }
            }
            if ((t & 15) == 0) pw[128 + col] = v;
        }
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * kv[i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += kv[i] * delta; out += s[i] * qv[i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
    }
}
// A segment owns one raw-key ring. Split only the independent query heads across blocks.
template<bool Split>
__global__ void k_idx_prep_b(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                             const int* __restrict__ rpos, const int* __restrict__ rbase, const int* __restrict__ rslot,
                             float* __restrict__ iq, float* const* __restrict__ ttail, bf16* __restrict__ ikb0, Plan p,
                             const int* __restrict__ srow, MmPos mm) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x, r0 = srow[blockIdx.x], rps = srow[blockIdx.x + 1] - r0;
    float* tail = ttail[rslot[r0]];
    bf16* ikb = ikb0 + (size_t)(rbase[r0] / IDX_R) * IDX_HD;
    int sl = -1;  // the slot of the rows being roped (multimodal positions)
    auto norm_rope = [&](float x, const bf16* w, int pos) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(mm, pos, i, sl);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int tt = 0; tt < rps; tt++) {
        const int t = r0 + tt;
        const int pos = rpos[t];
        sl = rslot[t];
        if (Split && blockIdx.y < IDX_NH) {
            const int h = blockIdx.y;
            iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
            continue;
        }
        if constexpr (!Split)
            for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
        const float rk = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
        tail[(pos & (IDX_TAIL - 1)) * IDX_HD + d] = rk;
        __syncthreads();
        if ((pos & 3) == 3) {
            float sm = 0.f;
            for (int i = 0; i < 4; i++) sm += tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
            const float pooled = __bfloat162float(__float2bfloat16(sm * 0.25f));
            const float kr = norm_rope(pooled, kn, pos - 3);
            const int row = own_row(p, pos - 3);
            if (row >= 0) ikb[(size_t)(row >> 2) * IDX_HD + d] = __float2bfloat16(kr);
        }
        __syncthreads();
    }
}
// acceptance per segment (thread s): emitted tokens -> em[s][0 .. a + 1] (count first), the slot's position / commit
// rows / committed-token pair advance; bacc[s] = global row of the last accepted row. lim[s]: max drafts accepted.
// [forced-batch] fo[r0] >= 0: a forced segment (qe_force): every draft up to the limit is accepted and its rows emit the
// forced tokens (written over the head's tokens, so the MTP chain, the penalties and the lookup history see them, as the
// one-token masks of a constrained step would make the head pick them)
__global__ void k_accept_b(const int* __restrict__ vtok, int* __restrict__ otok, const int* __restrict__ srow, int nseg,
                           const int* __restrict__ segs, const int* __restrict__ lim, int* __restrict__ svp, int* __restrict__ svh,
                           int* __restrict__ bacc, int* __restrict__ em, const int* __restrict__ fo) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    const int r0 = srow[s], slot = segs[s], kl = min(srow[s + 1] - r0 - 1, lim[s]);
    int a = 0;
    if (fo[r0] >= 0) {
        a = kl;
        for (int i = 0; i <= a; i++) otok[r0 + i] = fo[r0 + i];
    } else
    while (a < kl && vtok[r0 + a + 1] == otok[r0 + a] && otok[r0 + a] != EOS && otok[r0 + a] != EOS + 2) a++;
    int* e = em + s * (MAXM + 2);
    e[0] = a + 1;
    for (int i = 0; i <= a; i++) e[1 + i] = otok[r0 + i];
    int h0 = svh[slot * 2], h1 = svh[slot * 2 + 1];
    for (int i = 0; i <= a; i++) { h0 = h1; h1 = vtok[r0 + i]; }
    svh[slot * 2] = h0;
    svh[slot * 2 + 1] = h1;
    svp[slot * 2] += a + 1;
    svp[slot * 2 + 1] = a + 1;
    bacc[s] = r0 + a;
}
// chain inputs: row rows[s] (or s) of R -> Rminb[s]; grid (RW / 512, nseg)
__global__ void k_copy_rows_b(float* __restrict__ dst, const float* __restrict__ src, const int* __restrict__ rows) { QE_IDLE_PROBE_SITE;
    const int s = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = rows ? rows[s] : s;
    if (i < RW) dst[(size_t)s * RW + i] = src[(size_t)row * RW + i];
}
// drafts are j-major: bdr[j * MAXM + s]
__global__ void k_draft0_b(const int* __restrict__ motok, const int* __restrict__ bacc, int* __restrict__ bdr, int nseg) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x < nseg) bdr[threadIdx.x] = motok[bacc[threadIdx.x]];
}
__global__ void k_next_b(int* __restrict__ svt, const int* __restrict__ otok, const int* __restrict__ bacc,
                         const int* __restrict__ bdr, int k, int nseg, const int* __restrict__ segs) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    int* v = svt + segs[s] * (MAXM + 1);
    v[0] = otok[bacc[s]];
    for (int i = 0; i < k; i++) v[1 + i] = bdr[i * MAXM + s];
}

// lookup drafts in batched steps: per-slot token history hdb[slot][hstride] (prompt + emitted), the step's emitted
// tokens appended, the longest earlier match of each history's suffix (<= 32) -> best[s]; a match of >= mmin tokens
// replaces the segment's MTP drafts with the tokens that followed it (as many as the history has, up to k)
__global__ void k_hist_add_b(int* __restrict__ hdb, int* __restrict__ hnb, size_t hstride, const int* __restrict__ segs, int nseg,
                             const int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    const int slot = segs[s];
    int* hd = hdb + (size_t)slot * hstride;
    const int* e = em + s * (MAXM + 2);
    const int n = hnb[slot], c = e[0];
    for (int i = 0; i < c && n + i < (int)hstride; i++) hd[n + i] = e[1 + i];
    hnb[slot] = min(n + c, (int)hstride);
}
__global__ void k_lk_scan_b(const int* __restrict__ hdb, const int* __restrict__ hnb, size_t hstride, const int* __restrict__ segs,
                            unsigned long long* __restrict__ best) { QE_IDLE_PROBE_SITE;
    const int sg = blockIdx.y, slot = segs[sg];
    const int* hd = hdb + (size_t)slot * hstride;
    const int n = hnb[slot];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x * blockDim.x >= n) return;
    unsigned long long key = 0ull;
    if (j < n - 1 && hd[j] == hd[n - 1]) {
        int s = 1;
        while (s < 32 && j - s >= 0 && hd[j - s] == hd[n - 1 - s]) s++;
        key = ((unsigned long long)s << 32) | (unsigned)j;
    }
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best + sg, b);
    }
}
__global__ void k_lk_scan_c_b(const int* __restrict__ cd, const int* __restrict__ cn, const int* __restrict__ hdb,
                              const int* __restrict__ hnb, size_t hstride, const int* __restrict__ segs,
                              unsigned long long* __restrict__ lkc, int scan_cap) { QE_IDLE_PROBE_SITE;
    const int sg = blockIdx.y;
    const int ring = cn[1];
    const lkb::ScanWin win = lkb::scan_win(cn[0], ring, scan_cap);
    if (!win.ok) return;
    const int nc = win.nc, total = win.total;
    const int slot = segs[sg], n = hnb[slot];
    if (n < 1) return;
    const int* hd = hdb + (size_t)slot * hstride;
    const int last = hd[n - 1];
    unsigned long long key = 0ull;
    for (int jj = blockIdx.x * blockDim.x + threadIdx.x; jj < nc - 1; jj += gridDim.x * blockDim.x)
        if (const int j = lkb::scan_pos(win, ring, jj); j + 1 < total && cd[j] == last && cd[j + 1] >= 0) {
            int s = 1;
            while (s < 32 && j - s >= 0 && n - 1 - s >= 0 && cd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            key = k2 > key ? k2 : key;
        }
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(lkc + sg, b);
    }
}
// [q35-lookup] a match of >= hi tokens (hi > 0): up to lmax drafts (> k: the segment's next step gets more rows; the
// count goes to em[s][MAXM + 1] for the host, 0 otherwise)
__global__ void k_lk_pick_b(const int* __restrict__ hdb, const int* __restrict__ hnb, size_t hstride, const int* __restrict__ segs,
                            int nseg, int k, int mmin, unsigned long long* __restrict__ best, int* __restrict__ svt,
                            int* __restrict__ cnt, const int* __restrict__ nolk, int hi, int lmax, int* __restrict__ em,
                            const int* __restrict__ cd = nullptr, const unsigned long long* __restrict__ lkc = nullptr,
                            int cmin = 12, unsigned long long* __restrict__ ccnt = nullptr) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    const unsigned long long b = best[s];
    best[s] = 0ull;
    int len = (int)(b >> 32), j = (int)(b & 0xffffffffu), slot = segs[s];
    const int n = hnb[slot];
    em[s * (MAXM + 2) + MAXM + 1] = 0;
    const int* csrc = nullptr;
    int cavail = 0;
    if (cd && lkc) {
        const unsigned long long bc = lkc[s];
        const int lc = (int)(bc >> 32);
        if (lc > len && lc >= cmin) {
            const int jc = (int)(bc & 0xffffffffu);
            int run = 0;
            while (run < 32 && cd[jc + 1 + run] >= 0) run++;
            csrc = cd + jc + 1;
            cavail = run;
            len = lc;
        }
    }
    if (len < mmin || (nolk && nolk[slot])) return;  // nolk: the slot's lookup drafts are off (loop guard)
    if (csrc && ccnt) atomicAdd(ccnt, 1ull);
    const int* hd = hdb + (size_t)slot * hstride;
    const bool lng = hi > 0 && len >= hi && lmax > k;
    const int L = min(lng ? lmax : k, csrc ? cavail : n - 1 - j);
    if (lng && L > k) em[s * (MAXM + 2) + MAXM + 1] = L;
    int* v = svt + slot * (MAXM + 1);
    for (int i = 0; i < L; i++) v[1 + i] = csrc ? csrc[i] : hd[j + 1 + i];
    if (cnt) atomicAdd(cnt, 1);
}

// ---------------------------------------------------------------- Worker: batched steps
float* const* Worker::tab(int kind, int li) const { return tab_ + ((size_t)kind * (LAYERS + 1) + li) * slots_.size(); }

void Worker::sv_stash() {  // the bound slot's speculative state -> its stash row
    if (!sv_live_) return;
    const int s = cur_slot_;
    CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)s * (MAXM + 1), vtok_, MAXM * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(svp_ + 2 * s, posd_, 8, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(svh_ + 2 * s, hist2_, 8, cudaMemcpyDeviceToDevice, st_));
    svpos_[s] = spos_;
    if (dfl_) dfl_svk_[s] = dfl_kv_;  // [q35-dfl-rev L5] the drafts its row holds
    sv_live_ = false;
}

int Worker::next_drafts(int slot, int k, int* out) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const int* src = slot == cur_slot_ && sv_live_ ? vtok_ + 1 : svt_ + (size_t)slot * (MAXM + 1) + 1;
    k = std::min(k, MAXM);
    CUDA_CHECK(cudaMemcpy(out, src, (size_t)k * 4, cudaMemcpyDeviceToHost));
    return k;
}

void Worker::sv_load() {  // the bound slot's stash row -> the single-sequence speculative state
    CUDA_CHECK(cudaSetDevice(dev_));
    ws_ensure();
    if (sv_live_) return;
    const int s = cur_slot_;
    CUDA_CHECK(cudaMemcpyAsync(vtok_, svt_ + (size_t)s * (MAXM + 1), MAXM * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(posd_, svp_ + 2 * s, 8, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(hist2_, svh_ + 2 * s, 8, cudaMemcpyDeviceToDevice, st_));
    spos_ = svpos_[s];
    sv_live_ = true;
    if (dfl_) {  // [q35-dflash-build] [q35-dfl-rev L5] the row's draft count (batched steps: their k); the tap ring's run
        // breaks at the jump (dfl_tr_step), the catch-up then forgets the ring rows from its ctx_pos on (L1)
        const auto it = dfl_svk_.find(s);
        dfl_kv_ = it != dfl_svk_.end() ? it->second : dfl_mtpk_;
        dfl_prev_mode_ = -1;
        if (const auto im = dfl_svm_.find(s); im != dfl_svm_.end()) dfl_prev_mode_ = im->second, dfl_svm_.erase(im);  // [park-lossless]
        dfl_launch_.clear();
    }
}

void Worker::ple_b(Layer& L, int li, int m, const int* srow, int nsg) {
    flush_y(m);
    float* key = gates_;
    float* val = proj_;
#ifdef QE_Q35
    if (L.ple_key8.q) {  // [q35-nf4] INT8 key / value
        gemv_w8(L.ple_key8, pler_, H, key, RW, m, st_);
        gemv_w8(L.ple_val8, pler_, H, val, H, m, st_);
    } else
#endif
    {
    xh_pack(pler_, H, H, m, pleh_, H, st_);
    gemv_w4h(L.ple_key, pleh_, H, key, RW, m, st_);
    gemv_w4h(L.ple_val, pleh_, H, val, H, m, st_);
    }
    float* gv = proj2_;
    float* gvn = yd_;
    k_ple_gate<<<dim3(HC, m), 256, 0, st_>>>(key, val, R_, L.ple_nk, L.ple_nq, L.ple_nc, gv, gvn);
    k_ple_conv_b<<<dim3(RW / 256, nsg), 256, 0, st_>>>(gv, gvn, L.ple_conv, tab(TB_PH, li), tab(TB_PP, li), rslot_, bpn_, srow, R_);
    KCHK("k_ple_conv_b");
}

#ifdef QE_Q35
#include "kernels/attention_dn_single.cuh"
#endif

void Worker::gdn_b(Layer& L, int li, int m, const int* srow, int nsg, bool packed) {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, ld = ch + vl * DV;
#ifdef QE_Q35
    if (!packed)
#endif
    {
        if (L.dn_in8.q) gemv_w8_rows(L.dn_in8, x_, H, proj_, ld, m, st_);
        else gemv_w4h(L.dn_in, xh_, H, proj_, ld, m, st_);
    }
    static const int qkp = env_int("FLASH_DN_QK", 9);  // precomputed q / k norms from m rows (0: off)
    // [qfn-bdec-abks] the a / b GEMV (2 tiles = 2 blocks) with its K over FLASH_DNAB_KS blocks per tile, partials summed
    // by k_dn_qk (another fp32 sum order); 1: as before
    static const int abks = std::clamp(env_int("FLASH_DNAB_KS", 4), 1, 8);
    static const int ksmin = env_int("FLASH_KS_MIN_ROWS", 17);  // (as the router split: steps of 17..32 rows)
    const int abn = qkp > 0 && !dn_fx_ && bnseg_ >= 2 && m >= qkp && m >= ksmin && m <= MAXM ? abks : 1;  // (not in the batch-invariant mode: review M1)
#ifdef QE_Q35
    if (packed) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        k_bf16_row_sm86<<<4, 256, 0, pfs_>>>(L.dn_ab.w, x_, proj2_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
        k_hc_proj_packed<3><<<512, 96, 0, st_>>>(L.dn_in8.q, L.dn_in8.s, sm86_pack_, proj_, 0);
        CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        k_hc_proj_packed<3><<<256, 96, 0, pfs_>>>(L.dn_in8.q, L.dn_in8.s, sm86_pack_, proj_, 512);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    } else
#endif
        gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_, abn, (size_t)MAXM * dn_ab_ld(vl));
    float* cv = qbuf_;
    float* o = gates_;
#ifdef QE_Q35
    const bool single = sm86_row(m) && li >= 0 && li < LAYERS && nsg == 1 && qkp > 0;
    if (single) {
        k_gdn_conv_single_sm86<<<dim3(65, 1), 128, 0, st_>>>(proj_, L.conv_w, tab(TB_CH, li), tab(TB_CP, li),
            rslot_, bpn_, cv, proj2_, L.A, L.dtb, dnqk_, dngb_);
        k_gdn_rec_single_sm86<<<dim3(32, 16, 1), 128, 0, st_>>>(cv, dnqk_, dngb_, tab(TB_S, li),
            tab(TB_RP, li), rslot_, bpn_, stepcs_, o);
    } else
#endif
    {
        k_dn_conv_b<<<dim3((ch + 255) / 256, nsg), 256, 0, st_>>>(proj_, ld, ch, L.conv_w, tab(TB_CH, li), tab(TB_CP, li), rslot_, bpn_,
                                                                  srow, cv);
        if (qkp > 0 && m >= qkp) {
            k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_, abn,
                                                     (size_t)MAXM * dn_ab_ld(vl));
            (state16_mode() == 2 ? k_dn_rec_bq<2> : state16_mode() == 1 ? k_dn_rec_bq<1> : k_dn_rec_bq<0>)<<<dim3(vl, 16, nsg), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, dnqk_, dngb_, tab(TB_S, li), tab(TB_RP, li),
                                                            rslot_, bpn_, stepcs_, o, srow);
        } else
        (state16_mode() == 2 ? k_dn_rec_b<2> : state16_mode() == 1 ? k_dn_rec_b<1> : k_dn_rec_b<0>)<<<dim3(vl, 16, nsg), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, tab(TB_S, li), tab(TB_RP, li),
                                                       rslot_, bpn_, stepcs_, o, srow);
    }
#ifdef QE_Q35
    // The last projection on pfs_ must finish reading the packed HC input before reuse.
    if (packed) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    if (sm86_row(m) && li >= 0 && li < LAYERS && nsg == 1) {
        k_gdn_out_pack<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, ab_,
                                                   reinterpret_cast<__half*>(sm86_pack_));
        k_gdn_out_packed<<<128, 320, 0, st_>>>(L.dn_out8.q, L.dn_out8.s, sm86_pack_, part_);
    } else
#endif
    if (L.dn_out8.q) {
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_);
        gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
    } else {
    k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, ah_, vl * DV);
    gemv_w4h(L.dn_out, ah_, vl * DV, part_, H, m, st_);
    }
    KCHK("gdn_b");
}

// decode-path QSA (GQA-tile attention with block selection) over rows of several slots
void Worker::qsa_b(Layer& L, int li, int m, const int* rp, const int* rb, const int* rs, const int* srow, int nsg, bool packed) {
    const int ql = p_.q1 - p_.q0;
    const int ld = L.qkv.n;
    const KvBase& kb = kvb_.at(kvi_.at(li));
    cudaStream_t qs = st_;
    cudaStream_t is = st_;
#ifdef QE_Q35
    const bool fast_idx = sm86_row(m) && li >= 0 && li < LAYERS && nsg == 1 && !xstage_;
    if (fast_idx && !packed) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        is = pfs_;
    }
    if (packed) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        qs = pfs_;
        for (int first = 0; first < 576; first += 192)
            k_hc_proj_packed<4><<<192, 128, 0, qs>>>(L.qkv.q, L.qkv.s, sm86_pack_, proj_, first);
    } else
#endif
    {
        if (L.qkv4.q) gemv_w4h(L.qkv4, xh_, H, proj_, ld, m, st_);
        else gemv_w8_rows(L.qkv, x_, H, proj_, ld, m, st_);
    }
#ifdef QE_Q35
    if (fast_idx) k_bf16_row_sm86<<<(IDX_NH + 1) * IDX_HD / 16, 256, 0, is>>>(L.idx.w, x_, proj2_);
    else
#endif
    gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, is);
    const int nqp = ql, qh0 = p_.q0;
    (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(nqp + 4, m), 256, 0, qs>>>(proj_, ld, L.q_norm, L.k_norm, posd_, qbuf_, kb.kc, kb.vc, kb.ks, kb.vs, p_, nqp,
                                                   qh0, mm_, rp, rb, rs, kvmap(L), QllSend());
#ifdef QE_Q35
    if (packed) CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    const auto idx_prep = fast_idx ? k_idx_prep_b<true> : k_idx_prep_b<false>;
    const int idx_heads = fast_idx ? IDX_NH + 1 : 1;
#else
    const auto idx_prep = k_idx_prep_b<false>;
    const int idx_heads = 1;
#endif
    idx_prep<<<dim3(nsg, idx_heads), IDX_HD, 0, is>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, rp, rb, rs, gates_, tab(TB_IT, li),
                                          kb.ikb, p_, srow, mm_);
#ifdef QE_Q35
    if (is != st_) {
        CUDA_CHECK(cudaEventRecord(pfe1_, is));
        CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    }
#endif
    KCHK("qsa_b prep");
    const int lbmax = lbc_;
    Xchg xq;
    for (int g = 0; g < p_.ngpu; g++) { xq.recv[g] = xqpr_[g]; xq.flags[g] = xqpf_[g]; }
    xq.seq = xqseq_;
    xq.done = xqdone_;
    xq.scnt = xqscnt_;
    // [qfn-bdec5-qx16] FLASH_QX16_B (default 1; 0: fp32 rows): the peers' q rows as fp16 * 1/16 (k_qxsend16): k_qsa_dec
    // converts the fp32 rows to exactly these halves (ld2: f2h2(q / 16)), so the attention inputs are bit-identical
    static const bool qx16b = env_int("FLASH_QX16_B", 1) != 0;
    // [qfn-bdec5-qxside] FLASH_QX_SIDE_B (default 1; 0 off): the q send on the side stream, under the indexer chain
    // (joined before the attention's xpull / k_qsa_dec; same stores and flags)
    static const bool qside = env_int("FLASH_QX_SIDE_B", 1) != 0;
    const bool qsd = qside && p_.ngpu > 1;
    cudaStream_t qst = qsd ? pfs_ : st_;
    if (qsd) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
    }
    if (p_.ngpu > 1) {
        if (qx16b) k_qxsend16<<<dim3(p_.ngpu - 1, std::min(16, (m + 3) / 4)), 256, 0, qst>>>(qbuf_, m, xq, p_);
        else k_qxsend<<<dim3(p_.ngpu - 1, std::min(16, (m + 3) / 4)), 256, 0, qst>>>(qbuf_, m, xq, p_);
    }
    if (qsd) CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    Xchg xi;
    for (int g = 0; g < p_.ngpu; g++) { xi.recv[g] = xipr_[g]; xi.flags[g] = xipf_[g]; }
    xi.seq = xiseq_;
    xi.done = xidone_;
    if (!idx_score_live_b(kb.ikb, gates_, rp, rb, srow, m, nsg, lbmax))  // [q4-idx-exact]
    k_idx_score<<<dim3((lbmax + 255) / 256, m), 256, 0, st_>>>(kb.ikb, gates_, posd_, p_, lbmax, iscore_, rp, rb);
    if (p_.ngpu == 1 && idx_sel_live(posd_, m, lbmax, xi, rp)) {
    } else {
    const int ilt = idx_local_threads(m);  // (1024 for <= 32 rows, as measured; 512 above)
    // [q35-idxseg] batched rows (one rank, no KV streaming): the segmented top-512 and selection, per-row positions rp
    const int iseg = (icand_ && iscnt_ && p_.ngpu == 1 && !kvs_ && m <= MAXM) ? std::max(1, (lbmax + IDX_SEG - 1) / IDX_SEG) : 0;
    const bool seg = iseg > 0 && iseg <= idx_seg_s_;
    if (seg) k_idx_local_seg1<<<dim3(iseg, m), 512, idx_seg_gm_ ? idx_seg_smem() : (size_t)std::max(iseg * IDX_TOPB, IDX_SMALL) * 4, st_>>>(
                 iscore_, posd_, p_, lbmax, iseg, icand_, ictr_, iloc_, rp, idx_seg_gm_);
    else if (idx_gk_) k_idx_local<true><<<m, ilt, 0, st_>>>(iscore_, posd_, p_, lbmax, iloc_, rp);
    else k_idx_local<<<m, ilt, (size_t)lbmax * 4, st_>>>(iscore_, posd_, p_, lbmax, iloc_, rp);
    if (p_.ngpu > 1) k_idx_send<<<p_.ngpu - 1, 256, 0, st_>>>(iloc_, m, xi, p_);
    xpull(xi, 2, m, 0, IDX_TOPB);  // (no peer access: the flags into device memory)
    static const bool isel_seg = env_int("FLASH_IDX_SELSEG", 1);
    if (seg && isel_seg && iseg * m <= isel_cap_)  // [q35-rev-m3] all blocks resident (they wait on each other)
        k_idx_select_seg<<<dim3(iseg, m), 512, 0, st_>>>(iscore_, iloc_, posd_, p_, lbmax, iseg, xi, isel_, insel_, iscnt_, isdone_, rp);
    else
    k_idx_select<<<m, 1024, 0, st_>>>(iscore_, iloc_, posd_, p_, lbmax, xi, isel_, insel_, rp, idx_gk_ && !seg, kvs_ ? L.kvp : KvPool(), rb,
                                      kvs_ && m <= MAXM ? psel_ : nullptr);
    }
    KCHK("qsa_b select");
    // Packed QKV writes separate buffers. Only attention needs it, so index selection can overlap.
    if (qsd || packed) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    xpull(xq, 0, m, (size_t)qper(p_) * (qx16b ? 2 : 4), qper(p_));  // (no peer access: the peers' q rows into device memory)
    AttnDst d{};
    d.o[0] = attn_x_;
    for (int z = 1; z < dec_split_; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
    qd_kv1_decide();  // (the first k_qsa_dec launch of the worker may be this one, review L1)
    const bool kv1 = qd_kv1_ == 1 && kv1_dec(m);  // [qfn-kv1-dec]
    const int mint = qd_mint(m, dec_split_);
#ifdef QE_Q35
    const bool cohort = qsa_cohort_ok(li, m, kv1) && mint == 0;
    if (cohort) sm86_qd_tiles<5><<<dim3(NKV, 4, 8), 160, 0, st_>>>(qbuf_, kb.kc, kb.vc, kb.ks, kb.vs, posd_, d, xq, isel_, insel_, rp, rb);
    else
#endif
    {
        auto qdf = kv4_ ? (kv1 ? k_qsa_dec<true, 0, true> : k_qsa_dec<false, 0, true>) : kv1 ? k_qsa_dec<true> : k_qsa_dec<false>;
        qdf<<<dim3(NKV, m, dec_split_), 128, kv1 ? QD_SMEM1 : QD_SMEM, st_>>>(qbuf_, kb.kc, kb.vc, kb.ks, kb.vs, posd_, d, p_, xq, isel_, insel_, lbmax,
                                                               rp, rb, qx16b && p_.ngpu > 1, kvmap(L), kvs_ && m <= MAXM ? psel_ : nullptr, mint, false);
        if (dec_split_ > 1) k_attn_merge<<<dim3(NQ, m), HD, 0, st_>>>(d, dec_split_);
    }
    KCHK("qsa_b attn");
    Xchg xc;
    for (int g = 0; g < p_.ngpu; g++) { xc.recv[g] = xpr_[g]; xc.flags[g] = xpf_[g]; }
    xc.seq = xseq_;
    xc.done = xdone_;
    xc.scnt = xscnt_;
    if (p_.ngpu > 1) k_xsend<<<dim3(p_.ngpu - 1, std::min(16, (m + 3) / 4)), 256, 0, st_>>>(attn_x_, m, xc, p_);
    xpull(xc, 1, m, (size_t)xper(p_) * 4, xper(p_));
#ifdef QE_Q35
    if (cohort) sm86_qd_end<2><<<dim3(NQ, 4), 256, 0, st_>>>(d, proj_ + nqp * HD, ab_, xc);
    else
#endif
    k_qsa_comb2<<<dim3(ql, m), HD, 0, st_>>>(attn_x_, m, proj_, ld, ab_, ql * HD, xc, p_, nqp * HD, kv4_);
    KCHK("qsa_b comb");
    if (L.o4.q) {
        xh_pack(ab_, ql * HD, ql * HD, m, ah_, ql * HD, st_);
        gemv_w4h(L.o4, ah_, ql * HD, part_, H, m, st_);
    } else gemv_w8_rows(L.o, ab_, ql * HD, part_, H, m, st_);
}

// debug FLASH_BDUMP=prefix (FLASH_GRAPH=0): the residual of segment 0's rows after every mixer / MoE of a batched step
// -> prefix.r<rank>.s<step> ([48][2][rps][10240] floats)
void Worker::moe_dn_1w() {  // debug FLASH_MOE_DN_1W (see k_moe_dn)
    if (!env_int("FLASH_MOE_DN_1W", 0)) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const int one = 1;
    CUDA_CHECK(cudaMemcpyToSymbol(g_moe_dn_1w, &one, 4));
}

void Worker::bdump(int li, int part, int m, int rps) {  // (rps: rows of segment 0)
    static const char* pre = env_str("FLASH_BDUMP");
    if (!pre) return;
    flush_y(m);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    thread_local std::vector<float> buf;  // one worker thread per card
    thread_local int step = 0;
    buf.resize((size_t)LAYERS * 2 * rps * RW);
    CUDA_CHECK(cudaMemcpy(buf.data() + ((size_t)li * 2 + part) * rps * RW, R_, (size_t)rps * RW * 4, cudaMemcpyDeviceToHost));
    if (li == LAYERS - 1 && part == 1) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s.r%d.s%d", pre, p_.rank, step++);
        if (FILE* f = fopen(fn, "wb")) { fwrite(buf.data(), 4, buf.size(), f); fclose(f); }
    }
}

void Worker::trunk_b(int m, const int* toks, int nseg, const int* srow, bool joined) {
    float* const initial_r = R_;
    const int rps = bsrow_h_[1];  // (bdump: segment 0's rows)
    ll_idx_ = 0;
    curpos_ = posd_;
    k_step_bump_b<<<1, 32, 0, st_>>>(stepcs_, bseg_d_, nseg);
    if (p_.first()) k_embed<<<m, 256, 0, st_>>>(embed_, toks, R_);
    else CUDA_CHECK(cudaMemcpyAsync(R_, pp_din_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));  // previous stage's rows
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        nfs_li_ = li;  // [i73-sm120] FLASH_NF_SITES
        if (li == PLE_LAYER) { ple_b(L, li, m, srow, nseg); if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 3); } }
        bool packed = false;
        hc_read(L.hca, m, true, joined, reinterpret_cast<__half*>(sm86_pack_), &packed);
        nfs(x_, (size_t)m * H, 1, 4);
        if (L.full) qsa_b(L, li, m, rpos_, rbase_, rslot_, srow, nseg, packed);
        else gdn_b(L, li, m, srow, nseg, packed);
        nfs(part_, (size_t)m * H, 0, 5);
        next_hc_ = m > 8 ? &L.hcm : nullptr;  // (FLASH_HCL2B: its down weights into L2 during the all-reduce; review L2)
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 6); }
        bdump(li, 0, m, rps);
        bool moe_packed = false;
        hc_read(L.hcm, m, true, joined, sm86_row(m) && joined ? reinterpret_cast<__half*>(sm86_pack_) : nullptr, &moe_packed);
        nfs(x_, (size_t)m * H, 1, 7);
        moe(L, m, moe_packed ? sm86_pack_ : nullptr);
        nfs(part_, (size_t)m * H, 0, 9);
        next_hc_ = m <= 8 ? nullptr : li + 1 < p_.l1 ? &L_[li + 1].hca : p_.last() ? &mixer_ : nullptr;
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 10); }
        steer_mark(li, rslot_);  // the layer output; per row its slot's vector
        if (nfl_d_) { flush_y(m); nf_layer(li, m); }
        bdump(li, 1, m, rps);
    }
    flush_y(m);
    if (joined && R_ != initial_r) {
        CUDA_CHECK(cudaMemcpyAsync(initial_r, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
        std::swap(R_, R2_);
    }
    if (!p_.last()) {  // pipeline stage before the last: the rows go to the next stage
        CUDA_CHECK(cudaMemcpyAsync(pp_dout_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(Rsave_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    hc_read(mixer_, m, false);
    mrows_ = bmask_ ? bseg_d_ + kBsegMr : nullptr;  // [q4-grammar-batch] constrained segments' mask rows
    if (bsamp_) head_sample_b(m, otok_, nullptr, bvt_ + 1);  // ([pen-par] rows in parallel: row j + 1's input = the draft row j verifies)
    else {
        ban_rows_ = rslot_;  // [tool-choice-ban] (every row its slot's ban)
        head(m, otok_);
        ban_rows_ = nullptr;
    }
    mrows_ = nullptr;
}

// MTP block over m rows (verify rows: chain = false, rows of the trunk; chain: one row per segment from Rminb_)
void Worker::mtp_core_b(int m, bool chain, const int* toks, int* out, const int* rp, const int* rb, const int* rs, const int* srow,
                        int nsg) {
    const float* hsrc = chain ? Rminb_ : Rsave_;
    k_mtp_prep<<<dim3(m, HC + 1), 256, 0, st_>>>(embed_, toks, hsrc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
    gemv_w8_rows(mtp_fce_, mtp_en_, H, mtp_fe_, H, m, st_);
    for (int r0 = 0; r0 < m * HC; r0 += kMaxBatchRows)
        gemv_w8(mtp_fch_, mtp_hn_ + (size_t)r0 * H, H, mtp_fh_ + (size_t)r0 * H, H, std::min(kMaxBatchRows, m * HC - r0), st_);
    k_mtp_comb<<<m, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rm_);
    float* Rt = R_;
    float* Rt2 = R2_;
    R_ = Rm_;
    R2_ = Rm2_;
    hc_read(mtp_.hca, m, true);
    qsa_b(mtp_, LAYERS, m, rp, rb, rs, srow, nsg);
    hc_write(m);
    hc_read(mtp_.hcm, m, true);
    moe(mtp_, m);
    hc_write(m);
    flush_y(m);
    // the next chain step's hidden input (as mtp_core): this pass's MTP residual rows (pre), or with FLASH_MTP_CHAIN_B=main
    // the trunk rows the verify pass read (copied once, the chain passes keep them; [q35-rev-m2])
    if (!mtp_chain_main_b_) k_copy_rows_b<<<dim3(RW / 512, chain ? m : nsg), 512, 0, st_>>>(Rminb_, R_, chain ? nullptr : bacc_);
    else if (!chain) k_copy_rows_b<<<dim3(RW / 512, nsg), 512, 0, st_>>>(Rminb_, Rsave_, bacc_);
    hc_read(mtp_mixer_, m, false);
    R_ = Rt;
    R2_ = Rt2;
    head(m, out, true);
    KCHK("mtp_core_b");
}

void Worker::batch_body(int nseg, int k, int m) {
    // segments, accept limits and row starts ([q35-lookup]: [2 * MAXM .. 3 * MAXM]) in one copy
    CUDA_CHECK(cudaMemcpyAsync(bseg_d_, bseg_h_, (size_t)kBsegWords * 4, cudaMemcpyHostToDevice, st_));
    const int* srow = bseg_d_ + 2 * MAXM;
    CUDA_CHECK(cudaMemcpyAsync(kvrb_d_, kvrb_h_, slots_.size() * 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    k_bmeta<<<1, MAXM, 0, st_>>>(bseg_d_, nseg, srow, svp_, svt_, kvrb_d_, rpos_, rbase_, rslot_, bvt_, bpn_, rjb_, bseg_d_ + kBsegFo);
    if (!layer_here(PLE_LAYER)) {
        // pipeline stage without the n-gram embedding layer: no rows needed
    } else if (ngp_.flags) {  // staged rows (table not pinned): ids -> host -> rows
        NgramDev g = ngp_;
        g.phase = 1;
        k_ngram_b<<<m, 256, 0, st_>>>(bvt_, rslot_, rjb_, svh_, g, pler_);
        k_ngram_handoff<<<1, 32, 0, st_>>>(g, m * PLE_HEADS);
        g.phase = 2;
        k_ngram_b<<<m, 256, 0, st_>>>(bvt_, rslot_, rjb_, svh_, g, pler_);
    } else
    k_ngram_b<<<m, 256, 0, st_>>>(bvt_, rslot_, rjb_, svh_, ngp_, pler_);
    KCHK("batch meta");
    static const bool bdump = env_str("FLASH_BDUMP") != nullptr;
    const bool joined = sm86_row(m) && k == 0 && nseg == 1 && !steer_w_ && !nfl_d_ && !nfs_d_ && !cap_ && !dump_ && !bdump;
    trunk_b(m, bvt_, nseg, srow, joined);
    // pipeline stages before the last: their layers only; the last stage accepts, drafts and advances the per-slot
    // speculative state, which the driver copies to the other stages before their next step (spec_state_get / _set)
    if (!p_.last()) { KCHK("batch step (stage)"); return; }
    k_accept_b<<<1, 32, 0, st_>>>(bvt_, otok_, srow, nseg, bseg_d_, bseg_d_ + MAXM, svp_, svh_, bacc_, bem_, bseg_d_ + kBsegFo);
    if (bsamp_) pen_commit_b(spslot_, bseg_d_, nseg, bem_, MAXM + 2, svp_, st_);
    if (has_mtp_ && k > 0) {  // ([k0-batch-bug] F2: no drafts, no MTP block; k_next_b takes 0 drafts either way)
        mtp_core_b(m, false, otok_, motok_, rpos_, rbase_, rslot_, srow, nseg);
        k_draft0_b<<<1, 32, 0, st_>>>(motok_, bacc_, bdr_, nseg);
        for (int j = 1; j < k; j++) {
            k_bmeta_chain<<<1, 32, 0, st_>>>(bseg_d_, nseg, svp_, kvrb_d_, j, chpos_, chbase_);
            mtp_core_b(nseg, true, bdr_ + (size_t)(j - 1) * MAXM, bdr_ + (size_t)j * MAXM, chpos_, chbase_, bseg_d_, bseg_d_ + kBsegId, nseg);
        }
    }
    k_next_b<<<1, 32, 0, st_>>>(svt_, otok_, bacc_, bdr_, has_mtp_ ? k : 0, nseg, bseg_d_);
    if (blk_ && k > 0) {  // lookup drafts replace the MTP drafts of segments whose history repeats
        const size_t hs = (size_t)max_ctx_ + 64;
        k_hist_add_b<<<1, 32, 0, st_>>>(hdb_, hnb_, hs, bseg_d_, nseg, bem_);
        k_lk_scan_b<<<dim3((unsigned)((hs + 255) / 256), nseg), 256, 0, st_>>>(hdb_, hnb_, hs, bseg_d_, lkbb_);
        static const int cmin = env_int("FLASH_CORPUS_MIN", 12);
        const bool cuse = cd_ && lkc_ && ccap_ > 0;
        if (cuse) {
            const int cwin = (corpus_scan_ > 0 && corpus_scan_ < ccap_) ? corpus_scan_ : ccap_;
            const unsigned gx = (unsigned)std::max(1, std::min(1024, (cwin + 255) / 256));
            CUDA_CHECK(cudaMemsetAsync(lkc_, 0, (size_t)MAXM * 8, st_));
            k_lk_scan_c_b<<<dim3(gx, nseg), 256, 0, st_>>>(cd_, cn_d_, hdb_, hnb_, hs, bseg_d_, lkc_, corpus_scan_);
        }
        k_lk_pick_b<<<1, 32, 0, st_>>>(hdb_, hnb_, hs, bseg_d_, nseg, k, blk_min_, lkbb_, svt_, blkcnt_, nolk_d_, blk_hi_, blk_lmax_, bem_,
                                       cuse ? cd_ : nullptr, cuse ? lkc_ : nullptr, cmin, cuse ? blkccnt_ : nullptr);
        KCHK("batch lookup");
    }
    KCHK("batch step");
}

void Worker::set_bhist(int slot, const int* ids, int n) {
    if (!blk_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const size_t hs = (size_t)max_ctx_ + 64;
    n = std::min<int>(n, (int)hs);
    std::vector<int> hv;
    if (std::any_of(ids, ids + n, [](int t) { return t >= kImgToken; })) {  // image rows: <|image_pad|>
        hv.assign(ids, ids + n);
        for (int& t : hv) t = dev_tok(t);
        ids = hv.data();
    }
    CUDA_CHECK(cudaMemcpyAsync(hdb_ + (size_t)slot * hs, ids, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(hnb_ + slot, &n, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

static double bgap_now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void Worker::batch_launch(const int* slots, const int* bases, const int* lims, int nseg, int k, const int* rows, const int* fo) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    bgap_tl0_ = bgap_now();
    dpath_use(1);  // the batched steps' decode path (calibration), kept by the inner forwards
    struct InBatch { bool& f; explicit InBatch(bool& x) : f(x) { f = true; } ~InBatch() { f = false; } } in_batch(in_batch_);
    qe_wd_crumb(wdid_, dev_, "batch step (sequences, drafts)", nseg, k);
    CUDA_CHECK(cudaSetDevice(dev_));
    // [q35-lookup] rows per segment: k + 1, or the caller's (1 + lookup drafts, <= MAXP); at most MAXM in all
    int m = 0;
    bool ragged = false;
    for (int i = 0; i < nseg; i++) {
        const int r = rows ? rows[i] : k + 1;
        CHECK(r >= 1 && r <= MAXP, "flash batch: segment %d of %d rows", i, r);
        ragged |= r != k + 1;
        bsrow_h_[i] = m;
        m += r;
    }
    bsrow_h_[nseg] = m;
    for (int t = 0; t < m; t++) bseg_h_[kBsegFo + t] = fo ? fo[t] : -1;  // [forced-batch]
    CHECK(nseg >= 1 && nseg <= kMaxSlots && m <= MAXM && !qsa_a_ && dec_k_ && dec_split_ <= 8, "flash batch: %d segments, %d rows", nseg, m);
    // one segment per slot (k_bmeta / k_accept_b / the stash rows and the parallel sampler's counters assume it: pen_par
    // review L3)
    for (int i = 0; i < nseg; i++)
        for (int j = i + 1; j < nseg; j++) CHECK(slots[i] != slots[j], "flash batch: slot %d in two segments", slots[i]);
    for (int i = 0; i < nseg; i++) ss_claim(slots[i]);  // [qfn-bdec-lend] (no-op for slots with a conversation)
    for (int i = 0; i < nseg; i++) dfl_svm_.erase(slots[i]);  // [park-lossless] (the batched step drafts anew)
    sv_stash();
    if (dfl_) for (int i = 0; i < nseg; i++) dfl_svk_[slots[i]] = k;  // [q35-dfl-rev L5] (the batched MTP chain's drafts)
    if (bsave_) {  // [qfn-bdec4-ahead] launched ahead: every slot's speculative rows saved (restored if it is dropped)
        const size_t ns = slots_.size();
        if (!svt_bk_) {
            CUDA_CHECK(cudaMalloc(&svt_bk_, ns * (MAXM + 1) * 4));
            CUDA_CHECK(cudaMalloc(&svp_bk_, ns * 2 * 4));
            CUDA_CHECK(cudaMalloc(&svh_bk_, ns * 2 * 4));
        }
        CUDA_CHECK(cudaMemcpyAsync(spslot_ + cur_slot_, sp_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));  // (the bound slot's live one)
        CUDA_CHECK(cudaMemcpyAsync(sps_bk_, spslot_, ns * sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(svt_bk_, svt_, ns * (MAXM + 1) * 4, cudaMemcpyDeviceToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(svp_bk_, svp_, ns * 2 * 4, cudaMemcpyDeviceToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(svh_bk_, svh_, ns * 2 * 4, cudaMemcpyDeviceToDevice, st_));
    }
    ws_save();  // the bound slot's recurrent state back to its storage (the batch reads every slot's storage)
    for (int s = 0; s < (int)slots_.size(); s++) kvrb_h_[s] = bases[s] * p_.own;
    for (int i = 0; i < nseg; i++) { bseg_h_[i] = slots[i]; bseg_h_[MAXM + i] = lims ? lims[i] : k; }
    // [q4-grammar-batch] constrained segments: their planned drafts into their speculative rows (after sv_stash above,
    // which would overwrite them) and their mask rows into the pool at their head rows, before the step (stream order;
    // the caller's pinned buffers stay untouched until the step returned: constrained slots are never launched ahead)
    bmask_ = false;
    if (!bcon_.empty()) {
        for (int t = 0; t < m; t++) bseg_h_[kBsegMr + t] = 0;
        for (const BCon& c : bcon_) {
            CHECK(c.r0 >= 0 && c.nm >= 1 && c.r0 + c.nm <= m && c.nd >= 0 && c.nd <= MAXM && c.nm <= MASK_ROWS,
                  "flash batch: constrained segment rows %d + %d of %d", c.r0, c.nm, m);
            if (c.nd > 0) CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)c.slot * (MAXM + 1) + 1, c.dr, (size_t)c.nd * 4, cudaMemcpyHostToDevice, st_));
            if (!p_.last()) continue;
            CUDA_CHECK(cudaMemcpyAsync(mpool_d_ + (size_t)c.r0 * MASK_WORDS, c.mh, (size_t)c.nm * MASK_WORDS * 4, cudaMemcpyHostToDevice, st_));
            for (int t = 0; t < c.nm; t++) bseg_h_[kBsegMr + c.r0 + t] = 1;
            bmask_ = true;
        }
        bcon_.clear();
    }
    bgap_te0_ = bgap_now();
    // [qfn-bdec5-admit] FLASH_EC_LATE (default 1; 0: in ec_tick): the expert-cache admissions (candidate scan, victims,
    // the copies) after the graph launch; the landed copies' table switch stays before it. The admitted groups' copies
    // then start after this step instead of beside it (cached groups only: the results do not change)
    static const bool ec_late = env_int("FLASH_EC_LATE", 1) != 0;
    ec_tick(0, 0, !ec_late);
    bgap_te1_ = bgap_now();
    bnseg_ = nseg;
    brps_ = k + 1;
    bragged_ = ragged;
    bslots_.assign(slots, slots + nseg);
    // grammar masks: a constrained slot steps alone; its batch of one applies the mask rows (upload_mask, one per row
    // of the segment) in the head of the last stage (mode B: pipeline stages run batched steps only). Otherwise the
    // bound slot's mask belongs to its single steps.
    const bool con0 = con_;
    con_ = !bmask_ && nseg == 1 && p_.last() && slots[0] < (int)con_slot_.size() && con_slot_[slots[0]] != 0;
    CHECK(!con_ || m <= MASK_ROWS, "flash batch: a constrained step of %d rows (mask rows %d)", m, MASK_ROWS);
    float* const lp0 = lp_h_;
    lp_h_ = con_ ? lp_of(slots[0]) : nullptr;
    // [q4-logprobs-batch] a logprobs slot in the batch (captured, not constrained): every row reduced on the device
    lpb_ = false;
    if (p_.last() && lpc_d_)
        for (int i = 0; i < nseg; i++) lpb_ |= lp_slot_.at(slots[i]) && !con_slot_.at(slots[i]);
    // per-slot sampling: the bound slot's live parameters (counter) back to its row first, reloaded after the step
    bsamp_ = false;
    for (int i = 0; i < nseg; i++) bsamp_ |= sson_.at(slots[i]) != 0;
    if (bsamp_) CUDA_CHECK(cudaMemcpyAsync(spslot_ + cur_slot_, sp_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    // (the rows' layout is read from device tables: one graph per total row count; m = nseg * (k + 1) is the old key)
    const long long key = ((long long)lpb_ << 43) | ((long long)bmask_ << 42) | ((long long)con_ << 40) | ((long long)(ragged ? m : 0) << 24) | ((long long)nseg << 16) |
                          ((long long)k << 1) | (bsamp_ ? 1 : 0);
    if (!ev0_) { CUDA_CHECK(cudaEventCreate(&ev0_)); CUDA_CHECK(cudaEventCreate(&ev1_)); }
    CUDA_CHECK(cudaEventRecord(ev0_, st_));
    bgap_tg_ = bgap_now();
    pp_in_rows(pp_din_, m);  // pipeline stage after the first: the previous stage's rows (outside the graph)
    // one graph per shape (not LRU-capped like the prefill caches: few shapes); eager the first time (lazy library
    // allocations); an instantiate OOM drops every cached graph and retries, else the step runs eagerly
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    auto it = bgraphs_.find(key);
    if (lp_on()) {  // logprobs: eager (the copy's host buffer is per slot, this graph is not)
        batch_body(nseg, k, m);
    } else if (!graphs || dump_ || env_str("FLASH_BDUMP") || it == bgraphs_.end()) {
        if (graphs) bgraphs_[key] = nullptr;
        batch_body(nseg, k, m);
    } else {
        bool ran = false;
        if (!it->second) {
            if (graph_skip() || graph_refused(&it->second)) {  // after a failed retry (out of memory): no capture for a while; a too-big shape
                batch_body(nseg, k, m);
                ran = true;
            } else {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
                batch_body(nseg, k, m);
                CUDA_CHECK(cudaStreamEndCapture(st_, &g));
                // OOM: every cached graph of the card is dropped and the instantiate retried (kv_seq.cu)
                if (!inst_graph(&it->second, g, "batch")) {
                    batch_body(nseg, k, m);  // the captured work never ran
                    ran = true;
                }
                CUDA_CHECK(cudaGraphDestroy(g));
            }
        }
        if (!ran && !(it->second && launch_graph(it->second))) batch_body(nseg, k, m);
    }
    bgap_tla_ = bgap_now();
    // [q4-stop-ahead] the speculative rows after this step (the next step's verify drafts) to the host, in stream order
    // (outside the graph; read after batch_finish's sync, before anything is launched ahead)
    bwatch_last_ = bwatch_ && p_.last() && drh_;
    if (bwatch_last_) CUDA_CHECK(cudaMemcpyAsync(drh_, svt_, slots_.size() * (MAXM + 1) * 4, cudaMemcpyDeviceToHost, st_));
    bwatch_ = false;
    // [q4-logprobs-batch] the rows' reduction (small) to the host the same way
    lpb_last_ = lpb_;
    if (lpb_) {
        CUDA_CHECK(cudaMemcpyAsync(lpc_h_, lpc_d_, (size_t)m * LP_K * 2 * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(lps_h_, lps_d_, (size_t)m * LP_PARTS * 2 * 8, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(lpx_h_, lpx_d_, (size_t)m * LP_K * 4, cudaMemcpyDeviceToHost, st_));
    }
    lpb_ = false;
    if (ec_late) ec_admit_late();
    pp_out_rows(pp_dout_, m);  // pipeline stage before the last: this stage's rows for the next one
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    if (bsamp_) CUDA_CHECK(cudaMemcpyAsync(sp_, spslot_ + cur_slot_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    con_ = con0;
    bmask_ = false;
    lp_h_ = lp0;
    CUDA_CHECK(cudaEventRecord(ev1_, st_));
}

// pipeline stages: the per-slot speculative state rows (next verify tokens [MAXM + 1], {pos, commit}, the committed
// token pair of the n-gram rows) and the host's position / pending-commit counts, SPEC_ROW ints per slot. The last stage
// advances them in its batched step; the driver copies them to the other stages before their next step of the group.
void Worker::spec_state_get(const int* slots, int n, int* buf) {
    CUDA_CHECK(cudaSetDevice(dev_));
    sv_stash();  // a live single-sequence state into its stash row first
    // the three per-slot arrays whole (a few KB) in three copies on the stream, then the rows on the host
    const size_t ns = slots_.size();
    if (!spec_h_) CUDA_CHECK(cudaHostAlloc((void**)&spec_h_, ns * (MAXM + 5) * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaMemcpyAsync(spec_h_, svt_, ns * (MAXM + 1) * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(spec_h_ + ns * (MAXM + 1), svp_, ns * 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(spec_h_ + ns * (MAXM + 3), svh_, ns * 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (int i = 0; i < n; i++) {
        const int s = slots[i];
        int* r = buf + (size_t)i * SPEC_ROW;
        memcpy(r, spec_h_ + (size_t)s * (MAXM + 1), (MAXM + 1) * 4);
        memcpy(r + MAXM + 1, spec_h_ + ns * (MAXM + 1) + 2 * s, 8);
        memcpy(r + MAXM + 3, spec_h_ + ns * (MAXM + 3) + 2 * s, 8);
        r[MAXM + 5] = svpos_[s];
        r[MAXM + 6] = slot_prev_m(s);
    }
}
void Worker::spec_state_set(const int* slots, int n, const int* buf) {
    CUDA_CHECK(cudaSetDevice(dev_));
    sv_stash();  // (otherwise a later stash of the live state would overwrite the rows set here)
    for (int i = 0; i < n; i++) {
        const int s = slots[i];
        const int* r = buf + (size_t)i * SPEC_ROW;
        CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)s * (MAXM + 1), r, (MAXM + 1) * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(svp_ + 2 * s, r + MAXM + 1, 8, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(svh_ + 2 * s, r + MAXM + 3, 8, cudaMemcpyHostToDevice, st_));
        svpos_[s] = r[MAXM + 5];
        set_slot_prev_m(s, r[MAXM + 6]);
        if (dfl_) dfl_svk_.erase(s);  // ([q35-dfl-rev L5] count unknown: the MTP k)
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (pageable sources: the copies are done before buf is reused)
}

void Worker::set_slot_drafts(int slot, const int* d, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    sv_stash();
    n = std::max(0, std::min(n, MAXM));
    if (dfl_) dfl_svk_[slot] = n;  // [q35-dfl-rev L5]
    if (n > 0) CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)slot * (MAXM + 1) + 1, d, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (the caller's buffer)
}

void Worker::batch_discard() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    nf_check("dropped batch step", 0);  // its rows' guard flags belong to its slots, not to the next launch
    bgap_prev_ = false;  // (FLASH_BGAP: no gap sample across a dropped step)
}
void Worker::slot_spec_reset(int s, int last_tok, int k, int pos, int h1, int h0, bool keep_commit) {
    CUDA_CHECK(cudaSetDevice(dev_));
    sv_stash();  // (a later stash of a live state would overwrite the rows set here)
    std::vector<int> v(MAXM + 1, last_tok);
    v.resize(std::min(MAXM + 1, k + 1));
    const int pp[2] = {pos, keep_commit ? slot_prev_m(s) : 0};  // ([k0-batch-bug] k = 0: the host's pending commit rows)
    const int hh[2] = {dev_tok(h0), dev_tok(h1)};
    CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)s * (MAXM + 1), v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(svp_ + 2 * s, pp, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(svh_ + 2 * s, hh, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (pageable sources)
    svpos_.at(s) = pos;
    if (!keep_commit) set_slot_prev_m(s, 0);
}

__global__ void k_spec_rows_k0(const int* __restrict__ r, int n, int* __restrict__ svt, int* __restrict__ svp, int* __restrict__ svh) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int* x = r + i * 6;  // {slot, token, pos, commit, dev h0, dev h1}
    const int s = x[0];
    svt[(size_t)s * (MAXM + 1)] = x[1];
    svp[2 * s] = x[2];
    svp[2 * s + 1] = x[3];
    svh[2 * s] = x[4];
    svh[2 * s + 1] = x[5];
}
void Worker::slots_spec_reset_k0(const int* rows, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(n >= 1 && n <= MAXM, "slots_spec_reset_k0 n %d", n);
    sv_stash();  // (a later stash of a live state would overwrite the rows set here)
    if (!k0rows_d_) {
        k0rows_d_ = (int*)dalloc((size_t)MAXM * 6 * 4);
        CUDA_CHECK(cudaMallocHost(&k0rows_h_, (size_t)MAXM * 6 * 4));
        CUDA_CHECK(cudaEventCreateWithFlags(&k0rows_ev_, cudaEventDisableTiming));
    } else CUDA_CHECK(cudaEventSynchronize(k0rows_ev_));  // (the previous step's copy: long done, a step finished since)
    int* v = k0rows_h_;
    for (int i = 0; i < n; i++) {
        const int* x = rows + i * 5;
        const int s = x[0];
        v[i * 6 + 0] = s; v[i * 6 + 1] = x[1]; v[i * 6 + 2] = x[2]; v[i * 6 + 3] = slot_prev_m(s);
        v[i * 6 + 4] = dev_tok(x[4]); v[i * 6 + 5] = dev_tok(x[3]);
        svpos_.at(s) = x[2];
    }
    // (stream order puts the copy and the kernel before this card's batched step)
    CUDA_CHECK(cudaMemcpyAsync(k0rows_d_, v, (size_t)n * 6 * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaEventRecord(k0rows_ev_, st_));
    k_spec_rows_k0<<<1, 32, 0, st_>>>(k0rows_d_, n, svt_, svp_, svh_);
    KCHK("k0 rows");
}

void Worker::slot_spec_restore(int s) {
    CUDA_CHECK(cudaSetDevice(dev_));
    sv_stash();
    CHECK(svt_bk_, "flash: batched drop without saved rows");
    CUDA_CHECK(cudaMemcpyAsync(svt_ + (size_t)s * (MAXM + 1), svt_bk_ + (size_t)s * (MAXM + 1), (MAXM + 1) * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(svp_ + 2 * s, svp_bk_ + 2 * s, 4, cudaMemcpyDeviceToDevice, st_));  // the position
    CUDA_CHECK(cudaMemsetAsync(svp_ + 2 * s + 1, 0, 4, st_));  // nothing pending to commit
    CUDA_CHECK(cudaMemcpyAsync(svh_ + 2 * s, svh_bk_ + 2 * s, 8, cudaMemcpyDeviceToDevice, st_));
    {  // [park-lossless] the sampling counter the dropped step advanced
        const size_t o = offsetof(SampleParams, counter);
        CUDA_CHECK(cudaMemcpyAsync((char*)(spslot_ + s) + o, (const char*)(sps_bk_ + s) + o, 8, cudaMemcpyDeviceToDevice, st_));
        if (s == cur_slot_) CUDA_CHECK(cudaMemcpyAsync((char*)sp_ + o, (const char*)(sps_bk_ + s) + o, 8, cudaMemcpyDeviceToDevice, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    set_slot_prev_m(s, 0);
}

void Worker::batch_finish(int* out, int* cnt) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double tfin = bgap_now();
    CUDA_CHECK(cudaGetLastError());
    {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0_, ev1_));
        bgpu_last_ = ms;
        bsteps_++;
        static const bool bgap = env_int("FLASH_BGAP", 0);  // (diagnostic) GPU idle between consecutive batched steps
        if (bgap) {
            if (!ev1p_) CUDA_CHECK(cudaEventCreate(&ev1p_));
            if (bgap_prev_) {
                float gap;
                CUDA_CHECK(cudaEventElapsedTime(&gap, ev1p_, ev0_));
                bgap_sum_ += gap; bgpu_sum_ += ms; bgap_n_++;
                bgap_hpre_ += bgap_tl0_ - bgap_tfin_;  // previous finish -> this launch's entry (caller, qe_step_batch)
                bgap_hin_ += bgap_tg_ - bgap_tl0_;     // launch entry -> graph launch (claims, stash, ec_tick, uploads)
                bgap_hec_ += bgap_te1_ - bgap_te0_;    // of which ec_tick
                bgap_hla_ += bgap_tla_ - bgap_tg_;     // the graph launch call
                if (bgap_n_ % 50 == 0 && p_.rank == 0)
                    fprintf(stderr, "[bgap] card %d: %d steps, GPU %.3f ms/step, GPU idle before the step %.3f ms; host: "
                            "finish -> launch %.3f ms, launch -> graph %.3f ms (ec_tick %.3f), graph launch call %.3f ms\n", p_.rank, bgap_n_,
                            bgpu_sum_ / bgap_n_, bgap_sum_ / bgap_n_, bgap_hpre_ / bgap_n_ / 1e3, bgap_hin_ / bgap_n_ / 1e3,
                            bgap_hec_ / bgap_n_ / 1e3, bgap_hla_ / bgap_n_ / 1e3);
            }
            bgap_tfin_ = tfin;
            std::swap(ev1_, ev1p_);  // ev1p_: this step's end
            bgap_prev_ = true;
        }
    }
    if (!p_.last()) return;  // pipeline stage before the last: no tokens here (the state comes from spec_state_set)
    for (int i = 0; i < bnseg_; i++) {
        const int* e = bem_h_ + i * (MAXM + 2);
        blk_got_[i] = blk_ && batch_rps() > 1 ? e[MAXM + 1] : 0;  // [q35-lookup] long lookup drafts found for the segment's next step ([q4int2-review M6]: k = 0 never wrote it)
        cnt[i] = e[0];
        for (int j = 0; j < e[0]; j++) out[i * 64 + j] = e[1 + j];
        svpos_[bslots_[i]] += e[0];
        set_slot_prev_m(bslots_[i], e[0]);
        // [q4-logprobs-batch] a logprobs slot's rows (emitted token j: row j of its segment) kept for lp_top
        const int s = bslots_[i];
        if (lpb_last_ && lp_slot_[s] && !con_slot_[s]) {
            const int r0 = bsrow_h_[i], nr = std::min(e[0], bsrow_h_[i + 1] - r0);
            lpst_c_[s].assign(lpc_h_ + (size_t)r0 * LP_K * 2, lpc_h_ + (size_t)(r0 + nr) * LP_K * 2);
            lpst_s_[s].assign(lps_h_ + (size_t)r0 * LP_PARTS * 2, lps_h_ + (size_t)(r0 + nr) * LP_PARTS * 2);
            lpst_x_[s].assign(lpx_h_ + (size_t)r0 * LP_K, lpx_h_ + (size_t)(r0 + nr) * LP_K);
            lpst_n_[s] = nr;
            if (lpdbg_d_ && lp_host_[s])  // (FLASH_LP_CHECK: the same rows in full, debug)
                CUDA_CHECK(cudaMemcpy(lp_host_[s], lpdbg_d_ + (size_t)r0 * (p_.voc1 - p_.voc0),
                                      (size_t)std::min(nr, (int)MASK_ROWS) * (p_.voc1 - p_.voc0) * 4, cudaMemcpyDeviceToHost));
        }
    }
    lpb_last_ = false;
    nf_check("batch step", 0);
    static const bool js = env_int("FLASH_JOBSTAT", 0);
    if (js && bsteps_ % 50 == 0) {  // mean expert-group jobs per MoE call on this card, by row count
        unsigned long long st[MAXM + 1][2];
        CUDA_CHECK(cudaMemcpyFromSymbol(st, g_jobstat, sizeof st));
        std::string o;
        for (int i = 0; i <= MAXM; i++)
            if (st[i][1]) o += " m" + std::to_string(i) + ":" + std::to_string(st[i][0] / st[i][1]) + "x" + std::to_string(st[i][1]);
        const EcStats& es = ec_stats();  // (this card's expert-cache misses per decode launch since the start)
        fprintf(stderr, "[jobstat] card %d:%s; misses/launch %.1f, cold reads/launch %.1f, resident %d / %d slots; state blocks "
                "taken back %lld (%lld cached groups dropped)\n", p_.rank, o.c_str(),
                es.dec_steps ? (double)es.dec_miss / es.dec_steps : 0.0, es.dec_steps ? (double)es.dec_touch / es.dec_steps : 0.0,
                es.resident, es.live_slots, ss_claims_, ss_evicted_);
        if (!ec_lmiss_.empty() && es.dec_steps) {
            std::string lm;
            for (long long v : ec_lmiss_) lm += " " + std::to_string((int)std::lround((double)v / es.dec_steps));
            fprintf(stderr, "[jobstat] card %d misses per layer per launch:%s\n", p_.rank, lm.c_str());
        }
    }
}

}  // namespace flash
