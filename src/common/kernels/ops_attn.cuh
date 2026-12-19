// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): embedding, norm, RoPE, attention kernels. Lines 14-697 of ops.cu before the shared-kernels split.
// Holds: the anonymous namespace opens here; embed, rmsnorm, rope tables, attn_prep, attn_split, attn_stats, attn_combine kernels.
// Piece of ops.cu, included there first, at file scope; not a standalone file.
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum across the block; all threads get the result. blockDim.x must be a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = lane < (blockDim.x >> 5) ? sh[lane] : 0.f;
        x = warp_sum(x);
        if (lane == 0) total = x;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// ---------------------------------------------------------------------------------------

__device__ const bf16* g_img_table = nullptr;

__global__ void embed_kernel(const bf16* __restrict__ table, const int* __restrict__ tokens,
                             int hidden, float* __restrict__ resid) { QE_IDLE_PROBE_SITE;
    const int mi = blockIdx.x, tok = tokens[mi];
    const bf16* src = tok >= kImgToken ? g_img_table + (size_t)(tok - kImgToken) * hidden
                                       : table + (size_t)tok * hidden;
    const uint4* row = reinterpret_cast<const uint4*>(src);
    float4* o = reinterpret_cast<float4*>(resid + (size_t)mi * hidden);
    for (int i = threadIdx.x; i < hidden / 8; i += blockDim.x) {  // 16-byte reads (host memory)
        const uint4 v = row[i];
        const bf16* e = reinterpret_cast<const bf16*>(&v);
        o[2 * i] = make_float4(__bfloat162float(e[0]), __bfloat162float(e[1]),
                               __bfloat162float(e[2]), __bfloat162float(e[3]));
        o[2 * i + 1] = make_float4(__bfloat162float(e[4]), __bfloat162float(e[5]),
                                   __bfloat162float(e[6]), __bfloat162float(e[7]));
    }
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const bf16* __restrict__ w, int n,
                               float eps, bf16* __restrict__ out, __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    const float* xr = x + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * r * (1.f + __bfloat162float(w[i]));
        out[(size_t)blockIdx.x * n + i] = __float2bfloat16(v);
        if (xh) store_xh(xh + (size_t)blockIdx.x * n, i, v);
    }
}

// grid (m, nq + 2*nkv), block 256 (one thread per head dim)
// inv_freq: [32] inverse frequencies (YaRN-blended when on) + [32] the factor on the rotary dims of q (YaRN mscale^2).
// RoPE angle of cache index p for rotary frequency fi: p + rdelta (text after images) unless p
// falls in the multimodal rows of the prompt chunk (rpos3), interleaved M-RoPE sections 11/11/10:
// frequency fi uses the h position if fi % 3 == 1 (fi < 33), w if fi % 3 == 2 (fi < 30), else t
__device__ __forceinline__ float rope_angle(const SeqView& v, int p, int fi, const float* __restrict__ inv_freq) {
    int rp = p + (v.rdelta ? *v.rdelta : 0);
    if (v.rpos3) {
        const int r = p - v.rpos3[1];
        if (r >= 0 && r < v.rpos3[0]) {
            const int ax = fi % 3 == 1 ? 1 : (fi % 3 == 2 && fi < 30 ? 2 : 0);
            rp = v.rpos3[2 + 3 * r + ax];
        }
    }
    return (float)rp * inv_freq[fi];  // fp32 like HF, trig in double
}

__device__ __forceinline__ void rope_table_dev(const SeqView& v, const int* __restrict__ pos, int row0,
                                               const float* __restrict__ inv_freq, double2* __restrict__ tab) {
    const int mi = blockIdx.x, fi = threadIdx.x;
    const float ang = rope_angle(v, pos[0] + mi, fi, inv_freq);
    tab[(size_t)(row0 + mi) * 32 + fi] = make_double2(cos((double)ang), sin((double)ang));
}

__global__ void rope_table_kernel(const AttnShape s, const int* __restrict__ pos, const float* __restrict__ inv_freq,
                                  double2* __restrict__ tab) { QE_IDLE_PROBE_SITE;
    rope_table_dev(seq_view(s), pos, s.xrow0, inv_freq, tab);
}

__global__ void rope_table_seg_kernel(const AttnSegs g, const float* __restrict__ inv_freq,
                                      double2* __restrict__ tab) { QE_IDLE_PROBE_SITE;
    const AttnSeg& c = g.c[blockIdx.y];
    if ((int)blockIdx.x >= c.m) return;
    rope_table_dev(seq_view(c), c.pos, seg_row0(g, blockIdx.y), inv_freq, tab);
}


// QE_KVQ_EMU: quantise-dequantise one 256-wide K or V row (one value per thread, all 256 threads of the block call
// it). Optional randomised Hadamard rotation (sign flip + FWHT / 16) before the group quantiser, rotated back after,
// so the bf16 cache holds what a rotated 4-bit cache would give to the attention (dot products are invariant).
// Group scales are rounded to fp16 as a real cache would store them. Quality gate only.
__device__ __constant__ float kNf4[16] = {-1.f, -0.6961928f, -0.5250731f, -0.3949175f, -0.2844414f, -0.1847734f,
                                          -0.0910500f, 0.f, 0.0795803f, 0.1609302f, 0.2461123f, 0.3379152f,
                                          0.4407098f, 0.5626170f, 0.7229568f, 1.f};
__device__ __forceinline__ float kvq_sign(int d) { return ((0x9E3779B9u * (unsigned)(d + 1)) >> 31) ? -1.f : 1.f; }
__device__ void kvq_fwht(float* h, int d) {
    for (int len = 1; len < 256; len <<= 1) {
        __syncthreads();
        const float a = h[d], b = h[d ^ len];
        __syncthreads();
        h[d] = (d & len) ? b - a : a + b;
    }
    __syncthreads();
}
__device__ float kvq_fake(float x, int d, int bits, int emu, float scale) {
    if (bits == 0) return x;
    if (bits == 8) {
        if (!(scale > 0.f)) return x;  // (no calibrated scale: leave it)
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(x / scale, __NV_SATFINITE, __NV_E4M3);
        return __half2float(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)) * scale;
    }
    __shared__ float h[256];
    const int g = 1 << min((emu >> 8) & 15, 8), rot = (emu >> 12) & 1, mode = (emu >> 13) & 7;
    if (rot) {
        __syncthreads();
        h[d] = x * kvq_sign(d);
        kvq_fwht(h, d);
        x = h[d] * 0.0625f;
    }
    __syncthreads();
    h[d] = x;
    __syncthreads();
    const int g0 = d & ~(g - 1);
    float mx = -FLT_MAX, mn = FLT_MAX;
    for (int i = 0; i < g; i++) {
        mx = fmaxf(mx, h[g0 + i]);
        mn = fminf(mn, h[g0 + i]);
    }
    const float am = fmaxf(mx, -mn);
    float y;
    if (mode == 1) {
        const float s = __half2float(__float2half((mx - mn) / 15.f)), z = __half2float(__float2half(mn));
        y = s > 0.f ? fminf(fmaxf(rintf((x - z) / s), 0.f), 15.f) * s + z : z;
    } else if (mode == 2) {
        const float s = __half2float(__float2half(am));
        const float t = s > 0.f ? x / s : 0.f;
        int bi = 0;
        float bd = FLT_MAX;
        for (int i = 0; i < 16; i++) {
            const float e = fabsf(t - kNf4[i]);
            if (e < bd) { bd = e; bi = i; }
        }
        y = kNf4[bi] * s;
    } else if (mode == 4) {  // half-offset 16 levels, clip ratio with the least group error (1, 0.9, 0.8, 0.7)
        __shared__ float er[256];
        float best = 0.f, be = FLT_MAX;
        for (int c = 0; c < 4; c++) {
            const float s = __half2float(__float2half(am * (1.f - 0.1f * c) / 7.5f));
            const float yy = s > 0.f ? (fminf(fmaxf(floorf(x / s), -8.f), 7.f) + 0.5f) * s : 0.f;
            __syncthreads();
            er[d] = (yy - x) * (yy - x);
            __syncthreads();
            float e = 0.f;
            for (int i = 0; i < g; i++) e += er[g0 + i];
            if (e < be) { be = e; best = yy; }
        }
        y = best;
    } else if (mode == 3) {
        const float s = __half2float(__float2half(am / 7.5f));
        y = s > 0.f ? (fminf(fmaxf(floorf(x / s), -8.f), 7.f) + 0.5f) * s : 0.f;
    } else {
        const float s = __half2float(__float2half(am / 7.f));
        y = s > 0.f ? fminf(fmaxf(rintf(x / s), -7.f), 7.f) * s : 0.f;
    }
    if (rot) {
        __syncthreads();
        h[d] = y;
        kvq_fwht(h, d);
        y = h[d] * 0.0625f * kvq_sign(d);
    }
    return y;
}


// 4-bit KV write (AttnShape::kv4): rotate the row (randomised Hadamard, the same signs as kvq_fake), quantise it in
// groups of 32 dims (one warp: absmax over the warp, fp16 scale), pack the nibbles and the scale into the row.
// K rows: each 4-dim unit u = dims 4u..4u+3 is 2 bytes {n(4u) | n(4u+2) << 4, n(4u+1) | n(4u+3) << 4} (the decode
// kernel's K fragment takes dims (4t, 4t+1) and (4t+2, 4t+3) of a 16-dim chunk); V rows: byte i = n(2i) | n(2i+1) << 4.
// All 256 threads of the block call it.
__device__ float kv4_rotate(float x, int d) {
    __shared__ float h[256];
    __syncthreads();
    h[d] = x * kvq_sign(d);
    kvq_fwht(h, d);
    return h[d] * 0.0625f;
}
__device__ float kv4_unrotate(float x, int d) {
    __shared__ float h[256];
    __syncthreads();
    h[d] = x;
    kvq_fwht(h, d);
    return h[d] * 0.0625f * kvq_sign(d);
}
__device__ void kv4_store(float x, int d, uint8_t* __restrict__ row, bool krow) {
    // kv4_27b L7: a non-finite input would reach every dim through the rotation and zero the whole row (no scale
    // candidate has a finite error): it counts as 0 (NaN and +-inf alike: a clamp to a large value would dominate the
    // rotated row, rel136 review L1); finite inputs are unchanged (the default numbers stay)
    if (!isfinite(x)) x = 0.f;
    x = kv4_rotate(x, d);
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    // 16 levels at half offsets, (n - 7.5) x scale; the scale is the one of absmax x {1, 0.9, 0.8, 0.7} / 7.5 with the
    // least squared error over the group (KL 3.9e-3 vs 4.9e-3 for absmax alone)
    __half sh = __float2half(0.f);
    float be = FLT_MAX;
    int n = 8;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const __half hc = __float2half(fminf(am * (1.f - 0.1f * c) / 7.5f, 65504.f));  // (saturating: no inf scale)
        const float sc = __half2float(hc);
        const int nc = sc > 0.f ? (int)fminf(fmaxf(floorf(x / sc), -8.f), 7.f) + 8 : 8;
        const float e = ((float)nc - 7.5f) * sc - x;
        float er = e * e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) er += __shfl_xor_sync(0xffffffffu, er, o);
        if (er < be) { be = er; sh = hc; n = nc; }
    }
    const int lane = d & 31;
    if (krow) {
        const int hi = __shfl_down_sync(0xffffffffu, n, 2);
        if ((d & 3) < 2) row[(d >> 2) * 2 + (d & 1)] = (uint8_t)(n | (hi << 4));
    } else {
        const int hi = __shfl_down_sync(0xffffffffu, n, 1);
        if (!(d & 1)) row[d >> 1] = (uint8_t)(n | (hi << 4));
    }
    if (lane == 0) reinterpret_cast<__half*>(row + 128)[d >> 5] = sh;
}

__device__ __forceinline__ void attn_prep_dev(const float* __restrict__ proj, int ld, const AttnShape& s,
                                              const SeqView& sv,
                                              const bf16* __restrict__ qn_w, const bf16* __restrict__ kn_w,
                                              float eps, const float* __restrict__ inv_freq,
                                              const int* __restrict__ pos, bf16* __restrict__ q_out,
                                              void* __restrict__ kc, void* __restrict__ vc, int row0) {
    __shared__ float xs[256];
    const int mi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int p = pos[0] + mi;
    // [q27-sib] a leaf row's RoPE position is its tree position (its K / V stays at slot p)
    const int prope = (s.sib && s.sib[0] && mi >= 5) ? p - 4 : p;
    const float* row = proj + (size_t)mi * ld;
    const bool is_q = h < s.nq, is_k = !is_q && h < s.nq + s.nkv;
    if (!is_q && !is_k) {  // v: straight copy into the cache (kv-pos-split: owned positions only)
        const int j = h - s.nq - s.nkv;
        const PosMap pm = s.kv_pm[j];
        if (!pm_owned(pm, p)) return;
        float v = row[s.nq * 512 + s.nkv * 256 + j * 256 + d];
        if (s.kvemu && p >= s.kvsink) v = kvq_fake(v, d, (s.kvemu >> 4) & 15, s.kvemu, s.vs);
        if (s.kv4) {
            const size_t r4 = head_rows(s, j, sv.max_t) + (pm_rank(pm, p) - pm_rank(pm, sv.split));
            kv4_store(v, d, (uint8_t*)vc + r4 * kKv4Row, false);
            return;
        }
        const size_t idx = (head_rows(s, j, sv.max_t) + (pm_rank(pm, p) - pm_rank(pm, sv.split))) * 256 + d;
        if (s.fp8)
            ((__nv_fp8_storage_t*)vc)[idx] = __nv_cvt_float_to_fp8(v / s.vs, __NV_SATFINITE, __NV_E4M3);
        else
            ((bf16*)vc)[idx] = __float2bfloat16(v);
        return;
    }
    const int j = is_q ? h : h - s.nq;
    if (!is_q && !pm_owned(s.kv_pm[j], p)) return;  // this key lives on the peer
    const float x = is_q ? row[j * 512 + d] : row[s.nq * 512 + j * 256 + d];
    const float r = rsqrtf(block_sum(x * x) / 256.f + eps);
    const float xn = x * r * (1.f + __bfloat162float(is_q ? qn_w[d] : kn_w[d]));
    xs[d] = xn;
    __syncthreads();
    float y = xn;
    if (d < 64) {
        // rotate_half over the 64 rotary dims; angle in fp32 like HF, trig in double (from the
        // step's table when given: the same values, computed once per row instead of per head)
        const int fi = d & 31;
        double c, sn;
        if (s.rtab) {
            const double2 t = s.rtab[(size_t)(row0 + mi) * 32 + fi];
            c = t.x;
            sn = t.y;
        } else {
            const float ang = rope_angle(sv, prope, fi, inv_freq);
            c = cos((double)ang);
            sn = sin((double)ang);
        }
        // YaRN: the rotary dims of q carry the squared attention factor (inv_freq[32], 1 native: exact); K stays at
        // the range its fp8 scale was calibrated for
        const double qf = is_q ? (double)inv_freq[32] : 1.0;
        y = d < 32 ? (float)((xn * c - xs[d + 32] * sn) * qf) : (float)((xn * c + xs[d - 32] * sn) * qf);
    }
    if (is_q) {
        if (s.kv4) y = kv4_rotate(y, d);  // q.k = (Rq).(Rk)
        q_out[((size_t)mi * s.nq + j) * 256 + d] = __float2bfloat16(y);
        return;
    }
    const PosMap pm = s.kv_pm[j];
    const size_t idx = (head_rows(s, j, sv.max_t) + (pm_rank(pm, p) - pm_rank(pm, sv.split))) * 256 + d;
    if (s.kvemu && p >= s.kvsink) y = kvq_fake(y, d, s.kvemu & 15, s.kvemu, s.ks);
    if (s.kv4) {
        kv4_store(y, d, (uint8_t*)kc + (idx / 256) * kKv4Row, true);
        return;
    }
    if (s.fp8)
        ((__nv_fp8_storage_t*)kc)[idx] = __nv_cvt_float_to_fp8(y / s.ks, __NV_SATFINITE, __NV_E4M3);
    else
        ((bf16*)kc)[idx] = __float2bfloat16(y);
}

__global__ void attn_prep_kernel(const float* __restrict__ proj, int ld, const AttnShape s,
                                 const bf16* __restrict__ qn_w, const bf16* __restrict__ kn_w,
                                 float eps, const float* __restrict__ inv_freq,
                                 const int* __restrict__ pos, bf16* __restrict__ q_out,
                                 void* __restrict__ kc, void* __restrict__ vc) { QE_IDLE_PROBE_SITE;
    attn_prep_dev(proj, ld, s, seq_view(s), qn_w, kn_w, eps, inv_freq, pos, q_out, kc, vc, s.xrow0);
}

__global__ void attn_prep_seg_kernel(const AttnSegs g, int ld, const AttnShape s, const bf16* __restrict__ qn_w,
                                     const bf16* __restrict__ kn_w, float eps,
                                     const float* __restrict__ inv_freq) { QE_IDLE_PROBE_SITE;
    const AttnSeg& c = g.c[blockIdx.z];
    if ((int)blockIdx.x >= c.m) return;
    attn_prep_dev(c.proj, ld, s, seq_view(c), qn_w, kn_w, eps, inv_freq, c.pos, c.q, c.kc, c.vc, seg_row0(g, blockIdx.z));
}

// Flash-decoding split. grid (nkv, kAttnSplits), block 256.
// Group g = local_head_in_kv_group * m + mi.
constexpr int kTile = 64;
constexpr int kKPad = 264;  // padded K row (bf16) in shared memory

// MAXG: compile-time bound on G so the per-thread accumulators and unrolled loops only cover
// the query rows that exist (G = 6 for single-token decode with 6 q heads per kv head).
template <int MAXG>
__global__ void __launch_bounds__(256) attn_split_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
    AttnShape s, const int* __restrict__ pos, int m, float* __restrict__ work) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* qs = reinterpret_cast<bf16*>(smem);                  // [G][256]
    bf16* ks = qs + kMaxGroup * 256;                           // [kTile][kKPad]
    float* sc = reinterpret_cast<float*>(ks + kTile * kKPad);  // [G][kTile]
    float* mrow = sc + kMaxGroup * kTile;                      // running max [G]
    float* lrow = mrow + kMaxGroup;                            // running sum [G]
    float* alpha = lrow + kMaxGroup;                           // rescale [G]

    const int kv = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    const int qb = s.kv_qb[kv], nh = s.kv_qe[kv] - qb;
    const int G = nh * m;
    const int p0 = pos[0];
    const int L = p0 + m;
    int chunk = (p0 + kMaxGemvTokens + kAttnSplits - 1) / kAttnSplits;  // independent of m
    chunk = (chunk + kTile - 1) / kTile * kTile;
    const int s0 = split * chunk, s1 = min(L, s0 + chunk);

    float* wacc = work + ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 256;
    float* wml = work + (size_t)s.nkv * kAttnSplits * kMaxGroup * 256 +
                 ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 2;
    if (s0 >= s1) {
        if (tid < G) {
            wml[tid * 2] = -FLT_MAX;
            wml[tid * 2 + 1] = 0.f;
        }
        return;
    }

    for (int i = tid; i < G * 32; i += 256) {  // 16-byte chunks of q rows
        const int g = i / 32, c = i % 32;
        const int hl = g / m, mi = g % m;
        reinterpret_cast<uint4*>(qs + g * 256)[c] =
            reinterpret_cast<const uint4*>(q + ((size_t)mi * s.nq + qb + hl) * 256)[c];
    }
    if (tid < G) {
        mrow[tid] = -FLT_MAX;
        lrow[tid] = 0.f;
    }
    float acc[MAXG];
#pragma unroll
    for (int g = 0; g < MAXG; g++) acc[g] = 0.f;

    const bf16* kbase = kc + (size_t)kv * s.max_t * 256;
    const bf16* vbase = vc + (size_t)kv * s.max_t * 256;
    const float scale = 0.0625f;  // 1/sqrt(256)

    for (int t0 = s0; t0 < s1; t0 += kTile) {
        const int nt = min(kTile, s1 - t0);
        __syncthreads();
        for (int i = tid; i < nt * 32; i += 256) {
            const int j = i / 32, c = i % 32;
            *reinterpret_cast<uint4*>(ks + j * kKPad + c * 8) =
                reinterpret_cast<const uint4*>(kbase + (size_t)(t0 + j) * 256)[c];
        }
        __syncthreads();
        for (int i = tid; i < G * kTile; i += 256) {
            const int g = i / kTile, j = i % kTile;
            float dot = -FLT_MAX;
            const int key = t0 + j, mi = g % m;
            if (j < nt && key <= p0 + mi) {
                const bf162* qr = reinterpret_cast<const bf162*>(qs + g * 256);
                const bf162* kr = reinterpret_cast<const bf162*>(ks + j * kKPad);
                float a = 0.f;
#pragma unroll 16
                for (int d = 0; d < 128; d++) {
                    const float2 qq = __bfloat1622float2(qr[d]);
                    const float2 kk = __bfloat1622float2(kr[d]);
                    a += qq.x * kk.x + qq.y * kk.y;
                }
                dot = a * scale;
            }
            sc[g * kTile + j] = dot;
        }
        __syncthreads();
        if (tid < G) {
            float mx = mrow[tid];
            for (int j = 0; j < nt; j++) mx = fmaxf(mx, sc[tid * kTile + j]);
            const float a = __expf(mrow[tid] - mx);
            float l = lrow[tid] * a;
            for (int j = 0; j < nt; j++) {
                const float v = sc[tid * kTile + j];
                const float pr = v == -FLT_MAX ? 0.f : __expf(v - mx);
                sc[tid * kTile + j] = pr;
                l += pr;
            }
            mrow[tid] = mx;
            lrow[tid] = l;
            alpha[tid] = a;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < MAXG; g++)
            if (g < G) acc[g] *= alpha[g];
        // issue 16 independent V loads at a time: one block per SM can't hide latency otherwise
        for (int j0 = 0; j0 < nt; j0 += 16) {
            float v[16];
#pragma unroll
            for (int u = 0; u < 16; u++)
                v[u] = j0 + u < nt ? __bfloat162float(vbase[(size_t)(t0 + j0 + u) * 256 + tid]) : 0.f;
#pragma unroll
            for (int u = 0; u < 16; u++) {
                if (j0 + u >= nt) break;
#pragma unroll
                for (int g = 0; g < MAXG; g++)
                    if (g < G) acc[g] += sc[g * kTile + j0 + u] * v[u];
            }
        }
    }
#pragma unroll
    for (int g = 0; g < MAXG; g++)
        if (g < G) wacc[(size_t)g * 256 + tid] = acc[g];
    if (tid < G) {
        wml[tid * 2] = mrow[tid];
        wml[tid * 2 + 1] = lrow[tid];
    }
}

// splits of the fp8 decode kernel that hold keys of kv head kv (local key space, kv-pos-split)
__device__ __forceinline__ int dec8_nsplits(const AttnShape& s, int kv, int p0, int m) {
    const PosMap pm = s.kv_pm[kv];
    const int k0wa = dec8_first(p0, s.win), k0w = pm_rank(pm, k0wa);
    const int p0l = pm_rank(pm, p0), L = pm_rank(pm, p0 + m);
    const int c = dec8_chunk_pm(s, kv, p0l - k0w, p0 - k0wa);
    return min(kAttnSplits, (L - k0w + c - 1) / c);
}

// Merge of the local splits of (row g, kv head kv) in the fixed split order: weights w_sp =
// exp(m_sp - mx) into wsp[], the running max and sum(w * l); returns the merged numerator for dim d.
// (shared by the combine and the exchange sender so both sides scale partials the same way)
__device__ __forceinline__ float merge_splits(const float* __restrict__ work, int nkv, int kv, int ns, int g,
                                              int d, float* wsp, float& mx_out, float& den_out) {
    const float* ml = work + (size_t)nkv * kAttnSplits * kMaxGroup * 256;
    __shared__ float s_mx, s_den;
    if (d < 32) {
        float mx = -FLT_MAX;
        for (int sp = d; sp < ns; sp += 32)
            mx = fmaxf(mx, ml[((size_t)(kv * kAttnSplits + sp) * kMaxGroup + g) * 2]);
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float den = 0.f;
        for (int sp = d; sp < ns; sp += 32) {
            const size_t base = (size_t)(kv * kAttnSplits + sp) * kMaxGroup + g;
            const float l = ml[base * 2 + 1];
            const float w = l == 0.f ? 0.f : __expf(ml[base * 2] - mx);
            wsp[sp] = w;
            den += w * l;
        }
        for (int o = 16; o; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
        if (d == 0) { s_mx = mx; s_den = den; }
    }
    __syncthreads();
    float num = 0.f;
#pragma unroll 8
    for (int sp = 0; sp < ns; sp++) {
        const float w = wsp[sp];
        if (w != 0.f) num += w * work[((size_t)(kv * kAttnSplits + sp) * kMaxGroup + g) * 256 + d];
    }
    mx_out = s_mx;
    den_out = s_den;
    return num;
}

// grid (m, nq), block 256: merge splits, apply sigmoid(gate), write bf16. Only the o_proj heads
// [ob, ob + no); a head whose keys are split with a peer (kv_x == 2) merges the peer's partial
// (received after its own splits, in a fixed order) when the peer holds keys in the window.
// The blocks of the q heads of a kv head whose o_proj lives on the peer (kv_x == 1) send instead:
// the local splits merged into one unnormalized partial (o * vs, m, l) per (row, q head), written
// over P2P into the peer's receive rows; the last of these blocks (arrival counter over all send
// blocks of the launch, also those beyond a sequence's rows) raises the peer's flag with the
// exchange sequence after a system fence.
// Stats exchange, grid (ceil(max rows * nx / 8), 1, sequences), 8 warps per block: warp w of block b
// handles record b * 8 + w = (row, exchange q head) of a position-split kv head (kv_x == 3) with keys
// of this card in the window: the lanes merge (max, sum) over the local splits (shuffles, the same
// numbers as merge_splits in the combine) and lane 0 sends the float2 to the peer's receive rows
// over P2P. The last block of the launch (arrival counter over all blocks, also those without
// records) raises the peer's flag with the exchange sequence after a system fence - on every
// exchange, also when no sequence of the launch has keys here (then no data: the peer waits for
// the flag but does not read the record, xchg_needed on the same inputs).
__device__ __forceinline__ void attn_stats_dev(const float* __restrict__ work, const AttnShape& s,
                                               const int* __restrict__ pos, int m, int row0, bool dec8) {
    __shared__ int xh[32];
    __shared__ int s_nx;
    if (threadIdx.x == 0) s_nx = xchg_heads(s, xh);
    __syncthreads();
    const int nx = s_nx, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r < m * nx) {
        const int mi = r / nx, h = xh[r % nx], kv = s.q2kv[h];
        if (xchg_has(s, kv, pos[0], m, s.win)) {
            const int g = (h - s.kv_qb[kv]) * m + mi;
            const int ns = dec8 ? dec8_nsplits(s, kv, pos[0], m) : kAttnSplits;
            const float* ml = work + (size_t)s.nkv * kAttnSplits * kMaxGroup * 256;
            float mx = -FLT_MAX;
            for (int sp = lane; sp < ns; sp += 32)
                mx = fmaxf(mx, ml[((size_t)(kv * kAttnSplits + sp) * kMaxGroup + g) * 2]);
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float den = 0.f;
            for (int sp = lane; sp < ns; sp += 32) {
                const size_t base = (size_t)(kv * kAttnSplits + sp) * kMaxGroup + g;
                const float l = ml[base * 2 + 1];
                den += (l == 0.f ? 0.f : __expf(ml[base * 2] - mx)) * l;
            }
            for (int o = 16; o; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
            if (lane == 0) {
                float* dst = s.xpo[kv] + ((size_t)(row0 + mi) * (s.kv_qe[kv] - s.kv_qb[kv]) + (h - s.kv_qb[kv])) * kXchgFloats;
                *reinterpret_cast<float2*>(dst) = make_float2(mx, den);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(s.xdone, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
        *s.xdone = 0;
        __threadfence();
        for (int j = 0; j < s.nkv; j++)
            if (s.kv_x[j] == 3) qe_st_release_sys(s.xpflag[j], xchg_seq(s));
    }
}

// blocks of 8 warps covering rows * (exchange q heads) records
static int stats_blocks(const AttnShape& s, int rows) {
    int nx = 0;
    for (int j = 0; j < s.nkv; j++)
        if (s.kv_x[j] == 3) nx += s.kv_qe[j] - s.kv_qb[j];
    return (rows * nx + 7) / 8;
}

__global__ void attn_stats_kernel(const float* __restrict__ work, const AttnShape s, const int* __restrict__ pos,
                                  int m, bool dec8) { QE_IDLE_PROBE_SITE;
    attn_stats_dev(work, s, pos, m, s.xrow0, dec8);
}

__global__ void attn_stats_seg_kernel(const AttnSegs g, const AttnShape s, bool dec8) { QE_IDLE_PROBE_SITE;
    const AttnSeg& c = g.c[blockIdx.z];
    attn_stats_dev(c.work, s, c.pos, c.m, seg_row0(g, blockIdx.z), dec8);
}

// Combine, grid (m, nq), block 256: merges the local splits of (row, q head) and writes the gated
// bf16 output. A position-split head waits for the peer's stats (when the peer holds keys in the
// window) and scales its numerator by e^(m - M) / D with the global max M and sum D, so the two
// cards' outputs add up to the attention through the linear o_proj and the all-reduce.
__device__ __forceinline__ void attn_combine_dev(const float* __restrict__ work, const AttnShape& s,
                                                 const float* __restrict__ proj, int ld, int m,
                                                 bf16* __restrict__ out, const int* __restrict__ pos,
                                                 bool dec8, __half* __restrict__ xh, int row0) {
    const int mi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int no = s.no ? s.no : s.nq;
    const int kv = s.q2kv[h];
    __shared__ float wsp[kAttnSplits];
    if (mi >= m || h < s.ob || h >= s.ob + no) return;
    const int g = (h - s.kv_qb[kv]) * m + mi;
    // fp8 decode kernel: only the splits that hold keys
    const int ns = dec8 ? dec8_nsplits(s, kv, pos[0], m) : kAttnSplits;
    // a position-split head waits for the peer's flag on every exchange; the peer's record is
    // merged only when the peer holds keys of the head in the window (else it wrote nothing)
    const bool xch = s.kv_x[kv] == 3;
    const bool recv = xch && xchg_needed(s, kv, pos[0], m, s.win);
    __shared__ float s_rm, s_rl;
    if (xch) {  // wait for the peer's flag (raised after all rows)
        if (d == 0) {
            unsigned ws = 0;
            while (!xchg_arrived(qe_ld_acquire_sys(s.xflag[kv]), xchg_seq(s))) {  // (xchg_seq.h, tested)
                __nanosleep(64);
                // a stuck wait (peer gone / flag-sequence mismatch) is reported by the watchdog, not silent
                QE_WD_POLL(ws, kWdKvDecode, -1, xchg_seq(s), qe_ld_acquire_sys(s.xflag[kv]));
            }
        }
        __syncthreads();
    }
    if (recv) {  // the peer's stats of this (row, head)
        const int gh = s.kv_qe[kv] - s.kv_qb[kv], hl = h - s.kv_qb[kv];
        if (d == 0) {
            const float* rem = s.xo[kv] + ((size_t)(row0 + mi) * gh + hl) * kXchgFloats;
            const float2 r = __ldcg(reinterpret_cast<const float2*>(rem));
            s_rm = r.x;
            s_rl = r.y;
        }
        __syncthreads();
    }
    // split weights once per block (they do not depend on d): w = exp(m_sp - max) / sum(w * l)
    float mx, den;
    float num = merge_splits(work, s.nkv, kv, ns, g, d, wsp, mx, den);
    float v = 0.f;
    if (recv) {  // global max / sum with the peer: this card's share of the attention
        const float rm = s_rm, rl = s_rl;
        const float M = fmaxf(mx, rm);
        const float wa = mx == -FLT_MAX ? 0.f : __expf(mx - M), wb = rm == -FLT_MAX ? 0.f : __expf(rm - M);
        const float D = den * wa + rl * wb;
        v = den == 0.f ? 0.f : num * wa / D;
    } else {
        v = num * (1.f / den);  // (num * inv_den, as before the split)
    }
    if (s.kv4) v = kv4_unrotate(v, d);  // the 4-bit cache holds rotated V: sum p R v = R sum p v
    const float gate = proj[(size_t)mi * ld + h * 512 + 256 + d];
    v *= sigmoid(gate);
    out[((size_t)mi * no + (h - s.ob)) * 256 + d] = __float2bfloat16(v);
    if (xh) store_xh(xh + (size_t)mi * no * 256, (h - s.ob) * 256 + d, v);
}

__global__ void attn_combine_kernel(const float* __restrict__ work, const AttnShape s,
                                    const float* __restrict__ proj, int ld, int m,
                                    bf16* __restrict__ out, const int* __restrict__ pos, bool dec8,
                                    __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    attn_combine_dev(work, s, proj, ld, m, out, pos, dec8, xh, s.xrow0);
}

__global__ void attn_combine_seg_kernel(const AttnSegs g, const AttnShape s, int ld, bool dec8) { QE_IDLE_PROBE_SITE;
    const AttnSeg& c = g.c[blockIdx.z];
    if ((int)blockIdx.x >= c.m) return;
    attn_combine_dev(c.work, s, c.proj, ld, c.m, c.out, c.pos, dec8, c.xh, seg_row0(g, blockIdx.z));
}

static bool xchg_on(const AttnShape& s) {
    for (int j = 0; j < s.nkv; j++)
        if (s.kv_x[j] == 3) return true;
    return false;
}


__device__ __forceinline__ void dn_conv_dev(const float* __restrict__ proj, int ld, int ch,
                                            const bf16* __restrict__ w, bf16* __restrict__ hist,
                                            const int* __restrict__ pos, int m,
                                            float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    const float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    const int p0 = pos[0];
    for (int mi = 0; mi < m; mi++) {
        const int p = p0 + mi;
        const bf16 x = __float2bfloat16(proj[(size_t)mi * ld + c]);
        hist[(size_t)(p % kConvRing) * ch + c] = x;
        auto h = [&](int q) {
            return q < 0 ? 0.f : __bfloat162float(hist[(size_t)(q % kConvRing) * ch + c]);
        };
        const float y = w0 * h(p - 3) + w1 * h(p - 2) + w2 * h(p - 1) + w3 * __bfloat162float(x);
        out[(size_t)mi * ch + c] = silu(y);
    }
}

