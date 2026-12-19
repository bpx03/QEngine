// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): Gated DeltaNet kernels. Lines 698-1370 of ops.cu before the shared-kernels split.
// Holds: dn_conv / convqk / qk / core / stash / flush / replay / commit / out kernels, silu_mul, argmax; the anonymous namespace closes here.
// Piece of ops.cu, included there inside the anonymous namespace (it closes it); not a standalone file.
__global__ void dn_conv_kernel(const float* __restrict__ proj, int ld, int ch,
                               const bf16* __restrict__ w, bf16* __restrict__ hist,
                               const int* __restrict__ pos, int m, float* __restrict__ out) { QE_IDLE_PROBE_SITE;
    dn_conv_dev(proj, ld, ch, w, hist, pos, m, out);
}

// Decode (m <= 13 rows per sequence): conv + q/k normalization + decay/beta in one kernel,
// one row per blockIdx.y. Blocks x = 0..nk-1: q and k channels of k head x (threads 0-127 /
// 128-255), normalized; then the v channels (256 per block); the last block: decay and beta.
// Inputs before the step come from the conv history ring, the step's own from proj (the ring
// slots written by this step do not overlap the 3 read before it while m <= 13).
__device__ __forceinline__ void dn_convqk_dev(const float* __restrict__ proj, int ld, int ch,
                                              const bf16* __restrict__ w, bf16* __restrict__ hist,
                                              const int* __restrict__ pos, int mi, int r0,
                                              float* __restrict__ cv, const DeltaShape& s,
                                              const float* __restrict__ ab,
                                              const float* __restrict__ A,
                                              const float* __restrict__ dt_bias,
                                              float* __restrict__ qk, float* __restrict__ gb,
                                              const int* __restrict__ sib = nullptr) {
    __shared__ float red[8];
    const int b = blockIdx.x, t = threadIdx.x;
    const int nvb = (s.nv * 128 + 255) / 256;
    const int row = r0 + mi;
    if (b == s.nk + nvb) {  // decay / beta
        const int ldab = 2 * s.ab_pad;
        for (int h = t; h < s.nv; h += blockDim.x) {
            float bb = 0.f, aa = dt_bias[h];
            for (int sp = 0; sp < s.ab_splits; sp++) {
                const float* abs = ab + (size_t)sp * s.ab_rows * ldab + (size_t)row * ldab;
                bb += abs[h];
                aa += abs[s.ab_pad + h];
            }
            const float sp_a = aa > 20.f ? aa : log1pf(__expf(aa));
            gb[(size_t)row * 2 * s.nv + h] = __expf(A[h] * sp_a);
            gb[(size_t)row * 2 * s.nv + s.nv + h] = sigmoid(bb);
        }
        return;
    }
    const bool qkb = b < s.nk;
    int c;
    if (qkb) c = (t < 128 ? 0 : s.nk * 128) + b * 128 + (t & 127);
    else {
        c = 2 * s.nk * 128 + (b - s.nk) * 256 + t;
        if (c >= ch) return;
    }
    const float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    const float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    // [q27-sib] leaf row mi >= 5: tree position p0 + mi - 4, its window = its ancestors (rows below it) and itself
    const bool leaf = sib && sib[0] && mi >= 5;
    const int p0 = pos[0], p = p0 + mi - (leaf ? 4 : 0);
    auto h = [&](int q) {
        if (q < 0) return 0.f;
        if (q == p) return __bfloat162float(__float2bfloat16(proj[(size_t)(r0 + mi) * ld + c]));
        if (q >= p0) return __bfloat162float(__float2bfloat16(proj[(size_t)(r0 + q - p0) * ld + c]));
        return __bfloat162float(hist[(size_t)(q % kConvRing) * ch + c]);
    };
    const float y = silu(w0 * h(p - 3) + w1 * h(p - 2) + w2 * h(p - 1) + w3 * h(p));
    cv[(size_t)row * ch + c] = y;
    if (qkb) {  // L2-normalize q and k of this head (fixed reduction order)
        float x2 = y * y;
#pragma unroll
        for (int o = 16; o; o >>= 1) x2 += __shfl_xor_sync(0xffffffffu, x2, o);
        if ((t & 31) == 0) red[t >> 5] = x2;
        __syncthreads();
        const int hb = (t >> 7) * 4;
        const float n2 = red[hb] + red[hb + 1] + red[hb + 2] + red[hb + 3];
        float* o = qk + (size_t)row * 2 * s.nk * 128;
        if (t < 128) o[b * 128 + t] = y * rsqrtf(n2 + 1e-6f) * 0.08838834764831845f;
        else o[s.nk * 128 + b * 128 + (t - 128)] = y * rsqrtf(n2 + 1e-6f);
        __syncthreads();  // all reads of the ring (other blocks: none of these slots) done
    }
    // (a leaf's input goes to a free ring slot p0 + mi + 3 (p0 + 8..10): sib_fix moves a hit leaf's to its position)
    hist[(size_t)((leaf ? p0 + mi + 3 : p) % kConvRing) * ch + c] = __float2bfloat16(proj[(size_t)row * ld + c]);
}

__global__ void __launch_bounds__(256) dn_convqk_kernel(
    const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ w,
    bf16* __restrict__ hist, const int* __restrict__ pos, float* __restrict__ cv,
    DeltaShape s, const float* __restrict__ ab, const float* __restrict__ A,
    const float* __restrict__ dt_bias, float* __restrict__ qk, float* __restrict__ gb, const int* __restrict__ sib) { QE_IDLE_PROBE_SITE;
    dn_convqk_dev(proj, ld, ch, w, hist, pos, blockIdx.y, 0, cv, s, ab, A, dt_bias, qk, gb, sib);
}

__global__ void __launch_bounds__(256) dn_convqk_seg_kernel(
    DnSegs g, const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ w,
    float* __restrict__ cv, DeltaShape s, const float* __restrict__ ab,
    const float* __restrict__ A, const float* __restrict__ dt_bias, float* __restrict__ qk,
    float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.z;
    if ((int)blockIdx.y >= g.m[z]) return;
    dn_convqk_dev(proj, ld, ch, w, g.hist[z], g.pos[z], blockIdx.y, g.r0[z], cv, s, ab, A, dt_bias, qk, gb);
}

// several sequences (batched decode): segment blockIdx.y
__global__ void dn_conv_seg_kernel(DnSegs g, const float* __restrict__ proj, int ld, int ch,
                                   const bf16* __restrict__ w, float* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.y;
    dn_conv_dev(proj + (size_t)g.r0[z] * ld, ld, ch, w, g.hist[z], g.pos[z], g.m[z],
                out + (size_t)g.r0[z] * ch);
}

// Prefill version: one thread per (token, channel); inputs before the chunk come from the
// history ring, which dn_conv_hist_kernel then updates (same arithmetic as dn_conv_kernel).
__global__ void dn_conv_par_kernel(const float* __restrict__ proj, int ld, int ch,
                                   const bf16* __restrict__ w, const bf16* __restrict__ hist,
                                   const int* __restrict__ pos, int m, float* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, mi = blockIdx.y;
    if (c >= ch) return;
    const int p0 = pos[0], p = p0 + mi;
    auto h = [&](int q) {
        if (q < 0) return 0.f;
        if (q >= p0) return __bfloat162float(__float2bfloat16(proj[(size_t)(q - p0) * ld + c]));
        return __bfloat162float(hist[(size_t)(q % kConvRing) * ch + c]);
    };
    const float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    const float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    const float y = w0 * h(p - 3) + w1 * h(p - 2) + w2 * h(p - 1) + w3 * h(p);
    out[(size_t)mi * ch + c] = silu(y);
}

// Prefill front end fused (chunked path): conv + SiLU + q/k normalization + decay/beta in one
// launch, grid (m, 2 nk + nv + 1), block 128: y < nk q head, < 2 nk k head (normalized straight
// into qk, the conv output of q / k is not stored), < 2 nk + nv v head (conv output -> cv, read
// by the chunk prep), last: decay / beta. Same arithmetic and reduction order as dn_conv_par_kernel
// followed by dn_qk_kernel (bit-identical qk, gb and v part of cv).
__global__ void __launch_bounds__(128) dn_convqk_par_kernel(
    const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ w,
    const bf16* __restrict__ hist, const int* __restrict__ pos, float* __restrict__ cv, DeltaShape s,
    const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dt_bias,
    float* __restrict__ qk, float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    const int mi = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    if (j == 2 * s.nk + s.nv) {
        const int ldab = 2 * s.ab_pad;
        for (int h = t; h < s.nv; h += blockDim.x) {
            float bb = 0.f, aa = dt_bias[h];
            for (int sp = 0; sp < s.ab_splits; sp++) {
                const float* abs = ab + (size_t)sp * s.ab_rows * ldab + (size_t)mi * ldab;
                bb += abs[h];
                aa += abs[s.ab_pad + h];
            }
            const float sp_a = aa > 20.f ? aa : log1pf(__expf(aa));
            gb[(size_t)mi * 2 * s.nv + h] = __expf(A[h] * sp_a);
            gb[(size_t)mi * 2 * s.nv + s.nv + h] = sigmoid(bb);
        }
        return;
    }
    const int c = j * 128 + t;  // q heads, then k heads, then v heads: the channel order of cv
    const int p0 = pos[0], p = p0 + mi;
    auto h = [&](int q) {
        if (q < 0) return 0.f;
        if (q >= p0) return __bfloat162float(__float2bfloat16(proj[(size_t)(q - p0) * ld + c]));
        return __bfloat162float(hist[(size_t)(q % kConvRing) * ch + c]);
    };
    const float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    const float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    const float y = silu(w0 * h(p - 3) + w1 * h(p - 2) + w2 * h(p - 1) + w3 * h(p));
    if (j >= 2 * s.nk) {
        cv[(size_t)mi * ch + c] = y;
        return;
    }
    const float n2 = block_sum(y * y);
    float* o = qk + (size_t)mi * 2 * s.nk * 128;
    if (j < s.nk) o[j * 128 + t] = y * rsqrtf(n2 + 1e-6f) * 0.08838834764831845f;  // / sqrt(128)
    else o[j * 128 + t] = y * rsqrtf(n2 + 1e-6f);
}

// Same outputs as dn_convqk_par_kernel, but a block walks TW consecutive tokens of one head with
// the 4-tap window in registers: every proj value is read once (dn_convqk_par_kernel read each
// row 4 times, for the token and its 3 successors). grid (ceil(m / TW), 2 nk + nv + 1), block 128.
constexpr int kConvTW = 32;
template <bool H16 = false>  // fp16 q / k / v outputs (dn_chunk_prep_kernel<true>)
__global__ void __launch_bounds__(128) dn_convqk_win_kernel(
    const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ w,
    const bf16* __restrict__ hist, const int* __restrict__ pos, int m, float* __restrict__ cv, DeltaShape s,
    const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dt_bias,
    float* __restrict__ qk, float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    const int j = blockIdx.y, t = threadIdx.x;
    const int i0 = blockIdx.x * kConvTW, i1 = min(m, i0 + kConvTW);
    if (j == 2 * s.nk + s.nv) {
        const int ldab = 2 * s.ab_pad;
        for (int e = t; e < (i1 - i0) * s.nv; e += blockDim.x) {
            const int mi = i0 + e / s.nv, h = e % s.nv;
            float bb = 0.f, aa = dt_bias[h];
            for (int sp = 0; sp < s.ab_splits; sp++) {
                const float* abs = ab + (size_t)sp * s.ab_rows * ldab + (size_t)mi * ldab;
                bb += abs[h];
                aa += abs[s.ab_pad + h];
            }
            const float sp_a = aa > 20.f ? aa : log1pf(__expf(aa));
            gb[(size_t)mi * 2 * s.nv + h] = __expf(A[h] * sp_a);
            gb[(size_t)mi * 2 * s.nv + s.nv + h] = sigmoid(bb);
        }
        return;
    }
    const int c = j * 128 + t;
    const int p0 = pos[0];
    auto h = [&](int q) {
        if (q < 0) return 0.f;
        if (q >= p0) return __bfloat162float(__float2bfloat16(proj[(size_t)(q - p0) * ld + c]));
        return __bfloat162float(hist[(size_t)(q % kConvRing) * ch + c]);
    };
    const float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    const float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    float x3 = h(p0 + i0 - 3), x2 = h(p0 + i0 - 2), x1 = h(p0 + i0 - 1);
    float* o = qk + (j < s.nk ? 0 : 0);
    for (int mi = i0; mi < i1; mi++) {
        const float x0 = h(p0 + mi);
        const float y = silu(w0 * x3 + w1 * x2 + w2 * x1 + w3 * x0);
        x3 = x2; x2 = x1; x1 = x0;
        if (j >= 2 * s.nk) {
            if constexpr (H16) reinterpret_cast<__half*>(cv)[(size_t)mi * ch + c] = __float2half_rn(y);
            else cv[(size_t)mi * ch + c] = y;
            continue;
        }
        const float n2 = block_sum(y * y);
        const float yn = j < s.nk ? y * rsqrtf(n2 + 1e-6f) * 0.08838834764831845f : y * rsqrtf(n2 + 1e-6f);
        if constexpr (H16) {
            reinterpret_cast<__half*>(qk)[(size_t)mi * 2 * s.nk * 128 + j * 128 + t] = __float2half_rn(yn);
        } else {
            o = qk + (size_t)mi * 2 * s.nk * 128;
            o[j * 128 + t] = yn;
        }
    }
}

__global__ void dn_conv_hist_kernel(const float* __restrict__ proj, int ld, int ch,
                                    bf16* __restrict__ hist, const int* __restrict__ pos, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int p0 = pos[0];
    for (int mi = max(0, m - kConvRing); mi < m; mi++)
        hist[(size_t)((p0 + mi) % kConvRing) * ch + c] = __float2bfloat16(proj[(size_t)mi * ld + c]);
}

// Per token: L2-normalized q (pre-scaled by 1/sqrt(128)) and k for each local key head, and
// per value head decay = exp(A * softplus(a + dt_bias)), beta = sigmoid(b). Fully parallel,
// so the sequential recurrence below has no reductions besides its own dot products.
// grid (m, nk + 1), block 128. qk: [m][2][nk][128], gb: [m][2][nv]
__global__ void dn_qk_kernel(const float* __restrict__ cv, int ch, DeltaShape s,
                             const float* __restrict__ ab, const float* __restrict__ A,
                             const float* __restrict__ dt_bias, float* __restrict__ qk,
                             float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    const int mi = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    if (kh == s.nk) {
        const int ldab = 2 * s.ab_pad;
        for (int h = t; h < s.nv; h += blockDim.x) {
            float bb = 0.f, aa = dt_bias[h];
            for (int sp = 0; sp < s.ab_splits; sp++) {
                const float* abs = ab + (size_t)sp * s.ab_rows * ldab + (size_t)mi * ldab;
                bb += abs[h];
                aa += abs[s.ab_pad + h];
            }
            const float sp_a = aa > 20.f ? aa : log1pf(__expf(aa));
            gb[(size_t)mi * 2 * s.nv + h] = __expf(A[h] * sp_a);
            gb[(size_t)mi * 2 * s.nv + s.nv + h] = sigmoid(bb);
        }
        return;
    }
    const float* row = cv + (size_t)mi * ch;
    const float qv = row[kh * 128 + t];
    const float kv = row[s.nk * 128 + kh * 128 + t];
    const float qn = block_sum(qv * qv), kn = block_sum(kv * kv);
    float* o = qk + (size_t)mi * 2 * s.nk * 128;
    o[kh * 128 + t] = qv * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;  // / sqrt(128)
    o[s.nk * 128 + kh * 128 + t] = kv * rsqrtf(kn + 1e-6f);
}

// Gated delta rule recurrence. grid (nv, 8): each block owns 16 value columns of one head.
// Thread (vi = t/8, kq = t%8) keeps S[v][kq*16 .. +16) in registers for all m tokens; the 8
// threads of one column are adjacent lanes, so the k-dot-products reduce with shuffles and
// the token loop has no block barriers. Next token's inputs are prefetched.
__device__ __forceinline__ void dn_core_dev(const float* __restrict__ cv, int ch, const DeltaShape& s,
                                            const float* __restrict__ qk,
                                            const float* __restrict__ gb, float* __restrict__ S,
                                            size_t slot_floats, const int* __restrict__ curp, int m,
                                            bool write_all, float* __restrict__ o, int slot_off,
                                            const int* __restrict__ pendp = nullptr,
                                            const float* __restrict__ pend = nullptr) {
    const int h = blockIdx.x, vb = blockIdx.y, t = threadIdx.x;
    const int vi = t >> 3, kq = t & 7;
    const int vcol = vb * (blockDim.x >> 3) + vi;  // blockDim / 8 value columns per block
    const int kh = s.v2k[h];
    const int cur = (*curp + slot_off) % kStateSlots;
    const size_t off = ((size_t)h * 128 + vcol) * 128 + kq * 16;
    const float* sp = S + (size_t)cur * slot_floats + off;
    float st[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(sp + i);
        st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
    }
    if (pendp) {  // deferred commit: the previous step's accepted rows, then the state is written
        const int np = *pendp;
        if (np > 0) {
            const int prf = dn_pend_row_floats(s);
            for (int mi = 0; mi < np; mi++) {  // same arithmetic as dn_replay_kernel
                const float* pr = pend + (size_t)mi * prf;
                const float* kr = pr + kh * 128 + kq * 16;
                float k[16];
#pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    const float4 b = *reinterpret_cast<const float4*>(kr + i);
                    k[i] = b.x; k[i + 1] = b.y; k[i + 2] = b.z; k[i + 3] = b.w;
                }
                const float* vg = pr + s.nk * 128;
                const float v = vg[h * 128 + vcol];
                const float dec = vg[s.nv * 128 + h];
                const float beta = vg[s.nv * 128 + s.nv + h];
                float part = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    st[i] *= dec;
                    part += st[i] * k[i];
                }
                part += __shfl_xor_sync(0xffffffffu, part, 1);
                part += __shfl_xor_sync(0xffffffffu, part, 2);
                part += __shfl_xor_sync(0xffffffffu, part, 4);
                const float delta = (v - part) * beta;
#pragma unroll
                for (int i = 0; i < 16; i++) st[i] += k[i] * delta;
            }
            if (write_all && np >= dn_lazy_of(s, m)) {  // (else written later / after its own rows)
                float* dp = S + (size_t)(cur ^ 1) * slot_floats + off;
#pragma unroll
                for (int i = 0; i < 16; i += 4)
                    *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
            }
        }
    }
    const size_t qk_row = (size_t)2 * s.nk * 128;
    auto load = [&](int mi, float* q, float* k, float& v, float& dec, float& beta) {
        const float* qr = qk + mi * qk_row + kh * 128 + kq * 16;
        const float* kr = qr + s.nk * 128;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 a = *reinterpret_cast<const float4*>(qr + i);
            const float4 b = *reinterpret_cast<const float4*>(kr + i);
            q[i] = a.x; q[i + 1] = a.y; q[i + 2] = a.z; q[i + 3] = a.w;
            k[i] = b.x; k[i + 1] = b.y; k[i + 2] = b.z; k[i + 3] = b.w;
        }
        v = cv[(size_t)mi * ch + 2 * s.nk * 128 + h * 128 + vcol];
        dec = gb[(size_t)mi * 2 * s.nv + h];
        beta = gb[(size_t)mi * 2 * s.nv + s.nv + h];
    };
    float q[16], k[16], v, dec, beta;
    float nq[16], nk[16], nv, ndec, nbeta;
    load(0, q, k, v, dec, beta);
    for (int mi = 0; mi < m; mi++) {
        if (mi + 1 < m) load(mi + 1, nq, nk, nv, ndec, nbeta);
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            st[i] *= dec;
            part += st[i] * k[i];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        const float delta = (v - part) * beta;
        float po = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            st[i] += k[i] * delta;
            po += st[i] * q[i];
        }
        po += __shfl_xor_sync(0xffffffffu, po, 1);
        po += __shfl_xor_sync(0xffffffffu, po, 2);
        po += __shfl_xor_sync(0xffffffffu, po, 4);
        if (kq == 0) o[((size_t)mi * s.nv + h) * 128 + vcol] = po;
        if (!write_all && mi == m - 1) {
            float* dp = S + (size_t)((cur + 1 + mi) % kStateSlots) * slot_floats + off;
#pragma unroll
            for (int i = 0; i < 16; i += 4)
                *reinterpret_cast<float4*>(dp + i) =
                    make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) { q[i] = nq[i]; k[i] = nk[i]; }
        v = nv; dec = ndec; beta = nbeta;
    }
}

__global__ void __launch_bounds__(128) dn_core_kernel(const float* __restrict__ cv, int ch,
                                                      DeltaShape s, const float* __restrict__ qk,
                                                      const float* __restrict__ gb,
                                                      float* __restrict__ S, size_t slot_floats,
                                                      const int* __restrict__ curp, int m,
                                                      bool write_all, float* __restrict__ o,
                                                      int slot_off, const int* __restrict__ pendp,
                                                      const float* __restrict__ pend) { QE_IDLE_PROBE_SITE;
    dn_core_dev(cv, ch, s, qk, gb, S, slot_floats, curp, m, write_all, o, slot_off, pendp, pend);
}

// several sequences (batched speculative verification, write_all): segment blockIdx.z
__global__ void __launch_bounds__(128) dn_core_seg_kernel(DnSegs g, const float* __restrict__ cv,
                                                          int ch, DeltaShape s,
                                                          const float* __restrict__ qk,
                                                          const float* __restrict__ gb,
                                                          size_t slot_floats, float* __restrict__ o) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.z, r0 = g.r0[z];
    dn_core_dev(cv + (size_t)r0 * ch, ch, s, qk + (size_t)r0 * 2 * s.nk * 128,
                gb + (size_t)r0 * 2 * s.nv, g.S[z], slot_floats, g.cur[z], g.m[z], !g.fin[z],
                o + (size_t)r0 * s.nv * 128, 0, g.pn[z], g.pend[z]);
}

// Deferred commit, end of a verification step: the accepted rows (k | v | decay | beta) of every
// layer go to the sequence's stash, cur flips when the step committed the previous rows.
// grid (layers, nseg), block 256
__global__ void dn_stash_seg_kernel(DnStashSegs r, int ch, DeltaShape s) { QE_IDLE_PROBE_SITE;
    const int layer = blockIdx.x, z = blockIdx.y;
    if (r.fin[z]) {  // the pass wrote the state after its only row (pending ones included)
        if (layer == 0 && threadIdx.x == 0) {
            int* pn = r.pn[z];
            pn[1] = pn[0];  // undo: back to S[cur] + the same pending rows (stash untouched)
            r.save[z][0] = *r.cur[z];
            *r.cur[z] ^= 1;
            pn[0] = 0;
        }
        return;
    }
    const int n = *r.acc[z] + 1, r0 = r.r0[z];
    const int np = *r.pn[z], wrote = np >= dn_lazy_of(s, r.m[z]), base = wrote ? 0 : np;
    const int prf = dn_pend_row_floats(s), nkk = s.nk * 128, nvv = s.nv * 128;
    float* dst = r.pend[z] + ((size_t)layer * dn_pcap(s) + base) * prf;
    for (int mi = 0; mi < n; mi++) {
        float* d = dst + (size_t)mi * prf;
        const float* kq = r.qk[layer] + (size_t)(r0 + mi) * 2 * nkk + nkk;
        const float* cv = r.cv[layer] + (size_t)(r0 + mi) * ch + 2 * nkk;
        const float* gb = r.gb[layer] + (size_t)(r0 + mi) * 2 * s.nv;
        for (int i = threadIdx.x; i < prf; i += blockDim.x)
            d[i] = i < nkk ? kq[i] : i < nkk + nvv ? cv[i - nkk] : gb[i - nkk - nvv];
    }
    if (layer == 0 && threadIdx.x == 0) {
        int* pn = r.pn[z];
        if (wrote) *r.cur[z] ^= 1;
        r.save[z][0] = *r.cur[z];  // undo: same slot, the pending rows before this step
        pn[1] = base;
        *pn = base + n;
    }
}

// Deferred commit of one sequence before anything else reads its state: S[cur] + pending rows ->
// S[cur ^ 1] (dn_pend_commit then flips cur). grid (layers, nv, 8), block 128
__global__ void __launch_bounds__(128) dn_flush_kernel(DnFlush r, DeltaShape s, size_t slot_floats) { QE_IDLE_PROBE_SITE;
    const int np = *r.pn;
    if (np <= 0) return;
    const int layer = blockIdx.x, h = blockIdx.y, vb = blockIdx.z, t = threadIdx.x;
    const int vi = t >> 3, kq = t & 7;
    const int vcol = vb * 16 + vi;
    const int kh = s.v2k[h];
    const int cur = *r.cur;
    const size_t off = ((size_t)h * 128 + vcol) * 128 + kq * 16;
    const float* sp = r.S[layer] + (size_t)cur * slot_floats + off;
    float st[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(sp + i);
        st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
    }
    const int prf = dn_pend_row_floats(s);
    const float* pend = r.pend + (size_t)layer * dn_pcap(s) * prf;
    for (int mi = 0; mi < np; mi++) {
        const float* pr = pend + (size_t)mi * prf;
        const float* kr = pr + kh * 128 + kq * 16;
        float k[16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 b = *reinterpret_cast<const float4*>(kr + i);
            k[i] = b.x; k[i + 1] = b.y; k[i + 2] = b.z; k[i + 3] = b.w;
        }
        const float* vg = pr + s.nk * 128;
        const float v = vg[h * 128 + vcol];
        const float dec = vg[s.nv * 128 + h];
        const float beta = vg[s.nv * 128 + s.nv + h];
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            st[i] *= dec;
            part += st[i] * k[i];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        const float delta = (v - part) * beta;
#pragma unroll
        for (int i = 0; i < 16; i++) st[i] += k[i] * delta;
    }
    float* dp = r.S[layer] + (size_t)(cur ^ 1) * slot_floats + off;
#pragma unroll
    for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
}

__global__ void dn_pend_commit_kernel(int* cur, int* pn) { QE_IDLE_PROBE_SITE;
    if (*pn > 0) *cur ^= 1;
    *pn = 0;
}

// grid (layers, nv, 8), block 128: same thread mapping and arithmetic as dn_core_kernel
__global__ void __launch_bounds__(128) dn_replay_kernel(DnReplay r, int ch, DeltaShape s,
                                                        size_t slot_floats,
                                                        const int* __restrict__ curp,
                                                        const int* __restrict__ accp) { QE_IDLE_PROBE_SITE;
    const int layer = blockIdx.x, h = blockIdx.y, vb = blockIdx.z, t = threadIdx.x;
    const int vi = t >> 3, kq = t & 7;
    const int vcol = vb * 16 + vi;
    const int kh = s.v2k[h];
    const int cur = *curp, n = *accp + 1;
    const size_t off = ((size_t)h * 128 + vcol) * 128 + kq * 16;
    const float* sp = r.S[layer] + (size_t)cur * slot_floats + off;
    float st[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(sp + i);
        st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
    }
    const size_t qk_row = (size_t)2 * s.nk * 128;
    for (int mi = 0; mi < n; mi++) {
        const float* kr = r.qk[layer] + mi * qk_row + s.nk * 128 + kh * 128 + kq * 16;
        float k[16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 b = *reinterpret_cast<const float4*>(kr + i);
            k[i] = b.x; k[i + 1] = b.y; k[i + 2] = b.z; k[i + 3] = b.w;
        }
        const float v = r.cv[layer][(size_t)mi * ch + 2 * s.nk * 128 + h * 128 + vcol];
        const float dec = r.gb[layer][(size_t)mi * 2 * s.nv + h];
        const float beta = r.gb[layer][(size_t)mi * 2 * s.nv + s.nv + h];
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            st[i] *= dec;
            part += st[i] * k[i];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        const float delta = (v - part) * beta;
#pragma unroll
        for (int i = 0; i < 16; i++) st[i] += k[i] * delta;
    }
    float* dp = r.S[layer] + (size_t)(cur ^ 1) * slot_floats + off;
#pragma unroll
    for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
}

// replay for several sequences: grid (layers, nv, 8 * nseg)
__global__ void __launch_bounds__(128) dn_replay_seg_kernel(DnReplaySegs r, int ch, DeltaShape s,
                                                            size_t slot_floats) { QE_IDLE_PROBE_SITE;
    const int layer = blockIdx.x, h = blockIdx.y, z = blockIdx.z / 8, vb = blockIdx.z % 8;
    const int t = threadIdx.x, vi = t >> 3, kq = t & 7;
    const int vcol = vb * 16 + vi;
    const int kh = s.v2k[h];
    const int cur = *r.cur[z], n = *r.acc[z] + 1, r0 = r.r0[z];
    const size_t off = ((size_t)h * 128 + vcol) * 128 + kq * 16;
    float* Sb = r.S[z][layer];
    const float* sp = Sb + (size_t)cur * slot_floats + off;
    float st[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(sp + i);
        st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
    }
    const size_t qk_row = (size_t)2 * s.nk * 128;
    for (int mi = 0; mi < n; mi++) {
        const float* kr = r.qk[layer] + (r0 + mi) * qk_row + s.nk * 128 + kh * 128 + kq * 16;
        float k[16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 b = *reinterpret_cast<const float4*>(kr + i);
            k[i] = b.x; k[i + 1] = b.y; k[i + 2] = b.z; k[i + 3] = b.w;
        }
        const float v = r.cv[layer][(size_t)(r0 + mi) * ch + 2 * s.nk * 128 + h * 128 + vcol];
        const float dec = r.gb[layer][(size_t)(r0 + mi) * 2 * s.nv + h];
        const float beta = r.gb[layer][(size_t)(r0 + mi) * 2 * s.nv + s.nv + h];
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            st[i] *= dec;
            part += st[i] * k[i];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        const float delta = (v - part) * beta;
#pragma unroll
        for (int i = 0; i < 16; i++) st[i] += k[i] * delta;
    }
    float* dp = Sb + (size_t)(cur ^ 1) * slot_floats + off;
#pragma unroll
    for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
}

__global__ void dn_commit_seg_kernel(DnReplaySegs r) { QE_IDLE_PROBE_SITE;  // cur = (cur + 1) % 2 per sequence
    const int z = threadIdx.x;
    if (z < r.n) *(int*)r.cur[z] = (*r.cur[z] + 1) % kStateSlots;
}

__global__ void dn_commit_kernel(int* cur, const int* adv, int adv_const) { QE_IDLE_PROBE_SITE;
    *cur = (*cur + (adv ? *adv + 1 : adv_const)) % kStateSlots;
}

// grid (m, nv), block 128
__global__ void dn_out_kernel(const float* __restrict__ o, const float* __restrict__ z, int ldz,
                              const bf16* __restrict__ w, int nv, float eps,
                              bf16* __restrict__ out, __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    const int mi = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const size_t idx = ((size_t)mi * nv + h) * 128 + t;
    const float x = o[idx];
    const float r = rsqrtf(block_sum(x * x) / 128.f + eps);
    const float zz = z[(size_t)mi * ldz + h * 128 + t];
    const float v = __bfloat162float(w[t]) * (x * r) * silu(zz);
    out[idx] = __float2bfloat16(v);
    if (xh) store_xh(xh + (size_t)mi * nv * 128, h * 128 + t, v);
}

__global__ void silu_mul_kernel(const float* __restrict__ gu, int ld, int inter, int m,
                                bf16* __restrict__ out, __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter * m) return;
    const int mi = i / inter, j = i % inter;
    const float g = gu[(size_t)mi * ld + j], u = gu[(size_t)mi * ld + inter + j];
    const float v = silu(g) * u;
    out[i] = __float2bfloat16(v);
    if (xh) store_xh(xh + (size_t)mi * inter, j, v);
}

__global__ void argmax_local_kernel(const float* __restrict__ logits, int v, int off,
                                    float* __restrict__ out, const int* __restrict__ map) { QE_IDLE_PROBE_SITE;
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int mi = blockIdx.x;
    const float* row = logits + (size_t)mi * v;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < v; i += blockDim.x)
        if (row[i] > best) { best = row[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        out[mi * 2] = best;
        out[mi * 2 + 1] = __int_as_float(map ? map[idx] : idx + off);
    }
}

__global__ void argmax_final_kernel(const float* __restrict__ pairs, int ngpu, int m,
                                    int* __restrict__ tokens) { QE_IDLE_PROBE_SITE;
    const int mi = threadIdx.x;
    if (mi >= m) return;
    float best = -FLT_MAX;
    int idx = INT_MAX;  // (a -FLT_MAX pair, e.g. head4r's best INT4 candidate of a row without a finite exact value, can win; re-review N1)
    for (int g = 0; g < ngpu; g++) {
        const float v = pairs[(g * m + mi) * 2];
        const int i = __float_as_int(pairs[(g * m + mi) * 2 + 1]);
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    tokens[mi] = idx == INT_MAX ? 0 : idx;
}

}  // namespace

