// Flash-Next / Qwen4 kernels: QSA attention: KV access, q / k prep, first attention form. Lines 1575-1989 of flash_kernels.cuh before the R4 split.
// Holds: KV streaming reads, 4-bit K / V, k_qsa_prep, indexer q / k prep (k_idx_prep*, k_idx_tail), k_qsa_attn.
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_dn.cuh; not a standalone header.
// ------------------------------------------------------------------ QSA
__device__ __forceinline__ int own_row(const Plan& p, int pos) {  // -1: not owned
    const int r = pos % p.period - p.own0;
    if (r < 0 || r >= p.own) return -1;
    return pos / p.period * p.own + r;
}
// ---- KV streaming (FLASH_KV_STREAM): the K / V rows + scales of every logical row live in mapped pinned host memory
// (hk / hv / hks / hvs, [logical rows][2][256] as the device arrays), VRAM keeps a block cache per layer: physical
// block i = device rows [4 i, 4 i + 4) of kc / vc / ks / vs. pt[logical block] = physical block or -1 (not cached:
// readers fall back to the host row). Logical row g = region start row + owned row of the sequence. pt == nullptr:
// no streaming (device rows = logical rows, as before).
// K / V row pointers and scales of the sequence row r (region start rb) for kv head kvh. K4 (4-bit rows, kv4_mode):
// 128 bytes of nibbles per (row, kv head), the scale pointer at its 8 fp16 group scales (4 floats)
template <bool K4 = false>
__device__ __forceinline__ void kv_rowp(const KvMap& km, const uint8_t* kc, const uint8_t* vc, const float* ks,
                                        const float* vs, size_t rb, int r, int kvh, const uint8_t*& kp,
                                        const uint8_t*& vp, const float*& ksp, const float*& vsp) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    size_t row = (size_t)r;
    if (km.pt) {
        const size_t g = rb + (size_t)r;
        const int b = km.pt[g >> 2];
        if (b >= 0) row = (size_t)b * 4 + (g & 3);
        else { kc = km.hk; vc = km.hv; ks = km.hks; vs = km.hvs; row = g; }
    }
    kp = kc + (row * NKV + kvh) * HB;
    vp = vc + (row * NKV + kvh) * HB;
    ksp = ks + (row * NKV + kvh) * SF;
    vsp = vs + (row * NKV + kvh) * SF;
}
// a slot region's K / V / scale arrays (region start row rb)
template <bool K4 = false, typename P8, typename PF>  // (P8 / PF: the kernels' __restrict__ pointer parameters)
__device__ __forceinline__ void kv_region(size_t rb, P8& kc, P8& vc, PF& ks, PF& vs) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    kc += rb * NKV * HB; vc += rb * NKV * HB; ks += rb * NKV * SF; vs += rb * NKV * SF;
}
// ---- 4-bit K / V ([qfn-kv4-real]; design from the gate [qfn-kv4-gate])
// 8 nibbles (one 32-bit word: byte i = code 2i | code 2i + 1 << 4) -> 8 fp16 values (code - 7.5) x s in 4 half2 words,
// dims in order. 1024 + code is exact in fp16 (0x6400 | code), minus 1032 = code - 8 exact, then one rounding: (code - 8)
// s + s / 2 (hs = s / 2, exact)
__device__ __forceinline__ void n4x8_h(uint32_t w, __half2 s, __half2 hs, uint32_t* o) {
    const uint32_t x = w & 0x0F0F0F0Fu, y = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = __byte_perm(x, y, 0x5140), hi = __byte_perm(x, y, 0x7362);  // codes 0..3 / 4..7 as bytes
    const uint32_t p[4] = {__byte_perm(lo, 0x64u, 0x4140), __byte_perm(lo, 0x64u, 0x4342), __byte_perm(hi, 0x64u, 0x4140),
                           __byte_perm(hi, 0x64u, 0x4342)};
    const __half2 c8 = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));  // 1032
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half2 v = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p[i]), c8), s, hs);
        o[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
}
// one 32-dim group (16 bytes of nibbles) with its fp16 scale -> 32 fp16 values at dst (4 uint4, 16-byte aligned)
__device__ __forceinline__ void n4x32_st(uint4 w, unsigned short sb, __half* dst) {
    const __half sh = __ushort_as_half(sb);
    const __half2 s = __halves2half2(sh, sh), hs = __hmul2(s, __float2half2_rn(0.5f));
    uint32_t o[16];
    n4x8_h(w.x, s, hs, o); n4x8_h(w.y, s, hs, o + 4); n4x8_h(w.z, s, hs, o + 8); n4x8_h(w.w, s, hs, o + 12);
    uint4* d = reinterpret_cast<uint4*>(dst);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    d[2] = make_uint4(o[8], o[9], o[10], o[11]); d[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
// q (24 heads), k, v (2 heads) of row t: RMSNorm (1 + w) + partial RoPE (64 dims, rotate_half) -> qb [m][24 + 4][256]
// one 256-value row through the 4-bit format and back (FLASH_KV4_EMU), thread d holds value d; xs: 256 floats of smem.
// Block-uniform call (every thread of the block). Rotation: y = H D x / 16 (H Walsh-Hadamard, D random signs), its
// inverse x = D H y / 16.
__device__ __forceinline__ float kv4_sign(int d) { return ((unsigned)(d + 1) * 2654435761u) >> 31 ? -1.f : 1.f; }
__device__ float kv4_fwht(float v, int d, float* xs) {
    __syncthreads();
    xs[d] = v;
    for (int b = 1; b < HD; b <<= 1) {
        __syncthreads();
        const float a = xs[d], c = xs[d ^ b];
        __syncthreads();
        xs[d] = (d & b) ? c - a : a + c;
    }
    __syncthreads();
    return xs[d] * (1.f / 16.f);
}
#if QE_KV4_EMU
__device__ float kv4_emu_row(float x, int d, bool rot, float* xs, bool l8 = false) {
    const float hl = l8 ? 127.5f : 7.5f, top = l8 ? 255.f : 15.f;
    float y = rot ? kv4_fwht(x * kv4_sign(d), d, xs) : x;
    // group of 32 = this warp: absmax, then the clip ratio with the least squared error
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float best = INFINITY, out = 0.f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const float s = __half2float(__float2half(am * (1.f - 0.1f * c) / hl));
        float q = 0.f;
        if (s > 0.f) {
            const float n = fminf(fmaxf(floorf(y / s) + hl + 0.5f, 0.f), top);
            q = (n - hl) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; out = q; }
    }
    return rot ? kv4_fwht(out, d, xs) * kv4_sign(d) : out;
}
#endif
// the 4-bit code of value y (thread d of a 256-thread block holding dim d, rotated) in its group of 32 (= this warp):
// absmax, then the clip ratio (1, 0.9, 0.8, 0.7) whose fp16 scale gives the least squared error over the group; levels
// (code - 7.5) s, code = clamp(floor(y / s) + 8, 0, 15). A zero group: scale 0 (reads as zeros). A group with a NaN /
// Inf value: scale NaN, so the whole group reads as NaN and the fault propagates as in FP8 (guards see it). The
// warp sums are butterflies (every lane the same value: a + b = b + a), so the lanes agree on the clip.
// Saturating by construction: the group range is capped at KV4_VMAX (larger values clamp to the top level), so every
// dequantised K / V value has |x| <= 7.5 s <= KV4_VMAX = 2048 and the fp16 scale is finite. The readers' fp16 sums:
// k_qsa_pfsel's PVH tile (16 keys, P <= 1) <= 16 x 2048 = 32,768 < 65,504; its fp16 Q.K chains (QKH) are bounded by
// the q / k norm weights, checked at load (Worker::alloc_state, kv4_qkh_ok_; fp32 Q.K where the bound fails)
constexpr float KV4_VMAX = 2048.f;
__device__ __forceinline__ void kv4_code(float y, int& code, unsigned short& sb) {
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am = fminf(am, KV4_VMAX);
    float best = INFINITY;
    code = 8;
    sb = 0;
    if (__any_sync(0xffffffffu, !isfinite(y))) {  // (fmaxf / fminf drop NaN, the cap drops Inf: test the values themselves)
        sb = 0x7e00u;  // fp16 NaN
        return;
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const __half sh = __float2half(am * (1.f - 0.1f * c) / 7.5f);
        const float s = __half2float(sh);
        int n = 8;
        float q = 0.f;
        if (s > 0.f) {
            n = (int)fminf(fmaxf(floorf(y / s) + 8.f, 0.f), 15.f);
            q = ((float)n - 7.5f) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; code = n; sb = __half_as_ushort(sh); }
    }
}
// (q heads, k0, k1, v0, v1); owned rows also go to the fp8 cache. grid (28, m), 256 threads
// K4 (FLASH_KV_BITS=4): every row (q, k, v) is rotated after RoPE (kv4_fwht: q.k unchanged, V rotated back in the
// combine), owned k / v rows go to the 4-bit cache (K4 = false: master's FP8 writer)
// [q35-xll] q word format, head-aligned: per q head 43 words of 6 fp16 values (q / 16) + the exchange number s
// [q4int2-review L1] the tagged-word exchanges share their slots with the flag-based ones (raw fp16 / fp32 data): the tag
// word is a NaN pattern (0x7FC00000 | 22 bits of s) that finite data can never produce (fp32 quiet NaN, or an fp16 NaN in
// the high half of an fp16 pair); stale tagged words hold s - 2's tag
__device__ __forceinline__ unsigned xll_tag(unsigned s) { return 0x7FC00000u | (s & 0x003FFFFFu); }
constexpr int kQllHW = (HD + 5) / 6;                // words per head (43)
static_assert(NKV == 2, "[q4int2-review L15] the tagged q path assumes NKV == 2 (k_qsa_dec's group of NQ / NKV heads in qls)");
// [qfn4-xll-epoch] review L2: the tag holds 22 bits of s, so a word left in a slot from exchange s0 would pass as s0 +
// k 2^22 (same parity). Each tagged consumer of exchange s clears the tag words of the OTHER slot (written at s - 1,
// read by then on this card; the peers write it again only at s + 1, after this card's output of s), rows 0..7, so a
// slot only holds words of its last exchange (left: a run of > 2^22 exchanges with no tagged exchange of one parity)
constexpr int kXllRows = 8;  // rows of a tagged exchange (mr <= 8)
// [q35-xll] fused q send of k_qsa_prep (decode, the ranks of xll_ranks_ok): the q-head blocks also store their head's
// tagged words into every peer's slot (the words k_qxsend16_ll would store: same fp16 values)
// [qfn4-xllf3] xd[g] = peer g's receive buffer (nullptr: this card / no send); rw = words per row (QPC x kQllHW)
struct QllSend { float* xd[kXchgRanks] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int rw = 0; };
template <bool K4 = false>
// proj rows [q nqp heads (global qh0..)][gate local][k 2][v 2]; grid (nqp + 4, m)
__global__ void k_qsa_prep(const float* __restrict__ proj, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ qb, uint8_t* __restrict__ kc,
                           uint8_t* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, Plan p, int nqp, int qh0, MmPos mm,
                           const int* __restrict__ rpos = nullptr, const int* __restrict__ rbase = nullptr,
                           const int* __restrict__ rsl = nullptr, KvMap km = KvMap(), QllSend qsend = QllSend()) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[HD];
    const int hb = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int h = hb < nqp ? qh0 + hb : NQ + hb - nqp;  // q head (global) or NQ + {k0, k1, v0, v1}
    // batched rows (rpos / rbase, step_rows.cuh): the row's own position and KV region (first row of its slot)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    const int kvo = (nqp + (p.q1 - p.q0)) * HD;
    const float* src;
    const bf16* w = nullptr;
    if (h < NQ) { src = proj + (size_t)t * ld + hb * HD; w = qn; }
    else if (h < NQ + 2) { src = proj + (size_t)t * ld + kvo + (h - NQ) * HD; w = kn; }
    else src = proj + (size_t)t * ld + kvo + 2 * HD + (h - NQ - 2) * HD;
    float x = src[d];
    if (w) {
        const float ss = block_sum<256>(x * x, red);
        x = x * rsqrtf(ss / HD + EPS) * (1.f + __bfloat162float(w[d]));
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(mm, pos, i, rsl ? rsl[t] : -1);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
    }
    if constexpr (K4) x = kv4_fwht(x * kv4_sign(d), d, xs);  // (block-uniform: every block of the launch)
    qb[((size_t)t * (NQ + 4) + h) * HD + d] = x;
    if (qsend.xseq && h < NQ) {  // [q35-xll] this head's tagged q words to every peer (block-uniform branch)
        __shared__ float qx[HD];
        qx[d] = x;
        __syncthreads();
        if (d < kQllHW) {
            const unsigned s = *qsend.xseq + 1;
            constexpr float k = 1.f / 16.f;
            unsigned u[3];
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const int c = 6 * d + 2 * j;
                u[j] = c < HD ? f2h2(qx[c] * k, qx[c + 1] * k) : 0u;
            }
            // (slot_floats = ngpu x XROWS x qper, rank_off = rank x XROWS x qper: k_qxsend16_ll's slot of this sender)
#pragma unroll
            for (int g = 0; g < kXchgRanks; g++) {
                if (!qsend.xd[g]) continue;
                uint4* dst = reinterpret_cast<uint4*>(qsend.xd[g] + (size_t)(s & qsend.slot_mask) * qsend.slot_floats + qsend.rank_off) +
                             (size_t)t * qsend.rw + hb * kQllHW + d;
                asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(xll_tag(s)) : "memory");
            }
        }
    }
    if (h >= NQ) {  // k / v -> cache if owned (fp8 e4m3, scale per (row, head))
        const int row = own_row(p, pos);
        if (row < 0) return;
        if constexpr (K4) {  // 4-bit: nibble byte d / 2 from the even threads, the group's fp16 scale from lane 0 of each warp
            int n;
            unsigned short sb;
            kv4_code(x, n, sb);
            const int n1 = __shfl_down_sync(0xffffffffu, n, 1);
            const uint8_t byte = (uint8_t)(n | (n1 << 4));
            const int kvh = (h - NQ) & 1;
            const bool isk = h < NQ + 2;
            const bool wb = !(d & 1), ws = (d & 31) == 0;
            if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
                const size_t g = rb0 + (size_t)row;
                if (wb) __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * (HD / 2) + (d >> 1), byte);
                if (ws) __stwt(reinterpret_cast<unsigned short*>(isk ? km.hks : km.hvs) + (g * NKV + kvh) * 8 + (d >> 5), sb);
                const int b = km.pt[g >> 2];
                if (b < 0) return;
                const size_t pr = (size_t)b * 4 + (g & 3);
                if (wb) (isk ? kc : vc)[(pr * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
                if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[(pr * NKV + kvh) * 8 + (d >> 5)] = sb;
                return;
            }
            if (wb) (isk ? kc : vc)[((size_t)row * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
            if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[((size_t)row * NKV + kvh) * 8 + (d >> 5)] = sb;
            return;
        }
#if QE_KV4_EMU
        if (const int em = g_kv4emu; em & (h < NQ + 2 ? 1 : 2)) x = kv4_emu_row(x, d, !(em & 4) && !((em & 16) && h >= NQ + 2), xs, em & 8);
#endif
        const float mx = block_max<256>(fabsf(x), red);
        const float sc = mx > 0.f ? mx / 448.f : 1.f;
        const int kvh = (h - NQ) & 1;
        const bool isk = h < NQ + 2;
        __nv_fp8_e4m3 q8(x / sc);
        const uint8_t q8b = *reinterpret_cast<uint8_t*>(&q8);
        if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
            const size_t g = rb0 + (size_t)row;
            __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * HD + d, q8b);
            if (d == 0) __stwt((isk ? km.hks : km.hvs) + g * NKV + kvh, sc);
            const int b = km.pt[g >> 2];
            if (b < 0) return;
            const size_t pr = (size_t)b * 4 + (g & 3);
            (isk ? kc : vc)[(pr * NKV + kvh) * HD + d] = q8b;
            if (d == 0) (isk ? ks : vs)[pr * NKV + kvh] = sc;
            return;
        }
        (isk ? kc : vc)[((size_t)row * NKV + kvh) * HD + d] = q8b;
        if (d == 0) (isk ? ks : vs)[row * NKV + kvh] = sc;
    }
}
// thread d of the 128 stores its value kr of the pooled key at kp: bf16, or (K8, FLASH_IDX_BITS=8) INT8 with the
// key's scale behind the 128 values (attention_key8.h). Every thread of the block must call it (a block reduction)
template <int K8>
__device__ __forceinline__ void idx_key_put(bf16* kp, int d, float kr, float* red) {
    if (!K8) {
        kp[d] = __float2bfloat16(kr);
        return;
    }
    const float sc = qe_idx8::scale_of(block_max<IDX_HD>(fabsf(kr), red));
    reinterpret_cast<signed char*>(kp)[d] = (signed char)qe_idx8::quant(kr, sc);
    if (d == 0) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(kp) + qe_idx8::SCALE_OFF) = make_uint4(__float_as_uint(sc), 0u, 0u, 0u);
}
// a key record's scale (K8)
__device__ __forceinline__ float idx_key_scale(const bf16* kp) { return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(kp) + qe_idx8::SCALE_OFF); }
// indexer: q heads (layernorm 1 + w, RoPE at pos), raw key into the tail ring; a completed block of 4 is pooled
// (mean, layernorm, RoPE at the block start) and stored by its owner. Rows in order: one block, 128 threads.
template <int K8 = 0>
__global__ void k_idx_prep(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ iq, float* __restrict__ tail,
                           bf16* __restrict__ ikb, Plan p, int m, MmPos mm, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x;
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * KS;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int pos) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(mm, pos, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int t = 0; t < m; t++) {
        const int pos = *pos0 + t;
        for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
        const float rk = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
        tail[(pos & (IDX_TAIL - 1)) * IDX_HD + d] = rk;
        __syncthreads();
        if ((pos & 3) == 3) {
            float s = 0.f;
            for (int i = 0; i < 4; i++) s += tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
            const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
            const float kr = norm_rope(pooled, kn, pos - 3);
            const int row = own_row(p, pos - 3);
            if (row >= 0) idx_key_put<K8>(ikb + (size_t)(row >> 2) * KS, d, kr, red);
        }
        __syncthreads();
    }
}
// Row-parallel k_idx_prep for prefill chunks: grid m, block t does the q heads of row t and, when pos_t closes a
// block of 4, its pooled key (raw keys of earlier rows from ip or, before the chunk, from tail). The tail update
// (last raw keys of the chunk) is k_idx_tail, launched after.
template <int K8 = 0>
__global__ void k_idx_prep_rows(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                const int* __restrict__ pos0, float* __restrict__ iq, const float* __restrict__ tail,
                                bf16* __restrict__ ikb, Plan p, MmPos mm, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x, t = blockIdx.x;
    const int pos = *pos0 + t;
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * KS;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int ps) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(mm, ps, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
    if ((pos & 3) == 3) {
        float s = 0.f;
        for (int i = 0; i < 4; i++) {
            const int tt = t - i;
            s += tt >= 0 ? __bfloat162float(__float2bfloat16(ip[(size_t)tt * ld + IDX_NH * IDX_HD + d])) : tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
        }
        const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
        const float kr = norm_rope(pooled, kn, pos - 3);
        const int row = own_row(p, pos - 3);
        if (row >= 0) idx_key_put<K8>(ikb + (size_t)(row >> 2) * KS, d, kr, red);
    }
}
__global__ void k_idx_tail(const float* __restrict__ ip, int ld, const int* __restrict__ pos0, float* __restrict__ tail, int m) { QE_IDLE_PROBE_SITE;
    const int d = threadIdx.x;
    // every row (a verify step's accepted rows can be any prefix of them), the last IDX_TAIL of a prefill chunk
    for (int t = max(0, m - IDX_TAIL); t < m; t++)
        tail[((*pos0 + t) & (IDX_TAIL - 1)) * IDX_HD + d] = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
}
// Partial attention of all 24 q heads over the keys this card owns with position <= pos_t (short context:
// every key selected). out row [24][HD + 2]: unnormalized sum, max, sum of exp. grid (24, m), 256 threads.
__global__ void k_qsa_attn(const float* __restrict__ qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                           const float* __restrict__ ks, const float* __restrict__ vs, const int* __restrict__ pos0,
                           float* __restrict__ out, Plan p, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[HD];
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][HD];
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int kvh = h / (NQ / NKV);
    const int pos = *pos0 + t;
    qs[threadIdx.x] = qb[((size_t)t * (NQ + 4) + h) * HD + threadIdx.x] * (1.f / 16.f);
    __syncthreads();
    float q8[8];
#pragma unroll
    for (int e = 0; e < 8; e++) q8[e] = qs[lane * 8 + e];
    float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // owned positions <= pos: rows 0..nrows-1 where row r <-> position (r / own) * period + own0 + r % own
    const int nper = pos / p.period, rem = pos % p.period - p.own0;
    const int nrows = nper * p.own + (rem < 0 ? 0 : min(rem + 1, p.own));
    for (int r = warp; r < nrows; r += 8) {
        const uint8_t* kr = kc + ((size_t)r * NKV + kvh) * HD + lane * 8;
        const uint2 kw = *reinterpret_cast<const uint2*>(kr);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) s += q8[e] * float(*reinterpret_cast<const __nv_fp8_e4m3*>(kb + e));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= ks[r * NKV + kvh];
        const float nm = fmaxf(mx, s);
        const float c = __expf(mx - nm), e1 = __expf(s - nm);
        l = l * c + e1;
        const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
        const float vsc = vs[r * NKV + kvh] * e1;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * float(*reinterpret_cast<const __nv_fp8_e4m3*>(vb + e));
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = l; }
#pragma unroll
    for (int e = 0; e < 8; e++) wacc[warp][lane * 8 + e] = acc[e];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float* o = out + ((size_t)t * NQ + h) * (HD + 2);
    float a = 0.f, L = 0.f;
    for (int w = 0; w < 8; w++) {
        const float c = wm[w] == -INFINITY ? 0.f : __expf(wm[w] - M);
        a += c * wacc[w][threadIdx.x];
        L += c * wl[w];
    }
    o[threadIdx.x] = a;
    if (threadIdx.x == 0) { o[HD] = M; o[HD + 1] = L; }
}
