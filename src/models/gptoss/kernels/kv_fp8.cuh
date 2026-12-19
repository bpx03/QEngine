// gpt-oss kernels: 8-bit K/V of the full-attention layers (round 11, GPTOSS_KV=fp8). Lines 2427-2917 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: kv8_scale, kv8_code, kv12_scale, kv12_code, kv12_nib, kv8_had, kv8_sign, k_kv_sim, k_kv_pack, mma_s8, k_attn8, k_attn_comb8, k_kv_f32 and more (each top-level name is in the piece).
// A piece of kernels.cuh, included there inside namespace gptoss after prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- 8-bit K/V of the full-attention layers (round 11, GPTOSS_KV=fp8)
// A stored K or V vector (one key, one KV head, 64 dims) is 64 int8 codes in [-127, 127] and one scale: value =
// code * scale. The scale is max|x| / 127 rounded up to 4 significant bits, so code * scale has <= 11 significant bits:
// it is an fp16 value (the prefill flash attention's operands) as long as it lies in fp16's normal range (a vector
// with max|x| in about [6e-5, 65504]; outside it the fp16 operand is rounded / saturated, as the bf16 store's is).
// The decode attention uses the codes as integers and the scale as a factor of the sum. A vector of zeros (or one
// below 2^-126) gets the scale 0 and codes 0; a non-finite element saturates (the code is clamped).
__device__ __forceinline__ float kv8_scale(float amax) {
    if (!(amax > 0.f)) return 0.f;   // codes 0 (kv8_code), value 0; a scale of 1 would take part in k_attn8's tile normalisation of p * V scale
    amax = fminf(amax, 3.0e38f);
    const uint32_t b = (__float_as_uint(amax * (1.f / 127.f)) + 0x000fffffu) & 0xfff00000u;
    return __uint_as_float(b);
}
__device__ __forceinline__ int kv8_code(float x, float s) {
    const float c = s > 0.f ? rintf(x / s) : 0.f;
    return (int)fminf(fmaxf(c == c ? c : 0.f, -127.f), 127.f);
}
// 12-bit K (round 12, GPTOSS_KV=k12): code in [-2047, 2047] = 16 * hi + lo with hi = code >> 4 in the int8 plane
// (the 8-bit store's K rows) and lo = code & 15 in a nibble plane; the scale is a power of two >= max|x| / 2047, so
// code * scale has <= 11 significant bits and is an fp16 value as the 8-bit codes are (same range condition).
// Nibble plane of a (row, KV head): 8 words; word 4 * hf + c holds the nibbles of dims 32 hf + 4 c + e at bits 4 e
// and of dims 32 hf + 16 + 4 c + e at bits 16 + 4 e (e = 0..3): one word is the two B registers of a lane of the
// decode kernel's score MMA.
__device__ __forceinline__ float kv12_scale(float amax) {
    if (!(amax > 0.f)) return 0.f;
    amax = fminf(amax, 3.0e38f);
    const uint32_t b = (__float_as_uint(amax * (1.f / 2047.f)) + 0x007fffffu) & 0xff800000u;
    return __uint_as_float(b);
}
__device__ __forceinline__ int kv12_code(float x, float s) {
    const float c = s > 0.f ? rintf(x / s) : 0.f;
    return (int)fminf(fmaxf(c == c ? c : 0.f, -2047.f), 2047.f);
}
// 4 nibbles (16 bits) -> 4 bytes 0..15
__device__ __forceinline__ uint32_t kv12_nib(uint32_t x) {
    x = (x | (x << 8)) & 0x00ff00ffu;
    return (x | (x << 4)) & 0x0f0f0f0fu;
}
// Quality emulation (GPTOSS_KV=fp8sim): the rows just written to the bf16 store are replaced by their 8-bit values
// (rounded to bf16 again: a little worse than the real store). One warp per (row, KV head, K | V).
// posp: decode rows (row = posp[MAXR + i] + posp[i]); null: rows row0 + i.
// the vector as a warp holds it (lane: dims lane and lane + 32) times the 64-point Hadamard matrix / 8 (its own inverse)
__device__ __forceinline__ void kv8_had(float& a, float& b, int lane) {
    const float t = a + b;
    b = a - b;
    a = t;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, o), ob = __shfl_xor_sync(0xffffffffu, b, o);
        a = (lane & o) ? oa - a : a + oa;
        b = (lane & o) ? ob - b : b + ob;
    }
    a *= 0.125f;
    b *= 0.125f;
}
__device__ __forceinline__ float kv8_sign(int d) { return ((0x9E3779B9u * (unsigned)(d + 1)) >> 15 & 1u) ? -1.f : 1.f; }
__global__ void __launch_bounds__(256) k_kv_sim(bf16* Kd, bf16* Vd, int kvn, const int* posp, int row0, int n, int mode) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n * kvn * 2) return;
    const int i = w / (kvn * 2), hv = w % (kvn * 2), kh = hv >> 1;
    if (!(mode >> (hv & 1) & 1)) return;   // bit 0: K, bit 1: V, bit 2: quantise in the rotated basis
    const size_t row = posp ? (size_t)posp[MAXR + i] + (size_t)posp[i] : (size_t)row0 + i;
    bf16* v = ((hv & 1) ? Vd : Kd) + (row * kvn + kh) * 64;
    float a = bf2f(v[lane]), b = bf2f(v[lane + 32]);
    const float sa = kv8_sign(lane), sb = kv8_sign(lane + 32);
    if (mode & 4) {
        a *= sa;
        b *= sb;
        kv8_had(a, b, lane);
    }
    float am = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = kv8_scale(am);
    a = (float)kv8_code(a, s) * s;
    b = (float)kv8_code(b, s) * s;
    if (mode & 4) {
        kv8_had(a, b, lane);
        a *= sa;
        b *= sb;
    }
    v[lane] = __float2bfloat16_rn(a);
    v[lane + 32] = __float2bfloat16_rn(b);
}
// The 8-bit store (GPTOSS_KV=fp8). Vectors are stored in a rotated basis: x' = (x o sign) H / 8 with the 64-point
// Hadamard matrix H (kv8_had), which spreads a vector's large elements over all dims before the 8-bit rounding
// (measured: KL to the bf16 store 3x lower than without). q is rotated the same way, so q' . k' = q . k; the
// attention output of rotated V is the rotated output: the combine (decode) / the kernel's end (prefill) turn it back.
// Rows [row][kvn][64] of int8 for K and for V, S[row][kvn] = (bf16 bits of the K scale) | (bf16 bits of the V scale) << 16.
// k_kv_pack: one warp per (row, q head | KV head x K | V): q heads are rotated in place (fp32), K / V rows come from
// bf16 staging rows and go to the store. posp: decode step (staging row i, store row posp[MAXR + i] + posp[i]);
// null: staging rows srow0 + i, store rows row0 + i (prefill). nq = 0: K / V only; kvn = 0: q rows only.
__global__ void __launch_bounds__(256) k_kv_pack(const bf16* Ks, const bf16* Vs, float* Q, int nq, int kvn, const int* posp,
                                                 int srow0, int row0, int n, int8_t* K8, int8_t* V8, uint32_t* S, uint32_t* K4 = nullptr) {
    const size_t w = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, per = nq + 2 * kvn;
    if (w >= (size_t)n * per) return;
    const int i = (int)(w / per), j = (int)(w % per);
    const float sa = kv8_sign(lane), sb = kv8_sign(lane + 32);
    if (j < nq) {
        float* qp = Q + ((size_t)i * nq + j) * 64;
        float a = qp[lane] * sa, b = qp[lane + 32] * sb;
        kv8_had(a, b, lane);
        qp[lane] = a;
        qp[lane + 32] = b;
        return;
    }
    const int kh = (j - nq) >> 1, isv = (j - nq) & 1;
    const size_t srow = posp ? (size_t)i : (size_t)srow0 + i, row = posp ? (size_t)posp[MAXR + i] + (size_t)posp[i] : (size_t)row0 + i;
    const bf16* src = (isv ? Vs : Ks) + (srow * kvn + kh) * 64;
    float a = bf2f(src[lane]) * sa, b = bf2f(src[lane + 32]) * sb;
    kv8_had(a, b, lane);
    float am = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    int8_t* dst = (isv ? V8 : K8) + (row * kvn + kh) * 64;
    if (K4 && !isv) {   // 12-bit K: high 8 bits to the int8 plane, low nibbles to the nibble plane
        const float sc = kv12_scale(am);
        const int ca = kv12_code(a, sc), cb = kv12_code(b, sc);
        dst[lane] = (int8_t)(ca >> 4);
        dst[lane + 32] = (int8_t)(cb >> 4);
        const int shn = 16 * (lane >> 4) + 4 * (lane & 3);   // the lane's dims: lane (word (lane & 15) >> 2) and lane + 32 (word 4 + ...)
        uint32_t wa = (uint32_t)(ca & 15) << shn, wb = (uint32_t)(cb & 15) << shn;
        wa |= __shfl_xor_sync(0xffffffffu, wa, 1);
        wb |= __shfl_xor_sync(0xffffffffu, wb, 1);
        wa |= __shfl_xor_sync(0xffffffffu, wa, 2);
        wb |= __shfl_xor_sync(0xffffffffu, wb, 2);
        wa |= __shfl_xor_sync(0xffffffffu, wa, 16);
        wb |= __shfl_xor_sync(0xffffffffu, wb, 16);
        if (lane < 16 && (lane & 3) == 0) {
            uint32_t* nd = K4 + (row * kvn + kh) * 8;
            nd[lane >> 2] = wa;
            nd[4 + (lane >> 2)] = wb;
        }
        if (lane == 0) ((uint16_t*)(S + row * kvn + kh))[0] = (uint16_t)(__float_as_uint(sc) >> 16);
        return;
    }
    const float sc = kv8_scale(am);
    dst[lane] = (int8_t)kv8_code(a, sc);
    dst[lane + 32] = (int8_t)kv8_code(b, sc);
    if (lane == 0) ((uint16_t*)(S + row * kvn + kh))[isv] = (uint16_t)(__float_as_uint(sc) >> 16);
}
__device__ __forceinline__ void mma_s8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Decode attention of a full layer over the 8-bit store, on int8 tensor cores. Block = (KV head, split, step row), as
// k_attn; output: the same partials (m, l, o[64]) per (query head, split), o in the rotated basis (k_attn_comb8).
// Keys go in tiles of 32 counted from the sequence's first key; a split is a run of whole tiles (rule by the row's
// own key count only: nt tiles, ns = min(NSPLIT, ceil(nt / 8)) splits of ceil(nt / ns) tiles), a warp takes every 8th
// tile of its split. A row's result does not depend on the other rows of the step or on where its sequence lies.
// Lane = (g = lane >> 2, c = lane & 3). Per tile:
//  - scores: q of query head g as two signed 8-bit limbs (value = (256 hi + lo) qmax / 32512: 16 bits of the head's
//    largest |q|; against the 8-bit K this adds about 1 % to a score's error) are MMA rows g and g + 8, the
//    K bytes are the B operand straight from memory (column j of group n = key 8 n + (j >> 1) + 4 (j & 1), so the
//    lane ends up with the scores of keys 8 n + c and 8 n + 4 + c); the integer sums are exact (|sum| <= 2.7e8;
//    their fp32 form rounds above 2^24, at 6e-8 of the value); times the key's K scale;
//  - softmax inside the tile (max mt, p = exp(s - mt)), p times the key's V scale, normalised by the tile's largest
//    and split into two limbs the same way (error <= 2^-16 of the tile's largest weight);
//  - P.V: MMA rows = (limb, head of a pair, dim slot d of 4), k = (key slot, d): a lane's A bytes are its head's
//    limbs at byte d, the B operand is a 4-dim word of V straight from memory; C = sums for dims 4 n + d. A lane
//    gets the limbs of the 4 heads 2 hp + (g >> 2) by shuffles and holds their dims 32 half + 8 c + 4 b + (g & 3);
//  - the tile joins the running (m, l, o) as in the online softmax of k_attn_pf.
// The last tile may reach up to 31 rows past the sequence's last key: those bytes are read (the store has 32 rows of
// slack) and never used (their scores are NEG_INF, their limbs 0).
// K12 = 1 (GPTOSS_KV=k12): K codes of 12 bits; the nibble plane K4 goes through a second score MMA with the same q
// limbs (bytes 0..15 are int8 values), score = (16 * sum over the int8 plane + sum over the nibbles) * q scale * K scale.
template <int K12>
__global__ void __launch_bounds__(256) k_attn8(const float* q, const int8_t* K8, const int8_t* V8, const uint32_t* S, int kvn,
                                               const int* posp, float* apart, const uint32_t* K4 = nullptr) {
    __shared__ float sm[8][8], sl[8][8];
    __shared__ float so[8][512];
    const int kh = blockIdx.x, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int pos = posp[blockIdx.z];
    const size_t kbase = (size_t)posp[MAXR + blockIdx.z];
    q += (size_t)blockIdx.z * kvn * 512;
    apart += (size_t)blockIdx.z * kvn * 8 * NSPLIT * APW;
    float* ap = apart + ((size_t)(kh * 8) * NSPLIT + split) * APW;   // + head * NSPLIT * APW
    const int nt = (pos + 32) >> 5, ns = min(NSPLIT, (nt + 7) >> 3), per = (nt + ns - 1) / ns;
    const int t0 = split * per, t1 = min(nt, t0 + per);
    if (t0 >= t1) {
        if (threadIdx.x < 8) {
            float* p = ap + (size_t)threadIdx.x * NSPLIT * APW;
            p[0] = NEG_INF;
            p[1] = 0.f;
        }
        return;
    }
    float m = NEG_INF, l = 0.f, o[4][2][2];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i >> 2][(i >> 1) & 1][i & 1] = 0.f;
    if (t0 + warp < t1) {
        // q limbs of head g: dims 32 half + 16 j + 4 c + i
        uint32_t qa[2][4];
        float qs;
        {
            float qv[16], qm = 0.f;
            const float4* qp = (const float4*)(q + (kh * 8 + g) * 64);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 v = qp[(i >> 1) * 8 + (i & 1) * 4 + c];
                qv[4 * i] = v.x;
                qv[4 * i + 1] = v.y;
                qv[4 * i + 2] = v.z;
                qv[4 * i + 3] = v.w;
                qm = fmaxf(fmaxf(qm, fmaxf(fabsf(v.x), fabsf(v.y))), fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
            qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
            qm = fminf(qm, 3.0e38f);
            const float qi = qm > 0.f ? 32512.f / qm : 0.f;
            qs = qm * (0.125f / 32512.f);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t hi = 0, lo = 0;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float r = rintf(qv[4 * i + e] * qi);
                    const int v = max(-32512, min(32512, (int)(r == r ? r : 0.f)));
                    const int vh = (v + 128) >> 8;   // v = 256 vh + vl, vh in [-127, 127], vl in [-128, 127]
                    hi |= (uint32_t)(vh & 0xff) << (8 * e);
                    lo |= (uint32_t)((v - 256 * vh) & 0xff) << (8 * e);
                }
                qa[i >> 1][(i & 1) * 2] = hi;
                qa[i >> 1][(i & 1) * 2 + 1] = lo;
            }
        }
        const size_t kst = (size_t)kvn * 64;
        const int sh = 8 * (g & 3), ks = (g >> 1) + 4 * (g & 1);
        for (int tt = t0 + warp; tt < t1; tt += 8) {
            const size_t r0 = kbase + (size_t)tt * 32;
            const int8_t* kp = K8 + (r0 * kvn + kh) * 64;
            const int8_t* vp = V8 + (r0 * kvn + kh) * 64;
            const uint32_t* sp = S + r0 * kvn + kh;
            float sc[4][2], vs[4][2];
            uint32_t vw[4][2][2];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                int cc[4] = {0, 0, 0, 0};
                const uint32_t* kw = (const uint32_t*)(kp + (size_t)(8 * n + ks) * kst);
#pragma unroll
                for (int hf = 0; hf < 2; hf++) mma_s8(cc, qa[hf][0], qa[hf][1], qa[hf][2], qa[hf][3], kw[hf * 8 + c], kw[hf * 8 + 4 + c]);
                int cl[4] = {0, 0, 0, 0};
                if (K12) {
                    const uint32_t* nw = K4 + ((r0 + 8 * n + ks) * kvn + kh) * 8;
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        const uint32_t w = nw[hf * 4 + c];
                        mma_s8(cl, qa[hf][0], qa[hf][1], qa[hf][2], qa[hf][3], kv12_nib(w & 0xffffu), kv12_nib(w >> 16));
                    }
                }
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const int slot = 8 * n + 4 * b + c;
                    const uint32_t sw = sp[(size_t)slot * kvn];
                    const bool valid = tt * 32 + slot <= pos;
                    sc[n][b] = valid ? (K12 ? (float)(cc[b] * 256 + cc[2 + b]) * 16.f + (float)(cl[b] * 256 + cl[2 + b]) : (float)(cc[b] * 256 + cc[2 + b])) * qs * __uint_as_float((sw & 0xffffu) << 16) : NEG_INF;
                    vs[n][b] = valid ? __uint_as_float(sw & 0xffff0000u) : 0.f;
                    const uint32_t* vq = (const uint32_t*)(vp + (size_t)slot * kst);
                    vw[n][b][0] = vq[g];
                    vw[n][b][1] = vq[8 + g];
                }
            }
            float mt = NEG_INF;
#pragma unroll
            for (int n = 0; n < 4; n++) mt = fmaxf(mt, fmaxf(sc[n][0], sc[n][1]));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            float lt = 0.f, xm = 0.f;
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const float p = sc[n][b] > NEG_INF ? expf(sc[n][b] - mt) : 0.f;
                    lt += p;
                    sc[n][b] = p * vs[n][b];   // from here: the weight times the V scale
                    xm = fmaxf(xm, sc[n][b]);
                }
            lt += __shfl_xor_sync(0xffffffffu, lt, 1);
            lt += __shfl_xor_sync(0xffffffffu, lt, 2);
            xm = fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, 1));
            xm = fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, 2));
            xm = fminf(xm, 3.0e38f);
            const float xi = xm > 0.f ? 32512.f / xm : 0.f;
            uint32_t pw[4];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const float ra = rintf(sc[n][0] * xi), rb = rintf(sc[n][1] * xi);
                const int v0 = max(0, min(32512, (int)(ra == ra ? ra : 0.f))), v1 = max(0, min(32512, (int)(rb == rb ? rb : 0.f)));
                const int h0 = (v0 + 128) >> 8, h1 = (v1 + 128) >> 8;   // v = 256 h + l, h in [0, 127], l in [-128, 127]
                pw[n] = (uint32_t)h0 | (uint32_t)((v0 - 256 * h0) & 0xff) << 8 | (uint32_t)h1 << 16 | (uint32_t)((v1 - 256 * h1) & 0xff) << 24;
            }
            const float mn = fmaxf(m, mt);
            const float fa = expf(m - mn), ft = expf(mt - mn);
            l = l * fa + lt * ft;
            m = mn;
            const float f2 = ft * xm * (1.f / 32512.f);
#pragma unroll
            for (int hp = 0; hp < 4; hp++) {
                const int src = (2 * hp + (g >> 2)) * 4 + c;
                const float fah = __shfl_sync(0xffffffffu, fa, src), f2h = __shfl_sync(0xffffffffu, f2, src);
                int cc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint32_t w = __shfl_sync(0xffffffffu, pw[n], src);
                    const uint32_t a0 = (w & 0xffu) << sh, a1 = ((w >> 8) & 0xffu) << sh, a2 = ((w >> 16) & 0xffu) << sh, a3 = (w >> 24) << sh;
                    mma_s8(cc[0], a0, a1, a2, a3, vw[n][0][0], vw[n][1][0]);
                    mma_s8(cc[1], a0, a1, a2, a3, vw[n][0][1], vw[n][1][1]);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) o[hp][i >> 1][i & 1] = o[hp][i >> 1][i & 1] * fah + f2h * (float)(cc[i >> 1][i & 1] * 256 + cc[i >> 1][2 + (i & 1)]);
            }
        }
    }
    if (c == 0) {
        sm[warp][g] = m;
        sl[warp][g] = l;
    }
#pragma unroll
    for (int i = 0; i < 16; i++) so[warp][((2 * (i >> 2) + (g >> 2)) << 6) + 32 * ((i >> 1) & 1) + 8 * c + 4 * (i & 1) + (g & 3)] = o[i >> 2][(i >> 1) & 1][i & 1];
    __syncthreads();
    for (int e = threadIdx.x; e < 512; e += 256) {
        const int h2 = e >> 6;
        float M = NEG_INF;
        for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w][h2]);
        float L = 0.f, O = 0.f;
        for (int w = 0; w < 8; w++)
            if (sm[w][h2] > NEG_INF) {
                const float f = expf(sm[w][h2] - M);
                L += sl[w][h2] * f;
                O += so[w][e] * f;
            }
        float* p = ap + (size_t)h2 * NSPLIT * APW;
        p[2 + (e & 63)] = O;
        if ((e & 63) == 0) {
            p[0] = M;
            p[1] = L;
        }
    }
}
// combine of k_attn8's partials: the splits of the row (k_attn8's rule), the sink, the turn back from the rotated
// basis (o = (o' H / 8) o sign), bf16
__global__ void __launch_bounds__(64) k_attn_comb8(const float* apart, const float* sinks, const int* posp, bf16* ao) {
    __shared__ float sO[64];
    const int qh = blockIdx.x, d = threadIdx.x;
    apart += (size_t)blockIdx.y * gridDim.x * NSPLIT * APW;
    ao += (size_t)blockIdx.y * gridDim.x * 64;
    const int nt = (posp[blockIdx.y] + 32) >> 5, nsp = min(NSPLIT, (nt + 7) >> 3);
    const float* ap = apart + (size_t)qh * NSPLIT * APW;
    float M = NEG_INF;
    for (int s = 0; s < nsp; s++) M = fmaxf(M, ap[s * APW]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < nsp; s++)
        if (ap[s * APW] > NEG_INF) {
            const float f = expf(ap[s * APW] - M);
            L += ap[s * APW + 1] * f;
            O += ap[s * APW + 2 + d] * f;
        }
    sO[d] = O;
    __syncthreads();
    float u = 0.f;
#pragma unroll 8
    for (int j = 0; j < 64; j++) u += (__popc(d & j) & 1) ? -sO[j] : sO[j];
    u *= 0.125f * kv8_sign(d);
    ao[qh * 64 + d] = __float2bfloat16_rn(u / (L + expf(sinks[qh] - M)));
}
// one KV head of n contiguous bf16 rows as fp32 [n][64]
__global__ void k_kv_f32(const bf16* Kb, int kvn, int kh, int n, float* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * 64) return;
    out[i] = bf2f(Kb[((i >> 6) * kvn + kh) * 64 + (i & 63)]);
}
// Qg[(t * 8 + hh)][64] = Qf[t0 + t][(kh * 8 + hh)][64]
__global__ void k_gather_q(const float* Qf, int nq, int kh, int t0, int nt, float* Qg) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)nt * 512) return;
    Qg[i] = Qf[(size_t)(t0 + i / 512) * nq * 64 + kh * 512 + (i % 512)];
}
// Scores S [nt * 8][Lk] (raw q.k) -> probabilities in place: scale 1/8, causal (and window) mask, the sink in the
// denominator only. Row r = t * 8 + hh is query position qpos0 + t; column j is key position kpos0 + j.
// The rows are left unnormalised: rinv[r] = 1 / (sum + exp(sink - max)) is applied to the 64 outputs of the row
// after the P.V product (k_scatter_ao), which saves a third pass over S.
__global__ void __launch_bounds__(256) k_softmax_rows(float* S, int Lk, int kpos0, int qpos0, int sliding,
                                                      const float* sinks, float* rinv) {
    __shared__ float red[8];
    const int r = blockIdx.x, t = r >> 3, hh = r & 7;
    float* s = S + (size_t)r * Lk;
    const int qp = qpos0 + t;
    const int j0 = sliding ? max(0, qp - 127 - kpos0) : 0, j1 = min(Lk, qp - kpos0 + 1);
    float m = NEG_INF;
    for (int j = j0 + threadIdx.x; j < j1; j += 256) m = fmaxf(m, s[j]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int k = 1; k < 8; k++) m = fmaxf(m, red[k]);
    m *= 0.125f;
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < Lk; j += 256) {
        const float e = (j >= j0 && j < j1) ? expf(s[j] * 0.125f - m) : 0.f;
        s[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.f;
    for (int k = 0; k < 8; k++) sum += red[k];
    if (threadIdx.x == 0) rinv[r] = 1.f / (sum + expf(sinks[hh] - m));
}
// AO[t0 + t][(kh * 8 + hh)][64] = bf16(Og[t * 8 + hh][64] * rinv[t * 8 + hh])
__global__ void k_scatter_ao(const float* Og, const float* rinv, int ncol, int kh, int t0, int nt, bf16* AO) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)nt * 512) return;
    AO[(size_t)(t0 + i / 512) * ncol + kh * 512 + (i % 512)] = __float2bfloat16_rn(Og[i] * rinv[i >> 6]);
}
// out[i] = p0 + p1 + p2 + p3 in rank order (null = skipped): the owner's sum of a reduce-scatter
__global__ void k_sum_parts(float* out, const float* p0, const float* p1, const float* p2, const float* p3, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    if (p0) s += p0[i];
    if (p1) s += p1[i];
    if (p2) s += p2[i];
    if (p3) s += p3[i];
    out[i] = s;
}
// X[t][i] += bias[i] for T rows of width N
__global__ void k_bias_rows(float* X, const bf16* bias, int T, int N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * N) return;
    X[i] += bf2f(bias[i % N]);
}
// out[r] = X[rows[r]] (bf16 rows of 2880, 16 B units)
__global__ void k_gather_rows(const bf16* X, const int* rows, int n, bf16* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * 360) return;
    const size_t r = i / 360, u = i % 360;
    ((uint4*)out)[i] = ((const uint4*)(X + (size_t)rows[r] * 2880))[u];
}
// MXFP4 rows -> bf16 (exact): one thread per 16 B block (32 values)
__global__ void k_deq(const uint8_t* cod, int nrows, int KB, bf16* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)nrows * KB) return;
    const uint8_t* rec = cod + (i / KB) * mx_rs(KB);
    const int bq = (int)(i % KB);
    const uint4 c = *(const uint4*)(rec + bq * 16);
    const float sc = mx_scale((uint8_t)mx_sbyte(rec, KB, bq));
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
    __align__(16) bf16 o[32];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t w = cw[j];
        const float2 e04 = fp4pair(w), e15 = fp4pair(w >> 4), e26 = fp4pair(w >> 8), e37 = fp4pair(w >> 12);
        o[8 * j] = __float2bfloat16_rn(e04.x * sc);
        o[8 * j + 1] = __float2bfloat16_rn(e15.x * sc);
        o[8 * j + 2] = __float2bfloat16_rn(e26.x * sc);
        o[8 * j + 3] = __float2bfloat16_rn(e37.x * sc);
        o[8 * j + 4] = __float2bfloat16_rn(e04.y * sc);
        o[8 * j + 5] = __float2bfloat16_rn(e15.y * sc);
        o[8 * j + 6] = __float2bfloat16_rn(e26.y * sc);
        o[8 * j + 7] = __float2bfloat16_rn(e37.y * sc);
    }
    uint4* dst = (uint4*)(out + i * 32);
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j] = ((const uint4*)o)[j];
}
// A[r][j] = bf16(swiglu(GU[r][2j] + b, GU[r][2j+1] + b) * w[r]) for n rows of one expert
__global__ void k_act_rows(const float* GU, const bf16* bias, const float* w, int n, int NR, bf16* A) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = NR / 2;
    if (i >= (size_t)n * half) return;
    const size_t r = i / half;
    const int j = (int)(i % half);
    const float* g = GU + r * NR;
    A[i] = __float2bfloat16_rn(swiglu(g[2 * j] + bf2f(bias[2 * j]), g[2 * j + 1] + bf2f(bias[2 * j + 1])) * w[r]);
}
// part[rows[r]] += O[r] (+ w[r] * bias on rank 0); the rows of one expert are distinct
__global__ void k_scatter_add(const float* O, const int* rows, const float* w, const bf16* bias, int n, float* part) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * 2880) return;
    const size_t r = i / 2880;
    const int c = (int)(i % 2880);
    float v = O[i];
    if (bias) v += w[r] * bf2f(bias[c]);
    part[(size_t)rows[r] * 2880 + c] += v;
}

