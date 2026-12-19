// gpt-oss kernels: prefill attention, flash form on tensor cores (speed plan P2). Lines 3086-3311 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_attn_pf.
// A piece of kernels.cuh, included there inside namespace gptoss after moe_prefill.cuh; not a standalone header.
// ---- prefill attention, flash form on bf16 tensor cores (speed plan P2)
// One block = one KV head x 8 query heads x 16 * QG query rows; a warp = (row group, query head). The keys come in
// tiles of 64 rows staged in shared memory (K row-major, V transposed; row stride 72 = no bank conflicts on the
// fragment loads), shared by every warp of the block. Scores never leave the registers: online softmax per row
// (running max m, sum l, outputs rescaled when m grows), the sink enters the denominator at the row's end.
// Key rows: index j of Kd / Vd rows [j][kvn][64] is key position kpos_row0 + j; rows [row_lo, row_hi) are valid.
// Query row t is position qpos0 + t. Sliding layers see keys qp - 127 .. qp. Numerics against the sgemm form: the MMA
// operands are fp16 (q and the probabilities rounded to 11 bits; K / V bf16 -> fp16 is exact above 6e-5), fp32
// accumulation, the sums run tile by tile. bf16 operands (8 bits) were measured first: per-layer median error
// 1.5e-3 (8.4e-4 with an exact q) against 4.9e-4 of the sgemm form, over the 5e-4 gate.
constexpr int APF_LD = 72;
// QL = 1: the query also sends its low limb (q - fp16(q)) through a second score MMA, so the scores see the fp32 q
// to ~2^-22 (the keys are bf16 in the store anyway).
// PL = 1: the same for the probabilities in the P.V product (p - fp16(p) through a second MMA).
// KV8 = 1: Kd / Vd are the 8-bit store (int8 rows, scales Sd; k_kv_pack), q is rotated: code * scale is exact in
// fp16, and the output is turned back from the rotated basis before it is rounded to bf16.
// KV8 = 2: the same with 12-bit K codes (int8 plane in Kd, nibble plane K4d; k12).
template <int QG, int QL, int PL, int KV8 = 0>
__global__ void __launch_bounds__(256 * QG) k_attn_pf(const float* Qf, int nq, const bf16* Kd, const bf16* Vd, int kvn,
                                                      int T, int qpos0, int kpos_row0, int row_lo, int row_hi, int sliding,
                                                      const float* sinks, bf16* AO, int ncol, const uint32_t* Sd = nullptr,
                                                      const uint32_t* K4d = nullptr) {
    __shared__ __align__(16) __half ks[64 * APF_LD];
    __shared__ __align__(16) __half vt[64 * APF_LD];   // [dim][key]
    const int kh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int hh = warp & 7, tb = blockIdx.x * 16 * QG, t0 = tb + (warp >> 3) * 16;
    const int tA = t0 + g, tB = tA + 8;
    const int qpA = qpos0 + tA, qpB = qpos0 + tB, win = sliding ? 127 : 0x3fffffff;
    uint32_t qa[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int row = (i & 1) ? tB : tA, col = kk * 16 + 2 * c + (i >> 1) * 8;
            float2 v = make_float2(0.f, 0.f);
            if (row < T) v = *(const float2*)(Qf + ((size_t)row * nq + kh * 8 + hh) * 64 + col);
            v.x = fminf(fmaxf(v.x, -65504.f), 65504.f);   // fp16 range (review L5): saturate, never inf
            v.y = fminf(fmaxf(v.y, -65504.f), 65504.f);
            const __half2 b = __floats2half2_rn(v.x, v.y);
            qa[kk][i] = *(const uint32_t*)&b;
            const __half2 lo = __floats2half2_rn(v.x - __half2float(b.x), v.y - __half2float(b.y));
            ql[kk][i] = *(const uint32_t*)&lo;
        }
    float o[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int j = 0; j < 4; j++) o[n][j] = 0.f;
    float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;
    const int tend = min(T, tb + 16 * QG);                         // one past the block's last query row
    const int jlo = sliding ? max(row_lo, qpos0 + tb - 127 - kpos_row0) : row_lo;
    const int jhi = min(row_hi, qpos0 + tend - kpos_row0);
    const int wq_lo = qpos0 + t0, wq_hi = qpos0 + min(T, t0 + 16) - 1;   // the warp's query positions
    for (int j0 = jlo; j0 < jhi; j0 += 64) {
        __syncthreads();
        for (int q = threadIdx.x; q < 512; q += 256 * QG) {
            const int jr = q >> 3, u = q & 7, row = j0 + jr;
            if (KV8) {
                uint2 kw = make_uint2(0, 0), vw = kw;
                uint32_t nb = 0;   // 12-bit K: the nibbles of dims 8 u .. 8 u + 7 (4 bits each)
                float sk = 0.f, sv = 0.f;
                if (row < jhi) {
                    if (KV8 == 2) {
                        const uint2 nw = *(const uint2*)(K4d + ((size_t)row * kvn + kh) * 8 + (u >> 2) * 4 + (u & 1) * 2);
                        const int sh = (u & 2) ? 16 : 0;
                        nb = ((nw.x >> sh) & 0xffffu) | ((nw.y >> sh) & 0xffffu) << 16;
                    }
                    kw = *(const uint2*)((const int8_t*)Kd + ((size_t)row * kvn + kh) * 64 + u * 8);
                    vw = *(const uint2*)((const int8_t*)Vd + ((size_t)row * kvn + kh) * 64 + u * 8);
                    const uint32_t sw = Sd[(size_t)row * kvn + kh];
                    sk = __uint_as_float((sw & 0xffffu) << 16);
                    sv = __uint_as_float(sw & 0xffff0000u);
                }
                const int8_t *pk = (const int8_t*)&kw, *pv = (const int8_t*)&vw;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float kc = KV8 == 2 ? (float)((int)pk[i] * 16 + (int)((nb >> (4 * i)) & 15u)) : (float)pk[i];
                    ks[jr * APF_LD + u * 8 + i] = __float2half_rn(fminf(fmaxf(kc * sk, -65504.f), 65504.f));
                    vt[(u * 8 + i) * APF_LD + jr] = __float2half_rn(fminf(fmaxf((float)pv[i] * sv, -65504.f), 65504.f));
                }
                continue;
            }
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (row < jhi) {
                kv = *(const uint4*)(Kd + ((size_t)row * kvn + kh) * 64 + u * 8);
                vv = *(const uint4*)(Vd + ((size_t)row * kvn + kh) * 64 + u * 8);
            }
            const bf16 *pk = (const bf16*)&kv, *pv = (const bf16*)&vv;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                ks[jr * APF_LD + u * 8 + i] = __float2half_rn(fminf(fmaxf(__bfloat162float(pk[i]), -65504.f), 65504.f));
                vt[(u * 8 + i) * APF_LD + jr] = __float2half_rn(fminf(fmaxf(__bfloat162float(pv[i]), -65504.f), 65504.f));
            }
        }
        __syncthreads();
        const int kb = kpos_row0 + j0;
        if (t0 >= T || kb > wq_hi || kb + 63 < wq_lo - win) continue;
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++) {
#pragma unroll
            for (int j = 0; j < 4; j++) s[n][j] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const __half* kr = ks + (n * 8 + g) * APF_LD + kk * 16 + 2 * c;
                const uint32_t b0 = *(const uint32_t*)kr, b1 = *(const uint32_t*)(kr + 8);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                             : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b0), "r"(b1));
                if (QL)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                                 : "r"(ql[kk][0]), "r"(ql[kk][1]), "r"(ql[kk][2]), "r"(ql[kk][3]), "r"(b0), "r"(b1));
            }
        }
        float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int kp = kb + n * 8 + 2 * c + j;
                s[n][j] = (kp <= qpA && kp >= qpA - win && tA < T) ? s[n][j] * 0.125f : NEG_INF;
                s[n][2 + j] = (kp <= qpB && kp >= qpB - win && tB < T) ? s[n][2 + j] * 0.125f : NEG_INF;
                xA = fmaxf(xA, s[n][j]);
                xB = fmaxf(xB, s[n][2 + j]);
            }
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const float fA = expf(mA - nA), fB = expf(mB - nB);   // both NEG_INF: 1 (nothing accumulated yet)
        mA = nA;
        mB = nB;
        float sA = 0.f, sB = 0.f;
        uint32_t pa[8][2], pl[8][2];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const float a0 = s[n][0] > -1.0e38f ? expf(s[n][0] - nA) : 0.f, a1 = s[n][1] > -1.0e38f ? expf(s[n][1] - nA) : 0.f;
            const float b0 = s[n][2] > -1.0e38f ? expf(s[n][2] - nB) : 0.f, b1 = s[n][3] > -1.0e38f ? expf(s[n][3] - nB) : 0.f;
            const __half2 ra = __floats2half2_rn(a0, a1), rb = __floats2half2_rn(b0, b1);
            if (PL) {
                const __half2 la = __floats2half2_rn(a0 - __half2float(ra.x), a1 - __half2float(ra.y));
                const __half2 lb = __floats2half2_rn(b0 - __half2float(rb.x), b1 - __half2float(rb.y));
                pl[n][0] = *(const uint32_t*)&la;
                pl[n][1] = *(const uint32_t*)&lb;
                sA += a0 + a1;
                sB += b0 + b1;
            } else {
                sA += __half2float(ra.x) + __half2float(ra.y);   // the sum of what the P.V product uses
                sB += __half2float(rb.x) + __half2float(rb.y);
            }
            pa[n][0] = *(const uint32_t*)&ra;
            pa[n][1] = *(const uint32_t*)&rb;
            o[n][0] *= fA;
            o[n][1] *= fA;
            o[n][2] *= fB;
            o[n][3] *= fB;
        }
        sA += __shfl_xor_sync(0xffffffffu, sA, 1);
        sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1);
        sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        lA = lA * fA + sA;
        lB = lB * fB + sB;
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const __half* vr = vt + (n * 8 + g) * APF_LD + kk * 16 + 2 * c;
                const uint32_t b0 = *(const uint32_t*)vr, b1 = *(const uint32_t*)(vr + 8);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[n][0]), "+f"(o[n][1]), "+f"(o[n][2]), "+f"(o[n][3])
                             : "r"(pa[2 * kk][0]), "r"(pa[2 * kk][1]), "r"(pa[2 * kk + 1][0]), "r"(pa[2 * kk + 1][1]), "r"(b0), "r"(b1));
                if (PL)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(o[n][0]), "+f"(o[n][1]), "+f"(o[n][2]), "+f"(o[n][3])
                                 : "r"(pl[2 * kk][0]), "r"(pl[2 * kk][1]), "r"(pl[2 * kk + 1][0]), "r"(pl[2 * kk + 1][1]), "r"(b0), "r"(b1));
            }
    }
    const float sk = sinks[kh * 8 + hh];
    const float rA = 1.f / (lA + expf(sk - mA)), rB = 1.f / (lB + expf(sk - mB));
    if (KV8) {
        // o[n][j]: row A at j = 0, 1, row B at j = 2, 3, dim 8 n + 2 c + (j & 1): the 64 dims of a (row, head) lie in the 4
        // lanes of a group. Hadamard stages: dim bit 0 (j), bits 1-2 (c: shuffles), bits 3-5 (n).
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const float t = o[n][j];
                o[n][j] = t + o[n][j + 1];
                o[n][j + 1] = t - o[n][j + 1];
            }
#pragma unroll
        for (int b = 1; b < 4; b <<= 1)
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float ot = __shfl_xor_sync(0xffffffffu, o[n][j], b);
                    o[n][j] = (c & b) ? ot - o[n][j] : o[n][j] + ot;
                }
#pragma unroll
        for (int b = 1; b < 8; b <<= 1)
#pragma unroll
            for (int n = 0; n < 8; n++)
                if (!(n & b))
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float t = o[n][j];
                        o[n][j] = t + o[n | b][j];
                        o[n | b][j] = t - o[n | b][j];
                    }
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int j = 0; j < 4; j++) o[n][j] *= 0.125f * kv8_sign(n * 8 + 2 * c + (j & 1));
    }
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const size_t col = (size_t)(kh * 8 + hh) * 64 + n * 8 + 2 * c;
        if (tA < T) *(bf162*)(AO + (size_t)tA * ncol + col) = __floats2bfloat162_rn(o[n][0] * rA, o[n][1] * rA);
        if (tB < T) *(bf162*)(AO + (size_t)tB * ncol + col) = __floats2bfloat162_rn(o[n][2] * rB, o[n][3] * rB);
    }
}

