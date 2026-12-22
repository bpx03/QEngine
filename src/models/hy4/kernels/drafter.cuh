// ---------------------------------------------------------------- DSpark (draft head) and verify helpers

// mean over the hc streams of rows [row0, row0 + n) of h -> out [n][ldo] (DSpark main hidden of a target layer)
__global__ void k_hc_mean(const float* h, int row0, int n, float* out, int ldo) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    const float* r = h + (size_t)(row0 + i) * HC * D + d;
    out[(size_t)i * ldo + d] = (r[0] + r[D] + r[2 * D] + r[3 * D]) * 0.25f;
}
// DSpark router: logits [n][128] -> top-3 of sqrt(softplus) + bias in the TOPK-wide id layout; ids 3..5 = 128
// (a table entry that is always -1: the expert kernels write zeros for it); warp per row
__global__ void k_route_d(const float* logits, const float* bias, int n, int* ids, float* w) {
    constexpr int NEd = 128, Kd = 3;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    float sv[NEd / 32], cv[NEd / 32];
    for (int j = 0; j < NEd / 32; j++) {
        int e = j * 32 + lane;
        sv[j] = sqrtf(softplusf_(logits[(size_t)i * NEd + e]));
        cv[j] = sv[j] + bias[e];
    }
    int sel[Kd];
    float ss[Kd], sum = 0.f;
    for (int k = 0; k < Kd; k++) {
        float best = -INFINITY;
        int be = 1 << 30;
        for (int j = 0; j < NEd / 32; j++) {
            int e = j * 32 + lane;
            if (cv[j] > best || (cv[j] == best && e < be)) { best = cv[j]; be = e; }
        }
        for (int o = 16; o; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
        }
        if (be >= NEd) be = k;   // review r8 L1
        sel[k] = be;
        int jj = be / 32;
        ss[k] = __shfl_sync(0xffffffffu, sv[jj], be & 31);
        if ((be & 31) == lane) cv[jj] = -INFINITY;
    }
    for (int k = 0; k < Kd; k++) sum += ss[k];
    if (lane == 0)
        for (int k = 0; k < TOPK; k++) {
            ids[i * TOPK + k] = k < Kd ? sel[k] : NEd;
            w[i * TOPK + k] = k < Kd ? ss[k] / (sum + 1e-20f) * RSF : 0.f;
        }
}
// Markov bias of the draft head, one row: logits[v] += Wm[v] . emb[tok]; also emb[tok] -> embf [256] (fp32);
// warp per vocabulary row (256 bf16 = 32 lanes x 8)
__global__ void k_markov(const bf16* __restrict__ Wm, const bf16* __restrict__ emb, const int* tok, float* logits,
                         float* embf) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int tk = *tok;
    uint4 ev = *(const uint4*)(emb + (size_t)tk * 256 + lane * 8);
    const bf16* eb = (const bf16*)&ev;
    if (blockIdx.x == 0 && threadIdx.x < 32)
        for (int j = 0; j < 8; j++) embf[lane * 8 + j] = __bfloat162float(eb[j]);
    if (row >= V) return;
    uint4 wv = *(const uint4*)(Wm + (size_t)row * 256 + lane * 8);
    const bf16* wb = (const bf16*)&wv;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) a += __bfloat162float(wb[j]) * __bfloat162float(eb[j]);
    a = warp_sum(a);
    if (lane == 0) logits[row] += a;
}
// confidence of each draft row: proj [5120 + 256] . cat(x [5120], embf [256]); block per row
// R20 diagnostic: spin for ns nanoseconds (one thread): a known delay on a stream (HY4_SPIN_US)
__global__ void k_spin(long long ns) {
    const long long t0 = clock64();
    const long long cyc = ns * 17 / 10;   // ~1.7 GHz
    while (clock64() - t0 < cyc) {}
}
// R20 [hy4-r20-dssel]: per draft row: top-1 logit, top-2 logit (the second entry in value order, ties count), log-sum-exp
__device__ __forceinline__ void top2_merge(float& a, float& b, float a2, float b2) {
    const float hi = fmaxf(a, a2), lo = fmaxf(fminf(a, a2), fmaxf(b, b2));
    a = hi;
    b = lo;
}
__global__ void __launch_bounds__(1024) k_dstats(const float* lg, int V_, float* o) {
    __shared__ float s1[32], s2[32], s3[32];
    __shared__ float m_s;
    const float* x = lg + (size_t)blockIdx.x * V_;
    float a = -INFINITY, b = -INFINITY;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) {
        const float v = x[j];
        if (v > a) { b = a; a = v; } else if (v > b) b = v;
    }
    for (int off = 16; off; off >>= 1) top2_merge(a, b, __shfl_xor_sync(0xffffffffu, a, off), __shfl_xor_sync(0xffffffffu, b, off));
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31;
    if (!ln) { s1[w] = a; s2[w] = b; }
    __syncthreads();
    if (w == 0) {
        a = s1[ln];
        b = s2[ln];
        for (int off = 16; off; off >>= 1) top2_merge(a, b, __shfl_xor_sync(0xffffffffu, a, off), __shfl_xor_sync(0xffffffffu, b, off));
        if (!ln) {
            m_s = a;
            o[blockIdx.x * 3] = a;
            o[blockIdx.x * 3 + 1] = b;
        }
    }
    __syncthreads();
    const float m = m_s;
    float se = 0.f;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) se += __expf(x[j] - m);
    se = warp_sum(se);
    if (!ln) s3[w] = se;
    __syncthreads();
    if (w == 0) {
        float t = warp_sum(s3[ln]);
        if (!ln) o[blockIdx.x * 3 + 2] = m + logf(t);
    }
}
__global__ void k_conf(const float* x, const float* embf, const float* proj, float* conf) {
    __shared__ float red[32];
    const int i = blockIdx.x;
    float a = 0.f;
    for (int j = threadIdx.x; j < D + 256; j += blockDim.x)
        a += proj[j] * (j < D ? x[(size_t)i * D + j] : embf[i * 256 + j - D]);
    a = warp_sum(a);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        conf[i] = t;
    }
}
// indexer scores for a few query rows in a fixed order (does not depend on the number of rows, unlike a cuBLAS
// GEMM): S[q][t] = q_b [q][128] . k [t][128] (bf16 in, fp32 sums); warp per key, lane = 4 dims, tree sum
__global__ void k_idx_score(const bf16* __restrict__ qb, int nq, const bf16* __restrict__ ik, int T, float* S) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    uint2 kv = *(const uint2*)(ik + (size_t)t * IDIM + lane * 4);
    const bf16* kb = (const bf16*)&kv;
    float k0 = __bfloat162float(kb[0]), k1 = __bfloat162float(kb[1]), k2 = __bfloat162float(kb[2]),
          k3 = __bfloat162float(kb[3]);
    for (int q = 0; q < nq; q++) {
        uint2 qv = *(const uint2*)(qb + (size_t)q * IDIM + lane * 4);
        const bf16* b = (const bf16*)&qv;
        float a = __bfloat162float(b[0]) * k0 + __bfloat162float(b[1]) * k1 + __bfloat162float(b[2]) * k2 +
                  __bfloat162float(b[3]) * k3;
        a = warp_sum(a);
        if (lane == 0) S[(size_t)q * T + t] = a;
    }
}

// [hy4-ctx1-sr] decode index scores fused with their reduce (no S tensor), bit-equal to k_idx_score + k_idx_reduce:
// score[i][c] = sum_h relu(q_{i,h} . k) * (w_{i,h} / 64), -inf where the key is not visible to row i. One thread per
// key: the key in registers (fp32), each 128-dim dot as warp_sum's butterfly (32 partials of 4 dims in k_idx_score's
// expression, then pairs at distance 16, 8, 4, 2, 1: the value every lane of the warp form holds), the heads summed in
// order as k_idx_reduce; the row's 32 queries staged in shared memory as fp32 (exact widening).
// CAND false: c = key t (0 .. T-1), rows 0 .. nb-1 looped inside the block (the key read once).
// [hy4-ctx1-cand] CAND true: one row per blockIdx.y; entry c of row i is key blist[i][c / 8] * 8 + c % 8 (layer 20's
// candidate blocks in index order, -1 = none): score [nb][ldb * 8] compact, every entry written.
constexpr int IDXSR_NT = 128;
template <bool CAND>
__global__ void __launch_bounds__(IDXSR_NT) k_idx_sr(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                     const bf16* __restrict__ ik, int T, int pos0, int r, float* score,
                                                     int lds, const int* __restrict__ blist, int ldb) {
    __shared__ __align__(16) float qs[IH * IDIM];
    __shared__ float ws[IH];
    const int c = blockIdx.x * IDXSR_NT + threadIdx.x;
    const int i0 = CAND ? blockIdx.y : 0, i1 = CAND ? i0 + 1 : nb;
    float kf[IDIM];
    int have = -1;
    for (int i = i0; i < i1; i++) {
        __syncthreads();   // the previous row's queries are no longer read
        for (int j = threadIdx.x; j < IH * IDIM; j += IDXSR_NT) qs[j] = __bfloat162float(qb[(size_t)i * IH * IDIM + j]);
        if (threadIdx.x < IH) ws[threadIdx.x] = w[i * IH + threadIdx.x] * 0.015625f;   // 128^-.5 32^-.5
        __syncthreads();
        int t = c;
        if (CAND) {
            if (c >= ldb * CAND_BS) continue;
            const int b = blist[(size_t)i * ldb + c / CAND_BS];
            t = b < 0 ? -1 : b * CAND_BS + c % CAND_BS;
        } else if (c >= T) {
            continue;
        }
        const int vis = (pos0 + i + 1) / r;
        if (t < 0 || t >= T || t >= vis) {
            score[(size_t)i * lds + c] = -INFINITY;
            continue;
        }
        if (have != t) {
            const uint4* kp = (const uint4*)(ik + (size_t)t * IDIM);
#pragma unroll
            for (int v = 0; v < IDIM / 8; v++) {
                uint4 u = kp[v];
                const bf16* kb = (const bf16*)&u;
#pragma unroll
                for (int e = 0; e < 8; e++) kf[v * 8 + e] = __bfloat162float(kb[e]);
            }
            have = t;
        }
        float s = 0.f;
        for (int h = 0; h < IH; h++) {
            const float4* q4 = (const float4*)(qs + h * IDIM);
            float p[32];
#pragma unroll
            for (int L = 0; L < 32; L++) {
                const float4 q = q4[L];
                p[L] = q.x * kf[4 * L] + q.y * kf[4 * L + 1] + q.z * kf[4 * L + 2] + q.w * kf[4 * L + 3];
            }
#pragma unroll
            for (int L = 0; L < 16; L++) p[L] += p[L + 16];
#pragma unroll
            for (int L = 0; L < 8; L++) p[L] += p[L + 8];
#pragma unroll
            for (int L = 0; L < 4; L++) p[L] += p[L + 4];
            p[0] += p[2];
            p[1] += p[3];
            p[0] += p[1];
            s += fmaxf(p[0], 0.f) * ws[h];
        }
        score[(size_t)i * lds + c] = s;
    }
}
// [hy4-ctx1-cand] candidate blocks of each row (mask cand [nb][ldc], at most ldb set) -> blist [nb][ldb] in index
// order, -1 after the last; one block of 1024 threads per row
__global__ void __launch_bounds__(1024) k_cand_list(const uint8_t* cand, int ldc, int nbk, int* blist, int ldb) {
    __shared__ int cnt[1024];
    const uint8_t* m = cand + (size_t)blockIdx.x * ldc;
    int* o = blist + (size_t)blockIdx.x * ldb;
    const int t = threadIdx.x, per = (nbk + 1023) / 1024, j0 = t * per, j1 = min(nbk, j0 + per);
    int n = 0;
    for (int j = j0; j < j1; j++) n += m[j] != 0;
    cnt[t] = n;
    __syncthreads();
    for (int d = 1; d < 1024; d <<= 1) {
        int v = t >= d ? cnt[t - d] : 0;
        __syncthreads();
        cnt[t] += v;
        __syncthreads();
    }
    int b = cnt[t] - n;
    const int total = cnt[1023];
    for (int j = j0; j < j1; j++)
        if (m[j] && b < ldb) o[b++] = j;
    for (int j = total + t; j < ldb; j += 1024) o[j] = -1;
}

// [hy4-ctx2-idxf] prefill index scores on tensor cores fused with the head reduce (no S tensor, which cost 32 fp32 per
// (query, key) pair written by the GEMM and read back by k_idx_reduce): block = IPF_R query rows x every key up to the
// block's last visible one, in tiles of IPF_TK keys (cp.async double buffer); warp (row w / 2, key half w % 2): M = the
// row's 32 heads (2 m16 tiles, A fragments in registers for the whole key loop), N = 32 keys (4 n8 tiles), K = 128 (8
// k16 steps); bf16 mma m16n8k16, fp32 accumulate; epilogue relu(s) x w / 64 over the thread's 4 heads, then xor 4 / 8 /
// 16 lanes. Order-only against cuBLAS + k_idx_reduce (other summation order of the dots and of the heads). Writes
// score[i][j] for j < T: the sum, -inf where j >= vis(i) = (pos0 + i + 1) / r.
constexpr int IPF_R = 4, IPF_TK = 64, IPF_LD = IDIM + 8;   // smem key pitch 272 B: conflict-free ldmatrix rows
__device__ __forceinline__ void mma16816_bf(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ipf_ldsm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__global__ void __launch_bounds__(256, 2) k_idx_pf(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                   const bf16* __restrict__ ik, int T, int pos0, int r, float* score,
                                                   int lds) {
    __shared__ __align__(16) bf16 ks[2][IPF_TK * IPF_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = blockIdx.x * IPF_R, i = rb + (warp >> 1), kh = warp & 1;
    const int last = min(nb, rb + IPF_R) - 1;
    const int kend = min(T, (pos0 + last + 1) / r);   // keys any row of the block sees
    const int ntile = (kend + IPF_TK - 1) / IPF_TK;
    uint32_t a[2][8][4];
    if (i < nb) {
        const bf16* q = qb + (size_t)i * IH * IDIM;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int h = 16 * mt + g, d = 16 * k + 2 * t4;
                a[mt][k][0] = *(const uint32_t*)(q + (size_t)h * IDIM + d);
                a[mt][k][1] = *(const uint32_t*)(q + (size_t)(h + 8) * IDIM + d);
                a[mt][k][2] = *(const uint32_t*)(q + (size_t)h * IDIM + d + 8);
                a[mt][k][3] = *(const uint32_t*)(q + (size_t)(h + 8) * IDIM + d + 8);
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int k = 0; k < 8; k++) a[mt][k][0] = a[mt][k][1] = a[mt][k][2] = a[mt][k][3] = 0u;
    }
    float wv[4] = {0.f, 0.f, 0.f, 0.f};
    if (i < nb)
        for (int e = 0; e < 4; e++) wv[e] = w[(size_t)i * IH + 8 * e + g] * 0.015625f;   // heads g, g + 8, g + 16, g + 24
    const int vis = i < nb ? (pos0 + i + 1) / r : 0;
    auto load = [&](int tile, int buf) {   // 64 keys x 256 B = 1024 chunks of 16 B, 4 per thread
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int ch = tid + 256 * u, kr = ch >> 4, c16 = ch & 15, key = tile * IPF_TK + kr;
            bf16* dst = &ks[buf][kr * IPF_LD + c16 * 8];
            if (key < T) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
                             "l"(ik + (size_t)key * IDIM + c16 * 8));
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (ntile > 0) load(0, 0);
    for (int tile = 0; tile < ntile; tile++) {
        const int buf = tile & 1;
        if (tile + 1 < ntile) {
            load(tile + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
        const bf16* kb = &ks[buf][0];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++) {
                uint32_t b[4];   // ks 2 k2: {b0, b1}, ks 2 k2 + 1: {b2, b3}
                ipf_ldsm_x4(b, kb + (32 * kh + 8 * nt + (lane & 7)) * IPF_LD + 32 * k2 + 8 * (lane >> 3));
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    mma16816_bf(acc[mt][nt], a[mt][2 * k2], b);
                    mma16816_bf(acc[mt][nt], a[mt][2 * k2 + 1], b + 2);
                }
            }
        __syncthreads();   // this buffer is refilled by the next iteration's load
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float p = fmaxf(acc[0][nt][e], 0.f) * wv[0] + fmaxf(acc[0][nt][2 + e], 0.f) * wv[1] +
                          fmaxf(acc[1][nt][e], 0.f) * wv[2] + fmaxf(acc[1][nt][2 + e], 0.f) * wv[3];
                p += __shfl_xor_sync(0xffffffffu, p, 4);
                p += __shfl_xor_sync(0xffffffffu, p, 8);
                p += __shfl_xor_sync(0xffffffffu, p, 16);
                const int j = tile * IPF_TK + 32 * kh + 8 * nt + 2 * t4 + e;
                if (g == 0 && i < nb && j < T) score[(size_t)i * lds + j] = j < vis ? p : -INFINITY;
            }
    }
    // keys past the block's last visible one: -inf (as k_idx_reduce writes them)
    for (int rr = 0; rr < IPF_R && rb + rr < nb; rr++)
        for (int j = ntile * IPF_TK + tid; j < T; j += 256) score[(size_t)(rb + rr) * lds + j] = -INFINITY;
}

