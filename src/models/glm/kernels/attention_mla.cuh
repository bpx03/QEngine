// GLM kernels: absorbed MLA attention (decode / prefill forms). Lines 1613-2293 of src/glm/glm_kernels.cu before the split.
// Holds: k_mla_attn, k_mla_attn_sk, k_mla_comb, mla_split_scratch, mla_attn_split, mla_attn, mma16816, pack2, k_mla_tc, mla_attn_tc, k_mla_tc_dec and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after attention_indexer_select.cuh; not a standalone header.
// absorbed MLA attention: ctx[t][h] = softmax(q_lat . c / 16) c over the token list (dense: 0..pos)
// grid (T, ceil(nh / HG)), 256 threads (8 warps), lane holds 16 of the 512 latent dims
constexpr int HG = 4;
template <class F>
__global__ void __launch_bounds__(256) k_mla_attn(const float* qlat, const typename F::lat_t* kc, const int* sel, const int* nsel,
                                                  float* ctx, int nh, int n0, float scale, const int* dp) {
    if (dp) n0 += *dp;
    __shared__ float m_s[8][HG], l_s[8][HG];
    __shared__ float acc_s[HG][KVLR];
    const int t = blockIdx.x, hb = blockIdx.y * HG, w = threadIdx.x >> 5, ln = threadIdx.x & 31;
    const int nhg = min(HG, nh - hb);
    float q[HG][16];
    for (int h = 0; h < HG; h++)
        for (int i = 0; i < 16; i++)
            q[h][i] = h < nhg ? qlat[((size_t)t * nh + hb + h) * KVLR + ln * 16 + i] * scale : 0.f;
    float m[HG], l[HG], a[HG][16];
    for (int h = 0; h < HG; h++) { m[h] = -FLT_MAX; l[h] = 0.f; for (int i = 0; i < 16; i++) a[h][i] = 0.f; }
    const int ns = nsel[t];
    const int n = ns < 0 ? n0 + t + 1 : ns;
    const int* sl = sel + (size_t)t * MAXSEL;
    for (int j = w; j < n; j += 8) {
        const int tok = ns < 0 ? j : sl[j];
        typename F::Raw raw;
        uint4 c4[2];
        F::load16(kc + (size_t)tok * c_kst, ln, raw);
        F::bf16x16(raw, c4);
        float c[16];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint4 u = c4[i];
            const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
            for (int j = 0; j < 8; j++) c[8 * i + j] = __bfloat162float(b[j]);
        }
#pragma unroll
        for (int h = 0; h < HG; h++) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) d += q[h][i] * c[i];
            d = warp_sum(d);
            const float mn = fmaxf(m[h], d);
            const float f = __expf(m[h] - mn), e = __expf(d - mn);
            l[h] = l[h] * f + e;
#pragma unroll
            for (int i = 0; i < 16; i++) a[h][i] = a[h][i] * f + e * c[i];
            m[h] = mn;
        }
    }
    if (ln == 0)
        for (int h = 0; h < HG; h++) { m_s[w][h] = m[h]; l_s[w][h] = l[h]; }
    __syncthreads();
    // global max / sum per head, then scaled sums of the warps' accumulators
    float gm[HG], gl[HG];
    for (int h = 0; h < HG; h++) {
        gm[h] = -FLT_MAX;
        for (int ww = 0; ww < 8; ww++) gm[h] = fmaxf(gm[h], m_s[ww][h]);
        gl[h] = 0.f;
        for (int ww = 0; ww < 8; ww++) gl[h] += m_s[ww][h] == -FLT_MAX ? 0.f : l_s[ww][h] * __expf(m_s[ww][h] - gm[h]);
    }
    for (int ww = 0; ww < 8; ww++) {
        if (w == ww)
            for (int h = 0; h < HG; h++) {
                const float f = m[h] == -FLT_MAX ? 0.f : __expf(m[h] - gm[h]);
                for (int i = 0; i < 16; i++) {
                    float* d = &acc_s[h][ln * 16 + i];
                    *d = (ww == 0 ? 0.f : *d) + a[h][i] * f;
                }
            }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nhg * KVLR; i += 256) {
        const int h = i / KVLR, c = i % KVLR;
        ctx[((size_t)t * nh + hb + h) * KVLR + c] = acc_s[h][c] / gl[h];
    }
}
// split-K form for decode rows (GLM_MLA_SPLIT): grid (T, ceil(nh / HG), MSPL); each block runs the same warp loop over
// its contiguous share of the token list and writes (max, sum, unnormalised acc) per head; k_mla_comb merges the splits
// in split order (deterministic)
constexpr int MSPL = 8;
template <class F>
__global__ void __launch_bounds__(256) k_mla_attn_sk(const float* qlat, const typename F::lat_t* kc, const int* sel, const int* nsel,
                                                     float* pm, float* pl, float* pacc, int nh, int n0, float scale,
                                                     const int* dp) {
    if (dp) n0 += *dp;
    __shared__ float m_s[8][HG], l_s[8][HG];
    __shared__ float acc_s[HG][KVLR];
    const int t = blockIdx.x, hb = blockIdx.y * HG, sp = blockIdx.z, w = threadIdx.x >> 5, ln = threadIdx.x & 31;
    const int nhg = min(HG, nh - hb);
    float q[HG][16];
    for (int h = 0; h < HG; h++)
        for (int i = 0; i < 16; i++)
            q[h][i] = h < nhg ? qlat[((size_t)t * nh + hb + h) * KVLR + ln * 16 + i] * scale : 0.f;
    float m[HG], l[HG], a[HG][16];
    for (int h = 0; h < HG; h++) { m[h] = -FLT_MAX; l[h] = 0.f; for (int i = 0; i < 16; i++) a[h][i] = 0.f; }
    const int ns = nsel[t];
    const int n = ns < 0 ? n0 + t + 1 : ns;
    const int ch = (n + MSPL - 1) / MSPL, j0 = sp * ch, j1 = min(n, j0 + ch);
    const int* sl = sel + (size_t)t * MAXSEL;
    // software-pipelined: the next token's latents are loaded before this token's math (latency-bound otherwise)
    auto ldc = [&](int j, typename F::Raw& u) {
        const int tok = ns < 0 ? j : sl[j];
        F::load16(kc + (size_t)tok * c_kst, ln, u);
    };
    typename F::Raw un = {};
    if (j0 + w < j1) ldc(j0 + w, un);
    for (int j = j0 + w; j < j1; j += 8) {
        uint4 u0, u1;
        if constexpr (F::ID_ == KV_BF16) u0 = un[0], u1 = un[1];
        else {
            uint4 uv[2];
            F::bf16x16(un, uv);
            u0 = uv[0], u1 = uv[1];
        }
        if (j + 8 < j1) ldc(j + 8, un);
        float c[16];
        {
            const bf16* b0 = reinterpret_cast<const bf16*>(&u0);
            const bf16* b1 = reinterpret_cast<const bf16*>(&u1);
#pragma unroll
            for (int jj = 0; jj < 8; jj++) { c[jj] = __bfloat162float(b0[jj]); c[8 + jj] = __bfloat162float(b1[jj]); }
        }
#pragma unroll
        for (int h = 0; h < HG; h++) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) d += q[h][i] * c[i];
            d = warp_sum(d);
            const float mn = fmaxf(m[h], d);
            const float f = __expf(m[h] - mn), e = __expf(d - mn);
            l[h] = l[h] * f + e;
#pragma unroll
            for (int i = 0; i < 16; i++) a[h][i] = a[h][i] * f + e * c[i];
            m[h] = mn;
        }
    }
    if (ln == 0)
        for (int h = 0; h < HG; h++) { m_s[w][h] = m[h]; l_s[w][h] = l[h]; }
    __syncthreads();
    float gm[HG], gl[HG];
    for (int h = 0; h < HG; h++) {
        gm[h] = -FLT_MAX;
        for (int ww = 0; ww < 8; ww++) gm[h] = fmaxf(gm[h], m_s[ww][h]);
        gl[h] = 0.f;
        for (int ww = 0; ww < 8; ww++) gl[h] += m_s[ww][h] == -FLT_MAX ? 0.f : l_s[ww][h] * __expf(m_s[ww][h] - gm[h]);
    }
    for (int ww = 0; ww < 8; ww++) {
        if (w == ww)
            for (int h = 0; h < HG; h++) {
                const float f = m[h] == -FLT_MAX ? 0.f : __expf(m[h] - gm[h]);
                for (int i = 0; i < 16; i++) {
                    float* d = &acc_s[h][ln * 16 + i];
                    *d = (ww == 0 ? 0.f : *d) + a[h][i] * f;
                }
            }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nhg * KVLR; i += 256) {
        const int h = i / KVLR, c = i % KVLR;
        const size_t o = ((size_t)t * nh + hb + h) * MSPL + sp;
        pacc[o * KVLR + c] = acc_s[h][c];
        if (c == 0) { pm[o] = gm[h]; pl[o] = gl[h]; }
    }
}
__global__ void k_mla_comb(const float* pm, const float* pl, const float* pacc, float* ctx) {
    const size_t th = blockIdx.x;  // t * nh + h
    float M = -FLT_MAX;
    for (int s = 0; s < MSPL; s++) M = fmaxf(M, pm[th * MSPL + s]);
    float Lt = 0.f, f[MSPL];
    for (int s = 0; s < MSPL; s++) {
        f[s] = pm[th * MSPL + s] == -FLT_MAX ? 0.f : __expf(pm[th * MSPL + s] - M);
        Lt += pl[th * MSPL + s] * f[s];
    }
    for (int c = threadIdx.x; c < KVLR; c += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < MSPL; s++) a += pacc[(th * MSPL + s) * KVLR + c] * f[s];
        ctx[th * KVLR + c] = a / Lt;
    }
}
size_t mla_split_scratch(int nh, int T) { return (size_t)T * nh * 32 * (KVLR + 2); }  // 32 = max(MSPL, TDSP)
void mla_attn_split(const float* qlat, const bf16* kc, const int* sel, const int* nsel, float* ctx, int nh, int n0, int T,
                    float scale, cudaStream_t st, const int* dp, float* scr) {
    float* pm = scr;
    float* pl = pm + (size_t)T * nh * MSPL;
    float* pacc = pl + (size_t)T * nh * MSPL;
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_mla_attn_sk<F><<<dim3(T, (nh + HG - 1) / HG, MSPL), 256, 0, st>>>(qlat, (const typename F::lat_t*)kc, sel, nsel, pm, pl, pacc,
                                                                            nh, n0, scale, dp);
    });
    k_mla_comb<<<T * nh, 128, 0, st>>>(pm, pl, pacc, ctx);
}
void mla_attn(const float* qlat, const bf16* kc, const int* sel, const int* nsel, float* ctx, int nh, int n0, int T,
              float scale, cudaStream_t st, const int* dp) {
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_mla_attn<F><<<dim3(T, (nh + HG - 1) / HG), 256, 0, st>>>(qlat, (const typename F::lat_t*)kc, sel, nsel, ctx, nh, n0, scale, dp);
    });
}


// sparse MLA attention on tensor cores, one block (4 warps) per query: S = Q K^T over the query's own token list in
// tiles of 32 latents (mma m16n8k16 bf16, heads padded to 32), online softmax, O += P V (V = the same latents).
// Q (scaled) and P in bf16, fp32 accumulators (as the union GEMM path). Used where a query block's key union is too big.
constexpr int TCK = 32, TCLD = KVLR + 8, TCPL = TCK + 8;
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned pack2(bf16 lo, bf16 hi) {
    return (unsigned)__bfloat16_as_ushort(lo) | ((unsigned)__bfloat16_as_ushort(hi) << 16);
}
// a thread's 128 values of key row threadIdx.x >> 2 of a tile, unpacked into shared memory (zeros past the last key)
template <class F> __device__ __forceinline__ void kv_unpack_tile(const typename F::Raw* rw, bf16* Ks, bool live) {
    uint4* d = reinterpret_cast<uint4*>(Ks + (threadIdx.x >> 2) * TCLD + (threadIdx.x & 3) * 128);
#pragma unroll
    for (int c = 0; c < 8; c++) {
        uint4 o[2] = {};
        if (live) F::bf16x16(rw[c], o);
        d[2 * c] = o[0];
        d[2 * c + 1] = o[1];
    }
}
template <class F>
__global__ void __launch_bounds__(128) k_mla_tc(const float* qlat, const typename F::lat_t* kc, const int* sel, const int* nsel,
                                               float* ctx, int nh, int n0, int t0, float scale) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* Qs = reinterpret_cast<bf16*>(smem);                 // [24][TCLD] (heads <= 22; rows 24..31 of the mma are 0)
    bf16* Kb = Qs + 24 * TCLD;                                // [2][TCK][TCLD]: double buffer filled by cp.async
    bf16* Ps = Kb + 2 * TCK * TCLD;                           // [32][TCPL]
    float* red = reinterpret_cast<float*>(Ps + 32 * TCPL);    // [4][32] partial row max / sum
    float* mrow = red + 4 * 32;                               // [32] running max
    float* lrow = mrow + 32;                                  // [32] running sum
    float* arow = lrow + 32;                                  // [32] rescale of this tile
    const int t = t0 + blockIdx.x, w = threadIdx.x >> 5, ln = threadIdx.x & 31, g = ln >> 2, q4 = ln & 3;
    for (int i = threadIdx.x; i < 24 * KVLR; i += 128) {
        const int h = i / KVLR, d = i % KVLR;
        Qs[h * TCLD + d] = __float2bfloat16(h < nh ? qlat[((size_t)t * nh + h) * KVLR + d] * scale : 0.f);
    }
    if (threadIdx.x < 32) { mrow[threadIdx.x] = -FLT_MAX; lrow[threadIdx.x] = 0.f; }
    const int ns = nsel[t];
    const int n = ns < 0 ? n0 + t + 1 : ns;
    const int* sl = sel + (size_t)t * MAXSEL;
    float o[2][16][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) o[mt][j][c] = 0.f;
    auto fetch = [&](int k0, bf16* dst) {   // async gather of the latents of keys [k0, k0 + TCK) (zero-fill past n)
        for (int i = threadIdx.x; i < TCK * (KVLR / 8); i += 128) {
            const int r = i / (KVLR / 8), c = (i % (KVLR / 8)) * 8;
            const int j = k0 + r;
            const int tk = j < n ? (ns < 0 ? j : sl[j]) : 0;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(dst + r * TCLD + c);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa),
                         "l"(kc + (size_t)tk * c_kst + c), "r"(j < n ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // [glm-kv-bits] packed rows: a thread holds 128 values of one key; the raw words of the next tile come into registers
    // while this tile computes and are unpacked into shared memory at its start (one buffer)
    typename F::Raw rw[8];
    auto raw_load = [&](int k0) {
        const int j = k0 + (threadIdx.x >> 2);
        const typename F::lat_t* row = kc + (size_t)(j < n ? (ns < 0 ? j : sl[j]) : 0) * c_kst;
#pragma unroll
        for (int c = 0; c < 8; c++) F::load16(row, (threadIdx.x & 3) * 8 + c, rw[c]);
    };
    if constexpr (F::ID_ == KV_BF16) fetch(0, Kb);
    else raw_load(0);
    int buf = 0;
    for (int k0 = 0; k0 < n; k0 += TCK, buf ^= 1) {
        const int nk = min(TCK, n - k0);
        bf16* Ks = Kb + buf * TCK * TCLD;
        __syncthreads();   // the other buffer's readers (previous tile) are done
        if constexpr (F::ID_ != KV_BF16) {
            kv_unpack_tile<F>(rw, Ks, threadIdx.x >> 2 < nk);
            if (k0 + TCK < n) raw_load(k0 + TCK);
        } else if (k0 + TCK < n) {
            fetch(k0 + TCK, Kb + (buf ^ 1) * TCK * TCLD);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        // S: warp w -> keys [8w, 8w + 8)
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 4
        for (int kk = 0; kk < KVLR; kk += 16) {
            unsigned b[2];
            const bf16* kr = Ks + (8 * w + g) * TCLD + kk + 2 * q4;
            b[0] = *reinterpret_cast<const unsigned*>(kr);
            b[1] = *reinterpret_cast<const unsigned*>(kr + 8);
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                unsigned a[4];
                const bf16* qr = Qs + (16 * mt + g) * TCLD + kk + 2 * q4;
                a[0] = *reinterpret_cast<const unsigned*>(qr);
                a[2] = *reinterpret_cast<const unsigned*>(qr + 8);
                if (mt == 0) {
                    a[1] = *reinterpret_cast<const unsigned*>(qr + 8 * TCLD);
                    a[3] = *reinterpret_cast<const unsigned*>(qr + 8 * TCLD + 8);
                } else {
                    a[1] = 0u; a[3] = 0u;   // heads 24..31
                }
                mma16816(s[mt], a, b);
            }
        }
        // mask padded keys; partial row max over this warp's 8 keys
        const int key0 = 8 * w + 2 * q4;
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            if (key0 >= nk) { s[mt][0] = -FLT_MAX; s[mt][2] = -FLT_MAX; }
            if (key0 + 1 >= nk) { s[mt][1] = -FLT_MAX; s[mt][3] = -FLT_MAX; }
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                float m = fmaxf(s[mt][2 * hh], s[mt][2 * hh + 1]);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if (q4 == 0) red[w * 32 + 16 * mt + 8 * hh + g] = m;
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int r = threadIdx.x;
            const float mo = mrow[r];
            const float mn = fmaxf(mo, fmaxf(fmaxf(red[r], red[32 + r]), fmaxf(red[64 + r], red[96 + r])));
            arow[r] = __expf(mo - mn);
            mrow[r] = mn;
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int r = 16 * mt + 8 * hh + g;
                const float mn = mrow[r];
                const float p0 = s[mt][2 * hh] == -FLT_MAX ? 0.f : __expf(s[mt][2 * hh] - mn);
                const float p1 = s[mt][2 * hh + 1] == -FLT_MAX ? 0.f : __expf(s[mt][2 * hh + 1] - mn);
                const bf16 b0 = __float2bfloat16(p0), b1 = __float2bfloat16(p1);
                *reinterpret_cast<unsigned*>(Ps + r * TCPL + key0) = pack2(b0, b1);
                float sm = __bfloat162float(b0) + __bfloat162float(b1);
                sm += __shfl_xor_sync(0xffffffffu, sm, 1);
                sm += __shfl_xor_sync(0xffffffffu, sm, 2);
                if (q4 == 0) red[w * 32 + r] = sm;
            }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int r = threadIdx.x;
            lrow[r] = lrow[r] * arow[r] + red[r] + red[32 + r] + red[64 + r] + red[96 + r];
        }
        // O = O * alpha + P V ; warp w -> latent dims [128 w, 128 w + 128) = 16 n-tiles
        float al[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) { al[mt][0] = arow[16 * mt + g]; al[mt][1] = arow[16 * mt + 8 + g]; }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int j = 0; j < 16; j++) {
                o[mt][j][0] *= al[mt][0]; o[mt][j][1] *= al[mt][0];
                o[mt][j][2] *= al[mt][1]; o[mt][j][3] *= al[mt][1];
            }
#pragma unroll
        for (int kk = 0; kk < TCK; kk += 16) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const bf16* pr = Ps + (16 * mt + g) * TCPL + kk + 2 * q4;
                a[mt][0] = *reinterpret_cast<const unsigned*>(pr);
                a[mt][1] = *reinterpret_cast<const unsigned*>(pr + 8 * TCPL);
                a[mt][2] = *reinterpret_cast<const unsigned*>(pr + 8);
                a[mt][3] = *reinterpret_cast<const unsigned*>(pr + 8 * TCPL + 8);
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int d = 128 * w + 8 * j + g;
                const bf16* vr = Ks + (kk + 2 * q4) * TCLD + d;
                unsigned b[2];
                b[0] = pack2(vr[0], vr[TCLD]);
                b[1] = pack2(vr[8 * TCLD], vr[9 * TCLD]);
                mma16816(o[0][j], a[0], b);
                mma16816(o[1][j], a[1], b);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int h = 16 * mt + 8 * hh + g;
            if (h >= nh) continue;
            const float inv = 1.f / lrow[h];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int d = 128 * w + 8 * j + 2 * q4;
                float2 v = make_float2(o[mt][j][2 * hh] * inv, o[mt][j][2 * hh + 1] * inv);
                *reinterpret_cast<float2*>(ctx + ((size_t)t * nh + h) * KVLR + d) = v;
            }
        }
}
void mla_attn_tc(const float* qlat, const bf16* kc, const int* sel, const int* nsel, float* ctx, int nh, int n0, int t0,
                 int T, float scale, cudaStream_t st) {
    const size_t sm = (size_t)(24 * TCLD + 2 * TCK * TCLD + 32 * TCPL) * 2 + (4 * 32 + 3 * 32) * 4;
    static bool init[KV_IDS][16] = {};   // the attribute is per device
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    kv_launch([&](auto x) {
        using F = decltype(x);
        if (!init[F::ID_][dev]) { CUDA_CHECK(cudaFuncSetAttribute(k_mla_tc<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)); init[F::ID_][dev] = true; }
        k_mla_tc<F><<<T, 128, sm, st>>>(qlat, (const typename F::lat_t*)kc, sel, nsel, ctx, nh, n0, t0, scale);
    });
    CUDA_CHECK(cudaGetLastError());
}


// round 8: decode form of k_mla_tc (GLM_MLA_DTC): grid (T, nsp), each block one contiguous share of the token list.
// Q and P are carried as bf16 hi + lo pairs (two mma each), so scores and weights keep ~fp32 precision; the row sums
// use the fp32 p. Writes (max, sum, unnormalised acc) per head and split; k_mla_comb_n merges in split order.
constexpr int TDSP = 32;   // splits at most (scratch)
template <bool QLO, bool PLO, class F>
__global__ void __launch_bounds__(128) k_mla_tc_dec(const float* qlat, const typename F::lat_t* kc, const int* sel, const int* nsel,
                                                   float* pm, float* pl, float* pacc, int nh, int n0, float scale,
                                                   const int* dp, int nsp) {
    if (dp) n0 += *dp;
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* Qh = reinterpret_cast<bf16*>(smem);                 // [24][TCLD]
    bf16* Ql = Qh + 24 * TCLD;                                // [24][TCLD]
    bf16* Ks = Ql + 24 * TCLD;                                // [TCK][TCLD]
    bf16* Ph = Ks + TCK * TCLD;                               // [32][TCPL]
    bf16* Pl = Ph + 32 * TCPL;                                // [32][TCPL]
    float* red = reinterpret_cast<float*>(Pl + 32 * TCPL);    // [4][32]
    float* mrow = red + 4 * 32;
    float* lrow = mrow + 32;
    float* arow = lrow + 32;
    const int t = blockIdx.x, sp = blockIdx.y, w = threadIdx.x >> 5, ln = threadIdx.x & 31, g = ln >> 2, q4 = ln & 3;
#pragma unroll 8
    for (int i = threadIdx.x; i < 24 * KVLR / 4; i += 128) {   // float4 loads, all in flight (latency-bound otherwise)
        const int h = i / (KVLR / 4), d = (i % (KVLR / 4)) * 4;
        const float4 v4 = h < nh ? *reinterpret_cast<const float4*>(qlat + ((size_t)t * nh + h) * KVLR + d)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        const float v[4] = {v4.x * scale, v4.y * scale, v4.z * scale, v4.w * scale};
        bf16 hi[4], lo[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { hi[k] = __float2bfloat16(v[k]); lo[k] = __float2bfloat16(v[k] - __bfloat162float(hi[k])); }
        *reinterpret_cast<uint2*>(Qh + h * TCLD + d) = make_uint2(pack2(hi[0], hi[1]), pack2(hi[2], hi[3]));
        *reinterpret_cast<uint2*>(Ql + h * TCLD + d) = make_uint2(pack2(lo[0], lo[1]), pack2(lo[2], lo[3]));
    }
    if (threadIdx.x < 32) { mrow[threadIdx.x] = -FLT_MAX; lrow[threadIdx.x] = 0.f; }
    const int ns = nsel[t];
    const int n = ns < 0 ? n0 + t + 1 : ns;
    const int ch = (n + nsp - 1) / nsp, j0 = min(n, sp * ch), j1 = min(n, j0 + ch);
    const int* sl = sel + (size_t)t * MAXSEL;
    float o[2][16][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) o[mt][j][c] = 0.f;
    for (int k0 = j0; k0 < j1; k0 += TCK) {
        const int nk = min(TCK, j1 - k0);
        __syncthreads();   // previous tile's readers are done
        if constexpr (F::ID_ != KV_BF16) {   // [glm-kv-bits] the same thread -> key row map, unpacked on the way
            const int r = threadIdx.x >> 2, j = k0 + r;
            const typename F::lat_t* row = kc + (size_t)(r < nk ? (ns < 0 ? j : sl[j]) : 0) * c_kst;
            typename F::Raw rw[8];
#pragma unroll
            for (int c = 0; c < 8; c++) F::load16(row, (threadIdx.x & 3) * 8 + c, rw[c]);
            kv_unpack_tile<F>(rw, Ks, r < nk);
        } else {   // thread -> one key row (one index load), 16 chunks of 16 bytes
            const int r = threadIdx.x >> 2, c0 = (threadIdx.x & 3) * 128;
            const int j = k0 + r;
            const int tk = r < nk ? (ns < 0 ? j : sl[j]) : 0;
            const bf16* src = kc + (size_t)tk * c_kst + c0;
            bf16* dst = Ks + r * TCLD + c0;
#pragma unroll
            for (int c = 0; c < 128; c += 8) {
                const unsigned sa = (unsigned)__cvta_generic_to_shared(dst + c);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src + c), "r"(r < nk ? 16 : 0));
            }
        }
        if constexpr (F::ID_ == KV_BF16) {
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 4
        for (int kk = 0; kk < KVLR; kk += 16) {
            unsigned b[2];
            const bf16* kr = Ks + (8 * w + g) * TCLD + kk + 2 * q4;
            b[0] = *reinterpret_cast<const unsigned*>(kr);
            b[1] = *reinterpret_cast<const unsigned*>(kr + 8);
#pragma unroll
            for (int pq = 0; pq < (QLO ? 2 : 1); pq++) {
                const bf16* Qs = pq ? Ql : Qh;
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    unsigned a[4];
                    const bf16* qr = Qs + (16 * mt + g) * TCLD + kk + 2 * q4;
                    a[0] = *reinterpret_cast<const unsigned*>(qr);
                    a[2] = *reinterpret_cast<const unsigned*>(qr + 8);
                    if (mt == 0) {
                        a[1] = *reinterpret_cast<const unsigned*>(qr + 8 * TCLD);
                        a[3] = *reinterpret_cast<const unsigned*>(qr + 8 * TCLD + 8);
                    } else {
                        a[1] = 0u; a[3] = 0u;
                    }
                    mma16816(s[mt], a, b);
                }
            }
        }
        const int key0 = 8 * w + 2 * q4;
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            if (key0 >= nk) { s[mt][0] = -FLT_MAX; s[mt][2] = -FLT_MAX; }
            if (key0 + 1 >= nk) { s[mt][1] = -FLT_MAX; s[mt][3] = -FLT_MAX; }
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                float m = fmaxf(s[mt][2 * hh], s[mt][2 * hh + 1]);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if (q4 == 0) red[w * 32 + 16 * mt + 8 * hh + g] = m;
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int r = threadIdx.x;
            const float mo = mrow[r];
            const float mn = fmaxf(mo, fmaxf(fmaxf(red[r], red[32 + r]), fmaxf(red[64 + r], red[96 + r])));
            arow[r] = mo == -FLT_MAX ? 0.f : __expf(mo - mn);
            mrow[r] = mn;
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int r = 16 * mt + 8 * hh + g;
                const float mn = mrow[r];
                const float p0 = s[mt][2 * hh] == -FLT_MAX ? 0.f : __expf(s[mt][2 * hh] - mn);
                const float p1 = s[mt][2 * hh + 1] == -FLT_MAX ? 0.f : __expf(s[mt][2 * hh + 1] - mn);
                const bf16 h0 = __float2bfloat16(p0), h1 = __float2bfloat16(p1);
                *reinterpret_cast<unsigned*>(Ph + r * TCPL + key0) = pack2(h0, h1);
                *reinterpret_cast<unsigned*>(Pl + r * TCPL + key0) =
                    pack2(__float2bfloat16(p0 - __bfloat162float(h0)), __float2bfloat16(p1 - __bfloat162float(h1)));
                float sm = p0 + p1;
                sm += __shfl_xor_sync(0xffffffffu, sm, 1);
                sm += __shfl_xor_sync(0xffffffffu, sm, 2);
                if (q4 == 0) red[w * 32 + r] = sm;
            }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int r = threadIdx.x;
            lrow[r] = lrow[r] * arow[r] + red[r] + red[32 + r] + red[64 + r] + red[96 + r];
        }
        float al[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) { al[mt][0] = arow[16 * mt + g]; al[mt][1] = arow[16 * mt + 8 + g]; }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int j = 0; j < 16; j++) {
                o[mt][j][0] *= al[mt][0]; o[mt][j][1] *= al[mt][0];
                o[mt][j][2] *= al[mt][1]; o[mt][j][3] *= al[mt][1];
            }
#pragma unroll
        for (int kk = 0; kk < TCK; kk += 16) {
            unsigned a[2][2][4];
#pragma unroll
            for (int pq = 0; pq < 2; pq++)
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    const bf16* pr = (pq ? Pl : Ph) + (16 * mt + g) * TCPL + kk + 2 * q4;
                    a[pq][mt][0] = *reinterpret_cast<const unsigned*>(pr);
                    a[pq][mt][1] = *reinterpret_cast<const unsigned*>(pr + 8 * TCPL);
                    a[pq][mt][2] = *reinterpret_cast<const unsigned*>(pr + 8);
                    a[pq][mt][3] = *reinterpret_cast<const unsigned*>(pr + 8 * TCPL + 8);
                }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int d = 128 * w + 8 * j + g;
                const bf16* vr = Ks + (kk + 2 * q4) * TCLD + d;
                unsigned b[2];
                b[0] = pack2(vr[0], vr[TCLD]);
                b[1] = pack2(vr[8 * TCLD], vr[9 * TCLD]);
                mma16816(o[0][j], a[0][0], b);
                mma16816(o[1][j], a[0][1], b);
                if (PLO) {
                    mma16816(o[0][j], a[1][0], b);
                    mma16816(o[1][j], a[1][1], b);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int h = 16 * mt + 8 * hh + g;
            if (h >= nh) continue;
            const size_t ob = ((size_t)t * nh + h) * nsp + sp;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int d = 128 * w + 8 * j + 2 * q4;
                *reinterpret_cast<float2*>(pacc + ob * KVLR + d) = make_float2(o[mt][j][2 * hh], o[mt][j][2 * hh + 1]);
            }
            if (w == 0 && q4 == 0) { pm[ob] = mrow[h]; pl[ob] = lrow[h]; }
        }
}
__global__ void k_mla_comb_n(const float* pm, const float* pl, const float* pacc, float* ctx, int nsp) {
    const size_t th = blockIdx.x;  // t * nh + h
    // split factors in shared memory (a runtime-indexed f[TDSP] was a 128-byte stack frame per thread); same values
    // and the same summation order as before
    __shared__ float f[TDSP];
    float M = -FLT_MAX;
    for (int s = 0; s < nsp; s++) M = fmaxf(M, pm[th * nsp + s]);
    if (threadIdx.x < nsp) {
        const float v = pm[th * nsp + threadIdx.x];
        f[threadIdx.x] = v == -FLT_MAX ? 0.f : __expf(v - M);
    }
    __syncthreads();
    float Lt = 0.f;
    for (int s = 0; s < nsp; s++) Lt += pl[th * nsp + s] * f[s];
    for (int c = threadIdx.x; c < KVLR; c += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < nsp; s++) a += pacc[(th * nsp + s) * KVLR + c] * f[s];
        ctx[th * KVLR + c] = a / Lt;
    }
}
void mla_attn_tc_dec(const float* qlat, const bf16* kc, const int* sel, const int* nsel, float* ctx, int nh, int n0,
                     int T, float scale, cudaStream_t st, const int* dp, float* scr, int nsp) {
    nsp = std::max(1, std::min(nsp, TDSP));
    float* pm = scr;
    float* pl = pm + (size_t)T * nh * nsp;
    float* pacc = pl + (size_t)T * nh * nsp;
    const size_t sm = (size_t)(48 * TCLD + TCK * TCLD + 64 * TCPL) * 2 + (4 * 32 + 3 * 32) * 4;
    static bool init[KV_IDS][16] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    static const int prec = getenv("GLM_MLA_TC_PREC") ? atoi(getenv("GLM_MLA_TC_PREC")) : 3;  // bit 0: Q lo, bit 1: P lo
    kv_launch([&](auto x) {
        using F = decltype(x);
        auto kf = prec == 3 ? k_mla_tc_dec<true, true, F> : prec == 1 ? k_mla_tc_dec<true, false, F>
                : prec == 2 ? k_mla_tc_dec<false, true, F> : k_mla_tc_dec<false, false, F>;
        if (!init[F::ID_][dev]) {
            for (auto f : {k_mla_tc_dec<true, true, F>, k_mla_tc_dec<true, false, F>, k_mla_tc_dec<false, true, F>, k_mla_tc_dec<false, false, F>})
                CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
            init[F::ID_][dev] = true;
        }
        kf<<<dim3(T, nsp), 128, sm, st>>>(qlat, (const typename F::lat_t*)kc, sel, nsel, pm, pl, pacc, nh, n0, scale, dp, nsp);
    });
    k_mla_comb_n<<<T * nh, 128, 0, st>>>(pm, pl, pacc, ctx, nsp);
}

// round 8: absorbed-MLA up projections from bf16 weights (the checkpoint's own precision; fp32 accumulation) for decode
// rows: qlat[t][h][c] = sum_d wuk[h][d][c] q[t][h * DN + d]; ov[t][h][v] = sum_c wuv[h][v][c] ctx[t][h][c]
// k_uk: grid (nh, KVLR / 128), 256 threads = 16 column groups of 8 x 16 d-groups of 16; fixed-order smem reduction
__global__ void __launch_bounds__(256) k_mla_uk(const bf16* wuk, const float* qq, int ldq, float* qlat, int nh, int T) {
    __shared__ float red[16][MR][128];
    const int h = blockIdx.x, c0 = blockIdx.y * 128, cg = threadIdx.x & 15, dg = threadIdx.x >> 4;
    float acc[MR][8];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int i = 0; i < 8; i++) acc[r][i] = 0.f;
    const bf16* wb = wuk + (size_t)h * DN * KVLR + c0 + cg * 8;
#pragma unroll 4
    for (int dd = 0; dd < 16; dd++) {
        const int d = dg * 16 + dd;
        const uint4 u = *reinterpret_cast<const uint4*>(wb + (size_t)d * KVLR);
        const bf16* b = reinterpret_cast<const bf16*>(&u);
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) wv[i] = __bfloat162float(b[i]);
#pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= T) break;
            const float x = qq[(size_t)r * ldq + h * DN + d];
#pragma unroll
            for (int i = 0; i < 8; i++) acc[r][i] += wv[i] * x;
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++) {
        if (r >= T) break;
#pragma unroll
        for (int i = 0; i < 8; i++) red[dg][r][cg * 8 + i] = acc[r][i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * 128; i += 256) {
        const int r = i / 128, c = i % 128;
        float a = 0.f;
        for (int g2 = 0; g2 < 16; g2++) a += red[g2][r][c];
        qlat[((size_t)r * nh + h) * KVLR + c0 + c] = a;
    }
}
// k_uv: a warp per (h, v), 8 warps per block
__global__ void __launch_bounds__(256) k_mla_uv(const bf16* wuv, const float* ctx, float* ov, int nh, int T) {
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (wid >= nh * DV) return;
    const int h = wid / DV, v = wid % DV;
    const bf16* wr = wuv + ((size_t)h * DV + v) * KVLR;
    float acc[MR] = {};
#pragma unroll
    for (int it = 0; it < 2; it++) {
        const int c = it * 256 + ln * 8;
        const uint4 u = *reinterpret_cast<const uint4*>(wr + c);
        const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
        for (int r = 0; r < MR; r++) {
            if (r >= T) break;
            const float* x = ctx + ((size_t)r * nh + h) * KVLR + c;
            const float4 x0 = *reinterpret_cast<const float4*>(x), x1 = *reinterpret_cast<const float4*>(x + 4);
            acc[r] += __bfloat162float(b[0]) * x0.x + __bfloat162float(b[1]) * x0.y + __bfloat162float(b[2]) * x0.z +
                      __bfloat162float(b[3]) * x0.w + __bfloat162float(b[4]) * x1.x + __bfloat162float(b[5]) * x1.y +
                      __bfloat162float(b[6]) * x1.z + __bfloat162float(b[7]) * x1.w;
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++) {
        if (r >= T) break;
        const float a = warp_sum(acc[r]);
        if (ln == 0) ov[((size_t)r * nh + h) * DV + v] = a;
    }
}
void mla_uk_bf16(const bf16* wuk, const float* qq, int ldq, float* qlat, int nh, int T, cudaStream_t st) {
    k_mla_uk<<<dim3(nh, KVLR / 128), 256, 0, st>>>(wuk, qq, ldq, qlat, nh, T);
}
void mla_uv_bf16(const bf16* wuv, const float* ctx, float* ov, int nh, int T, cudaStream_t st) {
    k_mla_uv<<<(nh * DV + 7) / 8, 256, 0, st>>>(wuv, ctx, ov, nh, T);
}

