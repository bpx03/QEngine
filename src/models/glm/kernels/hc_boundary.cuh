// GLM kernels: fused decode block boundary. Lines 240-474 of src/glm/glm_kernels.cu before the split.
// Holds: gbar, k_boundary, boundary, k_merge, merge, k_final, final_norm.
// A piece of kernels.cu, included there inside namespace glm after hc.cuh; not a standalone header.
// ---------------------------------------------------------------- fused decode block boundary
// grid barrier on flags (all blocks are resident: BNB blocks of 256 threads, 2 per SM): the last arriver resets the
// count and bumps the generation
__device__ __forceinline__ void gbar(unsigned* cnt, unsigned* gen, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned g = *(volatile unsigned*)gen;
        __threadfence();
        if (atomicAdd(cnt, 1u) == nb - 1) {
            *(volatile unsigned*)cnt = 0;
            __threadfence();
            atomicAdd(gen, 1u);
        } else {
            while (*(volatile unsigned*)gen == g) {}
        }
        __threadfence();
    }
    __syncthreads();
}
constexpr int BNB = 128, BCOL = H / BNB;  // blocks, columns per block (x 4 streams)
constexpr int BNP = NMIX + 1 + 10;          // partials per row and block: 24 mixes, sum of squares, Gram of the streams
// one decode block boundary for T <= 8 rows: R <- merge(R, post, comb, a) of the finished block, then the next block's
// mHC (mixes, Sinkhorn, pre / post / comb, x = sum pre_i R_i, rms * ln) -> post, comb, xf, xb. Replaces k_merge +
// k_mhc_mix + k_mhc_pre (3 launches, single-block mhc_pre per row) by one kernel with one grid barrier: the rms of x
// comes from the 4 x 4 Gram matrix of the new streams (|x|^2 = pre^T G pre), so no second reduction is needed.
__global__ void __launch_bounds__(256, 2) k_boundary(float* R, float* post, float* comb, const float* a, const float* fn,
                                                     const float* base, const float* scale, const float* ln, float* xf,
                                                     bf16* xb, int T, float* mixp, float* ssx, unsigned* bar, int dbg) {
    __shared__ float ys[8][4][BCOL];
    __shared__ float fs[NMIX][4][BCOL];
    __shared__ float pr[8][4], ivs[8];
    (void)ssx;
    const int b = blockIdx.x, c0 = b * BCOL, tid = threadIdx.x, w = tid >> 5, ln_ = tid & 31;
    for (int i = tid; i < NMIX * 4 * BCOL; i += 256) {
        const int j = i / (4 * BCOL), s = (i / BCOL) % 4, c = i % BCOL;
        fs[j][s][c] = fn[(size_t)j * RW + s * H + c0 + c];
    }
    for (int i = tid; i < T * 4 * BCOL; i += 256) {
        const int t = i / (4 * BCOL), k = (i / BCOL) % 4, c = i % BCOL, col = c0 + c;
        const float* r = R + (size_t)t * RW;
        const float* cb = comb + t * 16;
        ys[t][k][c] = post[t * 4 + k] * a[(size_t)t * H + col] + cb[k] * r[col] + cb[4 + k] * r[H + col] +
                      cb[8 + k] * r[2 * H + col] + cb[12 + k] * r[3 * H + col];
    }
    __syncthreads();
    for (int i = tid; i < T * 4 * BCOL; i += 256) {
        const int t = i / (4 * BCOL), k = (i / BCOL) % 4, c = i % BCOL;
        R[(size_t)t * RW + k * H + c0 + c] = ys[t][k][c];
    }
    // partials: warp w takes items w, w + 8, ... of (row, partial); lane = column
    for (int it = w; it < T * BNP; it += 8) {
        const int t = it / BNP, j = it % BNP;
        float v;
        if (j < NMIX)
            v = fs[j][0][ln_] * ys[t][0][ln_] + fs[j][1][ln_] * ys[t][1][ln_] + fs[j][2][ln_] * ys[t][2][ln_] +
                fs[j][3][ln_] * ys[t][3][ln_];
        else if (j == NMIX)
            v = ys[t][0][ln_] * ys[t][0][ln_] + ys[t][1][ln_] * ys[t][1][ln_] + ys[t][2][ln_] * ys[t][2][ln_] +
                ys[t][3][ln_] * ys[t][3][ln_];
        else {  // Gram entry (p, q), p <= q
            const int g = j - NMIX - 1;
            const int p = g < 4 ? 0 : g < 7 ? 1 : g < 9 ? 2 : 3;
            const int q = g < 4 ? g : g < 7 ? g - 3 : g < 9 ? g - 5 : 3;
            v = ys[t][p][ln_] * ys[t][q][ln_];
        }
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (ln_ == 0) mixp[((size_t)t * BNP + j) * BNB + b] = v;
    }
    if (dbg == 1) return;
    gbar(bar, bar + 1, gridDim.x);
    if (dbg == 2) return;
    __shared__ float tot[8][BNP];
    // each item (row, partial) is summed by one block over the 128 block partials (fixed order), then shared
    float* totg = mixp + (size_t)8 * BNP * BNB;
    for (int it = b; it < T * BNP; it += gridDim.x)
        if (w == 0) {
            const float* src = mixp + (size_t)it * BNB;
            float v = (src[ln_] + src[32 + ln_]) + (src[64 + ln_] + src[96 + ln_]);
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (ln_ == 0) totg[it] = v;
        }
    gbar(bar, bar + 1, gridDim.x);
    for (int i = tid; i < T * BNP; i += 256) tot[i / BNP][i % BNP] = totg[i];
    __syncthreads();
    if (dbg == 3) return;
    if (w < T) {
        const int t = w;
        const float inv = rsqrtf(tot[t][NMIX] / RW + EPS);
        const float m_pre = tot[t][ln_ & 3] * inv, m_post = tot[t][4 + (ln_ & 3)] * inv;
        const float m_c = tot[t][8 + (ln_ & 15)] * inv;
        if (ln_ < 4) {
            pr[t][ln_] = sigm(m_pre * scale[0] + base[ln_]) + HC_EPS;
            if (b == 0) post[t * 4 + ln_] = 2.f * sigm(m_post * scale[1] + base[4 + ln_]);
        }
        float c = m_c * scale[2] + base[8 + (ln_ & 15)];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        c = expf(c - mx);
        float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
        sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        c = c / sm + HC_EPS;
        for (int itr = 0; itr < SINK; itr++) {
            if (itr > 0) {
                float rr = c + __shfl_xor_sync(0xffffffffu, c, 1);
                rr += __shfl_xor_sync(0xffffffffu, rr, 2);
                c /= rr + HC_EPS;
            }
            float qq = c + __shfl_xor_sync(0xffffffffu, c, 4);
            qq += __shfl_xor_sync(0xffffffffu, qq, 8);
            c /= qq + HC_EPS;
        }
        if (b == 0 && ln_ < 16) comb[t * 16 + ln_] = c;
        __syncwarp();
        if (ln_ == 0) {  // |x|^2 = pre^T G pre from the Gram entries (upper triangle)
            float xx = 0.f;
            for (int g = 0; g < 10; g++) {
                const int p = g < 4 ? 0 : g < 7 ? 1 : g < 9 ? 2 : 3;
                const int q = g < 4 ? g : g < 7 ? g - 3 : g < 9 ? g - 5 : 3;
                xx += (p == q ? 1.f : 2.f) * pr[t][p] * pr[t][q] * tot[t][NMIX + 1 + g];
            }
            ivs[t] = rsqrtf(xx / H + EPS);
        }
    }
    __syncthreads();
    if (dbg == 4) return;
    for (int i = tid; i < T * BCOL; i += 256) {
        const int t = i / BCOL, c = i % BCOL;
        const float x = pr[t][0] * ys[t][0][c] + pr[t][1] * ys[t][1][c] + pr[t][2] * ys[t][2][c] + pr[t][3] * ys[t][3][c];
        const float v = x * ivs[t] * ln[c0 + c];
        xf[(size_t)t * H + c0 + c] = v;
        xb[(size_t)t * H + c0 + c] = __float2bfloat16(v);
    }
}
void boundary(float* R, float* post, float* comb, const float* a, const float* fn, const float* base, const float* scale,
              const float* ln, float* xf, bf16* xb, int T, float* scratch, unsigned* bar, cudaStream_t st) {
    float* mixp = scratch;
    float* ssx = nullptr;
    static const int dbg = [] { const char* e = getenv("GLM_BND_DBG"); return e ? atoi(e) : 0; }();
    k_boundary<<<BNB, 256, 0, st>>>(R, post, comb, a, fn, base, scale, ln, xf, xb, T, mixp, ssx, bar, dbg);
}

// R_i <- post_i a + sum_j comb[j][i] R_j
__global__ void k_merge(float* R, const float* post, const float* comb, const float* a, float* ssp) {
    __shared__ float sh[32];
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* r = R + (size_t)t * RW;
    const float* c = comb + t * 16;
    const float* p = post + t * 4;
    const float x0 = r[i], x1 = r[H + i], x2 = r[2 * H + i], x3 = r[3 * H + i];
    const float av = a[(size_t)t * H + i];
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float y = p[k] * av + c[k] * x0 + c[4 + k] * x1 + c[8 + k] * x2 + c[12 + k] * x3;
        r[k * H + i] = y;
        q += y * y;
    }
    if (ssp) {  // this block's part of the sum of squares of the new streams (the next mhc_pre skips its own pass)
        q = block_sum(q, sh);
        if (threadIdx.x == 0) ssp[t * (H / 256) + blockIdx.x] = q;
    }
}
void merge(float* R, const float* post, const float* comb, const float* a, int T, cudaStream_t st, float* ssp) {
    k_merge<<<dim3(H / 256, T), 256, 0, st>>>(R, post, comb, a, ssp);
}
// final head input: rms(mean of streams) * w -> bf16
__global__ void k_final(const float* R, const float* w, bf16* xb, float* hf) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * RW;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = 0.25f * (r[i] + r[H + i] + r[2 * H + i] + r[3 * H + i]);
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float iv = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = 0.25f * (r[i] + r[H + i] + r[2 * H + i] + r[3 * H + i]) * iv * w[i];
        xb[(size_t)t * H + i] = __float2bfloat16(v);
        if (hf) hf[(size_t)t * H + i] = v;
    }
}
void final_norm(const float* R, const float* w, bf16* xb, float* hf, int T, cudaStream_t st) {
    k_final<<<T, 512, 0, st>>>(R, w, xb, hf);
}

