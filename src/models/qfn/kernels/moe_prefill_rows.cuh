// One 512-thread block holds a complete gate/up group. Keep the rounded FP16 row in
// shared memory until all eight lanes can compute the scale for the down projection.
static __device__ __forceinline__ uint32_t kf_prefill_four(uint32_t idx, uint32_t signs) {
    const unsigned v = qe_prmt(kKfS0, kKfS1, idx);
    const unsigned neg = qe_prmt(signs, 0, 0xba98);
    const unsigned minus = qe_prmt(0xd5e2eefau, 0x81a0b5c6u, idx);
    return (neg & minus) | (~neg & v);
}

static __device__ __forceinline__ void kf_prefill_word(uint32_t w, uint32_t& rg, uint32_t& rg8) {
    const unsigned sel = w & 0x77777777u;
    const unsigned a = kf_prefill_four(sel, w), b = kf_prefill_four(sel >> 16, w << 4);
    rg = qe_prmt(a, b, 0x5140);
    rg8 = qe_prmt(a, b, 0x7362);
}

template<int N, bool S8 = false>
static __device__ __forceinline__ void prefill_gu_job(const PfJob& pj, const int* tl, const float* wl,
        const int8_t* xq, const float2* xqs, __half* tmp, int8_t (*xs)[64][128], float2 (*ss)[64][2]) {
    constexpr int W = 1, NW = S8 ? 4 : 2, stages = 4;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane / 4, t = lane & 3;
    const int r = tid / 8, m = pj.n;
    const int8_t* xr = xq + tl[pj.off + min(m - 1, r)] * XQ_LD;
    const float2* sr = xqs + tl[pj.off + min(m - 1, tid)] * XQS_LD;
    const uint4* qp = job_untag(pj.w.gq) + warp * (W * NW * 512) + lane;
    const __half* sp = pj.w.gs + warp * (W * 256) + g;
    auto copy = [](void* dst, const void* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
    };
    auto stage = [&](int k) {
        const int b = k % stages;
        if (r < N * 8) {
            const int off = tid % 8;
            copy(&xs[b][r][16 * (off ^ ((r & 1) * 4))], xr + k * 128 + off * 16);
        }
        if (tid < N * 8) copy(&ss[b][tid][0], sr + k * 2);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[W][N][4] = {};
#pragma unroll
    for (int k = 0; k < stages - 1; ++k) stage(k);
    uint4 next[W][NW];
    if constexpr (!S8) {
#pragma unroll
        for (int j = 0; j < NW; ++j) next[0][j] = __ldg(qp + 32 * j);
    }
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        const int b = k % stages;
        uint4 w[W][NW];
        float sc[W][2];
#pragma unroll
        for (int a = 0; a < W; ++a) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half value = sp[a * 256 + 16 * k + i * 8];
                sc[a][i] = S8 ? __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(value))) : __half2float(value) * kNf4Pf;
            }
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const uint4* ptr = qp + a * (NW * 512) + k * (NW * 32) + j * 32;
                if constexpr (!S8) {
                    w[a][j] = next[a][j];
                    if (k != 15) next[a][j] = __ldg(ptr + 64);
                } else w[a][j] = __ldg(ptr);
            }
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(stages - 2) : "memory");
        __syncthreads();
        if (k + stages - 1 < 16) stage(k + stages - 1);
        else asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t A[W][2][4];
#pragma unroll
            for (int a = 0; a < W; ++a) {
                if constexpr (S8) {
                    q_dequant_w8(w[a][2 * j], A[a][0]);
                    q_dequant_w8(w[a][2 * j + 1], A[a][1]);
                } else {
                    const uint4 z = w[a][j];
                    kf_prefill_word(z.x, A[a][0][0], A[a][0][1]);
                    kf_prefill_word(z.y, A[a][0][2], A[a][0][3]);
                    kf_prefill_word(z.z, A[a][1][0], A[a][1][1]);
                    kf_prefill_word(z.w, A[a][1][2], A[a][1][3]);
                }
            }
#pragma unroll
            for (int i = 0; i < N; ++i) {
                unsigned ci[W][4];
                const int col = 16 * ((j * 4 + t) ^ ((g & 1) << 2));
                const uint4 bx = *reinterpret_cast<const uint4*>(&xs[b][8 * i + g][col]);
                const float2 s0 = ss[b][8 * i + 2 * t][j], s1 = ss[b][8 * i + 2 * t + 1][j];
#pragma unroll
                for (int a = 0; a < W; ++a) q_mma_init(ci[a], A[a][0], bx.x,bx.y);
#pragma unroll
                for (int a = 0; a < W; ++a) q_mma(ci[a], A[a][1], bx.z,bx.w);
#pragma unroll
                for (int a = 0; a < W; ++a) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 v = e & 1 ? s1 : s0;
                        float z = __fmaf_rn(__uint_as_float(ci[a][e]), v.x, v.y);
                        acc[a][i][e] = __fmaf_rn(z,sc[a][e >> 1],acc[a][i][e]);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r0 = 8 * i + t * 2 + e;
            if (r0 < m) {
                const float coeff = wl[pj.off + r0];
#pragma unroll
                for (int a = 0; a < W; ++a)
                    store_xh(tmp + r0 * GRP, (W * warp + a) * 8 + g,
                             silu(acc[a][i][e]) * acc[a][i][e + 2] * coeff);
            }
        }
    }
}
constexpr int kPfGuSm86Bytes = GQ_NST * GQ_TT * (GQ_KS + (GQ_KS / 64) * sizeof(float2)) + 64 * GRP * sizeof(__half);

__global__ void __launch_bounds__(512, 1) k_prefill_gu_sm86(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
        const int* __restrict__ tl, const float* __restrict__ wl, const int8_t* __restrict__ xq,
        const float2* __restrict__ xqs, __half* __restrict__ act) {
    extern __shared__ __align__(16) unsigned char mem[];
    auto* xs = reinterpret_cast<int8_t (*)[GQ_TT][GQ_KS]>(mem);
    auto* ss = reinterpret_cast<float2 (*)[GQ_TT][GQ_KS / 64]>(mem + GQ_NST * GQ_TT * GQ_KS);
    auto* tmp = reinterpret_cast<__half*>(mem + GQ_NST * GQ_TT * (GQ_KS + (GQ_KS / 64) * sizeof(float2)));
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < nj; jb += gridDim.x) {
        const PfJob pj = jobs[nj - 1 - jb];
        __half* dst = act + (size_t)pj.aoff * GRP;
        if (job_s8<5>(pj.w.gq)) {
            prefill_gu_job<8, true>(pj, tl, wl, xq, xqs, tmp, xs, ss);
        } else {
            switch ((pj.n + 7) >> 3) {
            case 1: prefill_gu_job<1>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 2: prefill_gu_job<2>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 3: prefill_gu_job<3>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 4: prefill_gu_job<4>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 5: prefill_gu_job<5>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 6: prefill_gu_job<6>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 7: prefill_gu_job<7>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            case 8: prefill_gu_job<8>(pj, tl, wl, xq, xqs, tmp, xs, ss); break;
            }
        }
        __syncthreads();
        const int i = threadIdx.x & 7;
        for (int r = threadIdx.x >> 3; r < pj.n; r += blockDim.x / 8) {
            const unsigned mask = 255u << (threadIdx.x & 24);
            const unsigned char* row = reinterpret_cast<const unsigned char*>(tmp + (size_t)r * GRP);
            act_row_to_q(row, reinterpret_cast<unsigned char*>(dst + (size_t)r * GRP), i, mask);
        }

        __syncthreads();
    }
}
