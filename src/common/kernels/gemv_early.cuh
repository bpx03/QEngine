// Shared GEMV kernels (27B, Flash-Next / Qwen4): early-launch GEMV experiment. Lines 1421-1595 of gemv.cu before the shared-kernels split.
// Holds: gemv_w4h_early kernel, flag_kernel; the anonymous namespace closes here; gemv_w4h_early, flag_set_after.
// Piece of gemv.cu, included there inside the anonymous namespace (it closes it); not a standalone file.
// ---- experiment: GEMV launched before its input is ready. Each warp stages the weights
// and scales of its first D groups in registers, then the block waits for `flag` (a stand-in for the
// all-reduce that produces x), then runs the m <= 8 H16 loop with a D-deep register ring. Same
// arithmetic order as gemv_w4h_kernel<1> (bit-identical outputs).
#ifndef QE_EARLY_POLL_NS
#define QE_EARLY_POLL_NS 32
#endif
constexpr unsigned kEarlyPollNs = QE_EARLY_POLL_NS;  // consumer poll of the ready tag (hundreds of pollers)
__device__ __forceinline__ uint4 ld_coherent(const uint4* p) {  // ld.global (L1-cached, not .nc)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

template <int D, int S, bool XCG>
__global__ void __launch_bounds__(256, 4) gemv_w4h_early_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                const __half* xh, int ldx, float* __restrict__ y, int ldy, int m,
                const unsigned* flag, const unsigned* epoch, int idx, bool glu, __half* __restrict__ yh, int ldyh,
                const FusedAR far, bool fused) { QE_IDLE_PROBE_SITE;
    extern __shared__ uint4 stage[];  // [warp][S][2][32]: groups gb + D .. gb + D + S - 1
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, chunks = K >> 6;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * chunks * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const int tok = g < m ? g : 0;
    const uint4* xr = reinterpret_cast<const uint4*>(xh + (size_t)tok * ldx + t * 16);
    uint4 w[D][2];
    bf16 s0[D], s8[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        if (gb + d < ge) {
            w[d][0] = ldg_stream(qp + (size_t)(2 * (gb + d)) * 32);
            w[d][1] = ldg_stream(qp + (size_t)(2 * (gb + d) + 1) * 32);
            s0[d] = sp[(gb + d) * 16 + g];
            s8[d] = sp[(gb + d) * 16 + g + 8];
        }
    uint4* stw = stage + (size_t)warp * S * 64;
#pragma unroll
    for (int j = 0; j < S; j++)
        if (gb + D + j < ge) {
            const uint4* src = qp + (size_t)(2 * (gb + D + j)) * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(stw + j * 64 + lane)), "l"(src));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(stw + j * 64 + 32 + lane)), "l"(src + 32));
        }
    asm volatile("cp.async.commit_group;");
    if (fused && r < arf::items(far)) arf::ll16_chunk(far);  // this block also reduces 32 words of a row
    if (flag) {
        if (threadIdx.x == 0) {
            unsigned long long t0, t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            // engine: the all-reduce's tag ready[idx] == epoch * 1024 + idx + 1; bench: flag != 0
            const unsigned* f = epoch ? flag + idx : flag;
            const unsigned want = epoch ? *epoch * 1024u + (unsigned)idx + 1u : 0u;
            unsigned ws = 0;
            for (;;) {
                unsigned v;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
                if (epoch ? v == want : v != 0u) break;
                __nanosleep(kEarlyPollNs);
                if (epoch) {  // engine: the collective watchdog (peers may legitimately lag by tens of ms: lazy graph capture on one GPU)
                    QE_WD_POLL(ws, kWdEarlyGemv, -1, want, v);
                } else {      // bench: give up after 10 s
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
                    if (t1 - t0 > 10000000000ull) { atomicAdd((unsigned*)flag + 2048, 1u); break; }
                }
            }
            __threadfence();
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    for (int g0 = gb; g0 < ge; g0 += D) {
#pragma unroll
        for (int d = 0; d < D; d++) {
            const int gi = g0 + d;
            if (gi >= ge) break;
            const float sg = xh_scale(s0[d]), sg8 = xh_scale(s8[d]);
            uint32_t h[2] = {0u, 0u};
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wc = w[d][c];
                const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
                uint4 b[2];
                b[0] = XCG ? __ldcg(xr + (size_t)ch * 8) : ld_coherent(xr + (size_t)ch * 8);
                b[1] = XCG ? __ldcg(xr + (size_t)ch * 8 + 1) : ld_coherent(xr + (size_t)ch * 8 + 1);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint32_t a[4];
                    xh_dequant(words[j], a);
                    const uint4& bb = b[j >> 1];
                    xh_mma(h, a, (j & 1) ? bb.z : bb.x, (j & 1) ? bb.w : bb.y);
                }
                xh_flush(acc[0], h, sg, sg8);
            }
            if (gi + D < ge) {
                const int sj = gi - gb;  // staged index of group gi + D
                if (S > 0 && sj < S) {
                    w[d][0] = stw[sj * 64 + lane];
                    w[d][1] = stw[sj * 64 + 32 + lane];
                } else {
                    w[d][0] = ldg_stream(qp + (size_t)(2 * (gi + D)) * 32);
                    w[d][1] = ldg_stream(qp + (size_t)(2 * (gi + D) + 1) * 32);
                }
                s0[d] = sp[(gi + D) * 16 + g];
                s8[d] = sp[(gi + D) * 16 + g + 8];
            }
        }
    }
    reduce_store_nt<1>(acc, nwarps, y, ldy, m, r * 16, glu, yh, ldyh);
}

// AR stand-in for the co-residency test: `blocks` blocks of `threads` threads (LL16: m x 768) spin for
// ns, then the last block to finish sets the flag
__global__ void flag_kernel(unsigned* flag, unsigned v, unsigned long long ns, const uint4* src, uint4* dst, int n16) { QE_IDLE_PROBE_SITE;
    __shared__ int last;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        } while (t1 - t0 < ns);
        __threadfence();
        last = atomicAdd(flag + 1024, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (threadIdx.x == 0 && last) {
        flag[1024] = 0;
        __threadfence();
        *(volatile unsigned*)flag = v;
    }
}

}  // namespace

void gemv_w4h_early(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, int depth,
                    const unsigned* flag, int nw_override, cudaStream_t st, const unsigned* epoch, int idx,
                    __half* yh, int ldyh, const FusedAR* far) {
    CHECK(w.bits == 4, "gemv_w4h_early: INT4 weights only");  // the engine never launches it for Q8 (allreduce_early)
    const FusedAR fa = far ? *far : FusedAR{};
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= 8 && ldx % 64 == 0, "gemv_w4h_early %d %d %d", w.n, w.k, m);
    const int tiles = w.n / 16;
    const int nw = nw_override > 0 ? nw_override : pick_warps(tiles, w.k / 128, true);
    const bool xcg = depth >= 100;  // + 100: x through L2 only
    depth %= 100;
    const int S = depth / 10, D = depth % 10;  // depth = 10 * smem-staged groups + register groups
#define QE_E(D_, S_) do { if (xcg) QE_E3(D_, S_, true); else QE_E3(D_, S_, false); } while (0)
#define QE_E3(D_, S_, X_) do { const size_t sm = (size_t)nw * (S_) * 64 * 16; \
        static bool once = false; if (!once) { once = true; CUDA_CHECK(cudaFuncSetAttribute(gemv_w4h_early_kernel<D_, S_, X_>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024)); } \
        gemv_w4h_early_kernel<D_, S_, X_><<<tiles, nw * 32, sm, st>>>(w.q, w.s, w.k, xh, ldx, y, ldy, m, flag, epoch, idx, w.glu, yh, ldyh, fa, far != nullptr); } while (0)
    if (S == 0) {
        if (D <= 1) QE_E(1, 0);
        else if (D == 2) QE_E(2, 0);
        else if (D <= 4) QE_E(4, 0);
        else if (D <= 6) QE_E(6, 0);
        else QE_E(8, 0);
    } else if (S <= 2) QE_E(2, 2);
    else if (S <= 4) QE_E(2, 4);
    else QE_E(2, 6);
#undef QE_E
#undef QE_E3
}
void flag_set_after(unsigned* flag, unsigned v, double us, cudaStream_t st, int blocks, int threads,
                    const void* src, void* dst, size_t bytes) {
    flag_kernel<<<blocks, threads, 0, st>>>(flag, v, (unsigned long long)(us * 1000), (const uint4*)src, (uint4*)dst,
                                            (int)(bytes / 16));
}

