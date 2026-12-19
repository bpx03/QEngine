// Flash-Next / Qwen4 kernels: hyper-connections, prefill forms (C rows per chunk). Lines 7491-8551 of flash_kernels.cuh before the R4 split.
// Holds: k_hcd_pf*, k_fx_to_f, k_dbg_selhash, k_ss_pf, k_hc_mid_pf*, k_hcu_pf*.
// A piece of kernels.cuh, included there inside namespace flash after kernels/drafter_lookup.cuh; not a standalone header.
// ------------------------------------------------------------------ prefill (C rows per chunk)
// HC down for C rows: k_hcd with the block's weights held in registers across 32-row token groups
__global__ void __launch_bounds__(256) k_hcd_pf(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                float* __restrict__ u, float* __restrict__ ss, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    const int r = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const int gb = br * (H / 128) + warp * (H / 128) / 8, ge = br * (H / 128) + (warp + 1) * (H / 128) / 8;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    uint4 w[3][4];
    float sgv[3], sg8v[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
        if (gb + a < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gb + a) * 4 + i) * 32);
            sgv[a] = __bfloat162float(sp[(gb + a) * 16 + g]);
            sg8v[a] = __bfloat162float(sp[(gb + a) * 16 + g + 8]);
        }
    __shared__ float red[8][NT][32][4];
    for (int t0 = 0; t0 < C; t0 += 8 * NT) {
        const int m = min(8 * NT, C - t0);
        bool act[NT];
        const float* xr[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            act[j] = 8 * j + g < m;
            xr[j] = R + (size_t)(t0 + (act[j] ? 8 * j + g : 0)) * RW + 2 * t4;
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int a = 0; a < 3; a++) {
            const int gi = gb + a;
            if (gi >= ge) break;
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const float2 x0 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0) : make_float2(0.f, 0.f);
                        const float2 x1 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0 + 8) : make_float2(0.f, 0.f);
                        mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[j][0] += c[j][0] * sgv[a]; acc[j][1] += c[j][1] * sgv[a]; acc[j][2] += c[j][2] * sg8v[a]; acc[j][3] += c[j][3] * sg8v[a];
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int j = 0; j < NT; j++) {
                for (int w2 = 1; w2 < 8; w2++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
                const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
                float* ub = u + br * HCD_ROWS + (size_t)t0 * HC * HCD_ROWS;
                if (n0 < m) { ub[(size_t)n0 * HC * HCD_ROWS + row0 + g] = acc[j][0]; ub[(size_t)n0 * HC * HCD_ROWS + row0 + g + 8] = acc[j][2]; }
                if (n1 < m) { ub[(size_t)n1 * HC * HCD_ROWS + row0 + g] = acc[j][1]; ub[(size_t)n1 * HC * HCD_ROWS + row0 + g + 8] = acc[j][3]; }
            }
        }
        __syncthreads();
    }
    if (r == 0) {  // sums of squares of stream br: one warp per row
        for (int t = warp; t < C; t += 8) {
            float q2 = 0.f;
            const float* rr = R + (size_t)t * RW + br * H;
            for (int d = lane; d < H; d += 32) q2 += rr[d] * rr[d];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
            if (lane == 0) ss[t * HC + br] = q2;
        }
    }
}
// ---- prefill HC v2: activations staged in shared memory (fp16), K split into slices, partial sums by atomics
// grid (3 tile groups of 7 tiles, 4 streams x 4 K-slices of 640, token groups of 32), 7 warps (one 16-row tile each)
constexpr int HKS = H / 4;  // QFN 640, Qwen4-35B 512
// deterministic mode (FLASH_DETERMINISTIC=1): float sums by integer atomics on a 2^-30 fixed-point grid
constexpr double FX_SCALE = 1073741824.0;
__device__ __forceinline__ unsigned long long fx_of(float v) { return (unsigned long long)__double2ll_rn((double)v * FX_SCALE); }
__global__ void k_fx_to_f(unsigned long long* __restrict__ ip, float* __restrict__ out, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = (float)((double)(long long)ip[i] / FX_SCALE);
        ip[i] = 0ull;
    }
}
// debug: order-independent hash of the selected block set of row blockIdx.x (+ its count)
__global__ void k_dbg_selhash(const int* __restrict__ isel, const int* __restrict__ insel, int stride, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, n = insel[r];
    unsigned long long h = threadIdx.x == 0 ? (unsigned long long)(n + 7) * 0x9E3779B97F4A7C15ull : 0ull;
    for (int i = threadIdx.x; i < n; i += blockDim.x) h += ((unsigned long long)(isel[(size_t)r * stride + i] + 1) * 0xBF58476D1CE4E5B9ull) ^ 0x94D049BB133111EBull;
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, h);
}
// NQ = K quarters per block (grid.y = HC * 4 / NQ). NQ = 2 (default): each output gets exactly 2 float atomic adds onto
// the zeroed buffer, and 0 + a + b == 0 + b + a exactly (RN add is commutative), so the sums do not depend on the block
// order ([qfn-boot-det]); NQ = 1 (FLASH_HCD_KS=4): 4 adds in any order (run to run noise)
// the exactly-2-adds argument needs: K of one stream = 4 quarters of HKS, 3 x 7 warps = all HCD_ROWS / 16 tiles
// (Qwen4-35B: 17 tiles of 21 warps, the 4 extra warps hold no tile: `tile` below)
static_assert(H == 4 * HKS && HKS % 128 == 0 && 3 * 7 * 16 >= HCD_ROWS, "k_hcd_pf2: grid / K split assumptions changed");
template <int NQ = 1>
__global__ void __launch_bounds__(224) k_hcd_pf2(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ u, int C, float* __restrict__ ss = nullptr,
                                                 unsigned long long* __restrict__ fxu = nullptr,
                                                 unsigned long long* __restrict__ fxss = nullptr) { QE_IDLE_PROBE_SITE;
    // ss (optional, zeroed): per (row, stream) sum of squares of R, added by the blocks of output group 0
    // fxu / fxss (deterministic mode): the same sums as exact fixed point (k_fx_to_f -> u / ss after)
    static_assert(NQ == 1 || NQ == 2, "k_hcd_pf2: NQ = 2 (2 adds per output, order-independent) or 1 (the old 4-way split)");
    constexpr int KSN = 4 / NQ;  // K splits per stream
    __shared__ __half act[32][HKS + 8];
    const int tg = blockIdx.x, br = blockIdx.y / KSN, ks = blockIdx.y % KSN, t0 = blockIdx.z * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = tg * 7 + warp;
    const bool tile = T < HCD_ROWS / 16;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)(tile ? T : 0) * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)(tile ? T : 0) * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float sq[5] = {0.f, 0.f, 0.f, 0.f, 0.f};  // rows warp, warp + 7, ... (32 rows over 7 warps: <= 5 each)
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r >= 32) break;
            float a = 0.f;
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            if (ss && tg == 0) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                sq[ri] += a;
            }
        }
        __syncthreads();
        if (tile) {
            const int g0 = kbase >> 7;
#pragma unroll 1
            for (int gi = g0; gi < g0 + HKS / 128; gi++) {
                uint4 w[4];
#pragma unroll
                for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
                const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
                float c[4][4];
#pragma unroll
                for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;  // within the slice
                        uint32_t aa[4];
                        a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                            mma16(c[j], aa, b0, b1);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
                }
            }
        }
    }
    if (ss && tg == 0 && lane == 0) {
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r < 32 && r < m) {
                if (fxss) atomicAdd(fxss + (size_t)(t0 + r) * HC + br, fx_of(sq[ri]));
                else atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
            }
        }
    }
    if (!tile) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        float* ub = u + br * HCD_ROWS;
        if (fxu) {
            unsigned long long* fb = fxu + br * HCD_ROWS;
            if (n0 < m) {
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][0]));
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][2]));
            }
            if (n1 < m) {
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][1]));
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][3]));
            }
            continue;
        }
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// [q4pf-hcfuse] one-rank prefill HC down (trunk_batch_1r): k_hcd_pf2<2> with all HCD_ROWS / 16 output tiles in one
// block (one warp per tile), so every R element is read by exactly one block, which may apply the pending residual
// update in place: UPD: R_i += inj_i * y (as k_hc_write; fmaf = its contracted FFMA), the updated R written back,
// staged and squared. Per (row, stream) the same sums as k_hcd_pf2<2>: each lane stages the same columns, the same
// shuffle reduce, 2 quarters per block, 2 K-split blocks = exactly 2 float atomic adds per output onto zero
// (bit-identical to k_hc_write + k_hcd_pf2<2>). grid (HC * 2, ceil(C / 32)), 32 * HCD_ROWS / 16 threads
// [q4pf-hcd2b] 2 blocks per SM (56 registers, no spill; ncu at 1: long-scoreboard bound staging, 34 % occupancy)
template <bool UPD>
// (2 blocks per SM only at 17 warps: QFN 21 warps x 2 would cap the registers at ~48, review L9)
__global__ void __launch_bounds__(32 * (HCD_ROWS / 16), HCD_ROWS / 16 <= 17 ? 2 : 1) k_hcd_pf1(const uint4* __restrict__ q, const bf16* __restrict__ s, float* __restrict__ R,
                                                               const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ u, int C, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    constexpr int NQ = 2, NW = HCD_ROWS / 16;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 1, ks = blockIdx.x & 1, t0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = warp;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    constexpr int RPW = (32 + NW - 1) / NW;  // rows per warp in the staging
    float sq[RPW];
#pragma unroll
    for (int ri = 0; ri < RPW; ri++) sq[ri] = 0.f;
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r >= 32) break;
            float a = 0.f;
            float injv = 0.f;
            if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) {
                    float4* rp = reinterpret_cast<float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                    v = *rp;
                    if (UPD) {
                        const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + (kbase - br * H) + c4 * 4);
                        v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        *rp = v;
                    }
                }
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            sq[ri] += a;
        }
        __syncthreads();
        const int g0 = kbase >> 7;
#pragma unroll 1
        for (int gi = g0; gi < g0 + HKS / 128; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r < 32 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
        }
    }
    const int row0 = T * 16;
    float* ub = u + br * HCD_ROWS;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// BENCH ONLY (bench/flash_hc_pf_bench.cu; no engine call site): 4 float atomic adds per output in block order, so its sums
// are run-to-run noise ([qfn-boot-det]); wiring it into the engine needs the 2-add split of k_hcd_pf2 first.
// k_hcd_pf2 with all 21 output tiles in one block of 21 warps (the R slice is staged once instead of 3 times) and the
// per (row, stream) sum of squares of R accumulated during the staging (ss must be zeroed; 4 K quarters add into it).
// grid (16 = 4 streams x 4 K quarters, ceil(C / 32)), 672 threads
__global__ void __launch_bounds__(672) k_hcd_pf3(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ u, float* __restrict__ ss, int C) { QE_IDLE_PROBE_SITE;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 2, ks = blockIdx.x & 3, t0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int kbase = br * H + ks * HKS;
    for (int r = warp; r < 32; r += blockDim.x >> 5) {  // a warp per row: the sum of squares reduces in-warp
        float a = 0.f;
        for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < m) v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
            *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
            *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, a);
    }
    __syncthreads();
    const int T = warp;
    if (T >= HCD_ROWS / 16) return;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int g0 = kbase >> 7;
#pragma unroll 1
    for (int gi = g0; gi < g0 + HKS / 128; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (8 * j >= m) break;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        float* ub = u + br * HCD_ROWS;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// per (row, stream) sum of squares of R. grid (C, 4), 256 threads
__global__ void k_ss_pf(const float* __restrict__ R, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int t = blockIdx.x, br = blockIdx.y;
    float a = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { const float v = R[(size_t)t * RW + br * H + d]; a += v * v; }
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) ss[t * HC + br] = a;
}
// per row: rinv, h = silu(z / 4) (fp16) and inj. grid C, 352 threads
__global__ void k_hc_mid_pf(const float* __restrict__ u, const float* __restrict__ ss, __half* __restrict__ hh,
                            float* __restrict__ rinv, float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
}
// [q4pf-hcfuse] k_hc_mid_pf that clears its inputs after reading them (u: all HCD_ROWS of the 4 streams, ss), so the
// next HC down adds onto zero without memsets. grid C, 352 threads (>= HCD_ROWS)
__global__ void k_hc_mid_pf1(float* __restrict__ u, float* __restrict__ ss, __half* __restrict__ hh,
                             float* __restrict__ rinv, float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    static_assert(HCD_ROWS <= 352, "k_hc_mid_pf1: one thread per u row");
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
    __syncthreads();  // every thread has read ss
    if (j < HCD_ROWS)
#pragma unroll
        for (int i = 0; i < HC; i++) u[((size_t)t * HC + i) * HCD_ROWS + j] = 0.f;
    if (j < HC) ss[t * HC + j] = 0.f;
}
// HC up + mix for C rows from precomputed h / rinv (as k_hcu_pf without the per-block prologue)
__global__ void __launch_bounds__(256) k_hcu_pf2(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    __shared__ __align__(16) __half hsb[2][8 * NT][LOWRANK + 8];  // double-buffered h rows (cp.async one group ahead)
    __shared__ __align__(16) float rinvb[2][8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    auto stage = [&](int t0, int buf) {
        const int m = min(8 * NT, C - t0);
        for (int i = tid; i < 8 * NT * LOWRANK / 8; i += 256) {  // 16-byte pieces
            const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&hsb[buf][r][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
        }
        if (tid < 8 * NT * HC) {
            const bool ok = tid / HC < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rinvb[buf][tid / HC][tid % HC]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                         "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    const int step = gridDim.y * 8 * NT;
    if (blockIdx.y * 8 * NT < C) stage(blockIdx.y * 8 * NT, 0);
    int buf = 0;
    for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1) {
        const int m = min(8 * NT, C - t0);
        if (t0 + step < C) { stage(t0 + step, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        __half (*hs)[LOWRANK + 8] = hsb[buf];
        float (*rinv)[HC] = rinvb[buf];
        if (T >= HCU_TILES) { __syncthreads(); continue; }
        // residual values of the epilogue first (independent of the MMAs: their latency overlaps them)
        float rv[NT][4];
        {
            const int i = g & 3;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    rv[j][e] = tok < m ? __ldg(R + (size_t)(t0 + tok) * RW + i * H + T * 4 + dd) : 0.f;
                }
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
#if FLASH_HCU_H16  // fp16-accumulate MMA per 64-k group (2x tensor rate), flushed to fp32 with the group scale
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#else
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#endif
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
#if FLASH_HCU_H16
                        xh_mma(c[j], aa, b0, b1);
#else
                        mma16(c[j], aa, b0, b1);
#endif
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
#if FLASH_HCU_H16
            {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
#else
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
#endif
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * rv[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
        __syncthreads();  // this buffer is restaged by the next iteration's prefetch
    }
}
// [q4pf-hcu1] k_hcu_pf2 with NT 8-row token tiles per stage and MINB blocks per SM (the same per-row arithmetic:
// bit-identical); one-rank trunk only
template <int NT, int MINB>
__global__ void __launch_bounds__(256, MINB) k_hcu_pf1(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) __half hsb[2][8 * NT][LOWRANK + 8];  // double-buffered h rows (cp.async one group ahead)
    __shared__ __align__(16) float rinvb[2][8 * NT][HC];
    // [q4pf-hcu-rs] the epilogue's residual values of the block's 32 columns x 4 streams, staged by cp.async with h
    // (coalesced 16-byte pieces instead of 4-byte loads per thread); rows past C zero-filled (the old loads gave 0.f)
    __shared__ __align__(16) float rsb[2][8 * NT][HC][32];
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H, "k_hcu_pf1: a block's tiles = 32 consecutive columns");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    auto stage = [&](int t0, int buf) {
        const int m = min(8 * NT, C - t0);
        for (int i = tid; i < 8 * NT * LOWRANK / 8; i += 256) {  // 16-byte pieces
            const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&hsb[buf][r][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
        }
        if (tid < 8 * NT * HC) {
            const bool ok = tid / HC < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rinvb[buf][tid / HC][tid % HC]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                         "r"(ok ? 4 : 0));
        }
        for (int i = tid; i < 8 * NT * HC * 8; i += 256) {  // R: [row][stream][8 pieces of 4 floats]
            const int r = i / (HC * 8), si = (i / 8) % HC, pc = i % 8;
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rsb[buf][r][si][pc * 4]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(R + (size_t)(t0 + (ok ? r : 0)) * RW + si * H + blockIdx.x * 32 + pc * 4), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    const int step = gridDim.y * 8 * NT;
    if (blockIdx.y * 8 * NT < C) stage(blockIdx.y * 8 * NT, 0);
    int buf = 0;
    for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1) {
        const int m = min(8 * NT, C - t0);
        if (t0 + step < C) { stage(t0 + step, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        __half (*hs)[LOWRANK + 8] = hsb[buf];
        float (*rinv)[HC] = rinvb[buf];
        if (T >= HCU_TILES) { __syncthreads(); continue; }
        // residual values of the epilogue first (independent of the MMAs: their latency overlaps them)
        float rv[NT][4];
        {
            const int i = g & 3;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    rv[j][e] = rsb[buf][tok][i][warp * 4 + dd];
                }
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
#if FLASH_HCU_H16  // fp16-accumulate MMA per 64-k group (2x tensor rate), flushed to fp32 with the group scale
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#else
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#endif
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
#if FLASH_HCU_H16
                        xh_mma(c[j], aa, b0, b1);
#else
                        mma16(c[j], aa, b0, b1);
#endif
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
#if FLASH_HCU_H16
            {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
#else
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
#endif
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * rv[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
        __syncthreads();  // this buffer is restaged by the next iteration's prefetch
    }
}
// [q4pf2-hcu] one-rank HC up + mix, k_hcu_pf1 rebuilt around its shared-memory traffic (same per-output arithmetic:
// bit-identical). k_hcu_pf1 per 16-token stage and warp: 64 4-byte B-fragment loads, the epilogue's 8 residual loads
// 16-way bank-conflicted ([tok][stream][32] read at one column per warp), (1 + w) from global memory, and 32 two-byte
// x / xh stores from a quarter of the lanes. Here: B fragments by ldmatrix.x4 (2 k16 steps per load), the residual
// pieces XOR-swizzled by (token, stream) (2-way), (1 + w) in registers, the x / xh tile assembled in shared memory by
// all lanes (the stream sum is a butterfly: every lane of a group holds it) and written by 16-byte stores one stage
// later, NST-stage cp.async ring with one barrier per stage, MMAs without asm volatile (the compiler interleaves the
// token tiles' chains). W16: the weight fragments converted to fp16 once (64 registers) instead of per stage.
// dynamic shared memory: hcu3_smem<NT, NST>(); grid (HCU_TILES / 8, row splits), 256 threads
__device__ __forceinline__ void hcu3_mma(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NT, int NST> __host__ __device__ constexpr int hcu3_smem() {
    return NST * (8 * NT * (LOWRANK + 8) * 2 + 8 * NT * HC * 4 + 8 * NT * HC * 32 * 4) + 2 * 8 * NT * 32 * 2 * 2;
}
template <int NT, int NST, int MINB, bool W16>
__global__ void __launch_bounds__(256, MINB) k_hcu_pf3(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    static_assert(FLASH_HCU_H16, "k_hcu_pf3: fp16-accumulate form only");
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H && NST >= 2, "k_hcu_pf3 shape");
    constexpr int TR = 8 * NT, HS = LOWRANK + 8;
    extern __shared__ __align__(16) unsigned char hcu3_sm[];
    __half* const hsb = reinterpret_cast<__half*>(hcu3_sm);                                   // [NST][TR][HS]
    float* const rinvb = reinterpret_cast<float*>(hcu3_sm + NST * TR * HS * 2);              // [NST][TR][HC]
    float* const rsb = rinvb + NST * TR * HC;                                                 // [NST][TR][HC][32] swizzled
    __half* const xob = reinterpret_cast<__half*>(rsb + NST * TR * HC * 32);                 // [2][TR][32] x (bf16 bits)
    __half* const xhob = xob + 2 * TR * 32;                                                   // [2][TR][32] xh, run order
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3, si = g & 3;
    const int d0 = blockIdx.x * 32;
    // weights (16 rows of the tile, K = LOWRANK) and their g64 scales, once
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    uint32_t af[W16 ? HCU_KS : 1][4];
    if constexpr (W16) {
#pragma unroll
        for (int kk = 0; kk < HCU_KS; kk++) {
            const uint4 wv = w[kk >> 1];
            a_from_w8((kk & 1) ? wv.z : wv.x, (kk & 1) ? wv.w : wv.y, af[kk]);
        }
    }
    // (1 + w) of the lane's two columns of stream si (rows g: dd = g >> 2, g + 8: dd = 2 + (g >> 2))
    float nwf[2];
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) nwf[h2] = 1.f + __bfloat162float(nw[si * H + T * 4 + h2 * 2 + (g >> 2)]);
    const int ntile = (C + TR - 1) / TR;
    auto stage = [&](int it, int b) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (tt < ntile) {
            const int t0 = tt * TR, m = min(TR, C - t0);
            for (int i = tid; i < TR * LOWRANK / 8; i += 256) {  // h: 16-byte pieces
                const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
                const bool ok = r < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(hsb + ((size_t)b * TR + r) * HS + c8 * 8);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
            }
            if (tid < TR * HC) {
                const bool ok = tid / HC < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rinvb + (size_t)b * TR * HC + tid);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                             "r"(ok ? 4 : 0));
            }
            for (int i = tid; i < TR * HC * 8; i += 256) {  // R: [row][stream][8 pieces], piece pc at pc ^ h(row, stream)
                const int r = i / (HC * 8), sj = (i / 8) % HC, pc = i % 8;
                const bool ok = r < m;
                const int ps = pc ^ (((r >> 1) & 3) | ((sj & 1) << 2));
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rsb + (((size_t)b * TR + r) * HC + sj) * 32 + ps * 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(R + (size_t)(t0 + (ok ? r : 0)) * RW + sj * H + d0 + pc * 4), "r"(ok ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // the x / xh tile of iteration it (buffer it & 1) to global memory: TR rows x (4 x-pieces + 4 xh runs) of 16 bytes
    const int cb = d0 & ~63, b5 = (d0 >> 5) & 1;
    auto flush_out = [&](int it) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (it < 0 || tt >= ntile) return;
        const int t0 = tt * TR, m = min(TR, C - t0);
        if (tid < TR * 8) {
            const int r = tid >> 3, pc = tid & 7;
            if (r < m) {
                if (pc < 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(xob + ((it & 1) * TR + r) * 32 + pc * 8);
                    *reinterpret_cast<uint4*>(x + (size_t)(t0 + r) * H + d0 + pc * 8) = v;
                } else if (xh) {
                    const int rr = pc - 4;  // run rr = b1 | b2 << 1: positions (b5 << 3 | b1 << 4 | b2 << 5) + [0, 8)
                    const uint4 v = *reinterpret_cast<const uint4*>(xhob + ((it & 1) * TR + r) * 32 + rr * 8);
                    *reinterpret_cast<uint4*>(xh + (size_t)(t0 + r) * H + cb + (b5 << 3) + ((rr & 1) << 4) + ((rr >> 1) << 5)) = v;
                }
            }
        }
    };
    const int niter = ntile > (int)blockIdx.y ? (ntile - (int)blockIdx.y + (int)gridDim.y - 1) / (int)gridDim.y : 0;
#pragma unroll
    for (int p = 0; p < NST - 1; p++) stage(p, p);
    for (int it = 0; it < niter; it++) {
        const int b = it % NST;
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
        __syncthreads();  // stage it landed; buffer (it - 1) % NST and the out tile (it - 1) & 1 are complete / free
        flush_out(it - 1);
        stage(it + NST - 1, (it + NST - 1) % NST);
        const __half* hs = hsb + (size_t)b * TR * HS;
        const float* rinv = rinvb + (size_t)b * TR * HC;
        const float* rs = rsb + (size_t)b * TR * HC * 32;
        float rv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int ps = warp ^ (((tok >> 1) & 3) | ((si & 1) << 2));
                rv[j][e] = rs[((size_t)tok * HC + si) * 32 + ps * 4 + dd];
            }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        // ldmatrix row addresses: lane L -> token 8 j + (L & 7), k offset 8 (L >> 3) within a 32-k pair of steps
        const unsigned hbase = (unsigned)__cvta_generic_to_shared(hs + (lane & 7) * HS + (lane >> 3) * 8);
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#pragma unroll
            for (int i = 0; i < 2; i++) {  // k16 steps 2i, 2i + 1 of the group: one ldmatrix.x4 per token tile
                uint32_t bb[NT][4];
#pragma unroll
                for (int j = 0; j < NT; j++)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(bb[j][0]), "=r"(bb[j][1]), "=r"(bb[j][2]), "=r"(bb[j][3])
                                 : "r"(hbase + (unsigned)((8 * j * HS + gi * 64 + i * 32) * 2)));
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t aa[4];
                    if constexpr (W16) {
                        aa[0] = af[gi * 4 + i * 2 + h][0]; aa[1] = af[gi * 4 + i * 2 + h][1];
                        aa[2] = af[gi * 4 + i * 2 + h][2]; aa[3] = af[gi * 4 + i * 2 + h][3];
                    } else {
                        const uint4 wv = w[gi * 2 + i];
                        a_from_w8(h ? wv.z : wv.x, h ? wv.w : wv.y, aa);
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) hcu3_mma(c[j], aa, bb[j][2 * h], bb[j][2 * h + 1]);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
        }
        __half* xo = xob + (it & 1) * TR * 32;
        __half* xho = xhob + (it & 1) * TR * 32;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int tok = 8 * j + 2 * t4 + (e & 1);
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = gate * rv[j][e] * rinv[tok * HC + si] * nwf[e >> 1];
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            // every lane of the stream group holds the 4 sums; lane si stores element e = si
            float vs = v[0];
#pragma unroll
            for (int e = 1; e < 4; e++) vs = si == e ? v[e] : vs;
            const int dd = (si >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (si & 1);
            const int dl = warp * 4 + dd;  // column within the block's 32
            const float xv = vs * (1.f / HC);
            xo[tok * 32 + dl] = __ushort_as_half(__bfloat16_as_ushort(__float2bfloat16(xv)));
            // xh run order: dl bits b0..b4 -> run b1 | b2 << 1, inner b0 | b3 << 1 | b4 << 2
            const int run = ((dl >> 1) & 1) | (((dl >> 2) & 1) << 1), inner = (dl & 1) | (((dl >> 3) & 1) << 1) | (((dl >> 4) & 1) << 2);
            xho[tok * 32 + run * 8 + inner] = to_xh(xv);
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    flush_out(niter - 1);
}
// HC up + mix for C rows, weights in registers across 32-row groups (prologue per group as k_hcu)
__global__ void __launch_bounds__(256) k_hcu_pf(const uint4* __restrict__ q, const __half* __restrict__ s, const float* __restrict__ u,
                                                const float* __restrict__ ss, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                float* __restrict__ inj, bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    __shared__ __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    for (int t0 = 0; t0 < C; t0 += 8 * NT) {
        const int m = min(8 * NT, C - t0);
        __syncthreads();
        if (tid < m * HC) rinv[tid / HC][tid % HC] = rsqrtf(ss[(size_t)t0 * HC + tid] / H + EPS);
        __syncthreads();
        for (int idx = tid; idx < m * (LOWRANK + HC); idx += 256) {
            const int t = idx / (LOWRANK + HC), j = idx % (LOWRANK + HC);
            float z = 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) z += u[((size_t)(t0 + t) * HC + i) * HCD_ROWS + j] * rinv[t][i];
            if (j < LOWRANK) hs[t][j] = __float2half_rn(silu(z / HC));
            else if (blockIdx.x == 0 && inj) inj[(t0 + t) * HC + j - LOWRANK] = 2.f * sigm(z / HC);
        }
        for (int idx = tid; idx < (8 * NT - m) * (LOWRANK + 8); idx += 256) hs[m + idx / (LOWRANK + 8)][idx % (LOWRANK + 8)] = __float2half_rn(0.f);
        __syncthreads();
        if (T >= HCU_TILES) continue;
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * R[(size_t)(t0 + tok) * RW + i * H + d] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
    }
}
