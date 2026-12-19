// gpt-oss kernels: expert kernels of a multi-row step, inputs held in registers (round 8). Lines 1508-1624 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_gu_x, k_dn_x.
// A piece of kernels.cuh, included there inside namespace gptoss after moe.cuh; not a standalone header.
// ---------------------------------------------------------------- expert kernels of a multi-row step, inputs held in registers (round 8)
// The per-slot kernels load a lane's 64 B of inputs again for every weight row (4 of 5 loads in down, 2 of 3 in
// gate_up); with the bytes of a shared expert coming from L2 that load traffic is the bound (fp32 inputs, twice the
// input bytes: twice the time). Here a warp owns N weight rows (gate_up: N pairs) and walks the inputs in the outer
// loop: a lane loads its 64 B once and uses them for the N rows. Every accumulator sees its terms in the order of
// k_gu / k_dn_n (block steps, experts ascending), so the sums are the same bit for bit (kbench d8check).
// The held inputs cost registers (64-69 instead of 40-48), so it pays only in part of the range (card A, us,
// per-row kernel -> this one): gate_up R = 2 / 4 / 8 / 16 34.2 -> 28.9 / 60.9 -> 55.7 / 90.6 -> 92.3 / 159.7 ->
// 168.1; down (128 threads) 18.2 -> 17.7 / 29.6 -> 30.4 / 51.7 -> 46.8 / 98.5 -> 82.0. The engine takes it for
// gate_up at 2-4 rows and for down from 8 rows (GPTOSS_XREG=0: never).
template <int N>
__global__ void __launch_bounds__(256) k_gu_x(const uint8_t* cod, const bf16* bias, int NR,
                                              const bf16* x, const int* ids, const float* rw, bf16* act, const int* order) {
    static_assert(N <= 32, "the lane == n selection needs N <= 32 (review r8 p2 L1)");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = order[blockIdx.y];   // slot = row of the step * 4 + routed expert
    const int k = slot & 3, rr = slot >> 2;
    const bf16* xs = x + (size_t)rr * 2880;
    const int e = ids[slot];
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 2 * N;   // a warp owns N gate / up pairs
    if (row0 >= NR) return;
    const size_t er0 = (size_t)e * NR + row0;
    const uint8_t* cr0 = cod + er0 * 1488;   // mx_rs(90); the up row is the next record
    float ag[N], au[N];
#pragma unroll
    for (int n = 0; n < N; n++) ag[n] = au[n] = 0.f;
#pragma unroll
    for (int it = 0; it < 3; it++) {
        const int b = it * 32 + lane;
        if (b < 90) {
            const uint4* xq = (const uint4*)(xs + b * 32);
            const uint4 xr[4] = {xq[0], xq[1], xq[2], xq[3]};
#pragma unroll
            for (int n = 0; n < N; n++) {
                if (row0 + 2 * n >= NR) continue;
                const uint8_t* cr = cr0 + (size_t)n * 2 * 1488;
                const uint4 cg = *(const uint4*)(cr + b * 16), cu = *(const uint4*)(cr + 1488 + b * 16);
                const float sg = MX_SCALE_AT(cr, 90, b), su = MX_SCALE_AT(cr + 1488, 90, b);
                ag[n] += fp4dot32_r(cg, xr) * sg;
                au[n] += fp4dot32_r(cu, xr) * su;
                asm volatile("" ::: "memory");   // one pair at a time: the next pair's loads stay behind this one's products (registers)
            }
        }
    }
    float gs = 0.f, us = 0.f;
#pragma unroll
    for (int n = 0; n < N; n++) {
        if (row0 + 2 * n >= NR) continue;
        const float g = warp_sum(ag[n]) + bf2f(bias[er0 + 2 * n]), u = warp_sum(au[n]) + bf2f(bias[er0 + 2 * n + 1]);
        if (lane == n) { gs = g; us = u; }
    }
    if (lane < N && row0 + 2 * lane < NR)
        act[((size_t)rr * 4 + k) * (NR / 2) + row0 / 2 + lane] = __float2bfloat16_rn(swiglu(gs, us) * rw[slot]);
}
// down, KB <= 32 (one code block per lane and expert); grid (step rows, 2880 / (N x warps per block))
template <int N, int PUSH = 0>
__global__ void __launch_bounds__(256) k_dn_x(const uint8_t* cod, int KB, const bf16* act,
                                              const int* ids, const float* rw, const bf16* bias, float* part, const __grid_constant__ ArPush ps = ArPush{}) {
    static_assert(!PUSH || N == 2, "the push takes blocks of 4 warps x 2 rows (128 threads)");
    static_assert(2880 % N == 0 && N <= 32, "N rows per warp: a divisor of 2880, at most one per lane (review r8 p2 L1)");
    const int rr = blockIdx.x;                 // row of the step
    const bf16* as = act + (size_t)rr * 4 * KB * 32;
    ids += rr * 4;
    rw += rr * 4;
    part += (size_t)rr * 2880;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp) * N;
    if (row0 >= 2880) return;
    const size_t RS = mx_rs(KB);
    const int i0 = ids[0], i1 = ids[1], i2 = ids[2], i3 = ids[3];
    const int idk[4] = {i0, i1, i2, i3};
    float acc[N];
#pragma unroll
    for (int n = 0; n < N; n++) acc[n] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        if (lane < KB) {
            const uint4* xq = (const uint4*)(as + (k * KB + lane) * 32);
            const uint4 xr[4] = {xq[0], xq[1], xq[2], xq[3]};
            const uint8_t* rec0 = cod + ((size_t)idk[k] * 2880 + row0) * RS;
#pragma unroll
            for (int n = 0; n < N; n++) {
                if (row0 + n >= 2880) continue;   // (the launch must cover the rows once: grid.y x warps x N = 2880)
                const uint8_t* rec = rec0 + (size_t)n * RS;
                acc[n] += fp4dot32_r(*(const uint4*)(rec + lane * 16), xr) * MX_SCALE_AT(rec, KB, lane);
                asm volatile("" ::: "memory");   // one row at a time (registers)
            }
        }
    }
    float av[N];
#pragma unroll
    for (int n = 0; n < N; n++) {
        av[n] = 0.f;
        if (row0 + n >= 2880) continue;
        float a = warp_sum(acc[n]);
        if (lane == 0) {
            if (bias)
                for (int k = 0; k < 4; k++) a += rw[k] * bf2f(bias[(size_t)idk[k] * 2880 + row0 + n]);
            part[row0 + n] = a;
            av[n] = a;
        }
    }
    if (PUSH) {   // the block's 8 sums (4 warps x 2 rows; 2880 % 8 == 0) as two words to every peer's words of this row
        __shared__ __align__(16) float pw[8];
        if (lane == 0) pw[2 * warp] = av[0], pw[2 * warp + 1] = av[N - 1];
        __syncthreads();
#ifndef GPTOSS_AR_NOSTORE
        if (threadIdx.x < 2 && blockDim.x == 128) {   // (the launch is 4 warps; any other block size pushes nothing and k_ar_t traps on the missing words)
            const float4 v = *(const float4*)(pw + 4 * threadIdx.x);
            for (int i = 0; i < ps.n; i++)
                asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ps.d[i] + (size_t)rr * (4 * ARW) + blockIdx.y * 8 + 4 * threadIdx.x),
                             "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
#endif
    }
}

