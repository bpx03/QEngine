// gpt-oss kernels: experts (decode, one row). Lines 1370-1507 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_order, k_gu, k_dn, k_dn_n.
// A piece of kernels.cuh, included there inside namespace gptoss after router.cuh; not a standalone header.
// ---------------------------------------------------------------- experts (decode, one row)
// gate_up of the 4 routed experts on this card's intermediate slice: rows [2 j0, 2 j1) of each expert, NR = 2 (j1 -
// j0) rows of 90 MXFP4 blocks. Block = 8 rows of one expert (4 gate / up pairs), a lane takes one 16 B block per
// step. Epilogue: clamped SwiGLU times the routing weight, rounded to bf16 (the operand of the down product).
// PF = 1 keeps the down-record prefetch at the block's end (GPTOSS_PF_DN_KB, a lost try); PF = 0, the default, has
// no trace of it: the same sums, 18.6 -> 17.3 us in a graph (round 6).
// The slots of a multi-row step in the order of their expert ids (round 8): blockIdx.y is a slot's place in that
// order (`order`, from k_order; one row: the identity), so the slots that picked one expert are neighbours in the
// launch order, run in the same wave, and all but the first read the expert's records from L2 (bytes-only probe at
// R = 8, 32 slots on 24 experts: 104.6 -> 82.2 us, the time of the distinct bytes). A slot's sums are the same
// wherever it runs. The array is passed unconditionally: `order ? order[y] : y` costs 62 registers instead of 48
// (4 blocks per SM instead of 5) and with them the gain.
// order[place] = slot, places by (expert id, slot); n = 4 R <= 64 slots, one block
static_assert(4 * MAXR <= 64, "k_order ranks the slots of a step with one thread per slot in a 64-thread block");
__global__ void __launch_bounds__(64) k_order(const int* ids, int n, int* order) {
    const int s = threadIdx.x;
    if (s >= n) return;
    const int my = ids[s];
    int place = 0;
    for (int u = 0; u < n; u++) {
        const int v = ids[u];
        place += (v < my) | ((v == my) & (u < s));
    }
    order[place] = s;
}
template <int PF>
__global__ void __launch_bounds__(256) k_gu(const uint8_t* cod, const bf16* bias, int NR,
                                            const bf16* x, const int* ids, const float* rw, bf16* act,
                                            const uint8_t* dnc, size_t dn_expert_bytes, size_t pfb, const int* order) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = order[blockIdx.y];   // slot = row of the step * 4 + routed expert
    const int k = slot & 3, rr = slot >> 2;
    const bf16* xs = x + (size_t)rr * 2880;
    ids += rr * 4;
    rw += rr * 4;
    act += (size_t)rr * 4 * (NR / 2);
    const int e = ids[k];
    const int row0 = (blockIdx.x * 8 + warp) * 4;   // a warp owns 2 gate / up pairs
    float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i += 2) {   // gate and up row of one pair together
        const int row = row0 + i;
        if (row >= NR) continue;
        const size_t er = (size_t)e * NR + row;
        const uint8_t* cr = cod + er * 1488;   // mx_rs(90); the up row is the next record
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int it = 0; it < 3; it++) {
            const int b = it * 32 + lane;
            if (b < 90) {
                const uint4 cg = *(const uint4*)(cr + b * 16), cu = *(const uint4*)(cr + 1488 + b * 16);
                const float sg = MX_SCALE_AT(cr, 90, b), su = MX_SCALE_AT(cr + 1488, 90, b);
                ag += fp4dot32(cg, xs + b * 32) * sg;
                au += fp4dot32(cu, xs + b * 32) * su;
            }
        }
        g[i] = warp_sum(ag) + bf2f(bias[er]);
        g[i + 1] = warp_sum(au) + bf2f(bias[er + 1]);
    }
    if (lane < 2 && row0 + 2 * lane < NR)
        act[k * (NR / 2) + row0 / 2 + lane] = __float2bfloat16_rn(swiglu(g[2 * lane], g[2 * lane + 1]) * rw[k]);
    // at the block's end: this block's share of the routed expert's down records into L2 (they are the next kernel's
    // bytes; all gate_up blocks end together, so the requests travel during the kernel boundary)
    if (PF && pfb) {
        const size_t per = min(pfb, dn_expert_bytes) / gridDim.x;
        const char* p0 = (const char*)dnc + (size_t)e * dn_expert_bytes + (dn_expert_bytes / gridDim.x) * blockIdx.x;
        for (size_t o = (size_t)threadIdx.x * 128; o < per; o += 256 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p0 + o));
    }
}
// down of the 4 routed experts summed: out row = sum_k act_k . down_k[row][this card's KB blocks] (+ on rank 0 the
// weighted biases). Block = 8 output rows, a lane takes one 16 B block of each expert.
__global__ void __launch_bounds__(256) k_dn(const uint8_t* cod, int KB, const bf16* act,
                                            const int* ids, const float* rw, const bf16* bias, float* part,
                                            const void* pf, size_t pfb) {
    const int rr = blockIdx.y;                 // row of the step
    const bf16* as = act + (size_t)rr * 4 * KB * 32;
    ids += rr * 4;
    rw += rr * 4;
    part += (size_t)rr * 2880;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    tail_pf(pf, pfb, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);   // issued first: the loads below overlap it
    if (row >= 2880) return;
    const size_t RS = mx_rs(KB);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const size_t er = (size_t)ids[k] * 2880 + row;
        for (int b = lane; b < KB; b += 32)
            acc += fp4dot32(*(const uint4*)(cod + er * RS + b * 16), as + (k * KB + b) * 32) * MX_SCALE_AT(cod + er * RS, KB, b);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias)
            for (int k = 0; k < 4; k++) acc += rw[k] * bf2f(bias[(size_t)ids[k] * 2880 + row]);
        part[row] = acc;
    }
}

// down with the block steps unrolled (NIT = code loads per lane and expert: 1 for KB <= 32, 2 for KB <= 64) and no
// tail prefetch: the sums of k_dn, bit for bit (gptoss_kbench d6check). Round 6 measured the floor of this access
// pattern (every weight load issued, no products): 14.4 us for gate_up and ~8.9 us for down on card A, of which an
// empty launch is ~1 us in a graph; the forms that tried to get closer (cp.async rings, all loads up front, volatile
// or prefetch statements, fp32 or shared-memory inputs, a byte table) all lost:.
template <int NIT>
__global__ void __launch_bounds__(256) k_dn_n(const uint8_t* cod, int KB, const bf16* act,
                                              const int* ids, const float* rw, const bf16* bias, float* part) {
    // grid (step rows, 360): the blocks of all step rows for the same 8 output rows are neighbours in the launch
    // order, so an expert picked by several rows of the step is read from DRAM once and from L2 after that (round 8)
    const int rr = blockIdx.x;                 // row of the step
    const bf16* as = act + (size_t)rr * 4 * KB * 32;
    ids += rr * 4;
    rw += rr * 4;
    part += (size_t)rr * 2880;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    if (row >= 2880) return;
    const size_t RS = mx_rs(KB);
    const int i0 = ids[0], i1 = ids[1], i2 = ids[2], i3 = ids[3];
    const int idk[4] = {i0, i1, i2, i3};
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint8_t* rec = cod + ((size_t)idk[k] * 2880 + row) * RS;
#pragma unroll
        for (int it = 0; it < NIT; it++) {
            const int b = lane + 32 * it;
            if (b < KB) acc += fp4dot32(*(const uint4*)(rec + b * 16), as + (k * KB + b) * 32) * MX_SCALE_AT(rec, KB, b);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias)
            for (int k = 0; k < 4; k++) acc += rw[k] * bf2f(bias[(size_t)idk[k] * 2880 + row]);
        part[row] = acc;
    }
}

