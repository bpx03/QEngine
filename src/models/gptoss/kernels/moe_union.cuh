// gpt-oss kernels: expert union over the rows of a step (R > 1). Lines 1625-1743 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: Jobs, k_jobs, k_gu_u, k_dn_u.
// A piece of kernels.cuh, included there inside namespace gptoss after moe_rows.cuh; not a standalone header.
// ---------------------------------------------------------------- expert union over the rows of a step (R > 1)
// Rows of one step often route to the same expert (M1: 11.8 experts for 4 consecutive rows instead of 16). The jobs
// are the distinct experts of the step; a job's users are the (row, k) slots that picked it. The union kernels read
// an expert's bytes from DRAM once and serve every user from L1 with the arithmetic of the single-row kernels, so a
// row's result is the same as alone.
struct Jobs {
    int* nu;      // [1] distinct experts
    int* ue;      // [4 MAXR] expert of job j
    int* ucnt;    // [4 MAXR] users of job j
    int* uslot;   // [4 MAXR][MAXR] their slots (row * 4 + k), ascending
};
__global__ void __launch_bounds__(64) k_jobs(const int* ids, int R, const __grid_constant__ Jobs jb) {
    __shared__ int se[64], sfirst[64];
    const int s = threadIdx.x, n = 4 * R;
    int e = -1, f = s;
    if (s < n) {
        e = ids[s];
        for (int t = s - 1; t >= 0; t--)
            if (ids[t] == e) f = t;      // the first slot with this expert
    }
    se[s] = e;
    sfirst[s] = s < n ? f : -1;
    __syncthreads();
    if (s < n) {
        int j = 0;
        for (int t = 0; t < f; t++) j += sfirst[t] == t;   // rank of the first slot among the first slots
        int before = 0, total = 0;
        for (int t = 0; t < n; t++)
            if (se[t] == e) {
                before += t < s;
                total++;
            }
        jb.uslot[j * MAXR + before] = s;
        if (f == s) {
            jb.ue[j] = e;
            jb.ucnt[j] = total;
        }
    }
    __syncthreads();
    if (s == 0) {
        int nu = 0;
        for (int t = 0; t < n; t++) nu += sfirst[t] == t;
        *jb.nu = nu;
    }
}
// k_gu for a job: blockIdx.y = job; the two pairs of the warp are computed for every user of the job
__global__ void __launch_bounds__(256) k_gu_u(const uint8_t* cod, const bf16* bias, int NR, const bf16* x,
                                              const __grid_constant__ Jobs jb, const float* rw, bf16* act) {
    const int j = blockIdx.y;
    if (j >= *jb.nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = jb.ue[j], nus = jb.ucnt[j];
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    for (int u = 0; u < nus; u++) {
        const int slot = jb.uslot[j * MAXR + u];
        const bf16* xs = x + (size_t)(slot >> 2) * 2880;
        float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const int row = row0 + i;
            if (row >= NR) continue;
            const size_t er = (size_t)e * NR + row;
            const uint8_t* cr = cod + er * 1488;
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
            act[(size_t)slot * (NR / 2) + row0 / 2 + lane] = __float2bfloat16_rn(swiglu(g[2 * lane], g[2 * lane + 1]) * rw[slot]);
    }
}
// k_dn over the jobs: an output row reads each distinct expert's blocks once; the per-slot lane partials are then
// added per row in k order, as the single-row kernel adds them (KB <= 32: one block per lane and expert).
template <int RM>
__global__ void __launch_bounds__(256) k_dn_u(const uint8_t* cod, int KB, const bf16* act, const int* ids, const float* rw,
                                              const bf16* bias, float* part, const __grid_constant__ Jobs jb, int R) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= 2880) return;
    const size_t RS = mx_rs(KB);
    float p[4 * RM];
#pragma unroll
    for (int i = 0; i < 4 * RM; i++) p[i] = 0.f;
    const int nu = *jb.nu;
    for (int j = 0; j < nu; j++) {
        const size_t er = (size_t)jb.ue[j] * 2880 + row;
        const int nus = jb.ucnt[j];
        for (int b = lane; b < KB; b += 32) {
            const uint4 c = *(const uint4*)(cod + er * RS + b * 16);
            const float sc = MX_SCALE_AT(cod + er * RS, KB, b);
            for (int u = 0; u < nus; u++) {
                const int slot = jb.uslot[j * MAXR + u];
                p[slot] += fp4dot32(c, act + ((size_t)slot * KB + b) * 32) * sc;
            }
        }
    }
    for (int rr = 0; rr < R; rr++) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) acc += p[rr * 4 + k];
        acc = warp_sum(acc);
        if (lane == 0) {
            if (bias)
                for (int k = 0; k < 4; k++) acc += rw[rr * 4 + k] * bf2f(bias[(size_t)ids[rr * 4 + k] * 2880 + row]);
            part[(size_t)rr * 2880 + row] = acc;
        }
    }
}

