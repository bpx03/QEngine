// gpt-oss kernels: router. Lines 1249-1369 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_top4, k_router_r, k_top4_ord.
// A piece of kernels.cuh, included there inside namespace gptoss after attention.cuh; not a standalone header.
// ---------------------------------------------------------------- router
// top-4 of 128 logits per row (ties: the lowest index wins), softmax over the 4; block per row
__global__ void __launch_bounds__(128) k_top4(const float* lg, int* ids, float* w) {
    __shared__ float v[128];
    __shared__ float bv[4];
    __shared__ int bi[4];
    __shared__ int pick;
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    v[t] = lg[row * 128 + t];
    __syncthreads();
    float tv[4];
    for (int r = 0; r < 4; r++) {
        float val = v[t];
        int idx = t;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > val || (ov == val && oi < idx)) {
                val = ov;
                idx = oi;
            }
        }
        if ((t & 31) == 0) {
            bv[t >> 5] = val;
            bi[t >> 5] = idx;
        }
        __syncthreads();
        if (t == 0) {
            float b = bv[0];
            int i = bi[0];
            for (int k = 1; k < 4; k++)
                if (bv[k] > b || (bv[k] == b && bi[k] < i)) {
                    b = bv[k];
                    i = bi[k];
                }
            pick = i;
            tv[r] = b;
            ids[row * 4 + r] = i;
        }
        __syncthreads();
        if (t == pick) v[t] = NEG_INF;
        __syncthreads();
    }
    if (t == 0) {
        float e[4], s = 0.f;
        for (int k = 0; k < 4; k++) {
            e[k] = expf(tv[k] - tv[0]);
            s += e[k];
        }
        for (int k = 0; k < 4; k++) w[row * 4 + k] = e[k] / s;
    }
}

// Router logits of all rows of a decode step (round 9): block = one of the 128 router rows, its weights held in
// registers (a lane's one or two 16 B loads) across the step's rows. A row's sums are k_router's, in the same order
// (lane: the group at u = lane, then u = lane + 32; warp tree; the 8 warps in order; + bias), so the logits are
// bitwise the same; the weights are read once instead of once per row and the launch is 128 blocks at every R.
template <int C>   // C rows per round: their input loads are issued together, then the products
__global__ void __launch_bounds__(256) k_router_r(const bf16* W, const bf16* x, const bf16* bias, float* out, int R) {
    __shared__ float red[MAXR][8];
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16* wr = W + (size_t)row * 2880 + warp * 360;
    const bool two = lane + 32 < 45;
    const uint4 w0 = *(const uint4*)(wr + lane * 8);
    uint4 w1 = make_uint4(0, 0, 0, 0);
    if (two) w1 = *(const uint4*)(wr + (lane + 32) * 8);
    const float b = bf2f(bias[row]);
    for (int r0 = 0; r0 < R; r0 += C) {
        uint4 x0[C], x1[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            const bf16* xr = x + (size_t)(r0 + c < R ? r0 + c : 0) * 2880 + warp * 360;
            x0[c] = *(const uint4*)(xr + lane * 8);
            x1[c] = make_uint4(0, 0, 0, 0);
            if (two) x1[c] = *(const uint4*)(xr + (lane + 32) * 8);
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            float acc = 0.f;
            acc += dot8(w0, x0[c]);
            if (two) acc += dot8(w1, x1[c]);
            acc = warp_sum(acc);
            if (lane == 0 && r0 + c < R) red[r0 + c][warp] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x < R) {
        const int rr = threadIdx.x;
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += red[rr][k];
        out[(size_t)rr * 128 + row] = s + b;
    }
}
// top-4 + softmax of every row of a decode step and the slot order in one block (round 9): warp rr takes row rr
// (top4_warp: the picks, ties and weights of k_top4), then thread s < 4 R ranks slot s by (expert id, slot) as
// k_order does (do_order = 0: no order array). Launch: 32 R threads.
__global__ void __launch_bounds__(32 * MAXR) k_top4_ord(const float* lg, int* ids, float* w, int R, int do_order, int* order) {
    __shared__ int sid[4 * MAXR];
    const int rr = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int id4[4];
    float w4[4];
    top4_warp(lg + (size_t)rr * 128, lane, id4, w4);
    if (lane < 4) {
        ids[rr * 4 + lane] = id4[lane];
        w[rr * 4 + lane] = w4[lane];
        sid[rr * 4 + lane] = id4[lane];
    }
    if (!do_order) return;
    __syncthreads();
    const int s = threadIdx.x, n = 4 * R;
    if (s >= n) return;
    const int my = sid[s];
    int place = 0;
    for (int u = 0; u < n; u++) {
        const int v = sid[u];
        place += (v < my) | ((v == my) & (u < s));
    }
    order[place] = s;
}

