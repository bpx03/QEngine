// Inkling engine: activation steering of one residual write. Lines 1420-1453 of src/inkling/ink.cu before the split.
// Holds: k_steer.
// A piece of engine.cu, included there inside namespace ink after attention_prep.cuh; not a standalone header.
// [ink-steer] activation steering of one residual write (grid T rows, 256 threads, 9 channels each). The fused kernels
// leave y = base + o (o: the write, base: the residual it is added to, still in its own buffer; nullptr: y = o, a block
// boundary); project (mode 1): y -= s ((y - base) . w) w = base + o - s (o . w) w (w = sqrt(alpha) d; fixed-order block
// sum: deterministic, the same on every card); add (mode 0, the MoE write blk 1 only): y += s w (w = alpha v). The
// selection of the row's slot (rt: the row table of a row step, else `slot`) is read from sel[8 x slot] = (vec, mode,
// lo, hi, scale bits): one graph serves every selection; off (vec -1) or the visit outside lo..hi: nothing written.
__global__ void __launch_bounds__(256) k_steer(float* __restrict__ y, const float* __restrict__ base, const float* __restrict__ stw,
                                               const int* __restrict__ sel, const int* __restrict__ rt, int slot, int vis, int blk) {
    const int row = blockIdx.x;
    const int* q = sel + 8 * (rt ? rt[RT_SLOT + row] : slot);
    const int vec = q[0], mode = q[1];
    if (vec < 0 || vis < q[2] || vis > q[3] || (mode == 0 && blk != 1)) return;
    const float sc = __int_as_float(q[4]);
    const float* w = stw + (((size_t)vec * 2 + mode) * NAPP + vis) * H;
    float* yr = y + (size_t)row * H;
    const float* br = base ? base + (size_t)row * H : nullptr;
    __shared__ float red[33];
    float x[9], wv[9], d[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 9; i++) {
        const int c = threadIdx.x + 256 * i;
        x[i] = yr[c];
        wv[i] = w[c];
        if (mode == 1) d[0] += (br ? x[i] - br[c] : x[i]) * wv[i];
    }
    float c = sc;
    if (mode == 1) {
        block_sum<1>(d, red);
        c = -sc * d[0];
    }
#pragma unroll
    for (int i = 0; i < 9; i++) yr[threadIdx.x + 256 * i] = x[i] + c * wv[i];
}

