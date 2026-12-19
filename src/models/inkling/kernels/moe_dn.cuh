// Inkling engine: expert GEMV down (NVFP4), down sums. Lines 3173-3454 of src/inkling/ink.cu before the split.
// Holds: A_dn4, b_dn4, k_dn4, k_dn4s, b_dn4o, k_dn4o, k_dn4p, k_dsum.
// A piece of engine.cu, included there inside namespace ink after moe_gu.cuh; not a standalone header.
// down: grid (H/8, T), warp -> hidden row r; the lanes walk the 8 experts' rows as one flat list of 16 B blocks.
// NVFP4 down: a warp owns DR hidden rows; the lanes walk the 8 experts' rows as one flat list of 16 B blocks and
// reuse each 32-element act block (registers) across the DR rows. grid (H / (8 DR), T)
constexpr int DR = 4;
struct A_dn4 {
    const uint8_t* cod;
    const uint8_t* scl;
    const float* act;
    const int* ids;
    float* out;
    float* cst;
    const float* cw;
    const float* add;
    int tfast;   // verify rows: grid (T, H / 32), rows fastest
    int ua = 0, nu = I / 32;   // [ink-tp-dec1] the rank's 32-column units [ua, ua + nu) of I (codes / scales hold only these)
    TpPush pp{};               // [ink-tpf-ppush] k_dn4p<.., true>: the partial row's values also go to the peers' receive words
};
template <int DR, bool SMA = false>
__device__ __forceinline__ void b_dn4(const A_dn4& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& cod = A_.cod;
    const auto& scl = A_.scl;
    const auto& act = A_.act;
    const auto& ids = A_.ids;
    const auto& out = A_.out;
    const auto& cst = A_.cst;
    const auto& cw = A_.cw;
    const auto& add = A_.add;

    const int t = bid_.y, lane = threadIdx.x & 31, r0 = (bid_.x * 8 + (threadIdx.x >> 5)) * DR;
    constexpr int NB = I / 32;   // 36 blocks per row
    __shared__ int sid[TOPK];
    if (threadIdx.x < TOPK) sid[threadIdx.x] = ids[t * TOPK + threadIdx.x];
    const float* actb = act + (size_t)t * TOPK * I;
    if (SMA) {   // the token's 8 x 1,152 activations staged once per block
        __shared__ __align__(16) float as[TOPK * I];
        for (int k = threadIdx.x; k < TOPK * I / 4; k += 256) ((float4*)as)[swz4(k)] = ((const float4*)actb)[k];
        actb = as;
    }
    BSYNC(256);
    float acc[DR];
#pragma unroll
    for (int r = 0; r < DR; r++) acc[r] = 0.f;
#pragma unroll 3
    for (int j = lane; j < TOPK * NB; j += 32) {
        const int s = j / NB, b = j % NB;
        const size_t row = (size_t)sid[s] * H + r0;
        uint4 c[DR];
        uint16_t sc[DR];
#pragma unroll
        for (int r = 0; r < DR; r++) {
            c[r] = *(const uint4*)(cod + (row + r) * (I / 2) + b * 16);
            sc[r] = *(const uint16_t*)(scl + (row + r) * (I / 16) + 2 * b);
        }
        float av[32];
        const float* ap = actb + (size_t)s * I + b * 32;
#pragma unroll
        if (SMA) {
            const int s0 = (s * I + b * 32) / 4;
#pragma unroll
            for (int k = 0; k < 8; k++) *(float4*)(av + 4 * k) = ((const float4*)actb)[swz4(s0 + k)];
        } else
#pragma unroll
            for (int k = 0; k < 8; k++) *(float4*)(av + 4 * k) = *(const float4*)(ap + 4 * k);
#pragma unroll
        for (int r = 0; r < DR; r++)
            acc[r] += fp4dot16(c[r].x, c[r].y, av) * e4m3f(sc[r] & 255) + fp4dot16(c[r].z, c[r].w, av + 16) * e4m3f(sc[r] >> 8);
    }
#pragma unroll
    for (int r = 0; r < DR; r++) acc[r] = warp_sum(acc[r]);
    if (lane < DR) {
        float v = acc[0];
#pragma unroll
        for (int q = 1; q < DR; q++)
            if (lane == q) v = acc[q];
        if (cst) out[r0 + lane] = conv1(v * 16384.f, r0 + lane, cst, cw, add);   // T = 1: post-MoE conv folded
        else out[(size_t)t * H + r0 + lane] = v * 16384.f;
    }
}
template <int DRT = DR, bool SMA = false>
__global__ void __launch_bounds__(256) k_dn4(const __grid_constant__ A_dn4 A_) {
    b_dn4<DRT, SMA>(A_, A_.tfast ? dim3(blockIdx.y, blockIdx.x, 0) : dim3(blockIdx), gridDim);
}

// [ink-dn4-ks] NVFP4 down, RG row groups of DR rows per block, the flat (expert, block) list split over KS warps per
// group, parts added in warp order. KS = 1: per row exactly the b_dn4 arithmetic (bitwise). Block 32 RG KS threads.
template <int DR, int RG, int KS>
__global__ void __launch_bounds__(32 * RG * KS) k_dn4s(const __grid_constant__ A_dn4 A_) {
    const dim3 bid_ = A_.tfast ? dim3(blockIdx.y, blockIdx.x, 0) : dim3(blockIdx);
    constexpr int NT = 32 * RG * KS, NB = I / 32, NJ = TOPK * NB / KS;
    static_assert(TOPK * NB % KS == 0, "parts");
    const int t = bid_.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5, rg = w / KS, kp = w % KS;
    const int r0 = (bid_.x * RG + rg) * DR;
    __shared__ int sid[TOPK];
    if (threadIdx.x < TOPK) sid[threadIdx.x] = A_.ids[t * TOPK + threadIdx.x];
    __shared__ __align__(16) float as[TOPK * I];
    const float* actb = A_.act + (size_t)t * TOPK * I;
    for (int k = threadIdx.x; k < TOPK * I / 4; k += NT) ((float4*)as)[swz4(k)] = ((const float4*)actb)[k];
    __syncthreads();
    float acc[DR];
#pragma unroll
    for (int r = 0; r < DR; r++) acc[r] = 0.f;
#pragma unroll 3
    for (int j = kp * NJ + lane; j < (kp + 1) * NJ; j += 32) {
        const int s = j / NB, b = j % NB;
        const size_t row = (size_t)sid[s] * H + r0;
        uint4 c[DR];
        uint16_t sc[DR];
#pragma unroll
        for (int r = 0; r < DR; r++) {
            c[r] = *(const uint4*)(A_.cod + (row + r) * (I / 2) + b * 16);
            sc[r] = *(const uint16_t*)(A_.scl + (row + r) * (I / 16) + 2 * b);
        }
        float av[32];
        const int s0 = (s * I + b * 32) / 4;
#pragma unroll
        for (int k = 0; k < 8; k++) *(float4*)(av + 4 * k) = ((const float4*)as)[swz4(s0 + k)];
#pragma unroll
        for (int r = 0; r < DR; r++)
            acc[r] += fp4dot16(c[r].x, c[r].y, av) * e4m3f(sc[r] & 255) + fp4dot16(c[r].z, c[r].w, av + 16) * e4m3f(sc[r] >> 8);
    }
    __shared__ float part[RG][KS][DR];
#pragma unroll
    for (int r = 0; r < DR; r++) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) part[rg][kp][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < RG * DR) {
        const int g = threadIdx.x / DR, r = threadIdx.x % DR, row = (bid_.x * RG + g) * DR + r;
        float v = part[g][0][r];
#pragma unroll
        for (int k = 1; k < KS; k++) v += part[g][k][r];
        if (A_.cst) A_.out[row] = conv1(v * 16384.f, row, A_.cst, A_.cw, A_.add);
        else A_.out[(size_t)t * H + row] = v * 16384.f;
    }
}

// [ink-b-dnsh] NVFP4 down with the decode shared by up to MU users of one expert: grid (n jobs, H / 64), jobs (sorted
// position, users) from k_order in expert-id order. Warp = 8 hidden rows, lane = row lane / 4, units (lane % 4) + 4 q
// (q < 9); per unit and user the b_dn4 unit expression; the 4 lanes of a row are added (xor 1, 2) into the entry's
// partial part[entry][row] (unscaled). k_dsum adds a row's 8 partials in slot order (x 16384).
// one user-count instance: the lane's RL rows (RS apart) x M users; per unit and half: RL rows decoded once, each
// user's 16 act values loaded once for the RL rows
template <int M, int RL, int RS>
__device__ __forceinline__ void b_dn4o(const uint8_t* cr, const uint8_t* sr, const float* as, const int bl, const int row,
                                       const int* sen, float* part, const int pst = H, const int ua = 0, const int nu = I / 32) {
    float acc[RL][M];
#pragma unroll
    for (int r = 0; r < RL; r++)
#pragma unroll
        for (int u = 0; u < M; u++) acc[r][u] = 0.f;
#pragma unroll 3
    for (int q = 0; bl + 4 * q < nu; q++) {   // [ink-tp-dec1] local unit b, global unit ua + b (nu = 36: the 9 units per lane)
        const int b = bl + 4 * q;
        uint4 c[RL];
        uint16_t sc[RL];
#pragma unroll
        for (int r = 0; r < RL; r++) {
            c[r] = *(const uint4*)(cr + (size_t)r * RS * (nu * 16) + b * 16);
            sc[r] = *(const uint16_t*)(sr + (size_t)r * RS * (nu * 2) + 2 * b);
        }
        float d0[RL][M];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float2 pd[RL][8];
#pragma unroll
            for (int r = 0; r < RL; r++) {
                const uint32_t w0 = h ? c[r].z : c[r].x, w1 = h ? c[r].w : c[r].y;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    pd[r][k] = fp4pair(w0 >> (4 * k));
                    pd[r][4 + k] = fp4pair(w1 >> (4 * k));
                }
            }
#pragma unroll
            for (int u = 0; u < M; u++) {
                float av[16];
                const float4* ap = (const float4*)as + u * (I / 4) + (ua + b) + 4 * h * (I / 32);
#pragma unroll
                for (int k = 0; k < 4; k++) *(float4*)(av + 4 * k) = ap[k * (I / 32)];
#pragma unroll
                for (int r = 0; r < RL; r++) {
                    const float d = fp4dot16d(pd[r], av);
                    if (h == 0) d0[r][u] = d;
                    else acc[r][u] += d0[r][u] * e4m3f(sc[r] & 255) + d * e4m3f(sc[r] >> 8);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RL; r++)
#pragma unroll
        for (int u = 0; u < M; u++) {
            float v = acc[r][u];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (bl == 0) part[(size_t)sen[u] * pst + row + r * RS] = v;
        }
}
template <int MU, int RL = 2>
__global__ void __launch_bounds__(256) k_dn4o(const __grid_constant__ A_dn4 A_, const OrdBuf* __restrict__ ob, float* __restrict__ part) {
    if ((int)blockIdx.x >= ob->cnt[1]) return;
    const int jb = ob->dj[blockIdx.x], p0 = jb & 0xffff, m = jb >> 16;
    __shared__ int sen[MU];
    __shared__ __align__(16) float as[MU * I];
    if (threadIdx.x < MU) sen[threadIdx.x] = threadIdx.x < m ? ob->srt[p0 + threadIdx.x] : 0;
    __syncthreads();
    // act of user u as [u][k][unit] float4 (k = float4 of the 32-element unit): the 4 units a warp reads at once are
    // neighbours (no bank conflict, constant offsets per k)
    // [ink-tp-x8sh] only the rank's units [ua, ua + nu) are staged (TP2: half of I; the same layout positions)
    for (int f = threadIdx.x; f < m * A_.nu * 8; f += 256) {
        const int u = f / (A_.nu * 8), g = f - u * (A_.nu * 8) + 8 * A_.ua;
        ((float4*)as)[u * (I / 4) + (g & 7) * (I / 32) + (g >> 3)] = ((const float4*)(A_.act + (size_t)sen[u] * I))[g];
    }
    const int e = A_.ids[sen[0]];
    const int lane = threadIdx.x & 31, rr = lane >> 2, bl = lane & 3;
    const int row = blockIdx.y * (64 * RL) + (threadIdx.x >> 5) * (8 * RL) + rr;   // rows row, row + 8, ..
    const uint8_t* cr = A_.cod + ((size_t)e * H + row) * (A_.nu * 16);   // [ink-tp-dec1] the rank's units
    const uint8_t* sr = A_.scl + ((size_t)e * H + row) * (A_.nu * 2);
    __syncthreads();
    switch (m) {   // the user count as a compile-time bound (no predicated bodies for absent users)
#define DN4O_CASE(M_) case M_: if constexpr (M_ <= MU) b_dn4o<M_, RL, 8>(cr, sr, as, bl, row, sen, part, H, A_.ua, A_.nu); break;
    DN4O_CASE(1) DN4O_CASE(2) DN4O_CASE(3) DN4O_CASE(4) DN4O_CASE(5) DN4O_CASE(6) DN4O_CASE(7) DN4O_CASE(8)
#undef DN4O_CASE
    }
}
// [ink-b-dnsh] plain step (T = 1) in the k_dn4o order: block = 8 RL hidden rows, warp w = slot w (the b_dn4o<1, 2, 8>
// lane arithmetic), partials in smem, the 8 slots added in slot order (x 16384), post-MoE conv folded when cst.
template <int RL, int G = 1, bool PP = false>   // PP: [ink-tpf-ppush] TP producer push (the same arithmetic)
__global__ void __launch_bounds__(256 * G) k_dn4p(const __grid_constant__ A_dn4 A_) {
    constexpr int NR = 8 * RL * G, NT = 256 * G;   // hidden rows per block; warp w: slot w % 8, row group w / 8
    unsigned ptag = 0u;
    TpConvPre cpre;
    if constexpr (PP) {
        ptag = tp_push_tag(A_.pp);
        if (A_.pp.np && threadIdx.x < NR) tp_conv_pre(A_.pp, blockIdx.x * NR + threadIdx.x, cpre);   // [ink-tpf-pred]
    }
    __shared__ __align__(16) float as[TOPK * I];
    __shared__ float ps[TOPK * NR];
    __shared__ int sid[TOPK];
    if (threadIdx.x < TOPK) sid[threadIdx.x] = A_.ids[threadIdx.x];
    for (int f = threadIdx.x; f < TOPK * I / 4; f += NT) {
        const int u = f / (I / 4), g = f - u * (I / 4);
        ((float4*)as)[u * (I / 4) + (g & 7) * (I / 32) + (g >> 3)] = ((const float4*)A_.act)[f];
    }
    __syncthreads();
    const int w = (threadIdx.x >> 5) & 7, rg = threadIdx.x >> 8, lane = threadIdx.x & 31, rr = lane >> 2, bl = lane & 3;
    const int lrow = rg * 8 * RL + rr, row = blockIdx.x * NR + lrow;
    const uint8_t* cr = A_.cod + ((size_t)sid[w] * H + row) * (A_.nu * 16);
    const uint8_t* sr = A_.scl + ((size_t)sid[w] * H + row) * (A_.nu * 2);
    const int sw = w;
    b_dn4o<1, RL, 8>(cr, sr, as + w * I, bl, lrow, &sw, ps, NR, A_.ua, A_.nu);
    __syncthreads();
    if (threadIdx.x < NR) {
        const int r = threadIdx.x, orow = blockIdx.x * NR + r;
        float v = ps[r];
#pragma unroll
        for (int q = 1; q < TOPK; q++) v += ps[q * NR + r];
        if (A_.cst) A_.out[orow] = conv1(v * 16384.f, orow, A_.cst, A_.cw, A_.add);
        else {
            if constexpr (PP) {
                tp_push1(A_.pp, ptag, orow, v * 16384.f);
                if (A_.pp.np) {   // [ink-tpf-pred] sum + conv here
                    float sm;
                    if (tp_reduce1(A_.pp, ptag, orow, v * 16384.f, sm)) tp_conv_fin(A_.pp, orow, sm, cpre);
                } else
                    A_.out[orow] = v * 16384.f;
            } else
                A_.out[orow] = v * 16384.f;
        }
    }
}
// row t's down output = its 8 slot partials in slot order (x 16384); grid (H / 256, T)
__global__ void __launch_bounds__(256) k_dsum(const float* __restrict__ part, float* __restrict__ out) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    const float* p = part + (size_t)t * TOPK * H + r;
    float v = p[0];
#pragma unroll
    for (int s = 1; s < TOPK; s++) v += p[(size_t)s * H];
    out[(size_t)t * H + r] = v * 16384.f;
}

