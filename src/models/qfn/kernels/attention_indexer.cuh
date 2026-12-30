// Flash-Next / Qwen4 kernels: QSA block selection (indexer). Lines 2594-3529 of flash_kernels.cuh before the R4 split.
// Holds: k_idx_score*, k_idx_local*, k_idx_send*, k_idx_select*, k_idx_thr, k_idx_sel1*, k_sel_win.
// A piece of kernels.cuh, included there inside namespace flash after kernels/kv_stream.cuh; not a standalone header.
// scores[t][lb] = sum_h relu(iq_h . K_lb) / sqrt(128) of this card's complete visible blocks (when the row selects:
// more than IDX_TOPB complete blocks visible). grid (ceil(lbmax / 256), m)
template <int K8 = 0>
__global__ void k_idx_score(const bf16* __restrict__ ikb, const float* __restrict__ iq, const int* __restrict__ pos0,
                            Plan p, int lbmax, float* __restrict__ scores, const int* __restrict__ rpos = nullptr,
                            const int* __restrict__ rbase = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[IDX_NH * IDX_HD];
    const int t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    if (rbase) ikb += (size_t)(rbase[t] / IDX_R) * KS;
    if (nbg <= IDX_TOPB) return;
    for (int i = threadIdx.x; i < IDX_NH * IDX_HD; i += blockDim.x) qs[i] = iq[(size_t)t * IDX_NH * IDX_HD + i];
    __syncthreads();
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int lb = blockIdx.x * blockDim.x + threadIdx.x;
    if (lb >= nlb) return;
    const uint4* kp = reinterpret_cast<const uint4*>(ikb + (size_t)lb * KS);
    float acc[IDX_NH] = {0.f, 0.f, 0.f, 0.f};
    if (K8) {  // each value widened and scaled as it is read: the chain of k_idx_score_t's INT8 form, bit for bit
        const float ksc = idx_key_scale(ikb + (size_t)lb * KS);
#pragma unroll 4
        for (int c = 0; c < IDX_HD / 16; c++) {
            const uint4 v = kp[c];
            const signed char* kb = reinterpret_cast<const signed char*>(&v);
#pragma unroll
            for (int e = 0; e < 16; e++) {
                const float kf = (float)kb[e] * ksc;
#pragma unroll
                for (int h = 0; h < IDX_NH; h++) acc[h] += qs[h * IDX_HD + c * 16 + e] * kf;
            }
        }
    } else {
#pragma unroll 4
        for (int c = 0; c < IDX_HD / 8; c++) {
            const uint4 v = kp[c];
            const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const float kf = __bfloat162float(kb[e]);
#pragma unroll
                for (int h = 0; h < IDX_NH; h++) acc[h] += qs[h * IDX_HD + c * 8 + e] * kf;
            }
        }
    }
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[h], 0.f);
    scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
}
// the same scores for a tile of 16 rows x 64 blocks per block: the 16 rows' queries and the 64 blocks' keys staged in
// shared memory once (keys read once per 16 rows instead of once per row). grid (ceil(lbmax / 64), ceil(m / 16)),
// 256 threads, dynamic smem IS_SMEM. Same arithmetic per score as k_idx_score (fp32, heads summed in order).
constexpr int IS_ROWS = 16, IS_BLK = 64;
constexpr size_t IS_SMEM = (size_t)(IS_ROWS * IDX_NH * IDX_HD + IDX_HD * (IS_BLK + 1)) * 4;
// [e-idxtile] R rows per tile (16, or 8 / 4 for decode rows: 256 / R threads per row, IS_BLK * R / 256 blocks each);
// every R gives each score the same chain (k ascending, fp32 FMA per head, heads summed in order)
template <int R = IS_ROWS, int K8 = 0>
__global__ void __launch_bounds__(256) k_idx_score_t(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                     const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                     float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ float is_sm[];
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * KS;  // slot region (rows, uniform)
    constexpr int TPR = 256 / R, JB = IS_BLK / TPR;  // threads per row, blocks per thread (R 16: 16, 4)
    float* qs = is_sm;                                // [R rows][4 heads][128]
    float* ks = is_sm + R * IDX_NH * IDX_HD;          // [128][65] (transposed, padded)
    const int r0 = blockIdx.y * R, b0 = blockIdx.x * IS_BLK, tid = threadIdx.x;
    // the tile's largest block count (its last valid row)
    const int rl = min(m, r0 + R) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    for (int i = tid; i < R * IDX_NH * IDX_HD; i += 256) {
        const int r = i / (IDX_NH * IDX_HD);
        qs[i] = r0 + r < m ? iq[(size_t)(r0 + r) * IDX_NH * IDX_HD + i % (IDX_NH * IDX_HD)] : 0.f;
    }
    if (K8) {  // INT8 keys: 16 values per piece, widened and scaled as they are staged (the fp32 chain below is unchanged)
        for (int i = tid; i < IS_BLK * IDX_HD / 16; i += 256) {
            const int b = i / (IDX_HD / 16), c = i % (IDX_HD / 16);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            float ksc = 0.f;
            if (b0 + b < nlbl) {  // (visible blocks only, as below)
                v = *reinterpret_cast<const uint4*>(ikb + (size_t)(b0 + b) * KS + c * 8);
                ksc = idx_key_scale(ikb + (size_t)(b0 + b) * KS);
            }
            const signed char* kb = reinterpret_cast<const signed char*>(&v);
#pragma unroll
            for (int e = 0; e < 16; e++) ks[(c * 16 + e) * (IS_BLK + 1) + b] = (float)kb[e] * ksc;
        }
    } else
    for (int i = tid; i < IS_BLK * IDX_HD / 8; i += 256) {
        const int b = i / (IDX_HD / 8), c = i % (IDX_HD / 8);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + b < nlbl) v = *reinterpret_cast<const uint4*>(ikb + (size_t)(b0 + b) * IDX_HD + c * 8);  // (visible blocks only: past them a slot region near the top of the pool ends; [e-idxtile] fix)
        const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; e++) ks[(c * 8 + e) * (IS_BLK + 1) + b] = __bfloat162float(kb[e]);
    }
    __syncthreads();
    const int r = tid / TPR, bq = tid % TPR;  // row r, blocks bq + TPR j
    float acc[JB][IDX_NH];
#pragma unroll
    for (int j = 0; j < JB; j++)
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) acc[j][h] = 0.f;
    const float* qr = qs + r * IDX_NH * IDX_HD;
#pragma unroll 4
    for (int k = 0; k < IDX_HD; k++) {
        float kk[JB];
#pragma unroll
        for (int j = 0; j < JB; j++) kk[j] = ks[k * (IS_BLK + 1) + bq + TPR * j];
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) {
            const float qv = qr[h * IDX_HD + k];
#pragma unroll
            for (int j = 0; j < JB; j++) acc[j][h] += qv * kk[j];
        }
    }
    const int t = r0 + r;
    if (t >= m) return;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
#pragma unroll
    for (int j = 0; j < JB; j++) {
        const int lb = b0 + bq + TPR * j;
        if (lb >= nlb) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[j][h], 0.f);
        scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
    }
}
// [fp-idxtc] the same scores on tensor cores: bf16 MMA (fp32 accumulation) with q split into bf16 hi + lo (the keys
// are bf16 already), so each product carries q to ~2^-16 relative; summation order differs from the fp32 SIMT kernels
// (scores equal to ~1e-6 relative, not bit-identical: a top-512 pick can change on near-ties). Block: 8 warps x 4 rows
// (an m16 tile = 4 rows x 4 heads, q-row = row * 4 + head) against IT_BLK key blocks staged once in shared memory;
// per head relu, then the head sum across the lanes holding the 4 heads. grid (ceil(lbmax / IT_BLK), ceil(m / 32)).
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p);
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1);
constexpr int IT_BLK = 128, IT_ROWS = 32, IT_SROW = IDX_HD + 8;
constexpr size_t IT_SMEM = (size_t)IT_BLK * IT_SROW * 2;
constexpr size_t IT_SMEM8 = IT_SMEM + (size_t)IT_BLK * 4;  // + the staged keys' scales
__device__ __forceinline__ uint32_t bf2_pack(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <int K8 = 0>
__global__ void __launch_bounds__(256) k_idx_score_mma(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                       const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                       float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char it_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(it_sm);  // [IT_BLK][IT_SROW]
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    float* Sc = reinterpret_cast<float*>(it_sm + IT_SMEM);  // [IT_BLK] key scales (K8 only: launched with IT_SMEM8)
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * KS;
    const int r0 = blockIdx.y * IT_ROWS, b0 = blockIdx.x * IT_BLK, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rl = min(m, r0 + IT_ROWS) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    // INT8 keys: 8 pieces of 16 values per key, widened to bf16 (exact: integers up to 127) as they are staged;
    // the scale of each key multiplies its finished scores below. No cp.async here: the pieces are converted
    if (K8) {
        for (int i = tid; i < IT_BLK * (IDX_HD / 16); i += 256) {
            const int b = i >> 3, c = i & 7;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (b0 + b < min(lbmax, nlbl)) v = *reinterpret_cast<const uint4*>(ikb + (size_t)(b0 + b) * KS + c * 8);
            const signed char* kb = reinterpret_cast<const signed char*>(&v);
            uint4 lo, hi;
            lo.x = bf2_pack((float)kb[0], (float)kb[1]);   lo.y = bf2_pack((float)kb[2], (float)kb[3]);
            lo.z = bf2_pack((float)kb[4], (float)kb[5]);   lo.w = bf2_pack((float)kb[6], (float)kb[7]);
            hi.x = bf2_pack((float)kb[8], (float)kb[9]);   hi.y = bf2_pack((float)kb[10], (float)kb[11]);
            hi.z = bf2_pack((float)kb[12], (float)kb[13]); hi.w = bf2_pack((float)kb[14], (float)kb[15]);
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 16) = lo;
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 16 + 8) = hi;
        }
        for (int b = tid; b < IT_BLK; b += 256) Sc[b] = b0 + b < min(lbmax, nlbl) ? idx_key_scale(ikb + (size_t)(b0 + b) * KS) : 0.f;
    } else
    // keys: IT_BLK x 128 bf16 (16 pieces of 16 B per key), zero past lbmax
    for (int i = tid; i < IT_BLK * (IDX_HD / 8); i += 256) {
        const int b = i >> 4, c = i & 15;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(Ks + b * IT_SROW + c * 8);
        if (b0 + b < min(lbmax, nlbl))  // (live blocks only: no read past the tile's last visible block, review L1)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(ikb + (size_t)(b0 + b) * IDX_HD + c * 8));
        else
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;");
    // q fragments while the keys land: q-rows g (row rr0 = g >> 2, head g & 3) and g + 8 (row 2 + (g >> 2))
    const int rw0 = r0 + 4 * warp;  // this warp's first row
    const int h = g & 3, ra = rw0 + (g >> 2), rb = rw0 + 2 + (g >> 2);
    const float* qa_p = ra < m ? iq + ((size_t)ra * IDX_NH + h) * IDX_HD : nullptr;
    const float* qb_p = rb < m ? iq + ((size_t)rb * IDX_NH + h) * IDX_HD : nullptr;
    uint32_t ah[IDX_HD / 16][4], al[IDX_HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < IDX_HD / 16; kk++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float* qp = (e & 1) ? qb_p : qa_p;
            const int c = kk * 16 + 2 * t4 + ((e & 2) ? 8 : 0);
            const float2 v = qp ? *reinterpret_cast<const float2*>(qp + c) : make_float2(0.f, 0.f);
            const float hx = __bfloat162float(__float2bfloat16_rn(v.x)), hy = __bfloat162float(__float2bfloat16_rn(v.y));
            ah[kk][e] = bf2_pack(hx, hy);
            al[kk][e] = bf2_pack(v.x - hx, v.y - hy);
        }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const float rs = rsqrtf((float)IDX_HD);
    const int posa = *pos0 + ra, posb = *pos0 + rb;
    const int nbga = (posa + 1) / IDX_R, nbgb = (posb + 1) / IDX_R;
    const int nlba = ra < m && nbga > IDX_TOPB ? owned_upto(p, IDX_R * nbga - 1) / IDX_R : 0;
    const int nlbb = rb < m && nbgb > IDX_TOPB ? owned_upto(p, IDX_R * nbgb - 1) / IDX_R : 0;
#pragma unroll 2
    for (int kg = 0; kg < IT_BLK / 16; kg++) {  // 16 key blocks per step: two n8 tiles
        float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int kk = 0; kk < IDX_HD / 16; kk++) {
            uint32_t b[4];
            ta_ldsm4(b, Ks + (kg * 16 + (lane & 7) + ((lane >> 4) << 3)) * IT_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma_bf(c[0], ah[kk], b[0], b[1]);
            mma_bf(c[1], ah[kk], b[2], b[3]);
            mma_bf(c[0], al[kk], b[0], b[1]);
            mma_bf(c[1], al[kk], b[2], b[3]);
        }
        // relu per head, then the sum over the 4 heads (lanes g, g ^ 1.. differ in bits 2-3 of the lane)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = fmaxf(c[j][e], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                c[j][e] = v;
            }
        if (h == 0) {  // lanes of head 0 store: c[j][0..1] row ra, c[j][2..3] row rb, blocks kg*16 + 8 j + 2 t4 (+1)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lb = b0 + kg * 16 + 8 * j + 2 * t4;
                const float s0 = K8 ? rs * Sc[lb - b0] : rs, s1 = K8 ? rs * Sc[lb - b0 + 1] : rs;  // the keys' scales
                if (lb < nlba) scores[(size_t)ra * lbmax + lb] = c[j][0] * s0;
                if (lb + 1 < nlba) scores[(size_t)ra * lbmax + lb + 1] = c[j][1] * s1;
                if (lb < nlbb) scores[(size_t)rb * lbmax + lb] = c[j][2] * s0;
                if (lb + 1 < nlbb) scores[(size_t)rb * lbmax + lb + 1] = c[j][3] * s1;
            }
        }
    }
}
// [q4-idx-tc-dec] decode / verify rows (m <= 4: NT 1 tile, m <= 8: NT 2) on tensor cores (FLASH_IDX_TC_DEC=1). Per
// score the arithmetic of k_idx_score_mma (q hi + lo, the MMA chain kk 0..7 hi then lo, relu, head sum by the same two
// shuffles): for equal queries and keys the scores equal k_idx_score_mma's bitwise (kbench qwen4_idx_score checks it).
// k_idx_score_mma puts its 8 warps on 32 rows (7 of 8 idle at m <= 4); here the warps split the keys: NT m16 tiles
// (4 rows x 4 heads each), NW / NT warps per tile. One warp step = idx_tc_group: 16 key blocks in shared memory.
// the tile's q fragments (rows ra = 4 tile + g / 4, rb = ra + 2, head g & 3), split into bf16 hi + lo as k_idx_score_mma
__device__ __forceinline__ void idx_tc_qfrag(const float* __restrict__ iq, int m, int ra, int rb, int h, int t4,
                                             uint32_t (&ah)[IDX_HD / 16][4], uint32_t (&al)[IDX_HD / 16][4]) {
    const float* qa_p = ra < m ? iq + ((size_t)ra * IDX_NH + h) * IDX_HD : nullptr;
    const float* qb_p = rb < m ? iq + ((size_t)rb * IDX_NH + h) * IDX_HD : nullptr;
#pragma unroll
    for (int kk = 0; kk < IDX_HD / 16; kk++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float* qp = (e & 1) ? qb_p : qa_p;
            const int c = kk * 16 + 2 * t4 + ((e & 2) ? 8 : 0);
            const float2 v = qp ? *reinterpret_cast<const float2*>(qp + c) : make_float2(0.f, 0.f);
            const float hx = __bfloat162float(__float2bfloat16_rn(v.x)), hy = __bfloat162float(__float2bfloat16_rn(v.y));
            ah[kk][e] = bf2_pack(hx, hy);
            al[kk][e] = bf2_pack(v.x - hx, v.y - hy);
        }
}
// one warp: scores of the 16 key blocks at shared-memory rows Kg[0..15] (global blocks lb0 ..) for rows ra / rb
__device__ __forceinline__ void idx_tc_group(const bf16* Kg, const uint32_t (&ah)[IDX_HD / 16][4],
                                             const uint32_t (&al)[IDX_HD / 16][4], int lane, int lb0, int ra, int rb,
                                             int nlba, int nlbb, int lbmax, float* __restrict__ scores) {
    const int t4 = lane & 3, h = (lane >> 2) & 3;
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < IDX_HD / 16; kk++) {
        uint32_t b[4];
        ta_ldsm4(b, Kg + ((lane & 7) + ((lane >> 4) << 3)) * IT_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
        mma_bf(c[0], ah[kk], b[0], b[1]);
        mma_bf(c[1], ah[kk], b[2], b[3]);
        mma_bf(c[0], al[kk], b[0], b[1]);
        mma_bf(c[1], al[kk], b[2], b[3]);
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float v = fmaxf(c[j][e], 0.f);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            c[j][e] = v;
        }
    if (h == 0) {
        const float rs = rsqrtf((float)IDX_HD);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int lb = lb0 + 8 * j + 2 * t4;
            if (lb < nlba) scores[(size_t)ra * lbmax + lb] = c[j][0] * rs;
            if (lb + 1 < nlba) scores[(size_t)ra * lbmax + lb + 1] = c[j][1] * rs;
            if (lb < nlbb) scores[(size_t)rb * lbmax + lb] = c[j][2] * rs;
            if (lb + 1 < nlbb) scores[(size_t)rb * lbmax + lb + 1] = c[j][3] * rs;
        }
    }
}
// cp.async n key blocks (from global block k0, valid below khi) into shared rows Ks[0..n), zeros past khi
__device__ __forceinline__ void idx_tc_stage(bf16* Ks, const bf16* __restrict__ ikb, int k0, int n, int khi) {
    for (int i = threadIdx.x; i < n * (IDX_HD / 8); i += blockDim.x) {
        const int b = i >> 4, c = i & 15;
        if (k0 + b < khi) {
            const unsigned dst = (unsigned)__cvta_generic_to_shared(Ks + b * IT_SROW + c * 8);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(ikb + (size_t)(k0 + b) * IDX_HD + c * 8));
        } else
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;");
}
// The live keys split evenly over a fixed grid G (the resident blocks: the engine's idx_tcb_g_, set at load; graph-safe:
// the split is computed from *pos0 on the device); each block streams its range in chunks of 16 x (NW / NT) key blocks
// through ST shared-memory stages (ST - 1 chunks land while one is scored) and loads its q fragments once. Default 4 warps
// x 3 stages: NT 1 takes 52 KB (one block per SM), NT 2 26 KB; faster in kbench than a grid over the capacity (one tile
// per block, half of them past the live length) and than 8 warps x 2 stages (numbers: registry [q4-idx-tc-dec]).
// grid (G), NW x 32 threads, smem k_idx_tcb_smem(NT) = ST x chunk x IT_SROW bf16
constexpr int IT_DNW = 4, IT_DST = 3;  // decode tensor-core scores: warps per block, shared-memory stages
constexpr size_t k_idx_tcb_smem(int nt, int nw = IT_DNW, int st = IT_DST) { return (size_t)st * 16 * (nw / nt) * IT_SROW * 2; }
template <int NT, int NW = IT_DNW, int ST = IT_DST>
__global__ void __launch_bounds__(NW * 32) k_idx_score_tcb(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                           const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                           float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    constexpr int WPT = NW / NT, CH = 16 * WPT;  // warps per tile, key blocks per chunk (one group of 16 per warp of a tile)
    static_assert(WPT >= 1 && ST >= 2, "k_idx_score_tcb shape");
    extern __shared__ __align__(16) unsigned char it_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(it_sm);  // [ST][CH][IT_SROW]
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
    const int posl = *pos0 + m - 1, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? min(lbmax, owned_upto(p, IDX_R * nbgl - 1) / IDX_R) : 0;
    const int ng = (nlbl + 15) >> 4;  // groups of 16 key blocks
    const int g0 = (int)((long long)ng * blockIdx.x / gridDim.x), g1 = (int)((long long)ng * (blockIdx.x + 1) / gridDim.x);
    if (g0 >= g1) return;
    const int lo = g0 * 16, hi = min(g1 * 16, nlbl), nch = (hi - lo + CH - 1) / CH;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) idx_tc_stage(Ks + s * CH * IT_SROW, ikb, lo + s * CH, s < nch ? CH : 0, hi);
    const int tile = warp / WPT, kw = (warp % WPT) * 16;
    const int ra = 4 * tile + (g >> 2), rb = ra + 2;
    uint32_t ah[IDX_HD / 16][4], al[IDX_HD / 16][4];
    idx_tc_qfrag(iq, m, ra, rb, g & 3, lane & 3, ah, al);
    const int nbga = (*pos0 + ra + 1) / IDX_R, nbgb = (*pos0 + rb + 1) / IDX_R;
    const int nlba = ra < m && nbga > IDX_TOPB ? owned_upto(p, IDX_R * nbga - 1) / IDX_R : 0;
    const int nlbb = rb < m && nbgb > IDX_TOPB ? owned_upto(p, IDX_R * nbgb - 1) / IDX_R : 0;
    for (int c = 0; c < nch; c++) {
        // chunk c + ST - 1 into the stage chunk c - 1 used (free: the barrier at the end of the last step)
        const int cn = c + ST - 1;
        idx_tc_stage(Ks + (cn % ST) * CH * IT_SROW, ikb, lo + cn * CH, cn < nch ? CH : 0, hi);
        asm volatile("cp.async.wait_group %0;" ::"n"(ST - 1));  // (chunk c's group done; the ST - 1 later may fly)
        __syncthreads();
        const int k0 = lo + c * CH + kw;
        if (k0 < hi) idx_tc_group(Ks + ((c % ST) * CH + kw) * IT_SROW, ah, al, lane, k0, ra, rb, nlba, nlbb, lbmax, scores);
        __syncthreads();
    }
}
// the digit of the k-th largest key from a 256-bin histogram, by warp 0 (blockDim >= 32): lane l sums bins 255 - 8 l
// .. 248 - 8 l, a shuffle scan finds the lane where the count from the top reaches k, that lane walks its 8 bins. The
// same digit and remainder as the serial scan it replaced (d from 255 down to 1, the first with acc + hist[d] >= k,
// else 0), ~30x shorter on the block's critical path
// Requires blockDim.x >= 32 with warp 0 complete (full-mask shuffles / ballot; every caller launches >= 64 threads).
// No off-switch: it is not a tuning choice, and it is equal to the serial scan for every histogram and k (hand proof
// and a 20M-case host emulation in; tools/mb/mb_idxsel.cu checks it against a serial copy).
__device__ __forceinline__ void radix_digit_w(const unsigned* hist, unsigned k, unsigned* s_digit, unsigned* s_rem) {
    assert(blockDim.x >= 32);  // (debug builds; NDEBUG in Release)
    const int lane = threadIdx.x & 31;
    unsigned h[8], c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { h[i] = hist[255 - 8 * lane - i]; c += h[i]; }
    unsigned inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const unsigned bal = __ballot_sync(0xffffffffu, inc >= k);
    const int L = bal ? __ffs(bal) - 1 : 31;
    if (lane == L) {
        unsigned acc = inc - c;
        int d = 255 - 8 * L;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            d = 255 - 8 * L - i;
            if (d == 0 || acc + h[i] >= k) break;
            acc += h[i];
        }
        *s_digit = d;
        *s_rem = k - acc;
    }
}
// k-th largest key (1-based) of n keys in smem via 4 passes of 8-bit radix (block-wide); returns the key
// the same over keys in global memory written by this block (k_idx_local<true>): coherent (L2) loads
__device__ unsigned radix_kth_g(const unsigned* keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
__device__ unsigned radix_kth(const unsigned* __restrict__ keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = keys[i];
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
// local top-IDX_TOPB scores of row t -> send buffer (as keys; fewer blocks: all of them, pad 0 = -inf).
// One block per row, dynamic smem lbmax keys; GK (the keys of a card's whole context do not fit shared memory: 2 cards
// own 1/2 of the positions, 262144 -> 32768 blocks = 128 KB): the keys replace the row's scores in place (global
// memory), k_idx_select then reads them as keys (skeys)
template <bool GK = false>
__global__ void k_idx_local(float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                            unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned keys_sm[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    unsigned* keys = GK ? reinterpret_cast<unsigned*>(scores + (size_t)t * lbmax) : keys_sm;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = out + (size_t)t * IDX_TOPB;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = 0u;
        return;
    }
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    for (int i = threadIdx.x; i < nlb; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + i]);
    if (GK) __threadfence_block();
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (nlb <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < nlb ? (GK ? __ldcg(keys + i) : keys[i]) : 0u;
        return;
    }
    if (GK) {
        const unsigned kth = radix_kth_g(keys, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if (kk > kth) o[atomicAdd(&s_cnt, 1)] = kk;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (__ldcg(keys + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
        return;
    }
    const unsigned kth = radix_kth(keys, nlb, IDX_TOPB, hist);
    // keys > kth first, then == kth until IDX_TOPB
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// [q35-idxseg] decode rows: k_idx_local split over segments of IDX_SEG blocks (one CUDA block each, keys in shared
// memory) -> each segment's top-IDX_TOPB keys (fewer: all, pad 0) in cand [t][S][IDX_TOPB]; k_idx_local_merge then takes
// the top-IDX_TOPB of a row's S x IDX_TOPB candidates into out. The kept keys (as values) are the ones k_idx_local
// keeps, so k_idx_select's threshold and selection are the same. grid (S, rows)
constexpr int IDX_SEG = 2048, IDX_SMALL = 4096;  // segment size; rows up to IDX_SMALL blocks: one block (k_idx_local_seg1)
__global__ void __launch_bounds__(512) k_idx_local_seg(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p,
                                                       int lbmax, int S, unsigned* __restrict__ cand,
                                                       const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[IDX_SEG];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int s = blockIdx.x, t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = cand + ((size_t)t * S + s) * IDX_TOPB;
    const int nlb = nbg <= IDX_TOPB ? 0 : owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int lo = s * IDX_SEG, n = max(0, min(nlb, lo + IDX_SEG) - lo);
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + lo + i]);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (n <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < n ? keys[i] : 0u;
        return;
    }
    const unsigned kth = radix_kth(keys, n, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// one launch: the segments of k_idx_local_seg, then the row's last-arriving segment block (ctr[t]: counter, reset by
// it) merges as k_idx_local_merge does. grid (S, rows), 512 threads; smem: the merge's S x IDX_TOPB keys (dynamic)
__global__ void __launch_bounds__(512) k_idx_local_seg1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p,
                                                        int lbmax, int S, unsigned* __restrict__ cand, unsigned* __restrict__ ctr,
                                                        unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr,
                                                        int gm = 0) { QE_IDLE_PROBE_SITE;
    // gm ([q35-ctx-1m]): the merge reads the S x IDX_TOPB candidates from global memory (L2, __ldcg) instead of shared
    // memory, for S beyond the opt-in (1M context on 2 cards: 64 segments, 128 KB); same keys, same threshold
    extern __shared__ unsigned mk[];
    __shared__ unsigned keys[IDX_SEG];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const int nlb = nbg <= IDX_TOPB ? 0 : owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    if (nlb <= IDX_SMALL) {  // shallow rows: one block, one radix over all keys (as k_idx_local; two passes cost more)
        if (s != 0) return;
        unsigned* ot = out + (size_t)t * IDX_TOPB;
        if (nbg <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
            return;
        }
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) mk[i] = fkey(scores[(size_t)t * lbmax + i]);
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        if (nlb <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = i < nlb ? mk[i] : 0u;
            return;
        }
        const unsigned kth = radix_kth(mk, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    const int sr = min(S, (nlb + IDX_SEG - 1) / IDX_SEG);  // segments this row uses
    if (s >= sr) return;  // (an empty segment takes no part in the count)
    unsigned* o = cand + ((size_t)t * S + s) * IDX_TOPB;
    const int lo = s * IDX_SEG, n = max(0, min(nlb, lo + IDX_SEG) - lo);
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + lo + i]);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (n <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < n ? keys[i] : 0u;
    } else {
        const unsigned kth = radix_kth(keys, n, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(ctr + t, 1u) == (unsigned)(sr - 1);
    __syncthreads();
    if (!s_last) return;
    unsigned* ot = out + (size_t)t * IDX_TOPB;
    if (threadIdx.x == 0) ctr[t] = 0u;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
        return;
    }
    const int nm = sr * IDX_TOPB;
    if (gm) {
        const unsigned* cg = cand + (size_t)t * S * IDX_TOPB;
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        const unsigned kth = radix_kth_g(cg, nm, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nm; i += blockDim.x) { const unsigned kk = __ldcg(cg + i); if (kk > kth) ot[atomicAdd(&s_cnt, 1)] = kk; }
        __syncthreads();
        for (int i = threadIdx.x; i < nm; i += blockDim.x)
            if (__ldcg(cg + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    for (int i = threadIdx.x; i < nm; i += blockDim.x) mk[i] = __ldcg(cand + (size_t)t * S * IDX_TOPB + i);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const unsigned kth = radix_kth(mk, nm, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
}
// one block per row: top-IDX_TOPB of the row's S x IDX_TOPB candidates (dynamic smem S x IDX_TOPB keys) -> out, as
// k_idx_local writes it (rows with <= IDX_TOPB complete blocks: zeros, as k_idx_local)
__global__ void k_idx_local_merge(const unsigned* __restrict__ cand, const int* __restrict__ pos0, Plan p, int S,
                                  unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned keys_sm[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = out + (size_t)t * IDX_TOPB;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = 0u;
        return;
    }
    // only the segments this row's complete blocks reach (the others hold no key: shallow rows merge few candidates)
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int n = min(S, (nlb + IDX_SEG - 1) / IDX_SEG) * IDX_TOPB;
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys_sm[i] = cand[(size_t)t * S * IDX_TOPB + i];
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const unsigned kth = radix_kth(keys_sm, n, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys_sm[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys_sm[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys_sm[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// every card sends its local top keys of all rows to both peers ([2 slots][ngpu][MAXM][IDX_TOPB] keys)
// pace > 0 (test, slow-link emulation of the SM-store path): the stores are spread over bytes * pace ns, so they are in
// flight (and tax the card's other kernels) as long as on a link of 1 / pace GB/s
__global__ void k_idx_send(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p, float pace = 0.f,
                           unsigned long long* busy = nullptr) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    unsigned* dst = reinterpret_cast<unsigned*>(xc.recv[peer]) + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB;
    if (pace > 0.f) {
        __shared__ unsigned long long s_t0;
        if (threadIdx.x == 0) {  // this peer's bytes take their turn on the card's emulated egress link (FIFO, as the copies)
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            unsigned long long st = now;
            if (busy) {
                const unsigned long long d = (unsigned long long)((double)m * IDX_TOPB * 4 * pace);
                unsigned long long old = *(volatile unsigned long long*)busy;
                for (;;) {
                    st = old > now ? old : now;
                    const unsigned long long seen = atomicCAS(busy, old, st + d);
                    if (seen == old) break;
                    old = seen;
                }
            }
            s_t0 = st;
        }
        __syncthreads();
        const unsigned long long t0 = s_t0;
        constexpr int CH = 4096;  // words per paced piece
        for (int c0 = 0; c0 < m * IDX_TOPB; c0 += CH) {
            if (threadIdx.x == 0)
                for (;;) {
                    unsigned long long t;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t >= t0 + (unsigned long long)((double)c0 * 4 * pace)) break;
                    __nanosleep(500);
                }
            __syncthreads();
            for (int idx = c0 + threadIdx.x; idx < min(m * IDX_TOPB, c0 + CH); idx += blockDim.x) dst[idx] = loc[idx];
        }
    } else
    for (int idx = threadIdx.x; idx < m * IDX_TOPB; idx += blockDim.x) dst[idx] = loc[idx];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        qe_st_release_sys(xc.flags[peer] + p.rank, s);
    }
}
// k_idx_send over gridDim.y blocks per peer with 16-byte stores (perf F.2: the single 256-thread block per peer moved
// the 2 MB of a 512-row chunk at ~7 GB/s); the last block of a peer raises its flag (xsend_done, scnt counters)
__global__ void k_idx_send16(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<unsigned*>(xc.recv[peer]) +
                                          ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB);
    const uint4* src = reinterpret_cast<const uint4*>(loc);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * IDX_TOPB / 4; idx += gridDim.y * blockDim.x) dst[idx] = src[idx];
    xsend_done(xc, peer, s, p);
}
// global threshold = IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys (ngpu <= kMaxTp); compact this card's selected blocks
// (score key >= threshold) into sel[t][0..nsel[t]). One block per row; the last block bumps the exchange.
__global__ void k_idx_select(const float* __restrict__ scores, const unsigned* __restrict__ loc, const int* __restrict__ pos0,
                             Plan p, int lbmax, const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel,
                             const int* __restrict__ rpos = nullptr, bool skeys = false, KvPool kp = KvPool(),
                             const int* __restrict__ rbase = nullptr, int* __restrict__ psel = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];  // ngpu <= kMaxTp (make_plan)
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
        s_cnt = 0;
    }
    __syncthreads();
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
        for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
            const int g = i / IDX_TOPB, j = i % IDX_TOPB;
            keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
        }
        __syncthreads();
        const unsigned thr = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        // ordered compaction (ascending block index: the same list every run, no atomic order)
        __shared__ int wcnt[32];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const float sv = i < nlb ? scores[(size_t)t * lbmax + i] : 0.f;
            const bool f = i < nlb && (skeys ? __float_as_uint(sv) : fkey(sv)) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;  // no selection: every visible key
    }
    __syncthreads();
    if (kp.ctl) {  // KV streaming: this row's keys resident (the selection just written by this block)
        const unsigned id = __ldcg(kp.ctl) + 1;
        int ns = nbg > IDX_TOPB ? min(s_cnt, lbmax) : -1, tb0, tb1;
        kv_need_range(p, pos, ns, tb0, tb1);
        if (ns < 0) ns = 0;
        kv_need_ents(kp, id, rbase ? (size_t)rbase[t] : 0, sel + (size_t)t * lbmax, ns, tb0, tb1, threadIdx.x >> 5, blockDim.x >> 5,
                     psel ? psel + (size_t)t * lbmax : nullptr);
        __syncthreads();
        if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x);
    }
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s_s;
            __threadfence();
        }
    }
}

// [q35-idxsel] k_idx_select for decode rows on one rank without KV streaming, over segments of IDX_SEG blocks: grid
// (S, rows). Every block takes the threshold from the row's IDX_TOPB kept keys (loc), counts its segment's selected
// blocks, publishes the count (cnt[t][s] + 1, 0 = not yet), waits for the lower segments' counts (all blocks of the
// launch are resident: S x rows small), writes its indices at their place in the ascending list. The row's last block
// writes nsel and resets the counts; the launch's last block bumps the sequence as k_idx_select does. Same output.
__global__ void __launch_bounds__(512) k_idx_select_seg(const float* __restrict__ scores, const unsigned* __restrict__ loc,
                                                        const int* __restrict__ pos0, Plan p, int lbmax, int S,
                                                        const __grid_constant__ Xchg xc, int* __restrict__ sel,
                                                        int* __restrict__ nsel, unsigned* __restrict__ cnt,
                                                        unsigned* __restrict__ rowdone, const int* __restrict__ rpos = nullptr,
                                                        const unsigned* __restrict__ thr_in = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ int wcnt[16];
    __shared__ int s_n, s_base;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const bool on = nbg > IDX_TOPB;
    const int nlb = on ? owned_upto(p, IDX_R * nbg - 1) / IDX_R : 0;
    const int sr = on ? max(1, min(S, (nlb + IDX_SEG - 1) / IDX_SEG)) : 1;
    if (s < sr && on) {
        unsigned thr;
        if (thr_in) thr = thr_in[t];  // [e-idxsel-tp] TP ranks: the global threshold of k_idx_thr
        else {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) keys[i] = loc[(size_t)t * IDX_TOPB + i];
        __syncthreads();
        thr = radix_kth(keys, IDX_TOPB, IDX_TOPB, hist);
        }
        const int lo = s * IDX_SEG, hi = min(nlb, lo + IDX_SEG);
        // pass 1: count
        int c = 0;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) c += fkey(scores[(size_t)t * lbmax + i]) >= thr;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) wcnt[wid] = c;
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int w = 0; w < nw; w++) n += wcnt[w];
            s_n = n;
            __threadfence();
            atomicExch(cnt + (size_t)t * S + s, (unsigned)n + 1u);
            int base = 0;  // the lower segments' counts (published by blocks of the same launch)
            for (int q = 0; q < s; q++) {
                unsigned v;
                while ((v = atomicAdd(cnt + (size_t)t * S + q, 0u)) == 0u) qe_wsleep(32);
                base += (int)v - 1;
            }
            s_base = base;
        }
        __syncthreads();
        // pass 2: ordered writes (as k_idx_select's compaction, from this segment's base)
        int run = s_base;
        for (int b0 = lo; b0 < hi; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < hi && fkey(scores[(size_t)t * lbmax + i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = run;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            int tot = 0;
            for (int w = 0; w < nw; w++) tot += wcnt[w];
            run += tot;
            __syncthreads();
        }
    }
    // row completion: the row's last block (of its sr) writes nsel and clears the counts
    if (threadIdx.x == 0) {
        __threadfence();
        if (s < sr) {
            s_last = atomicAdd(rowdone + t, 1u) == (unsigned)(sr - 1);
            if (s_last) {
                rowdone[t] = 0u;
                if (on) {
                    int tot = 0;
                    for (int q = 0; q < sr; q++) { tot += (int)atomicAdd(cnt + (size_t)t * S + q, 0u) - 1; cnt[(size_t)t * S + q] = 0u; }
                    nsel[t] = min(tot, lbmax);
                } else {
                    nsel[t] = -1;  // no selection: every visible key
                }
            }
        }
        const unsigned s0 = *xc.seq + 1;  // (one rank: no peer flags to wait for)
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s0;
            __threadfence();
        }
    }
}
// [e-idxsel-tp] TP ranks, decode rows: the head of k_idx_select alone (wait for the peers' keys, the global threshold =
// IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys) -> thr[t]; k_idx_select_seg(thr_in) then compacts the
// selected blocks over segments (k_idx_select did it in one block per row: 62 us per call at 504K). Same threshold,
// same ascending list. Does not bump the exchange (k_idx_select_seg does). One block per row, 1024 threads
__global__ void k_idx_thr(const unsigned* __restrict__ loc, const int* __restrict__ pos0, Plan p,
                          const __grid_constant__ Xchg xc, unsigned* __restrict__ thr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
    for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
        const int g = i / IDX_TOPB, j = i % IDX_TOPB;
        keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
    }
    __syncthreads();
    const unsigned th = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
    if (threadIdx.x == 0) thr[t] = th;
}
// [q4pf-idxsel1] one rank (every block of the context on this card): k_idx_local + k_idx_select in one kernel. The
// threshold of k_idx_select is the IDX_TOPB-th largest of the local top keys = the IDX_TOPB-th largest key of the row
// (radix over the scores, keys formed on the fly: no key array, no second radix), then the same ordered compaction of
// key >= threshold: the same sel / nsel (bit-identical), and the same exchange counter bump. One block per row, 1024
// threads. Not for KV streaming (kp) or several ranks.
__global__ void __launch_bounds__(1024) k_idx_sel1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                   const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ int wcnt[32];
    const int t = blockIdx.x;
    if (threadIdx.x == 0) s_cnt = 0;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    const float* sr = scores + (size_t)t * lbmax;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        unsigned thr = 0u;  // (<= IDX_TOPB blocks: the pads make the threshold 0, every block passes)
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
                __syncthreads();
                for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                    const unsigned kk = fkey(sr[i]);
                    if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                }
                __syncthreads();
                __shared__ unsigned s_digit, s_rem;
                if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
                __syncthreads();
                prefix |= s_digit << shift;
                mask |= 255u << shift;
                k = s_rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < nlb && fkey(sr[i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;
    }
    if (threadIdx.x == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// [pfs-sel1s] k_idx_sel1 with one pass over the row's scores in global memory (at 128K a 512-row launch re-read ~64 MB of
// scores 5 times from DRAM: 313 us per call). The first pass keeps the keys' top 16 bits in shared memory (2 bytes per
// block; rows of up to `cap` blocks) and the top-byte histogram; the second digit comes from the shared copy; only the
// blocks whose top 16 bits equal the threshold's prefix re-read their full key (a gather) for the low two digits; the
// ordered compaction tests top16 > prefix from shared memory and gathers the full key only on equality. Same radix
// digits (radix_digit_w), so the same threshold, the same ordered list: bit-identical. Rows past `cap`: the k_idx_sel1
// passes. Dynamic shared memory: cap * 2 bytes.
__global__ void __launch_bounds__(1024) k_idx_sel1s(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                    const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel, int cap) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned short h16[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ int wcnt[32];
    __shared__ unsigned s_digit, s_rem;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) s_cnt = 0;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    const float* sr = scores + (size_t)t * lbmax;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        const bool sm = nlb <= cap;
        unsigned thr = 0u;
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
                __syncthreads();
                if (!sm) {  // (long rows: the k_idx_sel1 pass)
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned kk = fkey(sr[i]);
                        if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                    }
                } else if (shift == 24) {  // the one full pass: top 16 bits kept
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned kk = fkey(sr[i]);
                        h16[i] = (unsigned short)(kk >> 16);
                        atomicAdd(&hist[kk >> 24], 1u);
                    }
                } else if (shift == 16) {
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned hk = (unsigned)h16[i] << 16;
                        if ((hk & mask) == prefix) atomicAdd(&hist[(hk >> 16) & 255u], 1u);
                    }
                } else {  // low digits: only the blocks with the prefix's top 16 bits read their key again
                    const unsigned p16 = prefix >> 16;
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        if (h16[i] != p16) continue;
                        const unsigned kk = fkey(sr[i]);
                        if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                    }
                }
                __syncthreads();
                if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
                __syncthreads();
                prefix |= s_digit << shift;
                mask |= 255u << shift;
                k = s_rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const unsigned t16 = thr >> 16;
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            bool f = false;
            if (i < nlb) {
                if (!sm || nlb <= IDX_TOPB) f = fkey(sr[i]) >= thr;
                else {
                    const unsigned hh = h16[i];
                    f = hh > t16 || (hh == t16 && fkey(sr[i]) >= thr);
                }
            }
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;
    }
    if (threadIdx.x == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// gate counters of KV streaming (FLASH_SELWIN, debug): per call (one layer of one forward) the selected blocks of
// the rows vs windows of the last 8K / 16K / 32K positions, and the union of the call's blocks vs a recency cache
// (block stamped with the call id of its last use; miss = not used in the last H calls of this layer). One block.
// c[0] rows, 1 selected, 2 sel outside 8K, 3 outside 16K, 4 outside 32K, 5 union, 6 union out 16K, 7 union out 32K,
// 8 miss(out 16K, H=1), 9 miss(16K, H=8), 10 miss(16K, H=64), 11 miss(32K, H=8), 12 calls, 13 visible owned blocks,
// 14 miss(16K, never used)
__global__ void k_sel_win(const int* __restrict__ sel, const int* __restrict__ nsel, const int* __restrict__ pos0, int m,
                          int lbmax, Plan p, unsigned* __restrict__ stamp, unsigned* __restrict__ cid,
                          unsigned long long* __restrict__ c) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_id;
    __shared__ unsigned long long acc[15];
    if (threadIdx.x < 15) acc[threadIdx.x] = 0;
    if (threadIdx.x == 0) s_id = *cid + 1;
    __syncthreads();
    const unsigned id = s_id;
    for (int t = 0; t < m; t++) {
        const int ns = nsel[t];
        if (ns < 0) continue;
        const int pos = *pos0 + t;
        if (threadIdx.x == 0) { atomicAdd(&acc[0], 1ull); atomicAdd(&acc[1], (unsigned long long)ns);
                                atomicAdd(&acc[13], (unsigned long long)(owned_upto(p, pos) / IDX_R)); }
        for (int i = threadIdx.x; i < ns; i += blockDim.x) {
            const int b = sel[(size_t)t * lbmax + i], r = b * IDX_R;
            const int bp = (r / p.own) * p.period + p.own0 + r % p.own + IDX_R - 1;  // last position of the block
            const int age = pos - bp;
            if (age > 8192) atomicAdd(&acc[2], 1ull);
            if (age > 16384) atomicAdd(&acc[3], 1ull);
            if (age > 32768) atomicAdd(&acc[4], 1ull);
            const unsigned old = atomicMax(stamp + b, id);
            if (old < id) {
                atomicAdd(&acc[5], 1ull);
                if (age > 16384) {
                    atomicAdd(&acc[6], 1ull);
                    if (id - old > 1) atomicAdd(&acc[8], 1ull);
                    if (id - old > 8) atomicAdd(&acc[9], 1ull);
                    if (id - old > 64) atomicAdd(&acc[10], 1ull);
                    if (old == 0) atomicAdd(&acc[14], 1ull);
                }
                if (age > 32768) { atomicAdd(&acc[7], 1ull); if (id - old > 8) atomicAdd(&acc[11], 1ull); }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { *cid = id; acc[12] = 1; }
    __syncthreads();
    if (threadIdx.x < 15) atomicAdd(c + threadIdx.x, acc[threadIdx.x]);
}

