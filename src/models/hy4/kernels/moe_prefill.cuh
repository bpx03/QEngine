// ---------------------------------------------------------------- [hy4-v2] Fused Grouped Prefill W8A16 MoE Kernels
// Replaces the 512-expert serial loop (3,072 launches/layer) with 2 grouped Tensor Core launches/layer.
// Pure W8A16 (16-bit activations, FP32 accumulate, exact clamped SwiGLU + routing weight).
constexpr int PF_TILE_NT = 4;
constexpr int PF_TILE_ROWS = 8 * PF_TILE_NT;  // 32 rows per grouped prefill job

struct PfMoeJob {
    const char* slab;  // resolved VRAM (dpool or pfs_ring) or mapped host slab pointer
    int off;           // start index in c.rows / c.rwt / pf_act
    int cnt;           // rows in [1..PF_TILE_ROWS]
};

// Grid: dim3(inter_r / 8, n_jobs), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_pf_gu_q8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, const float* __restrict__ rwt,
    int inter_r, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ pf_act) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;

    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ int s_tok[PF_TILE_ROWS];
    __shared__ float s_wt[PF_TILE_ROWS];
    if (threadIdx.x < PF_TILE_ROWS) {
        const int i = threadIdx.x;
        s_tok[i] = (i < cnt) ? rows[off + i] : 0;
        s_wt[i] = (i < cnt) ? rwt[off + i] : 0.f;
    }
    __syncthreads();

    const uint4* qp = reinterpret_cast<const uint4*>(jb.slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(jb.slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    const bf16* xr[PF_TILE_NT];
    bool ok[PF_TILE_NT];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int ti = 8 * j + g;
        ok[j] = (ti < cnt);
        xr[j] = xl + (size_t)s_tok[ti] * K + 2 * t;
    }

    float acc[PF_TILE_NT][4];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        uint4 wv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) wv[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float s0 = __bfloat162float(sp[gi * 16 + g]);
        const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);

        float c[PF_TILE_NT][4];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;

#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
#pragma unroll
                for (int j = 0; j < PF_TILE_NT; j++) {
                    hy4_mma_f16(c[j], a, hy4_load_x2_f16(xr[j] + k0, ok[j]),
                                hy4_load_x2_f16(xr[j] + k0 + 8, ok[j]));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            acc[j][0] += c[j][0] * s0;
            acc[j][1] += c[j][1] * s0;
            acc[j][2] += c[j][2] * s1;
            acc[j][3] += c[j][3] * s1;
        }
    }

    __shared__ float red[NWARPS][PF_TILE_ROWS][8][2];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int col0 = 8 * j + 2 * t;
        const int col1 = col0 + 1;
        if (col0 < cnt) {
            red[warp][col0][g][0] = acc[j][0];
            red[warp][col0][g][1] = acc[j][2];
        }
        if (col1 < cnt) {
            red[warp][col1][g][0] = acc[j][1];
            red[warp][col1][g][1] = acc[j][3];
        }
    }
    __syncthreads();

    // All 4 warps participate in epilogue: warp w reduces tile j = w
    const int col0 = 8 * warp + 2 * t;
    const int col1 = col0 + 1;
    if (col0 < cnt) {
        float gv = red[0][col0][g][0] + red[1][col0][g][0] + red[2][col0][g][0] + red[3][col0][g][0];
        float uv = red[0][col0][g][1] + red[1][col0][g][1] + red[2][col0][g][1] + red[3][col0][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        pf_act[(size_t)(off + col0) * inter_r + r * 8 + g] = __float2bfloat16(s_wt[col0] * (siluf_(gv) * uv));
    }
    if (col1 < cnt) {
        float gv = red[0][col1][g][0] + red[1][col1][g][0] + red[2][col1][g][0] + red[3][col1][g][0];
        float uv = red[0][col1][g][1] + red[1][col1][g][1] + red[2][col1][g][1] + red[3][col1][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        pf_act[(size_t)(off + col1) * inter_r + r * 8 + g] = __float2bfloat16(s_wt[col1] * (siluf_(gv) * uv));
    }
}

// Grid: dim3(ELAT / 16, n_jobs), Block: NWARPS * 32.
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_pf_dn_q8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, int ng_rt, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ pf_act, float* __restrict__ aol) {
    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ int s_tok[PF_TILE_ROWS];
    if (threadIdx.x < PF_TILE_ROWS) {
        const int i = threadIdx.x;
        s_tok[i] = (i < cnt) ? rows[off + i] : 0;
    }
    __syncthreads();

    const uint4* qp = reinterpret_cast<const uint4*>(jb.slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(jb.slab + dn_s_off) + (size_t)r * ng * 16;

    const bf16* xr[PF_TILE_NT];
    bool ok[PF_TILE_NT];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int ti = 8 * j + g;
        ok[j] = (ti < cnt);
        xr[j] = pf_act + (size_t)(off + (ok[j] ? ti : 0)) * K + 2 * t;
    }

    float acc[PF_TILE_NT][4];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    auto do_group = [&](int gi) {
        uint4 wv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) wv[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float s0 = __bfloat162float(sp[gi * 16 + g]);
        const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);

        float c[PF_TILE_NT][4];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;

#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
#pragma unroll
                for (int j = 0; j < PF_TILE_NT; j++) {
                    hy4_mma_f16(c[j], a, hy4_load_x2_f16(xr[j] + k0, ok[j]),
                                hy4_load_x2_f16(xr[j] + k0 + 8, ok[j]));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            acc[j][0] += c[j][0] * s0;
            acc[j][1] += c[j][1] * s0;
            acc[j][2] += c[j][2] * s1;
            acc[j][3] += c[j][3] * s1;
        }
    };

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) do_group(gb + a2);
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) do_group(gi);
    }

    if constexpr (NWARPS == 1) {
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const int tok = s_tok[col0];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], acc[j][0]);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], acc[j][2]);
            }
            if (col1 < cnt) {
                const int tok = s_tok[col1];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], acc[j][1]);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], acc[j][3]);
            }
        }
    } else {
        __shared__ float red[NWARPS][PF_TILE_ROWS][8][2];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                red[warp][col0][g][0] = acc[j][0];
                red[warp][col0][g][1] = acc[j][2];
            }
            if (col1 < cnt) {
                red[warp][col1][g][0] = acc[j][1];
                red[warp][col1][g][1] = acc[j][3];
            }
        }
        __syncthreads();
        for (int j = warp; j < PF_TILE_NT; j += NWARPS) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col0][g][0]; s1 += red[w][col0][g][1]; }
                const int tok = s_tok[col0];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], s0);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], s1);
            }
            if (col1 < cnt) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col1][g][0]; s1 += red[w][col1][g][1]; }
                const int tok = s_tok[col1];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], s0);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], s1);
            }
        }
    }
}

inline void launch_hy4_pf_dn_q8_tp(
    int ng, int n_jobs, const PfMoeJob* jobs, const int* rows,
    size_t dn_q_off, size_t dn_s_off, const bf16* pf_act, float* aol, cudaStream_t st) {
    if (n_jobs <= 0) return;
    const dim3 grid(ELAT / 16, n_jobs);
    switch (ng) {
        case 1:  k_hy4_pf_dn_q8_tp<1, 1><<<grid, 32, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 2:  k_hy4_pf_dn_q8_tp<2, 2><<<grid, 64, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 3:  k_hy4_pf_dn_q8_tp<3, 3><<<grid, 96, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 4:  k_hy4_pf_dn_q8_tp<4, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 6:  k_hy4_pf_dn_q8_tp<6, 3><<<grid, 96, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 12: k_hy4_pf_dn_q8_tp<12, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        default: k_hy4_pf_dn_q8_tp<0, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
    }
}

// Vocab-parallel partial summary per row (24 bytes): lets rank 0 compute exact global argmax & NLL
// across all ranks without moving full [m][V] logits over PCIe.
struct VocabPart {
    float max_v;
    float sum_exp;
    float tgt_v;
    int best_id;
    int has_tgt;
    int pad;
};

__global__ void k_vocab_part(const float* __restrict__ logits, int vr, int v0,
                             const int* __restrict__ tgt, VocabPart* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float mx_s;
    const int row = blockIdx.x;
    const float* r = logits + (size_t)row * vr;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;

    float best = -INFINITY;
    int bid = v0;
    for (int j = t; j < vr; j += blockDim.x) {
        const float v = r[j];
        if (v > best || (v == best && (v0 + j) < bid)) {
            best = v;
            bid = v0 + j;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
        if (ov > best || (ov == best && oi < bid)) {
            best = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        bv[w] = best;
        bi[w] = bid;
    }
    __syncthreads();
    if (w == 0) {
        float wb = lane < nw ? bv[lane] : -INFINITY;
        int wi = lane < nw ? bi[lane] : (1 << 30);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wb, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wb || (ov == wb && oi < wi)) {
                wb = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            mx_s = wb;
            bi[0] = wi;
        }
    }
    __syncthreads();

    float sum_e = 0.f;
    if (tgt) {
        const float M_ = mx_s;
        for (int j = t; j < vr; j += blockDim.x) sum_e += expf(r[j] - M_);
        sum_e = warp_sum(sum_e);
        if (lane == 0) bv[w] = sum_e;
        __syncthreads();
        if (t == 0) {
            float se = 0.f;
            for (int k = 0; k < nw; k++) se += bv[k];
            sum_e = se;
        }
    }
    if (t == 0) {
        VocabPart vp{};
        vp.max_v = mx_s;
        vp.sum_exp = sum_e;
        vp.best_id = bi[0];
        vp.has_tgt = 0;
        vp.tgt_v = 0.f;
        if (tgt) {
            const int tg = tgt[row];
            if (tg >= v0 && tg < v0 + vr) {
                vp.has_tgt = 1;
                vp.tgt_v = r[tg - v0];
            }
        }
        out[row] = vp;
    }
}

