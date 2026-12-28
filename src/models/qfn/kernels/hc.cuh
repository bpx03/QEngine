// Flash-Next / Qwen4 kernels: hyper-connections (decode) and the stream inputs. Lines 123-1169 of flash_kernels.cuh before the R4 split.
// Holds: k_embed, MTP input (k_mtp_prep / k_mtp_comb), k_hc_*, steering (k_steer, k_capture, k_steer_dw), fused HC read (k_hcd*), k_hc_mid_dec, k_hcu, PLE layer 1 (k_ple_gate / k_ple_conv).
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_rope.cuh; not a standalone header.
// ------------------------------------------------------------------ embedding
// R[t][i * H + d] = embed[tok][d] for the 4 streams (embed: mapped host memory)
__global__ void k_embed(const bf16* __restrict__ emb, const int* __restrict__ tok, float* __restrict__ R) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    const bf16* e = emb_row(emb, tok[t]);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(e[d]);
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] = v;
    }
}

// ------------------------------------------------------------------ MTP input
// blockIdx.y == 0: en[t] = bf16(rms(embed[tok]) * (1 + we)); y = 1..4: hn[t * 4 + s] = bf16(rms(h[t][s]) * (1 + wh[s]))
static_assert(H % 256 == 0, "k_mtp_prep: 256 threads x H / 256 columns");
__global__ void k_mtp_prep(const bf16* __restrict__ emb, const int* __restrict__ tok, const float* __restrict__ h,
                           const bf16* __restrict__ we, const bf16* __restrict__ wh, bf16* __restrict__ en,
                           bf16* __restrict__ hn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int t = blockIdx.x, y = blockIdx.y;
    float v[H / 256];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        v[j] = y == 0 ? __bfloat162float(emb_row(emb, tok[t])[d]) : h[(size_t)t * RW + (y - 1) * H + d];
        ss += v[j] * v[j];
    }
    ss = block_sum<256>(ss, sh);
    const float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        if (y == 0) en[(size_t)t * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(we[d])));
        else hn[((size_t)t * HC + y - 1) * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(wh[(y - 1) * H + d])));
    }
}
// R[t][s] = fc_embedding(en[t]) + fc_hidden(hn[t][s])
__global__ void k_mtp_comb(const float* __restrict__ fe, const float* __restrict__ fh, float* __restrict__ R) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x)
#pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t)t * RW + s * H + d] = fe[(size_t)t * H + d] + fh[((size_t)t * HC + s) * H + d];
}

// ------------------------------------------------------------------ hyper-connections
// hn[t][i][d] = bf16(R * rsqrt(mean_i(R^2) + eps) * (1 + w)), grid (HC, m), 256 threads
__global__ void k_hc_norm(const float* __restrict__ R, const bf16* __restrict__ w, bf16* __restrict__ hn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int i = blockIdx.x, t = blockIdx.y;
    const float* r = R + (size_t)t * RW + i * H;
    float ss = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) ss += r[d] * r[d];
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss / H + EPS);
    for (int d = threadIdx.x; d < H; d += 256)
        hn[(size_t)t * RW + i * H + d] = __float2bfloat16(r[d] * inv * (1.f + __bfloat162float(w[i * H + d])));
}
// zb = bf16(silu(z / HC)) (320 columns, zero pad to 384), inj = 2 sigmoid(z[320 + i] / HC)
__global__ void k_hc_mid(const float* __restrict__ z, bf16* __restrict__ zb, float* __restrict__ inj, int m) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < HCU_K; j += blockDim.x)
        zb[(size_t)t * HCU_K + j] = __float2bfloat16(j < LOWRANK ? silu(z[(size_t)t * HCD_ROWS + j] / HC) : 0.f);
    if (threadIdx.x < HC) inj[t * HC + threadIdx.x] = 2.f * sigm(z[(size_t)t * HCD_ROWS + LOWRANK + threadIdx.x] / HC);
}
// x[t][d] = mean_i(sigmoid(g[t][i][d]) * hn[t][i][d]) -> bf16 x and XH xh (row stride H)
__global__ void k_hc_mix(const float* __restrict__ g, const bf16* __restrict__ hn, bf16* __restrict__ x,
                         __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++)
            s += sigm(g[(size_t)t * RW + i * H + d]) * __bfloat162float(hn[(size_t)t * RW + i * H + d]);
        s *= 1.f / HC;
        x[(size_t)t * H + d] = __float2bfloat16(s);
        if (xh) store_xh(xh + (size_t)t * H, d, s);
    }
}
// R[t][i][d] += inj[t][i] * y[t][d]; y is zeroed after use (the next all-reduce adds into it)
__global__ void k_hc_write(float* __restrict__ R, const float* __restrict__ inj, float* __restrict__ y) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = y[(size_t)t * H + d];
        y[(size_t)t * H + d] = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] += inj[t * HC + i] * v;
    }
}

// Activation steering (QE_STEER / QE_STEER_DIR) at a layer output, the point llama.cpp names "l_last" (the residual
// after the FFN hyper-connection combine), on each of the HC streams. Loaded vectors share one buffer
// w[vec][mode][layer][H] (strength folded in: add alpha v, project sqrt(alpha) unit v); every row picks
// {vector, mode, lo, hi} and the scale of its slot (sl[slot * 4], vector < 0: off) - per slot in batched steps (rslot),
// the bound slot's copy (index 0) otherwise. These live at fixed addresses: changing them changes no graph.
// add: R_i += scale w; project: R_i -= scale (R_i . w) w. dw[vec][mode][layer][stream][HCD_ROWS]: the next HC read's
// fused down weights applied to w (computed by the decode down kernel itself at load), the correction of the fused path.
// the row's w index (vector * 2 + mode, or -1) with its scale and mode
__device__ __forceinline__ int steer_row(const SteerArg& a, int t, float& sc, int& mode) {
    if (a.li < 0) return -1;
    const int slot = a.rslot ? a.rslot[t] : 0;
    const int* q = a.sl + slot * 4;
    const int v = q[0];
    if (v < 0 || a.li < q[2] || a.li > q[3]) return -1;
    sc = a.sc[slot];
    mode = q[1];
    return v * 2 + mode;
}
// Separate steering kernel (layer 0 / 47 outputs, prefill, unfused HC paths): one block per row; an unsteered row
// exits before touching memory. y != nullptr: the layer's residual update is still pending (R += inj * y): applied
// here first (the same fma as k_hc_write) and y cleared for the row (the next HC read then adds inj * 0, exact).
constexpr int STEER_T = 512, STEER_PT = H / STEER_T;
static_assert(H % STEER_T == 0, "steer: H / 512");
__global__ void __launch_bounds__(STEER_T) k_steer(float* __restrict__ R, const float* __restrict__ inj, float* __restrict__ y,
                                                   SteerArg a) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, tid = threadIdx.x;
    float sc = 0.f;
    int mode = 0;
    const int vi = steer_row(a, t, sc, mode);
    if (vi < 0) return;
    const float* w = a.w + ((size_t)vi * LAYERS + a.li) * H;
    float* rr = R + (size_t)t * RW;
    float io[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) io[i] = y ? inj[t * HC + i] : 0.f;
    float v[HC][STEER_PT], wv[STEER_PT];
#pragma unroll
    for (int j = 0; j < STEER_PT; j++) {
        const int d = tid + j * STEER_T;
        wv[j] = w[d];
        float yv = 0.f;
        if (y) { yv = y[(size_t)t * H + d]; y[(size_t)t * H + d] = 0.f; }
#pragma unroll
        for (int i = 0; i < HC; i++) {
            float x = rr[i * H + d];
            if (y) x += io[i] * yv;
            v[i][j] = x;
        }
    }
    float c[HC];
    if (mode == 1) {  // project
        __shared__ float red[STEER_T / 32][HC];
        __shared__ float dot[HC];
#pragma unroll
        for (int i = 0; i < HC; i++) {
            float q = 0.f;
#pragma unroll
            for (int j = 0; j < STEER_PT; j++) q += v[i][j] * wv[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if ((tid & 31) == 0) red[tid >> 5][i] = q;
        }
        __syncthreads();
        if (tid < HC) {
            float s2 = 0.f;
            for (int k = 0; k < STEER_T / 32; k++) s2 += red[k][tid];
            dot[tid] = s2;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < HC; i++) c[i] = -sc * dot[i];
    } else {
#pragma unroll
        for (int i = 0; i < HC; i++) c[i] = sc;
    }
#pragma unroll
    for (int j = 0; j < STEER_PT; j++)
#pragma unroll
        for (int i = 0; i < HC; i++) rr[i * H + tid + j * STEER_T] = v[i][j] + c[i] * wv[j];
}
// ------------------------------------------------------------------ fused hyper-connection read
// int8 pair -> fp16x2 (exact integers), as gemv.cu
__device__ __forceinline__ uint32_t s8x2_f16(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void a_from_w8(uint32_t lo, uint32_t hi, uint32_t a[4]) {
    a[0] = s8x2_f16(__byte_perm(lo, 0, 0x4140));
    a[1] = s8x2_f16(__byte_perm(lo, 0, 0x4342));
    a[2] = s8x2_f16(__byte_perm(hi, 0, 0x4140));
    a[3] = s8x2_f16(__byte_perm(hi, 0, 0x4342));
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
// Down part: u[t][i][j] = sum_d D'[j][i, d] R[t][i, d] per stream i (D' = D (1 + w_norm) folded, W8 layout over
// K = 10240, rows 0..319 down, 320..323 inject, pad to 336), raw residual (the norm is a per-stream scalar applied
// later); blocks of tile 0 also write ss[t][i] = sum_d R^2. grid (21 tiles, 4 streams), 8 warps split the 20 groups.
template <int NT>
__global__ void __launch_bounds__(256) k_hcd(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                             float* __restrict__ u, float* __restrict__ ss, int m,
                                             const float* __restrict__ y = nullptr, const float* __restrict__ injp = nullptr,
                                             float* __restrict__ Rn = nullptr) { QE_IDLE_PROBE_SITE;
    // y != nullptr: the residual update of the previous block is fused in: x = R + inj[br] * y, and the blocks of
    // tile 0 write the updated stream to Rn (ping-pong buffer) and its sums of squares
    const int r = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;   // 80 groups over the 4 streams
    const int gb = br * (H / 128) + warp * (H / 128) / 8, ge = br * (H / 128) + (warp + 1) * (H / 128) / 8;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    bool act[NT];
    const float* xr[NT];
    const float* yr[NT];
    float ij[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        act[j] = 8 * j + g < m;
        const int tok = act[j] ? 8 * j + g : 0;
        xr[j] = R + (size_t)tok * RW + 2 * t4;
        yr[j] = y ? y + (size_t)tok * H + 2 * t4 - br * H : nullptr;
        ij[j] = y ? injp[tok * HC + br] : 0.f;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    uint4 w[3][4];
#pragma unroll
    for (int a = 0; a < 3; a++)
        if (gb + a < ge)
#pragma unroll
            for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gb + a) * 4 + i) * 32);
#pragma unroll
    for (int a = 0; a < 3; a++) {
        const int gi = gb + a;
        if (gi >= ge) break;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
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
                    float2 x0 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0) : make_float2(0.f, 0.f);
                    float2 x1 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0 + 8) : make_float2(0.f, 0.f);
                    if (y && act[j]) {
                        const float2 y0 = *reinterpret_cast<const float2*>(yr[j] + k0), y1 = *reinterpret_cast<const float2*>(yr[j] + k0 + 8);
                        x0.x += ij[j] * y0.x; x0.y += ij[j] * y0.y; x1.x += ij[j] * y1.x; x1.y += ij[j] * y1.y;
                    }
                    mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    __shared__ float red[8][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    if (r == 0) {  // sum of squares of stream br, all rows at once (one reduction)
        __shared__ float red3[8][8 * NT];
        float q2[8 * NT];
#pragma unroll
        for (int t = 0; t < 8 * NT; t++) q2[t] = 0.f;
        for (int d = threadIdx.x; d < H; d += 256)
#pragma unroll
            for (int t = 0; t < 8 * NT; t++)
                if (t < m) {
                    float v = R[(size_t)t * RW + br * H + d];
                    if (y) {
                        v += injp[t * HC + br] * y[(size_t)t * H + d];
                        Rn[(size_t)t * RW + br * H + d] = v;
                    }
                    q2[t] += v * v;
                }
#pragma unroll
        for (int t = 0; t < 8 * NT; t++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q2[t] += __shfl_xor_sync(0xffffffffu, q2[t], o);
            if (lane == 0) red3[warp][t] = q2[t];
        }
        __syncthreads();
        if (threadIdx.x < m) {
            float a = 0.f;
            for (int w2 = 0; w2 < 8; w2++) a += red3[w2][threadIdx.x];
            ss[threadIdx.x * HC + br] = a;
        }
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < 8; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        float* ub = u + br * HCD_ROWS;
        if (n0 < m) { ub[(size_t)n0 * HC * HCD_ROWS + row0 + g] = acc[j][0]; ub[(size_t)n0 * HC * HCD_ROWS + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { ub[(size_t)n1 * HC * HCD_ROWS + row0 + g] = acc[j][1]; ub[(size_t)n1 * HC * HCD_ROWS + row0 + g + 8] = acc[j][3]; }
    }
}
// [q35-idle] waits on flags / counters in the decode exchange and segment chains: __nanosleep costs >= 1,024 ns on
// sm_86 whatever its argument (H1), so a set flag is seen up to 1 us late. g_wsleep = 0 (FLASH_WAIT_SLEEP=0, the
// Qwen4 default) spins on the load instead; 1 keeps the sleep (QFN default).
static __device__ int g_wsleep = 1;
__device__ __forceinline__ void qe_wsleep(unsigned ns) { if (g_wsleep) __nanosleep(ns); }
// [q35-elc] (no launch since FLASH_ELC was removed 2026-12-16; the ELC template branches stay so the default instances keep their SASS) early-launch chain: a consumer kernel launched next to its producer (graph side branch) does its
// independent prologue, then waits here for the producer's blocks (spin on ld.acquire, no nanosleep: H1 >= 1 us per
// sleep). c = {done, ack}: the consumer block that acks last resets both for the slot's next use. The producer
// signals with elc_signal after its last global store. Every block of both grids fits on the card at once (sizes
// checked at the launch site), so a spinning consumer never keeps a producer block from running.
__device__ __forceinline__ void elc_signal(unsigned* c) {
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(c) : "memory");
}
__device__ __forceinline__ void elc_wait(unsigned* c, unsigned need, unsigned nblk) {
    if (threadIdx.x == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory"); } while (v < need);
        if (atomicAdd(c + 1, 1u) == nblk - 1) { c[0] = 0u; c[1] = 0u; }
    }
    __syncthreads();
}
// Decode HC down split by groups (no wave tail): one warp per (16-row tile r, 128-k group gi), blocks of 4 warps,
// grid (21 tiles, 20). Partial u of the group -> P[t][stream][group in stream][HCD_ROWS] (summed in a fixed order by
// k_hc_mid_dec: deterministic, no atomics). Same per-group arithmetic as k_hcd.
constexpr int HCD_GPS = H / 128;  // 128-k groups per stream (QFN 20)
// GPW groups per warp (partials per stream: HCD_GPS / GPW); y != nullptr: the pending residual update is applied on
// the fly (x = R + inj[stream] * y; k_hc_mid_dec writes the updated R)
constexpr int HCD_GPW = 2, HCD_NP = HCD_GPS / HCD_GPW;
template <int NT, bool ELC = false>
// [qfn-lb-sweep] min blocks 1 here (NT = 1 only: NT >= 2 would take 246-254 registers, two waves, review L2) and on k_hcu:
// same code, a faster ptxas schedule (c=1 trace: 6.72 -> 6.37 us,
// k_hcu 4.67 -> 4.54 us; bit-identical). The same bound on k_hc_mid_dec was slower (5.02 -> 5.66 us), k_route_f / k_dn_rec_d level
__global__ void __launch_bounds__(128, NT == 1 ? 1 : 0) k_hcd_s(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                               float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                               const float* __restrict__ injp = nullptr, unsigned* elc_done = nullptr) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.y * 4 + warp, gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    const bf16* sp = s + (size_t)r * groups * 16;
    float ij[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { const int tok = 8 * j + g; ij[j] = y && tok < m ? injp[tok * HC + br] : 0.f; }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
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
                    const int tok = 8 * j + g;
                    const bool act = tok < m;
                    const float* xr = R + (size_t)(act ? tok : 0) * RW + 2 * t4;
                    float2 x0 = act ? *reinterpret_cast<const float2*>(xr + k0) : make_float2(0.f, 0.f);
                    float2 x1 = act ? *reinterpret_cast<const float2*>(xr + k0 + 8) : make_float2(0.f, 0.f);
                    if (y && act) {
                        const float* yr = y + (size_t)tok * H + 2 * t4 - br * H;
                        const float2 y0 = *reinterpret_cast<const float2*>(yr + k0), y1 = *reinterpret_cast<const float2*>(yr + k0 + 8);
                        x0.x += ij[j] * y0.x; x0.y += ij[j] * y0.y; x1.x += ij[j] * y1.x; x1.y += ij[j] * y1.y;
                    }
                    mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
    if (ELC && elc_done) elc_signal(elc_done);
}
#ifdef QE_Q35
// The first 68 blocks produce compact HC down sums. The last four update the
// alternate residual buffer and compute norms using k_hc_mid_dec's reduction.
template<bool Pending>
__global__ void __launch_bounds__(512, 2) k_hc_joined_down(const uint4* __restrict__ q, const bf16* __restrict__ s,
        const float* __restrict__ R, float* __restrict__ dst, const float* __restrict__ y,
        const float* __restrict__ inj, float* __restrict__ rinv, float* __restrict__ sums) { QE_IDLE_PROBE_SITE;
    static_assert(H == 2048 && HC == 4 && HCD_GPS == 16 && HCD_NP == 8, "joined HC shape");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (blockIdx.x >= HC * (HCD_ROWS / 16)) {
        const int br = blockIdx.x - HC * (HCD_ROWS / 16);
        const float f = Pending ? inj[br] : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < H / 512; ++j) {
            const int d = tid + j * 512, off = br * H + d;
            const float v = Pending ? R[off] + f * y[d] : R[off];
            dst[off] = v;
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        __shared__ float red[16];
        if (!lane) red[warp] = ss;
        __syncthreads();
        if (!tid) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += red[i];
            rinv[br] = rsqrtf(a / H + EPS);
        }
        return;
    }
    const int r = blockIdx.x % (HCD_ROWS / 16), br = blockIdx.x / (HCD_ROWS / 16);
    const int g = lane >> 2, t4 = lane & 3, pair = warp & 7, half = warp >> 3;
    const int gi = br * HCD_GPS + pair * 2 + half;
    const uint4* qp = q + (size_t)r * (RW >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * (RW >> 7) * 16;
    const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
    float c[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w = __ldg(qp + (gi * 4 + i) * 32);
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = gi * 128 + (i * 2 + h) * 16;
            uint32_t aa[4];
            a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
            float2 x0 = make_float2(0.f, 0.f), x1 = make_float2(0.f, 0.f);
            if (!g) {
                x0 = *reinterpret_cast<const float2*>(R + k + 2 * t4);
                x1 = *reinterpret_cast<const float2*>(R + k + 8 + 2 * t4);
                if constexpr (Pending) {
                    const float2 y0 = *reinterpret_cast<const float2*>(y + (k - br * H + 2 * t4));
                    const float2 y1 = *reinterpret_cast<const float2*>(y + (k - br * H + 8 + 2 * t4));
                    x0.x += inj[br] * y0.x; x0.y += inj[br] * y0.y;
                    x1.x += inj[br] * y1.x; x1.y += inj[br] * y1.y;
                }
            }
            mma16(c, aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
        }
    }
    __shared__ float first[8][16];
    __shared__ float2 second[8][16];
    if (!t4) {
        if (!half) {
            first[pair][g] = __fmaf_rn(c[0], sg, 0.f);
            first[pair][g + 8] = __fmaf_rn(c[2], sg8, 0.f);
        } else {
            second[pair][g] = make_float2(c[0], sg);
            second[pair][g + 8] = make_float2(c[2], sg8);
        }
    }
    __syncthreads();
    if (tid < 16) {
        float u = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 v = second[i][tid];
            u += __fmaf_rn(v.x, v.y, first[i][tid]);
        }
        sums[br * HCD_ROWS + r * 16 + tid] = u;
    }
}

static __device__ __forceinline__ float hc_joined_z(const float* p, const float* ri, int d) {
    float z = 0.f;
#pragma unroll
    for (int br = 0; br < HC; ++br) z = __fmaf_rn(p[br * HCD_ROWS + d], ri[br], z);
    return z;
}

// Each warp computes the hidden pairs it needs and produces four output columns.
__global__ void __launch_bounds__(128) k_hcu_joined(const uint4* __restrict__ q, const __half* __restrict__ scales,
        const bf16* __restrict__ norm, const float* __restrict__ R, const float* __restrict__ p,
        const float* __restrict__ ri, bf16* __restrict__ x, __half* __restrict__ xh,
        float* y, float* inj, __half* packed) { QE_IDLE_PROBE_SITE;
    const int tile = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane & 3, g = lane >> 2, br = g & 3, d0 = tile * 4 + (g >> 2);
    __shared__ float4 result[4][8];
    float rv[2] = {}, nv[2] = {};
    if (!warp) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            rv[j] = R[br * H + d0 + 2 * j];
            nv[j] = 1.f + __bfloat162float(norm[br * H + d0 + 2 * j]);
        }
    }
    uint4 w[2];
    const float s0 = __half2float(scales[tile * 64 + warp * 16 + g]);
    const float s8 = __half2float(scales[tile * 64 + warp * 16 + g + 8]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4* src = q + tile * 256 + warp * 64 + i * 32 + lane;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "l"(src));
    }
    const int col = warp * 64 + lane * 2;
    const float z0 = hc_joined_z(p, ri, col) / HC, z1 = hc_joined_z(p, ri, col + 1) / HC;
    const __half2 h2 = __floats2half2_rn(silu(z0), silu(z1));
    const unsigned h = *reinterpret_cast<const unsigned*>(&h2);
    float c[4] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned u[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) u[l] = i || l ? __shfl_down_sync(0xffffffffu, h, i * 16 + l * 4) : h;
        uint32_t aa[4];
        a_from_w8(w[i].x, w[i].y, aa);
        mma16(c, aa, u[0], u[1]);
        a_from_w8(w[i].z, w[i].w, aa);
        mma16(c, aa, u[2], u[3]);
    }
    if (!t) result[warp][g] = make_float4(c[0], c[2], s0, s8);
    if (!blockIdx.x && threadIdx.x < HC) inj[threadIdx.x] = 2.f * sigm(hc_joined_z(p, ri, LOWRANK + threadIdx.x) / HC);
    if (!blockIdx.x)
        for (int d = threadIdx.x; d < H; d += blockDim.x) y[d] = 0.f;
    __syncthreads();
    if (warp || t) return;
    float acc[2] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = result[j][g];
        acc[0] = __fmaf_rn(v.x, v.z, acc[0]);
        acc[1] = __fmaf_rn(v.y, v.w, acc[1]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float v = sigm(acc[j]) * rv[j] * ri[br] * nv[j];
        v += __shfl_xor_sync(0x11111111u, v, 4);
        v += __shfl_xor_sync(0x11111111u, v, 8);
        if (!br) {
            const int d = d0 + 2 * j;
            const float value = v * (1.f / HC);
            const bf16 b = __float2bfloat16(value);
            x[d] = b;
            if (xh) store_xh(xh, d, value);
            if (packed) {
                const int off = (d / 32) * 256 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + (d & 1);
                packed[off] = __float2half_rn(__bfloat162float(b));
            }
        }
    }
}
#endif

// k_hcd_s for batched steps (m > 8): block = (group pair wi, 7 of the 21 row tiles), one warp per tile. The pair's
// 256 inputs of every row (R + inj * y, fp16) are staged in shared memory once per block instead of being loaded and
// converted by each of the 21 tile warps. Per-warp arithmetic and outputs as k_hcd_s (bit-identical).
#ifdef HC_PROF  // bench/hc_bench.cu: per-block phase timestamps
__device__ unsigned long long g_hcprof[4096][4];
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define HCPROF(i) do { if (threadIdx.x == 0) g_hcprof[blockIdx.y * gridDim.x + blockIdx.x][i] = gtimer(); } while (0)
#else
#define HCPROF(i) do {} while (0)
#endif
constexpr int HCDX_TW = 7, HCDX_LD = 2 * 128 + 8;  // tiles per block (21 = 3 x 7), padded row (halves)
template <int NT>
__global__ void __launch_bounds__(32 * HCDX_TW, 2) k_hcd_x(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                        float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                                        const float* __restrict__ injp = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) __half xs[8 * NT][HCDX_LD];
    HCPROF(0);
    const int wi = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr bool kTail = (HCD_ROWS / 16) % HCDX_TW != 0;
    const int rt = blockIdx.y * HCDX_TW + warp;
    const bool tile_ok = !kTail || rt < HCD_ROWS / 16;
    const int r = tile_ok ? rt : 0;
    const int gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    // staging in XC-iteration chunks: every load of a chunk is issued before its first use (2 round trips instead of
    // ~18 dependent ones) with registers left for 2 blocks per SM; same values and arithmetic as one load-convert loop
    constexpr int XN = 8 * NT * 128, XIT = (XN + 32 * HCDX_TW - 1) / (32 * HCDX_TW), XC = (XIT + 1) / 2;
    const bf16* sp = s + (size_t)r * groups * 16;
    float sgv[HCD_GPW], sg8v[HCD_GPW];  // scales with the weights (not after the barrier)
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) { sgv[a] = __bfloat162float(sp[(gi0 + a) * 16 + g]); sg8v[a] = __bfloat162float(sp[(gi0 + a) * 16 + g + 8]); }
#pragma unroll
    for (int c0 = 0; c0 < XIT; c0 += XC) {
        float2 xv[XC], yv[XC];
        float ijv[XC];
#pragma unroll
        for (int u = 0; u < XC; u++) {  // pairs of columns
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            xv[u] = make_float2(0.f, 0.f);
            yv[u] = make_float2(0.f, 0.f);
            ijv[u] = 0.f;
            if (c0 + u < XIT && idx < XN && tok < m) {
                const int k = gi0 * 128 + kk;
                xv[u] = *reinterpret_cast<const float2*>(R + (size_t)tok * RW + k);
                if (y) {
                    ijv[u] = injp[tok * HC + br];
                    yv[u] = *reinterpret_cast<const float2*>(y + (size_t)tok * H + k - br * H);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < XC; u++) {
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            if (c0 + u >= XIT || idx >= XN) break;
            float2 v = xv[u];
            if (y && tok < m) { v.x += ijv[u] * yv[u].x; v.y += ijv[u] * yv[u].y; }
            *reinterpret_cast<uint32_t*>(&xs[tok][kk]) = f2h2(v.x, v.y);
        }
    }
    __syncthreads();
    HCPROF(1);
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = sgv[a], sg8 = sg8v[a];
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = a * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m && tile_ok) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m && tile_ok) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
#ifdef HC_PROF
    __syncthreads();
#endif
    HCPROF(2);
}
// per row: u = the 20 group partials summed in order, ss = sum of squares of each stream, rinv, h = silu(z / 4) (fp16),
// inj (as k_hc_mid_pf). grid m, 512 threads.
static_assert(H % 512 == 0, "k_hc_mid_dec: 512-column passes without a tail");
template <bool ELC = false>
__global__ void __launch_bounds__(512) k_hc_mid_dec(const float* __restrict__ P, float* __restrict__ R,
                                                    __half* __restrict__ hh, float* __restrict__ rinv, float* __restrict__ inj,
                                                    const float* __restrict__ y = nullptr, const float* __restrict__ injo = nullptr,
                                                    SteerArg sa = SteerArg(), unsigned* elc_c = nullptr, unsigned elc_need = 0,
                                                    unsigned* elc_done = nullptr) { QE_IDLE_PROBE_SITE;
    // y != nullptr: R += inj_old * y here (k_hcd_s used the same values); inj is overwritten only after the barrier
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[16][HC];
    __shared__ float ri[HC];
    __shared__ float sdot[HC];
    float q2[HC] = {0.f, 0.f, 0.f, 0.f};
    float* rr = R + (size_t)t * RW;
    // [q35-hcld] the down kernel's partials are complete at entry (plain path): loaded first, summed in the same order
    float pv[HC][HCD_NP];
    if (!ELC && tid < LOWRANK + HC)
#pragma unroll
        for (int i = 0; i < HC; i++)
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) pv[i][gq] = P[((size_t)t * HC + i) * HCD_NP * HCD_ROWS + tid + (size_t)gq * HCD_ROWS];
    float io[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) io[i] = y ? injo[t * HC + i] : 0.f;
    // steering of the previous layer's output fused in (SteerArg): R' = R + c_i w per stream, the down sums of the
    // unsteered R (k_hcd_s) corrected by c_i dw_i (linear in R); c_i = scale (add) or -scale (R_i . w) (project)
    float ssc = 0.f;
    int mode = 0;
    const int svi = steer_row(sa, t, ssc, mode);
    float cst[HC] = {0.f, 0.f, 0.f, 0.f};
    // [q35-elc] elc_c: launched next to k_hcd_s, which reads R + inj * y: R is written only after k_hcd_s is done
    // (the row loads, the update, the sums of squares and rinv run before; same values and order)
    float vk[HC][H / 512];
    if (svi >= 0) {
        if (ELC) elc_wait(elc_c, elc_need, gridDim.x);
        const float* w = sa.w + ((size_t)svi * LAYERS + sa.li) * H;
        float v[HC][H / 512], wv[H / 512];
#pragma unroll
        for (int j = 0; j < H / 512; j++) {
            const int d = tid + j * 512;
            wv[j] = w[d];
            const float yv = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float x = rr[i * H + d];
                if (y) x += io[i] * yv;
                v[i][j] = x;
            }
        }
        if (mode == 1) {
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float q = 0.f;
#pragma unroll
                for (int j = 0; j < H / 512; j++) q += v[i][j] * wv[j];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
                if (lane == 0) red[warp][i] = q;
            }
            __syncthreads();
            if (tid < HC) {
                float a = 0.f;
                for (int w2 = 0; w2 < 16; w2++) a += red[w2][tid];
                sdot[tid] = a;
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < HC; i++) cst[i] = -ssc * sdot[i];
        } else {
#pragma unroll
            for (int i = 0; i < HC; i++) cst[i] = ssc;
        }
#pragma unroll
        for (int j = 0; j < H / 512; j++)
#pragma unroll
            for (int i = 0; i < HC; i++) {
                const float x = v[i][j] + cst[i] * wv[j];
                rr[i * H + tid + j * 512] = x;
                q2[i] += x * x;
            }
    } else {
        // every load of the row first (5 x (4 + 1) independent loads per thread), then the update and the sums in the
        // former order (bit-identical): the rolled loop waited one load round trip per 512 columns
        float v[HC][H / 512], yv[H / 512];
#pragma unroll
        for (int j = 0; j < H / 512; j++) {
            const int d = tid + j * 512;
            yv[j] = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) v[i][j] = rr[i * H + d];
        }
#pragma unroll
        for (int j = 0; j < H / 512; j++)
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float x = v[i][j];
                if (y) {
                    x += io[i] * yv[j];
                    if (ELC) vk[i][j] = x;
                    else rr[i * H + tid + j * 512] = x;
                }
                q2[i] += x * x;
            }
    }
#pragma unroll
    for (int i = 0; i < HC; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2[i] += __shfl_xor_sync(0xffffffffu, q2[i], o);
        if (lane == 0) red[warp][i] = q2[i];
    }
    __syncthreads();
    if (tid < HC) {
        float a = 0.f;
        for (int w2 = 0; w2 < 16; w2++) a += red[w2][tid];
        ri[tid] = rsqrtf(a / H + EPS);
        rinv[t * HC + tid] = ri[tid];
    }
    __syncthreads();
    if (ELC && svi < 0) {
        elc_wait(elc_c, elc_need, gridDim.x);
        if (y)
#pragma unroll
            for (int j = 0; j < H / 512; j++)
#pragma unroll
                for (int i = 0; i < HC; i++) rr[i * H + tid + j * 512] = vk[i][j];
    }
    if (tid < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) {
            const float* pb = P + ((size_t)t * HC + i) * HCD_NP * HCD_ROWS + tid;
            float u = 0.f;
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) u += ELC ? __ldcg(pb + (size_t)gq * HCD_ROWS) : pv[i][gq];
            if (svi >= 0) u += cst[i] * sa.dw[(((size_t)svi * LAYERS + sa.li) * HC + i) * HCD_ROWS + tid];
            z += u * ri[i];
        }
        if (tid < LOWRANK) hh[(size_t)t * LOWRANK + tid] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + tid - LOWRANK] = 2.f * sigm(z / HC);
    }
    if (ELC && elc_done) elc_signal(elc_done);
}
// activation capture (make_vector, qe_capture): acc[d] += sum over rows t >= skip of the layer-output residual's
// stream mean (R + inj * y when the update is pending)
__global__ void k_capture(const float* __restrict__ R, const float* __restrict__ inj, const float* __restrict__ y, int m, int skip,
                          float* __restrict__ acc) { QE_IDLE_PROBE_SITE;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float s = 0.f;
    for (int t = skip; t < m; t++) {
        const float yv = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) s += R[(size_t)t * RW + i * H + d] + (y ? inj[t * HC + i] * yv : 0.f);
    }
    acc[d] += s * (1.f / HC);
}
// dw of one (vector, layer): sum of the down kernel's group partials of row s, stream s (the order of k_hc_mid_dec)
__global__ void k_steer_dw(const float* __restrict__ P, float* __restrict__ dw) { QE_IDLE_PROBE_SITE;
    const int s = blockIdx.x, r = threadIdx.x;
    if (r >= HCD_ROWS) return;
    const float* pb = P + ((size_t)s * HC + s) * HCD_NP * HCD_ROWS + r;
    float u = 0.f;
    for (int gq = 0; gq < HCD_NP; gq++) u += pb[(size_t)gq * HCD_ROWS];
    dw[s * HCD_ROWS + r] = u;
}

// Up part + mix. Prologue (every block): z_j = sum_i u[t][i][j] * rinv_i, h = silu(z / 4) (fp16, smem); block 0
// writes inj = 2 sigmoid(z[320 + i] / 4). U rows are permuted so a 16-row tile = 4 hidden dims x 4 streams
// (row dd * 4 + i of tile T <-> U row i * 2560 + 4T + dd), INT8 with g64 scales; one warp per tile, K = 320.
// x[t][d] = mean_i sigmoid(U h)[i, d] * R[t][i, d] * rinv_i * (1 + w[i, d]) -> bf16 x and XH xh.
constexpr int HCU_TILES = RW / 16, HCU_KS = LOWRANK / 16, HCU_G = LOWRANK / 64;
// [qfn-tailpf] at a kernel's end: this block's slice of [pf, pf + pfb) into L2 (the next dense op's weights, known when the
// step is built), so the next kernel's first loads hit L2 instead of starting a DRAM round trip after the boundary
__device__ __forceinline__ void tail_prefetch_l2(const char* pf, size_t pfb) {
    if (!pf) return;
    const unsigned nb = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned nt = blockDim.x * blockDim.y, t = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t sl = (pfb + nb - 1) / nb, b0 = sl * b, b1 = min(pfb, b0 + sl);
    for (size_t o = b0 + (size_t)t * 128; o < b1; o += (size_t)nt * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
}
template <int NT, bool ELC = false>
__global__ void __launch_bounds__(256, 1) k_hcu(const uint4* __restrict__ q, const __half* __restrict__ s, const float* __restrict__ u,
                                             const float* __restrict__ ss, const float* __restrict__ R, const bf16* __restrict__ nw,
                                             float* __restrict__ inj, bf16* __restrict__ x, __half* __restrict__ xh, int m,
                                             float* __restrict__ yzero = nullptr, const __half* __restrict__ hhg = nullptr,
                                             const float* __restrict__ rinvg = nullptr, const char* __restrict__ pf = nullptr,
                                             size_t pfb = 0, unsigned* elc_c = nullptr, unsigned elc_need = 0) { QE_IDLE_PROBE_SITE;
    // [q35-elc] elc_c: launched next to k_hcd_s / k_hc_mid_dec: the weights are loaded first, then the wait for the mid
    // kernel (R, h, rinv are its outputs; y is still read by the down / mid kernels: cleared after the wait)
    if (yzero && !ELC) {  // the fused residual update consumed y: clear it for the next all-reduce (spread over the blocks)
        if (m > 8) {
            for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < m * H; i += gridDim.x * 256 * 4)
                *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        } else if (blockIdx.x == gridDim.x - 1)
            for (int i = threadIdx.x; i < m * H; i += 256) yzero[i] = 0.f;
    }
    HCPROF(0);
    __shared__ __align__(16) __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    uint4 w[HCU_KS / 2];  // weights first: their DRAM latency overlaps the prologue
    float rr[NT][4];      // the epilogue's R values, loaded with the weights (same values, read before any write of R)
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
    }
    if (ELC) {
        elc_wait(elc_c, elc_need, gridDim.x);
        if (yzero) {
            if (m > 8) {
                for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < m * H; i += gridDim.x * 256 * 4)
                    *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
            } else if (blockIdx.x == gridDim.x - 1)
                for (int i = threadIdx.x; i < m * H; i += 256) yzero[i] = 0.f;
        }
    }
    if (T < HCU_TILES) {
        const int g0 = lane >> 2, t40 = lane & 3, i0 = g0 & 3;
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g0 >> 2), tok = 8 * j + 2 * t40 + (e & 1);
                rr[j][e] = tok < m ? (ELC ? __ldcg(R + (size_t)tok * RW + i0 * H + T * 4 + dd) : R[(size_t)tok * RW + i0 * H + T * 4 + dd]) : 0.f;
            }
    }
    if (hhg) {  // h and rinv precomputed (k_hc_mid_dec)
        if (tid < m * HC) rinv[tid / HC][tid % HC] = ELC ? __ldcg(rinvg + tid) : rinvg[tid];
        // 16-byte copies, all loads of the thread issued first (one round trip; rows are 640 / 656 bytes: aligned)
        constexpr int HV = LOWRANK / 8, HIT = (8 * NT * HV + 255) / 256;
        uint4 hv[HIT];
#pragma unroll
        for (int it = 0; it < HIT; it++) {
            const int idx = tid + it * 256;
            if (idx < m * HV) hv[it] = ELC ? __ldcg(reinterpret_cast<const uint4*>(hhg + (size_t)(idx / HV) * LOWRANK) + idx % HV)
                                             : reinterpret_cast<const uint4*>(hhg + (size_t)(idx / HV) * LOWRANK)[idx % HV];
        }
#pragma unroll
        for (int it = 0; it < HIT; it++) {
            const int idx = tid + it * 256;
            if (idx < m * HV) reinterpret_cast<uint4*>(&hs[idx / HV][0])[idx % HV] = hv[it];
        }
    } else {
    if (tid < m * HC) rinv[tid / HC][tid % HC] = rsqrtf(ss[tid] / H + EPS);
    __syncthreads();
    for (int idx = tid; idx < m * (LOWRANK + HC); idx += 256) {
        const int t = idx / (LOWRANK + HC), j = idx % (LOWRANK + HC);
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * rinv[t][i];
        if (j < LOWRANK) hs[t][j] = __float2half_rn(silu(z / HC));
        else if (blockIdx.x == 0 && inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
    }
    for (int idx = tid; idx < (8 * NT - m) * (LOWRANK + 8); idx += 256) hs[m + idx / (LOWRANK + 8)][idx % (LOWRANK + 8)] = __float2half_rn(0.f);
    __syncthreads();
    HCPROF(1);
    if (T >= HCU_TILES) return;
    const int g = lane >> 2, t4 = lane & 3;
    const __half* sp = s + (size_t)T * HCU_G * 16;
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
        const float sg = __half2float(sp[gi * 16 + g]), sg8 = __half2float(sp[gi * 16 + g + 8]);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    HCPROF(2);
    // rows g (dd = g / 4, stream g % 4) and g + 8 (dd = 2 + g / 4); tokens 8 j + 2 t4 (+1)
    const int i = g & 3;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
            const int d = T * 4 + dd;
            const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
            v[e] = tok < m ? gate * rr[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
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
                x[(size_t)tok * H + d] = __float2bfloat16(xv);
                if (xh) store_xh(xh + (size_t)tok * H, d, xv);
            }
        }
    }
    tail_prefetch_l2(pf, pfb);  // [qfn-tailpf]
}

// ------------------------------------------------------------------ PLE (layer 1)
// per (row, stream): key_n = norm_key(key_i), q_n = norm_query(R_i), gate = sgnsqrt(<key_n, q_n> / sqrt(H)),
// gv_i = sigmoid(gate) * value, gvn_i = norm_conv(gv_i). grid (HC, m), 256 threads
__global__ void k_ple_gate(const float* __restrict__ key, const float* __restrict__ val, const float* __restrict__ R,
                           const bf16* __restrict__ nk, const bf16* __restrict__ nq, const bf16* __restrict__ nc,
                           float* __restrict__ gv, float* __restrict__ gvn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int i = blockIdx.x, t = blockIdx.y;
    const float* k = key + (size_t)t * RW + i * H;
    const float* r = R + (size_t)t * RW + i * H;
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { sk += k[d] * k[d]; sq += r[d] * r[d]; }
    sk = block_sum<256>(sk, sh);
    sq = block_sum<256>(sq, sh);
    const float ik = rsqrtf(sk / H + EPS), iq = rsqrtf(sq / H + EPS);
    float dot = 0.f;
    for (int d = threadIdx.x; d < H; d += 256)
        dot += (k[d] * ik * (1.f + __bfloat162float(nk[i * H + d]))) * (r[d] * iq * (1.f + __bfloat162float(nq[i * H + d])));
    dot = block_sum<256>(dot, sh) / sqrtf((float)H);
    const float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float s = sigm(g);
    const float* v = val + (size_t)t * H;
    float sc = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { const float a = s * v[d]; sc += a * a; }
    sc = block_sum<256>(sc, sh);
    const float ic = rsqrtf(sc / H + EPS);
    for (int d = threadIdx.x; d < H; d += 256) {
        const float a = s * v[d];
        gv[(size_t)t * RW + i * H + d] = a;
        gvn[(size_t)t * RW + i * H + d] = a * ic * (1.f + __bfloat162float(nc[i * H + d]));
    }
}
// dilated causal conv (k = 4, dilation 3) over gvn with a 9-row history, R += gv + silu(conv); rows in order.
// Deferred commit as k_dn_conv_d: hist holds the committed history, pend [MAXM][RW] the last forward's rows.
__global__ void k_ple_conv(const float* __restrict__ gv, const float* __restrict__ gvn, const bf16* __restrict__ cw,
                           float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                           float* __restrict__ R, int m, bool now = false) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= RW) return;
    float h[9];
#pragma unroll
    for (int j = 0; j < 9; j++) h[j] = hist[j * RW + c];  // h[0] = oldest (t - 9)
    const int n = *pn;
    for (int r = 0; r < n; r++) {
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = pend[(size_t)r * RW + c];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
    const float w0 = __bfloat162float(cw[c * 4 + 0]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float cur = gvn[(size_t)t * RW + c];
        if (!now) pend[(size_t)t * RW + c] = cur;
        const float o = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        R[(size_t)t * RW + c] += gv[(size_t)t * RW + c] + silu(o);
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = cur;
    }
    if (now)
#pragma unroll
        for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
}

