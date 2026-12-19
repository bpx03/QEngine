// gpt-oss kernels: split all-reduce (plan D1). Lines 575-743 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: ArAux, st_tag, wait_tag, ar_block, k_ar2, k_ar1, k_qkv.
// A piece of kernels.cuh, included there inside namespace gptoss after router_gemv.cuh; not a standalone header.
// ---------------------------------------------------------------- split all-reduce (plan D1)
// The single 960-thread block is bound by one SM. Here 8 blocks of 120 words each send and receive; the norm's sum
// of squares goes through 8 tagged device words (every block reads all 8 and adds them in block order, so every
// block and every card gets the same bits). k_ar1 also carries the router: 128 blocks (one logit row each) wait for
// the 8 "normed row written" words, publish their logit as a tagged word, and one selector block takes the top 4.
struct ArAux {
    uint2 *ss, *ready, *lg;   // device words (value, tag): [8] partial sums of squares, [8] ready, [128] logits
};
__device__ __forceinline__ void st_tag(uint2* p, unsigned v, unsigned tag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v), "r"(tag) : "memory");
}
__device__ __forceinline__ unsigned wait_tag(const uint2* p, unsigned tag, unsigned long long t0) {
    uint2 x;
    unsigned it = 0;
    do {
        asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(x.x), "=r"(x.y) : "l"(p) : "memory");
        if ((++it & 4095u) == 0 && gtimer() - t0 > AR_WAIT_NS) __trap();
    } while (AR_PENDING(x.y != tag));
    return x.x;
}
// one of the 8 all-reduce blocks (b), 128 threads launched, 120 active
__device__ __forceinline__ void ar_block(const float* part, float* h, const bf16* nw, bf16* xn, const ArBuf& a, int rank,
                                         int ngpu, unsigned tag, int slot, const ArAux& aux, int b, bool publish) {
    __shared__ float red[4];
    __shared__ float tot[8];
    const int t = threadIdx.x;
    const bool on = t < 120;
    const int w = b * 120 + t;
    const unsigned long long t0 = gtimer();
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (on) {
        const float p0 = part[3 * w], p1 = part[3 * w + 1], p2 = part[3 * w + 2];
        for (int g = 0; g < a.nw; g++) {
            uint4* dst = (uint4*)a.wr[g] + ((size_t)slot * ngpu + rank) * ARW + w;
            asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(__float_as_uint(p0)),
                         "r"(__float_as_uint(p1)), "r"(__float_as_uint(p2)), "r"(tag) : "memory");
        }
        const uint4* rb = (const uint4*)a.rd + (size_t)slot * ngpu * ARW + w;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
        for (int g = 0; g < ngpu; g++) {
            uint4 x;
            unsigned it = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(rb + (size_t)g * ARW) : "memory");
                if ((++it & 4095u) == 0 && gtimer() - t0 > AR_WAIT_NS) __trap();
            } while (AR_PENDING(x.w != tag));
            s0 += __uint_as_float(x.x);
            s1 += __uint_as_float(x.y);
            s2 += __uint_as_float(x.z);
        }
        v0 = h[3 * w] + s0;
        v1 = h[3 * w + 1] + s1;
        v2 = h[3 * w + 2] + s2;
        h[3 * w] = v0;
        h[3 * w + 1] = v1;
        h[3 * w + 2] = v2;
    }
    const float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) st_tag(aux.ss + b, __float_as_uint(((red[0] + red[1]) + red[2]) + red[3]), tag);
    if (t < 8) tot[t] = __uint_as_float(wait_tag(aux.ss + t, tag, t0));
    __syncthreads();
    float sum = tot[0];
#pragma unroll
    for (int k = 1; k < 8; k++) sum += tot[k];
    const float rs = rsqrtf(sum / (float)(3 * ARW) + 1e-5f);
    if (on) {
        xn[3 * w] = __float2bfloat16_rn(bf2f(nw[3 * w]) * (v0 * rs));
        xn[3 * w + 1] = __float2bfloat16_rn(bf2f(nw[3 * w + 1]) * (v1 * rs));
        xn[3 * w + 2] = __float2bfloat16_rn(bf2f(nw[3 * w + 2]) * (v2 * rs));
    }
    if (publish) {
        __syncthreads();
        __threadfence();
        if (t == 0) st_tag(aux.ready + b, 1u, tag);
    }
}
__global__ void __launch_bounds__(128) k_ar2(const float* part, float* h, const bf16* nw, bf16* xn,
                                             const __grid_constant__ ArBuf a, int rank, int ngpu, const unsigned* step,
                                             int idx, const __grid_constant__ ArAux aux) {
    ar_block(part, h, nw, xn, a, rank, ngpu, *step * 256u + (unsigned)idx + 1u, idx % AR_SLOTS, aux, blockIdx.x, false);
}
// blocks 0..7: all-reduce + norm; 8..135: router row (block - 8); 136: top-4 + softmax -> ids, rw
__global__ void __launch_bounds__(128) k_ar1(const float* part, float* h, const bf16* nw, bf16* xn,
                                             const __grid_constant__ ArBuf a, int rank, int ngpu, const unsigned* step,
                                             int idx, const __grid_constant__ ArAux aux, const bf16* W, const bf16* bias,
                                             int* ids, float* rw) {
    const unsigned tag = *step * 256u + (unsigned)idx + 1u;
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < 8) {
        ar_block(part, h, nw, xn, a, rank, ngpu, tag, idx % AR_SLOTS, aux, b, true);
        return;
    }
    const unsigned long long t0 = gtimer();
    if (b < 136) {
        __shared__ float red[4];
        if (t < 8) wait_tag(aux.ready + t, tag, t0);
        __syncthreads();
        const int row = b - 8, warp = t >> 5, lane = t & 31;
        const bf16* wr = W + (size_t)row * 2880 + warp * 720;
        const bf16* xr = xn + warp * 720;
        float acc = 0.f;
#pragma unroll
        for (int u = lane; u < 90; u += 32) acc += dot8(*(const uint4*)(wr + u * 8), *(const uint4*)(xr + u * 8));
        acc = warp_sum(acc);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (t == 0) st_tag(aux.lg + row, __float_as_uint((((red[0] + red[1]) + red[2]) + red[3]) + bf2f(bias[row])), tag);
        return;
    }
    __shared__ __align__(16) float lgs[128];
    lgs[t] = __uint_as_float(wait_tag(aux.lg + t, tag, t0));
    __syncthreads();
    if (t < 32) {
        int id4[4];
        float w4[4];
        top4_warp(lgs, t, id4, w4);
        if (t < 4) {
            ids[t] = id4[t];
            rw[t] = w4[t];
        }
    }
}

// q | k | v of one decode row. The card's matrix holds its query heads, then its K heads, then its V heads, 64 rows
// each. A warp computes rows d and d + 32 of one head, so it holds a RoPE pair: q and k are rotated (cos / sin carry
// the YaRN attention factor), k and v are stored as bf16 at the row of *posp (ring: row = pos & 255).
// ring: 0 = full-layer rows (sequence base + position), 1 = the sequence's ring set, 2 = row rr of a staging buffer
// (8-bit K/V: k_kv_pack takes the step's rows from there).
__global__ void __launch_bounds__(256) k_qkv(const bf16* W, const bf16* bias, const bf16* x, int nq, int kvn,
                                             const int* posp, const float* invf, float att, float* q, bf16* Kd,
                                             bf16* Vd, int ring, int R) {
    const int pair = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int head = pair >> 5, d = pair & 31;
    if (head >= nq + 2 * kvn) return;
    const int r0 = head * 64 + d, r1 = r0 + 32;
    // Rows of one step: row rr is input x[rr] at position *posp + rr. The warp walks its two weight rows once per
    // input row (after the first pass they come from L1), with the same arithmetic for every row: a row's result
    // does not depend on R (row-count invariance).
    for (int rr = 0; rr < R; rr++) {
    const bf16* xs = x + (size_t)rr * 2880;
    float a, b;
    row_dot2(W + (size_t)r0 * 2880, W + (size_t)r1 * 2880, xs, 2880, lane, a, b);
    if (lane) continue;
    a += bf2f(bias[r0]);
    b += bf2f(bias[r1]);
    const int pos = posp[rr];
    if (head < nq + kvn) {
        const float fr = (float)pos * invf[d];
        const float c = cosf(fr) * att, s = sinf(fr) * att;
        const float x1 = a * c - b * s, x2 = b * c + a * s;
        a = x1;
        b = x2;
    }
    if (head < nq) {
        q[(size_t)rr * nq * 64 + r0] = a;
        q[(size_t)rr * nq * 64 + r1] = b;
        continue;
    }
    const size_t row = ring == 2 ? (size_t)rr : ring ? (size_t)posp[2 * MAXR + rr] * RING_ROWS + (size_t)(pos & 255) : (size_t)posp[MAXR + rr] + (size_t)pos;
    const bool isk = head < nq + kvn;
    bf16* dst = (isk ? Kd : Vd) + (row * kvn + (head - nq - (isk ? 0 : kvn))) * 64;
    dst[d] = __float2bfloat16_rn(a);
    dst[d + 32] = __float2bfloat16_rn(b);
    }
}

