// Routed experts on the GPU: per-rank TP slices of MXFP4 experts (VRAM-resident cache slots or streamed
// from pinned host RAM), decoded exactly (E2M1 x 2^(s-127) is exact in BF16/FP32).
#include "engine.h"
#include "moe.h"
#include "tier_lane.h"
#include <cfloat>
#include <cuda_fp16.h>

namespace m5 {
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e8m0f(unsigned s) { return __uint_as_float(s << 23); }
// E2M1 nibble n -> FP16 bits ((n & 7) << 9 | sign << 15) equals the value * 2^-14 (exact, subnormals included)
__device__ __forceinline__ float2 fp4x2(unsigned by) {
    const unsigned h = ((by & 7u) << 9) | ((by & 8u) << 12) | ((by & 0x70u) << 21) | ((by & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ float dot32(uint4 q, const float* x) {  // 32 MXFP4 codes (16 bytes) . x[0..31], times 2^-14
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const float2 f = fp4x2((w[i] >> (8 * b)) & 0xff);
            a = fmaf(f.x, x[i * 8 + b * 2], a);
            a = fmaf(f.y, x[i * 8 + b * 2 + 1], a);
        }
    }
    return a;
}
__device__ __forceinline__ float sc14(unsigned s) { return __uint_as_float((s + 14u) << 23); }  // 2^(s-127) * 2^14 (s <= 240)
// E8M0 scale 2^(s-127) as FP32, exact for every finite code s = 0..254 (s = 0: the FP32 subnormal 2^-127)
__device__ __forceinline__ float e8f(unsigned s) { return __uint_as_float(s ? (s << 23) : 0x00400000u); }

struct Src {  // the rank's slice of one expert: W1 rows (contiguous), W2 rows with a stride
    const uint8_t *q1, *s1, *q2, *s2;
    int ld2q, ld2s;
};
__device__ __forceinline__ bool src_of(int p, const int* ids, const int8_t* fl, const int* smap, const uint8_t* pool, const uint8_t* hbase,
                                       size_t exp_off, int ehr, Src& S) {
    const int x = ids[p];
    const size_t w1qr = w1qr_of(ehr), w1sr = w1sr_of(ehr), w2qr = w2qr_of(ehr), expr = expr_of(ehr);
    if (fl[p] == 1) {
        const uint8_t* E = pool + (size_t)smap[x] * expr;
        S.q1 = E; S.s1 = E + w1qr; S.q2 = E + w1qr + w1sr; S.s2 = E + w1qr + w1sr + w2qr; S.ld2q = ehr / 2; S.ld2s = ehr / 32;
        return true;
    }
    if (fl[p] == 2) {  // host RAM: the rank's slice (slice layout, as a VRAM slot)
        const uint8_t* E = hbase + (size_t)x * EXPB + exp_off;
        S.q1 = E; S.s1 = E + w1qr; S.q2 = E + w1qr + w1sr; S.s2 = E + w1qr + w1sr + w2qr; S.ld2q = ehr / 2; S.ld2s = ehr / 32;
        return true;
    }
    return false;
}
// 8 E2M1 codes in one 32-bit word (element 2j = low nibble of byte j) -> f[0..7] = value * 2^-14, exact.
// Each half of a half2 gets (code & 7) << 9 | sign << 15: an FP16 whose value is the E2M1 value * 2^-14.
__device__ __forceinline__ void dec8(unsigned w, float* f) {
    const unsigned h04 = ((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12);
    const unsigned h15 = ((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8);
    const unsigned h26 = ((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4);
    const unsigned h37 = ((w & 0x70007000u) >> 3) | (w & 0x80008000u);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h04));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h15));
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&h26));
    const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&h37));
    f[0] = a.x; f[4] = a.y; f[1] = b.x; f[5] = b.y; f[2] = c.x; f[6] = c.y; f[3] = e.x; f[7] = e.y;
}
__device__ __forceinline__ float bfround(float v) { return __bfloat162float(__float2bfloat16(v)); }
// Lane mapping shared by both phases: in step i a warp reads 128 contiguous weight bytes (8 groups of 32 codes);
// lane l takes bytes [128i + 4l, +4), i.e. elements [256i + 8l, +8), and the scale of group 8i + l/4.
// phase 1: act[p][row] = bf16(crelu2(W1s[row] . bf16(x[m(p)]))); x lives in registers, 4 rows per step
constexpr int D1_RPW = 16;  // rows per warp
__global__ void __launch_bounds__(256) moe_dec1_k(const float* __restrict__ x, const int* __restrict__ ids, const int8_t* __restrict__ fl,
                                                  const int* __restrict__ smap, const uint8_t* __restrict__ pool, const uint8_t* hbase, size_t exp_off, int ehr,
                                                  bf16* __restrict__ act) {
    const int p = blockIdx.y, m = p / TOPK;
    Src S;
    if (!src_of(p, ids, fl, smap, pool, hbase, exp_off, ehr, S)) return;
    const int lane = threadIdx.x & 31, warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (warp * D1_RPW >= ehr) return;
    float xr[48];
    const float* xm = x + (size_t)m * LAT + 8 * lane;
#pragma unroll
    for (int i = 0; i < 6; i++) {
        const float4 a = *reinterpret_cast<const float4*>(xm + 256 * i);
        const float4 b = *reinterpret_cast<const float4*>(xm + 256 * i + 4);
        xr[i * 8 + 0] = bfround(a.x); xr[i * 8 + 1] = bfround(a.y); xr[i * 8 + 2] = bfround(a.z); xr[i * 8 + 3] = bfround(a.w);
        xr[i * 8 + 4] = bfround(b.x); xr[i * 8 + 5] = bfround(b.y); xr[i * 8 + 6] = bfround(b.z); xr[i * 8 + 7] = bfround(b.w);
    }
    for (int rc = 0; rc < D1_RPW; rc += 4) {
        const int row0 = warp * D1_RPW + rc;
        float acc[4];
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            const uint8_t* q = S.q1 + (size_t)(row0 + rr) * (LAT / 2) + 4 * lane;
            const uint8_t* s = S.s1 + (size_t)(row0 + rr) * (LAT / 32) + (lane >> 2);
            float a2 = 0.f;
#pragma unroll
            for (int i = 0; i < 6; i++) {
                const unsigned w = *reinterpret_cast<const unsigned*>(q + 128 * i);
                float f[8];
                dec8(w, f);
                float t = f[0] * xr[i * 8];
#pragma unroll
                for (int j = 1; j < 8; j++) t = fmaf(f[j], xr[i * 8 + j], t);
                a2 = fmaf(t * 16384.f, e8f(s[8 * i]), a2);
            }
            acc[rr] = a2;
        }
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            float v = acc[rr];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == rr) {
                const float c = fmaxf(CLAMP * tanhf(v * (1.f / CLAMP)), 0.f);
                act[(size_t)p * ehr + row0 + rr] = __float2bfloat16(c * c);
            }
        }
    }
}
// phase 2: lat[m][o] = sum_k w[m][k] * W2s[o] . act[p(m,k)] over the token's GPU pairs (this rank's K-slice)
constexpr int D2_RPW = 4;  // output rows per warp
__global__ void __launch_bounds__(128) moe_dec2_k(const bf16* __restrict__ act, const int* __restrict__ ids, const float* __restrict__ wts,
                                                  const int8_t* __restrict__ fl, const int* __restrict__ smap, const uint8_t* __restrict__ pool,
                                                  const uint8_t* hbase, size_t exp_off, int ehr, float* __restrict__ lat) {
    const int m = blockIdx.y, nblk = (ehr + 255) / 256;
    const int lane = threadIdx.x & 31, warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int o0 = warp * D2_RPW;
    float acc[D2_RPW];
#pragma unroll
    for (int rr = 0; rr < D2_RPW; rr++) acc[rr] = 0.f;
    for (int k = 0; k < TOPK; k++) {
        const int p = m * TOPK + k;
        Src S;
        if (!src_of(p, ids, fl, smap, pool, hbase, exp_off, ehr, S)) continue;
        const float wk = wts[p];
        const bf16* ap = act + (size_t)p * ehr + 8 * lane;
        for (int i = 0; i < nblk; i++) {
            if (256 * i + 8 * lane >= ehr) continue;
            const uint4 v = *reinterpret_cast<const uint4*>(ap + 256 * i);
            float ar[8];
            ar[0] = __uint_as_float(v.x << 16); ar[1] = __uint_as_float(v.x & 0xffff0000u);
            ar[2] = __uint_as_float(v.y << 16); ar[3] = __uint_as_float(v.y & 0xffff0000u);
            ar[4] = __uint_as_float(v.z << 16); ar[5] = __uint_as_float(v.z & 0xffff0000u);
            ar[6] = __uint_as_float(v.w << 16); ar[7] = __uint_as_float(v.w & 0xffff0000u);
#pragma unroll
            for (int rr = 0; rr < D2_RPW; rr++) {
                const uint8_t* q = S.q2 + (size_t)(o0 + rr) * S.ld2q + 4 * lane + 128 * i;
                const uint8_t* s = S.s2 + (size_t)(o0 + rr) * S.ld2s + (lane >> 2) + 8 * i;
                const unsigned w = *reinterpret_cast<const unsigned*>(q);
                float f[8];
                dec8(w, f);
                float t = f[0] * ar[0];
#pragma unroll
                for (int j = 1; j < 8; j++) t = fmaf(f[j], ar[j], t);
                acc[rr] = fmaf(wk, (t * 16384.f) * e8f(*s), acc[rr]);
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < D2_RPW; rr++) {
        float v = acc[rr];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == rr) lat[(size_t)m * LAT + o0 + rr] = v;
    }
}
static int g_moe_part = 0;  // bench: 1 = phase 1 only, 2 = phase 2 only
void k_moe_set_part(int p) { g_moe_part = p; }
static bool g_frag = false;
void k_moe_set_frag(bool on) { g_frag = on; }
bool moe_frag() { return g_frag; }
static bool g_w2_col = false;
void k_moe_set_w2_col(bool on) { g_w2_col = on; }
bool moe_w2_col() { return g_w2_col; }

__device__ __forceinline__ uint32_t w2col_nib(const uint8_t* __restrict__ w2, int ehr, int r, int k) {
    const int ot = r >> 7, ri = r & 127;
    const int g = k >> 5, c = k & 31;
    const uint8_t* tile = w2 + ((size_t)ot * (ehr >> 5) + g) * W2C_TB;
    const int half = ri >> 6, sub = ri & 63;
    const uint8_t by = tile[128 + (c << 6) + (half << 5) + (sub & 31)];
    return (sub >= 32) ? (uint32_t)(by >> 4) : (uint32_t)(by & 15u);
}
__device__ __forceinline__ uint32_t w2col_sc(const uint8_t* __restrict__ w2, int ehr, int r, int g) {
    const int ot = r >> 7, ri = r & 127;
    return (uint32_t)w2[((size_t)ot * (ehr >> 5) + g) * W2C_TB + ri];
}

// Column-major W2 decode for slice-layout / GPU PCIe UVA fallback (M5_W2_COL=1, M5_MOE_FRAG=0 / --no-cpu-lane):
// skips zero CReLU^2 columns completely (1 coalesced 64B transaction per non-zero column across 128 output rows!).
__global__ void __launch_bounds__(128) moe_dec2_w2col_k(const bf16* __restrict__ act, const int* __restrict__ ids, const float* __restrict__ wts,
                                                        const int8_t* __restrict__ fl, const int* __restrict__ smap, const uint8_t* __restrict__ pool,
                                                        const uint8_t* hbase, size_t exp_off, int ehr, float* __restrict__ lat) {
    __shared__ float sa[32];
    __shared__ unsigned nz_s;
    const int ot = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int half = tid >> 6, sub = tid & 63, hi = sub >= 32;
    const int col_off = 128 + (half << 5) + (sub & 31);
    const int ng = ehr >> 5;
    float acc = 0.f;
    for (int k = 0; k < TOPK; k++) {
        const int p = m * TOPK + k;
        Src S;
        if (!src_of(p, ids, fl, smap, pool, hbase, exp_off, ehr, S)) continue;
        const float wk = wts[p];
        const bf16* ap = act + (size_t)p * ehr;
        for (int g = 0; g < ng; g++) {
            if (tid < 32) {
                const float v = __bfloat162float(ap[(g << 5) + tid]);
                sa[tid] = v;
                const unsigned nz = __ballot_sync(0xffffffffu, v != 0.f);
                if (tid == 0) nz_s = nz;
            }
            __syncthreads();
            unsigned nz = nz_s;
            if (nz != 0u) {
                const uint8_t* tile = S.q2 + ((size_t)ot * ng + g) * W2C_TB;
                const float sc = e8f(tile[tid]);
                float gsum = 0.f;
                while (nz) {
                    const int c = __ffs(nz) - 1;
                    nz &= nz - 1u;
                    const uint8_t by = tile[(c << 6) + col_off];
                    const uint32_t nb = hi ? (uint32_t)(by >> 4) : (uint32_t)(by & 15u);
                    gsum = fmaf(c_e2m1[nb], sa[c], gsum);
                }
                acc = fmaf(wk * sc, gsum, acc);
            }
            __syncthreads();
        }
    }
    lat[(size_t)m * LAT + ot * 128 + tid] = acc;
}

// ---------------- VRAM slots in fragment order, tensor-core decode ----------------
// Fragment order of an MXFP4 matrix W [N][K] (N % 16 == 0, K % 64 == 0): one 544-byte block per (16-row tile t,
// 64-column chunk c), t-major. Bytes [0, 512): lane L's 16 bytes, one word per k16 step s; with g = L / 4 and
// k0 = 64c + 16s + 2 (L % 4), the nibbles n0..n7 of the word are (rows relative to the tile)
//   W[g+8][k0+8], W[g][k0+8], W[g+8][k0], W[g][k0], W[g+8][k0+9], W[g][k0+9], W[g+8][k0+1], W[g][k0+1]
// so that the shift-and-mask E2M1 -> BF16 decode yields the mma.m16n8k16 A registers a0..a3 in order.
// Bytes [512, 544): 8 scale words; word g = E8M0 of [row g, group 2c], [row g+8, 2c], [row g, 2c+1], [row g+8, 2c+1].
// A slot holds W1 (ehr x LAT) then W2 (LAT x ehr), both in this order: the same expr_of(R) bytes as the slice layout.
constexpr int FB = 544;
constexpr int PLAN_P = 8 * TOPK;  // decode rows <= 8
struct MoePlan {
    int nu, pad[3];
    int slot[PLAN_P];       // VRAM slot of unique resident expert u
    int8_t up[PLAN_P][8];   // pair index (m * TOPK + k) of token m routed to u, or -1
};
static_assert(sizeof(MoePlan) <= 1024, "plan size");
static_assert((LAT / 64) % 4 == 0, "4 warps split the W1 column chunks");
constexpr size_t WS_X = 1024, WS_PART = WS_X + (size_t)8 * LAT * 2, WS_CNT = WS_PART + (size_t)PLAN_P * LAT * 4;
size_t moe_ws_bytes() { return WS_CNT + (LAT / 16) * 4; }  // zeroed once at allocation (the counters reset themselves)

// E2M1 nibbles at bits 12-15 and 28-31 -> BF16 pair holding value * 2^-126 (Marlin's trick: e = 0 codes land on the
// BF16 subnormals); times 2^126 (BF16 0x7E80) gives the exact E2M1 values 0, +-0.5 .. +-6 as normal BF16. The E8M0 scale
// is applied in FP32 to each 32-group's MMA sum, so every scale code 0..254 is exact.
__device__ __forceinline__ uint32_t e2m1_bf(uint32_t q) { return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u); }
constexpr uint32_t BF_2P126 = 0x7E807E80u;
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one chunk (4 k16 steps) of a lane: A from its 16 code bytes and scale word; B = its column's k-contiguous BF16 at bp
__device__ __forceinline__ void chunk_mma(float* c, uint4 w, uint32_t sw, const bf16* bp, bool ok) {
    const uint32_t q[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int gi = 0; gi < 2; gi++) {  // the chunk's two 32-groups: k16 steps 2gi, 2gi + 1
        float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int s = 2 * gi + h;
            const uint32_t b0 = ok ? *reinterpret_cast<const uint32_t*>(bp + 16 * s) : 0u;
            const uint32_t b1 = ok ? *reinterpret_cast<const uint32_t*>(bp + 16 * s + 8) : 0u;
            mma16816(t, bmul2(e2m1_bf(q[s]), BF_2P126), bmul2(e2m1_bf(q[s] << 4), BF_2P126), bmul2(e2m1_bf(q[s] << 8), BF_2P126),
                     bmul2(e2m1_bf(q[s] << 12), BF_2P126), b0, b1);
        }
        const float sa = e8f((sw >> (16 * gi)) & 0xffu), sb = e8f((sw >> (16 * gi + 8)) & 0xffu);  // rows g, g + 8
        c[0] = fmaf(t[0], sa, c[0]);
        c[1] = fmaf(t[1], sa, c[1]);
        c[2] = fmaf(t[2], sb, c[2]);
        c[3] = fmaf(t[3], sb, c[3]);
    }
}
// decode plan for T <= 8 rows: flags (1 = VRAM slot, 0 = CPU lane), the unique resident experts (slot, and each
// token's pair; slot -1 past the last), and x as BF16 (the W1 operand). One block; every rank computes the same flags.
__global__ void __launch_bounds__(256) moe_plan_k(const int* __restrict__ ids, const int* __restrict__ smap, const float* __restrict__ xlat, int T,
                                                  int8_t* fl, int8_t* hfl, MoePlan* P, bf16* __restrict__ xb) {
    __shared__ int first[NE], sid[PLAN_P], sslot[PLAN_P], su[PLAN_P];
    const int tid = threadIdx.x, n = T * TOPK, n4 = T * LAT / 4;
    float4 v[12];  // T <= 8: at most 12 float4 of x per thread, all loads in flight together
#pragma unroll
    for (int j = 0; j < 12; j++) if (tid + 256 * j < n4) v[j] = reinterpret_cast<const float4*>(xlat)[tid + 256 * j];
    for (int i = tid; i < NE; i += 256) first[i] = PLAN_P;
    for (int i = tid; i < PLAN_P * 2; i += 256) reinterpret_cast<int*>(&P->up[0][0])[i] = -1;
    int x = 0, sl = -1;
    if (tid < n) {
        x = ids[tid];
        sl = smap[x];
        const int8_t f = sl >= 0 ? 1 : 0;
        fl[tid] = f;
        if (hfl) hfl[tid] = f;
        sid[tid] = x;
        sslot[tid] = sl;
    }
#pragma unroll
    for (int j = 0; j < 12; j++) {
        if (tid + 256 * j < n4) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(v[j].x, v[j].y), b = __floats2bfloat162_rn(v[j].z, v[j].w);
            reinterpret_cast<uint2*>(xb)[tid + 256 * j] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        }
    }
    __syncthreads();
    if (sl >= 0) atomicMin(&first[x], tid);
    __syncthreads();
    if (tid < 32) {  // number the leaders (first pair of each resident expert) in pair order
        int nu = 0;
        for (int p0 = 0; p0 < PLAN_P; p0 += 32) {
            const int p = p0 + tid;
            const bool lead = p < n && sslot[p] >= 0 && first[sid[p]] == p;
            const unsigned b = __ballot_sync(0xffffffffu, lead);
            if (lead) {
                const int u = nu + __popc(b & ((1u << tid) - 1u));
                su[p] = u;
                P->slot[u] = sslot[p];
            }
            nu += __popc(b);
        }
        for (int u = nu + tid; u < PLAN_P; u += 32) P->slot[u] = -1;
        if (tid == 0) P->nu = nu;
    }
    __syncthreads();
    if (sl >= 0) P->up[su[first[x]]][tid / TOPK] = (int8_t)tid;
}
// phase 1: act[p][row] = bf16(crelu2(W1[row] . bf16(x[m]))) for each pair p = up[u][m]. One 16-row tile of one unique
// expert per block; the 4 warps split the column chunks; the token rows are the MMA's n columns. Works for ANY ehr % 64 == 0!
__global__ void __launch_bounds__(128) moe_mma1_k(const MoePlan* __restrict__ P, const bf16* __restrict__ xb, const uint8_t* __restrict__ pool, int ehr, int M,
                                                  bf16* __restrict__ act) {
    const int u = blockIdx.y, slot = P->slot[u];
    if (slot < 0) return;
    const size_t expr = expr_of(ehr);
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    constexpr int NCK = LAT / 64, NW = NCK / 4;
    const uint8_t* tb = pool + (size_t)slot * expr + (size_t)t * NCK * FB;
    uint4 wv[NW];
    uint32_t sw[NW];
#pragma unroll
    for (int i = 0; i < NW; i++) {
        const uint8_t* b = tb + (size_t)(warp + 4 * i) * FB;
        wv[i] = __ldg(reinterpret_cast<const uint4*>(b) + lane);
        sw[i] = __ldg(reinterpret_cast<const uint32_t*>(b + 512) + g);
    }
    const bool ok = g < M;
    const bf16* xg = xb + (size_t)(ok ? g : 0) * LAT + 2 * tq;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NW; i++) chunk_mma(c, wv[i], sw[i], xg + (warp + 4 * i) * 64, ok);
    __shared__ float red[4][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = c[q];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const int m = 2 * tq + (q & 1), row = t * 16 + g + (q >> 1) * 8;
        if (m >= M) continue;
        const int p = P->up[u][m];
        if (p < 0) continue;
        const float v = (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]);
        const float a = fmaxf(CLAMP * tanhf(v * (1.f / CLAMP)), 0.f);
        act[(size_t)p * ehr + row] = __float2bfloat16(a * a);
    }
}
// phase 2: part[p][o] = W2[o] . act[p] for each pair p = up[u][m]; FAST4=true keeps exact unrolled NW=7 for ehr=1792 (TP=4);
// FAST4=false handles ANY runtime ehr % 64 == 0 (TP=1, 2, 3, 5, 6, 7, 8) with bounded 4-chunk register batches!
template <bool FAST4>
__global__ void __launch_bounds__(128) moe_mma2_k(const MoePlan* __restrict__ P, const bf16* __restrict__ act, const uint8_t* __restrict__ pool, int ehr, int M,
                                                  float* part, const float* __restrict__ wts, const int8_t* __restrict__ fl, int* cnt,
                                                  float* __restrict__ lat) {
    const int u = blockIdx.y, t = blockIdx.x, slot = P->slot[u];
    if (slot < 0) {
        if (u == 0)  // no resident pair at all: the GPU part is zero
            for (int i = threadIdx.x; i < 16 * M; i += 128) lat[(size_t)(i >> 4) * LAT + t * 16 + (i & 15)] = 0.f;
        return;
    }
    const size_t expr = expr_of(ehr), w2f = w1qr_of(ehr) + w1sr_of(ehr);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int nck = ehr / 64;
    const uint8_t* tb = pool + (size_t)slot * expr + w2f + (size_t)t * nck * FB;
    const int pg = g < M ? P->up[u][g] : -1;
    const bf16* ag = act + (size_t)(pg >= 0 ? pg : 0) * ehr + 2 * tq;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (FAST4) {
        constexpr int NW = (EH / 4) / 64 / 4;  // 7
        uint4 wv[NW];
        uint32_t sw[NW];
#pragma unroll
        for (int i = 0; i < NW; i++) {
            const uint8_t* b = tb + (size_t)(warp + 4 * i) * FB;
            wv[i] = __ldg(reinterpret_cast<const uint4*>(b) + lane);
            sw[i] = __ldg(reinterpret_cast<const uint32_t*>(b + 512) + g);
        }
#pragma unroll
        for (int i = 0; i < NW; i++) chunk_mma(c, wv[i], sw[i], ag + (warp + 4 * i) * 64, pg >= 0);
    } else {
        for (int ch0 = 0; ch0 < nck; ch0 += 16) {
            uint4 wv[4];
            uint32_t sw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int ch = ch0 + warp + 4 * i;
                if (ch < nck) {
                    const uint8_t* b = tb + (size_t)ch * FB;
                    wv[i] = __ldg(reinterpret_cast<const uint4*>(b) + lane);
                    sw[i] = __ldg(reinterpret_cast<const uint32_t*>(b + 512) + g);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int ch = ch0 + warp + 4 * i;
                if (ch < nck) chunk_mma(c, wv[i], sw[i], ag + ch * 64, pg >= 0);
            }
        }
    }
    __shared__ float red[4][32][4];
    __shared__ int last;
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = c[q];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int m = 2 * tq + (q & 1), row = t * 16 + g + (q >> 1) * 8;
            if (m >= M) continue;
            const int p = P->up[u][m];
            if (p < 0) continue;
            __stcg(part + (size_t)p * LAT + row, (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]));
        }
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt + t, 1) == P->nu - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = threadIdx.x; i < 16 * M; i += 128) {
        const int m = i >> 4, o = t * 16 + (i & 15);
        float a = 0.f;
        for (int k = 0; k < TOPK; k++) {
            const int p = m * TOPK + k;
            if (fl[p] == 1) a = fmaf(wts[p], __ldcg(part + (size_t)p * LAT + o), a);
        }
        lat[(size_t)m * LAT + o] = a;
    }
    if (threadIdx.x == 0) cnt[t] = 0;
}
// slice layout (W1 [ehr][LAT/2] + scales [ehr][LAT/32], W2 row-major or W2_COL) -> fragment order
__global__ void moe_relayout_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int ehr, int w2col) {
    const size_t w2f = w1qr_of(ehr) + w1sr_of(ehr);
    const int WPB = FB / 4, n1 = (ehr / 16) * (LAT / 64) * WPB, n2 = (LAT / 16) * (ehr / 64) * WPB;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n1 + n2; i += gridDim.x * blockDim.x) {
        const bool two = i >= n1;
        const int j = two ? i - n1 : i, K = two ? ehr : LAT, N = two ? LAT : ehr, NCK = K / 64;
        const uint8_t* q = two ? src + w2f : src;
        const uint8_t* s = q + (size_t)N * (K / 2);
        const int blk = j / WPB, w = j - blk * WPB, t = blk / NCK, c = blk - t * NCK;
        uint32_t out = 0;
        if (w < 128) {
            const int L = w >> 2, stp = w & 3, ra = t * 16 + (L >> 2), rb = ra + 8, k0 = c * 64 + stp * 16 + 2 * (L & 3);
            const int rr[8] = {rb, ra, rb, ra, rb, ra, rb, ra}, kk[8] = {k0 + 8, k0 + 8, k0, k0, k0 + 9, k0 + 9, k0 + 1, k0 + 1};
            if (two && w2col) {
#pragma unroll
                for (int b = 0; b < 8; b++) out |= w2col_nib(q, ehr, rr[b], kk[b]) << (4 * b);
            } else {
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    const uint32_t by = q[(size_t)rr[b] * (K / 2) + (kk[b] >> 1)];
                    out |= ((kk[b] & 1) ? by >> 4 : by & 15u) << (4 * b);
                }
            }
        } else {
            const int ra = t * 16 + (w - 128), rb = ra + 8;
            uint32_t v[4];
            if (two && w2col) {
                v[0] = w2col_sc(q, ehr, ra, 2 * c);
                v[1] = w2col_sc(q, ehr, rb, 2 * c);
                v[2] = w2col_sc(q, ehr, ra, 2 * c + 1);
                v[3] = w2col_sc(q, ehr, rb, 2 * c + 1);
            } else {
                v[0] = s[(size_t)ra * (K / 32) + 2 * c];
                v[1] = s[(size_t)rb * (K / 32) + 2 * c];
                v[2] = s[(size_t)ra * (K / 32) + 2 * c + 1];
                v[3] = s[(size_t)rb * (K / 32) + 2 * c + 1];
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                out |= v[b] << (8 * b);
            }
        }
        reinterpret_cast<uint32_t*>(dst + (two ? w2f : 0))[j] = out;
    }
}
void k_moe_relayout(const uint8_t* src, uint8_t* dst, int ehr, cudaStream_t st) { moe_relayout_k<<<1024, 256, 0, st>>>(src, dst, ehr, g_w2_col ? 1 : 0); }
struct RelayList { const uint8_t* src[4]; uint8_t* dst[4]; };
__global__ void moe_relayout_n_k(RelayList L, int ehr, int w2col) {
    const uint8_t* src = L.src[blockIdx.y];
    uint8_t* dst = L.dst[blockIdx.y];
    const size_t w2f = w1qr_of(ehr) + w1sr_of(ehr);
    const int WPB = FB / 4, n1 = (ehr / 16) * (LAT / 64) * WPB, n2 = (LAT / 16) * (ehr / 64) * WPB;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n1 + n2; i += gridDim.x * blockDim.x) {
        const bool two = i >= n1;
        const int j = two ? i - n1 : i, K = two ? ehr : LAT, N = two ? LAT : ehr, NCK = K / 64;
        const uint8_t* q = two ? src + w2f : src;
        const uint8_t* s = q + (size_t)N * (K / 2);
        const int blk = j / WPB, w = j - blk * WPB, t = blk / NCK, c = blk - t * NCK;
        uint32_t out = 0;
        if (w < 128) {
            const int Lw = w >> 2, stp = w & 3, ra = t * 16 + (Lw >> 2), rb = ra + 8, k0 = c * 64 + stp * 16 + 2 * (Lw & 3);
            const int rr[8] = {rb, ra, rb, ra, rb, ra, rb, ra}, kk[8] = {k0 + 8, k0 + 8, k0, k0, k0 + 9, k0 + 9, k0 + 1, k0 + 1};
            if (two && w2col) {
#pragma unroll
                for (int b = 0; b < 8; b++) out |= w2col_nib(q, ehr, rr[b], kk[b]) << (4 * b);
            } else {
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    const uint32_t by = q[(size_t)rr[b] * (K / 2) + (kk[b] >> 1)];
                    out |= ((kk[b] & 1) ? by >> 4 : by & 15u) << (4 * b);
                }
            }
        } else {
            const int ra = t * 16 + (w - 128), rb = ra + 8;
            uint32_t v[4];
            if (two && w2col) {
                v[0] = w2col_sc(q, ehr, ra, 2 * c);
                v[1] = w2col_sc(q, ehr, rb, 2 * c);
                v[2] = w2col_sc(q, ehr, ra, 2 * c + 1);
                v[3] = w2col_sc(q, ehr, rb, 2 * c + 1);
            } else {
                v[0] = s[(size_t)ra * (K / 32) + 2 * c];
                v[1] = s[(size_t)rb * (K / 32) + 2 * c];
                v[2] = s[(size_t)ra * (K / 32) + 2 * c + 1];
                v[3] = s[(size_t)rb * (K / 32) + 2 * c + 1];
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                out |= v[b] << (8 * b);
            }
        }
        reinterpret_cast<uint32_t*>(dst + (two ? w2f : 0))[j] = out;
    }
}
void k_moe_relayout_n(const uint8_t* const* src, uint8_t* const* dst, int n, int ehr, cudaStream_t st) {
    RelayList L{};
    for (int i = 0; i < n && i < 4; i++) { L.src[i] = src[i]; L.dst[i] = dst[i]; }
    moe_relayout_n_k<<<dim3(512, n), 256, 0, st>>>(L, ehr, g_w2_col ? 1 : 0);
}

// Decode routing of T <= 8 rows in one block, replacing router_k + moe_plan_k + publish_k: the top-k of row t on warp t
// (router_k's selection and weights), the tensor-core decode plan (moe_plan_k), then on rank 0 the CPU lane's job
// (publish_k: ids, weights and x to host RAM, then the job's sequence number)
__global__ void __launch_bounds__(256) route_k(const float* __restrict__ lg, int ldl, const float* __restrict__ rb, const int* __restrict__ steer, int T,
                                               int* ids, float* wts, const int* __restrict__ smap, const float* __restrict__ xlat, int8_t* fl, int8_t* hfl,
                                               MoePlan* P, bf16* __restrict__ xb, const unsigned* dseq, int plus, int layer, int* hi, float* hw, float* hx,
                                               CpuJob* job, int jseq) {
    __shared__ int first[NE], sid[PLAN_P], sslot[PLAN_P], su[PLAN_P];
    __shared__ float swt[PLAN_P];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = T * TOPK, n4 = T * LAT / 4;
    float4 v4[12];  // x, in flight while the router runs
#pragma unroll
    for (int j = 0; j < 12; j++) if (tid + 256 * j < n4) v4[j] = reinterpret_cast<const float4*>(xlat)[tid + 256 * j];
    for (int i = tid; i < NE; i += 256) first[i] = PLAN_P;
    for (int i = tid; i < PLAN_P * 2; i += 256) reinterpret_cast<int*>(&P->up[0][0])[i] = -1;
    if (warp < T) {
        const int t = warp;
        float v[NE / 32];
#pragma unroll
        for (int j = 0; j < NE / 32; j++) {
            const int i = j * 32 + lane;
            v[j] = lg[(size_t)t * ldl + i] + rb[i];
            if (steer && steer[i] < 0) v[j] -= 1e4f;
        }
        int pick[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            float best = -FLT_MAX;
            int bj = -1;
#pragma unroll
            for (int j = 0; j < NE / 32; j++) if (v[j] > best) { best = v[j]; bj = j; }
            int bix = bj >= 0 ? bj * 32 + lane : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, best, o);
                const int oi = __shfl_xor_sync(0xffffffff, bix, o);
                if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
            }
            pick[k] = bix;
#pragma unroll
            for (int j = 0; j < NE / 32; j++) if (bix == j * 32 + lane) v[j] = -FLT_MAX;
        }
        if (lane == 0) {
            float s[TOPK], tot = 0.f;
            for (int k = 0; k < TOPK; k++) { s[k] = 1.f / (1.f + expf(-lg[(size_t)t * ldl + pick[k]])); tot += s[k]; }
            for (int k = 0; k < TOPK; k++) {
                const float w = s[k] / tot * RSCALE;
                ids[t * TOPK + k] = pick[k];
                wts[t * TOPK + k] = w;
                sid[t * TOPK + k] = pick[k];
                swt[t * TOPK + k] = w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 12; j++) {
        if (tid + 256 * j < n4) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(v4[j].x, v4[j].y), b = __floats2bfloat162_rn(v4[j].z, v4[j].w);
            reinterpret_cast<uint2*>(xb)[tid + 256 * j] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
            if (job) reinterpret_cast<float4*>(hx)[tid + 256 * j] = v4[j];
        }
    }
    __syncthreads();
    int x = 0, sl = -1;
    if (tid < n) {
        x = sid[tid];
        sl = smap[x];
        const int8_t f = sl >= 0 ? 1 : 0;
        fl[tid] = f;
        if (hfl) hfl[tid] = f;
        sslot[tid] = sl;
        if (job) { hi[tid] = x; hw[tid] = swt[tid]; }
    }
    const int ncpu = __syncthreads_count(tid < n && sl < 0);  // pairs for the CPU lane (the latent all-reduce skips it at 0)
    if (tid == 0) P->pad[1] = ncpu;
    if (sl >= 0) atomicMin(&first[x], tid);
    __syncthreads();
    if (tid < 32) {  // number the leaders (first pair of each resident expert) in pair order
        int nu = 0;
        for (int p0 = 0; p0 < PLAN_P; p0 += 32) {
            const int p = p0 + tid;
            const bool lead = p < n && sslot[p] >= 0 && first[sid[p]] == p;
            const unsigned b = __ballot_sync(0xffffffffu, lead);
            if (lead) {
                const int u = nu + __popc(b & ((1u << tid) - 1u));
                su[p] = u;
                P->slot[u] = sslot[p];
            }
            nu += __popc(b);
        }
        for (int u = nu + tid; u < PLAN_P; u += 32) P->slot[u] = -1;
        if (tid == 0) P->nu = nu;
    }
    __syncthreads();
    if (sl >= 0) P->up[su[first[x]]][tid / TOPK] = (int8_t)tid;
    if (jseq && tid == 0) P->pad[0] = (int)(*dseq + plus);  // the lane job's sequence, for publish_async_k on the side stream
    if (job) {
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const unsigned seq = *dseq + plus;
            job->layer = layer;
            job->T = T;
            job->mode = 0;
            __threadfence_system();
            atomicExch((unsigned*)&job->seq, seq);
        }
    }
}
void k_route_decode(const float* lg, int ldl, const float* rb, const int* steer, int T, int* ids, float* wts, const int* smap, const float* xlat, int8_t* fl,
                    int8_t* hfl, void* ws, const unsigned* dseq, int plus, int layer, int* h_ids, float* h_wts, float* h_xlat, CpuJob* job, cudaStream_t st,
                    bool jseq) {
    uint8_t* w = static_cast<uint8_t*>(ws);
    route_k<<<1, 256, 0, st>>>(lg, ldl, rb, steer, T, ids, wts, smap, xlat, fl, hfl, reinterpret_cast<MoePlan*>(w), reinterpret_cast<bf16*>(w + WS_X), dseq, plus,
                               layer, h_ids, h_wts, h_xlat, job, jseq ? 1 : 0);
}
// the CPU lane's job of the last route_k (ids, weights, x and owner flags to host RAM, then its sequence), on a side
// stream so the compute stream does not wait for the PCIe writes. The latent all-reduce of this layer waits for the
// lane, so this runs before the next route_k rewrites its inputs.
__global__ void __launch_bounds__(256) publish_async_k(const int* __restrict__ ids, const float* __restrict__ wts, const float* __restrict__ xl,
                                                       const int8_t* __restrict__ fl, const MoePlan* __restrict__ P, int T, int layer, int* hi, float* hw,
                                                       float* hx, int8_t* hfl, CpuJob* job) {
    const int tid = threadIdx.x;
    for (int i = tid; i < T * TOPK; i += 256) { hi[i] = ids[i]; hw[i] = wts[i]; hfl[i] = fl[i]; }
    for (int i = tid; i < T * LAT / 4; i += 256) reinterpret_cast<float4*>(hx)[i] = reinterpret_cast<const float4*>(xl)[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned seq = (unsigned)P->pad[0];
        job->layer = layer;
        job->T = T;
        job->mode = 0;
        __threadfence_system();
        atomicExch((unsigned*)&job->seq, seq);
    }
}
void k_publish_async(const int* ids, const float* wts, const float* xlat, const int8_t* fl, const void* ws, int T, int layer, int* h_ids, float* h_wts,
                     float* h_xlat, int8_t* h_fl, CpuJob* job, cudaStream_t st) {
    publish_async_k<<<1, 256, 0, st>>>(ids, wts, xlat, fl, static_cast<const MoePlan*>(ws), T, layer, h_ids, h_wts, h_xlat, h_fl, job);
}
// slice-layout decode (M5_MOE_FRAG=0) and the coop assignment per (token, k): 1 = VRAM-resident, 2 = GPU reads it from
// host RAM over PCIe, 0 = CPU lane. The first ngpu misses of each token (in top-k order) go to the GPUs.
__global__ void moe_assign_k(const int* __restrict__ ids, const int* __restrict__ smap, int T, int ngpu, int8_t* fl, int8_t* hfl) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int g = 0;
    for (int k = 0; k < TOPK; k++) {
        const int p = t * TOPK + k;
        int8_t f = smap[ids[p]] >= 0 ? 1 : (g < ngpu ? 2 : 0);
        if (f == 2) g++;
        fl[p] = f;
        if (hfl) hfl[p] = f;
    }
}
void k_moe_assign(const int* ids, const int* smap, int T, int ngpu, int8_t* fl, int8_t* hfl, cudaStream_t st, void* ws, const float* xlat) {
    if (g_frag && ws) {
        uint8_t* w = static_cast<uint8_t*>(ws);
        moe_plan_k<<<1, 256, 0, st>>>(ids, smap, xlat, T, fl, hfl, reinterpret_cast<MoePlan*>(w), reinterpret_cast<bf16*>(w + WS_X));
        return;
    }
    moe_assign_k<<<(T + 63) / 64, 64, 0, st>>>(ids, smap, T, ngpu, fl, hfl);
}
void k_moe_decode(const float* xlat, const int* ids, const float* wts, const int8_t* fl, const int* smap, const uint8_t* pool,
                  const uint8_t* hbase, size_t exp_off, int ehr, int M, float* act, float* lat, cudaStream_t st, void* ws) {
    bf16* ab = reinterpret_cast<bf16*>(act);
    if (g_frag && ws) {
        if (g_moe_part == 4) return;  // bench: plan only
        const MoePlan* P = static_cast<const MoePlan*>(ws);
        uint8_t* w = static_cast<uint8_t*>(ws);
        float* part = reinterpret_cast<float*>(w + WS_PART);
        const bf16* xb = reinterpret_cast<const bf16*>(w + WS_X);
        int* cnt = reinterpret_cast<int*>(w + WS_CNT);
        if (g_moe_part != 2) moe_mma1_k<<<dim3(ehr / 16, M * TOPK), 128, 0, st>>>(P, xb, pool, ehr, M, ab);
        if (g_moe_part != 1) {
            if (ehr == EH / 4) moe_mma2_k<true><<<dim3(LAT / 16, M * TOPK), 128, 0, st>>>(P, ab, pool, ehr, M, part, wts, fl, cnt, lat);
            else moe_mma2_k<false><<<dim3(LAT / 16, M * TOPK), 128, 0, st>>>(P, ab, pool, ehr, M, part, wts, fl, cnt, lat);
        }
        return;
    }
    if (g_moe_part != 2) moe_dec1_k<<<dim3((ehr + 8 * D1_RPW - 1) / (8 * D1_RPW), M * TOPK), 256, 0, st>>>(xlat, ids, fl, smap, pool, hbase, exp_off, ehr, ab);
    if (g_moe_part != 1) {
        if (g_w2_col) moe_dec2_w2col_k<<<dim3(W2C_NT, M), 128, 0, st>>>(ab, ids, wts, fl, smap, pool, hbase, exp_off, ehr, lat);
        else moe_dec2_k<<<dim3(LAT / (4 * D2_RPW), M), 128, 0, st>>>(ab, ids, wts, fl, smap, pool, hbase, exp_off, ehr, lat);
    }
}
// exact MXFP4 -> BF16 for one expert slice: W1 [ehr][LAT], W2 [LAT][ehr]
// Vectorized: 1 thread per 32-element group (16-byte uint4 load + 4x dec8 + 4x uint4 coalesced bf16 stores).
__global__ void moe_deq_k(const uint8_t* __restrict__ E, bf16* __restrict__ w1, bf16* __restrict__ w2, int ehr, int w1_only) {
    const size_t w1qr = w1qr_of(ehr), w1sr = w1sr_of(ehr), w2qr = w2qr_of(ehr);
    const size_t g1 = (size_t)ehr * (LAT / 32), g2 = w1_only ? 0 : (size_t)LAT * (ehr / 32);
    for (size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x; g < g1 + g2; g += (size_t)gridDim.x * blockDim.x) {
        const bool two = g >= g1;
        const size_t gi = two ? g - g1 : g;
        const uint8_t* qp = two ? (E + w1qr + w1sr + gi * 16) : (E + gi * 16);
        const uint8_t sb = two ? E[w1qr + w1sr + w2qr + gi] : E[w1qr + gi];
        const float sc = e8f(sb);
        const uint4 qv = *reinterpret_cast<const uint4*>(qp);
        const unsigned ws[4] = {qv.x, qv.y, qv.z, qv.w};
        bf16* dst = (two ? w2 : w1) + gi * 32;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float f[8];
            dec8(ws[k], f);
            __nv_bfloat162 b0 = __floats2bfloat162_rn((f[0] * 16384.f) * sc, (f[1] * 16384.f) * sc);
            __nv_bfloat162 b1 = __floats2bfloat162_rn((f[2] * 16384.f) * sc, (f[3] * 16384.f) * sc);
            __nv_bfloat162 b2 = __floats2bfloat162_rn((f[4] * 16384.f) * sc, (f[5] * 16384.f) * sc);
            __nv_bfloat162 b3 = __floats2bfloat162_rn((f[6] * 16384.f) * sc, (f[7] * 16384.f) * sc);
            *reinterpret_cast<uint4*>(dst + k * 8) = make_uint4(
                *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
                *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
        }
    }
}
// Coalesced SMEM dequant of W2_COL tiles -> row-major BF16 W2 [LAT][ehr] (for cold prefill experts)
__global__ void __launch_bounds__(128) moe_deq_w2col_k(const uint8_t* __restrict__ w2col, bf16* __restrict__ w2, int ehr) {
    __shared__ __align__(16) uint8_t sm[W2C_TB];
    const int g = blockIdx.x, ot = blockIdx.y, tid = threadIdx.x;
    const uint8_t* tile = w2col + ((size_t)ot * (ehr >> 5) + g) * W2C_TB;
    // W2C_TB = 2176 = 136 * 16: 100% coalesced 16-byte loads into SMEM
    for (int i = tid; i < (int)(W2C_TB / 16); i += 128)
        reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(tile)[i];
    __syncthreads();
    const int warp = tid >> 5, c = tid & 31;
    const int col_base = 128 + (c << 6);
    for (int ri = warp; ri < 128; ri += 4) {
        const float sc = e8f(sm[ri]);
        const int half = ri >> 6, sub = ri & 63;
        const uint8_t by = sm[col_base + (half << 5) + (sub & 31)];
        const uint32_t nb = (sub >= 32) ? (uint32_t)(by >> 4) : (uint32_t)(by & 15u);
        w2[(size_t)(ot * 128 + ri) * ehr + (g << 5) + c] = __float2bfloat16(c_e2m1[nb] * sc);
    }
}
// the same from a fragment-ordered slot
__global__ void moe_deqf_k(const uint8_t* __restrict__ E, bf16* __restrict__ w1, bf16* __restrict__ w2, int ehr) {
    const size_t w2f = w1qr_of(ehr) + w1sr_of(ehr);
    const int n1 = (ehr / 16) * (LAT / 64) * 128, n2 = (LAT / 16) * (ehr / 64) * 128;  // code words
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n1 + n2; i += gridDim.x * blockDim.x) {
        const bool two = i >= n1;
        const int j = two ? i - n1 : i, K = two ? ehr : LAT, NCK = K / 64;
        const uint8_t* F = two ? E + w2f : E;
        bf16* out = two ? w2 : w1;
        const int blk = j >> 7, w = j & 127, t = blk / NCK, c = blk - t * NCK;
        const int L = w >> 2, stp = w & 3, g = L >> 2, ra = t * 16 + g, rb = ra + 8, k0 = c * 64 + stp * 16 + 2 * (L & 3);
        const uint32_t q = reinterpret_cast<const uint32_t*>(F + (size_t)blk * FB)[w];
        const uint32_t sw = reinterpret_cast<const uint32_t*>(F + (size_t)blk * FB + 512)[g];
        const float sa = e8f((sw >> (stp < 2 ? 0 : 16)) & 0xffu), sb = e8f((sw >> (stp < 2 ? 8 : 24)) & 0xffu);
        const int rr[8] = {rb, ra, rb, ra, rb, ra, rb, ra}, kk[8] = {k0 + 8, k0 + 8, k0, k0, k0 + 9, k0 + 9, k0 + 1, k0 + 1};
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const unsigned nb = (q >> (4 * b)) & 15u;
            out[(size_t)rr[b] * K + kk[b]] = __float2bfloat16(c_e2m1[nb] * ((b & 1) ? sa : sb));
        }
    }
}
void k_moe_dequant(const uint8_t* slot, bf16* w1, bf16* w2, int ehr, cudaStream_t st, bool frag) {
    if (frag) moe_deqf_k<<<1024, 256, 0, st>>>(slot, w1, w2, ehr);
    else if (g_w2_col) {
        moe_deq_k<<<512, 256, 0, st>>>(slot, w1, w2, ehr, 1);
        moe_deq_w2col_k<<<dim3(ehr >> 5, W2C_NT), 128, 0, st>>>(slot + w1qr_of(ehr) + w1sr_of(ehr), w2, ehr);
    } else moe_deq_k<<<1024, 256, 0, st>>>(slot, w1, w2, ehr, 0);
}
__global__ void gather_bf_k(const float* __restrict__ x, const int* __restrict__ rows, int n, bf16* __restrict__ o) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const float* s = x + (size_t)rows[r] * LAT;
    for (int i = threadIdx.x; i < LAT; i += blockDim.x) o[(size_t)r * LAT + i] = __float2bfloat16(s[i]);
}
void k_gather_rows_bf(const float* xlat, const int* rows, int n, bf16* out, cudaStream_t st) { gather_bf_k<<<n, 256, 0, st>>>(xlat, rows, n, out); }
__global__ void scatter_add_k(const float* __restrict__ y, const int* __restrict__ rows, const float* __restrict__ w, int n, float* __restrict__ lat) {
    const int r = blockIdx.x;
    if (r >= n) return;
    float* d = lat + (size_t)rows[r] * LAT;
    for (int i = threadIdx.x; i < LAT; i += blockDim.x) d[i] += w[r] * y[(size_t)r * LAT + i];
}
void k_scatter_add(const float* y, const int* rows, const float* w, int n, float* lat, cudaStream_t st) { scatter_add_k<<<n, 256, 0, st>>>(y, rows, w, n, lat); }
}  // namespace m5
