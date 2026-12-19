// Shared GEMV kernels (27B, Flash-Next / Qwen4): INT4 GEMV kernels. Lines 12-294 of gemv.cu before the shared-kernels split.
// Holds: the anonymous namespace opens here; row reduce helpers, gemv_w4, xpack, gemv_w4p.
// Piece of gemv.cu, included there first, at file scope; not a standalone file.
namespace {

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unsigned nibbles (w+8) -> bf16x2 (w) without int->float conversion: OR the nibble into
// the mantissa of 128.0 (0x4300) giving 128+u exactly, then subtract 136.
__device__ __forceinline__ void dequant_w4(uint32_t q, uint32_t a[4]) {
    const bf162 bias = __halves2bfloat162(__float2bfloat16(136.f), __float2bfloat16(136.f));
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        bf162 h = *reinterpret_cast<bf162*>(&v);
        h = __hsub2(h, bias);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}

__device__ __forceinline__ uint32_t load_x2(const bf16* p, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(p) : 0u;
}

constexpr int kMaxWarps = 8;

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

__device__ __forceinline__ void reduce_store(float acc[4], int nwarps, float* y, int ldy, int m,
                                             int row0, bool glu = false, __half* yh = nullptr,
                                             int ldyh = 0) {
    __shared__ float red[kMaxWarps][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (nwarps > 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
        __syncthreads();
        if (warp != 0) return;
        for (int w = 1; w < nwarps; w++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i] += red[w][lane][i];
    }
    const int g = lane >> 2, t = lane & 3;
    const int n0 = 2 * t, n1 = 2 * t + 1;
    if (glu) {  // rows g / g + 8 are gate / up of activation column row0 / 2 + g
        bf16* act = reinterpret_cast<bf16*>(y);
        const int col = row0 / 2 + g;
        if (n0 < m) act[(size_t)n0 * ldy + col] = __float2bfloat16(silu_f(acc[0]) * acc[2]);
        if (n1 < m) act[(size_t)n1 * ldy + col] = __float2bfloat16(silu_f(acc[1]) * acc[3]);
        if (yh) {
            if (n0 < m) store_xh(yh + (size_t)n0 * ldyh, col, silu_f(acc[0]) * acc[2]);
            if (n1 < m) store_xh(yh + (size_t)n1 * ldyh, col, silu_f(acc[1]) * acc[3]);
        }
        return;
    }
    if (n0 < m) {
        y[(size_t)n0 * ldy + row0 + g] = acc[0];
        y[(size_t)n0 * ldy + row0 + g + 8] = acc[2];
    }
    if (n1 < m) {
        y[(size_t)n1 * ldy + row0 + g] = acc[1];
        y[(size_t)n1 * ldy + row0 + g + 8] = acc[3];
    }
}

// Reduction + store of NT n8 tiles (tokens 8*nt + n) for wide GEMV.
template <int NT, int MAXW = kMaxWarps>
__device__ __forceinline__ void reduce_store_nt(float (&acc)[NT][4], int nwarps, float* y, int ldy,
                                                int m, int row0, bool glu, __half* yh = nullptr,
                                                int ldyh = 0) {
    if constexpr (NT == 1) {
        reduce_store(acc[0], nwarps, y, ldy, m, row0, glu, yh, ldyh);
        return;
    }
    __shared__ float red[MAXW][NT][4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (nwarps > 1) {
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][i][lane] = acc[j][i];
        __syncthreads();
        if (warp != 0) return;
        for (int w = 1; w < nwarps; w++)
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[j][i] += red[w][j][i][lane];
    }
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t, n1 = n0 + 1;
        if (glu) {
            bf16* act = reinterpret_cast<bf16*>(y);
            const int col = row0 / 2 + g;
            if (n0 < m) act[(size_t)n0 * ldy + col] = __float2bfloat16(silu_f(acc[j][0]) * acc[j][2]);
            if (n1 < m) act[(size_t)n1 * ldy + col] = __float2bfloat16(silu_f(acc[j][1]) * acc[j][3]);
            if (yh) {
                if (n0 < m) store_xh(yh + (size_t)n0 * ldyh, col, silu_f(acc[j][0]) * acc[j][2]);
                if (n1 < m) store_xh(yh + (size_t)n1 * ldyh, col, silu_f(acc[j][1]) * acc[j][3]);
            }
            continue;
        }
        if (n0 < m) {
            y[(size_t)n0 * ldy + row0 + g] = acc[j][0];
            y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2];
        }
        if (n1 < m) {
            y[(size_t)n1 * ldy + row0 + g] = acc[j][1];
            y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3];
        }
    }
}

// One block per 16-row tile; its warps split K. B-fragment column n = token index (lane/4);
// NT n8 tiles cover tokens [0, 8*NT), each dequantized weight fragment feeds NT mma.
template <int NT>
__global__ void gemv_w4_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                               const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                               int m, bool glu) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;

    const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    bool act[NT];
    const bf16* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        act[j] = 8 * j + g < m;
        xr[j] = x + (size_t)(act[j] ? 8 * j + g : 0) * ldx + 2 * t;
    }

    // Weights are dequantized to bf16 with the scale applied and rounded (like the reference
    // decompression and the prefill GEMM), so decode and prefill see identical weights.
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    // software pipeline: the next group's weights and scales are in flight while the current
    // group is dequantized, so each warp keeps two groups of loads outstanding
    uint4 w0, w1;
    bf16 s0 = __float2bfloat16(0.f), s8 = s0;
    if (gb < ge) {
        w0 = ldg_stream(qp + (size_t)(2 * gb) * 32);
        w1 = ldg_stream(qp + (size_t)(2 * gb + 1) * 32);
        s0 = sp[gb * 16 + g];
        s8 = sp[gb * 16 + g + 8];
    }
    for (int gi = gb; gi < ge; gi++) {
        uint4 n0 = w0, n1 = w1;
        bf16 ns0 = s0, ns8 = s8;
        if (gi + 1 < ge) {
            n0 = ldg_stream(qp + (size_t)(2 * gi + 2) * 32);
            n1 = ldg_stream(qp + (size_t)(2 * gi + 3) * 32);
            ns0 = sp[(gi + 1) * 16 + g];
            ns8 = sp[(gi + 1) * 16 + g + 8];
        }
        const bf162 sg = __bfloat162bfloat162(s0);
        const bf162 sg8 = __bfloat162bfloat162(s8);
        const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k0 = gi * 128 + j * 16;
            uint32_t a[4];
            dequant_w4(words[j], a);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                bf162 h = __hmul2(*reinterpret_cast<bf162*>(&a[q]), (q & 1) ? sg8 : sg);
                a[q] = *reinterpret_cast<uint32_t*>(&h);
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                mma_bf16(acc[nt], a, load_x2(xr[nt] + k0, act[nt]), load_x2(xr[nt] + k0 + 8, act[nt]));
        }
        w0 = n0; w1 = n1; s0 = ns0; s8 = ns8;
    }
    reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, glu);
}

// Activations repacked into B-fragment order for the wide GEMV: uint4 at
// ((nt * (K / 32) + kp) * 32 + lane) holds, for token 8 * nt + lane / 4 and t = lane % 4, the
// bf16 pairs at k = 32 kp + {2t, 8 + 2t, 16 + 2t, 24 + 2t} (b0/b1 of two k16 steps).
constexpr int kXpackMaxK = 32768;
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<bf162*>(&v));
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void xpack_kernel(const bf16* __restrict__ x, int ldx, int K, int m, int nt_total,
                             uint4* __restrict__ xp, bool f16) { QE_IDLE_PROBE_SITE;
    const int kps = K >> 5;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over nt_total * kps * 32
    if (i >= nt_total * kps * 32) return;
    const int lane = i & 31, kp = (i >> 5) % kps, nt = (i >> 5) / kps;
    const int tok = 8 * nt + (lane >> 2), t = lane & 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < m) {
        const uint32_t* r = reinterpret_cast<const uint32_t*>(x + (size_t)tok * ldx + kp * 32 + 2 * t);
        v.x = r[0]; v.y = r[4]; v.z = r[8]; v.w = r[12];
        if (f16) { v.x = bf2_to_h2(v.x); v.y = bf2_to_h2(v.y); v.z = bf2_to_h2(v.z); v.w = bf2_to_h2(v.w); }
    }
    xp[i] = v;
}

// RT 16-row tiles per block (each warp computes all of them for its K range, so every packed
// activation fragment loaded is reused RT times).
template <int NT, int RT>
__global__ void gemv_w4p_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                const uint4* __restrict__ xp, float* __restrict__ y, int ldy, int m,
                                bool glu) { QE_IDLE_PROBE_SITE;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2;
    const int groups = K >> 7, kps = K >> 5;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* xl = xp + lane;
    float acc[RT][NT][4];
#pragma unroll
    for (int rt = 0; rt < RT; rt++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[rt][j][0] = acc[rt][j][1] = acc[rt][j][2] = acc[rt][j][3] = 0.f;
    for (int gi = gb; gi < ge; gi++) {
        uint4 w0[RT], w1[RT];
        bf162 sg[RT], sg8[RT];
#pragma unroll
        for (int rt = 0; rt < RT; rt++) {
            const int r = blockIdx.x * RT + rt;
            const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
            const bf16* sp = s + (size_t)r * groups * 16;
            w0[rt] = ldg_stream(qp + (size_t)(2 * gi) * 32);
            w1[rt] = ldg_stream(qp + (size_t)(2 * gi + 1) * 32);
            sg[rt] = __bfloat162bfloat162(sp[gi * 16 + g]);
            sg8[rt] = __bfloat162bfloat162(sp[gi * 16 + g + 8]);
        }
#pragma unroll
        for (int jp = 0; jp < 4; jp++) {
            uint4 b[NT];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) b[nt] = xl[((size_t)nt * kps + gi * 4 + jp) * 32];
#pragma unroll
            for (int rt = 0; rt < RT; rt++) {
                const uint32_t words[8] = {w0[rt].x, w0[rt].y, w0[rt].z, w0[rt].w,
                                           w1[rt].x, w1[rt].y, w1[rt].z, w1[rt].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t a[4];
                    dequant_w4(words[2 * jp + h], a);
#pragma unroll
                    for (int qq = 0; qq < 4; qq++) {
                        bf162 hh = __hmul2(*reinterpret_cast<bf162*>(&a[qq]), (qq & 1) ? sg8[rt] : sg[rt]);
                        a[qq] = *reinterpret_cast<uint32_t*>(&hh);
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
                        mma_bf16(acc[rt][nt], a, h ? b[nt].z : b[nt].x, h ? b[nt].w : b[nt].y);
                }
            }
        }
    }
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
        if (rt) __syncthreads();
        reduce_store_nt<NT>(acc[rt], nwarps, y, ldy, m, (blockIdx.x * RT + rt) * 16, glu);
    }
}


