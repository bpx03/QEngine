// Packed single-row INT8 projections for the joined HC producer.
#ifdef QE_Q35
template<int Sel>
static __device__ __forceinline__ unsigned hc_proj_pair(unsigned w) {
    const unsigned v = __byte_perm(w ^ 0x80808080u, 0x64646464u, Sel);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const unsigned*>(&h);
}

static __device__ __forceinline__ void hc_proj_mma(float* c, unsigned lo, unsigned hi, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(hc_proj_pair<0x4140>(lo)), "r"(hc_proj_pair<0x4342>(lo)),
          "r"(hc_proj_pair<0x4140>(hi)), "r"(hc_proj_pair<0x4342>(hi)), "r"(b0), "r"(b1));
}

template<int NW>
static __global__ void __launch_bounds__(32 * NW, 2) k_hc_proj_packed(
        const uint4* __restrict__ q, const bf16* __restrict__ s, const uint4* __restrict__ x,
        float* __restrict__ y, int first) { QE_IDLE_PROBE_SITE;
    const int r = first + blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * 2048 + lane;
    const bf16* sp = s + (size_t)r * 256 + g;
    float a0 = 0.f, a2 = 0.f;
#pragma unroll 1
    for (int j = warp * 16 / NW; j < (warp + 1) * 16 / NW; ++j) {
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 w;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(qp + (j * 4 + i) * 32));
            const uint4 b = __ldg(x + (j * 4 + i) * 32 + t);
            hc_proj_mma(c, w.x, w.y, b.x, b.y);
            hc_proj_mma(c, w.z, w.w, b.z, b.w);
        }
        const float s0 = __bfloat162float(sp[j * 16]), s8 = __bfloat162float(sp[j * 16 + 8]);
        a0 = __fmaf_rn(c[0], s0, a0);
        a2 = __fmaf_rn(c[2], s8, a2);
    }
    __shared__ float2 partial[NW][8];
    if (!t) partial[warp][g] = make_float2(a0, a2);
    __syncthreads();
    if (warp || t) return;
#pragma unroll
    for (int j = 1; j < NW; ++j) {
        const float2 v = partial[j][g];
        a0 += v.x; a2 += v.y;
    }
    y[r * 16 + g] = a0;
    y[r * 16 + g + 8] = a2;
}
#endif
