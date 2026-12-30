// The QSA index and DeltaNet A/B projections share the same 2048-wide BF16 tile layout.
static __global__ void __launch_bounds__(256) k_bf16_row_sm86(
        const uint4* __restrict__ w, const bf16* __restrict__ x, float* __restrict__ y) { QE_IDLE_PROBE_SITE;
    static_assert(H == 2048);
    const int tile = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = lane & 3;
    const uint4* wp = w + (size_t)(tile * 128 + warp * 16) * 32 + lane;
    const bf16* xp = x + warp * 256 + 2 * t;
    float acc[4] = {};
#pragma unroll 1
    for (int j = 0; j < 16; j += 4) {
        uint4 weights[4];
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 v;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(wp + (j + i) * 32));
            weights[i] = v;
            b0[i] = *reinterpret_cast<const uint32_t*>(xp + (j + i) * 16);
            b1[i] = *reinterpret_cast<const uint32_t*>(xp + (j + i) * 16 + 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = weights[i];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(b0[i]), "r"(b1[i]));
        }
    }
    const int g = lane >> 2;
    __shared__ float2 partial[8][8];
    if (!t) partial[warp][g] = make_float2(acc[0], acc[2]);
    __syncthreads();
    if (warp || t) return;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        acc[0] += partial[i][g].x;
        acc[2] += partial[i][g].y;
    }
    y[tile * 16 + g] = acc[0];
    y[tile * 16 + g + 8] = acc[2];
}
