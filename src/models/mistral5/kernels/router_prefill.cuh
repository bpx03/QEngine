// Routing of a prefill chunk on the card: top 10 per token, rows grouped by expert, units of the expert GEMMs, sum of a
// token's ten outputs. Every card routes for itself from the same bits. Piece of kernels.cuh.
struct PfRouteP {
    const float* y[NG]; const bf16* z[NG];               // router rows and latents of the three cards
    const float* bias; float kmin, kscale;
    bf16* lat; int* ids; float* ew;                      // [T][768] in fragment layout; [T][10]
    char* lat8; float* ls;                               // not 0: the latents in bytes (xp8) instead of lat, and the step of a row
    int T;
};
DI float amax2(unsigned p) { return fmaxf(fabsf(lo(p)), fabsf(hi(p))); }
__global__ void k_pf_route(const __grid_constant__ PfRouteP p) {   // a warp per token; keys as in the decode step (router.cuh)
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= p.T) return;
#if M5_NG == 3
    uint4 z[NG];
#pragma unroll
    for (int g = 0; g < NG; g++) z[g] = ((const uint4*)(p.z[g] + (size_t)n * LATR_C))[lane];
    if (p.lat8) {
        float m = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) m = fmaxf(m, fmaxf(fmaxf(amax2(z[g].x), amax2(z[g].y)), fmaxf(amax2(z[g].z), amax2(z[g].w))));
        m = fmaxf(wmax(m), 1e-30f);
        if (lane == 0) p.ls[n] = m / 127.f;
#pragma unroll
        for (int g = 0; g < NG; g++) *(uint2*)(p.lat8 + (size_t)n * LAT + g * LATR_C + (lane >> 3) * 64 + (lane & 3) * 16 + ((lane >> 2) & 1) * 8) = x8_pack(z[g], 127.f / m);
    } else
#pragma unroll
        for (int g = 0; g < NG; g++) ((uint4*)(p.lat + (size_t)n * LAT + g * LATR_C))[lane] = z[g];
#else
    // 2 cards: 384 latents (48 words of 8) per card; a lane takes words s = lane + 32 j of the row, card s / 48
    uint4 z[3];
#pragma unroll
    for (int j = 0; j < 3; j++) { const int s = lane + 32 * j; z[j] = ((const uint4*)(p.z[s / 48] + (size_t)n * LATR_C))[s % 48]; }
    if (p.lat8) {
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < 3; j++) m = fmaxf(m, fmaxf(fmaxf(amax2(z[j].x), amax2(z[j].y)), fmaxf(amax2(z[j].z), amax2(z[j].w))));
        m = fmaxf(wmax(m), 1e-30f);
        if (lane == 0) p.ls[n] = m / 127.f;
#pragma unroll
        for (int j = 0; j < 3; j++) { const int s = lane + 32 * j; *(uint2*)(p.lat8 + (size_t)n * LAT + (s >> 3) * 64 + (s & 3) * 16 + ((s >> 2) & 1) * 8) = x8_pack(z[j], 127.f / m); }
    } else
#pragma unroll
        for (int j = 0; j < 3; j++) ((uint4*)(p.lat + (size_t)n * LAT))[lane + 32 * j] = z[j];
#endif
    float sc[16];
    unsigned k[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
#if M5_NG == 3
        const int e = i * 32 + lane, g = e < 172 ? 0 : e < 344 ? 1 : 2, nr = g == 2 ? 168 : 172;
        sc[i] = p.y[g][(size_t)n * nr + e - g * 172];
#else
        const int e = i * 32 + lane, g = e >> 8;
        sc[i] = p.y[g][(size_t)n * 256 + e - g * 256];
#endif
        const float key = (1.f / (1.f + expf(-sc[i])) + p.bias[e] - p.kmin) * p.kscale;
        k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - e);
    }
    int id[TOPK];
    float w[TOPK], s = 0.f;
#pragma unroll 1
    for (int r = 0; r < TOPK; r++) {
        unsigned m = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) m = max(m, k[i]);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) if (k[i] == m) k[i] = 0, v = 1.f / (1.f + expf(-sc[i]));
        id[r] = 511 - (int)(m & 511u), w[r] = wsum(v), s += w[r];
    }
    if (lane < TOPK) p.ids[n * TOPK + lane] = id[lane], p.ew[n * TOPK + lane] = w[lane] / s * RSCALE;
}
// one block: entries (token, k) into expert order; the order inside an expert does not matter to any result
__global__ void __launch_bounds__(1024) k_pf_plan(const int* ids, const float* ew, int n, int* row, float* w, int* inv, int* ul, int* nu, unsigned* hits = nullptr) {
    __shared__ int cnt[NEXP], off[NEXP], un[NEXP];
    const int t = threadIdx.x;
    if (t < NEXP) cnt[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += 1024) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (t < NEXP) {
        if (hits && cnt[t]) atomicAdd(&hits[t], (unsigned)cnt[t]);
        off[t] = cnt[t], un[t] = (cnt[t] + PF_TOK - 1) / PF_TOK;
    }
    for (int o = 1; o < NEXP; o <<= 1) {                 // inclusive prefix sums
        __syncthreads();
        int a = 0, b = 0;
        if (t >= o && t < NEXP) a = off[t - o], b = un[t - o];
        __syncthreads();
        if (t < NEXP) off[t] += a, un[t] += b;
    }
    __syncthreads();
    if (t < NEXP) {
        const int c = cnt[t], o = off[t] - c, k = (c + PF_TOK - 1) / PF_TOK, u0 = un[t] - k;
        for (int i = 0; i < k; i++) ul[3 * (u0 + i)] = t, ul[3 * (u0 + i) + 1] = o + i * PF_TOK, ul[3 * (u0 + i) + 2] = min(PF_TOK, c - i * PF_TOK);
        if (t == NEXP - 1) *nu = un[t];
    }
    __syncthreads();
    if (t < NEXP) off[t] -= cnt[t];
    __syncthreads();
    for (int i = t; i < n; i += 1024) {
        const int s = atomicAdd(&off[ids[i]], 1);
        row[s] = i / TOPK, w[s] = ew[i], inv[i] = s;
    }
}
DI float4 load4(const float* p) { return *(const float4*)p; }
DI float4 load4(const bf16* p) { const uint2 v = *(const uint2*)p; return make_float4(lo(v.x), hi(v.x), lo(v.y), hi(v.y)); }
// y[card][token][256]: the token's ten rows of w2's output, summed in the order of k, by column owner
template <class E> __global__ void k_pf_sum10(const E* o, const int* inv, int T, float* y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * (LAT / 4)) return;
    const int n = (int)(i / (LAT / 4)), c = (int)(i % (LAT / 4));
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        const float4 v = load4(o + (size_t)inv[n * TOPK + k] * LAT + 4 * c);
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
#if M5_NG == 3
    ((float4*)(y + ((size_t)(c >> 6) * T + n) * LATR_C))[c & 63] = s;
#else
    ((float4*)(y + ((size_t)(c / 96) * T + n) * LATR_C))[c % 96] = s;
#endif
}
