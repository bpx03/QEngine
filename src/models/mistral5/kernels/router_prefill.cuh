// Routing of a prefill chunk on the card: top 10 per token, rows grouped by expert, units of the expert GEMMs, sum of a
// token's ten outputs. Every card routes for itself from the same bits. Piece of kernels.cuh.
struct PfRouteP {
    const float* y[NG]; const bf16* z[NG];               // router rows and latents of the three cards
    int ys[NG], zs;                                      // values from one token to the next
    const float* bias; float kmin, kscale;
    bf16* lat; int* ids; float* ew;                      // [T][768] in fragment layout; [T][10]
    char* lat8; float* ls;                               // not 0: the latents in bytes (xl8) instead of lat, and the step of a row
    int T;
    int l8s, is, ss;                                     // from one token to the next: bytes of lat8, values of ids and ew, of ls
    M5_PROMO_PF
};
// What the owner of a token sends for the experts (Prefill::packet), a row of PKB bytes: latents in bytes, ten experts, their weights, the step of the latents
constexpr int PK_IDS = LAT, PK_EW = PK_IDS + TOPK * 4, PK_LS = PK_EW + TOPK * 4, PKB = (PK_LS + 4 + 15) / 16 * 16;
__global__ void k_pf_packet(const char* pk, int T, int* ids, float* ew, float* ls) {   // side by side again, but the latents: the experts read those where they are
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = i / TOPK, k = i % TOPK;
    if (n >= T) return;
    const char* q = pk + (size_t)n * PKB;
    ids[i] = ((const int*)(q + PK_IDS))[k], ew[i] = ((const float*)(q + PK_EW))[k];
    if (!k) ls[n] = *(const float*)(q + PK_LS);
}
DI float amax2(unsigned p) { return fmaxf(fabsf(lo(p)), fabsf(hi(p))); }
__global__ void k_pf_route(const __grid_constant__ PfRouteP p) {   // a warp per token; keys as in the decode step (router.cuh)
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= p.T) return;
#if M5_NG == 3
    uint4 z[NG];
#pragma unroll
    for (int g = 0; g < NG; g++) z[g] = ((const uint4*)(p.z[g] + (size_t)n * p.zs))[lane];
    if (p.lat8) {
        float m = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) m = fmaxf(m, fmaxf(fmaxf(amax2(z[g].x), amax2(z[g].y)), fmaxf(amax2(z[g].z), amax2(z[g].w))));
        m = fmaxf(wmax(m), 1e-30f);
        if (lane == 0) p.ls[(size_t)n * p.ss] = m / 127.f;
#pragma unroll
        for (int g = 0; g < NG; g++) x8_put(p.lat8 + (size_t)n * p.l8s + g * LATR_C, lane, x8_pack(z[g], 127.f / m));
    } else
#pragma unroll
        for (int g = 0; g < NG; g++) ((uint4*)(p.lat + (size_t)n * LAT + g * LATR_C))[lane] = z[g];
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 4
    // 2 cards: 384 latents (48 words of 8) per card, 4 cards: 192 (24 words), one card: 768 (96 words); a lane takes words s = lane + 32 j of the row, card s / LW8
    constexpr int LW8 = LATR_C / 8;
    static_assert(LW8 * 8 * NG == LAT && LAT == 3 * 32 * 8 && LATR_C % 32 == 0);
    uint4 z[3];
#pragma unroll
    for (int j = 0; j < 3; j++) { const int s = lane + 32 * j; z[j] = ((const uint4*)(p.z[s / LW8] + (size_t)n * p.zs))[s % LW8]; }
    if (p.lat8) {
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < 3; j++) m = fmaxf(m, fmaxf(fmaxf(amax2(z[j].x), amax2(z[j].y)), fmaxf(amax2(z[j].z), amax2(z[j].w))));
        m = fmaxf(wmax(m), 1e-30f);
        if (lane == 0) p.ls[(size_t)n * p.ss] = m / 127.f;
#pragma unroll
        for (int j = 0; j < 3; j++) x8_put(p.lat8 + (size_t)n * p.l8s, lane + 32 * j, x8_pack(z[j], 127.f / m));
    } else
#pragma unroll
        for (int j = 0; j < 3; j++) ((uint4*)(p.lat + (size_t)n * LAT))[lane + 32 * j] = z[j];
#endif
    float sc[16];
    unsigned k[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
#if M5_NG == 3
        const int e = i * 32 + lane, g = e < 172 ? 0 : e < 344 ? 1 : 2;
        sc[i] = p.y[g][(size_t)n * p.ys[g] + e - g * 172];
#elif M5_NG == 2
        const int e = i * 32 + lane, g = e >> 8;
        sc[i] = p.y[g][(size_t)n * p.ys[g] + e - g * 256];
#elif M5_NG == 4
        static_assert(RTRM == 128 && EVEN);
        const int e = i * 32 + lane, g = e >> 7;
        sc[i] = p.y[g][(size_t)n * p.ys[g] + e - g * 128];
#elif M5_NG == 1
        const int e = i * 32 + lane;
        sc[i] = p.y[0][(size_t)n * p.ys[0] + e];
#endif
        const float key = (1.f / (1.f + expf(-sc[i])) + p.bias[e] - p.kmin) * p.kscale;
#if M5_NG == 2                                           // (as Gather: ties by the experts' first numbers)
        k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - (p.tie ? (int)p.tie[e] : e));
#elif M5_NG == 1 || M5_NG == 3 || M5_NG == 4
        k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - e);
#endif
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
#if M5_NG == 2
        if (p.inv) id[r] = p.inv[id[r]];
#endif
    }
    if (lane < TOPK) p.ids[(size_t)n * p.is + lane] = id[lane], p.ew[(size_t)n * p.is + lane] = w[lane] / s * RSCALE;
}
// one block: entries (token, k) into expert order; the order inside an expert does not matter to any result. tok: rows of a unit. ls, the steps of the tokens' inputs (INT8 form): row and the
// factors fu {step / 16, expert weight} by unit, [unit][tok], instead of row and w in the order of the entries. cold: the first expert that the products read from host RAM (NEXP: none); its units and
// those behind it stand between the others (unit_place, moe_cold.h)
__global__ void __launch_bounds__(1024) k_pf_plan(const int* ids, const float* ew, int n, int* row, float* w, int* inv, int* ul, int* nu, int tok, const float* ls, float2* fu, int cold M5_PROMO_ARG) {
    __shared__ int cnt[NEXP], off[NEXP], un[NEXP];
    const int t = threadIdx.x;
    if (t < NEXP) cnt[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += 1024) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (t < NEXP) off[t] = cnt[t], un[t] = (cnt[t] + tok - 1) / tok;
#if M5_NG == 2
    if (hits && t < NEXP) hits[t] += (unsigned)cnt[t];
#endif
    for (int o = 1; o < NEXP; o <<= 1) {                 // inclusive prefix sums
        __syncthreads();
        int a = 0, b = 0;
        if (t >= o && t < NEXP) a = off[t - o], b = un[t - o];
        __syncthreads();
        if (t < NEXP) off[t] += a, un[t] += b;
    }
    __syncthreads();
    const int units = un[NEXP - 1], near = cold >= NEXP ? units : cold > 0 ? un[cold - 1] : 0;
    if (t < NEXP) {
        const int c = cnt[t], o = off[t] - c, k = (c + tok - 1) / tok, u0 = un[t] - k;
        for (int i = 0; i < k; i++) { int* q = ul + 3 * unit_place(u0 + i, near, units); q[0] = t, q[1] = o + i * tok, q[2] = min(tok, c - i * tok); }
        if (t == NEXP - 1) *nu = units;
    }
    __syncthreads();
    if (t < NEXP) un[t] -= (cnt[t] + tok - 1) / tok, off[t] -= cnt[t], cnt[t] = off[t];   // an expert's first unit, the place of its next entry, that of its first
    __syncthreads();
    for (int i = t; i < n; i += 1024) {
        const int e = ids[i], s = atomicAdd(&off[e], 1);
        inv[i] = s;
        if (ls) { const int j = s - cnt[e], k = unit_place(un[e] + j / tok, near, units) * tok + j % tok; row[k] = i / TOPK, fu[k] = make_float2(ls[i / TOPK] * .0625f, ew[i]); }
        else row[s] = i / TOPK, w[s] = ew[i];
    }
}
DI float4 load4(const float* p) { return *(const float4*)p; }
DI float4 load4(const bf16* p) { const uint2 v = *(const uint2*)p; return make_float4(lo(v.x), hi(v.x), lo(v.y), hi(v.y)); }
// y[card][token][256]: the token's ten rows of w2's output, summed in the order of k, by column owner; of the tokens from t0 to t1 of T
template <class E> __global__ void k_pf_sum10(const E* o, const int* inv, int T, float* y, int t0, int t1) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)(t1 - t0) * (LAT / 4)) return;
    const int n = t0 + (int)(i / (LAT / 4)), c = (int)(i % (LAT / 4));
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        const float4 v = load4(o + (size_t)inv[n * TOPK + k] * LAT + 4 * c);
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
#if M5_NG == 3
    ((float4*)(y + ((size_t)(c >> 6) * T + n) * LATR_C))[c & 63] = s;
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 4
    ((float4*)(y + ((size_t)(c / (LATR_C / 4)) * T + n) * LATR_C))[c % (LATR_C / 4)] = s;
#endif
}
// The same for the owner of a token, who needs all 768 latents: rows of LT16 bytes, int16 with a step per 32 values as the partials travel (P_RAW16). A block of 192 threads per token
template <class E> __global__ void k_pf_sum10q(const E* o, const int* inv, char* y, int t0, int t1) {
    const int n = t0 + blockIdx.x, c = threadIdx.x;
    if (n >= t1) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        const float4 v = load4(o + (size_t)inv[n * TOPK + k] * LAT + 4 * c);
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    unsigned m = max(lk_mag(s.x, s.y), lk_mag(s.z, s.w));
#pragma unroll
    for (int i = 1; i < 8; i <<= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, i));
    const bf16 b = lk_step(m);
    const float f = 1.f / lo(b);
    auto q = [&](float v) { return __float_as_uint(fmaf(v, f, 12582912.f)) & 0xffffu; };
    char* r = y + (size_t)n * LT16;
    ((uint2*)r)[c] = make_uint2(q(s.x) | q(s.y) << 16, q(s.z) | q(s.w) << 16);
    if (!(c & 7)) ((bf16*)r)[LAT + (c >> 3)] = b;
}
