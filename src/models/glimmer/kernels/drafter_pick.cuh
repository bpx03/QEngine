// The screen's best tokens of a place, in two launches. k_pick (drafter_head.cuh) is one block a place: 15 of 82 SMs read 12 MB of scores from DRAM, a few loads
// in flight each (118 us of a pass on one card for 15 us of bytes). Here every SM reads:
//   k_pick_max    the largest score of every 64 tokens, `parts` blocks a place                        gmx [place][S_NG]
//   k_pick_list   k_pick behind its first loop: the same list from these maxima; it reads only the groups near the best one
// The lists hold the same tokens as k_pick's (their order is the atomics' in both).
// arch: public (kernel bench in tools/glimmer)
#pragma once
#include "drafter_head.cuh"

namespace gl {

// z, c0, cn, B: as k_pick. TH threads, a thread a group at a time: 16 loads of 16 bytes in flight
template <int TH> __global__ void __launch_bounds__(TH) k_pick_max(const float* __restrict__ z, int c0, int cn, int B, int parts, float* __restrict__ gmx) {
    const int q = blockIdx.x / parts, part = blockIdx.x % parts, ng = cn / S_GRP, g0 = (int)((long long)ng * part / parts), g1 = (int)((long long)ng * (part + 1) / parts);
    const float* r = z + (size_t)(q / (B - 1) * B + 1 + q % (B - 1)) * VOCAB + c0;
    float* o = gmx + (size_t)q * S_NG;
    for (int g = g0 + threadIdx.x; g < g1; g += TH) {
        float x = -1e38f;
#pragma unroll
        for (int i = 0; i < S_GRP / 4; i++) { const float4 f = reinterpret_cast<const float4*>(r + (size_t)g * S_GRP)[i]; x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
        o[g] = x;
    }
}

// The walk of k_pick over its 256 bins (`reach`: the first bin at which enough tokens are counted) for all bins at once: every thread has a bin, the counts up to it by a prefix
// over the block, and the walk ends at the least bin whose test fails. The same bin: the same test on the same counts. As a loop it is a chain of up to 255 x 2 loads
// from shared memory, 9,000 and 20,000 cycles of the kernel's 46,000 (its own clock). wsum, wmin: [S_TH / 32] of shared memory
DI int reach_all(const int* bins, int want, int most, int* wsum, int* wmin) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int c = tid < H_BINS ? bins[tid] : 0;
    const int nx = tid + 1 < H_BINS ? bins[tid + 1] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, c, o); if (lane >= o) c += v; }
    if (lane == 31) wsum[w] = c;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) if (i < w) c += wsum[i];
    int b = tid < H_BINS - 1 && c < want && (c < CANDS || c + nx <= most) ? 1 << 30 : tid;   // the loop goes on behind this bin, or ends at it
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) b = min(b, __shfl_xor_sync(0xffffffffu, b, o));
    if (lane == 0) wmin[w] = b;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) b = min(b, wmin[i]);
    __syncthreads();                                         // (wsum and wmin are free again)
    return b;
}
static_assert(H_BINS <= S_TH, "a thread for every bin");

// k_pick with its maxima given: every line behind the first loop is k_pick's, but for the loads of the near groups (U: loads of 16 bytes in flight a thread, 0: k_pick's)
// and for who walks the bins (WALK 0: all threads, as k_pick; 1: one thread; 2: reach_all). KEEP: the first pass over the near groups leaves the tokens within the distance in shared memory, the second
// one reads them there and not in the scores again (as many as there are groups; more: the scores again).
// stamp: null, or [8] cycles of block 0 (bench)
template <int U, int WALK, bool KEEP> __global__ void __launch_bounds__(S_TH) k_pick_list(const float* __restrict__ z, const float* __restrict__ gmx, int c0, int cn, int B, int want, int* __restrict__ list, int* __restrict__ count, long long* stamp = nullptr) {
    __shared__ float gm[S_NG], sv[S_TH / 32];
    __shared__ int bins[H_BINS], si[S_TH / 32], sj[S_TH / 32], near[S_NG], ci[KEEP ? S_NG : 1], ln, n, walked, kept;
    auto mark = [&](int k) { if (stamp && blockIdx.x == 0 && threadIdx.x == 0) stamp[k] = clock64(); };
    mark(0);
    const int tid = threadIdx.x, q = blockIdx.x, ng = cn / S_GRP;
    const float* r = z + (size_t)(q / (B - 1) * B + 1 + q % (B - 1)) * VOCAB + c0;
    list += (size_t)q * PICK_MOST;
    float top = -1e38f, low = 1e38f;
    for (int g = tid; g < ng; g += S_TH) {
        const float x = gmx[(size_t)q * S_NG + g];
        gm[g] = x, top = fmaxf(top, x), low = fminf(low, x);
    }
    if (tid < H_BINS) bins[tid] = 0;
    if (tid == 0) ln = n = kept = 0;
    mark(1);
    int at = 0;
    s_best(top, at, sv, si);
    low = -low, at = 0, s_best(low, at, sv, si), low = -low;
    if (!(top - low < 1e30f)) { if (tid == 0) count[q] = 0; return; }
    auto reach = [&](float step, int most) {
        int b = 0;
        for (int c = bins[0]; b < H_BINS - 1 && c < want && (c < CANDS || c + bins[b + 1] <= most); c += bins[++b]) {}
        return b;
    };
    const float s1 = fmaxf((top - low) * (1.f / H_BINS), 1e-6f);
    mark(2);
    for (int g = tid; g < ng; g += S_TH) atomicAdd(bins + min(H_BINS - 1, (int)((top - gm[g]) / s1)), 1);
    __syncthreads();
    mark(3);
    if (WALK == 1) { if (tid == 0) walked = reach(s1, S_NG); __syncthreads(); }
    const float D = ((WALK == 2 ? reach_all(bins, want, S_NG, si, sj) : WALK == 1 ? walked : reach(s1, S_NG)) + 1.01f) * s1, s2 = D * (1.f / H_BINS);
    __syncthreads();
    if (tid < H_BINS) bins[tid] = 0;
    for (int g = tid; g < ng; g += S_TH) if (top - gm[g] < D) near[atomicAdd(&ln, 1)] = g;
    __syncthreads();
    mark(4);
    if (stamp && blockIdx.x == 0 && tid == 0) stamp[7] = ln;
    auto each = [&](const auto& f) {
        if (U == 0) {                                        // k_pick's loop: one load of 4 bytes in flight a thread
            for (int e = tid; e < ln * S_GRP; e += S_TH) {
                const int i = near[e / S_GRP] * S_GRP + e % S_GRP;
                const float d = top - r[i];
                if (d < D) f(min(H_BINS - 1, (int)(d / s2)), i, d);
            }
            return;
        }
        constexpr int UU = U ? U : 1;
        const int n4 = ln * (S_GRP / 4);                     // the near groups in pieces of four tokens, UU loads of 16 bytes in flight
        for (int e = tid; e < n4; e += S_TH * UU) {
            float4 v[UU];
            int at[UU];
#pragma unroll
            for (int u = 0; u < UU; u++) {
                const int k = e + u * S_TH;
                at[u] = k < n4 ? near[k / (S_GRP / 4)] * S_GRP + k % (S_GRP / 4) * 4 : -1;
                if (at[u] >= 0) v[u] = *reinterpret_cast<const float4*>(r + at[u]);
            }
#pragma unroll
            for (int u = 0; u < UU; u++) {
                if (at[u] < 0) continue;
                const float x[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                for (int j = 0; j < 4; j++) { const float d = top - x[j]; if (d < D) f(min(H_BINS - 1, (int)(d / s2)), at[u] + j, d); }
            }
        }
    };
    each([&](int b, int i, float d) {                        // (gm is free: the near groups are known)
        atomicAdd(bins + b, 1);
        if (KEEP) { const int k = atomicAdd(&kept, 1); if (k < S_NG) gm[k] = d, ci[k] = i; }
    });
    __syncthreads();
    mark(5);
    if (WALK == 1) { if (tid == 0) walked = reach(s2, PICK_MOST); __syncthreads(); }
    const int last = WALK == 2 ? reach_all(bins, want, PICK_MOST, si, sj) : WALK == 1 ? walked : reach(s2, PICK_MOST);
    auto take = [&](int b, int i, float) { if (b <= last) { const int k = atomicAdd(&n, 1); if (k < PICK_MOST) list[k] = c0 + i; } };
    if (KEEP && kept <= S_NG) { for (int e = tid; e < kept; e += S_TH) take(min(H_BINS - 1, (int)(gm[e] / s2)), ci[e], 0.f); }
    else each(take);
    __syncthreads();
    mark(6);
    if (tid == 0) count[q] = min(n, PICK_MOST);
}

// k_exact (drafter_head.cuh) without its two barriers a round of four tokens: a warp leaves its part of every token's sum in shared memory and the block adds them once, behind
// the last row. P: rows of the head asked for at once. Integer sums: the same logits, the same best 16. stamp: null, or [8] cycles of block 0 (bench).
// Lost in the bench: rows of later rounds asked for into L2 (prefetch): 41 -> 58 to 83 us.
template <int P> __global__ void __launch_bounds__(N_TH) k_exact_late(const __grid_constant__ Mat m, const __grid_constant__ Act x, int B, int mine, int lists, const int* __restrict__ list, const int* __restrict__ count,
                                                                     float* __restrict__ val, int* __restrict__ id, const __grid_constant__ HeadWords w, int rank, long long* stamp = nullptr) {
    constexpr int MOST = PICK_MOST / 2;
    auto mark = [&](int k) { if (stamp && blockIdx.x == 0 && threadIdx.x == 0) stamp[k] = clock64(); };
    __shared__ int part[N_TH / 32][MOST];
    __shared__ float zs[MOST];
    __shared__ int is[MOST];
    const int tid = threadIdx.x, q = blockIdx.x / mine, l = blockIdx.x % mine, row = q / (B - 1) * B + 1 + q % (B - 1);
    val += ((size_t)q * lists + l) * CANDS, id += ((size_t)q * lists + l) * CANDS;
    auto words = [&](int card, int share) { return w.in[card] + (size_t)q * (H_MOST + 1) + share * CANDS; };
    const int all = count[q], n = all > l ? (all - l + mine - 1) / mine : 0, G = m.K / GRP, gr = tid >> 4;
    list += (size_t)q * PICK_MOST + l;
    const uint4 a = reinterpret_cast<const uint4*>(x.q + (size_t)row * m.K)[tid];
    const float xs = x.xs[(size_t)gr * x.ldt + row], sx = a8_scale(x.amax[row]);
    uint4 nw[P];
    uint2 ns[P];
    int nt[P];
    auto ask = [&](int i) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const int t = nt[p] = i + p < n ? list[(size_t)(i + p) * mine] : -1;
            if (t < 0) continue;
            const size_t g = (size_t)(t >> 4) * G;
            nw[p] = ld_stream(m.w + g * 128 + (tid >> 2) * 32 + (t & 7) * 4 + (tid & 3));
            if ((tid & 15) == 0) ns[p] = m.sc[(g + gr) * 8 + (t & 7)];
        }
    };
    mark(0);
    ask(0);
#pragma unroll 1
    for (int i = 0; i < n; i += P) {
        uint4 c[P];
        uint2 s[P];
        int t[P], v[P];
#pragma unroll
        for (int p = 0; p < P; p++) c[p] = nw[p], s[p] = ns[p], t[p] = nt[p];
        if (i + P < n) ask(i + P);
#pragma unroll
        for (int p = 0; p < P; p++) {
            const uint32_t k = t[p] & 8 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
            v[p] = dot4(c[p].x & k, a.x, dot4(c[p].y & k, a.y, dot4(c[p].z & k, a.z, dot4(c[p].w & k, a.w, 0))));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) v[p] += __shfl_xor_sync(0xffffffffu, v[p], o);
            v[p] = (tid & 15) || t[p] < 0 ? 0 : (int)term(MAGIC_BITS + (uint32_t)v[p], xs, t[p] & 8 ? sc_hi(s[p].y) : sc_lo(s[p].x));
            v[p] += __shfl_xor_sync(0xffffffffu, v[p], 16);
            if ((tid & 31) == 0 && i + p < n) part[tid >> 5][i + p] = v[p];
        }
    }
    mark(1);
    __syncthreads();
    mark(2);
    for (int e = tid; e < n; e += N_TH) {
        uint32_t u = sum_start(G);
#pragma unroll
        for (int k = 0; k < N_TH / 32; k++) u += (uint32_t)part[k][e];
        const int tk = list[(size_t)e * mine];
        zs[e] = sum_out(u, m.grid[tk], sx), is[e] = tk;
    }
    __syncthreads();
    mark(3);
    auto give = [&](int k, float z, int t) { if (rank) st8v(words(rank, l) + k, __float_as_uint(z), (uint32_t)t); else val[k] = z, id[k] = t; };
    for (int e = tid; e < n; e += N_TH) {
        int k = 0;
        for (int i = 0; i < n; i++) k += zs[i] > zs[e] || (zs[i] == zs[e] && is[i] < is[e]);
        if (k < CANDS) give(k, zs[e], is[e]);
    }
    if (tid < CANDS && tid >= n) give(tid, -1e38f, (rank * mine + l) * CANDS + tid);
    mark(4);
    if (stamp && blockIdx.x == 0 && tid == 0) stamp[7] = n;
}

}  // namespace gl
