// The sampling rule (../sample_rule.h) over the logits of a step's rows: one block of 512 threads per row.
#pragma once
#include "../config.h"
#include "../sample_rule.h"
#include "format.cuh"

namespace gl {

using u64 = unsigned long long;                              // the type of atomicAdd
constexpr int S_TH = 512, S_BINS = 2048, S_LIST = 1024;       // bins of 1/64 below the largest z; entries of the bin a cut falls into
constexpr float S_OUT = -1e30f;                               // masked, banned

// the block's best (value, id), ties to the lowest id
DI void s_best(float& v, int& id, float* sv, int* si) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        const int j = __shfl_xor_sync(0xffffffffu, id, o);
        if (u > v || (u == v && j < id)) v = u, id = j;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = v, si[threadIdx.x >> 5] = id;
    __syncthreads();
    v = -1e38f, id = 1 << 30;
    for (int k = 0; k < S_TH / 32; k++) if (sv[k] > v || (sv[k] == v && si[k] < id)) v = sv[k], id = si[k];
    __syncthreads();
}
// Walks over a histogram in shared memory, for all bins at once. As loops they are chains of dependent loads, 25 to 80 cycles a step (bench/results/glimmer/drafter2_runs.md, B7 to B9).
// The least bin up to which `want` are counted (bins [nb], nb <= S_TH), `none` if there is none: by all threads of the block, a thread a bin. wsum, wmin: [S_TH / 32] of shared memory
DI int s_reach(const int* bins, int nb, int want, int none, int* wsum, int* wmin) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int c = tid < nb ? bins[tid] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, c, o); if (lane >= o) c += v; }
    if (lane == 31) wsum[w] = c;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) if (i < w) c += wsum[i];
    int b = tid < nb && c >= want ? tid : none;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) b = min(b, __shfl_xor_sync(0xffffffffu, b, o));
    if (lane == 0) wmin[w] = b;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) b = min(b, wmin[i]);
    __syncthreads();
    return b;
}
// The first bin b of S_BINS at which the mass before it + its own reaches km, or the count kc; what lies before it. A thread has S_BINS / S_TH bins behind each other and the
// sums of all bins before them by a prefix over the block; the thread of the least such bin writes. cut = S_BINS: none, base and basec the whole sums.
// wm, wc, wb: [S_TH / 32] of shared memory
DI void s_find(const unsigned long long* mass, const uint32_t* cnt, uint32_t kc, unsigned long long km, unsigned long long* wm, uint32_t* wc, int* wb, int& cut, unsigned long long& base, uint32_t& basec) {
    constexpr int PER = S_BINS / S_TH;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    unsigned long long m[PER], a = 0;
    uint32_t n[PER], c = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) m[i] = mass[tid * PER + i], n[i] = cnt[tid * PER + i], a += m[i], c += n[i];
    const unsigned long long own = a;
    const uint32_t ownc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long u = __shfl_up_sync(0xffffffffu, a, o);
        const uint32_t v = __shfl_up_sync(0xffffffffu, c, o);
        if (lane >= o) a += u, c += v;
    }
    if (lane == 31) wm[w] = a, wc[w] = c;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) if (i < w) a += wm[i], c += wc[i];
    unsigned long long all = a;                              // (of thread S_TH - 1: the whole sums)
    uint32_t allc = c;
    a -= own, c -= ownc;                                     // before this thread's bins
    int b = S_BINS;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        if (b == S_BINS && (a + m[i] >= km || c + n[i] >= kc)) b = tid * PER + i;
        if (b == S_BINS) a += m[i], c += n[i];
    }
    int least = b;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) least = min(least, __shfl_xor_sync(0xffffffffu, least, o));
    if (lane == 0) wb[w] = least;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S_TH / 32; i++) least = min(least, wb[i]);
    if (least < S_BINS ? b == least : tid == S_TH - 1) cut = least, base = least < S_BINS ? a : all, basec = least < S_BINS ? c : allc;
    __syncthreads();
}
static_assert(S_BINS % S_TH == 0, "whole bins a thread");

DI u64 s_mass(float d) { return d < 32.f ? (u64)(__expf(-d) * 4294967296.f) : 0ull; }

DI float s_cap(float z) { return SOFTCAP * tanhf(z * (OUT_MULT / SOFTCAP)); }

constexpr int S_GRP = 64, S_NG = VOCAB / S_GRP, S_CAND = 1536, S_DS = 64;   // tokens of a group; groups; tokens the short way can hold; its distances: 1/2, 1, .. 32
static_assert(S_NG * 4 <= S_BINS * 8 && S_NG * 2 <= S_BINS * 4, "the groups fit into the bins' memory");

// z: raw logits [rows][VOCAB], overwritten by v of the rule for rows that took the long way. in: the step's token ids (a row's drafts before it).
// amax: of the head's input rows, NaN: not finite. out[row]: the token, VOCAB: no valid logits, -1: the kept set's edge lies among more than S_LIST tokens; the caller applies the rule to v on the host
//
// The rule looks at the kept set and at the bins of the tokens around its edge. The short way (top_k set, no bias, penalties, masks) finds the
// tokens within a distance of the largest that holds at least top_k of them, by the largest logit of every 64, and applies the rule to these; the
// long way applies it to all tokens. Both give the same token.
// SERIAL: the walks over the bins as loops (the form before; for the bench)
template <bool SERIAL> __global__ void __launch_bounds__(S_TH) k_sample(float* __restrict__ z, const float* __restrict__ amax, const SampleRow* __restrict__ rows, const int* __restrict__ in, const uint32_t* __restrict__ masks, int* __restrict__ out) {
    __shared__ u64 mass[S_BINS];
    __shared__ uint32_t cnt[S_BINS];
    __shared__ float lv[S_LIST], sv[S_TH / 32], cv[S_CAND];
    __shared__ int li[S_LIST], si[S_TH / 32], ln, cut, ci[S_CAND], within[S_DS];
    __shared__ u64 base, wm[S_TH / 32];
    __shared__ uint32_t basec, wc[S_TH / 32];
    __shared__ int wb[S_TH / 32];
    const int tid = threadIdx.x, row = blockIdx.x;
    const SampleRow r = rows[row];
    if ((__float_as_uint(amax[row]) & 0x7f800000u) == 0x7f800000u) { if (tid == 0) out[row] = VOCAB; return; }   // the residual was not finite
    float* v = z + (size_t)row * VOCAB;
    const uint32_t* mk = r.mask >= 0 ? masks + (size_t)r.mask * (VOCAB / 32) : nullptr;
    const bool plain = !r.bias && !r.count && !mk && !r.bans;
    // The rule for it > 0 over the tokens `each` names: each(f) calls f(v, id) for this thread's share. m, mi: the largest one. False: the edge's bin is too full
    auto rule = [&](const auto& each, float m, int mi) -> bool {
    // ---- mass and count by distance from the largest
    const bool cuts = r.top_p < 1.f || r.top_k > 0;
    int edge = S_BINS;                                        // bins before it are kept as a whole
    int kept_in_edge = 0;                                     // of the edge's bin: the first ones of its list in rank order
    if (cuts) {
        for (int i = tid; i < S_BINS; i += S_TH) mass[i] = 0, cnt[i] = 0;
        __syncthreads();
        each([&](float x, int) {
            const float d = (m - x) * r.it;
            if (d < 32.f) { const int b = (int)(d * 64.f); atomicAdd(mass + b, s_mass(d)), atomicAdd(cnt + b, 1u); }
        });
        __syncthreads();
        // the bin in which the running count reaches `kc` or the running mass `km`; base, basec: what lies before it
        auto find = [&](uint32_t kc, u64 km) {
            if (!SERIAL) { if (tid == 0) ln = 0; s_find(mass, cnt, kc, km, wm, wc, wb, cut, base, basec); }
            else if (tid == 0) {
                u64 a = 0;
                uint32_t c = 0;
                int b = 0;
                for (; b < S_BINS; b++) { if (a + mass[b] >= km || c + cnt[b] >= kc) break; a += mass[b], c += cnt[b]; }
                cut = b, base = a, basec = c, ln = 0;
            }
            __syncthreads();
            if (cut == S_BINS) return;
            each([&](float x, int i) {
                const float d = (m - x) * r.it;
                if (d < 32.f && (int)(d * 64.f) == cut) { const int k = atomicAdd(&ln, 1); if (k < S_LIST) lv[k] = x, li[k] = i; }
            });
            __syncthreads();
        };
        // rank of entry e of the list, and the mass of those before it
        auto rank = [&](int e, u64& a) {
            int k = 0;
            a = 0;
            for (int j = 0; j < ln; j++) if (lv[j] > lv[e] || (lv[j] == lv[e] && li[j] < li[e])) k++, a += s_mass((m - lv[j]) * r.it);
            return k;
        };
        u64 total = 0;                                   // mass of the top_k set
        const uint32_t kc = r.top_k > 0 ? (uint32_t)r.top_k : ~0u;
        find(kc, ~0ull);
        if (cut < S_BINS && ln > S_LIST) return false;
        const int kbin = cut, room = kc == ~0u ? 0 : (int)(kc - basec);   // of the bin kbin the best `room` entries belong to the set
        if (cut == S_BINS) total = base;
        else {
            u64 a = 0;
            for (int e = tid; e < ln; e += S_TH) { u64 t; if (rank(e, t) < room) a += s_mass((m - lv[e]) * r.it); }
            __syncthreads();
            if (tid == 0) mass[S_BINS - 1] = 0;               // no longer needed: scratch of the sum (the bin kbin is found below by its own list)
            __syncthreads();
            if (a) atomicAdd(mass + S_BINS - 1, a);
            __syncthreads();
            total = base + mass[S_BINS - 1];
        }
        edge = kbin, kept_in_edge = room;
        if (r.top_p < 1.f) {
            __syncthreads();
            const u64 want = max((u64)1, (u64)((double)total * (double)r.top_p));
            // the set ends inside the first bins whose mass reaches `want`; never behind the top_k set
            if (tid == 0 && kbin < S_BINS) { mass[kbin] = total - base, cnt[kbin] = room; if (kbin != S_BINS - 1) mass[S_BINS - 1] = 0; }
            __syncthreads();
            find(~0u, want);
            if (cut < S_BINS && ln > S_LIST) return false;
            if (cut <= kbin && cut < S_BINS) {
                __syncthreads();
                int n = 0;                                    // an entry belongs to the set while the mass before it is below `want`
                for (int e = tid; e < ln; e += S_TH) { u64 t; const int k = rank(e, t); if (base + t < want && (cut < kbin || k < room)) n++; }
                if (tid == 0) si[0] = 0;
                __syncthreads();
                if (n) atomicAdd(si, n);
                __syncthreads();
                edge = cut, kept_in_edge = si[0];
                __syncthreads();
            }
        }
    }
    // ---- the largest z + noise of the kept set. Rounded step by step (no fused operation), as the host's copy of the rule does
    const float floor_z = r.min_p > 0.f ? m * r.it + ln_pos(min(r.min_p, 1.f)) : -1e38f;
    float b = -1e38f;
    int bi = 1 << 30;
    auto take = [&](float x, int i) {
        const float y = __fmul_rn(x, r.it);
        if (x <= S_OUT || y < floor_z) return;
        const float g = __fadd_rn(y, gumbel(r.key, (uint32_t)i));
        if (g > b || (g == b && i < bi)) b = g, bi = i;
    };
    each([&](float x, int i) {
        const float d = (m - x) * r.it;
        if (!cuts || (d < 32.f && (int)(d * 64.f) < edge)) take(x, i);
    });
    if (cuts && edge < S_BINS)                                // the list still holds the edge's bin
        for (int e = tid; e < ln; e += S_TH) {
            int k = 0;
            for (int j = 0; j < ln; j++) k += lv[j] > lv[e] || (lv[j] == lv[e] && li[j] < li[e]);
            if (k < kept_in_edge) take(lv[e], li[e]);
        }
    __syncthreads();
    s_best(b, bi, sv, si);
    if (tid == 0) out[row] = bi < VOCAB ? bi : mi;
    return true;
    };

    // ---- the short way
    if (r.it > 0.f && plain && r.top_k > 0) {
        float* const gm = reinterpret_cast<float*>(mass);     // largest logit of a group
        uint16_t* const near = reinterpret_cast<uint16_t*>(cnt);   // groups that may hold a token of the set
        float top = -1e38f;
        int at = 0;
        for (int g = tid; g < S_NG; g += S_TH) {
            float x = -1e38f;
#pragma unroll
            for (int i = 0; i < S_GRP / 4; i++) { const float4 f = reinterpret_cast<const float4*>(v + (size_t)g * S_GRP)[i]; x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
            gm[g] = x;
            if (x > top) top = x, at = g;
        }
        if (tid < S_DS) within[tid] = 0;
        if (tid == 0) ln = cut = 0;
        s_best(top, at, sv, si);
        const float m0 = s_cap(top);
        for (int g = tid; g < S_NG; g += S_TH) {              // the margin of 0.01, here and below: s_cap need not be monotonic in its last bit
            const float d = (m0 - s_cap(gm[g])) * r.it + 0.01f;
            if (d < 0.5f * S_DS) atomicAdd(within + (int)(d * 2.f), 1);
        }
        __syncthreads();
        int q = 0;
        if (SERIAL) for (int c = 0; q < S_DS && (c += within[q]) < r.top_k; q++) {}
        else q = s_reach(within, S_DS, r.top_k, S_DS, si, wb);
        if (q < S_DS) {
            const float D = 0.5f * (q + 1) + 0.01f;           // whole bins of the rule
            for (int g = tid; g < S_NG; g += S_TH) if ((m0 - s_cap(gm[g])) * r.it < D) near[atomicAdd(&ln, 1)] = (uint16_t)g;
            __syncthreads();
            float m = -1e38f;
            int mi = 1 << 30;
            for (int e = tid; e < ln * S_GRP; e += S_TH) {
                const int i = near[e / S_GRP] * S_GRP + e % S_GRP;
                const float x = s_cap(v[i]);
                if (!((m0 - x) * r.it < D)) continue;
                const int k = atomicAdd(&cut, 1);
                if (k < S_CAND) cv[k] = x, ci[k] = i;
                if (x > m || (x == m && i < mi)) m = x, mi = i;
            }
            __syncthreads();
            const int n = cut;
            s_best(m, mi, sv, si);
            if (n <= S_CAND && rule([&](const auto& f) { for (int k = tid; k < n; k += S_TH) f(cv[k], ci[k]); }, m, mi)) return;
        }
        __syncthreads();
    }
    // ---- v and the largest one
    float m = -1e38f;
    int mi = 1 << 30;
    for (int i = tid; i < VOCAB; i += S_TH) {
        float x = v[i];
        if (r.it > 0.f || !plain) {
            x = s_cap(x);
            if (r.bias) x += r.bias[i];
            if (r.count) {
                int c = r.count[i];
                for (int k = 0; k < r.before; k++) c += in[row - k] == i;   // the drafts verified before this row's token
                if (c) x -= r.frequency * c + r.presence;
            }
            if (mk && !(mk[i >> 5] >> (i & 31) & 1)) x = S_OUT;
            for (int k = 0; k < r.bans; k++) if (r.ban[k] == i) x = S_OUT;
            v[i] = x;
        }
        if (x > m) m = x, mi = i;
    }
    s_best(m, mi, sv, si);
    if (!(r.it > 0.f)) { if (tid == 0) out[row] = mi; return; }
    if (!rule([&](const auto& f) { for (int i = tid; i < VOCAB; i += S_TH) f(v[i], i); }, m, mi) && tid == 0) out[row] = -1;
}

}  // namespace gl
