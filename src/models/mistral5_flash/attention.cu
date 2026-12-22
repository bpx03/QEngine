#include <algorithm>
#include <atomic>
// Sparse MQA with the KV cache split by position over the TP ranks (see m5_attn.h).
#include "attention.h"
#include <cfloat>
#include <cstdlib>

namespace m5 {
__device__ __forceinline__ float aw_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ int own_of(int p, int R) { return (p / KB) % R; }
__device__ __forceinline__ int loc_of(int p, int R) { return (p / (KB * R)) * KB + (p % KB); }
__device__ __forceinline__ int glob_of(int j, int r, int R) { return ((j / KB) * R + r) * KB + (j % KB); }
__device__ __forceinline__ int nloc_d(int L, int r, int R) {
    const int full = L / (KB * R) * KB;
    const int rem = L % (KB * R) - r * KB;
    return full + (rem < 0 ? 0 : (rem > KB ? KB : rem));
}
__device__ __forceinline__ unsigned fkey2(float f) {  // order-preserving float -> uint (as topk_rows_k)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// K, V rows of the new tokens -> the owner rank's local cache
__global__ void kv_store_k(const float* __restrict__ qkv, int ld, int koff, bf16* kc, bf16* vc, int ring, bf16* hk, bf16* hv, int pos0,
                           const int* dpos, int rank, int R) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, d = threadIdx.x, p = pos0 + t;
    if (own_of(p, R) != rank) return;
    const size_t j = (size_t)loc_of(p, R);
    const bf16 k = __float2bfloat16(qkv[(size_t)t * ld + koff + d]), v = __float2bfloat16(qkv[(size_t)t * ld + koff + HD + d]);
    if (ring) {
        const size_t s = j % (size_t)ring;
        kc[s * HD + d] = k;
        vc[s * HD + d] = v;
        hk[j * HD + d] = k;  // write-through to host RAM
        hv[j * HD + d] = v;
    } else {
        kc[j * HD + d] = k;
        vc[j * HD + d] = v;
    }
}
void k_kv_store(const float* qkv, int ld, int koff, int T, bf16* kc, bf16* vc, int ring, bf16* hk, bf16* hv, int pos0, const int* dpos, int rank,
                int R, cudaStream_t st) {
    kv_store_k<<<T, HD, 0, st>>>(qkv, ld, koff, kc, vc, ring, hk, hv, pos0, dpos, rank, R);
}
// warp per (row, selected entry) older than the ring: K and V row (2 x 512 B) from mapped host RAM -> stage
__global__ void __launch_bounds__(256) stage_old_k(const bf16* __restrict__ hk, const bf16* __restrict__ hv, int ring, const int* __restrict__ sel,
                                                   const int* __restrict__ nsel, int t0, int tc, int tend, int pos0, const int* dpos, int rank, int R,
                                                   bf16* __restrict__ stage) {
    if (dpos) pos0 = *dpos;
    // rows below jlo come from host RAM: they left the ring, or sit within RING_GUARD of its edge, where a rejected
    // draft row (written ring positions ahead, then rolled back) may have overwritten them
    const int jlo = nloc_d(pos0 + tend, rank, R) - (ring - RING_GUARD);
    if (jlo <= 0) return;
    const int l = threadIdx.x & 31;
    const long total = (long)tc * ITOPK, stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int tt = (int)(gw / ITOPK), i = (int)(gw - (long)tt * ITOPK), t = t0 + tt;
        if (i >= nsel[t]) continue;
        const int j = sel[(size_t)t * ITOPK + i];
        if (j >= jlo) continue;
        const uint4* ks = reinterpret_cast<const uint4*>(hk + (size_t)j * HD);
        const uint4* vs = reinterpret_cast<const uint4*>(hv + (size_t)j * HD);
        uint4* o = reinterpret_cast<uint4*>(stage + ((size_t)tt * ITOPK + i) * 2 * HD);
        o[l] = ks[l];  // 32 lanes x 16 B = one 256-element BF16 row
        o[32 + l] = vs[l];
    }
}
void k_stage_old(const bf16* hk, const bf16* hv, int ring, const int* sel, const int* nsel, int t0, int tc, int tend, int pos0, const int* dpos,
                 int rank, int R, bf16* stage, cudaStream_t st) {
    stage_old_k<<<82 * 4, 256, 0, st>>>(hk, hv, ring, sel, nsel, t0, tc, tend, pos0, dpos, rank, R, stage);
}
// indexer key -> LayerNorm -> owner's local cache; head weights for every row on every rank
__global__ void ikey_store_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* ikc, int pos0,
                             const int* dpos, int rank, int R, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x, p = pos0 + t;
    const float* r = kw + (size_t)t * ldk;
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
    if (own_of(p, R) != rank) return;
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = aw_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(aw_sum(v) / IHD + IEPS);
    const size_t j = (size_t)loc_of(p, R);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        ikc[j * IHD + d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}
void k_ikey_store(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikc, int pos0, const int* dpos, int rank, int R, float* wts,
                  cudaStream_t st) {
    ikey_store_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikc, pos0, dpos, rank, R, wts);
}
__global__ void pack_q_k(const float* __restrict__ qkv, int ld, int n, int rs, float* __restrict__ s1) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s1[(size_t)t * rs + i] = qkv[(size_t)t * ld + i];
}
void k_pack_q(const float* qkv, int ld, int nq, int T, float* s1, cudaStream_t st) { pack_q_k<<<T, 256, 0, st>>>(qkv, ld, nq * HD, aw1_of(nq), s1); }

// sc[t][j] = sum_h wts[t][h] * relu(q[t][h] . k_j) over this rank's local keys (same arithmetic as the single-card
// kernel, so the selected set is the same); -FLT_MAX for keys past the row's position. Grid-stride: graph-safe.
__global__ void __launch_bounds__(256) iscore_local_k(const float* __restrict__ iq, const float* __restrict__ wts, const bf16* __restrict__ ikc,
                                                      int T, int pos0, const int* dpos, int rank, int R, int lds, float* __restrict__ sc) {
    if (dpos) pos0 = *dpos;
    const int n = nloc_d(pos0 + T, rank, R);
    const long total = (long)T * n;
    const int l = threadIdx.x & 31;
    const long stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int t = (int)(gw / n), j = (int)(gw - (long)t * n);
        const int g = glob_of(j, rank, R);
        float tot = -FLT_MAX;
        if (g <= pos0 + t) {
            float kk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) kk[i] = __bfloat162float(ikc[(size_t)j * IHD + l + 32 * i]);
            tot = 0.f;
            for (int h = 0; h < IH; h++) {
                const float* q = iq + ((size_t)t * IH + h) * IHD;
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) d += q[l + 32 * i] * kk[i];
                d = aw_sum(d);
                tot += wts[(size_t)t * IH + h] * fmaxf(d, 0.f);
            }
        }
        if (l == 0) sc[(size_t)t * lds + j] = tot;
    }
}
void k_iscore_local(const float* iq, const float* wts, const bf16* ikc, int T, int pos0, const int* dpos, int rank, int R, int lds, float* sc,
                    cudaStream_t st) {
    iscore_local_k<<<82 * 16, 256, 0, st>>>(iq, wts, ikc, T, pos0, dpos, rank, R, lds, sc);
}
// local top-ITOPK per row (exact radix select); candidates -> s1 row: keys at [nq*HD, +ITOPK), global positions after them.
// Masked keys (-FLT_MAX) get position -1; fewer than ITOPK local keys: the rest is padding (key 0, position -1).
// Uses a 1-pass 11-bit top histogram (2048 bins = 8 KB SMEM) to isolate the threshold bucket on the first HBM scan:
// when the split bucket has <= 4096 keys (99.9%+ of real rows), Pass 2 writes all strictly-greater winners directly and
// gathers only the split bucket into SMEM, finishing the remaining 21 bits purely in SMEM (2 HBM scans instead of 5!).
// Massive-tie inputs (>4096 in the split bucket) fall back cleanly to 3x7-bit HBM passes (100% bit-exact for all inputs).
__global__ void __launch_bounds__(1024) topk_local_k(const float* __restrict__ sc, int lds, int T, int pos0, const int* dpos, int rank, int R,
                                                    int qoff, float* __restrict__ s1, int rs) {
    if (dpos) pos0 = *dpos;
    const int n = nloc_d(pos0 + T, rank, R);
    const int t = blockIdx.x;
    const float* r = sc + (size_t)t * lds;
    unsigned* key = reinterpret_cast<unsigned*>(s1 + (size_t)t * rs + qoff);
    int* pos = reinterpret_cast<int*>(s1 + (size_t)t * rs + qoff + ITOPK);
    if (n <= ITOPK) {
        for (int i = threadIdx.x; i < ITOPK; i += 1024) {
            if (i < n) {
                const float v = r[i];
                key[i] = fkey2(v);
                pos[i] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            } else {
                key[i] = 0u;
                pos[i] = -1;
            }
        }
        return;
    }
    constexpr int TOP_BINS = 2048, BUCKET_CAP = 4096;
    __shared__ unsigned hist[TOP_BINS];
    __shared__ unsigned wsum[32];
    __shared__ unsigned bkey[BUCKET_CAP];
    __shared__ int bpos[BUCKET_CAP];
    __shared__ unsigned top_bin_s, acc_gt_s, need_s, bcnt_s, prefix_s, cnt_gt, cnt_eq;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wbase0 = threadIdx.x - lane;

    // Pass 1: 11-bit top histogram (bits 31..21) over all n keys in HBM
    for (int i = threadIdx.x; i < TOP_BINS; i += 1024) hist[i] = 0u;
    __syncthreads();
    for (int b0 = wbase0; b0 < n; b0 += 1024) {
        const int i = b0 + lane;
        const bool ok = i < n;
        const unsigned bin = ok ? (fkey2(r[i]) >> 21) : 0u;
        const unsigned act = __ballot_sync(0xffffffffu, ok);
        if (ok) {
            const unsigned same = __match_any_sync(act, bin);
            if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
        }
    }
    __syncthreads();

    // Two-level descending prefix scan over 2048 bins (each warp covers 64 descending bins)
    {
        const int b_hi = (TOP_BINS - 1) - 2 * threadIdx.x;
        unsigned s = hist[b_hi] + hist[b_hi - 1];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) wsum[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned acc = 0u;
        int w_hit = 0;
        for (; w_hit < 31; w_hit++) {
            if (acc + wsum[w_hit] >= ITOPK) break;
            acc += wsum[w_hit];
        }
        int b = (TOP_BINS - 1) - w_hit * 64;
        const int b_end = b - 63;
        for (; b > b_end; b--) {
            if (acc + hist[b] >= ITOPK) break;
            acc += hist[b];
        }
        top_bin_s = (unsigned)b;
        acc_gt_s = acc;
        need_s = ITOPK - acc;
        bcnt_s = hist[b];
        cnt_gt = 0u;
        cnt_eq = 0u;
    }
    __syncthreads();

    const unsigned top_bin = top_bin_s;
    const unsigned acc_gt = acc_gt_s;
    unsigned need = need_s;
    const unsigned bcnt = bcnt_s;

    if (bcnt <= BUCKET_CAP) {
        // Fast path (2 total HBM reads): write strictly-greater bins directly; gather split bucket into SMEM
        for (int i = threadIdx.x; i < n; i += 1024) {
            const float v = r[i];
            const unsigned k = fkey2(v);
            const unsigned bin = k >> 21;
            if (bin > top_bin) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[s] = k;
                pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            } else if (bin == top_bin) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                bkey[s] = k;
                bpos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
        __syncthreads();

        // Exact 3x7-bit radix select purely in SMEM over bkey[0..bcnt-1] (0 HBM reads!)
        unsigned prefix = top_bin << 21;
        for (int pass = 0; pass < 3; pass++) {
            const int shift = 14 - 7 * pass;
            if (threadIdx.x < 128) hist[threadIdx.x] = 0u;
            __syncthreads();
            const unsigned maskhi = 0xffffffffu << (shift + 7);
            for (int b0 = wbase0; b0 < (int)bcnt; b0 += 1024) {
                const int i = b0 + lane;
                bool match = false;
                unsigned bin = 0u;
                if (i < (int)bcnt) {
                    const unsigned k = bkey[i];
                    if ((k & maskhi) == (prefix & maskhi)) {
                        match = true;
                        bin = (k >> shift) & 127u;
                    }
                }
                const unsigned act = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const unsigned same = __match_any_sync(act, bin);
                    if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned acc = 0u;
                int b = 127;
                for (; b > 0; b--) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                prefix_s = prefix | ((unsigned)b << shift);
                need_s = need - acc;
            }
            __syncthreads();
            prefix = prefix_s;
            need = need_s;
        }
        if (threadIdx.x == 0) { cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        const unsigned ngt_b = (ITOPK - acc_gt) - need;
        for (int i = threadIdx.x; i < (int)bcnt; i += 1024) {
            const unsigned k = bkey[i];
            if (k > prefix) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[acc_gt + s] = k;
                pos[acc_gt + s] = bpos[i];
            } else if (k == prefix) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                if (s < need) {
                    key[acc_gt + ngt_b + s] = k;
                    pos[acc_gt + ngt_b + s] = bpos[i];
                }
            }
        }
        return;
    }

    // Degenerate massive-tie fallback (>4096 keys in split bucket): finish remaining 3x7-bit passes on HBM
    unsigned prefix = top_bin << 21;
    for (int pass = 0; pass < 3; pass++) {
        const int shift = 14 - 7 * pass;
        if (threadIdx.x < 128) hist[threadIdx.x] = 0u;
        __syncthreads();
        const unsigned maskhi = 0xffffffffu << (shift + 7);
        for (int b0 = wbase0; b0 < n; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < n) {
                const unsigned k = fkey2(r[i]);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 127u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0u;
            int b = 127;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x == 0) { cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    const unsigned ngt = ITOPK - need;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = r[i];
        const unsigned k = fkey2(v);
        if (k > prefix) {
            const unsigned s = atomicAdd(&cnt_gt, 1u);
            key[s] = k;
            pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
        } else if (k == prefix) {
            const unsigned s = atomicAdd(&cnt_eq, 1u);
            if (s < need) {
                key[ngt + s] = k;
                pos[ngt + s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
    }
}
void k_topk_local(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* s1, cudaStream_t st) {
    const int hq = NHQ / R;
    topk_local_k<<<T, 1024, 0, st>>>(sc, lds, T, pos0, dpos, rank, R, hq * HD, s1, aw1_of(hq));
}
void k_topk_cand(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* c1, cudaStream_t st) {
    topk_local_k<<<T, 1024, 0, st>>>(sc, lds, T, pos0, dpos, rank, R, 0, c1, CW);
}
// global top-ITOPK of the R candidate lists of a row; this rank keeps its own winners as local row indices.
// Ties at the threshold go to lower ranks first, then lower list index (every rank computes the same split).
__global__ void __launch_bounds__(1024) topk_merge_k(const float* __restrict__ g1, int T, int rank, int R, int qoff, int rs, int* __restrict__ sel,
                                                    int* __restrict__ nsel, int det) {
    const int t = blockIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt;
    __shared__ int ties[MAXG];
    const int N = R * ITOPK;
    auto K = [&](int i) { return reinterpret_cast<const unsigned*>(g1 + ((size_t)(i / ITOPK) * T + t) * rs + qoff)[i % ITOPK]; };
    unsigned prefix = 0, need = ITOPK;
    const int lane = threadIdx.x & 31;
    const int wbase0 = threadIdx.x - lane;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < N; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < N) {
                const unsigned k = K(i);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x < MAXG) ties[threadIdx.x] = 0;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024)
        if (K(i) == prefix) atomicAdd(&ties[i / ITOPK], 1);
    __syncthreads();
    int before = 0;  // ties held by lower ranks
    for (int c = 0; c < rank; c++) before += ties[c];
    const unsigned* mk = reinterpret_cast<const unsigned*>(g1 + ((size_t)rank * T + t) * rs + qoff);
    const int* mp = reinterpret_cast<const int*>(g1 + ((size_t)rank * T + t) * rs + qoff + ITOPK);
    for (int i = threadIdx.x; i < ITOPK; i += 1024) {
        const unsigned k = mk[i];
        bool take = k > prefix;
        if (!take && k == prefix && before < (int)need) {
            int idx = before;  // order among the ties: lower ranks, then lower list index
            for (int j = 0; j < i; j++) idx += mk[j] == prefix;
            take = idx < (int)need;
        }
        const int p = mp[i];
        if (take && p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = loc_of(p, R);
    }
    __syncthreads();
    if (threadIdx.x == 0) nsel[t] = (int)cnt;
    if (det) {  // bitonic sort of the row's selection (ascending local row), padded to ITOPK
        __shared__ int sv[ITOPK];
        const int n = (int)cnt;
        for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= ITOPK; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                    const int ix = i ^ j;
                    if (ix > i) {
                        const bool up = (i & k) == 0;
                        const int x = sv[i], y = sv[ix];
                        if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                    }
                }
                __syncthreads();
            }
        for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
    }
}
void k_topk_merge(const float* g1, int T, int rank, int R, int* sel, int* nsel, cudaStream_t st) {
    static const int det = getenv("M5_DET_SEL") && atoi(getenv("M5_DET_SEL"));
    const int hq = NHQ / R;
    topk_merge_k<<<T, 1024, 0, st>>>(g1, T, rank, R, hq * HD, aw1_of(hq), sel, nsel, det);
}
// partial attention of one (row, head) over this rank's keys: unnormalized o = sum exp(s - m) v, m = max s, l = sum exp(s - m)
__global__ void __launch_bounds__(256) mqa_partial_k(const float* __restrict__ g1, int T, int t0, int tend, int pos0, const int* dpos, int rank, int R, int hq,
                                                     const bf16* __restrict__ kc, const bf16* __restrict__ vc, int ring, const bf16* __restrict__ stage,
                                                     const int* __restrict__ sel, const int* __restrict__ nsel, int dense, float* __restrict__ s2) {
    if (dpos) pos0 = *dpos;
    const int jlo = ring ? nloc_d(pos0 + tend, rank, R) - (ring - RING_GUARD) : 0;
    extern __shared__ float sm[];  // [HD] q, [ITOPK] scores, [32] red
    float* qs = sm;
    float* sc = sm + HD;
    float* red = sc + ITOPK;
    const int tt = blockIdx.x / NHQ, h = blockIdx.x - tt * NHQ, t = t0 + tt;
    const int p = pos0 + t, src = h / hq, hh = h - src * hq;
    auto krow = [&](int i, int j) -> const bf16* {
        if (!ring) return kc + (size_t)j * HD;
        if (j >= jlo) return kc + (size_t)(j % ring) * HD;
        return stage + ((size_t)tt * ITOPK + i) * 2 * HD;
    };
    auto vrow = [&](int i, int j) -> const bf16* {
        if (!ring) return vc + (size_t)j * HD;
        if (j >= jlo) return vc + (size_t)(j % ring) * HD;
        return stage + ((size_t)tt * ITOPK + i) * 2 * HD + HD;
    };
    const int nk = dense ? nloc_d(p + 1, rank, R) : nsel[t];
    qs[threadIdx.x] = g1[((size_t)src * T + t) * aw1_of(hq) + hh * HD + threadIdx.x];
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float mx = -FLT_MAX;
    for (int i = w; i < nk; i += 8) {
        const int j = dense ? i : sel[(size_t)t * ITOPK + i];
        const bf16* kr = krow(i, j);
        float d = 0.f;
#pragma unroll
        for (int q = 0; q < HD / 32; q++) d += qs[l + 32 * q] * __bfloat162float(kr[l + 32 * q]);
        d = aw_sum(d) * 0.0625f;  // HD^-0.5
        if (l == 0) sc[i] = d;
        mx = fmaxf(mx, d);
    }
    if (l == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < nk; i += 256) {
        const float e = __expf(sc[i] - mx);
        sc[i] = e;
        sum += e;
    }
    sum = aw_sum(sum);
    if (l == 0) red[w] = sum;
    __syncthreads();
    sum = 0.f;
    for (int i = 0; i < 8; i++) sum += red[i];
    float acc = 0.f;
    for (int i = 0; i < nk; i++) {
        const int j = dense ? i : sel[(size_t)t * ITOPK + i];
        acc += sc[i] * __bfloat162float(vrow(i, j)[threadIdx.x]);
    }
    float* o = s2 + ((size_t)t * NHQ + h) * (HD + 2);
    o[threadIdx.x] = acc;
    if (threadIdx.x == 0) { o[HD] = nk ? mx : -FLT_MAX; o[HD + 1] = nk ? sum : 0.f; }
}
void k_mqa_partial(const float* g1, int T, int t0, int tc, int tend, int pos0, const int* dpos, int rank, int R, int hq, const bf16* kc, const bf16* vc,
                   int ring, const bf16* stage, const int* sel, const int* nsel, int dense, float* s2, cudaStream_t st) {
    const size_t smem = (HD + ITOPK + 32) * sizeof(float);
    mqa_partial_k<<<tc * NHQ, 256, smem, st>>>(g1, T, t0, tend, pos0, dpos, rank, R, hq, kc, vc, ring, stage, sel, nsel, dense, s2);
}
// this rank's heads: merge the R partial softmaxes
__global__ void mqa_combine_k(const float* __restrict__ g2, int T, int rank, int R, int hq, bf16* __restrict__ out) {
    const int t = blockIdx.x / hq, hh = blockIdx.x - t * hq, h = rank * hq + hh, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < R; c++) M = fmaxf(M, g2[(((size_t)c * T + t) * NHQ + h) * (HD + 2) + HD]);
    float den = 0.f, acc = 0.f;
    for (int c = 0; c < R; c++) {
        const float* o = g2 + (((size_t)c * T + t) * NHQ + h) * (HD + 2);
        if (o[HD] == -FLT_MAX) continue;
        const float wgt = expf(o[HD] - M);
        den += wgt * o[HD + 1];
        acc += wgt * o[d];
    }
    out[(size_t)t * hq * HD + hh * HD + d] = __float2bfloat16(den > 0.f ? acc / den : 0.f);
}
void k_mqa_combine(const float* g2, int T, int rank, int R, int hq, bf16* out, cudaStream_t st) {
    mqa_combine_k<<<T * hq, HD, 0, st>>>(g2, T, rank, R, hq, out);
}
// ---- replicated recent cache (L <= kv_rep): every rank holds every row, attends for its own heads, no host exchange ----
// One block per (key chunk, row, head-group of BH heads): BH = 8 for R in {1,2,4} (hq = 32/16/8 -> 4/2/1 groups),
// BH = 4 for R = 8 (hq = 4 -> 1 group). Keeps shared memory <= 8 KB and zero register spills across all R in {1,2,4,8}.
constexpr int RCH = 64, RNCH = ITOPK / RCH;
template <int BH>
__global__ void __launch_bounds__(256) mqa_rep_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
                                                 int pos0, const int* dpos, const int* __restrict__ sel, const int* __restrict__ nsel, int dense,
                                                 float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ int sj[RCH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int nk = dense ? pos0 + t + 1 : nsel[t], i0 = c * RCH, n = min(RCH, nk - i0);
    float* out = part + (((size_t)t * RNCH + c) * hq + (size_t)h0) * (HD + 2);
    if (n <= 0) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < RCH) sj[threadIdx.x] = threadIdx.x < n ? (dense ? i0 + threadIdx.x : sel[(size_t)t * ITOPK + i0 + threadIdx.x]) : 0;
    __syncthreads();
    {
        uint4 kv[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i < n) kv[u] = reinterpret_cast<const uint4*>(kc + (size_t)sj[i] * HD)[l];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i >= n) break;
            const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kf[2 * e] = __uint_as_float(kw[e] << 16);
                kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
            }
            float dsum[BH];
#pragma unroll
            for (int h = 0; h < BH; h++) {
                float a = 0.f;
#pragma unroll
                for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                dsum[h] = aw_sum(a);
            }
            if (l == 0)
#pragma unroll
                for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
        }
    }
    __syncthreads();
    if (w < bh) {
        const int h = w;
        const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
        float m = fmaxf(a, b);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float ea = l < n ? __expf(a - m) : 0.f, eb = l + 32 < n ? __expf(b - m) : 0.f;
        if (l < n) sc[l][h] = ea;
        if (l + 32 < n) sc[l + 32][h] = eb;
        const float s = aw_sum(ea + eb);
        if (l == 0) {
            out[h * (HD + 2) + HD] = m;
            out[h * (HD + 2) + HD + 1] = s;
        }
    }
    __syncthreads();
    const int d = threadIdx.x;
    float o[BH] = {};
    for (int i = 0; i < n; i += 16) {
        float v[16];
#pragma unroll
        for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(vc[(size_t)sj[i + u] * HD + d]) : 0.f;
#pragma unroll
        for (int u = 0; u < 16; u++) {
            if (i + u >= n) break;
#pragma unroll
            for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
}
template <int NSPLIT>
__global__ void mqa_rep_merge_k(const float* __restrict__ part, int hq, bf16* __restrict__ out) {
    const int t = blockIdx.x / hq, h = blockIdx.x - t * hq, d = threadIdx.x;
    const float* P = part + (size_t)t * NSPLIT * hq * (HD + 2) + (size_t)h * (HD + 2);
    float M = -FLT_MAX;
    for (int c = 0; c < NSPLIT; c++) M = fmaxf(M, P[(size_t)c * hq * (HD + 2) + HD]);
    float den = 0.f, acc = 0.f;
    for (int c = 0; c < NSPLIT; c++) {
        const float* o = P + (size_t)c * hq * (HD + 2);
        if (o[HD] == -FLT_MAX) continue;
        const float wgt = expf(o[HD] - M);
        den += wgt * o[HD + 1];
        acc += wgt * o[d];
    }
    out[(size_t)t * hq * HD + (size_t)h * HD + d] = __float2bfloat16(den > 0.f ? acc / den : 0.f);
}
size_t mqa_rep_part_floats(int T, int hq) { return (size_t)T * RNCH * hq * (HD + 2); }
void k_mqa_rep(const float* qkv, int ld, int T, int hq, const bf16* kc, const bf16* vc, int pos0, const int* dpos, const int* sel, const int* nsel, int dense,
               float* part, bf16* out, cudaStream_t st) {
    if (hq > 4) mqa_rep_k<8><<<dim3(RNCH, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kc, vc, pos0, dpos, sel, nsel, dense, part);
    else mqa_rep_k<4><<<dim3(RNCH, T, 1), 256, 0, st>>>(qkv, ld, hq, kc, vc, pos0, dpos, sel, nsel, dense, part);
    mqa_rep_merge_k<RNCH><<<T * hq, HD, 0, st>>>(part, hq, out);
}
// ================================ unified KV ================================
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Direct bijection for p < nc (0 collisions up to 64K!), golden-ratio stride scatter above nc so
// attention sinks [0..4095] never systematically collide with [65536..69631] at long context!
__device__ __forceinline__ int ukv_hash(int p, int lognc) {
    const unsigned hi = (unsigned)p >> lognc;
    return (int)(((unsigned)p ^ (hi * 0x9e3779b1u)) & ((1u << lognc) - 1u));
}
// K, V rows of the new tokens -> this rank's ring (every rank) + line cache when mapped (0 PCIe misses up to nc!);
// the owner rank also writes them through to host RAM.
__global__ void ukv_store_k(const float* __restrict__ qkv, int ld, int koff, bf16* kb, bf16* vb, int nr, int nc, int* tag, bf16* hk, bf16* hv, int pos0,
                            const int* dpos, int rank, int R) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, d = threadIdx.x, p = pos0 + t;
    const bf16 k = __float2bfloat16(qkv[(size_t)t * ld + koff + d]), v = __float2bfloat16(qkv[(size_t)t * ld + koff + HD + d]);
    const size_t s = (size_t)(p % nr);
    kb[s * HD + d] = k;
    vb[s * HD + d] = v;
    if (nc > 0) {
        const int lognc = 31 - __clz(nc);
        const int cs = ukv_hash(p, lognc);
        kb[(size_t)(nr + cs) * HD + d] = k;
        vb[(size_t)(nr + cs) * HD + d] = v;
        if (d == 0) tag[cs] = p;
    }
    if (own_of(p, R) == rank) {
        hk[(size_t)p * HD + d] = k;
        hv[(size_t)p * HD + d] = v;
    }
}
void k_ukv_store(const float* qkv, int ld, int koff, int T, bf16* kb, bf16* vb, int nr, int nc, int* tag, bf16* hk, bf16* hv, int pos0, const int* dpos,
                 int rank, int R, cudaStream_t st) {
    ukv_store_k<<<T, HD, 0, st>>>(qkv, ld, koff, kb, vb, nr, nc, tag, hk, hv, pos0, dpos, rank, R);
}
// indexer key -> LayerNorm -> replicated keys (p < irep, every rank) or the owner's split keys; head weights of every row
__global__ void ukv_ikey_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* ikr, bf16* iks,
                           int irep, int pos0, const int* dpos, int rank, int R, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x, p = pos0 + t;
    const float* r = kw + (size_t)t * ldk;
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
    bf16* dst;
    if (p < irep) dst = ikr + (size_t)p * IHD;
    else {
        if (own_of(p, R) != rank) return;
        dst = iks + (size_t)(loc_of(p, R) - irep / R) * IHD;
    }
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = aw_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(aw_sum(v) / IHD + IEPS);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        dst[d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}
void k_ukv_ikey(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikr, bf16* iks, int irep, int pos0, const int* dpos,
                int rank, int R, float* wts, cudaStream_t st) {
    ukv_ikey_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikr, iks, irep, pos0, dpos, rank, R, wts);
}
// Indexer scores on the tensor cores: per warp a tile of 16 keys (A = keys x 16 dims, 8 k-steps) against each row's
// q (B = 16 dims x 8 heads, BF16 in shared memory, rows padded so the fragment reads hit 32 distinct banks);
// sc = sum_h w_h relu(q_h . k) (FP32 accumulate), -FLT_MAX past the row's position. Grid-stride over tiles.
// Prefill (T > 16) uses IS_ROWS = 32 (~69 KB dynamic SMEM on SM80+/86+) to halve HBM reads of indexer keys!
constexpr int IQP = IHD + 8;
template <int IS_ROWS>
__global__ void __launch_bounds__(256) iscore_mma_k(const float* __restrict__ iq, const float* __restrict__ wts, const bf16* __restrict__ ikr,
                                                    const bf16* __restrict__ iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                                                    int split, int lds, float* __restrict__ sc) {
    if (dpos) pos0 = *dpos;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 (*qs)[IH][IQP] = reinterpret_cast<bf16 (*)[IH][IQP]>(smem_raw);
    float (*ws)[IH] = reinterpret_cast<float (*)[IH]>(smem_raw + sizeof(bf16) * IS_ROWS * IH * IQP);
    const int n = split ? nloc_d(pos0 + T, rank, R) : pos0 + T;
    const int ntile = (n + 15) >> 4;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3, wpb = blockDim.x >> 5;
    for (int r0 = 0; r0 < T; r0 += IS_ROWS) {
        const int rc = min(IS_ROWS, T - r0);
        __syncthreads();
        for (int i = threadIdx.x; i < rc * IH * IHD; i += blockDim.x) {
            const int t = i / (IH * IHD), h = (i / IHD) % IH, d = i % IHD;
            qs[t][h][d] = __float2bfloat16(iq[((size_t)(r0 + t) * IH + h) * IHD + d]);
        }
        for (int i = threadIdx.x; i < rc * IH; i += blockDim.x) ws[i / IH][i % IH] = wts[(size_t)(r0 + i / IH) * IH + i % IH];
        __syncthreads();
        for (int tile = blockIdx.x * wpb + w; tile < ntile; tile += gridDim.x * wpb) {
            const int ja = (tile << 4) + g, jb = ja + 8;
            int pa = -1, pb = -1;
            const bf16 *ka = nullptr, *kb = nullptr;
            if (ja < n) { pa = split ? glob_of(ja, rank, R) : ja; ka = pa < irep ? ikr + (size_t)pa * IHD : iks + (size_t)(ja - irep / R) * IHD; }
            if (jb < n) { pb = split ? glob_of(jb, rank, R) : jb; kb = pb < irep ? ikr + (size_t)pb * IHD : iks + (size_t)(jb - irep / R) * IHD; }
            uint32_t a[8][4];
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const int o = 16 * kk + 2 * c;
                a[kk][0] = ka ? __ldg(reinterpret_cast<const unsigned*>(ka + o)) : 0u;
                a[kk][1] = kb ? __ldg(reinterpret_cast<const unsigned*>(kb + o)) : 0u;
                a[kk][2] = ka ? __ldg(reinterpret_cast<const unsigned*>(ka + o + 8)) : 0u;
                a[kk][3] = kb ? __ldg(reinterpret_cast<const unsigned*>(kb + o + 8)) : 0u;
            }
            for (int t = 0; t < rc; t++) {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qs[t][g][16 * kk + 2 * c]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qs[t][g][16 * kk + 2 * c + 8]);
                    mma_bf16(acc, a[kk][0], a[kk][1], a[kk][2], a[kk][3], b0, b1);
                }
                const float w0 = ws[t][2 * c], w1 = ws[t][2 * c + 1];
                float sa = w0 * fmaxf(acc[0], 0.f) + w1 * fmaxf(acc[1], 0.f);
                float sb = w0 * fmaxf(acc[2], 0.f) + w1 * fmaxf(acc[3], 0.f);
                sa += __shfl_xor_sync(0xffffffffu, sa, 1);
                sb += __shfl_xor_sync(0xffffffffu, sb, 1);
                sa += __shfl_xor_sync(0xffffffffu, sa, 2);
                sb += __shfl_xor_sync(0xffffffffu, sb, 2);
                if (c == 0) {
                    const int prow = pos0 + r0 + t;
                    float* o = sc + (size_t)(r0 + t) * lds;
                    if (ja < n) o[ja] = pa <= prow ? sa : -FLT_MAX;
                    if (jb < n) o[jb] = pb <= prow ? sb : -FLT_MAX;
                }
            }
        }
    }
}
void k_iscore_mma(const float* iq, const float* wts, const bf16* ikr, const bf16* iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                  int split, int lds, float* sc, cudaStream_t st) {
    constexpr size_t sm16 = sizeof(bf16) * 16 * IH * IQP + sizeof(float) * 16 * IH;
    constexpr size_t sm32 = sizeof(bf16) * 32 * IH * IQP + sizeof(float) * 32 * IH;
    if (T > 16) {
        static std::atomic<unsigned> sm32_ready{0u};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(sm32_ready.load(std::memory_order_acquire) & bit)) {
            cudaFuncSetAttribute(iscore_mma_k<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm32);
            sm32_ready.fetch_or(bit, std::memory_order_release);
        }
        iscore_mma_k<32><<<82 * 2, 256, sm32, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    } else {
        iscore_mma_k<16><<<82 * 4, 256, sm16, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    }
}
// global top-ITOPK of R candidate lists per row; every rank keeps every winner (global positions). Ties at the
// threshold: lower list first, then lower index (the same set on every rank).
__global__ void __launch_bounds__(1024) topk_merge_all_k(const float* __restrict__ g1, int T, int R, int* __restrict__ sel, int* __restrict__ nsel, int det) {
    const int t = blockIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt;
    __shared__ int ties[MAXG];
    const int N = R * ITOPK;
    if (R == 1) {
        // Single rank (L <= u_irep or TP=1): topk_local_k already produced the exact top-ITOPK list; just compact valid positions!
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        const int* mp = reinterpret_cast<const int*>(g1 + (size_t)t * CW + ITOPK);
        for (int i = threadIdx.x; i < ITOPK; i += 1024) {
            const int p = mp[i];
            if (p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = p;
        }
        __syncthreads();
        if (threadIdx.x == 0) nsel[t] = (int)cnt;
        if (det) {
            __shared__ int sv[ITOPK];
            const int n = (int)cnt;
            for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= ITOPK; k <<= 1)
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                        const int ix = i ^ j;
                        if (ix > i) {
                            const bool up = (i & k) == 0;
                            const int x = sv[i], y = sv[ix];
                            if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                        }
                    }
                    __syncthreads();
                }
            for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
        }
        return;
    }
    auto K = [&](int i) { return reinterpret_cast<const unsigned*>(g1 + ((size_t)(i / ITOPK) * T + t) * CW)[i % ITOPK]; };
    unsigned prefix = 0, need = ITOPK;
    const int lane = threadIdx.x & 31;
    const int wbase0 = threadIdx.x - lane;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < N; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < N) {
                const unsigned k = K(i);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x < MAXG) ties[threadIdx.x] = 0;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024)
        if (K(i) == prefix) atomicAdd(&ties[i / ITOPK], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024) {
        const int c = i / ITOPK, ii = i - c * ITOPK;
        const unsigned* mk = reinterpret_cast<const unsigned*>(g1 + ((size_t)c * T + t) * CW);
        const unsigned k = mk[ii];
        bool take = k > prefix;
        if (!take && k == prefix) {
            int idx = 0;
            for (int q = 0; q < c; q++) idx += ties[q];
            for (int j = 0; j < ii; j++) idx += mk[j] == prefix;
            take = idx < (int)need;
        }
        const int p = reinterpret_cast<const int*>(mk + ITOPK)[ii];
        if (take && p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = p;
    }
    __syncthreads();
    if (threadIdx.x == 0) nsel[t] = (int)cnt;
    if (det) {  // ascending positions
        __shared__ int sv[ITOPK];
        const int n = (int)cnt;
        for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= ITOPK; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                    const int ix = i ^ j;
                    if (ix > i) {
                        const bool up = (i & k) == 0;
                        const int x = sv[i], y = sv[ix];
                        if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                    }
                }
                __syncthreads();
            }
        for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
    }
}
void k_topk_merge_all(const float* g1, int T, int R, int* sel, int* nsel, cudaStream_t st) {
    static const int det = getenv("M5_DET_SEL") && atoi(getenv("M5_DET_SEL"));
    topk_merge_all_k<<<T, 1024, 0, st>>>(g1, T, R, sel, nsel, det);
}
// claim: every selected row older than the ring bids for its line-cache slot (a row already there outbids any miss)
__global__ void __launch_bounds__(256) ukv_claim_k(const int* __restrict__ sel, const int* __restrict__ nsel, int tc, int tend, int pos0, const int* dpos,
                                                   int nr, int lognc, UkvCtl c) {
    if (dpos) pos0 = *dpos;
    if (blockIdx.x == 0 && threadIdx.x == 0) *c.ovc = 0;
    const int jlo = pos0 + tend - (nr - RING_GUARD);
    if (jlo <= 0) return;
    const unsigned long long E = (unsigned long long)(*c.ep + 1u) << 32;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < (long)tc * ITOPK; i += (long)gridDim.x * blockDim.x) {
        const int t = (int)(i / ITOPK), k = (int)(i - (long)t * ITOPK);
        if (k >= nsel[t]) continue;
        const int p = sel[(size_t)t * ITOPK + k];
        if (p >= jlo) continue;
        const int s = ukv_hash(p, lognc);
        atomicMax(&c.claim[s], E | (c.tag[s] == p ? 0xffffffffull : (unsigned long long)(unsigned)p));
    }
}
// fill: warp per selected entry; the slot's winner copies its K/V row from host RAM (first warp of that position only),
// losers deduplicate into a lock-free open-addressing overflow table (c.ov_key[no]) so 64 queries sharing a colliding
// position fetch it over PCIe ONCE instead of 64x (eliminating overflow exhaustion and PCIe fallback in mqa_uni_k!).
__global__ void __launch_bounds__(256) ukv_fill_k(const int* __restrict__ sel, const int* __restrict__ nsel, int tc, int tend, int pos0, const int* dpos,
                                                  int nr, int nc, int lognc, int no, UkvCtl c, bf16* __restrict__ kb, bf16* __restrict__ vb,
                                                  bf16* __restrict__ ok, bf16* __restrict__ ov, const bf16* __restrict__ hk, const bf16* __restrict__ hv,
                                                  int* __restrict__ src) {
    if (dpos) pos0 = *dpos;
    const int jlo = pos0 + tend - (nr - RING_GUARD);
    const unsigned e1 = *c.ep + 1u;
    const unsigned long long E = (unsigned long long)e1 << 32;
    const int l = threadIdx.x & 31;
    const unsigned ovmask = (unsigned)no - 1u;
    const bool use_ovht = c.ov_key != nullptr && (no & (no - 1)) == 0;
    const long total = (long)tc * ITOPK, stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int t = (int)(gw / ITOPK), k = (int)(gw - (long)t * ITOPK);
        if (k >= nsel[t]) continue;
        const int p = sel[(size_t)t * ITOPK + k];
        int so;
        if (p >= jlo) so = p % nr;
        else {
            const int s = ukv_hash(p, lognc);
            const unsigned long long cl = c.claim[s];
            if (cl == (E | 0xffffffffull) && c.tag[s] == p) so = nr + s;  // hit
            else if (cl == (E | (unsigned long long)(unsigned)p)) {        // this call's owner of the slot
                so = nr + s;
                unsigned prev = 0;
                if (l == 0) prev = atomicExch(&c.ftok[s], e1);
                prev = __shfl_sync(0xffffffffu, prev, 0);
                if (prev != e1) {
                    reinterpret_cast<uint4*>(kb + (size_t)so * HD)[l] = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                    reinterpret_cast<uint4*>(vb + (size_t)so * HD)[l] = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                    if (l == 0) c.tag[s] = p;
                }
            } else if (use_ovht) {  // lost cache slot: deduplicate via open-addressing overflow table
                int slot = -1;
                int need_copy = 0;
                if (l == 0) {
                    const unsigned long long want = E | (unsigned long long)(unsigned)p;
                    const unsigned h0 = ((unsigned)p * 2654435761u) & ovmask;
                    for (unsigned pr = 0; pr < 32u; pr++) {
                        const unsigned h = (h0 + pr) & ovmask;
                        unsigned long long cur = *reinterpret_cast<volatile unsigned long long*>(&c.ov_key[h]);
                        if (cur == want) { slot = (int)h; break; }
                        if ((unsigned)(cur >> 32) != e1) {
                            const unsigned long long old = atomicCAS(&c.ov_key[h], cur, want);
                            if (old == cur) { slot = (int)h; need_copy = 1; break; }
                            if (old == want) { slot = (int)h; break; }
                        }
                    }
                }
                slot = __shfl_sync(0xffffffffu, slot, 0);
                need_copy = __shfl_sync(0xffffffffu, need_copy, 0);
                if (slot >= 0) {
                    if (need_copy) {
                        reinterpret_cast<uint4*>(ok + (size_t)slot * HD)[l] = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                        reinterpret_cast<uint4*>(ov + (size_t)slot * HD)[l] = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                    }
                    so = nr + nc + slot;
                } else {
                    so = -p - 1;
                }
            } else {  // fallback when ov_key not provided
                unsigned o = 0;
                if (l == 0) o = atomicAdd(c.ovc, 1u);
                o = __shfl_sync(0xffffffffu, o, 0);
                if (o < (unsigned)no) {
                    reinterpret_cast<uint4*>(ok + (size_t)o * HD)[l] = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                    reinterpret_cast<uint4*>(ov + (size_t)o * HD)[l] = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                    so = nr + nc + (int)o;
                } else so = -p - 1;
            }
        }
        if (l == 0) src[(size_t)t * ITOPK + k] = so;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(c.done, 1u) == gridDim.x - 1) {
            *c.done = 0;
            *c.ep = e1;
        }
    }
}
void k_ukv_fill(const int* sel, const int* nsel, int tc, int tend, int pos0, const int* dpos, int nr, int nc, int lognc, int no, UkvCtl c, bf16* kb,
                bf16* vb, bf16* ok, bf16* ov, const bf16* hk, const bf16* hv, int* src, cudaStream_t st) {
    ukv_claim_k<<<64, 256, 0, st>>>(sel, nsel, tc, tend, pos0, dpos, nr, lognc, c);
    ukv_fill_k<<<82 * 2, 256, 0, st>>>(sel, nsel, tc, tend, pos0, dpos, nr, nc, lognc, no, c, kb, vb, ok, ov, hk, hv, src);
}
// this rank's heads over the row's keys (as mqa_rep_k), K/V rows located through:
//   dense == 0: sparse via ukv_fill's src[] (ring / line cache / overflow / host)
//   dense == 1: causal full [0..pos0+t] in ring (L <= ITOPK)
//   dense == 2: windowed [max(0, pos0+t+1-ITOPK)..pos0+t] in ring (MTP windowed attention, 0 indexer/fill!)
//   dense == 3: direct line-cache sparse (L <= nc, pos0 <= u_lc_contig -> row p is at nr + p, 0 ukv_fill!)
template <int BH>
__global__ void __launch_bounds__(256) mqa_uni_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                                 int nr, int nc, const bf16* __restrict__ ok, const bf16* __restrict__ ov, const bf16* __restrict__ hk,
                                                 const bf16* __restrict__ hv, int pos0, const int* dpos, const int* __restrict__ src,
                                                 const int* __restrict__ nsel, int dense, float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ const bf16* skp[RCH];
    __shared__ const bf16* svp[RCH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int w0 = (dense == 2) ? max(0, pos0 + t + 1 - ITOPK) : 0;
    const int nk = (dense == 1) ? (pos0 + t + 1) : (dense == 2 ? (pos0 + t + 1 - w0) : nsel[t]);
    const int i0 = c * RCH, n = min(RCH, nk - i0);
    float* out = part + (((size_t)t * RNCH + c) * hq + (size_t)h0) * (HD + 2);
    if (n <= 0) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < RCH) {
        const bf16 *kp = kb, *vp = vb;
        if (threadIdx.x < n) {
            const int i = i0 + threadIdx.x, nrc = nr + nc;
            int s;
            if (dense == 1) s = i % nr;
            else if (dense == 2) s = (w0 + i) % nr;
            else if (dense == 3) s = nr + src[(size_t)t * ITOPK + i];
            else s = src[(size_t)t * ITOPK + i];
            if (s < 0) { kp = hk + (size_t)(-s - 1) * HD; vp = hv + (size_t)(-s - 1) * HD; }
            else if (s < nrc) { kp = kb + (size_t)s * HD; vp = vb + (size_t)s * HD; }
            else { kp = ok + (size_t)(s - nrc) * HD; vp = ov + (size_t)(s - nrc) * HD; }
        }
        skp[threadIdx.x] = kp;
        svp[threadIdx.x] = vp;
    }
    __syncthreads();
    {
        uint4 kv[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i < n) kv[u] = reinterpret_cast<const uint4*>(skp[i])[l];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i >= n) break;
            const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kf[2 * e] = __uint_as_float(kw[e] << 16);
                kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
            }
            float dsum[BH];
#pragma unroll
            for (int h = 0; h < BH; h++) {
                float a = 0.f;
#pragma unroll
                for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                dsum[h] = aw_sum(a);
            }
            if (l == 0)
#pragma unroll
                for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
        }
    }
    __syncthreads();
    if (w < bh) {
        const int h = w;
        const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
        float m = fmaxf(a, b);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float ea = l < n ? __expf(a - m) : 0.f, eb = l + 32 < n ? __expf(b - m) : 0.f;
        if (l < n) sc[l][h] = ea;
        if (l + 32 < n) sc[l + 32][h] = eb;
        const float s = aw_sum(ea + eb);
        if (l == 0) {
            out[h * (HD + 2) + HD] = m;
            out[h * (HD + 2) + HD + 1] = s;
        }
    }
    __syncthreads();
    const int d = threadIdx.x;
    float o[BH] = {};
    for (int i = 0; i < n; i += 16) {
        float v[16];
#pragma unroll
        for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(svp[i + u][d]) : 0.f;
#pragma unroll
        for (int u = 0; u < 16; u++) {
            if (i + u >= n) break;
#pragma unroll
            for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
}

// Prefill (T >= 16) online-softmax 4-split unified MQA: exact FP32 Q x BF16 K and FP32 P x BF16 V,
// 8x less `part` HBM write/read and 8x fewer Q HBM loads than RNCH=32 while saturating 82+ SMs!
constexpr int PFSPLIT = 4, PF_PER_SPLIT = ITOPK / PFSPLIT;  // 512 keys per split (8 chunks of RCH=64)
template <int BH>
__global__ void __launch_bounds__(256) mqa_uni_pf_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                                    int nr, int nc, const bf16* __restrict__ ok, const bf16* __restrict__ ov, const bf16* __restrict__ hk,
                                                    const bf16* __restrict__ hv, int pos0, const int* dpos, const int* __restrict__ src,
                                                    const int* __restrict__ nsel, int dense, float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ const bf16* skp[RCH];
    __shared__ const bf16* svp[RCH];
    __shared__ float sh_m[BH], sh_l[BH], sh_alpha[BH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int w0 = (dense == 2) ? max(0, pos0 + t + 1 - ITOPK) : 0;
    const int nk = (dense == 1) ? (pos0 + t + 1) : (dense == 2 ? (pos0 + t + 1 - w0) : nsel[t]);
    const int blk_i0 = c * PF_PER_SPLIT;
    const int blk_i1 = min(nk, blk_i0 + PF_PER_SPLIT);
    float* out = part + (((size_t)t * PFSPLIT + c) * hq + (size_t)h0) * (HD + 2);
    if (blk_i0 >= blk_i1) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < BH) { sh_m[threadIdx.x] = -FLT_MAX; sh_l[threadIdx.x] = 0.f; sh_alpha[threadIdx.x] = 0.f; }
    __syncthreads();
    const int d = threadIdx.x;
    const int nrc = nr + nc;
    float o[BH] = {};
    for (int i0 = blk_i0; i0 < blk_i1; i0 += RCH) {
        const int n = min(RCH, blk_i1 - i0);
        if (threadIdx.x < RCH) {
            const bf16 *kp = kb, *vp = vb;
            if (threadIdx.x < n) {
                const int i = i0 + threadIdx.x;
                int s;
                if (dense == 1) s = i % nr;
                else if (dense == 2) s = (w0 + i) % nr;
                else if (dense == 3) s = nr + src[(size_t)t * ITOPK + i];
                else s = src[(size_t)t * ITOPK + i];
                if (s < 0) { kp = hk + (size_t)(-s - 1) * HD; vp = hv + (size_t)(-s - 1) * HD; }
                else if (s < nrc) { kp = kb + (size_t)s * HD; vp = vb + (size_t)s * HD; }
                else { kp = ok + (size_t)(s - nrc) * HD; vp = ov + (size_t)(s - nrc) * HD; }
            }
            skp[threadIdx.x] = kp;
            svp[threadIdx.x] = vp;
        }
        __syncthreads();
        {
            uint4 kv[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = w + 8 * u;
                if (i < n) kv[u] = reinterpret_cast<const uint4*>(skp[i])[l];
            }
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = w + 8 * u;
                if (i >= n) break;
                const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
                float kf[8];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    kf[2 * e] = __uint_as_float(kw[e] << 16);
                    kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
                }
                float dsum[BH];
#pragma unroll
                for (int h = 0; h < BH; h++) {
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                    dsum[h] = aw_sum(a);
                }
                if (l == 0)
#pragma unroll
                    for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
            }
        }
        __syncthreads();
        if (w < bh) {
            const int h = w;
            const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
            float mc = fmaxf(a, b);
            for (int off = 16; off > 0; off >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, off));
            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, mc);
            const float alpha = (m_old == -FLT_MAX) ? 0.f : __expf(m_old - m_new);
            const float ea = l < n ? __expf(a - m_new) : 0.f, eb = l + 32 < n ? __expf(b - m_new) : 0.f;
            if (l < n) sc[l][h] = ea;
            if (l + 32 < n) sc[l + 32][h] = eb;
            const float ls = aw_sum(ea + eb);
            if (l == 0) {
                sh_m[h] = m_new;
                sh_l[h] = sh_l[h] * alpha + ls;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < BH; h++) o[h] *= sh_alpha[h];
        for (int i = 0; i < n; i += 16) {
            float v[16];
#pragma unroll
            for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(svp[i + u][d]) : 0.f;
#pragma unroll
            for (int u = 0; u < 16; u++) {
                if (i + u >= n) break;
#pragma unroll
                for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
    if (threadIdx.x < bh) {
        out[threadIdx.x * (HD + 2) + HD] = sh_m[threadIdx.x];
        out[threadIdx.x * (HD + 2) + HD + 1] = sh_l[threadIdx.x];
    }
}

void k_mqa_uni(const float* qkv, int ld, int T, int hq, const bf16* kb, const bf16* vb, int nr, int nc, const bf16* ok, const bf16* ov, const bf16* hk,
               const bf16* hv, int pos0, const int* dpos, const int* src, const int* nsel, int dense, float* part, bf16* out, cudaStream_t st) {
    if (T >= 16) {
        if (hq > 4) mqa_uni_pf_k<8><<<dim3(PFSPLIT, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
        else mqa_uni_pf_k<4><<<dim3(PFSPLIT, T, 1), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
        mqa_rep_merge_k<PFSPLIT><<<T * hq, HD, 0, st>>>(part, hq, out);
        return;
    }
    if (hq > 4) mqa_uni_k<8><<<dim3(RNCH, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
    else mqa_uni_k<4><<<dim3(RNCH, T, 1), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
    mqa_rep_merge_k<RNCH><<<T * hq, HD, 0, st>>>(part, hq, out);
}
// all-gather through mapped pinned host memory: the same sequence/flag protocol as the all-reduce (shares dseq)
__global__ void __launch_bounds__(1024) allgather_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq,
                                                    float* hb, unsigned* fl, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 1;
    float* mine = hb + ((size_t)slot * (R + 1) + rank) * maxn;
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    for (size_t i = gt; i < (size_t)n; i += gs) mine[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        for (int q = 0; q < R; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int q = 0; q < R; q++) {
        const float* src = hb + ((size_t)slot * (R + 1) + q) * maxn;
        for (size_t i = gt; i < (size_t)n; i += gs) out[(size_t)q * n + i] = __ldcv(src + i);
    }
}
// exchange through mapped pinned host memory (same sequence/flag protocol): every rank publishes columns
// [pw0, pw0 + pwl) of its T rows (row stride rs floats); then reads columns [ro0, ro0 + rol) of every rank's rows into
// out[c][t][rs] (its own from local memory). 16-byte accesses: offsets, lengths and rs are multiples of 4.
__global__ void __launch_bounds__(1024) xchg_k(const float* __restrict__ part, float* __restrict__ out, int T, int rs, int pw0, int pwl, int ro0, int rol,
                                               int rank, int R, unsigned* dseq, float* hb, unsigned* fl, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 1;
    float* mine = hb + ((size_t)slot * (R + 1) + rank) * maxn;
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    const int pw4 = pwl >> 2, ro4 = rol >> 2;
    for (size_t i = gt; i < (size_t)T * pw4; i += gs) {
        const int t = (int)(i / pw4), j = (int)(i - (size_t)t * pw4);
        const size_t o = (size_t)t * rs + pw0 + 4 * j;
        *reinterpret_cast<float4*>(mine + o) = *reinterpret_cast<const float4*>(part + o);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        for (int q = 0; q < R; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    const size_t per = (size_t)T * ro4;
    for (size_t i = gt; i < (size_t)R * per; i += gs) {
        const int c = (int)(i / per);
        const size_t rem = i - (size_t)c * per;
        const int t = (int)(rem / ro4), j = (int)(rem - (size_t)t * ro4);
        const size_t o = (size_t)t * rs + ro0 + 4 * j;
        const float4 v = c == rank ? *reinterpret_cast<const float4*>(part + o)
                                   : __ldcv(reinterpret_cast<const float4*>(hb + ((size_t)slot * (R + 1) + c) * maxn + o));
        *reinterpret_cast<float4*>(out + (size_t)c * T * rs + o) = v;
    }
}
void k_xchg(const float* part, float* out, int T, int rs, int pw0, int pwl, int ro0, int rol, int rank, int R, unsigned* dseq, float* hb, unsigned* fl,
            size_t maxn, unsigned* ctr, cudaStream_t st) {
    const size_t work = std::max((size_t)T * (pwl >> 2), (size_t)R * T * (rol >> 2));
    const int blocks = (int)std::min<size_t>(std::max<size_t>((work + 1023) / 1024, 1), 32);
    xchg_k<<<blocks, 1024, 0, st>>>(part, out, T, rs, pw0, pwl, ro0, rol, rank, R, dseq, hb, fl, maxn, ctr);
}
void k_allgather(const float* part, float* out, int n, int rank, int R, unsigned* dseq, float* hb, unsigned* fl, size_t maxn, unsigned* ctr,
                 cudaStream_t st) {
    const int blocks = min(max((n + 1023) / 1024, 1), 32);
    allgather_k<<<blocks, 1024, 0, st>>>(part, out, n, rank, R, dseq, hb, fl, maxn, ctr);
}
}  // namespace m5
