// ---------------------------------------------------------------- [hy4-p3b] Hy4-flash DFly2 speculative drafter
// 5 dense MLA layers (NH=32, QLR=1024, KVW=576, INTER=9216, no iHC) reusing target KV from layers
// {25, 29, 33, 37, 41}, slot-0 MTP fusion, and 5-step sequential hidden correction (INTER=3072).
constexpr int DFLY_NL = 5, DFLY_N = 5, DFLY_QW = 6, DFLY_MASK_ID = 120009;
constexpr int DFLY_INTER = 9216, DFLY_HC_INTER = 3072;
constexpr int DFLY_LDSL = ITOPK + DFLY_QW;   // 2054 = history topk (2048) + causal 6-token query block
constexpr int DFLY_TARGETS[DFLY_NL] = {25, 29, 33, 37, 41};

// Build DFly2 causal reuse index rows out[DFLY_QW][DFLY_LDSL] (matches vLLM build_reuse_indices, local_window=0):
//   [0..ITOPK-1]: target_sel filtered to [0, anchor_pos) when use_target_sel != 0, else contiguous [0..anchor_pos-1]
//   [ITOPK..ITOPK+5]: causal query block positions anchor_pos .. anchor_pos + q (-1 above q)
__global__ void __launch_bounds__(256) k_dfly_build_sel(const int* __restrict__ target_sel, int anchor_pos,
                                                        int use_target_sel, int* __restrict__ out) {
    const int q = blockIdx.x;
    int* dst = out + (size_t)q * DFLY_LDSL;
    for (int j = threadIdx.x; j < DFLY_LDSL; j += blockDim.x) {
        if (j < ITOPK) {
            if (use_target_sel) {
                const int v = target_sel[j];
                dst[j] = (v >= 0 && v < anchor_pos) ? v : -1;
            } else {
                dst[j] = j < anchor_pos ? j : -1;
            }
        } else {
            const int off = j - ITOPK;
            dst[j] = off <= q ? (anchor_pos + off) : -1;
        }
    }
}

// [hy4-p4] Hybrid VRAM staging for host-RAM DSA KV (HY4_KV=ram):
//   - Direct bulk H2D/D2H for s + n <= KV_STAGE_ROWS (16384 rows = 18.9 MB/card)
//   - Lock-free GPU dedup + coalesced uint4 gather for indexed decode/verify (n <= MAXR, guaranteed
//     n * ITOPK <= KV_STAGE_ROWS, zero overflow, zero host sync) and >16K prefill mini-blocks (MS=128)
//   - Direct ITOPK-row gather + 6 scratch rows at [ITOPK..ITOPK+5] for DFly2 at any context up to 2M.
constexpr int KV_STAGE_ROWS = 16384;
constexpr int KV_HT_SIZE    = 65536;
constexpr int KV_HT_MASK    = KV_HT_SIZE - 1;
constexpr int KV_STAGE_MS   = 128;
static_assert((KVW * 2) % 16 == 0 && (KVW * 2) / 16 == 72, "k_kv_gather expects 72 uint4s per KV row");
static_assert(MAXR * ITOPK <= KV_STAGE_ROWS, "decode/verify selection must fit in KV_STAGE_ROWS");

__global__ void __launch_bounds__(256) k_kv_dedup_clear(int* __restrict__ ht_k, int* __restrict__ stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < KV_HT_SIZE) ht_k[t] = -1;
    if (t == 0) { stat[0] = 0; stat[1] = 0; }
}

__global__ void __launch_bounds__(256) k_kv_dedup_insert(
    const int* __restrict__ sel, int total,
    int* __restrict__ ht_k, int* __restrict__ ht_v,
    int* __restrict__ uniq, int* __restrict__ stat, int max_uniq) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0 || stat[1]) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_HT_MASK;
    for (int p = 0; p < 256; p++) {
        const int cur = ht_k[h];
        if (cur == key) return;
        if (cur == -1) {
            const int old = atomicCAS(&ht_k[h], -1, key);
            if (old == key) return;
            if (old == -1) {
                const int slot = atomicAdd(&stat[0], 1);
                if (slot < max_uniq) {
                    uniq[slot] = key;
                    ht_v[h] = slot;
                } else {
                    atomicOr(&stat[1], 1);
                }
                return;
            }
        }
        h = (h + 1u) & (unsigned)KV_HT_MASK;
    }
    atomicOr(&stat[1], 1);
}

__global__ void __launch_bounds__(256) k_kv_dedup_remap(
    const int* __restrict__ sel, int total,
    const int* __restrict__ ht_k, const int* __restrict__ ht_v,
    int* __restrict__ out_sel) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0) { out_sel[t] = -1; return; }
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_HT_MASK;
    for (int p = 0; p < 256; p++) {
        if (ht_k[h] == key) { out_sel[t] = ht_v[h]; return; }
        h = (h + 1u) & (unsigned)KV_HT_MASK;
    }
    out_sel[t] = -1;
}

// Parameterized big-table KV dedup kernels (for zero-extra-VRAM chunk-level staging into pfs_ring[l&1] tail).
// Uses c.kv_stage (18 MiB) as temporary 1M-slot hash table (4 MiB ht_k + 4 MiB ht_v + 2 MiB uniq = 10 MiB <= 18 MiB).
constexpr int KV_BIG_HT_SIZE = 1048576;
constexpr int KV_BIG_HT_MASK = KV_BIG_HT_SIZE - 1;
constexpr int KV_BIG_MAX_UNIQ = 524288;
static_assert((size_t)(KV_BIG_HT_SIZE * 2 + KV_BIG_MAX_UNIQ) * 4 <= (size_t)KV_STAGE_ROWS * KVW * 2,
              "KV_BIG hash table + uniq must fit inside c.kv_stage");

__global__ void __launch_bounds__(256) k_kv_dedup_clear_big(int* __restrict__ ht_k, int* __restrict__ stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < KV_BIG_HT_SIZE) ht_k[t] = -1;
    if (t == 0) { stat[0] = 0; stat[1] = 0; }
}

__global__ void __launch_bounds__(256) k_kv_dedup_insert_big(
    const int* __restrict__ sel, int total,
    int* __restrict__ ht_k, int* __restrict__ ht_v,
    int* __restrict__ uniq, int* __restrict__ stat, int max_uniq) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0 || stat[1]) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_BIG_HT_MASK;
    for (int p = 0; p < 512; p++) {
        const int cur = ht_k[h];
        if (cur == key) return;
        if (cur == -1) {
            const int old = atomicCAS(&ht_k[h], -1, key);
            if (old == key) return;
            if (old == -1) {
                const int slot = atomicAdd(&stat[0], 1);
                if (slot < max_uniq) {
                    uniq[slot] = key;
                    ht_v[h] = slot;
                } else {
                    atomicOr(&stat[1], 1);
                }
                return;
            }
        }
        h = (h + 1u) & (unsigned)KV_BIG_HT_MASK;
    }
    atomicOr(&stat[1], 1);
}

__global__ void __launch_bounds__(256) k_kv_dedup_remap_big_inplace(
    int* sel, int total,
    const int* __restrict__ ht_k, const int* __restrict__ ht_v) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_BIG_HT_MASK;
    for (int p = 0; p < 512; p++) {
        if (ht_k[h] == key) { sel[t] = ht_v[h]; return; }
        h = (h + 1u) & (unsigned)KV_BIG_HT_MASK;
    }
    sel[t] = -1;
}

__global__ void __launch_bounds__(96) k_kv_gather_uniq(
    const bf16* __restrict__ src_kvw, const int* __restrict__ uniq,
    const int* __restrict__ stat, bf16* __restrict__ dst_stage) {
    const int j = blockIdx.x;
    if (j >= stat[0] || j >= KV_STAGE_ROWS) return;
    const int row = uniq[j];
    const int t = threadIdx.x;
    if (t < 72) {
        const uint4* s = (const uint4*)(src_kvw + (size_t)row * KVW);
        uint4* d = (uint4*)(dst_stage + (size_t)j * KVW);
        d[t] = s[t];
    }
}

__global__ void __launch_bounds__(96) k_kv_gather_dfly(
    const bf16* __restrict__ src_kvw, const int* __restrict__ target_sel,
    int anchor_pos, int use_target_sel, bf16* __restrict__ dst_stage) {
    const int j = blockIdx.x;
    const int row = use_target_sel ? target_sel[j] : j;
    if (row < 0 || row >= anchor_pos) return;
    const int t = threadIdx.x;
    if (t < 72) {
        const uint4* s = (const uint4*)(src_kvw + (size_t)row * KVW);
        uint4* d = (uint4*)(dst_stage + (size_t)j * KVW);
        d[t] = s[t];
    }
}

__global__ void __launch_bounds__(256) k_dfly_build_sel_staged(
    const int* __restrict__ target_sel, int anchor_pos, int use_target_sel, int* __restrict__ out) {
    const int q = blockIdx.x;
    int* dst = out + (size_t)q * DFLY_LDSL;
    for (int j = threadIdx.x; j < DFLY_LDSL; j += blockDim.x) {
        if (j < ITOPK) {
            const int v = use_target_sel ? target_sel[j] : j;
            dst[j] = (v >= 0 && v < anchor_pos) ? j : -1;
        } else {
            const int off = j - ITOPK;
            dst[j] = off <= q ? (ITOPK + off) : -1;
        }
    }
}

// Slot-0 MTP fusion residual: h0[d] += gate[d] * fused[d]
__global__ void k_dfly_fuse_slot0(float* __restrict__ h0, const float* __restrict__ gate,
                                  const float* __restrict__ fused, int n) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < n) h0[d] += gate[d] * fused[d];
}

// Confidence head dot product: out[0] = dot(w[0..D-1], x[0..D-1]) + b[0]
__global__ void __launch_bounds__(256) k_dfly_conf(const float* __restrict__ w, const float* __restrict__ b,
                                                   const float* __restrict__ x, float* __restrict__ out) {
    __shared__ float red[8];
    const int t = threadIdx.x;
    float s = 0.f;
    for (int d = t; d < D; d += 256) s += w[d] * x[d];
    s = warp_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        float tot = t < 8 ? red[t] : 0.f;
        tot = warp_sum(tot);
        if (t == 0) out[0] = tot + (b ? b[0] : 0.f);
    }
}

// Output head (bf16 [N][D] per card, R <= 8 rows) on tensor cores (mma.m16n8k16 bf16 -> fp32):
// a warp per 16 vocabulary rows over K = D, x rows staged as bf16 in dynamic shared memory.
template <int R>
__global__ void __launch_bounds__(256) k_head_mma(const bf16* __restrict__ W, int N, const float* __restrict__ x,
                                                  float* y, int ldy) {
    constexpr int K = D, SS = K / 32, U = 4, LD = K + 8;   // +8: bank spread of the x loads
    extern __shared__ __align__(16) bf16 xs[];             // [R][LD]
    for (int t = threadIdx.x; t < R * K; t += blockDim.x) {
        const int r = t / K, k = t % K;
        xs[r * LD + k] = __float2bfloat16(x[(size_t)r * K + k]);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const uint4* xg = (const uint4*)(xs + g * LD) + tq;
    for (int row0 = (blockIdx.x * 8 + warp) * 16; row0 < N; row0 += gridDim.x * 8 * 16) {
        const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
        const uint4* wa = (const uint4*)(W + (size_t)ra * K) + tq;
        const uint4* wb = (const uint4*)(W + (size_t)rb * K) + tq;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        for (int s0 = 0; s0 < SS; s0 += U) {
            uint4 A[U], B[U];
#pragma unroll
            for (int u = 0; u < U; u++) A[u] = wa[(s0 + u) * 4], B[u] = wb[(s0 + u) * 4];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const uint4 xv = g < R ? xg[(s0 + u) * 4] : make_uint4(0, 0, 0, 0);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                             : "r"(A[u].x), "r"(B[u].x), "r"(A[u].y), "r"(B[u].y), "r"(xv.x), "r"(xv.y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                             : "r"(A[u].z), "r"(B[u].z), "r"(A[u].w), "r"(B[u].w), "r"(xv.z), "r"(xv.w));
            }
        }
        const int n0 = 2 * tq, n1 = 2 * tq + 1;
        if (row0 + g < N) {
            if (n0 < R) y[(size_t)n0 * ldy + row0 + g] = c0;
            if (n1 < R) y[(size_t)n1 * ldy + row0 + g] = c1;
        }
        if (row0 + g + 8 < N) {
            if (n0 < R) y[(size_t)n0 * ldy + row0 + g + 8] = c2;
            if (n1 < R) y[(size_t)n1 * ldy + row0 + g + 8] = c3;
        }
    }
}
#ifndef HMMA_GRID
#define HMMA_GRID 82
#endif
template <int R>
inline void head_mma_launch(const bf16* W, int N, const float* x, float* y, int ldy, cudaStream_t st) {
    const size_t sm = (size_t)R * (D + 8) * 2;
    static thread_local int setdev[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    DCHECK(dev >= 0 && dev < 16, "head_mma: device %d", dev);
    if (!setdev[dev]) {
        DCK(cudaFuncSetAttribute(k_head_mma<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        setdev[dev] = 1;
    }
    k_head_mma<R><<<HMMA_GRID, 256, sm, st>>>(W, N, x, y, ldy);
}

