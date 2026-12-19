// Shared collectives (27B, Flash-Next / Qwen4, GLM): all-reduce kernels. Lines 15-899 of comm.cu before the shared-kernels split.
// Holds: the anonymous namespace opens here; exchange / sequence helpers, allreduce_rows / rs_rows, ar_finish, test spin.
// Piece of comm.cu, included there first, at file scope; not a standalone file.
namespace {

// 16-byte words per row and sender in the P2P receive buffers: the 7-value LL16 words plus spare
// words for the lossless compressed protocol's fallback (allreduce_llc_kernel)
__host__ __device__ __forceinline__ int pll_row_words(int h) { return (h + 6) / 7 + (h + 8) / 9; }

__device__ __forceinline__ void st_release_sys(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
    bf162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}
__device__ __forceinline__ float4 unpack_bf16x4(uint2 u) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<bf162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<bf162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float* slot_ptr(const Comm& c, int g, int slot) {
    return c.data + ((size_t)g * kCommSlots + slot) * c.max_elems;
}

// Spin loops sleep briefly between polls: the GPUs are power-bound during decode, and
// busy-waiting SMs would take power (and clock speed) from the kernels doing real work.
// Called by every block after writing its share of this GPU's data to host memory.
// Only one thread per GPU polls the peers over PCIe; the other blocks spin on a device-local
// flag (many concurrent host-memory pollers serialize on the PCIe link).
// p2p: the collective's data went into the peers' memory, so the flags follow the same P2P path
// (written into each peer's pflags after the system fence; polled locally)
__device__ void exchange(const Comm& c, int rank, const CommCounters& ctr, unsigned s, bool p2p = false,
                         unsigned site = kWdArExchange) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();  // cumulative over this block's writes (ordered by bar.sync)
        if (atomicAdd(&ctr.done[0], 1u) == gridDim.x - 1) {
            ctr.done[0] = 0;
            const int slot = s % kCommSlots;
            if (p2p) {
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) st_release_sys(c.pflags[g] + rank * kCommSlots + slot, s);
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) {
                        unsigned ws = 0;
                        while (ld_acquire_sys(c.pflags[rank] + g * kCommSlots + slot) != s) {
                            __nanosleep(32);
                            QE_WD_POLL(ws, site, g, s, ld_acquire_sys(c.pflags[rank] + g * kCommSlots + slot));
                        }
                    }
            } else {
                st_release_sys(c.flags + rank * kCommSlots + slot, s);
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank) {
                        unsigned ws = 0;
                        while (ld_acquire_sys(c.flags + g * kCommSlots + slot) != s) {
                            __nanosleep(64);
                            QE_WD_POLL(ws, site, g, s, ld_acquire_sys(c.flags + g * kCommSlots + slot));
                        }
                    }
            }
            st_release_gpu(ctr.go, s);
        } else {
            // the other blocks wait for this GPU's leader (which waits for the peers): watched like the peer waits,
            // so a rank stuck here also records a watchdog wait (peer -1: same GPU)
            unsigned ws = 0;
            while (ld_acquire_gpu(ctr.go) != s) {
                __nanosleep(128);
                QE_WD_POLL(ws, site, -1, s, ld_acquire_gpu(ctr.go));
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bump_seq(const CommCounters& ctr, unsigned s) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&ctr.done[1], 1u) == gridDim.x - 1) {
            ctr.done[1] = 0;
            *ctr.seq = s;
            __threadfence();
        }
    }
}

// Block b owns columns [b*h/nb, (b+1)*h/nb) of every token row, so the fused RMSNorm only
// needs one cheap device-local barrier to combine per-block sums of squares.
__global__ void allreduce_kernel(float* __restrict__ resid, const float* __restrict__ partial,
                                 int m, int h, Comm c, int rank, CommCounters ctr,
                                 const bf16* __restrict__ norm_w, float eps,
                                 bf16* __restrict__ xn, __half* __restrict__ xh, bool rsum) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    __shared__ float s_ss[kMaxBatchRows];
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    if (threadIdx.x < kMaxBatchRows) s_ss[threadIdx.x] = 0.f;
    __syncthreads();
    const unsigned s = s_seq;
    const int slot = s % kCommSlots;
    const int h4 = h >> 2, per = h4 / gridDim.x;  // h4 % gridDim.x == 0 (checked on host)
    const int cb = blockIdx.x * per;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4* r4 = reinterpret_cast<float4*>(resid);

    // Partials cross PCIe as bf16 (half the bytes; HF keeps projection outputs in bf16 too).
    // Our own contribution is rounded the same way so every GPU sums identical values.
    if (c.ngpu > 1) {
        uint2* mine = reinterpret_cast<uint2*>(slot_ptr(c, rank, slot));
        for (int t = threadIdx.x; t < m * per; t += blockDim.x) {
            const int i = (t / per) * h4 + cb + t % per;
            mine[i] = pack_bf16x4(p4[i]);
        }
        exchange(c, rank, ctr, s);
    }
    for (int t = threadIdx.x; t < m * per; t += blockDim.x) {
        const int mi = t / per, i = mi * h4 + cb + t % per;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int g = 0; g < c.ngpu; g++) {  // fixed order -> identical residual on every GPU
            const float4 x =
                c.ngpu == 1 ? p4[i]
                : g == rank ? unpack_bf16x4(pack_bf16x4(p4[i]))
                            : unpack_bf16x4(__ldcv(reinterpret_cast<const uint2*>(slot_ptr(c, g, slot)) + i));
            v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
        }
        if (rsum && c.ngpu > 1) v = unpack_bf16x4(pack_bf16x4(v));
        float4 r = r4[i];
        r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
        r4[i] = r;
    }
    if (norm_w) {
        // deterministic per-row sum of squares of this block's slice (fixed reduction tree)
        __shared__ float s_w[8];
        for (int mi = 0; mi < m; mi++) {
            __syncthreads();
            float q = 0.f;
            for (int t = threadIdx.x; t < per; t += blockDim.x) {
                const float4 r = r4[mi * h4 + cb + t];
                q += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = q;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.f;
                for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w[w];
                s_ss[mi] = tot;
            }
        }
        __syncthreads();
        if (threadIdx.x < m) ctr.ss[blockIdx.x * kMaxBatchRows + threadIdx.x] = s_ss[threadIdx.x];
        __syncthreads();
        if (threadIdx.x == 0) {  // grid barrier (all kCommBlocks blocks are resident)
            __threadfence();
            if (atomicAdd(&ctr.bar[0], 1u) == gridDim.x - 1) {
                ctr.bar[0] = 0;
                st_release_gpu(&ctr.bar[1], s);
            } else {
                while (ld_acquire_gpu(&ctr.bar[1]) != s) __nanosleep(64);
            }
        }
        __syncthreads();
        if (threadIdx.x < m) {
            float tot = 0.f;
            for (int b = 0; b < (int)gridDim.x; b++)
                tot += __ldcg(&ctr.ss[b * kMaxBatchRows + threadIdx.x]);
            s_ss[threadIdx.x] = rsqrtf(tot / h + eps);
        }
        __syncthreads();
        for (int t = threadIdx.x; t < m * per; t += blockDim.x) {
            const int mi = t / per, c4 = cb + t % per;
            const float4 r = r4[mi * h4 + c4];
            const float rs = s_ss[mi];
            const int col = c4 * 4;
            const float v0 = r.x * rs * (1.f + __bfloat162float(norm_w[col]));
            const float v1 = r.y * rs * (1.f + __bfloat162float(norm_w[col + 1]));
            const float v2 = r.z * rs * (1.f + __bfloat162float(norm_w[col + 2]));
            const float v3 = r.w * rs * (1.f + __bfloat162float(norm_w[col + 3]));
            if (xn) {
                bf162* o = reinterpret_cast<bf162*>(xn + (size_t)mi * h + col);
                o[0] = __floats2bfloat162_rn(v0, v1);
                o[1] = __floats2bfloat162_rn(v2, v3);
            }
            if (xh) store_xh4(xh + (size_t)mi * h, col, v0, v1, v2, v3);
        }
    }
    bump_seq(ctr, s);
}

// Large m (prefill): block per row (strided), so the fused norm needs no grid barrier. Only 4
// blocks: the prefill overlaps these with GEMMs, and more blocks would crowd them out of the SMs
// (4 blocks x 512 threads still keep the PCIe link busy).
__global__ void allreduce_rows_kernel(float* __restrict__ resid, const float* __restrict__ partial,
                                      int m, int h, Comm c, int rank, CommCounters ctr,
                                      const bf16* __restrict__ norm_w, float eps,
                                      bf16* __restrict__ xn) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    __shared__ float s_w[32];
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s = s_seq;
    const int slot = s % kCommSlots;
    const int h4 = h >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4* r4 = reinterpret_cast<float4*>(resid);
    if (c.ngpu > 1) {
        uint2* mine = reinterpret_cast<uint2*>(slot_ptr(c, rank, slot));
        for (int r = blockIdx.x; r < m; r += gridDim.x)
            for (int i = threadIdx.x; i < h4; i += blockDim.x)
                mine[r * h4 + i] = pack_bf16x4(p4[r * h4 + i]);
        exchange(c, rank, ctr, s, false, kWdArRowsExchange);
    }
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        float q = 0.f;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const int idx = r * h4 + i;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < c.ngpu; g++) {
                const float4 x =
                    c.ngpu == 1 ? p4[idx]
                    : g == rank ? unpack_bf16x4(pack_bf16x4(p4[idx]))
                                : unpack_bf16x4(__ldcv(reinterpret_cast<const uint2*>(slot_ptr(c, g, slot)) + idx));
                v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
            }
            float4 rr = r4[idx];
            rr.x += v.x; rr.y += v.y; rr.z += v.z; rr.w += v.w;
            r4[idx] = rr;
            q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
        }
        if (!norm_w) continue;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = q;
        __syncthreads();
        float tot = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w[w];
        const float rs = rsqrtf(tot / h + eps);
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 rr = r4[r * h4 + i];
            const int col = i * 4;
            bf162* o = reinterpret_cast<bf162*>(xn + (size_t)r * h + col);
            o[0] = __floats2bfloat162_rn(rr.x * rs * (1.f + __bfloat162float(norm_w[col])),
                                         rr.y * rs * (1.f + __bfloat162float(norm_w[col + 1])));
            o[1] = __floats2bfloat162_rn(rr.z * rs * (1.f + __bfloat162float(norm_w[col + 2])),
                                         rr.w * rs * (1.f + __bfloat162float(norm_w[col + 3])));
        }
    }
    bump_seq(ctr, s);
}

// Prefill all-reduce as reduce-scatter + all-gather over host memory (less host traffic than
// every GPU reading every peer's rows: 8/3 instead of 3 row-volumes per GPU). Phase 1: every GPU
// publishes its bf16 partial rows; the owner of a third of the rows sums them (fixed GPU order),
// rounds to bf16 and publishes the sums (phase 2), which every GPU (owner included) adds to the
// residual, so residuals stay identical. Uses two sequence numbers (slots s, s + 1).
// rs_off: row offset of this call's rows in the P2P sums buffer prs2 (so that the sums of two
// micro-batches stay apart); finish = false: leave the bf16 sums in prs2[rank] for
// allreduce_finish (the residual update + norm then run on the compute stream with all SMs)
// PB: the partial rows are already bf16 (the GEMM epilogue rounded them, RN as pack_bf16x4):
// half the local reads, the same packed words, so bit-identical sums
// OFG >= 0: owner-finished (OwnFin, G = OFG; wxn also writes the bf16 rows); finish must be false
template <bool PB = false, int OFG = -1, bool HCW = false>
__global__ void allreduce_rs_rows_kernel(float* __restrict__ resid, const float* __restrict__ partial,
                                         int m, int h, Comm c, int rank, CommCounters ctr,
                                         const bf16* __restrict__ norm_w, float eps,
                                         bf16* __restrict__ xn, int rs_off, bool finish, bool wxn = false,
                                         bool v2 = false, int dbg = 0, const float* __restrict__ hc_inj = nullptr,
                                         bool hc_own = false) { QE_IDLE_PROBE_SITE;
    // HCW (Flash-Next hyper-connections): resid is the 4-stream residual R [m][4][h] and the tail adds
    // hc_inj[r][i] * sum to every stream i (= allreduce into y + k_hc_write, same arithmetic)
    // dbg (QE_DBG_AR, timing ablations only, results wrong): 1 = no phase-1 row transfers, 2 = no
    // phase-2 sums / publication, 4 = no cross-GPU exchange (flags), 8 = partial reads replaced by 0
    __shared__ unsigned s_seq;
    __shared__ float s_w[32];
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s1 = s_seq, s2 = s_seq + 1;
    const int slot1 = s1 % kCommSlots, slot2 = s2 % kCommSlots;
    const int h4 = h >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    const uint2* pb4 = reinterpret_cast<const uint2*>(partial);
    auto pk = [&](size_t idx) {
        if (dbg & 8) return make_uint2(0u, 0u);
        if constexpr (PB) return pb4[idx]; else return pack_bf16x4(p4[idx]);
    };
    float4* r4 = reinterpret_cast<float4*>(resid);
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    // P2P: rows go straight into their owner's memory, the sums into every GPU's memory (local
    // reads only); same packing and summation order as the host path
    const bool pp = c.p2p && c.prs1[0] != nullptr && c.pflags[0] != nullptr && m <= c.rs_rows &&
                    h == c.ll_hidden;
    auto owner_of = [&](int r) {
        int og = 0;
        while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
        return og;
    };
    uint2* mine1 = reinterpret_cast<uint2*>(slot_ptr(c, rank, slot1));
    for (int r = blockIdx.x; r < m && !(dbg & 1); r += gridDim.x) {
        if (r >= ob && r < oe) continue;  // own rows are reduced locally
        if (pp) {
            const int og = owner_of(r);
            uint2* dst = c.prs1[og] + ((size_t)rank * c.rs_own + (r - owner_begin(og))) * h4;
            if (dbg & 16) {  // 16-byte P2P stores (8 bf16 per thread): half the write transactions
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                for (int i = threadIdx.x; i < h4 / 2; i += blockDim.x) {
                    const uint2 a = pk((size_t)r * h4 + 2 * i), b = pk((size_t)r * h4 + 2 * i + 1);
                    d4[i] = make_uint4(a.x, a.y, b.x, b.y);
                }
            } else {
                for (int i = threadIdx.x; i < h4; i += blockDim.x) dst[i] = pk((size_t)r * h4 + i);
            }
        } else {
            for (int i = threadIdx.x; i < h4; i += blockDim.x) mine1[r * h4 + i] = pk((size_t)r * h4 + i);
        }
        if (dbg & 32) __nanosleep(2000);  // (QE_AR_PACE: pace the P2P row writes)
    }
    if (!(dbg & 4)) exchange(c, rank, ctr, s1, pp, kWdArRowsExchange);
    if constexpr (OFG >= 0) {
        // owner finish: resid += bf16(sum) on the owned rows, norm (512 threads: ar_finish_kernel's
        // summation order), normed rows -> int8 / bf16 receive rows of every GPU
        constexpr int G = OFG;
        constexpr int L = G > 0 ? G / 4 : 1;
        constexpr int NREC = G > 0 ? (128 / G + 1) / 2 : 1;
        __shared__ float s_w2[16];
        for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
            float4 keep[4];
            float q = 0.f;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int i = threadIdx.x + it * blockDim.x;
                if (i < h4) {
                    const int idx = r * h4 + i;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (int g = 0; g < c.ngpu; g++) {
                        const uint2* src = c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i;
                        const float4 x = g == rank ? unpack_bf16x4(pk(idx)) : unpack_bf16x4(__ldcv(src));
                        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                    }
                    const float4 vb = unpack_bf16x4(pack_bf16x4(v));
                    float4 rr = r4[idx];
                    rr.x += vb.x; rr.y += vb.y; rr.z += vb.z; rr.w += vb.w;
                    r4[idx] = rr;
                    keep[it] = rr;
                    q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if ((threadIdx.x & 31) == 0) s_w2[threadIdx.x >> 5] = q;
            __syncthreads();
            float tot = 0.f;
            for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w2[w];
            const float rs = rsqrtf(tot / h + eps);
            const size_t orow = (size_t)rs_off + r;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int i = threadIdx.x + it * blockDim.x;
                if (i >= h4) continue;
                const float4 rr = keep[it];
                const int col = i * 4;
                const bf162 o0 = __floats2bfloat162_rn(rr.x * rs * (1.f + __bfloat162float(norm_w[col])),
                                                       rr.y * rs * (1.f + __bfloat162float(norm_w[col + 1])));
                const bf162 o1 = __floats2bfloat162_rn(rr.z * rs * (1.f + __bfloat162float(norm_w[col + 2])),
                                                       rr.w * rs * (1.f + __bfloat162float(norm_w[col + 3])));
                if (G == 0 || wxn) {
                    uint2 w2;
                    w2.x = *reinterpret_cast<const uint32_t*>(&o0);
                    w2.y = *reinterpret_cast<const uint32_t*>(&o1);
                    for (int g = 0; g < c.ngpu; g++) c.pxn[g][orow * h4 + i] = w2;
                }
                if constexpr (G > 0) {
                    const float2 f0 = __bfloat1622float2(o0), f1 = __bfloat1622float2(o1);
                    float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
                    for (int d = 1; d < L; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
                    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
                    const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f0.y * inv);
                    const int q2 = __float2int_rn(f1.x * inv), q3 = __float2int_rn(f1.y * inv);
                    int sum = q0 + q1 + q2 + q3;
#pragma unroll
                    for (int d = 1; d < L; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
                    if ((i % L) == 0 && v2) {  // gemm_i8v_kernel records (gemm.cu i8v_rec_store<G, false>)
                        constexpr int SUB = 128 / G;
                        const size_t base = (size_t)(rs_off + 15) / 16 * 16 * ((size_t)(h / 128) * SUB * 2 * 2);
                        const size_t f4 = ((size_t)(r >> 4) * (h / 128) + col / 128) * (SUB * 2 * 8) + ((col % 128) / G) * 2 * 8 + (r & 7);
                        const float cz = __int_as_float((int)0x4B400000 - 8 * sum);
                        for (int g = 0; g < c.ngpu; g++) {
                            float2* p = reinterpret_cast<float2*>(reinterpret_cast<float4*>(c.pxsc[g] + base) + f4) + ((r >> 3) & 1);
                            p[0] = make_float2(cz, cz);
                            p[16] = make_float2(sc, -12582912.f * sc);
                        }
                    } else if ((i % L) == 0) {
                        const int sub = (col % 128) / G;
                        const float2 rec = make_float2(sc, __int_as_float((int)0x4B400000 - 8 * sum));
                        const size_t recf = (size_t)(h / 128) * NREC * 4;  // x_to_i8 record floats per row
                        const size_t off = orow * recf + ((size_t)(col / 128) * NREC + sub / 2) * 4 + (sub & 1) * 2;
                        for (int g = 0; g < c.ngpu; g++) *reinterpret_cast<float2*>(c.pxsc[g] + off) = rec;
                    }
                    const uint32_t a = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                                       ((uint32_t)(q3 & 0xFF) << 24);
                    const uint32_t b = __shfl_xor_sync(0xffffffffu, a, 2);
                    const int ip = i & 3;
                    uint32_t out;
                    if ((ip & 2) == 0) out = (a & 0xFF) | ((b & 0xFF) << 8) | (((a >> 8) & 0xFF) << 16) | (((b >> 8) & 0xFF) << 24);
                    else out = ((b >> 16) & 0xFF) | (((a >> 16) & 0xFF) << 8) | (((b >> 24) & 0xFF) << 16) | ((a >> 24) << 24);
                    const int j = 2 * (ip & 1) + (ip >> 1);
                    for (int g = 0; g < c.ngpu; g++)
                        reinterpret_cast<uint32_t*>(c.pxq[g] + orow * h + (col & ~15))[j] = out;
                }
            }
            __syncthreads();  // s_w2 of the next row
        }
        exchange(c, rank, ctr, s2, pp, kWdArRowsExchange);
        bump_seq(ctr, s2);
        return;
    }
    if constexpr (HCW) {
        if (hc_own && pp) {
            // sequence-parallel HC (Flash prefill): the owner adds hc_inj * bf16(sum) to its own rows only (the same
            // rounded sums and arithmetic as the HCW tail below); nothing is published. The second exchange stays as
            // the barrier that keeps the next call's phase-1 writes off these receive rows until they are read.
            for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
                const float j0 = hc_inj[r * 4], j1 = hc_inj[r * 4 + 1], j2 = hc_inj[r * 4 + 2], j3 = hc_inj[r * 4 + 3];
                const float jj[4] = {j0, j1, j2, j3};
                for (int i = threadIdx.x; i < h4; i += blockDim.x) {
                    const int idx = r * h4 + i;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (int g = 0; g < c.ngpu; g++) {
                        const uint2* src = c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i;
                        const float4 x = g == rank ? unpack_bf16x4(pk(idx)) : unpack_bf16x4(__ldcv(src));
                        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                    }
                    const float4 vb = unpack_bf16x4(pack_bf16x4(v));
                    float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
                    for (int s4 = 0; s4 < 4; s4++) {
                        float4 x = rr[s4 * h4];
                        x.x += jj[s4] * vb.x; x.y += jj[s4] * vb.y; x.z += jj[s4] * vb.z; x.w += jj[s4] * vb.w;
                        rr[s4 * h4] = x;
                    }
                }
            }
            if (!(dbg & 4)) exchange(c, rank, ctr, s2, pp, kWdArRowsExchange);
            bump_seq(ctr, s2);
            return;
        }
    }
    // reduce the owned rows, publish the bf16 sums
    uint2* mine2 = reinterpret_cast<uint2*>(slot_ptr(c, rank, slot2));
    if (pp && (dbg & 16) && !(dbg & 2)) {  // 16-byte stores: two float4 of sums per thread
        for (int r = ob + blockIdx.x; r < oe; r += gridDim.x)
            for (int i2 = threadIdx.x; i2 < h4 / 2; i2 += blockDim.x) {
                uint2 pkk[2];
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int i = 2 * i2 + u, idx = r * h4 + i;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (int g = 0; g < c.ngpu; g++) {
                        const uint2* src = c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i;
                        const float4 x = g == rank ? unpack_bf16x4(pk(idx)) : unpack_bf16x4(__ldcv(src));
                        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                    }
                    pkk[u] = pack_bf16x4(v);
                }
                const uint4 w4 = make_uint4(pkk[0].x, pkk[0].y, pkk[1].x, pkk[1].y);
                for (int g = 0; g < c.ngpu; g++)
                    reinterpret_cast<uint4*>(c.prs2[g] + (size_t)rs_off * h4 + (size_t)r * h4)[i2] = w4;
            }
        dbg |= 2;  // done
    }
    for (int r = ob + blockIdx.x; r < oe && !(dbg & 2); r += gridDim.x)
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const int idx = r * h4 + i;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < c.ngpu; g++) {
                const uint2* src = pp ? c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i
                                      : reinterpret_cast<const uint2*>(slot_ptr(c, g, slot1)) + idx;
                const float4 x = g == rank ? unpack_bf16x4(pk(idx)) : unpack_bf16x4(__ldcv(src));
                v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
            }
            const uint2 pk = pack_bf16x4(v);
            if (pp) {
                for (int g = 0; g < c.ngpu; g++) c.prs2[g][(size_t)rs_off * h4 + idx] = pk;
            } else {
                mine2[idx] = pk;
            }
        }
    if (!(dbg & 4)) exchange(c, rank, ctr, s2, pp, kWdArRowsExchange);
    if (!finish) {
        bump_seq(ctr, s2);
        return;
    }
    if constexpr (HCW) {
        for (int r = blockIdx.x; r < m; r += gridDim.x) {
            int og = 0;
            while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
            const uint2* src = pp ? c.prs2[rank] + (size_t)rs_off * h4 : reinterpret_cast<const uint2*>(slot_ptr(c, og, slot2));
            const float j0 = hc_inj[r * 4], j1 = hc_inj[r * 4 + 1], j2 = hc_inj[r * 4 + 2], j3 = hc_inj[r * 4 + 3];
            for (int i = threadIdx.x; i < h4; i += blockDim.x) {
                const int idx = r * h4 + i;
                const float4 v = unpack_bf16x4((og == rank && !pp) ? src[idx] : __ldcv(src + idx));
                float4* rr = r4 + (size_t)r * 4 * h4 + i;
                const float jj[4] = {j0, j1, j2, j3};
#pragma unroll
                for (int s4 = 0; s4 < 4; s4++) {
                    float4 x = rr[s4 * h4];
                    x.x += jj[s4] * v.x; x.y += jj[s4] * v.y; x.z += jj[s4] * v.z; x.w += jj[s4] * v.w;
                    rr[s4 * h4] = x;
                }
            }
        }
        bump_seq(ctr, s2);
        return;
    }
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        int og = 0;
        while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
        const uint2* src = pp ? c.prs2[rank] + (size_t)rs_off * h4 : reinterpret_cast<const uint2*>(slot_ptr(c, og, slot2));
        float q = 0.f;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const int idx = r * h4 + i;
            const float4 v = unpack_bf16x4((og == rank && !pp) ? src[idx] : __ldcv(src + idx));
            float4 rr = r4[idx];
            rr.x += v.x; rr.y += v.y; rr.z += v.z; rr.w += v.w;
            r4[idx] = rr;
            q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
        }
        if (!norm_w) continue;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = q;
        __syncthreads();
        float tot = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w[w];
        const float rs = rsqrtf(tot / h + eps);
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 rr = r4[r * h4 + i];
            const int col = i * 4;
            bf162* o = reinterpret_cast<bf162*>(xn + (size_t)r * h + col);
            o[0] = __floats2bfloat162_rn(rr.x * rs * (1.f + __bfloat162float(norm_w[col])),
                                         rr.y * rs * (1.f + __bfloat162float(norm_w[col + 1])));
            o[1] = __floats2bfloat162_rn(rr.z * rs * (1.f + __bfloat162float(norm_w[col + 2])),
                                         rr.w * rs * (1.f + __bfloat162float(norm_w[col + 3])));
        }
    }
    bump_seq(ctr, s2);
}

// Deferred tail of allreduce_rs_rows_kernel (P2P path): one block per row, resid += sums,
// xn = bf16(rmsnorm(resid) * (1 + norm_w)); same arithmetic and summation order as the fused tail.
// G > 0: also the W4A8 input of the next GEMM (x_to_i8_kernel's layouts: int8 rows in the MMA
// k permutation, (sx, -M sx) per group of G), quantized from the bf16-rounded xn values.
// FMT: 1 = gemm_i8t_kernel records, 0 = gemm_i8_kernel pairs, 2 = gemm_i8v_kernel (16-token tiles, MMA-operand order)
template <int G, int FMT = 1>
__global__ void __launch_bounds__(512) ar_finish_kernel(float* __restrict__ resid, const uint2* __restrict__ sums,
                                                        int h, const bf16* __restrict__ norm_w, float eps,
                                                        bf16* __restrict__ xn, int8_t* __restrict__ xq,
                                                        float* __restrict__ xsc, int* __restrict__ ctr, bool wxn,
                                                        const __grid_constant__ SteerArg sa) { QE_IDLE_PROBE_SITE;
    __shared__ float s_w[16];  // 512 threads as the fused tail: identical summation order
    const int r = blockIdx.x, h4 = h >> 2;
    // stream-K work counter of the W4A8 GEMM that consumes these rows next on this stream (replaces a
    // cudaMemsetAsync: a memset node between two kernels cost ~25-80 us of idle SMs per GEMM)
    if (ctr && r == 0 && threadIdx.x == 0) *ctr = 0;
    float4* r4 = reinterpret_cast<float4*>(resid) + (size_t)r * h4;
    const uint2* src = sums + (size_t)r * h4;
    float q = 0.f;
    constexpr int KEEP = 4;  // updated residual float4s kept in registers for the norm pass (h <= 8192)
    float4 keep[KEEP];
#pragma unroll
    for (int it = 0; it < KEEP; it++) {
        const int i = threadIdx.x + it * blockDim.x;
        if (i < h4) {
            const float4 v = unpack_bf16x4(__ldcv(src + i));  // written by peers over P2P
            float4 rr = r4[i];
            rr.x += v.x; rr.y += v.y; rr.z += v.z; rr.w += v.w;
            r4[i] = rr;
            keep[it] = rr;
            q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
        }
    }
    for (int i = threadIdx.x + KEEP * blockDim.x; i < h4; i += blockDim.x) {
        const float4 v = unpack_bf16x4(__ldcv(src + i));
        float4 rr = r4[i];
        rr.x += v.x; rr.y += v.y; rr.z += v.z; rr.w += v.w;
        r4[i] = rr;
        q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
    }
    {  // layer-output steering of this row (steer.cuh) before the norm: h += c w, c = scale or -scale (h . w)
        float ssc = 0.f;
        int smode = 0;
        const float* sdir = steer_dir(sa, r, h, ssc, smode);
        if (sdir) {  // block-uniform
            const float4* w4 = reinterpret_cast<const float4*>(sdir);
            float c = ssc;
            if (smode == 1) {
                float d = 0.f;
#pragma unroll
                for (int it = 0; it < KEEP; it++) {
                    const int i = threadIdx.x + it * blockDim.x;
                    if (i < h4) {
                        const float4 v = w4[i];
                        d += keep[it].x * v.x + keep[it].y * v.y + keep[it].z * v.z + keep[it].w * v.w;
                    }
                }
                for (int i = threadIdx.x + KEEP * blockDim.x; i < h4; i += blockDim.x) {
                    const float4 v = w4[i], x = r4[i];
                    d += x.x * v.x + x.y * v.y + x.z * v.z + x.w * v.w;
                }
                c = -ssc * steer_block_sum<512>(d);
            }
            q = 0.f;
#pragma unroll
            for (int it = 0; it < KEEP; it++) {
                const int i = threadIdx.x + it * blockDim.x;
                if (i < h4) {
                    const float4 v = w4[i];
                    float4& x = keep[it];
                    x.x += c * v.x; x.y += c * v.y; x.z += c * v.z; x.w += c * v.w;
                    r4[i] = x;
                    q += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                }
            }
            for (int i = threadIdx.x + KEEP * blockDim.x; i < h4; i += blockDim.x) {
                const float4 v = w4[i];
                float4 x = r4[i];
                x.x += c * v.x; x.y += c * v.y; x.z += c * v.z; x.w += c * v.w;
                r4[i] = x;
                q += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            }
        }
    }
    if (!norm_w) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = q;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w[w];
    const float rs = rsqrtf(tot / h + eps);
    constexpr int L = G > 0 ? G / 4 : 1;  // float4s (lanes) per activation group
    // wxn = false: only the int8 copy is consumed (the next GEMM is W4A8), the bf16 rows are not written
    if (G == 0) wxn = true;
    auto body = [&](const float4 rr, const int i) {
        const int col = i * 4;
        bf162* o = reinterpret_cast<bf162*>(xn + (size_t)r * h + col);
        const bf162 o0 = __floats2bfloat162_rn(rr.x * rs * (1.f + __bfloat162float(norm_w[col])),
                                               rr.y * rs * (1.f + __bfloat162float(norm_w[col + 1])));
        const bf162 o1 = __floats2bfloat162_rn(rr.z * rs * (1.f + __bfloat162float(norm_w[col + 2])),
                                               rr.w * rs * (1.f + __bfloat162float(norm_w[col + 3])));
        if (wxn) {
            o[0] = o0;
            o[1] = o1;
        }
        if constexpr (G > 0) {
            // sweeps of 512 float4 (2048 k): a group's L float4s sit in L consecutive lanes of one
            // warp (L <= 32) and partial sweeps consist of whole warps (h4 % 32 == 0)
            const float2 f0 = __bfloat1622float2(o0), f1 = __bfloat1622float2(o1);
            float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
            for (int d = 1; d < L; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
            const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
            const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
            const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f0.y * inv);
            const int q2 = __float2int_rn(f1.x * inv), q3 = __float2int_rn(f1.y * inv);
            if constexpr (FMT == 2) {
                int sum = q0 + q1 + q2 + q3;
#pragma unroll
                for (int d = 1; d < L; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
                if ((i % L) == 0) {  // as gemm.cu i8v_rec_store<G, false>
                    constexpr int SUB = 128 / G;
                    float2* p = reinterpret_cast<float2*>(reinterpret_cast<float4*>(xsc) +
                                                          ((size_t)(r >> 4) * (h / 128) + col / 128) * (SUB * 2 * 8) +
                                                          ((col % 128) / G) * 2 * 8 + (r & 7)) + ((r >> 3) & 1);
                    const float cz = __int_as_float((int)0x4B400000 - 8 * sum);
                    p[0] = make_float2(cz, cz);
                    p[16] = make_float2(sc, -12582912.f * sc);
                }
            } else if constexpr (FMT == 1) {
                int sum = q0 + q1 + q2 + q3;  // record (sx, M_bits - 8 sum_g q) as x_to_i8_kernel
#pragma unroll
                for (int d = 1; d < L; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
                constexpr int NREC = (128 / G + 1) / 2;  // {sx0, C0, sx1, C1} per 128-k group
                if ((i % L) == 0) {
                    const int sub = (col % 128) / G;
                    *reinterpret_cast<float2*>(xsc + (((size_t)r * (h / 128) + col / 128) * NREC + sub / 2) * 4 + (sub & 1) * 2) =
                        make_float2(sc, __int_as_float((int)0x4B400000 - 8 * sum));
                }
            } else {  // master's format for gemm_i8_kernel: {sx, -M sx} pairs, SP = max(2, 128 / G) per 128-k group
                constexpr int SP = G == 128 ? 2 : 128 / G;
                if ((i % L) == 0)
                    *reinterpret_cast<float2*>(xsc + (((size_t)r * (h / 128) + col / 128) * SP + (col % 128) / G) * 2) =
                        make_float2(sc, -12582912.f * sc);
            }
            const uint32_t a = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                               ((uint32_t)(q3 & 0xFF) << 24);
            // MMA permutation within each 16-k half: u32 j holds k {2j, 2j+8, 2j+1, 2j+9}; this
            // thread's 4 k (4 i' .. 4 i' + 3, i' = i & 3 within the half) pair with lane ^ 2
            const uint32_t b = __shfl_xor_sync(0xffffffffu, a, 2);
            const int ip = i & 3;
            uint32_t out;
            if ((ip & 2) == 0) out = (a & 0xFF) | ((b & 0xFF) << 8) | (((a >> 8) & 0xFF) << 16) | (((b >> 8) & 0xFF) << 24);
            else out = ((b >> 16) & 0xFF) | (((a >> 16) & 0xFF) << 8) | (((b >> 24) & 0xFF) << 16) | ((a >> 24) << 24);
            const int j = 2 * (ip & 1) + (ip >> 1);
            reinterpret_cast<uint32_t*>(xq + (size_t)r * h + (col & ~15))[j] = out;
        }
    };
#pragma unroll
    for (int it = 0; it < KEEP; it++) {
        const int i = threadIdx.x + it * blockDim.x;
        if (i < h4) body(keep[it], i);
    }
    for (int i = threadIdx.x + KEEP * blockDim.x; i < h4; i += blockDim.x) body(r4[i], i);
}

__device__ __forceinline__ void st_ll(uint2* p, uint32_t data, uint32_t seq) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(data), "r"(seq) : "memory");
}
__device__ __forceinline__ uint2 ld_ll(const uint2* p) {
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

constexpr int kLLThreads = 1024, kLLMaxWords = 4;  // hidden <= 3 * 1024 * 4; 1024 threads keep
                                                    // enough PCIe reads in flight per row

__global__ void bump_epoch_kernel(unsigned* epoch) { QE_IDLE_PROBE_SITE; *epoch += 1; }
__device__ __forceinline__ unsigned long long gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void test_spin_kernel(unsigned long long ns) { QE_IDLE_PROBE_SITE;
    const unsigned long long t0 = gtimer_ns();
    while (gtimer_ns() - t0 < ns) {}
}


__device__ __forceinline__ uint32_t bf16_bits(float v) {
    const bf16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float bits_bf16(uint32_t u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float round_bf16(float v) { return bits_bf16(bf16_bits(v)); }

// LL all-reduce for decode: one block per token row. An 8-byte word carries three bf16 values
// and a 16-bit tag (64-bit stores are atomic, so a reader that sees the tag sees the data; a
// slot is rewritten every few collectives, so 16 bits cannot alias stale data). Each thread
// publishes its words, issues all peer loads before checking tags (re-polling only words that
// are not there yet), sums in fixed GPU order, updates the residual and applies the fused norm.
__global__ void __launch_bounds__(kLLThreads) allreduce_ll_kernel(
    float* __restrict__ resid, const float* __restrict__ partial, int h, Comm c, int rank,
    CommCounters ctr, int idx, const bf16* __restrict__ norm_w, float eps,
    bf16* __restrict__ xn, __half* __restrict__ xh, bool rsum) { QE_IDLE_PROBE_SITE;
    __shared__ float s_w[kLLThreads / 32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const unsigned ep = *ctr.epoch;
    const uint32_t tag = ((ep * 1024u + idx) % 65535u + 1u) << 16;  // never 0
    const int slot = ((ep & 1) << 1) | (idx & 1);  // differs from the previous collective's
    const int hw = (h + 2) / 3;
    const size_t slot_words = (size_t)kMaxBatchRows * ((c.ll_hidden + 2) / 3);
    auto region = [&](int g) { return c.ll + ((size_t)g * 4 + slot) * slot_words + (size_t)row * hw; };
    const float* pr = partial + (size_t)row * h;
    float* rr = resid + (size_t)row * h;

    uint2 mine[kLLMaxWords];
    uint2* my = region(rank);
#pragma unroll
    for (int j = 0; j < kLLMaxWords; j++) {
        const int w = tid + j * kLLThreads;
        if (w < hw) {
            const int i = 3 * w;
            const uint32_t a = bf16_bits(pr[i]);
            const uint32_t b = i + 1 < h ? bf16_bits(pr[i + 1]) : 0u;
            const uint32_t d = i + 2 < h ? bf16_bits(pr[i + 2]) : 0u;
            mine[j] = make_uint2(a | (b << 16), d | tag);
            st_ll(my + w, mine[j].x, mine[j].y);
        }
    }
    float acc[kLLMaxWords][3];
#pragma unroll
    for (int j = 0; j < kLLMaxWords; j++) acc[j][0] = acc[j][1] = acc[j][2] = 0.f;
    for (int g = 0; g < c.ngpu; g++) {  // fixed order -> identical residual on every GPU
        const uint2* src = region(g);
        uint2 u[kLLMaxWords];
#pragma unroll
        for (int j = 0; j < kLLMaxWords; j++) {
            const int w = tid + j * kLLThreads;
            if (w < hw) u[j] = g == rank ? mine[j] : ld_ll(src + w);
        }
#pragma unroll
        for (int j = 0; j < kLLMaxWords; j++) {
            const int w = tid + j * kLLThreads;
            if (w >= hw) continue;
            if (g != rank)
                for (unsigned ws = 0; (u[j].y & 0xFFFF0000u) != tag;) { u[j] = ld_ll(src + w); QE_WD_POLL(ws, kWdLL, g, tag, u[j].y); }
            acc[j][0] += bits_bf16(u[j].x & 0xFFFFu);
            acc[j][1] += bits_bf16(u[j].x >> 16);
            acc[j][2] += bits_bf16(u[j].y & 0xFFFFu);
        }
    }
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < kLLMaxWords; j++) {
        const int w = tid + j * kLLThreads;
        if (w >= hw) continue;
#pragma unroll
        for (int e = 0; e < 3; e++) {
            const int i = 3 * w + e;
            if (i >= h) break;
            const float r = rr[i] + (rsum ? round_bf16(acc[j][e]) : acc[j][e]);
            rr[i] = r;
            acc[j][e] = r;
            q += r * r;
        }
    }
    if (!norm_w) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) s_w[tid >> 5] = q;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kLLThreads / 32; w++) tot += s_w[w];
    const float rs = rsqrtf(tot / h + eps);
    bf16* o = xn + (size_t)row * h;
#pragma unroll
    for (int j = 0; j < kLLMaxWords; j++) {
        const int w = tid + j * kLLThreads;
        if (w >= hw) continue;
#pragma unroll
        for (int e = 0; e < 3; e++) {
            const int i = 3 * w + e;
            if (i >= h) break;
            const float v = acc[j][e] * rs * (1.f + __bfloat162float(norm_w[i]));
            if (xn) o[i] = __float2bfloat16(v);
            if (xh) store_xh(xh + (size_t)row * h, i, v);
        }
    }
}

// LL with 16-byte words: 7 bf16 + a 16-bit tag (14 of 16 bytes payload instead of 6 of 8), for
// the bandwidth-bound multi-row case. Relies on 16-byte aligned stores / loads to host memory
// being single PCIe transactions (checked by stress runs).
__device__ __forceinline__ void st_ll16(uint4* p, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_ll16(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
constexpr int kLL16Threads = 768;  // 7 * 768 = 5376 >= hidden

// P2P receive words are read by exactly one thread of one GPU (the buffer's owner): once consumed,
// the word is cleared (tag 0 never matches), so a later collective can only ever see words written
// for it. Without this a word that went unwritten for a multiple of the tag period (rows or
// protocol not used for a while: m changes, all-to-all <-> reduce-scatter) could alias.
__device__ __forceinline__ void ll16_consume(const uint4* p) {
    st_ll16(const_cast<uint4*>(p), make_uint4(0u, 0u, 0u, 0u));
}

