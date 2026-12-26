// Flash-Next / Qwen4 kernels: KV streaming block residency (FLASH_KV_STREAM). Lines 2443-2593 of flash_kernels.cuh before the R4 split.
// Holds: owned_upto, kv_need_* helpers, k_kv_need, k_kv_trim, k_kv_inval.
// A piece of kernels.cuh, included there inside namespace flash after kernels/exchange.cuh; not a standalone header.
// ------------------------------------------------------------------ QSA block selection (indexer)
// owned positions <= pos (rows of this card's cache)
__device__ __forceinline__ int owned_upto(const Plan& p, int pos) {
    if (pos < 0) return 0;
    const int nper = pos / p.period, rem = pos % p.period - p.own0;
    return nper * p.own + (rem < 0 ? 0 : min(rem + 1, p.own));
}
// ---- KV streaming: block residency. One call per (layer, kind) launch: every block a coming reader / writer of the
// call's rows needs is made resident in the layer's block cache, synchronously (copied from the host rows by the
// warp that claims it). Physical block state st[i] = (use id << 32) | logical block (0xffffffff: none); a block used
// by the current call (use id == call id) is never evicted, so the call's whole set stays until its kernels ran.
// Victims: a clock over the physical blocks (hand), first block whose use id is older. No victim (the call needs
// more than P blocks): the block stays uncached (pt -1) and its readers read the host rows.
// entries e = warp0, warp0 + nw, ... of a row: its selected blocks sel[0..ns) then its blocks [tb0, tb1) (tail, or
// every visible block without selection); rb = the row's region start row
// pout (optional): per entry the resolved block for the reader (physical block, or -(logical block + 1): host rows)
__device__ __forceinline__ void kv_need_ents(const KvPool& kp, unsigned id, size_t rb, const int* sel, int ns, int tb0,
                                             int tb1, int warp0, int nw, int* pout = nullptr) {
    const int lane = threadIdx.x & 31;
    const int ne = ns + (tb1 - tb0);
    for (int e = warp0; e < ne; e += nw) {
        const int b = (int)(rb / IDX_R) + (e < ns ? sel[e] : tb0 + (e - ns));  // logical block
        int phys = -1, res = -(b + 1);
        bool load = false;
        if (lane == 0) {
            for (int tries = 0; tries < 1 << 20; tries++) {
                const int c = __ldcg(kp.pt + b);
                if (c >= 0) {
                    const unsigned long long w = __ldcg(kp.st + c);
                    if ((unsigned)w != (unsigned)b) continue;  // being evicted: its pt changes next
                    if ((unsigned)(w >> 32) == id) { res = c; break; }  // hit, already marked by this call
                    if (atomicCAS(kp.st + c, w, ((unsigned long long)id << 32) | (unsigned)b) == w) { res = c; break; }  // hit
                    continue;
                }
                if (c == -2) {  // another warp loads it in this call: without a result list nothing to wait for
                    if (!pout) break;
                    __nanosleep(32);
                    continue;
                }
                if (atomicCAS(kp.pt + b, -1, -2) != -1) continue;
                // claimed: a victim among the blocks the cache may use now (ctl[6])
                const int Pe = (int)__ldcg(kp.ctl + 6);
                for (int k = 0; k < 2 * Pe && phys < 0; k++) {
                    const int i = (int)(atomicAdd(kp.ctl + 1, 1u) % (unsigned)Pe);
                    const unsigned long long w = __ldcg(kp.st + i);
                    if ((unsigned)(w >> 32) >= id) continue;
                    if (atomicCAS(kp.st + i, w, ((unsigned long long)id << 32) | (unsigned)b) != w) continue;
                    const unsigned o = (unsigned)w;
                    if (o != 0xffffffffu) atomicCAS(kp.pt + o, i, -1);
                    phys = i;
                }
                if (phys < 0) { atomicExch(kp.pt + b, -1); atomicAdd(kp.ctl + 4, 1u); }
                else { load = true; atomicAdd(kp.ctl + 3, 1u); res = phys; }
                break;
            }
            if (pout) pout[e] = res;
        }
        load = __shfl_sync(0xffffffffu, load, 0);
        phys = __shfl_sync(0xffffffffu, phys, 0);
        if (!load) continue;
        const size_t g0 = (size_t)b * IDX_R, d0 = (size_t)phys * IDX_R;
        if (kp.k4) {  // 4-bit: 4 rows = K 1024 B, V 1024 B (64 uint4 each), scales 32 + 32 floats
            const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * (HD / 2));
            const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * (HD / 2));
            uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * (HD / 2));
            uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * (HD / 2));
            uint4 x[4];
#pragma unroll
            for (int j = 0; j < 2; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[2 + j] = __ldcv(sv + lane + 32 * j); }
            const float a = __ldcv(kp.m.hks + g0 * NKV * 4 + lane), c = __ldcv(kp.m.hvs + g0 * NKV * 4 + lane);
#pragma unroll
            for (int j = 0; j < 2; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[2 + j]; }
            kp.ks[d0 * NKV * 4 + lane] = a;
            kp.vs[d0 * NKV * 4 + lane] = c;
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicExch(kp.pt + b, phys);
            continue;
        }
        // 4 rows: K 2048 B, V 2048 B (128 uint4 each), scales 8 + 8 floats
        const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * HD);
        const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * HD);
        uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * HD);
        uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * HD);
        uint4 x[8];
#pragma unroll
        for (int j = 0; j < 4; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[4 + j] = __ldcv(sv + lane + 32 * j); }
        float sc = 0.f;
        if (lane < 8) sc = __ldcv(kp.m.hks + g0 * NKV + lane);
        else if (lane < 16) sc = __ldcv(kp.m.hvs + g0 * NKV + lane - 8);
#pragma unroll
        for (int j = 0; j < 4; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[4 + j]; }
        if (lane < 8) kp.ks[d0 * NKV + lane] = sc;
        else if (lane < 16) kp.vs[d0 * NKV + lane - 8] = sc;
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicExch(kp.pt + b, phys);
    }
}
// the row's block range besides its selection: the tail (rows of its incomplete block) or, without selection (ns < 0),
// every visible block
__device__ __forceinline__ void kv_need_range(const Plan& p, int pos, int ns, int& tb0, int& tb1) {
    const int nra = owned_upto(p, pos);
    tb1 = (nra + IDX_R - 1) / IDX_R;
    tb0 = ns < 0 ? 0 : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1) / IDX_R;
}
// the last block of a call advances the call id (thread 0, after the block's entries)
__device__ __forceinline__ void kv_need_done(const KvPool& kp, unsigned id, unsigned nblocks) {
    __threadfence();
    if (atomicAdd(kp.ctl + 2, 1u) == nblocks - 1) {
        kp.ctl[2] = 0;
        atomicExch(kp.ctl, id);
        __threadfence();
    }
}
// readers' keys of each row resident (no selection, or a selection not fused into k_idx_select).
// grid (ceil(KN_ENT / 8), rows), 256 threads (a warp per entry)
constexpr int KN_ENT = IDX_TOPB + 2;
__global__ void __launch_bounds__(256) k_kv_need(KvPool kp, const int* __restrict__ pos0, const int* __restrict__ rpos,
                                                 const int* __restrict__ rbase, const int* __restrict__ sel,
                                                 const int* __restrict__ nsel, int lbmax, Plan p, int toff = 0,
                                                 int* __restrict__ psel = nullptr) { QE_IDLE_PROBE_SITE;
    const unsigned id = __ldcg(kp.ctl) + 1;
    const int t = blockIdx.y + toff;
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb = rbase ? (size_t)rbase[t] : 0;
    int ns = sel ? nsel[t] : -1, tb0, tb1;
    kv_need_range(p, pos, ns, tb0, tb1);
    if (ns < 0) ns = 0;
    kv_need_ents(kp, id, rb, sel ? sel + (size_t)t * lbmax : nullptr, ns, tb0, tb1, blockIdx.x * 8 + (threadIdx.x >> 5), gridDim.x * 8,
                 psel ? psel + (size_t)blockIdx.y * lbmax : nullptr);
    __syncthreads();
    if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x * gridDim.y);
}
// the cache may use physical blocks [0, pe) from now on: blocks >= pe are dropped (lent to the expert cache)
__global__ void k_kv_trim(KvPool kp, int pe) { QE_IDLE_PROBE_SITE;
    if (blockIdx.x == 0 && threadIdx.x == 0) kp.ctl[6] = (unsigned)pe;
    for (int i = pe + blockIdx.x * blockDim.x + threadIdx.x; i < kp.P; i += gridDim.x * blockDim.x) {
        const unsigned long long w = kp.st[i];
        const unsigned o = (unsigned)w;
        if (o != 0xffffffffu && kp.pt[o] == i) kp.pt[o] = -1;
        kp.st[i] = 0xffffffffull;
    }
}
// drop the cached copies of logical blocks [b0, b1) (their host rows changed: archive restore, region move)
__global__ void k_kv_inval(KvPool kp, int b0, int b1) { QE_IDLE_PROBE_SITE;
    for (int b = b0 + blockIdx.x * blockDim.x + threadIdx.x; b < b1; b += gridDim.x * blockDim.x) {
        const int c = kp.pt[b];
        if (c >= 0) { kp.st[c] = 0xffffffffull; kp.pt[b] = -1; }
    }
}
