// GLM decode step: step kernels: expert plan, host requests, read-through admissions, background copies, CPU-lane waits. Lines 57-384 of src/glm/glm_step.cu before the split.
// Holds: k_xreq, k_plan, k_eflag, k_pub_pred, k_wait_dec, admit_copy, k_admit, BgList, k_bgq, k_bgq_fin, k_spin, k_bgq_one and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm; not a standalone header.
// plan: distinct experts of the m rows (one warp: lane i = selection i, row i / 8); hot ones -> jobs (slot pointers),
// cold ones -> host request (rank 0)
// rank 0: the MoE input rows -> the host request (many blocks, float4; k_plan then publishes without copying)
__global__ void k_xreq(const float* x, int n4, MoeReq* req) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
        reinterpret_cast<float4*>(&req->x[0][0])[i] = reinterpret_cast<const float4*>(x)[i];
    __threadfence_system();
}
__global__ void k_plan(const int* ids, const float* wts, int m, const int* slot, const char* slab, const __grid_constant__ SliceL sl, XJob* jobs,
                       int* njobs, MoeReq* req, const float* x, const unsigned* seq, bool copy_x = true,
                       const volatile int* bw_done = nullptr, const int* bw_need = nullptr) {
    __shared__ int se[MXE];
    __shared__ float sw[MXE];
    if (bw_done) {  // round 17 (GLM_BG_PERL): this layer's boundary copies (and every earlier layer's) have landed
        if (threadIdx.x == 0) {
            const int need = *bw_need;
            long long n = 0;
            while ((int)((unsigned)*bw_done - (unsigned)need) < 0)  // review r17 L3: wrap-safe (monotonic counters)
                if (++n > (1ll << 34)) __trap();
            __threadfence();
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        const int ln = threadIdx.x, n = m * TOPK;
        const bool v = ln < n;
        const int e = v ? ids[ln] : -1 - ln;
        se[ln] = e;
        sw[ln] = v ? wts[ln] : 0.f;
        __syncwarp();
        int first = ln;  // first lane with the same expert
        for (int j = 0; j < ln; j++)
            if (se[j] == e) { first = j; break; }
        const bool lead = v && first == ln;
        const int s_ = v ? __ldcg(slot + e) : -1;  // round 11: L2 (the boundary copies update the table from another stream)
        const unsigned hotm = __ballot_sync(0xffffffffu, lead && s_ >= 0);
        const unsigned coldm = __ballot_sync(0xffffffffu, lead && s_ < 0);
        const unsigned below = (1u << ln) - 1u;
        if (req && v) { req->ids[ln / TOPK][ln % TOPK] = e; req->hot[ln / TOPK][ln % TOPK] = s_ >= 0; }
        if (lead) {
            // rows / weights go straight to their destination (no runtime-indexed local arrays: no stack frame)
            int* rd = nullptr;
            float* wd = nullptr;
            int* nd = nullptr;
            if (s_ >= 0) {
                XJob& J = jobs[__popc(hotm & below)];
                set_job(J, slab, sl, s_);
                rd = J.r; wd = J.w; nd = &J.nr;
            } else if (req) {
                const int c = __popc(coldm & below);
                req->ce[c] = e;
                rd = req->crow[c]; wd = req->cw[c]; nd = &req->cnr[c];
            }
            if (nd) {
                int nr = 0;
                for (int j = ln; j < n; j++)
                    if (se[j] == e) { rd[nr] = j / TOPK; wd[nr] = sw[j]; nr++; }
                *nd = nr;
            }
        }
        if (ln == 0) {
            *njobs = __popc(hotm);
            if (req) { req->m = m; req->ncold = __popc(coldm); }
        }
    }
    if (!req) return;
    if (copy_x)
        for (int i = threadIdx.x; i < m * H; i += blockDim.x) req->x[i / H][i % H] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*)&req->seq = *seq;
    }
}

__global__ void k_eflag(MoeReq* req, const unsigned* seq) { *(volatile unsigned*)&req->eseq = *seq; }
__global__ void k_pub_pred(const int* pids, const float* pw, int m, MoeReq* req, const unsigned* seq) {
    const int i = threadIdx.x;
    if (i < m * TOPK) { req->pids[i / TOPK][i % TOPK] = pids[i]; req->pw[i / TOPK][i % TOPK] = pw[i]; }
    __threadfence_system();
    __syncthreads();
    if (i == 0) *(volatile unsigned*)&req->pseq = *seq;
}

__global__ void k_wait_dec(const MoeDec* dec, const unsigned* seq) {
    const unsigned s = *seq;
    long long n = 0;
    while (ld_vol(&dec->seq) != s)
        if (++n > (1ll << 34)) __trap();
    __threadfence_system();
}

// read-through admission: this card's slice (one contiguous tile-major block of the host copy) -> row-major slot.
// grid (MXE, 48)
// one card slice: tile-major host block -> row-major slot; threads (blockIdx.y, threadIdx.x) of gridDim.y blocks
__device__ __forceinline__ void admit_copy(const char* src, char* dst, SliceL sl, SliceL ss) {
    const int ni = sl.ni;
    const size_t ng = (size_t)512 * (ni / 4), ns = (size_t)32 * (ni / 8), nd = (size_t)(ni / 8) * (H / 4),
                 nds = (size_t)(ni / 64) * (H / 8);
    const size_t tot = 2 * ng + 2 * ns + nd + nds;
    for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.y * blockDim.x) {
        size_t jj = i, so, dof;
        if (jj < 2 * ng) {
            const bool up = jj >= ng;
            jj %= ng;
            const size_t r = jj / (ni / 4), c = (jj % (ni / 4)) * 4;
            dof = (up ? sl.uq : sl.gq) + (r * ni + c) * 4;
            if (ss.gu3) {
                *reinterpret_cast<uint4*>(dst + dof) = gu3_expand(src + (up ? ss.uq : ss.gq), r, c);
                continue;
            }
            so = (up ? ss.uq : ss.gq) + (((c / 32) * 512 + r) * 32 + c % 32) * 4;
        } else if ((jj -= 2 * ng) < 2 * ns) {
            const bool up = jj >= ns;
            jj %= ns;
            const size_t g = jj / (ni / 8), c = (jj % (ni / 8)) * 8;
            dof = (up ? sl.us : sl.gs) + (g * ni + c) * 2; so = (up ? ss.us : ss.gs) + (((c / 32) * 32 + g) * 32 + c % 32) * 2;
        } else if ((jj -= 2 * ns) < nd) {
            const size_t r = jj / (H / 4), c = (jj % (H / 4)) * 4;
            dof = sl.dq + (r * H + c) * 4; so = ss.dq + (((c / 32) * (ni / 8) + r) * 32 + c % 32) * 4;
        } else {
            jj -= nd;
            const size_t g = jj / (H / 8), c = (jj % (H / 8)) * 8;
            dof = sl.ds + (g * H + c) * 2; so = ss.ds + (((c / 32) * (ni / 64) + g) * 32 + c % 32) * 2;
        }
        *reinterpret_cast<uint4*>(dst + dof) = *reinterpret_cast<const uint4*>(src + so);
    }
}
// read-through admission: this card's slice (one contiguous tile-major block of the host copy) -> row-major slot.
// grid (MXE, 48)
__global__ void k_admit(const MoeDec* dec, const char* hxl, size_t stride, size_t soff, char* slab, SliceL sl, SliceL ss,
                        SliceL ss3, size_t flag_off, int bgm = 0) {
    int j = blockIdx.x;
    if (bgm) { if (j >= dec->nbg) return; j += dec->nadm; }
    else if (j >= dec->nadm) return;
    if (flag_off && hxl[(size_t)dec->e[j] * stride + flag_off]) ss = ss3;  // mixed tiers: this expert is gu3
    admit_copy(hxl + (size_t)dec->e[j] * stride + soff, slab + (size_t)dec->slot[j] * sl.bytes, sl, ss);
}
// round 11: background admissions deferred to the step boundary (GLM_BG_BOUND): the queue of the finished step, copied
// while the GPU runs the lm_head / MTP and the host DRAM is idle; grid (n, blocks)
// the queue is passed by value (kernel parameters are fixed at launch): the coordinator refills the host queue for the
// next step as soon as rank 0 passes layer 3, while a slower rank's copies / table update may still be pending
struct BgList {
    static constexpr int CAP = 64;
    short l[CAP], e[CAP];
    int slot[CAP];
};
__global__ void k_bgq(const BgList q_, int n, const char* const* hx_layer, size_t stride, size_t soff, char* slab, SliceL sl,
                      SliceL ss, SliceL ss3, size_t flag_off) {
    const int j = blockIdx.x;
    if (j >= n) return;
    const BgList* q = &q_;
    const char* hx = hx_layer[q->l[j]];
    if (flag_off && hx[(size_t)q->e[j] * stride + flag_off]) ss = ss3;
    admit_copy(hx + (size_t)q->e[j] * stride + soff, slab + (size_t)q->slot[j] * sl.bytes, sl, ss);
}
__global__ void k_bgq_fin(const BgList q_, int n, int* slots_all, volatile int* flag) {
    if (threadIdx.x != 0) return;
    const BgList* q = &q_;
    for (int j = 0; j < n; j++) slots_all[q->l[j] * NE + q->e[j]] = q->slot[j];
    __threadfence_system();
    *flag = 0;
}
// round 11 debug (anomaly bisect): spin for ns on the GPU clock (GLM_DELAY = rank,layer,blk,us; GLM_HOG = blocks,us)
__global__ void k_spin(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
// round 17 (GLM_BG_PERL): one boundary copy landed: its slot-table entry, then the card's done count
__global__ void k_bgq_one(int key, int slot, int* slots_all, volatile int* done, int v) {
    slots_all[key] = slot;
    __threadfence();
    *done = v;
}
__global__ void k_bgq_wait(const volatile int* flag, int count) {
    long long n = 0;
    while (*flag != 0)
        if (++n > (1ll << 34)) __trap();
    __threadfence();
    if (!count) return;  // r12 (review P2): the host-memory counters only under GLM_PFSTAT
    if (n) atomicAdd((int*)(flag + 8), 1);  // debug: waits that spun
    atomicAdd((int*)(flag + 12), 1);
}
// after the copies: slot tables (admitted -> slot, victims -> -1) and the admitted experts' jobs
__global__ void k_admit_fin(const MoeDec* dec, int* slots_all, const char* slab, const __grid_constant__ SliceL sl, XJob* jobs, int* njobs,
                            const char* hxl, size_t stride, size_t soff) {
    if (threadIdx.x != 0) return;
    const int n = dec->nadm;
    for (int j = 0; j < n + dec->nbg + dec->nbgd; j++)  // background victims too (incl. the deferred ones): their slots are overwritten after this
        if (dec->ve[j] >= 0) slots_all[dec->vl[j] * NE + dec->ve[j]] = -1;
    for (int j = 0; j < n; j++) {
        slots_all[dec->l * NE + dec->e[j]] = dec->slot[j];
        XJob& J = jobs[j];
        set_job(J, slab, sl, dec->slot[j]);
        J.nr = dec->nr[j];
        for (int i = 0; i < J.nr; i++) { J.r[i] = dec->row[j][i]; J.w[i] = dec->w[j][i]; }
    }
    for (int j = 0; j < dec->nzc; j++) {  // zero-copy jobs: this card's slice in the host copy
        XJob& J = jobs[n + j];
        const char* b = hxl + (size_t)dec->ze[j] * stride + soff;
        J.x.gq = (const int*)(b + sl.gq); J.x.uq = (const int*)(b + sl.uq); J.x.dq = (const int*)(b + sl.dq);
        J.x.gs = (const __half*)(b + sl.gs); J.x.us = (const __half*)(b + sl.us); J.x.ds = (const __half*)(b + sl.ds);
        J.x.ld = sl.ni; J.x.c0 = 0; J.x.r0 = 0; J.x.host = true;
        J.nr = dec->znr[j];
        for (int i = 0; i < J.nr; i++) { J.r[i] = dec->zrow[j][i]; J.w[i] = dec->zw[j][i]; }
    }
    *njobs = n + dec->nzc;
}
// round 8: background admissions are usable once copied (from the next step on)
__global__ void k_admit_bgfin(const MoeDec* dec, int* slots_all) {
    if (threadIdx.x != 0) return;
    for (int j = dec->nadm; j < dec->nadm + dec->nbg; j++) slots_all[dec->l * NE + dec->e[j]] = dec->slot[j];
}
// rank 0: wait for the CPU lane's rows and add them
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// round 15 (GLM_LANE_DEFER): every rank adds the CPU lane's rows of a MoE layer into the residual streams,
// R[t][k][i] += pd[t][k] * y[t][i] (pd = that layer's block-1 post weights), after waiting for the lane
// review r16 L4: one polling thread per card (k_wait_out), then the add without polling
__global__ void k_wait_out(const MoeOut* out, const unsigned* seq, unsigned long long* ts) {
    if (ts) ts[0] = gtimer();  // stamps 14 / 15: entry, lane rows seen
    const unsigned s = *seq;
    long long n = 0;
    while (ld_vol(&out->seq) != s)
        if (++n > (1ll << 34)) __trap();
    __threadfence_system();
    if (ts) ts[1] = gtimer();
}
__global__ void k_def_add(const MoeOut* out, float* R, const float* pd, int m) {
    const int n4 = m * H / 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 v;
        const float4* src = reinterpret_cast<const float4*>(&out->y[0][0]);
        asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src + i) : "memory");
        const int t = i / (H / 4), c = i % (H / 4);
#pragma unroll
        for (int k = 0; k < HC; k++) {
            const float w = pd[t * 4 + k];
            float4* d = reinterpret_cast<float4*>(R + (size_t)t * RW + (size_t)k * H) + c;
            float4 r = *d;
            r.x += w * v.x; r.y += w * v.y; r.z += w * v.z; r.w += w * v.w;
            *d = r;
        }
    }
}
__global__ void k_cp4(const float* a, float* b, int n) { if ((int)threadIdx.x < n) b[threadIdx.x] = a[threadIdx.x]; }
// round 22 ([glm-r22-poll]): one poller (the first block to arrive, ld.acquire.sys on the host flag) publishes the seen seq into a device
// flag (st.release.gpu) that the other blocks spin on (L2): 16 blocks reading the same host line serialised at the host
// bridge (~7 us to see an already set flag) and each paid a __threadfence_system (~2-3 us); wflag == nullptr = the
// round-13 form (every block polls the host): no caller since GLM_WAIT_OLD was removed, kept so the SASS stays equal
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned ld_acq_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__global__ void k_wait_add(const MoeOut* out, const unsigned* seq, float* part, int m, unsigned long long* ts,
                           unsigned* wflag) {
    if (threadIdx.x == 0) {
        const unsigned s = *seq;
        long long n = 0;
        if (!wflag) {
            while (ld_vol(&out->seq) != s)
                if (++n > (1ll << 34)) __trap();
            __threadfence_system();
        } else if (atomicExch(wflag + 1, s) != s) {  // the first block to arrive is the poller (review r22 M1: no
                                                     // dependence on block 0 being resident); s only grows
            while (ld_acq_sys(&out->seq) != s)
                if (++n > (1ll << 34)) __trap();
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(wflag), "r"(s) : "memory");
        } else {
            while (ld_acq_gpu(wflag) != s)
                if (++n > (1ll << 34)) __trap();
        }
        if (ts && blockIdx.x == 0) ts[0] = gtimer();
    }
    __syncthreads();
    // round 13: one 16-byte volatile load per thread, all of a thread's loads issued before any add (4-byte volatile
    // loads interleaved with the stores were serial PCIe round trips: ~12 us per layer for 48 KB); same adds
    const int n4 = m * H / 4;
    for (int i0 = blockIdx.x * blockDim.x + threadIdx.x; i0 < n4; i0 += 2 * gridDim.x * blockDim.x) {
        const int i1 = i0 + gridDim.x * blockDim.x;
        float4 v0, v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        const float4* src = reinterpret_cast<const float4*>(&out->y[0][0]);
        asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v0.x), "=f"(v0.y), "=f"(v0.z), "=f"(v0.w) : "l"(src + i0) : "memory");
        if (i1 < n4)
            asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v1.x), "=f"(v1.y), "=f"(v1.z), "=f"(v1.w) : "l"(src + i1) : "memory");
        float4* d = reinterpret_cast<float4*>(part);
        float4 p0 = d[i0];
        p0.x += v0.x; p0.y += v0.y; p0.z += v0.z; p0.w += v0.w;
        d[i0] = p0;
        if (i1 < n4) {
            float4 p1 = d[i1];
            p1.x += v1.x; p1.y += v1.y; p1.z += v1.z; p1.w += v1.w;
            d[i1] = p1;
        }
    }
    if (ts && blockIdx.x == 0) {
        __syncthreads();
        if (threadIdx.x == 0) ts[1] = gtimer();
    }
}

