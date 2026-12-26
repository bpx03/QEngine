// [disk-tier-r2 / r3] Qwen4 disk tier on one small card (-2.4, 2.9; DECISIONS 2026-12-09):
// included by engine.cu inside namespace flash (one translation unit). std / project headers come from engine.cu's top.
//
// R2, the group file: every routed expert's final group bytes (tier_disk_file.h), written once at the first disk-tier start
// from the load's own repack (cold groups land in a mapped bounce instead of a pinned host copy, resident groups are copied
// back from VRAM), under a unique temp name while holding <file>.lock, then checksums + header + fsync + rename. Later starts
// take it when the header and the checksum table match and a few groups the load re-derives equal the file's; they skip the
// cold groups' gather and repack. Location: FLASH_DISK_DIR (experts-<fingerprint>.qgrp: several models may share it), else the
// model directory when writable (experts.qgrp), else QE_CACHE_DIR / $HOME/.cache/qengine (Windows: %LOCALAPPDATA%\qengine)
// /<fingerprint>/experts.qgrp. No space: no disk tier (today's pinning).
//
// R3, the decode / prefill miss path:
//   - the RAM tier holds only the planned experts (the host plan's tier, at least its floor), LRU (tier_disk_ram.h), in
//     pinned + mapped slabs of 64 MB (one slot = one expert's cold groups);
//   - a cold group with no RAM or VRAM copy has an absent entry in the cold table (kDtAbsent | j << 2 | 2: bit 0 clear = not
//     a host address, bit 62 = absent, j = the group's index in its layer); grp_ptr hands it to the job list unchanged;
//   - after each layer's job list, k_dt_gate (one block, in the step graph) collects the absent groups; none and no host
//     request: it returns at once. Else it hands the list to the host through mapped memory and spins (the n-gram staging
//     pattern, k_ngram_handoff, with the collective watchdog), then applies the host's table patches and rewrites the jobs;
//   - the service thread (one per worker, polls like the n-gram thread) takes slots (free, else LRU victims not read by this
//     layer, not pinned by a copy in flight), reads the experts with O_DIRECT from the reader pool, and answers
//     (tier_disk_gate.h). Evictions are applied by the gate kernel in stream order, so no kernel can read a slot after it
//     was given to another expert;
//   - every expert's first read after start is checked against the file's group checksums (FLASH_DISK_CHECK=0: off;
//     FLASH_DISK_VERIFY=1: every read). A read that still fails after the retries, or still mismatches after a re-read, fails
//     only the requests that use the expert: their rows get a poison group (non-finite: the NaN guard fails those requests),
//     the table entry stays absent (the next step tries again), the file is renamed to <file>.bad so the next start writes it
//     anew ([disk-tier-r23fix] review M3);
//   - the VRAM expert cache copies from RAM slots (pinned until their copy event; at most pin_cap distinct slots pinned at a
//     time, so a gate always finds a slot: review M5); a group that is not in RAM is not admitted;
//   - host memory pressure: the service thread watches MemAvailable (cgroup included) against the tier margin and retires
//     slabs from the end; their experts leave at the next gates (a gate asks the host when a shrink is pending) or, while no
//     step runs, on the slab thread (review H1: an idle server gives the memory back too), and the empty slabs are
//     unregistered and freed by the slab thread;
//   - the service thread makes no CUDA call while serving: cudaHostRegister / Unregister wait for the device (a gate spinning
//     on the service thread would deadlock, measured: the watchdog tripped after 20 s), so slabs are added and released by a
//     separate slab thread inside the driver gate's idle gaps (drv_gate.h Reg), and the copy pins are released through a
//     mapped sequence word a one-thread kernel writes behind the copies (no cudaEventQuery).
// Exactness: the bytes are the repack's wherever they are read from: outputs are bit-exact against the all-in-RAM engine.

static_assert(kDtAbsent == qe_disktier::kAbsent, "one absent encoding (tier_disk_gate.h)");  // (kDtAbsent, dt_absent: engine.h)

constexpr int kDtMaxCold = 2048;     // cold groups of one layer: (NE + 1) x NGRP <= 1028
constexpr int kDtMaxPatch = 16384;   // table patches per gate (a shrink continues at the next gates)
struct DtGate {
    unsigned* flags;  // [0] request seq (device), [1] done seq (host), [2] host wants a sync point, [3] misses, [4] the batch's rows,
                      // [5] layer coff, [6] kind (1 prefill), [7] patches, [9] the layer + 1 of the last gate the GPU entered (written
                      // by every gate, request or not: [disk-tier-r4] a hint that arrives after its layer's gate is late), [12] the last
                      // copy-pin batch done (k_dt_mark)
    int* miss;        // the layer's absent groups (layer-local j)
    const unsigned long long* addr;   // answer: device address of each missed group (miss order)
    const unsigned long long* patch;  // answer: [ci, old (0: any), new] x patches
};

// the per-layer gate (see the top): jobs = MoeJob or PfJob array (MoeJob first), stride its size
__global__ void __launch_bounds__(256) k_dt_gate(char* __restrict__ jobs, int stride, const int* __restrict__ njobs, DtGate g, int coff,
                                                 int kind, uintptr_t* __restrict__ tab, int layer, int rows) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned bm[kDtMaxCold / 32];
    __shared__ short idx[kDtMaxCold];
    __shared__ int nm, go;
    const int t = threadIdx.x;
    for (int i = t; i < kDtMaxCold / 32; i += blockDim.x) bm[i] = 0;
    if (t == 0) {
        nm = 0;
        *reinterpret_cast<volatile unsigned*>(g.flags + 9) = (unsigned)layer + 1u;  // ([disk-tier-r4] where the GPU is: a posted write)
    }
    __syncthreads();
    const int n = *njobs;
    for (int i = t; i < n; i += blockDim.x) {
        const uintptr_t b = *reinterpret_cast<const uintptr_t*>(jobs + (size_t)i * stride);
        if (!dt_is_absent(b)) continue;
        const int j = (int)((b >> 2) & 0xFFFFF);
        if (j >= kDtMaxCold) __trap();
        const unsigned bit = 1u << (j & 31), old = atomicOr(&bm[j >> 5], bit);
        if (!(old & bit)) {
            const int k = atomicAdd(&nm, 1);
            idx[j] = (short)k;
            g.miss[k] = j;
        }
    }
    __syncthreads();
    if (t == 0) go = nm > 0 || *reinterpret_cast<volatile unsigned*>(g.flags + 2) != 0u;
    __syncthreads();
    if (!go) return;
    if (t == 0) {
        g.flags[3] = (unsigned)nm;
        g.flags[4] = (unsigned)rows;
        g.flags[5] = (unsigned)coff;
        g.flags[6] = (unsigned)kind;
        __threadfence_system();
        const unsigned s = *reinterpret_cast<volatile unsigned*>(g.flags) + 1u;
        qe_st_release_sys(g.flags, s);
        for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(g.flags + 1) - s) < 0;) {
            qe_wsleep(256);
            QE_WD_POLL(ws_, kWdQsaX, -1, s, qe_ld_acquire_sys(g.flags + 1));
        }
    }
    __syncthreads();
    const int np = (int)*reinterpret_cast<volatile unsigned*>(g.flags + 7);
    const volatile unsigned long long* pt = g.patch;
    for (int p = t; p < np; p += blockDim.x) {
        const unsigned long long ci = pt[3 * p], old = pt[3 * p + 1], nv = pt[3 * p + 2];
        if (old == 0ull || tab[ci] == old) tab[ci] = (uintptr_t)nv;
    }
    if (nm == 0) return;
    const volatile unsigned long long* ad = g.addr;
    for (int i = t; i < n; i += blockDim.x) {
        MoeJob* jb = reinterpret_cast<MoeJob*>(jobs + (size_t)i * stride);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(jb->gq);
        if (!dt_is_absent(b0)) continue;
        const char* b = reinterpret_cast<const char*>((uintptr_t)ad[idx[(b0 >> 2) & 0xFFFFF]]);
        jb->gq = reinterpret_cast<const uint4*>(b);
        if (GRP_BYTES == GRP_BYTES8) {
            jb->gs = reinterpret_cast<const __half*>(b + ExpertLayout<8>::gs);
            jb->dq = reinterpret_cast<const uint4*>(b + ExpertLayout<8>::dq);
            jb->ds = reinterpret_cast<const __half*>(b + ExpertLayout<8>::ds);
        } else {
            jb->gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb->dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb->ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
        }
    }
}

// [disk-tier-r23fix] (review H1) the idle eviction's table patches (same rule as the gate's), launched by the slab thread
// while no step is in flight
__global__ void k_dt_patch(const unsigned long long* __restrict__ pt, int np, uintptr_t* __restrict__ tab) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < np; p += gridDim.x * blockDim.x) {
        const unsigned long long ci = pt[3 * p], old = pt[3 * p + 1], nv = pt[3 * p + 2];
        if (old == 0ull || tab[ci] == old) tab[ci] = (uintptr_t)nv;
    }
}

// behind a batch of expert-cache copies out of RAM slots: their pins may go (the service thread reads the word, no CUDA call)
__global__ void k_dt_mark(unsigned* word, unsigned seq) {
    __threadfence_system();
    *reinterpret_cast<volatile unsigned*>(word) = seq;
}

// [disk-tier-r5b] exact staging of a prefill layer (b). After the layer's gate every job has an
// address; the touched groups whose table entry is host memory (a RAM-tier slot: bit 0; or still absent: the gate read it into a
// slot or answered the poison group, and the jobs carry that address) are copied once by the SMs into the staging ring (own part
// [0, n0), extension [n0, n0 + nx) while a big batch holds it) and every job of such a group is pointed at the copy. Only the
// layer's real routing decides (no prediction, nothing read that no row uses), and each group crosses PCIe once instead of once
// per 64-row job of the zero-copy MoE. Groups past the ring's capacity stay zero-copy. Same bytes: bit-exact.
// k_dt_xplan: one block of NE threads, the job layout of k_jobs_pf (per expert jbase + q * ng + k) recomputed from the routing
struct DtXCp {
    const int4* src;
    int4* dst;
};
// [disk-tier-r5bfix] (review L4) a layer whose MoE runs in parts (2,048-row parts of a big batch) stages each group once: the first
// part (first = 1) clears pos (the group's ring position this layer, -1 none) and the count; later parts point their jobs at the
// positions the earlier parts filled and copy only the groups new to the layer (cp / ncp: this part's copies, tot: positions used)
__global__ void __launch_bounds__(NE) k_dt_xplan(int C, const int* __restrict__ gmap, ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                 PfJob* __restrict__ jobs, char* __restrict__ ring, int n0, char* __restrict__ ext, int nx,
                                                 DtXCp* __restrict__ cp, int* __restrict__ ncp, unsigned long long* __restrict__ stat,
                                                 int first, int* __restrict__ pos, int* __restrict__ tot) {
    QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE], wtot[NWE], nst, novr, base;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (first)
        for (int i = e; i < NE * NGRP; i += NE) pos[i] = -1;
    if (e == 0) {
        base = first ? 0 : *tot;
        nst = base;
        novr = 0;
    }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int ng = 0, gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) { gm[g] = gmap[e * NGRP + g]; ng += (gm[g] >= 0 && cnt[e] > 0); }
    const int nq = (cnt[e] + PF_SHJ - 1) / PF_SHJ;
    int b = ng * nq;  // (k_jobs_pf's job scan)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int nb = __shfl_up_sync(0xffffffffu, b, o);
        if (lane >= o) b += nb;
    }
    if (lane == 31) wtot[warp] = b;
    __syncthreads();
    int bb = 0;
    for (int w2 = 0; w2 < warp; w2++) bb += wtot[w2];
    const int jbase = bb + b - ng * nq;
    int over = 0;
    if (cnt[e] > 0) {
        int k = 0;
        for (int g = 0; g < NGRP; g++) {
            if (gm[g] < 0) continue;
            if (gm[g] >= ndev) {
                const uintptr_t p = ct.ptr[gm[g] - ndev];
                if ((p & 1) || dt_is_absent(p)) {
                    // (an earlier part of this layer staged it: the same bytes are in the ring, only the jobs move)
                    int s = pos[e * NGRP + g];
                    const bool fresh = s < 0;
                    if (fresh) s = atomicAdd(&nst, 1);
                    if (s < n0 + nx) {
                        char* d = s < n0 ? ring + (size_t)s * GRP_BYTES : ext + (size_t)(s - n0) * GRP_BYTES;
                        const char* src = reinterpret_cast<const char*>(jobs[jbase + k].w.gq);
                        if (fresh) {
                            cp[s - base] = DtXCp{reinterpret_cast<const int4*>(src), reinterpret_cast<int4*>(d)};
                            pos[e * NGRP + g] = s;
                        }
                        const ptrdiff_t dl = d - src;
                        for (int q = 0; q < nq; q++) {
                            MoeJob& w = jobs[jbase + q * ng + k].w;
                            w.gq = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(w.gq) + dl);
                            w.gs = reinterpret_cast<const __half*>(reinterpret_cast<const char*>(w.gs) + dl);
                            w.dq = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(w.dq) + dl);
                            w.ds = reinterpret_cast<const __half*>(reinterpret_cast<const char*>(w.ds) + dl);
                        }
                    } else {
                        over++;
                    }
                }
            }
            k++;
        }
    }
    if (over) atomicAdd(&novr, over);
    __syncthreads();
    if (e == 0) {  // (stat: mapped host memory, one writer)
        const int n = max(base, min(nst, n0 + nx));
        *ncp = n - base;
        *tot = n;
        volatile unsigned long long* st = stat;
        // (explicit load + store: a compound assignment to a volatile is deprecated, same code)
        st[0] = st[0] + (unsigned long long)(n - base);
        st[1] = st[1] + (unsigned long long)novr;
        st[2] = st[2] + (first ? 1ull : 0ull);
    }
}
// the copies of k_dt_xplan's list: one group per block at a time, 4 int4 loads in flight per thread (mapped host memory)
__global__ void __launch_bounds__(256) k_dt_xcopy(const DtXCp* __restrict__ cp, const int* __restrict__ ncp) {
    QE_IDLE_PROBE_SITE;  // ([disk-tier-r5bfix] review N4)
    const int n = *ncp;
    const int kV = (int)(GRP_BYTES / 16);
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int4* __restrict__ s = cp[i].src;
        int4* __restrict__ d = cp[i].dst;
        int v = threadIdx.x;
        for (; v + 3 * 256 < kV; v += 4 * 256) {
            const int4 a0 = __ldcs(s + v), a1 = __ldcs(s + v + 256), a2 = __ldcs(s + v + 512), a3 = __ldcs(s + v + 768);
            d[v] = a0; d[v + 256] = a1; d[v + 512] = a2; d[v + 768] = a3;
        }
        for (; v < kV; v += 256) d[v] = __ldcs(s + v);
    }
}

// [disk-tier-r4] the decode lookahead: la = layer + 1's router logits on this layer's MoE input
// (m rows); per row its top-k experts (k = FLASH_DISK_HINT_K, 12 by DECISIONS 2026-12-09); of their union, those with a cold
// group whose table entry is absent (not in the VRAM cache, not in RAM) go to the host as one record of a mapped ring: (ci of
// the first absent group, the best rank over the rows). Fire and forget: the GPU does not wait; the service thread starts the
// reads into free RAM-tier slots, the layer's gate later finds them read (or being read).
constexpr int kDtHintRing = 8;
constexpr int kDtHintRec = 2 + 2 * NE;  // ints: layer, n, then (ci, rank) x n
struct DtHintDev {
    unsigned* seq;  // [0] records posted (device writes), [1] the record being written ([disk-tier-r45fix] review L2: written
                    // before its entries, so the host sees an overwrite of a record it copies: seq[1] - its seq >= kDtHintRing)
    int* rec;       // [kDtHintRing][kDtHintRec]
};
__global__ void __launch_bounds__(NE) k_dt_hint(const float* __restrict__ la, int m, int K, const int* __restrict__ gmap, int ndev, int coff,
                                                const uintptr_t* __restrict__ tab, DtHintDev h, int layer) {
    __shared__ float lg[NE];
    __shared__ int cnt;
    __shared__ unsigned sq;
    const int t = threadIdx.x;
    if (t == 0) {
        cnt = 0;
        sq = *reinterpret_cast<volatile unsigned*>(h.seq) + 1u;
        *reinterpret_cast<volatile unsigned*>(h.seq + 1) = sq;  // (begin: before any entry of ring slot sq % 8 changes)
        __threadfence_system();
    }
    int best = K;
    for (int r = 0; r < m; r++) {
        __syncthreads();
        lg[t] = la[(size_t)r * RROWS + t];
        __syncthreads();
        const float v = lg[t];
        int rank = 0;
        for (int u = 0; u < NE && rank < K; u++) {
            const float w = lg[u];
            rank += (w > v) || (w == v && u < t);
        }
        best = min(best, rank);
    }
    __syncthreads();
    int* rec = h.rec + (size_t)(sq % kDtHintRing) * kDtHintRec;
    if (best < K) {
        int ci = -1;
        for (int g = 0; g < NGRP && ci < 0; g++) {
            const int gm = gmap[t * NGRP + g];
            if (gm >= ndev && dt_is_absent(tab[gm - ndev])) ci = coff + gm - ndev;
        }
        if (ci >= 0) {
            const int k = atomicAdd(&cnt, 1);
            rec[2 + 2 * k] = ci;
            rec[3 + 2 * k] = best;
        }
    }
    __syncthreads();
    if (t == 0 && cnt > 0) {  // (nothing absent among the named: no record)
        rec[0] = layer;
        rec[1] = cnt;
        __threadfence_system();
        qe_st_release_sys(h.seq, sq);
    }
}

// [disk-tier-r5] the prefill staging ring in disk mode: a staged batch's layer li is copied
// into ring half li & 1 by the SMs from RAM-tier slots the host names at run time. k_dt_stage_wait (dst_ stream, one warp) posts
// the layer and spins until the service thread has every staged group of the layer in RAM (read, waited for or already there),
// pinned, with its device address in the answer list; k_dt_stage_copy copies them (int4 loads from mapped host memory; the copy
// engine would need host-issued copies with addresses the host does not know at launch time); k_dt_stage_done marks the
// request copied (its pins go). The ring then holds the layer's staged groups exactly as the copy engine's ring does.
struct DtStageDev {
    unsigned* flags;  // [0] request seq (device), [1] done seq (host), [2] layer, [3] ring half, [4] answers, [5] copied seq (device)
    const unsigned long long* ans;  // [n] (j << 48 | device address of the source group); poison where a read failed
};
__global__ void k_dt_stage_wait(DtStageDev s, int layer, int half) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    s.flags[2] = (unsigned)layer;
    s.flags[3] = (unsigned)half;
    __threadfence_system();
    const unsigned q = *reinterpret_cast<volatile unsigned*>(s.flags) + 1u;
    qe_st_release_sys(s.flags, q);
    for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(s.flags + 1) - q) < 0;) {
        qe_wsleep(256);
        QE_WD_POLL(ws_, kWdQsaX, -1, q, qe_ld_acquire_sys(s.flags + 1));
    }
}
__global__ void __launch_bounds__(256) k_dt_stage_copy(DtStageDev s, char* __restrict__ ring, char* __restrict__ ext, int cap0, int capx, int half,
                                                        uintptr_t* __restrict__ tab) {
    const int n = (int)*reinterpret_cast<volatile unsigned*>(s.flags + 4);
    const int kV = (int)(GRP_BYTES / 16);  // (every group size is a multiple of 16 B)
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const unsigned long long a = reinterpret_cast<const volatile unsigned long long*>(s.ans)[i];
        const int j = (int)(a >> 48);
        if (!(a & 0xFFFFFFFFFFFFull)) {  // (not staged: not predicted for this batch; the gate reads it if a row uses it)
            if (threadIdx.x == 0) tab[j] = dt_absent(j);
            continue;
        }
        const int4* src = reinterpret_cast<const int4*>((uintptr_t)(a & 0xFFFFFFFFFFFFull));
        int4* dst = reinterpret_cast<int4*>(j < cap0 ? ring + ((size_t)half * cap0 + j) * GRP_BYTES
                                                     : ext + ((size_t)half * capx + (j - cap0)) * GRP_BYTES);
        for (int v = threadIdx.x; v < kV; v += blockDim.x) dst[v] = src[v];
    }
}
// [disk-tier-r5] the prefill prediction: row r's top K of the next layer's router logits (rlog, stride RROWS) counted per expert
// (cnt, NE); k_dt_pfpost ORs the experts named by >= T rows into the layer's mapped record for this batch and clears the counts
constexpr int kDtPredWords = 1 + NE / 32;
__global__ void __launch_bounds__(NE) k_dt_pfpred(const float* __restrict__ rlog, int K, unsigned* __restrict__ cnt) {
    __shared__ float lg[NE];
    const int t = threadIdx.x;
    const float v = rlog[(size_t)blockIdx.x * RROWS + t];
    lg[t] = v;
    __syncthreads();
    int rank = 0;
    for (int u = 0; u < NE && rank < K; u++) {
        const float w = lg[u];
        rank += (w > v) || (w == v && u < t);
    }
    if (rank < K) atomicAdd(&cnt[t], 1u);
}
__global__ void k_dt_pfpost(unsigned* __restrict__ cnt, unsigned* rec, unsigned batch, unsigned T) {
    const int t = threadIdx.x;
    volatile unsigned* r = rec;
    const bool same = r[0] == batch;
    for (int w = t; w < NE / 32; w += blockDim.x) {
        unsigned b = 0;
        for (int i = 0; i < 32; i++) {
            b |= (cnt[w * 32 + i] >= T ? 1u : 0u) << i;
            cnt[w * 32 + i] = 0u;
        }
        r[1 + w] = (same ? r[1 + w] : 0u) | b;
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        r[0] = batch;
    }
}
__global__ void k_dt_stage_done(DtStageDev s) {
    __threadfence_system();
    *reinterpret_cast<volatile unsigned*>(s.flags + 5) = *reinterpret_cast<volatile unsigned*>(s.flags);
}

using qe_disktier::DtPool;

struct DiskTier {
    // file
    std::string dir, path, tmp;  // tmp: this process's temp name while it writes
    int fd = -1, fdb = -1;       // O_DIRECT (or buffered where the filesystem refuses it) / buffered (retry path)
    int lockfd = -1;             // <path>.lock, held (flock LOCK_EX) from the decision to write until the rename
    bool direct = false, wrote = false, probe_due = false;
    std::atomic<bool> file_bad{false};  // renamed to <path>.bad after a read / checksum failure (the next start writes it)
    qe_disktier::GrpHeader hdr;
    std::vector<uint64_t> sums;  // per group (the first start: filled by the load)
    std::vector<char> verified;  // per key: its first read was checked against sums
    bool check_first = true, check_all = false;
    std::unique_ptr<DtPool> pool;
    int threads = 8;
    // geometry
    size_t gb = 0, eb = 0;  // group bytes, slot (expert) bytes
    int per_slab = 1;
    qe_disktier::ColdMap cm;
    // RAM tier
    std::recursive_mutex mu;
    qe_disktier::RamTier tier{1};
    struct Slab { char* h = nullptr; char* d = nullptr; };
    std::vector<Slab> slabs;  // fixed size (review N1): [0, nslabs) in use; an entry is written before its slots exist (under mu)
    int nslabs = 0;
    double plan_bytes = 0, floor_bytes = 0, margin = 0;
    int floor_slots = 0, pin_cap = 0;
    // VRAM-cache copies out of RAM slots: pinned until k_dt_mark of their batch ran (flags[12] >= seq)
    struct PinBatch { unsigned seq; std::vector<int> slots; };
    std::deque<PinBatch> pins;
    std::vector<int> pend;
    unsigned pin_seq = 0;
    // gate (mapped)
    unsigned* hf = nullptr;
    int* hmiss = nullptr;
    unsigned long long *haddr = nullptr, *hpatch = nullptr;
    DtGate dg{};
    unsigned stamp = 0;  // (under mu)
    std::thread svc, slab;
    std::atomic<bool> stop{false};
    std::atomic<long long> last_gate_ns{0};  // the service thread's last gate (the idle eviction waits for quiet)
    // the poison expert (all bytes 0xFF: fp16 / bf16 NaN scales) and the idle eviction's patch buffer, both mapped
    char *poison_h = nullptr, *poison_d = nullptr;
    unsigned long long *ipatch_h = nullptr, *ipatch_d = nullptr;
    // the slab thread's work (under mu): slabs wanted (growth), slabs detached from the tier and still registered
    std::mutex smu;
    std::condition_variable scv;
    int grow_req = 0;
    std::vector<Slab> to_free;
    // pressure
    double last_mon = 0, calm_since = -1;
    std::atomic<long long> freed_b{0};
    // stats
    std::atomic<long long> n_gate{0}, n_gate_miss{0}, n_exp{0}, n_exp_pf{0}, n_evict{0}, us_sum{0}, us_max{0}, n_shrink{0}, n_grow{0},
        n_idle_evict{0}, n_unserved{0}, n_pin_skip{0}, n_checked{0};
    double seed_s = 0, seed_gb = 0, write_s = 0;
    int dev = 0;
    // [disk-tier-r4 / r5] reads ahead of the gates (tier_disk_hint.h): decode lookahead hints and the prefill's next layer
    bool hint_on = false, pf_ahead = false;
    int hint_k = 12, reserve = 0, pf_ahead_rows = 256, hint_min_slots = 0;
    unsigned* hh = nullptr;  // mapped hint block (host view): [0] seq, records at +64 B
    DtHintDev hd{};
    float* la = nullptr;     // the lookahead router logits [8][RROWS] (device)
    unsigned hint_last = 0;
    qe_disktier::HintQueue hq;
    std::vector<char> ahead_of;  // per key: 1 read by a decode hint, 2 by the prefill ahead, not used by a gate since
    std::condition_variable_any hcv, hdone;
    std::vector<std::thread> hthr;
    // [0] decode hints, [1] prefill ahead: posted (named absent), queued (slot taken), read, used at a gate (read done), waited
    // for (read in flight at the gate), taken over by the gate (not started), dropped (queued past their gate), no free slot,
    // failed; wait time at the gates (us)
    std::atomic<long long> h_named[2]{}, h_queued[2]{}, h_read[2]{}, h_hit[2]{}, h_wait[2]{}, h_stolen[2]{}, h_drop[2]{}, h_nofree[2]{},
        h_fail[2]{}, h_wait_us[2]{}, h_posts{0}, h_late{0};
    // [disk-tier-r5] the staging ring in disk mode: the request block (mapped), each layer's staged positions (pfs_plan, main
    // thread, under mu), the sources' pins until their copy ran, eviction patches waiting for the next gate
    bool stage_on = false;
    int stage_min_slots = 0, stage_cb = 16;
    unsigned* sf = nullptr;            // host view of DtStageDev.flags (+ answers at +64 B)
    unsigned long long* sans = nullptr;
    DtStageDev sd{};
    std::vector<std::vector<int>> stage_plan;  // per layer: the ring positions (cold group index j) a staged batch copies
    unsigned stage_last = 0;
    struct StagePins { unsigned seq; std::vector<int> slots; };
    std::deque<StagePins> spins;
    int stage_pinned = 0;              // slots pinned by staging (not counted against the expert cache's copy-pin cap)
    std::vector<unsigned long long> pend_patch;  // [ci, old, new] x n: evictions made outside a gate, applied by the next gate
    std::atomic<long long> st_req{0}, st_grp{0}, st_read{0}, st_ahead{0}, st_us{0}, st_wait_us{0}, st_evict{0}, st_fail{0}, st_unpub{0};
    unsigned long long *spatch_h = nullptr, *spatch_d = nullptr;  // dt_stage_plan's table patches (mapped)
    // the request being served (dt_stage_poll; tier_disk_stage.h): its state, seq, start; [disk-tier-r45fix] (review L6)
    // polled when a read ahead finished (stg_kick) or every FLASH_DISK_STAGE_POLL_US (200), not on every service loop
    qe_disktier::StageReq stg;
    unsigned stg_seq = 0;
    std::chrono::steady_clock::time_point stg_t0, stg_tpoll;
    std::atomic<bool> stg_kick{false};
    int stg_poll_us = 200;
    std::atomic<long long> st_nostage{0};
    // [disk-tier-r45fix] (review L5) expert-cache copy pins per slot and the distinct slots they hold (capped at pin_cap; the
    // staging pins are apart)
    std::vector<int> ecpin;
    int ec_npin = 0;
    // the prefill prediction: per layer [batch, NE bits] (mapped, k_dt_pfpost), the device's bits, this batch's number, which
    // layers get one; FLASH_DISK_PF_PRED_K per row (0: off, every planned group is staged)
    unsigned* pfrec = nullptr;
    unsigned* pfrec_d = nullptr;
    unsigned* pfbits = nullptr;
    unsigned pf_batch = 0;
    int pf_k = 8, pf_min = 1;  // (FLASH_DISK_PF_PRED_MIN: named by at least this many rows)
    std::vector<char> pf_expect;
    std::atomic<long long> st_skip{0}, st_nopred{0};
    // [disk-tier-r45fix] (review L2) the lookahead ring's records skipped (overwritten before the service took them)
    std::atomic<long long> h_skip{0};
    // [disk-tier-r5b] exact staging (FLASH_DISK_XSTAGE): after a prefill gate, the layer's touched host-backed groups (RAM tier or
    // just read) copied by the SMs into the staging ring, the jobs pointed at the copies; the copy list (device), its count, and the
    // counters [0] groups staged, [1] groups over the ring's capacity (left zero-copy), [2] layer passes (device)
    bool xstage = false;
    int xs_min_rows = 1024, xs_cb = 0;
    DtXCp* xs_cp = nullptr;
    int* xs_n = nullptr;
    int* xs_pos = nullptr;                    // [disk-tier-r5bfix] (review L4) [NE * NGRP] a group's ring position in this layer
    int* xs_tot = nullptr;                    // [disk-tier-r5bfix] ring positions used in this layer
    unsigned long long* xs_stat = nullptr;    // (device view of xs_stat_h, mapped)
    unsigned long long* xs_stat_h = nullptr;
    // [q4-two-small-r3] two small cards (plain TP2, tier_disk.h): this rank's share of the process's RAM tier, its planned bytes
    // (< 0: no plan), groups per slot, each local group's slot position (e * NGRP + g), the shared group file (DtSess: the
    // descriptors here are this rank's duplicates), and the checksums this rank wrote
    double share = 1, tier_plan = -1;
    int gpe = NGRP;
    // [q4-two-small-r3fix] (review M4) this rank had no host-backed group at the decision (tp_decision 2): it writes / checks its part
    // of the group file only; dt_init drops its tier once the file is done, unless the load left it host-backed groups after all
    bool no_cold = false;
    std::vector<int> gpos;
    struct DtSess* sess = nullptr;
    std::vector<char> wmask;
};

// [q4-two-small-r3] the group file of the TP ranks of one process: decided once (reused, or written by every rank: each its own
// groups at their offsets in one temp file), held by every rank that took the tier (users), sealed and renamed by the last rank
// that finished writing. The temp name, the lock on <file>.lock and the shared descriptor belong here, not to a rank, so a rank's
// release never removes what another rank still writes or reads. A load retry releases every rank: the last release removes an
// unfinished temp file and the lock; the next start decides again
// [q4-two-small-r3fix] (review M1) every field below is read and written under mu only (dt_decide takes it inside g_dt_sess_mu, the
// order dt_release uses); (review L6) the counters and the state are qe_disktier::SessState (unit-tested); (review N6) the checkpoint
// fingerprint is computed once per meeting, by the first rank; (review N5) a rank whose group file path differs from the session's
// (two engines loading at once in one process: not supported) stops with a message instead of sharing a meeting
struct DtSess {
    std::mutex mu;
    qe_disktier::SessState st;
    uint64_t fp = 0;
    double fp_s = 0;
    std::string dir, path, tmp, why;
    int fd = -1, lockfd = -1;
    bool direct = false;
    qe_disktier::GrpHeader hdr;
    std::vector<uint64_t> sums;
};
static std::mutex g_dt_sess_mu;
static DtSess* g_dt_sess = nullptr;
static qe_disktier::RankMeet& dt_meet() {
    static qe_disktier::RankMeet m;
    return m;
}
// [q4-two-small-r3fix] (review M2) the ranks' start-up probe verdicts on a reused file: combined (any "differs" wins) before any rank
// skips a cold gather
static qe_disktier::RankMeet& dt_probe_meet() {
    static qe_disktier::RankMeet m;
    return m;
}
// [q4-two-small-r3fix] (review L4) per rank of the process: the bytes of its pressure give-back its floor stopped (the other adds them)
static std::atomic<double> g_dt_short[2];

// ---- the decision and the group file ([disk-tier-r2], [disk-tier-r23fix] M1 / M2 / L1 / N4 / N5 / N8) ----

DiskTierCfg& disk_tier_config() {
    static DiskTierCfg c;
    return c;
}

static bool dt_dir_writable(const std::string& d) {
    if (d.empty()) return false;
    const std::string probe = d + "/.qe_disk_probe";
    const int f = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (f < 0) return false;
    ::close(f);
    ::unlink(probe.c_str());
    return true;
}

static bool dt_mkdirs(const std::string& p) {
    std::string cur;
    for (size_t i = 0; i <= p.size(); i++) {
        if (i == p.size() || p[i] == '/') {
            if (!cur.empty()) {
                struct stat s;
                if (::stat(cur.c_str(), &s) != 0 && mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
            }
        }
        if (i < p.size()) cur += p[i];
    }
    return true;
}

static int dt_open(const std::string& p, int flags, bool* direct) {
    int fd = ::open(p.c_str(), flags | O_DIRECT, 0644);
#ifdef _WIN32
    *direct = false;  // (the Windows build has no O_DIRECT (qe_win_compat.h): buffered reads, logged by the caller)
#else
    *direct = fd >= 0;
#endif
    if (fd < 0) fd = ::open(p.c_str(), flags, 0644);  // (filesystems without O_DIRECT: buffered)
    return fd;
}

// the group file's directory and path, one rule for the engine and FLASH_DISK_VERIFY=2 (review N5)
static std::string dt_where(const std::string& model_dir, uint64_t fp, std::string* dir_out) {
    std::string dir;
    bool shared = false;
    if (const char* e = env_str("FLASH_DISK_DIR")) {
        dir = e;
        shared = true;
    } else if (dt_dir_writable(model_dir)) {
        dir = model_dir;
    } else {
        char fx[24];
        snprintf(fx, sizeof fx, "%016llx", (unsigned long long)fp);
        std::string base;
        if (const char* qc = env_str("QE_CACHE_DIR")) base = qc;
#ifdef _WIN32
        else if (const char* la = getenv("LOCALAPPDATA")) base = std::string(la) + "/qengine";  // (review N4: no HOME there)
#endif
        else if (const char* home = getenv("HOME")) base = std::string(home) + "/.cache/qengine";
        else base = "/tmp/qengine";
        dir = base + "/" + fx;
    }
    dt_mkdirs(dir);
    if (dir_out) *dir_out = dir;
    return dir + "/" + qe_disktier::file_name(fp, shared);
}

// an existing group file: "" when usable (header against want, its size, the checksum table); then *fd_out, *direct and
// d->hdr / d->sums are the file's. Else a reason ("none": no file)
static std::string dt_check_file(DiskTier* d, const std::string& path, int* fd_out, bool* direct) {
    *fd_out = -1;
    bool dr = false;
    const int fd = dt_open(path, O_RDONLY, &dr);
    if (fd < 0) return "none";
    std::string why;
    char* hb = nullptr;
    CHECK(posix_memalign((void**)&hb, 4096, 4096) == 0, "disk tier: %s", "out of host memory");
    struct stat s;
    qe_disktier::GrpHeader h;
    if (pread(fd, hb, 4096, 0) == 4096 && fstat(fd, &s) == 0) {
        memcpy(&h, hb, sizeof h);
        why = qe_disktier::header_mismatch(h, d->hdr, (uint64_t)s.st_size);
    } else {
        why = "unreadable header";
    }
    free(hb);
    if (why.empty()) {
        const size_t sb = (size_t)qe_disktier::sums_bytes(h);
        char* tb = nullptr;
        CHECK(posix_memalign((void**)&tb, 4096, sb) == 0, "disk tier: %s", "out of host memory");
        if (pread(fd, tb, sb, (off_t)h.sum_off) != (ssize_t)sb) why = "unreadable checksums";
        else why = qe_disktier::sums_mismatch(h, tb);
        if (why.empty()) {
            d->sums.assign((size_t)h.layers * h.experts * h.groups, 0);
            memcpy(d->sums.data(), tb, d->sums.size() * 8);
            d->hdr = h;
        }
        free(tb);
    }
    if (!why.empty()) {
        ::close(fd);
        return why;
    }
    *fd_out = fd;
    *direct = dr;
    return "";
}

static void dt_unlock(DiskTier* d) {
    if (d->lockfd < 0) return;
    (void)flock(d->lockfd, LOCK_UN);
    ::close(d->lockfd);
    d->lockfd = -1;
}

// this start writes the file (review M1 / L1): the lock on <path>.lock, the header checked again under it (another process may
// have finished the file meanwhile: 0, reuse), stale temp files of crashed writers and the mismatching old file removed, free
// space, a unique temp file (O_EXCL), its blocks reserved (posix_fallocate: a full disk shows now, not in the middle of the
// load). 1: writing; -1: not possible (*why; the lock is released)
int Worker::dt_begin_write(std::string* why) {
    DiskTier* d = dt_;
    const std::string lk = d->path + ".lock";
    d->lockfd = ::open(lk.c_str(), O_RDWR | O_CREAT, 0644);
    if (d->lockfd < 0) { *why = "cannot create " + lk + ": " + strerror(errno); return -1; }
    if (flock(d->lockfd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "[flash] GPU%d disk tier: another process is writing %s: waiting for it\n", dev_, d->path.c_str());
        if (flock(d->lockfd, LOCK_EX) != 0) { *why = std::string("lock ") + lk + ": " + strerror(errno); ::close(d->lockfd); d->lockfd = -1; return -1; }
    }
    int fd = -1;
    bool dr = false;
    if (dt_check_file(d, d->path, &fd, &dr).empty()) {  // (written by another process while this one waited)
        dt_unlock(d);
        d->fd = fd;
        d->direct = dr;
        return 0;
    }
    // stale temp files: <name>.*.tmp of writers that died (the lock is ours: nobody writes one now)
    const std::string name = d->path.substr(d->dir.size() + 1);
    if (DIR* dd = opendir(d->dir.c_str())) {
        for (dirent* de; (de = readdir(dd));) {
            const std::string n = de->d_name;
            if (n.size() > name.size() + 5 && n.compare(0, name.size() + 1, name + ".") == 0 && n.substr(n.size() - 4) == ".tmp") {
                fprintf(stderr, "[flash] GPU%d disk tier: removing the stale temp file %s/%s\n", dev_, d->dir.c_str(), n.c_str());
                ::unlink((d->dir + "/" + n).c_str());
            }
        }
        closedir(dd);
    }
    ::unlink(d->path.c_str());  // (a mismatching file: its space counts below; a process still reading it keeps its inode)
    ::unlink((d->path + ".bad").c_str());  // (one an earlier process gave up on after read errors)
    struct statvfs vs;
    const double free_b = statvfs(d->dir.c_str(), &vs) == 0 ? (double)vs.f_bavail * (double)vs.f_frsize : -1;
    const double need = (double)d->hdr.file_bytes + 1e9;
    if (free_b >= 0 && free_b < need) {
        char b[256];
        snprintf(b, sizeof b, "%s has %.1f GB free, the expert group file needs %.1f GB (+1 GB)", d->dir.c_str(), free_b / 1e9,
                 d->hdr.file_bytes / 1e9);
        *why = b;
        dt_unlock(d);
        return -1;
    }
    char sfx[64];
    snprintf(sfx, sizeof sfx, ".%016llx.tmp", (unsigned long long)(((uint64_t)std::random_device{}() << 32) ^ std::random_device{}() ^
                                                                     (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()));
    d->tmp = d->path + sfx;
    fd = dt_open(d->tmp, O_RDWR | O_CREAT | O_EXCL, &dr);
    if (fd < 0) {
        *why = "cannot create " + d->tmp + ": " + strerror(errno);
        d->tmp.clear();
        dt_unlock(d);
        return -1;
    }
    const int fa = posix_fallocate(fd, 0, (off_t)d->hdr.file_bytes);
    if (fa != 0 && (fa == ENOSPC || ftruncate(fd, (off_t)d->hdr.file_bytes) != 0)) {  // (no fallocate there: a sparse file)
        *why = "cannot reserve " + std::to_string(d->hdr.file_bytes) + " bytes for " + d->tmp + ": " + strerror(fa == ENOSPC ? fa : errno);
        ::close(fd);
        ::unlink(d->tmp.c_str());
        d->tmp.clear();
        dt_unlock(d);
        return -1;
    }
    d->fd = fd;
    d->direct = dr;
    d->wrote = true;
    d->sums.assign((size_t)d->hdr.layers * d->hdr.experts * d->hdr.groups, 0);
    if (!dt_wb_) {
        CUDA_CHECK(cudaHostAlloc((void**)&dt_wb_, (size_t)64 * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&dt_wbd_, dt_wb_, 0));
    }
    return 1;
}

// before the deferred load: on or off, and the group file (reused, or written by this load)
void Worker::dt_decide(long long ncold_groups, long long ncold_keys, const std::vector<int>& wf) {
    const DiskTierCfg& c = disk_tier_config();
    const int mode = env_set("FLASH_DISK_TIER") ? env_int("FLASH_DISK_TIER", -1) : -1;
    if (mode == 0) return;
    // ([disk-tier-r5bfix] review L3: the layout rule shared with the one-pass candidate, tier_disk.h tier_shape)
    const int shape = qe_disktier::tier_shape(p_.ngpu, p_.pp(), views(), card_workers_, cp_on(), arena_.empty());
    const bool one = shape == 1;
    // [q4-two-small-r3] two cards in plain TP2 (two small cards: one rank per card, no pipeline stages / views / context-parallel
    // workers): the ranks meet here and decide together (tier_disk.h RankMeet / tp_decision)
    const bool tp = shape == 2;
    const double unit = (double)NGRP * GRP_BYTES;  // (one routed expert, all its groups: the host plan's unit)
    const double cold_b = (double)std::max(0LL, ncold_groups) * GRP_BYTES;
    double tier_b = c.plan_tier;
#ifdef QE_Q35
    double share = 1;
    unsigned meet_gen = 0;
    bool no_cold = false;
    if (tp) {
        // ([q4-two-small-r3fix] review L2: big cards in plain TP2 take this path on purpose: a short host degrades through the tier
        // instead of pinning every host-backed group; without a planned tier (everything fits) the ranks do not meet at all)
        if (!qe_disktier::tp_meet_needed(mode, tier_b)) return;
        std::vector<int> gpos_tmp;
        // (review L5) the second value: this rank's RAM-tier slot bytes for all its host-backed experts (a slot holds the rank's
        // largest local group count, so an uneven split wastes bytes in its slots): the process tier is split by these, so both ranks
        // cover the same share of their host-backed experts
        const double slot_b = (double)std::max(0LL, ncold_keys) *
                              (double)qe_disktier::slot_layout(p_.gcard, p_.rank, NE + 1, NGRP, gpos_tmp) * GRP_BYTES;
        const qe_disktier::RankMeet::R m = dt_meet().meet(p_.ngpu, p_.rank, cold_b, [] { return g_small_abort().load(); }, 600.0, slot_b);
        if (!m.ok) {
            if (m.aborted && load_oom_throw_on()) throw QeLoadAbort();  // (the other rank ran out of device memory: both load again)
            fprintf(stderr, "[flash] GPU%d disk tier: the other card's load did not reach its expert budget%s: off (%.1f GB of host-backed "
                    "experts pinned%s)\n", dev_, m.aborted ? " (stopped)" : " in time", cold_b / 1e9,
                    m.timed_out && tier_b >= 0 && cold_b > tier_b * 0.5 ? "; warning: the host plan's RAM tier is smaller, host memory may run short" : "");
            return;
        }
        const int dec = qe_disktier::tp_decision(mode, m.sum, m.min, tier_b, unit);
        if (dec == 0) return;
        // [q4-two-small-r3fix] (review M4) a card that holds all its groups (dec 2) joins the group file (its part written or checked),
        // keeps no RAM tier, and the other rank's tier is the process's (its share is all host-backed bytes)
        no_cold = cold_b <= 0;
        if (dec == 2 && p_.rank == 0)
            fprintf(stderr, "[flash] disk tier: a card holds all its routed expert groups: its part of the group file is written / checked by "
                    "it, the other card's %.1f GB of host-backed experts use the disk tier\n", m.sum / 1e9);
        share = no_cold ? 0.0 : qe_disktier::rank_share(slot_b, m.sum2);
        if (tier_b >= 0) tier_b *= share;
        meet_gen = m.gen;
    } else
#endif
    {
        // (no host plan: everything fits, the tier only on FLASH_DISK_TIER=1; [disk-tier-r5bfix] tier_disk.h one_card_on, unit-tested)
        if (!qe_disktier::one_card_on(mode, ncold_groups > 0 ? cold_b : 0.0, tier_b, unit)) return;
        if (tier_b < 0) tier_b = cold_b;
    }
#ifndef QE_Q35
    (void)wf;
    (void)one, (void)tp;  // (used by the Qwen4 build only)
    return;
#else
    if (!one && !tp) {
        fprintf(stderr, "[flash] GPU%d disk tier: needs one card running the whole model alone or two cards in plain TP (no pipeline "
                "stages / views / context-parallel workers): the %.1f GB of host-backed experts stay pinned\n", dev_, cold_b / 1e9);
        return;
    }
    if (c.model_dir.empty()) {
        fprintf(stderr, "[flash] GPU%d disk tier: no model directory known: off\n", dev_);
        return;
    }
    DiskTier* d = new DiskTier();
    d->dev = dev_;
    d->gb = GRP_BYTES;
    // [q4-two-small-r3] a slot holds this rank's groups of an expert (one card: all NGRP, as before)
    d->gpe = qe_disktier::slot_layout(p_.gcard, p_.rank, NE + 1, NGRP, d->gpos);
    d->eb = (size_t)d->gpe * GRP_BYTES;
    d->share = share;
    d->tier_plan = tp ? (c.plan_tier >= 0 ? tier_b : -1.0) : c.plan_tier;
    d->threads = std::clamp(env_int("FLASH_DISK_THREADS", 8), 1, 64);
    d->check_all = env_int("FLASH_DISK_VERIFY", 0) == 1;
    d->check_first = env_int("FLASH_DISK_CHECK", 1) != 0;
    d->no_cold = no_cold;
    auto fingerprint = [&](uint64_t* fp, double* tf) {
        const double tf0 = now_s();
        *fp = qe_disktier::fingerprint(qe_disktier::expert_files(c.model_dir), GRP_BYTES, LAYERS, NE + 1, NGRP, wf);
        *tf = now_s() - tf0;
        d->hdr = qe_disktier::make_header(LAYERS, NE + 1, NGRP, GRP_BYTES, *fp, wf);
        d->path = dt_where(c.model_dir, *fp, &d->dir);
    };
    uint64_t fp = 0;
    double tf = 0;
    std::string why;
    if (!tp) fingerprint(&fp, &tf);
    dt_ = d;
    if (tp) {
        // [q4-two-small-r3] one group file for the process (DtSess): the first rank here checks it (or starts writing it, holding
        // the lock and the temp file for both), the other takes the same state with its own descriptor (a duplicate). Two ranks
        // must not each run dt_begin_write: flock is per open file, so the second would wait for the first's rename, which needs
        // the second's groups (a deadlock)
        // [q4-two-small-r3fix] (review M1) the session's fields are read under its own lock, taken inside g_dt_sess_mu: the other
        // rank's dt_rewrite / dt_finish_write change them under that lock only. (review N6) the first rank computes the checkpoint
        // fingerprint for both (the other waits here for it instead of reading 3 MB per expert file again)
        std::lock_guard<std::mutex> g(g_dt_sess_mu);
        DtSess* s = g_dt_sess;
        if (s) {  // (an earlier start's decision: freed here when no rank holds it, else by its last release)
            bool stale, unused;
            {
                std::lock_guard<std::mutex> g2(s->mu);
                stale = s->st.gen != meet_gen;
                unused = stale && s->st.users == 0;
                if (unused && s->fd >= 0) { ::close(s->fd); s->fd = -1; }
            }
            if (stale) {
                g_dt_sess = nullptr;
                if (unused) delete s;
                s = nullptr;
            }
        }
        if (!s) {
            s = new DtSess();
            std::lock_guard<std::mutex> g2(s->mu);
            s->st.gen = meet_gen;
            s->st.members = p_.ngpu;
            fingerprint(&s->fp, &s->fp_s);
            why = dt_check_file(d, d->path, &d->fd, &d->direct);
            int w = 0;
            std::string err;
            if (!why.empty()) {
                w = dt_begin_write(&err);
                if (w == 0) why.clear();  // (another process wrote it meanwhile)
            }
            if (w < 0) {
                s->st.state = -1;
                s->why = err;
            } else {
                s->st.state = d->wrote ? 2 : 1;
                // ([q4-two-small-r3fix] every rank of the meeting holds it from here: a rank that releases early (review M4: a card that
                // holds all its groups, at its dt_init) must not be "the last one out" before the other rank has joined)
                s->st.users = p_.ngpu;
                s->dir = d->dir;
                s->path = d->path;
                s->tmp = d->tmp;
                s->fd = d->fd;
                s->lockfd = d->lockfd;
                s->direct = d->direct;
                s->hdr = d->hdr;
                s->sums = d->sums;
                s->why = why;
                d->tmp.clear();  // (the session's from here: a rank's release must not remove it)
                d->lockfd = -1;
                d->fd = -1;
            }
            g_dt_sess = s;
        }
        std::lock_guard<std::mutex> g2(s->mu);
        fp = s->fp;
        tf = s->fp_s;
        if (d->path.empty()) {  // (the other rank's fingerprint and paths: this rank did not read the checkpoint again)
            d->hdr = qe_disktier::make_header(LAYERS, NE + 1, NGRP, GRP_BYTES, fp, wf);
            d->path = dt_where(c.model_dir, fp, &d->dir);
        }
        CHECK(s->st.state < 0 || d->path == s->path, "flash: disk tier: two engines load in one process at once (%s vs %s): not supported",
              d->path.c_str(), s->path.c_str());
        if (s->st.state < 0) {
            fprintf(stderr, "[flash] GPU%d disk tier: %s: no disk tier; the %.1f GB of host-backed experts are pinned as before (set "
                    "FLASH_DISK_DIR to a drive with room)\n", dev_, s->why.c_str(), cold_b / 1e9);
            dt_ = nullptr;
            delete d;
            return;
        }
        if (s->st.state == 2 && !dt_wb_) {  // (the other rank started writing: this one writes its own groups too)
            CUDA_CHECK(cudaHostAlloc((void**)&dt_wb_, (size_t)64 * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer((void**)&dt_wbd_, dt_wb_, 0));
        }
        if (d->fd >= 0 && d->fd != s->fd) ::close(d->fd);
        d->fd = ::dup(s->fd);
        CHECK(d->fd >= 0, "flash: disk tier: %s: %s", s->path.c_str(), strerror(errno));
        d->direct = s->direct;
        d->hdr = s->hdr;
        d->sums = s->sums;
        d->wrote = s->st.state == 2;
        why = s->why;
        d->sess = s;
    } else {
        // an existing file: taken when its header and checksum table match (a few groups are re-derived and compared during the
        // load: dt_probe); else this load writes it
        why = dt_check_file(d, d->path, &d->fd, &d->direct);
        if (!why.empty()) {
            std::string err;
            const int w = dt_begin_write(&err);
            if (w < 0) {
                fprintf(stderr, "[flash] GPU%d disk tier: %s: no disk tier; the %.1f GB of host-backed experts are pinned as before (set "
                        "FLASH_DISK_DIR to a drive with room)\n", dev_, err.c_str(), cold_b / 1e9);
                dt_ = nullptr;
                delete d;
                return;
            }
            if (w == 0) why.clear();  // (another process wrote it meanwhile)
        }
    }
    if (d->wrote) d->wmask.assign(d->sums.size(), 0);
    d->probe_due = !d->wrote;
    d->fdb = d->wrote ? -1 : ::open(d->path.c_str(), O_RDONLY);  // (buffered retry; while writing there is nothing to read: N8)
    d->pool.reset(new DtPool(d->threads, d->fd, d->fdb, d->wrote ? (d->sess ? d->sess->tmp : d->tmp) : d->path));
    if (tp)
        fprintf(stderr, "[flash] GPU%d disk tier, TP rank %d of 2: %.1f GB host-backed here (%.0f %% of the process's), so %.0f %% of the "
                "process's RAM tier; slots of %d groups (this rank's of an expert, %.2f MB)\n", dev_, p_.rank, cold_b / 1e9, share * 100,
                share * 100, d->gpe, d->eb / 1048576.0);
    fprintf(stderr, "[flash] GPU%d disk tier on (%s): %.1f GB of host-backed experts, RAM tier planned %.1f GB; group file %s (%s%s), "
            "%s reads, %d reader threads; checkpoint fingerprint %016llx (%.2f s)\n", dev_,
            mode == 1 ? "FLASH_DISK_TIER=1" : "the host plan's RAM tier is smaller than the cold experts",
            cold_b / 1e9, std::max(0.0, tier_b) / 1e9, d->path.c_str(), d->wrote ? "writing it during this load, " : "reused",
            d->wrote ? (why == "none" ? "first start" : ("old one: " + why).c_str()) : "",
            d->direct ? "O_DIRECT" :
#ifdef _WIN32
                      "buffered (Windows build: no O_DIRECT)",
#else
                      "buffered (the filesystem refused O_DIRECT)",
#endif
            d->threads, (unsigned long long)fp, tf);
#endif
}

// the first start: one batch of the load's groups (b: their staging index, k: the group, dst: where the repack wrote it)
void Worker::dt_write_batch(int li, const std::vector<std::pair<int, char*>>& kb, const std::vector<char>& cold) {
    DiskTier* d = dt_;
    // resident groups: back from VRAM into the bounce (cold ones are there already)
    for (size_t b = 0; b < kb.size(); b++)
        if (!cold[b]) CUDA_CHECK(cudaMemcpyAsync(dt_wb_ + b * GRP_BYTES, kb[b].second, GRP_BYTES, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double t0 = now_s();
    std::vector<DtPool::Op> ops;
    for (size_t b = 0; b < kb.size(); b++) {
        const int k = kb[b].first;
        char* p = dt_wb_ + b * GRP_BYTES;
        const size_t gi = qe_disktier::grp_index(d->hdr, li, k / NGRP, k % NGRP);
        d->sums[gi] = qe_disktier::grp_sum(p, GRP_BYTES);
        if (gi < d->wmask.size()) d->wmask[gi] = 1;  // ([q4-two-small-r3] this rank's part of the checksum table)
        ops.push_back({p, qe_disktier::grp_offset(d->hdr, li, k / NGRP, k % NGRP), (size_t)GRP_BYTES, true});
    }
    if (!d->pool->run(ops)) {
        ::unlink((d->sess ? d->sess->tmp : d->tmp).c_str());  // (review L1: no 16 GB temp file left behind)
        CHECK(false, "flash: disk tier: writing the expert group file: %s (the load cannot continue: the cold experts' bytes are only "
              "in that file; free space on %s or set FLASH_DISK_TIER=0)", d->pool->err().c_str(), d->dir.c_str());
    }
    d->write_s += now_s() - t0;
}

// after the deferred load: checksums + header, fsync, rename; the read descriptors; the lock released
void Worker::dt_finish_write() {
    DiskTier* d = dt_;
    if (d && d->wrote && d->sess) {  // [q4-two-small-r3] two ranks, one file: the last rank to finish its groups seals it
        DtSess* s = d->sess;
        std::lock_guard<std::mutex> g(s->mu);
        if (s->st.state != 2) return;
        const double t0 = now_s();
        for (size_t i = 0; i < d->wmask.size() && i < s->sums.size(); i++)
            if (d->wmask[i]) s->sums[i] = d->sums[i];
        // (this rank's buffered descriptor for read retries: the temp file's inode, valid through the rename)
        if (d->fdb < 0) d->fdb = ::open(s->tmp.c_str(), O_RDONLY);
        d->pool->set_fds(d->fd, d->fdb);
        d->pool->set_path(d->path);
        if (dt_wb_) { CUDA_CHECK(cudaFreeHost(dt_wb_)); dt_wb_ = dt_wbd_ = nullptr; }
        if (!s->st.finish()) {
            // ([q4-two-small-r3fix] review N6: this rank's d->hdr stays the unsealed one; only its offsets are used from here on, and
            // they are the sealed header's)
            fprintf(stderr, "[flash] GPU%d disk tier: this card's expert groups written into %s (%.1f s of file I/O); the other card's "
                    "load finishes the file\n", dev_, s->tmp.c_str(), d->write_s);
            return;
        }
        const size_t sb = (size_t)qe_disktier::sums_bytes(s->hdr);
        char* tb = nullptr;
        CHECK(posix_memalign((void**)&tb, 4096, std::max<size_t>(sb, 4096)) == 0, "disk tier: %s", "out of host memory");
        memset(tb, 0, std::max<size_t>(sb, 4096));
        memcpy(tb, s->sums.data(), s->sums.size() * 8);
        qe_disktier::GrpHeader h = s->hdr;
        qe_disktier::seal_header(h, tb);
        std::vector<DtPool::Op> ops = {{tb, h.sum_off, sb, true}};
        bool ok = d->pool->run(ops) && fsync(d->fd) == 0;
        memset(tb, 0, 4096);
        memcpy(tb, &h, sizeof h);
        ops = {{tb, 0, 4096, true}};
        ok = ok && d->pool->run(ops) && fsync(d->fd) == 0;
        free(tb);
        // ([q4-two-small-r3fix] review L1: a read of the other rank failed before this seal (SessState::read_failed): the file goes
        // under <name>.bad, so the next start writes a new one; this process keeps reading it through its descriptors)
        const std::string to = s->st.bad ? s->path + ".bad" : s->path;
        ok = ok && rename(s->tmp.c_str(), to.c_str()) == 0;
        if (!ok) {
            const std::string pe = d->pool->err(), se = strerror(errno);
            ::unlink(s->tmp.c_str());
            CHECK(false, "flash: disk tier: finishing %s failed: %s", s->path.c_str(), pe.empty() ? se.c_str() : pe.c_str());
        }
        if (s->st.bad) {
            d->file_bad = true;
            fprintf(stderr, "[flash] GPU%d disk tier: a read of the new group file failed before it was finished: sealed as %s, the next "
                    "start writes a new one\n", dev_, to.c_str());
        }
        s->hdr = h;
        d->hdr = h;
        s->tmp.clear();
        s->st.state = 3;
#ifndef _WIN32
        if (const int dfd = ::open(s->dir.c_str(), O_RDONLY | O_DIRECTORY); dfd >= 0) { (void)fsync(dfd); ::close(dfd); }
#endif
        if (s->lockfd >= 0) {
            (void)flock(s->lockfd, LOCK_UN);
            ::close(s->lockfd);
            s->lockfd = -1;
        }
        d->write_s += now_s() - t0;
        fprintf(stderr, "[flash] GPU%d disk tier: expert group file written by both cards: %s, %.2f GB (this card %.1f s of file I/O)\n", dev_,
                s->path.c_str(), s->hdr.file_bytes / 1e9, d->write_s);
        return;
    }
    if (!d || !d->wrote || d->tmp.empty()) return;
    const double t0 = now_s();
    const size_t sb = (size_t)qe_disktier::sums_bytes(d->hdr);
    char* tb = nullptr;
    CHECK(posix_memalign((void**)&tb, 4096, std::max<size_t>(sb, 4096)) == 0, "disk tier: %s", "out of host memory");
    memset(tb, 0, sb);
    memcpy(tb, d->sums.data(), d->sums.size() * 8);
    qe_disktier::seal_header(d->hdr, tb);
    std::vector<DtPool::Op> ops = {{tb, d->hdr.sum_off, sb, true}};
    bool ok = d->pool->run(ops) && fsync(d->fd) == 0;
    memset(tb, 0, 4096);
    memcpy(tb, &d->hdr, sizeof d->hdr);
    ops = {{tb, 0, 4096, true}};
    ok = ok && d->pool->run(ops) && fsync(d->fd) == 0;
    free(tb);
    ::close(d->fd);
    d->fd = -1;
    ok = ok && rename(d->tmp.c_str(), d->path.c_str()) == 0;
    if (!ok) {
        const std::string pe = d->pool->err(), se = strerror(errno);
        ::unlink(d->tmp.c_str());  // (review L1)
        CHECK(false, "flash: disk tier: finishing %s failed: %s", d->path.c_str(), pe.empty() ? se.c_str() : pe.c_str());
    }
    d->tmp.clear();
#ifndef _WIN32
    if (const int dfd = ::open(d->dir.c_str(), O_RDONLY | O_DIRECTORY); dfd >= 0) { (void)fsync(dfd); ::close(dfd); }
#endif
    dt_unlock(d);  // (the file is complete under its name: later starts and other processes take it)
    d->fd = dt_open(d->path, O_RDONLY, &d->direct);
    if (d->fdb >= 0) ::close(d->fdb);
    d->fdb = ::open(d->path.c_str(), O_RDONLY);
    CHECK(d->fd >= 0, "flash: disk tier: cannot open %s again: %s", d->path.c_str(), strerror(errno));
    d->pool->set_fds(d->fd, d->fdb);
    d->pool->set_path(d->path);
    d->write_s += now_s() - t0;
    CUDA_CHECK(cudaFreeHost(dt_wb_));
    dt_wb_ = dt_wbd_ = nullptr;
    fprintf(stderr, "[flash] GPU%d disk tier: expert group file written: %s, %.2f GB in %.1f s of file I/O (%.2f GB/s)\n", dev_,
            d->path.c_str(), d->hdr.file_bytes / 1e9, d->write_s, d->hdr.file_bytes / 1e9 / std::max(1e-3, d->write_s));
}

bool Worker::dt_probe_due() const { return dt_ && dt_->probe_due; }

// [disk-tier-r23fix] (review M2) the first layer loaded with a reused file: the groups `ks` were just re-derived by this load
// (gather + repack, src: where each landed, device-readable); each against the file. true: equal. false: the file is stale (an
// engine whose repack changed without a kGrpLayout bump, a checkpoint swapped under the same names / sizes / mtimes / samples):
// the caller switches this load to writing a new file (dt_rewrite)
bool Worker::dt_probe(int li, const std::vector<int>& ks, const std::vector<const char*>& src) {
    DiskTier* d = dt_;
    d->probe_due = false;
    std::vector<char> a(GRP_BYTES), b(GRP_BYTES);
    const int fd = d->fdb >= 0 ? d->fdb : d->fd;
    int bad = 0;
    for (size_t i = 0; i < ks.size(); i++) {
        CUDA_CHECK(cudaMemcpy(a.data(), src[i], GRP_BYTES, cudaMemcpyDefault));
        const int k = ks[i];
        bool eq = false;
        if (d->fdb >= 0) {
            eq = pread(fd, b.data(), GRP_BYTES, (off_t)qe_disktier::grp_offset(d->hdr, li, k / NGRP, k % NGRP)) == (ssize_t)GRP_BYTES &&
                 memcmp(a.data(), b.data(), GRP_BYTES) == 0;
        } else {  // (no buffered descriptor: the stored checksum)
            eq = qe_disktier::grp_sum(a.data(), GRP_BYTES) == d->sums[qe_disktier::grp_index(d->hdr, li, k / NGRP, k % NGRP)];
        }
        if (!eq) {
            bad++;
            fprintf(stderr, "[flash] GPU%d disk tier: layer %d expert %d group %d re-derived from the checkpoint differs from %s\n", dev_, li,
                    k / NGRP, k % NGRP, d->path.c_str());
        }
    }
    if (d->sess) {
        // [q4-two-small-r3fix] (review M2) each rank checks only its own groups: both post their result and the file is kept only when
        // neither found a difference (before: the first rank's verdict counted, and a rank whose groups differed served them from the
        // stale file). Both ranks are at their first deferred layer, nothing skipped yet; a failed meeting (timeout) counts as
        // "differs" on both (the same answer: RankMeet's marker), the other rank out of memory: both load again
        const qe_disktier::RankMeet::R m = dt_probe_meet().meet(p_.ngpu, p_.rank, bad ? 1.0 : 0.0, [] { return g_small_abort().load(); }, 600.0);
        if (m.aborted && !m.ok && load_oom_throw_on()) throw QeLoadAbort();
        const bool keep = qe_disktier::probe_keep(m, bad != 0);
        if (!bad && !keep)
            fprintf(stderr, "[flash] GPU%d disk tier: this card's %zu groups of layer %d equal %s, but %s: rewritten by both cards\n", dev_,
                    ks.size(), li, d->path.c_str(), m.ok ? "the other card's differ" : "the other card's check did not arrive");
        else if (!bad)
            fprintf(stderr, "[flash] GPU%d disk tier: %zu groups of layer %d re-derived from the checkpoint equal the group file's (both cards)\n",
                    dev_, ks.size(), li);
        return keep;
    }
    if (!bad)
        fprintf(stderr, "[flash] GPU%d disk tier: %zu groups of layer %d re-derived from the checkpoint equal the group file's\n", dev_,
                ks.size(), li);
    return bad == 0;
}

// the reused file is stale (dt_probe): this load writes a new one instead (the first layer has not skipped anything yet)
void Worker::dt_rewrite() {
    DiskTier* d = dt_;
    // ([q4-two-small-r3fix] review M2: both ranks come here when either found its groups different; review M1: under the session's
    // lock, which dt_decide also takes)
    if (DtSess* s = d->sess) {  // [q4-two-small-r3] the first rank here starts the new file for both; the other joins it
        std::lock_guard<std::mutex> g(s->mu);
        if (d->fd >= 0) ::close(d->fd);
        if (d->fdb >= 0) ::close(d->fdb);
        d->fd = d->fdb = -1;
        if (s->st.state == 1) {
            if (s->fd >= 0) ::close(s->fd);
            s->fd = -1;
            ::unlink(s->path.c_str());
            fprintf(stderr, "[flash] GPU%d disk tier: the group file %s is stale: removed, this load writes a new one (both cards)\n", dev_,
                    s->path.c_str());
            std::string why;
            const int w = dt_begin_write(&why);
            CHECK(w == 1, "flash: disk tier: the group file %s is stale and a new one cannot be written (%s): free space there, set "
                  "FLASH_DISK_DIR, or FLASH_DISK_TIER=0", s->path.c_str(), w == 0 ? "another process wrote one meanwhile; restart" : why.c_str());
            s->tmp = d->tmp;
            s->fd = d->fd;
            s->lockfd = d->lockfd;
            s->direct = d->direct;
            s->hdr = d->hdr;
            s->sums.assign(d->sums.size(), 0);
            s->st.state = 2;
            d->tmp.clear();
            d->lockfd = -1;
            d->fd = -1;
        } else if (!dt_wb_) {
            CUDA_CHECK(cudaHostAlloc((void**)&dt_wb_, (size_t)64 * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer((void**)&dt_wbd_, dt_wb_, 0));
        }
        CHECK(s->st.state == 2, "flash: disk tier: %s: the other card finished a file this card did not write", s->path.c_str());
        d->fd = ::dup(s->fd);
        CHECK(d->fd >= 0, "flash: disk tier: %s: %s", s->tmp.c_str(), strerror(errno));
        d->direct = s->direct;
        d->hdr = s->hdr;
        d->wrote = true;
        d->sums.assign(s->sums.size(), 0);
        d->wmask.assign(s->sums.size(), 0);
        d->pool->set_fds(d->fd, -1);
        d->pool->set_path(s->tmp);
        return;
    }
    if (d->fd >= 0) ::close(d->fd);
    if (d->fdb >= 0) ::close(d->fdb);
    d->fd = d->fdb = -1;
    // (removed first: dt_begin_write checks the file again under its lock and would take it)
    ::unlink(d->path.c_str());
    fprintf(stderr, "[flash] GPU%d disk tier: the group file %s is stale: removed, this load writes a new one\n", dev_, d->path.c_str());
    std::string why;
    const int w = dt_begin_write(&why);
    CHECK(w == 1, "flash: disk tier: the group file %s is stale and a new one cannot be written (%s): free space there, set FLASH_DISK_DIR, "
          "or FLASH_DISK_TIER=0", d->path.c_str(), w == 0 ? "another process wrote one meanwhile; restart" : why.c_str());
    d->pool->set_fds(d->fd, -1);
    d->pool->set_path(d->tmp);
}

// FLASH_DISK_VERIFY=2 with FLASH_DISK_TIER=0 (the R2 gate): every group this load made (pinned host copy or VRAM) against the
// group file, byte for byte
void Worker::dt_verify_file() {
#ifndef QE_Q35
    return;  // (the disk tier is Qwen4 only)
#else
    const DiskTierCfg& c = disk_tier_config();
    if (env_int("FLASH_DISK_VERIFY", 0) != 2 || dt_ || c.model_dir.empty()) return;
    std::vector<int> wf;
    for (const Layer& L : L_) wf.push_back(L.wf);
    const uint64_t fp = qe_disktier::fingerprint(qe_disktier::expert_files(c.model_dir), GRP_BYTES, LAYERS, NE + 1, NGRP, wf);
    const qe_disktier::GrpHeader h = qe_disktier::make_header(LAYERS, NE + 1, NGRP, GRP_BYTES, fp, wf);
    const std::string path = dt_where(c.model_dir, fp, nullptr);  // (review N5: where the engine puts it)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "[flash] group file check: %s: %s\n", path.c_str(), strerror(errno)); return; }
    std::vector<char> a(GRP_BYTES), b(GRP_BYTES);
    long long same = 0, diff = 0, nres = 0, ncold = 0;
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        if (!L.here || !L.gmap) continue;
        std::vector<int> gm((NE + 1) * NGRP);
        CUDA_CHECK(cudaMemcpy(gm.data(), L.gmap, gm.size() * 4, cudaMemcpyDeviceToHost));
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            if (gm[k] < 0 || (L.shr && k >= NE * NGRP)) continue;
            if (gm[k] < L.ndev) { CUDA_CHECK(cudaMemcpy(a.data(), L.groups + (size_t)gm[k] * GRP_BYTES, GRP_BYTES, cudaMemcpyDeviceToHost)); nres++; }
            else { memcpy(a.data(), cold_h(L, gm[k] - L.ndev), GRP_BYTES); ncold++; }
            const ssize_t r = pread(fd, b.data(), GRP_BYTES, (off_t)qe_disktier::grp_offset(h, li, k / NGRP, k % NGRP));
            const bool eq = r == (ssize_t)GRP_BYTES && memcmp(a.data(), b.data(), GRP_BYTES) == 0;
            same += eq;
            diff += !eq;
            if (!eq && diff <= 5) fprintf(stderr, "[flash] group file check: layer %d expert %d group %d differs\n", li, k / NGRP, k % NGRP);
        }
    }
    ::close(fd);
    fprintf(stderr, "[flash] group file check: %lld of %lld groups byte-equal to the engine's copies (%lld resident in VRAM, %lld host "
            "copies), %lld differ: %s\n", same, same + diff, nres, ncold, diff, path.c_str());
#endif
}

// ---- the RAM tier ([disk-tier-r3]) ----

static char* dt_slab_alloc(size_t bytes, char** dptr) {
    char* p = nullptr;
    if (posix_memalign((void**)&p, 4096, bytes) != 0 || !p) return nullptr;
#ifdef MADV_NOHUGEPAGE
    madvise(p, bytes, MADV_NOHUGEPAGE);  // ([qfn-pin-thp]: 4 KB pages, no compaction stalls)
#endif
    memset(p, 0, bytes);  // (touched now: a host that cannot hold it fails here, not inside a step)
    if (cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        free(p);
        return nullptr;
    }
    if (cudaHostGetDevicePointer((void**)dptr, p, 0) != cudaSuccess) {
        cudaGetLastError();
        (void)cudaHostUnregister(p);
        free(p);
        return nullptr;
    }
    return p;
}

// one more slab; false: the host has no memory for it, or slabs retire now (review M4: a shrink that started after the growth
// request wins; the new memory goes back at once). Load time (dt_init) and the slab thread only: cudaHostRegister /
// Unregister may wait for the device, so never on the service thread (a gate would wait for it)
static bool dt_grow(DiskTier* d, bool force) {
    const size_t sb = (size_t)d->per_slab * d->eb;
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        if (d->tier.retiring_slots() > 0 || d->nslabs >= (int)d->slabs.size()) return false;
    }
    if (!force) {
        const double av = (double)qe_hostmem::available(true);
        if (av < (double)sb + d->margin) return false;
    }
    char* dp = nullptr;
    char* h = dt_slab_alloc(sb, &dp);
    if (!h) return false;
    // ([disk-tier-r45fix] review N2: k_dt_stage_copy packs j << 48 | address)
    CHECK(((uintptr_t)dp + sb) >> 48 == 0, "flash: disk tier: a mapped slab address does not fit in 48 bits (%p)", (void*)dp);
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        if (d->nslabs < (int)d->slabs.size()) {
            d->slabs[d->nslabs] = {h, dp};  // (before its slots exist: a reader that finds a slot finds its slab)
            if (d->tier.add_slab() >= 0) {
                d->nslabs++;
                return true;
            }
        }
    }
    (void)cudaHostUnregister(h);
    cudaGetLastError();
    free(h);
    return false;
}

static inline char* dt_slot_h(const DiskTier* d, int s) { return d->slabs[s / d->per_slab].h + (size_t)(s % d->per_slab) * d->eb; }
static inline char* dt_slot_d(const DiskTier* d, int s) { return d->slabs[s / d->per_slab].d + (size_t)(s % d->per_slab) * d->eb; }
// device-visible address of cold group ci in slot s
static inline uintptr_t dt_grp_d(const DiskTier* d, int ci, int s) { return (uintptr_t)dt_slot_d(d, s) + (size_t)d->cm.ci_g[ci] * d->gb; }

// the file reads of the experts `ks` (key, slot) into their slots: one read per expert (its cold groups, contiguous in the file
// and the slot). The first read of an expert since start (every read with FLASH_DISK_VERIFY=1) is checked against the file's
// group checksums inside the pool (review M2). Under mu (verified)
// [q4-two-small-r3] one op per run of groups adjacent in the file and in the slot (tier_disk.h read_runs): one card one op per
// expert as before; a TP rank one op per group (its groups are every other one of the file record). own[o]: the index in ks of
// op o's expert (dt_key_res folds the ops' results per expert)
static void dt_read_ops(DiskTier* d, const std::vector<std::pair<int, int>>& ks, std::vector<DtPool::Op>& ops, std::vector<int>& own) {
    for (size_t i = 0; i < ks.size(); i++) {
        const auto [key, s] = ks[i];
        const int c0 = d->cm.key_ci0[key], nc = d->cm.key_nci[key];
        const int li = key / (NE + 1), e = key % (NE + 1);
        for (const qe_disktier::Run& r : qe_disktier::read_runs(d->cm.ci_f.data(), d->cm.ci_g.data(), c0, nc)) {
            const int f0 = d->cm.ci_f[r.c];
            DtPool::Op op{dt_slot_h(d, s) + (size_t)d->cm.ci_g[r.c] * d->gb, qe_disktier::grp_offset(d->hdr, li, e, f0), (size_t)r.n * d->gb, false};
            if (d->check_all || (d->check_first && !d->verified[key])) {
                op.sums = d->sums.data() + qe_disktier::grp_index(d->hdr, li, e, f0);
                op.gb = d->gb;
            }
            ops.push_back(op);
            own.push_back((int)i);
        }
    }
}
// per expert of a dt_read_ops list: the pool's result (0: every op read; else the first failing op's) and whether all its reads
// were checksummed
static void dt_key_res(const std::vector<DtPool::Op>& ops, const std::vector<int>& own, size_t nk, std::vector<int>& res, std::vector<char>& chk) {
    res.assign(nk, 0);
    chk.assign(nk, 1);
    for (size_t o = 0; o < ops.size(); o++) {
        if (ops[o].res && !res[own[o]]) res[own[o]] = ops[o].res;
        if (!ops[o].sums) chk[own[o]] = 0;
    }
}

// reads that failed (I/O error after the retries, checksum mismatch after a re-read): logged, and the file renamed to <path>.bad
// once so the next start writes a new one (review M3); this process keeps reading the other experts through its descriptors
static void dt_read_failed(DiskTier* d, int key, int res, const std::string& err) {
    d->n_unserved++;
    static std::atomic<int> nlog{0};
    if (nlog++ < 20)
        fprintf(stderr, "[flash] GPU%d disk tier: layer %d expert %d cannot be read from %s at %llu (%s%s): the requests that use it "
                "fail (non-finite rows, NaN guard), the server goes on\n", d->dev, key / (NE + 1), key % (NE + 1), d->path.c_str(),
                (unsigned long long)qe_disktier::grp_offset(d->hdr, key / (NE + 1), key % (NE + 1), 0),
                res == 2 ? "its bytes do not match the file's checksums after a re-read" : "I/O error after retries; last: ",
                res == 2 ? "" : err.c_str());
    // [q4-two-small-r3fix] (review L1) two cards: a file the other rank has not sealed yet has no name to rename; the session marks it
    // and the sealing rank names it .bad (SessState::read_failed). The rank that renames is the one that wins file_bad
    if (DtSess* s = d->sess) {
        std::lock_guard<std::mutex> g(s->mu);
        if (!s->st.read_failed()) return;
    }
    bool f = false;
    if (d->file_bad.compare_exchange_strong(f, true)) {
        const std::string bad = d->path + ".bad";
        if (rename(d->path.c_str(), bad.c_str()) == 0)
            fprintf(stderr, "[flash] GPU%d disk tier: %s renamed to %s: the next start writes a new group file from the checkpoint\n", d->dev,
                    d->path.c_str(), bad.c_str());
    }
}

// after the deferred load: the cold groups' maps, the RAM tier (planned size, slabs), its seed (hottest by the prior), the gate
void Worker::dt_init() {
    DiskTier* d = dt_;
    if (!d) return;
    dt_finish_write();
    const DiskTierCfg& c = disk_tier_config();
    int n = 0;
    for (Layer& L : L_) n += L.ncold;
    if (n == 0) {  // [q4-two-small-r3fix] (review M4) a card that holds all its groups: its part of the group file is done, no RAM tier
        fprintf(stderr, "[flash] GPU%d disk tier: this card holds all its routed expert groups: its part of the group file %s, no RAM tier "
                "here\n", dev_, d->wrote ? "written" : "checked");
        dt_release();
        return;
    }
    const int nkeys = LAYERS * (NE + 1);
    qe_disktier::ColdMap& m = d->cm;
    m.ne1 = NE + 1;
    m.ngrp = NGRP;
    m.ci_key.assign(n, -1);
    m.ci_g.assign(n, 0);
    m.ci_f.assign(n, 0);
    m.ci_j.assign(n, 0);
    m.key_ci0.assign(nkeys, -1);
    m.key_nci.assign(nkeys, 0);
    m.lay_coff.assign(LAYERS, 0);
    m.lay_nc.assign(LAYERS, 0);
    for (int li = 0, ci = 0; li < LAYERS; li++) {
        Layer& L = L_[li];
        m.lay_coff[li] = ci;  // (ec_init gives the same offsets: layers in order)
        m.lay_nc[li] = L.ncold;
        CHECK((int)L.cgk.size() == L.ncold, "flash: disk tier: layer %d: %zu cold group ids for %d cold groups", li, L.cgk.size(), L.ncold);
        for (int j = 0; j < L.ncold; j++, ci++) {
            const int k = L.cgk[j], key = li * (NE + 1) + k / NGRP;
            m.ci_key[ci] = key;
            m.ci_f[ci] = k % NGRP;
            m.ci_g[ci] = k < (int)d->gpos.size() && d->gpos[k] >= 0 ? d->gpos[k] : k % NGRP;  // ([q4-two-small-r3] slot position)
            CHECK(m.ci_g[ci] < d->gpe, "flash: disk tier: layer %d group %d: slot position %d of %d", li, k, m.ci_g[ci], d->gpe);
            m.ci_j[ci] = j;
            if (m.key_ci0[key] < 0) m.key_ci0[key] = ci;
            m.key_nci[key]++;
        }
    }
    d->verified.assign(nkeys, 0);
    std::vector<int> keys;
    for (int k = 0; k < nkeys; k++)
        if (m.key_nci[k] > 0) keys.push_back(k);
    // the tier: the plan's bytes, at least its floor, at most every cold expert
    d->per_slab = std::max<int>(1, (int)(((size_t)64 << 20) / d->eb));
    d->slabs.assign((size_t)(nkeys + d->per_slab - 1) / d->per_slab + 1, DiskTier::Slab{});  // (never reallocated, review N1)
    d->nslabs = 0;
    d->ecpin.assign(d->slabs.size() * (size_t)d->per_slab, 0);  // ([disk-tier-r45fix] review L5)
    d->ec_npin = 0;
    d->tier = qe_disktier::RamTier(d->per_slab);
    d->tier.set_keys(nkeys);
    qe_hostbudget::In hi;
    hi.total = (double)qe_hostmem::total();
    const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
    hi.cg_limit = cg.limit;
    d->margin = qe_disktier::tier_margin(qe_hostbudget::eff_total(hi));
    // ([q4-two-small-r3] the plan's floor is in whole experts; a TP rank's slot holds its groups only)
    d->floor_bytes = std::max(c.plan_floor * (double)d->eb / ((double)NGRP * GRP_BYTES), (double)qe_disktier::floor_experts(NE, TOPK, 3) * d->eb);
    d->floor_slots = std::min<int>((int)keys.size(), (int)std::ceil(d->floor_bytes / d->eb - 1e-9));
    // (review M5) copies out of RAM slots pin at most pin_cap distinct slots: a gate needs at most one layer's experts
    // (NE + 1), so the floor's rest is what pins may hold and a gate always finds a slot
    d->pin_cap = std::max(0, d->floor_slots - (NE + 1));
    // ([q4-two-small-r3] this rank's share of the process's tier; FLASH_DISK_RAM_GB caps the process, so a rank its share of it)
    double want = d->tier_plan >= 0 ? d->tier_plan : (double)keys.size() * d->eb;
    if (env_set("FLASH_DISK_RAM_GB")) want = std::min(want, std::max(0.0, env_double("FLASH_DISK_RAM_GB", 0.0)) * 1e9 * d->share);
    want = std::min((double)keys.size() * d->eb, std::max(want, d->floor_bytes));
    d->plan_bytes = want;
    const int want_slabs = (int)std::ceil(want / ((double)d->per_slab * d->eb) - 1e-9);
    const int floor_slabs = (d->floor_slots + d->per_slab - 1) / d->per_slab;
    for (int i = 0; i < want_slabs; i++)
        if (!dt_grow(d, i < floor_slabs)) {
            fprintf(stderr, "[flash] GPU%d disk tier: host memory for %d of %d slabs of the RAM tier (MemAvailable %.1f GB, margin %.1f GB): a "
                    "smaller tier\n", dev_, i, want_slabs, qe_hostmem::available(true) / 1e9, d->margin / 1e9);
            CHECK(i >= floor_slabs, "flash: disk tier: the RAM tier's floor (%d experts, %.2f GB pinned: one layer + the copies in flight) "
                  "does not fit in host memory (MemAvailable %.1f GB); free host memory or use a card with more VRAM", d->floor_slots,
                  floor_slabs * (double)d->per_slab * d->eb / 1e9, qe_hostmem::available(true) / 1e9);
            break;
        }
    // seed: the hottest by the router prior (the shared expert first), file order within the reads
    std::vector<double> pr(nkeys, 0.0);
    for (int k : keys) {
        const int li = k / (NE + 1), e = k % (NE + 1);
        pr[k] = e == NE ? 1e30 : (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)li * NE + e] : 0.0;
    }
    std::vector<int> ord = keys;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return pr[a] > pr[b]; });
    const int ns = std::min<int>((int)ord.size(), d->tier.slots());
    std::vector<std::pair<int, int>> ks;
    for (int i = 0; i < ns; i++) {
        int ev = -1;
        const int s = d->tier.take(0, &ev);
        d->tier.load(s, ord[i]);
        ks.push_back({ord[i], s});
    }
    std::sort(ks.begin(), ks.end());  // (file order)
    const double t0 = now_s();
    std::vector<DtPool::Op> ops;
    std::vector<int> own, kres;
    std::vector<char> kchk;
    dt_read_ops(d, ks, ops, own);
    d->pool->run(ops);
    dt_key_res(ops, own, ks.size(), kres, kchk);
    for (size_t o = 0; o < ops.size(); o++)
        if (!kres[own[o]]) d->seed_gb += ops[o].len / 1e9;
    int nbad = 0;
    for (size_t i = 0; i < ks.size(); i++) {
        if (kres[i]) {  // (left out of the tier: the first use reads it again, or fails only its requests)
            d->tier.unload(ks[i].second);
            nbad++;
            dt_read_failed(d, ks[i].first, kres[i], d->pool->err());
            continue;
        }
        if (kchk[i]) d->verified[ks[i].first] = 1, d->n_checked++;
    }
    d->seed_s = now_s() - t0;
    // LRU order: the hottest most recent
    for (int i = ns - 1; i >= 0; i--) {
        const int s = d->tier.slot_of(ord[i]);
        if (s >= 0) d->tier.loaded(s, true);
    }
    // the gate's mapped memory, the poison expert, the idle patches
    char* mm = nullptr;
    const size_t mb = 64 + (size_t)kDtMaxCold * 4 + (size_t)kDtMaxCold * 8 + (size_t)kDtMaxPatch * 24;
    CUDA_CHECK(cudaHostAlloc((void**)&mm, mb, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(mm, 0, mb);
    char* md = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&md, mm, 0));
    d->hf = (unsigned*)mm;
    d->hmiss = (int*)(mm + 64);
    d->haddr = (unsigned long long*)(mm + 64 + (size_t)kDtMaxCold * 4);
    d->hpatch = (unsigned long long*)(mm + 64 + (size_t)kDtMaxCold * 12);
    d->dg.flags = (unsigned*)md;
    d->dg.miss = (int*)(md + 64);
    d->dg.addr = (const unsigned long long*)(md + 64 + (size_t)kDtMaxCold * 4);
    d->dg.patch = (const unsigned long long*)(md + 64 + (size_t)kDtMaxCold * 12);
    CUDA_CHECK(cudaHostAlloc((void**)&d->poison_h, d->eb, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(d->poison_h, 0xFF, d->eb);  // (every fp16 / bf16 scale NaN: the rows that use it are non-finite)
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d->poison_d, d->poison_h, 0));
    CUDA_CHECK(cudaHostAlloc((void**)&d->ipatch_h, (size_t)kDtMaxPatch * 24, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d->ipatch_d, d->ipatch_h, 0));
    // [disk-tier-r4 / r5] reads ahead of the gates: decode lookahead (FLASH_DISK_PREFETCH, top FLASH_DISK_HINT_K per row), the
    // prefill's next layer (FLASH_DISK_PF_AHEAD, batches of >= FLASH_DISK_PF_AHEAD_ROWS rows); FLASH_DISK_HINT_RESERVE free
    // slots kept for the lookahead; FLASH_DISK_HINT_THREADS readers. Only while the tier has room for them (hint_min_slots)
    d->hint_on = env_int("FLASH_DISK_PREFETCH", 0) != 0;  // ([disk-tier-r4-hint] off: most hint reads were wasted)
    d->pf_ahead = env_int("FLASH_DISK_PF_AHEAD", 1) != 0;
    d->hint_k = std::clamp(env_int("FLASH_DISK_HINT_K", 12), 1, NE);
    d->reserve = std::max(0, env_int("FLASH_DISK_HINT_RESERVE", 48));
    d->pf_ahead_rows = std::max(1, env_int("FLASH_DISK_PF_AHEAD_ROWS", 256));
    d->hint_min_slots = 3 * (NE + 1) + d->pin_cap + d->reserve;
    d->ahead_of.assign(nkeys, 0);
    d->hq.set_slots((int)d->slabs.size() * d->per_slab);
    CHECK(((uintptr_t)d->poison_d + d->eb) >> 48 == 0, "flash: disk tier: the poison group's mapped address does not fit in 48 bits");
    if (d->hint_on) {
        char* hm = nullptr;
        const size_t hb = 64 + (size_t)kDtHintRing * kDtHintRec * 4;
        CUDA_CHECK(cudaHostAlloc((void**)&hm, hb, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hm, 0, hb);
        char* hmd = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&hmd, hm, 0));
        d->hh = (unsigned*)hm;
        d->hd.seq = (unsigned*)hmd;
        d->hd.rec = (int*)(hmd + 64);
        CUDA_CHECK(cudaMalloc((void**)&d->la, (size_t)8 * RROWS * 4));
    }
    // [disk-tier-r5] the staging ring in disk mode (FLASH_DISK_STAGE=1, opt-in; default: prefill reads through the gate as in R3,
    // with the next layer read ahead); only while the tier holds two staged layers' pins next to a gate's needs
    d->stage_on = pfs_cap_ > 0 && env_int("FLASH_DISK_STAGE", 0) != 0;
    d->stage_cb = std::clamp(env_int("FLASH_DISK_STAGE_CB", 16), 1, 256);
    d->stage_min_slots = 5 * (NE + 1) + d->pin_cap;
    if (d->stage_on) {
        char* sm = nullptr;
        const size_t sb = 64 + (size_t)kDtMaxCold * 8;
        CUDA_CHECK(cudaHostAlloc((void**)&sm, sb, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(sm, 0, sb);
        char* smd = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&smd, sm, 0));
        d->sf = (unsigned*)sm;
        d->sans = (unsigned long long*)(sm + 64);
        d->sd.flags = (unsigned*)smd;
        d->sd.ans = (const unsigned long long*)(smd + 64);
        d->stage_plan.assign(LAYERS, {});
        CUDA_CHECK(cudaHostAlloc((void**)&d->spatch_h, (size_t)kDtMaxPatch * 24, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d->spatch_d, d->spatch_h, 0));
        d->pf_k = std::clamp(env_int("FLASH_DISK_PF_PRED_K", 8), 0, NE);
        const size_t pb = (size_t)LAYERS * kDtPredWords * 4;
        CUDA_CHECK(cudaHostAlloc((void**)&d->pfrec, pb, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(d->pfrec, 0xFF, pb);  // (batch numbers start at 1: no record matches before its post)
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d->pfrec_d, d->pfrec, 0));
        d->pf_min = std::max(1, env_int("FLASH_DISK_PF_PRED_MIN", 1));
        CUDA_CHECK(cudaMalloc((void**)&d->pfbits, NE * 4));
        CUDA_CHECK(cudaMemset(d->pfbits, 0, NE * 4));
        d->stg_poll_us = std::clamp(env_int("FLASH_DISK_STAGE_POLL_US", 200), 10, 100000);
    }
    // [disk-tier-r5b] exact staging into the ring (FLASH_DISK_XSTAGE, default on; FLASH_DISK_XSTAGE_MIN rows per batch, 1024;
    // FLASH_DISK_XSTAGE_CB copy blocks, default 2 per SM). The ring itself is sized at the load (load_deferred_groups)
    d->xstage = pfs_cap_ > 0 && dt_xstage_env();
    if (d->xstage) {
        d->xs_min_rows = std::max(1, env_int("FLASH_DISK_XSTAGE_MIN", 1024));
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_));
        d->xs_cb = std::clamp(env_int("FLASH_DISK_XSTAGE_CB", 2 * std::max(1, sms)), 1, 1024);
        CUDA_CHECK(cudaMalloc((void**)&d->xs_cp, (size_t)kDtMaxCold * sizeof(DtXCp)));
        CUDA_CHECK(cudaMalloc((void**)&d->xs_n, 4));
        CUDA_CHECK(cudaMemset(d->xs_n, 0, 4));
        CUDA_CHECK(cudaMalloc((void**)&d->xs_pos, (size_t)NE * NGRP * 4));
        CUDA_CHECK(cudaMalloc((void**)&d->xs_tot, 4));
        CUDA_CHECK(cudaMemset(d->xs_tot, 0, 4));
        CUDA_CHECK(cudaHostAlloc((void**)&d->xs_stat_h, 3 * 8, cudaHostAllocMapped | cudaHostAllocPortable));  // (read by dt_summary)
        memset(d->xs_stat_h, 0, 3 * 8);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d->xs_stat, d->xs_stat_h, 0));
    }
    // the readers of the reads ahead: also for staging, whose reads go through the same queue ([disk-tier-r45fix] review H1:
    // FLASH_DISK_STAGE=1 with FLASH_DISK_PF_AHEAD=0 had no reader, the first staged batch hung)
    if (d->hint_on || d->pf_ahead || d->stage_on) {
        // ([q4-two-small-r3fix] review N2: a TP rank's readers each read with a helper thread: half as many, the same reads in flight)
        const int nt = std::clamp(env_int("FLASH_DISK_HINT_THREADS", d->gpe < NGRP ? std::max(1, d->threads / 2) : d->threads), 1, 64);
        for (int i = 0; i < nt; i++) d->hthr.emplace_back([this] { dt_hint_reader(); });  // (no CUDA call on them)
    }
    CHECK(!d->stage_on || !d->hthr.empty(), "flash: disk tier: the staging ring needs reader threads");
    dt_host_b_ = (size_t)d->tier.slots() * d->eb;
    const int dev = dev_;
    d->svc = std::thread([this] { dt_service(); });  // (no CUDA call on it)
    d->slab = std::thread([this, dev] {
        CUDA_CHECK(cudaSetDevice(dev));
        dt_slabber();
    });
    fprintf(stderr, "[flash] GPU%d disk tier: RAM tier %.2f GB = %d experts of %zu host-backed (%d slabs of %d), %zu on disk; seeded %d "
            "experts (%.2f GB) in %.2f s (%.2f GB/s, %s, %d threads, checksums %s)%s; tier margin %.1f GB, floor %.2f GB (%d experts, copy "
            "pins <= %d); group file %s\n", dev_, d->tier.slots() * (double)d->eb / 1e9, d->tier.slots(), keys.size(), d->tier.slabs(),
            d->per_slab, keys.size() - (size_t)(ns - nbad), ns - nbad, d->seed_gb, d->seed_s, d->seed_gb / std::max(1e-3, d->seed_s),
            d->direct ? "O_DIRECT" : "buffered", d->threads, d->check_all ? "every read" : d->check_first ? "first read" : "off",
            nbad ? (", " + std::to_string(nbad) + " unreadable").c_str() : "", d->margin / 1e9, d->floor_bytes / 1e9, d->floor_slots,
            d->pin_cap, d->path.c_str());
}

// home of cold group ci: its RAM slot (zero-copy, | 1) or absent. Disk mode: under the tier's lock
uintptr_t Worker::ec_home(int ci) {
    if (!dt_) return ec_host_[ci] | 1;
    DiskTier* d = dt_;
    const int s = d->tier.slot_of(d->cm.ci_key[ci]);
    return s >= 0 && d->tier.state(s) == qe_disktier::RamTier::kRes ? dt_grp_d(d, ci, s) | 1 : dt_absent(d->cm.ci_j[ci]);
}
// the table mirror back to the home (an expert-cache slot gave cold group ci up)
void Worker::ec_revert(int ci) {
    if (!dt_) { ec_tab_h_[ci] = ec_host_[ci] | 1; return; }
    std::lock_guard<std::recursive_mutex> l(dt_->mu);
    ec_tab_h_[ci] = ec_home(ci);
}
// [disk-tier-r23fix] (review L6) the main thread's table-mirror writes take the tier's lock (the service thread checks and
// writes entries under it); no CUDA call is made while it is held
std::unique_lock<std::recursive_mutex> Worker::dt_lock() {
    return dt_ ? std::unique_lock<std::recursive_mutex>(dt_->mu) : std::unique_lock<std::recursive_mutex>();
}
// copy cold group ci into device memory dst on stream s (the expert cache). Disk mode: from its RAM slot, pinned until
// dt_pin_commit's event; false: not in RAM (not admitted; review N6: no single-group disk reads on the main thread), or
// `capped` and pin_cap distinct slots are pinned already (review M5)
bool Worker::ec_src_copy(char* dst, int ci, cudaStream_t s, bool capped) {
    if (!dt_) {
        CUDA_CHECK(cudaMemcpyAsync(dst, ec_src_[ci], GRP_BYTES, cold_kind(), s));
        return true;
    }
    DiskTier* d = dt_;
    const char* src = nullptr;
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        const int sl = d->tier.slot_of(d->cm.ci_key[ci]);
        if (sl < 0 || d->tier.state(sl) != qe_disktier::RamTier::kRes) return false;
        // ([disk-tier-r45fix] review L5: the expert cache's own distinct pinned slots against the cap, staging's apart)
        if (capped && d->ecpin[sl] == 0 && d->ec_npin >= d->pin_cap) {
            d->n_pin_skip++;
            return false;
        }
        d->tier.pin(sl);
        if (d->ecpin[sl]++ == 0) d->ec_npin++;
        d->pend.push_back(sl);
        src = dt_slot_h(d, sl) + (size_t)d->cm.ci_g[ci] * d->gb;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, GRP_BYTES, cudaMemcpyHostToDevice, s));
    return true;
}
// the slots pinned since the last commit stay pinned until the work queued on s so far is done
void Worker::dt_pin_commit(cudaStream_t s) {
    DiskTier* d = dt_;
    if (!d || !d->hf) return;
    unsigned seq;
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        if (d->pend.empty()) return;
        seq = ++d->pin_seq;
        d->pins.push_back({seq, {}});
        d->pins.back().slots.swap(d->pend);
    }
    k_dt_mark<<<1, 1, 0, s>>>(d->dg.flags + 12, seq);
    KCHK("k_dt_mark");
}
// pins whose copies are done (in order: one stream; under mu)
static void dt_reap(DiskTier* d) {
    const unsigned done = *(volatile unsigned*)&d->hf[12];
    while (!d->pins.empty() && (int)(done - d->pins.front().seq) >= 0) {
        for (int s : d->pins.front().slots) {
            d->tier.unpin(s);
            if (d->ecpin[s] > 0 && --d->ecpin[s] == 0) d->ec_npin--;
        }
        d->pins.pop_front();
    }
    if (d->sf) {  // [disk-tier-r5] staging copies that ran: their sources' pins go
        const unsigned sd = *(volatile unsigned*)&d->sf[5];
        while (!d->spins.empty() && (int)(sd - d->spins.front().seq) >= 0) {
            for (int s : d->spins.front().slots) d->tier.unpin(s);
            d->stage_pinned -= (int)d->spins.front().slots.size();
            d->spins.pop_front();
        }
    }
}
int Worker::dt_key(int ci) const { return dt_->cm.ci_key[ci]; }
// the last launch's touches of RAM-tier experts (their keys, ec_collect: review N7): most recently used (LRU)
void Worker::dt_touch(const std::vector<int>& keys) {
    DiskTier* d = dt_;
    std::lock_guard<std::recursive_mutex> l(d->mu);
    for (int k : keys) {
        const int s = d->tier.slot_of(k);
        if (s >= 0) d->tier.touch(s);
    }
}

// [disk-tier-r4] a hint that arrives after the GPU passed its layer's gate is late (cur: the last gate the GPU entered; the
// hint of layer X is posted before the gate of X - 1, so it is useful while cur is X - 1 or X - 2; one more for a layer
// without cold groups, which has no gate)
static bool dt_late(const DiskTier* d, int layer) {
    const int cur = (int)*(volatile unsigned*)&d->hf[9] - 1;
    const int dd = ((layer - cur) % LAYERS + LAYERS) % LAYERS;
    return dd < 1 || dd > 3;
}

// one gate request (the GPU waits): retiring slots out, the misses in (tier_disk_gate.h); [disk-tier-r4 / r5] reads that
// started ahead are used, waited for or taken over, the next layer's slots stay, free slots kept for the lookahead, and a big
// prefill batch's next layer queued
void Worker::dt_serve(unsigned seq) {
    DiskTier* d = dt_;
    const auto t0 = std::chrono::steady_clock::now();
    const int nm = (int)d->hf[3], coff = (int)d->hf[5], kind = (int)d->hf[6], rows = (int)d->hf[4];
    const int li = d->cm.layer_of(coff);
    auto addr = [d](int ci, int s) { return (uint64_t)dt_grp_d(d, ci, s); };
    auto poison = [d](int ci) { return (uint64_t)(uintptr_t)d->poison_d + (uint64_t)d->cm.ci_g[ci] * d->gb; };
    qe_disktier::Patches p;
    p.buf = d->hpatch;
    p.cap = kDtMaxPatch;
    std::vector<int> mci(nm);
    for (int i = 0; i < nm; i++) {
        mci[i] = coff + d->hmiss[i];
        CHECK(mci[i] >= 0 && mci[i] < ec_n_ && d->cm.ci_key[mci[i]] >= 0, "flash: disk tier: gate miss %d out of range (layer %d)", mci[i], li);
    }
    qe_disktier::GateWork w;
    uint64_t* mirror = reinterpret_cast<uint64_t*>(ec_tab_h_);
    using HQ = qe_disktier::HintQueue;
    std::vector<char> ok;                   // per w.rd: read ok
    std::vector<int> failed;
    std::vector<std::pair<int, int>> fres;  // (key, pool result) of the failed reads
    // the gate's own reads of w.rd[from, ..) (file order), outside the lock (l is held on entry and on return)
    auto read_rd = [&](std::unique_lock<std::recursive_mutex>& l, size_t from) {
        std::vector<std::pair<int, int>> srt(w.rd.begin() + (long)from, w.rd.end());
        ok.resize(w.rd.size(), 1);
        if (srt.empty()) return;
        std::sort(srt.begin(), srt.end());  // (file order)
        std::vector<DtPool::Op> ops;
        std::vector<int> own, kres;
        std::vector<char> kchk;
        dt_read_ops(d, srt, ops, own);
        l.unlock();
        {
            QeWdSlow slow;  // (review L7: a slow disk is not a hung GPU for the device watchdog)
            d->pool->run(ops);
        }
        l.lock();
        dt_key_res(ops, own, srt.size(), kres, kchk);
        for (size_t i = 0; i < srt.size(); i++) {
            const size_t r = from + (size_t)(std::find(w.rd.begin() + (long)from, w.rd.end(), srt[i]) - (w.rd.begin() + (long)from));
            if (kres[i]) ok[r] = 0, fres.push_back({srt[i].first, kres[i]});
            else if (kchk[i] && !d->verified[srt[i].first]) d->verified[srt[i].first] = 1, d->n_checked++;
        }
    };
    std::unique_lock<std::recursive_mutex> l(d->mu);
    dt_reap(d);
    const unsigned stamp = ++d->stamp ? d->stamp : ++d->stamp;
    CHECK(qe_disktier::gate_begin(d->tier, d->cm, stamp, li, mci.data(), nm, mirror, p, addr, w), "flash: disk tier: table patch buffer full (layer %d)", li);
    const bool hints = d->hint_on || d->pf_ahead;
    // (a tier near its floor: no reads ahead, no extra protection; [disk-tier-r45fix] review L4: retiring slots do not count)
    const bool room = hints && d->tier.capacity() >= d->hint_min_slots;
    // [disk-tier-r4] the next layer's experts stay: its lookahead / ahead reads are for its gate ([disk-tier-r45fix] review L1:
    // only where reads ahead run for this gate's kind: decode with the lookahead on, prefill with prefill ahead on; decode with
    // the lookahead off keeps R3's eviction rule)
    std::vector<int> nprot;
    if (room && li + 1 < LAYERS && (kind == 0 ? d->hint_on : d->pf_ahead))
        for (int e = 0; e <= NE; e++) {
            const int s = d->tier.slot_of((li + 1) * (NE + 1) + e);
            if (s >= 0 && d->tier.state(s) == qe_disktier::RamTier::kRes) d->tier.protect(s, stamp), nprot.push_back(s);
        }
    // [disk-tier-r4 / r5] the misses whose read started ahead: read already (used), being read (waited for below), still queued or
    // failed (the gate takes it over); tier_disk_hint.h ahead_misses
    std::vector<int> waits;
    qe_disktier::AheadCount ac[2];
    if (hints) qe_disktier::ahead_misses(d->tier, d->hq, w, d->ahead_of, kind, ac, &waits);
    CHECK(qe_disktier::gate_place(d->tier, d->cm, stamp, mirror, p, addr, w), "flash: disk tier: table patch buffer full (layer %d)", li);
    if (!w.need.empty() && !nprot.empty()) {  // (no slot without the next layer's: those go first)
        for (int s : nprot) d->tier.protect(s, 0);
        nprot.clear();
        CHECK(qe_disktier::gate_place(d->tier, d->cm, stamp, mirror, p, addr, w), "flash: disk tier: table patch buffer full (layer %d)", li);
    }
    // every slot read by this layer or pinned by a copy in flight: cannot happen while pins stay <= pin_cap (dt_init). Wait for
    // the copies' pins (no CUDA call), at most 2 s; what still has no slot is answered with the poison group (its requests
    // fail, nothing aborts: review M5)
    for (int it = 0; !w.need.empty() && it < 2000; it++) {
        l.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        l.lock();
        dt_reap(d);
        CHECK(qe_disktier::gate_place(d->tier, d->cm, stamp, mirror, p, addr, w), "flash: disk tier: table patch buffer full (layer %d)", li);
    }
    if (!w.need.empty()) {
        static std::atomic<int> nlog{0};
        if (nlog++ < 5)
            fprintf(stderr, "[flash] GPU%d disk tier: no RAM slot free for %zu experts of layer %d (%d slots, %d pinned by copies, all "
                    "others read by this layer): their requests fail this step\n", dev_, w.need.size(), li, d->tier.slots(),
                    d->tier.pinned_slots());
        d->n_unserved += (long long)w.need.size();
    }
    read_rd(l, 0);
    if (!waits.empty()) {  // [disk-tier-r4] reads that started ahead and are still running: wait (the GPU waits anyway)
        const auto tw = std::chrono::steady_clock::now();
        {
            QeWdSlow slow;
            auto busy = [&] {
                for (int s : waits)
                    if (d->hq.state(s) == HQ::kReading) return true;
                return false;
            };
            for (int it = 0; busy() && it < 60000; it++) d->hdone.wait_for(l, std::chrono::milliseconds(1));
        }
        const size_t from = w.rd.size();
        qe_disktier::ahead_after_wait(d->tier, d->hq, w, waits, d->ahead_of, kind, ac);  // (failed ahead: the gate reads it itself)
        read_rd(l, from);
        d->h_wait_us[kind ? 1 : 0] += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw).count();
    }
    d->hf[2] = qe_disktier::gate_end(d->tier, d->cm, w, ok, kind == 0, mci.data(), mirror, p, addr, poison, d->haddr, &failed) ? 1u : 0u;
    if (hints) {
        // queued reads for layers this gate passed come too late: their slots are free again
        qe_disktier::ahead_drop(d->tier, d->hq, li, ac);
        // [disk-tier-r4] free slots for the lookahead (evictions are safe only here: the GPU waits in this gate)
        if (room && kind == 0 && d->hint_on)
            CHECK(qe_disktier::ahead_reserve(d->tier, d->cm, stamp, mirror, p, addr, d->reserve, &w.evicted),
                  "flash: disk tier: table patch buffer full (layer %d)", li);
        // [disk-tier-r5] a big prefill batch: the next layer's absent experts (nearly all of them) read now, in file order, while the
        // GPU computes this layer (slots freed here, LRU first; this layer's and the next's stay). [disk-tier-r45fix] (review M4)
        // the tier's free-slot set makes each slot O(log slots) instead of two scans of every slot per expert
        if (room && kind == 1 && d->pf_ahead && rows >= d->pf_ahead_rows && li + 1 < LAYERS && L_[li + 1].ncold > 0) {
            int nq = 0;
            CHECK(qe_disktier::ahead_queue_layer(d->tier, d->hq, d->cm, stamp, mirror, p, addr, li + 1, ac[1], &w.evicted, &nq),
                  "flash: disk tier: table patch buffer full (layer %d)", li);
            if (nq) d->hcv.notify_all();
        }
    }
    l.unlock();
    for (int k = 0; k < 2; k++) {
        d->h_hit[k] += ac[k].hit;
        d->h_wait[k] += ac[k].wait;
        d->h_stolen[k] += ac[k].stolen;
        d->h_drop[k] += ac[k].drop;
        d->h_nofree[k] += ac[k].nofree;
        d->h_named[k] += ac[k].named;
        d->h_queued[k] += ac[k].queued;
    }
    if (!failed.empty()) {
        const std::string e = d->pool->err();
        for (auto [key, res] : fres) dt_read_failed(d, key, res, e);
    }
    d->n_gate++;
    if (nm) d->n_gate_miss++;
    d->n_evict += w.evicted;
    (kind ? d->n_exp_pf : d->n_exp) += (long long)(w.rd.size() - failed.size());
    d->hf[7] = (unsigned)p.n;
    __sync_synchronize();
    *(volatile unsigned*)&d->hf[1] = seq;
    const auto t1 = std::chrono::steady_clock::now();
    d->last_gate_ns = (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count();
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    d->us_sum += us;
    if (us > d->us_max) d->us_max = us;
}

// [disk-tier-r45fix] (review L8) an expert is unpublished when every one of its cold groups' mirror entries is absent. The device
// table can lag behind the mirror: ec_collect switches a landed expert-cache copy's entry from (RAM slot | 1) to the VRAM slot
// in the mirror first, and the device sees it only when the table copy queued behind it on the work stream ran; an entry that
// is not absent may therefore still read (RAM slot | 1) on the device. Only a mirror-absent group is absent on the device too
// (the gate's and the staging plan's patches go to absent in stream order, a VRAM slot gives its group back through ec_revert,
// whose entry is the RAM slot again while the expert is in RAM). So a slot is taken outside a gate only from experts whose
// groups are all absent in the mirror: no queued kernel can read it. Under mu
static bool dt_unpublished(const DiskTier* d, const uint64_t* mirror, int key) {
    for (int ci = d->cm.key_ci0[key]; ci < d->cm.key_ci0[key] + d->cm.key_nci[key]; ci++)
        if (!qe_disktier::is_absent(mirror[ci])) return false;
    return true;
}

// [disk-tier-r5] a slot for a read outside a gate (the staging ring's, its ahead): free, else the LRU expert that no table entry
// points at (dt_unpublished: stage reads publish no entry, so they are the usual victims), not pinned, not read by the last gate's
// layer (its MoE may still run: d->stamp). -1: none. Under mu
static int dt_stage_slot(DiskTier* d, uint64_t* mirror) {
    int s = d->tier.take_free();
    if (s >= 0) return s;
    int ev = -1;
    const int v = d->tier.evict_lru_if(d->stamp, &ev, [&](int key, int) { return dt_unpublished(d, mirror, key); });
    if (v < 0) return -1;
    d->st_evict++;
    d->ahead_of[ev] = 0;
    return d->tier.take_free();
}

// [disk-tier-r5] one staging request (k_dt_stage_wait waits on dst_), served without blocking the service thread: registered here,
// advanced by dt_stage_poll (tier_disk_stage.h). The experts to stage: the layer's plan, cut to the ones the prefill prediction
// names (the layer's router on the previous layer's MoE input, every row's top FLASH_DISK_PF_PRED_K: k_dt_pfpred) when the batch
// posts one; their reads go to the reader threads (pinned from the start), and the answer goes out once every one is in RAM.
// Positions not predicted, or whose expert found no slot ([disk-tier-r45fix] review M1), are answered "not staged": the copy
// kernel makes their table entry absent, so a row that does use one reads it at the gate. No table entry of the tier changes
// here (the staged experts stay unpublished)
void Worker::dt_stage_serve(unsigned seq) {
    DiskTier* d = dt_;
    std::lock_guard<std::recursive_mutex> l(d->mu);
    d->stg_seq = seq;
    d->stg.begin((int)d->sf[2]);
    d->stg_t0 = std::chrono::steady_clock::now();
    d->stg_tpoll = d->stg_t0 - std::chrono::hours(1);
}

void Worker::dt_stage_poll() {
    DiskTier* d = dt_;
    if (!d->stg.state) return;
    // ([disk-tier-r45fix] review L6) not on every service loop: when a read ahead finished, else every stg_poll_us
    const auto now = std::chrono::steady_clock::now();
    if (!d->stg_kick.exchange(false) && now - d->stg_tpoll < std::chrono::microseconds(d->stg_poll_us)) return;
    d->stg_tpoll = now;
    std::vector<int> failed;
    std::string ferr;
    {
        std::unique_lock<std::recursive_mutex> l(d->mu);
        dt_reap(d);
        qe_disktier::StageReq& r = d->stg;
        const int li = r.layer;
        const bool ok_layer = li >= 0 && li < LAYERS && li < (int)d->stage_plan.size();
        const int coff = ok_layer ? d->cm.lay_coff[li] : 0;
        uint64_t* mirror = reinterpret_cast<uint64_t*>(ec_tab_h_);
        if (r.state == 1) {  // the prediction (when this batch posts one for the layer), then the reads
            const bool want = ok_layer && li < (int)d->pf_expect.size() && d->pf_expect[li];
            const unsigned* rec = d->pfrec + (size_t)(ok_layer ? li : 0) * kDtPredWords;
            const bool have = want && *(volatile const unsigned*)&rec[0] == d->pf_batch;
            const double waited = std::chrono::duration<double>(now - d->stg_t0).count();
            if (want && !have && waited < 5.0) return;  // (posted during the previous layer's routing)
            if (want && !have) d->st_nopred++;
            __sync_synchronize();
            std::vector<char> pred(NE + 1, 1);
            if (have)
                for (int e = 0; e < NE; e++) pred[e] = (rec[1 + e / 32] >> (e % 32)) & 1;
            long long skipped = 0, nostage = 0;
            if (ok_layer) r.choose(d->cm, coff, d->stage_plan[li], pred, &skipped);
            const int nq = r.start(d->tier, d->hq, [&] { return dt_stage_slot(d, mirror); }, &nostage);
            d->st_skip += skipped;
            d->st_nostage += nostage;
            d->st_read += nq;
            if (nq) d->hcv.notify_all();
        }
        // reads still queued / running: wait; a failed one is queued again (per op, kTries), then answered with the poison group
        bool requeued = false;
        if (!r.poll(d->tier, d->hq, &failed, &requeued)) {
            if (requeued) d->hcv.notify_all();
            return;
        }
        d->st_fail += (long long)failed.size();
        if (!failed.empty()) ferr = d->pool->err_one();
        auto poison = [d](int ci) { return (uint64_t)(uintptr_t)d->poison_d + (uint64_t)d->cm.ci_g[ci] * d->gb; };
        auto addr = [d](int ci, int sl) { return (uint64_t)dt_grp_d(d, ci, sl); };
        const int n = ok_layer ? r.answer(d->tier, d->cm, coff, d->stage_plan[li], addr, poison, d->sans) : 0;
        d->spins.push_back({d->stg_seq, r.slots});
        d->stage_pinned += (int)r.slots.size();
        d->st_req++;
        d->st_grp += n;
        r.done();
        d->sf[4] = (unsigned)n;
        __sync_synchronize();
        *(volatile unsigned*)&d->sf[1] = d->stg_seq;
        d->st_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - d->stg_t0).count();
    }
    for (int key : failed) dt_read_failed(d, key, 1, ferr);  // ([disk-tier-r45fix] review L9: file work outside the tier's lock)
}

// [disk-tier-r5] in a staged prefill batch, after layer L's routing: the next layer's router on L's MoE input, each row's top
// pf_k experts as the next layer's predicted set (its stage request waits for it); where it cannot run here (routing done
// elsewhere, no INT8 router), every expert
void Worker::dt_pfpred(Layer& L, int m) {
    DiskTier* d = dt_;
    if (!d || !d->pfrec || d->pf_k <= 0 || &L == &mtp_) return;
    const int li = (int)(&L - L_.data());
    if (li + 1 >= LAYERS || !L_[li + 1].ncold) return;
    const Layer& N = L_[li + 1];
    if (!moe_pre_ && N.router8.q) {
        rows8(N.router8, x_, H, rlog_, RROWS, m, st_);
        k_dt_pfpred<<<m, NE, 0, st_>>>(rlog_, d->pf_k, d->pfbits);
    } else {
        CUDA_CHECK(cudaMemsetAsync(d->pfbits, 0x3F, NE * 4, st_));  // (every expert: a count no threshold reaches, no wrap-around)
    }
    // ([disk-tier-r45fix] review L7) the counts add up over the layer's MoE parts; the record is posted once, after the last part,
    // so the stage request never takes a partial prediction
    if (moe_last_part_)
        k_dt_pfpost<<<1, 32, 0, st_>>>(d->pfbits, d->pfrec_d + (size_t)(li + 1) * kDtPredWords, d->pf_batch, (unsigned)d->pf_min);
    KCHK("k_dt_pfpred");
}

// [disk-tier-r5] pfs_copy in disk mode: ring half li & 1 filled from the RAM tier (the plan's positions; nothing to copy: only
// the event)
void Worker::dt_stage_copy(int li) {
    DiskTier* d = dt_;
    if (!pfs_plan_[li].empty()) {
        k_dt_stage_wait<<<1, 32, 0, dst_>>>(d->sd, li, li & 1);
        k_dt_stage_copy<<<d->stage_cb, 256, 0, dst_>>>(d->sd, pfs_ring_, pfs_ext_, pfs_cap0_, pfs_cap_ - pfs_cap0_, li & 1,
                                                       pfs_tabv_d_ + L_[li].coff);
        k_dt_stage_done<<<1, 1, 0, dst_>>>(d->sd);
        KCHK("k_dt_stage");
        for (const PfsCp& c : pfs_plan_[li]) pfs_cp_bytes_ += (long long)c.n * GRP_BYTES, pfs_cp_n_++;
    }
    CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
}

// [disk-tier-r5] pfs_plan in disk mode (main thread, before a staged batch): the positions each layer stages, for the service
bool Worker::dt_stage_on() const {
    if (!dt_ || !dt_->stage_on) return false;
    std::lock_guard<std::recursive_mutex> l(dt_->mu);  // (the slab thread resizes the tier)
    return dt_->tier.capacity() >= dt_->stage_min_slots;  // ([disk-tier-r45fix] review L4: retiring slots do not count)
}
// Before the batch: room for the staging reads. The service may only take free slots or experts no table entry points at; a tier
// seeded with (and used by) decode holds published experts only, so here, with the GPU idle (the stream synchronized), the LRU
// end is unpublished down to FLASH_DISK_STAGE_FREE experts (default 3 layers) that may go, their table entries made absent on
// the device by a patch kernel ahead of the batch's work (stream order)
void Worker::dt_stage_plan() {
    DiskTier* d = dt_;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    int np = 0;
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        dt_reap(d);
        d->stage_plan.assign(LAYERS, {});
        for (int li = 0; li < LAYERS; li++)
            for (const PfsCp& c : pfs_plan_[li])
                for (int j = c.a; j < c.a + c.n; j++) d->stage_plan[li].push_back(j);
        // the prediction: posted for layer li during layer li - 1 (dt_pfpred, every layer of a staged batch)
        if (++d->pf_batch == 0xFFFFFFFFu) d->pf_batch = 1;
        d->pf_expect.assign(LAYERS, 0);
        // ([disk-tier-r45fix] review L6: only where the prefill MoE posts predictions: FLASH_PFX bit 1 runs it on the decode path,
        // which never calls dt_pfpred, so each staged layer waited the full 5 s)
        static const bool pf_moe = !(env_int("FLASH_PFX", 0) & 2);
        for (int li = 1; li < LAYERS && d->pf_k > 0 && pf_moe; li++) d->pf_expect[li] = L_[li].ncold > 0 && L_[li - 1].here;
        uint64_t* mirror = reinterpret_cast<uint64_t*>(ec_tab_h_);
        // (review L8: the service evicts only experts with every group absent in the mirror, dt_unpublished; the GPU is idle here
        // and the table copies are done, so the rest are made absent by the patch below)
        auto published = [&](int key, int) { return !dt_unpublished(d, mirror, key); };
        static const int want = std::max(0, env_int("FLASH_DISK_STAGE_FREE", 3 * (NE + 1)));
        int room = d->tier.free_slots();
        for (int s = 0; s < d->tier.slots(); s++)
            if (d->tier.state(s) == qe_disktier::RamTier::kRes && !d->tier.pins(s) && !d->tier.retiring(s) &&
                dt_unpublished(d, mirror, d->tier.key_of(s)))
                room++;
        qe_disktier::Patches p;
        p.buf = d->spatch_h;
        p.cap = kDtMaxPatch;
        const unsigned stamp = ++d->stamp ? d->stamp : ++d->stamp;  // (protects nothing: no step runs)
        while (room < want && p.n + 2 * NGRP <= p.cap) {
            int ev = -1;
            const int s = d->tier.evict_lru_if(stamp, &ev, [&](int key, int sl) { return published(key, sl); });
            if (s < 0) break;
            CHECK(qe_disktier::evict_key(d->cm, ev, s, mirror, p, [d](int ci, int sl) { return (uint64_t)dt_grp_d(d, ci, sl); }),
                  "flash: disk tier: staging patch buffer full");
            d->ahead_of[ev] = 0;
            d->st_unpub++;
            room++;
        }
        np = p.n;
    }
    if (np) {
        k_dt_patch<<<(np + 255) / 256, 256, 0, st_>>>(d->spatch_d, np, ec_tab_d_);
        KCHK("k_dt_patch (staging)");
    }
}

// [disk-tier-r4] a posted lookahead record (service thread): its absent experts, best rank first, into free slots only (no
// eviction here: the GPU runs, only a gate may change what a table entry points at); the reader threads read them
void Worker::dt_hint_take(unsigned seq) {
    DiskTier* d = dt_;
    const int* rec = reinterpret_cast<const int*>(reinterpret_cast<const char*>(d->hh) + 64) + (size_t)(seq % kDtHintRing) * kDtHintRec;
    const int layer = *(volatile const int*)&rec[0], n = *(volatile const int*)&rec[1];
    if (n <= 0 || n > NE || layer <= 0 || layer >= LAYERS) return;
    std::vector<std::pair<int, int>> e(n);  // (rank, ci)
    for (int i = 0; i < n; i++) e[i] = {*(volatile const int*)&rec[3 + 2 * i], *(volatile const int*)&rec[2 + 2 * i]};
    __sync_synchronize();
    // (overwritten while copied: [disk-tier-r45fix] review L2, the begin word of a newer record in this ring slot)
    if (*(volatile unsigned*)&d->hh[1] - seq >= (unsigned)kDtHintRing) { d->h_skip++; return; }
    d->h_posts++;
    if (dt_late(d, layer)) { d->h_late++; return; }
    d->h_named[0] += n;  // (review N3: named counts the records that were not late)
    std::sort(e.begin(), e.end());
    int nq = 0;
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);
        if (d->tier.capacity() < d->hint_min_slots) return;  // (review L4)
        for (int i = 0; i < n; i++) {
            const int ci = e[i].second;
            if (ci < 0 || ci >= ec_n_) continue;
            const int key = d->cm.ci_key[ci];
            if (key < 0 || d->tier.slot_of(key) >= 0) continue;
            const int s = d->tier.take_free();
            if (s < 0) { d->h_nofree[0] += n - i; break; }
            d->tier.load(s, key);
            d->hq.push(key, s, layer, 0);
            nq++;
        }
    }
    d->h_queued[0] += nq;
    if (nq) d->hcv.notify_all();
}

// [disk-tier-r4 / r5] a reader of the reads ahead: pops an op, drops it when its gate has passed, reads (outside the lock), makes
// the slot resident at the LRU end (a gate that uses it moves it up) or leaves a failed read to the gate. No CUDA call
void Worker::dt_hint_reader() {
    DiskTier* d = dt_;
    using HQ = qe_disktier::HintQueue;
    // ([q4-two-small-r3fix] review N2: a TP rank reads an expert's groups in several ops: half of them on a helper thread, at once)
    std::unique_ptr<qe_disktier::PairRunner> pr;
    if (d->gpe < NGRP) pr.reset(new qe_disktier::PairRunner());
    std::unique_lock<std::recursive_mutex> l(d->mu);
    while (true) {
        d->hcv.wait(l, [&] { return d->stop.load() || d->hq.has_poppable(); });
        if (d->stop.load()) return;
        HQ::Op o;
        if (!d->hq.pop(&o)) continue;
        if (o.kind == 0 && dt_late(d, o.layer)) {  // (the GPU is past its gate: the read would be wasted)
            d->tier.unload(o.slot);
            d->hq.done(o, true);
            d->h_drop[0]++;
            d->stg_kick = true;
            d->hdone.notify_all();
            continue;
        }
        std::vector<DtPool::Op> ops;
        std::vector<int> own, kres;
        std::vector<char> kchk;
        dt_read_ops(d, {{o.key, o.slot}}, ops, own);
        l.unlock();
        if (pr && ops.size() > 1)  // ([q4-two-small-r3] a TP rank: one op per group)
            pr->run2([&] { for (size_t i = 0; i < ops.size(); i += 2) d->pool->read_one(ops[i]); },
                     [&] { for (size_t i = 1; i < ops.size(); i += 2) d->pool->read_one(ops[i]); });
        else
            for (auto& op : ops) d->pool->read_one(op);
        l.lock();
        dt_key_res(ops, own, 1, kres, kchk);
        if (kres[0] == 0) {
            d->tier.loaded(o.slot, false);
            if (kchk[0] && !d->verified[o.key]) d->verified[o.key] = 1, d->n_checked++;
            d->ahead_of[o.key] = (char)(1 + o.kind);
            d->h_read[o.kind]++;
            (o.kind ? d->n_exp_pf : d->n_exp)++;
            d->hq.done(o, true);
        } else {
            d->h_fail[o.kind]++;
            d->hq.done(o, false);
        }
        d->stg_kick = true;  // ([disk-tier-r45fix] review L6: the staging request is polled when a read is over)
        d->hdone.notify_all();
    }
}

// [disk-tier-r4] after this layer's job list: the next layer's router on the same MoE input, its top-k absent experts posted to
// the host (decode rows only; not the last layer, not the MTP layer)
void Worker::dt_hint(Layer& L, int m) {
    DiskTier* d = dt_;
    if (!d || !d->hint_on || !d->hh || m > 8 || &L == &mtp_) return;
    const int li = (int)(&L - L_.data());
    if (li + 1 >= LAYERS) return;
    const Layer& N = L_[li + 1];
    if (!N.here || !N.ncold) return;
    if (N.router8.q) gemv_w8(N.router8, x_, H, d->la, RROWS, m, st_);
    else gemv_w16(N.router, x_, H, d->la, RROWS, m, st_, 1, (size_t)8 * RROWS);
    k_dt_hint<<<1, NE, 0, st_>>>(d->la, m, d->hint_k, N.gmap, N.ndev, N.coff, ec_tab_d_ + N.coff, d->hd, li + 1);
    KCHK("k_dt_hint");
}

// empty retiring slabs at the end: out of the tier now (no table entry points into them: their experts left at a gate or by the
// idle eviction, in stream order), unregistered and freed by the slab thread. Under mu
static void dt_release_empty(DiskTier* d) {
    const int r = d->tier.releasable_slabs();
    if (r <= 0) return;
    d->tier.release_slabs(r);
    std::lock_guard<std::mutex> g(d->smu);
    for (int i = 0; i < r; i++) d->to_free.push_back(d->slabs[--d->nslabs]), d->slabs[d->nslabs] = {};
    d->scv.notify_all();
}

// host memory pressure (MemAvailable, the cgroup included, against the tier margin): shrink by the deficit not yet covered by
// slabs on their way out (whole slabs from the end, never below the floor); 30 s of room for a slab above the margin: grow back
// toward the plan (the slab thread). Empty retiring slabs go to the slab thread. Service thread: no CUDA call here
void Worker::dt_pressure(double now) {
    DiskTier* d = dt_;
    const double av = (double)qe_hostmem::available(true);
    const double sb = (double)d->per_slab * d->eb;
    std::lock_guard<std::recursive_mutex> l(d->mu);
    dt_reap(d);
    const int cap = d->tier.capacity(), slots = d->tier.slots();
    double leaving;
    {
        std::lock_guard<std::mutex> g(d->smu);
        leaving = (double)d->tier.retiring_slots() * d->eb + (double)d->to_free.size() * sb;
    }
    // [q4-two-small-r3fix] (review L4) two ranks: what this rank's floor stopped it from giving is published, and the other rank adds
    // it to its own give (capped by its floor too); each rank publishes only its own part's shortfall (no feedback between the two)
    const bool two = d->sess && p_.ngpu == 2 && p_.rank >= 0 && p_.rank < 2;
    if (av < d->margin) {
        d->calm_since = -1;
        // ([q4-two-small-r3] two ranks each watch the same host: each gives its share of the deficit, not all of it)
        const double own = (d->margin - av) * d->share - leaving;
        const double other_short = two ? g_dt_short[1 - p_.rank].load() : 0.0;
        if (two) g_dt_short[p_.rank].store(qe_disktier::pressure_short(own, (double)(cap - d->floor_slots) * d->eb));
        const double give = qe_disktier::pressure_give(d->margin - av, d->share, other_short, leaving);
        if (give > 0) {
            const int keep = std::max(d->floor_slots, cap - (int)std::ceil(give / d->eb));
            const int n = keep < cap ? d->tier.retire_to(keep) : 0;
            if (n > 0) {
                {
                    std::lock_guard<std::mutex> g(d->smu);
                    d->grow_req = 0;  // (review M4: a growth asked for before the shortage is void)
                    d->scv.notify_all();  // (the slab thread may evict while idle: review H1)
                }
                d->hf[2] = 1;  // (the next gate asks the host: the retiring experts leave there)
                d->n_shrink++;
                fprintf(stderr, "[flash] GPU%d disk tier: host memory short (MemAvailable %.2f GB < tier margin %.2f GB, %.2f GB already on its "
                        "way back): RAM tier %.2f -> %.2f GB (experts leave at the next steps or now if idle, then the slabs go back)\n", dev_,
                        av / 1e9, d->margin / 1e9, leaving / 1e9, cap * (double)d->eb / 1e9, d->tier.capacity() * (double)d->eb / 1e9);
            }
        }
    } else {
        if (two) g_dt_short[p_.rank].store(0.0);
        if (av > d->margin + 2 * sb + 1e9 && leaving == 0 && slots * (double)d->eb + sb <= d->plan_bytes + 1) {
            if (d->calm_since < 0) d->calm_since = now;
            else if (now - d->calm_since >= 30) {
                std::lock_guard<std::mutex> g(d->smu);
                d->grow_req = 1;
                d->scv.notify_all();
                d->calm_since = now;
            }
        } else {
            d->calm_since = -1;
        }
    }
    dt_release_empty(d);
}

// [disk-tier-r23fix] (review H1) retiring experts while no step runs: the driver gate (Reg: no step launching, no graph capture)
// and the work stream drained, then, under the lock, the retiring residents that no copy pins leave, their table entries go
// absent on the device by a patch kernel on the work stream (in stream order before any later step), and once that ran the
// empty slabs leave the tier. Slab thread only (CUDA calls, never while holding mu). Returns the experts evicted
int Worker::dt_idle_evict() {
    DiskTier* d = dt_;
    int n = 0, np = 0;
    {
        qe_drv::Reg g(&d->stop, 20, 2000);
        if (!g.ok()) return 0;
        if (cudaStreamSynchronize(st_) != cudaSuccess || cudaStreamSynchronize(ec_cs_) != cudaSuccess) { cudaGetLastError(); return 0; }
        {
            std::lock_guard<std::recursive_mutex> l(d->mu);
            dt_reap(d);
            if (*(volatile unsigned*)&d->hf[0] != *(volatile unsigned*)&d->hf[1]) return 0;  // (a gate waits: a step runs after all)
            const unsigned stamp = ++d->stamp ? d->stamp : ++d->stamp;  // (protects nothing: no gate is being served)
            qe_disktier::Patches p;
            p.buf = d->ipatch_h;
            p.cap = kDtMaxPatch;
            bool ok = true;
            n = qe_disktier::idle_evict(d->tier, d->cm, stamp, reinterpret_cast<uint64_t*>(ec_tab_h_), p,
                                        [d](int ci, int s) { return (uint64_t)dt_grp_d(d, ci, s); }, &ok);
            CHECK(ok, "flash: disk tier: idle eviction patch buffer full");
            np = p.n;
            bool left = false;
            for (int s = 0; s < d->tier.slots() && !left; s++) left = d->tier.retiring(s) && d->tier.state(s) != qe_disktier::RamTier::kFree;
            d->hf[2] = left ? 1u : 0u;
        }
        if (np) {
            k_dt_patch<<<(np + 255) / 256, 256, 0, st_>>>(d->ipatch_d, np, ec_tab_d_);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st_) != cudaSuccess) {
                cudaGetLastError();
                CHECK(false, "flash: disk tier: the idle eviction's table patch failed");
            }
        }
    }
    if (n) {
        d->n_evict += n;
        d->n_idle_evict += n;
        std::lock_guard<std::recursive_mutex> l(d->mu);
        dt_release_empty(d);
    }
    return n;
}

// the slab thread: slabs back to the host (unregister + free) and new ones (growth), each inside an idle gap of the driver gate
// (drv_gate.h: never next to a step's launches in the server; cudaHostRegister / Unregister wait for the device); retiring
// experts out while no step runs (dt_idle_evict)
void Worker::dt_slabber() {
    DiskTier* d = dt_;
    const double sb = (double)d->per_slab * d->eb;
    using clk = std::chrono::steady_clock;
    while (true) {
        int grow;
        std::vector<DiskTier::Slab> fr;
        {
            std::unique_lock<std::mutex> l(d->smu);
            d->scv.wait_for(l, std::chrono::milliseconds(250), [&] { return d->stop.load() || d->grow_req > 0 || !d->to_free.empty(); });
            if (d->stop.load()) return;
            grow = d->grow_req;
            d->grow_req = 0;
            fr = d->to_free;  // (kept in to_free, counted as leaving, until freed)
        }
        // idle: retiring residents and no gate for 300 ms (a running step's gates evict them on their own)
        bool retiring_res = false;
        {
            std::lock_guard<std::recursive_mutex> l(d->mu);
            for (int s = 0; s < d->tier.slots() && !retiring_res; s++)
                retiring_res = d->tier.retiring(s) && d->tier.state(s) == qe_disktier::RamTier::kRes;
        }
        const long long now_ns = (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
        if (retiring_res && fr.empty() && now_ns - d->last_gate_ns.load() > 300000000LL) {
            if (dt_idle_evict() > 0) continue;  // (the released slabs are in to_free now)
        }
        for (auto& sl : fr) {
            {
                qe_drv::Reg g(&d->stop, 20, 2000);
                if (!g.ok()) return;  // (shutdown)
                (void)cudaHostUnregister(sl.h);
                cudaGetLastError();
            }
            free(sl.h);
            d->freed_b += (long long)sb;
            dt_host_b_ -= (size_t)sb;
            std::lock_guard<std::mutex> l(d->smu);
            d->to_free.erase(d->to_free.begin());
        }
        if (!fr.empty()) {
            int slots;
            {
                std::lock_guard<std::recursive_mutex> l(d->mu);
                slots = d->tier.slots();
            }
            fprintf(stderr, "[flash] GPU%d disk tier: %.2f GB of RAM-tier slabs given back to the host (tier %.2f GB, MemAvailable %.2f GB)\n",
                    dev_, fr.size() * sb / 1e9, slots * (double)d->eb / 1e9, qe_hostmem::available(true) / 1e9);
        }
        if (grow > 0) {
            bool ok;
            {
                qe_drv::Reg g(&d->stop, 20, 2000);
                if (!g.ok()) return;
                ok = dt_grow(d, false);
            }
            if (ok) {
                d->n_grow++;
                dt_host_b_ += (size_t)sb;
                int slots;
                {
                    std::lock_guard<std::recursive_mutex> l(d->mu);
                    slots = d->tier.slots();
                }
                fprintf(stderr, "[flash] GPU%d disk tier: host memory back (MemAvailable %.2f GB): RAM tier %.2f GB (+1 slab)\n", dev_,
                        qe_hostmem::available(true) / 1e9, slots * (double)d->eb / 1e9);
            }
        }
    }
}

// the service thread: polls the gate flag (spins while requests come, then sleeps 50 us / 1 ms, as the n-gram thread), and
// every 250 ms the pressure watch
void Worker::dt_service() {
    DiskTier* d = dt_;
    using clk = std::chrono::steady_clock;
    unsigned last = 0, spins = 0;
    auto busy = clk::now();
    static const int spin_ms = env_int("FLASH_DISK_SPIN_MS", 50);
    while (!d->stop.load(std::memory_order_relaxed)) {
        if (d->hh) {  // [disk-tier-r4] a lookahead record: queued at once (its reads run next to the gate's)
            const unsigned h2 = *(volatile unsigned*)&d->hh[0];
            if (h2 != d->hint_last) {
                __sync_synchronize();
                // ([disk-tier-r45fix] review L2) every record posted since the last one taken, oldest first (those the ring
                // overwrote already counted as skipped)
                const unsigned nnew = h2 - d->hint_last;
                const unsigned first = nnew > (unsigned)kDtHintRing ? h2 - (unsigned)kDtHintRing + 1u : d->hint_last + 1u;
                if (nnew > (unsigned)kDtHintRing) d->h_skip += (long long)(nnew - (unsigned)kDtHintRing);
                for (unsigned q = first; q != h2 + 1u; q++) dt_hint_take(q);
                d->hint_last = h2;
                busy = clk::now();
                spins = 0;
            }
        }
        if (d->sf) {  // [disk-tier-r5] a staging request (dst_ waits)
            const unsigned t2 = *(volatile unsigned*)&d->sf[0];
            if (t2 != d->stage_last && !d->stg.state) {
                __sync_synchronize();
                dt_stage_serve(t2);
                d->stage_last = t2;
                busy = clk::now();
                spins = 0;
            }
            if (d->stg.state) dt_stage_poll(), busy = clk::now();  // (rate-limited inside: review L6)
        }
        const unsigned s2 = *(volatile unsigned*)&d->hf[0];
        if (s2 != last) {
            __sync_synchronize();
            dt_serve(s2);
            last = s2;
            busy = clk::now();
            spins = 0;
            continue;
        }
        const double now = std::chrono::duration<double>(clk::now().time_since_epoch()).count();
        if (now - d->last_mon >= 0.25) {
            d->last_mon = now;
            dt_pressure(now);
        }
        if (++spins < 1024) { __builtin_ia32_pause(); continue; }
        spins = 0;
        if (spin_ms >= 0 && clk::now() - busy >= std::chrono::milliseconds(spin_ms))
            std::this_thread::sleep_for(clk::now() - busy < std::chrono::seconds(1) ? std::chrono::microseconds(50) : std::chrono::microseconds(1000));
    }
}

// the gate after a layer's job list (decode: MoeJob, prefill: PfJob)
void Worker::dt_gate(Layer& L, void* jobs, int stride, bool pf, int m) {
    if (!dt_ || !dt_->hf || !L.ncold || &L == &mtp_) return;
    k_dt_gate<<<1, 256, 0, st_>>>((char*)jobs, stride, njobs_, dt_->dg, L.coff, pf ? 1 : 0, ec_tab_d_, (int)(&L - L_.data()), m);
    KCHK("k_dt_gate");
}

// [disk-tier-r5b] exact staging (see k_dt_xplan): after the layer's prefill gate, on st_. The ring's own part always, its extension
// while this batch holds it (pfs_full_: a big batch took the expert cache's slots in it)
void Worker::dt_xstage(Layer& L, int m) {
    if (!xs_now_ || !dt_ || !dt_->xstage || !L.ncold || &L == &mtp_) return;
    DiskTier* d = dt_;
    // ([disk-tier-r5bfix] review N2: the copy list holds kDtMaxCold entries; ring positions past it stay zero-copy, exact)
    const int n0 = std::min(2 * pfs_cap0_, (int)kDtMaxCold);
    const int nx = pfs_full_ && pfs_ext_ ? std::min(2 * (pfs_cap_ - pfs_cap0_), (int)kDtMaxCold - n0) : 0;
    k_dt_xplan<<<1, NE, 0, st_>>>(m, L.gmap, ctab(L), L.ndev, gsel_, pfjobs_, pfs_ring_, n0, pfs_ext_, nx, d->xs_cp, d->xs_n, d->xs_stat,
                                  moe_first_part_ ? 1 : 0, d->xs_pos, d->xs_tot);
    KCHK("k_dt_xplan");
    k_dt_xcopy<<<d->xs_cb, 256, 0, st_>>>(d->xs_cp, d->xs_n);
    KCHK("k_dt_xcopy");
}
bool Worker::dt_xstage_now(int n) const { return dt_ && dt_->xstage && pfs_ring_ && !pfs_now_ && n >= dt_->xs_min_rows; }
// [disk-tier-r5b] alloc_state runs before the expert budget and dt_decide: the disk tier is likely on when this is one small card
// alone and the host plan's RAM tier is smaller than all routed experts (or FLASH_DISK_TIER=1). Then the prefill batches are big
// (FLASH_DISK_PFB rows, default 8192, own memory lent to the expert cache between big batches): one disk pass per 8K prompt instead
// of one per 4,096-row batch. load_deferred_groups restores the usual rows when the tier ends up off
bool Worker::dt_pf_candidate() const {
#ifndef QE_Q35
    return false;
#else
    const int mode = env_set("FLASH_DISK_TIER") ? env_int("FLASH_DISK_TIER", -1) : -1;
    // ([q4-two-small-r3] also two small cards in plain TP2: both ranks decide alike, the batch rows must agree)
    // ([disk-tier-r5bfix] review L3: dt_decide's layout rule (tier_shape), and deferred expert loading: without it the budget and
    // dt_decide never run)
    const int shape = qe_disktier::tier_shape(p_.ngpu, p_.pp(), views(), card_workers_, cp_on(), arena_.empty());
    if (!qe_disktier::pf_candidate_ok(shape, arena_.empty(), g_small_card(), ec_defer_, env_int("FLASH_DISK_PFB", 8192))) return false;
    return qe_disktier::one_pass_likely(disk_tier_config().plan_tier, (double)LAYERS * NE * NGRP * (double)GRP_BYTES,
                                        (double)NGRP * (double)GRP_BYTES, mode);
#endif
}

// [disk-tier-r5bfix] (review H1 / M1 / M2 / L2) after dt_decide (which saw the budget of the usual batch: M1): the tier on, the big
// batch's reserved rows are backed, as many whole chunks as fit what is free above the margin (avail; FLASH_DISK_PFB larger than the
// card is capped with a line, never a failed load: M2); the tier off, nothing was backed and the usual batch stays: pfbn_,
// pfbn_mid_, the slot extension, the per-row workspace and the expert budget are the default's (H1, L2). Two cards: the ranks meet
// twice (the rows they can back, the rows they did), so both run the same batches. Returns the bytes backed now (the caller takes
// them out of the resident groups)
static qe_disktier::RankMeet& dt_pfb_meet() {
    static qe_disktier::RankMeet m;
    return m;
}
// [q4-two-small-r3fix] (review L3) the load's retry gate (both ranks there, none inside a meeting): a meeting left marked "timed out"
// by the failed attempt starts clean
void Worker::dt_meets_reset() {
    dt_meet().reset();
    dt_probe_meet().reset();
    dt_pfb_meet().reset();
}
long long Worker::dt_pf_settle(long long avail, long long keep_b) {
#ifndef QE_Q35
    (void)avail;
    (void)keep_b;
    return 0;
#else
    // (two cards: every rank of dt_decide's meeting meets here too, also one without the reserved batch (it posts no limit), so a
    // pair whose ranks chose differently at alloc_state never waits for a rank that does not come)
    const bool tp = qe_disktier::tier_shape(p_.ngpu, p_.pp(), views(), card_workers_, cp_on(), arena_.empty()) == 2;
    if (!dpf_back_ && !tp) return 0;
    const int base = dpf_back_, want = pfbn_;
    auto meet_min = [&](int r) {  // (two cards: the smaller of the ranks' rows; a failed meet: the usual batch)
        if (!tp) return r;
        const qe_disktier::RankMeet::R m = dt_pfb_meet().meet(p_.ngpu, p_.rank, (double)r, [] { return g_small_abort().load(); }, 600.0);
        if (!m.ok) {
            if (m.aborted && load_oom_throw_on()) throw QeLoadAbort();
            return base;
        }
        return std::max(base, (int)std::min<double>(m.min, (double)INT_MAX));
    };
    if (!dpf_back_) {  // (a rank without the reserved batch: its rows stay as they are)
        (void)meet_min(INT_MAX);
        (void)meet_min(INT_MAX);
        return 0;
    }
    int rows = base;
    // ([q4-two-small-r3fix] review M4: a card that holds all its groups backs the big batch only from what is free above them: a group
    // it gave up for the batch would live only in the group file, and it keeps no RAM tier)
    const long long room = dt_ && dt_->no_cold ? avail - keep_b : avail;
    if (dt_)
        rows = qe_disktier::big_rows(base, want, PFM, (double)std::max(0LL, room), [&](int r) { return (double)bt_lazy_bytes(r); });
    const int cap = rows;
    rows = meet_min(rows);
    const size_t f0 = free_bytes();
    if (rows > base && !bt_lazy_map(rows)) {
        fprintf(stderr, "[flash] GPU%d disk tier: the big prefill batch's %.0f MB could not be backed (out of device memory): batches of "
                "%d rows\n", dev_, bt_lazy_bytes(rows) / 1048576.0, base);
        rows = base;
    }
    rows = meet_min(rows);
    const long long took = (long long)f0 - (long long)free_bytes();
    pfbn_ = pfbn_mid_ = rows;
    pfact_bytes_ = (size_t)rows * (TOPK + 1) * NGRP * GRP * 2;
    if (moe_slots2_) {
        int c = 0;
        moe_slot_rows2_ = moe_slot_need(rows, &c);
        moe_slot_rows2c_ = c;
    }
    if (!dt_)
        fprintf(stderr, "[flash] GPU%d disk tier off: prefill batches of %d rows (the reserved %d-row batch was never backed)\n", dev_, rows, want);
    else if (rows < want)
        fprintf(stderr, "[flash] GPU%d disk tier on: prefill batches of %d rows, not %d (FLASH_DISK_PFB): the bigger batch's buffers need "
                "%.0f MB, %.0f MB free above the margin%s\n", dev_, rows, want, bt_lazy_bytes(want) / 1048576.0 + std::max(0LL, took) / 1048576.0,
                std::max(0LL, avail) / 1048576.0, cap > rows ? " (the other card or the backing allowed less)" : "");
    else
        fprintf(stderr, "[flash] GPU%d disk tier on: prefill batches of %d rows (one disk pass per prompt; %.0f MB backed)\n", dev_, rows,
                std::max(0LL, took) / 1048576.0);
    dpf_back_ = 0;
    return std::max(0LL, took);
#endif
}

// FLASH_GSUM with the disk tier (review L4): host checksum of cold group k of layer li, read from the group file
unsigned long long Worker::dt_group_csum(int li, int k) {
    DiskTier* d = dt_;
    const int fd = d->fdb >= 0 ? d->fdb : d->fd;
    char* buf = nullptr;
    CHECK(posix_memalign((void**)&buf, 4096, GRP_BYTES) == 0, "disk tier: %s", "out of host memory");
    const bool ok = pread(fd, buf, GRP_BYTES, (off_t)qe_disktier::grp_offset(d->hdr, li, k / NGRP, k % NGRP)) == (ssize_t)GRP_BYTES;
    const unsigned long long h = ok ? host_csum(buf, GRP_BYTES) : 0ull;
    free(buf);
    return h;
}

// a normal stop (review M6: qe_destroy, flash_run's exit): the work streams drained (no gate waits for the service thread),
// then the threads, the slabs, the mapped blocks and the descriptors go
// [disk-tier-r45fix] (review N4) the staging copy stream too (a k_dt_stage_wait must not spin on a freed block); (review L3) the
// n-gram staging thread stops here as well (with or without the disk tier), after the streams are drained
void Worker::dt_stop() {
    if (!dt_ && !ng_thr_.t.joinable()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (st_) (void)cudaStreamSynchronize(st_);
    if (ec_cs_) (void)cudaStreamSynchronize(ec_cs_);
    if (dst_) (void)cudaStreamSynchronize(dst_);
    cudaGetLastError();
    ngram_stop();
    if (dt_) dt_release();
}

void Worker::dt_release() {
    DiskTier* d = dt_;
    if (!d) return;
    d->stop = true;
    d->scv.notify_all();
    {
        std::lock_guard<std::recursive_mutex> l(d->mu);  // ([disk-tier-r4] readers wake under the lock: none misses the stop)
        d->hcv.notify_all();
    }
    for (auto& t : d->hthr)
        if (t.joinable()) t.join();
    if (d->svc.joinable()) d->svc.join();
    if (d->slab.joinable()) d->slab.join();
    for (auto& sl : d->to_free) { (void)cudaHostUnregister(sl.h); free(sl.h); }
    d->pool.reset();
    for (int i = 0; i < d->nslabs; i++) { (void)cudaHostUnregister(d->slabs[i].h); free(d->slabs[i].h); }
    cudaGetLastError();
    if (d->hf) (void)cudaFreeHost(d->hf);
    if (d->poison_h) (void)cudaFreeHost(d->poison_h);
    if (d->ipatch_h) (void)cudaFreeHost(d->ipatch_h);
    if (d->hh) (void)cudaFreeHost(d->hh);
    if (d->sf) (void)cudaFreeHost(d->sf);
    if (d->spatch_h) (void)cudaFreeHost(d->spatch_h);
    if (d->pfrec) (void)cudaFreeHost(d->pfrec);
    if (d->pfbits) (void)cudaFree(d->pfbits);
    if (d->la) (void)cudaFree(d->la);
    if (d->xs_cp) (void)cudaFree(d->xs_cp);  // [disk-tier-r5b]
    if (d->xs_n) (void)cudaFree(d->xs_n);
    if (d->xs_pos) (void)cudaFree(d->xs_pos);
    if (d->xs_tot) (void)cudaFree(d->xs_tot);
    if (d->xs_stat_h) (void)cudaFreeHost(d->xs_stat_h);
    if (dt_wb_) { (void)cudaFreeHost(dt_wb_); dt_wb_ = dt_wbd_ = nullptr; }
    cudaGetLastError();
    if (d->fd >= 0) ::close(d->fd);
    if (d->fdb >= 0) ::close(d->fdb);
    if (d->sess && p_.ngpu == 2 && p_.rank >= 0 && p_.rank < 2) g_dt_short[p_.rank].store(0.0);  // ([q4-two-small-r3fix] review L4)
    if (!d->tmp.empty()) ::unlink(d->tmp.c_str());  // (a load that failed while writing: no temp file left, review L1)
    dt_unlock(d);
    if (DtSess* s = d->sess) {  // [q4-two-small-r3] the last rank out: an unfinished temp file, the lock, the shared descriptor
        std::lock_guard<std::mutex> g(g_dt_sess_mu);
        bool last;
        {
            std::lock_guard<std::mutex> g2(s->mu);
            last = s->st.leave();
        }
        if (last) {
            if (!s->tmp.empty()) ::unlink(s->tmp.c_str());
            if (s->lockfd >= 0) {
                (void)flock(s->lockfd, LOCK_UN);
                ::close(s->lockfd);
            }
            if (s->fd >= 0) ::close(s->fd);
            if (g_dt_sess == s) g_dt_sess = nullptr;
            delete s;
        }
        d->sess = nullptr;
    }
    delete d;
    dt_ = nullptr;
    dt_host_b_ = 0;
}

void Worker::expert_tiers(long long& vram, long long& host, long long* disk) const {
    long long mine = 0;
    for (int k = 0; k < NE * NGRP && k < (int)p_.gcard.size(); k++) mine += p_.gcard[k] == p_.rank;
    long long cold = 0;
    auto add = [&](const Layer& L) {
        if (!L.here || !L.gmap || !L.csrc.empty()) return;
        vram += mine - L.ncold;
        cold += L.ncold;
    };
    for (const Layer& L : L_) add(L);
    add(mtp_);
    if (!dt_) { host += cold; return; }
    long long r = 0;
    {
        std::lock_guard<std::recursive_mutex> l(dt_->mu);
        for (int ci = 0; ci < (int)dt_->cm.ci_key.size(); ci++) {
            const int s = dt_->tier.slot_of(dt_->cm.ci_key[ci]);
            r += s >= 0 && dt_->tier.state(s) == qe_disktier::RamTier::kRes;
        }
    }
    host += r;
    if (disk) *disk += cold - r;
}

std::string Worker::dt_summary() const {
    const DiskTier* d = dt_;
    if (!d) return "";
    char b[768];
    const long long g = d->n_gate.load(), gm = d->n_gate_miss.load();
    snprintf(b, sizeof b, "disk tier GPU%d: %lld gates (%lld with misses, service mean %.0f us max %lld us), %lld experts read for decode + %lld "
             "for prefill (%.2f GB read incl. the seed, %lld retried buffered, %lld failed, %lld first reads checksummed), %lld evicted (%lld "
             "while idle), %lld unserved, %lld copies skipped at the pin cap, tier %.2f GB (%d experts), %lld shrinks / %lld growths",
             d->dev, g, gm, g ? (double)d->us_sum.load() / g : 0.0, d->us_max.load(), d->n_exp.load(), d->n_exp_pf.load(),
             d->pool ? d->pool->bytes.load() / 1e9 : 0.0, d->pool ? d->pool->retried.load() : 0LL, d->pool ? d->pool->failed.load() : 0LL,
             d->n_checked.load(), d->n_evict.load(), d->n_idle_evict.load(), d->n_unserved.load(), d->n_pin_skip.load(),
             d->tier.slots() * (double)d->eb / 1e9, d->tier.slots(), d->n_shrink.load(), d->n_grow.load());
    std::string r = b;
    // [disk-tier-r4 / r5] the reads ahead: named = absent experts the lookahead (prefill: the next layer) named; read; used at a
    // gate after the read finished / while it ran; taken over by the gate before it started; dropped; no free slot; failed;
    // wasted = read and not used by a gate (yet)
    for (int k = 0; k < 2; k++) {
        if (k == 0 && !d->hint_on) continue;
        if (k == 1 && !d->pf_ahead) continue;
        const long long rd = d->h_read[k].load(), used = d->h_hit[k].load() + d->h_wait[k].load();
        snprintf(b, sizeof b, "; %s: %lld %snamed, %lld queued, %lld read (%.2f GB), %lld used at a gate (%lld read before it, %lld waited for, "
                 "%.0f ms waiting), %lld taken over by the gate, %lld dropped, %lld no free slot, %lld failed, wasted %lld (%.0f %% of the reads)",
                 k ? "prefill ahead" : "lookahead (top " , d->h_named[k].load(), k ? "" : (std::to_string(d->hint_k) + " per row) ").c_str(),
                 d->h_queued[k].load(), rd, rd * (double)d->eb / 1e9, used, d->h_hit[k].load(), d->h_wait[k].load(), d->h_wait_us[k].load() / 1e3,
                 d->h_stolen[k].load(), d->h_drop[k].load(), d->h_nofree[k].load(), d->h_fail[k].load(), rd - used,
                 rd ? 100.0 * (double)(rd - used) / (double)rd : 0.0);
        r += b;
        if (k == 0) {
            snprintf(b, sizeof b, " (%lld posts, %lld late)", d->h_posts.load(), d->h_late.load());
            r += b;
        }
    }
    if (d->hint_on && d->h_skip.load()) {
        snprintf(b, sizeof b, " (%lld records overwritten before they were taken)", d->h_skip.load());
        r += b;
    }
    if (d->stage_on) {
        snprintf(b, sizeof b, "; prefill prediction (top %d per row, >= %d rows): %lld planned groups not predicted (not staged), %lld requests without "
                 "one, %lld experts not staged for want of a slot", d->pf_k, d->pf_min, d->st_skip.load(), d->st_nopred.load(), d->st_nostage.load());
        r += b;
        const long long q = d->st_req.load();
        snprintf(b, sizeof b, "; staging ring: %lld layer requests, %lld groups staged from RAM, %lld experts read at the request + %lld queued ahead, "
                 "service mean %.0f us (%.0f ms waiting for ahead reads), %lld unpublished evicted, %lld failed, %lld published experts made absent before batches",
                 q, d->st_grp.load(), d->st_read.load(), d->st_ahead.load(), q ? (double)d->st_us.load() / q : 0.0, d->st_wait_us.load() / 1e3,
                 d->st_evict.load(), d->st_fail.load(), d->st_unpub.load());
        r += b;
    }
    if (d->xstage) {  // [disk-tier-r5b]
        const volatile unsigned long long* x = d->xs_stat_h;
        // ([disk-tier-r5bfix] review N3: a batch that does not hold the extension stages into the own part only)
        snprintf(b, sizeof b, "; exact staging: %llu groups (%.2f GB) in %llu layer passes, %llu over the ring (zero-copy; %d groups, "
                 "%d without the extension)", x[0], x[0] * (double)d->gb / 1e9, x[2], x[1], 2 * pfs_cap_, 2 * pfs_cap0_);
        r += b;
    }
    return r;
}
