// Flash-Next / Qwen4 kernels: P2P exchanges (QSA partials, row all-gather, staged transfers). Lines 1990-2442 of flash_kernels.cuh before the R4 split.
// Holds: Xchg, QPC / qbeg / qown, RowAg + k_row_ag*, AckP / FlagP + k_rag_* / k_xs_*, k_xpull, k_xsend*, k_qsa_comb2*.
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_qsa.cuh; not a standalone header.
// P2P exchange of the partial attention: every card sends each peer the rows of that peer's 8 q heads
// ([MAXM][8][HD + 2]) into the peer's receive buffer [2 slots][ngpu senders][MAXM][8][HD + 2], then raises
// the peer's flag[sender] = s (release, system scope). One block per peer.
struct Xchg {
    float* recv[kXchgRanks];       // receive buffer of every rank (device pointers, peer access)
    unsigned* flags[kXchgRanks];   // [ngpu senders] flag words of every rank
    unsigned* seq;        // local exchange counter
    unsigned* done;       // local arrival counter of k_qsa_comb2 blocks
    unsigned* scnt;       // local per-peer arrival counters of the sending blocks
};
constexpr int XROWS = PFM;  // rows of the exchange buffers (a whole prefill chunk)
// slots of the QSA exchange receive ring (q / partials / indexer); the slot index is s & (XSLOT - 1). 2 slots are
// enough: the consumer accepts flag >= s, and the per-layer all-reduce keeps the cards within one exchange of each
// other. (prefill-r4 tried 4 slots and a consumer -> sender credit handshake while hunting the 2-GPU garbage: no
// effect, the cause was a load-time copy race; bench/patches/qfn_r4_garbage_hunt_full.patch)
constexpr int XSLOT = 2;
// per-row floats of a receive slot: the QSA q heads of one card (3 cards: 8, 2 cards: 12) x (HD + 2) partial records;
// the q exchange uses qper (x HD). Allocations: the plan's value (3 cards: the former constant 8 x (HD + 2))
#ifdef QE_Q35
// [q35-tp3] uneven q-head split (16 heads on 3 cards: 5 / 5 / 6, the extra heads on the last ranks so that a slot read of
// QPC heads from any rank's first head stays inside the NQ heads). QPC = the exchange slot's capacity (heads per rank,
// rounded up); qbeg / qown = the rank's first head / a head's owner. Even splits: the same values as below.
__host__ __device__ __forceinline__ int QPC(const Plan& p) { return (NQ + p.ngpu - 1) / p.ngpu; }
__host__ __device__ __forceinline__ int qbeg(const Plan& p, int r) {
    const int b = NQ / p.ngpu, x = NQ % p.ngpu;
    return r * b + (r > p.ngpu - x ? r - (p.ngpu - x) : 0);
}
__host__ __device__ __forceinline__ int qown(const Plan& p, int h) {
    int r = 0;
    while (r + 1 < p.ngpu && qbeg(p, r + 1) <= h) r++;
    return r;
}
#else
__host__ __device__ __forceinline__ int QPC(const Plan& p) { return NQ / p.ngpu; }
__host__ __device__ __forceinline__ int qbeg(const Plan& p, int r) { return r * QPC(p); }
__host__ __device__ __forceinline__ int qown(const Plan& p, int h) { return h / QPC(p); }
#endif
__host__ __device__ __forceinline__ int xper(const Plan& p) { return QPC(p) * (HD + 2); }
__host__ __device__ __forceinline__ int qper(const Plan& p) { return QPC(p) * HD; }
// grid (peers, blocks per peer): the last block of a peer raises its flag
__device__ __forceinline__ void xsend_done(const Xchg& xc, int peer, unsigned s, const Plan& p) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(xc.scnt + peer, 1u) == gridDim.y - 1) {
            xc.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(xc.flags[peer] + p.rank, s);
        }
    }
}
// Row all-gather of the sequence-parallel HC prefill: every card copies its own rows [r0, r1) of up to 3 arrays
// (x bf16, xh fp16, or the residual R) into the same rows of every peer's array (P2P stores), then raises the peer's
// flag[sender] = s; k_row_ag_wait waits for the flags of all peers and advances the local counter.
struct RowAg {
    char* dst[3][kXchgRanks];      // [array][rank] base pointers (device, peer access)
    int rowb[3];          // bytes per row (multiple of 16; 0: array unused)
    unsigned* flags[kXchgRanks];   // [rank] flag words [ngpu senders]
    unsigned* seq;        // local counter
    unsigned* scnt;       // local per-peer block counters [push kXchgRanks | pull kXchgRanks]
    unsigned* acks[kXchgRanks];    // pull mode: [rank] ack words [ngpu readers] (a reader is done with the owner's rows)
    int rr[2 * kXchgRanks];        // pull mode: rows [rr[2g], rr[2g + 1]) of rank g
    unsigned pm;          // Comm::pullm (bit 4 i + j: rank i reads rank j's rows)
};
// Pull variant of k_row_ag (prefill-r4): SM stores into the peers' memory stall this card's memory system for the
// kernels next to them (tools/mb/mb_gdn.cu), loads of the same bytes from the peer barely. Per directed pair (a.pm bit
// 4 i + j: rank i reads rank j's rows, Comm::pullm): k_row_ag_mix stores this card's rows into the pushed peers' arrays
// (+ their flag after the rows) and raises the "rows ready" flag of the pulling peers; k_row_ag_pull (block x = peer
// slot) waits for a pulled peer's flag, copies its rows into the local arrays (P2P loads) and acks in the peer's
// memory; k_row_ag_fin waits for the pushed peers' rows and for the acks of the peers that read this card's rows (the
// MoE quantizes them in place next), then advances the sequence.
static_assert(kMaxTp <= 4, "RowAg::pm / Comm::pullm hold 4 bits per reader");
__device__ __forceinline__ bool ag_pull(unsigned pm, int reader, int owner) { return (pm >> (4 * reader + owner)) & 1u; }
__global__ void k_row_ag_mix(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    if (ag_pull(a.pm, peer, rank)) {
        if (blockIdx.y == 0 && threadIdx.x == 0) { __threadfence_system(); qe_st_release_sys(a.flags[peer] + rank, s); }
        return;
    }
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_pull(RowAg a, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (!ag_pull(a.pm, rank, peer)) return;
    const unsigned s = *a.seq + 1;
    if (threadIdx.x == 0)
        for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + peer) - s) < 0; it++) {
            qe_wsleep(20);
            QE_WD_POLL(ws_, kWdRowAg, peer, s, qe_ld_acquire_sys(a.flags[rank] + peer));
            if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG pull wait for %d: seq %u\n", rank, peer, s);
        }
    __syncthreads();
    const int r0 = a.rr[2 * peer], r1 = a.rr[2 * peer + 1];
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
        const size_t st = (size_t)gridDim.y * blockDim.x;
        for (; i + st < n16; i += 2 * st) {  // two loads in flight per thread
            const uint4 v0 = __ldcv(src + i), v1 = __ldcv(src + i + st);
            dst[i] = v0;
            dst[i + st] = v1;
        }
        if (i < n16) dst[i] = __ldcv(src + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.scnt + kXchgRanks + peer, 1u) == gridDim.y - 1) {
            a.scnt[kXchgRanks + peer] = 0u;
            qe_st_release_sys(a.acks[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_fin(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        if (!ag_pull(a.pm, rank, g))  // g pushed its rows: its flag lands after them
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG wait for %d: seq %u\n", rank, g, s);
            }
        if (ag_pull(a.pm, g, rank))  // g reads this card's rows: wait until it is done
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.acks[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.acks[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG ack wait for %d: seq %u\n", rank, g, s);
            }
    }
    __threadfence_system();
    *a.seq = s;
}
__global__ void k_row_ag(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
// x (bf16) of gathered rows from their fp16 copy: only xh crosses the links (5 KB per row, as the all-reduce's sums);
// every card converts all rows of the chunk, own ones included, so all cards hold the same x
__global__ void k_xh_to_x(const __half* __restrict__ xh, bf16* __restrict__ x, size_t n2) { QE_IDLE_PROBE_SITE;
    // n2 = rows * H / 2; xh rows are in the XH column order (xh_pos) and scaled by 1 / kXhScale (clamped at kXhClamp)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += (size_t)gridDim.x * blockDim.x) {
        const size_t e = 2 * i, r = e / H;
        const int k = (int)(e % H);
        const __half* row = xh + r * H;
        const float a = __half2float(row[xh_pos(k)]) * kXhScale, b = __half2float(row[xh_pos(k + 1)]) * kXhScale;
        reinterpret_cast<bf162*>(x)[i] = __floats2bfloat162_rn(a, b);
    }
}
// copy-engine variant: the rows went by cudaMemcpyAsync (peer copies on the same stream, complete before this
// kernel starts); raise every peer's flag[rank] = s
__global__ void k_row_ag_flag(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(a.flags[g] + rank, s);
}
__global__ void k_row_ag_wait(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
            }
    __threadfence_system();
    *a.seq = s;
}
// ---- staged prefill transfers (comm_select_path: FLASH_COMM=ce / host, or auto on slow SM stores)
// host-staged row all-gather: the sender waits until every peer has copied its previous rows out of its pinned staging
// rows (ack words, raised after the peer's H2D), so the staging rows can be reused
struct AckP {
    unsigned* w[kXchgRanks];  // [rank] the ack words [ngpu senders] of every card for this channel
};
__global__ void k_rag_ackwait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(mine + g) - s) < 0; it++) {
                qe_wsleep(64);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[flash] stall: rank %d row-AG ack wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(mine + g));
            }
}
__global__ void k_rag_ack(AckP a, const unsigned* seq, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(a.w[g] + rank, s);
}
// staged QSA exchange: the send kernel wrote into the local outbox, the copies follow; raise the receivers' flags with
// the exchange's sequence number (flags: [rank] the flag words [ngpu senders] of every card)
struct FlagP {
    unsigned* f[kXchgRanks];
};
// (add: 1 = the exchange counter's next value; 0 = seq points at a precomputed flag value, the pipelined partials)
__global__ void k_xs_flag(FlagP p, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(p.f[g] + rank, s);
}
// host-staged exchange: the peers' rows are in the receive slot (H2D before this kernel): raise this card's own flag
// words of every sender, which the consumer kernel waits for
// copy-engine staged transfers: the transfer's flag value (*seq + 1) into a local word, which the stream's copies then
// write into the peers' flag words after the rows
__global__ void k_seq_word(unsigned* w, const unsigned* seq, int ahead = 0) { QE_IDLE_PROBE_SITE; *w = *seq + 1 + ahead; }
__global__ void k_xs_local(unsigned* mine, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(mine + g, s);
}
// wait for the peers' flags of the exchange (host words), without advancing the counter (the consumer kernel does)
__global__ void k_xs_wait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(mine + g) - s) < 0; it++) {
                qe_wsleep(64);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[flash] stall: rank %d staged exchange wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(mine + g));
            }
    __threadfence_system();
}
// no peer access, direct (unstaged) exchanges (decode / verify rows): the peers' rows landed in this card's host-mapped
// receive slot (their SM stores + flags). One pass copies them into the device slot of the same layout and raises the
// device flag words, so the consumer kernels (k_qsa_dec in every split block, k_qsa_comb2 / comb16) poll and read device
// memory instead of issuing small PCIe reads per block (decode k_qsa_dec 27.9 -> 211.5 us per call without P2P).
// grid (ngpu - 1 owners, blocks per owner); bytes: the exchange's rows of one owner (multiple of 8)
__global__ void k_xpull(const float* __restrict__ hrecv, float* __restrict__ drecv, const unsigned* __restrict__ hflags,
                        unsigned* dflags, const unsigned* seq, unsigned* cnt, int rank, int ngpu, size_t per_owner, int bytes) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    const int owner = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *seq + 1;
        for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(hflags + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(hflags + owner)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const size_t off = ((size_t)(s & (XSLOT - 1)) * ngpu + owner) * per_owner;
    const uint2* src = reinterpret_cast<const uint2*>(hrecv + off);
    uint2* dst = reinterpret_cast<uint2*>(drecv + off);
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < bytes / 8; i += gridDim.y * blockDim.x) dst[i] = __ldcv(src + i);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(cnt + owner, 1u) == gridDim.y - 1) {
            cnt[owner] = 0u;
            __threadfence();
            qe_st_release_sys(dflags + owner, s);
        }
    }
}
// receive slots of the QSA exchanges by an even counter at the start of a prefill batch: the host then knows the slot
// parity of every staged exchange of the batch (its copies are addressed on the host, also in a replayed graph)
// staged batches: align the exchange counters to a multiple of XSLOT, so exchange k of the batch (host counter k = 1,
// 2, ...) uses slot k & (XSLOT - 1), the slot the consumers read (s & (XSLOT - 1), s = seq + 1); was parity (2 slots)
__global__ void k_xpar_align(unsigned* a, unsigned* b) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *a += (XSLOT - *a % XSLOT) % XSLOT;
        *b += (XSLOT - *b % XSLOT) % XSLOT;
    }
}
__global__ void k_xsend(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * xper(p) / 2; idx += gridDim.y * blockDim.x) {
        const int t = idx / (xper(p) / 2), r = idx % (xper(p) / 2);
        reinterpret_cast<float2*>(dst)[idx] = reinterpret_cast<const float2*>(part + ((size_t)t * NQ + h0) * (HD + 2))[r];
    }
    xsend_done(xc, peer, s, p);
}
// [q35-xll] decode partial exchange with the flag inside the data: k_xsend_ll stores each 3 floats of the row's partial
// records with the exchange number s as the 4th word (16-byte P2P stores are single transactions, as LL16), into the
// row's word area of the slot; no fence, no flag (st.release.sys / ld.acquire.sys flag: 2.08 us one way vs 0.90 us for a
// tagged word). k_qsa_comb2_ll polls only its record's words (s never repeats: slots alternate, stale words hold s - 2).
// Same values as k_xsend / k_qsa_comb2 (bit-identical).
// [q35-xll] partial word format, head-aligned: per (row, peer head) 86 words of 3 floats (the HD + 2 record) + s
constexpr int kPllHW = (HD + 2 + 2) / 3;  // 86
__device__ __forceinline__ int xll_words(const Plan& p) { return (xper(p) + 2) / 3; }
__global__ void k_xsend_ll(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p));
    const int h0 = qbeg(p, peer), qpc = QPC(p), nw = qpc * kPllHW;
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * nw; idx += gridDim.y * blockDim.x) {
        const int t = idx / nw, w = idx % nw, hl = w / kPllHW, wj = w % kPllHW;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        float f[3];
#pragma unroll
        for (int k = 0; k < 3; k++) f[k] = 3 * wj + k < HD + 2 ? src[3 * wj + k] : 0.f;
        const uint4 v = make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), xll_tag(s));
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}
__global__ void k_qsa_comb2_ll(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                               bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ float xs[HD];
    __shared__ float pr[kXchgRanks][HD + 2 + 6];  // the peers' records of this (head, row); [rank] (issue #157: was a literal 4)
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const unsigned s = *xc.seq + 1;
    {  // [qfn4-xll-epoch] the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
        const int nb = gridDim.x * gridDim.y, bi = blockIdx.y * gridDim.x + blockIdx.x, per = kXllRows * QPC(p) * kPllHW;
        for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
            const int g = i / per;
            if (g == p.rank) continue;
            uint4* o = reinterpret_cast<uint4*>(xc.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p));
            reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const uint4* src = reinterpret_cast<const uint4*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p)) +
                           ((size_t)t * QPC(p) + hl) * kPllHW;
        for (int w = d; w < kPllHW; w += blockDim.x) {
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + w) : "memory");
                QE_WD_POLL(ws_, kWdQsaX, g, s, v.w);
            } while (v.w != xll_tag(s));
            const float fv[3] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z)};
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int fi = 3 * w + k;
                if (fi < HD + 2) pr[g][fi] = fv[k];
            }
        }
    }
    __syncthreads();
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        M = fmaxf(M, g == p.rank ? __ldcg(o + HD) : o[HD]);
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const bool own = g == p.rank;
        const float* o = own ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        const float mg = own ? __ldcg(o + HD) : o[HD];
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * (own ? __ldcg(o + d) : o[d]);
        L += c * (own ? __ldcg(o + HD + 1) : o[HD + 1]);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// wait for the peers' partials, combine with the own one, * sigmoid(gate) -> bf16 input of o_proj
// rot (4-bit cache): the merged output is in the rotated space of V (kv4_fwht at the write); rotated back before the
// element-wise sigmoid gate (which does not commute with the rotation). Block-uniform (HD threads, no early exit)
__global__ void k_qsa_comb2(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                            bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        M = fmaxf(M, __ldcg(o + HD));
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        const float mg = __ldcg(o + HD);
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * __ldcg(o + d);
        L += c * __ldcg(o + HD + 1);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    // last block: the exchange is complete on this card
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
