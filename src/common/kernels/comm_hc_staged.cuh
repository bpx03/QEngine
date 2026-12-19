// Shared collectives (27B, Flash-Next / Qwen4, GLM): staged HC all-reduce, link emulation, probe. Lines 2410-2672 of comm.cu before the shared-kernels split.
// Holds: allreduce_hc_staged, comm_link_emul, allreduce_ownfin_ok, allgather_small, the comm_probe.cuh include.
// Piece of comm.cu, included there at file scope in the old order; not a standalone file.
// ---- staged HC all-reduce (c.xfer kXferCE / kXferHost): the rows move by copies, only local work runs on SMs.
// Same arithmetic as allreduce_rs_rows_kernel<HCW> (owner sums in the fixed GPU order, own term rounded to bf16 as the
// packed rows, bf16 sums), so the results are bit-identical to the SM-store path.
//   pack (partial -> bf16 rows; host: -> own pinned rows), flag RS | wait RS, pull the owner rows of every peer into the
//   local prs1 (CE: from the peers' staging rows, host: from their pinned rows) | sum (own rows: R += inj * sum, or bf16
//   sums -> prs2; host: -> own pinned rows), flag AG | wait AG (full: pull the owners' sum rows into the local prs2) |
//   tail (full): R += inj * sums of every row. The AG flags are also the barrier that keeps the next call off rows a
//   peer is still copying (own-rows mode: the flag only).
namespace {
__global__ void xs_seqw_kernel(unsigned* w, const unsigned* cnt) { QE_IDLE_PROBE_SITE; *w = *cnt + 1; }  // CE: the call's flag value
__global__ void xs_flag_kernel(Comm c, int rank, int kind) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *c.xcnt[rank] + 1;
    __threadfence_system();
    for (int g = 0; g < c.ngpu; g++)
        if (g != rank) st_release_sys(c.xfl[g] + kind * c.ngpu + rank, s);
}
__global__ void xs_wait_kernel(Comm c, int rank, int kind, bool bump) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *c.xcnt[rank] + 1;
    for (int g = 0; g < c.ngpu; g++)
        if (g != rank) {
            const unsigned* f = c.xfl[rank] + kind * c.ngpu + g;
            for (unsigned ws = 0; (int)(ld_acquire_sys(f) - s) < 0;) {
                __nanosleep(64);
                QE_WD_POLL(ws, kWdCeFlags, g, s, ld_acquire_sys(f));
            }
        }
    __threadfence_system();
    if (bump) *c.xcnt[rank] = s;
}
// owner rows: sum of every GPU's bf16 rows (own term from the fp32 partial); own_rows: R += inj * bf16(sum), else the
// bf16 sums into the local prs2 rows
// ZC (Comm::hzc, FLASH_XZC bit 1): the peers' rows straight from their host-mapped send rows (SM loads, the same
// values the H2D copies brought into prs1), and in full mode the sums also into this card's host-mapped sum rows
template <bool ZC>
__global__ void __launch_bounds__(512) xs_sum_kernel(float* __restrict__ R, const float* __restrict__ inj,
                                                     const float* __restrict__ partial, int m, int h, Comm c, int rank,
                                                     bool own_rows) { QE_IDLE_PROBE_SITE;
    const int h4 = h >> 2;
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4* r4 = reinterpret_cast<float4*>(R);
    for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
        const float j0 = inj[r * 4], j1 = inj[r * 4 + 1], j2 = inj[r * 4 + 2], j3 = inj[r * 4 + 3];
        const float jj[4] = {j0, j1, j2, j3};
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const size_t idx = (size_t)r * h4 + i;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < c.ngpu; g++) {
                const float4 x = g == rank ? unpack_bf16x4(pack_bf16x4(p4[idx]))
                                 : ZC      ? unpack_bf16x4(__ldcv(c.hrs[g] + idx))
                                           : unpack_bf16x4(__ldcv(c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i));
                v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
            }
            if (!own_rows) {
                c.prs2[rank][idx] = pack_bf16x4(v);
                if (ZC) c.hag[rank][idx] = pack_bf16x4(v);
                continue;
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
    if (ZC && !own_rows) __threadfence_system();  // the host-mapped sums before the AG flag kernel after this
}
__global__ void __launch_bounds__(512) xs_tail_kernel(float* __restrict__ R, const float* __restrict__ inj, int m, int h,
                                                      const uint2* __restrict__ sums) { QE_IDLE_PROBE_SITE;
    const int h4 = h >> 2;
    float4* r4 = reinterpret_cast<float4*>(R);
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        const float j0 = inj[r * 4], j1 = inj[r * 4 + 1], j2 = inj[r * 4 + 2], j3 = inj[r * 4 + 3];
        const float jj[4] = {j0, j1, j2, j3};
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 v = unpack_bf16x4(__ldcv(sums + (size_t)r * h4 + i));
            float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                float4 x = rr[s4 * h4];
                x.x += jj[s4] * v.x; x.y += jj[s4] * v.y; x.z += jj[s4] * v.z; x.w += jj[s4] * v.w;
                rr[s4 * h4] = x;
            }
        }
    }
}
// ZC: the partial rows the peers own, fp32 -> bf16 straight into this card's host-mapped send rows (SM stores; the
// staging pack + D2H copies otherwise), then a system fence before the flag kernel after it
__global__ void __launch_bounds__(512) xz_pack_kernel(const float* __restrict__ partial, int m, int h4, int o0, int o1,
                                                      uint2* __restrict__ hrows) { QE_IDLE_PROBE_SITE;
    const int nr = m - (o1 - o0);
    for (int k = blockIdx.x; k < nr; k += gridDim.x) {
        const int r = k < o0 ? k : k + (o1 - o0);
        for (int i = threadIdx.x; i < h4; i += blockDim.x)
            hrows[(size_t)r * h4 + i] = pack_bf16x4(reinterpret_cast<const float4*>(partial)[(size_t)r * h4 + i]);
    }
    __threadfence_system();
}
// ZC full mode: R += inj * sums, own rows from the local prs2, the others from their owner's host-mapped sum rows
__global__ void __launch_bounds__(512) xz_tail_kernel(float* __restrict__ R, const float* __restrict__ inj, int m, int h,
                                                      Comm c, int rank) { QE_IDLE_PROBE_SITE;
    const int h4 = h >> 2;
    float4* r4 = reinterpret_cast<float4*>(R);
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        int g = 0;
        while (g + 1 < c.ngpu && r >= (int)((long)m * (g + 1) / c.ngpu)) g++;
        const uint2* __restrict__ sums = g == rank ? c.prs2[rank] : c.hag[g];
        const float j0 = inj[r * 4], j1 = inj[r * 4 + 1], j2 = inj[r * 4 + 2], j3 = inj[r * 4 + 3];
        const float jj[4] = {j0, j1, j2, j3};
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 v = unpack_bf16x4(__ldcv(sums + (size_t)r * h4 + i));
            float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                float4 x = rr[s4 * h4];
                x.x += jj[s4] * v.x; x.y += jj[s4] * v.y; x.z += jj[s4] * v.z; x.w += jj[s4] * v.w;
                rr[s4 * h4] = x;
            }
        }
    }
}
}  // namespace

__global__ void k_link_emul(unsigned long long* busy, unsigned long long bytes, float emu, float real) { QE_IDLE_PROBE_SITE;
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    const unsigned long long d = (unsigned long long)((double)bytes * emu), r = (unsigned long long)((double)bytes * real);
    const unsigned long long s0 = now > r ? now - r : 0;  // the real copy started about r ns ago
    unsigned long long old = *(volatile unsigned long long*)busy, end;
    for (;;) {  // FIFO on the card's egress link: start after the previous transfer of any stream
        end = (old > s0 ? old : s0) + d;
        const unsigned long long seen = atomicCAS(busy, old, end);
        if (seen == old) break;
        old = seen;
    }
    for (;;) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now >= end) break;
        __nanosleep(end - now > 20000 ? 10000 : 500);
    }
}
void comm_link_emul(const Comm& c, int rank, size_t bytes, cudaStream_t st, int kind) {
    // FLASH_TEST_LINK_SKIP (bits, attribution test): kinds whose transfers are not slowed (1 HC all-reduce, 2 row
    // all-gather, 4 QSA q, 8 QSA partials, 16 indexer keys)
    static const int skip = env_int("FLASH_TEST_LINK_SKIP", 0);
    if (c.lemu <= 0.f || !c.lbusy[rank] || !bytes || ((skip >> kind) & 1)) return;
    k_link_emul<<<1, 1, 0, st>>>(c.lbusy[rank], bytes, c.lemu, c.lreal);
}

static void allreduce_hc_staged(float* R, const float* inj, const float* partial, int m, int h, const Comm& c, int rank,
                                cudaStream_t st, int blocks, bool own_rows) {
    // Host staging: every card PULLS the rows it needs (owner: the peers' partial rows of its range; full mode: the
    // owners' sums) from the peers' pinned rows after their flags (SM stores into host-mapped words).
    // Copy engine: every card PUSHES its rows into the peers' receive rows by peer copies and then its flag word by a
    // copy of the same stream (xs_ce_flags): the flag lands after the rows it covers (an SM flag store after a pushed
    // copy had no ordering with it; the receiver-pull variant of c0e8ac3 hung the first prefill batch).
    const int h4 = h >> 2, ng = c.ngpu;
    const size_t row = (size_t)h * 2;
    auto ob = [&](int g) { return (int)((long)m * g / ng); };
    const int o0 = ob(rank), o1 = ob(rank + 1);
    const bool host = c.xfer == kXferHost;
    // [win] ZC (Comm::hzc: the send rows identity-mapped on every card, _WIN32 only; FLASH_XZC bit 1): the rows by SM
    // stores / loads of the host-mapped send rows, no copies: under WDDM every copy of a card waits in one queue, both
    // directions and every stream (an exchange copy queued behind expert / QSA copies, D2H and H2D never at once).
    // Same values in the same order: bit-identical. Flags, waits and the AG barrier as below
    static const int zc_b = env_int("FLASH_XZC_B", 0);  // blocks of the ZC pack / sum / tail kernels (0: `blocks`)
    if (host && c.hzc) {
        const int zb = zc_b > 0 ? zc_b : blocks;
        if (m > o1 - o0) xz_pack_kernel<<<std::max(1, std::min(m - (o1 - o0), zb)), 512, 0, st>>>(partial, m, h4, o0, o1, c.hrs[rank]);
        xs_flag_kernel<<<1, 32, 0, st>>>(c, rank, 0);
        xs_wait_kernel<<<1, 32, 0, st>>>(c, rank, 0, false);
        if (o1 > o0) xs_sum_kernel<true><<<std::max(1, std::min(o1 - o0, zb)), 512, 0, st>>>(R, inj, partial, m, h, c, rank, own_rows);
        xs_flag_kernel<<<1, 32, 0, st>>>(c, rank, 1);
        xs_wait_kernel<<<1, 32, 0, st>>>(c, rank, 1, true);
        if (!own_rows) xz_tail_kernel<<<std::max(1, std::min(m, zb)), 512, 0, st>>>(R, inj, m, h, c, rank);
        return;
    }
    uint2* stage = c.pstage[rank];
    ce_pack_kernel<<<std::max(1, std::min(m, blocks)), 512, 0, st>>>(partial, m, h4, stage);
    auto ce_flags = [&](int kind) {  // the call's sequence number -> every peer's flag word [kind][rank]
        for (int g = 0; g < ng; g++)
            if (g != rank)
                CUDA_CHECK(cudaMemcpyAsync(c.xfl[g] + kind * ng + rank, c.xsw[rank], 4, cudaMemcpyDeviceToDevice, st));
    };
    if (host) {
        // only the rows the peers own (they never read this card's own range): D2H, the busier direction of the host
        // path (it also carries the AG sums), moves (ng - 1) / ng of the rows instead of all (QE_HS_ALLROWS=1: all)
        static const bool allrows = env_int("QE_HS_ALLROWS", 0);
        if (allrows) CUDA_CHECK(cudaMemcpyAsync(c.hrs[rank], stage, (size_t)m * row, cudaMemcpyDeviceToHost, st));
        else {
            if (o0 > 0) CUDA_CHECK(cudaMemcpyAsync(c.hrs[rank], stage, (size_t)o0 * row, cudaMemcpyDeviceToHost, st));
            if (m > o1)
                CUDA_CHECK(cudaMemcpyAsync(c.hrs[rank] + (size_t)o1 * h4, stage + (size_t)o1 * h4, (size_t)(m - o1) * row,
                                           cudaMemcpyDeviceToHost, st));
        }
        xs_flag_kernel<<<1, 32, 0, st>>>(c, rank, 0);
    } else {
        for (int g = 0; g < ng; g++)
            if (g != rank && ob(g + 1) > ob(g))
                CUDA_CHECK(cudaMemcpyAsync(c.prs1[g] + (size_t)rank * c.rs_own * h4, stage + (size_t)ob(g) * h4,
                                           (size_t)(ob(g + 1) - ob(g)) * row, cudaMemcpyDeviceToDevice, st));
        comm_link_emul(c, rank, (size_t)(m - (o1 - o0)) * row, st, 0);
        xs_seqw_kernel<<<1, 1, 0, st>>>(c.xsw[rank], c.xcnt[rank]);
        ce_flags(0);
    }
    xs_wait_kernel<<<1, 32, 0, st>>>(c, rank, 0, false);
    if (host && o1 > o0)
        for (int g = 0; g < ng; g++)
            if (g != rank)
                CUDA_CHECK(cudaMemcpyAsync(c.prs1[rank] + (size_t)g * c.rs_own * h4, c.hrs[g] + (size_t)o0 * h4,
                                           (size_t)(o1 - o0) * row, cudaMemcpyHostToDevice, st));
    if (o1 > o0) xs_sum_kernel<false><<<std::max(1, std::min(o1 - o0, blocks)), 512, 0, st>>>(R, inj, partial, m, h, c, rank, own_rows);
    // AG flag: the sums are ready (full mode) and this card is done with its receive rows (both modes: the barrier that
    // keeps the next call's rows off receive rows a peer is still reading / copying)
    if (host) {
        if (!own_rows && o1 > o0)
            CUDA_CHECK(cudaMemcpyAsync(c.hag[rank] + (size_t)o0 * h4, c.prs2[rank] + (size_t)o0 * h4, (size_t)(o1 - o0) * row,
                                       cudaMemcpyDeviceToHost, st));
        xs_flag_kernel<<<1, 32, 0, st>>>(c, rank, 1);
    } else {
        if (!own_rows && o1 > o0)
            for (int g = 0; g < ng; g++)
                if (g != rank)
                    CUDA_CHECK(cudaMemcpyAsync(c.prs2[g] + (size_t)o0 * h4, c.prs2[rank] + (size_t)o0 * h4, (size_t)(o1 - o0) * row,
                                               cudaMemcpyDeviceToDevice, st));
        if (!own_rows) comm_link_emul(c, rank, (size_t)(o1 - o0) * row * (ng - 1), st, 0);
        ce_flags(1);
    }
    xs_wait_kernel<<<1, 32, 0, st>>>(c, rank, 1, true);
    if (own_rows) return;
    if (host)
        for (int g = 0; g < ng; g++)
            if (g != rank && ob(g + 1) > ob(g))
                CUDA_CHECK(cudaMemcpyAsync(c.prs2[rank] + (size_t)ob(g) * h4, c.hag[g] + (size_t)ob(g) * h4,
                                           (size_t)(ob(g + 1) - ob(g)) * row, cudaMemcpyHostToDevice, st));
    xs_tail_kernel<<<std::max(1, std::min(m, blocks)), 512, 0, st>>>(R, inj, m, h, c.prs2[rank]);
}

bool allreduce_ownfin_ok(const Comm& c, int h) {
    return c.p2p && c.pxq[0] && h == c.ll_hidden && (h >> 2) <= 4 * 512 && (h >> 2) % 32 == 0 && h % 128 == 0;
}

__global__ void zero_int_kernel(int* p) { QE_IDLE_PROBE_SITE; *p = 0; }
void zero_int(int* p, cudaStream_t st) { zero_int_kernel<<<1, 1, 0, st>>>(p); }

void allgather_small(const float* src, int n, float* out, const Comm& c, int rank,
                     const CommCounters& ctr, cudaStream_t st) {
    CHECK(n <= 8192 && n <= c.max_elems, "allgather too large");
    if (qe_fault_skip(rank, "ar")) return;  // test only (QE_FAULT_SKIP_AR_RANK)
    static const bool ll = env_int("QE_AG_LL", 1) != 0;  // P2P tagged words (0: the flag protocol through host memory)
    const Comm v = comm_decode_view(c);  // (the host decode path: p2p off, the flag protocol through host memory)
    if (ll && v.p2p && v.pag[0] && n <= kAgWords) comm_test_spin(st);  // test: emulated store stall
    if (ll && v.p2p && v.pag[0] && n <= kAgWords) allgather_ll_kernel<<<1, 256, 0, st>>>(src, n, out, v, rank, ctr);
    else allgather_kernel<<<1, 256, 0, st>>>(src, n, out, v, rank, ctr);
}

#include "comm_probe.cuh"
