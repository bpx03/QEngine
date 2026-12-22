// Hy4 routed-expert group loader: the transcription of Worker::load_groups described in
// hy4_groups.h. Reads one layer's 3 x NE tensor pairs, splits each expert into NGRP groups of
// GRP intermediate columns, and fills the resident / pinned slabs at ExpertLayout<8>'s offsets
// through the shared glu_interleave_rows + repack_q8 pair.
#include "format_q8.h"

#include "../../common/env.h"
#include "../../common/load_safetensors.h"
#include "../../common/kernels/gemv.cuh"  // glu_interleave_rows, repack_q8

#include <sys/mman.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace hy4 {

namespace {

// One group's staging record: gate_up rows [gate | up] then down columns, in the
// checkpoint's own orientation, scales already bf16. Sizes are the Q8 code/scale byte counts,
// so a record and a group slab are the same length and differ only in ordering.
constexpr size_t GATE_QW = (size_t)2 * GRP * (ELAT / 4);    // int32 words:  98,304
constexpr size_t GATE_SW = (size_t)2 * GRP * (ELAT / 128);  // scale entries: 3,072
constexpr size_t DOWN_QW = (size_t)ELAT * (GRP / 4);        // int32 words:  49,152
constexpr size_t DOWN_SW = (size_t)ELAT * (GRP / 128);      // scale entries: 1,536
constexpr size_t REC_BYTES = GATE_QW * 4 + GATE_SW * 2 + DOWN_QW * 4 + DOWN_SW * 2;
static_assert(REC_BYTES == GRP_BYTES, "hy4 groups: a staging record is one group slab");
static_assert(GATE_QW * 4 == ExpertLayout<8>::gate_q && GATE_SW * 2 == ExpertLayout<8>::gate_s,
              "hy4 groups: gate_up record vs ExpertLayout<8>");
static_assert(DOWN_QW * 4 == ExpertLayout<8>::down_q && DOWN_SW * 2 == ExpertLayout<8>::down_s,
              "hy4 groups: down record vs ExpertLayout<8>");

const TensorInfo& at(SafeTensors& st, const std::string& name) {
    const TensorInfo& t = st.get(name);
    DCHECK(t.shape.size() == 2, "hy4 groups: %s is %d-dimensional", name.c_str(), (int)t.shape.size());
    return t;
}

// One scale row of an [N][K / 128] tensor. Q8 stores its scales as bf16 (q8_layout.h) and
// repack_scales_kernel only permutes them, so a BF16 row is copied byte for byte. The dtype is
// asserted rather than assumed: a raw copy of another dtype (F16 has a different exponent
// field) would yield scales that look valid and are not.
void scale_row(const TensorInfo& s, const std::string& name, int row, int groups, bf16* dst) {
    DCHECK(s.shape[1] == groups, "hy4 groups: %s scale width %lld, expected %d", name.c_str(), s.shape[1], groups);
    DCHECK(s.dtype == "BF16", "hy4 groups: %s scale dtype %s, expected BF16", name.c_str(), s.dtype.c_str());
    memcpy(dst, s.data + (size_t)row * groups * 2, (size_t)groups * 2);
}

}  // namespace

std::string xtensor_name(const std::string& pre, int e, const char* proj, const char* leaf) {
    return pre + "mlp.experts." + std::to_string(e) + "." + proj + ".weight_" + leaf;
}

// The gather of group k (expert e = k / NGRP, columns [GRP*g, GRP*g + GRP) of the
// intermediate dimension) into its record: gate rows then up rows (2 * GRP rows, K = ELAT --
// the order glu_interleave_rows expects, which takes [0, n/2) as gate and [n/2, n) as up),
// then down's ELAT rows x GRP columns. A group is exactly one scale group wide, so down's
// scales are the single column g.
void xgather_group(SafeTensors& st, const std::string& pre, int k, char* o) {
    const int e = k / NGRP, g = k % NGRP;
    int32_t* hgq = (int32_t*)o;
    bf16* hgs = (bf16*)(hgq + GATE_QW);
    int32_t* hdq = (int32_t*)(hgs + GATE_SW);
    bf16* hds = (bf16*)(hdq + DOWN_QW);

    for (int half = 0; half < 2; half++) {
        const char* proj = half ? "up_proj" : "gate_proj";
        const std::string qn = xtensor_name(pre, e, proj, "packed"), sn = xtensor_name(pre, e, proj, "scale");
        const TensorInfo& q = at(st, qn);
        const TensorInfo& s = at(st, sn);
        DCHECK(q.dtype == "I32", "hy4 groups: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
        DCHECK(q.shape[0] == ELAT && q.shape[1] == ELAT / 4, "hy4 groups: %s is [%lld][%lld], expected [%d][%d]",
               qn.c_str(), q.shape[0], q.shape[1], ELAT, ELAT / 4);
        DCHECK(s.shape[0] == ELAT, "hy4 groups: %s has %lld rows, expected %d", sn.c_str(), s.shape[0], ELAT);
        for (int i = 0; i < GRP; i++) {
            const int row = GRP * g + i, dr = half * GRP + i;
            memcpy(&hgq[(size_t)dr * (ELAT / 4)], q.data + (size_t)row * (ELAT / 4) * 4, (size_t)(ELAT / 4) * 4);
            scale_row(s, sn, row, ELAT / 128, &hgs[(size_t)dr * (ELAT / 128)]);
        }
    }

    const std::string qn = xtensor_name(pre, e, "down_proj", "packed"), sn = xtensor_name(pre, e, "down_proj", "scale");
    const TensorInfo& q = at(st, qn);
    const TensorInfo& s = at(st, sn);
    DCHECK(q.dtype == "I32", "hy4 groups: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
    DCHECK(q.shape[0] == ELAT && q.shape[1] == INTER / 4, "hy4 groups: %s is [%lld][%lld], expected [%d][%d]",
           qn.c_str(), q.shape[0], q.shape[1], ELAT, INTER / 4);
    // a column slice of packed words: GRP / 4 = 32 int32 words per row, so 128 byte-columns
    // are word-aligned and no word straddles the slice boundary
    // [hy4-f2-dnbytes] GRP bytes, not GRP / 2: a group is GRP intermediate channels and this
    // pack stores one byte per code, so a row of the column slice is GRP bytes. GRP / 2 is the
    // INT4 width, and it left the back half of every down row holding the previous expert's
    // bytes from the reused gather record. The destination stride is (GRP / 4) int32 = GRP
    // bytes, and DOWN_QW = ELAT * (GRP / 4) sizes the region for GRP bytes a row.
    for (int row = 0; row < ELAT; row++)
        memcpy(&hdq[(size_t)row * (GRP / 4)], q.data + ((size_t)row * (INTER / 4) + g * (GRP / 4)) * 4, GRP);
    DCHECK(s.shape[0] == ELAT && s.shape[1] == INTER / 128, "hy4 groups: %s is [%lld][%lld], expected [%d][%d]",
           sn.c_str(), s.shape[0], s.shape[1], ELAT, INTER / 128);
    {  // one scale column, stride INTER / 128: gathered element by element, so the dtype is
       // checked once up front rather than per row
        DCHECK(s.dtype == "BF16", "hy4 groups: %s scale dtype %s, expected BF16", sn.c_str(), s.dtype.c_str());
        const bf16* src = (const bf16*)s.data;
        for (int row = 0; row < ELAT; row++) hds[row] = src[(size_t)row * (INTER / 128) + g];
    }
}

// [hy4-q8stage] see hy4_groups.h. One H2D of the whole expert, then NGRP repacks on the same
// stream; tmp is reused across groups because the launches are ordered within `stream`.
void xq8_admit(const uint8_t* hsrc, char* slot, char* raw, char* tmp, cudaStream_t stream) {
    DCK(cudaMemcpyAsync(raw, hsrc, (size_t)NGRP * GRP_BYTES, cudaMemcpyHostToDevice, stream));
    for (int g = 0; g < NGRP; g++) {
        char* src = raw + (size_t)g * GRP_BYTES;
        char* dst = slot + (size_t)g * GRP_BYTES;
        int32_t* gq = (int32_t*)src;
        bf16* gs = (bf16*)(gq + GATE_QW);
        int32_t* dqp = (int32_t*)(gs + GATE_SW);
        bf16* dsp = (bf16*)(dqp + DOWN_QW);
        glu_interleave_rows(gq, gs, 2 * GRP, ELAT, (int32_t*)tmp, (bf16*)(tmp + ExpertLayout<8>::gate_q),
                            stream, 8);
        repack_q8((const int32_t*)tmp, (const bf16*)(tmp + ExpertLayout<8>::gate_q), 2 * GRP, ELAT,
                  (uint4*)dst, (bf16*)(dst + ExpertLayout<8>::gs), stream);
        repack_q8(dqp, dsp, ELAT, GRP, (uint4*)(dst + ExpertLayout<8>::dq),
                  (bf16*)(dst + ExpertLayout<8>::ds), stream);
    }
}

// [hy4-q8stage] NGRP gather records -> the whole expert row-major, the orientation
// glu_interleave_rows and repack_q8 take. A permutation of bytes: u = w + 128 is carried through
// and the repack applies the sign fix. One thread moves 16 code bytes or one bf16 scale; the four
// regions share one flat work index so the whole expert is one launch. Checked on the CPU against
// an independent slice-and-rejoin reference: every region byte-exact over 7,188,480 bytes.
static __global__ void k_q8_rearrange(const uint8_t* __restrict__ raw, uint8_t* __restrict__ out) {
    constexpr size_t W_GUQ = (size_t)2 * INTER * ELAT / 16;       // 16-byte chunks of the gate_up codes
    constexpr size_t W_DNQ = (size_t)ELAT * INTER / 16;           // 16-byte chunks of the down codes
    constexpr size_t W_GUS = (size_t)2 * INTER * (ELAT / 128);    // bf16 entries, gate_up scales
    constexpr size_t W_DNS = (size_t)ELAT * (INTER / 128);        // bf16 entries, down scales
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= W_GUQ + W_DNQ + W_GUS + W_DNS) return;
    if (t < W_GUQ) {   // gate_up codes: row r of the whole matrix is group r / GRP, local row r % GRP
        const size_t u = t, row = u / (ELAT / 16), c16 = u % (ELAT / 16);
        const int half = (int)(row / INTER), r = (int)(row % INTER);   // half 0 = gate, 1 = up
        const uint4* s = (const uint4*)(raw + (size_t)(r / GRP) * GRP_BYTES +
                                        (size_t)(half * GRP + r % GRP) * ELAT) + c16;
        ((uint4*)(out + 0))[u] = *s;
        return;
    }
    t -= W_GUQ;
    if (t < W_DNQ) {   // down codes: GRP % 16 == 0, so a 16-byte chunk never straddles two groups
        const size_t u = t, row = u / (INTER / 16), col = (u % (INTER / 16)) * 16;
        const uint4* s = (const uint4*)(raw + (col / GRP) * GRP_BYTES + ExpertLayout<8>::dq + row * GRP + col % GRP);
        ((uint4*)(out + XQ8_DN_Q))[u] = *s;
        return;
    }
    t -= W_DNQ;
    if (t < W_GUS) {
        const size_t e = t, row = e / (ELAT / 128), b = e % (ELAT / 128);
        const int half = (int)(row / INTER), r = (int)(row % INTER);
        const bf16* s = (const bf16*)(raw + (size_t)(r / GRP) * GRP_BYTES + ExpertLayout<8>::gs);
        ((bf16*)(out + XQ8_GU_S))[e] = s[(size_t)(half * GRP + r % GRP) * (ELAT / 128) + b];
        return;
    }
    t -= W_GUS;
    const size_t e = t, row = e / (INTER / 128), g = e % (INTER / 128);   // one bf16 per (row, group)
    ((bf16*)(out + XQ8_DN_S))[e] = ((const bf16*)(raw + g * GRP_BYTES + ExpertLayout<8>::ds))[row];
}

// [hy4-q8stage] see hy4_groups.h. H2D, rearrange, then one glu_interleave_rows and two repack_q8
// over the whole expert: four launches, against thirty-six for the per-group xq8_admit.
void xq8_stage(const uint8_t* hsrc, char* slab, char* raw, char* rearr, char* tmp, cudaStream_t stream) {
    constexpr size_t WORK = (size_t)2 * INTER * ELAT / 16 + (size_t)ELAT * INTER / 16 +
                            (size_t)2 * INTER * (ELAT / 128) + (size_t)ELAT * (INTER / 128);
    DCK(cudaMemcpyAsync(raw, hsrc, (size_t)NGRP * GRP_BYTES, cudaMemcpyHostToDevice, stream));
    k_q8_rearrange<<<(unsigned)((WORK + 255) / 256), 256, 0, stream>>>((const uint8_t*)raw, (uint8_t*)rearr);
    glu_interleave_rows((const int32_t*)rearr, (const bf16*)(rearr + XQ8_GU_S), 2 * INTER, ELAT,
                        (int32_t*)tmp, (bf16*)(tmp + XQ8_GU_S), stream, 8);
    repack_q8((const int32_t*)tmp, (const bf16*)(tmp + XQ8_GU_S), 2 * INTER, ELAT, (uint4*)slab,
              (bf16*)(slab + XQ8_GU_S), stream);
    repack_q8((const int32_t*)(rearr + XQ8_DN_Q), (const bf16*)(rearr + XQ8_DN_S), ELAT, INTER,
              (uint4*)(slab + XQ8_DN_Q), (bf16*)(slab + XQ8_DN_S), stream);
}

// [hy4-p2c] Persistent 1-thread-per-GPU launcher for src/kernels/gemm.cu (which caches thread_local
// device workspaces tl_xh/tl_xs/tl_xq/tl_xqs without a device tag). Running each card's GEMM calls
// on its dedicated worker thread keeps all thread_local allocations strictly per-device with zero
// edits to src/kernels/gemm.cu.
namespace {
struct DevGemmWorker {
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::thread th;
    std::function<void()> job;
    int dev = -1;
    bool busy = false, quit = false;

    void run(int d, std::function<void()> fn) {
        std::unique_lock<std::mutex> lk(mu);
        if (!th.joinable()) {
            dev = d;
            th = std::thread([this] {
                DCK(cudaSetDevice(dev));
                for (;;) {
                    std::function<void()> f;
                    {
                        std::unique_lock<std::mutex> l(mu);
                        cv_go.wait(l, [&] { return quit || busy; });
                        if (quit) return;
                        f = std::move(job);
                    }
                    f();
                    {
                        std::lock_guard<std::mutex> l(mu);
                        busy = false;
                    }
                    cv_done.notify_one();
                }
            });
        }
        job = std::move(fn);
        busy = true;
        cv_go.notify_one();
        cv_done.wait(lk, [&] { return !busy; });
    }
    ~DevGemmWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        if (th.joinable()) th.join();
    }
};
static DevGemmWorker g_dev_gemm[16];
}  // namespace

void xq8_init_device() {
    gemv_workspace_init();
    gemm_tune_default(false);
}

void xq8_reserve_gemm_ws(int dev, int max_m, int max_k) {
    DCHECK(dev >= 0 && dev < 16, "xq8_reserve_gemm_ws: device %d", dev);
    gemm_tune_default(false);
    g_dev_gemm[dev].run(dev, [&] {
        gemm_reserve_ws(max_m, max_k, (size_t)16 << 20);
    });
}

void xq8_repack(const int32_t* d_packed, const bf16* d_scale, int N, int K,
                uint4* d_q, bf16* d_s, cudaStream_t stream) {
    repack_q8(d_packed, d_scale, N, K, d_q, d_s, stream);
}

void xq8_linear_gemv(const uint4* q, const bf16* s, int N, int K,
                     const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream) {
    W4 w;
    w.bits = 8;
    w.glu = false;
    w.q = q;
    w.s = s;
    w.n = N;
    w.k = K;
    gemv_w4(w, x, ldx, c, ldc, m, stream);
}

void xq8_linear_gemm(int dev, const uint4* q, const bf16* s, int N, int K,
                     const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream) {
    W4 w;
    w.bits = 8;
    w.glu = false;
    w.q = q;
    w.s = s;
    w.n = N;
    w.k = K;
    if (m <= kMaxGemvW4Tokens) {
        gemv_w4(w, x, ldx, c, ldc, m, stream);
        return;
    }
    DCHECK(dev >= 0 && dev < 16, "xq8_linear_gemm: device %d", dev);
    g_dev_gemm[dev].run(dev, [&] { gemm_w4(w, x, ldx, c, ldc, m, stream); });
}

void xq8_run_on_dev(int dev, const std::function<void()>& fn) {
    DCHECK(dev >= 0 && dev < 16, "xq8_run_on_dev: device %d", dev);
    g_dev_gemm[dev].run(dev, fn);
}

// [hy4-tp] W8A16/W8A8 GEMM for one matrix of a TP-sliced Q8 expert slab (inter_r = ng * GRP).
void xq8_slice_gemm(const char* slab, int inter_r, size_t gu_s_off, size_t dn_q_off, size_t dn_s_off,
                    bool down, const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream,
                    bool already_on_worker, bool force_gemm) {
    W4 w;
    w.bits = 8;
    w.glu = false;
    if (down) {
        w.q = (const uint4*)(slab + dn_q_off);
        w.s = (const bf16*)(slab + dn_s_off);
        w.n = ELAT;
        w.k = inter_r;
    } else {
        w.q = (const uint4*)slab;
        w.s = (const bf16*)(slab + gu_s_off);
        w.n = 2 * inter_r;
        w.k = ELAT;
    }
    static const bool use_w8a8 = getenv("HY4_PREFILL_W8A8") != nullptr;
    static const bool use_gemm = [] {
        const char* s = getenv("HY4_PREFILL_GEMM");
        return s && atoi(s) != 0;
    }();
    if (m > kMaxGemvW4Tokens && (use_w8a8 || use_gemm || force_gemm)) {
        auto launch = [&] {
            if (use_w8a8) {
                gemm_w4_i8(w, x, ldx, c, ldc, m, stream, 64, m <= 64 ? 0 : 1, 1);
            } else {
                gemm_w4(w, x, ldx, c, ldc, m, stream);
            }
        };
        if (already_on_worker) {
            launch();
        } else {
            int dev = 0;
            DCK(cudaGetDevice(&dev));
            DCHECK(dev >= 0 && dev < 16, "xq8_slice_gemm: device %d", dev);
            g_dev_gemm[dev].run(dev, launch);
        }
        return;
    }
    for (int r0 = 0; r0 < m; r0 += kMaxBatchRows) {
        const int mm = m - r0 < kMaxBatchRows ? m - r0 : kMaxBatchRows;
        gemv_w4(w, x + (size_t)r0 * ldx, ldx, c + (size_t)r0 * ldc, ldc, mm, stream);
    }
}

// [hy4-f2 / hy4-p2c] One matrix of a whole-expert Q8 slab against bf16 activations.
// Default is strictly W8A16 (INT8 weights, 16-bit activations via gemv_w4).
// Opt-in toggles for future A/B benchmarking on long prefills (m > 32 rows/expert):
//   HY4_PREFILL_W8A8=1 : IMMA W8A8 tensor-core prefill via gemm_w4_i8 (per-device worker thread)
//   HY4_PREFILL_GEMM=1 : gemm_w4 on per-device worker thread (set QE_PREFILL_INT8=0 for W8A16 H16 GEMM)
void xq8_expert_gemm(const char* slab, bool down, const bf16* x, int ldx, float* c, int ldc, int m,
                     cudaStream_t stream) {
    xq8_slice_gemm(slab, INTER, XQ8_GU_S, XQ8_DN_Q, XQ8_DN_S, down, x, ldx, c, ldc, m, stream);
}

void xgroups_prefetch(SafeTensors& st, const std::string& pre) {
    // Fault the layer's expert tensors in once, sequentially at the disk rate: the per-group
    // row gather alone reads the mapping in strided 4 KB pieces (prefetch_experts). Page-
    // aligned start, as there. A tensor the index does not carry is left to the gather, which
    // reports it by name.
    for (int e = 0; e < NE; e++)
        for (const char* proj : {"gate_proj", "up_proj", "down_proj"})
            for (const char* leaf : {"packed", "scale"}) {
                const std::string n = xtensor_name(pre, e, proj, leaf);
                if (!st.has(n)) continue;
                const TensorInfo& t = st.get(n);
                const uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)4095, b = (uintptr_t)t.data + t.nbytes;
                madvise((void*)a, b - a, MADV_POPULATE_READ);
            }
}

int xgroups_count(const std::vector<int>& gcard, int rank) {
    int n = 0;
    for (int k = 0; k < NE * NGRP && k < (int)gcard.size(); k++)
        if (gcard[k] == rank) n++;
    return n;
}

void xgroups_load(SafeTensors& st, XGroups& X, const XAlloc& al, const std::string& pre, int rank,
                  const std::vector<int>& gcard, const std::vector<unsigned char>& cold,
                  const std::vector<double>& hot, cudaStream_t stream) {
    DCHECK((int)gcard.size() >= NE * NGRP, "hy4 groups: %s gcard has %zu entries, need %d", pre.c_str(),
           gcard.size(), NE * NGRP);
    DCHECK(cold.empty() || (int)cold.size() >= NE * NGRP, "hy4 groups: %s cold has %zu entries, need %d", pre.c_str(),
           cold.size(), NE * NGRP);
    xgroups_prefetch(st, pre);

    // One local index space: resident [0, ndev) in VRAM, then the pinned overflow tier. The
    // split is the only difference between them -- both carry identical ExpertLayout<8> bytes,
    // which is what lets the kernels resolve either tier through one stride (grp_ptr).
    std::vector<int> gm(NE * NGRP, -1);
    int nl = 0, nh = 0;
    for (int k = 0; k < NE * NGRP; k++)
        if (gcard[k] == rank && (cold.empty() || !cold[k])) gm[k] = nl++;
    for (int k = 0; k < NE * NGRP; k++)
        if (gcard[k] == rank && !cold.empty() && cold[k]) gm[k] = nl + nh++;
    X.ncold = nh;

    if (nl) {
        X.groups = (char*)al.device_groups(nl, hot);  // VMM chunks where the engine has them
        DCHECK(X.groups, "hy4 groups: %s: no room for %d resident groups (%.1f GB)", pre.c_str(), nl,
               nl * (double)GRP_BYTES / 1e9);
    }
    X.ndev = nl;
    if (nh) {
        char* hp = (char*)al.host_groups(nh);  // pinned near the card's NUMA node
        DCHECK(hp, "hy4 groups: %s: could not pin %d cold groups (%.1f GB)", pre.c_str(), nh,
               nh * (double)GRP_BYTES / 1e9);
        DCK(cudaHostGetDevicePointer((void**)&X.hgroups, hp, 0));
        X.hgroups_h = hp;
        X.host_bytes = (size_t)nh * GRP_BYTES;
        al.charge_host(X.host_bytes);
    }
    X.gmap = (int*)al.device_buf((size_t)gm.size() * 4, false);
    DCK(cudaMemcpyAsync(X.gmap, gm.data(), (size_t)gm.size() * 4, cudaMemcpyHostToDevice, stream));

    std::vector<int> ks;
    for (int k = 0; k < NE * NGRP; k++)
        if (gm[k] >= 0) ks.push_back(k);
    if (ks.empty()) return;

    // CH groups per batch, two pinned host + device pairs: the gather of batch j + 1 overlaps
    // the H2D and repack of batch j (load_groups' hbuf / dbuf, and its g_s1 / g_s2 scratch).
    static const int CH = std::max(1, env_int("HY4_LOAD_CH", 64));
    static const int nth = std::max(1, env_int("HY4_LOAD_THREADS", 8));
    const size_t gate_bytes = ExpertLayout<8>::gate_q + ExpertLayout<8>::gate_s;
    char* hbuf = (char*)al.host_buf(2 * CH * REC_BYTES);
    char* dbuf = (char*)al.device_buf(2 * CH * REC_BYTES, true);
    char* tmp = (char*)al.device_buf(gate_bytes, true);
    cudaEvent_t ev[2];
    for (auto& x : ev) DCK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};

    for (size_t j0 = 0, bi = 0; j0 < ks.size(); j0 += CH, bi ^= 1) {
        const int n = (int)std::min<size_t>(CH, ks.size() - j0);
        if (rec[bi]) DCK(cudaEventSynchronize(ev[bi]));  // the copy out of this host buffer is done
        char* hb = hbuf + bi * CH * REC_BYTES;
        char* db = dbuf + bi * CH * REC_BYTES;
        {
            std::vector<std::thread> th;
            const int t_n = std::min(nth, n);
            for (int t = 0; t < t_n; t++)
                th.emplace_back([&, t] {
                    for (int b = t; b < n; b += t_n) xgather_group(st, pre, ks[j0 + b], hb + (size_t)b * REC_BYTES);
                });
            for (auto& x : th) x.join();
        }
        // H2D on `stream`, never the legacy stream: the source is the pageable mmap and the
        // copy may return before its DMA lands, so the repack below could read a scratch that
        // still held the previous tensor (load_w4's note).
        // [hy4-optb] With a gather-record cold tier the H2D is only needed for resident groups, and
        // Hy4 currently marks every group cold -- so this skips 12.9 GB of pointless H2D over a load.
        bool any_dev = al.cold_slab;
        for (int b = 0; b < n && !any_dev; b++) any_dev = gm[ks[j0 + b]] < X.ndev;
        if (any_dev) DCK(cudaMemcpyAsync(db, hb, (size_t)n * REC_BYTES, cudaMemcpyHostToDevice, stream));
        for (int b = 0; b < n; b++) {
            const int k = ks[j0 + b];
            if (gm[k] >= X.ndev && !al.cold_slab) {
                // The record is already what the cold tier should hold: one host copy, no repack. hb is
                // not reused until the event below is waited on, and this memcpy completes before then.
                memcpy(X.hgroups_h + (size_t)(gm[k] - X.ndev) * GRP_BYTES, hb + (size_t)b * REC_BYTES, REC_BYTES);
                continue;
            }
            char* dst = gm[k] < X.ndev ? X.groups + (size_t)gm[k] * GRP_BYTES
                                       : X.hgroups + (size_t)(gm[k] - X.ndev) * GRP_BYTES;
            int32_t* gq = (int32_t*)(db + (size_t)b * REC_BYTES);
            bf16* gs = (bf16*)(gq + GATE_QW);
            int32_t* dqp = (int32_t*)(gs + GATE_SW);
            bf16* dsp = (bf16*)(dqp + DOWN_QW);
            // gate_up [2 * GRP][ELAT] -> interleaved per 16-row tile -> Q8 at the slab start
            glu_interleave_rows(gq, gs, 2 * GRP, ELAT, (int32_t*)tmp, (bf16*)(tmp + ExpertLayout<8>::gate_q), stream, 8);
            repack_q8((const int32_t*)tmp, (const bf16*)(tmp + ExpertLayout<8>::gate_q), 2 * GRP, ELAT, (uint4*)dst,
                      (bf16*)(dst + ExpertLayout<8>::gs), stream);
            // down [ELAT][GRP] -> Q8 at the group's down offset
            repack_q8(dqp, dsp, ELAT, GRP, (uint4*)(dst + ExpertLayout<8>::dq), (bf16*)(dst + ExpertLayout<8>::ds),
                      stream);
        }
        DCK(cudaEventRecord(ev[bi], stream));
        rec[bi] = true;
    }
    DCK(cudaStreamSynchronize(stream));  // the scratch is reused by the next layer
    for (auto& x : ev) cudaEventDestroy(x);
    al.release_bufs();
}

namespace {

// Gather one whole expert's 6 contiguous checkpoint tensors into the exact row-major buffer
// layout that glu_interleave_rows + repack_q8 consume:
//   [0 .. INTER*ELAT)                     gate_proj.weight_packed [INTER][ELAT/4] I32
//   [INTER*ELAT .. XQ8_GU_S)              up_proj.weight_packed   [INTER][ELAT/4] I32
//   [XQ8_GU_S .. XQ8_GU_S + GUS/2)        gate_proj.weight_scale  [INTER][ELAT/128] BF16
//   [XQ8_GU_S + GUS/2 .. XQ8_DN_Q)        up_proj.weight_scale    [INTER][ELAT/128] BF16
//   [XQ8_DN_Q .. XQ8_DN_S)                down_proj.weight_packed [ELAT][INTER/4] I32
//   [XQ8_DN_S .. XQ8_BYTES)               down_proj.weight_scale  [ELAT][INTER/128] BF16
void xgather_whole_expert(SafeTensors& st, const std::string& pre, int e, char* out) {
    constexpr size_t GU_HALF_Q = (size_t)INTER * ELAT;
    constexpr size_t GU_HALF_S = (size_t)INTER * (ELAT / 128) * 2;
    constexpr size_t DN_Q_BYTES = (size_t)ELAT * INTER;
    constexpr size_t DN_S_BYTES = (size_t)ELAT * (INTER / 128) * 2;
    static_assert(2 * GU_HALF_Q == XQ8_GU_S, "gate_up packed size");
    static_assert(XQ8_GU_S + 2 * GU_HALF_S == XQ8_DN_Q, "gate_up scale size");
    static_assert(XQ8_DN_Q + DN_Q_BYTES == XQ8_DN_S, "down packed size");
    static_assert(XQ8_DN_S + DN_S_BYTES == XQ8_BYTES, "down scale size");

    for (int half = 0; half < 2; half++) {
        const char* proj = half ? "up_proj" : "gate_proj";
        const std::string qn = xtensor_name(pre, e, proj, "packed");
        const std::string sn = xtensor_name(pre, e, proj, "scale");
        const TensorInfo& q = at(st, qn);
        const TensorInfo& s = at(st, sn);
        DCHECK(q.dtype == "I32", "hy4 slabs: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
        DCHECK(q.shape[0] == INTER && q.shape[1] == ELAT / 4,
               "hy4 slabs: %s is [%lld][%lld], expected [%d][%d]",
               qn.c_str(), q.shape[0], q.shape[1], INTER, ELAT / 4);
        DCHECK(s.dtype == "BF16", "hy4 slabs: %s scale dtype %s, expected BF16", sn.c_str(), s.dtype.c_str());
        DCHECK(s.shape[0] == INTER && s.shape[1] == ELAT / 128,
               "hy4 slabs: %s is [%lld][%lld], expected [%d][%d]",
               sn.c_str(), s.shape[0], s.shape[1], INTER, ELAT / 128);
        memcpy(out + (size_t)half * GU_HALF_Q, q.data, GU_HALF_Q);
        memcpy(out + XQ8_GU_S + (size_t)half * GU_HALF_S, s.data, GU_HALF_S);
    }

    const std::string qn = xtensor_name(pre, e, "down_proj", "packed");
    const std::string sn = xtensor_name(pre, e, "down_proj", "scale");
    const TensorInfo& q = at(st, qn);
    const TensorInfo& s = at(st, sn);
    DCHECK(q.dtype == "I32", "hy4 slabs: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
    DCHECK(q.shape[0] == ELAT && q.shape[1] == INTER / 4,
           "hy4 slabs: %s is [%lld][%lld], expected [%d][%d]",
           qn.c_str(), q.shape[0], q.shape[1], ELAT, INTER / 4);
    DCHECK(s.dtype == "BF16", "hy4 slabs: %s scale dtype %s, expected BF16", sn.c_str(), s.dtype.c_str());
    DCHECK(s.shape[0] == ELAT && s.shape[1] == INTER / 128,
           "hy4 slabs: %s is [%lld][%lld], expected [%d][%d]",
           sn.c_str(), s.shape[0], s.shape[1], ELAT, INTER / 128);
    memcpy(out + XQ8_DN_Q, q.data, DN_Q_BYTES);
    memcpy(out + XQ8_DN_S, s.data, DN_S_BYTES);
}

}  // namespace

void xload_whole_slabs(SafeTensors& st, const XAlloc& al, const std::string& pre,
                       char*& h_out, char*& d_out, cudaStream_t stream) {
    char* hp = (char*)al.host_groups(NE * NGRP);
    DCHECK(hp, "hy4 slabs: %s: could not pin %d whole-expert slabs (%.2f GB)",
           pre.c_str(), NE, (double)NE * XQ8_BYTES / 1e9);
    DCK(cudaHostGetDevicePointer((void**)&d_out, hp, 0));
    h_out = hp;
    al.charge_host((size_t)NE * XQ8_BYTES);

    // Double-buffered host gather of CH whole experts -> H2D -> GPU glu_interleave_rows + repack_q8
    // -> coalesced D2H straight into the pinned+mapped host arena.
    static const int CH = std::max(1, env_int("HY4_LOAD_CHE", 8));
    // [hy4-p4] Default 5 gather threads/card (3 cards x 5 = 15 threads on 16-vCPU hosts during parallel load)
    static const int nth = std::max(1, env_int("HY4_LOAD_THREADS", 5));
    char* hbuf = (char*)al.host_buf(2 * (size_t)CH * XQ8_BYTES);
    char* dbuf = (char*)al.device_buf((size_t)CH * XQ8_BYTES, false);
    char* dslab = (char*)al.device_buf((size_t)CH * XQ8_BYTES, false);
    char* tmp = (char*)al.device_buf(XQ8_TMP, false);
    DCHECK(hbuf && dbuf && dslab && tmp, "hy4 slabs: %s: scratch alloc failed (CH=%d)", pre.c_str(), CH);

    cudaEvent_t ev[2];
    for (auto& x : ev) DCK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};

    for (int e0 = 0, bi = 0; e0 < NE; e0 += CH, bi ^= 1) {
        const int n = std::min(CH, NE - e0);
        if (rec[bi]) DCK(cudaEventSynchronize(ev[bi]));  // previous H2D out of hbuf[bi] is done
        char* hb = hbuf + (size_t)bi * CH * XQ8_BYTES;
        {
            const int t_n = std::min(nth, n);
            if (t_n <= 1) {
                for (int b = 0; b < n; b++) xgather_whole_expert(st, pre, e0 + b, hb + (size_t)b * XQ8_BYTES);
            } else {
                std::vector<std::thread> th;
                th.reserve(t_n);
                for (int t = 0; t < t_n; t++)
                    th.emplace_back([&, t] {
                        for (int b = t; b < n; b += t_n)
                            xgather_whole_expert(st, pre, e0 + b, hb + (size_t)b * XQ8_BYTES);
                    });
                for (auto& x : th) x.join();
            }
        }
        DCK(cudaMemcpyAsync(dbuf, hb, (size_t)n * XQ8_BYTES, cudaMemcpyHostToDevice, stream));
        DCK(cudaEventRecord(ev[bi], stream));  // hbuf[bi] safe to reuse once H2D lands
        rec[bi] = true;
        for (int b = 0; b < n; b++) {
            const char* src = dbuf + (size_t)b * XQ8_BYTES;
            char* dst = dslab + (size_t)b * XQ8_BYTES;
            glu_interleave_rows((const int32_t*)src, (const bf16*)(src + XQ8_GU_S),
                                2 * INTER, ELAT, (int32_t*)tmp, (bf16*)(tmp + XQ8_GU_S), stream, 8);
            repack_q8((const int32_t*)tmp, (const bf16*)(tmp + XQ8_GU_S), 2 * INTER, ELAT,
                      (uint4*)dst, (bf16*)(dst + XQ8_GU_S), stream);
            repack_q8((const int32_t*)(src + XQ8_DN_Q), (const bf16*)(src + XQ8_DN_S),
                      ELAT, INTER, (uint4*)(dst + XQ8_DN_Q), (bf16*)(dst + XQ8_DN_S), stream);
        }
        DCK(cudaMemcpyAsync(h_out + (size_t)e0 * XQ8_BYTES, dslab, (size_t)n * XQ8_BYTES,
                            cudaMemcpyDeviceToHost, stream));
    }
    DCK(cudaStreamSynchronize(stream));
    for (auto& x : ev) cudaEventDestroy(x);
    al.release_bufs();
}

namespace {

// Gather TP slice [g0, g0 + ng) of expert e's 6 checkpoint tensors into row-major buffer `out`
// matching glu_interleave_rows(2 * inter_r, ELAT) + repack_q8(2 * inter_r, ELAT) + repack_q8(ELAT, inter_r).
void xgather_slice_expert(SafeTensors& st, const std::string& pre, int e, int g0, int ng, char* out) {
    const int inter_r = ng * GRP;
    const int r0 = g0 * GRP;
    const size_t gu_half_q = (size_t)inter_r * ELAT;
    const size_t gu_half_s = (size_t)inter_r * (ELAT / 128) * 2;
    const size_t gu_s_off = 2 * gu_half_q;
    const size_t dn_q_off = gu_s_off + 2 * gu_half_s;
    const size_t dn_s_off = dn_q_off + (size_t)ELAT * inter_r;

    for (int half = 0; half < 2; half++) {
        const char* proj = half ? "up_proj" : "gate_proj";
        const std::string qn = xtensor_name(pre, e, proj, "packed");
        const std::string sn = xtensor_name(pre, e, proj, "scale");
        const TensorInfo& q = at(st, qn);
        const TensorInfo& s = at(st, sn);
        DCHECK(q.dtype == "I32", "hy4 tp slabs: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
        DCHECK(q.shape[0] == INTER && q.shape[1] == ELAT / 4,
               "hy4 tp slabs: %s is [%lld][%lld], expected [%d][%d]",
               qn.c_str(), q.shape[0], q.shape[1], INTER, ELAT / 4);
        DCHECK(s.dtype == "BF16", "hy4 tp slabs: %s scale dtype %s, expected BF16", sn.c_str(), s.dtype.c_str());
        DCHECK(s.shape[0] == INTER && s.shape[1] == ELAT / 128,
               "hy4 tp slabs: %s is [%lld][%lld], expected [%d][%d]",
               sn.c_str(), s.shape[0], s.shape[1], INTER, ELAT / 128);
        // Contiguous row slice [r0, r0 + inter_r)
        memcpy(out + (size_t)half * gu_half_q, q.data + (size_t)r0 * ELAT, gu_half_q);
        memcpy(out + gu_s_off + (size_t)half * gu_half_s, s.data + (size_t)r0 * (ELAT / 128) * 2, gu_half_s);
    }

    const std::string qn = xtensor_name(pre, e, "down_proj", "packed");
    const std::string sn = xtensor_name(pre, e, "down_proj", "scale");
    const TensorInfo& q = at(st, qn);
    const TensorInfo& s = at(st, sn);
    DCHECK(q.dtype == "I32", "hy4 tp slabs: %s dtype %s, expected I32", qn.c_str(), q.dtype.c_str());
    DCHECK(q.shape[0] == ELAT && q.shape[1] == INTER / 4,
           "hy4 tp slabs: %s is [%lld][%lld], expected [%d][%d]",
           qn.c_str(), q.shape[0], q.shape[1], ELAT, INTER / 4);
    DCHECK(s.dtype == "BF16", "hy4 tp slabs: %s scale dtype %s, expected BF16", sn.c_str(), s.dtype.c_str());
    DCHECK(s.shape[0] == ELAT && s.shape[1] == INTER / 128,
           "hy4 tp slabs: %s is [%lld][%lld], expected [%d][%d]",
           sn.c_str(), s.shape[0], s.shape[1], ELAT, INTER / 128);
    if (ng == NGRP) {
        memcpy(out + dn_q_off, q.data, (size_t)ELAT * INTER);
        memcpy(out + dn_s_off, s.data, (size_t)ELAT * NGRP * 2);
    } else {
        char* dst_q = out + dn_q_off;
        char* dst_s = out + dn_s_off;
        for (int row = 0; row < ELAT; row++) {
            memcpy(dst_q + (size_t)row * inter_r, q.data + (size_t)row * INTER + r0, (size_t)inter_r);
            memcpy(dst_s + (size_t)row * ng * 2, s.data + ((size_t)row * NGRP + g0) * 2, (size_t)ng * 2);
        }
    }
}

}  // namespace

void xload_slice_slabs(SafeTensors& st, const XAlloc& al, const std::string& pre,
                       int g0, int ng, char*& h_out, char*& d_out, char* d_direct_pool,
                       int load_threads, cudaStream_t stream,
                       const int* h_static_slot, const int* h_cold_idx, int ncold) {
    DCHECK(g0 >= 0 && ng >= 1 && g0 + ng <= NGRP, "xload_slice_slabs: bad slice g0=%d ng=%d", g0, ng);
    const int inter_r = ng * GRP;
    const size_t gu_s_off = (size_t)2 * inter_r * ELAT;
    const size_t dn_q_off = gu_s_off + (size_t)2 * inter_r * (ELAT / 128) * 2;
    const size_t dn_s_off = dn_q_off + (size_t)ELAT * inter_r;
    const size_t sl_bytes = dn_s_off + (size_t)ELAT * ng * 2;
    DCHECK(sl_bytes == (size_t)ng * GRP_BYTES, "xload_slice_slabs: sl_bytes mismatch");

    const bool full_vram = (d_direct_pool != nullptr && h_static_slot == nullptr);
    const bool hybrid_split = (d_direct_pool != nullptr && h_static_slot != nullptr);
    const int host_cnt = full_vram ? 0 : (hybrid_split ? ncold : NE);

    if (host_cnt > 0) {
        char* hp = (char*)al.host_groups(host_cnt * ng);
        DCHECK(hp, "hy4 tp slabs: %s: could not pin %d sliced slabs (%.2f GB)",
               pre.c_str(), host_cnt, (double)host_cnt * sl_bytes / 1e9);
        DCK(cudaHostGetDevicePointer((void**)&d_out, hp, 0));
        h_out = hp;
        al.charge_host((size_t)host_cnt * sl_bytes);
    } else {
        h_out = nullptr;
        d_out = nullptr;
    }

    static const int CH = std::max(1, env_int("HY4_LOAD_CHE", 8));
    const int nth = std::max(1, load_threads);
    char* hbuf = (char*)al.host_buf(2 * (size_t)CH * sl_bytes);
    char* dbuf = (char*)al.device_buf((size_t)CH * sl_bytes, false);
    char* dslab = full_vram ? nullptr : (char*)al.device_buf((size_t)CH * sl_bytes, false);
    char* tmp = (char*)al.device_buf(dn_q_off, false);
    DCHECK(hbuf && dbuf && (full_vram || dslab) && tmp, "hy4 tp slabs: %s: scratch alloc failed (CH=%d)",
           pre.c_str(), CH);

    cudaEvent_t ev[2];
    for (auto& x : ev) DCK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};

    for (int e0 = 0, bi = 0; e0 < NE; e0 += CH, bi ^= 1) {
        const int n = std::min(CH, NE - e0);
        if (rec[bi]) DCK(cudaEventSynchronize(ev[bi]));
        char* hb = hbuf + (size_t)bi * CH * sl_bytes;
        const int t_n = std::min(nth, n);
        if (t_n <= 1) {
            for (int b = 0; b < n; b++) xgather_slice_expert(st, pre, e0 + b, g0, ng, hb + (size_t)b * sl_bytes);
        } else {
            std::vector<std::thread> th;
            th.reserve(t_n);
            for (int t = 0; t < t_n; t++)
                th.emplace_back([&, t] {
                    for (int b = t; b < n; b += t_n)
                        xgather_slice_expert(st, pre, e0 + b, g0, ng, hb + (size_t)b * sl_bytes);
                });
            for (auto& x : th) x.join();
        }
        DCK(cudaMemcpyAsync(dbuf, hb, (size_t)n * sl_bytes, cudaMemcpyHostToDevice, stream));
        DCK(cudaEventRecord(ev[bi], stream));
        rec[bi] = true;
        for (int b = 0; b < n; b++) {
            const int e = e0 + b;
            const char* src = dbuf + (size_t)b * sl_bytes;
            const int s_slot = full_vram ? e : (hybrid_split ? h_static_slot[e] : -1);
            char* dst = (s_slot >= 0) ? (d_direct_pool + (size_t)s_slot * sl_bytes)
                                      : (dslab + (size_t)b * sl_bytes);
            glu_interleave_rows((const int32_t*)src, (const bf16*)(src + gu_s_off),
                                2 * inter_r, ELAT, (int32_t*)tmp, (bf16*)(tmp + gu_s_off), stream, 8);
            repack_q8((const int32_t*)tmp, (const bf16*)(tmp + gu_s_off), 2 * inter_r, ELAT,
                      (uint4*)dst, (bf16*)(dst + gu_s_off), stream);
            repack_q8((const int32_t*)(src + dn_q_off), (const bf16*)(src + dn_s_off),
                      ELAT, inter_r, (uint4*)(dst + dn_q_off), (bf16*)(dst + dn_s_off), stream);
            if (s_slot < 0) {
                const int cidx = (hybrid_split && h_cold_idx) ? h_cold_idx[e] : e;
                DCHECK(cidx >= 0 && cidx < host_cnt, "xload_slice_slabs: bad cold_idx %d for e=%d", cidx, e);
                DCK(cudaMemcpyAsync(h_out + (size_t)cidx * sl_bytes, dst, sl_bytes,
                                    cudaMemcpyDeviceToHost, stream));
            }
        }
    }
    DCK(cudaStreamSynchronize(stream));
    for (auto& x : ev) cudaEventDestroy(x);
    al.release_bufs();
}

}  // namespace hy4
