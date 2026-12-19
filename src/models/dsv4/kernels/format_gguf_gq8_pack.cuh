#pragma once
// [d14-200-i2a-wire] device repack of one expert's code arrays between the engine's GGUF block order and the R4s lane
// mapping 1 layout of k_moe_gq8 (gq8_repack on the host), in place, on the caller's stream.
// One block of 1024 threads per super-item (8 x RB rows: 51.2 KB for IQ2_S gate / up, 110.6 KB for IQ3_XXS down, more
// than shared memory holds): every thread first reads its 16-byte pieces of the super-item into registers (up to 7),
// the block synchronises, then every thread writes its pieces to their places in the other layout. The permutation
// stays inside the super-item, so in place is safe. Byte-identical to gq8_repack (gq7_repack(.., ed 0, lm 1, wl 0)).
// The d arrays are not touched. Matrices whose format gq8 does not cover (IQ3_S) are left in GGUF order.
#include <mutex>
#include <string>
#include <vector>

#include "format_gguf_i2a8.cuh"

namespace dsv4 {

// piece i of a super-item: its GGUF-order byte offset; and its R4s offset(s). IQ2_S's (qh, scale) piece (block bytes
// 64..79) goes to two 8-byte pair arrays (bytes interleaved qh, sc), every other piece is a plain 16-byte move.
template <int MF, int NBK>
struct Gq8Map {
    static constexpr int CB = gg_cb(MF), RB = gq6_rb(NBK), GPR = 2 * NBK, NG = RB * GPR, KG = NG / 32;
    static constexpr int IB = RB * NBK * CB, SEG = 32 * gq7_gb(MF), NP = 8 * IB / 16;   // pieces per super-item
    // GGUF piece i -> (w, r, b, o); returns the R4s offset of its 16 B (pair: the offsets of the two 8-B halves)
    __host__ __device__ static void map(int i, int& src, int& d0, int& d1) {
        src = 16 * i;
        const int w = src / IB, rem = src % IB, r = rem / (NBK * CB), b = rem / CB % NBK, o = rem % CB;
        auto dst = [&](int h, int part, int pbytes) -> int {   // group (r, 2b + h) -> segment of its step, lane j
            const int g = r * GPR + 2 * b + h, k = g % KG, j = g / KG;
            return (k * 8 + w) * SEG + part * 512 + pbytes * j;
        };
        d1 = -1;
        if constexpr (MF == XF_IQ2S) {
            if (o < 32) d0 = dst(o / 16, 0, 16);
            else if (o < 64) d0 = dst((o - 32) / 16, 1, 16);
            else { d0 = dst(0, 2, 8); d1 = dst(1, 2, 8); }
        } else if constexpr (MF == XF_IQ3XXS) {
            if (o < 64) d0 = dst(o / 32, (o % 32) / 16, 16);
            else d0 = dst((o - 64) / 16, 2, 16);
        } else {
            d0 = dst(o / 32, (o % 32) / 16, 16);
        }
    }
};
// (qh[0..7], sc[0..7]) <-> pairs (qh[4h + q], sc[4h + q]) for h 0 / 1
__device__ __forceinline__ void gq8_pairs(uint4 v, uint2& p0, uint2& p1) {
    p0.x = __byte_perm(v.x, v.z, 0x5140); p0.y = __byte_perm(v.x, v.z, 0x7362);
    p1.x = __byte_perm(v.y, v.w, 0x5140); p1.y = __byte_perm(v.y, v.w, 0x7362);
}
__device__ __forceinline__ uint4 gq8_unpairs(uint2 p0, uint2 p1) {
    uint4 v;
    v.x = __byte_perm(p0.x, p0.y, 0x6420); v.z = __byte_perm(p0.x, p0.y, 0x7531);
    v.y = __byte_perm(p1.x, p1.y, 0x6420); v.w = __byte_perm(p1.x, p1.y, 0x7531);
    return v;
}
// to_r4s 1: GGUF -> R4s, 0: back. q = the matrix's code array (16-byte aligned), one block per super-item
template <int MF, int NBK>
__global__ void __launch_bounds__(1024, 1) k_gq8_pack(uint8_t* q, int to_r4s, int nsi) {
    using M = Gq8Map<MF, NBK>;
    constexpr int PT = (M::NP + 1023) / 1024;
    for (int si = blockIdx.x; si < nsi; si += gridDim.x) {   // grid-stride (review M1 knob: DSV4_GQ8PACK_GRID)
    uint8_t* base = q + (size_t)si * 8 * M::IB;
    uint4 v[PT];
#pragma unroll
    for (int t = 0; t < PT; t++) {
        const int i = threadIdx.x + 1024 * t;
        if (i >= M::NP) break;
        int src, d0, d1;
        M::map(i, src, d0, d1);
        if (to_r4s) v[t] = *(const uint4*)(base + src);
        else if (d1 < 0) v[t] = *(const uint4*)(base + d0);
        else v[t] = gq8_unpairs(*(const uint2*)(base + d0), *(const uint2*)(base + d1));
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < PT; t++) {
        const int i = threadIdx.x + 1024 * t;
        if (i >= M::NP) break;
        int src, d0, d1;
        M::map(i, src, d0, d1);
        if (!to_r4s) *(uint4*)(base + src) = v[t];
        else if (d1 < 0) *(uint4*)(base + d0) = v[t];
        else {
            uint2 p0, p1;
            gq8_pairs(v[t], p0, p1);
            *(uint2*)(base + d0) = p0;
            *(uint2*)(base + d1) = p1;
        }
    }
    __syncthreads();   // the next super-item's reads after this one's writes (same threads, other bytes: order only)
    }
}
// is matrix format mf with N rows of K covered by gq8 (and so stored in R4s when gq8 is on)
__host__ __device__ inline bool gq8_mat_ok(int mf, int N, int K) {
    return gq6_fmt_ok(mf) && N % (8 * gq6_rb(K / 256)) == 0;
}
// one matrix in place. Grid: one block per super-item (40 / 72), or at most DSV4_GQ8PACK_GRID blocks (grid-stride:
// fewer SMs taken from a decode running beside an admission; review M1, A/B knob, default = one per super-item)
static inline int gq8_pack_grid() {
    static const int g = getenv("DSV4_GQ8PACK_GRID") ? atoi(getenv("DSV4_GQ8PACK_GRID")) : 0;
    return g;
}
inline void gq8_pack_mat(int mf, uint8_t* q, int N, int K, bool to_r4s, cudaStream_t st) {
    if (!gq8_mat_ok(mf, N, K)) return;
    const int nsi = N / (8 * gq6_rb(K / 256)), ng = gq8_pack_grid() > 0 ? std::min(nsi, gq8_pack_grid()) : nsi;
#define GQ8P(MF_, NBK_) k_gq8_pack<MF_, NBK_><<<ng, 1024, 0, st>>>(q, to_r4s ? 1 : 0, nsi)
    if (K == D) {
        if (mf == XF_IQ2S) GQ8P(XF_IQ2S, D / 256); else if (mf == XF_IQ3XXS) GQ8P(XF_IQ3XXS, D / 256); else GQ8P(XF_IQ2XXS, D / 256);
    } else if (K == INTER) {
        if (mf == XF_IQ2S) GQ8P(XF_IQ2S, INTER / 256); else if (mf == XF_IQ3XXS) GQ8P(XF_IQ3XXS, INTER / 256); else GQ8P(XF_IQ2XXS, INTER / 256);
    }
#undef GQ8P
    DCK(cudaGetLastError());   // review N1: a launch error here, not at some later call
}
// does gq8 hold any matrix of expert format xf in R4s (review M2: else the prefill keeps its fused kernels)
inline bool gq8_fmt_any(XFmt xf) {
    if (!is_gg(xf)) return false;
    const int N[3] = {INTER, INTER, D}, K[3] = {D, D, INTER};
    for (int m = 0; m < 3; m++)
        if (gq8_mat_ok(mat_fmt(xf, m), N[m], K[m])) return true;
    return false;
}
// one expert (format xf, bytes at p) in place: every covered matrix
inline void gq8_pack_expert(XFmt xf, uint8_t* p, bool to_r4s, cudaStream_t st) {
    if (!is_gg(xf)) return;
    MatView mv[3];
    expert_views(xf, p, mv);
    const int N[3] = {INTER, INTER, D}, K[3] = {D, D, INTER};
    for (int m = 0; m < 3; m++) gq8_pack_mat(mat_fmt(xf, m), (uint8_t*)mv[m].q, N[m], K[m], to_r4s, st);
}
// host: the same in place on a host copy (CPU-lane code must never see R4s; used by tests)
inline void gq8_pack_expert_host(XFmt xf, uint8_t* p) {
    if (!is_gg(xf)) return;
    MatView mv[3];
    expert_views(xf, p, mv);
    const int N[3] = {INTER, INTER, D}, K[3] = {D, D, INTER};
    for (int m = 0; m < 3; m++)
        if (gq8_mat_ok(mat_fmt(xf, m), N[m], K[m]))
            gq8_repack(mat_fmt(xf, m), mv[m].q, (const uint8_t*)mv[m].s, N[m], K[m], (uint8_t*)mv[m].q);
}


// host, in place: R4s -> GGUF order of every covered matrix (a pool slot's bytes copied to the host: the host copies
// and the CPU lane are always in GGUF order)
template <int MF, int NBK>
inline void gq8_unpack_mat_host(uint8_t* q, int N, std::vector<uint8_t>& tmp) {
    using M = Gq8Map<MF, NBK>;
    const int nsi = N / (8 * M::RB);
    tmp.resize(8 * M::IB);
    for (int si = 0; si < nsi; si++) {
        uint8_t* base = q + (size_t)si * 8 * M::IB;
        for (int i = 0; i < M::NP; i++) {
            int src, d0, d1;
            M::map(i, src, d0, d1);
            if (d1 < 0) memcpy(tmp.data() + src, base + d0, 16);
            else
                for (int c = 0; c < 4; c++) {   // pairs (qh, sc) of halves 0 / 1 -> qh[0..7], sc[0..7]
                    tmp[src + c] = base[d0 + 2 * c];
                    tmp[src + 8 + c] = base[d0 + 2 * c + 1];
                    tmp[src + 4 + c] = base[d1 + 2 * c];
                    tmp[src + 12 + c] = base[d1 + 2 * c + 1];
                }
        }
        memcpy(base, tmp.data(), 8 * M::IB);
    }
}
inline void gq8_unpack_expert_host(XFmt xf, uint8_t* p) {
    if (!is_gg(xf)) return;
    static thread_local std::vector<uint8_t> tmp;
    MatView mv[3];
    expert_views(xf, p, mv);
    const int N[3] = {INTER, INTER, D}, K[3] = {D, D, INTER};
    for (int m = 0; m < 3; m++) {
        const int mf = mat_fmt(xf, m);
        if (!gq8_mat_ok(mf, N[m], K[m])) continue;
        uint8_t* q = (uint8_t*)mv[m].q;
#define GQ8U(MF_, NBK_) gq8_unpack_mat_host<MF_, NBK_>(q, N[m], tmp)
        if (K[m] == D) {
            if (mf == XF_IQ2S) GQ8U(XF_IQ2S, D / 256); else if (mf == XF_IQ3XXS) GQ8U(XF_IQ3XXS, D / 256); else GQ8U(XF_IQ2XXS, D / 256);
        } else {
            if (mf == XF_IQ2S) GQ8U(XF_IQ2S, INTER / 256); else if (mf == XF_IQ3XXS) GQ8U(XF_IQ3XXS, INTER / 256); else GQ8U(XF_IQ2XXS, INTER / 256);
        }
#undef GQ8U
    }
}

// R4s byte offset (from the matrix's code array) of GGUF block byte o of block kb of `row`; o must not be in IQ2_S's
// (qh, scale) bytes 64..79 (gq8_r4s_qhsc)
template <int MF, int NBK>
__device__ __forceinline__ size_t gq8_r4s_off(int row, int kb, int o) {
    using M = Gq8Map<MF, NBK>;
    const int si = row / (8 * M::RB), w = row % (8 * M::RB) / M::RB, r = row % M::RB;
    int part, pb = 16, h;
    if constexpr (MF == XF_IQ2S) { h = (o & 31) / 16; part = o / 32; }
    else if constexpr (MF == XF_IQ3XXS) {
        if (o < 64) { h = o / 32; part = (o % 32) / 16; } else { h = (o - 64) / 16; part = 2; }
    } else { h = o / 32; part = (o % 32) / 16; }
    const int g = r * M::GPR + 2 * kb + h, k = g % M::KG, j = g / M::KG;
    return (size_t)si * 8 * M::IB + (size_t)(k * 8 + w) * M::SEG + part * 512 + pb * j + (o & 15);
}
// IQ2_S: qh (sc = 0) / scale (sc = 1) byte of sub-block k (0..7) of block kb of `row`
template <int NBK>
__device__ __forceinline__ size_t gq8_r4s_qhsc(int row, int kb, int k, int sc) {
    using M = Gq8Map<XF_IQ2S, NBK>;
    const int si = row / (8 * M::RB), w = row % (8 * M::RB) / M::RB, r = row % M::RB;
    const int g = r * M::GPR + 2 * kb + k / 4, kk = g % M::KG, j = g / M::KG;
    return (size_t)si * 8 * M::IB + (size_t)(kk * 8 + w) * M::SEG + 1024 + 8 * j + 2 * (k & 3) + sc;
}
// [d14-200-i2a-wire] prefill dequant of a matrix held in R4s (a pool slot when gq8 is on): the same values as
// k_deq_gg4 (gg_sub8's operations on the same bytes, read through the R4s map), 8 weights per thread
template <int MF, int NBK>
__global__ void __launch_bounds__(256) k_deq_gq8(const uint8_t* q, const __half* ds, int N, const uint8_t* grids, bf16* out) {
    __shared__ __align__(16) uint32_t sgrid[2048];
    gg_load_grid<MF>(grids, sgrid);
    const size_t nt = (size_t)N * NBK * 256 / 8;
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < nt; t += (size_t)gridDim.x * blockDim.x) {
        const size_t u = t >> 2, b = u >> 3;
        const int k = (int)(u & 7), h = (int)(t & 3), row = (int)(b / NBK), kb = (int)(b % NBK);
        float w[8];
        if constexpr (MF == XF_IQ2XXS) {
            const uint2 v = *(const uint2*)(q + gq8_r4s_off<MF, NBK>(row, kb, 8 * k));
            const float db = (0.5f + (float)(v.y >> 28)) * 0.25f;
            const uint2 g = ((const uint2*)sgrid)[(v.x >> (8 * h)) & 255];
            const uint32_t s = gg_sign8((v.y >> (7 * h)) & 127);
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = gg_sgn(db * gg_u8f(j < 4 ? g.x : g.y, j & 3), s, j);
        } else if constexpr (MF == XF_IQ3XXS) {
            const uint2 v = *(const uint2*)(q + gq8_r4s_off<MF, NBK>(row, kb, 8 * k));
            const uint32_t aux = *(const uint32_t*)(q + gq8_r4s_off<MF, NBK>(row, kb, 64 + 4 * k));
            const float db = (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t* G = sgrid;
#pragma unroll
            for (int ii = 0; ii < 2; ii++) {
                const int i = 2 * h + ii;
                const uint32_t g = G[((i < 4 ? v.x : v.y) >> (8 * (i & 3))) & 255];
                const uint32_t s = gg_sign8((aux >> (7 * (i / 2))) & 127) >> (4 * (i & 1));
#pragma unroll
                for (int j = 0; j < 4; j++) w[4 * ii + j] = gg_sgn(db * gg_u8f(g, j), s, j);
            }
        } else {   // IQ2_S
            const uint32_t qs = *(const uint32_t*)(q + gq8_r4s_off<MF, NBK>(row, kb, 4 * k));
            const uint32_t sg = *(const uint32_t*)(q + gq8_r4s_off<MF, NBK>(row, kb, 32 + 4 * k));
            const uint32_t qh = q[gq8_r4s_qhsc<NBK>(row, kb, k, 0)], sc = q[gq8_r4s_qhsc<NBK>(row, kb, k, 1)];
            const uint2 g = ((const uint2*)sgrid)[((qs >> (8 * h)) & 255) | (((qh >> (2 * h)) & 3) << 8)];
            const float db = (0.5f + (float)(h < 2 ? sc & 15 : sc >> 4)) * 0.25f;
            const uint32_t s = (sg >> (8 * h)) & 255;
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = gg_sgn(db * gg_u8f(j < 4 ? g.x : g.y, j & 3), s, j);
        }
        const float d = __half2float(ds[b]);
        uint4 o;
        bf162 p0 = __floats2bfloat162_rn(w[0] * d, w[1] * d), p1 = __floats2bfloat162_rn(w[2] * d, w[3] * d);
        bf162 p2 = __floats2bfloat162_rn(w[4] * d, w[5] * d), p3 = __floats2bfloat162_rn(w[6] * d, w[7] * d);
        o.x = *(uint32_t*)&p0; o.y = *(uint32_t*)&p1; o.z = *(uint32_t*)&p2; o.w = *(uint32_t*)&p3;
        *(uint4*)(out + t * 8) = o;
    }
}
// dequant of a matrix that is in R4s when covered (gq8 on, pool slot), else gg_deq_launch on GGUF order
inline void gq8_deq_launch(int mf, const uint8_t* q, const void* s, int N, int K, const uint8_t* grids, bf16* out,
                           cudaStream_t st) {
    if (!gq8_mat_ok(mf, N, K)) return gg_deq_launch(mf, q, s, N, K, grids, out, st);
    const __half* ds = (const __half*)s;
    const unsigned nb4 = (unsigned)std::min<size_t>(((size_t)N * K / 8 + 255) / 256, 82 * 6);
#define GQ8D(MF_, NBK_) k_deq_gq8<MF_, NBK_><<<nb4, 256, 0, st>>>(q, ds, N, grids, out)
    if (K == D) {
        if (mf == XF_IQ2S) GQ8D(XF_IQ2S, D / 256); else if (mf == XF_IQ3XXS) GQ8D(XF_IQ3XXS, D / 256); else GQ8D(XF_IQ2XXS, D / 256);
    } else {
        if (mf == XF_IQ2S) GQ8D(XF_IQ2S, INTER / 256); else if (mf == XF_IQ3XXS) GQ8D(XF_IQ3XXS, INTER / 256); else GQ8D(XF_IQ2XXS, INTER / 256);
    }
#undef GQ8D
    DCK(cudaGetLastError());   // review N1
}
// [d14-200-i2a-wire] review L4 (DSV4_GQ8CHK): does the device slot p (R4s) hold exactly the GGUF-order bytes ref of an
// expert of format xf? The slot is copied to the host (synchronous: debug only), unpacked there and compared;
// returns the first differing byte offset, or -1
inline long gq8_slot_check(XFmt xf, const uint8_t* p, const uint8_t* ref, bool ref_on_device) {
    const size_t n = expert_bytes(xf);
    std::vector<uint8_t> a(n), b(n);
    DCK(cudaDeviceSynchronize());
    DCK(cudaMemcpy(a.data(), p, n, cudaMemcpyDeviceToHost));
    if (ref_on_device) DCK(cudaMemcpy(b.data(), ref, n, cudaMemcpyDeviceToHost));
    else memcpy(b.data(), ref, n);
    gq8_unpack_expert_host(xf, a.data());
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i]) return (long)i;
    return -1;
}

// [d14-200-i2a-wire] DSV4_GQ8CHK, stream-ordered (fix of the 3-GPU gate crash, run K): the first version synchronised
// every card (cudaDeviceSynchronize) after each repack. The engine keeps kernels in flight that wait on host-mapped
// flags or on peer ring words set later by the host thread that is now blocked in that sync (k_hwait, ll_wait, the
// CPU-lane combine); they hit their %globaltimer bound and __trap ("unspecified launch failure"). The checker never
// waits: each check copies the slot (and a device source) to pinned host buffers on the stream of the repack, records
// an event there, keeps a copy of a host source, and is verified later, when a poll finds the event complete
// (cudaEventQuery). With no free buffer the check is skipped and counted. The pinned buffers are allocated by init() at
// start: cudaHostAlloc can synchronise the device, the same hang (the regression test caught exactly that).
class Gq8Chk {
  public:
    struct Fail { std::string site; int l; long off; };
    // the pinned buffers, at start (cudaHostAlloc may synchronise the device: never while the engine runs)
    void init() {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < NB; i++)
            if (!slot_[i]) {
                DCK(cudaHostAlloc((void**)&slot_[i], cap_, cudaHostAllocPortable));
                DCK(cudaHostAlloc((void**)&srcd_[i], cap_, cudaHostAllocPortable));
            }
    }
    // after the repack of slot p (expert format xf), on stream st of device dev (src: the GGUF-order bytes copied in)
    void add(XFmt xf, const uint8_t* p, const uint8_t* src, bool src_dev, cudaStream_t st, int dev, const char* site, int l) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = expert_bytes(xf);
        int b = -1;
        for (int i = 0; i < NB; i++)
            if (!busy_[i]) { b = i; break; }
        if (b < 0 || n > cap_ || !slot_[b]) { skipped_++; return; }
        int cur;
        DCK(cudaGetDevice(&cur));
        DCK(cudaSetDevice(dev));
        Item it{xf, n, b, src_dev, site, l, nullptr, {}};
        DCK(cudaMemcpyAsync(slot_[b], p, n, cudaMemcpyDefault, st));
        if (src_dev) DCK(cudaMemcpyAsync(srcd_[b], src, n, cudaMemcpyDefault, st));
        else it.src.assign(src, src + n);
        DCK(cudaEventCreateWithFlags(&it.ev, cudaEventDisableTiming));
        DCK(cudaEventRecord(it.ev, st));
        DCK(cudaSetDevice(cur));
        busy_[b] = true;
        pend_.push_back(std::move(it));
    }
    // verify every finished check (never waits); returns false + the first failure
    bool poll(Fail* f) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < pend_.size();) {
            Item& it = pend_[i];
            const cudaError_t e = cudaEventQuery(it.ev);
            if (e == cudaErrorNotReady) { i++; continue; }
            DCK(e);
            std::vector<uint8_t> a(slot_[it.buf], slot_[it.buf] + it.n);
            gq8_unpack_expert_host(it.xf, a.data());
            const uint8_t* ref = it.src_dev ? srcd_[it.buf] : it.src.data();
            long off = -1;
            for (size_t k = 0; k < it.n; k++)
                if (a[k] != ref[k]) { off = (long)k; break; }
            DCK(cudaEventDestroy(it.ev));
            busy_[it.buf] = false;
            done_++;
            if (off >= 0) {
                *f = Fail{it.site, it.l, off};
                pend_.erase(pend_.begin() + i);
                return false;
            }
            pend_.erase(pend_.begin() + i);
        }
        return true;
    }
    long done() const { return done_; }
    long skipped() const { return skipped_; }
    size_t pending() { std::lock_guard<std::mutex> lk(mu_); return pend_.size(); }

  private:
    static constexpr int NB = 6;   // checks in flight (2 pinned buffers of one expert each)
    struct Item { XFmt xf; size_t n; int buf; bool src_dev; std::string site; int l; cudaEvent_t ev; std::vector<uint8_t> src; };
    std::mutex mu_;
    std::vector<Item> pend_;
    uint8_t* slot_[NB] = {};
    uint8_t* srcd_[NB] = {};
    bool busy_[NB] = {};
    size_t cap_ = 14u << 20;   // > the largest expert (IQ3_S down: 12.6 MB)
    long done_ = 0, skipped_ = 0;
};

// load every gq8 kernel the engine can launch (lazy module loading: a first launch mid-run loads the module; done at
// start like fx_warm / fxm_warm). The engine's instance: gq8_launch<2, 0, 0, 0> (MINB 2, DVD 0, WL 0, EQ 0)
template <int MF, int NBK>
inline void gq8_warm_mf() {
    cudaFuncAttributes a;
    DCK(cudaFuncGetAttributes(&a, k_gq8_pack<MF, NBK>));
    DCK(cudaFuncGetAttributes(&a, k_deq_gq8<MF, NBK>));
    DCK(cudaFuncGetAttributes(&a, k_moe_gq8<MF, NBK, 2, MF == XF_IQ3XXS ? 0 : 1, 1, 0, 0, 1, 1>));
    DCK(cudaFuncGetAttributes(&a, k_moe_gq8<MF, NBK, 2, MF == XF_IQ3XXS ? 0 : 1, 2, 0, 0, 1, 1>));
    DCK(cudaFuncGetAttributes(&a, k_moe_gq8<MF, NBK, 2, MF == XF_IQ3XXS ? 0 : 1, 4, 0, 0, 1, 1>));
}
inline void gq8_warm() {
    gq8_warm_mf<XF_IQ2S, D / 256>(); gq8_warm_mf<XF_IQ3XXS, D / 256>(); gq8_warm_mf<XF_IQ2XXS, D / 256>();
    gq8_warm_mf<XF_IQ2S, INTER / 256>(); gq8_warm_mf<XF_IQ3XXS, INTER / 256>(); gq8_warm_mf<XF_IQ2XXS, INTER / 256>();
}

}  // namespace dsv4
