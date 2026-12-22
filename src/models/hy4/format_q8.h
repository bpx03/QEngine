#pragma once
// Hy4 routed-expert group loader: a compressed-tensors INT8 checkpoint (pack-quantized,
// group 128, BF16 scales) -> the engine's expert-group slabs.
//
// This is a transcription of Worker::load_groups (src/flash/flash.cu) onto Hy4's expert
// geometry. The residency model is Flash-Next's and nothing else: one local index space per
// card, groups [0, ndev) resident in VRAM and groups [ndev, ndev + ncold) in mapped pinned
// host RAM, both in the identical ExpertLayout<8> slab so the kernels read either tier
// through the same stride (grp_ptr / cold_h). No second expert encoding is introduced:
// XFmt is DSV4's whole-expert host pool, which Hy4 does not use and does not need.
//
// Two deliberate differences from a line-for-line copy, both confined to this file:
//   - the checkpoint stores one tensor pair per (expert, projection) instead of a fused
//     per-layer gate_up_proj / down_proj, so the gather resolves 3 x NE tensor names per
//     layer rather than indexing rows of two big tensors;
//   - the checkpoint's weight_scale is BF16, the same dtype Q8 keeps its scales in
//     (q8_layout.h), so the gather copies the scale bytes and only asserts the dtype. The
//     assert is what keeps a pack of some other dtype from being reinterpreted as bf16 and
//     yielding plausible-looking wrong scales -- an earlier revision of this pack stored F16
//     and needed a converter here; the quantizer was corrected instead.
//
// Hy4's shared expert is not in the group space: shared_experts.* and the
// routed_expert_{down,up}_proj pair stay BF16 in the checkpoint (they are quantized by
// nothing), so Flash-Next's (NE + 1) * NGRP becomes NE * NGRP here.
//
// Layout and arithmetic: src/hy4/hy4.h (ExpertLayout<8>, GRP / NGRP / ELAT), verified
// against an fp64 whole-expert reference by tests/test_hy4_group.py.
#include "../../common/load_safetensors.h"  // the interface takes SafeTensors&; as in flash.h, included, not forward-declared
#include "engine.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace hy4 {

// ---- residency
// One MoE layer's routed experts on one card. Mirrors the resident / cold fields of
// flash.h's Layer, sized by ExpertLayout<8> rather than Flash-Next's INT4 group.
struct XGroups {
    char* groups = nullptr;    // resident local groups, stride GRP_BYTES (device memory)
    int ndev = 0;              // [0, ndev) -> groups
    char* hgroups = nullptr;   // cold groups, device address of the pinned host range
    char* hgroups_h = nullptr; // the same, host address: the overflow tier
    int ncold = 0;             // [ndev, ndev + ncold) -> hgroups
    int* gmap = nullptr;       // device: group (e * NGRP + g) -> local index, or -1 (another card's)
    size_t host_bytes = 0;     // bytes of the pinned tier, for the engine's host accounting
};

// Allocation and residency, injected rather than called directly. The signatures follow
// src/flash/flash.cu's load_groups, which is the pattern being transcribed.
//
// These are seams to implement, NOT existing Hy4 functions to adapt. src/hy4 is a renamed
// copy of src/dsv4 and has none of the Flash-Next helpers this mirrors: grepping the fork for
// pin_host / dalloc / vmm_groups / struct Plan / gcard returns nothing, only struct Layer
// (hy4.cu:153) and an lz_vmm flag. So wiring this in means adding a group-tier allocator and a
// placement decision to the Hy4 engine, not binding six pointers -- and gcard/cold have no
// producer yet either. Sizing that work needs the struct Layer read plus DSV4's expert load
// path (which the fork still carries, renamed), since Hy4 rejected DSV4's whole-expert XFmt
// pool and so has no host tier for experts at all.
//
// device_groups: VMM-backed where possible, so resident groups can be spilled to host later.
// host_groups: pinned and mapped, on the NUMA node of `device`. device_buf / host_buf: the
// gather's scratch. charge_host: the engine's host accounting. release_bufs: once per layer.
struct XAlloc {
    void* (*device_groups)(int n, const std::vector<double>& hot);  // nullptr: not available
    void* (*host_groups)(int n);           // pinned + mapped, stride GRP_BYTES
    void* (*device_buf)(size_t bytes, bool zero);   // zero: the repack's output buffers
    void* (*host_buf)(size_t bytes);                // pinned staging, double buffered
    void (*charge_host)(size_t bytes);
    void (*release_bufs)();                         // the staging and scratch, once per layer
    int device;  // the card whose NUMA node the cold tier is pinned near
    // [hy4-optb] what the cold tier holds. false (Hy4's choice): the checkpoint's own row-major
    // gather record, which the CPU lane can read with a contiguous int8 load. true (Flash-Next's):
    // the Q8 slab, so a GPU can read cold groups in place through the same stride as resident ones.
    // The slab is an MMA fragment layout (q8_layout.h: [N/16][K/32][32 lanes][uint4], bytes permuted
    // {0, 8, 1, 9}), so reading it on a CPU costs a per-word gather and loses vectorization -- which
    // is why the lane gets the gather record and the pool repacks on admission instead. Set this
    // true to restore Flash-Next's tier if the admission repack ever costs more than it saves.
    bool cold_slab = false;
};

// Local groups of one layer under a plan: the entries of gcard that name this rank.
int xgroups_count(const std::vector<int>& gcard, int rank);

// Load one layer's routed experts into X. pre is the layer's tensor prefix ("model.layers.7.").
// cold: per-group residency flag from the engine's policy -- a group that is both local and
// cold goes to the pinned tier instead of VRAM. Groups whose gcard is another rank stay -1.
// hot: per-resident-group router prior for the VMM tiers (empty: uniform).
// Returns with `stream` synchronized: the staging scratch is reused by the next layer.
void xgroups_load(SafeTensors& st, XGroups& X, const XAlloc& al, const std::string& pre, int rank,
                  const std::vector<int>& gcard, const std::vector<unsigned char>& cold,
                  const std::vector<double>& hot, cudaStream_t stream);

// The tensor names of one (expert, projection): <pre>mlp.experts.<e>.<proj>.weight_<leaf>
std::string xtensor_name(const std::string& pre, int e, const char* proj, const char* leaf);

// Fault the layer's expert tensors into the page cache before the gather: the per-group row
// copies alone read the file in strided 4 KB pieces, ~1.4 GB/s uncached (prefetch_experts).
void xgroups_prefetch(SafeTensors& st, const std::string& pre);

// The gather of one group into its staging record, exported for the unit test.
void xgather_group(SafeTensors& st, const std::string& pre, int k, char* out);

// [hy4-q8stage] Fill one Q8 expert slot from a host gather record, repacking on the way in.
// With the cold tier holding gather records (XAlloc::cold_slab false) the GPU cannot read a
// host copy directly, so prefill staging and pool admission both come through here. The body
// is the same glu_interleave_rows / repack_q8 pair xgroups_load runs for resident groups, so
// the two paths cannot drift apart.
//   hsrc   host, NGRP * GRP_BYTES of gather records (W.hx[e])
//   slot   device, NGRP * GRP_BYTES of slab -- what the kernels read
//   raw    device scratch, NGRP * GRP_BYTES: the H2D landing zone
//   tmp    device scratch, ExpertLayout<8>::gate_q + gate_s: glu_interleave_rows' output
// Everything is enqueued on `stream`, so raw and tmp may be reused by the next call on that
// same stream and must NOT be shared across streams.
void xq8_admit(const uint8_t* hsrc, char* slot, char* raw, char* tmp, cudaStream_t stream);

// [hy4-q8stage] Fill one WHOLE-EXPERT Q8 slab from a host gather record. A pool slot is NGRP
// group slabs because that is what the residency tier and gmap address; a prefill staging buffer
// is scratch, so it holds the expert as two matrices instead and the read site is then two
// gemm_w4 calls (gate_up [2*INTER][ELAT] with the GLU tile order, down [ELAT][INTER]) rather
// than twenty-four. Byte offsets inside `slab`:
//   0                                        gate_up codes   2 * INTER * ELAT
//   XQ8_GU_S = 2 * INTER * ELAT              gate_up scales  2 * INTER * (ELAT / 128) * 2
//   XQ8_DN_Q = XQ8_GU_S + the scales         down codes      ELAT * INTER
//   XQ8_DN_S = XQ8_DN_Q + ELAT * INTER       down scales     ELAT * (INTER / 128) * 2
// The total is NGRP * GRP_BYTES, the same bytes rearranged, so a staging buffer sized for an
// expert fits either shape.
//   hsrc host, NGRP * GRP_BYTES   slab device, NGRP * GRP_BYTES (the output)
//   raw  device scratch, NGRP * GRP_BYTES: the H2D landing zone
//   rearr device scratch, NGRP * GRP_BYTES: the row-major whole expert
//   tmp  device scratch, XQ8_GU_S + the gate_up scale bytes: glu_interleave_rows' output
// All enqueued on `stream`; rearr and tmp may be shared by callers on that same stream only.
constexpr size_t XQ8_GU_S = (size_t)2 * INTER * ELAT;
constexpr size_t XQ8_DN_Q = XQ8_GU_S + (size_t)2 * INTER * (ELAT / 128) * 2;
constexpr size_t XQ8_DN_S = XQ8_DN_Q + (size_t)ELAT * INTER;
constexpr size_t XQ8_BYTES = XQ8_DN_S + (size_t)ELAT * (INTER / 128) * 2;
constexpr size_t XQ8_TMP = XQ8_DN_Q;   // codes + scales of the gate_up half
static_assert(XQ8_BYTES == (size_t)NGRP * GRP_BYTES, "the rearrange is a permutation");
void xq8_stage(const uint8_t* hsrc, char* slab, char* raw, char* rearr, char* tmp, cudaStream_t stream);

// [hy4-p2a] Load one layer's NE routed experts directly into a pinned+mapped host arena of
// pre-repacked WHOLE-EXPERT Q8 slabs (stride XQ8_BYTES, byte-for-byte identical to xq8_stage's
// output). Reads each expert's 6 contiguous checkpoint tensors, repacks once on the GPU via
// glu_interleave_rows + repack_q8, and writes finished slabs into pinned host RAM (h_out) with
// its mapped device alias (d_out). After load, VRAM pool slots and host RAM share the exact same
// layout, so prefill staging and pool admissions are plain async cudaMemcpyAsync (and decode can
// optionally read d_out directly with zero copy).
void xload_whole_slabs(SafeTensors& st, const XAlloc& al, const std::string& pre,
                       char*& h_out, char*& d_out, cudaStream_t stream);

// [hy4-f2] One matrix of a whole-expert Q8 slab against bf16 activations: INT8 weights, 16-bit
// activations, which is what this checkpoint is (W8A16). Runs the Q8 GEMV in row blocks, reading
// the ExpertLayout<8> slab in place, so nothing is dequantized into a bf16 staging matrix first.
// The tensor-core Q8 GEMM is not used; see the note at the call for why, and what it would take.
//   down false: gate_up, n = 2 * INTER, k = ELAT, c is [m][2 * INTER] float
//   down true : down,    n = ELAT,      k = INTER, c is [m][ELAT] float
// W4::glu stays false. Its epilogue computes silu(gate) * up and writes bf16, with neither Hy4's
// swiglu_limit clamp nor the router weight, and k_glu_rows applies both of those to fp32 rows.
// [hy4-tp] Load one layer's NE routed experts' TP slice [g0, g0 + ng) into pre-repacked Q8 slice
// slabs (stride sl_bytes = ng * GRP_BYTES, inter_r = ng * GRP).
// Supports three modes:
//   1. d_direct_pool != nullptr && h_static_slot == nullptr: 100% VRAM residency (0 host RAM).
//   2. d_direct_pool != nullptr && h_static_slot != nullptr: static-pinned experts (h_static_slot[e] >= 0)
//      are repacked directly into d_direct_pool + h_static_slot[e] * sl_bytes (0 host RAM); remaining
//      ncold experts (h_cold_idx[e] >= 0) are repacked contiguously into pinned h_out[ncold][sl_bytes].
//   3. d_direct_pool == nullptr: all NE experts repacked into pinned h_out[NE][sl_bytes].
void xload_slice_slabs(SafeTensors& st, const XAlloc& al, const std::string& pre,
                       int g0, int ng, char*& h_out, char*& d_out, char* d_direct_pool,
                       int load_threads, cudaStream_t stream,
                       const int* h_static_slot = nullptr, const int* h_cold_idx = nullptr,
                       int ncold = NE);

// [hy4-tp] Initialize per-device Q8 GEMV workspace (must be called once per active CUDA device).
void xq8_init_device();

// [hy4-v2] Disable online GEMM autotuner and pre-reserve thread-local GEMM scratch on g_dev_gemm[dev]
// BEFORE sizing dpool so gemm_w4 / gemm_w4_i8 never OOM at runtime.
void xq8_reserve_gemm_ws(int dev, int max_m, int max_k);

// [hy4-v2] Repack row-major compressed-tensors I32 packed + BF16 g128 scales into Q8 MMA layout.
void xq8_repack(const int32_t* d_packed, const bf16* d_scale, int N, int K,
                uint4* d_q, bf16* d_s, cudaStream_t stream);

// [hy4-v2] CUDA-Graph safe Q8 decode GEMV (1 <= m <= 64, single kernel launch, zero host sync).
void xq8_linear_gemv(const uint4* q, const bf16* s, int N, int K,
                     const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream);

// [hy4-v2] Thread-safe W8A16/W8A8 GEMM wrapper for arbitrary repacked Q8 linear weights (Phase 2).
void xq8_linear_gemm(int dev, const uint4* q, const bf16* s, int N, int K,
                     const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream);

// [hy4-tp] W8A16/W8A8 GEMM for one matrix of a TP-sliced Q8 expert slab (inter_r = ng * GRP).
// Set already_on_worker=true when called inside xq8_run_on_dev() to avoid per-expert CV wakeups.
void xq8_slice_gemm(const char* slab, int inter_r, size_t gu_s_off, size_t dn_q_off, size_t dn_s_off,
                    bool down, const bf16* x, int ldx, float* c, int ldc, int m, cudaStream_t stream,
                    bool already_on_worker = false, bool force_gemm = false);

// [hy4-v2] Execute a batch of GEMM launches on dev's persistent worker thread (1 wakeup per layer).
void xq8_run_on_dev(int dev, const std::function<void()>& fn);

void xq8_expert_gemm(const char* slab, bool down, const bf16* x, int ldx, float* c, int ldc, int m,
                     cudaStream_t stream);

}  // namespace hy4
