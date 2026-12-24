#include "engine.h"
#include "archive.h"
#include "kernels.cuh"
#include "dflash.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>

#include "../../common/load_safetensors.h"
#include "../../common/steer.h"

namespace glimmer {

namespace {

constexpr int kGlimmerChunk = 2048;  // max prefill rows per pass (runtime tunable via GLIMMER_CHUNK)

#define CUBLAS_CHECK(x)                                                            \
    do {                                                                           \
        cublasStatus_t st__ = (x);                                                 \
        CHECK(st__ == CUBLAS_STATUS_SUCCESS, "cublas error %d at %s:%d", (int)st__, __FILE__, __LINE__); \
    } while (0)

// Simple reusable host thread barrier (no C++20 <barrier> libstdc++ quirks needed)
class HostBarrier {
public:
    explicit HostBarrier(int n) : n_(n) {}
    void wait() {
        if (n_ <= 1) return;
        std::unique_lock<std::mutex> lk(mu_);
        int g = gen_;
        if (++cnt_ == n_) {
            cnt_ = 0;
            gen_++;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return gen_ != g; });
        }
    }
private:
    int n_ = 1, cnt_ = 0, gen_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

struct LayerW {
    bool is_swa = true;
    bf16* in_norm = nullptr;
    bf16* post_attn_norm = nullptr;
    bf16* pre_ffn_norm = nullptr;
    bf16* post_ffn_norm = nullptr;
    FQ4 qkvg;      // [2*nq_l*128 + 2*nkv_l*128, H]
    FQ4 o_proj;    // [H, nq_l*128]
    FQ4 mlp_gate;  // [I_l, H]
    FQ4 mlp_up;    // [I_l, H]
    FQ4 mlp_down;  // [H, I_l]
    bf16* k_cache = nullptr;      // [kv_cap][nkv_l][128] (SWA or BF16 global)
    bf16* v_cache = nullptr;      // [kv_cap][nkv_l][128]
    uint16_t* k_q4 = nullptr;     // [kv_cap][nkv_l][32]  (Q4 g32 global KV)
    __half2* k_q4_meta = nullptr; // [kv_cap][nkv_l][4]
    uint16_t* v_q4 = nullptr;     // [kv_cap][nkv_l][32]
    __half2* v_q4_meta = nullptr; // [kv_cap][nkv_l][4]
    int kv_cap = 0;
};

struct Worker {
    int rank = 0;
    int dev = 0;
    int ngpu = 1;
    const Config* cfg = nullptr;
    int max_ctx = 0;
    int num_slots = 1;
    int max_pages = 0;
    int num_pages = 0;
    bool use_kv4 = false;

    // Sharding dimensions
    int nq_b = 0, nq_l = 0;
    int nkv_b = 0, nkv_l = 0;
    int i_b = 0, i_l = 0;
    int v_b = 0, v_l = 0;
    int qkvg_rows = 0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Model weights
    FQ4 embed;
    FQ4 lm_head;
    bf16* final_norm = nullptr;
    double* inv_freq = nullptr;  // [64]
    std::vector<LayerW> layers;

    // Activation & scratch buffers
    int* d_tokens = nullptr;        // [kGlimmerChunk]
    int* d_img_rows = nullptr;      // [kGlimmerChunk] Tier 9 image scatter row indices
    DecodeArgs* d_args = nullptr;   // [1] device args for graphed decode / P2P seq
    DecodeArgs* h_args = nullptr;   // [1] pinned host args
    BatchArgs* d_bargs = nullptr;   // [1] device args for multi-slot batched decode
    BatchArgs* h_bargs = nullptr;   // [1] pinned host args
    int* d_page_table = nullptr;    // [num_slots * max_pages] global KV page table
    ValIdx* h_argmax_pin = nullptr; // [kMaxSlots] pinned host readback
    ValIdx* h_topk_pin = nullptr;   // [kMaxSlots * kTopKMax] pinned host readback
    int mask_words = 0;
    uint32_t* d_mask = nullptr;     // [kMaxSlots * mask_words] Tier 8 grammar bitmask
    double* d_lse = nullptr;        // [kMaxSlots] Tier 8 batched logprobs LSE
    double* h_lse_pin = nullptr;    // [kMaxSlots] pinned host LSE readback
    ValIdx* h_raw_topk_pin = nullptr;  // [kMaxSlots * kTopKMax] pinned raw top-k for batched logprobs
    int* d_bias_ids = nullptr;      // dynamic sparse bias/ban token ids
    float* d_bias_vals = nullptr;   // dynamic sparse bias/ban values
    int d_bias_cap = 0;
    float* h_raw_logits_pin = nullptr; // lazy [kMaxSlots * v_l] pinned raw logits capture
    uint32_t* p2p_ready = nullptr;  // [kP2pSlots] device P2P barrier flags
    cudaGraphExec_t batch_graph[kMaxSlots + 1][2][2] = {};  // [B][mode][steered]
    int batch_graph_topk[kMaxSlots + 1] = {};

    // Tier 10: Activation steering & residual capture buffers
    float* d_steer_w = nullptr;     // [n_vecs][2][layers][H] (allocated only when vectors loaded)
    int* d_steer_sl = nullptr;      // [kMaxSlots * 4] {vec, mode, lo, hi}
    float* d_steer_sc = nullptr;    // [kMaxSlots] scale
    float* d_cap_acc = nullptr;     // lazy [layers * H] FP32 capture accumulator (GPU 0 only)

    float* resid = nullptr;         // [kGlimmerChunk][H]
    bf16* xn = nullptr;             // [kGlimmerChunk][H]
    float* proj = nullptr;          // [kGlimmerChunk][qkvg_rows]
    bf16* q_buf = nullptr;          // [kGlimmerChunk][nq_l * 128]
    bf16* attn_gated = nullptr;     // [kGlimmerChunk][nq_l * 128]
    float* dec_part_o = nullptr;    // [kMaxSlots][nq_l][kDecAttnMaxSplits][128]
    float* dec_part_ml = nullptr;   // [kMaxSlots][nq_l][kDecAttnMaxSplits][2]
    bf16* mlp_act = nullptr;        // [kGlimmerChunk][i_l]
    float* mlp_g = nullptr;         // [kGlimmerChunk][i_l]
    float* mlp_u = nullptr;         // [kGlimmerChunk][i_l]
    bf16* w_scratch = nullptr;      // [max(i_l, qkvg_rows, H) * max(H, i_l)] for cuBLAS dequant
    size_t w_scratch_bytes = 0;
    uint8_t* h_arch_stage = nullptr; // lazy 64 MB pinned staging buffer for Tier 5 archive DMA
    size_t arch_stage_bytes = 0;
    int8_t* w4a8_xq = nullptr;      // aliased into w_scratch (zero extra VRAM)
    float* w4a8_xsc = nullptr;      // aliased into w_scratch
    float* w4a8_xgsum = nullptr;    // aliased into w_scratch
    float* partial[2] = {nullptr, nullptr};  // [kGlimmerChunk][H] double-buffered for TP2
    float* logits = nullptr;        // [kMaxSlots][v_l]
    ValIdx* d_argmax = nullptr;     // [kMaxSlots]
    ValIdx* d_topk_tmp = nullptr;   // [kMaxSlots * kTopKBlocks * kTopKMax]
    ValIdx* d_topk_out = nullptr;   // [kMaxSlots * kTopKMax]

    // TP2 synchronization (fallback when !p2p or GLIMMER_P2P_BAR=0)
    cudaEvent_t ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t done_ev[2] = {nullptr, nullptr};
    bool done_recorded[2] = {false, false};
    float* host_partial[2] = {nullptr, nullptr};  // fallback when !p2p

    // DFlash-2 speculative drafter state (loaded optionally via Engine::load_drafter)
    struct DflLayer {
        bf16* in_ln = nullptr;
        bf16* post_ln = nullptr;
        bf16* qn = nullptr;
        bf16* kn = nullptr;
        bf16* acb = nullptr;  // [2][2][H]
        bf16* mcb = nullptr;  // [2][2][H]
        bf16* akp = nullptr;  // [1664, H]
        bf16* mkp = nullptr;  // [1664, H]
        FQ4 qkv;              // [6144, H] (Q:4096, K:1024, V:1024)
        FQ4 kv;               // zero-copy view of rows 4096..6143 of qkv
        FQ4 o_proj;           // [H, 4096]
        FQ4 mlp_gate;         // [i_l, H] (TP-sharded)
        FQ4 mlp_up;           // [i_l, H] (TP-sharded)
        FQ4 mlp_down;         // [H, i_l] (TP-sharded)
    };
    struct Dfl {
        bool loaded = false;
        int block_size = kDflMaxBlock;
        int mask_id = 201818;
        int taps[kDflTaps] = {1, 13, 25, 37, 49};
        float eps = 1e-5f;

        FQ4 fc;                   // [H, 5*H]
        bf16* hn = nullptr;       // [H]
        bf16* norm = nullptr;     // [H]
        bf16* sel_h = nullptr;    // [256, H] (rank 0)
        bf16* pred_cb = nullptr;  // [V, 256] (rank 0)
        bf16* succ_cb = nullptr;  // [V, 256] (rank 0)
        DflLayer L[kDflLayers];

        // Context KV ring (2080 slots)
        bf16* k_ring[kDflLayers] = {};
        bf16* v_ring[kDflLayers] = {};
        int* ring_tag = nullptr;  // [kDflRing]

        // Buffers
        bf16* tap = nullptr;          // [kGlimmerChunk][5][H]
        float* ctx_y = nullptr;       // [16][H]
        bf16* ctx_h = nullptr;        // [16][H]
        float* ctx_kvp = nullptr;     // [16][kDflKv]
        float* x = nullptr;           // [16][H]
        bf16* h = nullptr;            // [16][H]
        bf16* hc = nullptr;           // [16][H]
        float* dyn = nullptr;         // [16][kDflKp]
        float* proj = nullptr;        // [16][kDflQkv]
        bf16* q = nullptr;            // [16][kDflNq * 128]
        bf16* kb = nullptr;           // [16][kDflNkv * 128]
        bf16* vb = nullptr;           // [16][kDflNkv * 128]
        float* work = nullptr;        // attn split workspace
        bf16* att = nullptr;          // [16][kDflNq * 128]
        float* att_ov = nullptr;      // [16][H] attention o_proj output (no P2P)
        float* mlp_ov[2] = {nullptr, nullptr};  // [16][H] double-buffered MLP partial for TP2 P2P
        float* red = nullptr;         // [16][H] (MLP P2P sum)
        bf16* hid = nullptr;          // [16][H]
        float* logits = nullptr;      // [16][v_l] (shared by draft & target verify!)
        ValIdx* tk_chunk = nullptr;
        ValIdx* tk_pairs = nullptr;   // [16][16]
        float* unary = nullptr;       // [16][16]
        int* cand = nullptr;          // [16][16]
        float* hp = nullptr;          // [16][kDflRank]
        int* d_tok = nullptr;         // [16] draft/verify tokens
        ValIdx* d_v_argmax = nullptr; // [16] target verify argmax per row
        int* h_tok_pin = nullptr;     // [16] pinned host readback
        ValIdx* h_v_argmax_pin = nullptr; // [16] pinned host readback

        cudaGraphExec_t spec_graph = nullptr;
        int spec_graph_B = 0;
        int spec_graph_slot = -1;
        size_t weight_bytes = 0;
        size_t buf_bytes = 0;
    } dfl;

    // Host readback (up to kMaxSlots rows)
    ValIdx h_argmax[kMaxSlots];
    ValIdx h_topk[kMaxSlots * kTopKMax];

    size_t weight_bytes = 0;
    size_t kv_bytes = 0;

    void* dalloc(size_t bytes, bool is_weight = false, bool is_kv = false) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocs.push_back(p);
        if (is_weight) weight_bytes += bytes;
        if (is_kv) kv_bytes += bytes;
        return p;
    }

    ~Worker() {
        if (dev >= 0) cudaSetDevice(dev);
        if (dfl.spec_graph) cudaGraphExecDestroy(dfl.spec_graph);
        if (dfl.h_tok_pin) cudaFreeHost(dfl.h_tok_pin);
        if (dfl.h_v_argmax_pin) cudaFreeHost(dfl.h_v_argmax_pin);
        for (int s = 0; s <= kMaxSlots; s++) {
            for (int m = 0; m < 2; m++) {
                for (int st = 0; st < 2; st++) {
                    if (batch_graph[s][m][st]) cudaGraphExecDestroy(batch_graph[s][m][st]);
                }
            }
        }
        if (d_cap_acc) cudaFree(d_cap_acc);
        for (int b = 0; b < 2; b++) {
            if (ready_ev[b]) cudaEventDestroy(ready_ev[b]);
            if (done_ev[b]) cudaEventDestroy(done_ev[b]);
            if (host_partial[b]) cudaFreeHost(host_partial[b]);
        }
        if (h_args) cudaFreeHost(h_args);
        if (h_bargs) cudaFreeHost(h_bargs);
        if (h_argmax_pin) cudaFreeHost(h_argmax_pin);
        if (h_topk_pin) cudaFreeHost(h_topk_pin);
        if (h_lse_pin) cudaFreeHost(h_lse_pin);
        if (h_raw_topk_pin) cudaFreeHost(h_raw_topk_pin);
        if (h_raw_logits_pin) cudaFreeHost(h_raw_logits_pin);
        if (h_arch_stage) cudaFreeHost(h_arch_stage);
        if (d_bias_ids) cudaFree(d_bias_ids);
        if (d_bias_vals) cudaFree(d_bias_vals);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : allocs) cudaFree(p);
    }

    void ensure_bias_cap(int need) {
        if (need <= d_bias_cap) return;
        if (d_bias_ids) cudaFree(d_bias_ids);
        if (d_bias_vals) cudaFree(d_bias_vals);
        d_bias_cap = std::max(need, 256);
        CUDA_CHECK(cudaMalloc(&d_bias_ids, (size_t)d_bias_cap * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bias_vals, (size_t)d_bias_cap * sizeof(float)));
    }

    void ensure_raw_logits_pin() {
        if (h_raw_logits_pin) return;
        CUDA_CHECK(cudaHostAlloc(&h_raw_logits_pin, (size_t)kMaxSlots * v_l * sizeof(float), cudaHostAllocPortable));
    }

    void ensure_arch_stage() {
        if (h_arch_stage) return;
        arch_stage_bytes = 64ULL << 20;  // 64 MB pinned DMA staging buffer per GPU
        CUDA_CHECK(cudaHostAlloc(&h_arch_stage, arch_stage_bytes, cudaHostAllocPortable));
    }

    struct RowSlice {
        std::string name;
        int r0, r1;
    };

    FQ4 load_fq4_slices(const SafeTensors& st, const std::vector<RowSlice>& slices,
                        int c0, int c1, uint8_t* tmp_q, __half* tmp_sc, __half* tmp_off) {
        int total_n = 0;
        for (const auto& sl : slices) total_n += sl.r1 - sl.r0;
        const TensorInfo& q0 = st.get(slices[0].name + ".weight_packed");
        const int full_k = (int)q0.shape[1] * 2;
        if (c0 < 0) { c0 = 0; c1 = full_k; }
        const int kl = c1 - c0;
        CHECK(kl > 0 && kl % 256 == 0 && c0 % 256 == 0 && c1 <= full_k,
              "glimmer: bad FQ4 col slice [%d,%d) of %d for %s", c0, c1, full_k, slices[0].name.c_str());

        const size_t q_bytes = (size_t)total_n * (kl / 2);
        const size_t ng_l = (size_t)(kl / 256);
        const size_t ng_full = (size_t)(full_k / 256);
        const size_t m_count = (size_t)total_n * ng_l;

        uint32_t* dq = (uint32_t*)dalloc(q_bytes, true);
        __half2* dm = (__half2*)dalloc(m_count * sizeof(__half2), true);

        int row_off = 0;
        for (const auto& sl : slices) {
            const TensorInfo& tq = st.get(sl.name + ".weight_packed");
            const TensorInfo& ts = st.get(sl.name + ".weight_scale");
            const TensorInfo& to = st.get(sl.name + ".weight_offset");
            CHECK(tq.dtype == "U8" && ts.dtype == "F16" && to.dtype == "F16",
                  "glimmer: unexpected dtypes for %s (%s/%s/%s)",
                  sl.name.c_str(), tq.dtype.c_str(), ts.dtype.c_str(), to.dtype.c_str());
            const int h = sl.r1 - sl.r0;
            const size_t src_q_pitch = (size_t)(full_k / 2);
            const size_t dst_q_pitch = (size_t)(kl / 2);
            CUDA_CHECK(cudaMemcpy2DAsync(
                (uint8_t*)dq + (size_t)row_off * dst_q_pitch, dst_q_pitch,
                tq.data + (size_t)sl.r0 * src_q_pitch + (size_t)(c0 / 2), src_q_pitch,
                dst_q_pitch, h, cudaMemcpyHostToDevice, stream));

            const size_t src_s_pitch = ng_full * sizeof(__half);
            const size_t dst_s_pitch = ng_l * sizeof(__half);
            CUDA_CHECK(cudaMemcpy2DAsync(
                tmp_sc + (size_t)row_off * ng_l, dst_s_pitch,
                ts.data + (size_t)sl.r0 * src_s_pitch + (size_t)(c0 / 256) * sizeof(__half), src_s_pitch,
                dst_s_pitch, h, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(
                tmp_off + (size_t)row_off * ng_l, dst_s_pitch,
                to.data + (size_t)sl.r0 * src_s_pitch + (size_t)(c0 / 256) * sizeof(__half), src_s_pitch,
                dst_s_pitch, h, cudaMemcpyHostToDevice, stream));
            row_off += h;
        }
        (void)tmp_q;
        fq4_pack_meta(tmp_sc, tmp_off, dm, m_count, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        FQ4 w;
        w.q = dq;
        w.meta = dm;
        w.n = total_n;
        w.k = kl;
        return w;
    }

    bf16* load_bf16_vec(const SafeTensors& st, const std::string& name) {
        const TensorInfo& t = st.get(name);
        CHECK(t.dtype == "BF16", "glimmer: expected BF16 for %s, got %s", name.c_str(), t.dtype.c_str());
        bf16* d = (bf16*)dalloc(t.nbytes, true);
        CUDA_CHECK(cudaMemcpyAsync(d, t.data, t.nbytes, cudaMemcpyHostToDevice, stream));
        return d;
    }

    void init_and_load(const SafeTensors& st, bool p2p) {
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        for (int b = 0; b < 2; b++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ready_ev[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&done_ev[b], cudaEventDisableTiming));
            if (!p2p && ngpu > 1) {
                CUDA_CHECK(cudaHostAlloc(&host_partial[b], (size_t)kGlimmerChunk * cfg->hidden * sizeof(float),
                                         cudaHostAllocPortable | cudaHostAllocMapped));
            }
        }

        // Compute TP slices
        CHECK(ngpu == 1 || ngpu == 2, "glimmer PoC supports 1 or 2 GPUs (got %d)", ngpu);
        nq_l = cfg->n_q / ngpu;
        nq_b = rank * nq_l;
        nkv_l = cfg->n_kv / ngpu;
        nkv_b = rank * nkv_l;
        i_l = cfg->inter / ngpu;
        i_b = rank * i_l;
        v_l = (rank == ngpu - 1) ? (cfg->vocab - rank * (cfg->vocab / ngpu)) : (cfg->vocab / ngpu);
        v_b = rank * (cfg->vocab / ngpu);
        qkvg_rows = (2 * nq_l + 2 * nkv_l) * cfg->head_dim;

        // Temporary upload buffers for fp16 scale/offset packing
        const size_t max_meta = (size_t)std::max({cfg->vocab, i_l, qkvg_rows, cfg->hidden}) * (cfg->inter / 256);
        __half* tmp_sc = nullptr;
        __half* tmp_off = nullptr;
        CUDA_CHECK(cudaMalloc(&tmp_sc, max_meta * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&tmp_off, max_meta * sizeof(__half)));

        // RoPE inv_freq [64]
        std::vector<double> h_inv(64);
        for (int p = 0; p < 64; p++) {
            h_inv[p] = 1.0 / std::pow(cfg->rope_theta, (2.0 * p) / 128.0);
        }
        inv_freq = (double*)dalloc(64 * sizeof(double), true);
        CUDA_CHECK(cudaMemcpyAsync(inv_freq, h_inv.data(), 64 * sizeof(double), cudaMemcpyHostToDevice, stream));

        // Embed tokens (replicated: ~693 MB) & sharded LM head (~346 MB on TP2)
        embed = load_fq4_slices(st, {{"model.language_model.embed_tokens", 0, cfg->vocab}},
                                -1, -1, nullptr, tmp_sc, tmp_off);
        lm_head = load_fq4_slices(st, {{"lm_head", v_b, v_b + v_l}},
                                  -1, -1, nullptr, tmp_sc, tmp_off);
        final_norm = load_bf16_vec(st, "model.language_model.norm.weight");

        // Layers
        layers.resize(cfg->layers);
        for (int i = 0; i < cfg->layers; i++) {
            LayerW& L = layers[i];
            L.is_swa = cfg->is_swa[i];
            std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";

            L.in_norm = load_bf16_vec(st, pfx + "input_layernorm.weight");
            L.post_attn_norm = load_bf16_vec(st, pfx + "post_attention_layernorm.weight");
            L.pre_ffn_norm = load_bf16_vec(st, pfx + "pre_feedforward_layernorm.weight");
            L.post_ffn_norm = load_bf16_vec(st, pfx + "post_feedforward_layernorm.weight");

            int qb = nq_b * 128, qe = (nq_b + nq_l) * 128;
            int kb = nkv_b * 128, ke = (nkv_b + nkv_l) * 128;
            L.qkvg = load_fq4_slices(st, {
                {pfx + "self_attn.q_proj", qb, qe},
                {pfx + "self_attn.gate_proj", qb, qe},
                {pfx + "self_attn.k_proj", kb, ke},
                {pfx + "self_attn.v_proj", kb, ke},
            }, -1, -1, nullptr, tmp_sc, tmp_off);

            L.o_proj = load_fq4_slices(st, {{pfx + "self_attn.o_proj", 0, cfg->hidden}},
                                       qb, qe, nullptr, tmp_sc, tmp_off);

            L.mlp_gate = load_fq4_slices(st, {{pfx + "mlp.gate_proj", i_b, i_b + i_l}},
                                         -1, -1, nullptr, tmp_sc, tmp_off);
            L.mlp_up = load_fq4_slices(st, {{pfx + "mlp.up_proj", i_b, i_b + i_l}},
                                       -1, -1, nullptr, tmp_sc, tmp_off);
            L.mlp_down = load_fq4_slices(st, {{pfx + "mlp.down_proj", 0, cfg->hidden}},
                                         i_b, i_b + i_l, nullptr, tmp_sc, tmp_off);

            L.kv_cap = L.is_swa ? (cfg->sliding_window + kDflMaxBlock) : max_ctx;
            if (L.is_swa) {
                // Allocate per-slot circular SWA rings contiguously: [num_slots][kv_cap][nkv_l][128]
                size_t kv_sz = (size_t)num_slots * L.kv_cap * nkv_l * 128 * sizeof(bf16);
                L.k_cache = (bf16*)dalloc(kv_sz, false, true);
                L.v_cache = (bf16*)dalloc(kv_sz, false, true);
            }
        }

        CUDA_CHECK(cudaFree(tmp_sc));
        CUDA_CHECK(cudaFree(tmp_off));

        // Activation & workspace buffers
        const int H = cfg->hidden;
        max_pages = (max_ctx + kKvPageSize - 1) / kKvPageSize;
        d_tokens = (int*)dalloc(kGlimmerChunk * sizeof(int));
        d_img_rows = (int*)dalloc(kGlimmerChunk * sizeof(int));
        d_steer_sl = (int*)dalloc((size_t)kMaxSlots * 4 * sizeof(int));
        d_steer_sc = (float*)dalloc((size_t)kMaxSlots * sizeof(float));
        {
            std::vector<int> init_sl((size_t)kMaxSlots * 4, -1);
            std::vector<float> init_sc((size_t)kMaxSlots, 1.f);
            CUDA_CHECK(cudaMemcpyAsync(d_steer_sl, init_sl.data(), init_sl.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_steer_sc, init_sc.data(), init_sc.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        d_args = (DecodeArgs*)dalloc(sizeof(DecodeArgs));
        d_bargs = (BatchArgs*)dalloc(sizeof(BatchArgs));
        d_page_table = (int*)dalloc((size_t)num_slots * max_pages * sizeof(int));
        CUDA_CHECK(cudaMemsetAsync(d_page_table, 0, (size_t)num_slots * max_pages * sizeof(int), stream));
        CUDA_CHECK(cudaHostAlloc(&h_args, sizeof(DecodeArgs), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_bargs, sizeof(BatchArgs), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_argmax_pin, kMaxSlots * sizeof(ValIdx), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_topk_pin, kMaxSlots * kTopKMax * sizeof(ValIdx), cudaHostAllocPortable));
        mask_words = (cfg->vocab + 31) / 32;
        d_mask = (uint32_t*)dalloc((size_t)kMaxSlots * mask_words * sizeof(uint32_t));
        d_lse = (double*)dalloc((size_t)kMaxSlots * sizeof(double));
        CUDA_CHECK(cudaHostAlloc(&h_lse_pin, kMaxSlots * sizeof(double), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_raw_topk_pin, kMaxSlots * kTopKMax * sizeof(ValIdx), cudaHostAllocPortable));
        p2p_ready = (uint32_t*)dalloc(kP2pSlots * sizeof(uint32_t));
        CUDA_CHECK(cudaMemsetAsync(p2p_ready, 0, kP2pSlots * sizeof(uint32_t), stream));
        resid = (float*)dalloc((size_t)kGlimmerChunk * H * sizeof(float));
        xn = (bf16*)dalloc((size_t)kGlimmerChunk * H * sizeof(bf16));
        proj = (float*)dalloc((size_t)kGlimmerChunk * qkvg_rows * sizeof(float));
        q_buf = (bf16*)dalloc((size_t)kGlimmerChunk * nq_l * 128 * sizeof(bf16));
        attn_gated = (bf16*)dalloc((size_t)kGlimmerChunk * nq_l * 128 * sizeof(bf16));
        dec_part_o = (float*)dalloc((size_t)kMaxSlots * nq_l * kDecAttnMaxSplits * 128 * sizeof(float));
        dec_part_ml = (float*)dalloc((size_t)kMaxSlots * nq_l * kDecAttnMaxSplits * 2 * sizeof(float));
        mlp_act = (bf16*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(bf16));
        mlp_g = (float*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(float));
        mlp_u = (float*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(float));
        size_t max_w_elems = std::max({
            (size_t)i_l * H,
            (size_t)qkvg_rows * H,
            (size_t)H * i_l
        });
        w_scratch_bytes = max_w_elems * sizeof(bf16);
        w_scratch = (bf16*)dalloc(w_scratch_bytes);
        {
            const size_t max_k = (size_t)std::max(H, i_l);
            const size_t xq_bytes = ((size_t)kGlimmerChunk * max_k + 255) & ~size_t(255);
            const size_t xsc_bytes = ((size_t)kGlimmerChunk * sizeof(float) + 255) & ~size_t(255);
            char* base = reinterpret_cast<char*>(w_scratch);
            w4a8_xq = reinterpret_cast<int8_t*>(base);
            w4a8_xsc = reinterpret_cast<float*>(base + xq_bytes);
            w4a8_xgsum = reinterpret_cast<float*>(base + xq_bytes + xsc_bytes);
            fq4_w4a8_init_device();
        }
        for (int b = 0; b < 2; b++) {
            partial[b] = (float*)dalloc((size_t)kGlimmerChunk * H * sizeof(float));
        }
        logits = (float*)dalloc((size_t)kMaxSlots * v_l * sizeof(float));
        d_argmax = (ValIdx*)dalloc((size_t)kMaxSlots * sizeof(ValIdx));
        d_topk_tmp = (ValIdx*)dalloc((size_t)kMaxSlots * kTopKBlocks * kTopKMax * sizeof(ValIdx));
        d_topk_out = (ValIdx*)dalloc((size_t)kMaxSlots * kTopKMax * sizeof(ValIdx));

        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void alloc_global_kv_pool(int pages) {
        CUDA_CHECK(cudaSetDevice(dev));
        num_pages = pages;
        const size_t total_rows = (size_t)pages * kKvPageSize;
        for (int i = 0; i < cfg->layers; i++) {
            LayerW& L = layers[i];
            if (L.is_swa) continue;
            if (use_kv4) {
                const size_t q_sz = total_rows * nkv_l * 32 * sizeof(uint16_t);
                const size_t m_sz = total_rows * nkv_l * 4 * sizeof(__half2);
                L.k_q4 = (uint16_t*)dalloc(q_sz, false, true);
                L.k_q4_meta = (__half2*)dalloc(m_sz, false, true);
                L.v_q4 = (uint16_t*)dalloc(q_sz, false, true);
                L.v_q4_meta = (__half2*)dalloc(m_sz, false, true);
            } else {
                const size_t kv_sz = total_rows * nkv_l * 128 * sizeof(bf16);
                L.k_cache = (bf16*)dalloc(kv_sz, false, true);
                L.v_cache = (bf16*)dalloc(kv_sz, false, true);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void copy_prefix_kv(int src_slot, int dst_slot, int n_pages, int swa_rows) {
        CUDA_CHECK(cudaSetDevice(dev));
        const int* src_pt = d_page_table + (size_t)src_slot * max_pages;
        const int* dst_pt = d_page_table + (size_t)dst_slot * max_pages;
        for (int i = 0; i < cfg->layers; i++) {
            LayerW& L = layers[i];
            if (L.is_swa) {
                if (swa_rows > 0) {
                    const size_t bytes = (size_t)swa_rows * nkv_l * 128 * sizeof(bf16);
                    const size_t s_off = (size_t)src_slot * L.kv_cap * nkv_l * 128;
                    const size_t d_off = (size_t)dst_slot * L.kv_cap * nkv_l * 128;
                    CUDA_CHECK(cudaMemcpyAsync(L.k_cache + d_off, L.k_cache + s_off, bytes, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(L.v_cache + d_off, L.v_cache + s_off, bytes, cudaMemcpyDeviceToDevice, stream));
                }
            } else if (n_pages > 0) {
                if (L.k_q4) {
                    k_copy_kv_pages_q4<<<n_pages, 256, 0, stream>>>(
                        L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, src_pt, dst_pt, n_pages, nkv_l);
                } else {
                    k_copy_kv_pages_bf16<<<n_pages, 256, 0, stream>>>(
                        L.k_cache, L.v_cache, src_pt, dst_pt, n_pages, nkv_l);
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Tier 5: Extract a slot's full SWA + Global paged KV to a contiguous host shard buffer via pinned DMA
    void extract_slot_kv(int slot, int swa_rows, int n_pages, uint8_t* dst) {
        CUDA_CHECK(cudaSetDevice(dev));
        ensure_arch_stage();
        size_t out_off = 0;

        // 1. SWA-2048 layers: [n_swa][2 (K,V)][swa_rows][nkv_l][128] bf16
        if (swa_rows > 0) {
            const size_t side_bytes = (size_t)swa_rows * nkv_l * 128 * sizeof(bf16);
            const size_t layer_bytes = 2 * side_bytes;
            size_t stg_used = 0;
            size_t flush_dst = out_off;
            auto flush_swa = [&]() {
                if (stg_used == 0) return;
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::memcpy(dst + flush_dst, h_arch_stage, stg_used);
                flush_dst += stg_used;
                stg_used = 0;
            };
            for (int i = 0; i < cfg->layers; i++) {
                const LayerW& L = layers[i];
                if (!L.is_swa) continue;
                if (stg_used + layer_bytes > arch_stage_bytes) flush_swa();
                const size_t s_off = (size_t)slot * L.kv_cap * nkv_l * 128;
                CUDA_CHECK(cudaMemcpyAsync(h_arch_stage + stg_used, L.k_cache + s_off,
                                           side_bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_arch_stage + stg_used + side_bytes, L.v_cache + s_off,
                                           side_bytes, cudaMemcpyDeviceToHost, stream));
                stg_used += layer_bytes;
                out_off += layer_bytes;
            }
            flush_swa();
        }

        // 2. Global NoPE paged layers: gather into w_scratch on GPU, then single contiguous D2H DMA per chunk
        if (n_pages > 0) {
            const int* pt = d_page_table + (size_t)slot * max_pages;
            const size_t page_bytes = use_kv4 ? ((size_t)kKvPageSize * nkv_l * 160)
                                              : ((size_t)kKvPageSize * nkv_l * 512);
            const int chunk_pages = std::max(1, (int)(std::min(w_scratch_bytes, arch_stage_bytes) / page_bytes));
            for (int i = 0; i < cfg->layers; i++) {
                LayerW& L = layers[i];
                if (L.is_swa) continue;
                for (int p0 = 0; p0 < n_pages; p0 += chunk_pages) {
                    const int cnt = std::min(n_pages - p0, chunk_pages);
                    const size_t bytes = (size_t)cnt * page_bytes;
                    if (L.k_q4) {
                        pack_global_kv_q4(L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                          pt, p0, cnt, nkv_l, w_scratch, false, stream);
                    } else {
                        pack_global_kv_bf16(L.k_cache, L.v_cache,
                                            pt, p0, cnt, nkv_l, w_scratch, false, stream);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(h_arch_stage, w_scratch, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::memcpy(dst + out_off, h_arch_stage, bytes);
                    out_off += bytes;
                }
            }
        }
    }

    // Tier 5: Restore SWA + Global paged KV from a contiguous host shard buffer into `slot`
    // (`src_n_pages`: total pages stored per global layer in `src`; `restore_pages`: pages to unpack)
    void restore_slot_kv(int slot, int swa_rows, int src_n_pages, int restore_pages, const uint8_t* src) {
        CUDA_CHECK(cudaSetDevice(dev));
        ensure_arch_stage();
        size_t in_off = 0;

        // 1. SWA-2048 layers
        if (swa_rows > 0) {
            const size_t side_bytes = (size_t)swa_rows * nkv_l * 128 * sizeof(bf16);
            const size_t layer_bytes = 2 * side_bytes;
            size_t stg_used = 0;
            for (int i = 0; i < cfg->layers; i++) {
                LayerW& L = layers[i];
                if (!L.is_swa) continue;
                if (stg_used + layer_bytes > arch_stage_bytes) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    stg_used = 0;
                }
                std::memcpy(h_arch_stage + stg_used, src + in_off, layer_bytes);
                const size_t d_off = (size_t)slot * L.kv_cap * nkv_l * 128;
                CUDA_CHECK(cudaMemcpyAsync(L.k_cache + d_off, h_arch_stage + stg_used,
                                           side_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(L.v_cache + d_off, h_arch_stage + stg_used + side_bytes,
                                           side_bytes, cudaMemcpyHostToDevice, stream));
                stg_used += layer_bytes;
                in_off += layer_bytes;
            }
            if (stg_used > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // 2. Global NoPE paged layers
        if (src_n_pages > 0) {
            restore_slot_global_kv(slot, in_off, src_n_pages, restore_pages, src);
        }
    }

    // Tier 5: Restore only Global NoPE paged layers from a host shard buffer starting at `in_off`
    void restore_slot_global_kv(int slot, size_t in_off, int src_n_pages, int restore_pages, const uint8_t* src) {
        if (src_n_pages <= 0 || restore_pages <= 0) return;
        CUDA_CHECK(cudaSetDevice(dev));
        ensure_arch_stage();
        const int* pt = d_page_table + (size_t)slot * max_pages;
        const size_t page_bytes = use_kv4 ? ((size_t)kKvPageSize * nkv_l * 160)
                                          : ((size_t)kKvPageSize * nkv_l * 512);
        const size_t src_layer_bytes = (size_t)src_n_pages * page_bytes;
        const int chunk_pages = std::max(1, (int)(std::min(w_scratch_bytes, arch_stage_bytes) / page_bytes));
        const int use_pages = std::min(src_n_pages, restore_pages);
        for (int i = 0; i < cfg->layers; i++) {
            LayerW& L = layers[i];
            if (L.is_swa) continue;
            for (int p0 = 0; p0 < use_pages; p0 += chunk_pages) {
                const int cnt = std::min(use_pages - p0, chunk_pages);
                const size_t bytes = (size_t)cnt * page_bytes;
                std::memcpy(h_arch_stage, src + in_off + (size_t)p0 * page_bytes, bytes);
                CUDA_CHECK(cudaMemcpyAsync(w_scratch, h_arch_stage, bytes, cudaMemcpyHostToDevice, stream));
                if (L.k_q4) {
                    pack_global_kv_q4(L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                      pt, p0, cnt, nkv_l, w_scratch, true, stream);
                } else {
                    pack_global_kv_bf16(L.k_cache, L.v_cache,
                                        pt, p0, cnt, nkv_l, w_scratch, true, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            in_off += src_layer_bytes;
        }
    }

    void load_drafter(const SafeTensors& st, int block_size, int mask_id,
                      const int taps[kDflTaps], float eps) {
        CUDA_CHECK(cudaSetDevice(dev));
        const size_t w0 = weight_bytes;
        const size_t alloc_before = allocs.size();
        (void)alloc_before;

        dfl.block_size = block_size;
        dfl.mask_id = mask_id;
        for (int j = 0; j < kDflTaps; j++) dfl.taps[j] = taps[j];
        dfl.eps = eps;

        const size_t max_meta = (size_t)std::max({kDflI, kDflH}) * ((size_t)kDflTaps * kDflH / 256);
        __half* tmp_sc = nullptr;
        __half* tmp_off = nullptr;
        CUDA_CHECK(cudaMalloc(&tmp_sc, max_meta * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&tmp_off, max_meta * sizeof(__half)));

        dfl.fc = load_fq4_slices(st, {{"fc", 0, kDflH}}, -1, -1, nullptr, tmp_sc, tmp_off);
        dfl.hn = load_bf16_vec(st, "hidden_norm.weight");
        dfl.norm = load_bf16_vec(st, "norm.weight");
        if (rank == 0) {
            dfl.sel_h = load_bf16_vec(st, "candidate_selector.hidden_projection.weight");
            dfl.pred_cb = load_bf16_vec(st, "candidate_selector.predecessor_codebook");
            dfl.succ_cb = load_bf16_vec(st, "candidate_selector.successor_codebook");
        }

        for (int l = 0; l < kDflLayers; l++) {
            auto& L = dfl.L[l];
            std::string p = "layers." + std::to_string(l) + ".";
            L.in_ln = load_bf16_vec(st, p + "input_layernorm.weight");
            L.post_ln = load_bf16_vec(st, p + "post_attention_layernorm.weight");
            L.qn = load_bf16_vec(st, p + "self_attn.q_norm.weight");
            L.kn = load_bf16_vec(st, p + "self_attn.k_norm.weight");
            L.acb = load_bf16_vec(st, p + "attention_conv.base_kernel");
            L.mcb = load_bf16_vec(st, p + "mlp_conv.base_kernel");
            L.akp = load_bf16_vec(st, p + "attention_conv.kernel_projection.weight");
            L.mkp = load_bf16_vec(st, p + "mlp_conv.kernel_projection.weight");

            L.qkv = load_fq4_slices(st, {
                {p + "self_attn.q_proj", 0, kDflNq * kDflHd},
                {p + "self_attn.k_proj", 0, kDflNkv * kDflHd},
                {p + "self_attn.v_proj", 0, kDflNkv * kDflHd},
            }, -1, -1, nullptr, tmp_sc, tmp_off);
            L.kv.q = L.qkv.q + (size_t)(kDflNq * kDflHd) * (kDflH >> 3);
            L.kv.meta = L.qkv.meta + (size_t)(kDflNq * kDflHd) * (kDflH >> 8);
            L.kv.n = kDflKv;
            L.kv.k = kDflH;

            L.o_proj = load_fq4_slices(st, {{p + "self_attn.o_proj", 0, kDflH}}, -1, -1, nullptr, tmp_sc, tmp_off);
            L.mlp_gate = load_fq4_slices(st, {{p + "mlp.gate_proj", i_b, i_b + i_l}}, -1, -1, nullptr, tmp_sc, tmp_off);
            L.mlp_up = load_fq4_slices(st, {{p + "mlp.up_proj", i_b, i_b + i_l}}, -1, -1, nullptr, tmp_sc, tmp_off);
            L.mlp_down = load_fq4_slices(st, {{p + "mlp.down_proj", 0, kDflH}}, i_b, i_b + i_l, nullptr, tmp_sc, tmp_off);
        }

        CUDA_CHECK(cudaFree(tmp_sc));
        CUDA_CHECK(cudaFree(tmp_off));
        dfl.weight_bytes = weight_bytes - w0;

        // Allocate drafter context KV ring + buffers
        auto balloc = [&](size_t bytes) -> void* {
            dfl.buf_bytes += bytes;
            return dalloc(bytes, false, false);
        };
        const size_t ring_kv_bytes = (size_t)kDflRing * kDflNkv * kDflHd * sizeof(bf16);
        for (int l = 0; l < kDflLayers; l++) {
            dfl.k_ring[l] = (bf16*)balloc(ring_kv_bytes);
            dfl.v_ring[l] = (bf16*)balloc(ring_kv_bytes);
        }
        dfl.ring_tag = (int*)balloc(kDflRing * sizeof(int));
        CUDA_CHECK(cudaMemsetAsync(dfl.ring_tag, 0xff, kDflRing * sizeof(int), stream));

        dfl.tap = (bf16*)balloc((size_t)kGlimmerChunk * kDflTaps * kDflH * sizeof(bf16));
        dfl.ctx_y = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.ctx_h = (bf16*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(bf16));
        dfl.ctx_kvp = (float*)balloc((size_t)kDflMaxBlock * kDflKv * sizeof(float));
        dfl.x = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.h = (bf16*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(bf16));
        dfl.hc = (bf16*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(bf16));
        dfl.dyn = (float*)balloc((size_t)kDflMaxBlock * kDflKp * sizeof(float));
        dfl.proj = (float*)balloc((size_t)kDflMaxBlock * kDflQkv * sizeof(float));
        dfl.q = (bf16*)balloc((size_t)kDflMaxBlock * kDflNq * kDflHd * sizeof(bf16));
        dfl.kb = (bf16*)balloc((size_t)kDflMaxBlock * kDflNkv * kDflHd * sizeof(bf16));
        dfl.vb = (bf16*)balloc((size_t)kDflMaxBlock * kDflNkv * kDflHd * sizeof(bf16));
        dfl.work = (float*)balloc(dfl_attn_work_floats() * sizeof(float));
        dfl.att = (bf16*)balloc((size_t)kDflMaxBlock * kDflNq * kDflHd * sizeof(bf16));
        dfl.att_ov = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.mlp_ov[0] = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.mlp_ov[1] = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.red = (float*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(float));
        dfl.hid = (bf16*)balloc((size_t)kDflMaxBlock * kDflH * sizeof(bf16));
        dfl.logits = (float*)balloc((size_t)kDflMaxBlock * v_l * sizeof(float));
        dfl.tk_chunk = (ValIdx*)balloc(dfl_topk_chunk_count(v_l) * sizeof(ValIdx));
        dfl.tk_pairs = (ValIdx*)balloc((size_t)kDflMaxBlock * kDflTopK * sizeof(ValIdx));
        dfl.unary = (float*)balloc((size_t)kDflMaxBlock * kDflTopK * sizeof(float));
        dfl.cand = (int*)balloc((size_t)kDflMaxBlock * kDflTopK * sizeof(int));
        dfl.hp = (float*)balloc((size_t)kDflMaxBlock * kDflRank * sizeof(float));
        dfl.d_tok = (int*)balloc(kDflMaxBlock * sizeof(int));
        dfl.d_v_argmax = (ValIdx*)balloc(kDflMaxBlock * sizeof(ValIdx));
        CUDA_CHECK(cudaHostAlloc(&dfl.h_tok_pin, kDflMaxBlock * sizeof(int), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&dfl.h_v_argmax_pin, kDflMaxBlock * sizeof(ValIdx), cudaHostAllocPortable));

        dfl.loaded = true;
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void dfl_ctx_inject(int tap_row0, int n_rows, int pos0) {
        if (!dfl.loaded || n_rows <= 0) return;
        for (int r = 0; r < n_rows; r += kDflMaxBlock) {
            const int mb = std::min(kDflMaxBlock, n_rows - r);
            fq4_gemv(dfl.fc, dfl.tap + (size_t)(tap_row0 + r) * kDflTaps * kDflH,
                     kDflTaps * kDflH, dfl.ctx_y, kDflH, mb, stream);
            dfl_rms(dfl.ctx_y, kDflH, dfl.hn, mb, kDflH, dfl.eps, dfl.ctx_h, stream);
            for (int l = 0; l < kDflLayers; l++) {
                fq4_gemv(dfl.L[l].kv, dfl.ctx_h, kDflH, dfl.ctx_kvp, kDflKv, mb, stream);
                dfl_kv_ctx(dfl.ctx_kvp, dfl.L[l].kn, inv_freq, pos0, nullptr, r, mb, dfl.eps,
                           dfl.k_ring[l], dfl.v_ring[l], dfl.ring_tag, l == kDflLayers - 1, stream);
            }
        }
    }

    void w4a8_quant(const bf16* x, int m, int k) {
        fq4_w4a8_quant_x(x, w4a8_xq, w4a8_xsc, w4a8_xgsum, m, k, stream);
    }

    void linear_bf16(const FQ4& w, const bf16* x, int ldx, bf16* y, int ldy, int m) {
        fq4_dequant_bf16(w, w_scratch, stream);
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.n, m, w.k,
            &alpha,
            w_scratch, CUDA_R_16BF, w.k,
            x, CUDA_R_16BF, ldx,
            &beta,
            y, CUDA_R_16BF, ldy,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void linear(const FQ4& w, const bf16* x, int ldx, float* y, int ldy, int m) {
        if (m <= kDflMaxBlock) {
            fq4_gemv(w, x, ldx, y, ldy, m, stream);
        } else {
            fq4_dequant_bf16(w, w_scratch, stream);
            const float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.n, m, w.k,
                &alpha,
                w_scratch, CUDA_R_16BF, w.k,
                x, CUDA_R_16BF, ldx,
                &beta,
                y, CUDA_R_32F, ldy,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
};

}  // namespace

struct SlotState {
    bool active = false;
    bool prefilling = false;
    int prio = 0;
    uint64_t conv_id = 0;
    uint64_t affinity = 0;
    uint64_t last_use = 0;
    std::chrono::steady_clock::time_point last_tp = std::chrono::steady_clock::now();
    std::vector<int> cached_ids;
    std::vector<int> pages;  // physical global KV pages [0 .. ceil(len/64)-1]
    std::vector<SwaCkpt> swa_ckpts;  // host-RAM SWA-only ring checkpoints sorted by pos
    uint64_t archived_hash = 0;
    size_t archived_len = 0;

    // Active chunked prefill state
    struct PlannedCkpt {
        int pos = 0;
        bool pinned = false;
        bool prefix_snap = false;
    };
    std::vector<int> pf_ids;
    std::vector<PlannedCkpt> pf_ckpts;
    size_t pf_ckpt_cur = 0;
    int pf_pos = 0;
    int pf_target = 0;
    int pf_hint = 0;
    int pf_reused = 0;
    int pf_copied = 0;
    bool pf_from_archive = false;
    int pf_first_tok = -1;
    std::vector<uint16_t> pf_img;   // Tier 9: BF16 [pf_img_rows * hidden]
    int pf_img_rows = 0;
    std::vector<int> pf_img_ord;    // [pf_target] -> 0-based index into pf_img, or -1 for text

    // Live generation state
    int last_tok = -1;
    int limit_remaining = -1;
    SamplingCfg samp;
    std::mt19937_64 rng{42};
    std::unordered_map<int, int> rep_counts;

    // Tier 7: Stops & lookahead flags
    bool watch_stops = false;
    bool no_ahead = false;
    bool ignore_eos = false;
    bool no_lookup = false;

    // Tier 8: Grammar, tool-choice, force, ban, logit_bias, cut_after, logprobs
    bool constrained = false;
    uint32_t* h_mask = nullptr;    // pinned [8][mask_words]
    int32_t* h_spec_io = nullptr;  // pinned [32]
    std::vector<int> force_ids;
    size_t force_pos = 0;
    std::vector<int> banned_ids;
    std::vector<int> bias_ids;
    std::vector<float> bias_vals;
    int cut_after_tok = -1;
    bool capture_logits = false;
    bool logits_batched = false;
    int captured_rows = 0;
    std::vector<std::vector<float>> captured_logits;
    int top_rows = 0;
    int top_n[8] = {};
    int top_ids[8][kTopKMax] = {};
    float top_vals[8][kTopKMax] = {};
    double top_lse[8] = {};

    // Tier 10: Active steering selection of this slot's KV state
    qsteer::SteerSel steer;
};

struct Engine::Impl {
    std::vector<std::unique_ptr<Worker>> workers;
    std::unique_ptr<HostBarrier> barrier;
    std::vector<std::thread> threads;

    // Persistent worker pool
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::function<void(int)> cur_job;
    uint64_t gen = 0;
    int pending = 0;
    bool stop = false;

    // Multi-slot KV pool & prefix cache state (Tier 1-4)
    int num_slots = 1;
    int total_pages = 0;
    int max_pages_per_slot = 0;
    bool concurrent = false;
    int cur_slot = 0;
    uint64_t tick = 0;
    std::vector<SlotState> slots;
    std::vector<int> free_pages;
    std::vector<int> active_prefills;  // slot indices with prefilling == true (newest at back)
    SamplingCfg pending_samp;

    // Pool monitoring counters (Tier 6: grow, move, evict, pause, resume, paused_now)
    long long evict_count = 0;
    long long grow_count = 0;

    // Tier 5: Host-RAM + Disk KV archive & warm system-prefix snapshots
    ArchiveManager archive;
    uint64_t next_conv_id = 1;

    // Tier 10: Activation steering & residual capture
    std::vector<qsteer::SteerSpec> steer_vecs;
    int steer_def = -1;
    std::string steer_json = "{\"default\": null, \"vectors\": [], \"dropped\": []}";
    qsteer::SteerSel pending_steer;
    bool no_reuse = false;
    bool cap_active = false;
    int cap_r0 = 0;

    uint64_t steer_key_of(const qsteer::SteerSel& s) const {
        if (!s.on() || s.vec < 0 || s.vec >= (int)steer_vecs.size()) return 0;
        uint64_t h = 14695981039346656037ULL;
        const std::string& nm = steer_vecs[s.vec].name;
        h = fnv64_update(h, nm.data(), nm.size());
        int vals[3] = {s.mode, s.lo, s.hi};
        h = fnv64_update(h, vals, sizeof(vals));
        uint32_t sb = 0;
        std::memcpy(&sb, &s.scale, sizeof(sb));
        h = fnv64_update(h, &sb, sizeof(sb));
        return h ? h : 1ULL;
    }

    void sync_slot_steer_dev(int slot, const qsteer::SteerSel& s) {
        if (steer_vecs.empty()) return;
        for (auto& wp : workers) {
            CUDA_CHECK(cudaSetDevice(wp->dev));
            steer_set_slot_dev(wp->d_steer_sl, wp->d_steer_sc, slot,
                               s.vec, s.mode, s.lo, s.hi, s.scale, wp->stream);
        }
    }

    // Persistent double-buffer slot index & monotonic P2P sequence across calls
    int ar_buf = 0;
    uint32_t ar_seq = 0;
    bool use_p2p_bar = true;
    bool use_graph = true;
    bool use_bf16_ar = true;
    int use_w4a8 = 1;
    int pf_chunk = kGlimmerChunk;

    // DFlash-2 speculative decoding state (single-active-slot fast path)
    bool drafter_loaded = false;
    int draft_B = kDflMaxBlock;
    int dfl_owner_slot = -1;
    int dfl_synced_pos = 0;
    std::vector<int> spec_queue;
    size_t spec_qpos = 0;
    SpecStats spec_stats;

    // Optional per-stage profiler (graphs off)
    StageProfile* prof = nullptr;

    Impl(int ngpu, int nslots) : barrier(std::make_unique<HostBarrier>(ngpu)), num_slots(nslots) {
        workers.resize(ngpu);
        for (int r = 0; r < ngpu; r++) workers[r] = std::make_unique<Worker>();
        slots.resize(num_slots);
        use_p2p_bar = (env_int("GLIMMER_P2P_BAR", 1) != 0);
        use_graph = (env_int("GLIMMER_GRAPH", 1) != 0);
        use_bf16_ar = (env_int("GLIMMER_BF16_AR", 1) != 0);
        use_w4a8 = env_int("GLIMMER_W4A8", 1);
        pf_chunk = std::clamp(env_int("GLIMMER_CHUNK", kGlimmerChunk), 64, kGlimmerChunk);
    }

    void init_page_pool(int pages, int max_pages) {
        total_pages = pages;
        max_pages_per_slot = max_pages;
        free_pages.clear();
        free_pages.reserve(pages);
        // Push in reverse so page 0 is popped first (clean sequential locality)
        for (int p = pages - 1; p >= 0; p--) free_pages.push_back(p);
    }

    void upload_page_table_slice(int slot, int first_page, int count) {
        if (count <= 0) return;
        const int* src = slots[slot].pages.data() + first_page;
        for (auto& wp : workers) {
            CUDA_CHECK(cudaSetDevice(wp->dev));
            CUDA_CHECK(cudaMemcpyAsync(
                wp->d_page_table + (size_t)slot * max_pages_per_slot + first_page,
                src, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, wp->stream));
        }
    }

    void release_slot_pages(int slot) {
        SlotState& S = slots[slot];
        for (int p : S.pages) free_pages.push_back(p);
        S.pages.clear();
        S.cached_ids.clear();
        S.swa_ckpts.clear();
        S.pf_ckpts.clear();
        S.pf_ckpt_cur = 0;
        S.prio = 0;
        S.conv_id = 0;
        S.archived_hash = 0;
        S.archived_len = 0;
        S.last_tok = -1;
        if (slot == dfl_owner_slot) dfl_owner_slot = -1;
    }

    // Drop one SWA checkpoint from idle slots (or RAM archives) to stay within checkpoint budget / host RAM
    bool evict_one_slot_ckpt(int except_slot = -1) {
        int best_s = -1, best_c = -1;
        uint64_t oldest_use = UINT64_MAX;
        for (int pass = 0; pass < 2 && best_s < 0; pass++) {
            for (int i = 0; i < num_slots; i++) {
                if (i == except_slot) continue;
                const SlotState& S = slots[i];
                if (S.active || S.prefilling || S.swa_ckpts.empty()) continue;
                for (int c = 0; c < (int)S.swa_ckpts.size(); c++) {
                    if (pass == 0 && S.swa_ckpts[c].pinned) continue;
                    if (S.last_use < oldest_use) {
                        oldest_use = S.last_use;
                        best_s = i;
                        best_c = c;
                    }
                }
            }
        }
        if (best_s >= 0) {
            auto& v = slots[best_s].swa_ckpts;
            v.erase(v.begin() + best_c);
            return true;
        }
        return archive.evict_one_ram_ckpt();
    }

    static void prune_ckpts_after(std::vector<SwaCkpt>& v, int max_pos) {
        v.erase(std::remove_if(v.begin(), v.end(),
                               [max_pos](const SwaCkpt& ck) { return ck.pos > max_pos; }),
                v.end());
    }

    // Save an SWA-only ring checkpoint of `slot` at token position `pos` into host RAM (~40 MB/GPU)
    bool save_slot_swa_ckpt(int slot, int pos, bool pinned) {
        if (slot < 0 || slot >= num_slots || cap_active || !archive.ckpt_enabled()) return false;
        SlotState& S = slots[slot];
        if (pos <= 0 || pos > (int)S.cached_ids.size()) return false;
        for (auto& ck : S.swa_ckpts) {
            if (ck.pos == pos) {
                if (pinned) ck.pinned = true;
                return true;
            }
        }

        const int ng = (int)workers.size();
        const int swa_cap = workers[0]->cfg->sliding_window + kDflMaxBlock;
        const int swa_rows = std::min(pos, swa_cap);
        const size_t shard_b = archive.swa_shard_bytes(swa_rows);
        const size_t tot_b = (size_t)ng * shard_b;
        if (tot_b == 0 || tot_b > archive.ckpt_budget()) return false;

        // Enforce rolling per-slot cap BEFORE allocating to avoid unnecessary global evictions
        const int keep = archive.ckpt_keep();
        while ((int)S.swa_ckpts.size() >= keep) {
            int vic = -1;
            for (int i = 0; i < (int)S.swa_ckpts.size(); i++) {
                if (!S.swa_ckpts[i].pinned) { vic = i; break; }
            }
            if (vic < 0) {
                // All pinned: preserve index 0 (system prompt) and drop the next-oldest pinned boundary
                vic = (S.swa_ckpts.size() > 1) ? 1 : 0;
            }
            S.swa_ckpts.erase(S.swa_ckpts.begin() + vic);
        }

        // Enforce global checkpoint budget and host MemAvailable headroom
        while ((swa_ckpt_live_bytes().load() + tot_b > archive.ckpt_budget()) ||
               (qe_hostmem::headroom(false) < tot_b)) {
            if (!evict_one_slot_ckpt(slot)) break;
        }
        if (swa_ckpt_live_bytes().load() + tot_b > archive.ckpt_budget() ||
            qe_hostmem::headroom(false) < tot_b) {
            return false;
        }

        SwaCkpt ck;
        ck.pos = pos;
        ck.swa_rows = swa_rows;
        ck.total_bytes = tot_b;
        ck.pinned = pinned;
        for (int r = 0; r < ng; r++) {
            ck.shards[r] = std::make_shared<SwaCkptBuf>(shard_b);
        }
        run_all([&](int r) {
            workers[r]->extract_slot_kv(slot, swa_rows, 0, ck.shards[r]->data.data());
        });

        auto it = std::lower_bound(S.swa_ckpts.begin(), S.swa_ckpts.end(), pos,
                                   [](const SwaCkpt& a, int p) { return a.pos < p; });
        S.swa_ckpts.insert(it, std::move(ck));
        return true;
    }

    // Plan SWA-ring checkpoint positions along [reuse, n] for a prompt of length `n`.
    void plan_prefill_ckpts(int slot, const Config& cfg, const int* ids, int n, int reuse, int hint) {
        SlotState& S = slots[slot];
        S.pf_ckpts.clear();
        S.pf_ckpt_cur = 0;
        if (cap_active) return;
        const bool ck_on = archive.ckpt_enabled();
        const bool ps_on = archive.prefix_snap_enabled();
        if (!ck_on && !ps_on) return;

        const int swa_win = cfg.sliding_window;
        auto add_cp = [&](int pos, bool pinned, bool prefix_snap) {
            if (pos <= reuse || pos > n) return;
            for (auto& x : S.pf_ckpts) {
                if (x.pos == pos) {
                    x.pinned = x.pinned || pinned;
                    x.prefix_snap = x.prefix_snap || prefix_snap;
                    return;
                }
            }
            S.pf_ckpts.push_back({pos, pinned, prefix_snap});
        };

        // 1. System prompt / prefix hint (any length >= 256, warm prefix_snap up to 32K)
        if (hint >= 256 && hint < n && n > swa_win + kDflMaxBlock) {
            add_cp(hint, /*pinned=*/true, /*prefix_snap=*/ps_on && (hint <= 32768));
        }

        if (ck_on) {
            // 2. Message boundaries (<|start|> = 200022): first after system prompt + last 2 turns before tail
            if (n > swa_win) {
                const int msg_tok = env_int("GLIMMER_MSG_START_ID", cfg.msg_start_id);
                std::vector<int> msg_pos;
                for (int i = 24; i < n - 8; i++) {
                    if (ids[i] == msg_tok) msg_pos.push_back(i);
                }
                if (!msg_pos.empty()) {
                    auto near_pin = [&](int p) {
                        for (const auto& x : S.pf_ckpts) if (std::abs(x.pos - p) < 32) return true;
                        for (const auto& c : S.swa_ckpts) if (std::abs(c.pos - p) < 32) return true;
                        return false;
                    };
                    if (msg_pos.front() <= 4096 && !near_pin(msg_pos.front())) {
                        add_cp(msg_pos.front(), /*pinned=*/true, /*prefix_snap=*/false);
                    }
                    const int k_tail_msgs = 2;
                    for (int k = std::max(0, (int)msg_pos.size() - k_tail_msgs); k < (int)msg_pos.size(); k++) {
                        if (!near_pin(msg_pos[k])) add_cp(msg_pos[k], /*pinned=*/true, /*prefix_snap=*/false);
                    }
                }

                // 3. Periodic & fine-tail checkpoints so mid-message edits recover most of the prompt
                auto near_existing = [&](int p) {
                    for (const auto& x : S.pf_ckpts) if (std::abs(x.pos - p) < 128) return true;
                    for (const auto& c : S.swa_ckpts) if (std::abs(c.pos - p) < 128) return true;
                    return false;
                };
                const int every = archive.ckpt_every();
                const int tail_win = archive.tail_ckpt();
                const int fine_step = archive.tail_step();
                const int tail_lo = std::max(0, n - tail_win);
                const int fine_lo = std::max(0, n - 8192);

                // Keep up to 2 pre-tail periodic checkpoints (avoids wasted copies on 100K+ prefills)
                std::vector<int> pre_tail;
                for (int p = every; p < tail_lo; p += every) {
                    if (p > reuse && p < n - 128) pre_tail.push_back(p);
                }
                for (int k = std::max(0, (int)pre_tail.size() - 2); k < (int)pre_tail.size(); k++) {
                    if (!near_existing(pre_tail[k])) add_cp(pre_tail[k], false, false);
                }
                // Coarse tail [tail_lo, fine_lo) at 2048-token cadence
                const int coarse_step = std::max(2048, fine_step);
                int p0 = ((std::max(reuse, tail_lo) / coarse_step) + 1) * coarse_step;
                for (int p = p0; p < fine_lo && p < n - 128; p += coarse_step) {
                    if (p > reuse && !near_existing(p)) add_cp(p, false, false);
                }
                // Fine tail [fine_lo, n - 128) at tail_step (default 1024)
                int p1 = ((std::max(reuse, fine_lo) / fine_step) + 1) * fine_step;
                for (int p = p1; p < n - 128; p += fine_step) {
                    if (p > reuse && !near_existing(p)) add_cp(p, false, false);
                }
            }

            // 4. Prompt-end checkpoint before generation starts (protects against reply wrap / regen / REPLY_CHANGED)
            if (n >= 1024 && reuse < n) {
                add_cp(n, /*pinned=*/false, /*prefix_snap=*/false);
            }
        }

        std::sort(S.pf_ckpts.begin(), S.pf_ckpts.end(),
                  [](const SlotState::PlannedCkpt& a, const SlotState::PlannedCkpt& b) { return a.pos < b.pos; });
    }

    // Extract a slot's KV (or prefix [0, snap_len)) into the host RAM archive (or warm prefix cache)
    bool archive_slot_now(int slot, bool is_prefix_snap = false, int snap_len = 0, uint64_t protect_hash = 0) {
        if (slot < 0 || slot >= num_slots) return false;
        SlotState& S = slots[slot];
        const int n_tok = is_prefix_snap ? snap_len : (int)S.cached_ids.size();
        if (n_tok <= 0 || n_tok > (int)S.cached_ids.size()) return false;
        if (!is_prefix_snap) {
            if (!archive.ram_enabled() || n_tok < archive.archive_min_tokens()) return false;
        } else {
            if (!archive.prefix_snap_enabled()) return false;
        }

        const uint64_t sk = steer_key_of(S.steer);
        uint64_t chash = hash_token_ids(S.cached_ids.data(), (size_t)n_tok);
        if (sk != 0) chash = fnv64_update(chash, &sk, sizeof(sk));
        if (!is_prefix_snap) {
            if ((S.archived_hash == chash && S.archived_len == (size_t)n_tok) ||
                archive.has_ram_exact(chash, (size_t)n_tok)) {
                S.archived_hash = chash;
                S.archived_len = (size_t)n_tok;
                return true;
            }
        } else if (archive.has_prefix_snap(S.cached_ids.data(), n_tok, sk)) {
            return true;
        }

        const size_t shard_bytes = archive.shard_bytes_for(n_tok);
        const size_t tot_bytes = (size_t)workers.size() * shard_bytes;
        if (!is_prefix_snap && !archive.has_host_room_for(tot_bytes)) return false;

        const int ng = (int)workers.size();
        const int swa_cap = workers[0]->cfg->sliding_window + kDflMaxBlock;
        const int swa_rows = std::min(n_tok, swa_cap);
        const int n_pages = (n_tok + kKvPageSize - 1) / kKvPageSize;

        ArchiveEntry entry;
        entry.conv_id = is_prefix_snap ? 0 : (S.conv_id ? S.conv_id : next_conv_id++);
        if (!is_prefix_snap && S.conv_id == 0) S.conv_id = entry.conv_id;
        entry.affinity = S.affinity;
        entry.last_use = S.last_use ? S.last_use : ++tick;
        entry.last_tp = S.last_tp;
        entry.prio = S.prio;
        entry.ids.assign(S.cached_ids.begin(), S.cached_ids.begin() + n_tok);
        entry.swa_rows = swa_rows;
        entry.n_pages = n_pages;
        entry.content_hash = chash;
        entry.steer_key = sk;
        entry.total_bytes = tot_bytes;
        entry.is_prefix_snap = is_prefix_snap;

        // Carry up to arch_ckpts() SWA checkpoints (first pinned + newest) zero-copy into the RAM archive
        if (!is_prefix_snap && archive.arch_ckpts() > 0 && !S.swa_ckpts.empty()) {
            const int max_ac = archive.arch_ckpts();
            std::vector<const SwaCkpt*> eligible;
            for (const auto& ck : S.swa_ckpts) {
                if (ck.pos > 0 && ck.pos < n_tok && ck.shards[0]) eligible.push_back(&ck);
            }
            if ((int)eligible.size() <= max_ac) {
                for (const auto* ck : eligible) entry.swa_ckpts.push_back(*ck);
            } else {
                const SwaCkpt* first_pin = nullptr;
                for (const auto* ck : eligible) {
                    if (ck->pinned) { first_pin = ck; break; }
                }
                int take_tail = first_pin ? (max_ac - 1) : max_ac;
                if (first_pin) entry.swa_ckpts.push_back(*first_pin);
                for (int k = std::max(0, (int)eligible.size() - take_tail); k < (int)eligible.size(); k++) {
                    if (eligible[k] != first_pin) entry.swa_ckpts.push_back(*eligible[k]);
                }
            }
        }

        for (int r = 0; r < ng; r++) {
            entry.shards[r] = std::make_shared<std::vector<uint8_t>>(shard_bytes);
        }
        run_all([&](int r) {
            workers[r]->extract_slot_kv(slot, swa_rows, n_pages, entry.shards[r]->data());
        });

        bool ok = archive.put_ram(std::move(entry), true, protect_hash);
        if (ok && !is_prefix_snap) {
            S.archived_hash = chash;
            S.archived_len = (size_t)n_tok;
        }
        return ok;
    }

    // Evict coldest idle slot (lowest prio, then oldest last_use) that holds >= 1 page
    bool evict_coldest_idle_slot(int except_slot) {
        int victim = -1;
        for (int i = 0; i < num_slots; i++) {
            if (i == except_slot) continue;
            const SlotState& S = slots[i];
            if (S.active || S.prefilling || S.pages.empty()) continue;
            if (victim < 0 ||
                S.prio < slots[victim].prio ||
                (S.prio == slots[victim].prio && S.last_use < slots[victim].last_use)) {
                victim = i;
            }
        }
        if (victim < 0) return false;
        // Preserve eligible long conversation in host RAM before reclaiming its VRAM pages
        if (!slots[victim].cached_ids.empty()) {
            archive_slot_now(victim);
        }
        release_slot_pages(victim);
        evict_count++;
        return true;
    }

    bool alloc_pages_for_slot(int slot, int needed_tokens) {
        const int need = (needed_tokens + kKvPageSize - 1) / kKvPageSize;
        SlotState& S = slots[slot];
        if ((int)S.pages.size() >= need) return true;
        const int old_sz = (int)S.pages.size();
        while ((int)S.pages.size() < need) {
            if (free_pages.empty()) {
                if (!evict_coldest_idle_slot(slot)) return false;
            }
            S.pages.push_back(free_pages.back());
            free_pages.pop_back();
        }
        grow_count += ((int)S.pages.size() - old_sz);
        upload_page_table_slice(slot, old_sz, (int)S.pages.size() - old_sz);
        return true;
    }

    void trim_excess_pages(int slot, int keep_tokens) {
        const int keep = (keep_tokens + kKvPageSize - 1) / kKvPageSize;
        SlotState& S = slots[slot];
        while ((int)S.pages.size() > keep) {
            free_pages.push_back(S.pages.back());
            S.pages.pop_back();
        }
    }

    int count_active_slots() const {
        int c = 0;
        for (const auto& S : slots) if (S.active || S.prefilling) c++;
        return c;
    }

    // Safe prefix match length respecting SWA-2048 circular ring window (kv_cap = 2064)
    static int safe_lcp(const std::vector<int>& cached, const int* ids, int n, int swa_win) {
        const int clen = (int)cached.size();
        if (clen == 0 || n <= 1) return 0;
        int match = 0;
        const int lim = std::min(clen, n);
        while (match < lim && cached[match] == ids[match]) match++;
        if (match == n && match > 0) match--;  // always run at least 1 token for fresh logits
        if (match == 0) return 0;
        // SWA ring keeps [max(0, clen - kv_cap), clen) where kv_cap = swa_win + kDflMaxBlock.
        // Resuming at `match` requires [max(0, match - swa_win), match) to be 100% intact:
        const int kv_cap = swa_win + kDflMaxBlock;
        const int ring_lo = std::max(0, clen - kv_cap);
        const int need_lo = std::max(0, match - swa_win);
        if (ring_lo > need_lo) return 0;
        return match;
    }

    void start_threads() {
        int ng = (int)workers.size();
        for (int r = 0; r < ng; r++) {
            threads.emplace_back([this, r] {
                CUDA_CHECK(cudaSetDevice(workers[r]->dev));
                uint64_t seen = 0;
                while (true) {
                    std::function<void(int)> job;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return gen != seen; });
                        seen = gen;
                        if (stop) return;
                        job = cur_job;
                    }
                    job(r);
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        if (--pending == 0) done_cv.notify_all();
                    }
                }
            });
        }
    }

    void run_all(const std::function<void(int)>& fn) {
        if (workers.size() == 1) {
            CUDA_CHECK(cudaSetDevice(workers[0]->dev));
            fn(0);
            return;
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cur_job = fn;
            pending = (int)workers.size();
            gen++;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return pending == 0; });
    }

    ~Impl() {
        if (!threads.empty()) {
            {
                std::unique_lock<std::mutex> lk(mu);
                stop = true;
                gen++;
            }
            cv.notify_all();
            for (auto& t : threads) t.join();
        }
        for (auto& S : slots) {
            if (S.h_mask) cudaFreeHost(S.h_mask);
            if (S.h_spec_io) cudaFreeHost(S.h_spec_io);
        }
    }

    static void clear_req_mods(SlotState& S) {
        S.watch_stops = false;
        S.no_ahead = false;
        S.ignore_eos = false;
        S.no_lookup = false;
        S.constrained = false;
        S.force_ids.clear();
        S.force_pos = 0;
        S.banned_ids.clear();
        S.bias_ids.clear();
        S.bias_vals.clear();
        S.cut_after_tok = -1;
        S.capture_logits = false;
        S.logits_batched = false;
        S.captured_rows = 0;
        S.top_rows = 0;
        if (S.h_spec_io) std::memset(S.h_spec_io, 0, 32 * sizeof(int32_t));
    }

    static bool slot_needs_special(const SlotState& S) {
        return S.constrained || !S.banned_ids.empty() || !S.bias_ids.empty() ||
               S.capture_logits || S.logits_batched;
    }

    static bool mask_allows_unbanned(const uint32_t* mask_row, int vocab,
                                     const std::vector<int>& bias_ids,
                                     const std::vector<float>& bias_vals,
                                     const std::vector<int>& banned_ids) {
        std::vector<int> bans;
        bans.reserve(banned_ids.size() + 8);
        for (int id : banned_ids) bans.push_back(id);
        for (size_t i = 0; i < bias_ids.size(); i++) {
            if (bias_vals[i] <= -100.0f) bans.push_back(bias_ids[i]);
        }
        if (bans.empty()) return true;
        std::sort(bans.begin(), bans.end());
        bans.erase(std::unique(bans.begin(), bans.end()), bans.end());
        const int nwords = (vocab + 31) / 32;
        size_t bi = 0;
        for (int w = 0; w < nwords; w++) {
            uint32_t bits = mask_row[w];
            if (w == nwords - 1 && (vocab & 31)) {
                bits &= (1u << (vocab & 31)) - 1u;
            }
            if (!bits) continue;
            while (bi < bans.size() && (bans[bi] >> 5) < w) bi++;
            while (bi < bans.size() && (bans[bi] >> 5) == w) {
                bits &= ~(1u << (bans[bi] & 31));
                bi++;
            }
            if (bits) return true;
        }
        return false;
    }

    struct PreparedLogitMods {
        int n_rows = 0;
        int row_slots[kMaxSlots] = {};
        int mask_rows[kMaxSlots] = {};
        int bias_off[kMaxSlots] = {};
        int bias_cnt[kMaxSlots] = {};
        bool apply_bans[kMaxSlots] = {};
        bool any_capture = false;
        bool any_lpb = false;
        std::vector<int> h_bias_ids;
        std::vector<float> h_bias_vals;
    };

    PreparedLogitMods prepare_logit_mods(const int* row_slots, const int* mask_rows, int n_rows, int vocab) const {
        PreparedLogitMods pm;
        pm.n_rows = n_rows;
        for (int b = 0; b < n_rows; b++) {
            const int s = row_slots[b];
            pm.row_slots[b] = s;
            pm.mask_rows[b] = mask_rows ? mask_rows[b] : 0;
            const SlotState& S = slots[s];
            if (S.capture_logits) pm.any_capture = true;
            if (S.logits_batched) pm.any_lpb = true;
            pm.bias_off[b] = (int)pm.h_bias_ids.size();
            if (!S.bias_ids.empty() || !S.banned_ids.empty()) {
                // Deduplicate (banned_ids take precedence as -100.0f ban)
                if (S.banned_ids.empty()) {
                    for (size_t i = 0; i < S.bias_ids.size(); i++) {
                        pm.h_bias_ids.push_back(S.bias_ids[i]);
                        pm.h_bias_vals.push_back(S.bias_vals[i]);
                    }
                } else {
                    for (size_t i = 0; i < S.bias_ids.size(); i++) {
                        int id = S.bias_ids[i];
                        bool is_ban = std::find(S.banned_ids.begin(), S.banned_ids.end(), id) != S.banned_ids.end();
                        if (!is_ban) {
                            pm.h_bias_ids.push_back(id);
                            pm.h_bias_vals.push_back(S.bias_vals[i]);
                        }
                    }
                    for (int id : S.banned_ids) {
                        pm.h_bias_ids.push_back(id);
                        pm.h_bias_vals.push_back(-100.0f);
                    }
                }
            }
            pm.bias_cnt[b] = (int)pm.h_bias_ids.size() - pm.bias_off[b];
            if (pm.bias_cnt[b] > 0 && S.constrained && S.h_mask) {
                const uint32_t* mptr = S.h_mask + (size_t)pm.mask_rows[b] * workers[0]->mask_words;
                pm.apply_bans[b] = mask_allows_unbanned(mptr, vocab, S.bias_ids, S.bias_vals, S.banned_ids);
            } else {
                pm.apply_bans[b] = true;
            }
        }
        return pm;
    }

    void apply_logits_stage(Worker& w, const PreparedLogitMods& pm, bool any_sampled, int k_use, bool use_pinned_out) {
        const int n_rows = pm.n_rows;
        if (pm.any_capture) {
            w.ensure_raw_logits_pin();
            for (int b = 0; b < n_rows; b++) {
                if (slots[pm.row_slots[b]].capture_logits) {
                    CUDA_CHECK(cudaMemcpyAsync(w.h_raw_logits_pin + (size_t)b * w.v_l,
                                               w.logits + (size_t)b * w.v_l,
                                               (size_t)w.v_l * sizeof(float),
                                               cudaMemcpyDeviceToHost, w.stream));
                }
            }
        }
        if (pm.any_lpb) {
            logits_lse_rows(w.logits, w.v_l, n_rows, w.d_lse, w.stream);
            CUDA_CHECK(cudaMemcpyAsync(w.h_lse_pin, w.d_lse, (size_t)n_rows * sizeof(double),
                                       cudaMemcpyDeviceToHost, w.stream));
            topk_local_rows(w.logits, w.v_l, w.v_b, n_rows, kTopKMax,
                            w.d_topk_tmp, w.d_topk_out, w.stream);
            CUDA_CHECK(cudaMemcpyAsync(w.h_raw_topk_pin, w.d_topk_out,
                                       (size_t)n_rows * kTopKMax * sizeof(ValIdx),
                                       cudaMemcpyDeviceToHost, w.stream));
        }

        if (!pm.h_bias_ids.empty()) {
            const int tot = (int)pm.h_bias_ids.size();
            w.ensure_bias_cap(tot);
            CUDA_CHECK(cudaMemcpyAsync(w.d_bias_ids, pm.h_bias_ids.data(),
                                       (size_t)tot * sizeof(int), cudaMemcpyHostToDevice, w.stream));
            CUDA_CHECK(cudaMemcpyAsync(w.d_bias_vals, pm.h_bias_vals.data(),
                                       (size_t)tot * sizeof(float), cudaMemcpyHostToDevice, w.stream));
        }

        for (int b = 0; b < n_rows; b++) {
            const SlotState& S = slots[pm.row_slots[b]];
            float* row_logits = w.logits + (size_t)b * w.v_l;
            if (S.constrained && S.h_mask) {
                uint32_t* dm = w.d_mask + (size_t)b * w.mask_words;
                CUDA_CHECK(cudaMemcpyAsync(dm, S.h_mask + (size_t)pm.mask_rows[b] * w.mask_words,
                                           (size_t)w.mask_words * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, w.stream));
                apply_mask_row(row_logits, w.v_l, w.v_b, dm, w.stream);
            }
            if (pm.bias_cnt[b] > 0) {
                apply_sparse_bias_ban(row_logits, w.v_l, w.v_b,
                                      w.d_bias_ids + pm.bias_off[b],
                                      w.d_bias_vals + pm.bias_off[b],
                                      pm.bias_cnt[b], pm.apply_bans[b], w.stream);
            }
        }

        if (!any_sampled) {
            argmax_local_rows(w.logits, w.v_l, w.v_b, n_rows, w.d_argmax, w.stream);
            CUDA_CHECK(cudaMemcpyAsync(use_pinned_out ? w.h_argmax_pin : w.h_argmax,
                                       w.d_argmax, (size_t)n_rows * sizeof(ValIdx),
                                       cudaMemcpyDeviceToHost, w.stream));
        } else {
            topk_local_rows(w.logits, w.v_l, w.v_b, n_rows, k_use,
                            w.d_topk_tmp, w.d_topk_out, w.stream);
            CUDA_CHECK(cudaMemcpyAsync(use_pinned_out ? w.h_topk_pin : w.h_topk,
                                       w.d_topk_out, (size_t)n_rows * k_use * sizeof(ValIdx),
                                       cudaMemcpyDeviceToHost, w.stream));
        }
    }

    void finalize_logits_host(const PreparedLogitMods& pm, int vocab) {
        if (!pm.any_capture && !pm.any_lpb) return;
        const int ng = (int)workers.size();
        for (int b = 0; b < pm.n_rows; b++) {
            SlotState& S = slots[pm.row_slots[b]];
            S.captured_rows = 0;
            S.top_rows = 0;
        }
        for (int b = 0; b < pm.n_rows; b++) {
            SlotState& S = slots[pm.row_slots[b]];
            if (S.capture_logits) {
                int cr = S.captured_rows++;
                if ((int)S.captured_logits.size() <= cr) S.captured_logits.resize(cr + 1);
                S.captured_logits[cr].resize(vocab);
                for (int r = 0; r < ng; r++) {
                    const Worker& w = *workers[r];
                    std::memcpy(S.captured_logits[cr].data() + w.v_b,
                                w.h_raw_logits_pin + (size_t)b * w.v_l,
                                (size_t)w.v_l * sizeof(float));
                }
            }
            if (S.logits_batched) {
                int tr = S.top_rows++;
                if (tr < 8) {
                    double m = -1e300;
                    for (int r = 0; r < ng; r++) m = std::max(m, workers[r]->h_lse_pin[b]);
                    double s = 0.0;
                    for (int r = 0; r < ng; r++) s += std::exp(workers[r]->h_lse_pin[b] - m);
                    S.top_lse[tr] = m + std::log(s);

                    std::vector<ValIdx> merged;
                    merged.reserve(ng * kTopKMax);
                    for (int r = 0; r < ng; r++) {
                        const ValIdx* base = workers[r]->h_raw_topk_pin + (size_t)b * kTopKMax;
                        for (int j = 0; j < kTopKMax; j++) {
                            if (base[j].idx >= 0) merged.push_back(base[j]);
                        }
                    }
                    std::sort(merged.begin(), merged.end(), [](const ValIdx& a, const ValIdx& b) {
                        return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
                    });
                    int cnt = std::min((int)merged.size(), kTopKMax);
                    S.top_n[tr] = cnt;
                    for (int j = 0; j < cnt; j++) {
                        S.top_ids[tr][j] = merged[j].idx;
                        S.top_vals[tr][j] = merged[j].val;
                    }
                }
            }
        }
    }

    uint32_t next_ar_seq() {
        uint32_t s = ++ar_seq;
        if (s == 0) s = ++ar_seq;
        return s;
    }

    void forward_chunk(const Config& cfg, bool p2p, int slot, const int* ids, int m, int pos0,
                       bool need_logits, DebugDump* dbg, int n_logit_rows = 1) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int start_buf = ar_buf;
        const bool dev_p2p = (ng == 2 && p2p && use_p2p_bar);
        const uint32_t step_seq = dev_p2p ? next_ar_seq() : 0;
        const SlotState& S = slots[slot];
        const bool do_dfl_tap = (drafter_loaded && slot == dfl_owner_slot);
        const int end_target = S.prefilling ? S.pf_target : (pos0 + m);
        const int nl = need_logits ? std::clamp(n_logit_rows, 1, std::min(m, 8)) : 0;
        const bool use_pm = need_logits && (slot_needs_special(S) || nl > 1);
        PreparedLogitMods pm;
        if (use_pm) {
            int rslots[8], mrows[8];
            for (int j = 0; j < nl; j++) { rslots[j] = slot; mrows[j] = j; }
            pm = prepare_logit_mods(rslots, mrows, nl, cfg.vocab);
        }
        // Tier 9: check if this chunk contains any image tokens (>= kImgToken)
        std::vector<int> clean_ids;
        std::vector<int> img_dst_rows;
        std::vector<uint16_t> img_chunk_bf16;
        const int* upload_ids = ids;
        for (int j = 0; j < m; j++) {
            if (ids[j] >= kImgToken) {
                if (clean_ids.empty()) clean_ids.assign(ids, ids + m);
                clean_ids[j] = 0;
                const int p = pos0 + j;
                const int ord = (p >= 0 && p < (int)S.pf_img_ord.size()) ? S.pf_img_ord[p] : -1;
                CHECK(ord >= 0 && ord < S.pf_img_rows,
                      "glimmer: missing image embedding for pos %d (ord=%d, rows=%d)", p, ord, S.pf_img_rows);
                img_dst_rows.push_back(j);
                const uint16_t* src_row = S.pf_img.data() + (size_t)ord * H;
                img_chunk_bf16.insert(img_chunk_bf16.end(), src_row, src_row + H);
            }
        }
        if (!clean_ids.empty()) upload_ids = clean_ids.data();
        const int n_img_chunk = (int)img_dst_rows.size();
        auto wall_t0 = std::chrono::steady_clock::now();

        if (dbg) {
            dbg->embd_norm.resize((size_t)m * H);
            dbg->post_attn.assign(dbg->dump_layers.size(), {});
            dbg->layer_out.assign(dbg->dump_layers.size(), {});
            dbg->final_norm.resize((size_t)m * H);
            dbg->logits_last.resize(cfg.vocab);
        }

        run_all([&](int r) {
            Worker& w = *workers[r];
            Worker* peer = (ng == 2) ? workers[1 - r].get() : nullptr;
            int buf = start_buf;
            const bool do_prof = (prof != nullptr && r == 0);
            cudaEvent_t pe0 = nullptr, pe1 = nullptr;
            if (do_prof) {
                CUDA_CHECK(cudaEventCreate(&pe0));
                CUDA_CHECK(cudaEventCreate(&pe1));
            }
            auto tic = [&]() { if (do_prof) CUDA_CHECK(cudaEventRecord(pe0, w.stream)); };
            auto toc = [&](double& acc) {
                if (do_prof) {
                    CUDA_CHECK(cudaEventRecord(pe1, w.stream));
                    CUDA_CHECK(cudaEventSynchronize(pe1));
                    float ms = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, pe0, pe1));
                    acc += ms;
                }
            };

            if (dev_p2p) {
                w.h_args->tok = upload_ids[0];
                w.h_args->pos = pos0;
                w.h_args->seq = step_seq;
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(w.d_tokens, upload_ids, m * sizeof(int), cudaMemcpyHostToDevice, w.stream));

            // 1. Embed + scaleless RMSNorm (+ Tier 9 image embedding scatter when present)
            tic();
            embed_fq4_norm(w.embed, w.d_tokens, m, cfg.rms_norm_eps, w.resid, w.stream);
            if (n_img_chunk > 0) {
                const size_t img_bytes = (size_t)n_img_chunk * H * sizeof(bf16);
                CHECK(img_bytes <= w.w_scratch_bytes,
                      "glimmer: image chunk %zu bytes exceeds w_scratch %zu bytes", img_bytes, w.w_scratch_bytes);
                CUDA_CHECK(cudaMemcpyAsync(w.w_scratch, img_chunk_bf16.data(), img_bytes,
                                           cudaMemcpyHostToDevice, w.stream));
                CUDA_CHECK(cudaMemcpyAsync(w.d_img_rows, img_dst_rows.data(),
                                           (size_t)n_img_chunk * sizeof(int), cudaMemcpyHostToDevice, w.stream));
                scatter_img_embeds(w.resid, w.w_scratch, w.d_img_rows, n_img_chunk, H, w.stream);
            }
            if (dbg && r == 0) {
                CUDA_CHECK(cudaMemcpyAsync(dbg->embd_norm.data(), w.resid, (size_t)m * H * sizeof(float),
                                           cudaMemcpyDeviceToHost, w.stream));
            }
            // Pre-norm for layer 0
            rmsnorm_plus1(w.resid, w.layers[0].in_norm, m, H, cfg.rms_norm_eps, w.xn, w.stream);
            if (do_prof) toc(prof->embed_ms);

            const bool pf_bf16_ar = (m > kDflMaxBlock && use_bf16_ar && (ng == 1 || p2p));
            const bool pf_w4a8 = (use_w4a8 >= 2) || (use_w4a8 == 1 && m > kDflMaxBlock);
            auto ar_sandwich = [&](const bf16* post_w, const bf16* next_w, bf16* next_out,
                                   double* p_acc, int ar_idx) {
                tic();
                if (ng == 1) {
                    if (pf_bf16_ar) {
                        sandwich_add_norm_bf16(reinterpret_cast<const bf16*>(w.partial[buf]), nullptr,
                                               w.resid, post_w, cfg.post_norm_eps,
                                               next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    } else {
                        sandwich_add_norm(w.partial[buf], nullptr, w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    }
                } else if (dev_p2p) {
                    if (m <= 16) {
                        sandwich_add_norm(w.partial[buf], peer->partial[buf], w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream,
                                          w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args);
                    } else if (pf_bf16_ar) {
                        p2p_barrier(w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args, w.stream);
                        sandwich_add_norm_bf16(reinterpret_cast<const bf16*>(w.partial[buf]),
                                               reinterpret_cast<const bf16*>(peer->partial[buf]),
                                               w.resid, post_w, cfg.post_norm_eps,
                                               next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    } else {
                        p2p_barrier(w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args, w.stream);
                        sandwich_add_norm(w.partial[buf], peer->partial[buf], w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    }
                    buf ^= 1;
                } else {
                    if (!p2p) {
                        CUDA_CHECK(cudaMemcpyAsync(w.host_partial[buf], w.partial[buf],
                                                   (size_t)m * H * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                    }
                    CUDA_CHECK(cudaEventRecord(w.ready_ev[buf], w.stream));
                    barrier->wait();
                    CUDA_CHECK(cudaStreamWaitEvent(w.stream, peer->ready_ev[buf], 0));
                    const float* peer_ptr = p2p ? peer->partial[buf] : peer->host_partial[buf];
                    sandwich_add_norm(w.partial[buf], peer_ptr, w.resid, post_w, cfg.post_norm_eps,
                                      next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    CUDA_CHECK(cudaEventRecord(w.done_ev[buf], w.stream));
                    w.done_recorded[buf] = true;
                    barrier->wait();
                    buf ^= 1;
                }
                if (do_prof && p_acc) toc(*p_acc);
            };

            auto wait_partial_free = [&]() {
                if (ng == 2 && !dev_p2p && peer->done_recorded[buf]) {
                    CUDA_CHECK(cudaStreamWaitEvent(w.stream, peer->done_ev[buf], 0));
                }
            };

            for (int i = 0; i < cfg.layers; i++) {
                LayerW& L = w.layers[i];

                // QKV + Gate fused projection
                tic();
                if (pf_w4a8) {
                    w.w4a8_quant(w.xn, m, H);
                    fq4_w4a8_gemm_f32(L.qkvg, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.proj, m, w.stream);
                } else {
                    w.linear(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, m);
                }
                if (do_prof) toc(prof->qkvg_ms);

                // QK-norm + RoPE (SWA) / NoPE (Global) + KV write
                const int* pt = w.d_page_table + (size_t)slot * w.max_pages;
                const size_t swa_off = (size_t)slot * L.kv_cap;
                tic();
                if (L.k_q4) {
                    attn_prep_q4_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                      pos0, m, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                      w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream, nullptr, pt);
                } else {
                    attn_prep_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                   pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                   cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                   w.q_buf, L.k_cache, L.v_cache, w.stream, nullptr,
                                   L.is_swa ? nullptr : pt, swa_off);
                }
                if (do_prof) toc(prof->attn_prep_ms);

                // Attention + fused sigmoid(gate)
                tic();
                if (L.k_q4) {
                    if (m <= kDflMaxBlock) {
                        attn_dec_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                         w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, pos0, m, cfg.sliding_window,
                                         w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, nullptr, pt);
                    } else {
                        attn_prefill_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                             w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, pos0, m, w.attn_gated, w.stream, pt);
                    }
                } else if (m <= kDflMaxBlock) {
                    attn_dec_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                  w.nq_l, w.nkv_l, pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                  w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, nullptr,
                                  L.is_swa ? nullptr : pt, swa_off);
                } else {
                    attn_prefill_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                      w.nq_l, w.nkv_l, pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                      w.attn_gated, w.stream, L.is_swa ? nullptr : pt, swa_off);
                }
                if (do_prof) toc(L.is_swa ? prof->attn_swa_ms : prof->attn_glb_ms);

                // O projection -> partial[buf]
                wait_partial_free();
                tic();
                if (pf_w4a8) {
                    w.w4a8_quant(w.attn_gated, m, w.nq_l * 128);
                    if (pf_bf16_ar) {
                        fq4_w4a8_gemm_bf16(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                           reinterpret_cast<bf16*>(w.partial[buf]), m, w.stream);
                    } else {
                        fq4_w4a8_gemm_f32(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          w.partial[buf], m, w.stream);
                    }
                } else if (pf_bf16_ar) {
                    w.linear_bf16(L.o_proj, w.attn_gated, w.nq_l * 128, reinterpret_cast<bf16*>(w.partial[buf]), H, m);
                } else {
                    w.linear(L.o_proj, w.attn_gated, w.nq_l * 128, w.partial[buf], H, m);
                }
                if (do_prof) toc(prof->o_proj_ms);

                // All-reduce + post_attn_norm + resid add + pre_ffn_norm
                ar_sandwich(L.post_attn_norm, L.pre_ffn_norm, w.xn,
                            do_prof ? &prof->ar_attn_ms : nullptr, 2 * i);

                if (dbg && r == 0) {
                    for (size_t di = 0; di < dbg->dump_layers.size(); di++) {
                        if (dbg->dump_layers[di] == i) {
                            dbg->post_attn[di].resize((size_t)m * H);
                            CUDA_CHECK(cudaMemcpyAsync(dbg->post_attn[di].data(), w.resid,
                                                       (size_t)m * H * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                        }
                    }
                }

                // SwiGLU MLP
                tic();
                if (pf_w4a8) {
                    w.w4a8_quant(w.xn, m, H);
                    fq4_w4a8_glu_bf16(L.mlp_gate, L.mlp_up, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                      w.mlp_act, m, w.stream);
                } else if (m <= kDflMaxBlock) {
                    fq4_gemv_glu(L.mlp_gate, L.mlp_up, w.xn, H, w.mlp_act, w.i_l, m, w.stream);
                } else {
                    w.linear_bf16(L.mlp_gate, w.xn, H, reinterpret_cast<bf16*>(w.mlp_g), w.i_l, m);
                    w.linear_bf16(L.mlp_up, w.xn, H, reinterpret_cast<bf16*>(w.mlp_u), w.i_l, m);
                    silu_mul_bf16_in(reinterpret_cast<const bf16*>(w.mlp_g),
                                     reinterpret_cast<const bf16*>(w.mlp_u),
                                     w.mlp_act, (size_t)m * w.i_l, w.stream);
                }
                if (do_prof) toc(prof->mlp_gu_ms);

                // Down projection -> partial[buf]
                wait_partial_free();
                tic();
                if (pf_w4a8) {
                    w.w4a8_quant(w.mlp_act, m, w.i_l);
                    if (pf_bf16_ar) {
                        fq4_w4a8_gemm_bf16(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                           reinterpret_cast<bf16*>(w.partial[buf]), m, w.stream);
                    } else {
                        fq4_w4a8_gemm_f32(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          w.partial[buf], m, w.stream);
                    }
                } else if (pf_bf16_ar) {
                    w.linear_bf16(L.mlp_down, w.mlp_act, w.i_l, reinterpret_cast<bf16*>(w.partial[buf]), H, m);
                } else {
                    w.linear(L.mlp_down, w.mlp_act, w.i_l, w.partial[buf], H, m);
                }
                if (do_prof) toc(prof->mlp_down_ms);

                // All-reduce + post_ffn_norm + resid add + next layer's in_norm (or final_norm)
                const bf16* next_w = (i + 1 < cfg.layers) ? w.layers[i + 1].in_norm : w.final_norm;
                ar_sandwich(L.post_ffn_norm, next_w, w.xn,
                            do_prof ? &prof->ar_mlp_ms : nullptr, 2 * i + 1);

                // Tier 10: Activation steering on l_out residual (updates w.resid & re-norms w.xn)
                if (S.steer.on() && w.d_steer_w && i >= S.steer.lo && i <= S.steer.hi) {
                    steer_fix_single(w.resid, m, H, w.d_steer_w, S.steer.vec, S.steer.mode,
                                     i, cfg.layers, S.steer.scale, next_w, cfg.rms_norm_eps,
                                     w.xn, w.stream);
                }
                // Tier 10: Residual capture on unsteered l_out (GPU 0 only)
                if (cap_active && r == 0 && pos0 + m > cap_r0) {
                    steer_capture_resid(w.resid, m, std::max(0, cap_r0 - pos0), H,
                                        w.d_cap_acc + (size_t)i * H, w.stream);
                }

                // Tap target residual for DFlash-2 context KV ring (only for rows within final 2048 window)
                if (do_dfl_tap && pos0 + m > end_target - kDflWin) {
                    for (int tj = 0; tj < kDflTaps; tj++) {
                        if (w.dfl.taps[tj] == i) {
                            dfl_tap(w.resid, m, tj, w.dfl.tap, 0, H, w.stream);
                        }
                    }
                }

                if (dbg && r == 0) {
                    for (size_t di = 0; di < dbg->dump_layers.size(); di++) {
                        if (dbg->dump_layers[di] == i) {
                            dbg->layer_out[di].resize((size_t)m * H);
                            CUDA_CHECK(cudaMemcpyAsync(dbg->layer_out[di].data(), w.resid,
                                                       (size_t)m * H * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                        }
                    }
                }
            }

            // Inject DFlash-2 context KV for rows within the final 2048-token window
            if (do_dfl_tap) {
                const int win_lo = std::max(pos0, end_target - kDflWin);
                if (win_lo < pos0 + m) {
                    const int row_off = win_lo - pos0;
                    w.dfl_ctx_inject(row_off, (pos0 + m) - win_lo, win_lo);
                }
            }

            if (dbg && r == 0) {
                std::vector<bf16> tmp_fn((size_t)m * H);
                CUDA_CHECK(cudaMemcpyAsync(tmp_fn.data(), w.xn, (size_t)m * H * sizeof(bf16),
                                           cudaMemcpyDeviceToHost, w.stream));
                CUDA_CHECK(cudaStreamSynchronize(w.stream));
                for (size_t j = 0; j < tmp_fn.size(); j++) dbg->final_norm[j] = __bfloat162float(tmp_fn[j]);
            }

            if (need_logits) {
                tic();
                const bf16* x_tail = w.xn + (size_t)(m - nl) * H;
                if (nl == 1 && use_w4a8 >= 2) {
                    w.w4a8_quant(x_tail, 1, H);
                    fq4_w4a8_gemm_f32(w.lm_head, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.logits, 1, w.stream);
                } else {
                    fq4_gemv(w.lm_head, x_tail, H, w.logits, w.v_l, nl, w.stream);
                }
                logits_softcap(w.logits, (size_t)nl * w.v_l,
                               cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);

                if (dbg) {
                    CUDA_CHECK(cudaMemcpyAsync(dbg->logits_last.data() + w.v_b,
                                               w.logits + (size_t)(nl - 1) * w.v_l,
                                               (size_t)w.v_l * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                }

                if (use_pm) {
                    const bool sampled = (S.samp.temperature > 0.0f);
                    const int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
                    apply_logits_stage(w, pm, sampled, k_use, false);
                } else if (S.samp.temperature <= 0.0f) {
                    argmax_local(w.logits, w.v_l, w.v_b, w.d_argmax, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(&w.h_argmax[0], w.d_argmax, sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                } else {
                    int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
                    topk_local_d(w.logits, w.v_l, w.v_b, k_use, w.d_topk_tmp, w.d_topk_out, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(w.h_topk, w.d_topk_out, k_use * sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                }
                if (do_prof) toc(prof->lm_head_ms);
            }

            CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (do_prof) {
                CUDA_CHECK(cudaEventDestroy(pe0));
                CUDA_CHECK(cudaEventDestroy(pe1));
            }
        });

        if (use_pm) finalize_logits_host(pm, cfg.vocab);

        if (prof) {
            prof->wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            prof->steps++;
        }

        if (ng == 2) ar_buf = (start_buf + 2 * cfg.layers) & 1;
    }

    struct PfSeg {
        int slot;
        int orig_i;
        int pos0;
        int take;
        int row0;
        bool is_last;
    };

    // Exp 6g: Batched multi-slot prefill (packs up to pf_chunk tokens from multiple prompts into one W4A8 pass!)
    void forward_chunk_multi(const Config& cfg, bool p2p, const std::vector<PfSeg>& segs,
                             const std::vector<int>& packed_ids, bool any_last_sampled) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int m = (int)packed_ids.size();
        const int start_buf = ar_buf;
        const bool dev_p2p = (ng == 2 && p2p && use_p2p_bar);
        const uint32_t step_seq = dev_p2p ? next_ar_seq() : 0;

        int last_rows[kMaxSlots];
        int last_slots[kMaxSlots];
        int n_last = 0;
        bool any_last_special = false;
        for (const auto& sg : segs) {
            if (sg.is_last && n_last < kMaxSlots) {
                last_rows[n_last] = sg.row0 + sg.take - 1;
                last_slots[n_last] = sg.slot;
                if (slot_needs_special(slots[sg.slot])) any_last_special = true;
                n_last++;
            }
        }
        PreparedLogitMods pm;
        if (n_last > 0 && any_last_special) {
            pm = prepare_logit_mods(last_slots, nullptr, n_last, cfg.vocab);
        }

        // Tier 9: collect any image rows across packed segments
        std::vector<int> clean_ids;
        std::vector<int> img_dst_rows;
        std::vector<uint16_t> img_chunk_bf16;
        const int* upload_ids = packed_ids.data();
        for (const auto& sg : segs) {
            const SlotState& S = slots[sg.slot];
            for (int j = 0; j < sg.take; j++) {
                const int r_idx = sg.row0 + j;
                if (packed_ids[r_idx] >= kImgToken) {
                    if (clean_ids.empty()) clean_ids = packed_ids;
                    clean_ids[r_idx] = 0;
                    const int p = sg.pos0 + j;
                    const int ord = (p >= 0 && p < (int)S.pf_img_ord.size()) ? S.pf_img_ord[p] : -1;
                    CHECK(ord >= 0 && ord < S.pf_img_rows,
                          "glimmer: missing image embedding in multi prefill (slot=%d pos=%d)", sg.slot, p);
                    img_dst_rows.push_back(r_idx);
                    const uint16_t* src_row = S.pf_img.data() + (size_t)ord * H;
                    img_chunk_bf16.insert(img_chunk_bf16.end(), src_row, src_row + H);
                }
            }
        }
        if (!clean_ids.empty()) upload_ids = clean_ids.data();
        const int n_img_chunk = (int)img_dst_rows.size();

        run_all([&](int r) {
            Worker& w = *workers[r];
            Worker* peer = (ng == 2) ? workers[1 - r].get() : nullptr;
            int buf = start_buf;
            if (dev_p2p) {
                w.h_args->tok = upload_ids[0];
                w.h_args->pos = 0;
                w.h_args->seq = step_seq;
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(w.d_tokens, upload_ids, m * sizeof(int),
                                       cudaMemcpyHostToDevice, w.stream));

            embed_fq4_norm(w.embed, w.d_tokens, m, cfg.rms_norm_eps, w.resid, w.stream);
            if (n_img_chunk > 0) {
                const size_t img_bytes = (size_t)n_img_chunk * H * sizeof(bf16);
                CHECK(img_bytes <= w.w_scratch_bytes,
                      "glimmer: multi image chunk %zu bytes exceeds w_scratch %zu bytes", img_bytes, w.w_scratch_bytes);
                CUDA_CHECK(cudaMemcpyAsync(w.w_scratch, img_chunk_bf16.data(), img_bytes,
                                           cudaMemcpyHostToDevice, w.stream));
                CUDA_CHECK(cudaMemcpyAsync(w.d_img_rows, img_dst_rows.data(),
                                           (size_t)n_img_chunk * sizeof(int), cudaMemcpyHostToDevice, w.stream));
                scatter_img_embeds(w.resid, w.w_scratch, w.d_img_rows, n_img_chunk, H, w.stream);
            }
            rmsnorm_plus1(w.resid, w.layers[0].in_norm, m, H, cfg.rms_norm_eps, w.xn, w.stream);

            const bool pf_bf16_ar = (m > kDflMaxBlock && use_bf16_ar && (ng == 1 || p2p));
            const bool pf_w4a8 = (use_w4a8 >= 2) || (use_w4a8 == 1 && m > kDflMaxBlock);

            auto ar_sandwich = [&](const bf16* post_w, const bf16* next_w, bf16* next_out, int ar_idx) {
                if (ng == 1) {
                    if (pf_bf16_ar) {
                        sandwich_add_norm_bf16(reinterpret_cast<const bf16*>(w.partial[buf]), nullptr,
                                               w.resid, post_w, cfg.post_norm_eps,
                                               next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    } else {
                        sandwich_add_norm(w.partial[buf], nullptr, w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    }
                } else if (dev_p2p) {
                    if (m <= 16) {
                        sandwich_add_norm(w.partial[buf], peer->partial[buf], w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream,
                                          w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args);
                    } else if (pf_bf16_ar) {
                        p2p_barrier(w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args, w.stream);
                        sandwich_add_norm_bf16(reinterpret_cast<const bf16*>(w.partial[buf]),
                                               reinterpret_cast<const bf16*>(peer->partial[buf]),
                                               w.resid, post_w, cfg.post_norm_eps,
                                               next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    } else {
                        p2p_barrier(w.p2p_ready + ar_idx, peer->p2p_ready + ar_idx, w.d_args, w.stream);
                        sandwich_add_norm(w.partial[buf], peer->partial[buf], w.resid, post_w, cfg.post_norm_eps,
                                          next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    }
                    buf ^= 1;
                } else {
                    if (!p2p) {
                        CUDA_CHECK(cudaMemcpyAsync(w.host_partial[buf], w.partial[buf],
                                                   (size_t)m * H * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                    }
                    CUDA_CHECK(cudaEventRecord(w.ready_ev[buf], w.stream));
                    barrier->wait();
                    CUDA_CHECK(cudaStreamWaitEvent(w.stream, peer->ready_ev[buf], 0));
                    const float* peer_ptr = p2p ? peer->partial[buf] : peer->host_partial[buf];
                    sandwich_add_norm(w.partial[buf], peer_ptr, w.resid, post_w, cfg.post_norm_eps,
                                      next_w, cfg.rms_norm_eps, next_out, m, H, w.stream);
                    CUDA_CHECK(cudaEventRecord(w.done_ev[buf], w.stream));
                    w.done_recorded[buf] = true;
                    barrier->wait();
                    buf ^= 1;
                }
            };

            auto wait_partial_free = [&]() {
                if (ng == 2 && !dev_p2p && peer->done_recorded[buf]) {
                    CUDA_CHECK(cudaStreamWaitEvent(w.stream, peer->done_ev[buf], 0));
                }
            };

            for (int i = 0; i < cfg.layers; i++) {
                LayerW& L = w.layers[i];

                // Batched QKVG across all packed prompts
                if (pf_w4a8) {
                    w.w4a8_quant(w.xn, m, H);
                    fq4_w4a8_gemm_f32(L.qkvg, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.proj, m, w.stream);
                } else {
                    w.linear(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, m);
                }

                // Per-segment QK-norm/RoPE/KV-write + FA2 attention (reuses verified kernels!)
                for (const auto& sg : segs) {
                    const int* pt = w.d_page_table + (size_t)sg.slot * w.max_pages;
                    const size_t swa_off = (size_t)sg.slot * L.kv_cap;
                    const float* proj_s = w.proj + (size_t)sg.row0 * w.qkvg_rows;
                    bf16* q_s = w.q_buf + (size_t)sg.row0 * w.nq_l * 128;
                    bf16* out_s = w.attn_gated + (size_t)sg.row0 * w.nq_l * 128;
                    if (L.k_q4) {
                        attn_prep_q4_d128(proj_s, w.qkvg_rows, w.nq_l, w.nkv_l,
                                          sg.pos0, sg.take, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                          q_s, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream, nullptr, pt);
                        if (sg.take <= kDflMaxBlock) {
                            attn_dec_q4_d128(q_s, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                             proj_s, w.qkvg_rows, w.nq_l, w.nkv_l, sg.pos0, sg.take,
                                             cfg.sliding_window, w.dec_part_o, w.dec_part_ml, out_s, w.stream,
                                             nullptr, pt);
                        } else {
                            attn_prefill_q4_d128(q_s, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                                 proj_s, w.qkvg_rows, w.nq_l, w.nkv_l, sg.pos0, sg.take,
                                                 out_s, w.stream, pt);
                        }
                    } else {
                        attn_prep_d128(proj_s, w.qkvg_rows, w.nq_l, w.nkv_l,
                                       sg.pos0, sg.take, L.is_swa, cfg.sliding_window, L.kv_cap,
                                       cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                       q_s, L.k_cache, L.v_cache, w.stream, nullptr,
                                       L.is_swa ? nullptr : pt, swa_off);
                        if (sg.take <= kDflMaxBlock) {
                            attn_dec_d128(q_s, L.k_cache, L.v_cache, proj_s, w.qkvg_rows,
                                          w.nq_l, w.nkv_l, sg.pos0, sg.take, L.is_swa, cfg.sliding_window, L.kv_cap,
                                          w.dec_part_o, w.dec_part_ml, out_s, w.stream, nullptr,
                                          L.is_swa ? nullptr : pt, swa_off);
                        } else {
                            attn_prefill_d128(q_s, L.k_cache, L.v_cache, proj_s, w.qkvg_rows,
                                              w.nq_l, w.nkv_l, sg.pos0, sg.take, L.is_swa, cfg.sliding_window, L.kv_cap,
                                              out_s, w.stream, L.is_swa ? nullptr : pt, swa_off);
                        }
                    }
                }

                // Batched O projection + AR
                wait_partial_free();
                if (pf_w4a8) {
                    w.w4a8_quant(w.attn_gated, m, w.nq_l * 128);
                    if (pf_bf16_ar) {
                        fq4_w4a8_gemm_bf16(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                           reinterpret_cast<bf16*>(w.partial[buf]), m, w.stream);
                    } else {
                        fq4_w4a8_gemm_f32(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          w.partial[buf], m, w.stream);
                    }
                } else if (pf_bf16_ar) {
                    w.linear_bf16(L.o_proj, w.attn_gated, w.nq_l * 128, reinterpret_cast<bf16*>(w.partial[buf]), H, m);
                } else {
                    w.linear(L.o_proj, w.attn_gated, w.nq_l * 128, w.partial[buf], H, m);
                }
                ar_sandwich(L.post_attn_norm, L.pre_ffn_norm, w.xn, 2 * i);

                // Batched SwiGLU MLP + Down + AR
                if (pf_w4a8) {
                    w.w4a8_quant(w.xn, m, H);
                    fq4_w4a8_glu_bf16(L.mlp_gate, L.mlp_up, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                      w.mlp_act, m, w.stream);
                } else if (m <= kDflMaxBlock) {
                    fq4_gemv_glu(L.mlp_gate, L.mlp_up, w.xn, H, w.mlp_act, w.i_l, m, w.stream);
                } else {
                    w.linear_bf16(L.mlp_gate, w.xn, H, reinterpret_cast<bf16*>(w.mlp_g), w.i_l, m);
                    w.linear_bf16(L.mlp_up, w.xn, H, reinterpret_cast<bf16*>(w.mlp_u), w.i_l, m);
                    silu_mul_bf16_in(reinterpret_cast<const bf16*>(w.mlp_g),
                                     reinterpret_cast<const bf16*>(w.mlp_u),
                                     w.mlp_act, (size_t)m * w.i_l, w.stream);
                }

                wait_partial_free();
                if (pf_w4a8) {
                    w.w4a8_quant(w.mlp_act, m, w.i_l);
                    if (pf_bf16_ar) {
                        fq4_w4a8_gemm_bf16(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                           reinterpret_cast<bf16*>(w.partial[buf]), m, w.stream);
                    } else {
                        fq4_w4a8_gemm_f32(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          w.partial[buf], m, w.stream);
                    }
                } else if (pf_bf16_ar) {
                    w.linear_bf16(L.mlp_down, w.mlp_act, w.i_l, reinterpret_cast<bf16*>(w.partial[buf]), H, m);
                } else {
                    w.linear(L.mlp_down, w.mlp_act, w.i_l, w.partial[buf], H, m);
                }
                const bf16* next_w = (i + 1 < cfg.layers) ? w.layers[i + 1].in_norm : w.final_norm;
                ar_sandwich(L.post_ffn_norm, next_w, w.xn, 2 * i + 1);
                if (w.d_steer_w) {
                    for (const auto& sg : segs) {
                        const auto& st = slots[sg.slot].steer;
                        if (st.on() && i >= st.lo && i <= st.hi) {
                            steer_fix_single(w.resid + (size_t)sg.row0 * H, sg.take, H,
                                             w.d_steer_w, st.vec, st.mode, i, cfg.layers, st.scale,
                                             next_w, cfg.rms_norm_eps,
                                             w.xn + (size_t)sg.row0 * H, w.stream);
                        }
                    }
                }
            }

            if (n_last > 0) {
                for (int li = 0; li < n_last; li++) {
                    CUDA_CHECK(cudaMemcpyAsync(w.q_buf + (size_t)li * H,
                                               w.xn + (size_t)last_rows[li] * H,
                                               (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, w.stream));
                }
                fq4_gemv(w.lm_head, w.q_buf, H, w.logits, w.v_l, n_last, w.stream);
                logits_softcap(w.logits, (size_t)n_last * w.v_l,
                               cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);
                if (any_last_special) {
                    apply_logits_stage(w, pm, any_last_sampled, kTopKMax, false);
                } else if (!any_last_sampled) {
                    argmax_local_rows(w.logits, w.v_l, w.v_b, n_last, w.d_argmax, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(w.h_argmax, w.d_argmax, (size_t)n_last * sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                } else {
                    topk_local_rows(w.logits, w.v_l, w.v_b, n_last, kTopKMax,
                                    w.d_topk_tmp, w.d_topk_out, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(w.h_topk, w.d_topk_out, (size_t)n_last * kTopKMax * sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
        });

        if (n_last > 0 && any_last_special) finalize_logits_host(pm, cfg.vocab);

        if (ng == 2) ar_buf = (start_buf + 2 * cfg.layers) & 1;
    }

    // Multi-slot batched decode step (B = 1..32 concurrent slots) with lazy per-(B, mode) CUDA graphs!
    void decode_batch_step(const Config& cfg, bool p2p, const int* slot_ids, int B, bool any_sampled) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const bool dev_p2p = (ng == 2 && p2p && use_p2p_bar);
        const int mode = any_sampled ? 1 : 0;
        const int k_use = kTopKMax;
        const bool batch_prof = (env_int("GLIMMER_BATCH_PROF", 0) != 0);
        const int batch_w4a8_min = env_int("GLIMMER_BATCH_W4A8_MIN", 17);
        const bool batch_w4a8 = (use_w4a8 != 0) && (B >= batch_w4a8_min);
        bool any_special = false;
        bool any_steered = false;
        for (int i = 0; i < B; i++) {
            const SlotState& Si = slots[slot_ids[i]];
            if (slot_needs_special(Si)) any_special = true;
            if (Si.steer.on() && !steer_vecs.empty()) any_steered = true;
        }
        const int st_idx = any_steered ? 1 : 0;
        PreparedLogitMods pm;
        if (any_special) pm = prepare_logit_mods(slot_ids, nullptr, B, cfg.vocab);
        const bool can_graph = use_graph && !prof && !batch_prof && !any_special && (ng == 1 || dev_p2p);

        StageProfile local_prof{};
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (batch_prof) {
            CUDA_CHECK(cudaSetDevice(workers[0]->dev));
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
        }

        auto record_body = [&](int r) {
            Worker& w = *workers[r];
            Worker* peer = (ng == 2) ? workers[1 - r].get() : nullptr;
            const bool do_p = batch_prof && (r == 0);
            auto tic = [&]() { if (do_p) CUDA_CHECK(cudaEventRecord(ev0, w.stream)); };
            auto toc = [&](double& acc) {
                if (!do_p) return;
                CUDA_CHECK(cudaEventRecord(ev1, w.stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                acc += ms;
            };
            CUDA_CHECK(cudaMemcpyAsync(w.d_bargs, w.h_bargs, sizeof(BatchArgs),
                                       cudaMemcpyHostToDevice, w.stream));
            if (peer) {
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));
            }
            tic();
            embed_fq4_norm(w.embed, w.d_bargs->tok, B, cfg.rms_norm_eps, w.resid, w.stream);
            rmsnorm_plus1(w.resid, w.layers[0].in_norm, B, H, cfg.rms_norm_eps, w.xn, w.stream);
            toc(local_prof.embed_ms);

            for (int i = 0; i < cfg.layers; i++) {
                LayerW& L = w.layers[i];
                const bool batch_bf16_ar = batch_w4a8 && use_bf16_ar;
                tic();
                if (batch_w4a8) {
                    // For i > 0 with batch_bf16_ar, previous layer's ar_mlp already emitted w4a8_xq/xsc/xgsum!
                    if (i == 0 || !batch_bf16_ar) w.w4a8_quant(w.xn, B, H);
                    fq4_w4a8_32_gemm_f32(L.qkvg, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.proj, B, w.stream);
                } else {
                    fq4_gemv(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, B, w.stream);
                }
                toc(local_prof.qkvg_ms);
                if (L.k_q4) {
                    tic();
                    attn_prep_batch_q4(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, w.d_bargs, B,
                                       w.max_pages, w.d_page_table, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                       w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream);
                    toc(local_prof.attn_prep_ms);
                    tic();
                    attn_dec_batch_q4(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                      w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, w.d_bargs, B,
                                      cfg.sliding_window, w.max_pages, w.d_page_table,
                                      w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream);
                    toc(local_prof.attn_glb_ms);
                } else {
                    tic();
                    attn_prep_batch_bf16(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, w.d_bargs, B,
                                         L.is_swa, L.kv_cap, w.max_pages, L.is_swa ? nullptr : w.d_page_table,
                                         cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                         w.q_buf, L.k_cache, L.v_cache, w.stream);
                    toc(local_prof.attn_prep_ms);
                    tic();
                    attn_dec_batch_bf16(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                        w.nq_l, w.nkv_l, w.d_bargs, B, L.is_swa, cfg.sliding_window, L.kv_cap,
                                        w.max_pages, L.is_swa ? nullptr : w.d_page_table,
                                        w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream);
                    toc(L.is_swa ? local_prof.attn_swa_ms : local_prof.attn_glb_ms);
                }
                tic();
                if (batch_bf16_ar) {
                    w.w4a8_quant(w.attn_gated, B, w.nq_l * 128);
                    fq4_w4a8_32_gemm_bf16(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          reinterpret_cast<bf16*>(w.partial[0]), B, w.stream);
                } else if (batch_w4a8) {
                    w.w4a8_quant(w.attn_gated, B, w.nq_l * 128);
                    fq4_w4a8_32_gemm_f32(L.o_proj, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.partial[0], B, w.stream);
                } else {
                    fq4_gemv(L.o_proj, w.attn_gated, w.nq_l * 128, w.partial[0], H, B, w.stream);
                }
                toc(local_prof.o_proj_ms);
                tic();
                if (batch_bf16_ar) {
                    sandwich_add_norm_bf16_w4a8(reinterpret_cast<const bf16*>(w.partial[0]),
                                                peer ? reinterpret_cast<const bf16*>(peer->partial[0]) : nullptr,
                                                w.resid, L.post_attn_norm, cfg.post_norm_eps,
                                                L.pre_ffn_norm, cfg.rms_norm_eps,
                                                w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, B, H, w.stream,
                                                peer ? (w.p2p_ready + 2 * i) : nullptr,
                                                peer ? (peer->p2p_ready + 2 * i) : nullptr,
                                                peer ? w.d_args : nullptr);
                } else {
                    sandwich_add_norm(w.partial[0], peer ? peer->partial[0] : nullptr,
                                      w.resid, L.post_attn_norm, cfg.post_norm_eps,
                                      L.pre_ffn_norm, cfg.rms_norm_eps, w.xn, B, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i) : nullptr,
                                      peer ? w.d_args : nullptr);
                }
                toc(local_prof.ar_attn_ms);

                tic();
                if (batch_w4a8) {
                    if (!batch_bf16_ar) w.w4a8_quant(w.xn, B, H);
                    fq4_w4a8_32_glu_bf16(L.mlp_gate, L.mlp_up, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.mlp_act, B, w.stream);
                } else {
                    fq4_gemv_glu(L.mlp_gate, L.mlp_up, w.xn, H, w.mlp_act, w.i_l, B, w.stream);
                }
                toc(local_prof.mlp_gu_ms);
                tic();
                if (batch_bf16_ar) {
                    w.w4a8_quant(w.mlp_act, B, w.i_l);
                    fq4_w4a8_32_gemm_bf16(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum,
                                          reinterpret_cast<bf16*>(w.partial[1]), B, w.stream);
                } else if (batch_w4a8) {
                    w.w4a8_quant(w.mlp_act, B, w.i_l);
                    fq4_w4a8_32_gemm_f32(L.mlp_down, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.partial[1], B, w.stream);
                } else {
                    fq4_gemv(L.mlp_down, w.mlp_act, w.i_l, w.partial[1], H, B, w.stream);
                }
                toc(local_prof.mlp_down_ms);
                const bf16* next_w = (i + 1 < cfg.layers) ? w.layers[i + 1].in_norm : w.final_norm;
                tic();
                if (batch_bf16_ar && (i + 1 < cfg.layers) && !any_steered) {
                    sandwich_add_norm_bf16_w4a8(reinterpret_cast<const bf16*>(w.partial[1]),
                                                peer ? reinterpret_cast<const bf16*>(peer->partial[1]) : nullptr,
                                                w.resid, L.post_ffn_norm, cfg.post_norm_eps,
                                                next_w, cfg.rms_norm_eps,
                                                w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, B, H, w.stream,
                                                peer ? (w.p2p_ready + 2 * i + 1) : nullptr,
                                                peer ? (peer->p2p_ready + 2 * i + 1) : nullptr,
                                                peer ? w.d_args : nullptr);
                } else if (batch_bf16_ar) {
                    sandwich_add_norm_bf16(reinterpret_cast<const bf16*>(w.partial[1]),
                                           peer ? reinterpret_cast<const bf16*>(peer->partial[1]) : nullptr,
                                           w.resid, L.post_ffn_norm, cfg.post_norm_eps,
                                           next_w, cfg.rms_norm_eps, w.xn, B, H, w.stream,
                                           peer ? (w.p2p_ready + 2 * i + 1) : nullptr,
                                           peer ? (peer->p2p_ready + 2 * i + 1) : nullptr,
                                           peer ? w.d_args : nullptr);
                    if (any_steered) {
                        steer_fix_batch(w.resid, B, H, w.d_steer_w, w.d_steer_sl, w.d_steer_sc,
                                        w.d_bargs, i, cfg.layers, next_w, cfg.rms_norm_eps, w.xn, w.stream);
                        if (i + 1 < cfg.layers) w.w4a8_quant(w.xn, B, H);
                    }
                } else {
                    sandwich_add_norm(w.partial[1], peer ? peer->partial[1] : nullptr,
                                      w.resid, L.post_ffn_norm, cfg.post_norm_eps,
                                      next_w, cfg.rms_norm_eps, w.xn, B, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? w.d_args : nullptr);
                    if (any_steered) {
                        steer_fix_batch(w.resid, B, H, w.d_steer_w, w.d_steer_sl, w.d_steer_sc,
                                        w.d_bargs, i, cfg.layers, next_w, cfg.rms_norm_eps, w.xn, w.stream);
                    }
                }
                toc(local_prof.ar_mlp_ms);
            }

            tic();
            fq4_gemv(w.lm_head, w.xn, H, w.logits, w.v_l, B, w.stream);
            logits_softcap(w.logits, (size_t)B * w.v_l, cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);
            if (any_special) {
                apply_logits_stage(w, pm, mode == 1, k_use, true);
            } else if (mode == 0) {
                argmax_local_rows(w.logits, w.v_l, w.v_b, B, w.d_argmax, w.stream);
                CUDA_CHECK(cudaMemcpyAsync(w.h_argmax_pin, w.d_argmax, B * sizeof(ValIdx),
                                           cudaMemcpyDeviceToHost, w.stream));
            } else {
                topk_local_rows(w.logits, w.v_l, w.v_b, B, k_use, w.d_topk_tmp, w.d_topk_out, w.stream);
                CUDA_CHECK(cudaMemcpyAsync(w.h_topk_pin, w.d_topk_out, (size_t)B * k_use * sizeof(ValIdx),
                                           cudaMemcpyDeviceToHost, w.stream));
            }
            toc(local_prof.lm_head_ms);
        };

        const uint32_t step_seq = (ng == 2 && dev_p2p) ? next_ar_seq() : 0;
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            w.h_bargs->seq = step_seq;
            w.h_args->seq = step_seq;
            for (int i = 0; i < B; i++) {
                const int s = slot_ids[i];
                w.h_bargs->tok[i] = slots[s].last_tok;
                w.h_bargs->slot[i] = s;
                w.h_bargs->pos[i] = (int)slots[s].cached_ids.size();
            }
        }

        if (can_graph) {
            if (!workers[0]->batch_graph[B][mode][st_idx]) {
                run_all([&](int r) {
                    Worker& w = *workers[r];
                    CUDA_CHECK(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal));
                    record_body(r);
                    cudaGraph_t g = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(w.stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&w.batch_graph[B][mode][st_idx], g, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                    w.batch_graph_topk[B] = k_use;
                });
            }
            for (int r = 0; r < ng; r++) {
                Worker& w = *workers[r];
                CUDA_CHECK(cudaSetDevice(w.dev));
                CUDA_CHECK(cudaGraphLaunch(w.batch_graph[B][mode][st_idx], w.stream));
            }
            for (int r = 0; r < ng; r++) {
                Worker& w = *workers[r];
                CUDA_CHECK(cudaSetDevice(w.dev));
                CUDA_CHECK(cudaStreamSynchronize(w.stream));
                if (mode == 0) std::memcpy(w.h_argmax, w.h_argmax_pin, B * sizeof(ValIdx));
                else std::memcpy(w.h_topk, w.h_topk_pin, (size_t)B * k_use * sizeof(ValIdx));
            }
        } else {
            // Eager fallback (host barrier if !dev_p2p or profiling)
            auto wall_t0 = std::chrono::steady_clock::now();
            run_all([&](int r) {
                Worker& w = *workers[r];
                if (ng == 1 || dev_p2p) {
                    record_body(r);
                    CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    if (mode == 0) std::memcpy(w.h_argmax, w.h_argmax_pin, B * sizeof(ValIdx));
                    else std::memcpy(w.h_topk, w.h_topk_pin, (size_t)B * k_use * sizeof(ValIdx));
                } else {
                    // Non-P2P fallback: step each slot serially via forward_chunk
                    for (int i = 0; i < B; i++) {
                        // handled outside run_all below
                    }
                }
            });
            if (any_special && (ng == 1 || dev_p2p)) {
                finalize_logits_host(pm, cfg.vocab);
            }
            if (ng == 2 && !dev_p2p) {
                for (int i = 0; i < B; i++) {
                    const int s = slot_ids[i];
                    const int t = slots[s].last_tok;
                    forward_chunk(cfg, p2p, s, &t, 1, (int)slots[s].cached_ids.size(), true, nullptr);
                    for (int r = 0; r < ng; r++) {
                        if (mode == 0) workers[r]->h_argmax[i] = workers[r]->h_argmax[0];
                        else std::memcpy(workers[r]->h_topk + i * k_use, workers[r]->h_topk, k_use * sizeof(ValIdx));
                    }
                }
            }
            double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            if (prof) {
                prof->wall_ms += wms;
                prof->steps++;
            }
            if (batch_prof) {
                local_prof.wall_ms = wms;
                local_prof.steps = 1;
                char tag[64];
                snprintf(tag, sizeof(tag), "batch B=%d pos0=%d mode=%d", B, workers[0]->h_bargs->pos[0], mode);
                local_prof.print(tag);
                CUDA_CHECK(cudaSetDevice(workers[0]->dev));
                CUDA_CHECK(cudaEventDestroy(ev0));
                CUDA_CHECK(cudaEventDestroy(ev1));
            }
        }
    }

    // Fused CUDA-graphed DFlash-2 Draft (B tokens) + Target Verify (B tokens) + Context Inject
    // Appends accepted tokens (1..B) to `slots[slot].cached_ids`.
    // When out_buf/out_cnt are provided (spec_step_out), writes all acc+1 emitted tokens directly;
    // otherwise queues them in `spec_queue` and returns spec_queue[0] for Engine::step().
    int spec_step(const Config& cfg, bool p2p, int slot, int anchor_tok, int pos,
                  int max_acc = -1, int* out_buf = nullptr, int* out_cnt = nullptr) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int B = draft_B;
        const int M = B - 1;
        const bool need_cap = (!workers[0]->dfl.spec_graph) ||
                              (workers[0]->dfl.spec_graph_B != B) ||
                              (workers[0]->dfl.spec_graph_slot != slot);

        if (need_cap) {
            run_all([&](int r) {
                Worker& w = *workers[r];
                Worker* peer = (ng == 2) ? workers[1 - r].get() : nullptr;
                auto& d = w.dfl;
                if (d.spec_graph) {
                    CUDA_CHECK(cudaGraphExecDestroy(d.spec_graph));
                    d.spec_graph = nullptr;
                }
                CUDA_CHECK(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal));

                // 0. Upload step args (anchor tok, pos, P2P seq)
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));

                // ---- PHASE A: DFlash-2 Draft (B tokens -> d.d_tok[0..B-1]) ----
                dfl_set_block_tokens(d.d_tok, &w.d_args->tok, d.mask_id, B, w.stream);
                dfl_embed_fq4(w.embed, d.d_tok, B, d.x, w.stream);

                for (int l = 0; l < kDflLayers; l++) {
                    auto& DL = d.L[l];
                    dfl_rms(d.x, H, DL.in_ln, B, H, d.eps, d.h, w.stream);
                    bf16_gemm_skinny(DL.akp, kDflKp, H, d.h, H, d.dyn, kDflKp, B, w.stream);
                    dfl_conv(nullptr, d.h, d.dyn, 0, DL.acb, B, d.hc, nullptr, w.stream);
                    fq4_gemv(DL.qkv, d.hc, H, d.proj, kDflQkv, B, w.stream);
                    dfl_qkv_block(d.proj, DL.qn, DL.kn, w.inv_freq, &w.d_args->pos, B, d.eps,
                                  d.q, d.kb, d.vb, w.stream);
                    dfl_attn(d.q, d.kb, d.vb, d.k_ring[l], d.v_ring[l], d.ring_tag,
                             &w.d_args->pos, B, d.work, d.att, w.stream);
                    fq4_gemv(DL.o_proj, d.att, kDflNq * kDflHd, d.att_ov, H, B, w.stream);
                    dfl_conv(d.att_ov, nullptr, d.dyn, 1, DL.acb, B, nullptr, d.x, w.stream);

                    dfl_rms(d.x, H, DL.post_ln, B, H, d.eps, d.h, w.stream);
                    bf16_gemm_skinny(DL.mkp, kDflKp, H, d.h, H, d.dyn, kDflKp, B, w.stream);
                    dfl_conv(nullptr, d.h, d.dyn, 0, DL.mcb, B, d.hc, nullptr, w.stream);
                    fq4_gemv_glu(DL.mlp_gate, DL.mlp_up, d.hc, H, w.mlp_act, w.i_l, B, w.stream);
                    const int mbuf = l & 1;
                    fq4_gemv(DL.mlp_down, w.mlp_act, w.i_l, d.mlp_ov[mbuf], H, B, w.stream);
                    const float* mo = d.mlp_ov[mbuf];
                    if (peer) {
                        dfl_p2p_sum(d.mlp_ov[mbuf], peer->dfl.mlp_ov[mbuf], d.red, B, H,
                                    w.p2p_ready + 104 + l, peer->p2p_ready + 104 + l,
                                    w.d_args, w.stream);
                        mo = d.red;
                    }
                    dfl_conv(mo, nullptr, d.dyn, 1, DL.mcb, B, nullptr, d.x, w.stream);
                }

                // Final norm + shared target lm_head (output_multiplier=1.0, no softcap!) on rows 1..B-1
                dfl_rms(d.x + H, H, d.norm, M, H, d.eps, d.hid, w.stream);
                fq4_gemv(w.lm_head, d.hid, H, d.logits, w.v_l, M, w.stream);
                dfl_top16_local(d.logits, w.v_l, w.v_b, M, d.tk_chunk, d.tk_pairs, w.stream);
                dfl_top16_merge(d.tk_pairs, peer ? peer->dfl.tk_pairs : nullptr, M,
                                d.unary, d.cand,
                                peer ? (w.p2p_ready + 109) : nullptr,
                                peer ? (peer->p2p_ready + 109) : nullptr,
                                peer ? w.d_args : nullptr, w.stream);
                if (r == 0) {
                    bf16_gemm_skinny(d.sel_h, kDflRank, H, d.hid, H, d.hp, kDflRank, M, w.stream);
                    dfl_select(d.unary, d.cand, d.hp, d.pred_cb, d.succ_cb, M, cfg.vocab, d.d_tok, w.stream);
                }
                if (peer) {
                    dfl_bcast_toks(d.d_tok, peer->dfl.d_tok, B, r,
                                   w.p2p_ready + 110, peer->p2p_ready + 110, w.d_args, w.stream);
                }

                // ---- PHASE B: Target Verify (B rows, MMA skinny + decode-style attn + taps) ----
                embed_fq4_norm(w.embed, d.d_tok, B, cfg.rms_norm_eps, w.resid, w.stream);
                rmsnorm_plus1(w.resid, w.layers[0].in_norm, B, H, cfg.rms_norm_eps, w.xn, w.stream);

                for (int i = 0; i < cfg.layers; i++) {
                    LayerW& L = w.layers[i];
                    const int* pt = w.d_page_table + (size_t)slot * w.max_pages;
                    const size_t swa_off = (size_t)slot * L.kv_cap;
                    fq4_gemv(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, B, w.stream);
                    if (L.k_q4) {
                        attn_prep_q4_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                          0, B, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                          w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream, &w.d_args->pos, pt);
                        attn_dec_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                         w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, 0, B, cfg.sliding_window,
                                         w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos, pt);
                    } else {
                        attn_prep_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                       0, B, L.is_swa, cfg.sliding_window, L.kv_cap,
                                       cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                       w.q_buf, L.k_cache, L.v_cache, w.stream, &w.d_args->pos,
                                       L.is_swa ? nullptr : pt, swa_off);
                        attn_dec_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                      w.nq_l, w.nkv_l, 0, B, L.is_swa, cfg.sliding_window, L.kv_cap,
                                      w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos,
                                      L.is_swa ? nullptr : pt, swa_off);
                    }
                    fq4_gemv(L.o_proj, w.attn_gated, w.nq_l * 128, w.partial[0], H, B, w.stream);
                    sandwich_add_norm(w.partial[0], peer ? peer->partial[0] : nullptr,
                                      w.resid, L.post_attn_norm, cfg.post_norm_eps,
                                      L.pre_ffn_norm, cfg.rms_norm_eps, w.xn, B, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i) : nullptr,
                                      peer ? w.d_args : nullptr);

                    fq4_gemv_glu(L.mlp_gate, L.mlp_up, w.xn, H, w.mlp_act, w.i_l, B, w.stream);
                    fq4_gemv(L.mlp_down, w.mlp_act, w.i_l, w.partial[1], H, B, w.stream);
                    const bf16* next_w = (i + 1 < cfg.layers) ? w.layers[i + 1].in_norm : w.final_norm;
                    sandwich_add_norm(w.partial[1], peer ? peer->partial[1] : nullptr,
                                      w.resid, L.post_ffn_norm, cfg.post_norm_eps,
                                      next_w, cfg.rms_norm_eps, w.xn, B, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? w.d_args : nullptr);

                    for (int tj = 0; tj < kDflTaps; tj++) {
                        if (d.taps[tj] == i) {
                            dfl_tap(w.resid, B, tj, d.tap, 0, H, w.stream);
                        }
                    }
                }

                // Target logits + softcap + local argmax for all B rows
                fq4_gemv(w.lm_head, w.xn, H, d.logits, w.v_l, B, w.stream);
                logits_softcap(d.logits, (size_t)B * w.v_l, cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);
                argmax_local_rows(d.logits, w.v_l, w.v_b, B, d.d_v_argmax, w.stream);
                CUDA_CHECK(cudaMemcpyAsync(d.h_v_argmax_pin, d.d_v_argmax, B * sizeof(ValIdx),
                                           cudaMemcpyDeviceToHost, w.stream));
                if (r == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d.h_tok_pin, d.d_tok, B * sizeof(int),
                                               cudaMemcpyDeviceToHost, w.stream));
                }

                cudaGraph_t g = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(w.stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&d.spec_graph, g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
                d.spec_graph_B = B;
                d.spec_graph_slot = slot;
            });
        }

        // Launch fused Draft+Verify graph on all GPUs
        const uint32_t step_seq = (ng == 2 && p2p) ? next_ar_seq() : 0;
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            w.h_args->tok = anchor_tok;
            w.h_args->pos = pos;
            w.h_args->seq = step_seq;
        }
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            CUDA_CHECK(cudaGraphLaunch(w.dfl.spec_graph, w.stream));
        }
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }

        // Phase C: Host exact greedy acceptance check
        const int* draft = workers[0]->dfl.h_tok_pin;
        int tgt[kDflMaxBlock];
        for (int j = 0; j < B; j++) {
            ValIdx best = {-FLT_MAX, 0};
            for (int r = 0; r < ng; r++) {
                const ValIdx& c = workers[r]->dfl.h_v_argmax_pin[j];
                if (c.val > best.val || (c.val == best.val && c.idx < best.idx)) best = c;
            }
            tgt[j] = best.idx;
        }

        const int acc_lim = (max_acc >= 0) ? std::min(B - 1, max_acc) : (B - 1);
        int acc = 0;
        while (acc < acc_lim && tgt[acc] == draft[acc + 1]) acc++;

        static const bool dfl_trace = (env_int("GLIMMER_DFL_TRACE", 0) != 0);
        if (dfl_trace && spec_stats.steps < 5) {
            fprintf(stderr, "[dfl_trace step=%llu pos=%d acc=%d] draft:", (unsigned long long)spec_stats.steps, pos, acc);
            for (int j = 0; j < B; j++) fprintf(stderr, " %d", draft[j]);
            fprintf(stderr, " | tgt:");
            for (int j = 0; j < B; j++) fprintf(stderr, " %d", tgt[j]);
            fprintf(stderr, "\n");
        }

        spec_stats.steps++;
        spec_stats.accepted += (uint64_t)acc;
        spec_stats.emitted += (uint64_t)(acc + 1);

        // Commit accepted tokens to slot cached_ids & emit/queue predictions
        SlotState& S = slots[slot];
        for (int j = 0; j <= acc; j++) S.cached_ids.push_back(draft[j]);
        spec_queue.clear();
        spec_qpos = 0;
        if (out_buf && out_cnt) {
            for (int j = 0; j <= acc; j++) out_buf[j] = tgt[j];
            *out_cnt = acc + 1;
        } else {
            for (int j = 0; j <= acc; j++) spec_queue.push_back(tgt[j]);
            spec_qpos = 1;  // returning spec_queue[0] now
        }
        S.last_tok = tgt[acc];
        dfl_synced_pos = (int)S.cached_ids.size();

        // Asynchronously inject accepted rows (0..acc) into drafter context KV ring!
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            w.dfl_ctx_inject(0, acc + 1, pos);
        }

        return tgt[0];
    }

    int pick_token_row(int slot, int row_idx, bool topk_fetched, int k_fetched) {
        const int ng = (int)workers.size();
        SlotState& S = slots[slot];
        if (S.force_pos < S.force_ids.size()) {
            int tok = S.force_ids[S.force_pos++];
            if (S.force_pos >= S.force_ids.size()) {
                S.force_ids.clear();
                S.force_pos = 0;
            }
            return tok;
        }
        if (!topk_fetched) {
            ValIdx best = {-FLT_MAX, 0};
            for (int r = 0; r < ng; r++) {
                const ValIdx& c = workers[r]->h_argmax[row_idx];
                if (c.val > best.val || (c.val == best.val && c.idx < best.idx)) best = c;
            }
            return best.idx;
        }
        if (S.samp.temperature <= 0.0f) {
            ValIdx best = {-FLT_MAX, 0};
            for (int r = 0; r < ng; r++) {
                const ValIdx& c = workers[r]->h_topk[(size_t)row_idx * k_fetched];
                if (c.val > best.val || (c.val == best.val && c.idx < best.idx)) best = c;
            }
            return best.idx;
        }

        std::vector<ValIdx> cands;
        cands.reserve(ng * k_fetched);
        ValIdx fallback = {-FLT_MAX, 0};
        for (int r = 0; r < ng; r++) {
            const ValIdx* base = workers[r]->h_topk + (size_t)row_idx * k_fetched;
            for (int j = 0; j < k_fetched; j++) {
                ValIdx v = base[j];
                if (v.idx >= 0) {
                    if (v.val > fallback.val || (v.val == fallback.val && v.idx < fallback.idx)) fallback = v;
                    if (v.val <= -3.0e38f) continue;  // masked or banned
                    if (S.samp.presence_penalty != 0.f || S.samp.frequency_penalty != 0.f) {
                        auto it = S.rep_counts.find(v.idx);
                        if (it != S.rep_counts.end() && it->second > 0) {
                            v.val -= S.samp.frequency_penalty * it->second + S.samp.presence_penalty;
                        }
                    }
                    cands.push_back(v);
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const ValIdx& a, const ValIdx& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
        });
        if (S.samp.top_k > 0 && (int)cands.size() > S.samp.top_k) cands.resize(S.samp.top_k);
        if (cands.empty()) return fallback.idx;

        float max_l = cands[0].val;
        float inv_t = 1.0f / S.samp.temperature;
        std::vector<float> probs(cands.size());
        double sum = 0.0;
        for (size_t i = 0; i < cands.size(); i++) {
            double p = std::exp((double)(cands[i].val - max_l) * inv_t);
            probs[i] = (float)p;
            sum += p;
        }
        if (sum <= 0.0) return cands[0].idx;
        for (float& p : probs) p = (float)(p / sum);

        if (S.samp.min_p > 0.f) {
            float thresh = probs[0] * S.samp.min_p;
            size_t keep = 1;
            while (keep < probs.size() && probs[keep] >= thresh) keep++;
            probs.resize(keep);
            cands.resize(keep);
        }
        if (S.samp.top_p > 0.f && S.samp.top_p < 1.0f) {
            float cum = 0.f;
            size_t keep = 0;
            for (size_t i = 0; i < probs.size(); i++) {
                cum += probs[i];
                keep = i + 1;
                if (cum >= S.samp.top_p) break;
            }
            probs.resize(keep);
            cands.resize(keep);
        }

        double psum = 0.0;
        for (float p : probs) psum += p;
        std::uniform_real_distribution<double> dist(0.0, psum);
        double rv = dist(S.rng);
        double acc = 0.0;
        int chosen = cands[0].idx;
        for (size_t i = 0; i < probs.size(); i++) {
            acc += probs[i];
            if (rv <= acc) { chosen = cands[i].idx; break; }
        }
        S.rep_counts[chosen]++;
        // Ensure batched logprobs top-64 table always contains the emitted token (even if rank 65..128 on TP2)
        if (S.logits_batched && S.top_rows > 0) {
            const int tr = 0;
            bool found = false;
            for (int j = 0; j < S.top_n[tr]; j++) {
                if (S.top_ids[tr][j] == chosen) { found = true; break; }
            }
            if (!found) {
                for (int r = 0; r < ng && !found; r++) {
                    const ValIdx* base = workers[r]->h_raw_topk_pin + (size_t)row_idx * kTopKMax;
                    for (int j = 0; j < kTopKMax; j++) {
                        if (base[j].idx == chosen) {
                            int pos = (S.top_n[tr] < kTopKMax) ? S.top_n[tr]++ : (kTopKMax - 1);
                            S.top_ids[tr][pos] = chosen;
                            S.top_vals[tr][pos] = base[j].val;
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
        return chosen;
    }
};

Engine::Engine(const std::string& model_dir, const std::vector<int>& devices, int max_ctx, int num_slots)
    : cfg_(Config::load(model_dir)), devices_(devices) {
    auto t0 = std::chrono::steady_clock::now();
    if (devices_.empty()) {
        int ndev = 0;
        CUDA_CHECK(cudaGetDeviceCount(&ndev));
        CHECK(ndev >= 1, "glimmer: no CUDA devices found");
        int use = std::min(ndev, 2);
        for (int i = 0; i < use; i++) devices_.push_back(i);
    }
    const int ng = (int)devices_.size();
    CHECK(ng == 1 || ng == 2, "glimmer: supports 1 or 2 GPUs (got %d)", ng);

    if (max_ctx <= 0) max_ctx = 131072;
    max_ctx_ = std::min(max_ctx, cfg_.max_pos);

    int use_slots = (num_slots > 0) ? num_slots : env_int("GLIMMER_SLOTS", kMaxSlots);
    use_slots = std::clamp(use_slots, 1, kMaxSlots);

    // Probe P2P between GPU 0 & GPU 1
    p2p_ = false;
    if (ng == 2) {
        int c01 = 0, c10 = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&c01, devices_[0], devices_[1]));
        CUDA_CHECK(cudaDeviceCanAccessPeer(&c10, devices_[1], devices_[0]));
        if (c01 && c10 && env_int("GLIMMER_P2P", 1) != 0) {
            CUDA_CHECK(cudaSetDevice(devices_[0]));
            cudaError_t e0 = cudaDeviceEnablePeerAccess(devices_[1], 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
            CUDA_CHECK(cudaSetDevice(devices_[1]));
            cudaError_t e1 = cudaDeviceEnablePeerAccess(devices_[0], 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
            p2p_ = (e0 == cudaSuccess && e1 == cudaSuccess);
        }
    }

    // Open only LLM safetensors shards from index (skips shard 4 vision encoder)
    SafeTensors st;
    std::string idx_path = model_dir + "/model.safetensors.index.json";
    Json idx = Json::parse(Config::read_file_str(idx_path));
    const Json& wmap = idx["weight_map"];
    std::set<std::string> llm_shards;
    for (const auto& kv : wmap.obj) {
        const std::string& k = kv.first;
        if (k.rfind("model.language_model.", 0) == 0 || k.rfind("lm_head.", 0) == 0) {
            llm_shards.insert(kv.second.str);
        }
    }
    for (const std::string& sh : llm_shards) {
        st.open(model_dir + "/" + sh);
    }

    impl_ = std::make_unique<Impl>(ng, use_slots);
    const int kv4_env = env_int("GLIMMER_KV4", -1);
    const bool use_kv4 = (kv4_env >= 0) ? (kv4_env != 0) : (ng == 1 ? (max_ctx_ > 131072) : (max_ctx_ > 524288));
    for (int r = 0; r < ng; r++) {
        impl_->workers[r]->rank = r;
        impl_->workers[r]->dev = devices_[r];
        impl_->workers[r]->ngpu = ng;
        impl_->workers[r]->cfg = &cfg_;
        impl_->workers[r]->max_ctx = max_ctx_;
        impl_->workers[r]->num_slots = use_slots;
        impl_->workers[r]->use_kv4 = use_kv4;
    }
    if (ng > 1) impl_->start_threads();

    // Load weights, SWA rings, and workspaces first
    impl_->run_all([&](int r) {
        impl_->workers[r]->init_and_load(st, p2p_);
    });

    // Tier 10: Load activation steering vectors (QE_STEER / QE_STEER_DIR / QE_STEER_DEFAULT)
    impl_->steer_vecs = qsteer::steer_load_env(cfg_.hidden, cfg_.layers, model_dir, &impl_->steer_def);
    impl_->steer_json = qsteer::steer_info_json(impl_->steer_vecs, impl_->steer_def);
    if (!impl_->steer_vecs.empty()) {
        for (const auto& sv : impl_->steer_vecs) {
            fprintf(stderr, "[glimmer] %s\n", sv.log_line().c_str());
        }
        std::vector<float> packed = qsteer::steer_pack(impl_->steer_vecs);
        const size_t bytes = packed.size() * sizeof(float);
        impl_->run_all([&](int r) {
            Worker& w = *impl_->workers[r];
            w.d_steer_w = (float*)w.dalloc(bytes, true, false);
            CUDA_CHECK(cudaMemcpyAsync(w.d_steer_w, packed.data(), bytes, cudaMemcpyHostToDevice, w.stream));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
        });
        qsteer::steer_select(impl_->steer_vecs, impl_->steer_def, -2, 1.f, -1, -1, -1, &impl_->pending_steer);
    }

    // Load DFlash-2 before sizing the global KV pool so VRAM budget accounts for it cleanly
    if (const char* draft_env = std::getenv("GLIMMER_DRAFT"); draft_env && draft_env[0]) {
        int b = env_int("GLIMMER_DRAFT_B", 0);
        load_drafter(draft_env, b);
    }

    // Size and allocate the paged Global NoPE KV pool across all GPUs identically
    const int min_pages = (max_ctx_ + kKvPageSize - 1) / kKvPageSize;
    int pool_pages = min_pages;
    if (use_slots > 1) {
        const int n_glb = cfg_.layers - (int)std::count(cfg_.is_swa.begin(), cfg_.is_swa.end(), true);
        const int nkv_l = impl_->workers[0]->nkv_l;
        const size_t bytes_per_page = (size_t)n_glb * 2 * kKvPageSize * nkv_l * (use_kv4 ? 80 : 256);
        const int env_pool_toks = env_int("GLIMMER_POOL_TOKENS", 0);
        if (env_pool_toks > 0) {
            pool_pages = std::max(min_pages, (env_pool_toks + kKvPageSize - 1) / kKvPageSize);
        } else {
            size_t min_free = SIZE_MAX;
            for (int r = 0; r < ng; r++) {
                CUDA_CHECK(cudaSetDevice(devices_[r]));
                size_t fb = 0, tb = 0;
                CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
                min_free = std::min(min_free, fb);
            }
            const size_t reserve = impl_->drafter_loaded ? (size_t)(1.5e9) : (size_t)(2.2e9);
            const size_t avail = (min_free > reserve) ? (min_free - reserve) : 0;
            const int max_fit = (int)(avail / bytes_per_page);
            const int cap_pages = use_slots * min_pages;
            pool_pages = std::max(min_pages, std::min(max_fit, cap_pages));
        }
    }
    impl_->run_all([&](int r) {
        impl_->workers[r]->alloc_global_kv_pool(pool_pages);
    });
    impl_->init_page_pool(pool_pages, min_pages);
    impl_->archive.init(cfg_, ng, impl_->workers[0]->nkv_l, use_kv4);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[glimmer] loaded Muse Glimmer 1.5 (FQ4 g256%s) on %d GPU(s) [p2p=%s] in %.2f s: "
            "weights=%.2f GB/GPU, kv=%.2f GB/GPU (slots=%d, max_ctx=%d, pool=%lld tok, 39 SWA-%d + 13 Global %s)\n",
            impl_->use_w4a8 ? " + W4A8" : "",
            ng, p2p_ ? "yes" : "no", dt,
            impl_->workers[0]->weight_bytes / 1e9,
            impl_->workers[0]->kv_bytes / 1e9,
            use_slots, max_ctx_, (long long)pool_pages * kKvPageSize,
            cfg_.sliding_window, use_kv4 ? "Q4-g32" : "BF16");
}

Engine::~Engine() = default;

void Engine::load_drafter(const std::string& draft_dir, int block_size) {
    auto t0 = std::chrono::steady_clock::now();
    Json cfg_j = Json::parse(Config::read_file_str(draft_dir + "/config.json"));
    const Json& dc = cfg_j["dflash_config"];
    int cfg_B = (int)dc["block_size"].num;
    int mask_id = (int)dc["mask_token_id"].num;
    float eps = cfg_j.has("rms_norm_eps") ? (float)cfg_j["rms_norm_eps"].num : 1e-5f;
    int taps[kDflTaps] = {1, 13, 25, 37, 49};
    if (dc.has("target_layer_ids") && dc["target_layer_ids"].arr.size() == kDflTaps) {
        for (int j = 0; j < kDflTaps; j++) taps[j] = (int)dc["target_layer_ids"].arr[j].num;
    }
    int use_B = (block_size > 0) ? block_size : cfg_B;
    if (use_B < 2) use_B = 2;
    if (use_B > kDflMaxBlock) use_B = kDflMaxBlock;

    SafeTensors st;
    st.open(draft_dir + "/model.safetensors");
    impl_->run_all([&](int r) {
        impl_->workers[r]->load_drafter(st, use_B, mask_id, taps, eps);
    });
    impl_->drafter_loaded = true;
    impl_->draft_B = use_B;
    impl_->dfl_owner_slot = -1;
    impl_->dfl_synced_pos = 0;
    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;
    impl_->spec_stats = {};
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[glimmer] loaded DFlash-2 assistant (block=%d, mask=%d, taps=[%d,%d,%d,%d,%d]) in %.2f s: "
            "weights=%.2f GB (GPU0), bufs=%.2f GB/GPU\n",
            use_B, mask_id, taps[0], taps[1], taps[2], taps[3], taps[4], dt,
            impl_->workers[0]->dfl.weight_bytes / 1e9,
            impl_->workers[0]->dfl.buf_bytes / 1e9);
}

bool Engine::has_drafter() const { return impl_->drafter_loaded; }
int Engine::draft_block_size() const { return impl_->draft_B; }
SpecStats Engine::spec_stats() const { return impl_->spec_stats; }
void Engine::reset_spec_stats() { impl_->spec_stats = {}; }
int Engine::num_slots() const { return impl_->num_slots; }
int64_t Engine::pool_tokens() const { return (int64_t)impl_->total_pages * kKvPageSize; }

int Engine::can_admit(int n) const {
    if (n <= 0 || n > max_ctx_) return 0;
    bool has_idle = false;
    int avail_pages = (int)impl_->free_pages.size();
    for (int i = 0; i < impl_->num_slots; i++) {
        const SlotState& S = impl_->slots[i];
        if (!S.active && !S.prefilling) {
            has_idle = true;
            avail_pages += (int)S.pages.size();
        }
    }
    if (!has_idle) return 0;
    const int need = (n + kKvPageSize - 1) / kKvPageSize;
    return (avail_pages >= need) ? 1 : 0;
}

void Engine::set_limit(int slot, int tokens) {
    if (slot >= 0 && slot < impl_->num_slots) {
        impl_->slots[slot].limit_remaining = tokens;
    }
}

void StageProfile::print(const char* tag) const {
    if (steps <= 0) return;
    double inv = 1.0 / steps;
    double sum = (embed_ms + qkvg_ms + attn_prep_ms + attn_swa_ms + attn_glb_ms +
                  o_proj_ms + ar_attn_ms + mlp_gu_ms + mlp_down_ms + ar_mlp_ms + lm_head_ms) * inv;
    double wall = wall_ms * inv;
    printf("\n=== Stage Profile: %s (avg over %d step(s)) ===\n", tag, steps);
    auto row = [&](const char* name, double v) {
        printf("  %-14s %7.3f ms  (%5.1f%%)\n", name, v * inv, 100.0 * (v * inv) / wall);
    };
    row("embed+ln0", embed_ms);
    row("qkvg", qkvg_ms);
    row("attn_prep", attn_prep_ms);
    row("attn_swa(39)", attn_swa_ms);
    row("attn_glb(13)", attn_glb_ms);
    row("o_proj", o_proj_ms);
    row("ar_attn", ar_attn_ms);
    row("mlp_gu", mlp_gu_ms);
    row("mlp_down", mlp_down_ms);
    row("ar_mlp", ar_mlp_ms);
    row("lm_head", lm_head_ms);
    printf("  %-14s %7.3f ms  (gpu_sum=%.3f ms, host_overhead=%.3f ms)\n",
           "WALL_TOTAL", wall, sum, wall - sum);
}

void Engine::set_profile(StageProfile* prof) { impl_->prof = prof; }

void Engine::set_sampling(const SamplingCfg& s) {
    impl_->pending_samp = s;
    if (impl_->cur_slot >= 0 && impl_->cur_slot < impl_->num_slots) {
        SlotState& S = impl_->slots[impl_->cur_slot];
        S.samp = s;
        S.rng.seed(s.seed ? s.seed : 42);
        S.rep_counts.clear();
    }
}

void Engine::set_penalty(float presence, float frequency, const int* seed, int n) {
    impl_->pending_samp.presence_penalty = presence;
    impl_->pending_samp.frequency_penalty = frequency;
    if (impl_->cur_slot >= 0 && impl_->cur_slot < impl_->num_slots) {
        SlotState& S = impl_->slots[impl_->cur_slot];
        S.samp.presence_penalty = presence;
        S.samp.frequency_penalty = frequency;
        S.rep_counts.clear();
        if (seed && n > 0) {
            for (int i = 0; i < n; i++) S.rep_counts[seed[i]] = 1;
        }
    }
}

void Engine::reset() {
    impl_->active_prefills.clear();
    for (int i = 0; i < impl_->num_slots; i++) {
        impl_->release_slot_pages(i);
        SlotState& S = impl_->slots[i];
        S.active = false;
        S.prefilling = false;
        S.prio = 0;
        S.affinity = 0;
        S.last_use = 0;
        S.pf_ids.clear();
        S.pf_pos = S.pf_target = S.pf_reused = S.pf_copied = 0;
        S.pf_first_tok = -1;
        S.pf_hint = 0;
        S.pf_from_archive = false;
        S.pf_img.clear();
        S.pf_img_rows = 0;
        S.pf_img_ord.clear();
        S.last_tok = -1;
        S.limit_remaining = -1;
        S.steer = qsteer::SteerSel{};
        impl_->sync_slot_steer_dev((int)(&S - impl_->slots.data()), S.steer);
        Impl::clear_req_mods(S);
    }
    impl_->archive.clear_ram(false);
    impl_->cur_slot = 0;
    impl_->dfl_owner_slot = -1;
    impl_->dfl_synced_pos = 0;
    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;
    last_reused_ = 0;
    last_copied_ = 0;
    last_from_archive_ = 0;
    last_slot_ = 0;
    if (impl_->drafter_loaded) {
        for (auto& wp : impl_->workers) {
            CUDA_CHECK(cudaSetDevice(wp->dev));
            dfl_ring_inval(wp->dfl.ring_tag, 0, wp->stream);
        }
    }
}

int Engine::cached_len() const {
    if (impl_->cur_slot >= 0 && impl_->cur_slot < impl_->num_slots) {
        return (int)impl_->slots[impl_->cur_slot].cached_ids.size();
    }
    return 0;
}

void Engine::set_concurrent(bool on) { impl_->concurrent = on; }

void Engine::resume(int slot) {
    if (slot >= 0 && slot < impl_->num_slots) {
        if (impl_->cur_slot != slot) {
            impl_->spec_queue.clear();
            impl_->spec_qpos = 0;
        }
        impl_->cur_slot = slot;
    }
}

void Engine::release(int slot) {
    if (slot < 0 || slot >= impl_->num_slots) return;
    SlotState& S = impl_->slots[slot];
    S.active = false;
    S.prefilling = false;
    S.pf_img.clear();
    S.pf_img_rows = 0;
    S.pf_img_ord.clear();
    S.last_use = ++impl_->tick;
    S.last_tp = std::chrono::steady_clock::now();
    S.limit_remaining = -1;
    Impl::clear_req_mods(S);
    auto& ap = impl_->active_prefills;
    ap.erase(std::remove(ap.begin(), ap.end(), slot), ap.end());
    if (impl_->cur_slot == slot) {
        impl_->spec_queue.clear();
        impl_->spec_qpos = 0;
    }
}

int Engine::probe_cached(const int* ids, int n) const {
    if (!ids || n <= 1) return 0;
    const auto& sel = impl_->pending_steer;
    const uint64_t sk = impl_->steer_key_of(sel);
    int best = 0;
    for (int i = 0; i < impl_->num_slots; i++) {
        const SlotState& S = impl_->slots[i];
        if (S.steer != sel) continue;
        LcpMatch lm = safe_lcp_ckpts(S.cached_ids, S.swa_ckpts, ids, n, cfg_.sliding_window);
        if (lm.lcp > best) best = lm.lcp;
    }
    ArchiveMatch am = impl_->archive.find_best_match(ids, n, sk);
    if (am.lcp > best) best = am.lcp;
    return best;
}

void Engine::set_prio(int slot, int prio) {
    if (slot >= 0 && slot < impl_->num_slots) {
        impl_->slots[slot].prio = prio;
    }
}

int Engine::num_pinned() const {
    int c = 0;
    for (const auto& S : impl_->slots) if (S.prio >= 2) c++;
    return c;
}

void Engine::slot_info(int slot, long long out[7]) const {
    if (slot < 0 || slot >= impl_->num_slots) {
        for (int i = 0; i < 7; i++) out[i] = 0;
        return;
    }
    const SlotState& S = impl_->slots[slot];
    out[0] = S.pages.empty() ? 0LL : (long long)S.pages[0] * kKvPageSize;
    out[1] = (long long)S.pages.size() * kKvPageSize;
    out[2] = (long long)S.cached_ids.size();
    out[3] = (S.active || S.prefilling) ? 1LL : 0LL;
    out[4] = (long long)S.last_use;
    out[5] = (long long)S.prio;
    out[6] = 0LL;
}

void Engine::pool_counters(long long out[6]) const {
    out[0] = impl_->grow_count;
    out[1] = 0LL;
    out[2] = impl_->evict_count;
    out[3] = 0LL;
    out[4] = 0LL;
    out[5] = 0LL;
}

int Engine::start_begin(const int* ids, int n, uint64_t affinity, int hint,
                        const void* img, int img_rows, const int* /*rope3*/, int /*delta*/) {
    if (!ids || n <= 0) return -2;
    if (n >= max_ctx_) return -3;
    int n_img_toks = 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] >= kImgToken) {
            n_img_toks++;
        } else if (ids[i] < 0 || ids[i] >= cfg_.vocab) {
            return -2;
        }
    }
    if (n_img_toks > 0 && (!img || img_rows != n_img_toks)) {
        fprintf(stderr, "[glimmer] start_begin: %d image tokens in prompt but img=%p img_rows=%d\n",
                n_img_toks, img, img_rows);
        return -2;
    }

    if (!impl_->concurrent) {
        for (int i = 0; i < impl_->num_slots; i++) {
            impl_->slots[i].active = false;
            impl_->slots[i].prefilling = false;
        }
        impl_->active_prefills.clear();
    }

    const qsteer::SteerSel sel = impl_->pending_steer;
    const uint64_t sk = impl_->steer_key_of(sel);

    int pick = -1;
    int best_lcp = -1;
    int best_ckpt = -1;
    for (int i = 0; i < impl_->num_slots; i++) {
        const SlotState& S = impl_->slots[i];
        if (S.active || S.prefilling) continue;
        LcpMatch lm = (impl_->no_reuse || S.steer != sel)
                          ? LcpMatch{0, -1}
                          : safe_lcp_ckpts(S.cached_ids, S.swa_ckpts, ids, n, cfg_.sliding_window);
        int lcp = lm.lcp;
        if (pick < 0) {
            pick = i; best_lcp = lcp; best_ckpt = lm.ckpt_idx;
        } else {
            const SlotState& P = impl_->slots[pick];
            bool better = false;
            if (lcp != best_lcp) {
                better = (lcp > best_lcp);
            } else if (lcp == 0) {
                bool i_empty = S.cached_ids.empty();
                bool p_empty = P.cached_ids.empty();
                if (i_empty != p_empty) better = i_empty;
                else if (S.prio != P.prio) better = (S.prio < P.prio);
                else better = (S.last_use < P.last_use);
            } else {
                // Prefer direct live SWA ring (ckpt_idx < 0) over checkpoint restore at equal lcp
                if ((lm.ckpt_idx < 0) != (best_ckpt < 0)) better = (lm.ckpt_idx < 0);
                else if ((S.affinity == affinity) != (P.affinity == affinity)) better = (S.affinity == affinity);
                else better = (S.last_use > P.last_use);
            }
            if (better) { pick = i; best_lcp = lcp; best_ckpt = lm.ckpt_idx; }
        }
    }
    if (pick < 0) return -1;

    int donor = -1;
    int donor_lcp = best_lcp;
    int donor_ckpt = -1;
    if (!impl_->no_reuse) {
        for (int i = 0; i < impl_->num_slots; i++) {
            if (i == pick) continue;
            const SlotState& D = impl_->slots[i];
            if (D.prefilling || D.cached_ids.empty() || D.steer != sel) continue;
            LcpMatch lm = safe_lcp_ckpts(D.cached_ids, D.swa_ckpts, ids, n, cfg_.sliding_window);
            if (lm.lcp > donor_lcp + 32) {
                donor = i;
                donor_lcp = lm.lcp;
                donor_ckpt = lm.ckpt_idx;
            }
        }
    }

    // Tier 5: Check host RAM archive (with SWA checkpoints), warm system-prefix snapshots, and cold disk index
    const int best_vram_lcp = (donor >= 0) ? donor_lcp : best_lcp;
    ArchiveMatch am = impl_->no_reuse ? ArchiveMatch{} : impl_->archive.find_best_match(ids, n, sk);
    bool use_archive = (am.kind != ArchiveMatch::NONE) &&
                       ((best_vram_lcp == 0 && am.lcp > 0) || (am.lcp > best_vram_lcp + 32));

    SlotState& S = impl_->slots[pick];
    int reuse = best_lcp;
    int copied = 0;
    bool from_archive = false;
    bool used_ckpt = false;
    uint64_t restored_conv_id = 0;

    // If overwriting an unrelated or diverging idle conversation in `pick`, archive it to RAM first!
    const int prev_pick_len = (int)S.cached_ids.size();
    const bool same_conv_in_pick = (!use_archive && donor < 0 && prev_pick_len > 0 &&
                                    (best_lcp >= prev_pick_len - 16 ||
                                     (best_lcp > 0 && S.affinity == affinity && best_lcp * 2 >= prev_pick_len)));
    if (!same_conv_in_pick && prev_pick_len > 0) {
        impl_->archive_slot_now(pick, false, 0, use_archive ? am.content_hash : 0);
    }

    if (use_archive) {
        ArchiveEntry disk_tmp;
        const ArchiveEntry* ae = nullptr;
        if (am.kind == ArchiveMatch::DISK) {
            if (impl_->archive.load_disk_match(am, ++impl_->tick, disk_tmp)) {
                ae = &disk_tmp;
            }
        } else {
            ae = impl_->archive.get_ram_or_prefix(am, ++impl_->tick);
        }

        if (ae && ae->shards[0]) {
            impl_->trim_excess_pages(pick, 0);
            if (!impl_->alloc_pages_for_slot(pick, n)) return -1;
            const int restore_pages = (am.lcp + kKvPageSize - 1) / kKvPageSize;
            const int src_n_pages = ae->n_pages;
            if (am.ckpt_idx >= 0 && am.ckpt_idx < (int)ae->swa_ckpts.size() && ae->swa_ckpts[am.ckpt_idx].shards[0]) {
                SwaCkpt ck = ae->swa_ckpts[am.ckpt_idx];
                const size_t swa_skip = impl_->archive.swa_shard_bytes(ae->swa_rows);
                impl_->run_all([&](int r) {
                    impl_->workers[r]->restore_slot_kv(pick, ck.swa_rows, 0, 0, ck.shards[r]->data.data());
                    impl_->workers[r]->restore_slot_global_kv(pick, swa_skip, src_n_pages, restore_pages, ae->shards[r]->data());
                });
                used_ckpt = true;
            } else {
                const int swa_rows = ae->swa_rows;
                impl_->run_all([&](int r) {
                    impl_->workers[r]->restore_slot_kv(pick, swa_rows, src_n_pages, restore_pages, ae->shards[r]->data());
                });
            }
            // Carry over archive SWA checkpoints <= am.lcp (zero-copy shared_ptr)
            std::vector<SwaCkpt> kept_ck;
            for (const auto& ck : ae->swa_ckpts) {
                if (ck.pos <= am.lcp) kept_ck.push_back(ck);
            }
            S.swa_ckpts = std::move(kept_ck);
            reuse = am.lcp;
            copied = 0;
            from_archive = true;
            if (am.kind != ArchiveMatch::PREFIX && ae->conv_id != 0) {
                restored_conv_id = ae->conv_id;
            }
            if (am.kind == ArchiveMatch::DISK && impl_->archive.ram_enabled()) {
                impl_->archive.put_ram(std::move(disk_tmp));
            }
        } else {
            use_archive = false;
        }
    }

    if (!use_archive) {
        if (donor >= 0) {
            impl_->trim_excess_pages(pick, 0);
            if (!impl_->alloc_pages_for_slot(pick, n)) return -1;
            const int copy_pages = (donor_lcp + kKvPageSize - 1) / kKvPageSize;
            const SlotState& D = impl_->slots[donor];
            if (donor_ckpt >= 0 && donor_ckpt < (int)D.swa_ckpts.size() && D.swa_ckpts[donor_ckpt].shards[0]) {
                SwaCkpt ck = D.swa_ckpts[donor_ckpt];
                impl_->run_all([&](int r) {
                    impl_->workers[r]->copy_prefix_kv(donor, pick, copy_pages, 0);
                    impl_->workers[r]->restore_slot_kv(pick, ck.swa_rows, 0, 0, ck.shards[r]->data.data());
                });
                used_ckpt = true;
            } else {
                const int swa_cap = cfg_.sliding_window + kDflMaxBlock;
                const int swa_rows = std::min((int)D.cached_ids.size(), swa_cap);
                impl_->run_all([&](int r) {
                    impl_->workers[r]->copy_prefix_kv(donor, pick, copy_pages, swa_rows);
                });
            }
            std::vector<SwaCkpt> kept_ck;
            for (const auto& ck : D.swa_ckpts) {
                if (ck.pos <= donor_lcp) kept_ck.push_back(ck);
            }
            S.swa_ckpts = std::move(kept_ck);
            reuse = donor_lcp;
            copied = donor_lcp;
        } else {
            if (reuse == 0) {
                impl_->trim_excess_pages(pick, 0);
                S.swa_ckpts.clear();
            } else if (best_ckpt >= 0 && best_ckpt < (int)S.swa_ckpts.size() && S.swa_ckpts[best_ckpt].shards[0]) {
                SwaCkpt ck = S.swa_ckpts[best_ckpt];
                impl_->run_all([&](int r) {
                    impl_->workers[r]->restore_slot_kv(pick, ck.swa_rows, 0, 0, ck.shards[r]->data.data());
                });
                Impl::prune_ckpts_after(S.swa_ckpts, reuse);
                impl_->trim_excess_pages(pick, reuse);
                used_ckpt = true;
            } else {
                Impl::prune_ckpts_after(S.swa_ckpts, reuse);
            }
            if (!impl_->alloc_pages_for_slot(pick, n)) return -1;
        }
    }

    const int active_before = impl_->count_active_slots();
    if (from_archive && restored_conv_id != 0) {
        S.conv_id = restored_conv_id;
    } else if (!same_conv_in_pick || S.conv_id == 0) {
        S.conv_id = impl_->next_conv_id++;
    }
    S.active = true;
    S.prefilling = true;
    S.prio = 1;
    S.affinity = affinity;
    S.last_use = ++impl_->tick;
    S.last_tp = std::chrono::steady_clock::now();
    S.archived_hash = 0;
    S.archived_len = 0;
    S.pf_ids.assign(ids, ids + n);
    S.pf_pos = reuse;
    S.pf_target = n;
    S.pf_hint = (hint >= 256 && hint < n) ? hint : 0;
    S.pf_reused = reuse;
    S.pf_copied = copied;
    S.pf_from_archive = from_archive;
    S.pf_first_tok = -1;
    impl_->plan_prefill_ckpts(pick, cfg_, ids, n, reuse, S.pf_hint);
    S.pf_img.clear();
    S.pf_img_rows = 0;
    S.pf_img_ord.clear();
    if (n_img_toks > 0) {
        const size_t n_u16 = (size_t)img_rows * cfg_.hidden;
        S.pf_img.resize(n_u16);
        std::memcpy(S.pf_img.data(), img, n_u16 * sizeof(uint16_t));
        S.pf_img_rows = img_rows;
        S.pf_img_ord.assign(n, -1);
        int ord = 0;
        for (int i = 0; i < n; i++) {
            if (ids[i] >= kImgToken) S.pf_img_ord[i] = ord++;
        }
    }
    S.last_tok = -1;
    S.limit_remaining = -1;
    Impl::clear_req_mods(S);
    S.samp = impl_->pending_samp;
    S.steer = sel;
    impl_->sync_slot_steer_dev(pick, sel);
    S.rng.seed(S.samp.seed ? S.samp.seed : 42);
    S.rep_counts.clear();
    S.cached_ids.assign(ids, ids + reuse);

    impl_->cur_slot = pick;
    impl_->active_prefills.push_back(pick);
    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;

    if (impl_->drafter_loaded) {
        if (active_before == 0 && copied == 0 && !from_archive && !used_ckpt) {
            impl_->dfl_owner_slot = pick;
            impl_->dfl_synced_pos = reuse;
            for (auto& wp : impl_->workers) {
                CUDA_CHECK(cudaSetDevice(wp->dev));
                dfl_ring_inval(wp->dfl.ring_tag, reuse, wp->stream);
            }
        } else if (impl_->dfl_owner_slot == pick) {
            impl_->dfl_owner_slot = -1;
        }
    }
    return pick;
}

int Engine::prefill_more_slot(int slot, int budget) {
    if (slot < 0 || slot >= impl_->num_slots) return 1;
    SlotState& S = impl_->slots[slot];
    if (!S.prefilling) return 1;
    int rem = S.pf_target - S.pf_pos;
    if (rem <= 0) return 1;
    int take = std::min({rem, std::max(1, budget), impl_->pf_chunk});

    // Split chunk at next planned SWA checkpoint / warm system-prefix snapshot boundary
    const SlotState::PlannedCkpt* next_cp = nullptr;
    while (S.pf_ckpt_cur < S.pf_ckpts.size() && S.pf_ckpts[S.pf_ckpt_cur].pos <= S.pf_pos) {
        S.pf_ckpt_cur++;
    }
    if (S.pf_ckpt_cur < S.pf_ckpts.size()) {
        const auto& cp = S.pf_ckpts[S.pf_ckpt_cur];
        if (S.pf_pos + take >= cp.pos) {
            take = cp.pos - S.pf_pos;
            next_cp = &cp;
        }
    }

    bool last = (S.pf_pos + take == S.pf_target);
    impl_->forward_chunk(cfg_, p2p_, slot, S.pf_ids.data() + S.pf_pos, take, S.pf_pos, last, nullptr);
    S.cached_ids.insert(S.cached_ids.end(),
                        S.pf_ids.begin() + S.pf_pos,
                        S.pf_ids.begin() + S.pf_pos + take);
    S.pf_pos += take;
    if (next_cp) {
        const uint64_t sk = impl_->steer_key_of(S.steer);
        if (next_cp->prefix_snap && !impl_->archive.has_prefix_snap(S.pf_ids.data(), next_cp->pos, sk)) {
            impl_->archive_slot_now(slot, /*is_prefix_snap=*/true, next_cp->pos);
        }
        impl_->save_slot_swa_ckpt(slot, next_cp->pos, next_cp->pinned);
        S.pf_ckpt_cur++;
    }
    if (last) {
        const bool sampled = (S.samp.temperature > 0.0f);
        const int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
        S.pf_first_tok = impl_->pick_token_row(slot, 0, sampled, k_use);
        S.last_tok = S.pf_first_tok;
        S.prefilling = false;
        S.pf_img.clear();
        S.pf_img_rows = 0;
        S.pf_img_ord.clear();
        auto& ap = impl_->active_prefills;
        ap.erase(std::remove(ap.begin(), ap.end(), slot), ap.end());
        if (slot == impl_->dfl_owner_slot) impl_->dfl_synced_pos = (int)S.cached_ids.size();
        return 1;
    }
    return 0;
}

int Engine::prefill_more(int budget) {
    if (impl_->active_prefills.empty()) return 1;
    return prefill_more_slot(impl_->active_prefills.back(), budget);
}

int Engine::prefill_multi(const int* slot_ids, int n, int budget, int* done) {
    if (!slot_ids || n <= 0) return 0;
    if (done) {
        for (int i = 0; i < n; i++) done[i] = 0;
    }
    const int cap = std::min(std::max(1, budget), impl_->pf_chunk);
    std::vector<Impl::PfSeg> segs;
    segs.reserve(std::min(n, kMaxSlots));
    int total_m = 0;
    bool any_last_sampled = false;

    for (int i = 0; i < n && total_m < cap && (int)segs.size() < kMaxSlots; i++) {
        const int s = slot_ids[i];
        if (s < 0 || s >= impl_->num_slots) continue;
        SlotState& S = impl_->slots[s];
        if (!S.prefilling) {
            if (done) done[i] = 1;
            continue;
        }
        const int rem = S.pf_target - S.pf_pos;
        if (rem <= 0) {
            if (done) done[i] = 1;
            continue;
        }
        int take = std::min(rem, cap - total_m);
        while (S.pf_ckpt_cur < S.pf_ckpts.size() && S.pf_ckpts[S.pf_ckpt_cur].pos <= S.pf_pos) {
            S.pf_ckpt_cur++;
        }
        if (S.pf_ckpt_cur < S.pf_ckpts.size() && S.pf_pos + take >= S.pf_ckpts[S.pf_ckpt_cur].pos) {
            take = S.pf_ckpts[S.pf_ckpt_cur].pos - S.pf_pos;
        }
        const bool is_last = (S.pf_pos + take == S.pf_target);
        if (is_last && S.samp.temperature > 0.0f) any_last_sampled = true;
        segs.push_back({s, i, S.pf_pos, take, total_m, is_last});
        total_m += take;
    }
    if (segs.empty()) return 0;
    if (segs.size() == 1) {
        int fin = prefill_more_slot(segs[0].slot, segs[0].take);
        if (done) done[segs[0].orig_i] = fin;
        return 1;
    }

    std::vector<int> packed_ids;
    packed_ids.reserve(total_m);
    for (const auto& sg : segs) {
        const SlotState& S = impl_->slots[sg.slot];
        packed_ids.insert(packed_ids.end(),
                          S.pf_ids.begin() + sg.pos0,
                          S.pf_ids.begin() + sg.pos0 + sg.take);
        if (sg.slot == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;
    }

    impl_->forward_chunk_multi(cfg_, p2p_, segs, packed_ids, any_last_sampled);

    int last_idx = 0;
    for (const auto& sg : segs) {
        SlotState& S = impl_->slots[sg.slot];
        S.cached_ids.insert(S.cached_ids.end(),
                            S.pf_ids.begin() + sg.pos0,
                            S.pf_ids.begin() + sg.pos0 + sg.take);
        S.pf_pos += sg.take;
        if (S.pf_ckpt_cur < S.pf_ckpts.size() && S.pf_pos == S.pf_ckpts[S.pf_ckpt_cur].pos) {
            const auto cp = S.pf_ckpts[S.pf_ckpt_cur];
            const uint64_t sk = impl_->steer_key_of(S.steer);
            if (cp.prefix_snap && !impl_->archive.has_prefix_snap(S.pf_ids.data(), cp.pos, sk)) {
                impl_->archive_slot_now(sg.slot, /*is_prefix_snap=*/true, cp.pos);
            }
            impl_->save_slot_swa_ckpt(sg.slot, cp.pos, cp.pinned);
            S.pf_ckpt_cur++;
        }
        if (sg.is_last) {
            S.pf_first_tok = impl_->pick_token_row(sg.slot, last_idx++, any_last_sampled, kTopKMax);
            S.last_tok = S.pf_first_tok;
            S.prefilling = false;
            S.pf_img.clear();
            S.pf_img_rows = 0;
            S.pf_img_ord.clear();
            auto& ap = impl_->active_prefills;
            ap.erase(std::remove(ap.begin(), ap.end(), sg.slot), ap.end());
            if (done) done[sg.orig_i] = 1;
        }
    }
    return (int)segs.size();
}

int Engine::start_finish_slot(int slot) {
    if (slot < 0 || slot >= impl_->num_slots) return -2;
    SlotState& S = impl_->slots[slot];
    while (S.prefilling) prefill_more_slot(slot, impl_->pf_chunk);
    last_reused_ = S.pf_reused;
    last_copied_ = S.pf_copied;
    last_from_archive_ = S.pf_from_archive ? 1 : 0;
    last_slot_ = slot;
    impl_->cur_slot = slot;
    return S.pf_first_tok;
}

int Engine::start_finish() {
    int slot = impl_->active_prefills.empty() ? impl_->cur_slot : impl_->active_prefills.back();
    return start_finish_slot(slot);
}

int Engine::prefill_pos(int slot) const {
    if (slot < 0) slot = impl_->active_prefills.empty() ? -1 : impl_->active_prefills.back();
    if (slot < 0 || slot >= impl_->num_slots) return -1;
    const SlotState& S = impl_->slots[slot];
    return S.prefilling ? S.pf_pos : -1;
}

int Engine::num_prefills() const {
    return (int)impl_->active_prefills.size();
}

void Engine::prefill_cancel(int slot) {
    if (slot < 0) slot = impl_->active_prefills.empty() ? -1 : impl_->active_prefills.back();
    if (slot < 0 || slot >= impl_->num_slots) return;
    SlotState& S = impl_->slots[slot];
    S.prefilling = false;
    auto& ap = impl_->active_prefills;
    ap.erase(std::remove(ap.begin(), ap.end(), slot), ap.end());
}

int Engine::start(const int* ids, int n, DebugDump* dbg, uint64_t affinity, int hint) {
    if (dbg) {
        reset();
        CHECK(n > 0 && n <= kGlimmerChunk, "glimmer: debug dump requires 1 <= n <= %d", kGlimmerChunk);
        CHECK(impl_->alloc_pages_for_slot(0, n), "glimmer: OOM allocating debug pages");
        SlotState& S = impl_->slots[0];
        S.active = true;
        S.samp = impl_->pending_samp;
        S.rng.seed(S.samp.seed ? S.samp.seed : 42);
        S.rep_counts.clear();
        impl_->cur_slot = 0;
        impl_->forward_chunk(cfg_, p2p_, 0, ids, n, 0, true, dbg);
        S.cached_ids.assign(ids, ids + n);
        const bool sampled = (S.samp.temperature > 0.0f);
        const int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
        int tok = impl_->pick_token_row(0, 0, sampled, k_use);
        S.last_tok = tok;
        last_reused_ = 0;
        last_copied_ = 0;
        last_slot_ = 0;
        return tok;
    }
    int slot = start_begin(ids, n, affinity, hint);
    if (slot < 0) return slot;
    return start_finish_slot(slot);
}

int Engine::start_mm(const int* ids, int n, uint64_t affinity, int hint,
                     const void* img, int img_rows, const int* rope3, int delta) {
    int slot = start_begin(ids, n, affinity, hint, img, img_rows, rope3, delta);
    if (slot < 0) return slot;
    return start_finish_slot(slot);
}

int Engine::step() {
    const int slot = impl_->cur_slot;
    if (slot < 0 || slot >= impl_->num_slots) return -1;
    if (impl_->spec_qpos < impl_->spec_queue.size()) {
        return impl_->spec_queue[impl_->spec_qpos++];
    }
    SlotState& S = impl_->slots[slot];
    if (S.last_tok < 0) return -1;
    const int pos = (int)S.cached_ids.size();
    if (pos >= max_ctx_) return -1;
    const int in_tok = S.last_tok;
    const int ng = (int)impl_->workers.size();

    if (impl_->drafter_loaded && slot == impl_->dfl_owner_slot && pos == impl_->dfl_synced_pos &&
        S.samp.temperature <= 0.0f && !impl_->prof && !S.steer.on() &&
        !Impl::slot_needs_special(S) && S.force_pos >= S.force_ids.size() &&
        !S.no_ahead && S.cut_after_tok < 0 &&
        (ng == 1 || (p2p_ && impl_->use_p2p_bar)) && pos + impl_->draft_B < max_ctx_ &&
        impl_->alloc_pages_for_slot(slot, pos + impl_->draft_B)) {
        int max_acc = (S.limit_remaining > 0) ? (S.limit_remaining - 1) : -1;
        return impl_->spec_step(cfg_, p2p_, slot, in_tok, pos, max_acc);
    }

    if (!impl_->alloc_pages_for_slot(slot, pos + 1)) return -1;
    if (slot == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;

    const bool sampled = (S.samp.temperature > 0.0f);
    if ((impl_->use_graph || S.logits_batched) && !impl_->prof && (ng == 1 || (p2p_ && impl_->use_p2p_bar))) {
        impl_->decode_batch_step(cfg_, p2p_, &slot, 1, sampled);
        S.cached_ids.push_back(in_tok);
        int next_tok = impl_->pick_token_row(slot, 0, sampled, kTopKMax);
        S.last_tok = next_tok;
        if (S.limit_remaining > 0) S.limit_remaining--;
        return next_tok;
    } else {
        impl_->forward_chunk(cfg_, p2p_, slot, &in_tok, 1, pos, true, nullptr);
        S.cached_ids.push_back(in_tok);
        const int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
        int next_tok = impl_->pick_token_row(slot, 0, sampled, k_use);
        S.last_tok = next_tok;
        if (S.limit_remaining > 0) S.limit_remaining--;
        return next_tok;
    }
}

int Engine::spec_step_out(int* out) {
    if (!out) return 0;
    const int slot = impl_->cur_slot;
    if (slot < 0 || slot >= impl_->num_slots) return 0;

    if (impl_->spec_qpos < impl_->spec_queue.size()) {
        int n = 0;
        while (impl_->spec_qpos < impl_->spec_queue.size() && n < 64) {
            out[n++] = impl_->spec_queue[impl_->spec_qpos++];
        }
        return n;
    }

    SlotState& S = impl_->slots[slot];
    if (S.last_tok < 0) return 0;
    const int pos = (int)S.cached_ids.size();
    if (pos >= max_ctx_) return 0;
    const int ng = (int)impl_->workers.size();
    const bool sampled = (S.samp.temperature > 0.0f);

    // Constrained path (grammar / constrained logprobs / multi-draft verify)
    if (S.constrained) {
        int nd = (S.h_spec_io && S.force_pos >= S.force_ids.size())
                 ? std::clamp((int)S.h_spec_io[16], 0, 7) : 0;
        if (pos + 1 + nd > max_ctx_) nd = std::max(0, max_ctx_ - pos - 1);
        if (S.limit_remaining > 0 && 1 + nd > S.limit_remaining) {
            nd = std::max(0, S.limit_remaining - 1);
        }
        const int m = 1 + nd;
        if (!impl_->alloc_pages_for_slot(slot, pos + m)) return 0;
        if (slot == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;

        int toks[8];
        toks[0] = S.last_tok;
        for (int j = 0; j < nd; j++) toks[1 + j] = S.h_spec_io[17 + j];

        impl_->forward_chunk(cfg_, p2p_, slot, toks, m, pos, true, nullptr, m);

        const int k_use = (S.samp.top_k > 0 && S.samp.top_k <= kTopKMax) ? S.samp.top_k : kTopKMax;
        int emitted = 0;
        for (int j = 0; j < m; j++) {
            bool was_forced = (S.force_pos < S.force_ids.size());
            int t = impl_->pick_token_row(slot, j, sampled, k_use);
            out[emitted++] = t;
            S.cached_ids.push_back(toks[j]);
            if (!was_forced && S.cut_after_tok >= 0 && t == S.cut_after_tok) break;
            if (j < nd && t == toks[1 + j]) continue;
            break;
        }
        S.last_tok = out[emitted - 1];
        if (S.captured_rows > emitted) S.captured_rows = emitted;
        if (S.h_spec_io) {
            S.h_spec_io[0] = 0;
            S.h_spec_io[16] = 0;
        }
        if (S.limit_remaining > 0) S.limit_remaining = std::max(0, S.limit_remaining - emitted);
        return emitted;
    }

    // Solo DFlash-2 speculative fast path (strictly guarded against all Tier 7/8/10 modifiers)
    if (impl_->drafter_loaded && slot == impl_->dfl_owner_slot && pos == impl_->dfl_synced_pos &&
        !sampled && !impl_->prof && !S.steer.on() &&
        !Impl::slot_needs_special(S) && S.force_pos >= S.force_ids.size() &&
        !S.no_ahead && S.cut_after_tok < 0 &&
        (ng == 1 || (p2p_ && impl_->use_p2p_bar)) && pos + impl_->draft_B < max_ctx_ &&
        impl_->alloc_pages_for_slot(slot, pos + impl_->draft_B)) {
        int max_acc = (S.limit_remaining > 0) ? (S.limit_remaining - 1) : -1;
        int cnt = 0;
        impl_->spec_step(cfg_, p2p_, slot, S.last_tok, pos, max_acc, out, &cnt);
        if (S.limit_remaining > 0) S.limit_remaining = std::max(0, S.limit_remaining - cnt);
        return cnt;
    }

    // Standard single-slot decode (including logits_batched / bias / ban / force)
    int tok = step();
    if (tok < 0) return 0;
    out[0] = tok;
    return 1;
}

void Engine::step_batch(const int* slot_ids, int n, int* out, int* cnt) {
    if (!slot_ids || n <= 0) return;
    if (n > kMaxSlots) n = kMaxSlots;
    for (int i = 0; i < n; i++) cnt[i] = 0;

    if (n == 1) {
        const int s0 = slot_ids[0];
        if (s0 < 0 || s0 >= impl_->num_slots) return;
        if (!impl_->slots[s0].logits_batched) {
            resume(s0);
            cnt[0] = spec_step_out(out);
            return;
        }
    }

    int run_slots[kMaxSlots];
    int run_orig[kMaxSlots];
    int B = 0;
    bool any_sampled = false;
    for (int i = 0; i < n; i++) {
        const int s = slot_ids[i];
        if (s < 0 || s >= impl_->num_slots) continue;
        SlotState& S = impl_->slots[s];
        if (S.last_tok < 0) continue;
        const int pos = (int)S.cached_ids.size();
        if (pos >= max_ctx_) continue;
        if (!impl_->alloc_pages_for_slot(s, pos + 1)) continue;
        if (s == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;
        if (S.samp.temperature > 0.0f) any_sampled = true;
        run_slots[B] = s;
        run_orig[B] = i;
        B++;
    }
    if (B == 0) return;

    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;

    impl_->decode_batch_step(cfg_, p2p_, run_slots, B, any_sampled);

    for (int b = 0; b < B; b++) {
        const int s = run_slots[b];
        const int orig = run_orig[b];
        SlotState& S = impl_->slots[s];
        S.cached_ids.push_back(S.last_tok);
        int next_tok = impl_->pick_token_row(s, b, any_sampled, kTopKMax);
        S.last_tok = next_tok;
        out[orig * 64] = next_tok;
        cnt[orig] = 1;
        if (S.constrained && S.h_spec_io) {
            S.h_spec_io[0] = 0;
            S.h_spec_io[16] = 0;
        }
        if (S.limit_remaining > 0) S.limit_remaining--;
    }
}

// =========================================================================
// Tier 1 optional & Tier 7 / Tier 8 implementations
// =========================================================================

void Engine::set_ignore_eos(int slot, bool on) {
    if (slot >= 0 && slot < impl_->num_slots) impl_->slots[slot].ignore_eos = on;
}

void Engine::set_no_lookup(int slot, bool off) {
    if (slot >= 0 && slot < impl_->num_slots) impl_->slots[slot].no_lookup = off;
}

void Engine::set_lookahead(bool /*on*/) {
    // Glimmer runs synchronous per-step launches (no host step queued ahead).
}

double Engine::warmup(int modes) {
    if (modes == 0 || !impl_->use_graph) return 0.0;
    const int ng = (int)impl_->workers.size();
    if (ng > 1 && !(p2p_ && impl_->use_p2p_bar)) return 0.0;
    if (impl_->count_active_slots() > 0) return 0.0;

    auto t0 = std::chrono::steady_clock::now();
    static constexpr int kWarmBs[] = {1, 2, 4, 8, 16, 32};
    int max_b = 0;
    for (int b : kWarmBs) if (b <= impl_->num_slots) max_b = b;
    if (max_b == 0) return 0.0;

    int slot_list[kMaxSlots];
    for (int i = 0; i < max_b; i++) {
        slot_list[i] = i;
        if (!impl_->alloc_pages_for_slot(i, 1)) break;
        impl_->slots[i].cached_ids.clear();
        impl_->slots[i].last_tok = 0;
    }

    for (int b : kWarmBs) {
        if (b > max_b) continue;
        for (int m = 0; m < 2; m++) {
            if ((modes & (1 << m)) == 0) continue;
            if (!impl_->workers[0]->batch_graph[b][m]) {
                impl_->decode_batch_step(cfg_, p2p_, slot_list, b, m == 1);
            }
        }
    }

    reset();
    impl_->grow_count = 0;
    impl_->evict_count = 0;
    impl_->tick = 0;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::watch_stops(int slot, bool on) {
    if (slot >= 0 && slot < impl_->num_slots) impl_->slots[slot].watch_stops = on;
}

void Engine::set_no_ahead(int slot, bool on) {
    if (slot >= 0 && slot < impl_->num_slots) impl_->slots[slot].no_ahead = on;
}

int Engine::drafts(int slot, int* out) const {
    (void)out;
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    return 0;  // no pre-queued drafts in flight
}

int Engine::trim(int slot, int pos) {
    if (slot < 0 || slot >= impl_->num_slots || pos < 0) return 0;
    SlotState& S = impl_->slots[slot];
    const int cur_len = (int)S.cached_ids.size();
    if (pos > cur_len + 1) return 0;
    if (pos == cur_len + 1) {
        if (S.last_tok < 0) return 0;
        S.last_tok = -1;
        if (slot == impl_->cur_slot) { impl_->spec_queue.clear(); impl_->spec_qpos = 0; }
        if (slot == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;
        return 1;
    }
    // Verify SWA-2048 circular ring integrity when rolling back KV to `pos`
    const int swa_win = cfg_.sliding_window;
    const int swa_cap = swa_win + kDflMaxBlock;
    const int ring_lo = std::max(0, cur_len - swa_cap);
    const int need_lo = std::max(0, pos - swa_win);
    if (ring_lo > need_lo) return 0;

    S.cached_ids.resize(pos);
    Impl::prune_ckpts_after(S.swa_ckpts, pos);
    impl_->trim_excess_pages(slot, pos);
    S.last_tok = -1;
    if (slot == impl_->cur_slot) {
        impl_->spec_queue.clear();
        impl_->spec_qpos = 0;
    }
    if (slot == impl_->dfl_owner_slot) impl_->dfl_owner_slot = -1;
    return 1;
}

uint32_t* Engine::mask_buffer(int slot) {
    if (slot < 0 || slot >= impl_->num_slots) return nullptr;
    SlotState& S = impl_->slots[slot];
    if (!S.h_mask) {
        const size_t words = (size_t)impl_->workers[0]->mask_words;
        CUDA_CHECK(cudaHostAlloc(&S.h_mask, 8 * words * sizeof(uint32_t), cudaHostAllocPortable));
        std::memset(S.h_mask, 0xff, 8 * words * sizeof(uint32_t));
    }
    return S.h_mask;
}

int32_t* Engine::spec_io(int slot) {
    if (slot < 0 || slot >= impl_->num_slots) return nullptr;
    SlotState& S = impl_->slots[slot];
    if (!S.h_spec_io) {
        CUDA_CHECK(cudaHostAlloc(&S.h_spec_io, 32 * sizeof(int32_t), cudaHostAllocPortable));
        std::memset(S.h_spec_io, 0, 32 * sizeof(int32_t));
    }
    return S.h_spec_io;
}

void Engine::constrain(int slot, bool on) {
    if (slot < 0 || slot >= impl_->num_slots) return;
    SlotState& S = impl_->slots[slot];
    if (on) {
        mask_buffer(slot);
        spec_io(slot);
        S.constrained = true;
        S.logits_batched = false;
        // Preserve S.capture_logits so logprobs capture stays alive across re-constrain calls
    } else {
        S.constrained = false;
        S.capture_logits = false;
        S.logits_batched = false;
        S.captured_rows = 0;
        S.top_rows = 0;
    }
}

int Engine::constrained(int slot) const {
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    return impl_->slots[slot].constrained ? 1 : 0;
}

int Engine::force(int slot, const int* ids, int n) {
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    SlotState& S = impl_->slots[slot];
    if (n <= 0 || !ids) {
        S.force_ids.clear();
        S.force_pos = 0;
        return 1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= cfg_.vocab) return 0;
    }
    S.force_ids.assign(ids, ids + n);
    S.force_pos = 0;
    return 1;
}

void Engine::ban_tokens(int slot, const int* ids, int n) {
    if (slot < 0 || slot >= impl_->num_slots) return;
    SlotState& S = impl_->slots[slot];
    if (n <= 0 || !ids) {
        S.banned_ids.clear();
        return;
    }
    if (n > 7) {
        fprintf(stderr, "[glimmer] qe_ban_tokens: refused %d ids (max 7)\n", n);
        return;
    }
    S.banned_ids.clear();
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id >= 0 && id < cfg_.vocab &&
            std::find(S.banned_ids.begin(), S.banned_ids.end(), id) == S.banned_ids.end()) {
            S.banned_ids.push_back(id);
        }
    }
}

int Engine::logit_bias(int slot, const int* ids, const float* vals, int n) {
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    if (n < 0) return 0;
    SlotState& S = impl_->slots[slot];
    if (n == 0) {
        S.bias_ids.clear();
        S.bias_vals.clear();
        return 1;
    }
    if (!ids || !vals) return 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= cfg_.vocab || !std::isfinite(vals[i])) return 0;
    }
    // Deduplicate (last value wins) so GPU scatter has zero write races
    std::unordered_map<int, float> dedup;
    dedup.reserve((size_t)n);
    for (int i = 0; i < n; i++) dedup[ids[i]] = vals[i];
    S.bias_ids.clear();
    S.bias_vals.clear();
    S.bias_ids.reserve(dedup.size());
    S.bias_vals.reserve(dedup.size());
    for (const auto& kv : dedup) {
        S.bias_ids.push_back(kv.first);
        S.bias_vals.push_back(kv.second);
    }
    return 1;
}

int Engine::cut_after(int slot, int tok) {
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    SlotState& S = impl_->slots[slot];
    if (tok < 0) {
        S.cut_after_tok = -1;
        return 1;
    }
    if (tok >= cfg_.vocab) return 0;
    S.cut_after_tok = tok;
    return 1;
}

void Engine::logits_capture(int slot, bool on) {
    if (slot < 0 || slot >= impl_->num_slots) return;
    SlotState& S = impl_->slots[slot];
    S.capture_logits = on;
    if (!on) S.captured_rows = 0;
}

int Engine::logits_read(int slot, int row, float* out) const {
    if (slot < 0 || slot >= impl_->num_slots || !out) return 0;
    const SlotState& S = impl_->slots[slot];
    if (row < 0 || row >= S.captured_rows || row >= (int)S.captured_logits.size()) return 0;
    if ((int)S.captured_logits[row].size() != cfg_.vocab) return 0;
    std::memcpy(out, S.captured_logits[row].data(), (size_t)cfg_.vocab * sizeof(float));
    return cfg_.vocab;
}

int Engine::logits_batched(int slot) {
    if (slot < 0 || slot >= impl_->num_slots) return 0;
    SlotState& S = impl_->slots[slot];
    if (!S.capture_logits) return 0;
    static const bool lp_check = (env_int("FLASH_LP_CHECK", 0) != 0);
    S.logits_batched = true;
    S.constrained = false;
    S.capture_logits = lp_check;
    S.top_rows = 0;
    return 1;
}

int Engine::logits_top(int slot, int row, int* ids, float* vals, double* lse) const {
    if (slot < 0 || slot >= impl_->num_slots) return -1;
    const SlotState& S = impl_->slots[slot];
    if (!S.logits_batched || S.top_rows == 0) return 0;
    if (row < 0 || row >= S.top_rows) return -1;
    const int n = S.top_n[row];
    if (ids && n > 0) std::memcpy(ids, S.top_ids[row], (size_t)n * sizeof(int));
    if (vals && n > 0) std::memcpy(vals, S.top_vals[row], (size_t)n * sizeof(float));
    if (lse) *lse = S.top_lse[row];
    return n;
}

// =========================================================================
// Tier 5 (Host RAM & Disk KV Archive) & Tier 6 (Archive/Conv Monitoring)
// =========================================================================

int Engine::archive_more(long long budget) {
    if (!impl_->archive.ram_enabled()) return 1;
    if (qe_hostmem::deficit(true) > 0) {
        impl_->archive.mem_guard();
        return 2;
    }

    std::vector<int> cands;
    for (int i = 0; i < impl_->num_slots; i++) {
        const SlotState& S = impl_->slots[i];
        if (S.active || S.prefilling || S.cached_ids.empty()) continue;
        if ((int)S.cached_ids.size() < impl_->archive.archive_min_tokens()) continue;
        const uint64_t h = hash_token_ids(S.cached_ids.data(), S.cached_ids.size());
        if ((S.archived_hash == h && S.archived_len == S.cached_ids.size()) ||
            impl_->archive.has_ram_exact(h, S.cached_ids.size())) {
            continue;
        }
        cands.push_back(i);
    }
    if (cands.empty()) return 1;

    // Prioritize higher prio, then most recently used
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        const SlotState& A = impl_->slots[a];
        const SlotState& B = impl_->slots[b];
        if (A.prio != B.prio) return A.prio > B.prio;
        return A.last_use > B.last_use;
    });

    long long done_per_gpu = 0;
    const long long lim = (budget > 0) ? budget : (64LL << 20);
    size_t idx = 0;
    for (; idx < cands.size(); idx++) {
        if (idx > 0 && done_per_gpu >= lim) break;
        const int s = cands[idx];
        const int n_tok = (int)impl_->slots[s].cached_ids.size();
        const size_t shard_b = impl_->archive.shard_bytes_for(n_tok);
        const size_t tot_b = impl_->archive.total_bytes_for(n_tok);
        if (!impl_->archive.has_host_room_for(tot_b)) return 2;
        if (!impl_->archive_slot_now(s)) return 2;
        done_per_gpu += (long long)shard_b;
    }
    return (idx >= cands.size()) ? 1 : 0;
}

void Engine::mem_guard() {
    impl_->archive.mem_guard();
    while (qe_hostmem::deficit(true) > 0 && impl_->evict_one_slot_ckpt(-1)) {}
}

void Engine::mem_pressure() {
    mem_guard();
}

void Engine::persist() {
    if (impl_->archive.ram_enabled()) {
        for (int tries = 0; tries < impl_->num_slots + 1; tries++) {
            int rc = archive_more(1LL << 40);
            if (rc != 0) break;
        }
    }
    impl_->archive.persist_all_ram();
    impl_->archive.disk_flush(300.0);
}

int Engine::num_archives() const {
    return impl_->archive.num_ram();
}

int Engine::num_disk_archives() const {
    return impl_->archive.num_disk();
}

int Engine::disk_flush(double seconds) {
    return impl_->archive.disk_flush(seconds) ? 1 : 0;
}

void Engine::archive_info(double out[6]) const {
    size_t pinned_total = 0;
    for (const auto& wp : impl_->workers) pinned_total += wp->arch_stage_bytes;
    out[0] = (double)impl_->archive.num_ram();
    out[1] = (double)impl_->archive.ram_bytes();
    out[2] = (double)impl_->archive.num_disk();
    out[3] = (double)impl_->archive.disk_bytes();
    out[4] = (double)pinned_total;
    out[5] = 0.0;
}

int Engine::conv_list(long long* out, int max) const {
    if (!out || max <= 0) return 0;
    const auto now = std::chrono::steady_clock::now();
    std::vector<ArchiveManager::ConvSummary> rows;
    std::vector<uint64_t> live_hashes;
    for (int i = 0; i < impl_->num_slots; i++) {
        const SlotState& S = impl_->slots[i];
        if (S.cached_ids.empty()) continue;
        uint64_t h = hash_token_ids(S.cached_ids.data(), S.cached_ids.size());
        live_hashes.push_back(h);
        long long idle_ms = (S.active || S.prefilling)
                            ? 0LL
                            : std::max(0LL, (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - S.last_tp).count());
        rows.push_back({
            S.conv_id ? S.conv_id : (uint64_t)(i + 1),
            (int)S.cached_ids.size(),
            i,
            idle_ms,
            S.last_use,
            (S.active || S.prefilling) ? 1 : 0,
            h
        });
    }
    impl_->archive.append_conv_summaries(rows, live_hashes);
    // LRU first (oldest last_use first)
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        if (a.last_use != b.last_use) return a.last_use < b.last_use;
        return a.conv_id < b.conv_id;
    });
    const int n = std::min((int)rows.size(), max);
    for (int i = 0; i < n; i++) {
        out[6 * i + 0] = (long long)rows[i].conv_id;
        out[6 * i + 1] = (long long)rows[i].tokens;
        out[6 * i + 2] = (long long)rows[i].slot;
        out[6 * i + 3] = rows[i].idle_ms;
        out[6 * i + 4] = (long long)rows[i].last_use;
        out[6 * i + 5] = (long long)rows[i].generating;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Tier 10: Activation Steering & Residual Capture
// ---------------------------------------------------------------------------
int Engine::set_steering(int vec, float scale, int mode, int lo, int hi) {
    return qsteer::steer_select(impl_->steer_vecs, impl_->steer_def, vec, scale, mode, lo, hi,
                                &impl_->pending_steer);
}

const char* Engine::steer_info() const {
    return impl_->steer_json.c_str();
}

int Engine::capture(const int* ids, int n, int r0, float* out) {
    if (!ids || !out || n <= 0 || r0 < 0 || r0 >= n || n >= max_ctx_) return -1;
    if (!impl_->active_prefills.empty()) return -1;

    const qsteer::SteerSel saved_steer = impl_->pending_steer;
    impl_->pending_steer = qsteer::SteerSel{};  // unsteered capture at exact l_out
    impl_->no_reuse = true;
    const int slot = start_begin(ids, n, 0, 0);
    impl_->no_reuse = false;
    impl_->pending_steer = saved_steer;
    if (slot < 0) return -1;

    Worker& w0 = *impl_->workers[0];
    const size_t total_elems = (size_t)cfg_.layers * cfg_.hidden;
    CUDA_CHECK(cudaSetDevice(w0.dev));
    if (!w0.d_cap_acc) {
        CUDA_CHECK(cudaMalloc(&w0.d_cap_acc, total_elems * sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(w0.d_cap_acc, 0, total_elems * sizeof(float), w0.stream));

    impl_->cap_active = true;
    impl_->cap_r0 = r0;
    while (!prefill_more_slot(slot, impl_->pf_chunk)) {}
    impl_->cap_active = false;
    start_finish_slot(slot);

    CUDA_CHECK(cudaSetDevice(w0.dev));
    CUDA_CHECK(cudaMemcpyAsync(out, w0.d_cap_acc, total_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, w0.stream));
    CUDA_CHECK(cudaStreamSynchronize(w0.stream));

    // Free temporary pages & drop cached_ids from scratch capture slot
    release(slot);
    impl_->release_slot_pages(slot);

    const float inv_n = 1.0f / (float)(n - r0);
    for (size_t k = 0; k < total_elems; k++) out[k] *= inv_n;
    return 0;
}

}  // namespace glimmer
