#include "engine.h"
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
    DecodeArgs* d_args = nullptr;   // [1] device args for graphed decode / P2P seq
    DecodeArgs* h_args = nullptr;   // [1] pinned host args
    ValIdx* h_argmax_pin = nullptr; // [1] pinned host readback
    ValIdx* h_topk_pin = nullptr;   // [kTopKMax] pinned host readback
    uint32_t* p2p_ready = nullptr;  // [kP2pSlots] device P2P barrier flags
    cudaGraphExec_t dec_graph[2] = {nullptr, nullptr};
    int dec_graph_topk = 0;

    float* resid = nullptr;         // [kGlimmerChunk][H]
    bf16* xn = nullptr;             // [kGlimmerChunk][H]
    float* proj = nullptr;          // [kGlimmerChunk][qkvg_rows]
    bf16* q_buf = nullptr;          // [kGlimmerChunk][nq_l * 128]
    bf16* attn_gated = nullptr;     // [kGlimmerChunk][nq_l * 128]
    float* dec_part_o = nullptr;    // [8][nq_l][kDecAttnMaxSplits][128]
    float* dec_part_ml = nullptr;   // [8][nq_l][kDecAttnMaxSplits][2]
    bf16* mlp_act = nullptr;        // [kGlimmerChunk][i_l]
    float* mlp_g = nullptr;         // [kGlimmerChunk][i_l]
    float* mlp_u = nullptr;         // [kGlimmerChunk][i_l]
    bf16* w_scratch = nullptr;      // [max(i_l, qkvg_rows, H) * max(H, i_l)] for cuBLAS dequant
    int8_t* w4a8_xq = nullptr;      // aliased into w_scratch (zero extra VRAM)
    float* w4a8_xsc = nullptr;      // aliased into w_scratch
    float* w4a8_xgsum = nullptr;    // aliased into w_scratch
    float* partial[2] = {nullptr, nullptr};  // [kGlimmerChunk][H] double-buffered for TP2
    float* logits = nullptr;        // [v_l]
    ValIdx* d_argmax = nullptr;     // [1]
    ValIdx* d_topk_tmp = nullptr;   // [kTopKBlocks * kTopKMax]
    ValIdx* d_topk_out = nullptr;   // [kTopKMax]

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
        size_t weight_bytes = 0;
        size_t buf_bytes = 0;
    } dfl;

    // Host readback
    ValIdx h_argmax = {-FLT_MAX, -1};
    ValIdx h_topk[kTopKMax];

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
        for (int b = 0; b < 2; b++) {
            if (dec_graph[b]) cudaGraphExecDestroy(dec_graph[b]);
            if (ready_ev[b]) cudaEventDestroy(ready_ev[b]);
            if (done_ev[b]) cudaEventDestroy(done_ev[b]);
            if (host_partial[b]) cudaFreeHost(host_partial[b]);
        }
        if (h_args) cudaFreeHost(h_args);
        if (h_argmax_pin) cudaFreeHost(h_argmax_pin);
        if (h_topk_pin) cudaFreeHost(h_topk_pin);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : allocs) cudaFree(p);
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
            if (!L.is_swa && use_kv4) {
                const size_t q_sz = (size_t)L.kv_cap * nkv_l * 32 * sizeof(uint16_t);
                const size_t m_sz = (size_t)L.kv_cap * nkv_l * 4 * sizeof(__half2);
                L.k_q4 = (uint16_t*)dalloc(q_sz, false, true);
                L.k_q4_meta = (__half2*)dalloc(m_sz, false, true);
                L.v_q4 = (uint16_t*)dalloc(q_sz, false, true);
                L.v_q4_meta = (__half2*)dalloc(m_sz, false, true);
            } else {
                size_t kv_sz = (size_t)L.kv_cap * nkv_l * 128 * sizeof(bf16);
                L.k_cache = (bf16*)dalloc(kv_sz, false, true);
                L.v_cache = (bf16*)dalloc(kv_sz, false, true);
            }
        }

        CUDA_CHECK(cudaFree(tmp_sc));
        CUDA_CHECK(cudaFree(tmp_off));

        // Activation & workspace buffers
        const int H = cfg->hidden;
        d_tokens = (int*)dalloc(kGlimmerChunk * sizeof(int));
        d_args = (DecodeArgs*)dalloc(sizeof(DecodeArgs));
        CUDA_CHECK(cudaHostAlloc(&h_args, sizeof(DecodeArgs), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_argmax_pin, sizeof(ValIdx), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_topk_pin, kTopKMax * sizeof(ValIdx), cudaHostAllocPortable));
        p2p_ready = (uint32_t*)dalloc(kP2pSlots * sizeof(uint32_t));
        CUDA_CHECK(cudaMemsetAsync(p2p_ready, 0, kP2pSlots * sizeof(uint32_t), stream));
        resid = (float*)dalloc((size_t)kGlimmerChunk * H * sizeof(float));
        xn = (bf16*)dalloc((size_t)kGlimmerChunk * H * sizeof(bf16));
        proj = (float*)dalloc((size_t)kGlimmerChunk * qkvg_rows * sizeof(float));
        q_buf = (bf16*)dalloc((size_t)kGlimmerChunk * nq_l * 128 * sizeof(bf16));
        attn_gated = (bf16*)dalloc((size_t)kGlimmerChunk * nq_l * 128 * sizeof(bf16));
        dec_part_o = (float*)dalloc((size_t)kDflMaxBlock * nq_l * kDecAttnMaxSplits * 128 * sizeof(float));
        dec_part_ml = (float*)dalloc((size_t)kDflMaxBlock * nq_l * kDecAttnMaxSplits * 2 * sizeof(float));
        mlp_act = (bf16*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(bf16));
        mlp_g = (float*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(float));
        mlp_u = (float*)dalloc((size_t)kGlimmerChunk * i_l * sizeof(float));
        size_t max_w_elems = std::max({
            (size_t)i_l * H,
            (size_t)qkvg_rows * H,
            (size_t)H * i_l
        });
        w_scratch = (bf16*)dalloc(max_w_elems * sizeof(bf16));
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
        logits = (float*)dalloc((size_t)v_l * sizeof(float));
        d_argmax = (ValIdx*)dalloc(sizeof(ValIdx));
        d_topk_tmp = (ValIdx*)dalloc((size_t)kTopKBlocks * kTopKMax * sizeof(ValIdx));
        d_topk_out = (ValIdx*)dalloc((size_t)kTopKMax * sizeof(ValIdx));

        CUDA_CHECK(cudaStreamSynchronize(stream));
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

    // Sampling & penalty state
    SamplingCfg samp;
    std::mt19937_64 rng{42};
    std::unordered_map<int, int> rep_counts;

    // Chunked prefill state
    std::vector<int> pf_ids;
    int pf_pos = 0;
    int pf_target = 0;
    bool pf_active = false;
    int pf_first_tok = -1;
    int last_tok = -1;

    // Persistent double-buffer slot index & monotonic P2P sequence across calls
    int ar_buf = 0;
    uint32_t ar_seq = 0;
    bool use_p2p_bar = true;
    bool use_graph = true;
    bool use_bf16_ar = true;
    int use_w4a8 = 0;
    int pf_chunk = kGlimmerChunk;

    // DFlash-2 speculative decoding state
    bool drafter_loaded = false;
    int draft_B = kDflMaxBlock;
    std::vector<int> spec_queue;
    size_t spec_qpos = 0;
    SpecStats spec_stats;

    // Optional per-stage profiler (graphs off)
    StageProfile* prof = nullptr;

    Impl(int ngpu) : barrier(std::make_unique<HostBarrier>(ngpu)) {
        workers.resize(ngpu);
        for (int r = 0; r < ngpu; r++) workers[r] = std::make_unique<Worker>();
        use_p2p_bar = (env_int("GLIMMER_P2P_BAR", 1) != 0);
        use_graph = (env_int("GLIMMER_GRAPH", 1) != 0);
        use_bf16_ar = (env_int("GLIMMER_BF16_AR", 1) != 0);
        use_w4a8 = env_int("GLIMMER_W4A8", 1);
        pf_chunk = std::clamp(env_int("GLIMMER_CHUNK", kGlimmerChunk), 64, kGlimmerChunk);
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
    }

    uint32_t next_ar_seq() {
        uint32_t s = ++ar_seq;
        if (s == 0) s = ++ar_seq;
        return s;
    }

    void forward_chunk(const Config& cfg, bool p2p, const int* ids, int m, int pos0,
                       bool need_logits, DebugDump* dbg) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int start_buf = ar_buf;
        const bool dev_p2p = (ng == 2 && p2p && use_p2p_bar);
        const uint32_t step_seq = dev_p2p ? next_ar_seq() : 0;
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
                w.h_args->tok = ids[0];
                w.h_args->pos = pos0;
                w.h_args->seq = step_seq;
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(w.d_tokens, ids, m * sizeof(int), cudaMemcpyHostToDevice, w.stream));

            // 1. Embed + scaleless RMSNorm
            tic();
            embed_fq4_norm(w.embed, w.d_tokens, m, cfg.rms_norm_eps, w.resid, w.stream);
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
                tic();
                if (L.k_q4) {
                    attn_prep_q4_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                      pos0, m, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                      w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream);
                } else {
                    attn_prep_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                   pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                   cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                   w.q_buf, L.k_cache, L.v_cache, w.stream);
                }
                if (do_prof) toc(prof->attn_prep_ms);

                // Attention + fused sigmoid(gate)
                tic();
                if (L.k_q4) {
                    if (m <= kDflMaxBlock) {
                        attn_dec_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                         w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, pos0, m, cfg.sliding_window,
                                         w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream);
                    } else {
                        attn_prefill_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                             w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, pos0, m, w.attn_gated, w.stream);
                    }
                } else if (m <= kDflMaxBlock) {
                    attn_dec_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                  w.nq_l, w.nkv_l, pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                  w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream);
                } else {
                    attn_prefill_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                      w.nq_l, w.nkv_l, pos0, m, L.is_swa, cfg.sliding_window, L.kv_cap,
                                      w.attn_gated, w.stream);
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

                // Tap target residual for DFlash-2 context KV ring (only for rows within final 2048 window)
                if (w.dfl.loaded) {
                    const int end_target = pf_active ? pf_target : (pos0 + m);
                    if (pos0 + m > end_target - kDflWin) {
                        for (int tj = 0; tj < kDflTaps; tj++) {
                            if (w.dfl.taps[tj] == i) {
                                dfl_tap(w.resid, m, tj, w.dfl.tap, 0, H, w.stream);
                            }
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
            if (w.dfl.loaded) {
                const int end_target = pf_active ? pf_target : (pos0 + m);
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
                const bf16* x_last = w.xn + (size_t)(m - 1) * H;
                if (use_w4a8 >= 2) {
                    w.w4a8_quant(x_last, 1, H);
                    fq4_w4a8_gemm_f32(w.lm_head, w.w4a8_xq, w.w4a8_xsc, w.w4a8_xgsum, w.logits, 1, w.stream);
                } else {
                    fq4_gemv(w.lm_head, x_last, H, w.logits, w.v_l, 1, w.stream);
                }
                logits_softcap(w.logits, w.v_l, cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);

                if (dbg) {
                    CUDA_CHECK(cudaMemcpyAsync(dbg->logits_last.data() + w.v_b, w.logits,
                                               (size_t)w.v_l * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                }

                if (samp.temperature <= 0.0f) {
                    argmax_local(w.logits, w.v_l, w.v_b, w.d_argmax, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(&w.h_argmax, w.d_argmax, sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                } else {
                    int k_use = (samp.top_k > 0 && samp.top_k <= kTopKMax) ? samp.top_k : kTopKMax;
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

        if (prof) {
            prof->wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            prof->steps++;
        }

        // Update double-buffer index (2 all-reduces per layer -> even, so ar_buf stays same, still track cleanly)
        if (ng == 2) ar_buf = (start_buf + 2 * cfg.layers) & 1;
    }

    void decode_step_graphed(const Config& cfg, bool p2p, int tok, int pos) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int mode = (samp.temperature <= 0.0f) ? 0 : 1;
        const int k_use = (samp.top_k > 0 && samp.top_k <= kTopKMax) ? samp.top_k : kTopKMax;
        const bool need_cap = (!workers[0]->dec_graph[mode]) ||
                              (mode == 1 && workers[0]->dec_graph_topk != k_use);

        if (need_cap) {
            run_all([&](int r) {
                Worker& w = *workers[r];
                Worker* peer = (ng == 2) ? workers[1 - r].get() : nullptr;
                if (w.dec_graph[mode]) {
                    CUDA_CHECK(cudaGraphExecDestroy(w.dec_graph[mode]));
                    w.dec_graph[mode] = nullptr;
                }
                CUDA_CHECK(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal));
                CUDA_CHECK(cudaMemcpyAsync(w.d_args, w.h_args, sizeof(DecodeArgs),
                                           cudaMemcpyHostToDevice, w.stream));
                embed_fq4_norm(w.embed, &w.d_args->tok, 1, cfg.rms_norm_eps, w.resid, w.stream);
                rmsnorm_plus1(w.resid, w.layers[0].in_norm, 1, H, cfg.rms_norm_eps, w.xn, w.stream);

                for (int i = 0; i < cfg.layers; i++) {
                    LayerW& L = w.layers[i];
                    fq4_gemv(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, 1, w.stream);
                    if (L.k_q4) {
                        attn_prep_q4_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                          0, 1, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                          w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream, &w.d_args->pos);
                        attn_dec_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                         w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, 0, 1, cfg.sliding_window,
                                         w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos);
                    } else {
                        attn_prep_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                       0, 1, L.is_swa, cfg.sliding_window, L.kv_cap,
                                       cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                       w.q_buf, L.k_cache, L.v_cache, w.stream, &w.d_args->pos);
                        attn_dec_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                      w.nq_l, w.nkv_l, 0, 1, L.is_swa, cfg.sliding_window, L.kv_cap,
                                      w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos);
                    }
                    fq4_gemv(L.o_proj, w.attn_gated, w.nq_l * 128, w.partial[0], H, 1, w.stream);
                    sandwich_add_norm(w.partial[0], peer ? peer->partial[0] : nullptr,
                                      w.resid, L.post_attn_norm, cfg.post_norm_eps,
                                      L.pre_ffn_norm, cfg.rms_norm_eps, w.xn, 1, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i) : nullptr,
                                      peer ? w.d_args : nullptr);

                    fq4_gemv_glu(L.mlp_gate, L.mlp_up, w.xn, H, w.mlp_act, w.i_l, 1, w.stream);
                    fq4_gemv(L.mlp_down, w.mlp_act, w.i_l, w.partial[1], H, 1, w.stream);
                    const bf16* next_w = (i + 1 < cfg.layers) ? w.layers[i + 1].in_norm : w.final_norm;
                    sandwich_add_norm(w.partial[1], peer ? peer->partial[1] : nullptr,
                                      w.resid, L.post_ffn_norm, cfg.post_norm_eps,
                                      next_w, cfg.rms_norm_eps, w.xn, 1, H, w.stream,
                                      peer ? (w.p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? (peer->p2p_ready + 2 * i + 1) : nullptr,
                                      peer ? w.d_args : nullptr);
                }

                fq4_gemv(w.lm_head, w.xn, H, w.logits, w.v_l, 1, w.stream);
                logits_softcap(w.logits, w.v_l, cfg.output_multiplier, cfg.final_logit_softcapping, w.stream);
                if (mode == 0) {
                    argmax_local(w.logits, w.v_l, w.v_b, w.d_argmax, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(w.h_argmax_pin, w.d_argmax, sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                } else {
                    topk_local_d(w.logits, w.v_l, w.v_b, k_use, w.d_topk_tmp, w.d_topk_out, w.stream);
                    CUDA_CHECK(cudaMemcpyAsync(w.h_topk_pin, w.d_topk_out, k_use * sizeof(ValIdx),
                                               cudaMemcpyDeviceToHost, w.stream));
                }

                cudaGraph_t g = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(w.stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&w.dec_graph[mode], g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
                if (mode == 1) w.dec_graph_topk = k_use;
            });
        }

        const uint32_t step_seq = (ng == 2 && p2p) ? next_ar_seq() : 0;
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            w.h_args->tok = tok;
            w.h_args->pos = pos;
            w.h_args->seq = step_seq;
        }
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            CUDA_CHECK(cudaGraphLaunch(w.dec_graph[mode], w.stream));
        }
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (mode == 0) w.h_argmax = *w.h_argmax_pin;
            else std::memcpy(w.h_topk, w.h_topk_pin, k_use * sizeof(ValIdx));
        }
    }

    // Fused CUDA-graphed DFlash-2 Draft (B tokens) + Target Verify (B tokens) + Context Inject
    // Appends accepted tokens (1..B) to `cached_ids` and `spec_queue`, returns first emitted token.
    int spec_step(const Config& cfg, bool p2p, int anchor_tok, int pos, std::vector<int>& cached_ids) {
        const int ng = (int)workers.size();
        const int H = cfg.hidden;
        const int B = draft_B;
        const int M = B - 1;
        const bool need_cap = (!workers[0]->dfl.spec_graph) || (workers[0]->dfl.spec_graph_B != B);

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
                    fq4_gemv(L.qkvg, w.xn, H, w.proj, w.qkvg_rows, B, w.stream);
                    if (L.k_q4) {
                        attn_prep_q4_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                          0, B, cfg.rms_norm_eps, cfg.qk_scale_factor,
                                          w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta, w.stream, &w.d_args->pos);
                        attn_dec_q4_d128(w.q_buf, L.k_q4, L.k_q4_meta, L.v_q4, L.v_q4_meta,
                                         w.proj, w.qkvg_rows, w.nq_l, w.nkv_l, 0, B, cfg.sliding_window,
                                         w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos);
                    } else {
                        attn_prep_d128(w.proj, w.qkvg_rows, w.nq_l, w.nkv_l,
                                       0, B, L.is_swa, cfg.sliding_window, L.kv_cap,
                                       cfg.rms_norm_eps, cfg.qk_scale_factor, w.inv_freq,
                                       w.q_buf, L.k_cache, L.v_cache, w.stream, &w.d_args->pos);
                        attn_dec_d128(w.q_buf, L.k_cache, L.v_cache, w.proj, w.qkvg_rows,
                                      w.nq_l, w.nkv_l, 0, B, L.is_swa, cfg.sliding_window, L.kv_cap,
                                      w.dec_part_o, w.dec_part_ml, w.attn_gated, w.stream, &w.d_args->pos);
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

        int acc = 0;
        while (acc < B - 1 && tgt[acc] == draft[acc + 1]) acc++;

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

        // Commit accepted tokens to cached_ids & queue emitted predictions
        for (int j = 0; j <= acc; j++) cached_ids.push_back(draft[j]);
        spec_queue.clear();
        for (int j = 0; j <= acc; j++) spec_queue.push_back(tgt[j]);
        spec_qpos = 1;  // returning spec_queue[0] now
        last_tok = tgt[acc];

        // Asynchronously inject accepted rows (0..acc) into drafter context KV ring!
        for (int r = 0; r < ng; r++) {
            Worker& w = *workers[r];
            CUDA_CHECK(cudaSetDevice(w.dev));
            w.dfl_ctx_inject(0, acc + 1, pos);
        }

        return spec_queue[0];
    }

    int pick_token() {
        const int ng = (int)workers.size();
        if (samp.temperature <= 0.0f) {
            ValIdx best = {-FLT_MAX, 0};
            for (int r = 0; r < ng; r++) {
                const ValIdx& c = workers[r]->h_argmax;
                if (c.val > best.val || (c.val == best.val && c.idx < best.idx)) best = c;
            }
            return best.idx;
        }

        // Merge top-K across ranks, apply penalties, temperature, top_k, min_p, top_p
        int k_use = (samp.top_k > 0 && samp.top_k <= kTopKMax) ? samp.top_k : kTopKMax;
        std::vector<ValIdx> cands;
        cands.reserve(ng * k_use);
        for (int r = 0; r < ng; r++) {
            for (int j = 0; j < k_use; j++) {
                ValIdx v = workers[r]->h_topk[j];
                if (v.idx >= 0) {
                    if (samp.presence_penalty != 0.f || samp.frequency_penalty != 0.f) {
                        auto it = rep_counts.find(v.idx);
                        if (it != rep_counts.end() && it->second > 0) {
                            v.val -= samp.frequency_penalty * it->second + samp.presence_penalty;
                        }
                    }
                    cands.push_back(v);
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const ValIdx& a, const ValIdx& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
        });
        if (samp.top_k > 0 && (int)cands.size() > samp.top_k) cands.resize(samp.top_k);
        if (cands.empty()) return 0;

        float max_l = cands[0].val;
        float inv_t = 1.0f / samp.temperature;
        std::vector<float> probs(cands.size());
        double sum = 0.0;
        for (size_t i = 0; i < cands.size(); i++) {
            double p = std::exp((double)(cands[i].val - max_l) * inv_t);
            probs[i] = (float)p;
            sum += p;
        }
        if (sum <= 0.0) return cands[0].idx;
        for (float& p : probs) p = (float)(p / sum);

        // min_p filter
        if (samp.min_p > 0.f) {
            float thresh = probs[0] * samp.min_p;
            size_t keep = 1;
            while (keep < probs.size() && probs[keep] >= thresh) keep++;
            probs.resize(keep);
            cands.resize(keep);
        }

        // top_p nucleus filter
        if (samp.top_p > 0.f && samp.top_p < 1.0f) {
            float cum = 0.f;
            size_t keep = 0;
            for (size_t i = 0; i < probs.size(); i++) {
                cum += probs[i];
                keep = i + 1;
                if (cum >= samp.top_p) break;
            }
            probs.resize(keep);
            cands.resize(keep);
        }

        double psum = 0.0;
        for (float p : probs) psum += p;
        std::uniform_real_distribution<double> dist(0.0, psum);
        double r = dist(rng);
        double acc = 0.0;
        int chosen = cands[0].idx;
        for (size_t i = 0; i < probs.size(); i++) {
            acc += probs[i];
            if (r <= acc) { chosen = cands[i].idx; break; }
        }
        rep_counts[chosen]++;
        return chosen;
    }
};

Engine::Engine(const std::string& model_dir, const std::vector<int>& devices, int max_ctx)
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
    CHECK(ng == 1 || ng == 2, "glimmer: PoC supports 1 or 2 GPUs (got %d)", ng);

    if (max_ctx <= 0) max_ctx = 131072;
    max_ctx_ = std::min(max_ctx, cfg_.max_pos);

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

    impl_ = std::make_unique<Impl>(ng);
    const int kv4_env = env_int("GLIMMER_KV4", -1);
    const bool use_kv4 = (kv4_env >= 0) ? (kv4_env != 0) : (ng == 1 ? (max_ctx_ > 131072) : (max_ctx_ > 524288));
    for (int r = 0; r < ng; r++) {
        impl_->workers[r]->rank = r;
        impl_->workers[r]->dev = devices_[r];
        impl_->workers[r]->ngpu = ng;
        impl_->workers[r]->cfg = &cfg_;
        impl_->workers[r]->max_ctx = max_ctx_;
        impl_->workers[r]->use_kv4 = use_kv4;
    }
    if (ng > 1) impl_->start_threads();

    impl_->run_all([&](int r) {
        impl_->workers[r]->init_and_load(st, p2p_);
    });

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[glimmer] loaded Muse Glimmer 1.5 (FQ4 g256%s) on %d GPU(s) [p2p=%s] in %.2f s: "
            "weights=%.2f GB/GPU, kv=%.2f GB/GPU (max_ctx=%d, 39 SWA-%d + 13 Global %s)\n",
            impl_->use_w4a8 ? " + W4A8" : "",
            ng, p2p_ ? "yes" : "no", dt,
            impl_->workers[0]->weight_bytes / 1e9,
            impl_->workers[0]->kv_bytes / 1e9,
            max_ctx_, cfg_.sliding_window,
            use_kv4 ? "Q4-g32" : "BF16");

    if (const char* draft_env = std::getenv("GLIMMER_DRAFT"); draft_env && draft_env[0]) {
        int b = env_int("GLIMMER_DRAFT_B", 0);
        load_drafter(draft_env, b);
    }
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

void Engine::set_profile(StageProfile* prof) {
    impl_->prof = prof;
}

void Engine::set_sampling(const SamplingCfg& s) {
    impl_->samp = s;
    impl_->rng.seed(s.seed ? s.seed : 42);
    impl_->rep_counts.clear();
}

void Engine::set_penalty(float presence, float frequency, const int* seed, int n) {
    impl_->samp.presence_penalty = presence;
    impl_->samp.frequency_penalty = frequency;
    impl_->rep_counts.clear();
    if (seed && n > 0) {
        for (int i = 0; i < n; i++) impl_->rep_counts[seed[i]] = 1;
    }
}

void Engine::reset() {
    cached_ids_.clear();
    impl_->pf_active = false;
    impl_->pf_ids.clear();
    impl_->pf_pos = 0;
    impl_->pf_target = 0;
    impl_->last_tok = -1;
    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;
    last_reused_ = 0;
    if (impl_->drafter_loaded) {
        for (auto& wp : impl_->workers) {
            CUDA_CHECK(cudaSetDevice(wp->dev));
            dfl_ring_inval(wp->dfl.ring_tag, 0, wp->stream);
        }
    }
}

int Engine::start_begin(const int* ids, int n) {
    if (n <= 0) return -2;
    if (n >= max_ctx_) return -3;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= cfg_.vocab) return -2;
    }

    // Safe prefix reuse accounting for SWA circular ring wrap-around:
    int match = 0;
    int lim = std::min((int)cached_ids_.size(), n);
    while (match < lim && cached_ids_[match] == ids[match]) match++;
    // Always re-run at least the final prompt token so we get fresh logits
    if (match == n && match > 0) match--;

    // If cached_ids_ exceeded sliding_window and we diverged before the end, SWA rings
    // were overwritten by later tokens -> safest is to reset reuse to 0.
    int reuse = match;
    if ((int)cached_ids_.size() > cfg_.sliding_window && match < (int)cached_ids_.size()) {
        reuse = 0;
    }

    last_reused_ = reuse;
    impl_->pf_ids.assign(ids, ids + n);
    impl_->pf_pos = reuse;
    impl_->pf_target = n;
    impl_->pf_active = true;
    impl_->pf_first_tok = -1;
    impl_->spec_queue.clear();
    impl_->spec_qpos = 0;
    impl_->rep_counts.clear();
    cached_ids_.assign(ids, ids + reuse);
    if (impl_->drafter_loaded) {
        for (auto& wp : impl_->workers) {
            CUDA_CHECK(cudaSetDevice(wp->dev));
            dfl_ring_inval(wp->dfl.ring_tag, reuse, wp->stream);
        }
    }
    return 0;  // slot 0
}

int Engine::prefill_more(int budget) {
    if (!impl_->pf_active) return 1;
    int rem = impl_->pf_target - impl_->pf_pos;
    if (rem <= 0) return 1;
    int take = std::min({rem, std::max(1, budget), impl_->pf_chunk});
    bool last = (impl_->pf_pos + take == impl_->pf_target);
    impl_->forward_chunk(cfg_, p2p_, impl_->pf_ids.data() + impl_->pf_pos, take, impl_->pf_pos, last, nullptr);
    cached_ids_.insert(cached_ids_.end(),
                       impl_->pf_ids.begin() + impl_->pf_pos,
                       impl_->pf_ids.begin() + impl_->pf_pos + take);
    impl_->pf_pos += take;
    if (last) {
        impl_->pf_first_tok = impl_->pick_token();
        impl_->last_tok = impl_->pf_first_tok;
        impl_->pf_active = false;
        return 1;
    }
    return 0;
}

int Engine::start_finish() {
    while (impl_->pf_active) prefill_more(impl_->pf_chunk);
    return impl_->pf_first_tok;
}

int Engine::prefill_pos() const {
    return impl_->pf_active ? impl_->pf_pos : -1;
}

int Engine::num_prefills() const {
    return impl_->pf_active ? 1 : 0;
}

void Engine::prefill_cancel() {
    impl_->pf_active = false;
}

int Engine::start(const int* ids, int n, DebugDump* dbg) {
    if (dbg) {
        // Fresh forward pass for exact reference dump (no prefix reuse)
        reset();
        CHECK(n > 0 && n <= kGlimmerChunk, "glimmer: debug dump requires 1 <= n <= %d", kGlimmerChunk);
        impl_->forward_chunk(cfg_, p2p_, ids, n, 0, true, dbg);
        cached_ids_.assign(ids, ids + n);
        int tok = impl_->pick_token();
        impl_->last_tok = tok;
        return tok;
    }
    int rc = start_begin(ids, n);
    if (rc < 0) return rc;
    return start_finish();
}

int Engine::step() {
    if (impl_->spec_qpos < impl_->spec_queue.size()) {
        return impl_->spec_queue[impl_->spec_qpos++];
    }
    if (impl_->last_tok < 0) return -1;
    int pos = (int)cached_ids_.size();
    if (pos >= max_ctx_) return -1;
    int in_tok = impl_->last_tok;
    const int ng = (int)impl_->workers.size();

    if (impl_->drafter_loaded && impl_->samp.temperature <= 0.0f && !impl_->prof &&
        (ng == 1 || (p2p_ && impl_->use_p2p_bar)) && pos + impl_->draft_B < max_ctx_) {
        return impl_->spec_step(cfg_, p2p_, in_tok, pos, cached_ids_);
    }

    if (impl_->use_graph && !impl_->prof && (ng == 1 || (p2p_ && impl_->use_p2p_bar))) {
        impl_->decode_step_graphed(cfg_, p2p_, in_tok, pos);
    } else {
        impl_->forward_chunk(cfg_, p2p_, &in_tok, 1, pos, true, nullptr);
    }
    cached_ids_.push_back(in_tok);
    int next_tok = impl_->pick_token();
    impl_->last_tok = next_tok;
    return next_tok;
}

}  // namespace glimmer
