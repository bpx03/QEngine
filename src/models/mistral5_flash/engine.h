// Mistral 5 NemoChonk-Flash (mistral_large5) engine for QEngine: N-GPU tensor parallel, BF16 trunk,
// MXFP4 routed experts as shipped (host RAM + CPU lane, VRAM cache), FP32 wide-residual streams,
// FP32 GDP state, BF16 KV and indexer keys. No FP8 anywhere.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace m5 {
using bf16 = __nv_bfloat16;

constexpr int MAXG = 12;
// geometry of NemoChonk-Flash-422B-A24B (asserted against params.json at load)
constexpr int D = 5632, NHQ = 32, HD = 256, VOCAB = 262144;
constexpr int GH = 40, GK = 128, GV = 64, NHH = 3, CONVW = 4;
constexpr int NE = 512, TOPK = 10, LAT = 1536, EH = 7168, SH = 7168, DFF = 22528;
constexpr int IH = 8, IHD = 128, ITOPK = 2048;
constexpr int NS = 3;  // wide residual streams
constexpr float EPS = 1e-5f, IEPS = 1e-6f, CLAMP = 16.f, RSCALE = 3.16f, MAXF = 0.1f, DECAY_LB = -20.f;
// expert MXFP4 matrices: w1 [EH, LAT] (K = LAT), w2 [LAT, EH] (K = EH); nibble pairs + E8M0 per 32 along K
constexpr size_t W1Q = (size_t)EH * LAT / 2, W1S = (size_t)EH * LAT / 32;
constexpr size_t W2Q = (size_t)LAT * EH / 2, W2S = (size_t)LAT * EH / 32;
constexpr size_t EXPB = W1Q + W1S + W2Q + W2S;  // 11,698,176 bytes per expert (1632 B per EH row)
constexpr size_t EXPB_PER_EH = EXPB / EH;       // 1632 bytes exactly

// Generic uneven-capable TP split for any R in [1..MAXG] (supports TP=1..12 including 3x3090!).
// Distributes (total / unit) chunks across R ranks so every rank gets a multiple of `unit`.
inline constexpr void tp_split(int total, int R, int unit, int r, int& off, int& len) {
    const int nb = total / unit;
    const int q = nb / R, rem = nb % R;
    len = (q + (r < rem ? 1 : 0)) * unit;
    off = (r * q + (r < rem ? r : rem)) * unit;
}
// Weighted heterogeneous TP split (M5_TP_GROUPS, e.g. 4,4,2,2): distributes total/unit chunks
// proportionally to positive weights w[0..R-1] while guaranteeing >= 1 unit per rank and exact sum.
// When all weights are equal, produces bit-identical splits to uniform tp_split().
inline void tp_split_w(int total, const std::vector<int>& w, int unit, int r, int& off, int& len) {
    const int R = (int)w.size();
    bool uniform = true;
    for (int i = 1; i < R; i++) if (w[i] != w[0]) { uniform = false; break; }
    if (uniform) { tp_split(total, R, unit, r, off, len); return; }
    const int nb = total / unit;
    long long wsum = 0;
    for (int v : w) wsum += (v > 0 ? v : 1);
    std::vector<int> ch(R, 1);
    int rem = nb - R;
    if (rem > 0) {
        std::vector<double> frac(R, 0.0);
        int used = 0;
        for (int i = 0; i < R; i++) {
            const double exact = (double)rem * (double)(w[i] > 0 ? w[i] : 1) / (double)wsum;
            const int fl = (int)exact;
            ch[i] += fl;
            used += fl;
            frac[i] = exact - fl;
        }
        int left = rem - used;
        while (left-- > 0) {
            int bi = 0;
            for (int i = 1; i < R; i++) if (frac[i] > frac[bi]) bi = i;
            ch[bi]++;
            frac[bi] = -1.0;
        }
    }
    int o = 0;
    for (int i = 0; i < r; i++) o += ch[i] * unit;
    off = o;
    len = ch[r] * unit;
}
inline constexpr void tp_gh(int R, int r, int& off, int& len) {
    // unit=2 for R<=4 keeps GZ = gh*64 a multiple of W8G=128 even at TP=3 (14, 14, 12 -> GZ 896, 896, 768)!
    tp_split(GH, R, (R <= 4) ? 2 : 1, r, off, len);
}
inline constexpr void tp_hq(int R, int r, int& off, int& len) { tp_split(NHQ, R, 1, r, off, len); }
inline constexpr void tp_dff(int R, int r, int& off, int& len) { tp_split(DFF, R, 128, r, off, len); }
inline constexpr void tp_sh(int R, int r, int& off, int& len) { tp_split(SH, R, 128, r, off, len); }
inline constexpr void tp_eh(int R, int r, int& off, int& len) { tp_split(EH, R, 128, r, off, len); }
inline constexpr void tp_lat(int R, int r, int& off, int& len) { tp_split(LAT, R, (R <= 4) ? 128 : 64, r, off, len); }
inline constexpr void tp_vocab(int R, int r, int& off, int& len) { tp_split(VOCAB, R, 128, r, off, len); }
inline constexpr void tp_d(int R, int r, int& off, int& len) { tp_split(D, R, 128, r, off, len); }
inline void tp_gh_w(const std::vector<int>& w, int r, int& off, int& len) {
    const int R = (int)w.size();
    bool uniform = true;
    for (int i = 1; i < R; i++) if (w[i] != w[0]) { uniform = false; break; }
    tp_split_w(GH, w, (uniform && R <= 4) ? 2 : 1, r, off, len);
}
inline void tp_hq_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(NHQ, w, 1, r, off, len); }
inline void tp_dff_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(DFF, w, 128, r, off, len); }
inline void tp_sh_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(SH, w, 128, r, off, len); }
inline void tp_eh_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(EH, w, 128, r, off, len); }
inline void tp_lat_w(const std::vector<int>& w, int r, int& off, int& len) {
    const int R = (int)w.size();
    bool uniform = true;
    for (int i = 1; i < R; i++) if (w[i] != w[0]) { uniform = false; break; }
    tp_split_w(LAT, w, (uniform && R <= 4) ? 128 : 64, r, off, len);
}
inline void tp_vocab_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(VOCAB, w, 128, r, off, len); }
inline void tp_d_w(const std::vector<int>& w, int r, int& off, int& len) { tp_split_w(D, w, 128, r, off, len); }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "[m5] CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); abort(); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[m5] cuBLAS %s at %s:%d: %d\n", #x, __FILE__, __LINE__, (int)s_); abort(); } } while (0)

struct Block {
    int msub = -1, fsub = -1;  // sublayer indices in hybrid_layer_pattern
    char mt = 0, ft = 0;       // mixer 'M' (GDP) | '*' (sparse MQA); ffn 0 | '-' (dense) | 'E' (MoE)
    int gdp = -1, att = -1, moe = -1;  // per-kind indices
    std::string mbase, fbase;          // checkpoint name prefixes ("layers.N")
    float a_read[NS], a_wr[NS], a_ret[NS], f_read[NS], f_wr[NS], f_ret[NS], s_read[NS];  // sigmoid-applied
    bool mtp = false;  // the MTP drafter block (single residual stream; not part of the main stack)
};

// per-rank (TP shard) weights of one block; null when absent
struct Q8 {  // W8A16 weight: int8 [N][K] + BF16 scale per 128-group (m5_w8.h)
    int8_t* q = nullptr;
    bf16* s = nullptr;
    bool frag = false;  // q in the MMA fragment order (k_w8_to_frag)
};
struct BlockW {
    bf16 *anorm = nullptr, *fnorm = nullptr, *snorm = nullptr;
    // GDP: wqkvz [GQ+GKR+GVR+GZ, D], wdb [gh + gh*NHH, D], conv [GQ+GKR+GVR][CONVW] fp32, alog/dtb [gh], onorm [gh*GV], wo [D, gh*GV]
    bf16 *wqkvz = nullptr, *wdb = nullptr, *onorm = nullptr, *wo = nullptr;
    float *conv = nullptr, *alog = nullptr, *dtb = nullptr;
    // MQA: wqkv [hq*HD + 2*HD, D] (own q heads + full k, v), owo [D, hq*HD]; indexer replicated
    bf16 *wqkv = nullptr, *owo = nullptr, *iqn_w = nullptr, *iqn_b = nullptr, *iwq = nullptr, *iwkw = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
    // dense FFN shard: w1 [DFF/R, D], w2 [D, DFF/R]
    bf16 *dw1 = nullptr, *dw2 = nullptr;
    // MoE: gate fp32 [NE, D] + rbias fp32 [NE] (replicated), down [LAT, D] (replicated), lnorm [LAT],
    // up shard [D, LAT/R] (input columns of rank), shared shard sw1 [SH/R, D], sw2 [D, SH/R]
    float *gate = nullptr, *rbias = nullptr;
    bf16 *down = nullptr, *lnorm = nullptr, *up = nullptr, *sw1 = nullptr, *sw2 = nullptr;
    // INT8 trunk (M5_INT8=1): the BF16 pointer above is null when its Q8 is set; 'down' then holds only the router gate rows
    Q8 qwqkvz, qwo, qwqkv, qowo, qiwq, qdw1, qdw2, qdn, qup, qsw1, qsw2;
};

struct Config {
    std::string model_dir;
    int ngpu = 0;
    std::vector<int> devices;    // explicit CUDA device IDs (empty = 0..ngpu-1, or M5_DEVICES env)
    int max_ctx = 65536;         // KV capacity (tokens)
    int max_chunk = 8192;        // prefill rows per forward (amortizes cold-expert PCIe read across 8K tokens)
    int cpu_threads = 0;         // 0 = auto from build_cpu_core_map()
    int cpu_lane = -1;           // -1 = auto (off when all_vram / pre-AVX2 / <2 cores / TP>=8+75% VRAM), 0 = off, 1 = force on
    std::vector<int> cpu_cores;  // lane thread pinning (empty: auto topology-aware core map)
    std::string kv_ram = "auto"; // auto | ram | vram (M5_KV_RAM)
    int verbose = 1;
};

struct Engine;  // opaque
struct CpuJob;
Engine* create(const Config& cfg);
void destroy(Engine* e);
// Run T tokens at the current position; writes last-row logits (fp32, VOCAB) to host 'logits' if non-null.
// Returns argmax of the last row.
int forward(Engine* e, const int* tokens, int T, float* logits);
// Multimodal forward: identical to forward(), except token indices img_pos[0..n_img-1] (strictly ascending in [0, T))
// load their [D] BF16 embeddings from img_emb[k * D .. (k+1) * D) instead of tok_embeddings.weight.
int forward_embeds(Engine* e, const int* tokens, int T, const int* img_pos, const uint16_t* img_emb, int n_img, float* logits = nullptr);
// Temporarily lend/return VRAM from the dynamic expert pool for on-demand GPU vision encoding.
void vram_reserve(Engine* e, size_t bytes);
void vram_release(Engine* e);
size_t vram_lend(Engine* e, int dev, size_t bytes);  // bytes>0: lend and return free VRAM on dev; bytes==0: release
void reset(Engine* e);
int position(Engine* e);
void set_dump(Engine* e, const char* path);  // per-block streams dump of the next forward (rank 0)
const float* last_logits(Engine* e);
constexpr int VMAX = 4;                       // rows of a verify forward (1 token + 3 MTP drafts)
constexpr int LCAND = 128;                    // per-shard top logit candidates for zero-copy T>0 GPU sampling
struct LogitCand { float val; int id; };
// Spec decode: forward T <= VMAX rows like forward(), keeping every row's logits (row_logits) and argmax; accept(a) then
// keeps rows 0..a (position = start + a + 1) and rolls the recurrent states back to row a.
int forward_rows(Engine* e, const int* tokens, int T, int* argmax_rows);
void accept(Engine* e, int a);
const float* row_logits(Engine* e, int t);
// MTP drafter: T rows at positions pos0.. with input tokens toks; hidden rows hrow0.. of the last main forward, or
// (hrow0 < 0, T == 1) the drafter's own last output. Returns the argmax of the last row's draft logits (mtp_logits()).
int mtp_forward(Engine* e, const int* toks, int T, int pos0, int hrow0);
const float* mtp_logits(Engine* e);
// from the GPU's per-shard (max, first argmax, sum exp(x - max)) of each logit row: the argmax (first index of the
// maximum, as a host scan) and the softmax probability of the argmax, without scanning VOCAB logits on the host
int row_argmax(Engine* e, int t);
float row_top1(Engine* e, int t);
int last_argmax(Engine* e);  // argmax of last_logits()
int mtp_argmax(Engine* e);
float mtp_top1(Engine* e);
// Exact GPU-gathered logit candidates for fast T > 0 sampling (returns false -> fall back to fetch_*_logits full scan)
bool row_cands(Engine* e, int t, float margin, std::vector<LogitCand>& out, float& max_v, double& z_t1);
bool mtp_cands(Engine* e, float margin, std::vector<LogitCand>& out, float& max_v, double& z_t1);
const float* fetch_row_logits(Engine* e, int t);
const float* fetch_mtp_logits(Engine* e);
int last_rows(Engine* e);   // rows of the last main forward chunk (hfin rows available to mtp_forward)
bool has_mtp(Engine* e);
int mtp_pass(Engine* e, const int* toks, int T, int pos0, int hrow0);  // like mtp_forward, no host argmax (logits in mtp_logits)
void mtp_kv_update(Engine* e, const int* toks, int T, int pos0, int hrow0);  // KV-only MTP catch-up (skips FFN/head, for lookup hits)
void lookup_add(Engine* e, const int* toks, int n);
int lookup_find(Engine* e, int max_drafts, int mmin, int hi, int* out_drafts, int* out_match_len);
void lookup_after(Engine* e, bool was_lookup, int drafts, int emitted);
int max_ctx(Engine* e);
// speculative decoding with the MTP drafter (m5_spec.cpp): greedy, or exact speculative sampling (drafts sampled from the
// drafter's processed distribution, accepted with min(1, p/q), else the next token from norm(max(0, p - q))); the draft
// length is up to kmax, cut where the drafter's cumulative confidence falls below tau (0: always kmax)
struct SpecCfg {
    int kmax = 1;
    float tau = 0.f;
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    unsigned long long seed = 0;
};
int spec_begin(Engine* e, const SpecCfg& c);  // after a prompt forward (drafter prefill on): first token, first drafts
int spec_step(Engine* e, int* out);           // one step: writes accepted drafts + the next token (<= kmax + 1), returns the count
void spec_stats(Engine* e, long long* steps, long long* drafted, long long* accepted);
void spec_times(Engine* e, double* t);  // seconds since spec_begin: verify forward, host accept, accept(), drafter passes, drafter host, spec_begin
void copy_hidden(Engine* e, int row0, int rows, void* out_bf16);  // final normed hidden rows of the last main forward
void set_mtp_prefill(Engine* e, bool on);  // run the drafter over every prefill chunk (its KV must follow the context)
void snapshot(Engine* e, int slot);          // save recurrent state + position (KV rows past it are reused)
bool restore(Engine* e, int slot);
// TP-independent conversation state archive (RAM --archive-gib + NVMe --disk-cache / --disk-cache-gb / --disk-eager)
bool seq_save(Engine* e, std::vector<uint8_t>& blob);
bool seq_save_snapshot(Engine* e, int slot, std::vector<uint8_t>& blob);
bool seq_load(Engine* e, const std::vector<uint8_t>& blob);
bool archive_save(Engine* e, const int* toks, int n, int computed_toks);
bool archive_save_ex(Engine* e, const int* toks, int n, int computed_toks, int snap_slot, bool disk_eligible);
int archive_restore(Engine* e, const int* prompt, int n);
int archive_restore_ex(Engine* e, const int* prompt, int n, bool allow_exact);
int archive_reusable(Engine* e, const int* prompt, int n, bool allow_exact = false);
void archive_stats(Engine* e, int* ram_n, long long* ram_bytes, int* disk_n, long long* disk_bytes,
                   long long* saved, long long* loaded_ram, long long* loaded_disk, long long* evicted, int* last_src);
void archive_check_pressure(Engine* e);
void disk_persist(Engine* e);
bool disk_flush(Engine* e, double seconds);
const float* step_logits(Engine* e, int tok);
void set_abort_flag(Engine* e, volatile int* flag);
bool aborted(Engine* e);
int num_gpus(Engine* e);
int vram_slots(Engine* e);
int kv_cap(Engine* e);
bool kv_in_ram(Engine* e);
std::string stats(Engine* e);
void bench(Engine* e);
void bench2(Engine* e);
void set_coop(Engine* e, int c);
void set_copy_logits(Engine* e, bool on);  // copy full VOCAB logits D2H during graph/greedy decode (default false; true for temp>0 / --logits-out)
void set_graph_enabled(Engine* e, bool on);  // enable/disable CUDA graph capture/replay (thread-safe, no setenv)
void set_cpu_skip(Engine* e, bool on);       // timing experiment: skip CPU lane experts (thread-safe, no setenv)
void set_knob(Engine* e, const char* key, const char* val);  // update one runtime policy knob in-memory (no setenv)
void set_spec_knob(const char* key, const char* val);        // update one drafter knob in-memory (no setenv)
void reload_knobs(Engine* e);              // live-reload runtime policy knobs from env between sweeps (no model reload)
void prof_enable(bool on);
std::string prof_report();

// ---- kernels (m5_kernels.cu) ----
void k_wide_read_norm(const float* streams, int T, const float* f /*host[3]*/, const bf16* w, bf16* out_bf, float* out_f, cudaStream_t st);
void k_wide_write(float* streams, int T, const float* upd, const float* wr, const float* ret, cudaStream_t st);
// per row of a vocab shard (rows x nv): st[4t] = max, st[4t+1] = bits of (first argmax + off), st[4t+2] = sum exp(x - max)
// optionally gathers all candidates with x >= max - cand_margin into cand[t * LCAND..] and exact count in ncand[t]
void k_logit_stats(const float* x, int nv, int rows, int off, float* st, cudaStream_t s,
                   LogitCand* cand = nullptr, int* ncand = nullptr, float cand_margin = 6.f);
void k_embed_streams(const bf16* rows, int T, float* streams, cudaStream_t st);
void k_gdp_prep(const float* qkvz, int ldq, const float* db, int lddb, float* conv_state, const float* convw, const float* alog, const float* dtb,
                int T, int gh, float* q, float* ldec, float* beta, cudaStream_t st, float* cs_save, float* cin);
void k_gdp_rollback_all(float* const* tab, int ngdp, int a, int gh, cudaStream_t st);
void k_gdp_prep(const float* qkvz, int ldq, const float* db, int lddb, float* conv_state, const float* convw, const float* alog, const float* dtb,
                int T, int gh, float* q, float* ldec, float* beta, cudaStream_t st);
// the wide write of an all-reduced update (k_wide_write_read with these arguments), fused into the all-reduce kernel
struct WideEp {
    float* s;  // streams [T][NS][D]; nullptr: no epilogue
    float wr[3], rt[3];
    int nr;
    float fa[3];
    const bf16* wa;
    bf16* oa;
    float fb[3];
    const bf16* wb;
    bf16* ob;
};
bool k_allreduce_dec(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, uint4* bf, int maxn8, unsigned* flags,
                     cudaStream_t st, const WideEp* ep = nullptr);
void k_rms_b2b(const bf16* x, const bf16* w, int T, int n, float eps, bf16* out, cudaStream_t st);
void k_add_f32(float* x, const float* y, size_t n, cudaStream_t st);
void k_gdp_rollback(float* S, const float* srow, int a, int gh, float* cs, const float* cs_save, const float* cin, cudaStream_t st);
void k_gdp_scan(const float* q, const float* k, const float* v, const float* ldec, const float* beta, float* S, int T, int gh, float* o, cudaStream_t st, float* srow = nullptr);
size_t gdp_chunk_ws_bytes(int T, int gh);
void k_gdp_scan_chunk(const float* co, const float* ldec, const float* beta, float* S, int T, int gh, float* o, void* ws, size_t ws_bytes, cudaStream_t st);
void k_gdp_out(const float* o, const float* qkvz, int ldq, const bf16* onorm, int T, int gh, bf16* y, cudaStream_t st);
void k_mqa_attn(const float* qkv, int ld, int T, int hq, bf16* kc, bf16* vc, int pos0, const int* dpos, const int* sel /*[T][ITOPK] or null*/, bf16* out, cudaStream_t st);
void k_indexer_keys(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikc, int pos0, const int* dpos, float* wts, cudaStream_t st);
void k_layernorm_bf(const bf16* x, const bf16* w, const bf16* b, int T, int n, float eps, bf16* out, cudaStream_t st);
void k_indexer_select(const float* iq, const float* wts, const bf16* ikc, int T, int pos0, const int* dpos, int Lmax, int* sel, float* scratch, cudaStream_t st);
void k_router(const float* logits, int ldl, const float* rbias, int T, int* ids, float* wts, cudaStream_t st, const int* steer = nullptr);
void k_wide_write_read(float* streams, int T, const float* upd, const float* wr, const float* ret, int nreads, const float* fa, const bf16* wa,
                       bf16* oa, const float* fb, const bf16* wb, bf16* ob, cudaStream_t st);
void k_crelu2_bf(const float* x, int n, bf16* out, cudaStream_t st);
void k_rms_bf(const float* x, const bf16* w, int T, int n, float eps, bf16* out, cudaStream_t st);
void k_f32_to_bf(const float* x, int n, bf16* out, cudaStream_t st);
void k_bf_to_f32(const bf16* x, int n, float* out, cudaStream_t st);
void k_argmax_slice(const float* logits, int n, int base, float* best_v, int* best_i, cudaStream_t st);
// latent all-reduce of <= 4 rows with the CPU lane's FP32 partial (hb/fl slot R); ncpu (device, may be null): skip the
// CPU part when it is 0
void k_allreduce_cpu(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, const float* hb, const unsigned* fl,
                     size_t maxn, const int* ncpu, cudaStream_t st);
void k_allreduce_cpu32(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, const float* hb, const unsigned* fl,
                       size_t maxn, cudaStream_t st);  // FP32 payloads, n <= 6144, lls >= 2048
void k_allreduce(const float* part, float* out, int n, int rank, int R, unsigned* dseq, float* hb, unsigned* fl,
                 int has_cpu, size_t maxn, unsigned* ctr, cudaStream_t st, bool ar_bf = true);
void k_publish_route(const int* ids, const float* wts, const float* xlat, int T, const unsigned* dseq, int plus, int layer, int mode, int* h_ids, float* h_wts,
                     float* h_xlat, CpuJob* job, cudaStream_t st);
}  // namespace m5
