#pragma once
#include <functional>
#include "../../common/env.h"
#include "../../common/memory_vmm.h"
#include <set>
#include <deque>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <map>
#include <tuple>
#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "../../common/kernels/comm.cuh"
#include "../../common/kernels/gemv.cuh"
#include "arch/gemm_d8.cuh"
#include "../../common/kernels/head4r.cuh"
#include "../../common/kernels/ops.cuh"
#include "../../common/kernels/sample.cuh"
#include "../../common/kernels/spec.cuh"
#include "kernels/attention_lsa.cuh"
#include "kernels/drafter_dflash.cuh"
#include "../../common/load_safetensors.h"
extern LoadDrop g_load_drop27;  // load-time page cache of the layer tensors (engine_worker.cpp; Engine sets it up)

struct FullAttnLayer {
    W4 qkv, o;
    bf16 *q_norm = nullptr, *k_norm = nullptr;
    void *kc = nullptr, *vc = nullptr;  // [nkv][max_t][256] bf16 or e4m3
    const void *kc2 = nullptr, *vc2 = nullptr;  // shared prefix region of the selected slot
    float ks = 1.f, vs = 1.f;           // fp8 cache scales from the checkpoint
};

struct DeltaLayer {
    W4 in, out;  // in rows: [q kl*128][k kl*128][v vl*128][z vl*128]
    W16 ab;      // rows: [b vl..pad][a vl..pad]
    W16 abh;     // fp16 copy of ab for the XH path (QE_GEMV_H16), else empty
    bf16* conv_w = nullptr;  // [ch][4]
    float *A = nullptr, *dt_bias = nullptr;
    bf16* norm_w = nullptr;
    float* S = nullptr;      // [vl][128][128]
    bf16* hist = nullptr;    // [kConvRing][ch]
};

struct MtpLayer {
    Lin fc, qkv, o, gate_up, down;
    bf16 *pre_e = nullptr, *pre_h = nullptr, *in_norm = nullptr, *post_norm = nullptr;
    bf16 *q_norm = nullptr, *k_norm = nullptr, *norm = nullptr;
    bf16 *kc = nullptr, *vc = nullptr;
    const void *kc2 = nullptr, *vc2 = nullptr;
};

struct Layer {
    bool full = false;
    bf16 *in_norm = nullptr, *post_norm = nullptr;
    FullAttnLayer fa;
    DeltaLayer dn;
    W4 gate_up, down;
};

// Per-sequence state of one GPU for one sequence slot (KV caches, delta-net state ring,
// conv history, MTP KV). Slots let several conversations (main agent + subagents) keep
// their caches; Worker::select_slot() points the layers at a slot's buffers.
int dec38_max();  // QE_DEC38_MAX: keys up to which decode attention uses ~38 splits (+ the n=1 row split)

struct SeqSlot {
    int max_t = 0;                // rows of the own region
    size_t off = 0;               // its pool offset (region_arrays)
    std::vector<void*> kc, vc;    // per full-attention layer (bf16 or e4m3)
    // shared prefix region (set_prefix): keys [0, split) of every full-attention layer and of
    // the MTP layer; the own region holds key k at row k - split
    int split = 0;
    std::vector<const void*> kc2, vc2;
    const bf16 *mkc2 = nullptr, *mvc2 = nullptr;
    std::vector<float*> S;        // per delta-net layer: [kStateSlots][nv][128][128]
    std::vector<bf16*> hist;      // per delta-net layer: [kConvRing][ch]
    bf16 *mkc = nullptr, *mvc = nullptr;  // MTP layer cache (fp8 bytes when kv_fp8_)
    int* dn_cur = nullptr;
    int* dn_save = nullptr;       // dn_cur at the start of the last speculative step
    int* dn_pn = nullptr;         // deferred commit (dn_stash_seg): pending accepted rows
    float* dn_pend = nullptr;     // their inputs [n_lin][dn_pcap][dn_pend_row_floats]
    int* rdelta = nullptr;        // RoPE position shift of text after images (device)
    SpecState spec;               // this sequence's tokens / drafts / positions (device)
    SampleParams* sp = nullptr;   // sampling parameters (device)
    PenState* pen = nullptr;      // presence / frequency penalty counts (device; sp->pen when a penalty is on)
    bool sampling = false;
    // grammar-constrained decoding (response_format): allowed-token bitmasks over the whole
    // vocabulary, one per verification row ([kMaxSpecK + 1][words], device, fixed address so
    // captured graphs stay valid), applied to this slot's logits before argmax / top-k only in
    // the graphs of a constrained slot (row j: the grammar state after drafts 1..j)
    unsigned* mask = nullptr;
    bool constrained = false;
    // [tool-choice-ban] static token ban (tool_choice none): one allowed-token bitmask over the whole vocabulary
    // (device, fixed address), applied to every target-head row of this slot (stride 0) in its normal decode path
    // (single, batched, run-ahead, lookup / block drafts; set_ban); off: no kernel, the graphs as before
    unsigned* ban = nullptr;
    bool banned = false;
    float* lp = nullptr;          // logprobs: pinned host [kMaxSpecK + 1][vocab slice] (set_lp); kept once allocated
    bool lp_on = false;
    LookupDev lk;                 // lookup drafts of batched steps: this sequence's history (QE_LKB, lk_init)
    int* pos8 = nullptr;          // device: spec.pos + 8 / mtp_pos + 8 (second attention segment of > 8 rows)
    int* sib = nullptr;           // [q27-sib] device [32]: tree-step flag / hit / the selector's record (sib_check)
    int* mpos8 = nullptr;
};

// Owns one GPU's slice of the model and runs its part of every forward pass.
// CUDA graph cache with an LRU bound: every instantiated graph holds device memory (~4 MB for
// a ~1500-node decode step), so an unbounded cache would eventually exhaust a GPU's headroom.
// (An in-flight graph that gets evicted is freed when it completes.)
template <typename K>
struct GraphCache {
    struct E {
        cudaGraphExec_t g;
        unsigned long long used;
    };
    std::map<K, E> m;
    size_t cap = 64;
    unsigned long long tick = 0;
    cudaGraphExec_t get(const K& k) {
        auto it = m.find(k);
        if (it == m.end()) return nullptr;
        it->second.used = ++tick;
        return it->second.g;
    }
    void put(const K& k, cudaGraphExec_t g) {
        while (m.size() >= cap && !m.empty()) {
            auto lru = m.begin();
            for (auto it = m.begin(); it != m.end(); ++it)
                if (it->second.used < lru->second.used) lru = it;
            cudaGraphExecDestroy(lru->second.g);
            m.erase(lru);
        }
        m.emplace(k, E{g, ++tick});
    }
    void clear() {
        for (auto& x : m) cudaGraphExecDestroy(x.second.g);
        m.clear();
    }
    template <typename P>
    void erase_if(P pred) {
        for (auto it = m.begin(); it != m.end();)
            if (pred(it->first)) {
                cudaGraphExecDestroy(it->second.g);
                it = m.erase(it);
            } else {
                ++it;
            }
    }
};

class Worker {
public:
    void set_pf_p0(int p) { pf_p0_ = p; }  // first position of the next prefill call (int8 Q K^T threshold)
    Worker(const Config& cfg, const std::vector<CardPlan>& plan, int rank, int device,
           const Comm& comm);
    ~Worker();
    void load(const SafeTensors& st, const SafeTensors* mtp_st, const bf16* embed_mapped);
    // Sequence slots: bytes per cached token / fixed bytes per slot on this GPU. With a position
    // split (kv-pos-split) a region of cap keys takes cap + region_slack() pool tokens: its arrays
    // hold pm_cap(cap) rows per head (the most any window of cap keys can need), which exceeds
    // cap * share by up to A(P - A)/P rows per split head.
    size_t slot_token_bytes() const;
    size_t region_slack() const { return slack_tokens_; }
    bool kv4() const { return kv4_; }
    // 4-bit cache: bytes of the fp8 prefill staging per key of context on this card, and its allocation for cap keys
    size_t kv4_stage_bytes_per_key() const;
    size_t fp8_token_bytes() const;  // pool bytes per token this card would take with the fp8 cache
    void kv4_stage_alloc(int cap);
    size_t slot_fixed_bytes() const;
    size_t free_bytes() const;
    // a sequence slot without KV (see set_region). [dyn-slots-r5] lazy: its state buffers are a reserved VMM range (fixed
    // addresses: graphs stay valid), mapped and initialised by slot_map on its first use, given back by slot_unmap
    void add_slot(bool lazy = false);
    bool slot_map(int i);                     // false: out of memory (nothing stays mapped)
    void slot_unmap(int i);                   // (the caller makes sure nothing runs on the slot)
    bool slot_backed(int i) const { return i >= 0 && i < (int)slot_back_.size() && slot_back_[i]; }
    bool slot_releasable(int i) const { return i >= 0 && i < (int)slot_vr_.size() && !slot_vr_[i].empty(); }  // (lazy range)
    size_t slot_lazy_bytes() const { return slot_lazy_b_; }   // a lazy slot's mapped bytes on this card (0: none lazy)
    size_t pool_chunk() const { return pool_vr_.chunk; }
    // KV pool: one allocation per GPU; slot regions at token offsets (same on every GPU)
    void alloc_pool(size_t tokens);
    // the KV pool in VMM chunks (VRAM taken by other processes while serving, Engine::vram_tick): the chunks past a
    // token ceiling are released and mapped again later; QE_VRAM_ADAPT=0: one plain allocation
    bool pool_vmm() const { return !pool_vr_.empty(); }
    void drop_graphs();  // (rebuilt on demand)
    int drop_graphs_count() {  // the graphs dropped (0: none were cached)
        const int n = (int)(graphs_.m.size() + spec_graphs_.m.size() + batch_graphs_.m.size());
        drop_graphs();
        return n;
    }
    size_t pool_release_above(size_t bytes);  // chunks wholly at / past `bytes` released; bytes freed
    bool pool_map_upto(size_t bytes);         // chunks up to `bytes` mapped again; false: out of memory (partial)
    size_t free_mem() const;
    qe_vmm::Range pool_vr_;  // [dyn-slots-r3] the pool's chunks (src/common/memory_vmm.h): reserved VA, chunks mapped / released
    void reserve_graphs(size_t bytes);  // VRAM kept for graphs (instantiate gives it up in pieces)
    void set_region(int slot, size_t off, int cap);
    // rows [0, rows) (keys [split, split + rows)) of a region move from (off0, cap0) to (off1, cap1)
    void move_region(size_t off0, int cap0, size_t off1, int cap1, int split, int rows);
    void move_pool_bytes(size_t dst_tok, size_t src_tok, size_t tokens);  // a prefix region's rows, token units (moves down)
    void clear_graphs(int slot);  // after its region moved: captured graphs hold the addresses
    // Slot reads keys [0, n) from the region at pool offset off (n rows, shared with other
    // slots); n = 0 detaches. Its own region then holds key k at row k - n.
    void set_prefix(int slot, size_t off, int n);
    int prefix_of(int slot) const { return slots_.at(slot).split; }
    // keys [lo, hi) of the region (src_off, src_cap) whose first key is src_split -> the same keys
    // of the region (dst_off, dst_cap, dst_split), every array (layers, kv heads, k/v, MTP); each
    // card copies the rows of the keys it owns
    void copy_keys(size_t src_off, int src_cap, int src_split, size_t dst_off, int dst_cap, int dst_split, int lo,
                   int hi);
    // archive_xfer on an arbitrary region: a host layout of keys [lo, hi) (archive_bytes(lo, hi)),
    // keys [lo, copy_hi) of it <-> the region (off, cap) whose first key is `split`
    int region_xfer(size_t off, int cap, int split, int lo, int hi, int copy_hi, void* const* chunks, size_t chunk,
                    bool save, bool with_dn, int piece = 0, size_t budget = ~(size_t)0);
    // kv-pos-split: the stats exchange buffers (alloc_xchg on every card after load; each card of
    // a split pair gets the peer's receive rows / flags: set_xchg_peer)
    void alloc_xchg();
    float* xchg_buf() const { return xbuf_; }
    unsigned* xchg_flags() const { return xflags_; }
    // LSA (QE_LSA=<map.safetensors>): roles of this card in the index partials (set by the Engine from the
    // final plan), the exchange peers, and the invalidation of a slot's bucket cache (its keys changed from `from`)
    bool lsa_on() const { return lsa_on_; }
    void lsa_set_roles(const LsaRoles& r) { lsa_roles_ = r; }
    float* lsa_rx() const { return lsa_x_.rx; }
    unsigned* lsa_rf() const { return lsa_x_.rf; }
    void lsa_set_peer(int g, float* rx, unsigned* rf) { lsa_x_.prx[g] = rx; lsa_x_.prf[g] = rf; }
    void lsa_invalidate(int slot, int from);
    void lsa_invalidate_region(size_t off, int from);
    void lsa_set_keep(int k) { lsa_keep_ = k; }  // restores up to this position equal the slot's previous tokens
    void lsa_refuse(const std::string& why) { lsa_allowed_ = false; lsa_refusal_ = why; }
    int lsa_owner() const { return lsa_slot_; }
    bool lsa_detached() const { return lsa_detached_; }  // an index waiting for its conversation's tokens
    void lsa_detach();
    void lsa_reattach(int slot, int keep, bool log = true);
    void lsa_mode(int slot, int pos);
    void lsa_disable(const std::string& why);
    void set_xchg_peer(int j, float* buf, unsigned* flags);
    float* xchg_bufH() const { return xbufH_; }
    unsigned* xchg_flagsH() const { return xflagsH_; }
    void set_xchg_peerH(int j, float* buf, unsigned* flags) { xpeer_bufH_[j] = buf, xpeer_flagsH_[j] = flags; }
    // the position maps of the plan may be set after load (shares chosen from the free memory)
    void set_plan(const CardPlan& p);
    void select_slot(int i);
    int slot() const { return cur_slot_; }
    void reset();  // clear recurrent state of the current slot (new sequence)

    // Process tokens_[0..m) at positions pos_[0]..; if logits, writes argmax tokens to out_tok_.
    // spec: keep every intermediate delta-net state and leave the commit to the caller.
    void forward(int m, bool logits, bool spec = false);
    // Same as forward() but through a CUDA graph captured on first use.
    void run(int m, bool logits);
    void run_(int m, bool logits);
    void run_g_(int m, bool logits);
    void dn_dump(const char* tag, int m);
    // MTP head over m rows: pairs (hsrc[hrow + i], tok[i]) at positions pos..; drafts -> spec_.mtp_out
    // kv_only ([q27-mtpkv-only]): stop after the K / V write (the KV-cache fill of a block step; no hidden, no logits)
    void mtp_forward(int m, const int* pos, const int* tok, const bf16* hsrc, const int* hrow,
                     bool logits, int win = 0, bool kv_only = false);
    // Prompt chunk [i0, i0+m) of an n-token prompt (eager): main forward + MTP KV fill; the
    // last chunk also produces x_n and k drafts in tokens_.
    void prefill_chunk(const int* ids, int i0, int m, int n, int k, const int* rope3 = nullptr);
    void prefill_chunk_g_(const int* ids, int i0, int m, int n, int k, const int* rope3);
    // RoPE position shift of the current slot (text after images; 0 for text-only sequences)
    void set_rope_delta(int delta);
    // One speculative step with k drafts (CUDA graph). Emitted tokens -> spec_.emit.
    // kv: drafts verified this step (made by the previous step); kd: drafts made for the next.
    // lookup = true: the kv drafts are the device lookup drafts (lk_dev_), the MTP draft chain (drafts 2..kd) runs
    // only when the step's own lookup finds none (conditional graph node)
    void run_spec(int kv, int kd, bool launch = true, bool lookup = false, bool block = false, bool ring = false,
                  bool plain = false);  // launch = false: only build the graph
    void run_spec_g_(int kv, int kd, bool launch, bool lookup, bool block, bool ring, bool plain);
    // [q27-mtpkv-defer] DFlash2 block steps defer the MTP KV fill: each step appends its accepted rows' MTP inputs
    // (verify hidden, target token; positions follow on) to a small device ring (mkv_*); once the host knows of
    // >= kMkvFlush rows of finished steps, the oldest kMkvFlush are filled in one MTP pass enqueued before the next
    // block step (mkv_fill, eager). Before anything else reads the slot's MTP cache, Engine catches the rest up
    // (mkv_catch_up: every row, exact). Capacity: < 16 known rows + the step in flight + the new step, up to 13 rows
    // each (lookup block steps) = 41 < 48; an overflow or a position gap sets ctr[3] (rows dropped, reported)
    static constexpr int kMkvCap = 48, kMkvFlush = 16;
    bool mkv_on() const { return mkv_h_ != nullptr; }
    void mkv_catch_up();  // (synchronises the stream) fill every ring row, empty the ring
    void mkv_fill(int m, cudaStream_t st);  // fill the oldest m ring rows (MTP KV only), drop them from the ring
    // plain ([q27-plain]): a block step without the IF node around the drafter (it always runs; the lookup scan still
    // runs and its drafts override at the next step). A graph with a conditional node makes cudaGraphLaunch wait for
    // the previous step graph on the host (~0.11 ms of GPU idle per step)
    // ring: an MTP step that still writes the DFlash2 context ring (the slot's later block steps keep their window)
    bool has_spec_graph(int kv, int kd, bool lookup = false, bool block = false, bool ring = false, bool plain = false) {
        return spec_graphs_.m.count(std::make_tuple(kv, kd | (lookup ? 256 : 0) | (block ? 512 : 0) | (ring ? 1024 : 0) | (plain && block ? 4096 : 0) |
                                                         (tree_step(kv, kd, lookup, block) ? 8192 : 0), mode(), cur_slot_)) != 0;
    }
    // [q27-sib] a block step of this sequence runs as a tree step (QE_DF_SIB, one card, greedy, kernels with tree forms)
    bool tree_step(int kv, int kd, bool lookup, bool block) const;
    bool sib_ok_ = true;  // [q27-sib] the engine's per-step permission (no tree while the host watches drafts: stops)
    // Lookup drafts on the GPU (QE_LOOKUP): the current sequence's token history on the device, appended and scanned
    // at the end of every single-sequence step graph; lk_dev_.lk = drafts for the next step.
    void lk_init(int cap, int mmin, int lmax);
    void set_rope();                      // RoPE / YaRN table of cfg (rope_table_host) to the device
    void size_ctx(int max_pos);           // context-sized buffers for a YaRN context (K-scale scratch)
    size_t ctx_bytes_per_pos(int max_pos) const;  // their bytes per position (the pool plan for a YaRN context max_pos)
    size_t ctx_fixed_bytes(int max_pos) const;  // allocated with them, independent of the context (LSA selection scratch)
    void lsa_unsized(size_t reach);       // the reach fell to the native context: LSA off, the reason on stdout
    void lk_set_history(const int* ids, int n);  // + scan (synchronous)
    bool lk_on() const { return lk_dev_.hd != nullptr; }
    const int* lk_dev_ptr() const { return lk_dev_.lk; }
    LookupDev lk_dev_;
    int* lk_cnt_h_ = nullptr;  // lk_set_history: the drafts' count lk_dev_.lk[0], mapped host memory (lk_cnt_d_ its device view)
    int* lk_cnt_d_ = nullptr;
    cudaStream_t lk_cst_ = nullptr;  // capture stream of the conditional draft chain
    int* pos8_ = nullptr;   // device: position + 8 (second half of a long verification's attention)
    bool verify_ = false;   // attend() of a verification / MTP pass (decode attention up to kPendRows rows)
    // Undo the last speculative step's recurrent-state commit (KV past the position is unused).
    void undo_spec();
    // One speculative step for several sequences at once (CUDA graph): sequence i lives in
    // slot slots[i] and verifies kvs[i] drafts; all make kd drafts for their next step. The
    // weight-streaming matmuls, all-reduces and norms run once over all rows.
    // lkr[i] > 0: sequence i verifies lkr[i] = kvs[i] lookup drafts (its own history, see LkBatch); kav[i]: its MTP
    // drafts made by the last step (the fallback when the history has no match)
    // dring[i] >= 0 ([q27-bdfl]): sequence i drafts its next step with the DFlash2 block drafter from context ring dring[i]
    // (its verify rows' taps go to that ring; the engine selected / invalidated the ring eagerly before), else with MTP
    // kd < 0: decoding without drafts: kvs all 0, no MTP pass (the model may have none), no lookup histories
    void run_spec_batch(const std::vector<int>& slots, const std::vector<int>& kvs, int kd,
                        const std::vector<int>* lkr = nullptr, const std::vector<int>* kav = nullptr,
                        const std::vector<int>* dring = nullptr);
    // batched lookup history of slot i: tokens [from, n) uploaded (tail), length := n, scan
    void lkb_sync(int i, const int* tail, int from, int n);
    bool lkb_on() const { return lkb_cap_ > 0; }
    const LookupDev& slot_lk(int i) const { return slots_[i].lk; }
    int lkb_cap_ = 0;
    void lkb_alloc(SeqSlot& sl);
    const SpecState& slot_spec(int i) const { return slots_.at(i).spec; }
    // Point slot i's next speculative step at (token, position) with no drafts to verify
    // (after a queued-ahead step was undone, its device-side token/position are stale).
    void spec_resync(int i, int pos, int tok);
    // park / unpark (q27_park_review M1): the slot's next-step input (last token + its drafts) and position, exactly
    void spec_save(int i, int* toks, int n);
    void spec_restore(int i, int pos, const int* toks, int n);
    // Undo slot i's last (queued-ahead) speculative step: recurrent state back to dn_save.
    void undo_slot(int i);
    // Keep only the first r rows (pending token + accepted drafts) of slot i's last speculative
    // step (nothing ran since): stash = the step stashed its rows (deferred commit), else its rows
    // are still in the step buffers (single-sequence replay) and are replayed from dn_save.
    void trim_slot(int i, int r, bool stash);
    // Time the prefill GEMM configurations of every weight shape for t = 64 .. kChunk up front
    // (otherwise each shape / size bucket is tuned on first use).
    void tune_gemm();
    // Host archive of a slot's context (prompt cache that survives the slot being reused):
    // [delta-net state][KV of keys [lo, hi) per full layer / kv head (K, V), MTP layer] (the rows
    // this card owns) packed into pinned chunks of `chunk` bytes (a piece never straddles two).
    int archive_chunks(int lo, int hi, size_t chunk) const;
    size_t archive_bytes(int lo, int hi) const;  // single contiguous buffer
    // [gh47] the layout of keys [0, hi) (archive_bytes(0, hi)) assembled from a host copy of keys [0, split) (a pinned
    // prefix: archive_bytes(0, split)) and one of keys [split, hi) (an archive attached to it: archive_bytes(split, hi)):
    // its pieces in order, each a range of one of the two; the delta-net state (first) from the own copy
    struct FlatPiece { bool pre; size_t off, len; };
    void archive_flat(int split, int hi, std::vector<FlatPiece>& out) const;
    // save: slot -> host (copy_hi = hi); load: host -> slot, keys [lo, copy_hi) and, if with_dn,
    // the delta-net state. The slot must be the selected one (select_slot); lo = its split.
    // Pieces (the delta-net state, then one array per layer / kv head / k|v) from `piece` on,
    // until `budget` bytes were moved (at least one piece); returns the next piece index, -1
    // once all are done (a full transfer: piece 0, unlimited budget).
    int archive_xfer(int slot, int lo, int hi, int copy_hi, void* const* chunks, size_t chunk,
                     bool save, bool with_dn, int piece = 0, size_t budget = ~(size_t)0);
    bool has_mtp = false;
    SpecState spec_;
    int* sib_ = nullptr;          // [q27-sib] the bound slot's sib buffer
    bool sib_cap_ = false;        // [q27-sib] capturing a tree-step graph: forward passes sib_ to attention / DeltaNet
    void sib_fix_launch();        // [q27-sib] (drafter.cpp)
    // Pruned MTP draft vocabulary (this GPU's share of the most frequent token ids); empty =
    // full vocabulary. Set before load().
    std::vector<int> draft_ids;
    int draft_mtp_n = 0;  // [q27-vocab-mtp] MTP drafts use the first draft_mtp_n of them (frequency order; 0: all)
    // Sampling of the current slot: params live on the device; `sampling` selects greedy vs
    // sampled graphs.
    void set_sampling(const SampleParams& p, bool on);  // penalty off (set_penalty after it)
    // presence / frequency penalty of the current slot: counts restart with the distinct seed tokens; pen_host:
    // host-known tokens of the current slot at positions pos.. (first token, steps without drafts)
    void set_penalty(float presence, float frequency, const int* seed, int n);
    void pen_host(const int* toks, int n, int pos);
    static constexpr int kPenSeedMax = 8192;
    int* pseed_d_ = nullptr;
    bool sampling = false;
    // Grammar-constrained decoding of slot i: its logits are masked with its device bitmask
    // (words: (vocab + 31) / 32 uint32) before the token choice. upload_mask copies a host mask
    // into it on this GPU's stream (ordered before the next launch).
    void set_constrained(int i, bool on);
    void upload_mask(int i, const unsigned* host, int rows = 1);
    // host drafts of a constrained slot -> its device tokens[1, 1 + n) (stream-ordered)
    void upload_drafts(int i, const int* host, int n);
    size_t mask_words() const { return ((size_t)c_.vocab + 31) / 32; }
    bool constrained = false;
    // [tool-choice-ban] slot i's banned tokens (host bitmask of mask_words(), nullptr: none) -> its device ban mask
    void set_ban(int i, const unsigned* host);
    bool banned = false;  // the selected slot's ban is on (a mode bit: its graphs hold the mask kernel)
    int mode() const { return (sampling ? 1 : 0) | (constrained ? 2 : 0) | (attn_rs_ ? 4 : 0) | (lsa_use_ ? 8 : 0) | (lp_on_ ? 16 : 0) |
                              (banned ? 32 : 0); }
    // logprobs (constrained slots): the target head's raw logits go to the slot's host buffer, before the mask (a mode
    // bit: only that slot's graphs, keyed by slot, hold the copy). lp_read: row of the slot's last step, this card's slice
    void set_lp(int i, bool on);
    void lp_read(int i, int row, float* out);
    bool lp_on_ = false;
    // LSA for the next forward (single sequence): set from the host-known position (QE_LSA_DEC_MIN / QE_LSA_PF_MIN);
    // lsa_step clusters the slot's blocks before `pos` (eager, before the step's graph) and sets lsa_use_; only with
    // bind (a prefill that uses LSA) may it take the bucket cache over from another slot
    void lsa_step(int slot, int pos, bool bind = false);
    // attn_dec8d row split for the current step (set by the engine from the host-side length: one sequence
    // below kD8RsMax keys); part of the graph mode, results bit-identical either way
    bool attn_rs_ = false;
    bool lsa_use_ = false;
    // Recurrent-state snapshots for prompt caching (delta-net states of the current slot +
    // conv histories). The KV cache is position-indexed and needs no copy.
    size_t snapshot_bytes() const;
    // [q27-park-c] a slot's sampling parameters (seed, counter) + penalty state: saved at park, restored at unpark
    size_t slot_small_bytes() const;
    void slot_small_save(int slot, void* host);
    void slot_small_restore(int slot, const void* host);
    void snapshot_save(void* dst);
    void snapshot_restore(const void* src);
    // [q27-snapasync] snapshot_save off the critical path: the conv rings are staged device-to-device on the stream
    // (a step writes them in place), then S[cur] and the staged rings go device-to-host on a side stream. The next
    // single-sequence step / one-token pass of this slot may run beside the copy (it never stores into S[cur]: the
    // verification keeps its rows, dn_replay / the m = 1 recurrence write S[cur ^ 1]); it joins the copy after its
    // launch, so everything after it is ordered behind the copy. Every other state writer or reader joins first
    // (snap_join: stream-ordered, no host wait); readers of the host buffer wait on the host (snap_host_wait)
    void snapshot_save_async(void* dst);
    void snap_init();  // side stream, events, staging rings (Engine, before the first slot)
    void snap_join();
    void snap_host_wait();
    bool snap_grace_begin(bool safe, bool issue = false);  // true: this call may run beside the copy (snap_grace_end joins after it)
    void snap_issue();
    void snap_grace_end(bool g);

    // Activation steering (QE_STEER / QE_STEER_DIR, src/common/steer.h, kernels/steer.cuh): nv vectors, w =
    // [nv][2 modes][layers][hidden] with the sidecar strength folded in (add: alpha v; project: sqrt(alpha) unit v),
    // vector v present on layers flo[v]..fhi[v]; applied to the residual at the output of a slot's layers. Set once
    // after the slots exist, before any forward (graphs capture the buffer addresses).
    void set_steer(int nv, const int* flo, const int* fhi, const float* w);
    bool steer_loaded() const { return steer_w_ != nullptr; }
    // slot s: the vector (-1: off, the default), its mode (0 add, 1 project), layers lo..hi (inside the vector's) and
    // scale; device values at fixed addresses written in this GPU's stream order (no graph changes)
    void set_steer_slot(int s, int vec, int mode, int lo, int hi, float scale);
    // activation capture (qe_capture, eager passes only): per layer the sum over the prompt rows >= cap_r0 of the
    // layer output's residual; cap_begin zeroes, cap_end copies out [layers][hidden] and ends it
    void cap_begin(int r0);
    void cap_end(float* host);
    bool capturing() const { return cap_ != nullptr; }

    // DFlash2 block drafter (drafter.cpp): weights replicated on every card, residual taps of the
    // verification / prefill rows, context rings (one per sequence slot that runs block steps, chosen by the Engine)
    // read through a device descriptor (graphs stay valid when a slot's ring changes)
    bool dfl_load(const SafeTensors& st, const DflCfg& cfg, const bf16* pred_cb, const bf16* succ_cb, int rings, int cb_rows);
    // VRAM of the drafter per card (estimate before loading); *load_tmp: the extra peak while a BF16 file is quantized
    static size_t dfl_weight_bytes(const SafeTensors& st, const DflCfg& cfg, int ngpu, size_t* load_tmp = nullptr);
    // "" when the file holds every tensor dfl_load reads with the expected dtype / shape, else the first problem;
    // a projection is either W4A16 (weight_packed + weight_scale) or BF16 (weight, quantized at load: RTN, as load_mtp)
    static std::string dfl_schema(const SafeTensors& st, const DflCfg& cfg, int vocab);
    // [dfl-cfg] the drafter's config.json (path; absent: the 27B defaults) -> cfg; "" or why the drafter cannot run on
    // this target (shapes the kernels are not built for, tap layers outside the target); *used = a config was read
    static std::string dfl_config(const std::string& path, int target_layers, int target_hidden, int vocab, DflCfg* cfg, bool* used);
    void dfl_unload();  // frees everything dfl_load allocated (another card's load failed)
    size_t dfl_ring_bytes() const;                          // per ring
    bool dfl_on() const { return dfl_ != nullptr; }
    void dfl_ring_select(int ring);                         // stream-ordered: the ring the next passes use
    void dfl_ring_inval(int from);                          // its rows of positions >= from (0: all) dropped
    // taps rows [row0, row0 + m) -> ring at positions *pos + row (fc, norm, every layer's K / V)
    void dfl_ctx_rows(int row0, int m, const int* pos, int tap0 = -1);
    // drafter block: anchor spec_.tokens[0] at *spec_.pos -> drafts in spec_.tokens[1 .. 7]
    void dfl_block(const SpecState* s = nullptr);  // the drafts of sequence s (null: spec_, the current slot)
    bool dfl_cap_ = false;  // forward / forward_prefill: copy the tap layers' residual rows (rows of the pass)
    bool dfl_pf_ = false;   // prefill_chunk: the prompt runs block steps (taps of the window rows, drafter at its end)
    double dfl_bench(int iters);  // ms per drafter block (eager timing of the graph-free sequence; dev check)
    // optional per-layer residual dump (host pointer, [layers][m][hidden] floats), debug only
    float* debug_hidden = nullptr;
    size_t h4_host_bytes_ = 0;  // [q27-head4r] pinned bf16 head rows (the host-RAM plan counts them with the engine buffers)
    // [q27-head4r] the engine pins the bf16 head rows of every card before the load, all or none (review M5): bytes of
    // this card's shard, pin (false: no pinned memory), unpin, then the R every card loads with (0: the INT8 head)
    size_t h4_pin_bytes() const;
    bool h4_pin();
    void h4_unpin();
    void h4_set(int r) { h4r_ = h4_host_ ? r : 0; }
    uint16_t* dump_hidden = nullptr;  // host: final normed hidden (MTP input) of every prompt row

    int rank, device;
    cudaStream_t stream = nullptr;
    int *pos_ = nullptr, *tokens_ = nullptr, *out_tok_ = nullptr;  // device
    float* logits_ = nullptr;
    size_t weight_bytes = 0, cache_bytes = 0;

    // decode collectives' path per mode (0: single-sequence steps, 1: batched steps; kXfer*), QE_DECODE_COMM: set_dpath
    // drops every cached graph (they hold the Comm of their capture); free_dhost: the host candidates go
    bool decode_host_ready() const { return comm_.dhost; }
    void set_dpath(int single, int batched, int xh = -1);  // xh: attention exchange on host (-1: both modes host)
    void free_dhost();
private:
    void* dalloc(size_t bytes, bool weight);
    struct RowSpec { std::string name; int r0, r1; };
    W4 load_w4(const SafeTensors& st, const std::vector<RowSpec>& rows, int c0, int c1,
               bool glu = false);
    W16 load_w16(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to, int c0 = -1,
                 int c1 = -1);
    // BF16 checkpoint tensor kept as BF16, or RTN-quantized to INT4 (draft-only weights)
    Lin load_lin(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to, bool as4,
                 int c0 = -1, int c1 = -1);
    bf16* gather_bf16(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to, int c0,
                      int c1, int* n_out, int* k_out);
    void load_mtp(const SafeTensors& st);
    // xh: XH copy of the attention output (decode path only; prefill attention leaves it unwritten)
    void attend(const AttnShape& a, const bf16* q, const void* kc, const void* vc, const int* pos,
                int m, const float* proj = nullptr, bf16* out = nullptr, __half* xh = nullptr);
    // Prompt chunk as two micro-batches: each half's all-reduces run on comm_stream_ while the
    // other half computes, hiding most of the PCIe traffic behind the GEMMs.
    void forward_prefill(int m, bool logits);
    void mtp_forward_prefill(int m, bool logits);  // MTP layer of a prefill chunk, two micro-batches
    // attention / delta-net part of layer i for rows [r0, r0 + mb), ending in partial_
    void mixer_rows(int i, int r0, int mb, const int* pos, int slot_off, bool pb = false);
    void matmul_part(const W4& w, const bf16* x, int ldx, int m, size_t row0, bool pb);
    // Copy-engine prefill all-reduce (comm.cuh ce_*): a copy thread per GPU issues the DMA copies
    // and peer flags on two copy streams (one per peer). The worker thread only enqueues: it never
    // blocks on the copy thread (a host thread blocked in cudaMemcpyAsync while peers spin on its
    // kernels was the 10-18 hang), and every device-side wait is on an older operation.
    struct CeCmd {
        cudaEvent_t ev = nullptr;  // recorded on comm_stream_ by the worker; the copies wait on it
        CeCopy cp[2];
        int peer[2] = {-1, -1};    // rank of the destination of cp[j]
        int ncp[2] = {1, 1};       // > 1: the copies cpx[j][0 .. ncp) instead of cp[j]
        CeCopy cpx[2][3];
        int kind = 0;              // 0 = RS rows, 1 = AG sums
        unsigned seq = 0;
        bool stop = false;
    };
    void ce_push(const CeCmd& c);
    void ce_take_wait(unsigned seq, int kind, cudaStream_t st);
    std::deque<cudaEvent_t> ce_old_take_;
    void ce_loop();
    std::thread ce_thread_;
    std::mutex ce_mu_;
    std::condition_variable ce_cv_;
    std::deque<CeCmd> ce_q_;
    cudaStream_t ce_st_[2] = {nullptr, nullptr};
    unsigned ce_seq_ = 0;  // collectives issued (identical on every GPU)
    std::deque<cudaEvent_t> ce_old_;
    static constexpr unsigned kCeVals = 1u << 16;  // ring of flag values (a slot is reused 65536 collectives later)
    unsigned* ce_vals_ = nullptr;
    // owner-finished prefill AR: bf16 rows of micro-batch b in the comm receive buffer (else xn_)
    const bf16* xbf_[2] = {nullptr, nullptr};
    const bf16* xbf_cur_ = nullptr;
    cudaStream_t comm_stream_ = nullptr;
    cudaStream_t pf_stream_ = nullptr;   // side stream of the decode graphs (DeltaNet ab GEMV, early GEMV)
    // decode all-reduce of the layer output (fused next norm; next: the consumer, for the xn_bf16 choice); sa: the
    // layer output's steering (steer.cuh)
    void allreduce_pf(float* resid, int m, const bf16* norm, bf16* xn, const W4* next, const SteerArg* sa = nullptr);
    // steering (set_steer): vectors, per-slot {vector, mode, lo, hi} [slots][4] and scale [slots] on the device, the
    // host mirrors, the union of the vectors' file layers
    float *steer_w_ = nullptr, *steer_sc_d_ = nullptr;
    int* steer_sl_d_ = nullptr;
    int steer_nv_ = 0, steer_lo_ = 1 << 30, steer_hi_ = -1;
    std::vector<int> steer_sl_h_, steer_lo_v_, steer_hi_v_;
    std::vector<float> steer_sc_h_;
    // the steering of layer li's output for rows of slot `slot` (li = -1 in the result: nothing to do)
    SteerArg steer_arg(int li, int slot) const;
    float* cap_ = nullptr;      // capture accumulators [layers][hidden] (between cap_begin / cap_end)
    float* cap_buf_ = nullptr;
    int cap_r0_ = 0;
    void capture_rows(int li, int m);  // layer li's output rows of the current pass (eager forward)
    // QE_EARLY_GEMV: the all-reduce + its consumer GEMV `w` (m <= 8, XH input xh_xn_)
    // launched together; the GEMV runs on pf_stream_, stages weights while the all-reduce is in flight
    // and waits for its tag. join = false leaves the join to the caller (early_join()). False: not
    // applicable, nothing launched (caller uses allreduce_pf + mm4).
    bool allreduce_early(int m, const bf16* norm, const W4& w, float* y, int ldy, __half* yh, int ldyh,
                         bool join = true, int site = 7);
    void early_join();
    unsigned* ready_ = nullptr;   // [4096]: tags, arrival counters, guard timeouts, fused-AR scratch
    cudaEvent_t early_join_ev_ = nullptr;
    std::vector<cudaEvent_t> evs_;
    int ev_next_ = 0;
    cudaEvent_t ev() { return evs_[ev_next_++ % evs_.size()]; }
    int* pos_mb_ = nullptr;  // position of the second micro-batch
    AttnShape layer_shape(const Layer* L, int win = 0) const;  // ash_ + kv format/scales (nullptr = MTP)
    bool kv_fp8_ = true;
    // QE_KV_BITS=4: the main layers' cache in 4 bits (kKv4Row bytes per row, rotated; the MTP layer stays fp8); the
    // prefill stages its keys as fp8 into kv4_k_ / kv4_v_ (kv4_cap_ keys, sized by the engine to the served context)
    bool kv4_ = false;
    bool kv4_noscale_said_ = false;
    uint8_t *kv4_k_ = nullptr, *kv4_v_ = nullptr;
    int kv4_cap_ = 0;
    size_t kv_row() const { return kv4_ ? (size_t)kKv4Row : (size_t)256 * (kv_fp8_ ? 1 : 2); }
    size_t mtp_row() const { return (size_t)256 * (mtp_fp8() ? 1 : 2); }
    bool has_q8_ = false;  // an INT8 checkpoint: some layer matrices in the Q8 layout (load_w4)
    float mtp_ks_ = 0.f, mtp_vs_ = 0.f;  // fp8 scales of the MTP layer cache (max over layers)
    float mtp_sc_mul_ = env_double("QE_MTP_SCALE", 1.f);
    bool mtp_fp8() const {
        static const bool on = env_set("QE_MTP_FP8") ? env_int("QE_MTP_FP8", true) != 0 : true;
        return kv_fp8_ && on;
    }
    bool glu_ = true;  // fused silu(gate) * up in the gate_up matmul epilogue
    // lm_head + distributed argmax over m rows of x -> out[0..m)
    void head(const Lin& w, const bf16* x, int m, int* out, bool draft = false);
    // grammar masks applied by the next non-draft head / head_topk: (first row, rows, bits)
    struct HeadMask { int r0, rows; const unsigned* bits; size_t stride; };
    std::vector<HeadMask> head_masks_;
    void apply_head_masks();  // lp_copy(), then masks_apply()
    void lp_copy();           // the logprobs rows of logits_ to the slot's host buffer (lp_rows_ > 0)
    void masks_apply();       // the grammar masks on logits_
    // the selected slot's masks on rows [0, rows) of the next head (per_row: row j gets mask j
    // (speculative verification), else mask 0 on every row (prompt chunk))
    void mask_current(int rows, bool per_row) {
        if (constrained) head_masks_.push_back({0, rows, slots_.at(cur_slot_).mask, per_row ? mask_words() : 0});
        if (banned) head_masks_.push_back({0, rows, slots_.at(cur_slot_).ban, 0});
        lp_rows_ = lp_on_ ? rows : 0;  // the next target head's rows for logprobs
        lp_all_ = per_row;             // every row (verification), else the last (a prompt chunk's end)
    }
    int lp_rows_ = 0;
    bool lp_all_ = false;
    // lm_head + gathered top-k candidates per row -> topk_all_ (sampling path)
    void head_topk(const Lin& w, const bf16* x, int m);
    bf16* load_bf16(const SafeTensors& st, const std::string& name, int b, int e);
    float* load_f32(const SafeTensors& st, const std::string& name, int b, int e, bool neg_exp);

    const Config& c_;
    CardPlan p_;
    int ngpu_;
    std::vector<SeqSlot> slots_;
    char* pool_ = nullptr;
    // kv-pos-split: pool bytes per token (sum over the local heads of their shares), the slack
    // tokens every region takes beyond its capacity, and the per-head bytes of one key
    size_t tok_bytes_ = 0, slack_tokens_ = 0, head_tok_bytes_ = 0;
    void plan_bytes();
    void region_arrays(size_t off, int cap, std::vector<std::pair<char*, size_t>>& out) const;
    // attention output width (the o_proj heads) and its first local q head
    int ow_ = 0;
    // stats exchange (kv-pos-split): this card's receive rows [2 slots][2 peers][kChunk][6][2] and
    // flags [2 peers][2 slots], the peers' (set_xchg_peer), the pair's index in each card's buffers
    // (0 = the lower-ranked card of the pair writes there), the arrival counter, the exchange
    // counter of the launch unit, and the RoPE table of the step's rows.
    // (No cudaMemcpyPeerAsync on this path: a staged-copy variant deadlocked, the sender's host
    // thread blocked inside the peer copy while the receiver's GPU spun on the flag.)
    float* xbuf_ = nullptr;
    unsigned* xflags_ = nullptr;
    float* xpeer_buf_[kMaxLocalKv] = {};
    unsigned* xpeer_flags_[kMaxLocalKv] = {};
    // decode through host memory (both modes picked host, review M3): the same exchange with host-memory receive rows /
    // flags (pinned on this card's NUMA node, mapped on every card), wired like the device ones
    float* xbufH_ = nullptr;
    unsigned* xflagsH_ = nullptr;
    float* xpeer_bufH_[kMaxLocalKv] = {};
    unsigned* xpeer_flagsH_[kMaxLocalKv] = {};
    bool xh_ = false;
    bool in_pf_ = false;  // inside a prefill (prefill_chunk / forward_prefill / Engine::prefill): device exchange set
  public:
    void set_in_pf(bool on) { in_pf_ = on; }
  private:
    // per-set exchange epochs (review rounds 4 S1 / 5 T2): whenever the host set exists, [0] counts the units of the
    // device set and [1] those of the host set (xchg_set), each bumped only by its own units (begin_unit), so neither
    // set's flags fall behind, whatever the path switches; without host candidates the shared CommCounters::epoch
    unsigned* xep_[2] = {nullptr, nullptr};
    void begin_unit(cudaStream_t st);
    int xridx_[kMaxLocalKv] = {}, xsidx_[kMaxLocalKv] = {};
    unsigned* xdone_ = nullptr;
    int xidx_ = 0;
    int pf_p0_ = -1;  // first position of the prefill chunk being run (attention_prefill picks int8 Q K^T from it)
    // LSA state: one bucket cache (all full-attention layers) bound to lsa_slot_; closed blocks per layer (host, the
    // same on every card); prefill rows at positions >= lsa_pf_min_ attend sparsely
    bool lsa_on_ = false;
    int lsa_slot_ = -1, lsa_pf_min_ = 0, lsa_dec_min_ = 0;
    int* lsa_closed_dev_ = nullptr;  // [layers] the same counts on the device (read by the kernels)
    int lsa_keep_ = 0;
    bool lsa_ready_ = false, lsa_detached_ = false;
    std::string lsa_path_;
    void lsa_size(int max_pos);
    bool lsa_allowed_ = true;
    std::string lsa_refusal_;
    std::set<int> lsa_split_logged_;
    std::vector<int> lsa_closed_;
    std::vector<LsaLayer> lsa_;
    LsaRoles lsa_roles_;
    LsaXchg lsa_x_;
    float* lsa_part_ = nullptr;  // [kLsaXRows][64] partials
    bf16* lsa_iq_ = nullptr;     // [kChunk][64]
    bf16* lsa_ik_ = nullptr;     // [kLsaXRows][64]
    unsigned* lsa_list_ = nullptr;  // [kChunk][kLsaListMax]
    int* lsa_n_ = nullptr;
    void* lsa_scr_ = nullptr;
    void* lsa_uscr_ = nullptr;  // tile unions of the fast attention
    size_t lsa_scr_bytes_ = 0;
    void lsa_load(const std::string& path);
    void lsa_catch_up(int ord, const Layer& L, const AttnShape& a, int keys);  // cluster the closed blocks before `keys`
    bool lsa_prefill(int ord, const Layer& L, const AttnShape& a, int r0, int mb, const int* pos, const float* proj);
    // sparse attention of m rows at device positions pos (any path: prefill micro-batch, small chunk, decode graph);
    // vmax: upper bound of the visible buckets; out: attention output rows
    void lsa_rows(int ord, const Layer& L, const AttnShape& a, const bf16* q, const int* pos, int m, int vmax,
                  const float* proj, bf16* out);
    void lsa_bind(int slot, int from);  // the slot about to run, its keys from `from` on (re)written
    double2* rtab_ = nullptr;
    void xchg_fill(AttnShape& a);  // exchange pointers / sequence of the next layer
    void move_bytes(char* dst, const char* src, size_t len);
    int cur_slot_ = -1;
    // [dyn-slots-r5] lazy slot state: per slot its reserved range (empty: allocated at add_slot), backed or not
    std::vector<qe_vmm::Range> slot_vr_;
    std::vector<char> slot_back_;
    size_t slot_lazy_b_ = 0;
    void slot_carve(SeqSlot& sl, const std::function<void*(size_t)>& A);   // the slot's buffers (pointers only)
    void slot_init(int i);                                                  // their contents (memsets, defaults, reset)
    Comm comm_;
    int dpath_[2] = {0, 0};  // decode path of single-sequence / batched steps
    bool in_batch_ = false;  // inside run_spec_batch (its inner calls keep the batched path)
    void dpath_use(int mode) {
        if (!comm_.dhost || (in_batch_ && mode == 0)) return;
        comm_.dxfer = dpath_[mode];
    }
    CommCounters ctr_;
    AttnShape ash_;
    DeltaShape dsh_;
    int dn_ch_ = 0;  // local conv channels

    std::vector<Layer> layers_;
    MtpLayer mtp_;
    int* dn_cur_ = nullptr;  // current delta-net state slot (device)
    int* dn_save_ = nullptr;
    int* dn_pn_ = nullptr;       // current slot's deferred-commit rows / stash (null: off)
    float* dn_pend_ = nullptr;
    size_t dn_pend_layer_floats() const { return (size_t)dn_pcap(dsh_) * dn_pend_row_floats(dsh_); }
    // the current slot's pending rows -> its state (stream-ordered; no-op when none / off)
    void dn_flush_cur(cudaStream_t st);
    size_t dn_slot_floats_ = 0;
    // [q27-snapasync] side stream, events (ev0: rings staged; ev: copy done), staged conv rings of every delta-net layer
    cudaStream_t snap_st_ = nullptr;
    cudaEvent_t snap_ev0_ = nullptr, snap_ev_ = nullptr;
    bf16* snap_hist_ = nullptr;
    bool snap_pend_ = false;      // the stream has not joined the copy yet
    bool snap_host_ = false;      // the host has not waited for the copy yet
    bool snap_in_grace_ = false;  // inside the one call allowed beside the copy
    int snap_slot_ = -1;
    void* snap_dst_ = nullptr;       // copies staged, not issued yet (snap_issue)
    std::vector<float*> snap_S_;     // their sources: S[cur] of every delta-net layer
    bf16 *mtp_in_ = nullptr, *mtp_h_ = nullptr;
    float* mtp_resid_ = nullptr;
    bf16* final_norm_ = nullptr;
    Lin lm_head_;
    Lin draft_head_;  // lm_head used for MTP drafts (INT4 by default)
    // [q27-head4r] QE_HEAD4R=R (default 16; 0: INT8 head): greedy verify head = INT4 screen (lm_head4_) + exact bf16 rescore of the top-R
    // per row (rows in mapped pinned host memory h4_host_); sampling / logprobs / drafts keep their heads
    int h4r_ = 0;
    W4 lm_head4_{};
    bf16* h4_host_ = nullptr;
    H4Ws h4ws_{};
    // head4: the INT4 screen, the masks, the exact top-R of every row in h4ws_ (R = h4_R_: kH4MaxR when a row is in `full`
    // or logprobs are on, else h4r_), the logprobs copy. Callers pick the first h4r_ (greedy: the same pick whatever R,
    // review M1) or take the sampling candidates (h4_topk)
    void head4(const bf16* x, int m, unsigned long long full);
    int h4_R_ = 0;
    unsigned long long h4_full_ = 0;  // forward_batch: the sampled rows (rescored in full, review M6)
    bool h4_topk_ = false;            // forward_batch: head() also writes the sampling candidates (topk_)
    int* draft_map_ = nullptr;  // device: draft row -> token id (pruned vocabulary)
    bf16* mkv_h_ = nullptr;     // [q27-mtpkv-defer] ring rows: verify hidden (kMkvCap x hidden)
    int* mkv_tok_ = nullptr;    // ring rows: the target token of each row
    int* mkv_ctr_ = nullptr;    // [0] rows, [1] position of row 0, [2] rows at the start of the last step (undo), [3] error
    int draft_v_ = 0;
    const bf16* embed_ = nullptr;
    float* inv_freq_ = nullptr;
    int* rope3_ = nullptr;  // [2 + 3 * kChunk]: multimodal chunk positions (AttnShape::rpos3)

    // activations
    float *resid_ = nullptr, *proj_ = nullptr, *partial_ = nullptr, *ab_ = nullptr;
    float *conv_out_ = nullptr, *dno_ = nullptr, *attn_work_ = nullptr;
    float *dn_qk_ = nullptr, *dn_gb_ = nullptr;
    float* pattn_work_ = nullptr;  // prefill attention split-K partials
    uint2* pattn_ksc_ = nullptr;   // prefill attention: per-key int8 K scales ([nkv][ash_.ksc_ld]: kPattnKscRows, size_ctx)
    float* pattn_kmu_ = nullptr;   // prefill attention: per-channel K sums ([nkv][256], K smoothing)
    PattnScratch pscr_;            // prefill attention: persistent windowed kernel scratch (in idle delta-net buffers)
    // per delta-net layer inputs kept by a verification pass for dn_replay
    std::vector<float*> spec_cv_, spec_qk_, spec_gb_;
    int* trim_acc_ = nullptr;  // accepted count of trim_slot's replay
    size_t pattn_work_floats_ = 0;
    float *pairs_ = nullptr, *pairs_all_ = nullptr;
    bf16 *xn_ = nullptr, *act_ = nullptr, *qbuf_ = nullptr;
    // fp16-accumulate GEMV (QE_GEMV_H16, gemv_h16.cuh): XH copies of the decode GEMV inputs, written by
    // the producers (xh_xn_: norm outputs, stride H; xh_act_: attention / DeltaNet / GLU outputs, stride
    // act_w; xh_tmp_: fallback packing of inputs without an XH producer)
    bool h16_ = false;
    __half *xh_xn_ = nullptr, *xh_act_ = nullptr, *xh_tmp_ = nullptr;
    int xh_act_ld_ = 0;
    struct Dfl;
    Dfl* dfl_ = nullptr;
    void dfl_tap_layer(int i, int m, int r0);
    bool dfl_is_tap(int i) const;  // layer i is one of the loaded drafter's tap layers (drafter.cpp)
    bool dfl_tapped_ = false;
    // INT4 matmul of a decode input: the fp16-accumulate kernel on the XH copy (packed here when xh is
    // null) when enabled and m fits, else the bf16/fp32 path
    bf16* xn_bf16(bf16* xn, int m, const W4* next);
    static int dec_gemm_min() {
        static const int v = env_int("QE_DEC_GEMM", 33);
        return v;
    }
    // [q27-rows] QE_DEC_D8 = R (default 17, 0: off): batched decode passes of >= R rows run the W4A8 decode GEMM
    // (gemm_d8.cu) where the shape allows; the small N = 5120 / K <= 6144 matrices (o, DeltaNet out) keep the H16 GEMV
    // up to 32 rows (faster there)
    static int dec_d8_min() {
        static const int v = env_int("QE_DEC_D8", 17);
        return v;
    }
    // the batched pass runs an A8 GEMM (bf16 inputs needed: the norms write xn_ in bf16 besides the XH copy)
    bool dec_gemm_rows(int m) const {
        if (rows_cap_ <= kMaxGemvW4Tokens) return false;
        return (dec_gemm_min() > 0 && m >= dec_gemm_min()) || (dec_d8_min() > 0 && m >= dec_d8_min());
    }
    // [q27-tp3s] up to 32 rows the H16 GEMV beats d8 on (a) N <= hidden, K <= 6144 (o, DeltaNet out, down shards of 3
    // cards) and (b) matrices of fewer than 1200 d8 units of 256 rows x 128 k (3-card DeltaNet in 5632 x 5120: 22-24 vs 34 us
    // at 17-24 rows; qkv 7168 x 5120 of 2 and 3 cards: 31-35 vs 39-41 us at 17-32 rows); 8192 x 5120 (1280 units) is level
    static bool d8_h16_small(int n, int k, int hidden) { return (n <= hidden && k <= 6144) || (n / 256) * (k / 128) < 1200; }
    bool dec_gemm_warm_ = false;
    void dec_gemm_warm(int M);
    void mm4(const W4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st,
             const __half* xh = nullptr, int ldxh = 0, __half* yh = nullptr, int ldyh = 0) {
        // QE_DEC_GEMM = R (default 33, 0: off): batched decode passes of >= R rows run the prefill GEMM (W4A8
        // when QE_PREFILL_INT8 covers the class) instead of the H16 GEMV
        if (dec_gemm_rows(m)) {
            // [review H1] x written by a d8 GLU (bf16 act only): the caller's XH copy is stale for it
            if (gemm_d8_take_glu(x)) xh = nullptr;
            // matrices of N <= hidden and K <= 6144 (o, DeltaNet out; down on 3-card shards) are faster on the H16 GEMV
            // up to 32 rows (1 card o 26.6 vs 38.8 us at 32 rows); it applies to the d8 choice only (review L4)
            const bool d8 = dec_d8_min() > 0;
            const bool h16_small = d8 && h16_ && m <= kMaxGemvW4Tokens && d8_h16_small(w.n, w.k, c_.hidden);
            if (d8 && m >= dec_d8_min() && !h16_small && gemm_d8_ok(w, m)) {
                gemm_d8(w, x, ldx, y, ldy, m, st);
                return;
            }
            gemm_d8_drop();
            if (dec_gemm_min() > 0 && m >= dec_gemm_min() && !h16_small) {
                gemm_w4(w, x, ldx, y, ldy, m, st);
                return;
            }
        }
        if (h16_ && m <= rows_cap_) {
            if (!xh) {
                xh_pack(x, ldx, w.k, m, xh_tmp_, w.k, st);
                xh = xh_tmp_;
                ldxh = w.k;
            }
            gemv_w4h(w, xh, ldxh, y, ldy, m, st, yh, ldyh);
        } else {
            matmul(w, x, ldx, y, ldy, m, st);
        }
    }
    void mm4(const Lin& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st,
             const __half* xh = nullptr, int ldxh = 0, __half* yh = nullptr, int ldyh = 0) {
        if (w.is4) mm4(w.q, x, ldx, y, ldy, m, st, xh, ldxh, yh, ldyh);
        else matmul(w, x, ldx, y, ldy, m, st);
    }
    int proj_ld_ = 0;
    int ll_idx_ = 0;      // LL collective counter within the current launch unit
    bool use_ll_ = true;
    int next_ll(int m) { return use_ll_ && m <= rows_cap_ ? ll_idx_++ : -1; }
    // decode-path row limit: 32 (kMaxGemvW4Tokens) for prompt chunks / single-sequence passes, as before the
    // wide batched steps; kMaxBatchRows inside forward_batch / mtp_batch (RowsCap guard)
    int rows_cap_ = kMaxGemvW4Tokens;
    struct RowsCap {
        int& r;
        int old;
        RowsCap(int& r_, int v) : r(r_), old(r_) { r = v; }
        ~RowsCap() { r = old; }
    };
    GraphCache<std::tuple<int, bool, int, int>> graphs_;      // (m, logits, mode, slot)
    std::set<std::tuple<int, bool, int, int>> eager_seen_;    // short prefill passes run without a graph once
    GraphCache<std::tuple<int, int, int, int>> spec_graphs_;  // (kv, kd, mode, slot)
    GraphCache<std::string> batch_graphs_;
    // a new batched-step graph of the same sequences / modes as a cached one (other draft or lookup rows) updates that
    // graph in place (cudaGraphExecUpdate) instead of a new instantiation when the topology matches
    cudaGraphExec_t blaunch_[2] = {nullptr, nullptr};  // the last two launched (maybe in flight): never updated
    bool batch_update(const std::string& key, cudaGraph_t g, cudaGraphExec_t* out);
    long long bupd_ok_ = 0, bupd_fail_ = 0;
    bool instantiate(cudaGraphExec_t* ge, cudaGraph_t g);
    static constexpr size_t kGraphReservePiece = (size_t)16 << 20;
    static constexpr int kGraphCoolSteps = 64;   // steps without a capture after a graph found no memory
    std::vector<void*> graph_reserve_;           // VRAM kept for graphs, given up in pieces (instantiate)
    int graph_cool_ = 0;
    std::vector<void*> allocs_;  // everything from dalloc, freed by the destructor
    int *bout_ = nullptr, *bmout_ = nullptr;  // per-row argmax of a batched step / its MTP pass
    void forward_batch(const std::vector<int>& slots, const std::vector<int>& r0, const std::vector<int>& ms);
    void mtp_batch(const std::vector<int>& slots, const std::vector<int>& r0, const std::vector<int>& ms,
                   const std::vector<const bf16*>& hsrc, bool kv_only = false);
    SampleParams* sp_ = nullptr;
    float *topk_ = nullptr, *topk_all_ = nullptr;
};
