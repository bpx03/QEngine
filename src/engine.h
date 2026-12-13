#pragma once
#include "archive_order.h"
#include "gpu_others.h"
#include <mutex>
#include "host_mem.h"
#include "host_pressure.h"
#include <atomic>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "model.h"
#include "steer.h"

// One persistent host thread per GPU; run() executes a job on all of them concurrently.
class GpuPool {
public:
    explicit GpuPool(const std::vector<int>& devices);
    ~GpuPool();
    void run(const std::function<void(int rank)>& job);

private:
    void loop(int rank);
    std::vector<int> devices_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::function<void(int)> job_;
    unsigned long gen_ = 0;
    int pending_ = 0;
    unsigned busy_ = 0;  // ranks still running the current job (diagnostics of a stuck run())
    bool stop_ = false;
};

class Engine {
public:
    Engine(const std::string& model_dir, const std::vector<int>& devices, int max_t,
           const std::vector<double>& split_weights);
    ~Engine();

    // Forget all cached prefixes (every slot's KV contents and all snapshots).
    void reset();
    // QE_DECODE_COMM=auto: time real decode steps on P2P stores vs host memory, keep the faster path per mode (qe_create)
    void decode_calibrate();
    // [q27-perf] start-up: waits until the archive pinner is done, held (host room / pressure) or backing off after a slow
    // registration, at most QE_ARCHIVE_WAIT_S (30; 0: no wait). Its registrations go only into 20 ms gaps without a GPU job
    // (drv_gate.h), and a decode step's own GPU time is such a gap (a job returns once its launches are queued): pinning
    // that ran on into serving made one slab registration (4 GB, ~125 ms) hold a decode step (s150 step 3 code -13 %).
    // Pinning left after the wait (hold, back-off, cap) goes only into gaps between the server's calls (capi.cpp
    // QE_STEP_CALL): under steady load new archives use pageable memory until the engine idles
    void archive_wait();
    // Build the speculative-step CUDA graphs of the first slot for every draft count / sampling
    // mode up front (each takes tens of ms to capture on first use otherwise). Returns seconds.
    // modes: bit 0 greedy, bit 1 sampling
    double warmup(int modes);
    // Feed prompt tokens; returns the greedy next token.
    int prefill(const int* ids, int n);
    // Feed one token (the previously generated one); returns the greedy next token.
    int decode(int tok);
    // Speculative decoding (MTP) with k drafts per step. start() prefills the prompt, fills the
    // MTP cache and returns the first generated token; each spec_step() returns 1..k+1 tokens.
    // affinity: caller's conversation key (e.g. hash of the system prompt); requests with the
    // same key prefer the slot that served it before (0 = none).
    // hint: extra snapshot position (e.g. end of the system prompt) so other conversations
    // sharing that prefix can resume from it; 0 = none.
    int start(const int* ids, int n, int k, unsigned long long affinity = 0, int hint = 0);
    // Multimodal prompt: ids >= kImgToken are image rows (content-derived ids, used only for
    // prefix matching); img holds the vision encoder output of all of them in prompt order
    // ([img_rows][hidden] bf16), rope3 the (t, h, w) RoPE position of every prompt row and
    // delta the shift of the positions that follow the prompt (Qwen M-RoPE).
    int start_mm(const int* ids, int n, int k, unsigned long long affinity, int hint, const bf16* img,
                 int img_rows, const int* rope3, int delta);
    // start_mm in steps (other sequences may decode between prefill_more calls): the slot or -1,
    // then prefill_more until it returns true, then start_finish returns the first token
    int start_begin(const int* ids, int n, int k, unsigned long long affinity, int hint,
                    const bf16* img, int img_rows, const int* rope3, int delta);
    bool prefill_more(int budget);  // of the newest prefill
    int start_finish();
    // Several prompts may be in flight (up to kMaxPrefills: the server runs a short prefill
    // between the chunks of a long one): chunks / first token of a given slot's prompt
    bool prefill_more_slot(int slot, int budget);
    int start_finish_slot(int slot);
    bool prefill_active() const { return !pfs_.empty(); }
    // rows of the slot's prompt prefilled so far, -1 if no prefill of it is in flight
    int prefill_pos(int slot) const { const PrefillState* p = pf_of(slot); return p ? p->i : -1; }
    int num_prefills() const { return pfs_.size(); }
    // false while another sequence's prefill is interleaved with decode steps: a step queued
    // ahead would be undone before the next prefill chunk (losing its MTP drafts)
    void set_lookahead(bool on) { lookahead_ = on; }
    int spec_step(int* out);
    // draft statistics of a slot since its creation: {steps, MTP drafted, MTP accepted, lookup drafted, lookup accepted}
    void draft_stats(int slot, long long* out) const {
        const Seq& q = seqs_.at(slot);
        for (int i = 0; i < 5; i++) out[i] = q.ds[i];
    }
    // End generation: waits for the step queued ahead and undoes it.
    void finish();
    // Concurrent sequences. start() marks its slot active (other starts avoid it) until
    // release(). step_batch() advances the given active slots by one speculative step together
    // (shared weight reads); out[i*64 ..] receives cnt[i] tokens of slot slots[i]. Single-
    // sequence spec_step() still works on the slot of the last start() / use().
    void release(int slot);
    void prefill_cancel(int slot);  // [srv-disconnect] the slot's prompt in flight is released next and keeps its rows done
    void step_batch(const int* slots, int n, int* out, int* cnt);
    // make slot the current single sequence again (for spec_step)
    void resume(int slot);
    bool active(int slot) const { return seqs_.at(slot).active; }
    // false (default): every start() releases all slots (one sequence at a time)
    void set_concurrent(bool on) {
        finish();
        for (auto& q : seqs_) q.active = false;
        concurrent_ = on;
    }
    bool has_mtp() const { return mtp_st_ != nullptr; }
    // Grammar-constrained decoding (structured output) with speculative steps.
    // mask_buffer(slot): pinned host bitmasks [kMaxSpecK + 1][(vocab + 31) / 32] uint32 (bit t =
    // token t allowed); spec_io(slot): pinned int[32]: [0] = drafts the model made for the next
    // step, [1..] those drafts (written by start_finish / every step of the slot); [16] = drafts
    // to verify next step, [17..] those tokens (written by the caller, e.g. the grammar-valid
    // prefix of the model's drafts or tokens the grammar forces). Before every step the caller
    // fills [16..] and masks 0..n (mask j: allowed tokens after the pending token and drafts
    // 1..j; mask 0 also serves the prompt's last chunk). constrain(slot, true) (after
    // start_begin, before the prompt's last chunk) turns this on. A constrained sequence is never
    // queued ahead; drafts and masks are copied to the GPUs right before each launch.
    // release() / the next start_begin end it.
    unsigned* mask_buffer(int slot);
    int* spec_io(int slot);
    void constrain(int slot, bool on);
    bool constrained(int slot) const { return seqs_.at(slot).constrained; }
    // [tool-choice-ban] static token ban of a slot (tool_choice none: <tool_call>): ids[0, n) never chosen by the target
    // head (greedy argmax, sampling, draft acceptance) in the slot's normal decode path; the slot keeps batching,
    // run-ahead and its drafts. n = 0 clears it; the next start_begin and release clear it too. Call after start_begin.
    void ban(int slot, const int* ids, int n);
    // logprobs: a constrained slot (constrain first; ends with it) keeps the target head's raw logits of its steps and its
    // prompt end, before the mask. logits_read: row of the last step in token order; false: bad row
    void logits_capture(int slot, bool on);
    bool logits_read(int slot, int row, float* out);
    // temperature <= 0 selects greedy decoding
    // presence / frequency penalty of the current slot (after set_sampling, which turns it off): its counts
    // restart with the distinct seed tokens, then follow the reply. set_no_lookup: no lookup drafts for the slot's
    // reply (reset by its next start)
    void set_penalty(float presence, float frequency, const int* seed, int n);
    void set_no_lookup(int slot, bool off);
    void set_sampling(float temperature, float top_p, int top_k, float min_p,
                      unsigned long long seed);
    // Debug: run n <= 8 tokens from position 0 and dump residuals [layers][n][hidden].
    void debug_hidden(const int* ids, int n, float* out);
    // MTP training data: the next start() copies every prompt row's final normed hidden state
    // (bf16, [n][hidden]) to host memory `out` (nullptr: off)
    void set_dump_hidden(uint16_t* out) { for (auto& w : workers_) w->dump_hidden = out; }
    // Full logits of the last forward ([m][vocab]).
    void logits(float* out, int m);
    // Activation steering (QE_STEER / QE_STEER_DIR / QE_STEER_DEFAULT, src/steer.h; vectors loaded at construction):
    // the next start's vector (index in steer_info()'s list, -1 off, -2 the server default with its defaults at scale
    // 1), scale (multiplies the mode's sidecar scale), mode (-1 the vector's default, 0 add, 1 project) and layers
    // (lo, hi = -1, -1: the mode's default range; else inside the vector's file layers). Sticky until the next call.
    // A conversation keeps the key it was computed with: prefix reuse, checkpoints, the archive and shared prefixes
    // never mix KV of different (vector, mode, layers, scale). Returns 0, or -1 for a bad value (nothing changed).
    int set_steering(int vec, float scale, int mode, int lo, int hi);
    const char* steer_info() const { return steer_json_.c_str(); }
    // Activation capture (steering/make_vector.py): prefill ids[0, n) unsteered from position 0 in a slot (no prefix
    // reuse) and write out[layers][hidden] = the mean over positions [r0, n) of every layer output's residual (the
    // point the vectors act on). Returns 0, or -1 (prompts in flight / no room).
    int capture(const int* ids, int n, int r0, float* out);

    const Config& config() const { return cfg_; }
    int pos() const { return seqs_[cur_].pos; }

    // prompt-cache statistics of the last start(): tokens reused, slot used
    int last_reused() const { return last_reused_; }
    int last_copied() const { return last_copied_; }
    bool last_from_archive() const { return last_from_archive_; }
    int num_archives() const { return archives_.size(); }
    int num_disk_archives() const;
    // Archive every live slot (and wait for the disk writes): before shutdown / when idle.
    void persist();
    // Archive idle conversations to host memory piece by piece (about `budget` bytes per GPU
    // per call), so that evicting them later costs nothing on the request path: the server
    // calls it when nothing runs. true when nothing is left to archive.
    bool archive_more(size_t budget);
    int last_slot() const { return cur_; }
    int num_slots() const { return seqs_.size(); }
    int slot_capacity(int i) const { return seqs_.at(i).max_t; }
    int max_context() const { return max_ctx_; }
    size_t pool_tokens() const { return pool_tokens_; }
    // VRAM taken by other processes while serving: every QE_VRAM_CHECK_MS at a step's start the cards' free memory;
    // below QE_VRAM_LOW_MB the KV pool shrinks (idle conversations archived, regions compacted, the chunks past the new
    // ceiling released) until QE_VRAM_TARGET_MB is free; it grows back to its start size once the memory is free again
    void vram_tick();
    bool pool_shrink(size_t ceil_tokens);
    bool pool_regrow(size_t max_add_bytes);
    // [dyn-slots-r5] dynamic slots ( round 5): with lazy slot state (QE_SLOT_LAZY, VMM pool)
    // only slot 0's recurrent state is allocated at load; another slot's state is backed on its first use from the pool's top
    // (the pool's ceiling drops by its bytes on every card) and given back when the pool needs room and the slot holds
    // nothing. slot_counters: the layout of the Qwen4 / Flash-Next library (server/engine.py pool_info)
    int slot_counters(long long* out, int n) const;
    // a new sequence of n tokens can start now: a free slot, and the pool holds it next to the
    // running ones (each counted with 16K of room to grow; idle ones can be evicted)
    bool can_admit(int n);  // (a pool shrunk under VRAM pressure grows back first when the request needs it)
    // make room for a new n-token sequence: pause decoding sequences in the pool's own order (the most
    // recently admitted first, as room_or_pause; never a prompt being prefilled), only as many as needed
    // and only when that makes it fit (paused conversations count as out: they resume when room frees).
    // true: the start fits now. `prio` is ignored (user decision 2026-11-12: no priority; the C API keeps it).
    bool pause_for(int n, int prio);
    // Scheduling value of a slot's conversation (0 = finished subagent, 1 = normal, 2 = the main
    // thread): logs and slot_info only; no eviction, archive, pin, snapshot or pause order reads it
    // (user decision 2026-11-12: every conversation alike).
    void set_prio(int slot, int prio) { seqs_.at(slot).prio = prio; }
    // the reply may emit at most `tokens` more tokens (max_tokens): steps verify only the drafts
    // that fit, so the slot ends exactly at the returned reply and the next turn resumes from its
    // live end (cleared by release / the next prompt)
    void watch_stops(int slot, bool on) { seqs_.at(slot).want_drafts = on; }
    void set_no_ahead(int slot, bool on) { seqs_.at(slot).no_ahead = on; }
    int drafts(int slot, int* out) const {
        const auto& d = seqs_.at(slot).drafts;
        std::copy(d.begin(), d.end(), out);
        return (int)d.size();
    }
    // end the slot's tokens at position pos (a reply cut where its stop sequence starts): within
    // the last step if nothing ran since (else false, the slot is unchanged)
    bool trim(int slot, int pos);
    void set_limit(int slot, int tokens) {
        Seq& q = seqs_.at(slot);
        q.end = tokens >= 0 ? q.pos + tokens : 0;
        if (q.rlim == 0) q.rlim = q.end > 0 ? q.end : -1;
    }
    // [q27-park-c] Park a decoding sequence beyond the seats: its KV rows and recurrent state go to a held host archive (the
    // pause path's copy, without checkpoint states), its sampling / penalty state and host fields to a record, and the
    // slot is released (its content stays as an idle conversation until another prompt needs the slot). Returns a handle
    // (>= 0), -1 when it cannot park (prompt in flight, paused, grammar / token ban / steering / LSA, no archive room).
    int park(int slot);
    // Resume a parked sequence into any free slot (its own one without a copy while that still holds its rows): the state
    // and the pending token exactly as they were, no prefill, so the reply goes on bit-identical. Returns the slot, -1 when
    // no slot / room / prefill place is free now (retry later), -2 for an unknown handle. *extra: -1; a token only in
    // the fallback where the held state was not usable (then the token's row was prefilled: the next token, not exact).
    int unpark(int h, int k, int* extra);
    void park_drop(int h);  // a parked request ended (client gone): its archive is no longer held
    int num_parked() const { return (int)parked_.size(); }
    // Prompt tokens that a start() of this prompt would resume from (live slot, snapshot,
    // archive or pinned prefix), without side effects: the scheduler's prefill-cost estimate.
    int probe_cached(const int* ids, int n) const;
    int num_pinned() const;
    // monitoring (host-side state; call from the engine's thread): slot i -> {offset, capacity,
    // cached tokens, active, last use}; archives -> {in RAM, RAM bytes, on disk, disk bytes};
    // pool events -> {regions grown, regions moved, conversations evicted, active ones paused
    // (preempted), resumed, paused now}
    void slot_info(int i, long long* out) const;
    void archive_info(double* out) const;
    void pool_counters(long long* out) const {
        out[0] = n_grow_; out[1] = n_move_; out[2] = n_evict_; out[3] = n_pause_; out[4] = n_unpause_;
        out[5] = (long long)paused_.size();
    }

private:
    void step(const int* ids, int m, bool want_logits);
    // steering (set_steering): the loaded vectors, the server default, the next start's selection and its key
    // (vector | mode | lo | hi | scale bits, -1 off); every cached state carries the key it was computed with (sk)
    std::vector<qsteer::SteerSpec> steer_;
    int steer_def_ = -1, steer_vec_ = -1, steer_mode_ = 0, steer_lo_ = 0, steer_hi_ = -1;
    float steer_scale_ = 1.f;
    std::string steer_json_ = "{\"default\": null, \"vectors\": []}";
    long long steer_key() const;
    static void steer_unkey(long long k, int& vec, int& mode, int& lo, int& hi, float& scale);
    void steer_slot(int slot);   // the slot's device steering follows its conversation's key (Seq::sk)
    bool no_reuse_ = false;      // capture(): the next start computes the prompt from position 0
    void reset_slot();  // the current slot starts from position 0
    void plan_slots(int main_cap);
    // KV pool (see plan_slots)
    size_t pool_tokens_ = 0;
    size_t pool_tokens0_ = 0;  // the start size (vram_tick grows back to it)
    // [dyn-slots-r5] lazy slot state (see slot_counters)
    bool lazy_slots_ = false;
    size_t pool_start_tokens_ = 0;           // the pool at start (one slot backed): the budget the slots trade with
    std::vector<size_t> pool_start_end_;     // per card: the pool's mapped bytes at start
    long long n_dgrow_ = 0, n_dreuse_ = 0, n_dfree_ = 0, n_dqueue_ = 0, n_dshrink_ = 0, n_dmap_refused_ = 0;
    long long n_dmaps_ = 0, dmap_us_ = 0, dmap_max_us_ = 0, dmap_pool_mb_ = 0;
    int dpeak_ = 1;
    bool pick_own_ = false;                  // pick_slot took the conversation's own slot (live state / snapshot / affinity)
    const char* shrink_why_ = nullptr;       // pool_shrink's log reason (null: VRAM pressure)
    double dmap_refused_log_t_ = -1e18;
    size_t ceiling_for(int nb) const;        // the pool's ceiling with nb slots backed (lazy), else pool_tokens0_
    int slots_backed() const;
    bool back_slot(int s, const char* why);  // false: the pool cannot give the room or no card memory (nothing changed)
    bool give_back(int keep);                // empty slots' state back to the pool (not keep); true when the pool grew
    int dyn_pick(int n, int k);              // the slot rule for a conversation that reuses nothing of its own (-1: 2.0's order)
    bool lazy_slots_want(int nslots) const;  // [dyn-slots-r45fix] (review M2) the lazy-slot decision (plan_slots and dfl_init)
    size_t reserve_min_ = (size_t)1.5e9;  // the smallest card reserve (vram_tick's marks scale with it)
    double vlast_ = 0, vhigh_since_ = 0;
    std::vector<qe_gpu_others::Watch> vwatch_;  // other processes' VRAM per card (gpu_others.h)
    unsigned long long n_room_ = 0;             // pool regrows (a paused slot retries after one, like after a release)
    double vregrow_t_ = 0;                      // the last regrow, and the others' largest growth then (hysteresis)
    long long vregrow_og_ = 0, vog_last_ = 0;    // (vog_last_: the others' largest growth at the last tick)
    std::vector<size_t> vfree0_;                // per card: free memory at the full pool (the way back's floor, N-M4)
    std::vector<size_t> vfree0p_;               // (the previous 300 s window's minimum, per card)
    std::vector<double> vfree0t_;               // (start of each card's window)
    size_t total_for(int s, int need) const;    // the pool total that gives slot s room for need positions
    void vram_marks(size_t* low, size_t* target) const;
    double vback_ = 0, vback_step_ = 0.2;       // shrink backoff after a try that freed nothing (review M3)
    bool vram_adapt_ = true;                    // QE_VRAM_ADAPT (0: the plain pool and none of the VRAM-pressure paths)
    std::vector<size_t> scratch_freed_;         // load scratch given back per card (the KV split choice ignores it)
    bool pool_regrow_now(size_t need_tokens);   // up to need_tokens more pool, as far as the free memory allows now
    bool move_prefix(size_t i, size_t noff);    // a shared prefix region moved down (pool_shrink)
    size_t emergency_release(int r, size_t need);  // the pool chunks past every region on card r (worker OOM hooks)
    std::mutex vemerg_mu_;
    // kv-pos-split: pool tokens every region takes beyond its rows (Worker::region_slack, max over
    // the cards; 0 without a split): a region of r rows occupies r + slack_ pool tokens
    size_t slack_ = 0;
    size_t units(size_t rows) const { return rows ? rows + slack_ : 0; }
    KvSplit kvs_;
    bool kvs_auto_ = false;  // shares chosen in plan_slots from the free memory after the weights
    long long n_grow_ = 0, n_move_ = 0, n_evict_ = 0, n_pause_ = 0, n_unpause_ = 0, n_release_ = 0;
    long long n_park_ = 0, n_unpark_ = 0;  // [q27-park-c]
    int max_ctx_ = 0;
    bool yarn_auto_ = false;  // the YaRN factor came from --max-ctx (plan_slots may lower it to the pool's reach)
    int round_cap(int need) const;
    int min_cap(int need) const;
    size_t free_after(int s) const;
    void place(int s, size_t off, int cap);
    int held_rows(int s) const;
    void compact();
    void pack_up_above(int s);
    bool place_in_gap(int s, int want);
    bool try_grow(int s, int want);
    // ensure_cap modes: SQUEEZE as a last resort lets s grow by less than min_cap (active slots
    // give back their floor too); FLOOR never; FREE takes only free room and idle conversations
    // (no active slot is trimmed: resuming a paused one must not start a pause / resume cycle)
    struct KvArchive;
    enum Room { SQUEEZE, FLOOR, FREE };
    bool ensure_cap(int s, int need, const std::vector<int>& protect = {}, Room mode = SQUEEZE);
    // decode steps: ensure_cap, else pause (preempt) active conversations - the most recently
    // admitted first, every conversation alike - until s fits; false: no room (s itself may
    // be the one paused: Seq::paused)
    bool room_or_pause(int s, int need);
    bool pause_slot(int v);
    bool unpause_slot(int v);
    // a paused slot: active for its caller (its steps return no tokens), its region freed; the KV
    // of [0, pos) and the delta-net state at pos wait in a held archive, restored when room frees
    struct Paused { KvArchive* arch; int pos; std::vector<int> seq; long long seen; unsigned long long at; };
    std::map<int, Paused> paused_;
    struct ParkRec {
        KvArchive* arch = nullptr;
        const KvArchive* pre = nullptr;  // its shared prefix's pinned host copy (split > 0): held too (review M2)
        std::vector<int> seq;          // tokens [0, pos)
        int pos = 0, pending = 0, last_tok = 0, plen = 0, hint = 0, end = 0, rlim = 0, prio = 1;
        unsigned long long affinity = 0;
        bool pen = false, no_lookup = false, want_drafts = false, no_ahead = false;
        std::vector<std::vector<char>> dev;  // per GPU: the slot's sampling parameters + penalty state (Worker::slot_small_*)
        // the next step's input as parking found it (review M1: a resume verifies the same drafts, so a sampled reply
        // draws the same numbers): k_avail drafts after the pending token, per GPU; k_avail < 0: none saved (resync)
        int k_avail = -1;
        bool k_blk = false;
        std::vector<std::vector<int>> spec;
        int pf_slot = -1;  // the held state did not serve: the slot whose rest is prefilled piece by piece (unpark -4)
    };
    std::map<int, ParkRec> parked_;
    int park_next_ = 0;
    bool resume_mode_ = false;  // start_begin for unpark: no prompt-end snapshot, no block-drafter binding
    bool arch_nosubs_ = false;  // archive_slot for park: the end state only
    void use_slot(int i);
    int pick_slot(const int* ids, int n, int k, unsigned long long affinity);
    struct KvArchive;  // defined below
    struct Snapshot {
        int slot = 0, pos = 0;
        std::vector<int> toks;      // tokens [0, pos) the state was computed from
        std::vector<void*> bufs;    // one pinned host buffer per GPU
        unsigned long long used = 0;
        int kind = 0;               // 0 checkpoint (every 8K / divergence), 1 prompt end (own quota: snap_policy.h)
        long long sk = -1;          // steering key it was computed with (set_steering)
    };
    // Host-side mirror of one sequence slot.
    struct Seq {
        int max_t = 0;              // KV capacity: region of the pool at token offset off
        size_t off = 0;
        std::vector<int> seq;       // tokens whose effect is in the caches: positions [0, pos)
        int pos = 0, pending = -1, last_tok = 0;
        unsigned long long used = 0, affinity = 0;
        int k_avail = 0;            // drafts in the slot's device tokens for its next step
        bool k_blk = false;         // [q27-bdfl] those drafts came from the DFlash2 block drafter
        bool active = false;        // in use by a generating request
        bool stale = false;         // device token/position invalid (queued step undone)
        int prio = 1;               // scheduling value (set_prio): logs and slot_info only, no order reads it
        int hint = 0;               // end of the system part in its last prompt (0: none), archive_subs keeps a state there
        int plen = 0;               // length of its last prompt (start_begin): rows past it are that prompt's reply
        bool constrained = false;   // grammar mask on (constrain)
        bool banned = false;        // [tool-choice-ban] static token ban on (ban)
        int end = 0;                // > 0: last position the reply may reach (set_limit)
        int rlim = 0;               // > 0: the first set_limit after the start (the request's own limit; later calls may be
                                    // temporary step caps, e.g. the thinking budget's): admission headroom reads this one
        // stop sequences (watch_stops): the drafts of the next step for the caller, no step queued
        // ahead while a stop may start in the step in flight (set_no_ahead), and the undo of the
        // last step so the reply can end where its stop starts (trim)
        bool want_drafts = false, no_ahead = false;
        bool pen = false;           // presence / frequency penalty on (set_penalty): host-known tokens to its counts
        bool no_lookup = false;     // lookup drafts off for this reply (set_no_lookup: the server's loop guard)
        std::vector<int> drafts;
        int rb_pos = 0, rb_rows = 0;   // last step: position before it, rows it committed
        long long rb_epoch = -1;       // launch epoch after it (-1: a step of the slot queued after it)
        long long launches = 0, rb_launch = -1;  // the slot's own step launches (batched: stash per slot)
        bool rb_batched = false;
        bool full = false;          // no room to grow (step_batch): ends with its end token until released
        bool paused = false;        // preempted for room (paused_): its steps return no tokens until resumed
        bool waiting = false;       // (step_batch) no room under VRAM pressure and no archive room: no tokens this step
        bool vwait = false;         // paused / waiting because of VRAM pressure (slot_info: 2), until it steps again
        double vtry = 0;            // the last pause attempt under VRAM pressure (one per second, review N-L1)
        long long admit = 0;        // admission order (start_begin): the most recent is paused first
        // shared prefix (stage 4): keys [0, split) are read from the prefix region pres_[pre];
        // the own region holds keys [split, max_t) (max_t stays the logical capacity)
        int split = 0, pre = -1;
        long long sk = -1;          // steering key of its KV / state (set_steering): never served to another key
        // draft statistics (draft_stats): steps, MTP drafted / accepted, lookup drafted / accepted
        long long ds[5] = {0, 0, 0, 0, 0};
        int turns = 0;              // [dyn-slots-r5] requests of its conversation (2+: it came back: warm while idle briefly)
        double last_s = 0;          // last start / release, mono_s() (the archive's LRU order)
        void count_step(bool lookup, int drafted, int emitted) {
            const int acc = emitted > 1 ? emitted - 1 : 0;
            ds[0]++;
            ds[lookup ? 3 : 1] += drafted > acc ? drafted : acc;
            ds[lookup ? 4 : 2] += acc;
        }
    };
    // Shared prefix regions: the KV rows [0, n) of a pinned prefix once in the pool, read by every
    // slot attached to it (Seq::pre); the delta-net state comes from the pinned archive. Placed
    // in the topmost gap (compaction packs conversations from the bottom), never moved; an
    // unreferenced one is dropped under pressure and re-materialized from its host copy.
    struct GpuPrefix {
        std::vector<int> toks;
        int n = 0, refs = 0;
        size_t off = 0;
        unsigned long long used = 0;
        long long sk = -1;  // steering key of its rows
    };
    std::vector<GpuPrefix> pres_;
    std::vector<int> lsa_toks_;  // LSA: tokens of the conversation a detached index belongs to
    long long lsa_sk_ = -1;       // ... and their steering key
    bool share_prefix_ = true;  // QE_SHARE_PREFIX (0: prefixes are copied into every slot as before)
    int rows_of(const Seq& q) const { return q.max_t > 0 ? q.max_t - q.split : 0; }
    size_t units_of(const Seq& q) const { return units(rows_of(q)); }
    void used_intervals(std::vector<std::pair<size_t, size_t>>& out) const;
    int find_prefix(const int* ids, int n, long long sk) const;
    int materialize_prefix(const KvArchive& a, const std::vector<int>& protect);
    size_t prefix_room(int n, const std::vector<int>& protect);
    bool drop_lru_prefix();
    void attach(int slot, int pre);
    void detach(int slot);
    bool evict_one(int keep_slot, const std::vector<int>& protect);
    void copy_rows(int dst, int src, int lo, int hi);
    void resync(Seq& q, int slot);
    // batched steps are queued one ahead too while the set of sequences stays the same
    void launch_batch(int buf, bool ahead);  // ahead: queued behind the step in buffer buf ^ 1
    void finish_batch();
    void finish_single();  // (also catches up the deferred MTP KV rows: mkv_catch_up)
    void finish_for(int slot);  // undo only what a change to `slot` invalidates
    bool batch_live(int slot) const;
    std::vector<int> bslots_;
    std::vector<int> bdrop_;  // slots of the queued batched step released meanwhile (undone alone)
    int bkvs_[2][kMaxSegs] = {};
    std::vector<int> bstep_[2];          // slots of the batched step in each buffer (bkvs_ order)
    bool bclamp_[2][kMaxSegs] = {};
    // lookup drafts in batched steps (QE_LKB): per slot the history length the cards hold for sure (-1: unknown,
    // full upload), dirty (an undone step may have appended past it), sticky lookup mode, misses since the last find
    int blkr_[2][kMaxSegs] = {};         // lookup rows of each sequence of the step in each buffer (0: MTP)
    // [q27-bdfl] DFlash2 block drafts in batched steps (QE_DF_BATCH): the drafts each sequence of the step in each buffer
    // made (block: kDflDrafts, else the MTP count)
    int bkdn_[2][kMaxSegs] = {};
    bool bblk_[2][kMaxSegs] = {};        // the sequence's drafts for that step came from the block drafter
    int df_batch_ = 0;                   // QE_DF_BATCH: up to this many sequences in a batched step draft with the block
    std::vector<int> lkb_len_, lkb_miss_;
    std::vector<char> lkb_dirty_, lkb_mode_;
    std::vector<float> lkb_ema_;           // accepted lookup drafts per lookup step (EMA): sizes the slot's rows
    std::vector<int> lkb_cool_;
    std::vector<int*> lkb_pin_;            // pinned upload buffer per slot (lazily allocated)            // steps left before a slot that left lookup mode (low acceptance) may return
    bool lkb_on_ = false;
    // a history token as the cards' lookup sees it: an image row's content id -> <|image_pad|> (never drafted: a
    // draft is embedded, and a content id would index the image table far past its end)
    int lk_tok(int t) const { return t >= kImgToken ? cfg_.image_pad : t; }
    int lkb_rows_ = 32, lkb_hold_ = 2, lkb_min_ = 4;
  public:
    long long lkb_steps_ = 0, lkb_rows_sum_ = 0, lkb_tok_ = 0, lkb_bsteps_ = 0, lkb_slotsteps_ = 0;
    int req_ctx_ = 0;  // the requested context (max_t): the decode cache key (max_ctx_ moves with free VRAM)
  private:
    void lkb_inval(int slot) {
        if (slot < 0 || slot >= (int)lkb_len_.size()) return;
        lkb_len_[slot] = -1;
        lkb_mode_[slot] = 0, lkb_miss_[slot] = 0, lkb_cool_[slot] = 0, lkb_ema_[slot] = 6.f;
    }
    int bcap_ = 0, bbuf_ = 0;
    bool binflight_ = false;
    cudaEvent_t bev_[2] = {nullptr, nullptr};
    bool concurrent_ = false;
    int* batch_host_ = nullptr;     // [2][kMaxBatch][64] pinned
    struct PrefillState {  // a prompt being prefilled (start_begin .. start_finish)
        int slot = 0, n = 0, i = 0, kstart = 0, last_m = 1;
        int pin = 0;                      // position whose state is pinned (pin_prefix), 0 = none
        int end_snap = 0;                 // prompt-end state saved at this position (n - 1), 0 = at n
        int keep_from = -1;               // demote_spent keeps the state at this position (start_begin), -1: none
        bool resume = false;              // an unpark's resume (demote_spent: nothing demoted)
        int tail_from = 0, last_ck = 0;   // tail checkpoints from this position; the last one taken
        std::vector<int> rolling;         // positions of this prefill's periodic / tail checkpoints
        unsigned long long affinity = 0;
        int reused = 0, copied = 0;       // prompt-cache statistics (last_reused() after start_finish)
        bool from_archive = false;
        std::vector<int> ids, dev_ids, rope3, marks;
        int img_base = 0, img_n = 0;      // this prompt's rows in img_table_: [img_base, img_base + img_n)
        bool dfl = false;                 // the reply runs DFlash2 block steps (drafter context from the prompt)
        bool keep = false;                // [srv-disconnect] cancelled by its client (prefill_cancel): the release keeps
                                          // the rows done (a chunk boundary: a valid live end) instead of dropping them
    };
    static constexpr int kMaxPrefills = 2;
    std::vector<PrefillState> pfs_;       // in flight, the newest last
    PrefillState* pf_of(int slot) {
        for (auto& p : pfs_) if (p.slot == slot) return &p;
        return nullptr;
    }
    const PrefillState* pf_of(int slot) const { return const_cast<Engine*>(this)->pf_of(slot); }
    bool lookahead_ = true;
    bf16* img_table_ = nullptr;     // image embedding rows of the prompts being prefilled (mapped; one range per prefill)
    size_t img_cap_ = 0;            // rows
    // [kb-q27-imgtab] grow the table to cap rows (the first keep rows copied): false when the pin fails (nothing changed)
    bool grow_img_table(size_t cap, size_t keep);
    size_t img_range(int img_rows, size_t* keep) const;  // the first gap of img_rows rows the prefills in flight leave
    void take_snapshot(const int* ids, int pos, int kind = 0, int replace = 0);
    void demote_spent(const PrefillState& pf, int pos);  // [q27-snap-demote]
    void snap_host_wait();  // [q27-snapasync] every card's snapshot copy in flight is in its host buffer
    std::vector<Snapshot> snaps_;
    // Pinned prefixes: QE_PREFIX_GB of host memory (default 8) outside the archive LRU
    size_t prefix_budget_ = 0, prefix_used_ = 0;
    size_t emb_bytes_ = 0;      // the pinned embeddings (host-RAM plan)
    std::string host_json_ = "{}";  // the host-RAM plan at boot (host_budget.h; qe_host_mem_info, /api/stats)
    void pin_prefix(int slot, int pos, unsigned long long affinity);
    // longest prefix of ids[0, n) that some archive / pinned prefix can restore (end state or
    // a checkpoint inside it)
    int archive_coverage(const int* ids, int n) const;
    const KvArchive* prefix_host(const KvArchive& a) const;
    // Context archive: a slot's KV of [0, n) + its delta-net state at n (plus the states of
    // checkpoints inside it, e.g. the end of the system prompt) saved before the slot is reused
    // for another conversation and restored instead of recomputing the prompt. Two tiers: host
    // memory (pageable, allocated on demand: pinning gigabytes stalls the driver; LRU within
    // QE_KV_ARCHIVE_GB) and, with QE_DISK_CACHE=<dir>, files written in the background (LRU
    // within QE_DISK_CACHE_GB) that survive restarts. Per-GPU buffer layout: archive_layout(n),
    // then one delta-net state per sub-checkpoint.
    struct DiskState {  // shared with the writer thread
        std::mutex mu;
        std::condition_variable cv;
        bool done = false, ok = false, cancel = false;
        std::vector<uint64_t> hash;  // payload checksums of the file (set before done; empty: a file without them)
    };
    // Host memory of the archives: pinned slabs (cudaHostAlloc, pinned in the background at
    // startup up to the archive + prefix budget, QE_ARCHIVE_PINNED=0 disables) carved by a
    // first-fit allocator with coalescing; an archive that finds no pinned range (pool not
    // pinned yet, fragmentation, oversized) falls back to pageable memory. Pinned memory makes
    // the GPU copies ~5x faster (no driver staging, no page faults).
    class HostPool {
    public:
        ~HostPool();
        void start(size_t budget, size_t slab);  // pins `budget` bytes in `slab`-byte slabs
        char* alloc(size_t bytes, bool& pinned);
        void free(char* p, size_t bytes, bool pinned);
        size_t pinned_bytes() const { return pinned_; }
        size_t pinned_locked() const { std::lock_guard<std::mutex> l(mu_); return pinned_; }  // (while the pinner runs, review L3)
        size_t used_bytes() const { return used_; }
        size_t pinned_free() const { std::lock_guard<std::mutex> l(mu_); return pinned_ - used_; }
        size_t release(size_t want);  // memory pressure: whole free slabs back to the host (host_mem.h)
        // pinning held between slabs (decode calibration: a 4 GB memset + register next to its steps made 27B c=1
        // timings swing ~30 %); on: returns once the slab in flight is done
        bool pause(bool on);  // true: nothing in flight
        void wake() { wake_ = true; }  // [q27-reg] a pinner waiting for an idle gap checks the pause / host room again
        bool settled() const { return settled_; }  // [q27-perf] the pinner is done, held for room or backing off
        bool started() const { return th_.joinable(); }
    private:
        struct Slab { char* base; size_t size; std::map<size_t, size_t> free; };  // offset -> length
        std::vector<Slab> slabs_;
        mutable std::mutex mu_;
        std::thread th_;
        std::atomic<bool> stop_{false}, pause_{false}, busy_{false}, wake_{false}, settled_{false};
        size_t pinned_ = 0, used_ = 0;
    };
    HostPool hpool_;
    struct Bufs {  // one host buffer per GPU
        struct Buf {
            char* p = nullptr;
            size_t n = 0;
            bool pinned = false;
            char* get() const { return p; }
        };
        HostPool* pool;
        std::vector<Buf> v;
        explicit Bufs(HostPool* pl) : pool(pl) {}
        ~Bufs() { for (auto& b : v) pool->free(b.p, b.n, b.pinned); }
        void add(size_t n) { Buf b; b.n = n; b.p = pool->alloc(n, b.pinned); v.push_back(b); }
        Buf& at(size_t i) { return v.at(i); }
        Buf& back() { return v.back(); }
        bool all_pinned() const { for (auto& b : v) if (!b.pinned) return false; return true; }
    };
    struct KvArchive {
        std::vector<int> toks;              // the archived positions [0, n)
        int n = 0;
        std::vector<int> subs;              // positions of the extra delta-net states (< n)
        std::vector<size_t> sizes;          // per GPU
        size_t total = 0;
        std::shared_ptr<Bufs> ram;          // null: on disk only
        std::string path;                   // non-empty: on disk (or being written)
        std::shared_ptr<DiskState> disk;
        size_t data_off = 0;                // file offset of GPU 0's buffer
        unsigned long long used = 0, born = 0;  // born: tick when made (0: found on disk at start)
        int prio = 1;                       // of the conversation when archived (Seq::prio): logs only, no order reads it
        double last_s = 0;                  // the conversation's last use (Seq::last_s; restored from it: then), mono_s()
        int split = 0;                      // rows [0, split) live in the prefix named by toks[0, split)
        int plen = 0;                       // the slot's last prompt length (Seq::plen): rows [plen, n) are its reply
        // pinned prefix (end of a system prompt / shared tools block): outside the LRU and the
        // archive budget, never superseded; new agents of that kind and evicted conversations
        // resume from it (pin_prefix)
        bool pinned = false;
        unsigned long long affinity = 0;    // conversation key it was taken from (pinned only)
        // > 0: a start() is restoring from it; making room (prefix materialization, ensure_cap
        // evictions archiving other slots) must not drop it before its rows / state are copied
        mutable int hold = 0;
        long long sk = -1;                  // steering key of its KV / states (set_steering); steered ones stay in RAM
        // [gh47] a split archive's file is written flat (split 0: rows [0, split) from the pinned copy, its state at the
        // split one more checkpoint): the file's layout while the entry is split (empty: the file's layout is the entry's
        // own). The entry takes it when its memory copy goes (arch_drop_ram)
        std::vector<size_t> fsizes;
        std::vector<int> fsubs;
        size_t ftotal = 0;
        size_t bytes() const { return total; }
        size_t file_bytes() const { return fsizes.empty() ? total : ftotal; }
        bool disk_skip = false;             // [disk-eager] its write was skipped at the eager queue cap: persist() writes it
    };
    // [gh47] what the file of an archive holds (file_plan)
    struct FilePlan {
        const KvArchive* pre = nullptr;     // split > 0: the pinned prefix its rows [0, split) and the state there come from
        std::vector<int> subs;              // checkpoints in the file
        int keep = 0;                       // of the archive's own checkpoints (the first ones)
        std::vector<size_t> sizes;          // per GPU
        size_t total = 0;
    };
    bool file_plan(const KvArchive& a, FilePlan& p) const;  // false: no file (steered, no pinned copy, over the budget)
    void arch_drop_ram(KvArchive& a);        // the memory copy goes, the file stays (a split one: the file's layout)
    void prefix_gone(const KvArchive& p);    // a pinned prefix goes: split archives with files keep only the files
    std::vector<int> devs_;  // CUDA devices of the workers (P2P buffers are per device)
    std::list<KvArchive> archives_;
    static constexpr size_t kArchiveChunk = ~(size_t)0 >> 1;  // one contiguous buffer per GPU
    static constexpr int kMaxSubs = 4;
    size_t archive_budget_ = 0, archive_used_ = 0;
    int archive_min_ = 2048;
    // [q27-park-arch] checkpoint states an archive keeps besides its end state (QE_ARCH_SUBS, 1..kMaxSubs): each costs a
    // whole delta-net state (~151 MB on the 27B), so 4 of them made an archive ~0.95 GB and 64 agent sessions on 32 slots
    // overflowed the budget (LRU over a cyclic order drops exactly the conversation that comes back next)
    int arch_subs_ = 2;
    bool pool_log_ = false;  // QE_POOL_LOG=1: pool / archive events on stdout
    void archive_slot(int slot, bool force = false);
    // Incremental archiving of idle conversations (archive_more): the archive under
    // construction and each GPU's next piece; completed by archive_slot() if the slot is
    // needed before it is done.
    struct BgArchive {
        int slot = -1, n = 0;
        unsigned long long born = 0;  // tick at bg_prepare
        KvArchive a;
        std::vector<int> piece;
    } bg_;
    struct ArchSub { int pos; std::vector<const char*> src; std::shared_ptr<Bufs> hold; bool whole; };  // whole: hold is its archive's buffer
    void stage_subs(std::vector<ArchSub>& subs);
    std::vector<ArchSub> archive_subs(const Seq& q, int n);
    void drop_covered(long long sk, const int* toks, int n, unsigned long long born_after, bool keep_files = false);
    static bool arch_present(const KvArchive& a);     // memory copy, or a file written / being written
    static bool arch_file_ready(const KvArchive& a);  // its file is written
    bool bg_prepare(int slot);
    void bg_finish(bool all);
    void drop_archive(std::list<KvArchive>::iterator it);
    bool ram_make_room(size_t need, int prio, size_t limit = (size_t)-1);  // (prio: the writer's, for the log line only)
    bool ram_fits(size_t need, const qe_arch::Rank* older_than = nullptr);
    qe_arch::Rank arch_rank(const KvArchive& a) const;
    static double mono_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    size_t ram_budget();  // archive_budget_ capped by the host's memory (host_mem.h)
    qe_hostmem::CapLog cap_log_;
public:
    const std::string& host_mem_json() const { return host_json_; }
    std::string host_mem_json_now() {  // + the runtime pressure state (written by mem_pressure, read by the stats thread)
        std::string j = host_json_;
        std::lock_guard<std::mutex> l(press_mu_);
        if (j.size() >= 2 && j.back() == '}' && press_json_.size() > 2) {
            j.pop_back();
            j += std::string(j.size() > 1 ? ", " : "") + "\"pressure\": " + press_json_ + "}";
        }
        return j;
    }
    void mem_guard(bool vram = true);  // host memory below MemAvailable - margin: the archive gives memory back (vram: the pool tick too)
private:
    // runtime host-memory pressure (host_pressure.h), stages 1-3 here (hold growth, free slabs, shrink the archive): stepped
    // by mem_guard; the archive's cap while it holds (SIZE_MAX: none)
    qe_memp::Policy mp_{[] {
        qe_memp::Config c = qe_memp::Config::from_env((double)qe_hostmem::margin());
        c.max_stage = std::min(c.max_stage, (int)qe_memp::SHRINK);
        return c;
    }()};
    size_t press_cap_ = SIZE_MAX;
    bool press_held_ = false;
    std::mutex press_mu_;
    std::string press_json_ = "{}";
    double press_last_ = -1e18;
    bool press_wait_logged_ = false;
    void mem_pressure();
    qe_memp::Policy::Result press_act(int s, size_t step, std::string& what);
    void disk_make_room(size_t need);
    void disk_forget(KvArchive& a);
    bool archive_load(KvArchive& a);
    void disk_init();
    void disk_enqueue(KvArchive& a);
    void disk_wait_idle();
    void disk_writer();
    std::string model_dir_, fingerprint_, disk_dir_;
    size_t disk_budget_ = 0, disk_used_ = 0;
    struct DiskJob {
        std::shared_ptr<Bufs> ram;
        std::vector<size_t> sizes;
        std::vector<char> header;
        std::string path;
        std::shared_ptr<DiskState> st;
        std::vector<std::pair<std::string, size_t>> covered;  // files this one supersedes (bytes)
        size_t hash_off = 0;               // header offset of the checksums (the writer fills them)
        int ns = 0;                        // delta-net states per section
        std::vector<size_t> snb;           // their bytes per GPU
        // [gh47] a split archive written flat: the pinned prefix's buffers and, per GPU, the file's section as pieces of
        // ram / pre (empty: the section is ram's buffer as it is)
        std::shared_ptr<Bufs> pre;
        std::vector<std::vector<Worker::FlatPiece>> flat;
    };
    std::deque<DiskJob> disk_q_;
    std::vector<std::pair<std::string, size_t>> covered_files_;  // of the archives drop_covered just dropped (bytes)
    std::atomic<size_t> disk_covered_{0};  // bytes of superseded files still on the drive (the writer deletes them)
    void disk_flush_covered();
    std::mutex disk_mu_;
    std::condition_variable disk_cv_;
    bool disk_stop_ = false;
    // [disk-eager] QE_DISK_EAGER=1 (server --disk-eager): a running write of a conversation finishes when a newer archive covers
    // it (the newer one waits behind it and deletes its file once written), at most eager_cap_ writes queued (more: skipped,
    // written by persist); disk_cur_path_: the file being written (under disk_mu_)
    bool disk_eager_ = false, persisting_ = false;
    size_t eager_cap_ = 8;  // QE_DISK_EAGER_Q (tests force it low)
    std::string disk_cur_path_;
    bool eager_full();      // the eager queue is at its cap (and not persisting): a new archive gets no file now
    int disk_busy_ = 0;
    std::thread disk_thread_;
    std::thread alloc_thread_;               // pre-pins snapshot buffers in the background
    std::atomic<bool> snap_pause_{false}, snap_busy_{false};
    // [q27-snap-size] start-up: the background pinner fills the whole store (room permitting) before the first request
    // (archive_wait waits for snap_done_); afterwards, as before, only as the store fills
    std::atomic<bool> snap_eager_{true}, snap_done_{false};
    std::atomic<int> snap_eager_n_{32};  // entries pinned at start-up (the 8 % bound; lowered when the host is short)
    std::atomic<int> snap_n_{0};  // snaps_.size() for the pinner thread (it pins past kSnapBase as the store fills)  // decode calibration: the snapshot pinning held
    std::mutex snap_mu_;
    std::vector<std::vector<void*>> free_bufs_;
    std::atomic<bool> stop_alloc_{false};
    std::vector<Seq> seqs_;
    int cur_ = 0;
    static constexpr int kSnapBase = 32;  // snapshot entries pinned without a host-room check (the store before q27_pressure_kv)
    int last_reused_ = 0, max_snaps_ = kSnapBase;
    int snap_reserve0_ = 16;        // snapshot entries kept for checkpoints (QE_SNAP_CKPT_RESERVE)
    int ckpt_every_ = 8192;         // checkpoint spacing of a prefill (QE_CKPT)
    int end_cut_ = 4096;
    int tail_ckpt_ = 8192;
    int ckpt_keep_ = 4;             // periodic / tail checkpoints kept per prefill (QE_CKPT_KEEP)          // tail checkpoints in the last this many tokens (QE_TAIL_CKPT)            // prompt-end state at n - 1 from this many prefilled tokens (QE_END_CUT)
    int last_rows_ = 1;    // logit rows of the last forward (logits())
    int last_copied_ = 0;  // prefix tokens copied from another slot / an archive by the last start()
    bool last_from_archive_ = false;
    unsigned long long tick_ = 0;
    Config cfg_;
    std::vector<CardPlan> plan_;
    SafeTensors st_;
    std::unique_ptr<SafeTensors> mtp_st_;
    int k_ = 0;        // max drafts per step (0 = plain decoding)
    SampleParams samp_{1.f, 1.f, kTopK, 0.f, 0, 0};
    bool samp_on_ = false;
    // Adaptive draft count: per-depth acceptance statistics (exponentially decayed) predict the
    // expected tokens per step for each k; next_k() picks the best tokens-per-millisecond.
    int next_k();
    void observe(int kv, int accepted);
    double acc_num_[kMaxSpecK + 2] = {}, acc_den_[kMaxSpecK + 2] = {};
    int adapt_ = 1;        // 0 fixed k, 1 per-depth statistics (default), 2 grow/shrink heuristic
    int k_heur_ = 4;
    double cost0_ = 8.0, cost1_ = 0.65;   // step time model: cost0 + cost1 * k (ms)
    // measured step times (GPU events): decayed least squares of ms ~ c0 + c1 * drafts verified,
    // so the draft count follows the real cost (it grows with the context length)
    double rs_[5] = {};                    // sum w, w x, w x^2, w y, w x y
    cudaEvent_t tstart_[2] = {nullptr, nullptr};
    bool buf_captured_[2] = {false, false};  // the step's graph was built (host time in its timing)
    void observe_time(int buf);
    int buf_kv_[2] = {0, 0};               // drafts verified by the step in each buffer
    bool buf_clamped_[2] = {false, false};
    bool buf_lk_[2] = {false, false};      // the step in each buffer was a lookup step
    bool buf_blk_[2] = {false, false};     // ... a DFlash2 block step (drafts from the block drafter)
    // [q27-mtpkv-defer] deferred MTP KV rows of block steps (Worker::mkv_*): the slot whose rows are in the rings,
    // rows of finished steps not yet filled (host count), steps in each buffer whose rows the count still lacks
    int mkv_slot_ = -1, mkv_n_ = 0;
    long long mkv_sync_ahead_ = 0;  // non-block steps queued ahead whose catch-up synced behind an in-flight block step
    bool buf_mkv_[2] = {false, false};
    void mkv_catch_up();  // fill every deferred row of mkv_slot_ (bound as cur_) before anything else reads its MTP cache
    // DFlash2 block drafter (QE_DRAFTER=auto|dflash2|mtp): single-sequence steps draft with it, batched
    // steps keep MTP. Context rings: a few per card, LRU over the slots that run block steps; gap: the slot advanced
    // without writing its ring from this position on (batched / MTP steps): rows past it dropped at its next block step
    int drafter_ = 2;                      // 0 mtp, 1 dflash2, 2 auto
    bool dfl_on_ = false;
    std::unique_ptr<SafeTensors> dfl_st_;
    DflCfg dfl_cfg_;                       // [dfl-cfg] the drafter's config.json settings (or the 27B defaults)
    bf16 *dfl_pred_ = nullptr, *dfl_succ_ = nullptr;  // selector codebooks (pinned, mapped; read rows per step)
    struct DRing { int owner = -1; unsigned long long used = 0; int gap = INT_MAX; int pinv = -1; };  // pinv: rows from it on to drop at the next selection
    std::vector<DRing> drings_;
    std::vector<int> dring_of_;            // slot -> ring (-1: none)
    // copy signal per slot (EMA of single steps that were lookup steps): above QE_DF_COPY the steps that are not lookup
    // steps draft with MTP, which reads the whole context (the block drafter sees the last 2,048 positions)
    std::vector<float> dcopy_;
    bool dfl_copy(int slot);
    bool use_block(int slot) const;
    void dfl_bind(int slot, bool keep, int from);  // the slot's ring selected on every card (keep: its rows below from)
    void dfl_gap(int slot, int pos);               // the slot advanced from pos without writing its ring
    void dfl_init(const std::string& model_dir, int req_ctx);
    void dfl_free_host();
    int dfl_cb_rows_ = 0;   // codebook rows (candidate ids are clamped below it)
    int dfl_req_ = 0;       // auto: the requested context it was loaded for (checked after the pool plan)  // req_ctx: the requested context (max_t)
  public:
    // block steps and their tokens (statistics, qe_dfl_stats): one per sequence-step, so a batched step with two block-drafting
    // sequences counts 2; df_tok_ / df_steps_ = tokens per sequence per block step
    long long df_steps_ = 0, df_tok_ = 0;
    double dfl_bench(int iters);           // ms per drafter block on every card (development check)
  private:
    bool lk_on_ = false;                   // QE_LOOKUP: lookup drafts on the GPU (single-sequence steps)
    int lk_slot_ = -1;                     // slot whose history the cards hold (-1: none / stale)
    int lk_next_ = 0;                      // lookup drafts found by the last finished step
  public:
    long long lk_steps_ = 0, lk_rows_ = 0, lk_tok_ = 0, steps_all_ = 0;  // statistics (lookup steps, their rows / tokens)
  private:
    int buf_kd_[2] = {0, 0}, bkd_[2] = {0, 0};  // drafts made by the step in each buffer
    long long epoch_ = 0;                  // launches (steps, prefill chunks): trim's validity  // fewer drafts than available (set_limit): no statistics
    // drafts a step of slot q starting at position `base` may verify under its limit (set_limit)
    static int clamp_kv(const Seq& q, int kv, int base) {
        return q.end > 0 ? std::max(0, std::min(kv, q.end - base - 1)) : kv;
    }
    // Steps are queued one ahead (graph launches cost ~0.8 ms of host time each), so the GPU
    // never waits for the host; emit buffers / events alternate between the two steps.
    void launch_step(int buf, int base, int lk = 0);  // base: the slot's position when the step runs; lk: lookup drafts
    int* emit_host_ = nullptr;   // [2][64] pinned
    std::vector<unsigned*> mask_host_;  // per slot, pinned (mask_buffer)
    std::vector<int*> spec_io_;          // per slot, pinned (spec_io)
    int con_kv(int slot, int cap);       // drafts a constrained slot verifies next (spec_io[16], capped)
    void push_mask(int slot);    // host mask of a constrained slot -> every GPU (stream-ordered)
    cudaEvent_t emit_ev_[2] = {nullptr, nullptr};
    bool inflight_ = false, ahead_ = false;
    int buf_ = 0;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::unique_ptr<GpuPool> pool_;
    Comm comm_;
    bf16* embed_ = nullptr;
};
