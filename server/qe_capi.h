// C API that server/engine.py binds (ctypes). libqengine (Qwen3.8-27B) exports all of it; another
// engine (Qwen3.8-Flash-Next: build/libqflash.so or a model switch inside libqengine) needs TIER 0
// and may add the optional groups one by one: the server checks which symbols exist at load time
// and falls back when a group is incomplete (prints "engine: optional C API not provided ...").
// All functions are called from ONE host thread (the server's scheduler). Token ids are int32.
// "slot" = a sequence slot (KV region + recurrent state); a one-slot engine uses slot 0.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

// ======================================================= TIER 0: required (one sequence at a time)
// devices: CUDA ordinals "0,1,2"; max_t: requested max tokens per sequence (the engine may cap it,
// see qe_max_context); split: per-GPU weights "176,160,176" or "" (engine default). NULL on error.
void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split);
void qe_destroy(void* e);
int qe_max_context(void* e);  // max prompt + reply tokens of one sequence
// Sampling of the current sequence (temperature <= 0: greedy). The server calls it right AFTER
// qe_start_begin (tier 2) or right BEFORE qe_start3 (tier 0): the parameters in force when a prompt
// starts (or set between start_begin and its first chunk) must apply to its first token and to
// every later step of that slot.
void qe_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed);
// Optional (both engines): presence / frequency penalty of the current sequence, called right after
// qe_set_sampling (which turns it off). Sampled rows only (temperature > 0): logit -= frequency * c +
// presence * (c > 0), c = occurrences of the token in the reply so far (+ the earlier verify rows of the
// step); the counts restart here with the n distinct seed tokens (each counts once; the server's loop
// guard passes the repeated reply). qe_set_no_lookup: no lookup drafts for the slot's reply (until its next start).
// Mistral 5 (libqmistral5) applies the penalties to greedy rows too (its loop guard and tests/mistral5_params_test.py rely on it).
void qe_set_penalty(void* e, float presence, float frequency, const int* seed, int n);
void qe_set_no_lookup(void* e, int slot, int off);
// Prefill the prompt ids[0, n) and return the FIRST generated token (< 0: no room). The server
// re-sends the whole conversation every turn: reuse the longest cached prefix (at least the live
// sequence of the slot: previous prompt + the reply generated in it). k: max MTP drafts per step
// (0 = no MTP; the server passes --mtp-k). affinity: 64-bit conversation key (hash of the system
// prompt; a slot that served it before is preferred), hint: position of the end of the system part
// (a good snapshot point); both may be ignored.
int qe_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint);
// One decode step of the current sequence: writes 1..k+1 tokens (out has room for 64) and returns
// how many. The first follows the token returned by start / the previous step. The engine does not
// have to stop at an end token: the server stops calling and releases the slot.
int qe_spec_step(void* e, int* out);
int qe_last_reused(void* e);  // prompt tokens taken from cache by the last start
int qe_last_slot(void* e);    // slot of the last start / start_finish
void qe_release(void* e, int slot);  // generation over; its tokens stay cached for the next turn
void qe_prefill_cancel(void* e, int slot);  // optional: the client of the slot's prompt in flight left; qe_release follows

// ======================================================= TIER 1: single functions (each optional)
int qe_vocab(void* e);                       // logits width (248320); else config.json vocab_size
int qe_num_slots(void* e);                   // default 1; > 1 requires tiers 2 + 3
long long qe_pool_tokens(void* e);           // KV pool size in tokens, all slots together; default max_context
int qe_ahead_tokens(void* e);                // tokens a slot can hold queued beyond those the server took (Mistral 5: 55); default 0 (the server's lockstep margin before a forced close stays 64)
int qe_step_tokens(void* e);                 // the most tokens one step brings, if more than 32 (Glimmer: 64): the server holds the limit so far before a forced close
int qe_kv_in_ram(void* e);                   // 1: the KV cache lives in host RAM (Flash-Next FLASH_KV=ram); default 0 (VRAM)
int qe_host_mem_info(void* e, char* buf, int n);  // the host-RAM plan at boot as JSON (/api/stats host_memory); -1: too small
int qe_can_admit(void* e, int n);            // a new n-token sequence fits now; default: a free slot and n <= max_context
int qe_pause_for(void* e, int n, int prio);  // pause decoding sequences of lower prio (lowest first, never a prefill) until a
                                             // new n-token sequence fits; 1: it fits now (nothing paused if it cannot)
void qe_protect_ids(void* e, const int* ids, int n);  // [ink-archprot] the prompt the next qe_pause_for / qe_park makes room
                                             // for: its host-store source is kept if the copies fit without it (Inkling); optional
// park a decoding sequence (KV rows + recurrent state to a held host archive, slot released): handle >= 0, -1 refused;
// unpark it into any free slot bit-identically (no prefill): slot >= 0, -1 not now (retry), -2 unknown handle; *extra a
// token only when the held state could not serve (its row was prefilled); park_drop: a parked request ended (optional)
int qe_park(void* e, int slot);
int qe_unpark(void* e, int h, int k, int* extra);
void qe_park_drop(void* e, int h);
int qe_num_parked(void* e);
void qe_set_limit(void* e, int slot, int tokens);  // reply ends after `tokens` more tokens: verify only drafts that fit
double qe_warmup(void* e, int modes);        // pre-build graphs (bit0 greedy, bit1 sampling); seconds
void qe_reset(void* e);                      // forget all cached prefixes
void qe_end(void* e);                        // optional: the last call before the process ends without qe_destroy; large host memory goes back
void qe_set_lookahead(void* e, int on);      // 0 while another prompt's chunks interleave (no step queued ahead)
// the server's vision encoder launches between engine jobs (1 take, 0 give back the driver gate; Flash-Next, 27B): with
// --vision CUDA module loading is LAZY and a first launch can synchronize the context while collectives spin
int qe_drv_gate(int on);

// ======================================================= TIER 2 "chunked": prefill in chunks (all or none)
// start_begin returns the slot (< 0: no room, or a reason: StartRefused in engine.py; -6: again in a moment); then prefill_more[_slot] until it returns 1, then
// start_finish[_slot] returns the first token (qe_last_reused / qe_last_slot updated). Up to 2
// prompts in flight; the _slot variants address one of them, the plain ones the newest.
// img/img_rows/rope3/delta: image rows (vision), NULL/0 for text.
int qe_start_begin(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                   const void* img, int img_rows, const int* rope3, int delta);
// prefill_more: 1 done, 0 not yet, -3 the vision tower failed while the prompt waited for its image rows (tier 9b: the server releases
// the slot and answers 503); any other value < 0 ends the request with an engine error
int qe_prefill_more(void* e, int budget);
int qe_start_finish(void* e);
int qe_prefill_more_slot(void* e, int slot, int budget);
int qe_start_finish_slot(void* e, int slot);
int qe_num_prefills(void* e);
int qe_prefill_pos(void* e, int slot);  // prompt rows prefilled so far, -1 if none in flight
int qe_prefill_piped(void* e, int slot);  // optional: 1 while a pipeline (D3) runs the slot's prompt with no TP work: steps may run ahead beside it
// several prompts in flight in one batch (batched prefill; Flash-Next): rows of the prompts on slots[] (priority order)
// up to budget rows; done[i] = 1: prompt i complete (start_finish_slot next). Returns the prompts that got rows, 0: no
// shared batch (the caller prefills them one by one). done[i] < 0: prompt i failed, the codes and the reason as for qe_prefill_more_slot; the
// server ends it alone, the others go on, whatever the call returns. A prompt that still waits for its image rows (tier 9b) gets no rows
// (done 0) and does not stop the others; when it is slots[0] the call returns 0, and qe_prefill_more_slot waits for it
int qe_prefill_multi(void* e, const int* slots, int n, int budget, int* done);
int qe_prefill_multi_caps(void* e, const int* slots, int nslots, int budget, int* done, const int* caps);  // caps[i] > 0: at most that many rows of prompt i (whole 512-row chunks)
int qe_conv_list(void* e, long long* out, int max);  // known conversations, LRU first: id, tokens, slot (-1 archive), idle ms, tick, generating
int qe_prefill_pass_bound(void* e);  // 1: a prefill pass costs the PCIe copy of the host-backed experts (big batches pay)
int qe_prefill_chunk(void* e);  // gpt-oss: rows of one engine prefill pass (a longer call runs as equal passes of <= this)

// ======================================================= TIER 3 "batch": concurrent sequences (all or none)
void qe_set_concurrent(void* e, int on);  // 1: starts do not release the other slots
void qe_resume(void* e, int slot);        // make slot current for qe_spec_step
// one step of n active slots together: out[i * 64 ..] gets cnt[i] tokens of slots[i] (n <= 32)
void qe_step_batch(void* e, const int* slots, int n, int* out, int* cnt);

// ======================================================= TIER 4 "cache": prompt cache bookkeeping (all or none)
int qe_probe_cached(void* e, const int* ids, int n);  // tokens a start would reuse, no side effects
void qe_set_prio(void* e, int slot, int prio);        // eviction value 0 finished, 1 normal, 2 main agent
int qe_num_pinned(void* e);
int qe_last_copied(void* e);        // prompt tokens of the last start copied from another slot
int qe_last_from_archive(void* e);  // last start restored from the host archive

// ======================================================= TIER 5 "archive": host / disk archive (all or none)
int qe_archive_more(void* e, long long budget);  // archive idle slots, ~budget bytes/GPU; 1 = nothing left
void qe_mem_guard(void* e);  // host memory pressure: the archive gives memory back below MemAvailable - margin (call ~1/s)
void qe_mem_pressure(void* e);  // only the host-memory part of qe_mem_guard (the server's idle persist wait)
void qe_persist(void* e);
int qe_num_archives(void* e);
int qe_num_disk_archives(void* e);
int qe_disk_flush(void* e, double seconds);  // optional (Flash-Next), only when the server ends: wait for the queued disk cache files; 1 = all written, and the next qe_persist waits too

// ======================================================= TIER 6 "monitor" (all or none; dashboard)
void qe_slot_info(void* e, int i, long long* out);  // {offset, capacity, cached tokens, active, last use, prio}
void qe_archive_info(void* e, double* out);         // {ram n, ram bytes, disk n, disk bytes, pinned bytes, pinned used}
void qe_pool_counters(void* e, long long* out);     // {grow, move, evict}
int qe_slot_counters(void* e, long long* out, int n);  // optional (Qwen4 / Flash-Next, dynamic slots): {max, active, peak, grows, reuses, free taken, queued, reclaims, dyn on, claims, claim us sum, max, groups dropped}; returns the count written
int qe_pool_pages(void* e, long long* out, int n);  // optional (Mistral 5): {pool pages, free, lent to the vision encoder, replies waiting for a page, positions per page, 1: K/V in host RAM}; returns the count written

// ======================================================= TIER 7 "stops": exact stop-sequence cut (all or none)
void qe_watch_stops(void* e, int slot, int on);  // keep next-step drafts (qe_drafts) and the undo of the last step
void qe_set_no_ahead(void* e, int slot, int on); // no step queued ahead of the one in flight
int qe_drafts(void* e, int slot, int* out);      // drafts the next step verifies (<= 64)
int qe_trim(void* e, int slot, int pos);         // end the slot's tokens at pos (within its last step): 1 = done

// ======================================================= TIER 8 "grammar": structured output (all or none + qe_vocab)
unsigned* qe_mask_buffer(void* e, int slot);  // pinned [8][(vocab + 31) / 32] allowed-token bitmasks
int* qe_spec_io(void* e, int slot);           // pinned int[32]: [0] model drafts n, [1..] drafts; [16] n to verify, [17..]
void qe_constrain(void* e, int slot, int on);   // flash engine ([q4-grammar-batch]): a constrained slot steps inside
int qe_constrained(void* e, int slot);          // the batched launch (per-row masks), never queued ahead
// Optional ([forced-batch], Qwen4 flash engine): the slot's next n tokens are ids whatever the model says (the thinking
// budget's forced close). Batched steps keep the slot in the batch (all-accepted drafts, graphs, steps launched ahead);
// its single steps are the constrained step with one-token masks. Ends by itself after the last token; n = 0 drops the
// rest. 1 = taken, 0 = refused (the caller constrains the slot itself).
int qe_force(void* e, int slot, const int* ids, int n);
// Optional (both Qwen engines; [tool-choice-ban], the server's tool_choice none): a static token ban of a slot, called
// after qe_start_begin. ids[0, n) are never chosen for the slot's reply by the target head (greedy argmax, sampling with
// the banned tokens' probability 0 and the rest renormalised, draft acceptance: a draft with a banned token is rejected
// like any mismatch), on the slot's normal decode path (batched, queued ahead, lookup / MTP / block drafts; not a
// constrained slot). n = 0 clears it; the next qe_start_begin and qe_release clear it too. Without any ban the engines
// run exactly as without this function. At most 7 ids (Flash-Next keeps 7 per card; more are refused with a log line).
void qe_ban_tokens(void* e, int slot, const int* ids, int n);
// Optional ([logit-bias], Qwen4 / Flash-Next flash engine): OpenAI logit_bias of a slot, called after qe_start_begin: vals[i]
// is added to the target head's logit of token ids[i] (before the penalties, temperature and top-k / top-p) for the whole
// reply, its first token included, on the normal decode path (batched, queued ahead, every kind of draft) and under grammar
// masks; <= -100 bans the token. Masks win: a row whose mask allows only banned tokens emits one of them; forced tokens
// (qe_force) are not biased; the logprobs tier reports the raw logits. Any n: the step cost does not depend on it. The bias
// is kept over qe_park / qe_unpark; n = 0 clears it, the next qe_start_begin and qe_release too. 1 = taken, 0 = refused (bad
// id / value, no memory): nothing is applied. Without any bias the engine runs exactly as without this function.
int qe_logit_bias(void* e, int slot, const int* ids, const float* vals, int n);
// Optional ([q4-tc-batch], Qwen4 / Flash-Next flash engine; the server's tool_choice required / named in <think>): a decode
// step of the slot ends its tokens at tok (rows verified past it are undone as by qe_trim; no step is launched ahead
// after such a step); forced tokens (qe_force) are never cut. tok < 0 turns it off; qe_start_begin / qe_release clear
// it. 1 = taken, 0 = refused (mode B, no drafts): the caller keeps the constrained path.
int qe_cut_after(void* e, int slot, int tok);

// ======================================================= TIER "logprobs" (both, + the grammar tier): OpenAI logprobs
// An engine without the grammar tier may have the two alone (Inkling): qe_logits_capture after qe_start_begin, the slot steps
// one token at a time until its release, qe_logits_read has row 0 only. With the tier:
// A constrained slot (qe_constrain first; off with it) keeps the target head's raw logits, before the mask, in a per-slot
// host buffer. qe_logits_read: row of the slot's last step in token order (row i: what emitted token i was chosen from;
// after a start: row 0, the prompt end); returns the vocabulary size, 0: bad row.
void qe_logits_capture(void* e, int slot, int on);
int qe_logits_read(void* e, int slot, int row, float* out);
// Optional ([q4-logprobs-batch], Qwen4 / Flash-Next flash engine): the captured slot (every token allowed) steps
// unconstrained in the batched launch; its rows' raw logits are reduced on the device. qe_logits_top: row of its last
// step as the merged top candidates (ids / vals, n <= 64, descending) and lse = log sum exp over the vocabulary
// (logprob = val - lse); 0 = not a batched row (use qe_logits_read), -1 = no such row. qe_logits_batched: 1 = taken.
int qe_logits_batched(void* e, int slot);
int qe_logits_top(void* e, int slot, int row, int* ids, float* vals, double* lse);

// ======================================================= TIER 9 "vision" (+ qe_start_begin)
int qe_start_mm(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                const void* img, int img_rows, const int* rope3, int delta);

// TIER 9b "tower" (+ TIER 2; [gl15-srv-img]): the engine has the vision tower and takes pixels. Any thread but qe_start_vision.
// qe_vision_init: once, before the first image; max_tokens: most positions of one image. 1 = ready (nothing is loaded yet), 0 = the
// checkpoint has no tower. qe_vision_tokens: positions of a w x h image under that limit, 0: an unusable size.
int qe_vision_init(void* e, int max_tokens);
int qe_vision_tokens(void* e, int w, int h);
// n decoded images (RGB, no padding, read until the call returns), key[2 * i], key[2 * i + 1]: 128 bits of the content of image i,
// never 0, 0. Returns a job (>= 0) after the resize on the CPU; the engine computes the rows between its steps. rgb, w, h NULL: from the engine's cache
// alone, by key; -1 when one of them is not there (the server hands new images over one by one, holds each, then asks for all of the
// request by key: that job is the prompt's). -2: an unusable image. -3: no host memory, or the tower
// could not be read (the server answers 503; the engine tries again with a later image).
int qe_vision_submit(void* e, int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key);
// qe_vision_job (optional): the job of a prompt by key, as qe_vision_submit without rgb, but an image that is not in the cache is absent instead of -1: right for a
// prompt whose K/V holds all positions of the absent ones. If it does not when the prompt starts, qe_start_vision returns -7 and nothing has begun: the server hands
// the images over and starts again with the job of qe_vision_submit.
int qe_vision_job(void* e, int n, const unsigned long long* key);
// Video (optional; both or none): two frames of it are one image of a job, "Time: 0.0s" and separators stand between them in the prompt. qe_video_tokens: positions
// of a pair of w x h frames, at most 256. qe_video_submit: n pairs, rgb[2 * i], rgb[2 * i + 1], all w x h, keys and returns as qe_vision_submit; the job
// of a prompt is then taken by key, images and pairs in the prompt's order.
int qe_video_tokens(void* e, int w, int h);
int qe_video_submit(void* e, int n, const char* const* rgb, int w, int h, const unsigned long long* key);
// qe_vision_work (optional; the scheduler's thread): the server calls it between its steps and while it is idle. 1: images wait for the tower or are in it (it got
// a slice of time, as inside qe_prefill_more: so a video is computed while its later frames are still decoded); 0: nothing to do.
// qe_vision_read (optional; any thread): the tower's weights behind the start. Called some times a second with go = 1 while nobody asks for anything, else 0: a piece
// of the weights is read only after a call with 1. Returns 1 when no more calls are needed (read, failed, or the host has no memory to spare: the first image reads them).
int qe_vision_work(void* e);
int qe_vision_read(void* e, int go);
// qe_start_begin for a prompt with images: the i-th run of ids >= 1 << 30 is image i of the job, qe_vision_tokens long (else -1). The ids
// of a run come from the content, so prefixes are matched as text. The prompt waits for its rows inside qe_prefill_more.
int qe_start_vision(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint, int job);
// The request is over (the job may have started several prompts: a refused start, a retry). Its rows may leave the cache once no prompt
// reads them.
void qe_vision_release(void* e, int job);

// ======================================================= TIER 10 "steering": activation steering (each optional)
// Vectors are loaded at qe_create (QE_STEER=<file.gguf>, QE_STEER_DIR=<dir>, QE_STEER_DEFAULT=<name>).
// qe_set_steering: the next start's vector (index in qe_steer_info, -1 off, -2 the server default) and scale
// (multiplies the sidecar scale); sticky; the engine keys its prefix reuse / checkpoints / archive by the selection.
int qe_set_steering(void* e, int vec, float scale);  // 0, or -1 for a bad index / scale
// the same with a per-request mode (-1 the vector's default, 0 add, 1 project) and layer range (lo, hi; -1, -1: the
// mode's default, else inside the vector's file_layers); the key is (vector, mode, layers, scale). 0, or -1 (unchanged)
int qe_set_steering_ex(void* e, int vec, float scale, int mode, int lo, int hi);
// JSON {"default": name|null, "vectors": [{name, mode, layers, scale (the defaults), file_layers, modes: {add|project:
// {layers, scale}}, description, intended, file}]}
const char* qe_steer_info(void* e);
// mean layer-output residual over positions [r0, n) of an unsteered scratch prefill -> out[layers][hidden]
int qe_capture(void* e, const int* ids, int n, int r0, float* out);

// ======================================================= TIER 11 "stats": per-request statistics (optional)
// draft statistics of a slot since its creation: out[5] = {verify steps, MTP drafted, MTP accepted, lookup drafted,
// lookup accepted}; the server prints their difference over a request (server/engine_stats.py, QE_STATS_LOG)
void qe_draft_stats(void* e, int slot, long long* out);

#ifdef __cplusplus
}
#endif
