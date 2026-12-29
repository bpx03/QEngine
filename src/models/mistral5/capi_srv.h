// The server's library, shared by capi.cpp (the API), capi_srv.cpp (the worker) and capi_cache.cpp (pages and archive): one thread, the worker, owns the engine. It runs the calls of the API (Handle::call) and, between
// them, the decode loop. While replies run it steps the cards without waiting for anybody and puts the tokens into the slots' queues; a step call only takes what is there, or waits for it.
// ctypes releases Python's lock during every call.
// Rules
// - The worker runs at most AHEAD tokens ahead of the server. A slot in lockstep runs one round per step call and only with an empty queue: a slot with masks (qe_constrain: the server has
//   to see the tokens before it can make the next masks) or with qe_set_no_ahead (the server may be about to force tokens).
// - One slot that can run goes through Engine::round(), several through batch_step(); the text is the same. Between the two a conversation keeps its drafts: Slot::g is the truth while the slot
//   is not in the engine's batch, leave() brings it back. Whoever changes g calls leave() first.
// - Tokens reach the queue as soon as their step is committed, before the passes of the drafter. A fault is told only after the tokens before it have been taken.
// - A step call returns what the slots have, after every slot in lockstep has had its round and at least one slot has something. It does not wait for a slot that has no page (Slot::stands):
//   pages come from the others, and they stand still until this very call returns.
// - At the end of a request the conversation always goes to the archive (capi_archive.h): what is new of its rows, and its recurrent state. A second thread, the copier, makes the copies: back
//   first (a request waits), else in the order they were asked for. With nothing to copy it prepares host memory, so that no turn waits for the system to give it (Handle::prepare). The pages stay with the conversation (warm), so its next request goes on in them without a copy back; they go, the least recently used first, when somebody finds no page. Whatever is given back to the pool goes through it, as the cards may still write there.
// - A prompt call takes at least BUSY_ROWS rows while replies run, unless one of them is in lockstep (the server then waits for its every round); the share of time stays the server's.
// - Several prompts share a chunk as on Flash-Next (qe_prefill_multi): in the server's order, each up to its next stop for a state, a part of a long one in whole 32 rows; they have to fit
//   the engine's room for the peers' rows together (Engine::prefill_room). Short new parts of several prompts go through shared steps (Handle::by_steps, Engine::feed_multi);
//   the first rounds of prompts that are in by the same call run as one batch step, and qe_start_finish_slot hands out their tokens.
// - A new request takes the longest start that the archive has a state for, and waits for its copy back on the server's thread, not on the worker: running replies go on.
// - States are saved at the end of the system part, where a prompt leaves a known conversation, where a chunk ends near the end of the prompt, at its end, every CK_REPLY_EVERY tokens of the reply and
//   at its end. Those inside the reply are for a stop string or a client that left: the engine is then up to AHEAD tokens and a step further than the text.
// - No page left: a new request waits in the server's queue; a running reply waits while a copy is about to give pages back or pages are lent to the vision encoder (qe_vram_lend), else
//   it ends there with finish_reason length.
// - Every job and round of the worker is a step of the driver gate (drv_gate.h): the vision encoder launches its kernels between them (qe_drv_gate), so a lazy module load never meets
//   a step whose launches on the other cards are still to come. Pages are lent and taken back on the worker, between two jobs.
// - Every call of the API runs between two rounds. While a request is between its start and its first step call, the worker waits up to start_linger_us for its next call before it begins
//   a round of the other replies: else each of the start's calls waits for a whole round [m5-start-linger].
// - No exception leaves the library. After a card has stopped nothing can go on: the open requests are told (qe_set_exit_hook) and the process ends with code 75.
#pragma once
#include "capi_archive.h"
#include "engine.h"
#include "../../common/drv_gate.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace m5 {

typedef unsigned long long u64;
constexpr int EOS = 2;
constexpr double UNPIN_IDLE_S = 30;   // K/V in host RAM: seconds of an idle server before its pinned host rows go back to the system (pinned again as the pool fills)
constexpr size_t COPY_PART = 16;      // pages of a copy to the archive (3 cards: 0.29 GB, 5 to 25 ms) between two looks for a request that waits for a copy back
constexpr int pause_def(int ng) { return ng == 3 ? 350 : 0; }   // (one card, review M6, measured 12-23 with a writer and a prompt of 8K beside it: no limit: one gap of 1.43 s, the prompt in 1.45 s; least chunk 4,096: two gaps up to 1.16 s, 2.35 s; 1,024: seven gaps up to 0.77 s, 4.85 s. No limit stops a writer least in all: 0 stays) M5_PAUSE_MS: ms that a prompt chunk lasts at most while a reply is written; 0: no limit. Only 3 cards were measured: 8,192 rows take 0.35 s behind
                                       // no history and 0.53 s behind 600K positions, 5,300 rows 0.35 s; prompts beside a writer take 0.1 to 2.6 % longer. The limit is never set under BUSY_ROWS rows, so a shorter one than their time is not kept [m5-chunk-pause]
constexpr int HOST_NOW = 32;           // K/V in host RAM: up to so many pages that are not pinned yet (two slabs, 60 ms) a start beside others pins itself: the copier may have copies to make first
constexpr double HOST_WAIT_S = 5;      // K/V in host RAM: so long a start beside others waits for the copier to pin the memory of its pages; then it pins the rest itself, in one call
constexpr int FREE_AHEAD = 48;        // K/V in host RAM: so many free pages (3 cards: 147K positions) have pinned host rows before a request needs them (Handle::prepare)
constexpr int AHEAD = 48;              // the worker steps a slot while its queue holds fewer tokens; a step adds up to STEP_MAX
                                       // (STEP_MAX, engine.h: tokens of a slot in one step at most); a queue holds up to AHEAD + STEP_MAX - 1 tokens the server has not taken: qe_ahead_tokens, from which
                                       // the server's near() asks for lockstep early enough before a forced close of the reasoning (at least twice that, think_budget.py)
constexpr int BUSY_ROWS = 4096;        // rows of a prompt call at least while replies run: 15.3K tok/s against 12.8K at the server's 2,048, a pause of ~0.27 s instead of ~0.16 s; the server gives
                                       // the replies as much time afterwards (--prefill-share), so they lose no tokens on average
constexpr int FEED = 24;               // so many new prompt tokens or fewer go in as rows of steps, up to 8 each, not as a chunk (Handle::by_steps)
constexpr int OWN_ENTRY = 2048;         // a prompt with so many new tokens is found in the archive as soon as it is in, not only when its reply is done (Handle::keep)
constexpr int SIDE_PAGES = 2;             // a conversation takes its pages back from one that branched off it and has no more rows of its own than so many pages hold (Handle::warm_for)
constexpr int MASKW = VOCAB / 32, IO = 32, OUTMAX = 64;

struct Handle;
struct Slot {
    enum State { idle, prompt, ready, running } state = idle;
    Handle* h = nullptr; int id = 0;
    std::vector<int> ids;              // the prompt (image rows with their content ids: the archive matches them)
    std::vector<int> dev; int img0 = 0, img_n = 0;   // a prompt with image rows: its ids for the cards (kImgToken + row of the image table), its rows there
    const int* in() const { return dev.empty() ? ids.data() : dev.data(); }   // the ids that the engine reads
    int k = 5, first = -1;             // drafts per step; first token (-2: the prompt failed)
    std::atomic<int> pos{0};           // prompt rows prefilled
    Sampling sp;
    qsteer::SteerSel sel;              // the request's steering: set at its start, its rows and saved states carry it
    Gen g;                             // of the worker
    std::deque<int> q;                 // tokens that the server has not taken
    bool ended = false, constrained = false, in_round = false, want = false;   // ended: g.stop or fault says why; want: a step call waits for a round of this slot
    std::atomic<bool> no_ahead{false};
    std::string fault; bool told = false;   // told: qe_slot_fault may give it out
    std::vector<unsigned> masks; int io[IO] = {};
    bool capture = false; std::vector<std::vector<float>> logits;   // qe_logits_capture: all logits behind every token of its last round
    long long st[5] = {};              // steps, MTP drafts, MTP drafts that held, copied (lookup) drafts, copies that held
    bool no_lookup = false;            // qe_set_no_lookup: no copied drafts for its reply (until its next start)
    // pages and archive (capi_cache.cpp)
    PageSet pages;
    std::vector<int> toks;             // prompt and reply so far, the last token included, which has no row yet
    std::vector<Blob> base;            // its full pages that are in host memory
    std::vector<Saved> saved; std::vector<int> stops; int system = 0, part_at = 0;   // saved states; where the prompt stops for one; end of the system part
    std::shared_ptr<Conv> from, entry; int reused = 0, saved_at = 0; // what it started from (entry: the one its prompt got, OWN_ENTRY); tokens taken from there; `given` at the last state of the reply
    bool loading = false, starved = false;   // its copy back is not done; waits for a page
    bool waits = false;                // it had no page, and since it has one again the server has not had a token of it: for qe_slot_info, as the server fails a reply that brings nothing for 10 s and does not wait
    // a running reply put out of the pool when a reply found no free page (Handle::park): its rows and state in `held`, its rule of sampling with the counts; it goes on when pages are free
    bool parked = false; std::shared_ptr<Conv> held; Sampling held_sp; unsigned long long order = 0, parked_no = 0;   // order: of its start (the youngest is parked first); parked_no: oldest goes on first
    int fit = 0;                       // rows of a chunk of its prompt that take Handle::pause_ms, by the time of its last chunk; 0: none was measured
    unsigned req = 0;                  // number of its request in this slot: a copy back clears `loading` only for the request that posted it
    bool pre = false;                  // its first round ran beside others' (Handle::first_rounds): qe_start_finish_slot only hands out the token
    int no = 0, given = 0;             // number of the reply since the start, its tokens (for the tests' faults)
    bool lockstep() const { return constrained || no_ahead.load(std::memory_order_relaxed); }
    bool runnable() const { return state == running && !ended && !starved && !parked && !loading && (lockstep() ? want && q.empty() : (int)q.size() < AHEAD); }
    bool stands() const { return parked || starved; }   // no page for its next step: others have to give one, so nothing that they need may wait for this slot (Handle::take)
    bool served() const { return ended || (!q.empty() && !(constrained && in_round)); }   // has something for a step call
};
struct Job {                           // of the copier
    std::vector<Engine::Move> v; bool out = true;
    std::shared_ptr<Engine::Mark> after;
    std::vector<Blob> blobs;           // kept until it is done
    PageSet pages;                     // to give back then
    std::shared_ptr<Conv> warm;        // or: the pages stay (Handle::warm), this copy lets them go
    std::shared_ptr<Conv> from;        // copy back: the conversation, whose pages a copy out may still read
    int slot = 0, log = 0; size_t bytes = 0;   // log: tokens, for a line in the log
    unsigned req = 0;                  // copy back: the request of the slot it is for (Slot::req)
};
// A conversation between two requests: its rows and its state stay in the pool until somebody needs the pages. The archive has a copy of all of it, so its pages can go at any time but while that copy is made
struct Warm {
    std::weak_ptr<Conv> c;             // the archive's entry with the same rows; gone: nobody can find these pages any more
    PageSet pages;
    bool busy = true;                  // the copy to the archive is not done
};
struct Handle {
    std::unique_ptr<Engine> e;
    Config cfg;
    Shape sh{};                        // of the start's number of cards: positions of a page (KVPG), pages of a state (SPG)
    std::deque<Slot> s;
    std::vector<qsteer::SteerSpec> steer; int steer_def = -1; std::string steer_info;   // the steering vectors, the server's default (-1: none), qe_steer_info
    qsteer::SteerSel steer_next;       // qe_set_steering_ex: of the next start and of qe_probe_cached
    Sampling next;                     // qe_set_sampling
    int newest = -1, last = -1;        // slot of the newest start; of the last finished one
    std::atomic<long long> faults{0};
    std::mutex mu;
    std::condition_variable work, news;
    std::deque<std::pair<const std::function<void()>*, bool*>> jobs;
    bool quit = false, waiting = false;   // waiting: a step call waits
    std::thread th;
    KvPool pool;                       // under mu
    std::unique_ptr<Archive> ar;
    int archive_min = 0;               // M5_ARCHIVE_MIN_TOKENS
    bool too_short(const Slot& x, int n) const { return skip_archive(archive_min, n, x.system >= CK_MIN ? x.system : 0); }   // the system part has an entry of its own from CK_MIN on
    std::deque<Warm> warm; bool keep_warm = true; long long warm_hits = 0, warm_out = 0;   // under mu; the least recently used first. M5_WARM=0: off
    bool cool();                       // the pages of one of them back to the pool: false: none can go now (under mu)
    // the pages in which a request goes on behind the first `rows` of c: its own; else those of a short side request that went on in them and has ended: all but its last pages still
    // hold the rows of c. have: how many rows (under mu)
    std::deque<Warm>::iterator warm_for(const Conv& c, int rows, int& have);
    template <class F> bool make_room(F ok) { while (!ok()) if (!cool()) return false; return true; }   // under mu
    // under mu: pages by get(), host memory behind them, else undo(). Without memory to pin every conversation that can go goes at once, for one more try: each failed try pins and
    // unpins on all cards
    template <class F, class U> bool take_pages(F get, U undo, const PageSet& pg) {
        for (int t = 0;; t++) {
            if (!get()) return false;
            if (e->host_room(pg)) return true;
            undo();
            if (t || !cool()) return false;
            while (cool()) {}
        }
    }
    KvPool if_cool(const Conv* mine = nullptr) const;   // the pool as if all of them that can go had gone, and that of `mine` (under mu)
    bool admits(int rows, bool alone, const Conv* mine = nullptr) const { return pool.admits(rows, cfg.ctx, alone) || (!warm.empty() && if_cool(mine).admits(rows, cfg.ctx, alone)); }
    std::deque<Job> copies; int pending = 0; std::condition_variable copy_work; std::thread th2;
    int lend_c0 = 0, lend_c1 = 0; bool owed = false;   // qe_vram_lend: the cards [c0, c1) of the pages lent (pool.lent()), none: c0 = c1; owed: given back by the borrower, the driver had no memory to map them again yet
    bool take_back();                  // owed pages mapped again and into the pool; false: not yet (on the worker)
    unsigned long long nstart = 0, nparks = 0; long long parks = 0, resumes = 0;   // start order, park order; counts
    Slot* victim(const Slot& x);       // the reply to put out of the pool when x finds no page: the youngest running one (x too); null: x holds the only pages (under mu)
    bool park(Slot& v);                // its rows and state to host memory, its pages back (on the worker, between rounds); false: no host memory
    bool resume(Slot& v);              // back into the pool when it has room (on the worker); false: not yet
    void resume_parked();              // the oldest parked replies, while they fit (on the worker, between rounds)
    double unpin_s = UNPIN_IDLE_S; std::chrono::steady_clock::time_point busy_at = std::chrono::steady_clock::now(); bool unpinned = false;   // idle_unpin
    void idle_unpin();                 // K/V in host RAM: after unpin_s s with no page held, no copy and no call, the pinned host rows go back (Flash-Next gives its slabs back too)
    int starts = 0, nan_at = 0, dead_at = 0;   // test only: M5_TEST_NAN=K, M5_TEST_DEAD=K: the K-th reply gets a NaN after 64 tokens, or a card counts as stopped

    bool woken = false;                // under mu: wake() was called since the worker last looked. It gives mu away in the middle of a pass (resume_parked), and a notify then finds nobody waiting
    void wake() { woken = true; work.notify_one(); }   // something changed for the worker; under mu
    // Where the worker's time goes while replies are open (M5_LOOP_LOG=1: a line at the end of every request, the sums since the line before; only the worker touches it):
    // inside rounds, inside calls of the API, and waiting although a reply is open: for the first step call of a reply (w_first), for the step call of a reply in lockstep (w_lock),
    // with every queue at AHEAD tokens (w_full), for pages, a copy or nothing to do (w_other)
    struct LoopStat { long long rounds = 0, batches = 0, locked = 0, jobs = 0, lingers = 0; double in_round = 0, in_job = 0, w_first = 0, w_lock = 0, w_full = 0, w_other = 0, w_linger = 0; } ls;
    int start_linger_us = 300;         // M5_START_LINGER_US: after a call, while a request starts, the worker waits so long for its next call before it begins a round (0: off) [m5-start-linger]
    bool starting() const;             // under mu: a request is between its start and its first step call
    bool loop_log = false;
    int waits_for() const;             // under mu: why no slot can run: 0 no reply is open, 1 first step call, 2 lockstep, 3 queues full, 4 other
    void loop_line(int slot);          // on the worker
    void call(const std::function<void()>& f);   // runs f on the worker between two rounds. f must not throw
    void loop();
    void round(Slot& s);               // of one slot
    void batch(const std::vector<Slot*>& r);
    void leave(Slot& s);               // out of the engine's batch, its drafts back into g
    bool start(Slot& s, int system);   // pages, the known part from the archive; system: end of the system part. False: no room now
    // K/V in host RAM: the pages of a very long prompt need more pinned memory than lies ready (FREE_AHEAD). Pinned in one call, on the worker and under mu, 4.2 GB held every running reply
    // for 0.56 s; so while a reply is written the copier pins it first, a slab between two steps, and the start is refused with host_soon until then [m5-pin-slices]
    int host_goal = -1;                // under mu: the page up to which the copier pins now, -1: none
    struct HostClock { uint64_t who; std::chrono::steady_clock::time_point since, until; bool gone; };
    std::vector<HostClock> host_clocks;   // under mu: the starts that wait, each known by its prompt (every try is a new request): since when, until when that counts, whether one of its requests has gone
    bool host_soon = false;            // of the start that was refused last: not for room (on the worker)
    bool host_waits(const PageSet* own, int rows, const std::vector<int>& ids);   // under mu: the pages that a start would take, or `own` grown to `rows`, wait for the copier; it is told
    void finish(Slot& s);              // into the archive, pages stay for the next request (warm) or go back
    void copier(); void copy(std::unique_lock<std::mutex>& l, int i);
    int next_copy(const Job* now) const;   // under mu
    bool prepare();                    // the copier with nothing to copy: a piece of host memory for the pages of a start that waits (host_goal), the archive or the rows of free pages; false: nothing left to do
    std::atomic<bool> copy_waits{false};   // a copy was asked for: a piece that waits for the driver gives up
    bool slab_waits = false; std::chrono::steady_clock::time_point slab_since;   // of the copier: a slab waits to be pinned, since when
    bool alone(const Slot* but) const; // no other slot has a request
    // rows of a prompt call for the server's budget: at least BUSY_ROWS unless a running reply is in lockstep; while a reply is written no more than take pause_ms (v: the prompts of the call); 0: all
    int rows_for(int budget, const std::vector<Slot*>& v) const;
    int pause_ms = 0, fit_rows = 0, fit_pos = 0;   // Slot::fit of the last chunk that was measured, of any prompt, and the history behind it (on the worker)
    int fit_at_history(int pos) const;   // rows that would fit behind `pos` positions, by that chunk
    void chunk_took(const std::vector<Slot*>& v, int rows, double ms);   // a chunk of these prompts, in now (on the worker)
    bool prompt(Slot& s, int budget);  // the next chunk of its prompt; true: all rows but the last token's are in, or it failed
    int prompt_multi(const std::vector<Slot*>& v, int budget, int* done);   // pieces of several prompts in one chunk (qe_prefill_multi)
    void reply_begins(Slot& s);        // the first round's setting: Gen, sampling
    void first_rounds(const std::vector<Slot*>& v);   // the first rounds of several prompts that are in, as one batch step
    int take(Slot* const* v, int n, int* out, int* cnt);   // a step call
private:
    void post(Job&& j);
    bool grow(Slot& s);
    bool by_steps(const Slot& s) const;   // the rest of its prompt goes in as rows of steps, not as a chunk
    int rest_of(const Slot& s, int to, int end) const;   // a piece ends at `to`, the next stop is `end`: how many tokens follow for sure
    void piece_done(Slot& s, int to);  // its prompt is in up to `to`: saved states where it stops
    void keep(Slot& s, Saved::Kind kind);
    std::vector<Blob> save_rows(Slot& s, int n, Job& j);
    size_t new_bytes(const Slot& s, int n) const;
    void plan(Slot& s);                // masks and planned drafts of a constrained slot into g
    void in_reply(Slot& s);
    void read_logits(Slot& s, int first, int n);   // of the last step's rows
    void done(Slot& s);                // after its round, mu is held
    bool hooks(Slot& s, int before);   // the tests' faults; true: act as if a card had stopped
    void stop_if_dead(bool dead, const std::string& err);
};
extern std::atomic<void (*)(const char*)> exit_hook;
[[noreturn]] void exit_broken(const char* what);

}  // namespace m5
