// [pause-room] FLASH_PAR=pp: a prompt's micro-batches are cut once and queued; the scheduler goes on and a paused slot that
// comes back raises the pool top before they ran. A batch of more than the middle rows then lies on KV tails in use:
// prefill_batch's CHECK ended the process with every open request (seen with a 160,958-token start, two paused slots and a
// batch of 7,934 rows at context 16,126). The *.inc files are cut out of the engine's sources (CMakeLists.txt); here only
// the workers and the stage threads are stubs (tasks run one after another on this thread), CHECK throws.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
#define CHECK(cond, ...) do { if (!(cond)) { char b_[512]; snprintf(b_, sizeof b_, __VA_ARGS__); throw std::runtime_error(b_); } } while (0)
static int fails = 0;

static int pool_cap_env = 1;  // FLASH_PP_POOL_CAP
static int env_int(const char* k, int d) { return std::string(k) == "FLASH_PP_POOL_CAP" ? pool_cap_env : d; }
static long long env_ll(const char*, long long d) { return d; }
static double pp_now_ms() { return 1; }
typedef uint16_t bf16;
constexpr int MAXP = 17, PFM = 2048, H = 1, PLE_LAYER = 1;  // (PFM: the Qwen4 build; Flash-Next has 512)
constexpr size_t NKV = 1;

struct Worker {  // one stage's card: a pool of 262,144 positions, batches of up to 10,240 rows, those past 6,144 on the KV tails
    struct Plan { int period = 512, own = 512, rank = 0; } p_;
    int dev_ = 0, pfbn_ = 10240, pfbn_mid_ = 6144;
    long long srows_ = 262144, kv_top_ = 0, ctx_off_ = 0;
    size_t al_arr_ = 1, al_off_ = 0;
    mutable bool al_said_ = false;
    bool al_want_ = false;
    std::vector<std::pair<int, int>> ran;  // (first row, rows) of the batches run
    explicit Worker(int dev, double line) : dev_(dev), al_off_((size_t)(262144 * line)) {}
    const Plan& plan() const { return p_; }
    size_t kv_hb() const { return 1; }
    size_t kv_bound_rows(long long) const;
    bool al_room(long long) const;
#include "batch.inc"
    std::pair<int, int> pf_rows() const { return {pfbn_, pfbn_mid_}; }
    int periods() const { return 512; }
    int kv_ram_periods() const { return 512; }
    bool kv_stream() const { return false; }
    double cold_bytes() const { return 0; }
    void set_kv_active(long long) {}
    void set_kv_top(int p) { kv_top_ = (long long)p * p_.period; }
    void kv_claim(int) {}
    bool layer_here(int) const { return dev_ == 0; }
    int pp_rx_rows() const { return pfbn_; }
    void use_slot(int, int base) { ctx_off_ = (long long)base * p_.period; }
    void ws_ensure() {}
    void set_rope_chunk(int, int, int, const int*) {}
    void upload_mask(const unsigned*, int) {}
    struct BiasMap {};
    void set_constrained(int, bool) {}  // [pause-room] qe_release's failed-slot decision
    void set_ban(int, const void*, int) {}
    void prefill_batch(const int*, int pos, int n, const bf16*, int* out, const int*, bool last, int*) {
        al_want_ = n > pfbn_mid_;
#include "check.inc"
        ran.push_back({pos, n});
        if (last) *out = 42;
    }
    void prefill_batch_mtp(const int*, int, int, int*) {}
    void rmin_save(int) {}
    unsigned long long take_nf() { return 0; }
    void put_nf(unsigned long long) {}
    bool nf_check(const char*, int) { return false; }
};
#include "room.inc"

struct PpEngine {
#include "job.inc"
    struct Threads {  // tasks in posting order, run by step()
        std::deque<std::function<void()>> q;
        void post(int, std::function<void()> f) { q.push_back(std::move(f)); }
        bool step() {
            if (q.empty()) return false;
            auto f = std::move(q.front());
            q.pop_front();
            f();
            return true;
        }
    } th_;
    struct Mb { SrvJob* job; int i, m; bool final; };
    struct Bd { bool p2p = false; };
    std::vector<Worker*> W_;
    std::vector<std::vector<Worker*>> G_;
    std::vector<Bd> bd_;
    mutable std::mutex fmu_;
    std::condition_variable fcv_;
    std::deque<Mb> fq_;
    long long fq0_ = 0;
    std::vector<long long> fdone_, fposted_;
    int sple_ = 0, fhold_ = 0, max_rows_ = 10240;
    double fblock_until_ = 0, fwave_ms_ = 0;
    explicit PpEngine(std::vector<Worker*> w) : W_(w), bd_(w.size() - 1) { for (Worker* x : w) G_.push_back({x}); }
    int nstage() const { return (int)W_.size(); }
    int flat(int s, int) const { return s; }
    void touch() {}
    void each(int s, const std::function<void(int, Worker*)>& fn) { fn(0, W_[s]); }
    void io(int, int, Worker*, bool, int) {}
    void srv_submit(SrvJob* j);
    void srv_try_post(int s);
    void srv_run(int s, long long g);
};
#include "queue.inc"

struct Seg { int t0, t1; };
struct Conv { int kv_n = 0, id = 0, slot = -1; std::vector<std::shared_ptr<Seg>> segs; };
struct State { int pos = 0, prev_m = 0, kind = 0; bool pend = false, sealed = false; int sum = 0; };
struct Slot {
    int base = 0, cap = 0;
    bool active = false, paused = false;
    std::vector<int> hist;
    Conv* conv = nullptr;
    // what qe_release's failed-slot decision reads (capi_step.inc, cut into release.inc)
    int pending = -1;
    bool synced = false, fault = false, fault_keep = false, con = false, ban = false;
    std::shared_ptr<const Worker::BiasMap> bias;
    std::shared_ptr<State> f_st;
    std::vector<std::shared_ptr<Seg>> f_segs;
};
static bool arch_check_on() { return false; }
static int arch_sum(const State&) { return 0; }
struct FE {
    struct Pf {
        int slot = 0, i = 0, n = 0, nxt = -1, hint = -1;
        std::vector<int> ids, cks, marks, ckpos, drafts;
        std::vector<std::shared_ptr<State>> ckst;
        std::shared_ptr<PpEngine::SrvJob> job;
        bool pp_nf = false, pp_no_room = false, multi_end = false;
    };
    std::vector<Slot> sl;
    std::vector<Worker*> W;
    int ng = 0, np = 512, np_cap = 0, period = 512, reserve = 1024, n_grow = 0, n_resume = 0, k = 1, n_ck = 0, n_pin = 0, pf_slot = -1;
    long long ppb_jobs = 0, ppb_tok = 0;
    double ppb_ms = 0;
    bool log = false;
    std::function<void(int)> job;
    static double now_ms() { return 0; }
    void run(const char*) { for (int r = 0; r < ng; r++) job(r); }
    void rebind() {}
    bool prefilling(int s) const { return s == pf_slot; }
    void add_ck(Conv*, const std::shared_ptr<State>&) { n_ck++; }
    void pin_prefix(int, int, const std::shared_ptr<State>&) { n_pin++; }
    void arch_verify(State&, const char*, int) {}
    // [pause-room] the archive a release keeps or forgets (FE::convs here), and what the failed-slot decision did to it
    std::vector<Conv*> arch;
    std::vector<std::string> fault_msg;
    int n_forget = 0, n_drop_source = 0, n_evict = 0;
    bool evict_write = false;
    std::string evict_why;
    void each(const std::function<void(Worker*)>& fn, const char* = "each") { for (Worker* w : W) fn(w); }
    void forget(Conv* c) {  // as FE::forget: out of the archive, and out of its slot
        n_forget++;
        if (c->slot >= 0) sl[c->slot].conv = nullptr;
        for (auto it = arch.begin(); it != arch.end(); ++it)
            if (*it == c) { arch.erase(it); return; }
    }
    void drop_source(const std::shared_ptr<State>&, const std::vector<std::shared_ptr<Seg>>&) { n_drop_source++; }
    // not reached here: no idle region, nothing moves
    bool displace_above(int, int, const std::vector<int>&) { abort(); }
    void make_room_around(int, int) { abort(); }
    void move_region(int, int) { abort(); }
    int idle_victim(int, const std::vector<int>&) { return -1; }
    // the slot leaves the pool: write = the archive is written first, false: it keeps its earlier state (as FE::evict_slot)
    void evict_slot(int s, bool write, const char* why) {
        n_evict++;
        evict_write = write;
        evict_why = why;
        sl[s] = Slot{};
    }
    void compact(int) {}
    void admit_place(int, int, int, const std::vector<int>&) {}
    void xfer_part(Seg&, int, int, int, int) {}
#include "pool.inc"
#include "fail.inc"
};
static int ck_kind(const FE*, const FE::Pf&, int) { return 1; }
#include "finish.inc"

// logit-bias off here; qe_release's failed-slot decision only calls it
static bool bias_set(FE*, int, const std::shared_ptr<const Worker::BiasMap>&) { return true; }
// qe_release's failed-slot decision (capi_step.inc, cut into release.inc): a slot whose request failed, or whose prompt was
// cut in the pipeline, leaves the pool here — before the "last use" bookkeeping of a reply that ended
static void release_failed(FE* e, int sid, int ppb_row, int ppb_i0) {
    Slot& q = e->sl.at(sid);
#include "release.inc"
}

// ppb_submit's cuts, for a planner that wants the largest batch
static void cut(FE* e, PpEngine& pp, FE::Pf& pf) {
    auto j = pf.job = std::make_shared<PpEngine::SrvJob>();
    j->slot = pf.slot;
    j->base = e->sl[pf.slot].base;
    j->ids = pf.ids;
    j->i0 = pf.i;
    j->n = pf.n;
    j->mtp = true;
    j->ngram = [](int, int, bf16*) {};
    int b = 10240 - PFM;
#include "cuts.inc"
}
static FE::Pf prompt(int slot, int n) {
    FE::Pf pf;
    pf.slot = slot;
    pf.n = n;
    pf.ids.assign(n, 7);
    return pf;
}

struct Rig {  // the crash: slots 1 and 2 paused (148,962 and 68,698 tokens) for the 160,958-token start in slot 0
    Worker w0{0, 0.75}, w1{1, 0.80};  // the two cards' big-batch lines (start log)
    PpEngine pp{{&w0, &w1}};
    FE e;
    Conv c1, c2;
    Rig() {
        e.W = {&w0, &w1};
        e.ng = 2;
        e.sl.resize(4);
        c1.kv_n = 148962;
        c2.kv_n = 68698;
        e.sl[1].hist.resize(c1.kv_n);
        e.sl[2].hist.resize(c2.kv_n);
        e.sl[1].conv = &c1;
        e.sl[2].conv = &c2;
        e.sl[1].active = e.sl[1].paused = e.sl[2].active = e.sl[2].paused = true;
        e.sl[0].active = true;
        e.pf_slot = 0;
        EXPECT(e.ensure_region(0, 160958));
    }
    void resume() {
        EXPECT(e.unpause_slot(2, {0, 1, 2}));
        EXPECT(!e.unpause_slot(1, {0, 1, 2}));  // (no room next to the start and slot 2)
    }
    bool drain() {  // false: a CHECK fired, the process would end with every open request
        try {
            while (pp.th_.step()) {}
        } catch (const std::exception& ex) {
            printf("process abort: %s\n", ex.what());
            return false;
        }
        return true;
    }
};

int main() {
    {   // the start's batches are queued, slot 2 comes back after the first one, the others run: each still has its room on both cards
        Rig r;
        FE::Pf pf = prompt(0, 160958);
        pf.cks = {8192, 16126};
        cut(&r.e, r.pp, pf);
        int big = 0, at = 0;
        for (int c : pf.job->cuts) { big = std::max(big, c - at); at = c; }
        const long long top0 = r.w0.kv_top_;
        r.pp.srv_submit(pf.job.get());
        EXPECT(r.pp.th_.step());  // stage 0 ran the first batch
        r.resume();
        printf("start: %zu batches of up to %d rows; pool top %lld -> %lld, room for tails at 16126: %d\n", pf.job->cuts.size(), big,
               top0, r.w0.kv_top_, r.w0.al_room(16126));
        EXPECT(r.w0.kv_top_ > top0 && !r.w0.al_room(16126));  // (the case is the one of the crash)
        EXPECT(r.drain());
        EXPECT(pf.job->done.load());
        EXPECT(pf.job->next == 42);
        EXPECT(r.w1.ran.size() == pf.job->cuts.size());
    }
    {   // FLASH_PP_POOL_CAP=0 (default): the batches are upstream's, cut for the job's own end; the same start then fails alone
        pool_cap_env = 0;
        Rig r;
        FE::Pf pf = prompt(0, 160958);
        pf.cks = {8192, 16126};
        cut(&r.e, r.pp, pf);
        int big = 0, at = 0;
        for (int c : pf.job->cuts) { big = std::max(big, c - at); at = c; }
        EXPECT(big > 6144);
        r.pp.srv_submit(pf.job.get());
        EXPECT(r.pp.th_.step());
        r.resume();
        EXPECT(r.drain());
        EXPECT(pf.job->done.load() && pf.job->no_room.load());
        pool_cap_env = 1;
    }
    {   // the second layer: a queued batch without room (cut by hand here) fails its own request, the next prompt runs
        Rig r;
        FE::Pf bad = prompt(0, 24318), good = prompt(3, 3000);
        bad.job = std::make_shared<PpEngine::SrvJob>();
        bad.job->ids = bad.ids;
        bad.job->n = bad.n;
        bad.job->mtp = true;
        bad.job->ngram = [](int, int, bf16*) {};
        bad.job->cuts = {8192, 16126, 20222, 24318};
        r.pp.srv_submit(bad.job.get());
        EXPECT(r.pp.th_.step());  // stage 0 ran the first batch, then the top rises
        r.resume();
        r.e.sl[3].base = r.w0.kv_top_ / 512;
        cut(&r.e, r.pp, good);
        r.pp.srv_submit(good.job.get());
        EXPECT(r.drain());
        EXPECT(bad.job->done.load() && good.job->done.load());
        EXPECT(r.w0.ran.size() == 2 && r.w0.ran.back() == std::make_pair(0, 3000));  // nothing of the bad prompt after its first batch
        EXPECT(good.job->next == 42);
        // its rows are no history and no checkpoint of it is kept; qe_start_finish_slot fails it (pp_no_room)
        bad.ckpos = {8192, 16126};
        bad.ckst = {std::make_shared<State>(), std::make_shared<State>()};
        ppb_finish(&r.e, bad);
        EXPECT(bad.pp_no_room && bad.i == bad.n && !bad.job);
        EXPECT(r.e.sl[0].hist.empty() && r.e.n_ck == 0 && r.e.n_pin == 0);
        ppb_finish(&r.e, good);
        EXPECT(!good.pp_no_room && !good.pp_nf && good.nxt == 42 && (int)r.e.sl[3].hist.size() == 3000);
    }
    {   // [pause-room] a no-room failure keeps the archive: the request fails, its conversation stays, and the retry's
        // prefill starts past the archived rows instead of recomputing the prompt
        Rig r;
        FE::Pf bad = prompt(0, 24318);
        bad.job = std::make_shared<PpEngine::SrvJob>();
        bad.job->ids = bad.ids;
        bad.job->n = bad.n;
        bad.job->mtp = true;
        bad.job->ngram = [](int, int, bf16*) {};
        bad.job->cuts = {8192, 16126, 20222, 24318};
        r.pp.srv_submit(bad.job.get());
        EXPECT(r.pp.th_.step());  // its first batch ran, the pool top rose
        r.resume();
        EXPECT(r.drain());
        EXPECT(bad.job->no_room.load());
        bad.ckpos = {8192};
        bad.ckst = {std::make_shared<State>()};
        ppb_finish(&r.e, bad);  // no history, no checkpoints of it, pp_no_room
        EXPECT(bad.pp_no_room && bad.i == bad.n && !bad.job);
        Conv c0;  // the conversation the slot held: 8,192 rows archived before the prompt
        c0.id = 7, c0.kv_n = 8192, c0.slot = 0;
        r.e.sl[0].conv = &c0;
        r.e.arch.push_back(&c0);
        r.e.fail_slot(0, "no room in the KV pool for a prefill batch of the prompt; send the request again", true);
        release_failed(&r.e, 0, -1, -1);
        EXPECT(r.e.n_forget == 0 && r.e.n_drop_source == 0);  // (a NaN fault forgets: the block below)
        EXPECT(r.e.n_evict == 1 && !r.e.evict_write);
        EXPECT(r.e.evict_why == "no room in the KV pool for a prefill batch (the archive keeps its rows)");
        EXPECT(r.e.arch.size() == 1 && r.e.arch[0] == &c0 && r.e.arch[0]->kv_n == 8192);
        // the retry resumes where the archive ends: its first batch starts past those rows, not at row 0
        const int archived = r.e.arch.empty() ? 0 : r.e.arch[0]->kv_n;
        EXPECT(archived == 8192);
        FE::Pf again = prompt(0, archived + 3000);
        again.i = archived;
        EXPECT(r.e.ensure_region(0, again.n));
        cut(&r.e, r.pp, again);
        r.w0.ran.clear();
        r.pp.srv_submit(again.job.get());
        EXPECT(r.drain());
        ppb_finish(&r.e, again);
        EXPECT(!again.pp_no_room && !again.job && again.nxt == 42);
        EXPECT(!r.w0.ran.empty() && r.w0.ran.front().first == archived);
        printf("no room: the retry ran %zu batch(es), its first at row %d; the archive kept %d rows\n", r.w0.ran.size(),
               r.w0.ran.empty() ? -1 : r.w0.ran[0].first, archived);
    }
    {   // the negative control: a NaN fault still forgets its conversation and drops what it resumed from
        Rig r;
        Conv c0;
        c0.id = 7, c0.kv_n = 8192, c0.slot = 0;
        r.e.sl[0].conv = &c0;
        r.e.arch.push_back(&c0);
        r.e.sl[0].f_st = std::make_shared<State>();
        r.e.sl[0].f_segs.push_back(std::make_shared<Seg>());
        r.e.fail_slot(0, "non-finite values in the forward (prefill, slot 0, position 8192)", false);
        release_failed(&r.e, 0, -1, -1);
        EXPECT(r.e.n_forget == 1 && r.e.n_drop_source == 1);
        EXPECT(r.e.n_evict == 1 && r.e.evict_write && r.e.evict_why == "fault (NaN guard)");
        EXPECT(r.e.arch.empty());
    }
    printf(fails ? "%d FAILED\n" : "qfn_pause_room_unit: OK\n", fails);
    return fails != 0;
}
