// [pause-room] the interleaving the pipeline lets through between two C API calls.
//
// ppb_finish files a job whose micro-batches had no room (SrvJob::no_room): the rows that ran are no history and no
// checkpoint of the prompt, and the request is meant to fail at qe_start_finish_slot (capi_prefill.inc). But qe_release
// runs between the two -- its client left, or the scheduler cut the reply -- and it drops every Pf of the slot without
// asking whether the prompt was already filed no-room. qe_start_finish_slot then finds no Pf, returns -1 and fails
// nothing: the slot stays in the pool with its conversation, whose history is missing the rows the stages ran.
//
// The engine's own code runs here. ppb_finish, qe_release (up to the point where a prompt that finished normally would
// be put back idle) and qe_start_finish_slot (its guard and its no-room failure) are cut out of the sources by
// CMakeLists.txt and included verbatim; the workers, the stage queues and the slot's decode bookkeeping are stubs.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
static int env_int(const char*, int d) { return d; }
typedef uint16_t bf16;

struct Worker {  // one card: only what the code cut out of the engine calls on it
    struct BiasMap {};
    void ec_verify(const char*) {}
    void set_constrained(int, bool) {}
    void set_ban(int, const void*, int) {}
};

struct PpEngine {
#include "job.inc"  // SrvJob, from exchange_pp.h
    // the job's micro-batches are gone by the time this test runs (ppb_finish filed it): never reached here
    int srv_cancel(SrvJob* j) { return j ? j->n : 0; }
};

struct Seg { int t0 = 0, t1 = 0; };
struct State { int pos = 0, prev_m = 0, kind = 0; bool pend = false, sealed = false; int sum = 0; };
struct Conv { int kv_n = 0; std::vector<std::shared_ptr<Seg>> segs; };
struct Slot {
    int base = 0, cap = 0;
    bool active = false, paused = false, fault = false, fault_keep = false, con = false, ban = false;
    std::vector<int> hist;
    Conv* conv = nullptr;
    std::shared_ptr<const Worker::BiasMap> bias;
};
struct PpHy { int st = 0, slot = 0; };  // FLASH_PAR=pp_prefill: null here (the prompt runs through PpEngine)

struct FE {
    struct Pf {
        int slot = 0, i = 0, n = 0, nxt = -1;
        std::vector<int> ids, cks, ckpos, drafts;
        std::vector<std::shared_ptr<State>> ckst;
        std::shared_ptr<PpEngine::SrvJob> job;
        bool pp_nf = false, pp_no_room = false, multi_end = false;
    };
    std::vector<Slot> sl;
    std::vector<Worker*> W;
    std::list<Pf> pfs;  // the prompts in flight (capi_state.inc)
    int ng = 1, k = 0, cs = 0, last_pf_slot = 0;
    bool batch_api = true, log = false;
    long long ppb_jobs = 0, ppb_tok = 0;
    double ppb_ms = 0;
    std::function<void(int)> job;
    PpEngine* ppb = nullptr;
    PpHy* pph = nullptr;
    int evicted = 0, failed = 0;  // what the test watches: how the slot ends
    std::string fail_msg;
    void run(const char*) { for (int r = 0; r < ng; r++) job(r); }
    void each(const std::function<void(Worker*)>& fn, const char*) { if (!W.empty()) fn(W[0]); }
    void drain() {}
    void rebind() {}
    void update_top() {}
    void pp_drop() {}
    void ppb_quiesce(int, bool) {}
    void add_ck(Conv*, const std::shared_ptr<State>&) {}
    void pin_prefix(int, int, const std::shared_ptr<State>&) {}
    void arch_verify(State&, const char*, int) {}
    Pf* pf_of(int slot) {  // (capi_state.inc: the prompt in flight on slot)
        if (pfs.empty()) return nullptr;
        if (slot < 0 || !batch_api) return &pfs.back();
        for (auto& x : pfs)
            if (x.slot == slot) return &x;
        return nullptr;
    }
    void fail_slot(int s, const std::string& msg, bool keep = false) { failed++; fail_msg = msg; sl[s].fault = true; }
    void evict_slot(int, bool, const char*) { evicted++; }  // (the slot leaves the pool: no archive write)
};

static bool bias_set(FE*, int, const std::shared_ptr<const Worker::BiasMap>&) { return true; }
static bool arch_check_on() { return false; }
static int arch_sum(const State&) { return 0; }
static int ck_kind(const FE*, const FE::Pf&, int) { return 1; }

#include "finish.inc"  // ppb_finish (capi_pp.inc), verbatim

#include "release.inc"  // qe_release (capi_step.inc), verbatim up to the tail below
    // (the rest of qe_release is a prompt that finished normally: q.fault / q.paused / the decode bookkeeping reset.
    // Neither is this case -- the prompt was filed no-room -- so the slot goes out of the -2 branch above.)
    q.active = false;
}

#include "finish_slot.inc"  // qe_start_finish_slot (capi_prefill.inc): its guard and its no-room failure, verbatim
    return 0;  // (the rest hands out the first token: not reached when the guard or the no-room branch returns)
}

static FE::Pf prompt(int slot, int n) {
    FE::Pf pf;
    pf.slot = slot;
    pf.n = n;
    pf.ids.assign(n, 7);
    return pf;
}

struct Rig {  // one slot generating, its conversation already 4,096 rows long
    Worker w;
    PpEngine pp;
    FE e;
    Conv c;
    Rig() {
        e.W = {&w};
        e.ng = 1;
        e.sl.resize(2);
        e.ppb = &pp;
        e.cs = 0;
        c.kv_n = 4096;
        e.sl[0].hist.resize(c.kv_n);
        e.sl[0].conv = &c;
        e.sl[0].active = true;
    }
};

int main() {
    {   // ppb_finish files the no-room job, qe_release runs before the first token, then qe_start_finish_slot
        Rig r;
        FE::Pf pf = prompt(0, 8192);
        pf.job = std::make_shared<PpEngine::SrvJob>();
        pf.job->ids = pf.ids;
        pf.job->i0 = pf.i;
        pf.job->n = pf.n;
        pf.job->mtp = true;
        pf.job->ngram = [](int, int, bf16*) {};
        pf.job->no_room = true;  // a micro-batch had no room next to the KV rows in use: the rest did not run
        r.e.pfs.push_back(std::move(pf));
        FE::Pf& in = r.e.pfs.back();
        ppb_finish(&r.e, in);  // the stage thread files it: no history, no checkpoint, no job left
        EXPECT(in.pp_no_room && in.i == in.n && !in.job);
        EXPECT(r.e.sl[0].hist.size() == 4096);  // (the conversation's earlier rows only, none of the prompt)
        qe_release(&r.e, 0);
        const int rc = qe_start_finish_slot(&r.e, 0);
        printf("qe_release between ppb_finish and qe_start_finish_slot: rc %d, evicted %d, failed %d, hist %zu, "
               "conversation %s\n",
               rc, r.e.evicted, r.e.failed, r.e.sl[0].hist.size(), r.e.sl[0].conv ? "kept" : "gone");
        // the slot ends failed or gone -- never live with a history missing the rows the stages ran
        EXPECT(r.e.evicted == 1 || r.e.failed == 1);
        EXPECT(r.e.sl[0].hist.size() == 4096);  // the prompt's rows are no history whichever way it ends
    }
    printf(fails ? "%d FAILED\n" : "pause_room_unit: OK\n", fails);
    return fails != 0;
}