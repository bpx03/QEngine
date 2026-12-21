// The worker of the server's library: decode loop, prompts, step calls. Rules: capi_srv.h.
#include "capi_srv.h"
#include "../../common/drv_gate.h"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace m5 {

std::atomic<void (*)(const char*)> exit_hook{nullptr};
[[noreturn]] void exit_broken(const char* what) {
    static char reason[640];
    snprintf(reason, sizeof reason, "Mistral 5 engine: a card has stopped, the process has to be restarted: %s", what);
    fprintf(stderr, "mistral5: %s\n", reason);
    fflush(stderr);
    if (void (*f)(const char*) = exit_hook.exchange(nullptr)) {
        static std::atomic<bool> done{false};
        const char* lim = getenv("QE_EXIT_HOOK_S");
        std::thread([f] { f(reason); done = true; }).detach();
        for (int i = 0; i < (lim ? atof(lim) : 5.) * 100 && !done; i++) usleep(10000);
    }
    fprintf(stderr, "mistral5: exiting (code 75) so the server can be restarted\n");
    fflush(stdout), fflush(stderr);
    _exit(75);
}

void Handle::call(const std::function<void()>& f) {
    bool done = false;
    std::unique_lock<std::mutex> l(mu);
    jobs.push_back({&f, &done});
    wake();
    news.wait(l, [&] { return done; });
}
void Handle::loop() {
    std::unique_lock<std::mutex> l(mu);
    std::vector<Slot*> r;
    auto retry = std::chrono::steady_clock::now();     // the next try to map lent pages again (owed)
    while (!quit) {
        woken = false;
        if (!jobs.empty()) {
            auto [f, done] = jobs.front();
            jobs.pop_front();
            l.unlock();
            { qe_drv::Step g; (*f)(); }
            const bool dead = e && e->broken();
            l.lock();
            *done = true;
            news.notify_all();
            if (dead) l.unlock(), exit_broken("in a call");
            continue;
        }
        // lent pages whose mapping failed: again every 100 ms, also while replies run (a reply that waits for a page, starved, is not
        // runnable; with another reply decoding, a retry only while nothing runs left it waiting until all others ended, review 7 M5)
        if (owed && std::chrono::steady_clock::now() >= retry) {
            l.unlock();
            { qe_drv::Step g; take_back(); }
            l.lock();
            retry = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            continue;
        }
        r.clear();
        for (Slot& x : s) if (x.runnable()) r.push_back(&x), x.in_round = true;
        if (r.empty() && nparks) { l.unlock(); resume_parked(); l.lock(); }   // parked replies go on when the pool has room again
        if (r.empty() && owed) {
            work.wait_until(l, retry, [&] { return woken; });
            continue;
        }
        if (r.empty()) { work.wait(l, [&] { return woken; }); continue; }
        l.unlock();
        {
            qe_drv::Step g;
            std::erase_if(r, [&](Slot* x) { return !grow(*x); });
            std::erase_if(r, [](Slot* x) { return x->parked; });   // a reply that grew before another's park took it out
            if (nparks) resume_parked();                   // after the running ones took their pages: before, a parked reply came back into the page it had made free for another one, and was parked again
            if (r.size() == 1) round(*r[0]); else if (!r.empty()) batch(r);
        }
        l.lock();
    }
}

void Handle::leave(Slot& x) {
    if (BatchSeq* q = e->batch_at(x.id)) x.g.drafts = q->dr, x.g.conf = q->conf, e->batch_drop(x.id);
}
void Handle::plan(Slot& x) {
    x.g.masks = nullptr;
    if (!x.constrained) return;
    x.g.masks = x.masks.data();
    const int n = std::min({std::max(x.io[16], 0), 7, IO - 17, cfg.rows - 1});
    std::vector<int> d(x.io + 17, x.io + 17 + n);
    size_t same = 0;
    while (same < d.size() && same < x.g.drafts.size() && same < x.g.conf.size() && d[same] == x.g.drafts[same]) same++;
    x.g.conf.resize(same), x.g.conf.resize(d.size(), 0.f);
    x.g.drafts = std::move(d);
}
bool Handle::hooks(Slot& x, int before) {
    if (before >= 64 || x.given < 64) return false;
    if (x.no == nan_at) leave(x), e->poison(x.id);
    return x.no == dead_at;
}
void Handle::read_logits(Slot& x, int first, int n) {
    if (!x.capture) return;
    x.logits.resize(n);
    for (int i = 0; i < n; i++) { const float f = e->logits(first + i, x.logits[i]); for (float& v : x.logits[i]) v *= f; }
}
void Handle::in_reply(Slot& x) {                           // now and then a state, see capi_srv.h
    if (x.given - x.saved_at >= CK_REPLY_EVERY) x.saved_at = x.given, keep(x, Saved::reply);
}
void Handle::done(Slot& x) {
    x.in_round = false;
    if (!x.constrained) return;
    x.io[0] = (int)x.g.drafts.size();
    std::copy(x.g.drafts.begin(), x.g.drafts.end(), x.io + 1);
    x.io[16] = 0;
}
void Handle::stop_if_dead(bool dead, const std::string& err) {
    if (!dead && !e->broken()) return;
    std::unique_lock<std::mutex> l(mu);
    news.wait_for(l, std::chrono::seconds(1), [&] { for (Slot& x : s) if (!x.q.empty()) return false; return true; });
    l.unlock();
    exit_broken(err.c_str());
}
static void ready(Gen& g) {                                // on the worker: a step is committed
    Slot& x = *(Slot*)g.user;
    std::lock_guard<std::mutex> l(x.h->mu);
    x.q.insert(x.q.end(), g.out.begin(), g.out.end());
    x.toks.insert(x.toks.end(), g.out.begin(), g.out.end());
    x.given += (int)g.out.size();
    g.out.clear();
    if (x.h->waiting && !x.constrained) x.h->news.notify_all();
}
void Handle::round(Slot& x) {
    leave(x), plan(x);
    Gen& g = x.g;
    g.ready = ready, g.user = &x;
    const SpecStats was = g.st;
    const int before = x.given;
    std::string err;
    bool more = false, dead = false;
    try { more = e->round(g), read_logits(x, 0, x.given - before), dead = hooks(x, before); if (more) in_reply(x); } catch (const std::exception& ex) { err = ex.what(); }
    if (dead) err = "test: a stopped card";
    {
        std::lock_guard<std::mutex> l(mu);
        const long long lkd = g.st.lk_drafts - was.lk_drafts, lkh = g.st.lk_held - was.lk_held;
        x.st[0] += g.st.steps - was.steps, x.st[1] += g.st.rows - was.rows - (g.st.steps - was.steps) - lkd, x.st[2] += g.st.tokens - was.tokens - (g.st.steps - was.steps) - lkh;
        x.st[3] += lkd, x.st[4] += lkh;
        if (!err.empty()) x.fault = err, x.ended = true;
        else if (!more) x.ended = true;
        done(x);
        news.notify_all();
    }
    stop_if_dead(dead, err);
}
void Handle::reply_begins(Slot& x) {
    Gen& g = x.g;
    g.seq = x.id, g.tok = x.ids.back(), g.left = cfg.ctx, g.o = SpecOpt{}, g.o.eos = EOS, g.o.depth = std::min(std::max(x.k, 0), cfg.mtp);
    x.no = ++starts, x.given = 0, g.st = SpecStats{};
    g.drafts.clear(), g.conf.clear(), g.out.clear(), x.io[16] = 0;
    e->lookup(x.id, x.toks.data(), (int)x.toks.size(), !x.no_lookup);   // Config::lookup: the prompt is the history of the copies
    if (x.fault.empty()) {
        try { e->sampling(x.id, x.sp); } catch (const std::exception& ex) { x.fault = ex.what(); }
    }
}
// The first rounds of prompts that are in: one batch step, as their replies' later steps; the text is the one each has alone
void Handle::first_rounds(const std::vector<Slot*>& v) {
    std::vector<Slot*> r;
    for (Slot* x : v) {
        reply_begins(*x);
        x->pre = true;
        if (x->fault.empty()) r.push_back(x);
    }
    if (r.size() == 1) round(*r[0]); else if (!r.empty()) batch(r);
}
void Handle::batch(const std::vector<Slot*>& r) {
    std::vector<int> before(s.size());
    std::string err;
    bool dead = false;
    auto give = [&](const std::vector<BatchOut>& out) {    // a step is committed
        std::lock_guard<std::mutex> l(mu);
        for (const BatchOut& o : out) {
            Slot& x = s[o.seq];
            x.q.insert(x.q.end(), o.toks.begin(), o.toks.end()), x.toks.insert(x.toks.end(), o.toks.begin(), o.toks.end());
            x.given += (int)o.toks.size(), x.g.left -= (int)o.toks.size();
            if (!o.toks.empty()) x.g.tok = o.toks.back();
            x.st[0]++, x.st[o.lk ? 3 : 1] += o.rows - 1, x.st[o.lk ? 4 : 2] += std::max((int)o.toks.size() - 1, 0);
        }
        if (waiting) news.notify_all();
    };
    std::vector<BatchOut> out;
    try {
        for (Slot& x : s) if (BatchSeq* q = e->batch_at(x.id)) q->hold = true;
        for (Slot* x : r) {
            before[x->id] = x->given;
            if (x->constrained) leave(*x);
            if (BatchSeq* q = e->batch_at(x->id)) { q->hold = false; continue; }
            plan(*x);                                      // also without masks: those of a constraint that has ended must not stay
            if (x->g.left > 0 && e->room(x->id) > 0) { e->batch_add(x->g); continue; }
            BatchOut o{x->id};
            o.end = true, o.stop = x->g.left > 0 ? Stop::context : Stop::length;
            out.push_back(o);
        }
        for (BatchOut& o : e->batch_step(cfg.mtp, give)) read_logits(s[o.seq], o.first, (int)o.toks.size()), out.push_back(std::move(o));
        for (BatchOut& o : out) if (!o.end) dead |= hooks(s[o.seq], before[o.seq]), in_reply(s[o.seq]);
    } catch (const std::exception& ex) { err = ex.what(); }
    if (dead) err = "test: a stopped card";
    {
        std::lock_guard<std::mutex> l(mu);
        for (BatchOut& o : out) {
            Slot& x = s[o.seq];
            if (o.bad) x.fault = "NaN or Inf in a reply; the sequence cannot go on, a reset clears it";
            if (o.end) x.ended = true, x.g.stop = o.stop, x.g.drafts.clear(), x.g.conf.clear();
        }
        for (Slot* x : r) {
            if (!err.empty()) x->fault = err, x->ended = true;
            if (x->constrained) leave(*x);
            done(*x);
        }
        news.notify_all();
    }
    stop_if_dead(dead, err);
}

int Handle::take(Slot* const* v, int n, int* out, int* cnt) {
    std::unique_lock<std::mutex> l(mu);
    bool locked = false;
    for (int i = 0; i < n; i++) if (Slot* x = v[i]) {
        if (x->state == Slot::ready) x->state = Slot::running;
        if (x->state == Slot::running && x->lockstep() && !x->served()) x->want = locked = true;
    }
    auto have = [&] {
        bool any = false, all = true, on = false;
        for (int i = 0; i < n; i++) if (Slot* x = v[i]; x && x->state == Slot::running) on = true, any |= x->served(), all &= !x->want || x->served();
        return !on || (any && all);
    };
    if (!have() || locked) {
        waiting = true;
        wake();
        // Every reply asked for is parked: only the pages of others bring them back, perhaps those of a prompt that this very thread has to go on with. Not longer than a moment then
        auto parked = [&] { bool on = false; for (int i = 0; i < n; i++) if (Slot* x = v[i]; x && x->state == Slot::running) { if (!x->parked || x->served()) return false; on = true; } return on; };
        while (!have()) {
            if (!parked()) news.wait(l, [&] { return have() || parked(); });
            else if (!news.wait_for(l, std::chrono::milliseconds(20), have)) break;
        }
        waiting = false;
    }
    int sum = 0;
    bool more = false;
    for (int i = 0; i < n; i++) {
        cnt[i] = 0;
        Slot* x = v[i];
        if (!x || x->state != Slot::running) continue;
        x->want = false;
        if (x->constrained && x->in_round) continue;
        for (; cnt[i] < OUTMAX && !x->q.empty(); cnt[i]++) out[i * OUTMAX + cnt[i]] = x->q.front(), x->q.pop_front();
        sum += cnt[i];
        if (!cnt[i] && x->ended && !x->told) {             // why there is nothing more: for qe_slot_fault
            if (x->fault.empty() && x->g.stop == Stop::context) x->fault = "KV pool full: this conversation reached its context of " + std::to_string(cfg.ctx) + " rows";
            if (!x->fault.empty()) x->told = true, faults++;
        }
        more |= !x->lockstep();
    }
    if (more) wake();                           // the worker may have stopped at AHEAD tokens
    return sum;
}

}  // namespace m5
