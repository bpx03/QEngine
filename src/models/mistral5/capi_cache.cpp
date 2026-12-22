// Pages and archive of the server's conversations: start, growth, saved states, end. Rules: capi_srv.h; the archive: capi_archive.h; the copies: Engine::move (step_pool.cuh).
#include "capi_srv.h"

#include <cstdio>
#include <cstdlib>

namespace m5 {

// ---- the copier: one thread, one queue, so a copy back waits for the copy out it needs
void Handle::post(Job&& j) {
    std::lock_guard<std::mutex> l(mu);
    copies.push_back(std::move(j)), pending++;
    copy_work.notify_one();
}
void Handle::copier() {
    std::unique_lock<std::mutex> l(mu);
    while (true) {
        copy_work.wait(l, [&] { return quit || !copies.empty(); });
        if (copies.empty()) return;
        Job j = std::move(copies.front());
        copies.pop_front();
        l.unlock();
        const auto t0 = std::chrono::steady_clock::now();
        try { if (!j.v.empty() || j.after) e->move(j.v, j.out, j.after.get()); }   // nothing to copy: still behind the work already issued, which writes to the pages that go back
        catch (const std::exception& x) { exit_broken(x.what()); }
        if (j.out) for (Blob& b : j.blobs) b->written();
        static const bool log = getenv("M5_CACHE_LOG");      // a line per conversation that is saved or restored
        if (j.log && log) fprintf(stderr, "mistral5: slot %d: %s %d tokens, %.1f MB in %.1f ms\n", j.slot, j.out ? "saved" : "restored", j.log, j.bytes / 1e6, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        j.after.reset(), j.blobs.clear();
        l.lock();
        pool.give(j.pages);
        if (j.warm) for (Warm& w : warm) if (w.busy && w.c.lock() == j.warm) w.busy = false;
        j.warm.reset();
        if (!j.out && s[j.slot].req == j.req) s[j.slot].loading = false;   // a request released before its copy back ended: not the next one's
        for (Slot& x : s) x.starved = false;
        pending--;
        wake(), news.notify_all();
    }
}

bool Handle::cool() {
    auto v = warm.end();
    for (auto i = warm.begin(); i != warm.end() && (v == warm.end() || !v->c.expired()); ++i) if (!i->busy && (v == warm.end() || i->c.expired())) v = i;
    if (v == warm.end()) return false;
    pool.give(v->pages), warm.erase(v), warm_out++;
    return true;
}
std::deque<Warm>::iterator Handle::warm_for(const Conv& c, int rows, int& have) {
    auto v = warm.end();
    have = 0;
    for (auto w = warm.begin(); w != warm.end(); ++w) {
        const auto o = w->c.lock();
        if (o.get() == &c) { have = rows; return w; }
        const int same = o && !w->busy ? std::min(same_rows(*o, c), rows) / KVPG * KVPG : 0;
        if (same > have && (int)o->toks.size() - same <= SIDE_ROWS) v = w, have = same;
    }
    return v;
}
KvPool Handle::if_cool(const Conv* mine) const {
    KvPool p = pool;
    for (const Warm& w : warm) if (!w.busy || (mine && w.c.lock().get() == mine)) { PageSet q = w.pages; p.give(q); }
    return p;
}

static int held_by(int rows, int page) { return std::min(KVPG, rows - page * KVPG); }   // of the first `rows` positions, those in that page
static void state_moves(std::vector<Engine::Move>& v, const std::array<int, SPG>& pages, int pos, char* host, size_t bytes) {
    for (int g = 0; g < SPG; g++) v.push_back({pages[g], 0, pos, host + g * (bytes / SPG)});
}

// Pages lent to the vision encoder that it has given back, but the driver could not map again then: mapped now, into the pool, the replies that waited go on
bool Handle::take_back() {
    if (!owed) return true;
    if (!e->remap_pages(lend_card)) return false;
    std::lock_guard<std::mutex> l(mu);
    pool.unlend(), owed = false, lend_card = -1;
    for (Slot& y : s) y.starved = false;
    wake(), news.notify_all();
    return true;
}

// K/V in host RAM: the host rows of a pool that has been all free for unpin_s seconds go back to the system (a 1M conversation left 4.7 GB pinned). On the worker, between rounds.
void Handle::idle_unpin() {
    if (!e || !cfg.kv_ram) return;
    {
        std::lock_guard<std::mutex> l(mu);
        const auto now = std::chrono::steady_clock::now();
        const KvPool p = warm.empty() ? pool : if_cool();
        if (p.left() != p.total() || pending || !jobs.empty() || owed) { busy_at = now, unpinned = false; return; }
        if (unpinned || std::chrono::duration<double>(now - busy_at).count() < unpin_s) return;
        while (cool()) {}
        unpinned = true;
    }
    call([this] { e->host_unpin(0); });   // page 0's slab stays (the spare's rows)
}

bool Handle::start(Slot& x, int system) {
    take_back();
    const int n = (int)x.ids.size();
    const Hit hit = ar->on() ? ar->find(x.ids.data(), n, true, x.sel) : Hit{};
    const int c = hit.st.pos;
    Warm mine;                                             // its pages are still in the pool
    bool kept = false;
    int have = 0;                                          // rows in them that are right
    {
        std::unique_lock<std::mutex> l(mu);
        for (const Slot& y : s) if (y.parked) return false;   // a parked reply goes on first (as the 27B's paused ones)
        if (!admits(n, alone(&x), hit.c.get())) return false;
        const int rows = std::min(n + START_ROWS, cfg.ctx);
        if (const auto w = c ? warm_for(*hit.c, c, have) : warm.end(); w != warm.end()) mine = std::move(*w), warm.erase(w), kept = true;
        if (kept) {
            KvPool p = if_cool();                          // can its pages grow at all, were the others gone? Not if its own state lies in the way (uneven split)
            PageSet q = mine.pages;
            if (!p.grow(q, rows)) {
                const Conv* c0 = hit.c.get();
                if (mine.busy && !alone(&x)) { warm.push_back(std::move(mine)); return false; }   // others run: the server asks again, they do not stand still for the copy
                if (mine.busy) {                           // the copy to the archive still reads them: behind it they can go
                    warm.push_back(std::move(mine)), mine = Warm{};
                    const auto at = [&] { return std::find_if(warm.begin(), warm.end(), [&](const Warm& w) { return w.c.lock().get() == c0; }); };
                    news.wait(l, [&] { const auto w = at(); return w == warm.end() || !w->busy; });
                    if (const auto w = at(); w != warm.end()) mine = std::move(*w), warm.erase(w);
                }
                pool.give(mine.pages), mine = Warm{}, kept = false, have = 0;   // it starts anew from its copy
            } else if (!mine.busy) pool.shrink(mine.pages, std::min(mine.pages.kv.size(), (size_t)kv_pages(rows)));   // a prompt that leaves a long conversation early does not keep its room
        }
        const size_t had = mine.pages.kv.size();
        const bool ok = make_room([&] {                    // K/V in host RAM: no memory to pin counts as no room, the request waits
            return take_pages([&] { return kept ? pool.grow(mine.pages, rows) : pool.start(x.pages, rows); }, [&] { if (kept) pool.shrink(mine.pages, had); else pool.give(x.pages); }, kept ? mine.pages : x.pages);
        });
        if (!ok) { if (kept) warm.push_back(std::move(mine)); return false; }
        if (kept) x.pages = std::move(mine.pages), warm_hits++;
        x.req++, x.loading = false, x.order = ++nstart;
    }
    e->give(x.id, x.pages), e->begin(x.id, c);
    if (!steer.empty()) e->steer(x.id, x.sel.on() ? Steer{x.sel.vec, x.sel.mode, x.sel.lo, x.sel.hi, x.sel.scale} : Steer{});
    x.toks = x.ids, x.pos = x.reused = c, x.from = hit.c, x.saved_at = 0;
    x.base.clear(), x.saved.clear();
    x.system = system / 32 * 32, x.stops = ar->on() ? prompt_stops(n, c, system, hit.common) : std::vector<int>{}, x.part_at = c;
    if (!c) return true;
    Job j;
    j.slot = x.id, j.out = false, j.log = c, j.req = x.req;
    for (int i = kv_pages(have); i < kv_pages(c); i++) j.v.push_back({x.pages.kv[i], held_by(c, i), 0, hit.c->kv[i]->p}), j.blobs.push_back(hit.c->kv[i]), j.bytes += e->kv_bytes() / KVPG * held_by(c, i);
    const bool there = kept && c == (int)hit.c->toks.size() && mine.c.lock() == hit.c;   // the state on the cards is the one after the last row
    if (!there) state_moves(j.v, x.pages.st, c, hit.st.b->p, e->state_bytes()), j.blobs.push_back(hit.st.b), j.bytes += e->state_bytes();
    x.base.assign(hit.c->kv.begin(), hit.c->kv.begin() + c / KVPG);
    for (const Saved& q : hit.c->st) if (q.pos <= c) x.saved.push_back(q);
    if (there && !mine.busy) return true;                  // nothing to copy; else the job waits its turn behind the copy to the archive that still reads the pages
    { std::lock_guard<std::mutex> l(mu); x.loading = true; }
    post(std::move(j));
    return true;
}
int Handle::rows_for(int budget) const {
    if (budget <= 0) return 0;
    std::lock_guard<std::mutex> l(const_cast<std::mutex&>(mu));
    for (const Slot& x : s) if (x.state == Slot::running && !x.ended && x.lockstep()) return budget;
    return std::max(budget, BUSY_ROWS);
}
bool Handle::alone(const Slot* but) const { for (const Slot& x : s) if (&x != but && x.state != Slot::idle) return false; return true; }

// Pages for its next step. False: none are left now: it waits for a copy that gives some back, or the youngest running reply is parked (park, it may be this one), or, when it holds
// the only pages, its reply ends here with finish_reason length
bool Handle::grow(Slot& x) {
    if (x.parked) return false;                          // by another one's grow in this round: pages that it took now would be lost when it resumes
    const int rows = std::min(e->next_pos(x.id) + 8, cfg.ctx);
    if (kv_pages(rows) <= (int)x.pages.kv.size()) return true;
    Slot* v = nullptr;
    bool ok = false;
    {
        std::lock_guard<std::mutex> l(mu);
        const size_t had = x.pages.kv.size();
        // (K/V in host RAM: no memory to pin counts as a full pool; pages the engine was not given go back: the next grow takes them again and gives them, review 7 M3)
        if (!make_room([&] { return take_pages([&] { return pool.grow(x.pages, rows); }, [&] { pool.shrink(x.pages, had); }, x.pages); })) {
            x.in_round = false;
            if (pending || !pool.lent().empty()) { x.starved = true; return false; }   // pages come back from a copy or from the vision encoder
            v = victim(x);                               // the youngest running reply waits outside the pool (x itself if it is the youngest); its copy gives the pages back
            if (v && v != &x) x.starved = true;
        } else ok = true;
    }
    if (ok) { e->give(x.id, x.pages); return true; }
    if (v && park(*v)) return false;
    if (v && v != &x) { std::lock_guard<std::mutex> l(mu); x.starved = false; }
    {
        std::lock_guard<std::mutex> l(mu);
        x.fault = "KV pool full: no room for this sequence to grow next to the running ones", x.ended = true;
        fprintf(stderr, "mistral5: slot %d: %s (%d rows held); the reply ends with finish_reason length\n", x.id, x.fault.c_str(), e->next_pos(x.id));
        news.notify_all();
    }
    return false;
}

// K/V of the first n tokens for the archive: full pages that it has already are shared, the others join the job
std::vector<Blob> Handle::save_rows(Slot& x, int n, Job& j) {
    std::vector<Blob> kv;
    const size_t row = e->kv_bytes() / KVPG;
    for (int i = 0; i < kv_pages(n); i++) {
        const int h = held_by(n, i);
        if (i < (int)x.base.size() && h == KVPG) { kv.push_back(x.base[i]); continue; }
        kv.push_back(std::make_shared<HostBlob>(e->kv_bytes(), row * h));
        j.v.push_back({x.pages.kv[i], h, 0, kv.back()->p}), j.blobs.push_back(kv.back()), j.bytes += row * h;
        if (h == KVPG && i == (int)x.base.size()) x.base.push_back(kv.back());
    }
    return kv;
}
size_t Handle::new_bytes(const Slot& x, int n) const { return e->kv_bytes() / KVPG * (size_t)std::max(0, n - (int)x.base.size() * KVPG); }

// The state after the rows so far, by a copy in other pages of the pool, so that the conversation goes on at once. Left out where the pool or the host has no room
void Handle::keep(Slot& x, Saved::Kind kind) {
    const int at = e->next_pos(x.id);
    if (!ar->on() || at < 32 || !ar->fits(e->state_bytes() + (kind == Saved::system ? new_bytes(x, at) : 0))) return;
    Job j;
    { std::lock_guard<std::mutex> l(mu); if (!make_room([&] { return pool.take_st(j.pages.st); })) return; j.pages.on = true; }
    try {
        e->snapshot(x.id, j.pages.st);
        j.after = e->mark();                               // at once: without host memory below, the pages still go back only behind the snapshot
        Saved q{at, kind, std::make_shared<HostBlob>(e->state_bytes(), e->state_bytes())};
        j.slot = x.id, j.bytes = e->state_bytes();
        state_moves(j.v, j.pages.st, at, q.b->p, e->state_bytes()), j.blobs.push_back(q.b);
        x.saved.push_back(q), thin_states(x.saved, x.reused);
        if (kind == Saved::system) {                       // the shared part is an entry of its own: conversations that start while this one runs find it
            auto c = std::make_shared<Conv>();
            c->toks.assign(x.toks.begin(), x.toks.begin() + at), c->kv = save_rows(x, at, j), c->st = {q}, c->system = true, c->prompt = at, c->sel = x.sel;
            ar->put(c);
        }
    } catch (const std::bad_alloc&) { fprintf(stderr, "mistral5: no host memory for a saved state\n"); }
    post(std::move(j));
}

// ---- a reply that finds no free page: the youngest running reply waits outside the pool and goes on when pages are free (the 27B's pause through the archive,
// q27/kv_park.inc). Its rows and its state go to host memory like a finished conversation's, but into `held`, which the archive's eviction cannot drop.
Slot* Handle::victim(const Slot& x) {
    Slot* v = nullptr;
    int holders = 0;
    for (Slot& y : s) {
        if (!y.pages.on) continue;
        holders++;
        if (y.state == Slot::running && !y.ended && !y.parked && !y.loading && y.fault.empty() && (!v || y.order > v->order)) v = &y;
    }
    if (holders > 1) return v;
    // alone: the pool is all its own and its context is what fits; but its state may lie low (it started beside others), in the way of pages: parked, it comes back with a state at the end
    return v == &x && (int)x.pages.kv.size() + 1 + pool.st_pages() <= pool.total() ? v : nullptr;
}
bool Handle::park(Slot& v) {
    leave(v);
    const int n = e->next_pos(v.id);
    const size_t had = v.base.size();
    Job j;
    j.slot = v.id, j.log = n;
    try {
        auto c = std::make_shared<Conv>();
        c->toks.assign(v.toks.begin(), v.toks.begin() + n), c->kv = save_rows(v, n, j), c->prompt = (int)v.ids.size(), c->sel = v.sel;
        c->st.push_back({n, Saved::reply, std::make_shared<HostBlob>(e->state_bytes(), e->state_bytes())});
        state_moves(j.v, v.pages.st, n, c->st.back().b->p, e->state_bytes()), j.blobs.push_back(c->st.back().b), j.bytes += e->state_bytes();
        v.held = std::move(c), v.held_sp = e->sampling_of(v.id);
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "mistral5: slot %d: no host memory to keep a waiting reply of %d tokens\n", v.id, n);
        v.held.reset(), v.base.resize(had);                // its new pages were never written
        return false;
    }
    {
        std::lock_guard<std::mutex> l(mu);
        v.parked = true, v.parked_no = ++nparks, v.in_round = false, parks++;
        news.notify_all();                                 // Handle::take waits for tokens of it
    }
    j.pages = std::move(v.pages), v.pages = PageSet{};
    j.after = e->mark();
    e->give(v.id, v.pages);
    post(std::move(j));
    fprintf(stderr, "mistral5: slot %d: no free page for the running replies: this one (%d tokens) waits in host memory until pages are free\n", v.id, n);
    return true;
}
bool Handle::resume(Slot& v) {
    const int n = v.held->st.back().pos;
    {
        std::lock_guard<std::mutex> l(mu);
        if (!admits(n, alone(&v))) return false;
        if (!make_room([&] { return take_pages([&] { return pool.start(v.pages, std::min(n + START_ROWS, cfg.ctx)); }, [&] { pool.give(v.pages); }, v.pages); })) return false;
    }
    e->give(v.id, v.pages), e->begin(v.id, n);
    const Conv& c = *v.held;
    Job j;
    j.slot = v.id, j.out = false, j.log = n, j.req = v.req;
    for (int i = 0; i < kv_pages(n); i++) j.v.push_back({v.pages.kv[i], held_by(n, i), 0, c.kv[i]->p}), j.blobs.push_back(c.kv[i]), j.bytes += e->kv_bytes() / KVPG * held_by(n, i);
    state_moves(j.v, v.pages.st, n, c.st.back().b->p, e->state_bytes()), j.blobs.push_back(c.st.back().b), j.bytes += e->state_bytes();
    std::string err;
    try { e->sampling(v.id, v.held_sp); } catch (const std::exception& ex) { err = ex.what(); }   // the rule with its counts: penalties go on as before
    e->lookup(v.id, v.toks.data(), (int)v.toks.size(), !v.no_lookup);   // the history of the copies: prompt and reply so far
    {
        std::lock_guard<std::mutex> l(mu);
        v.loading = true, v.parked = false, v.starved = false, resumes++;
        if (!err.empty()) v.fault = err, v.ended = true;
    }
    v.held.reset();
    post(std::move(j));
    fprintf(stderr, "mistral5: slot %d: the waiting reply goes on (%d tokens back from host memory)\n", v.id, n);
    return true;
}
void Handle::resume_parked() {
    while (true) {
        Slot* v = nullptr;
        {
            std::lock_guard<std::mutex> l(mu);
            for (Slot& y : s) if (y.parked && y.held && (!v || y.parked_no < v->parked_no)) v = &y;
        }
        if (!v || !resume(*v)) return;
    }
}

// The request is over: the conversation goes to the archive, its pages go back to the pool when they are copied. The slot is free at once
void Handle::finish(Slot& x) {
    Job j;
    j.slot = x.id;
    const bool good = x.fault.empty() || x.fault.rfind("KV pool full", 0) == 0;
    const int n = x.pages.on ? e->next_pos(x.id) : 0;
    if (!good && x.from) {                                 // perhaps what it started from is broken: the next try computes it again
        if (x.fault.find("NaN or Inf") != std::string::npos) ar->drop_all(x.from, x.system);
        else if (++x.from->failed > 1) ar->drop(x.from);   // another fault, as a graph that could not be made, says nothing about the rows: once it may stay
    }
    if (good && ar->on() && n >= 32 && n > x.reused && e->alive(x.id)) {
        const bool exact = x.state == Slot::prompt || (x.ended && x.q.empty());   // else the engine is ahead of the text that the client has, and a state before it is needed
        if (exact) std::erase_if(x.saved, [&](const Saved& q) { return q.kind == Saved::reply && q.pos != x.reused; });   // (thin_states)
        const bool last = x.saved.empty() || (exact && x.saved.back().pos < n);   // the state as it is now, too
        try {
            if (ar->fits(new_bytes(x, n) + last * e->state_bytes())) {
                auto c = std::make_shared<Conv>();
                c->toks.assign(x.toks.begin(), x.toks.begin() + n), c->kv = save_rows(x, n, j), c->prompt = x.state == Slot::prompt ? 0 : (int)x.ids.size(), c->st = x.saved, c->sel = x.sel;
                if (last) {
                    c->st.push_back({n, Saved::reply, std::make_shared<HostBlob>(e->state_bytes(), e->state_bytes())});
                    state_moves(j.v, x.pages.st, n, c->st.back().b->p, e->state_bytes()), j.blobs.push_back(c->st.back().b), j.bytes += e->state_bytes();
                }
                j.log = n, j.warm = c;
                ar->put(c);
            }
        } catch (const std::bad_alloc&) { fprintf(stderr, "mistral5: no host memory for a conversation of %d tokens\n", n); j.v.clear(), j.blobs.clear(), j.log = 0, j.warm.reset(); }
    }
    if (x.pages.on) {
        if (!keep_warm) j.warm.reset();
        if (j.warm) { std::lock_guard<std::mutex> l(mu); warm.push_back({j.warm, std::move(x.pages)}); }
        else j.pages = std::move(x.pages);
        x.pages = PageSet{};
        j.after = e->mark();
        e->give(x.id, x.pages);
        post(std::move(j));
    }
    x.saved.clear(), x.base.clear(), x.from.reset(), x.toks.clear();
    if (x.parked) { std::lock_guard<std::mutex> l(mu); x.parked = false; }   // its client left while it waited outside the pool
    x.held.reset();
}

// The rest of a prompt goes in as rows of steps if it is short. Steps round otherwise than a chunk, so this must not depend on how the prompt was cut, by the budget, the other prompts or a stop where
// it leaves another conversation: only behind the state that the request started from, and behind its system part, where a later request with the same one starts.
// Test: tests/mistral5_review7_grow.sh tree cuts
bool Handle::by_steps(const Slot& x) const {
    return (int)x.ids.size() - 1 - x.pos <= FEED && (x.pos == x.reused || (x.pos == x.system && std::binary_search(x.stops.begin(), x.stops.end(), x.system)));
}
// Tokens that are sure to follow a piece that ends at `to` before anybody reads the drafter's rows: none where a state is kept (piece_done), as another prompt may start there.
// A prompt given up between pieces leaves its last state without these rows (finish): a prompt that goes on there gets worse drafts for up to 2,048 tokens, never another text
int Handle::rest_of(const Slot& x, int to, int end) const { return ar->on() && part_here(to, (int)x.ids.size(), x.part_at) ? 0 : end - to; }
bool Handle::prompt(Slot& x, int budget) {
    const int n = (int)x.ids.size() - 1, at = x.pos;
    if (at >= n || !x.fault.empty()) return true;
    int to;
    try {
        if (by_steps(x)) {
            to = n;
            e->feed(x.id, {x.in() + at, x.in() + to}, x.in()[to]);
        } else {
            const auto stop = std::upper_bound(x.stops.begin(), x.stops.end(), at);
            const int end = stop == x.stops.end() ? n : *stop, b = budget > 0 ? std::max(rows_for(budget) / 32 * 32, 32) : end;
            to = piece_end(at, end, b);
            e->prefill_more(x.id, x.in() + at, to - at, x.in()[to], rest_of(x, to, end));
        }
        piece_done(x, to);
    } catch (const std::exception& ex) { x.fault = ex.what(); return true; }
    return to == n;
}
void Handle::piece_done(Slot& x, int to) {
    static const bool log = getenv("M5_CACHE_LOG");          // where a prompt was cut: texts can differ with the cuts (AGENTS.md, "Prefill: chunks start anywhere")
    if (log) fprintf(stderr, "mistral5: slot %d: prompt rows %d..%d of %d\n", x.id, x.pos.load(), to, (int)x.ids.size() - 1);
    x.pos = to;
    if (std::binary_search(x.stops.begin(), x.stops.end(), to)) keep(x, to == x.system ? Saved::system : Saved::part);
    else if (to == (int)x.ids.size() - 1) keep(x, Saved::prompt);
    else if (ar->on() && part_here(to, (int)x.ids.size(), x.part_at)) x.part_at = to, keep(x, Saved::part);
}

// Flash-Next's qe_prefill_multi: the prompts in the server's order take rows of one chunk, up to `budget` (0: a whole chunk). A piece ends at the prompt's next stop; a prompt cut by the budget takes
// whole 32 rows. A prompt that does not fit beside the others waits for the next call. Fewer than two pieces: none runs here, the caller prefills one prompt alone (0 back), unless rows of steps ran
int Handle::prompt_multi(const std::vector<Slot*>& v, int budget, int* done) {
    const int B = budget > 0 ? std::min(rows_for(budget), e->prefill_chunk()) : e->prefill_chunk();
    JointRoom jr(e->prefill_room(), e->split_map());
    std::vector<Engine::Piece> pk;
    std::vector<Engine::Feed> fd;
    std::vector<Slot*> who, fed;
    int rows = 0, got = 0;
    for (size_t i = 0; i < v.size(); i++) {
        Slot* x = v[i];
        if (!x || x->state != Slot::prompt) continue;
        { std::lock_guard<std::mutex> l(mu); if (x->loading) continue; }
        const int n = (int)x->ids.size() - 1, at = x->pos;
        if (at >= n || !x->fault.empty()) { done[i] = 1; continue; }
        if (by_steps(*x)) {
            const int to = n;
            fd.push_back({x->id, {x->in() + at, x->in() + to}, x->in()[to]}), fed.push_back(x);
            continue;
        }
        const auto stop = std::upper_bound(x->stops.begin(), x->stops.end(), at);
        const int want = (stop == x->stops.end() ? n : *stop) - at, most = std::min(B + FEED, e->prefill_chunk());   // a short rest goes along: a chunk of its own would go over the whole history for it
        const int m = rows + want <= most ? want : (at + B - rows) / 32 * 32 - at;
        if (m <= 0 || (m < 32 && m < want) || !jr.fits(at, m)) continue;   // a whole piece may be short, a cut one has whole 32 rows
        pk.push_back({x->id, x->in() + at, m, x->in()[at + m], rest_of(*x, at + m, at + want)}), who.push_back(x);
        rows += m, jr.add(at, m);
        if (rows >= B) break;
    }
    if (pk.size() < 2 && fd.empty()) return 0;
    std::vector<Slot*> was;                              // prompts not in before this call
    for (Slot* x : v) if (x && x->state == Slot::prompt && x->fault.empty() && x->pos < (int)x->ids.size() - 1) was.push_back(x);
    if (!fd.empty()) {
        try {
            const auto bad = e->feed_multi(fd);
            for (size_t j = 0; j < fd.size(); j++) {
                if (bad[j]) fed[j]->fault = "NaN or Inf in the prompt; the sequence cannot go on";
                else piece_done(*fed[j], fed[j]->pos + (int)fd[j].toks.size());
            }
        } catch (const std::exception& ex) { for (Slot* x : fed) x->fault = ex.what(); }
        got += (int)fd.size();
    }
    if (!pk.empty()) {
        try {
            const auto bad = e->prefill_multi(pk);
            for (size_t j = 0; j < pk.size(); j++) {
                if (bad[j]) who[j]->fault = "NaN or Inf in the prompt; the sequence cannot go on";
                else piece_done(*who[j], who[j]->pos + pk[j].n);
            }
        } catch (const std::exception& ex) { for (Slot* x : who) x->fault = ex.what(); }
        got += (int)pk.size();
    }
    std::vector<Slot*> in;
    for (Slot* x : was) if (x->fault.empty() && x->pos >= (int)x->ids.size() - 1) in.push_back(x);
    if (in.size() > 1) first_rounds(in);
    for (size_t i = 0; i < v.size(); i++) if (v[i] && v[i]->state == Slot::prompt) done[i] |= v[i]->pos >= (int)v[i]->ids.size() - 1 || !v[i]->fault.empty();
    return got;
}

}  // namespace m5
