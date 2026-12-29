// Pages and archive of the server's conversations: start, growth, saved states, end. Rules: capi_srv.h; the archive: capi_archive.h; the copies: Engine::move (step_pool.cuh).
#include "capi_srv.h"

#include <cstdio>
#include <cstdlib>

namespace m5 {

// ---- the copier: one thread, one queue; which copy goes next: next_copy
void Handle::post(Job&& j) {
    std::lock_guard<std::mutex> l(mu);
    copies.push_back(std::move(j)), pending++;
    copy_waits = true, qe_drv::st().cv.notify_all();
    copy_work.notify_one();
}
// Host memory ahead of need. Nobody waits for it here: a copy that is asked for meanwhile starts after the piece in work, 0.3 ms for a MB, 2 to 7 ms for a slab that is being pinned. That one waits for
// 30 ms without a step; when it has waited for a second, over all its tries (turns that follow each other closely leave no such gap), it goes between two steps. A slab of a start that waits (host_goal)
// goes between the next two steps: 54 slabs for a million tokens
bool Handle::prepare() {
    int goal, top;
    { std::lock_guard<std::mutex> l(mu); goal = host_goal; }
    if (goal < 0 && HostMem::get().idle()) return true;
    if (!cfg.kv_ram) return false;
    { std::lock_guard<std::mutex> l(mu); top = goal < 0 ? pool.nth_free(FREE_AHEAD) : goal; }
    const int r = e->host_ahead(top, false);
    if (goal >= 0 && !r) {                                 // all of it is pinned, or the host has no memory for more: the start decides
        std::lock_guard<std::mutex> l(mu);
        if (host_goal == goal) host_goal = -1;
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    if (r != 2 || !slab_waits) slab_since = now, slab_waits = r == 2;
    if (r != 2) return r == 1;
    const int left = goal >= 0 ? 0 : 1000 - (int)std::chrono::duration<double, std::milli>(now - slab_since).count();
    qe_drv::Reg g(&copy_waits, left > 0 ? 30 : 0, std::max(left, 0));
    if (!g.ok() || copy_waits) return true;
    slab_waits = false;
    return e->host_ahead(top, true) == 1;
}
// Whether a copy back has to wait for that copy out: it writes blobs that come back here, or it still reads the pages that the request goes on in
static bool needs(const Job& b, const Job& o) {
    if (!o.out) return false;
    if (o.warm && o.warm == b.from) return true;
    for (const Blob& x : b.blobs) if (x->late) for (const Blob& y : o.blobs) if (x == y) return true;
    return false;
}
// The copy to make next, -1: none. A request waits for a copy back, so that goes first, behind only the copies out that it needs: twenty replies that ended just before had 3 GB in the queue, and a prompt that
// needed one state back stood behind all of it. `now`: a long copy out in work, between two parts of it: a copy back that does not need it either
int Handle::next_copy(const Job* now) const {
    int first = -1;                                        // the first copy out that a copy back needs
    for (int i = 0; i < (int)copies.size(); i++) {
        const Job& b = copies[i];
        if (b.out || (now && needs(b, *now))) continue;
        int k = 0;
        while (k < i && !needs(b, copies[k])) k++;
        if (k == i) return k;                              // this one needs nothing
        if (first < 0) first = k;
    }
    if (now || copies.empty()) return -1;
    // the copies out of a slot keep their order: one before may still read rows in the pages (the shared system part, keep) that are free for the next request when this one is done
    for (int o = 0; o < first; o++) if (copies[o].out && copies[o].slot == copies[first].slot) return o;
    return std::max(first, 0);
}
void Handle::copy(std::unique_lock<std::mutex>& l, int i) {   // the i-th of the queue; l: mu, given away meanwhile
    Job j = std::move(copies[i]);
    copies.erase(copies.begin() + i);
    l.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    double other = 0;
    try {                                                  // nothing to copy: still behind the work already issued, which writes to the pages that go back
        const size_t n = j.v.size(), part = j.out ? COPY_PART : std::max<size_t>(n, 1);
        if (n <= part) { if (n || j.after) e->move(j.v, j.out, j.after.get()); }
        else for (size_t at = 0; at < n; at += part) {
            e->move({j.v.begin() + at, j.v.begin() + std::min(n, at + part)}, true, at ? nullptr : j.after.get());
            const auto t1 = std::chrono::steady_clock::now();
            l.lock();
            for (int k; (k = next_copy(&j)) >= 0;) copy(l, k);
            l.unlock();
            other += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        }
    } catch (const std::exception& x) { exit_broken(x.what()); }
    if (j.out) for (Blob& b : j.blobs) b->written();
    static const bool log = getenv("M5_CACHE_LOG");          // a line per conversation that is saved or restored
    if (j.log && log) fprintf(stderr, "mistral5: slot %d: %s %d tokens, %.1f MB in %.1f ms\n", j.slot, j.out ? "saved" : "restored", j.log, j.bytes / 1e6, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - other);
    j.after.reset(), j.blobs.clear(), j.from.reset();
    l.lock();
    pool.give(j.pages);
    if (j.warm) for (Warm& w : warm) if (w.busy && w.c.lock() == j.warm) w.busy = false;
    j.warm.reset();
    if (!j.out && s[j.slot].req == j.req) s[j.slot].loading = false;   // a request released before its copy back ended: not the next one's
    for (Slot& x : s) x.starved = false;
    pending--;
    wake(), news.notify_all();
}
void Handle::copier() {
    std::unique_lock<std::mutex> l(mu);
    while (true) {
        if (copies.empty() && !quit) {
            copy_waits = false;
            l.unlock();
            bool more = false;
            try { more = prepare(); } catch (const std::exception& x) { exit_broken(x.what()); }
            l.lock();
            if (more) continue;
        }
        copy_work.wait(l, [&] { return quit || !copies.empty() || host_goal >= 0; });
        if (copies.empty() && !quit) continue;
        if (copies.empty()) return;
        copy(l, next_copy(nullptr));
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
        const int same = o && !w->busy ? std::min(same_rows(*o, c, sh.KVPG), rows) / sh.KVPG * sh.KVPG : 0;
        if (same > have && (int)o->toks.size() - same <= SIDE_PAGES * sh.KVPG) v = w, have = same;
    }
    return v;
}
KvPool Handle::if_cool(const Conv* mine) const {
    KvPool p = pool;
    for (const Warm& w : warm) if (!w.busy || (mine && w.c.lock().get() == mine)) { PageSet q = w.pages; p.give(q); }
    return p;
}

static int held_by(int pg, int rows, int page) { return std::min(pg, rows - page * pg); }   // of the first `rows` positions, those in that page of pg positions
static void state_moves(std::vector<Engine::Move>& v, const StPages& pages, int pos, char* host, size_t bytes) {
    for (int g = 0; g < pages.size(); g++) v.push_back({pages[g], 0, pos, host + g * (bytes / pages.size())});
}

// Pages lent to the vision encoder that it has given back, but the driver could not map again then: mapped now, into the pool, the replies that waited go on
bool Handle::take_back() {
    if (!owed) return true;
    for (int c = lend_c0; c < lend_c1; c++) if (!e->remap_pages(c)) return false;   // (chunks that are mapped again already stay: the next try goes on)
    std::lock_guard<std::mutex> l(mu);
    pool.unlend(), owed = false, lend_c0 = lend_c1 = 0;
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
    call([this] { e->host_unpin(0); });   // as many stay as at the start (RAM_START). Nobody can take a page since the look above: the server makes starts and asks for this from one thread, its scheduler's (not the worker: call would wait for itself)
}

bool Handle::host_waits(const PageSet* own, int rows, const std::vector<int>& ids) {
    // nothing to pin: it has its pages
    if (!cfg.kv_ram || (own && kv_pages(rows, sh.KVPG) <= (int)own->kv.size())) return false;
    KvPool p = pool;
    PageSet q = own ? *own : PageSet{};
    const auto get = [&] { return own ? p.grow(q, rows) : p.start(q, rows); };
    std::vector<const Warm*> w;                            // as make_room does it: one conversation after the other goes, in the order of cool(), until there is room; all of them at once would show lower pages
    for (const bool gone : {true, false}) for (const Warm& x : warm) if (!x.busy && x.c.expired() == gone) w.push_back(&x);
    for (size_t i = 0; !get(); i++) {
        if (i == w.size()) return false;                   // (no room: the start says so itself)
        PageSet x = w[i]->pages;
        p.give(x);
    }
    int top = -1;
    for (int k : q.kv) top = std::max(top, k);
    // pinned but for a little (once the copier is at it, it does the last slabs too), or the host is short of memory
    const bool ready = !e->host_ahead(top - (host_goal < 0 ? HOST_NOW : 0), false);
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(host_clocks, [&](const HostClock& x) { return now > x.until; });
    if (ready && host_clocks.empty()) return false;
    // every start has its own HOST_WAIT_S, whatever pages others take meanwhile and however seldom the server asks (a round of its own may be long)
    uint64_t who = ids.size();
    for (int t : ids) who = (who ^ (uint32_t)t) * 1099511628211ull;
    const auto c = std::find_if(host_clocks.begin(), host_clocks.end(), [&](const HostClock& x) { return x.who == who; });
    const bool known = c != host_clocks.end();
    if (ready) {
        if (known) host_clocks.erase(c);                   // the copier keeps up: the same prompt has its own time again
        return false;
    }
    if (known && std::chrono::duration<double>(now - c->since).count() > HOST_WAIT_S) {
        if (!c->gone) c->gone = true, c->until = now + std::chrono::seconds(3);   // it goes; so does the same prompt of another request that has waited with it, once: not every later one
        return false;
    }
    if (known) c->until = now + std::chrono::seconds(30);
    else host_clocks.push_back({who, now, now + std::chrono::seconds(30), false});
    host_goal = std::max(host_goal, top), copy_work.notify_one();
    return true;
}
bool Handle::start(Slot& x, int system) {
    take_back();
    host_soon = false;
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
            }
        }
        // only a reply that is written now would stand; a prompt that is read leaves the copier one turn a chunk, too few for a long start
        const bool writes = std::any_of(s.begin(), s.end(), [&](const Slot& y) { return &y != &x && !y.ended && (y.state == Slot::ready || y.state == Slot::running); });
        if (writes && host_waits(kept ? &mine.pages : nullptr, rows, x.ids)) { if (kept) warm.push_back(std::move(mine)); host_soon = true; return false; }
        const size_t had = mine.pages.kv.size();
        const bool ok = make_room([&] {                    // K/V in host RAM: no memory to pin counts as no room, the request waits
            return take_pages([&] { return kept ? pool.grow(mine.pages, rows) : pool.start(x.pages, rows); }, [&] { if (kept) pool.shrink(mine.pages, had); else pool.give(x.pages); }, kept ? mine.pages : x.pages);
        });
        if (!ok) { if (kept) warm.push_back(std::move(mine)); return false; }
        // a prompt that leaves a long conversation early does not keep its room. Only now: a start that failed gives the conversation back to `warm`, and its entry promises all of its rows
        if (kept && !mine.busy) pool.shrink(mine.pages, std::min(mine.pages.kv.size(), (size_t)kv_pages(rows, sh.KVPG)));
        if (kept) x.pages = std::move(mine.pages), warm_hits++;
        x.req++, x.loading = false, x.order = ++nstart;
    }
    const bool warm_rows = !getenv("M5_WARM_ROWS") || atoi(getenv("M5_WARM_ROWS"));   // M5_KV=ram, 0: a conversation that kept its pages leaves the row cache of the cards at every turn, as in 2.7.1 (1: its rows stay there)
    x.pages.same = kept && warm_rows ? kv_pages(have, sh.KVPG) : 0;
    e->give(x.id, x.pages), e->begin(x.id, c);
    if (!steer.empty()) e->steer(x.id, x.sel.on() ? Steer{x.sel.vec, x.sel.mode, x.sel.lo, x.sel.hi, x.sel.scale} : Steer{});
    x.toks = x.ids, x.pos = x.reused = c, x.from = hit.c, x.saved_at = 0, x.fit = 0;
    x.base.clear(), x.saved.clear();
    x.system = system / 32 * 32, x.stops = ar->on() ? prompt_stops(n, c, system, hit.common) : std::vector<int>{}, x.part_at = c;
    if (!c) return true;
    Job j;
    j.slot = x.id, j.out = false, j.log = c, j.req = x.req, j.from = hit.c;
    for (int i = kv_pages(have, sh.KVPG); i < kv_pages(c, sh.KVPG); i++) j.v.push_back({x.pages.kv[i], held_by(sh.KVPG, c, i), 0, hit.c->kv[i]->p}), j.blobs.push_back(hit.c->kv[i]), j.bytes += e->kv_bytes() / sh.KVPG * held_by(sh.KVPG, c, i);
    const bool there = kept && c == (int)hit.c->toks.size() && mine.c.lock() == hit.c;   // the state on the cards is the one after the last row
    if (!there) state_moves(j.v, x.pages.st, c, hit.st.b->p, e->state_bytes()), j.blobs.push_back(hit.st.b), j.bytes += e->state_bytes();
    x.base.assign(hit.c->kv.begin(), hit.c->kv.begin() + c / sh.KVPG);
    for (const Saved& q : hit.c->st) if (q.pos <= c) x.saved.push_back(q);
    if (there && !mine.busy) return true;                  // nothing to copy; else the job waits its turn behind the copy to the archive that still reads the pages
    { std::lock_guard<std::mutex> l(mu); x.loading = true; }
    post(std::move(j));
    return true;
}
int Handle::rows_for(int budget, const std::vector<Slot*>& v) const {
    if (budget <= 0) return 0;
    std::lock_guard<std::mutex> l(const_cast<std::mutex&>(mu));
    int rows = std::max(budget, BUSY_ROWS);
    bool writes = false;
    for (const Slot& x : s) if (x.state == Slot::running && !x.ended) { writes = true; if (x.lockstep()) rows = budget; }
    // a prompt without a chunk of its own yet (an agent's turn is often a single one): what fitted last, of any prompt, carried over to its own history
    if (writes && pause_ms) for (const Slot* x : v) if (x && x->state == Slot::prompt) rows = std::min(rows, x->fit ? x->fit : fit_at_history(x->pos));
    return rows;
}
// On three cards a chunk of 4,096 or 8,192 rows takes 1 + h / 1.2M times as long behind h positions as behind none (208.5 and 381.2 ms behind 106K, 282.4 and 518.1 behind 566K). Nothing
// measured yet: no limit (then nothing was read either, and 8,192 rows behind no history take 353 ms)
int Handle::fit_at_history(int pos) const {
    const double f = fit_rows ? fit_rows * (1 + fit_pos / 1.2e6) / (1 + pos / 1.2e6) : 1e6;
    return std::clamp((int)std::min(f, 1e6) / 32 * 32, BUSY_ROWS, std::max(e->prefill_chunk(), BUSY_ROWS));
}
// The time of a chunk grows with its rows and with the history it goes over, and with everything else that slows the cards: so the next one is cut by the time of the last, never under BUSY_ROWS. A short
// piece says little about a long one: most of its time is the way over the history
void Handle::chunk_took(const std::vector<Slot*>& v, int rows, double ms) {
    if (!pause_ms || rows < BUSY_ROWS / 2 || ms <= 0) return;
    fit_rows = std::clamp((int)std::min(rows * (double)pause_ms / ms, 1e6) / 32 * 32, BUSY_ROWS, std::max(e->prefill_chunk(), BUSY_ROWS));
    fit_pos = 0;
    for (Slot* x : v) x->fit = fit_rows, fit_pos = std::max(fit_pos, x->pos.load());
}
static double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
bool Handle::alone(const Slot* but) const { for (const Slot& x : s) if (&x != but && x.state != Slot::idle) return false; return true; }

// Pages for its next step. False: none are left now: it waits for a copy that gives some back, or the youngest running reply is parked (park, it may be this one), or, when it holds
// the only pages, its reply ends here with finish_reason length
bool Handle::grow(Slot& x) {
    if (x.parked) return false;                          // by another one's grow in this round: pages that it took now would be lost when it resumes
    const int rows = std::min(e->next_pos(x.id) + 8, cfg.ctx);
    if (kv_pages(rows, sh.KVPG) <= (int)x.pages.kv.size()) return true;
    Slot* v = nullptr;
    bool ok = false;
    {
        std::lock_guard<std::mutex> l(mu);
        const size_t had = x.pages.kv.size();
        // (K/V in host RAM: no memory to pin counts as a full pool; pages the engine was not given go back: the next grow takes them again and gives them, review 7 M3)
        if (!make_room([&] { return take_pages([&] { return pool.grow(x.pages, rows); }, [&] { pool.shrink(x.pages, had); }, x.pages); })) {
            x.in_round = false;
            news.notify_all();                               // (Handle::take does not wait for a reply without a page)
            if (pending || !pool.lent().empty()) { x.starved = x.waits = true; return false; }   // pages come back from a copy or from the vision encoder
            v = victim(x);                               // the youngest running reply waits outside the pool (x itself if it is the youngest); its copy gives the pages back
            if (v && v != &x) x.starved = x.waits = true;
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
    const size_t row = e->kv_bytes() / sh.KVPG;
    for (int i = 0; i < kv_pages(n, sh.KVPG); i++) {
        const int h = held_by(sh.KVPG, n, i);
        if (i < (int)x.base.size() && h == sh.KVPG) { kv.push_back(x.base[i]); continue; }
        kv.push_back(std::make_shared<HostBlob>(e->kv_bytes(), row * h));
        j.v.push_back({x.pages.kv[i], h, 0, kv.back()->p}), j.blobs.push_back(kv.back()), j.bytes += row * h;
        if (h == sh.KVPG && i == (int)x.base.size()) x.base.push_back(kv.back());
    }
    return kv;
}
size_t Handle::new_bytes(const Slot& x, int n) const { return e->kv_bytes() / sh.KVPG * (size_t)std::max(0, n - (int)x.base.size() * sh.KVPG); }

// The state after the rows so far, by a copy in other pages of the pool, so that the conversation goes on at once. Left out where the pool or the host has no room
void Handle::keep(Slot& x, Saved::Kind kind) {
    const int at = e->next_pos(x.id);
    if (kind != Saved::system && too_short(x, at)) return;
    const bool own = kind == Saved::system || (kind == Saved::prompt && at - x.reused >= OWN_ENTRY);
    if (!ar->on() || at < 32 || !ar->fits(e->state_bytes() + (own ? new_bytes(x, at) : 0))) return;
    Job j, rows;                                           // the state, whose pages go back when it is copied; then the K/V rows of an entry of its own
    { std::lock_guard<std::mutex> l(mu); if (!make_room([&] { return pool.take_st(j.pages.st); })) return; j.pages.on = true; }
    try {
        e->snapshot(x.id, j.pages.st);
        j.after = e->mark();                               // at once: without host memory below, the pages still go back only behind the snapshot
        Saved q{at, kind, std::make_shared<HostBlob>(e->state_bytes(), e->state_bytes())};
        j.slot = x.id, j.bytes = e->state_bytes();
        state_moves(j.v, j.pages.st, at, q.b->p, e->state_bytes()), j.blobs.push_back(q.b);
        x.saved.push_back(q), thin_states(x.saved, x.reused);
        // An entry of its own, so that requests that start while this one still writes find it: the shared system part; and a prompt with much new text, for side requests of the client that branch off here
        // and for agents that were started together. The conversation's own entry takes the place of that one when the reply is done (Archive::put): its rows are copied once, but for the last page.
        // The reply writes on while they are copied, also into the last tile of four index rows: safe, as a row has its own bytes and its own scale there (KvPut, IndexPut), and what is copied behind `at` is
        // written again before anybody reads it. A tile that rows share more closely would need a stop at a whole one
        if (own) {
            const bool sys = kind == Saved::system;
            rows.slot = x.id, rows.after = j.after;
            auto c = std::make_shared<Conv>();
            c->toks.assign(x.toks.begin(), x.toks.begin() + at), c->kv = save_rows(x, at, rows), c->st = sys ? std::vector<Saved>{q} : x.saved, c->system = sys, c->prompt = at, c->sel = x.sel;
            ar->put(c);
            if (!sys) x.entry = c;
        }
    } catch (const std::bad_alloc&) { fprintf(stderr, "mistral5: no host memory for a saved state\n"); }
    post(std::move(j));
    if (!rows.v.empty()) post(std::move(rows));            // (also without the entry: x.base has these pages now)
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
        v.parked = v.waits = true, v.parked_no = ++nparks, v.in_round = false, parks++;
        j.pages = std::move(v.pages), v.pages = PageSet{};
        news.notify_all();                                 // Handle::take waits for tokens of it
    }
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
        // A copy may have ended since the worker looked who can run: a reply that waited for its page takes it first, in its next round, also one in lockstep, which the server has to ask for. Else v
        // came back into the page that it had just made free, and was put out again. So between two times that a reply leaves the pool another one has taken a page
        for (const Slot& y : s) if (y.state == Slot::running && !y.ended && !y.stands() && !y.loading && kv_pages(std::min(e->next_pos(y.id) + 8, cfg.ctx), sh.KVPG) > (int)y.pages.kv.size()) return false;
        if (!admits(n, alone(&v))) return false;
        if (!make_room([&] { return take_pages([&] { return pool.start(v.pages, std::min(n + START_ROWS, cfg.ctx)); }, [&] { pool.give(v.pages); }, v.pages); })) return false;
    }
    e->give(v.id, v.pages), e->begin(v.id, n);
    const Conv& c = *v.held;
    Job j;
    j.slot = v.id, j.out = false, j.log = n, j.req = v.req;
    for (int i = 0; i < kv_pages(n, sh.KVPG); i++) j.v.push_back({v.pages.kv[i], held_by(sh.KVPG, n, i), 0, c.kv[i]->p}), j.blobs.push_back(c.kv[i]), j.bytes += e->kv_bytes() / sh.KVPG * held_by(sh.KVPG, n, i);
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
    if (!good) for (const auto& c : {x.from, x.entry}) if (c) {   // perhaps what it started from is broken: the next try computes it again
        if (x.fault.find("NaN or Inf") != std::string::npos) ar->drop_all(c, x.system);
        else if (++c->failed > 1) ar->drop(c);             // another fault, as a graph that could not be made, says nothing about the rows: once it may stay
    }
    const bool save = good && ar->on() && n >= 32 && n > x.reused && e->alive(x.id), brief = save && too_short(x, n);
    if (brief && getenv("M5_CACHE_LOG")) fprintf(stderr, "mistral5: slot %d: %d tokens, %d of them its system prompt: not kept (M5_ARCHIVE_MIN_TOKENS=%d)\n", x.id, n, std::min(n, x.system), archive_min);
    if (save && !brief) {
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
        {
            std::lock_guard<std::mutex> l(mu);             // (qe_slot_info counts them from another thread)
            if (j.warm) warm.push_back({j.warm, std::move(x.pages)}); else j.pages = std::move(x.pages);
            x.pages = PageSet{};
        }
        j.after = e->mark();
        e->give(x.id, x.pages);
        post(std::move(j));
    }
    x.saved.clear(), x.base.clear(), x.from.reset(), x.entry.reset(), x.toks.clear();
    if (x.parked) { std::lock_guard<std::mutex> l(mu); x.parked = false; }   // its client left while it waited outside the pool
    x.held.reset();
    e->lookup(x.id, nullptr, 0);                           // its history of the copied drafts waits for the next turn, whatever slot that gets
}

// The rest of a prompt goes in as rows of steps if it is short. Steps round otherwise than a chunk, so this must not depend on how the prompt was cut, by the budget, the other prompts or a stop where
// it leaves another conversation: only behind the state that the request started from, and behind its system part, where a later request with the same one starts.
// Test: tests/mistral5_review7_grow.sh tree cuts
bool Handle::by_steps(const Slot& x) const {
    return (int)x.ids.size() - 1 - x.pos <= FEED && (x.pos == x.reused || (x.pos == x.system && std::binary_search(x.stops.begin(), x.stops.end(), x.system)));
}
// Tokens that are sure to follow a piece that ends at `to` before anybody reads the drafter's rows: none where a state is kept (piece_done), as another prompt may start there.
// Known limit (tests/mistral5_prefill_review_rows.sh): a prompt given up where no state is kept (part_here) leaves its last state without these rows (finish); so does, rarely, a kept state
// behind a piece of under 2,048 tokens that followed one without a kept state (small rests of two chunks beside short prompts: 0 of 529 states in random mixes). A prompt that starts
// exactly there and ends within 2,048 tokens gets worse drafts until so many are written, never another text. Rows for all would cost every prompt 2 %, a piece more for the one that was given up
// 70 to 180 ms of everybody, and with whole chunks no earlier state is near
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
            const int end = stop == x.stops.end() ? n : *stop, b = budget > 0 ? std::max(rows_for(budget, {&x}) / 32 * 32, 32) : end;
            to = piece_end(at, end, b);
            const auto t0 = std::chrono::steady_clock::now();
            e->prefill_more(x.id, x.in() + at, to - at, x.in()[to], rest_of(x, to, end));
            chunk_took({&x}, to - at, ms_since(t0));
        }
        piece_done(x, to);
    } catch (const std::exception& ex) { x.fault = ex.what(); return true; }
    return to == n;
}
void Handle::piece_done(Slot& x, int to) {
    static const bool log = getenv("M5_CACHE_LOG");          // where a prompt was cut: texts can differ with the cuts (AGENTS.md, "Prefill: chunks end at multiples of 32")
    if (log) fprintf(stderr, "mistral5: slot %d: prompt rows %d..%d of %d\n", x.id, x.pos.load(), to, (int)x.ids.size() - 1);
    x.pos = to;
    if (std::binary_search(x.stops.begin(), x.stops.end(), to)) keep(x, to == x.system ? Saved::system : Saved::part);
    else if (to == (int)x.ids.size() - 1) keep(x, Saved::prompt);
    else if (ar->on() && part_here(to, (int)x.ids.size(), x.part_at)) x.part_at = to, keep(x, Saved::part);
}

// Flash-Next's qe_prefill_multi: the prompts in the server's order take rows of one chunk, up to `budget` (0: a whole chunk). A piece ends at the prompt's next stop; a prompt cut by the budget takes
// whole 32 rows. A prompt that does not fit beside the others waits for the next call. Fewer than two pieces: none runs here, the caller prefills one prompt alone (0 back), unless rows of steps ran
int Handle::prompt_multi(const std::vector<Slot*>& v, int budget, int* done) {
    const int B = budget > 0 ? std::min(rows_for(budget, v), e->prefill_chunk()) : e->prefill_chunk();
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
            const auto t0 = std::chrono::steady_clock::now();
            const auto bad = e->prefill_multi(pk);
            chunk_took(who, rows, ms_since(t0));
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
