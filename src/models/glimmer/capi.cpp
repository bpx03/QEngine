// C API of the Glimmer engine for the server (contract: server/qe_capi.h, types: server/engine.py). Called from one thread, except where
// noted. Every call returns with its result; the drafts of the next step are computed while the server handles the last tokens.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>
#include "../../common/env.h"
#include "../../common/memory_host.h"
#include "../../common/steer.h"
#include "capi_srv.h"
#include "config.h"
#include "exchange_cards.h"
#include "capi_exit.h"

using namespace gl;
#define API extern "C" __attribute__((visibility("default")))

namespace {
struct Handle {
    std::unique_ptr<Engine> e;
    std::unique_ptr<Sessions> s;
    int slots = 0, max_context = 0;
    int current = -1;                                         // slot of the last start: sampling calls and single steps mean it
    int newest = -1;                                          // of the prompts in flight
    Sampling smp;
    long long faults = 0;
    std::vector<int> prio;
    int reused = 0;
    double warm_s = 0;                                        // seconds of the warm-up
    size_t host_wish = 0;                                     // host memory for copies, if the system has it
    bool concurrent = false;
    std::vector<qsteer::SteerSpec> vectors;                    // steering (src/common/steer.h)
    int vector_def = -1;
    std::string vector_info;
    qsteer::SteerSel sel;                                     // of the next start
    SteerRow steer() const { return sel.on() ? SteerRow{sel.vec, sel.mode, sel.lo, sel.hi, sel.scale} : SteerRow{}; }
    Reply& reply(int i) { Reply* r = s->running(i); if (!r) throw std::runtime_error("slot " + std::to_string(i) + " runs nothing"); return *r; }
};
std::atomic<void (*)(const char*)> exit_hook{nullptr};         // the server's last word before the process ends
// Every call enters here: the engine's card becomes the thread's (the server starts it in one thread and works in another)
Handle* H(void* p) { Handle* h = static_cast<Handle*>(p); h->e->use(); return h; }
// a call that must not throw into the server
template <class F, class R> R guard(const char* what, R bad, const F& f) {
    try { return f(); } catch (const std::exception& x) { fprintf(stderr, "[glimmer] %s: %s\n", what, x.what()); return bad; }
}
// After an exception in a call that computes: CUDA keeps some errors for good. The process ends then, so that whoever runs the server starts
// it again, instead of failing every later request
void still_alive(Handle* h, const char* what) {
    if (h->e->alive()) return;
    const std::string why = std::string("CUDA failed for good during: ") + what;
    fprintf(stderr, "[glimmer] %s\n", why.c_str());
    end_process(exit_hook.exchange(nullptr), why);
}
template <class F> void guard(const char* what, const F& f) { guard(what, 0, [&] { f(); return 0; }); }
bool valid(const int* ids, int n) { for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= VOCAB) return false; return n > 0; }
}  // namespace

// ---- start and end
API void* qe_create(const char* model_dir, const char* devices, int max_t, const char*) {
    return guard("start", (void*)nullptr, [&]() -> void* {
        auto h = std::make_unique<Handle>();
        Config c;
        c.model = model_dir, c.devices.clear();
        for (const char* p = devices ? devices : ""; *p;) { char* q; const long d = strtol(p, &q, 10); if (q == p) { p++; continue; } c.devices.push_back((int)d), p = q; }
        if (c.devices.empty()) c.devices.push_back(0);
        c.named = c.devices;
        c.slots = std::clamp(env_int("GLIMMER_SLOTS", env_int("QE_MAX_SEQS", 16)), 1, 32);   // conversations on the cards at once, 1 to 32
        if (const char* d = env_str("GLIMMER_DRAFTER")) c.drafter = d;   // directory of the drafter, or off (default: <model>-assistant)
        c.pool_gb = env_double("GLIMMER_POOL_GB", 0);           // K/V pool of a card, GB; 0: what is free
        // vectors first: a refused setting fails before the long load
        h->vectors = qsteer::steer_load_env(HID, LAYERS, c.model, &h->vector_def);
        h->vector_info = qsteer::steer_info_json(h->vectors, h->vector_def);
        if (qsteer::steer_select(h->vectors, h->vector_def, -2, 1.f, -1, -1, -1, &h->sel) != 0) h->sel = {};
        auto say = [](const std::string& s) { fprintf(stderr, "[glimmer] %s\n", s.c_str()); };
        if (const std::string e = kv_switches(); !e.empty()) throw std::runtime_error(e);   // before the cards are chosen: what a conversation takes depends on it
        say(kv_set.text());
        int present = 0;
        const std::vector<Gpu> asked = gpus(c.devices, present);
        Cards cards = choose_cards(asked, present, c.slots, embedding_on_cards);
        for (const std::string& s : cards.log) say(s);
        if (std::none_of(asked.begin(), asked.end(), [](const Gpu& g) { return g.code; })) throw std::runtime_error("card " + std::to_string(asked[0].dev) + ": " + no_code(asked[0]));
        auto others = [&] { std::vector<int> v; for (const Gpu& g : asked) if (g.ok && g.arch >= 86 && std::find(cards.use.begin(), cards.use.end(), g.dev) == cards.use.end()) v.push_back(g.dev); return v; };
        const auto context = [&] { return std::min<long long>({max_t > 0 ? max_t : 1 << 20, h->e->pool_positions() - (long long)h->e->pages_of_rings() * 512 - 1024, 1 << 20}); };
        auto start = [&] {
            h->e.reset();
            h->e = start_on(cards, [&](const std::vector<int>& use) {
                leave(others());
                std::string s;
                for (int d : use) s += (s.empty() ? "" : ", ") + std::to_string(d);
                const char* seen = env_str("CUDA_VISIBLE_DEVICES");
                say((use.size() > 1 ? "runs on cards " : "runs on card ") + s + (seen && *seen ? std::string(", counted from 0 in CUDA_VISIBLE_DEVICES=") + seen : ""));
                c.devices = use;
                return std::make_unique<Engine>(c);
            }, say);
        };
        auto too_small = [&](const std::string& what) {
            std::string s = "not enough free memory (" + what + "). The model needs one card of 24 GB or two of 16 GB; free before the start:";
            for (const Gpu& g : asked) { char b[48]; snprintf(b, sizeof b, " card %d %.1f GB", g.dev, g.free / 1e9), s += b; }
            return s + ". nvidia-smi shows which programs hold the rest";
        };
        // Too little free memory for everything: first without the drafter (1.6 GB; replies are slower), then with small buffers too (prompts are slower)
        for (int less = 0;; less++) {
            std::string why;
            try { start(); } catch (const std::exception& x) {
                if (!short_of_memory(x.what())) throw;
                if (less == 2) throw std::runtime_error(too_small(x.what()));
                why = x.what();
            }
            const long long wish = std::min(max_t > 0 ? max_t : 1 << 20, 32768);
            if (why.empty() && (less == 2 || context() >= (less ? 4096 : wish))) break;
            if (why.empty()) why = "room for a context of " + std::to_string(std::max(0ll, context())) + " tokens only";
            h->e.reset();
            say("too little free memory (" + why + "): once more " + (less ? "with small buffers" : "without the drafter, replies will be slower"));
            c.drafter = "off";
            if (less) c.max_rows = 512;
        }
        if (!h->vectors.empty()) h->e->set_vectors(qsteer::steer_pack(h->vectors), (int)h->vectors.size());
        if (env_int("QE_WARMUP", 1)) h->warm_s = guard("warm-up", 0., [&] { return h->e->warmup(); });   // here, not in qe_warmup: the pool gives way for the graphs, and the context below is what then fits
        h->host_wish = (size_t)(env_double("GLIMMER_HOST_GB", 0.35 * qe_hostmem::total() / 1e9) * 1e9);   // host copies of idle conversations, GB
        h->host_wish = (size_t)std::min((double)h->host_wish, std::max(0., h->e->host_most() - 5e9));   // (Windows) beside the embedding, the image tower and its cache
        const size_t host = std::min(h->host_wish, qe_hostmem::headroom(true));   // not more than is there now
        h->s = std::make_unique<Sessions>(*h->e, c.slots, host, true, c.model.c_str());
        h->slots = c.slots, h->prio.assign(c.slots, 1);
        h->max_context = (int)context();
        if (h->max_context < 4096) throw std::runtime_error(too_small("no room for a context of 4,096 tokens"));
        h->s->context = h->max_context;
        h->s->keep_distinct = env_int("GLIMMER_KEEP_DISTINCT", 0) == 1;   // 1: with all slots taken, one of several near-copies of a prompt goes first
        if (max_t > h->max_context) fprintf(stderr, "[glimmer] context %d instead of %d: what the K/V pool holds\n", h->max_context, max_t);
        fprintf(stderr, "[glimmer] %d slots, host memory for idle conversations up to %.0f GB\n", c.slots, host / 1e9);
        return h.release();
    });
}
API void qe_set_exit_hook(void (*f)(const char*)) { exit_hook = f; }
API void qe_destroy(void* p) { guard("end", [&] { delete H(p); }); }
API int qe_max_context(void* p) { return H(p)->max_context; }
API int qe_vocab(void*) { return VOCAB; }
API int qe_num_slots(void* p) { return H(p)->slots; }
API long long qe_pool_tokens(void* p) { return std::max(1ll, (long long)H(p)->e->pool_positions() - (long long)H(p)->e->pages_of_rings() * 512); }   // now: less while another program has the memory; at the start more than max_context
API double qe_warmup(void* p, int) { return H(p)->warm_s; }    // the graphs of all steps up to 64 rows and of the drafter: qe_create has recorded them (QE_WARMUP=0: at first use)
API void qe_reset(void* p) { guard("reset", [&] { H(p)->s->forget(); }); }
API void qe_set_lookahead(void*, int) {}
API int qe_ahead_tokens(void*) { return 0; }
API int qe_step_tokens(void*) { return GRAPH_ROWS; }

// ---- sampling of the current sequence
API void qe_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    Handle* h = H(p);
    h->smp = {temperature, top_p <= 0.f ? 1.f : std::min(top_p, 1.f), std::max(min_p, 0.f), std::max(top_k, 0), seed};
    if (Reply* r = h->s->running(h->current)) r->smp = h->smp, r->presence = r->frequency = 0.f;
}
API void qe_set_penalty(void* p, float presence, float frequency, const int* seed, int n) {
    guard("penalty", [&] {
        Handle* h = H(p);
        Reply& r = h->reply(h->current);
        r.presence = presence, r.frequency = frequency;
        if (presence != 0.f || frequency != 0.f) h->e->add_count(h->current, seed, n, true);
    });
}
API void qe_set_no_lookup(void* p, int i, int off) { guard("lookup", [&] { H(p)->s->set_no_lookup(i, off != 0); }); }
API void qe_ban_tokens(void* p, int i, const int* ids, int n) {
    guard("ban", [&] {
        if (n > 7) fprintf(stderr, "[glimmer] %d tokens banned, 7 are possible: the rest is ignored\n", n);
        H(p)->reply(i).ban.assign(ids, ids + std::clamp(n, 0, 7));
    });
}
API int qe_logit_bias(void* p, int i, const int* ids, const float* vals, int n) {
    return guard("logit bias", 0, [&] {
        Reply& r = H(p)->reply(i);
        std::vector<std::pair<int, float>> v;
        for (int k = 0; k < n; k++) { if (ids[k] < 0 || ids[k] >= VOCAB || vals[k] != vals[k]) return 0; v.push_back({ids[k], vals[k]}); }
        r.bias = n > 0;
        if (n > 0) H(p)->e->set_bias(i, v);
        return 1;
    });
}

// ---- prompts
static int start(Handle* h, const int* ids, int n, int hint, int job, int least = 0) {
    if (n >= h->max_context) return -3;
    if (!h->concurrent && h->current >= 0 && h->s->running(h->current)) h->s->release(h->current);
    const int i = h->s->begin(ids, n, hint, h->steer(), h->smp, job, least);
    if (i < 0) return i;
    h->current = h->newest = i, h->reused = h->s->reused(i), h->prio[i] = 1;
    return i;
}
API int qe_start_begin(void* p, const int* ids, int n, int, unsigned long long, int hint, const void* img, int, const int*, int) {
    return guard("start of a prompt", -1, [&] { return img || !valid(ids, n) ? -2 : start(H(p), ids, n, hint, 0); });
}
// ---- images: the server sends pixels, the engine owns the tower (qe_capi.h, tier 9b). Calls that take no H(p) come from any thread
API int qe_vision_init(void* p, int max_tokens) { return guard("images", 0, [&] { return H(p)->e->images_init(max_tokens) ? 1 : 0; }); }
API int qe_vision_tokens(void* p, int w, int h) { return static_cast<Handle*>(p)->e->image_tokens(w, h); }
API int qe_vision_submit(void* p, int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key) {
    return guard("images", -3, [&] { return static_cast<Handle*>(p)->e->images_submit(n, rgb, w, h, key); });
}
API int qe_vision_job(void* p, int n, const unsigned long long* key) { return guard("images", -3, [&] { return static_cast<Handle*>(p)->e->images_job(n, key); }); }
API int qe_video_tokens(void* p, int w, int h) { return static_cast<Handle*>(p)->e->video_tokens(w, h); }
API int qe_video_submit(void* p, int n, const char* const* rgb, int w, int h, const unsigned long long* key) {
    return guard("video", -3, [&] { return static_cast<Handle*>(p)->e->video_submit(n, rgb, w, h, key); });
}
// 1: the tower has images to compute (and got a slice of time, unless a waiting prompt brings them)
API int qe_vision_work(void* p) {
    const int r = guard("images", -1, [&] { return H(p)->s->image_work() ? 1 : 0; });
    if (r < 0) still_alive(static_cast<Handle*>(p), "a slice of the image tower");   // (nothing else may run that would find it out)
    return std::max(r, 0);
}
API int qe_vision_read(void* p, int go) { return guard("images", 1, [&] { return static_cast<Handle*>(p)->e->images_read(go != 0) ? 1 : 0; }); }
API void qe_vision_release(void* p, int job) { guard("images", [&] { static_cast<Handle*>(p)->e->images_release(job); }); }
API int qe_start_vision(void* p, const int* ids, int n, int, unsigned long long, int hint, int job) {
    return guard("start of a prompt with images", -1, [&] {
        Handle* h = H(p);
        int runs = 0, least = 0;                              // least: end of the last absent image, so far the K/V has to be there
        for (int i = 0; i < n; i++) {
            if (ids[i] < 0 || (ids[i] >= VOCAB && ids[i] < IMG_TOKEN)) return -2;
            if (ids[i] < IMG_TOKEN || (i && ids[i - 1] >= IMG_TOKEN)) continue;
            int k = i;
            while (k < n && ids[k] >= IMG_TOKEN) k++;
            const int have = h->e->image_count(job, runs++);
            if (!have) least = k;
            else if (have != k - i) return -2;                // not the job of this prompt
        }
        if (n < 1 || !runs || h->e->image_count(job, runs) >= 0 || ids[n - 1] >= IMG_TOKEN) return -2;
        return start(h, ids, n, hint, job, least);
    });
}
static int prefill(Handle* h, int i, int budget) {
    try {
        const int r = h->s->prefill(i, std::max(1, budget));
        h->faults += r < 0;
        return r;
    } catch (const std::exception& x) {
        fprintf(stderr, "[glimmer] prompt: %s\n", x.what());
        still_alive(h, "a prompt");
        if (Reply* r = h->s->running(i)) r->fault = std::string("the prompt could not be computed: ") + x.what(), h->faults++;
        return -1;
    }
}
// several prompts in one forward; done[i]: 1 complete, 0 not yet, below 0 this prompt failed (qe_slot_fault), the others go on
API int qe_prefill_multi(void* p, const int* slots, int n, int budget, int* done) {
    Handle* h = H(p);
    std::fill(done, done + n, 0);
    try {
        std::vector<int> d;
        const std::vector<int> s(slots, slots + n);
        std::vector<int> was;                                 // tokens computed before: which prompts got rows
        for (int i : s) was.push_back(h->reply(i).c->done);
        const int rows = h->s->prefill_multi(s, std::max(1, budget), d);
        std::copy(d.begin(), d.end(), done);
        int got = 0;
        for (int i = 0; i < n; i++) h->faults += d[i] < 0, got += h->reply(s[i]).c->done > was[i] || d[i] == 1;
        return rows ? std::max(got, 1) : got;
    } catch (const std::exception& x) {
        fprintf(stderr, "[glimmer] prompts: %s\n", x.what());
        still_alive(h, "prompts");
        for (int i = 0; i < n; i++) if (Reply* r = h->s->running(slots[i]); r && !r->computed) done[i] = -1, r->fault = std::string("the prompts could not be computed: ") + x.what(), h->faults++;
        return 0;
    }
}
API int qe_prefill_more(void* p, int budget) { return prefill(H(p), H(p)->newest, budget); }
API int qe_prefill_more_slot(void* p, int i, int budget) { return prefill(H(p), i, budget); }
static int finish(Handle* h, int i) {                         // -2: a fault, qe_slot_fault says which
    try {
        const int t = h->s->first(i);
        h->current = i, h->reused = h->s->reused(i);
        if (t >= 0) return t;
    } catch (const std::exception& x) {
        fprintf(stderr, "[glimmer] first token: %s\n", x.what());
        still_alive(h, "a first token");
        if (Reply* r = h->s->running(i)) r->fault = std::string("the first token could not be computed: ") + x.what();
    }
    h->faults++;
    return -2;
}
API int qe_start_finish(void* p) { return finish(H(p), H(p)->newest); }
API int qe_start_finish_slot(void* p, int i) { return finish(H(p), i); }
API int qe_num_prefills(void* p) { int n = 0; for (int i = 0; i < H(p)->slots; i++) { Reply* r = H(p)->s->running(i); n += r && r->first < 0; } return n; }
API int qe_prefill_pos(void* p, int i) { Reply* r = H(p)->s->running(i); return r && r->first < 0 ? r->c->done : -1; }
API int qe_prefill_chunk(void* p) { return H(p)->e->max_rows(); }
API void qe_prefill_cancel(void*, int) {}                      // nothing runs between two calls: the release that follows is enough
API int qe_start3(void* p, const int* ids, int n, int k, unsigned long long a, int hint) {
    const int i = qe_start_begin(p, ids, n, k, a, hint, nullptr, 0, nullptr, 0);
    if (i < 0) return i;
    int r;
    while (!(r = prefill(H(p), i, 1 << 30))) {}
    return r < 0 ? r : finish(H(p), i);
}
API int qe_last_reused(void* p) { return H(p)->reused; }
API int qe_last_slot(void* p) { return H(p)->current; }
API int qe_last_copied(void*) { return 0; }
API int qe_last_from_archive(void*) { return 0; }
API void qe_release(void* p, int i) { guard("release", [&] { if (H(p)->s->running(i)) H(p)->s->release(i); }); }

// ---- steps
API void qe_set_concurrent(void* p, int on) { H(p)->concurrent = on != 0; }
API void qe_resume(void* p, int i) { H(p)->current = i; }
API void qe_set_limit(void* p, int i, int tokens) { if (Reply* r = H(p)->s->running(i)) r->limit = std::max(1, tokens); }
API void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    for (int k = 0; k < n; k++) cnt[k] = 0;
    Handle* h = H(p);
    try {
        std::vector<std::vector<int>> o;
        h->s->step({slots, slots + n}, o);
        for (int k = 0; k < n; k++) cnt[k] = (int)o[k].size(), std::copy(o[k].begin(), o[k].end(), out + (size_t)k * 64);
    } catch (const std::exception& x) {
        fprintf(stderr, "[glimmer] step: %s\n", x.what());
        still_alive(h, "a step");
        for (int k = 0; k < n; k++) if (Reply* r = h->s->running(slots[k]); r && r->fault.empty()) r->fault = std::string("the step failed: ") + x.what();
    }
    for (int k = 0; k < n; k++) if (Reply* r = h->s->running(slots[k]); r && !r->fault.empty()) h->faults++;
}
API int qe_spec_step(void* p, int* out) { int c = 0; const int i = H(p)->current; qe_step_batch(p, &i, 1, out, &c); return c; }
API long long qe_fault_count(void* p) { return H(p)->faults; }
API int qe_slot_fault(void* p, int i, char* buf, int n) {      // read once
    Reply* r = H(p)->s->running(i);
    if (!r || r->fault.empty()) return 0;
    snprintf(buf, n, "%s", r->fault.c_str()), r->fault.clear();
    return 1;
}

// ---- masks, forced tokens, stops
API unsigned* qe_mask_buffer(void* p, int i) { return H(p)->e->masks(i); }
API int* qe_spec_io(void* p, int i) { return H(p)->s->io(i); }   // the server asks once per slot and keeps it
API void qe_constrain(void* p, int i, int on) {
    guard("constrain", [&] {
        Reply& r = H(p)->reply(i);
        r.constrained = on != 0, r.io[16] = 0;
        if (!on) r.capture = false;                           // logits capture ends with it (qe_capi.h)
        if (on) H(p)->s->refresh_drafts(i);
    });
}
API int qe_constrained(void* p, int i) { Reply* r = H(p)->s->running(i); return r && r->constrained; }
API int qe_force(void* p, int i, const int* ids, int n) {
    return guard("force", 0, [&] { if (n > 0 && !valid(ids, n)) return 0; H(p)->reply(i).force.assign(ids, ids + std::max(0, n)); return 1; });
}
API int qe_cut_after(void* p, int i, int tok) { return guard("cut", 0, [&] { H(p)->reply(i).cut_after = tok; return 1; }); }
API void qe_watch_stops(void* p, int i, int on) { guard("stops", [&] { H(p)->reply(i).tell_drafts = on != 0; }); }
API void qe_set_no_ahead(void*, int, int) {}                   // no step is ever queued
API int qe_drafts(void* p, int i, int* out) {
    return guard("drafts", 0, [&] { Reply& r = H(p)->reply(i); H(p)->s->refresh_drafts(i); std::copy(r.drafts.begin(), r.drafts.end(), out); return (int)r.drafts.size(); });
}
API int qe_trim(void* p, int i, int pos) { return guard("trim", 0, [&] { H(p)->s->trim(i, pos); return 1; }); }
API void qe_logits_capture(void* p, int i, int on) { guard("logits", [&] { H(p)->reply(i).capture = on != 0; }); }
API int qe_logits_read(void* p, int i, int row, float* out) {
    Reply* r = H(p)->s->running(i);
    if (!r || row < 0 || (size_t)(row + 1) * VOCAB > r->captured.size()) return 0;
    for (int k = 0; k < VOCAB; k++) out[k] = SOFTCAP * tanhf(r->captured[(size_t)row * VOCAB + k] * (OUT_MULT / SOFTCAP));
    return VOCAB;
}

// ---- steering: the selection holds for the starts that follow
API int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi) { return qsteer::steer_select(H(p)->vectors, H(p)->vector_def, vec, scale, mode, lo, hi, &H(p)->sel); }
API int qe_set_steering(void* p, int vec, float scale) { return qe_set_steering_ex(p, vec, scale, -1, -1, -1); }
API const char* qe_steer_info(void* p) { return H(p)->vector_info.c_str(); }

// ---- cache, archive, panel
API int qe_can_admit(void* p, int n) { return H(p)->s->room_for(n); }
API int qe_probe_cached(void* p, const int* ids, int n) { return n > 0 ? H(p)->s->probe(ids, n, H(p)->steer()) : 0; }
API void qe_set_prio(void* p, int i, int prio) { if (i >= 0 && i < H(p)->slots) H(p)->prio[i] = prio; }
API int qe_num_pinned(void* p) { int n = 0; for (const auto& c : H(p)->s->all()) n += (int)c->kept.size(); return n; }
API int qe_archive_more(void* p, long long budget) { return guard("archive", 1, [&] { return H(p)->s->save_some((int)std::max<long long>(1, budget / (Engine::PAGE_UNITS * (long long)Engine::UNIT_B))) ? 0 : 1; }); }
API void qe_persist(void* p) { guard("persist", [&] { while (H(p)->s->save_some(64)) {} H(p)->s->spill(); }); }
API int qe_num_archives(void* p) { int n = 0; for (const auto& c : H(p)->s->all()) n += c->slot < 0; return n; }
API int qe_num_disk_archives(void* p) { size_t n, bytes; H(p)->s->disk_info(n, bytes); return (int)n; }
API void qe_mem_guard(void* p) {                              // about once per second: the copies give host memory back when the system runs short, the pool gives card memory; both grow again later
    guard("host memory", [&] {
        Handle* h = H(p);
        const size_t room = qe_hostmem::headroom(true), short_by = qe_hostmem::deficit(true);
        h->s->squeeze(std::min(h->host_wish, h->s->host_used() + room), short_by);
        h->s->share_memory();
    });
}
API void qe_slot_info(void* p, int i, long long* o) {         // {offset, capacity, cached tokens, active, last use, prio}
    std::fill(o, o + 6, 0);
    for (const auto& c : H(p)->s->all()) if (c->slot == i) o[1] = (c->done + 511) / 512 * 512, o[2] = c->done, o[3] = c->busy, o[4] = c->used, o[5] = H(p)->prio.at(i);
}
API void qe_archive_info(void* p, double* o) {                // {ram n, ram bytes, disk n, disk bytes, pinned bytes, pinned used}
    std::fill(o, o + 6, 0.);
    size_t dn, db; H(p)->s->disk_info(dn, db);
    o[0] = qe_num_archives(p), o[1] = o[4] = o[5] = (double)H(p)->s->host_used(), o[2] = (double)dn, o[3] = (double)db;
}
API void qe_pool_counters(void* p, long long* o) { std::copy(H(p)->s->counters, H(p)->s->counters + 3, o); }
API void qe_draft_stats(void* p, int i, long long* o) {       // {verify steps, drafted, accepted, lookup drafted, lookup accepted}
    std::fill(o, o + 5, 0);
    if (Reply* r = H(p)->s->running(i)) o[0] = r->steps, o[1] = r->drafted, o[2] = r->accepted, o[3] = r->looked, o[4] = r->found;
}
