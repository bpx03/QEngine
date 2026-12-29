// C API of the Mistral 5 engine for the server (server/qe_capi.h): library libqmistral5.so. The worker behind it and its rules: capi_srv.h.
// Everything per conversation is in Slot and goes by its number. A call that touches the engine runs on the worker (Handle::call).
#include "capi_srv.h"
#include "memory_start.h"
#include "exchange_comm.h"
#include "moe_cold.h"
#include "../../common/drv_gate.h"
#include "../../common/memory_budget.h"
#include "../../common/img_place.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>

#define API extern "C" __attribute__((visibility("default")))
using namespace m5;

void qe_wd_slow(int) {}                                    // (drv_gate.h: this engine has no device watchdog to hold off)
constexpr int IMG_TOKEN = 1 << 30;                         // ids from here on are image rows (src/common/common.h kImgToken; not included here: no CUDA headers in this file)

static Slot* slot(void* p, int i) {
    Handle* h = (Handle*)p;
    return i >= 0 && i < (int)h->s.size() ? &h->s[i] : nullptr;
}
static void clear(Handle& h, Slot& s) {                    // on the worker
    h.leave(s);
    try { h.finish(s); } catch (const std::exception& x) { exit_broken(x.what()); }
    std::lock_guard<std::mutex> l(h.mu);
    s.fault.clear(), s.starved = s.waits = false, s.pre = false;
    s.state = Slot::idle, s.q.clear(), s.ended = s.constrained = s.want = s.no_lookup = false, s.no_ahead = false, s.pos = 0, s.first = -1;
    s.ids.clear(), s.dev.clear(), s.img0 = s.img_n = 0;
}
// The cards of a start by --devices (QE_DEVICES): 0, 0,1 and so on: the first ones that the process sees, 1 to MAXCARDS of them; empty: all that it sees
static int cards_of(const std::string& dev) {
    if (dev.empty()) return 0;
    std::string all;
    for (int n = 1; n <= MAXCARDS; n++) {
        all += (n > 1 ? "," : "") + std::to_string(n - 1);
        if (dev == all) return n;
    }
    throw std::runtime_error("mistral5: --devices " + dev + ": the engine runs on the first 1 to " + std::to_string(MAXCARDS) + " cards that it sees, as 0 or 0,1,2; choose and order them with CUDA_VISIBLE_DEVICES");
}
// The largest context up to `want` that fits beside the weights: the cards say what is free, the engine what it needs
static int fit_context(const Config& c, int want) {
    const int n = context_that_fits(c);
    return std::max(4096, std::min(want, n)) / 4096 * 4096;
}

API void* qe_create(const char* model_dir, const char* devices, int max_t, const char*) {
    auto h = std::make_unique<Handle>();
    try {
        Config& c = h->cfg;
        if (model_dir && *model_dir) c.model = model_dir;
        std::string dev = devices ? devices : "";
        const int ng = c.cards = engine_cards(cards_of(dev));
        h->sh = shape_of(ng), h->pause_ms = pause_def(ng);
        if (const char* t = getenv("M5_XALIAS"); t && atoi(t)) throw std::runtime_error("mistral5: M5_XALIAS is a timing test of m5_run (it gives wrong text): not in a server");
        if (const char* t = getenv("M5_COLD"); t && *t) c.cold = atoi(t);   // routed experts per MoE layer in host RAM (the least routed); unset: 3 cards none, 2 cards what VRAM needs
        const char* g = getenv("M5_GDP");                  // int8 (default, the fast mode) or bf16 (the original mode): how the projections of the recurrent layers are stored
        if (g && *g) {
            if (strcmp(g, "int8") && strcmp(g, "bf16")) throw std::runtime_error("mistral5: M5_GDP must be int8 or bf16");
            c.gdp8 = !strcmp(g, "int8");
        }
        const char* v = getenv("M5_KV");                   // split (default on three and four cards): every card holds the K/V rows of its share of the positions; copy: all of them, a shorter context (attention_split.cuh); ram (default on one and two cards): split, K/V rows in host RAM
        if (v && *v) {
            if (strcmp(v, "copy") && strcmp(v, "split") && strcmp(v, "ram")) throw std::runtime_error("mistral5: M5_KV must be split, copy or ram");
            c.kv_split = strcmp(v, "copy") != 0, c.kv_ram = !strcmp(v, "ram");
        } else if (h->sh.places) c.kv_ram = true;
        if (const char* t = getenv("M5_KV_BITS"); t && *t) {   // bits of a value in the K/V cache: 8 (default: FP8, as Mistral publishes the model), 4 (half the bytes: longer contexts and more conversations, less exact) or 16 (BF16: twice the bytes, no nearer to the published model); the server's --kv-bits
            const KvForm* f = kv_form_find(t);
            if (!f) throw std::runtime_error("mistral5: M5_KV_BITS (--kv-bits) must be 16, 8 or 4");
            c.kv_form = f->id;
        }
        if (h->sh.places)                                  // switches for several cards that do nothing here: said, not silent
            for (const char* n : {"M5_COLD", "M5_KV_SPLIT", "M5_COLD_FOLLOW", "M5_PROMOTE"}) if (const char* q = getenv(n); q && *q) fprintf(stderr, "mistral5: %s has no effect on one card (the routed experts lie by place: M5_XCOPY, M5_SWAP; the K/V rows of all heads on the one card)\n", n);   // one card: the K/V rows in host RAM unless M5_KV says otherwise: on the card a position costs 5,940 B that the routed experts' slots lose (memory_one.h), in host RAM 1,224
        if (const char* q = getenv("M5_PROMOTE"); !h->sh.places && !h->sh.swaps && q && *q) fprintf(stderr, "mistral5: M5_PROMOTE has no effect on three and four cards (on two alone experts change places)\n");   // two cards: experts in host RAM that are picked often change places with rarely picked ones in VRAM (1, on; same text); 0: the places stay as loaded
        if (const char* t = getenv("M5_KV_RAM_TOKENS"); t && *t) {   // M5_KV=ram: the pool of all conversations together, in positions (4M, 500K) or host memory (20G); default: what host RAM and VRAM give. At most that; one card keeps the room for it before the experts take the rest (memory_one.h one_grant), unless M5_COLD_KEEP_GB is set
            char* e = nullptr;
            const double x = strtod(t, &e);
            const char u = e && *e ? (char)toupper(*e) : 0;
            if (x <= 0 || (u && u != 'K' && u != 'M' && u != 'G')) throw std::runtime_error("mistral5: M5_KV_RAM_TOKENS: positions (4000000, 500K, 4M) or GiB of host memory (20G)");
            if (u == 'G') c.ram_gib = x; else c.ram_tokens = (long long)(x * (u == 'K' ? 1e3 : u == 'M' ? 1e6 : 1));
        }
        if (const char* t = getenv("M5_KV_CACHE_ROWS"); t && *t) c.kv_cache = std::max(256, atoi(t));   // M5_KV=ram: K/V rows per layer that each card keeps (32768)
        if (const char* t = getenv("M5_KV_SPLIT"); t && *t && !kv_split_arg(t, c.kv_uneven, c.kv_blocks, ng))   // M5_KV=ram, 3 cards: equal, the cards' shares of the positions (4,1,4), or auto (default): uneven where one card has little VRAM
            throw std::runtime_error("mistral5: M5_KV_SPLIT must be auto, equal or the shares of the cards (4,1,4)");
        if (const char* t = getenv("M5_TEST_NAN")) h->nan_at = atoi(t);     // test only, see Handle
        if (const char* t = getenv("M5_TEST_DEAD")) h->dead_at = atoi(t);   // test only, see Handle
        if (const char* t = getenv("M5_TEST_UNPIN_S"); t && *t) h->unpin_s = atof(t);   // test only: seconds idle before the host rows go back (M5_KV=ram; 30)
        const char* n = getenv("M5_SLOTS");                // conversations that can run at once, 1..32; the others wait
        const char* pages = getenv("M5_TEST_POOL");        // test only: pages of the pool instead of what is left of every card
        c.pool = pages && *pages ? atoi(pages) : -1;
        c.mtp = 5;                                         // drafts of a step from the MTP layer at most; the server's --mtp-k. 0: no drafts of any kind, and the layer is not loaded
        if (const char* t = getenv("M5_MTP"); t && *t) {   // drafts of a step from the MTP layer at most, 0..5 (5); the server sets it from --mtp-k. 0: no drafts of any kind, also none copied from the text; the MTP layer is not loaded then
            if (!isdigit((unsigned char)*t)) throw std::runtime_error("mistral5: M5_MTP (--mtp-k) must be a number, 0 to 5");
            c.mtp = std::min(atoi(t), 5);
        }
        c.seqs = n && *n ? std::min(std::max(atoi(n), 1), MAXR) : MAXR, c.rows = c.seqs > 1 ? MAXR : 8;
        const char* rw = getenv("M5_ROWS");                // rows that a decode step can have, 8, 16 or 32 (32): fewer need less VRAM, and no more conversations than that run at once
        if (rw && *rw) {
            const int x = atoi(rw);
            if (x != 8 && x != 16 && x != 32) throw std::runtime_error("mistral5: M5_ROWS must be 8, 16 or 32");
            if (n && *n && c.seqs > x) throw std::runtime_error("mistral5: M5_SLOTS is larger than M5_ROWS: every conversation needs a row of the step");
            c.rows = x, c.seqs = std::min(c.seqs, x);
        }
        c.lookup = c.mtp > 0;
        if (const char* t = getenv("M5_LOOKUP"); t && *t && c.mtp) c.lookup = atoi(t) != 0;   // lookup drafts beside the MTP drafts: copies of what followed an earlier match in the conversation (1, on: file edits +42 % at c=8; 0: off)
        if (const char* t = getenv("M5_LK_MIN"); t && *t) c.lk_min = std::max(4, atoi(t));   // lookup drafts: shortest match that drafts, if the MTP layer agrees (6)
        if (const char* t = getenv("M5_LK_LO"); t && *t) c.lk_lo = std::clamp(atoi(t), 1, 7);   // lookup drafts: drafts of such a match (4)
        if (const char* t = getenv("M5_LK_HI"); t && *t) c.lk_hi = std::max(4, atoi(t));   // lookup drafts: a match this long drafts at once (12)
        if (const char* t = getenv("M5_LK_LMAX"); t && *t) c.lk_max = std::clamp(atoi(t), 1, 7);   // lookup drafts: drafts of a long match (7)
        // QE_STEER / QE_STEER_DIR / QE_STEER_DEFAULT (src/common/steer.h): in front of the engine, whose steps hold the address of the vectors. One that QE_STEER names and that does not fit refuses the start
        h->steer = qsteer::steer_load_env(H, Engine::model_blocks(), c.model, &h->steer_def, STEER_LAYERS);
        h->steer_info = qsteer::steer_info_json(h->steer, h->steer_def);
        for (const auto& v : h->steer) fprintf(stderr, "mistral5: %s (%s)\n", v.log_line().c_str(), STEER_LAYERS);
        c.steer = qsteer::steer_pack(h->steer);
        if (qsteer::steer_select(h->steer, h->steer_def, -2, 1.f, -1, -1, -1, &h->steer_next)) throw std::runtime_error("mistral5: the default steering vector cannot be used");
        if (const qsteer::SteerSel& s = h->steer_next; s.on()) c.steer0 = {s.vec, s.mode, s.lo, s.hi, s.scale};
        const int want = std::max(4096, max_t);
        // What gives way when the cards are small (memory_start.h). A start that still fails for lack of VRAM is planned again with 0.3 GiB less, the doubt of the reckoning
        const Config asked = c;
        double lack = 0; bool asked_host = false;
        auto plan = [&] {
            StartPlan first;
            first.ram = asked.kv_ram, first.rows = asked.rows, first.cache = asked.kv_cache, first.cold = std::max(asked.cold, 0);
            StartSet set;
            set.kv = v && *v, set.rows = (rw && *rw) || asked.seqs == 1, set.cold = asked.cold >= 0, set.least = n && *n ? asked.seqs : 1;
            if (const char* t = getenv("M5_KV_CACHE_ROWS")) set.cache = *t != 0;
            StartNeed need = start_need(asked);
            need.free -= lack;
            const StartPlan p = start_plan(need, first, set, want);
            const std::string line = start_line(need, p, first, want);
            if (!p.ok) throw std::runtime_error(line);
            fprintf(stderr, "%s\n", line.c_str());
            c = asked, c.prompts_host = asked_host, c.kv_ram = p.ram, c.rows = p.rows, c.seqs = std::min(asked.seqs, p.rows), c.kv_cache = p.cache, c.cold = p.cold > 0 ? p.cold : asked.cold, c.ctx = p.ctx;
            c.whole = lack < 0.8;   // a guess that was a little too low costs experts, not most of the context: 0.25 GiB are 800,000 positions with K/V in host RAM. After three tries the context gives way
        };
        const bool planned = start_planned(ng) && c.kv_split && c.cold != -2;   // --kv copy holds four times the rows, -2 fills the cards by itself: both as asked
        if (planned) plan();
        // Two cards, nothing set about it: the K/V rows lie in host RAM, and what they took of the cards holds routed experts [m5-2c-kvram]: an expert in host RAM costs every token, a K/V row there
        // about 3 % of a step. The host pins 4 GB less at the start (46 experts a layer) and the rows as the pool fills, 10 GB for all of it. M5_KV=split: as in 2.7.1
        int rows_out = 0;                                  // 0: as set; 1: in host RAM, with room for a whole context; 2: that did not fit there: on the cards; 3: that neither: in host RAM with the context that fits
        double keep = 0;
        if (auto set = [](const char* n) { const char* q = getenv(n); return q && *q; }; cold_by_room(ng) && !set("M5_KV") && !set("M5_COLD") && !set("M5_COLD_KEEP_GB")) {
            int g = 0; double image = 0;
            if (const char* q = getenv("M5_VISION_ROOM"); !q || sscanf(q, "%d:%lf", &g, &image) != 2) image = 0;   // (the server sets it with --vision 1)
            if (rows_to_host(c, std::min(want, 1 << 20), image)) rows_out = 1, c.ram_must = true, keep = c.cold_keep;
        }
        for (c.ctx = planned ? c.ctx : fit_context(c, want);;) {
            try { h->e = std::make_unique<Engine>(c); break; }
            catch (const std::exception& x) {
                if ((rows_out == 1 && strstr(x.what(), "host") && !strstr(x.what(), "experts per layer")) || (rows_out == 2 && !strstr(x.what(), "cannot allocate"))) {   // host memory that is short, cannot be pinned, or that the cards cannot use (short for the experts: the other way needs more of it)
                    rows_out++, c.kv_ram = rows_out == 3, c.ram_must = false, c.cold_keep = c.kv_ram ? keep : 0, c.ctx = fit_context(c, want);
                    fprintf(stderr, "mistral5: this start does not fit (%s): once more with the K/V rows %s\n", x.what(), c.kv_ram ? "in host RAM and the context that fits" : "on the cards (M5_KV=split)");
                    continue;
                }
                if (!strstr(x.what(), "cannot allocate") && !(planned && strstr(x.what(), "no VRAM for"))) throw;   // the latter: the experts' own range (load.cuh)
                if (strstr(x.what(), PEER_ROOM) && !c.prompts_host) {   // less memory would not help: the pool takes what is free again
                    fprintf(stderr, "mistral5: this start does not fit (%s): once more with the prompts' rows through host memory, so that the other cards need not reach the pool (QE_P2P=0 starts at once)\n", x.what());
                    c.prompts_host = asked_host = true;
                    continue;
                }
                if (planned && !strstr(x.what(), "host RAM") && !strstr(x.what(), "M5_KV_RAM_TOKENS")) {
                    if ((lack += 0.3) > 2.) throw;
                    fprintf(stderr, "mistral5: this start does not fit (%s): planning again with %.1f GiB less a card\n", x.what(), lack);
                    plan();
                    continue;
                }
                if (c.cold == -2) {   // after the fallback the context hardly changes what fails (the experts already left VRAM as far as it is short): one try at 4,096, then the error (review of a87960862, M1)
                    if (c.ctx > 4096) { fprintf(stderr, "mistral5: a context of %d tokens does not fit with experts in host RAM (%s), trying 4096\n", c.ctx, x.what()); c.ctx = 4096; continue; }
                    throw;
                }
                if (c.ctx >= 8192) {
                    fprintf(stderr, "mistral5: a context of %d tokens does not fit (%s), trying less\n", c.ctx, x.what());
                    if (planned) { c.ctx = c.ctx / 2 / 4096 * 4096; continue; }   // host RAM: a load for every sixteenth would take minutes
                    c.ctx = c.ctx * 15 / 16 / 4096 * 4096;
                    continue;
                }
                // not when the host RAM or M5_KV_RAM_TOKENS bounds the pool (M5_KV=ram): experts in host RAM cannot help there (review of a87960862, L1)
                if (!h->sh.places && !cold_by_room(ng) && c.cold == -1 && !strstr(x.what(), "host RAM") && !strstr(x.what(), "M5_KV_RAM_TOKENS")) {   // VRAM taken by others before the start: not even a 4,096 context beside all experts; degrade instead of refusing (2.6.0 release stress, hog of 3 GB per card)
                    fprintf(stderr, "mistral5: WARNING not even a context of %d tokens fits beside all routed experts in VRAM (%s): the least routed of each layer go to host RAM as far as VRAM needs "
                                    "(as M5_COLD; decode is slower)\n", c.ctx, x.what());
                    c.cold = -2, c.ctx = fit_context(c, want);
                    continue;
                }
                throw;
            }
        }
        c.ctx = h->e->context();
        if (c.ctx < want) fprintf(stderr, "mistral5: WARNING context reduced from %d to %d tokens: the most that this start can serve (free VRAM%s, or what the cards can select among at once: the lines above say which)\n", max_t, c.ctx, c.kv_ram ? ", host RAM" : "");
        if (!c.mtp) fprintf(stderr, "mistral5: %s mode, at most %d requests at once, context %d tokens, no drafts (--mtp-k 0, M5_MTP=0): one token a step\n%s", c.gdp8 ? "fast (GDP INT8)" : "original (GDP bf16)", c.seqs, c.ctx, h->e->vram().c_str());
        else fprintf(stderr, "mistral5: %s mode, at most %d requests at once, context %d tokens, at most %d drafts per step%s\n%s", c.gdp8 ? "fast (GDP INT8)" : "original (GDP bf16)", c.seqs, c.ctx, c.mtp,
                c.lookup ? ", lookup drafts on (M5_LOOKUP=0: off)" : ", lookup drafts off (M5_LOOKUP=0)", h->e->vram().c_str());
        fprintf(stderr, "mistral5: K/V cache with %s: %d bytes a token in all attention layers, and %d for the index keys (M5_KV_BITS)\n", KV_FORMS[c.kv_form].text, (8 + (c.mtp > 0)) * KV_FORMS[c.kv_form].kvb, (8 + (c.mtp > 0)) * IXB8);
        for (int i = 0; i < c.seqs; i++) {
            Slot& s = h->s.emplace_back();
            s.h = h.get(), s.id = i, s.masks.assign((size_t)8 * MASKW, ~0u);
        }
        h->pool = h->e->pool_ends() ? KvPool(h->sh, h->e->pool_ends()) : KvPool(h->sh, h->e->pool_pages(), h->e->state_span());
        const char* a = getenv("QE_KV_ARCHIVE_GB");       // host memory for the conversations that are over (GiB); 0: none is kept; unset: the host-RAM plan
        double arch_gib = a && *a ? std::max(0., atof(a)) : 128.;
        {  // [arch-host] the host-RAM plan (memory_budget.h), as the 27B and Flash-Next: the archive gets a third of what the host has
            // left after the server, the pinned embeddings and the K/V rows in host RAM (M5_KV=ram), at least 128 GiB where that
            // fits; a set QE_KV_ARCHIVE_GB is kept as set (a warning when it does not fit; the archive's guard keeps it below
            // MemAvailable - margin either way, capi_archive.h)
            namespace hb = qe_hostbudget;
            hb::In in;
            in.tag = "mistral5: ", in.cards = ng;
            in.total = (double)qe_hostmem::total(), in.avail = (double)qe_hostmem::available(true);
            const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
            in.cg_limit = cg.limit, in.cg_anon = cg.anon;
            in.margin_now = (double)qe_hostmem::margin();
            if (env_double("QE_HOST_RESERVE_GB", -1.0) >= 0) in.reserve = env_double("QE_HOST_RESERVE_GB", -1.0) * 1e9;
            in.base = std::max(0.0, env_double("QE_HOST_BASE_GB", 6.0)) * 1e9;
            in.fixed = (double)VOCAB * H * 2 + (double)h->e->cold_bytes() + (c.kv_ram ? (double)h->e->pool_pages() * (double)h->e->kv_bytes() : 0.);   // embeddings (bf16, pinned) + the K/V rows in host RAM (kv_bytes counts the index rows too: a little more)
            in.arch_def = 128. * 1073741824.;
            if (a && *a) in.arch_user = arch_gib * 1073741824.;
            in.arch_env = "QE_KV_ARCHIVE_GB", in.pref_env = "", in.prefix_needs_archive = false;
            const hb::Out o = hb::plan(in);
            for (const std::string& w : o.warn) fprintf(stderr, "mistral5: host RAM plan: warning: %s\n", w.c_str());
            fprintf(stderr, "%s\n", hb::line(in, o).c_str());
            if (!(a && *a)) arch_gib = o.archive / 1073741824.;
        }
        h->archive_min = std::max(0, env_int("M5_ARCHIVE_MIN_TOKENS", 0));   // conversations with fewer tokens behind their shared system prompt are not kept: many short requests do not push out the long ones (0: all are kept)
        h->ar = std::make_unique<Archive>(arch_gib);
        h->ar->page = h->sh.KVPG;
        HostMem::get().ready({{h->e->kv_bytes(), 8}, {h->e->state_bytes(), 4}});   // memory for two turns that end together, 0.27 GB: a turn writes one or two pages of rows and two states
        if (const char* w = getenv("M5_LOOP_LOG")) h->loop_log = atoi(w) != 0;   // 1: where the worker's time went, a line at the end of every request (capi_srv.h LoopStat)
        if (const char* w = getenv("M5_START_LINGER_US"); w && *w) {   // microseconds the worker waits for the next call of a request that starts, before a round of the other replies (300; 0: off)
            if (!isdigit((unsigned char)*w)) throw std::runtime_error("mistral5: M5_START_LINGER_US must be a number of microseconds, 0 to 5000");
            h->start_linger_us = std::clamp(atoi(w), 0, 5000);
        }
        if (const char* w = getenv("M5_PAUSE_MS"); w && *w) {   // milliseconds that a prompt chunk lasts at most while a reply is written (350 on three cards; 0: no limit, chunks of 8,192 tokens as in 2.6.2)
            if (!isdigit((unsigned char)*w)) throw std::runtime_error("mistral5: M5_PAUSE_MS must be a number of milliseconds, 0 to 10000");
            h->pause_ms = std::clamp(atoi(w), 0, 10000);
        }
        if (const char* w = getenv("M5_WARM")) h->keep_warm = atoi(w) != 0;   // 0: a conversation gives its pages back after every reply and comes back from the archive (1: it keeps them until others need them)
        fprintf(stderr, "mistral5: K/V pool of %lld tokens for all slots, archive of at most %.1f GiB in host memory%s\n", h->pool.tokens(), arch_gib,
                a && *a ? " (QE_KV_ARCHIVE_GB)" : " (host-RAM plan)");
        h->th = std::thread([p = h.get()] { p->loop(); }), h->th2 = std::thread([p = h.get()] { p->copier(); });
        return h.release();
    } catch (const std::exception& x) {
        fprintf(stderr, "%s\nmistral5: qe_create failed\n", x.what());
        return nullptr;
    }
}
API void qe_destroy(void* p) {
    Handle* h = (Handle*)p;
    if (!h) return;
    { std::lock_guard<std::mutex> l(h->mu); h->quit = true, h->copy_waits = true; h->wake(), h->copy_work.notify_one(); }
    h->th.join(), h->th2.join();
    delete h;
}
API void qe_end(void* p) { ((Handle*)p)->ar->end(); }      // the last call before the process ends without qe_destroy: the archive's memory goes back (Archive::end)
API void qe_set_exit_hook(void (*f)(const char*)) { exit_hook = f; }
API int qe_max_context(void* p) { return ((Handle*)p)->cfg.ctx; }
API long long qe_pool_tokens(void* p) { return ((Handle*)p)->pool.tokens(); }
API int qe_vocab(void*) { return VOCAB; }
API int qe_num_slots(void* p) { return (int)((Handle*)p)->s.size(); }
API int qe_can_admit(void* p, int n) {
    Handle* h = (Handle*)p;
    std::lock_guard<std::mutex> l(h->mu);
    bool room = false;
    for (Slot& s : h->s) { room |= s.state == Slot::idle; if (s.parked) return 0; }   // Handle::start refuses then: a parked reply goes on first
    return room && n < h->cfg.ctx && h->admits(n, h->alone(nullptr));
}
API double qe_warmup(void* p, int) {                       // greedy and sampled: both are a few graphs
    Handle* h = (Handle*)p;
    const auto t0 = std::chrono::steady_clock::now();
    const int w = h->cfg.lookup ? 8 : h->cfg.mtp + 1;      // copies: up to 7 drafts
    h->call([&] { try { h->e->warm(w, false), h->e->warm(w, true); } catch (const std::exception& x) { fprintf(stderr, "mistral5: warm-up: %s\n", x.what()); } });
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
// the newest prompt whose first token is not chosen yet, and the next start
API void qe_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, u64 seed) {
    Handle* h = (Handle*)p;
    Sampling s;
    s.temp = temperature, s.top_p = top_p, s.top_k = top_k, s.min_p = min_p, s.seed = seed;
    std::lock_guard<std::mutex> l(h->mu);
    h->next = s;
    if (Slot* q = slot(p, h->newest); q && q->state == Slot::prompt) s.ban = q->sp.ban, s.bias = q->sp.bias, q->sp = s;
}
API void qe_ban_tokens(void* p, int i, const int* ids, int n) {   // before the first token; later only in lockstep
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] {
        s->sp.ban.assign(ids, ids + std::max(n, 0));
        std::erase_if(s->sp.ban, [](int t) { return t < 0 || t >= VOCAB; });
        if (s->state == Slot::ready || s->state == Slot::running) h->e->sampling(i, s->sp, true);
    });
}

// After qe_set_sampling, which turns it off, for the same reply; the seed tokens count as if each had come once
API void qe_set_penalty(void* p, float presence, float frequency, const int* seed, int n) {
    Handle* h = (Handle*)p;
    auto fix = [](float v) { return std::isfinite(v) ? std::min(std::max(v, -100.f), 100.f) : 0.f; };
    std::lock_guard<std::mutex> l(h->mu);
    Slot* q = slot(p, h->newest);
    for (Sampling* s : {&h->next, q && q->state == Slot::prompt ? &q->sp : nullptr}) if (s) {
        s->presence = fix(presence), s->frequency = fix(frequency), s->seen.clear();
        for (int i = 0; seed && i < n; i++) if (seed[i] >= 0 && seed[i] < VOCAB) s->seen[seed[i]] = 1;
    }
}
// For the whole reply, after qe_start_begin; n = 0 clears it. 0: refused, nothing has changed
API int qe_logit_bias(void* p, int i, const int* ids, const float* vals, int n) {
    Handle* h = (Handle*)p;
    Slot* s = slot(p, i);
    if (!s || n < 0 || (n && (!ids || !vals))) return 0;
    std::unordered_map<int, float> b;
    for (int k = 0; k < n; k++) { if (ids[k] < 0 || ids[k] >= VOCAB || !std::isfinite(vals[k])) return 0; if (vals[k] != 0.f) b[ids[k]] = vals[k]; }
    h->call([&] {
        s->sp.bias = std::move(b);
        if (s->state == Slot::ready || s->state == Slot::running) h->e->sampling(i, s->sp, true);
    });
    return 1;
}

// ---- a prompt. Codes: -1 no free slot or no room, -2 bad input, -3 too long, -6 the host memory of its rows is being pinned beside running replies: again in a moment (Handle::host_waits)
// img: the image rows of the prompt, bf16 [img_rows][3072] in host memory, in prompt order; one per id >= IMG_TOKEN (content ids: the archive matches them). No positions: the model has no
// RoPE, rope3 and delta are ignored. The rows behind what the archive has of the prompt are copied into the image table before the call returns, the others are not read: a turn of a
// conversation with 93 images copied 0.7 GB otherwise, while every running reply waited [m5-img-behind]
API int qe_start_begin(void* p, const int* ids, int n, int k, u64, int system, const void* img, int img_rows, const int*, int) {
    Handle* h = (Handle*)p;
    if (!ids || n < 1) return -2;
    if (n >= h->cfg.ctx) return -3;
    int rows = 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] >= IMG_TOKEN) { rows++; continue; }
        if (ids[i] < 0 || ids[i] >= VOCAB) return -2;
    }
    if (rows != img_rows || (rows && !img)) {
        fprintf(stderr, "mistral5: start: %d image rows in the prompt, %d embeddings\n", rows, img_rows);
        return -2;
    }
    std::unique_lock<std::mutex> l(h->mu);
    for (size_t i = 0; i < h->s.size(); i++) {
        Slot& s = h->s[i];
        if (s.state != Slot::idle) continue;
        s.state = Slot::prompt, s.ids.assign(ids, ids + n), s.k = k, s.sp = h->next, s.sel = h->steer_next, s.sp.ban.clear(), s.sp.bias.clear(), s.capture = false, s.logits.clear(), s.fault.clear(), s.told = false;
        std::fill(std::begin(s.io), std::end(s.io), 0);
        h->newest = (int)i;
        l.unlock();
        bool ok = true;
        bool soon = false;
        h->call([&] {
            try { ok = h->start(s, system), soon = !ok && h->host_soon; } catch (const std::exception& x) { s.fault = x.what(); }
            const int known = (int)std::count_if(ids, ids + (ok ? s.pos.load() : 0), [](int t) { return t >= IMG_TOKEN; }), fresh = rows - known;   // (start only finds where the prompt goes on: nothing has read an id yet)
            if (ok && fresh) try {                         // in the first gap the other image prompts in flight leave
                std::vector<std::pair<int, int>> used;
                for (Slot& y : h->s) if (&y != &s && y.state == Slot::prompt && y.img_n) used.push_back({y.img0, y.img_n});
                const int base = qe_img::first_gap(std::move(used), fresh);
                h->e->image_rows(base, (const char*)img + (size_t)known * H * 2, fresh);
                s.img0 = base, s.img_n = fresh, s.dev.assign(ids, ids + n);
                for (int q = s.pos, j = 0; q < n; q++) if (ids[q] >= IMG_TOKEN) s.dev[q] = IMG_TOKEN + base + j++;
            } catch (const std::exception& x) { exit_broken(x.what()); }   // (a CUDA error: the cards cannot go on)
            if (!ok) clear(*h, s);
        });
        return ok ? (int)i : soon ? -6 : -1;
    }
    return -1;
}
// About `budget` rows of the prompt, whole chunks of 32; 1: the prompt is done (or it failed, qe_start_finish_slot tells)
API int qe_prefill_more_slot(void* p, int i, int budget) {
    Handle* h = (Handle*)p;
    Slot* s = slot(p, i);
    if (!s || s->state != Slot::prompt) return 1;
    bool done = true;
    { std::unique_lock<std::mutex> l(h->mu); h->news.wait(l, [&] { return !s->loading; }); }
    h->call([&] { done = h->prompt(*s, budget); });
    return done;
}
API int qe_start_finish_slot(void* p, int i) {
    Handle* h = (Handle*)p;
    Slot* s = slot(p, i);
    if (!s || s->state != Slot::prompt) return -2;
    while (!qe_prefill_more_slot(p, i, 0)) {}
    h->call([&] {                                          // the first round: one row, the prompt's last token, unless it ran beside others' (first_rounds)
        h->last = i;
        if (!s->pre) {
            h->reply_begins(*s);
            if (s->fault.empty()) h->round(*s);
        }
        s->pre = false;
        std::lock_guard<std::mutex> l(h->mu);
        if (s->q.empty()) {                                // the server tells the client, but has no log line for a fault here
            fprintf(stderr, "mistral5: slot %d: a request of %zu prompt tokens failed at its start: %s\n", i, s->ids.size(), s->fault.empty() ? "no token" : s->fault.c_str());
            s->told = true, h->faults++, s->first = -2, s->ended = true; return;
        }
        s->first = s->q.front(), s->q.pop_front();
        s->state = Slot::ready;                            // the loop starts with the first step call: before it the server can still ask for lockstep
    });
    return s->first;
}
// Several prompts in one chunk (Flash-Next's call, Handle::prompt_multi). done[i] = 1: prompt i is in, or failed (qe_start_finish_slot next). How many got rows; 0: the caller prefills one alone
API int qe_prefill_multi(void* p, const int* slots, int n, int budget, int* done) {
    Handle* h = (Handle*)p;
    for (int i = 0; i < n; i++) done[i] = 0;
    if (n < 2) return 0;
    std::vector<Slot*> v(n);
    for (int i = 0; i < n; i++) v[i] = slot(p, slots[i]);
    int got = 0;
    h->call([&] { got = h->prompt_multi(v, budget, done); });
    return got;
}
API int qe_start_mm(void* p, const int* ids, int n, int k, u64 affinity, int hint, const void* img, int img_rows, const int* rope3, int delta) {
    const int i = qe_start_begin(p, ids, n, k, affinity, hint, img, img_rows, rope3, delta);
    return i < 0 ? i : qe_start_finish_slot(p, i);
}
API int qe_prefill_more(void* p, int budget) { return qe_prefill_more_slot(p, ((Handle*)p)->newest, budget); }
API int qe_start_finish(void* p) { return qe_start_finish_slot(p, ((Handle*)p)->newest); }
API int qe_num_prefills(void* p) {
    Handle* h = (Handle*)p;
    std::lock_guard<std::mutex> l(h->mu);
    int n = 0;
    for (Slot& s : h->s) n += s.state == Slot::prompt;
    return n;
}
API int qe_prefill_pos(void* p, int i) { Slot* s = slot(p, i); return s && s->state == Slot::prompt ? s->pos.load() : -1; }
API int qe_start3(void* p, const int* ids, int n, int k, u64 affinity, int hint) {
    const int i = qe_start_begin(p, ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
    return i < 0 ? i : qe_start_finish_slot(p, i);
}
API int qe_last_reused(void* p) { Slot* s = slot(p, ((Handle*)p)->last); return s ? s->reused : 0; }
API int qe_last_slot(void* p) { return ((Handle*)p)->last; }

// ---- decoding
// The reply ends after `tokens` more than the server has taken
API void qe_set_limit(void* p, int i, int tokens) {
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] {
        h->leave(*s);
        std::lock_guard<std::mutex> l(h->mu);
        if (s->state != Slot::ready && s->state != Slot::running) return;
        s->g.left = tokens - (int)s->q.size();
        if (s->g.left < 0) s->q.resize(std::max(tokens, 0)), s->g.left = 0;
        if (s->ended && s->fault.empty() && s->g.stop == Stop::length && s->g.left > 0) s->ended = false;   // more than before
    });
}
API void qe_set_ignore_eos(void* p, int i, int on) {
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] {
        h->leave(*s);
        std::lock_guard<std::mutex> l(h->mu);
        s->g.o.eos = on ? -1 : EOS;
        if (on && s->ended && s->fault.empty() && s->g.stop == Stop::eos) s->ended = false;
    });
}
API int qe_spec_step(void* p, int* out) {
    Slot* s = slot(p, ((Handle*)p)->last);
    int n = 0;
    if (s) ((Handle*)p)->take(&s, 1, out, &n);
    return n;
}
API void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    std::vector<Slot*> v(std::max(n, 0));
    for (int i = 0; i < n; i++) v[i] = slot(p, slots[i]);
    ((Handle*)p)->take(v.data(), n, out, cnt);
}
API void qe_resume(void* p, int i) { if (slot(p, i)) ((Handle*)p)->last = i; }
API void qe_set_concurrent(void*, int) {}
API void qe_set_no_lookup(void* p, int i, int off) {       // no copied drafts for the slot's reply, until its next start
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] {
        h->leave(*s);
        s->no_lookup = off != 0;
        if (s->state == Slot::running) h->e->lookup(s->id, s->toks.data(), (int)s->toks.size(), !s->no_lookup);
    });
}
API void qe_release(void* p, int i) {
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] { clear(*h, *s); h->loop_line(i); });
}
API void qe_reset(void* p) {
    Handle* h = (Handle*)p;
    h->ar->clear();
    std::lock_guard<std::mutex> l(h->mu);
    while (h->cool()) {}
}

// ---- stops
API void qe_watch_stops(void*, int, int) {}
API int qe_ahead_tokens(void*) { return AHEAD + STEP_MAX - 1; }   // tokens of a slot that can wait in its queue beyond those the server took (think_budget.py near())
API void qe_set_no_ahead(void* p, int i, int on) {
    Slot* s = slot(p, i);
    if (!s || s->no_ahead.exchange(on != 0) == (on != 0)) return;
    Handle* h = (Handle*)p;
    std::lock_guard<std::mutex> l(h->mu);
    h->wake();
}
API int qe_drafts(void*, int, int*) { return 0; }          // not told: a stop string in a draft only means that the state cannot be trimmed to it
API int qe_trim(void*, int, int) { return 0; }             // the recurrent state cannot go back once a step is committed

// ---- masks
API unsigned* qe_mask_buffer(void* p, int i) { Slot* s = slot(p, i); return s ? s->masks.data() : nullptr; }
API int* qe_spec_io(void* p, int i) { Slot* s = slot(p, i); return s ? s->io : nullptr; }
// From the next step on every row of the slot has a mask. In a running reply the server has to be in lockstep already (qe_set_no_ahead), else tokens it has not seen come first
API void qe_constrain(void* p, int i, int on) {
    Handle* h = (Handle*)p;
    if (Slot* s = slot(p, i)) h->call([&] {
        h->leave(*s);
        std::lock_guard<std::mutex> l(h->mu);
        if (on && !s->q.empty()) fprintf(stderr, "mistral5: slot %d: masks while %zu tokens wait in the queue\n", i, s->q.size());
        s->constrained = on != 0, s->io[16] = 0, s->capture &= on != 0;
    });
}
API int qe_constrained(void* p, int i) { Slot* s = slot(p, i); return s && s->constrained; }

// ---- logprobs: the logits as the model gives them, before masks, bias and penalties
API void qe_logits_capture(void* p, int i, int on) { if (Slot* s = slot(p, i)) ((Handle*)p)->call([&] { s->capture = on != 0; }); }
API int qe_logits_read(void* p, int i, int row, float* out) {
    Slot* s = slot(p, i);
    if (!s || !s->capture || row < 0 || row >= (int)s->logits.size()) return 0;
    std::copy(s->logits[row].begin(), s->logits[row].end(), out);
    return VOCAB;
}

// ---- room for the vision encoder (server/features/vision_mistral.py): pages of the pool lent to it on card dev, the same contract as Flash-Next's. bytes > 0: free pages from the pool
// whose chunks cover `bytes` are given to the driver, all or nothing, at most once until they are back; a page per request in flight stays free for its growth. Returns the card's free
// bytes after it: >= bytes when the room is there; less: nothing was lent, the encoder waits and asks again. bytes 0: the pages come back (after the encoder's empty_cache).
// Runs on the worker between two jobs. Text requests never wait for it: only free pages are lent, and a reply that finds none waits until they are back.
// dev -1: the room on every card [m5-img-cards]. A page lies on all cards, so the pages of one loan give it everywhere, no page more is taken; the free bytes are those of the card with the
// least. A library without it answers 0 to (-1, 0)
API long long qe_vram_lend(void* p, int dev, long long bytes) {
    Handle* h = (Handle*)p;
    if (dev < -1 || dev >= h->sh.ng) return 0;
    const int c0 = std::max(dev, 0), c1 = dev < 0 ? h->sh.ng : dev + 1;
    long long free = 0;
    h->call([&] {
        try {
            if (bytes <= 0) {
                if (h->lend_c1 > h->lend_c0) {
                    { std::lock_guard<std::mutex> l(h->mu); h->owed = true; }   // (idle_unpin reads it on another thread)
                    if (!h->take_back()) fprintf(stderr, "mistral5: %zu pages lent to the vision encoder cannot be mapped again yet (card %d: %.0f MiB free); retried\n",
                                                 h->pool.lent().size(), h->lend_c0, h->e->free_bytes(h->lend_c0) / 1048576.);
                }
            } else if (h->lend_c1 <= h->lend_c0) {
                std::vector<int> v;
                {
                    std::lock_guard<std::mutex> l(h->mu);
                    int keep = 0;
                    for (Slot& s : h->s) keep += s.state != Slot::idle;
                    long long pb = (long long)h->e->page_bytes(c0);   // of the card whose part of a page is smallest
                    for (int c = c0; c < c1; c++) pb = std::min(pb, (long long)h->e->page_bytes(c));
                    const auto lend = [&](KvPool& q) { return q.lend(bytes, pb, (long long)h->e->pool_chunk(), h->cfg.kv_ram || h->e->state_span() > 1, keep); };   // from the bottom where the states take runs of pages from the top
                    KvPool all = h->if_cool();              // more than the pool can ever give: no conversation loses its pages for it
                    if (lend(all) && h->make_room([&] { return lend(h->pool); })) v = h->pool.lent(), h->lend_c0 = c0, h->lend_c1 = c1;
                }
                for (int c = c0; c < c1 && !v.empty(); c++) {
                    const size_t got = h->e->unmap_pages(c, v);
                    fprintf(stderr, "mistral5: %zu pages of the pool lent to the vision encoder on card %d: %.0f MiB (%.0f MiB asked)\n", v.size(), c, got / 1048576., bytes / 1048576.);
                }
            }
            free = h->e->free_bytes(c0);
            for (int c = c0 + 1; c < c1; c++) free = std::min(free, h->e->free_bytes(c));
        } catch (const std::exception& x) { exit_broken(x.what()); }
    });
    return free;
}
API int qe_drv_gate(int on) { qe_drv::hold(on != 0); return 1; }

// ---- faults and statistics
API long long qe_fault_count(void* p) { return ((Handle*)p)->faults; }
API int qe_slot_fault(void* p, int i, char* buf, int n) {  // read once
    Handle* h = (Handle*)p;
    Slot* s = slot(p, i);
    std::lock_guard<std::mutex> l(h->mu);
    if (!s || !s->told || s->fault.empty() || n < 1) return 0;
    snprintf(buf, n, "%s", s->fault.c_str());
    s->fault.clear();
    return 1;
}
API void qe_draft_stats(void* p, int i, long long* out) {
    Handle* h = (Handle*)p;
    std::lock_guard<std::mutex> l(h->mu);
    for (int k = 0; k < 5; k++) out[k] = slot(p, i) ? h->s[i].st[k] : 0;
}

// ---- archive
static qsteer::SteerSel next_steering(Handle* h) { std::lock_guard<std::mutex> l(h->mu); return h->steer_next; }
API int qe_probe_cached(void* p, const int* ids, int n) { return ids && n > 1 ? ((Handle*)p)->ar->find(ids, n, false, next_steering((Handle*)p)).st.pos : 0; }   // for the steering set last
// Activation steering (server/qe_capi.h, tier 10): vec -2 the server's default, -1 off, else a vector of qe_steer_info; scale multiplies the one of its file; mode and layers -1: those of its file.
// For the next starts and probes, until the next call. 0; -1: refused, nothing has changed
API int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi) {
    Handle* h = (Handle*)p;
    std::lock_guard<std::mutex> l(h->mu);
    return qsteer::steer_select(h->steer, h->steer_def, vec, scale, mode, lo, hi, &h->steer_next);
}
API int qe_set_steering(void* p, int vec, float scale) { return qe_set_steering_ex(p, vec, scale, -1, -1, -1); }
API const char* qe_steer_info(void* p) { return ((Handle*)p)->steer_info.c_str(); }
API void qe_set_prio(void*, int, int) {}                   // no conversation counts more than another
API int qe_num_pinned(void*) { return 0; }
API int qe_last_copied(void* p) { return qe_last_reused(p); }
API int qe_last_from_archive(void* p) { return qe_last_reused(p) > 0; }
API int qe_archive_more(void*, long long) { return 1; }    // nothing is left to save: every reply is saved at its end
API void qe_persist(void*) {}
API int qe_num_archives(void* p) { return ((Handle*)p)->ar->size(); }
API int qe_num_disk_archives(void*) { return 0; }
API void qe_mem_guard(void* p) { ((Handle*)p)->ar->guard(), ((Handle*)p)->idle_unpin(); }   // the server calls it about once a second, also while idle
API void qe_slot_info(void* p, int i, long long* b) {      // {0, room, rows, a request runs, 0, 1, waits for pages}
    Handle* h = (Handle*)p;
    std::fill(b, b + 7, 0ll), b[5] = 1;
    Slot* s = slot(p, i);
    if (!s) return;
    std::lock_guard<std::mutex> l(h->mu);
    if (s->state != Slot::idle) b[1] = (long long)s->pages.kv.size() * h->sh.KVPG, b[2] = s->state == Slot::prompt ? s->pos.load() : (long long)s->ids.size() + s->given, b[3] = 1, b[6] = s->waits && !s->ended;
}
API void qe_archive_info(void* p, double* a) { std::fill(a, a + 6, 0.), a[0] = ((Handle*)p)->ar->size(), a[1] = (double)HostBlob::held(); }
API void qe_pool_counters(void* p, long long* c) { std::fill(c, c + 6, 0ll), c[2] = ((Handle*)p)->ar->dropped; }
API int qe_kv_in_ram(void* p) { return ((Handle*)p)->cfg.kv_ram; }   // M5_KV=ram: the ready line, /v1/models kv_cache
// The pool for /api/stats (engine.pool_pages): {pages, free, lent to the vision encoder, replies waiting for a page, positions per page, 1: K/V rows in host RAM}
API int qe_pool_pages(void* p, long long* out, int n) {
    Handle* h = (Handle*)p;
    long long v[6] = {};
    {
        std::lock_guard<std::mutex> l(h->mu);
        v[0] = h->pool.total(), v[1] = (h->warm.empty() ? h->pool : h->if_cool()).left(), v[2] = (long long)h->pool.lent().size();
        for (const Slot& x : h->s) v[3] += x.state != Slot::idle && x.starved;
    }
    v[4] = h->sh.KVPG, v[5] = h->cfg.kv_ram;
    const int k = std::clamp(n, 0, 6);
    std::copy(v, v + k, out);
    return k;
}
