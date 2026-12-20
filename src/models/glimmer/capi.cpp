#include "../../../server/qe_capi.h"
#include "engine.h"

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int> parse_devices(const char* s) {
    std::vector<int> out;
    if (!s || !*s) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

}  // namespace

extern "C" {

// ======================================================= TIER 0: required
void* qe_create(const char* model_dir, const char* devices, int max_t, const char* /*split*/) {
    try {
        auto devs = parse_devices(devices);
        // num_slots = 0 -> read GLIMMER_SLOTS env (default 32)
        return new glimmer::Engine(model_dir ? model_dir : "", devs, max_t, 0);
    } catch (const std::exception& ex) {
        fprintf(stderr, "[glimmer] qe_create failed: %s\n", ex.what());
        return nullptr;
    }
}

void qe_destroy(void* e) {
    delete static_cast<glimmer::Engine*>(e);
}

int qe_max_context(void* e) {
    return static_cast<glimmer::Engine*>(e)->max_context();
}

void qe_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    glimmer::SamplingCfg s;
    s.temperature = temperature;
    s.top_p = top_p;
    s.top_k = top_k;
    s.min_p = min_p;
    s.seed = (uint64_t)seed;
    static_cast<glimmer::Engine*>(e)->set_sampling(s);
}

void qe_set_penalty(void* e, float presence, float frequency, const int* seed, int n) {
    static_cast<glimmer::Engine*>(e)->set_penalty(presence, frequency, seed, n);
}

void qe_set_no_lookup(void* e, int slot, int off) {
    static_cast<glimmer::Engine*>(e)->set_no_lookup(slot, off != 0);
}

int qe_start3(void* e, const int* ids, int n, int /*k*/, unsigned long long affinity, int hint) {
    return static_cast<glimmer::Engine*>(e)->start(ids, n, nullptr, (uint64_t)affinity, hint);
}

int qe_spec_step(void* e, int* out) {
    return static_cast<glimmer::Engine*>(e)->spec_step_out(out);
}

int qe_last_reused(void* e) {
    return static_cast<glimmer::Engine*>(e)->last_reused();
}

int qe_last_slot(void* e) {
    return static_cast<glimmer::Engine*>(e)->last_slot();
}

void qe_release(void* e, int slot) {
    static_cast<glimmer::Engine*>(e)->release(slot);
}

void qe_prefill_cancel(void* e, int slot) {
    static_cast<glimmer::Engine*>(e)->prefill_cancel(slot);
}

// ======================================================= TIER 1: single optional
int qe_vocab(void* e) {
    return static_cast<glimmer::Engine*>(e)->vocab_size();
}

int qe_num_slots(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_slots();
}

long long qe_pool_tokens(void* e) {
    return (long long)static_cast<glimmer::Engine*>(e)->pool_tokens();
}

int qe_kv_in_ram(void* /*e*/) {
    return 0;
}

int qe_can_admit(void* e, int n) {
    return static_cast<glimmer::Engine*>(e)->can_admit(n);
}

void qe_set_limit(void* e, int slot, int tokens) {
    static_cast<glimmer::Engine*>(e)->set_limit(slot, tokens);
}

void qe_set_ignore_eos(void* e, int slot, int on) {
    static_cast<glimmer::Engine*>(e)->set_ignore_eos(slot, on != 0);
}

double qe_warmup(void* e, int modes) {
    return static_cast<glimmer::Engine*>(e)->warmup(modes);
}

void qe_set_lookahead(void* e, int on) {
    static_cast<glimmer::Engine*>(e)->set_lookahead(on != 0);
}

void qe_reset(void* e) {
    static_cast<glimmer::Engine*>(e)->reset();
}

int qe_par_info(void* e, char* buf, int n) {
    auto* eng = static_cast<glimmer::Engine*>(e);
    int w = snprintf(
        buf, n,
        "{\"mode\":\"tp\",\"ngpu\":%d,\"p2p\":%s,\"quant\":\"fractional_q4_g256\",\"slots\":%d,\"pool_tokens\":%lld}",
        eng->ngpu(), eng->p2p_enabled() ? "true" : "false", eng->num_slots(), (long long)eng->pool_tokens());
    return (w < 0 || w >= n) ? -1 : w;
}

// ======================================================= TIER 2: chunked prefill
int qe_start_begin(void* e, const int* ids, int n, int /*k*/, unsigned long long affinity, int hint,
                   const void* img, int img_rows, const int* rope3, int delta) {
    return static_cast<glimmer::Engine*>(e)->start_begin(
        ids, n, (uint64_t)affinity, hint, img, img_rows, rope3, delta);
}

int qe_prefill_more(void* e, int budget) {
    return static_cast<glimmer::Engine*>(e)->prefill_more(budget);
}

int qe_start_finish(void* e) {
    return static_cast<glimmer::Engine*>(e)->start_finish();
}

int qe_prefill_more_slot(void* e, int slot, int budget) {
    return static_cast<glimmer::Engine*>(e)->prefill_more_slot(slot, budget);
}

int qe_prefill_multi(void* e, const int* slots, int n, int budget, int* done) {
    return static_cast<glimmer::Engine*>(e)->prefill_multi(slots, n, budget, done);
}

int qe_start_finish_slot(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->start_finish_slot(slot);
}

int qe_num_prefills(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_prefills();
}

int qe_prefill_pos(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->prefill_pos(slot);
}

// ======================================================= TIER 3: concurrent batch
void qe_set_concurrent(void* e, int on) {
    static_cast<glimmer::Engine*>(e)->set_concurrent(on != 0);
}

void qe_resume(void* e, int slot) {
    static_cast<glimmer::Engine*>(e)->resume(slot);
}

void qe_step_batch(void* e, const int* slots, int n, int* out, int* cnt) {
    static_cast<glimmer::Engine*>(e)->step_batch(slots, n, out, cnt);
}

// ======================================================= TIER 4: prompt cache bookkeeping
int qe_probe_cached(void* e, const int* ids, int n) {
    return static_cast<glimmer::Engine*>(e)->probe_cached(ids, n);
}

void qe_set_prio(void* e, int slot, int prio) {
    static_cast<glimmer::Engine*>(e)->set_prio(slot, prio);
}

int qe_num_pinned(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_pinned();
}

int qe_last_copied(void* e) {
    return static_cast<glimmer::Engine*>(e)->last_copied();
}

int qe_last_from_archive(void* e) {
    return static_cast<glimmer::Engine*>(e)->last_from_archive();
}

// ======================================================= TIER 5: host / disk archive
int qe_archive_more(void* e, long long budget) {
    return static_cast<glimmer::Engine*>(e)->archive_more(budget);
}

void qe_mem_guard(void* e) {
    static_cast<glimmer::Engine*>(e)->mem_guard();
}

void qe_mem_pressure(void* e) {
    static_cast<glimmer::Engine*>(e)->mem_pressure();
}

void qe_persist(void* e) {
    static_cast<glimmer::Engine*>(e)->persist();
}

int qe_num_archives(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_archives();
}

int qe_num_disk_archives(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_disk_archives();
}

int qe_disk_flush(void* e, double seconds) {
    return static_cast<glimmer::Engine*>(e)->disk_flush(seconds);
}

// ======================================================= TIER 6: monitoring
void qe_slot_info(void* e, int i, long long* out) {
    static_cast<glimmer::Engine*>(e)->slot_info(i, out);
}

void qe_archive_info(void* e, double* out) {
    static_cast<glimmer::Engine*>(e)->archive_info(out);
}

void qe_pool_counters(void* e, long long* out) {
    static_cast<glimmer::Engine*>(e)->pool_counters(out);
}

int qe_conv_list(void* e, long long* out, int max) {
    return static_cast<glimmer::Engine*>(e)->conv_list(out, max);
}

// ======================================================= TIER 7: stops
void qe_watch_stops(void* e, int slot, int on) {
    static_cast<glimmer::Engine*>(e)->watch_stops(slot, on != 0);
}

void qe_set_no_ahead(void* e, int slot, int on) {
    static_cast<glimmer::Engine*>(e)->set_no_ahead(slot, on != 0);
}

int qe_drafts(void* e, int slot, int* out) {
    return static_cast<glimmer::Engine*>(e)->drafts(slot, out);
}

int qe_trim(void* e, int slot, int pos) {
    return static_cast<glimmer::Engine*>(e)->trim(slot, pos);
}

// ======================================================= TIER 8: grammar, tool-choice, bias, logprobs
unsigned* qe_mask_buffer(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->mask_buffer(slot);
}

int* qe_spec_io(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->spec_io(slot);
}

void qe_constrain(void* e, int slot, int on) {
    static_cast<glimmer::Engine*>(e)->constrain(slot, on != 0);
}

int qe_constrained(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->constrained(slot);
}

int qe_force(void* e, int slot, const int* ids, int n) {
    return static_cast<glimmer::Engine*>(e)->force(slot, ids, n);
}

void qe_ban_tokens(void* e, int slot, const int* ids, int n) {
    static_cast<glimmer::Engine*>(e)->ban_tokens(slot, ids, n);
}

int qe_logit_bias(void* e, int slot, const int* ids, const float* vals, int n) {
    return static_cast<glimmer::Engine*>(e)->logit_bias(slot, ids, vals, n);
}

int qe_cut_after(void* e, int slot, int tok) {
    return static_cast<glimmer::Engine*>(e)->cut_after(slot, tok);
}

void qe_logits_capture(void* e, int slot, int on) {
    static_cast<glimmer::Engine*>(e)->logits_capture(slot, on != 0);
}

int qe_logits_read(void* e, int slot, int row, float* out) {
    return static_cast<glimmer::Engine*>(e)->logits_read(slot, row, out);
}

int qe_logits_batched(void* e, int slot) {
    return static_cast<glimmer::Engine*>(e)->logits_batched(slot);
}

int qe_logits_top(void* e, int slot, int row, int* ids, float* vals, double* lse) {
    return static_cast<glimmer::Engine*>(e)->logits_top(slot, row, ids, vals, lse);
}

// ======================================================= TIER 9: vision
int qe_start_mm(void* e, const int* ids, int n, int /*k*/, unsigned long long affinity, int hint,
                const void* img, int img_rows, const int* rope3, int delta) {
    return static_cast<glimmer::Engine*>(e)->start_mm(
        ids, n, (uint64_t)affinity, hint, img, img_rows, rope3, delta);
}

// ======================================================= TIER 10: activation steering & capture
int qe_set_steering(void* e, int vec, float scale) {
    return static_cast<glimmer::Engine*>(e)->set_steering(vec, scale, -1, -1, -1);
}

int qe_set_steering_ex(void* e, int vec, float scale, int mode, int lo, int hi) {
    return static_cast<glimmer::Engine*>(e)->set_steering(vec, scale, mode, lo, hi);
}

const char* qe_steer_info(void* e) {
    return static_cast<glimmer::Engine*>(e)->steer_info();
}

int qe_capture(void* e, const int* ids, int n, int r0, float* out) {
    return static_cast<glimmer::Engine*>(e)->capture(ids, n, r0, out);
}

}  // extern "C"
