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

void* qe_create(const char* model_dir, const char* devices, int max_t, const char* /*split*/) {
    try {
        auto devs = parse_devices(devices);
        return new glimmer::Engine(model_dir ? model_dir : "", devs, max_t);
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

int qe_vocab(void* e) {
    return static_cast<glimmer::Engine*>(e)->vocab_size();
}

int qe_num_slots(void* /*e*/) {
    return 1;
}

long long qe_pool_tokens(void* e) {
    return static_cast<glimmer::Engine*>(e)->max_context();
}

int qe_kv_in_ram(void* /*e*/) {
    return 0;
}

int qe_par_info(void* e, char* buf, int n) {
    auto* eng = static_cast<glimmer::Engine*>(e);
    int w = snprintf(buf, n, "{\"mode\":\"tp\",\"ngpu\":%d,\"p2p\":%s,\"quant\":\"fractional_q4_g256\"}",
                     eng->ngpu(), eng->p2p_enabled() ? "true" : "false");
    return (w < 0 || w >= n) ? -1 : w;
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

int qe_start3(void* e, const int* ids, int n, int /*k*/, unsigned long long /*affinity*/, int /*hint*/) {
    return static_cast<glimmer::Engine*>(e)->start(ids, n);
}

int qe_spec_step(void* e, int* out) {
    int tok = static_cast<glimmer::Engine*>(e)->step();
    if (tok < 0) return 0;
    out[0] = tok;
    return 1;
}

int qe_last_reused(void* e) {
    return static_cast<glimmer::Engine*>(e)->last_reused();
}

int qe_last_slot(void* /*e*/) {
    return 0;
}

void qe_release(void* /*e*/, int /*slot*/) {
    // Keep cached_ids_ intact for multi-turn prefix reuse
}

void qe_reset(void* e) {
    static_cast<glimmer::Engine*>(e)->reset();
}

void qe_prefill_cancel(void* e, int /*slot*/) {
    static_cast<glimmer::Engine*>(e)->prefill_cancel();
}

// ---- Tier 2: chunked prefill ----
int qe_start_begin(void* e, const int* ids, int n, int /*k*/, unsigned long long /*affinity*/, int /*hint*/,
                   const void* /*img*/, int /*img_rows*/, const int* /*rope3*/, int /*delta*/) {
    return static_cast<glimmer::Engine*>(e)->start_begin(ids, n);
}

int qe_prefill_more(void* e, int budget) {
    return static_cast<glimmer::Engine*>(e)->prefill_more(budget);
}

int qe_start_finish(void* e) {
    return static_cast<glimmer::Engine*>(e)->start_finish();
}

int qe_prefill_more_slot(void* e, int /*slot*/, int budget) {
    return static_cast<glimmer::Engine*>(e)->prefill_more(budget);
}

int qe_start_finish_slot(void* e, int /*slot*/) {
    return static_cast<glimmer::Engine*>(e)->start_finish();
}

int qe_num_prefills(void* e) {
    return static_cast<glimmer::Engine*>(e)->num_prefills();
}

int qe_prefill_pos(void* e, int /*slot*/) {
    return static_cast<glimmer::Engine*>(e)->prefill_pos();
}

}  // extern "C"
