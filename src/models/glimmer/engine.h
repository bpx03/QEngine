#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.h"

namespace glimmer {

struct SamplingCfg {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 64;
    float min_p = 0.0f;
    uint64_t seed = 42;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

struct DebugDump {
    std::vector<float> embd_norm;            // [m * H]
    std::vector<int> dump_layers;            // layer indices to capture
    std::vector<std::vector<float>> post_attn;
    std::vector<std::vector<float>> layer_out;
    std::vector<float> final_norm;           // [m * H]
    std::vector<float> logits_last;          // [vocab]
};

struct StageProfile {
    double embed_ms = 0;
    double qkvg_ms = 0;
    double attn_prep_ms = 0;
    double attn_swa_ms = 0;
    double attn_glb_ms = 0;
    double o_proj_ms = 0;
    double ar_attn_ms = 0;
    double mlp_gu_ms = 0;
    double mlp_down_ms = 0;
    double ar_mlp_ms = 0;
    double lm_head_ms = 0;
    double wall_ms = 0;
    int steps = 0;
    void print(const char* tag) const;
};

struct SpecStats {
    uint64_t steps = 0;
    uint64_t accepted = 0;  // draft tokens accepted (excludes free target token)
    uint64_t emitted = 0;   // total tokens emitted (= steps + accepted)
    double mean_accept() const { return steps ? (double)accepted / steps : 0.0; }
    double mean_emitted() const { return steps ? (double)emitted / steps : 0.0; }
};

class Engine {
public:
    Engine(const std::string& model_dir, const std::vector<int>& devices, int max_ctx);
    ~Engine();

    // Load DFlash-2 speculative drafter (optional; block_size in 2..16, 0 = config default 16)
    void load_drafter(const std::string& draft_dir, int block_size = 0);
    bool has_drafter() const;
    int draft_block_size() const;
    SpecStats spec_stats() const;
    void reset_spec_stats();

    const Config& cfg() const { return cfg_; }
    int max_context() const { return max_ctx_; }
    int vocab_size() const { return cfg_.vocab; }
    int ngpu() const { return (int)devices_.size(); }
    bool p2p_enabled() const { return p2p_; }

    void set_sampling(const SamplingCfg& s);
    void set_penalty(float presence, float frequency, const int* seed, int n);
    void set_profile(StageProfile* prof);

    // Synchronous prefill + first token (Tier 0)
    int start(const int* ids, int n, DebugDump* dbg = nullptr);

    // Chunked prefill (Tier 2)
    int start_begin(const int* ids, int n);
    int prefill_more(int budget);  // returns 1 when done, 0 if more chunks remain
    int start_finish();
    int prefill_pos() const;
    int num_prefills() const;
    void prefill_cancel();

    // Decode one token (returns next token id, or < 0 on context overflow)
    int step();

    int last_reused() const { return last_reused_; }
    int cached_len() const { return (int)cached_ids_.size(); }
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Config cfg_;
    std::vector<int> devices_;
    int max_ctx_ = 0;
    bool p2p_ = false;
    int last_reused_ = 0;
    std::vector<int> cached_ids_;
};

}  // namespace glimmer
