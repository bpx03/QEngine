#pragma once
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/json.h"

namespace glimmer {

struct Config {
    int hidden = 6656;
    int inter = 19968;
    int vocab = 202048;
    int layers = 52;
    int n_q = 32;
    int n_kv = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int max_pos = 1048576;
    int group_size = 256;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    double rope_theta = 500000.0;

    int bos = 200000;
    int msg_start_id = 200022;  // <|start|> message boundary token for SWA prefix checkpoints
    std::vector<int> eos_ids;
    std::vector<bool> is_swa;
    std::vector<double> layer_theta;

    int n_swa() const {
        int c = 0;
        for (bool b : is_swa) if (b) c++;
        return c;
    }
    int n_global() const { return layers - n_swa(); }

    static std::string read_file_str(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("glimmer: cannot open " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    static Config load(const std::string& model_dir) {
        Json root = Json::parse(read_file_str(model_dir + "/config.json"));
        const Json& tc = root.has("text_config") ? root["text_config"] : root;

        std::string mt = root.has("model_type") ? root["model_type"].str :
                         (tc.has("model_type") ? tc["model_type"].str : "");
        if (mt != "muse_glimmer" && mt != "muse_glimmer_text") {
            throw std::runtime_error("glimmer: unsupported model_type '" + mt + "'");
        }

        if (root.has("quantization_config")) {
            const Json& qc = root["quantization_config"];
            std::string qm = qc.has("quant_method") ? qc["quant_method"].str : "";
            if (qm != "fractional_q4") {
                throw std::runtime_error("glimmer: expected fractional_q4 quant_method, got '" + qm + "'");
            }
        }

        Config c;
        c.hidden = (int)tc["hidden_size"].i();
        c.inter = (int)tc["intermediate_size"].i();
        c.vocab = (int)tc["vocab_size"].i();
        c.layers = (int)tc["num_hidden_layers"].i();
        c.n_q = (int)tc["num_attention_heads"].i();
        c.n_kv = (int)tc["num_key_value_heads"].i();
        c.head_dim = (int)tc["head_dim"].i();
        c.sliding_window = tc.has("sliding_window") ? (int)tc["sliding_window"].i() : 2048;
        c.max_pos = tc.has("max_position_embeddings") ? (int)tc["max_position_embeddings"].i() : 1048576;
        c.rms_norm_eps = tc.has("rms_norm_eps") ? (float)tc["rms_norm_eps"].f() : 1e-5f;
        c.post_norm_eps = tc.has("post_norm_eps") ? (float)tc["post_norm_eps"].f() : 1e-8f;
        c.qk_scale_factor = tc.has("qk_scale_factor") ? (float)tc["qk_scale_factor"].f() : 3.87f;
        c.output_multiplier = tc.has("output_multiplier") ? (float)tc["output_multiplier"].f() : 1.0f;
        c.final_logit_softcapping = tc.has("final_logit_softcapping") ? (float)tc["final_logit_softcapping"].f() : 0.0f;
        if (tc.has("rope_parameters") && tc["rope_parameters"].has("rope_theta")) {
            c.rope_theta = tc["rope_parameters"]["rope_theta"].f();
        } else if (tc.has("rope_theta")) {
            c.rope_theta = tc["rope_theta"].f();
        }
        if (tc.has("bos_token_id")) c.bos = (int)tc["bos_token_id"].i();

        if (tc.has("eos_token_id")) {
            const Json& e = tc["eos_token_id"];
            if (e.type == Json::Arr) {
                for (const auto& x : e.arr) c.eos_ids.push_back((int)x.i());
            } else if (e.type == Json::Num) {
                c.eos_ids.push_back((int)e.i());
            }
        }
        // Also merge generation_config.json eos_token_id if present
        try {
            Json gc = Json::parse(read_file_str(model_dir + "/generation_config.json"));
            if (gc.has("eos_token_id")) {
                const Json& e = gc["eos_token_id"];
                auto add = [&](int id) {
                    for (int v : c.eos_ids) if (v == id) return;
                    c.eos_ids.push_back(id);
                };
                if (e.type == Json::Arr) {
                    for (const auto& x : e.arr) add((int)x.i());
                } else if (e.type == Json::Num) {
                    add((int)e.i());
                }
            }
        } catch (...) {}
        if (c.eos_ids.empty()) c.eos_ids.push_back(200001);

        c.is_swa.resize(c.layers, false);
        c.layer_theta.resize(c.layers, 0.0);
        if (tc.has("layer_types")) {
            const Json& lt = tc["layer_types"];
            if ((int)lt.arr.size() != c.layers) throw std::runtime_error("glimmer: layer_types size mismatch");
            for (int i = 0; i < c.layers; i++) {
                c.is_swa[i] = (lt.arr[i].str == "sliding_attention");
            }
        } else {
            for (int i = 0; i < c.layers; i++) c.is_swa[i] = ((i % 4) != 3);
        }
        if (tc.has("layer_rope_theta")) {
            const Json& rt = tc["layer_rope_theta"];
            if ((int)rt.arr.size() != c.layers) throw std::runtime_error("glimmer: layer_rope_theta size mismatch");
            for (int i = 0; i < c.layers; i++) c.layer_theta[i] = rt.arr[i].f();
        } else {
            for (int i = 0; i < c.layers; i++) c.layer_theta[i] = c.is_swa[i] ? c.rope_theta : 0.0;
        }

        if (c.head_dim != 128) throw std::runtime_error("glimmer: expected head_dim 128");
        if (c.hidden % 256 != 0 || c.inter % 256 != 0) {
            throw std::runtime_error("glimmer: hidden and inter must be multiples of 256");
        }
        return c;
    }
};

}  // namespace glimmer
