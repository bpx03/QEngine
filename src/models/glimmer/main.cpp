#include "engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

void write_bin(const std::string& path, const float* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "failed to write %s\n", path.c_str());
        std::exit(1);
    }
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(count * sizeof(float)));
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string draft_dir;
    std::string devices_str;
    std::string ids_str = "200000,954,7963,323,11698,373";  // "<bos>The capital of France is"
    std::string dump_dir;
    int max_ctx = 16384;
    int gen_n = 32;
    int bench_pf = 0;
    int bench_reps = 1;
    int draft_block = 0;
    bool do_profile = false;
    float temp = 0.0f;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--draft") draft_dir = next();
        else if (a == "--draft-block") draft_block = std::stoi(next());
        else if (a == "--devices") devices_str = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--dump-dir") dump_dir = next();
        else if (a == "--max-ctx") max_ctx = std::stoi(next());
        else if (a == "--gen") gen_n = std::stoi(next());
        else if (a == "--bench-pf") bench_pf = std::stoi(next());
        else if (a == "--bench-reps") bench_reps = std::stoi(next());
        else if (a == "--profile") do_profile = true;
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "-h" || a == "--help") {
            fprintf(stderr, "usage: glimmer_run --model <dir> [--devices 0,1] [--draft <dir>] [--draft-block 8] [--max-ctx 16384] [--gen 32]\n");
            return 0;
        } else {
            fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (model_dir.empty()) {
        fprintf(stderr, "error: --model <dir> is required\n");
        return 2;
    }

    auto devs = devices_str.empty() ? std::vector<int>{} : parse_csv_ints(devices_str);
    glimmer::Engine eng(model_dir, devs, max_ctx);
    if (!draft_dir.empty()) {
        eng.load_drafter(draft_dir, draft_block);
    }

    glimmer::SamplingCfg sc;
    sc.temperature = temp;
    sc.top_p = 0.95f;
    sc.top_k = 64;
    eng.set_sampling(sc);

    if (!dump_dir.empty()) {
        auto ids = parse_csv_ints(ids_str);
        glimmer::DebugDump dbg;
        dbg.dump_layers = {0, 1, 3, 25, 51};
        int first = eng.start(ids.data(), (int)ids.size(), &dbg);
        printf("dump first_tok=%d\n", first);
        write_bin(dump_dir + "/embd_norm.f32", dbg.embd_norm.data(), dbg.embd_norm.size());
        for (size_t di = 0; di < dbg.dump_layers.size(); di++) {
            int l = dbg.dump_layers[di];
            write_bin(dump_dir + "/layer_" + std::to_string(l) + "_post_attn.f32",
                      dbg.post_attn[di].data(), dbg.post_attn[di].size());
            write_bin(dump_dir + "/layer_" + std::to_string(l) + "_out.f32",
                      dbg.layer_out[di].data(), dbg.layer_out[di].size());
        }
        write_bin(dump_dir + "/final_norm.f32", dbg.final_norm.data(), dbg.final_norm.size());
        write_bin(dump_dir + "/logits_last.f32", dbg.logits_last.data(), dbg.logits_last.size());
        return 0;
    }

    if (bench_pf > 0) {
        std::vector<int> prompt(bench_pf, 1000);
        prompt[0] = eng.cfg().bos;
        for (int i = 1; i < bench_pf; i++) prompt[i] = 100 + (i * 97) % 10000;

        if (do_profile) {
            eng.reset();
            glimmer::StageProfile pf_prof;
            eng.set_profile(&pf_prof);
            int tok = eng.start(prompt.data(), bench_pf);
            pf_prof.print("prefill_chunk");
            glimmer::StageProfile dec_prof;
            eng.set_profile(&dec_prof);
            for (int i = 0; i < 8; i++) tok = eng.step();
            dec_prof.print("decode_step");
            eng.set_profile(nullptr);
            (void)tok;
            return 0;
        }

        // Warmup run (discarded per inference-optimisation-skill methodology)
        eng.reset();
        int tok = eng.start(prompt.data(), std::min(bench_pf, 64));
        for (int i = 0; i < 8; i++) tok = eng.step();

        uint64_t gen_hash = 14695981039346656037ull;
        for (int rep = 0; rep < bench_reps; rep++) {
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            tok = eng.start(prompt.data(), bench_pf);
            auto t1 = std::chrono::steady_clock::now();
            double pf_s = std::chrono::duration<double>(t1 - t0).count();
            printf("rep %d: prefill %d tok in %.3f s -> %.1f tok/s (first_tok=%d)\n",
                   rep, bench_pf, pf_s, bench_pf / pf_s, tok);

            eng.reset_spec_stats();
            auto d0 = std::chrono::steady_clock::now();
            uint64_t h = 14695981039346656037ull;
            h = (h ^ (uint64_t)(uint32_t)tok) * 1099511628211ull;
            for (int i = 0; i < gen_n; i++) {
                tok = eng.step();
                h = (h ^ (uint64_t)(uint32_t)tok) * 1099511628211ull;
            }
            auto d1 = std::chrono::steady_clock::now();
            double dec_s = std::chrono::duration<double>(d1 - d0).count();
            if (eng.has_drafter()) {
                auto ss = eng.spec_stats();
                printf("rep %d: decode %d tok in %.3f s -> %.1f tok/s (last_tok=%d, spec_steps=%llu, mean_emit=%.2f, mean_acc=%.2f)\n",
                       rep, gen_n, dec_s, gen_n / dec_s, tok,
                       (unsigned long long)ss.steps, ss.mean_emitted(), ss.mean_accept());
            } else {
                printf("rep %d: decode %d tok in %.3f s -> %.1f tok/s (last_tok=%d)\n",
                       rep, gen_n, dec_s, gen_n / dec_s, tok);
            }
            if (rep == 0) gen_hash = h;
        }
        printf("gen_hash: %016llx\n", (unsigned long long)gen_hash);
        return 0;
    }

    auto ids = parse_csv_ints(ids_str);
    auto t0 = std::chrono::steady_clock::now();
    int tok = eng.start(ids.data(), (int)ids.size());
    auto t1 = std::chrono::steady_clock::now();
    std::vector<int> out = {tok};
    for (int i = 1; i < gen_n; i++) {
        tok = eng.step();
        if (tok < 0) break;
        out.push_back(tok);
        bool is_eos = false;
        for (int e : eng.cfg().eos_ids) if (tok == e) is_eos = true;
        if (is_eos) break;
    }
    auto t2 = std::chrono::steady_clock::now();
    double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double dec_s = std::chrono::duration<double>(t2 - t1).count();
    printf("prefill: %zu tok in %.1f ms | decode: %zu tok in %.3f s (%.1f tok/s)",
           ids.size(), pf_ms, out.size() - 1, dec_s,
           out.size() > 1 ? (out.size() - 1) / dec_s : 0.0);
    if (eng.has_drafter()) {
        auto ss = eng.spec_stats();
        printf(" | spec: steps=%llu mean_emit=%.2f mean_acc=%.2f",
               (unsigned long long)ss.steps, ss.mean_emitted(), ss.mean_accept());
    }
    printf("\n");
    printf("gen:");
    for (int x : out) printf(" %d", x);
    printf("\n");
    return 0;
}
