// m5_run: command line runner of the Mistral 5 engine (decode, speed points, per-block check). Usage: m5_run --help
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "../../common/steer.h"
#include "engine.h"
#include "main_summary.h"

static const char* USAGE =
    "m5_run [--model DIR] [--ctx N] [--gdp int8|bf16] --ids FILE[,FILE...] [--gen N]     greedy decode; token ids as text, a FILE per row\n"
    "m5_run --check DUMP.safetensors [--iso] [--topk K] [--no-fp8]                       per-block error against a reference dump\n"
    "                            [--split N,N...]   the same through the prefill kernels, the prompt in chunks of N tokens\n"
    "  --gdp int8    GDP projections in INT8 g128 (default: the fast mode); bf16: as in the checkpoint (the original mode)\n"
    "  --cards N     1 to 4 cards of those that are visible, the first ones (CUDA_VISIBLE_DEVICES chooses); default: all of them, at most 4\n"
    "  --need GIB    prints the VRAM that a start reckons with on 1 to 4 cards of so many free GiB, and the contexts that fit; touches no card (--kv-bits in front of it)\n"
    "  --kv split|copy|ram  K/V cache of the attention layers: split over the cards by position (default), a copy on every card (as many times the bytes per token as there are cards), or split with\n"
    "                    the K/V rows in host RAM and their index rows and a row cache on the cards\n"
    "  --kv-bits 16|8|4  bits of a value of the K/V cache: 8 (default, FP8 as published), 4 (half the bytes) or 16 (BF16); kv_form.h\n"
    "  --kv-cache N      --kv ram: K/V rows per layer that each card keeps (32768)\n"
    "  --cold N          routed experts per MoE layer in host RAM, the least routed (moe_heat.h); default: none on 3 and 4 cards, on 2 cards what VRAM needs (M5_COLD_KEEP_GB)\n"
    "  --promote         2 cards: experts in host RAM that the router picks often change places with rarely picked ones in VRAM (--no-promote; M5_PROMOTE)\n"
    "  --pf-exp int8|bf16   expert inputs in the prefill: rounded to INT8 (default with --gdp int8) or bf16 (default with --gdp bf16)\n"
    "  --pf-gdp int8|bf16   with --gdp int8: GDP inputs in the prefill, rounded to INT8 (default) or bf16\n"
    "  --pf-link 16|32   partial sums on the links of the prefill: int16 with block steps (default with --gdp int8) or fp32\n"
    "  --pf-gather N   prefill attention over the gathered rows from position N on (default 16384), over all rows under a mask before\n"
    "  --prompt-len N   use only the first N ids of every file\n"
    "  --chunk N     rows of a prefill chunk (default 8192); 0: the prompt goes in token by token\n"
    "  --pf-bench    rates of the prefill GEMMs and the links alone; --pf-profile: stage table of the prefill\n"
    "  --pf-pieces N,N..  the prompt in pieces: what comes before, then pieces of N tokens, each timed alone, a line each; with --pf-profile a stage table of each; --gen after that;\n"
    "                --pf-reply N: N tokens are written behind the history first (a turn of a conversation that has replied before)\n"
    "  --pf-runs N   prefill the prompts N times (warm cards); the last time counts\n"
    "  --pf-turns H,N,X...  chunks of 604 to 8,014 tokens behind H tokens of history (the text of --ids, repeated), N times for every form X of the exchanges (M5_PF_X) in turn (test only)\n"
    "  --check-paths  state and last row after the prompt: prefill against token by token\n"
    "  --eos         stop at the end-of-sequence token (checked every 64 tokens)\n"
    "  --check-select  compare the indexer's selection of the last step with a sort on the host\n"
    "  --check-multi N  prompts of --ids through prefill_multi in pieces of N..3N tokens against each alone, also with a NaN in one (test)\n"
    "  --check-cuts N  the state after the prompts of --ids, from token N on (1003; every next one 71 further) behind a reply: the same bits for every budget, in one or two lanes, alone or beside\n"
    "                each other; above 16384 with --ctx for all of them together (test)\n"
    "  --fault KIND  provoke a fault and check how it ends (test only): late, nan, stop, stall, dstall, graph, chunk, leak (step_fault.cuh)\n"
    "  --taps JOBS DIR   write the inputs of the offline drafter tests (test only, step_taps.cuh)\n"
    "  --profile     stage table of the last 4 steps (m5_run_prof only)\n"
    "  --rows N[,N..]  speed of a step with N rows of one sequence: the text goes on after --prompt-len, N tokens a step, all accepted (--gen: steps of each N)\n"
    "                    --unsure: as drafts, so that a step of one row runs the kernels for several; --convs C: the N rows are of C conversations, N / C each (test only); --temp ..: sampled\n"
    "  --mtp N       drafts per step from the MTP layer (1 .. 7), 0 (default): plain decoding. With --ids: one prompt; several, or --check-select, decode without drafts\n"
    "  --jobs FILE   greedy text of many prompts one after the other, lines \"NAME IDS_FILE GEN ...\" (names s_*: left out), up to the end-of-sequence token; with --mtp also with drafts\n"
    "                and compared; --jobs-out FILE: tokens, ms and tokens per step as text; --depth N: always N drafts per step; --no-plain: only with drafts; --ids-out FILE: the tokens of every text; --ref FILE: compares them with those of another run: the first other token and the two best logits there\n"
    "  --lookup      also copied drafts (prompt lookup): what followed an earlier match of the text's end in prompt and reply, beside the MTP drafts (needs --mtp; on by default in the server, M5_LOOKUP=0 off).\n"
    "                --lk-min N (6) --lk-lo N (4): a match of N tokens drafts that many if the MTP layer agrees; --lk-hi N (12) --lk-lmax N (7): a match this long drafts at once\n"
    "  --mtp-basis weights|full|FILE   the draft head: on 512 directions derived from the weights (default), the full one, or directions from a file (m5_draft.py basis); --draft-log FILE: depth, right or wrong, probability of every draft\n"
    "  --temp T --top-p P --top-k K --min-p P --seed S   sampling, with --mtp and --ids or --jobs, or with --batch or --rows (default: greedy); --check-sample N: the sampler against the rule on the host, N draws a case (test only)\n"
    "  --check-mtp N   N tokens with drafts against plain steps: text, state, stops, NaN (test only)\n"
    "  --plan-arms N:1,0,1,0   with --batch and --mtp: the choice of rows and drafts of batches and that of 2.6.2 (0) in turn; at most N of the prompts at once, each to its end (test only)\n"
    "  --mtp-dump NP,N,DEPTH[,pf] FILE   drafter passes over the text of --ids, for m5_draft.py check (test only, step_mtp_check.cuh)\n"
    "  --draft-tables JOBS DIR   what the drafter knows at every token of sampled replies, for m5_draft_replay.py (test only, step_mtp_check.cuh)\n"
    "  --check-rows N  steps with 2 .. N rows against one row at a time, bit by bit (test only, step_rows_check.cuh)\n"
    "  --several       with --check-rows: only the parts with several texts in a step (long texts)\n"
    "  --batch       the prompts of --ids (equal lengths) alone one after the other, then together: speed and whether the texts are equal\n"
    "  --churn N     the prompts of --ids, of any lengths, join and leave at random, at most N at once: pauses, texts as alone; --cold: graphs are captured on first use\n"
    "  --check-batch  what batches keep apart: MTP cache, reuse of a sequence, full context, NaN flags, tags of the passes (test only, step_batch_check.cuh)\n"
    "  --max-rows N  with --batch, --churn and --check-batch: most rows of a step (default 32)\n"
    "  --pass-bench ARMS  forms of the draft passes in turn, arms = M5_PASS_FORM (0,3); --convs C --prompt-len N --gen ROUNDS --blocks K; --pass-bits: drafts and texts of every arm against the first (test only)\n"
    "  --state-hash  hashes of every sequence's state after the prompts and at the end; --watch-weights: are the weights on the cards still the same at the end? (test only: a weak memory cell)\n"
    "  --no-fp8      leave the activations unrounded (test only); --topk K: rows the indexer selects (test only)\n"
    "  --steer FILE[:SCALE]   every conversation with this steering vector (GGUF and its .json, as QE_STEER); --steer-mode add|project, --steer-layers LO,HI: not those of the .json;\n"
    "                --steer-mix: only every second one, the first with it (--batch, --churn, --check-multi, --check-cuts)\n"
    "  --check-steer  the steering against what is known without a reference, on --ids and made-up vectors (test only, step_steer_check.cuh)\n"
    "  --tf DIR      next-token logits, teacher-forced (KL gate, tools/mistral5/m5_kl.py): for every line \"NAME NP IDS_FILE\" of DIR/cases.txt the first NP ids through\n"
    "                the prefill, the rest through decode steps; all logits of every position after the prompt into DIR/NAME.TAG.f32 (--tf-tag TAG; default: int8 or bf16 by --gdp)\n";

static std::vector<int> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    for (char& c : s) if ((c < '0' || c > '9') && c != '-') c = ' ';
    std::istringstream is(s);
    std::vector<int> v;
    for (int x; is >> x;) v.push_back(x);
    return v;
}

// --steer-mix: conversation r in sequence seq. Without it all have Config::steer0
static bool steer_mix = false;
static void choose(m5::Engine& e, const m5::Config& cfg, int seq, int r) { if (steer_mix) e.steer(seq, r % 2 ? m5::Steer{} : cfg.steer0); }
static void choose_all(m5::Engine& e, const m5::Config& cfg) { for (int s = 0; s < cfg.seqs; s++) choose(e, cfg, s, s); }

// --check-steer: vector 0 has one direction for all blocks, vector 1 one per block; both modes the same
static std::vector<float> made_up_vectors() {
    const int nb = m5::Engine::model_blocks();
    std::vector<float> w((size_t)2 * 2 * nb * m5::H);
    unsigned x = 1;
    for (int v = 0; v < 2; v++) for (int b = 0; b < nb; b++) for (int i = 0; i < m5::H; i++) {
        float* p = w.data() + ((size_t)v * 2 * nb + b) * m5::H + i;
        x = x * 1664525u + 1013904223u;
        *p = !v && b ? w[i] : ((int)(x >> 16) - 32768) / 32768.f * 0.03f;
        p[(size_t)nb * m5::H] = *p;
    }
    return w;
}

// --tf: teacher-forced logits for m5_kl.py score. The prompt as the server reads it (prefill_prompts), then one decode step per forced token
static bool run_tf(m5::Engine& e, const std::string& dir, const std::string& tag) {
    std::ifstream cs(dir + "/cases.txt");
    if (!cs) throw std::runtime_error("cannot open " + dir + "/cases.txt");
    int n = 0;
    for (std::string l; std::getline(cs, l);) {
        std::istringstream is(l);
        std::string name, f;
        int np = 0;
        if (!(is >> name >> np >> f)) continue;
        const std::vector<int> x = read_ids(f);
        if (np < 2 || np >= (int)x.size()) throw std::runtime_error("--tf: case " + name + " has no tokens after its prompt");
        e.prefill_prompts({std::vector<int>(x.begin(), x.begin() + np)});
        std::ofstream o(dir + "/" + name + "." + tag + ".f32", std::ios::binary);
        std::vector<float> z;
        for (int p = np - 1; p + 1 < (int)x.size(); p++) {
            e.step({{0, p, x[p]}});
            e.commit({{0, 1}});
            const float f = e.logits(0, z);
            for (float& v : z) v *= f;
            o.write((const char*)z.data(), (std::streamsize)(z.size() * sizeof(float)));
        }
        if (!o) throw std::runtime_error("--tf: cannot write the logits of " + name);
        printf("tf %s: prompt %d, %zu positions\n", name.c_str(), np, x.size() - np);
        fflush(stdout);
        n++;
    }
    return n > 0;
}

// Every prompt plain, then with drafts; true if the texts are equal
static bool run_jobs(m5::Engine& e, const m5::Config& cfg, const std::string& file, const std::string& outf, m5::SpecOpt so, const m5::Sampling& smp, bool plain, const std::string& idsf, const std::string& ref) {
    std::ifstream f(file);
    if (!f) throw std::runtime_error("cannot open " + file);
    std::ofstream o;
    if (!outf.empty()) o = std::ofstream(outf);                 // (not o.open(): a macro in the Windows build)
    std::ofstream io;
    if (!idsf.empty()) io = std::ofstream(idsf);
    if (cfg.mtp) e.warm(cfg.lookup ? 8 : cfg.mtp + 1, smp.temp > 0);
    std::map<std::string, std::vector<int>> other;              // --ref: the texts of another run
    if (!ref.empty()) { std::ifstream q(ref); for (std::string l; std::getline(q, l);) { std::istringstream is(l); std::string k; is >> k; for (int x; is >> x;) other[k].push_back(x); } }
    int alike = 0;
    int same = 0, n = 0;
    double worst = 0, host = 0;
    double tp = 0, td = 0, np = 0, nd = 0;
    long long lks = 0, lkd = 0, lkh = 0, nst = 0;               // --lookup: steps with copies, copies, copies that held; all steps with drafts
    for (std::string line; std::getline(f, line);) {
        std::istringstream is(line);
        std::string name, path;
        int gen = 0;
        if (!(is >> name >> path >> gen) || name[0] == 's') continue;
        const auto ids = read_ids(path);
        std::vector<int> a, b;
        if (!plain) {}
        else if (cfg.chunk) e.prefill_prompts({ids});
        else e.reset({ids}), e.run((int)ids.size() - 1);
        double t = 0;
        if (plain && smp.temp > 0) {                            // the same steps and passes without drafts
            e.sampling(0, smp);
            m5::SpecStats s;
            m5::SpecOpt o;
            o.tok = ids.back(), o.eos = 2, o.depth = 0, o.adapt = false;
            a = e.generate(0, gen, o, &s), t = s.secs;
        }
        const int p0 = (int)ids.size() - 1;
        for (bool end = !plain || smp.temp > 0; !end && (int)a.size() < gen;) {
            const int k = std::min({64, gen - (int)a.size(), e.room(0)});
            if (!k) break;                                      // the context is full, as in generate()
            t += e.run(k);
            for (int i = 0, at = p0 + (int)a.size(); i < k && !end; i++) a.push_back(e.token(0, at + i)), end = a.back() == 2;
            if (end) t *= (double)a.size() / ((a.size() + 63) / 64 * 64);   // the steps after the end do not count
        }
        n++, tp += t, np += a.size();
        printf("%-14s prompt %5zu", name.c_str(), ids.size());
        if (plain) printf(", %4zu tokens, plain %.1f tok/s", a.size(), a.size() / t);
        if (o.is_open()) o << name << " " << a.size() << " " << t * 1e3;
        if (cfg.mtp) {
            m5::SpecStats s;
            if (cfg.chunk) e.prefill_prompts({ids});
            else e.reset({ids}), e.feed(0, {ids.begin(), ids.end() - 1}, ids.back());
            so.tok = ids.back(), so.eos = 2;
            if (smp.temp > 0) e.sampling(0, smp);
            e.lookup(0, ids.data(), (int)ids.size());
            b = e.generate(0, gen, so, &s);
            if (io.is_open()) { io << name; for (int x : b) io << " " << x; io << "\n"; }
            if (const auto q = other.find(name); q != other.end()) {
                const auto& w = q->second;
                size_t i = 0;
                while (i < b.size() && i < w.size() && b[i] == w[i]) i++;
                if (i == b.size() && i == w.size()) alike++;
                else if (i == std::min(b.size(), w.size())) printf(" | ends at %zu, the other text at %zu", b.size(), w.size());
                else {                                          // the same tokens up to there through the decode kernels, then all logits
                    std::vector<int> x(ids.begin(), ids.end());
                    x.insert(x.end(), b.begin(), b.begin() + i);
                    if (cfg.chunk) e.prefill_prompts({ids}); else e.reset({ids});
                    const size_t from = cfg.chunk ? ids.size() - 1 : 0;
                    if (from + 1 < x.size()) e.feed(0, {x.begin() + from, x.end() - 1}, x.back());
                    e.step({{0, (int)x.size() - 1, x.back()}}), e.commit({{0, 1}});
                    std::vector<float> z;
                    const float f = e.logits(0, z);
                    const size_t t = std::max_element(z.begin(), z.end()) - z.begin();
                    float u = -1e30f;
                    for (size_t k = 0; k < z.size(); k++) if (k != t) u = std::max(u, z[k]);
                    printf(" | token %zu is %d, %d in the other text; best logit %d, %.4f above the second, %.4f above that other token", i, b[i], w[i], (int)t, (z[t] - u) * f, (z[t] - z[w[i]]) * f);
                }
            }
            if (!plain) a = b;
            same += a == b, td += s.secs, nd += b.size(), worst = std::max(worst, s.worst), host += s.host;
            size_t i = 0;
            while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
            printf(" | drafts %.1f tok/s, %.3f tokens and %.2f rows and %.2f passes per step, %.3f ms per step", s.tokens / s.secs, (double)s.tokens / s.steps, (double)s.rows / s.steps, (double)s.passes / s.steps, s.secs * 1e3 / s.steps);
            if (cfg.lookup) printf(", lookup %lld steps, %lld of %lld copies held", s.lk_steps, s.lk_held, s.lk_drafts), lks += s.lk_steps, lkd += s.lk_drafts, lkh += s.lk_held, nst += s.steps;
            printf(" | %s", a == b ? "same text" : ("TEXTS DIFFER from token " + std::to_string(i)).c_str());
            if (o.is_open()) { o << " " << s.secs * 1e3 << " " << s.steps << " " << s.rows << " " << s.passes; for (long long h : s.hist) o << " " << h; }
        }
        printf("\n");
        if (o.is_open()) { o << "\n"; }
        fflush(stdout);
    }
    printf("%s", m5::jobs_summary(n, cfg.gdp8, plain, np, tp, cfg.mtp, nd, td, same).c_str());
    if (cfg.lookup) printf("; lookup: %lld of %lld steps, %lld of %lld copies held", lks, nst, lkh, lkd);
    if (smp.temp > 0) printf("; with drafts: longest step %.2f ms, %.1f ms for tokens chosen by the host (%lld in all)", worst * 1e3, host * 1e3, e.host_picks());
    if (!other.empty()) printf("; equal to the other run's: %d of %d", alike, n);
    printf("\n%s", e.vram().c_str());
    return !cfg.mtp || same == n;
}

// The text does not depend on drafts, so a drafter that finds nothing has to show here: at least half of the drafts right, and some made as long as a step has places to spare and
// at most 8 conversations (with 16 a 17th row does not pay:, Planner)
static bool drafts_ok(const m5::BatchStats& s, int most, int rows) { return s.drafts ? 2 * s.held >= s.drafts : most > 8 || 2 * most > rows; }

// --plan-arms N:1,0,..: the planner of batches (1) and that of 2.6.2 (0) in turn. At most N of the prompts at once, each to its end token or `gen` tokens, then the next one joins; the clock runs from the 60th token a conversation on (the same place in the texts for every setting) while N are live
static bool run_arms(const m5::Config& cfg, const std::vector<std::vector<int>>& prompts, int gen, const m5::Sampling& smp, const std::string& arms) {
    const int n = (int)prompts.size(), most = atoi(arms.c_str());
    if (arms.find(':') == std::string::npos || most < 1 || most > n) throw std::runtime_error("--plan-arms N:A,B,.. with at least N prompts");
    m5::Engine e(cfg);
    choose_all(e, cfg);
    std::vector<std::vector<int>> ref;
    bool ok = true;
    std::istringstream is(arms.substr(arms.find(':') + 1));
    for (std::string a; std::getline(is, a, ',');) {
        e.prefill_prompts(prompts);
        e.batch_plan(atoi(a.c_str()));
        std::vector<std::vector<int>> txt(n);
        int next = 0, live = 0, rounds = 0, given = 0;
        bool on = false;
        m5::BatchStats s{};
        for (;;) {
            for (; live < most && next < n; next++, live++) {
                if (smp.temp > 0) { m5::Sampling q = smp; q.seed += next; e.sampling(next, q); }
                e.lookup(next, prompts[next].data(), (int)prompts[next].size(), true), e.batch_add(next, prompts[next].back(), gen, 2);
            }
            if (live < most && !s.steps) s = e.batch_stats();
            if (!live) break;
            for (auto& o : e.batch_step(cfg.mtp)) txt[o.seq].insert(txt[o.seq].end(), o.toks.begin(), o.toks.end()), live -= o.end, given += (int)o.toks.size();
            if (!on && ++rounds >= 8 && given >= 60 * most) e.batch_stats(true), on = true;
        }
        if (ref.empty()) ref = txt;
        int same = 0; size_t all = 0;
        for (int r = 0; r < n; r++) same += txt[r] == ref[r], all += txt[r].size();
        ok &= same == n;
        const double st = std::max(s.steps, 1LL);
        printf("plan %s, %d of %d conversations at once: %.1f tok/s, %.3f ms a round, %.3f tokens a step, %.2f rows on %.2f places, drafts %.2f in a step, %.0f %% right, %.2f passes, %.2f fills, copies %lld of %lld, %lld tokens of %zu; same text in %d of %d\n", a.c_str(), most, n, s.tokens / s.secs, s.secs * 1e3 / st,
               s.tokens / st / most, s.rows / st, s.places / st, s.drafts / st / most, 100. * s.held / std::max(s.drafts, 1LL), s.passes / st, s.fills / st, s.lk_held, s.lk_drafts, s.tokens, all, same, n);
        printf("  %s\n", e.batch_costs().c_str());
        fflush(stdout);
    }
    return ok;
}

// Every prompt alone in an engine for one conversation, then all of them together: speed, and whether every text is the same
static bool run_batch(const m5::Config& cfg, const std::vector<std::vector<int>>& prompts, int gen, bool watch, const m5::Sampling& smp) {
    const int n = (int)prompts.size();
    const bool sampled = smp.temp > 0;                      // every conversation with a seed of its own; run() is greedy, so batch_step() alone is compared
    auto rule = [&](m5::Engine& e, int seq, int r) { if (sampled) { m5::Sampling s = smp; s.seed += r; e.sampling(seq, s); } };
    auto decode = [&](m5::Engine& e, const std::vector<std::vector<int>>& p, std::vector<std::vector<int>>& out) {
        e.prefill_prompts(p);
        const double t = e.run(gen);
        for (size_t r = 0; r < p.size(); r++) for (int i = 0; i < gen; i++) out[r].push_back(e.token((int)r, (int)p[r].size() - 1 + i));
        return t;
    };
    std::vector<std::vector<int>> one(n), all(n);
    {
        m5::Config c = cfg;
        c.seqs = c.rows = 1, c.mtp = 0;
        if (sampled) c.rows = 2;                           // sampling() needs step()
        m5::Engine e(c);
        for (int r = 0; r < n; r++) {
            choose(e, c, 0, r);
            if (!sampled) { std::vector<std::vector<int>> o(1); decode(e, {prompts[r]}, o); one[r] = o[0]; continue; }
            e.prefill_prompts({prompts[r]}), rule(e, 0, r);
            for (int i = 0, t = prompts[r].back(); i < gen; i++) one[r].push_back(t = e.step({{0, e.next_pos(0), t}})[0]), e.commit({{0, 1}});
        }
    }
    m5::Engine e(cfg);
    choose_all(e, cfg);
    if (watch) e.weight_watch(false);
    const double t = sampled ? 0 : decode(e, prompts, all);
    fflush(stdout);
    int same = sampled ? n : 0;
    for (int r = 0; r < n && !sampled; r++) {
        int i = 0;
        while (i < gen && one[r][i] == all[r][i]) i++;
        same += i == gen;
        if (i < gen) printf("  conversation %d differs from token %d\n", r, i);
    }
    if (!sampled) printf("batch of %d, GDP %s: %.3f ms per step, %.0f tok/s, %.1f per conversation; same text as alone in %d of %d, %d tokens each\n%s", n, cfg.gdp8 ? "int8" : "bf16", t * 1e3 / gen, n * gen / t, gen / t, same, n, gen, e.vram().c_str());
    // the same through batch_step: plain, then with drafts
    bool ok = same == n;
    for (int depth = 0; depth <= cfg.mtp; depth += std::max(cfg.mtp, 1)) {
        e.prefill_prompts(prompts);
        for (int r = 0; r < n; r++) rule(e, r, r), e.lookup(r, prompts[r].data(), (int)prompts[r].size(), depth > 0), e.batch_add(r, prompts[r].back(), 1 << 30);
        std::vector<std::vector<int>> txt(n);
        size_t least = 0;
        bool ended = false;                                // none ends by itself here: one that does has a NaN or a full context, and its text would never get long enough
        auto round = [&] { for (auto& o : e.batch_step(depth)) { txt[o.seq].insert(txt[o.seq].end(), o.toks.begin(), o.toks.end()); if (o.end && (int)txt[o.seq].size() < gen) ended = true, printf("  conversation %d ended after %zu tokens%s\n", o.seq, txt[o.seq].size(), o.bad ? " by a NaN" : ""); } };
        for (int i = 0; i < 12 && !ended; i++) round();    // the first steps capture graphs
        e.batch_stats(true);
        while ((int)least < gen && !ended) {
            round();
            least = txt[0].size();
            for (auto& x : txt) least = std::min(least, x.size());
        }
        const m5::BatchStats s = e.batch_stats();
        int good = 0;
        for (int r = 0; r < n; r++) { const bool q = txt[r].size() >= one[r].size() && std::equal(one[r].begin(), one[r].end(), txt[r].begin()); good += q; if (!q) printf("  conversation %d differs\n", r); }
        ok &= good == n && (!depth || drafts_ok(s, n, cfg.rows));
        printf("drafts %d, batch of %d, GDP %s: %.0f tok/s, %.1f per conversation, %.3f ms per round; %.2f tokens, %.2f rows on %.2f places, %.2f passes and %.2f fills per round, %.0f %% of the drafts right; same text in %d of %d\n", depth, n, cfg.gdp8 ? "int8" : "bf16",
               s.tokens / s.secs, s.tokens / s.secs / n, s.secs * 1e3 / s.steps, (double)s.tokens / s.steps, (double)s.rows / s.steps, (double)s.places / s.steps, (double)s.passes / s.steps, (double)s.fills / s.steps, s.drafts ? 100. * s.held / s.drafts : 0., good, n);
        if (depth && cfg.lookup) printf("lookup: %lld of %lld drafts were copies, %lld of them held\n", s.lk_drafts, s.drafts, s.lk_held);
        if (depth) printf("%s\n", e.batch_costs().c_str());
        fflush(stdout);
    }
    const bool mem = !watch || e.weight_watch(true);
    return ok && mem;
}

// --pass-bench ARMS: the forms of the draft passes (M5_PASS_FORM, e.g. 0,3) in turn in one process on conversations that write together (batch_step), or on one (round).
// Speed: one prefill, then `blocks` times every arm for `gen` rounds on the text as it goes on. --pass-bits: every arm from the same prompts; texts and every draft (sequence, position, depth)
// against the first arm's. Times of the passes by kind and rows: M5_PASS_STAMP=1 adds the card's own
static bool run_pass_bench(const m5::Config& cfg, const std::vector<std::vector<int>>& prompts, int gen, const m5::Sampling& smp, const std::string& arms, int blocks, bool bits, bool prof) {
    struct Arm { int form; std::string name; m5::BatchStats st{}; m5::SpecStats ss{}; std::string pass; std::vector<std::vector<int>> txt; std::map<std::array<int, 3>, std::pair<int, int>> dr; };
    std::vector<Arm> A;
    {
        std::stringstream ss(arms);
        for (std::string t; std::getline(ss, t, ',');) { Arm a{}; a.name = t; if (sscanf(t.c_str(), "%d", &a.form) < 1) throw std::runtime_error("--pass-bench: arms as numbers, the bits of M5_PASS_FORM"); A.push_back(a); }
    }
    const int n = (int)prompts.size();
    const bool sampled = smp.temp > 0;
    m5::Engine e(cfg);
    choose_all(e, cfg);
    fputs(e.vram().c_str(), stdout);
    std::vector<m5::Gen> g(1);
    auto start = [&] {
        e.prefill_prompts(prompts);
        for (int r = 0; r < n; r++) {
            if (sampled) { m5::Sampling s = smp; s.seed += r; e.sampling(r, s); }
            e.lookup(r, prompts[r].data(), (int)prompts[r].size(), cfg.lookup != 0);
            if (n > 1) e.batch_add(r, prompts[r].back(), 1 << 30);
        }
        if (n == 1) g[0] = m5::Gen{}, g[0].seq = 0, g[0].tok = prompts[0].back(), g[0].left = 1 << 30, g[0].o.depth = cfg.mtp;
    };
    std::vector<std::array<int, 5>> log;
    auto rounds = [&](Arm& a, int k, bool keep) {
        e.pass_set(a.form);
        if (keep) a.txt.resize(n);
        for (int i = 0; i < k; i++) {
            if (n > 1) { for (auto& o : e.batch_step(cfg.mtp)) if (keep) a.txt[o.seq].insert(a.txt[o.seq].end(), o.toks.begin(), o.toks.end()); }
            else { e.round(g[0]); if (keep) a.txt[0].insert(a.txt[0].end(), g[0].out.begin(), g[0].out.end()); g[0].out.clear(); }
        }
    };
    auto add = [](m5::BatchStats& x, const m5::BatchStats& y) { x.steps += y.steps, x.rows += y.rows, x.places += y.places, x.tokens += y.tokens, x.drafts += y.drafts, x.held += y.held, x.passes += y.passes, x.fills += y.fills, x.secs += y.secs; };
    if (!bits) {
        start();
        for (Arm& a : A) rounds(a, 12, false);                 // graphs of every form
        std::vector<double> secs(A.size(), 0.);
        std::vector<long long> tok(A.size(), 0), steps(A.size(), 0), rws(A.size(), 0), pss(A.size(), 0);
        for (int b = 0; b < blocks; b++)
            for (size_t i = 0; i < A.size(); i++) {
                e.batch_stats(true), e.pass_stats(true);
                const m5::SpecStats was = g[0].st;
                const auto t0 = std::chrono::steady_clock::now();
                rounds(A[i], gen, false);
                secs[i] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (n > 1) add(A[i].st, e.batch_stats());
                else tok[i] += g[0].st.tokens - was.tokens, steps[i] += g[0].st.steps - was.steps, rws[i] += g[0].st.rows - was.rows, pss[i] += g[0].st.passes - was.passes;
                if (b + 1 == blocks) A[i].pass = e.pass_stats();
            }
        printf("pass bench: %d conversations behind %zu tokens, %d x %d rounds an arm in turn, %s, drafts up to %d\n", n, prompts[0].size(), blocks, gen, sampled ? "sampled" : "greedy", cfg.mtp);
        printf("%-8s %9s %9s %9s %9s %9s %9s %9s\n", "arm", "tok/s", "ms/round", "tok/step", "rows/step", "passes", "fills", "right %");
        for (size_t i = 0; i < A.size(); i++) {
            const m5::BatchStats& s = A[i].st;
            if (n > 1) printf("%-8s %9.1f %9.4f %9.3f %9.3f %9.3f %9.3f %9.1f\n", A[i].name.c_str(), s.tokens / secs[i], secs[i] * 1e3 / s.steps, (double)s.tokens / s.steps, (double)s.rows / s.steps, (double)s.passes / s.steps, (double)s.fills / s.steps, s.drafts ? 100. * s.held / s.drafts : 0.);
            else printf("%-8s %9.1f %9.4f %9.3f %9.3f %9.3f %9s %9s\n", A[i].name.c_str(), tok[i] / secs[i], secs[i] * 1e3 / steps[i], (double)tok[i] / steps[i], (double)rws[i] / steps[i], (double)pss[i] / steps[i], "-", "-");
        }
        for (Arm& a : A) printf("arm %s, last block. %s", a.name.c_str(), a.pass.c_str());
        printf("%s\n", e.batch_costs().c_str());
        if (prof && n > 1) for (int i = 0; i < 200; i++) { e.batch_stats(true); rounds(A.back(), 1, false); if (e.batch_stats().passes) break; }   // the tables end on a full pass
        if (prof) e.profile_passes();
        return true;
    }
    bool ok = true;
    for (size_t i = 0; i < A.size(); i++) {
        log.clear();
        e.pass_log(&log);
        start();
        rounds(A[i], gen, true);
        e.pass_log(nullptr);
        for (auto& d : log) A[i].dr[{d[0], d[1], d[2]}] = {d[3], d[4]};
        if (n == 1) A[i].txt.resize(1);
        size_t both = 0, same = 0, least = ~(size_t)0; int text = 0;
        for (auto& [k, v] : A[i].dr) if (auto it = A[0].dr.find(k); it != A[0].dr.end()) both++, same += it->second == v;
        for (int r = 0; r < n; r++) {
            const size_t m = std::min(A[i].txt[r].size(), A[0].txt[r].size());
            least = std::min(least, m);
            text += std::equal(A[i].txt[r].begin(), A[i].txt[r].begin() + m, A[0].txt[r].begin());
        }
        printf("pass bits, arm %s against %s: %zu drafts, %zu at a place both have, same token and probability in %zu of %zu; same text in %d of %d conversations (at least %zu tokens each)\n", A[i].name.c_str(), A[0].name.c_str(), A[i].dr.size(), both, same, both, text, n, least);
        ok &= same == both && text == n && both > 0 && least > 0;
    }
    return ok;
}

// Conversations of any lengths that join and leave between steps, against every one alone: texts, pauses. Every text is alone first (an engine for one conversation)
static bool run_churn(const m5::Config& cfg, const std::vector<std::vector<int>>& prompts, int gen, int at_once, bool watch) {
    const int n = (int)prompts.size();
    std::vector<std::vector<int>> one(n), txt(n);
    {
        m5::Config c = cfg;
        c.seqs = c.rows = 1, c.mtp = 0;
        m5::Engine e(c);
        if (watch) e.weight_watch(false), e.weight_watch(true);
        for (int r = 0; r < n; r++) {
            choose(e, c, 0, r), e.prefill_prompts({prompts[r]}), e.run(gen);
            for (int i = 0; i < gen; i++) one[r].push_back(e.token(0, (int)prompts[r].size() - 1 + i));
        }
    }
    m5::Engine e(cfg);
    choose_all(e, cfg);
    fputs(e.vram().c_str(), stdout);
    if (watch) e.weight_watch(false);
    e.prefill_each(prompts);
    unsigned rnd = 12345;
    auto next = [&] { return rnd = rnd * 1664525u + 1013904223u, rnd >> 16; };
    std::vector<int> wait, live, len(n);
    for (int i = 0; i < n; i++) wait.push_back(i), len[i] = gen / 4 + (int)(next() % (unsigned)(gen - gen / 4));   // different lengths of the texts
    std::vector<double> ms;
    double slow = 0;
    long long tok = 0;
    double secs = 0;
    int nans = 0;
    int broken = -1;                                       // the fifth round: one conversation gets a NaN and has to leave alone, with no wrong token
    for (int round = 0; !wait.empty() || !live.empty(); round++) {
        if (round >= 4 && broken < 0 && live.size() > 1) e.poison(broken = live[0]);
        while (!wait.empty() && (int)live.size() < at_once && (live.empty() || next() % 3 == 0)) {   // one after the other, at random
            const int i = wait.front();
            wait.erase(wait.begin()), live.push_back(i);
            e.lookup(i, prompts[i].data(), (int)prompts[i].size()), e.batch_add(i, prompts[i].back(), len[i]);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = e.batch_step(cfg.mtp);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ms.push_back(t * 1e3), slow = std::max(slow, t * 1e3), secs += t;
        for (auto& o : out) {
            txt[o.seq].insert(txt[o.seq].end(), o.toks.begin(), o.toks.end()), tok += o.toks.size();
            if (o.bad) printf("  conversation %d ended by a NaN after %zu tokens\n", o.seq, txt[o.seq].size()), nans += 1 + 100 * (o.seq != broken);
            if (o.end) live.erase(std::find(live.begin(), live.end(), o.seq));
        }
    }
    int good = 0;
    for (int r = 0; r < n; r++) {
        size_t i = 0;
        while (i < txt[r].size() && i < one[r].size() && txt[r][i] == one[r][i]) i++;
        const bool q = (int)i == (r == broken ? (int)txt[r].size() : len[r]) && i == txt[r].size();
        good += q;
        if (!q) printf("  conversation %d differs from token %zu, %zu tokens of %d\n", r, i, txt[r].size(), len[r]);
    }
    std::sort(ms.begin(), ms.end());
    good -= broken >= 0 && nans != 1;
    const m5::BatchStats st = e.batch_stats();
    const bool dr = !cfg.mtp || drafts_ok(st, at_once, cfg.rows);
    printf("drafts: %lld of %lld right, %lld tokens in %lld rounds%s\n", st.held, st.drafts, st.tokens, st.steps, dr ? "" : ": TOO FEW");
    printf("join and leave, at most %d of %d at once, GDP %s, drafts %d, graphs %s: %.0f tok/s; a round %.2f ms in the middle, %.2f for 99 of 100, %.1f the longest; same text as alone in %d of %d\n%s", at_once, n, cfg.gdp8 ? "int8" : "bf16", cfg.mtp, cfg.warm ? "ahead" : "on first use", tok / secs, ms[ms.size() / 2], ms[ms.size() * 99 / 100], slow, good, n, e.vram().c_str());
    return (!watch || e.weight_watch(true)) && good == n && dr;
}

int main(int argc, char** argv) try {
    m5::Config cfg;
    std::string ids, check, fault, taps, tapdir, mdump, mfile, jobs, jout;
    m5::SpecOpt so;
    m5::Sampling smp;
    int csamp = 0;
    bool plain = true;
    std::string idsf, ref;
    std::string tf, tftag;
    std::string dlog, dtab, arms;
    std::vector<m5::DraftLog> dl;
    std::vector<int> split, turns, pieces;
    int pfreply = 0;                                         // --pf-reply: tokens written behind the history, in front of the pieces
    int cmtp = 0, gen = 128, plen = 0, pfn = 1, crows = 0, brows = 0, convs = 1;
    bool several = false;
    std::vector<int> brl;                                  // --rows
    std::string tok;
    std::string kvsplit, sfile, slay;                               // --steer
    int smode = -1; bool csteer = false;
    int churn = 0, mrows = 32, cmulti = 0, ccuts = 0, pblocks = 3;
    std::string parms;                                     // --pass-bench
    bool pbits = false;
    bool unsure = false, cbatch = false, batch = false, watch = false, shash = false, pfb = false, paths = false, pfp = false, sel = false, iso = false, prof = false, eos = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&] { if (i + 1 >= argc) throw std::runtime_error("missing value of " + a); return std::string(argv[++i]); };
        if (a == "--model") cfg.model = val();
        else if (a == "--ctx") cfg.ctx = atoi(val().c_str());
        else if (a == "--gdp") { const std::string v = val(); if (v != "int8" && v != "bf16") throw std::runtime_error("--gdp int8 or bf16"); cfg.gdp8 = v == "int8"; }
        else if (a == "--pf-exp") { const std::string v = val(); if (v != "int8" && v != "bf16") throw std::runtime_error("--pf-exp int8 or bf16"); cfg.exp8 = v == "int8"; }
        else if (a == "--pf-gdp") { const std::string v = val(); if (v != "int8" && v != "bf16") throw std::runtime_error("--pf-gdp int8 or bf16"); cfg.gdpx8 = v == "int8"; }
        else if (a == "--pf-link") { const std::string v = val(); if (v != "16" && v != "32") throw std::runtime_error("--pf-link 16 or 32"); cfg.link16 = v == "16"; }
        else if (a == "--cold") cfg.cold = std::stoi(val());
        else if (a == "--kv") { const std::string v = val(); if (v != "copy" && v != "split" && v != "ram") throw std::runtime_error("--kv split, copy or ram"); cfg.kv_split = v != "copy", cfg.kv_ram = v == "ram"; }
        else if (a == "--kv-split") kvsplit = val();
        else if (a == "--kv-bits") { const m5::KvForm* f = m5::kv_form_find(val().c_str()); if (!f) throw std::runtime_error("--kv-bits 16, 8 or 4"); cfg.kv_form = f->id; }
        else if (a == "--need") { fputs(m5::need_table(atof(val().c_str()), cfg.kv_form).c_str(), stdout); return 0; }   // (--kv-bits in front of it)
        else if (a == "--cards") cfg.cards = atoi(val().c_str());
        else if (a == "--kv-cache") cfg.kv_cache = atoi(val().c_str());
        else if (a == "--pf-gather") cfg.gather = atoi(val().c_str());
        else if (a == "--topk") cfg.topk = atoi(val().c_str());
        else if (a == "--no-fp8") cfg.fp8_act = false;
        else if (a == "--ids") ids = val();
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--prompt-len") plen = atoi(val().c_str());
        else if (a == "--chunk") cfg.chunk = atoi(val().c_str());
        else if (a == "--pf-bench") pfb = true;
        else if (a == "--pf-reply") pfreply = atoi(val().c_str());
        else if (a == "--pf-pieces") { cfg.rows = std::max(cfg.rows, 2); std::stringstream ss(val()); for (std::string f; std::getline(ss, f, ',');) pieces.push_back(atoi(f.c_str())); }
        else if (a == "--pf-turns") { std::stringstream ss(val()); for (std::string f; std::getline(ss, f, ',');) turns.push_back(atoi(f.c_str())); }
        else if (a == "--pf-runs") pfn = atoi(val().c_str());
        else if (a == "--check-paths") paths = true;
        else if (a == "--pf-profile") pfp = true;
        else if (a == "--eos") eos = true;
        else if (a == "--rows") for (std::stringstream l(val()); std::getline(l, tok, ',');) brl.push_back(atoi(tok.c_str())), brows = std::max(brows, brl.back());
        else if (a == "--unsure") unsure = true;
        else if (a == "--convs") convs = std::max(1, atoi(val().c_str()));
        else if (a == "--check-rows") crows = atoi(val().c_str());
        else if (a == "--several") several = true;
        else if (a == "--check") check = val();
        else if (a == "--split") { std::stringstream ss(val()); for (std::string f; std::getline(ss, f, ',');) split.push_back(atoi(f.c_str())); }
        else if (a == "--fault") fault = val();
        else if (a == "--mtp") cfg.mtp = atoi(val().c_str());
        else if (a == "--mtp-basis") cfg.mtp_basis = val();
        else if (a == "--lookup") cfg.lookup = 1;
        else if (a == "--lk-min") cfg.lk_min = std::max(4, atoi(val().c_str()));
        else if (a == "--lk-lo") cfg.lk_lo = std::clamp(atoi(val().c_str()), 1, 7);
        else if (a == "--lk-hi") cfg.lk_hi = std::max(4, atoi(val().c_str()));
        else if (a == "--lk-lmax") cfg.lk_max = std::clamp(atoi(val().c_str()), 1, 7);
        else if (a == "--draft-log") dlog = val(), so.log = &dl;
        else if (a == "--temp") smp.temp = atof(val().c_str());
        else if (a == "--top-p") smp.top_p = atof(val().c_str());
        else if (a == "--top-k") smp.top_k = atoi(val().c_str());
        else if (a == "--min-p") smp.min_p = atof(val().c_str());
        else if (a == "--seed") smp.seed = strtoull(val().c_str(), nullptr, 10);
        else if (a == "--no-plain") plain = false;
        else if (a == "--ids-out") idsf = val();
        else if (a == "--ref") ref = val();
        else if (a == "--tf") tf = val();
        else if (a == "--tf-tag") tftag = val();
        else if (a == "--check-sample") csamp = atoi(val().c_str());
        else if (a == "--jobs") jobs = val();
        else if (a == "--jobs-out") jout = val();
        else if (a == "--depth") so.depth = atoi(val().c_str()), so.adapt = false;
        else if (a == "--check-mtp") cmtp = atoi(val().c_str());
        else if (a == "--mtp-dump") mdump = val(), mfile = val();
        else if (a == "--taps") taps = val(), tapdir = val();
        else if (a == "--plan-arms") arms = val();
        else if (a == "--draft-tables") dtab = val(), tapdir = val();
        else if (a == "--state-hash") shash = true;
        else if (a == "--batch") batch = true;
        else if (a == "--check-batch") cbatch = true;
        else if (a == "--check-multi") cmulti = atoi(val().c_str());
        else if (a == "--check-cuts") ccuts = atoi(val().c_str());
        else if (a == "--churn") churn = atoi(val().c_str());
        else if (a == "--max-rows") mrows = atoi(val().c_str());
        else if (a == "--pass-bench") parms = val();
        else if (a == "--pass-bits") pbits = true;
        else if (a == "--blocks") pblocks = atoi(val().c_str());
        else if (a == "--cold") cfg.warm = false;
        else if (a == "--promote") cfg.promote = true;
        else if (a == "--no-promote") cfg.promote = false;
        else if (a == "--watch-weights") watch = true;
        else if (a == "--iso") iso = true;
        else if (a == "--check-select") sel = true;
        else if (a == "--profile") prof = true;
        else if (a == "--steer") sfile = val();
        else if (a == "--steer-mode") { const std::string v = val(); if (v != "add" && v != "project") throw std::runtime_error("--steer-mode add or project"); smode = v == "project"; }
        else if (a == "--steer-layers") slay = val();
        else if (a == "--steer-mix") steer_mix = true;
        else if (a == "--check-steer") csteer = true;
        else { fputs(USAGE, a == "--help" ? stdout : stderr); return a == "--help" ? 0 : 2; }
    }
    cfg.cards = m5::engine_cards(cfg.cards);
    if (!kvsplit.empty() && !m5::kv_split_arg(kvsplit.c_str(), cfg.kv_uneven, cfg.kv_blocks, cfg.cards)) throw std::runtime_error("--kv-split auto, equal or the shares of the cards (4,1,4)");
    if (prof) cfg.warm = false;                            // the stage table names the launches of the graph that was captured last
    if (ids.empty() && check.empty() && !pfb && taps.empty() && dtab.empty() && jobs.empty() && tf.empty()) { fputs(USAGE, stderr); return 2; }
    if (!sfile.empty()) {
        const qsteer::SteerSpec v = qsteer::steer_load(sfile, "", m5::H, m5::Engine::model_blocks(), cfg.model, m5::STEER_LAYERS);
        int lo = -1, hi = -1;
        if (!slay.empty() && sscanf(slay.c_str(), "%d,%d", &lo, &hi) != 2) throw std::runtime_error("--steer-layers LO,HI");
        if (const std::string err = qsteer::steer_resolve(v, smode, lo, hi); !err.empty()) throw std::runtime_error(err);
        cfg.steer = qsteer::steer_pack({v}), cfg.steer0 = {0, smode, lo, hi, 1.f};
        printf("%s; here %s, layers %d..%d\n", v.log_line().c_str(), smode ? "project" : "add", lo, hi);
    }
    if (csteer) cfg.steer = made_up_vectors(), cfg.steer0 = {}, cfg.mtp = 0;
    if (!tf.empty()) {   // one conversation, rows of a step as in the server; the context of the longest case
        std::ifstream cs(tf + "/cases.txt");
        for (std::string l; std::getline(cs, l);) { std::istringstream is(l); std::string nm, f; int np; if (is >> nm >> np >> f) cfg.ctx = std::max(cfg.ctx, (int)read_ids(f).size() + 64); }
        cfg.rows = 8;
        m5::Engine e(cfg);
        fputs(e.vram().c_str(), stdout);
        return run_tf(e, tf, tftag.empty() ? (cfg.gdp8 ? "int8" : "bf16") : tftag) ? 0 : 1;
    }
    std::vector<std::vector<int>> prompts;
    std::vector<int> text;
    if (!ids.empty()) {
        std::stringstream ss(ids);
        for (std::string f; std::getline(ss, f, ',');) {
            prompts.push_back(read_ids(f));
            if (brows) text = prompts.back();
            if (plen && (int)prompts.back().size() > plen) prompts.back().resize(plen);
        }
        if (csteer) prompts.assign(2, prompts.at(0)), cfg.rows = 2;
        const int shift = 977;                                 // --convs: conversation c reads the text from token 977 c on
        if (!parms.empty() && convs > 1) {                     // conversation c reads the text from token 977 c on, as below
            const size_t n = prompts.at(0).size();
            if (text.empty()) text = read_ids(ids);
            if (text.size() < n + (size_t)(convs - 1) * shift) throw std::runtime_error("--convs: the text is too short");
            prompts.clear();
            for (int c = 0; c < convs; c++) prompts.emplace_back(text.begin() + c * shift, text.begin() + c * shift + n);
        }
        if (brows && convs > 1) {
            cfg.warm = false;
            const size_t n = prompts.at(0).size(), used = n + (size_t)(convs - 1) * shift + (size_t)gen * std::accumulate(brl.begin(), brl.end(), 0) / convs + 1;
            if (text.size() < used) throw std::runtime_error("--convs: the text has " + std::to_string(text.size()) + " tokens, " + std::to_string(used) + " are read");
            prompts.clear();
            for (int c = 0; c < convs; c++) prompts.emplace_back(text.begin() + c * shift, text.begin() + c * shift + n);
        }
        cfg.seqs = (int)prompts.size();
        if (crows) cfg.rows = crows;
        if (brows) cfg.rows = std::max(brows, 2);
        if (batch || churn || cbatch || cmulti || ccuts || !parms.empty()) cfg.rows = mrows;
        for (auto& p : prompts) cfg.ctx = std::max(cfg.ctx, (int)p.size() + gen * std::max(brows ? std::accumulate(brl.begin(), brl.end(), 0) : 1, 1));
    }
    if (fault == "leak") {   // a start that fails for lack of memory has to give everything back
        m5::Config big = cfg;
        big.ctx = 1 << 20, big.chunk = 65536;
        bool fits = true;
        try { m5::Engine x(big); } catch (const std::exception& x) { fits = false; printf("first start: %s\n", x.what()); }
        if (fits) throw std::runtime_error("the oversized configuration fitted, nothing tested");
    }
    if (churn) return run_churn(cfg, prompts, gen, churn, watch) ? 0 : 1;
    if (batch && !arms.empty()) return run_arms(cfg, prompts, gen, smp, arms) ? 0 : 1;
    if (batch) return run_batch(cfg, prompts, gen, watch, smp) ? 0 : 1;
    if (!parms.empty()) return run_pass_bench(cfg, prompts, gen, smp, parms, pblocks, pbits, prof) ? 0 : 1;
    cfg.taps = !taps.empty();
    m5::Engine e(cfg);
    choose_all(e, cfg);
    fputs(e.vram().c_str(), stdout);
    fflush(stdout);
    if (csteer) return e.check_steer(prompts.at(0)) ? 0 : 1;
    if (watch) e.weight_watch(false);
    if (!taps.empty()) { e.dump_taps(taps, tapdir); return 0; }
    if (!dtab.empty()) { e.dump_drafts(dtab, tapdir, cfg.mtp); return 0; }
    if (!jobs.empty()) {
        const bool ok = run_jobs(e, cfg, jobs, jout, so, smp, plain, idsf, ref);
        if (!dlog.empty()) { std::ofstream f(dlog); for (auto& x : dl) f << x.depth << " " << x.right << " " << x.conf << "\n"; }
        if (prof) e.profile();
        return ok ? 0 : 1;
    }
    if (csamp) return e.check_sample(prompts.at(0), csamp) ? 0 : 1;
    if (cmtp) return e.check_mtp(prompts.at(0), cmtp) ? 0 : 1;
    if (cbatch) return e.check_batch(prompts) ? 0 : 1;
    if (ccuts) return e.check_cuts(prompts, ccuts) ? 0 : 1;
    if (cmulti) return e.check_multi(prompts, cmulti) ? 0 : 1;
    if (!mdump.empty()) {
        int np = 0, n = 0, d = 0;
        if (sscanf(mdump.c_str(), "%d,%d,%d", &np, &n, &d) != 3) throw std::runtime_error("--mtp-dump NP,N,DEPTH[,pf] FILE");
        e.dump_mtp(prompts.at(0), np, n, d, mdump.find("pf") != std::string::npos, mfile);
        if (prof) e.profile();
        return 0;
    }
    if (!check.empty()) { e.check(check, iso || !split.empty(), split); return 0; }
    if (!fault.empty() && fault != "leak") {
        const bool ok = e.check_fault(fault, prompts.at(0));
        fflush(stdout);
        _Exit(ok ? 0 : 1);   // after a stopped card nothing on the cards can be waited for
    }
    if (turns.size() > 2) { e.prefill_turns(prompts[0], turns[0], {turns.begin() + 2, turns.end()}, turns[1]); return 0; }
    if (pfb) { e.prefill_bench(); if (ids.empty()) return 0; }
    if (brows) {
        if (convs > 1) e.prefill_each(prompts);
        else e.prefill_prompts({prompts.at(0)});
        if (smp.temp > 0.f) for (int c = 0; c < convs; c++) e.sampling(c, smp);   // the text is the given one all the same: what the sampler costs, with the same experts as greedy
        for (int R : brl) {
            if (R % convs) throw std::runtime_error("--rows: a multiple of --convs");
            std::vector<double> t;
            const int warm = std::min(20, gen / 2);                    // the first steps wait for their graph to be captured
            int same = 0, at = e.next_pos(0);
            for (int i = 0; i < gen; i++) {
                std::vector<m5::Row> rows;
                std::vector<std::pair<int, int>> all;
                for (int c = 0; c < convs; c++) {
                    for (int k = 0, p = e.next_pos(c); k < R / convs; k++) rows.push_back({c, p + k, text.at(c * 977 + p + k), !unsure});
                    all.push_back({c, R / convs});
                }
                const auto t0 = std::chrono::steady_clock::now();
                const auto a = e.step(rows);
                e.commit(all);
                if (i >= warm) t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
                for (int k = 0; k < R; k++) same += a[k] == text.at(rows[k].seq * 977 + rows[k].pos + 1);
            }
            double sum = 0;
            for (double x : t) sum += x;
            std::sort(t.begin(), t.end());
            printf("steps of %d rows (%d conversations) after %d: %.4f ms per step, median %.4f, fastest tenth %.4f, GDP %s, %d launches, %.0f experts in the last block; argmax = next token of the text in %d of %d rows\n", R, convs, at, sum / t.size(), t[t.size() / 2], t[t.size() / 10], cfg.gdp8 ? "int8" : "bf16", e.launches(), e.step_experts(), same, gen * R);
        }
        fputs(e.vram().c_str(), stdout);
        if (shash) e.state_hash();
        if (prof) e.profile();
        return 0;
    }
    if (!pieces.empty()) {                                   // turns of a long conversation, without a server
        const std::vector<int>& x = prompts.at(0);
        int at = (int)x.size() - 1;
        for (int k : pieces) at -= k;
        if (at < 1 || !cfg.chunk || prompts.size() != 1) throw std::runtime_error("--pf-pieces: one prompt longer than its pieces, and prefill buffers");
        e.begin(0);
        const double t0 = e.prefill_more(0, x.data(), at, x[at]);
        printf("history %d tokens in %.1f ms\n", at, t0 * 1e3);
        if (pfreply > 0) {                                   // a reply behind the history (plain steps, or with drafts if --mtp is set): what the conversation has written lies on the card at its next turn
            const auto r0 = std::chrono::steady_clock::now();
            int n = 0;
            if (cfg.mtp) { m5::SpecOpt o; o.tok = x[at]; n = (int)e.generate(0, pfreply, o).size(); }
            else for (int t = x[at]; n < pfreply; n++) t = e.step({{0, e.next_pos(0), t}})[0], e.commit({{0, 1}});
            printf("reply of %d tokens behind it: %.1f ms\n", n, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count());
        }
        for (int k : pieces) {
            e.prefill_profile(pfp);
            const double t = e.prefill_more(0, x.data() + at, k, x[at + k]);
            printf("turn of %d tokens at %d: %.1f ms\n", k, at, t * 1e3);
            e.prefill_profile(false), at += k;
        }
        if (shash) e.state_hash();
        printf("gen 0:");
        for (int i = 0, t = x.back(); i < gen; i++) { t = e.step({{0, e.next_pos(0), t}})[0], e.commit({{0, 1}}); printf(" %d", t); }
        printf("\n");
        return 0;
    }
    if (crows) return e.check_rows(prompts, crows, several) ? 0 : 1;
    if (paths) { e.check_paths(prompts.at(0)); return 0; }
    size_t n = 0, longest = 0;
    for (auto& p : prompts) longest = std::max(longest, p.size());
    double tp = 0;
    size_t first = 0, done = 0;                                        // steps since the start of the prompts; `first` of them were prefilled
    std::vector<std::vector<int>> out(prompts.size());      // the new tokens of a row, its first one after the prompt's last token
    auto steps = [&](size_t k) {                            // the engine keeps the last 4,096 tokens: take them out before they go
        double t = 0;
        for (size_t c; k; k -= c) {
            c = std::min<size_t>(k, 2048);
            t += e.run((int)c);
            for (size_t r = 0; r < prompts.size(); r++) for (size_t i = std::max(done, prompts[r].size() - 1); i < done + c; i++) out[r].push_back(e.token((int)r, (int)i));
            done += c;
        }
        return t;
    };
    if (cfg.chunk) {
        e.prefill_profile(false);
        tp = e.prefill_prompts(prompts);
        for (int i = 1; i < pfn; i++) {
            printf("prefill run %d: %.1f ms = %.0f tok/s\n", i, tp * 1e3, (longest - 1) * prompts.size() / tp);
            tp = e.prefill_prompts(prompts);
        }
        if (pfp) { e.prefill_profile(true); e.prefill_prompts(prompts); e.prefill_profile(false); tp = e.prefill_prompts(prompts); }
        if (shash) e.state_hash();
        size_t shortest = longest;
        for (auto& p : prompts) shortest = std::min(shortest, p.size());
        done = first = shortest - 1;
        tp += steps(longest - shortest);
    } else {
        e.reset(prompts);
        tp = steps(longest - 1);   // the prompt but its last token, which belongs to the first decode step
    }
    if (cfg.mtp && (prompts.size() > 1 || sel)) fprintf(stderr, "m5_run: --mtp %d has no effect on the decoding here: drafts need one prompt and no --check-select\n", cfg.mtp);
    else if (cfg.mtp) {
        if (!cfg.chunk) e.reset(prompts), e.feed(0, {prompts[0].begin(), prompts[0].end() - 1}, prompts[0].back());   // the steps above left the drafter's rows out
        m5::SpecStats s;
        so.tok = prompts[0].back(), so.eos = eos ? 2 : -1;
        if (smp.temp > 0) e.sampling(0, smp);
        e.lookup(0, prompts[0].data(), (int)prompts[0].size());
        const auto a = e.generate(0, gen, so, &s);
        printf("gen 0:");
        for (int x : a) printf(" %d", x);
        printf("\nprefill %zu tokens x 1 rows in %.1f ms = %.0f tok/s, chunk %d, GDP %s\n", longest - 1, tp * 1e3, (longest - 1) / tp, cfg.chunk, cfg.gdp8 ? "int8" : "bf16");
        printf("decode %lld tokens with drafts after %zu: %.1f tok/s, %.3f tokens and %.2f rows per step, GDP %s%s\n", s.tokens, longest, s.tokens / s.secs, (double)s.tokens / s.steps, (double)s.rows / s.steps, cfg.gdp8 ? "int8" : "bf16", s.stop == m5::Stop::context ? ", the context is full" : "");
        if (cfg.lookup) printf("lookup: %lld of %lld steps, %lld of %lld copies held\n", s.lk_steps, s.steps, s.lk_held, s.lk_drafts);
        if (prof) e.profile();
        return 0;
    }
    double td = 0;
    std::vector<size_t> len(prompts.size());                // tokens of a row up to its end-of-sequence token; 0: none yet
    std::vector<size_t> scanned(prompts.size());
    auto ended = [&] {
        bool all = true;
        for (size_t r = 0; r < prompts.size(); r++) {
            for (size_t& i = scanned[r]; i < out[r].size() && !len[r]; i++) if (out[r][i] == 2) len[r] = i + 1;
            all &= len[r] > 0;
        }
        return all;
    };
    while ((int)n < gen && !(eos && ended())) {
        const int k = eos ? std::min(64, gen - (int)n) : gen;
        td += steps(k);
        n += k;
    }
    if (eos) ended();
    for (size_t r = 0; r < prompts.size(); r++) {
        printf("gen %zu:", r);
        for (size_t i = 0; i < (len[r] ? len[r] : out[r].size()); i++) printf(" %d", out[r][i]);
        printf("\n");
    }
    if (cfg.chunk) printf("prefill %zu tokens x %zu rows in %.1f ms = %.0f tok/s, chunk %d, GDP %s\n", longest - 1, prompts.size(), tp * 1e3, (longest - 1) * prompts.size() / tp, cfg.chunk, cfg.gdp8 ? "int8" : "bf16");
    else printf("prompt %zu tokens, one by one: %.2f s\n", longest, tp);
    printf("decode %zu tokens x %zu rows after %zu: %.4f ms per step = %.1f tok/s per row, GDP %s, %d launches per step, %.1f head rows per step rescored (sum of the cards and rows)\n", n, prompts.size(), longest, td * 1e3 / n, n / td, cfg.gdp8 ? "int8" : "bf16", e.launches(), (double)e.head_rows() / (done - first));
    if (shash) e.state_hash();
    if (watch) e.weight_watch(true);
    if (prof) e.profile();
    return sel && !e.check_select() ? 1 : 0;
} catch (const std::exception& x) {
    fprintf(stderr, "m5_run: %s\n", x.what());
    fflush(stdout);
    _Exit(1);
}
