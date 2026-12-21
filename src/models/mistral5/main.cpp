// m5_run: command line runner of the Mistral 5 engine (decode, speed points, per-block check). Usage: m5_run --help
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "engine.h"
#include "main_summary.h"

static const char* USAGE =
    "m5_run [--model DIR] [--ctx N] [--gdp int8|bf16] --ids FILE[,FILE...] [--gen N]     greedy decode; token ids as text, a FILE per row\n"
    "m5_run --check DUMP.safetensors [--iso] [--topk K] [--no-fp8]                       per-block error against a reference dump\n"
    "                            [--split N,N...]   the same through the prefill kernels, the prompt in chunks of N tokens\n"
    "  --gdp int8    GDP projections in INT8 g128 (default: the fast mode); bf16: as in the checkpoint (the original mode)\n"
    "  --kv split|copy|ram  K/V cache of the attention layers: split over the cards by position (default), a copy on every card (NG times the bytes per token), or split with\n"
    "                    the K/V rows in host RAM and their index rows and a row cache on the cards\n"
    "  --kv-cache N      --kv ram: K/V rows per layer that each card keeps (32768)\n"
    "  --cold N          routed experts per MoE layer in host RAM, the least routed (moe_heat.h); default: none on 3 cards, on 2 cards what VRAM needs (M5_COLD_KEEP_GB)\n"
    "  --promote         enable online dynamic hot-expert promotion when cold experts exist (default off; M5_PROMOTE=1, --promote-log)\n"
    "  --pf-exp int8|bf16   expert inputs in the prefill: rounded to INT8 (default with --gdp int8) or bf16 (default with --gdp bf16)\n"
    "  --pf-gdp int8|bf16   with --gdp int8: GDP inputs in the prefill, rounded to INT8 (default) or bf16\n"
    "  --pf-link 16|32   partial sums on the links of the prefill: int16 with block steps (default with --gdp int8) or fp32\n"
    "  --pf-gather N   prefill attention over the gathered rows from position N on (default 16384), over all rows under a mask before\n"
    "  --prompt-len N   use only the first N ids of every file\n"
    "  --chunk N     rows of a prefill chunk (default 8192); 0: the prompt goes in token by token\n"
    "  --pf-bench    rates of the prefill GEMMs and the links alone; --pf-profile: stage table of the prefill\n"
    "  --pf-runs N   prefill the prompts N times (warm cards); the last time counts\n"
    "  --check-paths  state and last row after the prompt: prefill against token by token\n"
    "  --eos         stop at the end-of-sequence token (checked every 64 tokens)\n"
    "  --check-select  compare the indexer's selection of the last step with a sort on the host\n"
    "  --check-multi N  prompts of --ids through prefill_multi in pieces of N..3N tokens against each alone, also with a NaN in one (test)\n"
    "  --fault KIND  provoke a fault and check how it ends (test only): late, nan, stop, stall, dstall, leak (step_fault.cuh)\n"
    "  --taps JOBS DIR   write the inputs of the offline drafter tests (test only, step_taps.cuh)\n"
    "  --profile     stage table of the last 4 steps (m5_run_prof only)\n"
    "  --rows N      speed of a step with N rows of one sequence: the text goes on after --prompt-len, N tokens a step, all accepted (--gen: steps)\n"
    "  --mtp N       drafts per step from the MTP layer (1 .. 7), 0 (default): plain decoding. With --ids: one prompt; several, or --check-select, decode without drafts\n"
    "  --jobs FILE   greedy text of many prompts one after the other, lines \"NAME IDS_FILE GEN ...\" (names s_*: left out), up to the end-of-sequence token; with --mtp also with drafts\n"
    "                and compared; --jobs-out FILE: tokens, ms and tokens per step as text; --depth N: always N drafts per step; --no-plain: only with drafts; --ids-out FILE: the tokens of every text; --ref FILE: compares them with those of another run: the first other token and the two best logits there\n"
    "  --lookup      also copied drafts (prompt lookup): what followed an earlier match of the text's end in prompt and reply, beside the MTP drafts (needs --mtp; on by default in the server, M5_LOOKUP=0 off).\n"
    "                --lk-min N (6) --lk-lo N (4): a match of N tokens drafts that many if the MTP layer agrees; --lk-hi N (12) --lk-lmax N (7): a match this long drafts at once\n"
    "  --mtp-basis weights|full|FILE   the draft head: on 512 directions derived from the weights (default), the full one, or directions from a file (m5_draft.py basis); --draft-log FILE: depth, right or wrong, probability of every draft\n"
    "  --temp T --top-p P --top-k K --min-p P --seed S   sampling, with --mtp and --ids or --jobs (default: greedy); --check-sample N: the sampler against the rule on the host, N draws a case (test only)\n"
    "  --check-mtp N   N tokens with drafts against plain steps: text, state, stops, NaN (test only)\n"
    "  --mtp-dump NP,N,DEPTH[,pf] FILE   drafter passes over the text of --ids, for m5_draft.py check (test only, step_mtp_check.cuh)\n"
    "  --check-rows N  steps with 2 .. N rows against one row at a time, bit by bit (test only, step_rows_check.cuh)\n"
    "  --batch       the prompts of --ids (equal lengths) alone one after the other, then together: speed and whether the texts are equal\n"
    "  --churn N     the prompts of --ids, of any lengths, join and leave at random, at most N at once: pauses, texts as alone; --cold: graphs are captured on first use\n"
    "  --check-batch  what batches keep apart: MTP cache, reuse of a sequence, full context, NaN flags, tags of the passes (test only, step_batch_check.cuh)\n"
    "  --max-rows N  with --batch, --churn and --check-batch: most rows of a step (default 32)\n"
    "  --state-hash  hashes of every sequence's state after the prompts and at the end; --watch-weights: are the weights on the cards still the same at the end? (test only: a weak memory cell)\n"
    "  --no-fp8      leave the activations unrounded (test only); --topk K: rows the indexer selects (test only)\n"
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

// The text does not depend on drafts, so a drafter that finds nothing has to show here: at least half of the drafts right, and some made as long as a step has places to spare
static bool drafts_ok(const m5::BatchStats& s, int most, int rows) { return s.drafts ? 2 * s.held >= s.drafts : 2 * most > rows; }

// Every prompt alone in an engine for one conversation, then all of them together: speed, and whether every text is the same
static bool run_batch(const m5::Config& cfg, const std::vector<std::vector<int>>& prompts, int gen, bool watch) {
    const int n = (int)prompts.size();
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
        m5::Engine e(c);
        for (int r = 0; r < n; r++) { std::vector<std::vector<int>> o(1); decode(e, {prompts[r]}, o); one[r] = o[0]; }
    }
    m5::Engine e(cfg);
    if (watch) e.weight_watch(false);
    const double t = decode(e, prompts, all);
    fflush(stdout);
    int same = 0;
    for (int r = 0; r < n; r++) {
        int i = 0;
        while (i < gen && one[r][i] == all[r][i]) i++;
        same += i == gen;
        if (i < gen) printf("  conversation %d differs from token %d\n", r, i);
    }
    printf("batch of %d, GDP %s: %.3f ms per step, %.0f tok/s, %.1f per conversation; same text as alone in %d of %d, %d tokens each\n%s", n, cfg.gdp8 ? "int8" : "bf16", t * 1e3 / gen, n * gen / t, gen / t, same, n, gen, e.vram().c_str());
    // the same through batch_step: plain, then with drafts
    bool ok = same == n;
    for (int depth = 0; depth <= cfg.mtp; depth += std::max(cfg.mtp, 1)) {
        e.prefill_prompts(prompts);
        for (int r = 0; r < n; r++) e.lookup(r, prompts[r].data(), (int)prompts[r].size(), depth > 0), e.batch_add(r, prompts[r].back(), 1 << 30);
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
            e.prefill_prompts({prompts[r]}), e.run(gen);
            for (int i = 0; i < gen; i++) one[r].push_back(e.token(0, (int)prompts[r].size() - 1 + i));
        }
    }
    m5::Engine e(cfg);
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
    std::string dlog;
    std::vector<m5::DraftLog> dl;
    std::vector<int> split;
    int cmtp = 0, gen = 128, plen = 0, pfn = 1, crows = 0, brows = 0;
    int churn = 0, mrows = 32, cmulti = 0;
    bool cbatch = false, batch = false, watch = false, shash = false, pfb = false, paths = false, pfp = false, sel = false, iso = false, prof = false, eos = false;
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
        else if (a == "--kv-cache") cfg.kv_cache = atoi(val().c_str());
        else if (a == "--pf-gather") cfg.gather = atoi(val().c_str());
        else if (a == "--topk") cfg.topk = atoi(val().c_str());
        else if (a == "--no-fp8") cfg.fp8_act = false;
        else if (a == "--ids") ids = val();
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--prompt-len") plen = atoi(val().c_str());
        else if (a == "--chunk") cfg.chunk = atoi(val().c_str());
        else if (a == "--pf-bench") pfb = true;
        else if (a == "--pf-runs") pfn = atoi(val().c_str());
        else if (a == "--check-paths") paths = true;
        else if (a == "--pf-profile") pfp = true;
        else if (a == "--eos") eos = true;
        else if (a == "--rows") brows = atoi(val().c_str());
        else if (a == "--check-rows") crows = atoi(val().c_str());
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
        else if (a == "--state-hash") shash = true;
        else if (a == "--batch") batch = true;
        else if (a == "--check-batch") cbatch = true;
        else if (a == "--check-multi") cmulti = atoi(val().c_str());
        else if (a == "--churn") churn = atoi(val().c_str());
        else if (a == "--max-rows") mrows = atoi(val().c_str());
        else if (a == "--cold") cfg.warm = false;
        else if (a == "--promote") cfg.promote = true;
        else if (a == "--no-promote") cfg.promote = false;
        else if (a == "--promote-log") cfg.promote_log = true;
        else if (a == "--watch-weights") watch = true;
        else if (a == "--iso") iso = true;
        else if (a == "--check-select") sel = true;
        else if (a == "--profile") prof = true;
        else { fputs(USAGE, a == "--help" ? stdout : stderr); return a == "--help" ? 0 : 2; }
    }
    if (const char* t = getenv("M5_PROMOTE"); t && *t) cfg.promote = atoi(t) != 0;
    if (const char* t = getenv("M5_PROMOTE_EVERY"); t && *t) cfg.promote_every = std::max(16, atoi(t));
    if (const char* t = getenv("M5_PROMOTE_MAX"); t && *t) cfg.promote_max = std::clamp(atoi(t), 1, m5::NEXP / 2);
    if (const char* t = getenv("M5_PROMOTE_MARGIN"); t && *t) cfg.promote_margin = std::max(0, atoi(t));
    if (const char* t = getenv("M5_PROMOTE_LOG"); t && *t) cfg.promote_log = atoi(t) != 0;
    if (ids.empty() && check.empty() && !pfb && taps.empty() && jobs.empty() && tf.empty()) { fputs(USAGE, stderr); return 2; }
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
        cfg.seqs = (int)prompts.size();
        if (crows) cfg.rows = crows;
        if (brows) cfg.rows = std::max(brows, 2);
        if (batch || churn || cbatch || cmulti) cfg.rows = mrows;
        for (auto& p : prompts) cfg.ctx = std::max(cfg.ctx, (int)p.size() + gen * std::max(brows, 1));
    }
    if (fault == "leak") {   // a start that fails for lack of memory has to give everything back
        m5::Config big = cfg;
        big.ctx = 1 << 20, big.chunk = 65536;
        bool fits = true;
        try { m5::Engine x(big); } catch (const std::exception& x) { fits = false; printf("first start: %s\n", x.what()); }
        if (fits) throw std::runtime_error("the oversized configuration fitted, nothing tested");
    }
    if (churn) return run_churn(cfg, prompts, gen, churn, watch) ? 0 : 1;
    if (batch) return run_batch(cfg, prompts, gen, watch) ? 0 : 1;
    cfg.taps = !taps.empty();
    m5::Engine e(cfg);
    fputs(e.vram().c_str(), stdout);
    fflush(stdout);
    if (watch) e.weight_watch(false);
    if (!taps.empty()) { e.dump_taps(taps, tapdir); return 0; }
    if (!jobs.empty()) {
        const bool ok = run_jobs(e, cfg, jobs, jout, so, smp, plain, idsf, ref);
        if (!dlog.empty()) { std::ofstream f(dlog); for (auto& x : dl) f << x.depth << " " << x.right << " " << x.conf << "\n"; }
        if (prof) e.profile();
        return ok ? 0 : 1;
    }
    if (csamp) return e.check_sample(prompts.at(0), csamp) ? 0 : 1;
    if (cmtp) return e.check_mtp(prompts.at(0), cmtp) ? 0 : 1;
    if (cbatch) return e.check_batch(prompts) ? 0 : 1;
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
    if (pfb) { e.prefill_bench(); if (ids.empty()) return 0; }
    if (brows) {
        e.prefill_prompts({prompts.at(0)});
        double t = 0;
        int same = 0, n = 0, warm = std::min(20, gen / 2);       // the first steps wait for their graph to be captured
        for (int i = 0; i < gen; i++) {
            std::vector<m5::Row> rows;
            for (int k = 0, p = e.next_pos(0); k < brows; k++) rows.push_back({0, p + k, text.at(p + k)});
            const auto t0 = std::chrono::steady_clock::now();
            const auto a = e.step(rows);
            e.commit({{0, brows}});
            if (i >= warm) t += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), n++;
            for (int k = 0; k < brows; k++) same += a[k] == text.at(rows[k].pos + 1);
        }
        printf("steps of %d rows after %zu: %.4f ms per step, GDP %s, %d launches, %.0f experts in the last block; argmax = next token of the text in %d of %d rows\n", brows, prompts[0].size(), t * 1e3 / n, cfg.gdp8 ? "int8" : "bf16", e.launches(), e.step_experts(), same, gen * brows);
        fputs(e.vram().c_str(), stdout);
        if (prof) e.profile();
        return 0;
    }
    if (crows) return e.check_rows(prompts, crows) ? 0 : 1;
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
