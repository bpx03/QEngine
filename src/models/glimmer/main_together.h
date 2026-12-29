// glimmer_run --together HISTORIES: what a round of several conversations costs, by conversations, rows of each and history.
// The text's first pages are computed once and repeated up to each history (Engine::repeat), in every conversation's slot. Steps are chains of k
// rows for each of N conversations, all wanted, as replies have them; "tree": the same rows as two chains behind the first row; "one deep": only
// the first conversation has the history, the others the short one (is the price a sum over conversations?). Then the drafter's pass behind such a step.
// Lines "T2 | cards | history | conversations | rows each | kind | ms" (median of 5), for the ledger. Part of main.cpp.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>
#include "capi_srv.h"
#include "config.h"
#include "engine.h"

namespace gl {

inline int together_mode(Engine& e, const std::vector<int>& ids, const std::vector<int>& hists, std::vector<int> convs, std::vector<int> each) {
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const int n = (int)ids.size(), base = std::min(n / 512 * 512, 8192), R = 64;
    if (base < 4096) throw std::runtime_error("--together: a text of 4,096 tokens or more");
    if (convs.empty()) convs = {1, 2, 3, 4, 5, 6, 7, 8};
    if (each.empty()) each = {1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 24, 32, 48, 64};
    const int most = *std::max_element(convs.begin(), convs.end());
    if (!e.grow(0, base)) throw std::runtime_error("no room");
    for (int p = 0; p < base; p += 2048) e.forward({{0, p, ids.data() + p, std::min(2048, base - p), 0}});
    auto median = [&](const std::vector<Run>& runs, const std::vector<Block>* blocks) {
        std::vector<double> v;
        for (int r = 0; r < 7; r++) {
            if (blocks) e.forward(runs);
            e.sync();
            const double t0 = now();
            if (blocks) e.draft(*blocks), e.draft_wait(); else e.forward(runs);
            e.sync();
            if (r >= 2) v.push_back(now() - t0);             // the first two record the graph
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    printf("T2 | cards | history | conversations | rows each | kind | ms\n");
    for (int H : hists) {
        const int at = base + (std::max(H, base) - base) / 4096 * 4096;   // the rings' places match
        std::vector<int> pos(most, at);
        auto place = [&](int deep) {                         // the first `deep` conversations behind the history, the others behind the short one
            for (int s = 0; s < most; s++) {
                pos[s] = s < deep ? at : base;
                e.truncate(s, s ? 0 : base);
                if (s && (!e.fork(0, s, base) || !e.grow(s, base))) throw std::runtime_error("no room");
                if (pos[s] > base) e.repeat(s, base, pos[s]);
                if (!e.grow(s, pos[s] + 2 * R)) throw std::runtime_error("no room");
            }
        };
        std::vector<std::vector<int>> parent(most);
        auto runs_of = [&](int N, int k, bool tree) {
            std::vector<Run> v;
            for (int s = 0; s < N; s++) {
                Run r{s, pos[s], ids.data() + 64 * s, k, k};
                if (tree) {                                  // two chains behind the first row
                    std::vector<int>& p = parent[s];
                    p.assign(k, -1);
                    const int h = (k + 1) / 2;
                    for (int i = 1; i < k; i++) p[i] = i == h ? 0 : i - 1;
                    r.parent = p.data();
                }
                v.push_back(r);
            }
            return v;
        };
        place(most);
        for (int N : convs) for (int k : each) if (N * k <= R) {
            printf("T2 | %d | %d | %d | %d | chain | %.3f\n", e.cards(), at, N, k, median(runs_of(N, k, false), nullptr)), fflush(stdout);
            if (k == 8 || k == 16) printf("T2 | %d | %d | %d | %d | tree | %.3f\n", e.cards(), at, N, k, median(runs_of(N, k, true), nullptr)), fflush(stdout);
        }
        if (e.can_draft()) for (int N : convs) {
            const int k = std::min(8, R / N);
            std::vector<Block> b;
            for (int s = 0; s < N; s++) b.push_back({s, pos[s] + k, 1, k * s, k});
            printf("T2 | %d | %d | %d | %d | draft | %.3f\n", e.cards(), at, N, k, median(runs_of(N, k, false), &b)), fflush(stdout);
        }
        if (at > base && most >= 4) {
            place(1);
            for (int N : {4, std::min(most, 7)}) for (int k : {1, 4, 8, 16}) if (N * k <= R) printf("T2 | %d | %d | %d | %d | one deep | %.3f\n", e.cards(), at, N, k, median(runs_of(N, k, false), nullptr)), fflush(stdout);
        }
    }
    return 0;
}


// glimmer_run --together-many "1,4,6" --tg "0;1;1,deep=0.86,least=13": N conversations at once through the server's planner (as --many), every setting of
// GLIMMER_TOGETHER in turn in one process, --rounds times. --behind K --long FILE: every prompt behind the first K tokens of FILE (read once, the others
// branch off). A prompt's text must be the same in every line.
inline int together_many(Engine& e, int slots, const std::vector<std::vector<int>>& prompt, const std::vector<int>& prefix, const std::vector<int>& Ns, const std::vector<std::string>& arms,
                         int gen, const Sampling& smp, int rounds, bool each_prompt = false) {
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    Sessions s(e, slots, (size_t)1 << 30);
    const Together usual = together;
    const int usual_pack = draft_pack;
    std::map<std::tuple<int, int, int>, std::vector<int>> first_text;   // by first prompt, round and conversation
    int bad = 0, all = 0, turn = 0;
    printf("TM | cards | history | at once | first prompt, round | planner | tok/s together | each | tokens a round | rows a round | ms a round | host ms before a step | behind it: walk + accept + launch of the drafts | texts as before\n");
    // --each-prompt: every prompt of the file is the first one in turn (with one conversation: each prompt alone); a round has its own seeds
    for (int N : Ns) for (int r = 0; r < rounds; r++) for (int o = 0; o < (each_prompt ? (int)prompt.size() : 1); o++, turn++) for (size_t a0 = 0; a0 < arms.size(); a0++) {
        const size_t a = turn & 1 ? arms.size() - 1 - a0 : a0;
        together = together_of(arms[a].c_str()), draft_pack = together.pack < 0 ? usual_pack : together.pack;
        s.forget_rates();
        if (together.again) s.learn_again(step_table(e.cards(), together.old, 2));
        std::vector<int> slot;
        std::vector<std::vector<int>> text(N), full(N);
        for (int i = 0; i < N; i++) {
            full[i] = prefix;
            const std::vector<int>& v = prompt[(o + i) % prompt.size()];
            full[i].insert(full[i].end(), v.begin(), v.end());
            Sampling m = smp;
            m.seed += i / prompt.size() + 1000 * r;
            slot.push_back(s.begin(full[i].data(), (int)full[i].size(), 0, {}, m));
            if (slot[i] < 0 || s.prefill(slot[i], 1 << 30) != 1) throw std::runtime_error("no room");
            text[i].push_back(s.first(slot[i])), s.set_limit(slot[i], gen - 1);
        }
        long tokens = 0, steps = 0, rows = 0;
        const double h0 = s.host_s[0], h1 = s.host_s[1], h3 = s.host_s[3], h4 = s.host_s[4], t1 = now();
        double took = 0, host0 = 0, host1 = 0, host3 = 0, host4 = 0;
        std::vector<char> over(N, 0);
        for (int left = N; left;) {
            std::vector<int> run, who;
            for (int i = 0; i < N; i++) if (!over[i]) run.push_back(slot[i]), who.push_back(i);
            long had = 0, has = 0;
            for (int i : run) had += s.running(i)->drafted + s.running(i)->looked;
            std::vector<std::vector<int>> o;
            s.step(run, o);
            for (int i : run) has += s.running(i)->drafted + s.running(i)->looked;
            if (left == N) { steps++, rows += has - had + left; for (const auto& t : o) tokens += t.size(); }
            for (size_t k = 0; k < run.size(); k++) {
                std::vector<int>& t = text[who[k]];
                t.insert(t.end(), o[k].begin(), o[k].end());
                if (o[k].empty() || (int)t.size() >= gen || t.back() == END_OF_TEXT || t.back() == END_OF_TURN) {
                    if (left == N) took = now() - t1, host0 = s.host_s[0] - h0, host1 = s.host_s[1] - h1, host3 = s.host_s[3] - h3, host4 = s.host_s[4] - h4;
                    over[who[k]] = 1, left--;
                }
            }
        }
        int same = 0;
        for (int i = 0; i < N; i++) {
            text[i].resize(std::min((int)text[i].size(), gen));
            same += first_text.emplace(std::make_tuple(o, r, i), text[i]).first->second == text[i];
            s.release(slot[i]);
        }
        bad += N - same, all += N;
        printf("TM | %d | %d | %d | %d, %d | %s | %.1f | %.1f | %.2f | %.1f | %.2f | %.3f | %.3f + %.3f + %.3f | %d of %d\n", e.cards(), (int)prefix.size(), N, o, r, arms[a].c_str(), tokens / took * 1e3, tokens / took * 1e3 / N,
               (double)tokens / steps, (double)rows / steps, took / steps, host0 / steps * 1e3, host3 / steps * 1e3, host4 / steps * 1e3, (host1 - host3 - host4) / steps * 1e3, same, N), fflush(stdout);
    }
    together = usual, draft_pack = usual_pack;
    printf("learned price of a step, ms by rows 1, 4, 8, .. 64 (%ld steps taught):", s.learned().taught);
    for (double v : s.learned().verify) printf(" %.2f", v);
    printf("\n");
    printf("texts that differ from the first run of their prompt: %d of %d\n", bad, all);
    return bad ? 1 : 0;
}

}  // namespace gl
