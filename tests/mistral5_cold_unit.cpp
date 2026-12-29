// CPU test of what the Mistral 5 engine does with experts in host RAM. moe_cold.h, prompt chunks: the order of the units of an expert launch, the lists that k_pf_plan writes with it, and how many
// experts come ahead of their layer. kernels/moe_keep.cuh, decode steps: which of the used ones stay in VRAM, the kernel's own code with a thread per thread of the block, against a plain list.
// By hand:
//   g++ -std=c++20 -O2 -pthread -Isrc/models/mistral5 tests/mistral5_cold_unit.cpp -o cold_unit && ./cold_unit
#include "moe_cold.h"
#include "state_split.h"

#include <barrier>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <thread>
#include <type_traits>
#include <vector>

// the few CUDA names of moe_keep.cuh
#define DI inline
typedef unsigned long long u64;
typedef unsigned short bf16;
struct D3 { int x = 0; };
static thread_local D3 threadIdx;
static D3 blockDim;
static std::unique_ptr<std::barrier<>> bar;
static void __syncthreads() { bar->arrive_and_wait(); }
namespace m5 {
constexpr Shape S = shape_of(2);                          // the kernels that keep experts are those for two cards (Shape::swaps)
struct GemvP { const char* w; u64 estride; };
#include "kernels/moe_params.cuh"
#include "kernels/moe_keep.cuh"
}

using namespace m5;
static int bad = 0, runs = 0;
static void verdict(bool ok, const char* what) { runs++, bad += !ok; printf("%-6s %s\n", ok ? "ok" : "FAILED", what); }

// k_pf_plan (kernels/router_prefill.cuh) step by step for one thread: entries (token, k) -> units {expert, first row, rows}, their rows by unit, and every entry's row of the output
struct Plan { std::vector<int> ul, row, inv; int nu = 0; };
static Plan plan(const std::vector<int>& ids, int tok, int cold) {
    const int E = 512, n = (int)ids.size();
    std::vector<int> cnt(E), off(E), un(E);
    for (int e : ids) cnt[e]++;
    for (int t = 0, a = 0, b = 0; t < E; t++) off[t] = a += cnt[t], un[t] = b += (cnt[t] + tok - 1) / tok;
    const int units = un[E - 1], near = cold >= E ? units : cold > 0 ? un[cold - 1] : 0;
    Plan p;
    p.nu = units, p.ul.assign(3 * units, -1), p.row.assign(units * tok, -1), p.inv.assign(n, -1);
    for (int t = 0; t < E; t++) {
        const int c = cnt[t], o = off[t] - c, k = (c + tok - 1) / tok, u0 = un[t] - k;
        for (int i = 0; i < k; i++) { int* q = &p.ul[3 * unit_place(u0 + i, near, units)]; q[0] = t, q[1] = o + i * tok, q[2] = std::min(tok, c - i * tok); }
    }
    for (int t = 0; t < E; t++) un[t] -= (cnt[t] + tok - 1) / tok, off[t] -= cnt[t], cnt[t] = off[t];
    for (int i = 0; i < n; i++) {
        const int e = ids[i], s = off[e]++;
        p.inv[i] = s;
        const int j = s - cnt[e], k = unit_place(un[e] + j / tok, near, units) * tok + j % tok;
        if (p.row[k] != -1) p.nu = -1;                   // two entries in one place
        p.row[k] = i;
    }
    return p;
}

// `calls` steps of T threads on one layer; dup: experts of more than eight users stand twice
static bool keep(int T, int np, int hot, int most, int calls, bool dup, long long& hits, long long& misses) {
    KeepL k;
    memset(&k, 255, sizeof k);
    const KeepP p{&k, nullptr, hot, np};
    std::vector<int> v(3 * T), lt(KEEPS), od(KEEPS), in, content(np, -1), last(np, -1), who(np, -1);
    int n = 0;
    bool ok = true;
    std::mt19937 rng(T + np + most);
    blockDim.x = T, bar = std::make_unique<std::barrier<>>(T);
    auto thread = [&](int t) {
        threadIdx.x = t;
        for (int c = 0; c < calls; c++) {
            if (!t) {                                    // a text: some experts of the steps before, some new ones, sorted as UnionJ leaves them
                std::set<int> s;
                const int want = 1 + rng() % most;
                while ((int)s.size() < want) s.insert(!in.empty() && rng() % 3 ? in[rng() % in.size()] : rng() % 4 ? (int)(rng() % 512) : hot + (int)(rng() % (512 - hot)));
                in.assign(s.begin(), s.end());
                if (dup) for (size_t i = 0; i < in.size() && (int)in.size() < 3 * T; i += 2) if (rng() % 4 == 0) in.insert(in.begin() + i, in[i]);
                n = (int)in.size();
                std::copy(in.begin(), in.end(), v.begin());
            }
            bar->arrive_and_wait();
            keep_pick(p, v.data(), lt.data(), od.data(), n);
            if (!t) {                                    // the same by a plain list
                std::vector<int> want(in);
                std::vector<char> used(np, 0);
                for (int i = 0; i < n; i++) if (in[i] >= hot) for (int q = 0; q < np; q++) if (who[q] == in[i]) want[i] = 512 + q, used[q] = 1, hits++;
                const auto before = last;
                for (int q = 0; q < np; q++) if (used[q]) last[q] = c;
                for (int i = 0; i < n; i++) {
                    if (in[i] < hot || want[i] >= 512 || (i && in[i - 1] == in[i])) continue;
                    misses++;
                    int o = -1;
                    for (int q = 0; q < np; q++) if (!used[q] && (o < 0 || before[q] < before[o])) o = q;
                    if (o < 0) continue;
                    used[o] = 1, who[o] = in[i], last[o] = c, want[i] = in[i] | (o + 1) << 16;
                }
                for (int i = 0; i < n; i++) {
                    ok &= v[i] == want[i];
                    if (v[i] >= 512 && v[i] < 65536) ok &= content[v[i] - 512] == in[i];   // what the products read there is this expert
                }
                for (int i = 0; i < n; i++) if (v[i] >> 16) content[(v[i] >> 16) - 1] = v[i] & 0xffff;   // stored while the products of this step run
                for (int q = 0; q < np; q++) ok &= k.who[q] == who[q] && (who[q] < 0 || k.at[who[q]] == q);
                int m = 0;
                for (int e = 0; e < 512; e++) m += k.at[e] >= 0;
                for (int q = 0; q < np; q++) m -= who[q] >= 0;
                ok &= m == 0;
            }
            bar->arrive_and_wait();
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back(thread, t);
    for (auto& t : th) t.join();
    return ok;
}

int main() {
    long long hits = 0, misses = 0;
    verdict(keep(32, 17, 338, 10, 400, false, hits, misses) && hits > 100 && misses > 100, "kept experts, steps of one row: as a plain list of the last used, and the weights are the expert's");
    verdict(keep(32, 17, 338, 80, 200, true, hits, misses), "kept experts, steps of many rows: more experts than places, some twice in the list");
    verdict(keep(128, 4, 500, 300, 20, true, hits, misses), "kept experts, 128 threads, four places");
    {
        static char w[1];
        const GemvP g{w, 1000};
        verdict(w1_from(g, 7) == w + 7000 && w1_from(g, KEEP ? 7 | 3 << 16 : 7) == w + 7000 && w1_to(g, 7) == 0 && w1_to(g, 519) == 0 && (!KEEP || w1_to(g, 7 | 3 << 16) == 507000), "numbers for w1: read here, store there");
    }
    bool once = true, order = true, even = true;
    for (int n = 1; n <= 400; n++) for (int near = 0; near <= n; near += n < 40 ? 1 : 7) {
        std::vector<int> at(n, -1);
        for (int u = 0; u < n; u++) {
            const int i = unit_place(u, near, n);
            if (i < 0 || i >= n || at[i] != -1) { once = false; continue; }
            at[i] = u;
        }
        int a = -1, b = near - 1, c = 0;
        for (int i = 0; i < n && once; i++) {
            if (at[i] < near) order &= at[i] == ++a; else order &= at[i] == ++b, c++;
            even &= near == 0 || c == (int)((long long)(i + 1) * (n - near) / n);   // of the first i + 1 places the share that the units of host RAM have of all
        }
    }
    verdict(once, "every unit has a place of its own");
    verdict(order, "units of the same kind keep their order");
    verdict(even, "units of experts in host RAM stand at even distances");
    bool same = true;
    for (int n : {1, 7, 5632}) for (int u = 0; u < n; u++) same &= unit_place(u, n, n) == u && unit_place(u, 0, n) == u;
    verdict(same, "nothing in host RAM, or everything: the order of the experts");
    verdict(unit_place(5631, 3000, 5632) == 5631 && unit_place(2999, 3000, 5632) < 5631, "65,536 rows: no overflow");

    std::mt19937 rng(1);
    bool lists = true, rows = true, outs = true;
    for (int T : {1, 37, 604, 4096, 8192}) for (int tok : {64, 128}) for (int cold : {512, 341, 421, 1, 0}) {
        std::vector<int> ids(T * 10);
        for (int& e : ids) { const double u = rng() / 4294967296.; e = std::min(511, (int)(512 * u * u)); }   // the first ones more often, as in the heat order
        const Plan p = plan(ids, tok, cold), q = plan(ids, tok, 512);
        outs &= p.inv == q.inv;                          // where an entry's output lies does not depend on the order of the units
        lists &= p.nu > 0 && p.nu == q.nu;
        size_t seen = 0;
        for (int u = 0; u < p.nu; u++) {
            const int e = p.ul[3 * u], o = p.ul[3 * u + 1], c = p.ul[3 * u + 2];
            lists &= e >= 0 && c > 0 && c <= tok;
            for (int j = 0; j < tok; j++) {
                const int i = p.row[u * tok + j];
                if (j >= c) { rows &= i == -1; continue; }
                rows &= i >= 0 && ids[i] == e && p.inv[i] == o + j, seen++;   // the unit's row j is an entry of its expert, and its output goes to the row that the sums look for
            }
        }
        rows &= seen == ids.size();
    }
    verdict(lists, "lists: as many units as without the new order, all complete");
    verdict(rows, "lists: every entry once, in a unit of its expert, output where the sums look for it");
    verdict(outs, "lists: the output rows are the same in every order");

    for (int ng = 1; ng <= 4; ng++) {
    const int two = ng == 2;
    verdict(ahead_most(ng, 171, -1, true) == two * AHEAD_MOST && ahead_most(ng, 171, 0, true) == 0 && ahead_most(ng, 171, 40, true) == two * 40 && ahead_most(ng, 171, 500, true) == two * 171, "place: 80 experts by itself, none with 0, never more than there are");
    verdict(ahead_most(ng, 31, -1, true) == 0 && ahead_most(ng, 0, -1, true) == 0 && ahead_most(ng, 48, -1, true) == two * 48, "place: none for few experts in host RAM");
    verdict(ahead_most(ng, 171, -1, false) == 0 && ahead_most(ng, 171, 40, false) == two * 40, "place: without P2P only if it is asked for");
    }
    verdict(ahead_count(8192, 80, 25.5, 1) == 80 && ahead_count(604, 80, 25.5, 1) == 12 && ahead_count(1804, 80, 25.5, 1) == 40 && ahead_count(2, 80, 25.5, 1) == 0, "ahead: by the length of the chunk");
    verdict(ahead_count(4096, 80, 12.7, 1) == 44 && ahead_count(604, 80, 12.7, 1) == 0 && ahead_count(4096, 80, 25.5, 2) == 44, "ahead: fewer over a slower link and on a faster card");
    bool mono = true;
    for (int T = 1; T < 9000; T += 13) mono &= ahead_count(T, 80, 25.5, 1) <= ahead_count(T + 13, 80, 25.5, 1) && ahead_count(T, 80, 25.5, 1) <= 80 && ahead_count(T, 0, 25.5, 1) == 0;
    verdict(mono, "ahead: never fewer for more tokens, never more than the place holds");
    printf("%d of %d ok\n", runs - bad, runs);
    return bad != 0;
}
