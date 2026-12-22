#include <fstream>
#include <cmath>
// m5_cli: load NemoChonk-Flash, prefill a token list, greedy-decode, print ids and timings.
#include "engine.h"
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
static uint16_t f2h(float f) {  // IEEE half, round to nearest even (no NaN inputs here)
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(s | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(s | h);
}
static void write_logits(FILE* f, const float* L) {
    static std::vector<uint16_t> h(262144);
    for (int i = 0; i < 262144; i++) h[i] = f2h(L[i]);
    fwrite(h.data(), 2, h.size(), f);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    m5::Config c;
    c.model_dir = argc > 1 ? argv[1] : "/models/NemoChonk-Flash-422B-A24B-Preview";
    std::vector<int> toks;
    int gen = 32;
    const char* dump = nullptr;
    const char* lout = nullptr;  // --logits-out: FP16 logits of every step (prefill last row, then each decode step)
    std::vector<int> teach;      // --teacher: feed these tokens instead of greedy ones
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--tokens") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) toks.push_back(atoi(t.c_str())); }
        else if (a == "--tokens-file") {  // comma-separated token ids in a file (prompts too long for one argument)
            std::ifstream tf(nx());
            std::string t;
            while (std::getline(tf, t, ',')) if (!t.empty()) toks.push_back(atoi(t.c_str()));
        }
        else if (a == "--gen") gen = atoi(nx().c_str());
        else if (a == "--dump") dump = argv[++i];
        else if (a == "--logits-out") lout = argv[++i];
        else if (a == "--teacher") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) teach.push_back(atoi(t.c_str())); }
        else if (a == "--ctx") c.max_ctx = atoi(nx().c_str());
        else if (a == "--chunk") c.max_chunk = atoi(nx().c_str());
        else if (a == "--threads" || a == "--cpu-threads") c.cpu_threads = atoi(nx().c_str());
        else if (a == "--gpus") c.ngpu = atoi(nx().c_str());
        else if (a == "--devices") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) c.devices.push_back(atoi(t.c_str())); }
        else if (a == "--cpu-lane") { std::string v = nx(); c.cpu_lane = (v == "auto") ? -1 : (atoi(v.c_str()) != 0 ? 1 : 0); }
        else if (a == "--no-cpu-lane") c.cpu_lane = 0;
        else if (a == "--kv-ram") c.kv_ram = nx();
    }
    if (const char* v = getenv("M5_LANE_CORES")) { std::stringstream ss(v); std::string t; while (std::getline(ss, t, ',')) { auto d = t.find('-'); if (d == std::string::npos) c.cpu_cores.push_back(atoi(t.c_str())); else for (int x = atoi(t.substr(0, d).c_str()); x <= atoi(t.substr(d + 1).c_str()); x++) c.cpu_cores.push_back(x); } }
    if (toks.empty()) { fprintf(stderr, "need --tokens\n"); return 1; }
    m5::Engine* e = m5::create(c);
    if (dump) m5::set_dump(e, dump);
    if (getenv("M5_BENCH")) m5::bench(e);
    const bool prof_pf = getenv("M5_PROF_PREFILL") != nullptr;
    if (prof_pf) m5::prof_enable(true);
    double t0 = now();
    int nxt = m5::forward(e, toks.data(), (int)toks.size(), nullptr);
    double t1 = now();
    printf("prefill %zu tok in %.3fs (%.1f tok/s), first %d\n", toks.size(), t1 - t0, toks.size() / (t1 - t0), nxt);
    if (prof_pf) { printf("PREFILL PROFILE:\n%s", m5::prof_report().c_str()); m5::prof_enable(false); }
    fflush(stdout);
    {
        const float* L = m5::last_logits(e);
        std::vector<int> ix(262144);
        for (int i = 0; i < 262144; i++) ix[i] = i;
        std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int a, int b) { return L[a] > L[b]; });
        printf("top5:");
        for (int i = 0; i < 5; i++) printf(" %d:%.4f", ix[i], L[ix[i]]);
        printf("\n");
    }
    std::vector<int> out{nxt};
    FILE* lf = lout ? fopen(lout, "wb") : nullptr;
    if (lf) { m5::set_copy_logits(e, true); write_logits(lf, m5::last_logits(e)); }
    double t2 = now();
    if (!teach.empty()) {  // teacher forcing: logits after each given token
        out.clear();
        for (int t : teach) {
            nxt = m5::forward(e, &t, 1, nullptr);
            out.push_back(nxt);
            if (lf) write_logits(lf, m5::last_logits(e));
        }
    } else {
        for (int i = 1; i < gen && nxt != 2; i++) {
            nxt = m5::forward(e, &nxt, 1, nullptr);
            out.push_back(nxt);
            if (lf) write_logits(lf, m5::last_logits(e));
        }
    }
    if (lf) { fclose(lf); m5::set_copy_logits(e, false); }
    double t3 = now();
    printf("decode %zu tok in %.3fs (%.2f tok/s)\nids:", out.size() - 1, t3 - t2, (out.size() - 1) / (t3 - t2));
    for (int x : out) printf(" %d", x);
    printf("\n");
    fflush(stdout);
    if (getenv("M5_BENCH2")) m5::bench2(e);
    if (const char* sw = getenv("M5_COOP_SWEEP")) {
        std::stringstream ss(sw); std::string t;
        while (std::getline(ss, t, ',')) {
            m5::set_coop(e, atoi(t.c_str()));
            for (int i = 0; i < 4; i++) nxt = m5::forward(e, &nxt, 1, nullptr);  // capture
            double a = now();
            for (int i = 0; i < 60; i++) nxt = m5::forward(e, &nxt, 1, nullptr);
            double b = now();
            printf("coop %s: decode 60 tok in %.3fs (%.2f tok/s)\n", t.c_str(), b - a, 60 / (b - a));
            fflush(stdout);
        }
    }
    if (getenv("M5_PROF")) {
        m5::set_graph_enabled(e, false);
        m5::prof_enable(true);
        double a = now();
        for (int i = 0; i < 30; i++) nxt = m5::forward(e, &nxt, 1, nullptr);
        double b = now();
        printf("profiled eager decode: 30 tok in %.3fs (%.2f tok/s)\n%s", b - a, 30 / (b - a), m5::prof_report().c_str());
        m5::prof_enable(false);
        m5::set_graph_enabled(e, true);
    }
    if (getenv("M5_CLI_SKIPTEST")) {
        m5::set_cpu_skip(e, true);
        double a = now();
        for (int i = 0; i < gen; i++) nxt = m5::forward(e, &nxt, 1, nullptr);
        double b = now();
        printf("decode with CPU lane skipped: %d tok in %.3fs (%.2f tok/s)\n", gen, b - a, gen / (b - a));
        m5::set_cpu_skip(e, false);
    }
    printf("stats %s\n", m5::stats(e).c_str());
    if (getenv("M5_CLI_RESTORETEST") && out.size() > 40) {
        // snapshot after the prompt, the greedy tokens again (the rings move on by n1), restore (rewind by n1), the same
        // tokens once more: every position must give the first pass's logits up to expert-residency noise
        m5::set_copy_logits(e, true);
        m5::reset(e);
        m5::forward(e, toks.data(), (int)toks.size(), nullptr);
        m5::snapshot(e, 0);
        const int n1 = std::min<int>((int)out.size() - 1, 300);
        auto lz = [&](const float* x) {
            float m = x[0];
            for (int i = 1; i < 262144; i++) m = std::max(m, x[i]);
            double z = 0;
            for (int i = 0; i < 262144; i++) z += std::exp((double)x[i] - m);
            return m + (float)std::log(z);
        };
        std::vector<std::vector<std::pair<int, float>>> ref(n1);
        for (int i = 0; i < n1; i++) {
            m5::forward(e, &out[i], 1, nullptr);
            const float* x = m5::last_logits(e);
            const float z = lz(x);
            std::vector<int> id(262144);
            for (int k = 0; k < 262144; k++) id[k] = k;
            std::partial_sort(id.begin(), id.begin() + 20, id.end(), [&](int a, int b) { return x[a] > x[b]; });
            for (int k = 0; k < 20; k++) ref[i].push_back({id[k], x[id[k]] - z});
        }
        const bool ok = m5::restore(e, 0);
        int agree = 0;
        double dsum = 0, dmax = 0;
        long dn = 0;
        for (int i = 0; i < n1; i++) {
            const int am = m5::forward(e, &out[i], 1, nullptr);
            const float* x = m5::last_logits(e);
            const float z = lz(x);
            agree += am == ref[i][0].first;
            for (auto& p : ref[i]) {
                const double dd = std::fabs((double)(x[p.first] - z) - p.second);
                dsum += dd;
                dmax = std::max(dmax, dd);
                dn++;
            }
        }
        printf("restore test (%s): %d positions after a rewind of %d at position %d: argmax agree %d/%d, |d logprob| over the first pass's top-20: mean %.4f max %.4f\n",
               ok ? "restored" : "RESTORE FAILED", n1, n1, (int)toks.size(), agree, n1, dsum / std::max(dn, 1L), dmax);
        fflush(stdout);
    }
    if (getenv("M5_CLI_VERIFYTEST") && out.size() > 12) {  // verify rows against the greedy path: all accepted, then 2 of 4 accepted
        for (int keep : {4, 2}) {
            m5::reset(e);
            m5::forward(e, toks.data(), (int)toks.size(), nullptr);
            int agree = 0, total = 0;
            double a = now();
            int steps = 0;
            for (size_t i = 0; i + 4 < out.size(); i += keep, steps++) {
                int am[4];
                m5::forward_rows(e, &out[i], 4, am);
                for (int j = 0; j < keep; j++) { total++; agree += am[j] == out[i + j + 1]; }
                if (keep < 4) m5::accept(e, keep - 1);
            }
            double b = now();
            printf("verify T=4 keep %d: %d/%d argmax agree with the greedy path, %d steps in %.3fs (%.2f ms/step)\n", keep, agree, total, steps, b - a,
                   1e3 * (b - a) / std::max(steps, 1));
        }
    }
    if (const char* mp = getenv("M5_CLI_MTPDUMP"); mp && m5::has_mtp(e)) {
        // teacher-forced drafter over prompt + greedy output: hidden rows h_0..h_{N-2}, drafter logits of slots n-1..N-2
        std::vector<int> S(toks);
        for (int x : out) S.push_back(x);
        const int n = (int)toks.size(), N = std::min((int)S.size(), n + 64);
        FILE* f = fopen(mp, "wb");
        const int hdr[2] = {n, N};
        fwrite(hdr, 4, 2, f);
        fwrite(S.data(), 4, N, f);
        std::vector<uint16_t> hid((size_t)N * 5632);
        std::vector<float> lg((size_t)(N - n) * 262144);
        m5::reset(e);
        m5::set_mtp_prefill(e, true);
        m5::forward(e, S.data(), n, nullptr);
        m5::set_mtp_prefill(e, false);
        m5::copy_hidden(e, 0, n, hid.data());
        m5::mtp_forward(e, &S[n], 1, n - 1, n - 1);
        memcpy(lg.data(), m5::mtp_logits(e), 262144 * 4);
        for (int p = n; p <= N - 2; p++) {
            m5::forward(e, &S[p], 1, nullptr);
            m5::copy_hidden(e, 0, 1, hid.data() + (size_t)p * 5632);
            m5::mtp_forward(e, &S[p + 1], 1, p, 0);
            memcpy(lg.data() + (size_t)(p - n + 1) * 262144, m5::mtp_logits(e), 262144 * 4);
        }
        fwrite(hid.data(), 2, (size_t)(N - 1) * 5632, f);
        fwrite(lg.data(), 4, (size_t)(N - n) * 262144, f);
        fclose(f);
        int hit = 0;
        for (int p = n - 1; p <= N - 3; p++) {
            const float* L = lg.data() + (size_t)(p - n + 1) * 262144;
            int b = 0;
            for (int i = 1; i < 262144; i++) if (L[i] > L[b]) b = i;
            hit += b == S[p + 2];
        }
        printf("mtp dump %s: n=%d N=%d, teacher-forced drafter top-1 = next greedy token at %d/%d slots\n", mp, n, N, hit, N - 1 - n);
        fflush(stdout);
    }
    if (const char* wa = getenv("M5_CLI_MTPACC"); wa && m5::has_mtp(e)) {
        // slot p = (token p+1, main hidden p) predicts token p+2; chained drafts d2/d3 from the drafter's own output (their
        // KV slots are rewritten by the next teacher-forced slot before anything reads them)
        const int win = std::max(8, atoi(wa));
        std::vector<int> S(toks);
        for (int x : out) S.push_back(x);
        const int n = (int)toks.size(), N = (int)S.size();
        m5::reset(e);
        m5::set_mtp_prefill(e, true);
        m5::forward(e, S.data(), n, nullptr);
        m5::set_mtp_prefill(e, false);
        std::vector<int> h1(N, -1), h2(N, -1), h3(N, -1);  // per slot: d1 hit, d2 hit given d1, d3 hit given d1,d2 (-1 = n/a)
        for (int p = n - 1; p + 2 < N; p++) {
            if (p >= n) m5::forward(e, &S[p], 1, nullptr);
            int d1 = m5::mtp_forward(e, &S[p + 1], 1, p, p >= n ? 0 : m5::last_rows(e) - 1);
            h1[p] = d1 == S[p + 2];
            if (h1[p] && p + 3 < N) {
                int d2 = m5::mtp_forward(e, &d1, 1, p + 1, -1);
                h2[p] = d2 == S[p + 3];
                if (h2[p] && p + 4 < N) { int d3 = m5::mtp_forward(e, &d2, 1, p + 2, -1); h3[p] = d3 == S[p + 4]; }
            }
        }
        long t1 = 0, a1 = 0, t2 = 0, a2 = 0, t3 = 0, a3 = 0;
        printf("mtp teacher-forced accuracy per window of %d slots (slot = position of the main hidden):\n", win);
        for (int w0 = n - 1; w0 + 2 < N; w0 += win) {
            int c1 = 0, k1 = 0, c2 = 0, k2 = 0, c3 = 0, k3 = 0;
            for (int p = w0; p < w0 + win && p + 2 < N; p++) {
                if (h1[p] >= 0) { k1++; c1 += h1[p]; }
                if (h2[p] >= 0) { k2++; c2 += h2[p]; }
                if (h3[p] >= 0) { k3++; c3 += h3[p]; }
            }
            printf("  slots %4d-%4d: d1 %d/%d (%.0f%%)  d2|d1 %d/%d  d3|d2 %d/%d\n", w0, std::min(w0 + win, N - 2) - 1, c1, k1, 100.0 * c1 / std::max(k1, 1), c2, k2, c3, k3);
            t1 += k1; a1 += c1; t2 += k2; a2 += c2; t3 += k3; a3 += c3;
        }
        printf("mtp teacher-forced total: d1 %ld/%ld (%.1f%%), d2|d1 %ld/%ld (%.1f%%), d3|d2 %ld/%ld (%.1f%%)\n", a1, t1, 100.0 * a1 / std::max(t1, 1L), a2, t2,
               100.0 * a2 / std::max(t2, 1L), a3, t3, 100.0 * a3 / std::max(t3, 1L));
        fflush(stdout);
    }
    if (getenv("M5_PROF_ROWS") && out.size() > 200) {
        // per call kind: graph-mode wall time, lane experts and lane busy time per call; then the eager per-section profile
        auto lane = [&](double& ex, double& busy) {
            const std::string s = m5::stats(e);
            const char* p = strstr(s.c_str(), "\"lane_experts\":");
            const char* q = strstr(s.c_str(), "\"lane_busy_s\":");
            ex = p ? atof(p + 15) : 0;
            busy = q ? atof(q + 14) : 0;
        };
        const bool nsys = getenv("M5_NSYS") != nullptr;  // nsys --capture-range=cudaProfilerApi: graph-mode loops only, NVTX range per kind
        char rn[48];
        for (int eager = 0; eager < 2; eager++) {
            if (eager) { m5::set_graph_enabled(e, false); m5::prof_enable(true); }
            for (int T : {1, 2, 4}) {
                m5::reset(e);
                m5::set_mtp_prefill(e, true);
                m5::forward(e, toks.data(), (int)toks.size(), nullptr);
                m5::set_mtp_prefill(e, false);
                size_t i = 0;
                const int steps = eager ? 24 : 40;
                for (int w = 0; w < 3; w++, i += T) { int am[4]; if (T == 1) m5::forward(e, &out[i], 1, nullptr); else m5::forward_rows(e, &out[i], T, am); }
                if (eager) m5::prof_enable(true);
                double ex0, b0, ex1, b1;
                lane(ex0, b0);
                if (nsys && !eager) { if (T == 1) cudaProfilerStart(); snprintf(rn, sizeof rn, "main T=%d x%d", T, steps); nvtxRangePushA(rn); }
                double a = now();
                for (int s = 0; s < steps; s++, i += T) { int am[4]; if (T == 1) m5::forward(e, &out[i], 1, nullptr); else m5::forward_rows(e, &out[i], T, am); }
                double b = now();
                if (nsys && !eager) nvtxRangePop();
                lane(ex1, b1);
                printf("%s main T=%d: %.2f ms/call, lane %.2f experts/call (%.2f per MoE layer), lane busy %.2f ms/call\n", eager ? "eager" : "graph", T,
                       1e3 * (b - a) / steps, (ex1 - ex0) / steps, (ex1 - ex0) / steps / 37.0, 1e3 * (b1 - b0) / steps);
                if (eager) { printf("%s", m5::prof_report().c_str()); m5::prof_enable(true); }
                // drafter passes at this position: T rows of catch-up from the main hidden rows, then single-row drafts
                const int pos = m5::position(e);
                int x = out[i];
                lane(ex0, b0);
                if (nsys && !eager) { snprintf(rn, sizeof rn, "drafter catch-up T=%d x%d", T, steps); nvtxRangePushA(rn); }
                a = now();
                for (int s = 0; s < steps; s++) m5::mtp_forward(e, &out[i], T, pos - T, 0);
                b = now();
                if (nsys && !eager) nvtxRangePop();
                lane(ex1, b1);
                printf("%s drafter catch-up T=%d: %.2f ms/call, lane %.2f experts/call, busy %.2f ms/call\n", eager ? "eager" : "graph", T, 1e3 * (b - a) / steps,
                       (ex1 - ex0) / steps, 1e3 * (b1 - b0) / steps);
                if (eager) { printf("%s", m5::prof_report().c_str()); m5::prof_enable(true); }
                if (T == 1) {
                    lane(ex0, b0);
                    if (nsys && !eager) { snprintf(rn, sizeof rn, "drafter chained x%d", steps); nvtxRangePushA(rn); }
                    a = now();
                    for (int s = 0; s < steps; s++) x = m5::mtp_forward(e, &x, 1, pos + s, -1);
                    b = now();
                    if (nsys && !eager) nvtxRangePop();
                    lane(ex1, b1);
                    printf("%s drafter chained step: %.2f ms/call, lane %.2f experts/call, busy %.2f ms/call\n", eager ? "eager" : "graph", 1e3 * (b - a) / steps,
                           (ex1 - ex0) / steps, 1e3 * (b1 - b0) / steps);
                    if (eager) { printf("%s", m5::prof_report().c_str()); m5::prof_enable(true); }
                }
                fflush(stdout);
            }
            if (nsys && !eager) cudaProfilerStop();
            if (eager) { m5::prof_enable(false); m5::set_graph_enabled(e, true); }
        }
    }
    std::vector<std::pair<int, float>> specs;  // M5_CLI_SPEC=k[:tau],...: speculative decode via spec_begin/spec_step; k = 0: plain greedy (warm cache)
    if (const char* sv = getenv("M5_CLI_SPEC")) {
        std::stringstream ss(sv);
        std::string x;
        while (std::getline(ss, x, ',')) {
            if (x.empty()) continue;
            const auto p = x.find(':');
            specs.push_back({atoi(x.substr(0, p).c_str()), p == std::string::npos ? 0.f : (float)atof(x.substr(p + 1).c_str())});
        }
    }
    const float stemp = getenv("M5_SPEC_TEMP") ? (float)atof(getenv("M5_SPEC_TEMP")) : 0.f;
    std::vector<std::vector<int>> prompts{toks};
    if (const char* pf = getenv("M5_CLI_PROMPTS")) {
        prompts.clear();
        FILE* f = fopen(pf, "r");
        char line[1 << 16];
        while (f && fgets(line, sizeof line, f)) {
            std::vector<int> v;
            std::stringstream ss(line);
            std::string x;
            while (std::getline(ss, x, ',')) if (!x.empty() && x != "\n") v.push_back(atoi(x.c_str()));
            if (!v.empty()) prompts.push_back(v);
        }
        if (f) fclose(f);
    }
    auto stv = [&](const char* key) {
        const std::string s = m5::stats(e);
        const char* p = strstr(s.c_str(), key);
        return p ? atof(p + strlen(key)) : 0.0;
    };
    // Optional single-load multi-config live-reload sweep:
    // M5_CLI_SWEEP_CFG="label1:KEY=VAL,KEY2=VAL2;label2:KEY=VAL"
    std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>> cfgs;
    if (const char* scfg = getenv("M5_CLI_SWEEP_CFG"); scfg && *scfg) {
        std::stringstream ss(scfg);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (item.empty()) continue;
            auto col = item.find(':');
            std::string name = col == std::string::npos ? item : item.substr(0, col);
            std::string kvs = col == std::string::npos ? "" : item.substr(col + 1);
            std::vector<std::pair<std::string, std::string>> pairs;
            std::stringstream s2(kvs);
            std::string kv;
            while (std::getline(s2, kv, ',')) {
                auto eq = kv.find('=');
                if (eq != std::string::npos) pairs.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            }
            cfgs.emplace_back(name, pairs);
        }
    } else {
        cfgs.emplace_back("default", std::vector<std::pair<std::string, std::string>>{});
    }
    for (const auto& cfg_item : cfgs) {
      float cfg_temp = stemp;
      float cfg_topp = getenv("M5_SPEC_TOPP") ? (float)atof(getenv("M5_SPEC_TOPP")) : 1.0f;
      if (!cfg_item.second.empty()) {
          for (const auto& kv : cfg_item.second) {
              if (kv.first == "M5_SPEC_TEMP") cfg_temp = (float)atof(kv.second.c_str());
              else if (kv.first == "M5_SPEC_TOPP") cfg_topp = (float)atof(kv.second.c_str());
              else m5::set_knob(e, kv.first.c_str(), kv.second.c_str());
          }
      }
      if (cfgs.size() > 1) {
          printf("=== CONFIG %s ===\n", cfg_item.first.c_str());
          fflush(stdout);
          if (FILE* p = popen("nvidia-smi --query-gpu=index,temperature.gpu,clocks.gr --format=csv,noheader", "r")) {
              char tb[128];
              printf("  GPU thermals:");
              while (fgets(tb, sizeof tb, p)) {
                  tb[strcspn(tb, "\r\n")] = 0;
                  printf(" [%s]", tb);
              }
              printf("\n");
              pclose(p);
          }
      }
      for (auto [nk, tau] : specs) {
      double tot_tok = 0, tot_s = 0;
      for (size_t pi = 0; pi < prompts.size(); pi++) {
        const std::vector<int>& toks = prompts[pi];
        if (nk <= 0) {
            m5::reset(e);
            double a = now();
            int x = m5::forward(e, toks.data(), (int)toks.size(), nullptr);
            double b = now();
            std::vector<int> o2{x};
            const double lb0 = stv("\"lane_busy_s\":"), le0 = stv("\"lane_experts\":"), rb0 = stv("\"rebalance_s\":");
            for (int i = 1; i < gen && x != 2; i++) { x = m5::forward(e, &x, 1, nullptr); o2.push_back(x); }
            double c2 = now();
            const double nt = std::max<double>(1, o2.size() - 1);
            size_t same = 0;
            for (size_t i = 0; i < o2.size() && i < out.size(); i++) same += o2[i] == out[i];
            printf("  prompt %zu plain greedy: prefill %.3fs, decode %zu tok in %.3fs (%.2f tok/s); per token: lane %.2f ms busy (%.1f experts), rebalance %.2f ms\n", pi, b - a,
                   o2.size() - 1, c2 - b, (o2.size() - 1) / (c2 - b), 1e3 * (stv("\"lane_busy_s\":") - lb0) / nt, (stv("\"lane_experts\":") - le0) / nt,
                   1e3 * (stv("\"rebalance_s\":") - rb0) / nt);
            fflush(stdout);
            tot_tok += o2.size() - 1;
            tot_s += c2 - b;
            continue;
        }
        if (!m5::has_mtp(e)) { printf("no MTP drafter loaded\n"); break; }
        m5::reset(e);
        m5::set_mtp_prefill(e, true);
        double a0 = now();
        m5::forward(e, toks.data(), (int)toks.size(), nullptr);
        double a1 = now();
        m5::set_mtp_prefill(e, false);
        m5::SpecCfg sc;
        sc.kmax = nk;
        sc.tau = tau;
        sc.temperature = cfg_temp;
        sc.top_p = cfg_topp;
        sc.min_p = 0.005f;
        sc.seed = 1234;
        const double lb0 = stv("\"lane_busy_s\":"), le0 = stv("\"lane_experts\":"), rb0 = stv("\"rebalance_s\":");
        std::vector<int> so{m5::spec_begin(e, sc)};
        int buf[8];
        while ((int)so.size() < gen && so.back() != 2) {
            const int n = m5::spec_step(e, buf);
            if (n <= 0) break;
            for (int i = 0; i < n && (int)so.size() < gen; i++) { so.push_back(buf[i]); if (buf[i] == 2) break; }
        }
        double a2 = now();
        long long st[3];
        m5::spec_stats(e, st, st + 1, st + 2);
        size_t pre = 0;
        while (pre < so.size() && pre < out.size() && so[pre] == out[pre]) pre++;
        printf("  prompt %zu spec k=%d tau=%.2f temp=%.2f: prefill(+drafter) %.3fs, decode %zu tok in %.3fs (%.2f tok/s); %lld steps, %.3f tok/step, %.2f drafts/step, "
               "%.1f%% of drafts accepted\n",
               pi, nk, tau, cfg_temp, a1 - a0, so.size() - 1, a2 - a1, (so.size() - 1) / (a2 - a1), st[0], (double)(so.size() - 1) / std::max(st[0], 1LL),
               (double)st[1] / std::max(st[0], 1LL), 100.0 * st[2] / std::max(st[1], 1LL));
        {
            double t[6];
            m5::spec_times(e, t);
            const double ns = std::max(st[0], 1LL);
            printf("    per step: verify forward %.2f ms, host accept %.2f, accept() %.2f, drafter passes %.2f, drafter host %.2f (spec_begin %.1f ms); "
                   "lane %.2f ms busy (%.1f experts), rebalance %.2f ms; unaccounted %.2f ms\n",
                   1e3 * t[0] / ns, 1e3 * t[1] / ns, 1e3 * t[2] / ns, 1e3 * t[3] / ns, 1e3 * t[4] / ns, 1e3 * t[5], 1e3 * (stv("\"lane_busy_s\":") - lb0) / ns,
                   (stv("\"lane_experts\":") - le0) / ns, 1e3 * (stv("\"rebalance_s\":") - rb0) / ns,
                   1e3 * ((a2 - a1) - t[0] - t[1] - t[2] - t[3] - t[4] - t[5]) / ns);
        }
        fflush(stdout);
        (void)pre;
        tot_tok += so.size() - 1;
        tot_s += a2 - a1;
      }
      printf("SWEEP [%s] k=%d tau=%.2f temp=%.2f: %d prompts, %.0f tokens in %.3fs = %.2f tok/s | %s\n", cfg_item.first.c_str(), nk, tau, cfg_temp, (int)prompts.size(), tot_tok, tot_s, tot_tok / tot_s, m5::stats(e).c_str());
      fflush(stdout);
      }
    }
    if (const char* after = getenv("M5_CLI_AFTER")) {  // new conversation after the first: reset, prefill these ids, 50 greedy tokens
        std::vector<int> t2;
        std::stringstream ss(after); std::string t;
        while (std::getline(ss, t, ',')) t2.push_back(atoi(t.c_str()));
        m5::reset(e);
        printf("after reset: %s\n", m5::stats(e).c_str());
        double a = now();
        int x = m5::forward(e, t2.data(), (int)t2.size(), nullptr);
        double b = now();
        std::vector<int> o2{x};
        for (int i = 1; i < 50 && x != 2; i++) { x = m5::forward(e, &x, 1, nullptr); o2.push_back(x); }
        double c2 = now();
        printf("second prompt %zu tok prefill %.3fs, decode %zu tok %.2f tok/s\nids2:", t2.size(), b - a, o2.size() - 1, (o2.size() - 1) / (c2 - b));
        for (int v : o2) printf(" %d", v);
        printf("\nstats %s\n", m5::stats(e).c_str());
    }
    fflush(stdout);
    m5::destroy(e);
    _exit(0);
}
