// Mistral 5 Nano: P2P or host memory for the prompts (src/models/mistral5/exchange_rule.h, qengine #188, #191). No card.
//   g++ -std=c++20 -Isrc tests/mistral5_links_unit.cpp && ./a.out
//   -DRULE_262: with the rule of 2.6.2 instead, which has to fail on box A; -DRULE_LOADS: "a kernel loads slowly from a peer", which has to fail on box B
// The cases are machines with their common probe and their prompt speeds both ways. The rates of the new measurement (GB/s into a card while all pull from all) are not known from them yet; what they would
// have to be follows from the speeds: time per token = c + bytes per token and card / rate. c, the compute that no exchange hides, is not known either, so every c from 0 to the one at which the faster way
// runs at the full link is tried: the rule has to be right for all of them. The first start of a build with the measurement prints the real rates.
#include "models/mistral5/exchange_rule.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

static int fails = 0, runs = 0;
static void expect(bool ok, const char* what) { runs++, fails += !ok; printf("%s: %s\n", ok ? "ok" : "FAIL", what); }

struct Speed { const char* prompt; double p2p, host; };      // tokens/s
struct Machine {
    const char* name;
    double store, load, copy, staged;                        // common probe, GB/s, one pair of cards at a time: SM stores, SM loads of the receiver, copy engine (stream of the source: a write), through host
                                                             // memory (one hop after the other: half the link)
    double kb;                                               // into a card per prompt token, fast mode
    bool want;                                               // P2P?
    std::vector<Speed> v;
};
static const Machine M[] = {
    {"box A, 4 x RTX 3090, Gen4 x16 (#188)", 26.1, 4.5, 26.2, 13.1, 691, false, {{"1K", 4066.6, 9397.1}, {"16K", 4538.2, 12179.1}, {"128K", 3864.4, 11110.1}, {"links check, 40,960", 4119, 11215}}},
    {"box B, 4 x RTX 3080 20 GB, Gen4 x8 and Gen3 x16 (#191)", 13.1, 4.6, 13.1, 6.6, 691, true, {{"links check, 40,960", 8045, 7801}}},
    {"4 x RTX 5080 behind one switch (#190)", 26.3, 26.4, 28.6, 13.8, 691, true, {{"links check, 40,960", 26677, 9312}}},
    {"3 x RTX 3090, ours", 26.2, 26.6, 26.3, 13.2, 615, true, {{"10.6K", 21900, 17400}}},
    {"2 x RTX 3090, ours", 26.2, 26.6, 26.3, 13.2, 462, true, {{"10.6K", 9400, 9300}}},
};
static bool rule_262(const Machine& m) { return !(std::max(m.store, m.copy) < 0.5 * m.staged); }   // comm_select_path, staged = false (kernels/comm_probe.cuh)
static bool rule_loads(const Machine& m) { return m.load >= 0.5 * m.copy; }
static bool rule(const Machine& m, const m5::LinkRate& r) {
#if defined(RULE_262)
    return (void)r, rule_262(m);
#elif defined(RULE_LOADS)
    return (void)r, rule_loads(m);
#else
    return (void)m, m5::prompts_by_p2p(r);
#endif
}

int main() {
    char b[256];
    for (const Machine& m : M) for (const Speed& s : m.v) {
        const double a = 1e6 / s.p2p, h = 1e6 / s.host, link = 2 * m.staged, cmax = std::min(a, h) - m.kb / link;   // us per token; KB / us = GB/s
        bool ok = cmax > 0;
        m5::LinkRate lo, hi;
        for (int i = 0; i <= 100; i++) {
            const double c = cmax * i / 100;
            const m5::LinkRate r{m.kb / (a - c), m.kb / (h - c)};
            ok &= rule(m, r) == m.want;
            (i ? hi : lo) = r;
        }
        snprintf(b, sizeof b, "%s, %s: %s (%.0f by P2P, %.0f tok/s through host memory; P2P %.1f to %.1f, host memory %.1f to %.1f GB/s)", m.name, s.prompt, m.want ? "P2P" : "host memory", s.p2p, s.host, lo.p2p, hi.p2p,
                 lo.host, hi.host);
        expect(ok, b);
        expect((m.want ? s.p2p : s.host) >= 0.95 * std::max(s.p2p, s.host), "  and that is the faster way there");
    }
    expect(rule_262(M[0]), "2.6.2 took P2P on box A: the case is the reported one");
    expect(!rule_loads(M[0]) && !rule_loads(M[1]), "the loads of a kernel do not tell box A from box B");
    // the margin
    expect(m5::prompts_by_p2p({20, 20 * 1.14}) && !m5::prompts_by_p2p({20, 20 * 1.16}), "host memory has to be 15 % faster");
    expect(m5::prompts_by_p2p({20, 20}), "equal: P2P");
    expect(!m5::prompts_by_p2p({0, 0.5}), "words that arrive wrong by P2P: host memory, however slow");
    // a short turn (review of 9bd5bef69, M1): 3 x Gen4 x16 with peer copies at 12 GB/s. Host memory wins a full lane, 17.3, and loses a turn of 600 tokens, 8.1
    expect(m5::prompts_by_p2p({12, 17.3, 12, 8.1}), "host memory faster for a full lane, slower for a short turn: P2P");
    expect(!m5::prompts_by_p2p({4, 13, 4, 7.2}), "faster for both, box A: host memory");
    expect(!m5::prompts_by_p2p({0, 13, 9, 7.2}), "wrong words: host memory, whatever a short turn takes");
    // record of the start-up cache
    m5::LinkRate r;
    expect(m5::links_parse(m5::links_record({3.4, 12.1}), r) && std::fabs(r.p2p - 3.4) < 1e-6 && std::fabs(r.host - 12.1) < 1e-6, "record: written and read");
    expect(m5::links_parse(m5::links_record({12, 17.3, 11, 8.1}), r) && std::fabs(r.p2p_s - 11) < 1e-6 && std::fabs(r.host_s - 8.1) < 1e-6, "record: the short turn too");
    expect(!m5::links_parse(m5::links_record({0, 12.1}), r), "record: P2P that brought wrong words is tried again at the next start");
    r = {1, 2};
    bool bad = false;
    for (const char* s : {"", "3.4", "x y", "3.4 0", "-1 12", "nan 12", "3.4 inf", "3.4 12", "3.4 12 1", "3.4 12 -1 2", "3.4 12 1 nan"}) bad |= m5::links_parse({{"gbs", s}}, r);
    bad |= m5::links_parse({}, r) || m5::links_parse({{"bw0_1", "13.1 4.2 13.1 6.5 24 2.8 1 24 24 2 3 1 1"}, {"tax_runs", "4"}}, r);
    expect(!bad && r.p2p == 1 && r.host == 2, "record: damaged ones and one of the common probe are not taken");
    // key: every part counts
    const std::vector<unsigned long long> v{6488064, 6291456};
    const std::string k = m5::links_key("cards A", v, 2 << 20, 4);
    expect(k == m5::links_key("cards A", v, 2 << 20, 4), "key: the same for the same machine and sizes");
    expect(k != m5::links_key("cards B", v, 2 << 20, 4) && k != m5::links_key("cards A", {6488064}, 2 << 20, 4) && k != m5::links_key("cards A", {6291456, 6488064}, 2 << 20, 4) &&
           k != m5::links_key("cards A", v, 1 << 20, 4) && k != m5::links_key("cards A", v, 2 << 20, 8) && k != m5::links_key("cards A", v, 2 << 20, 4, {950272}), "key: another one for other cards, copies, pieces");
    expect(k.find("prompt links " + std::to_string(m5::LINKS_FORM) + " ") != std::string::npos && k.find('\n') == std::string::npos, "key: holds the form of the measurement, one line");
    printf("mistral5_links_unit: %d of %d ok\n", runs - fails, runs);
    return fails != 0;
}
