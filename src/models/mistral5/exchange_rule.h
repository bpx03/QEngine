#pragma once
// Which way the rows of a prompt go from card to card: peer copies (P2P) or copies through pinned host memory. Pure host logic, no CUDA: tests/mistral5_links_unit.cpp.
// The rule of the other engines (comm_select_path, kernels/comm_probe.cuh) times one pair of cards at a time, and its copy runs on a stream of the source: it writes into the peer. A prompt pulls: every
// card copies from all others at once, on streams of its own, which reads from the peers. How fast that is cannot be told from the probe. Two boards with four cards, both with fast writes (26 and 13 GB/s)
// and kernels that load from a peer at 4.5 GB/s: on one the prompts take in about 4 GB/s and are 2.7 times slower than through host memory (qengine #188), on the other 6 or more and no slower (#191). So
// the start measures what a prompt does (exchange_comm.cu) and this rule compares the two ways.
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace m5 {
constexpr int LINKS_FORM = 2;                                // of the measurement, in the key of the start-up cache: raise it when pull() or hop_copy() move the rows in another way
struct LinkRate { double p2p = 0, host = 0, p2p_s = 0, host_s = 0; };   // GB/s into a card, the slowest one, while all cards pull from all others at once: a full lane, a short turn; p2p 0: words arrived wrong; host_s 0: not measured
// Host memory has to be this much faster. The measurement does not see two costs of that way: every byte is written to host memory and read back, beside the K/V rows (M5_KV=ram), cold experts and saved
// conversations that live there; and the hand-overs between copies (about 20 us). A wrong P2P costs at most 15 % of the exchanges, about half of a chunk's time.
constexpr double P2P_MARGIN = 1.15;
// And it must not be slower for a short turn. There every copy is one piece, out and then in without an overlap, at about half the rate of a full lane, while P2P loses nothing: with one size timed, a board
// with peer copies at 10 to 17 GB/s took host memory and its agents' turns paid for it (review of 9bd5bef69, M1; calculated)
inline bool prompts_by_p2p(const LinkRate& r) { return r.p2p > 0 && (r.host <= P2P_MARGIN * r.p2p || (r.host_s > 0 && r.host_s < r.p2p_s)); }

// hw: cards, links, driver and library (comm_cache_hw_key); pulls, small: bytes of the copies that were timed
inline std::string links_key(const std::string& hw, const std::vector<unsigned long long>& pulls, unsigned long long piece, int slots, const std::vector<unsigned long long>& small = {}) {
    std::string k = hw + "|mistral5 prompt links " + std::to_string(LINKS_FORM) + " pieces " + std::to_string(piece) + " x " + std::to_string(slots) + " pulls";
    for (unsigned long long n : pulls) k += " " + std::to_string(n);
    k += " short";
    for (unsigned long long n : small) k += " " + std::to_string(n);
    return k;
}
inline std::map<std::string, std::string> links_record(const LinkRate& r) {
    char b[96];
    snprintf(b, sizeof b, "%.4g %.4g %.4g %.4g", r.p2p, r.host, r.p2p_s, r.host_s);
    return {{"gbs", b}};
}
inline bool links_parse(const std::map<std::string, std::string>& kv, LinkRate& r) {   // false: measure again
    const auto it = kv.find("gbs");
    LinkRate x;                                                       // (p2p 0, words that arrived wrong, is not kept: one flipped bit would mean host memory for 30 days)
    if (it == kv.end() || sscanf(it->second.c_str(), "%lf %lf %lf %lf", &x.p2p, &x.host, &x.p2p_s, &x.host_s) != 4) return false;
    if (!(x.p2p > 0 && x.p2p < 1e4 && x.host > 0 && x.host < 1e4 && x.p2p_s >= 0 && x.p2p_s < 1e4 && x.host_s >= 0 && x.host_s < 1e4)) return false;
    r = x;
    return true;
}
}  // namespace m5
