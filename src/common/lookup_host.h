// Prompt-lookup drafts, host side: a token history with an index of its 4-token grams and the longest earlier match of its end.
// The host twin of the device scan of Flash-Next / Qwen4 (k_lk_scan + the length rule of k_lk_emit in
// src/models/qfn/kernels/drafter_lookup.cuh), for engines whose drafts are chosen on the host (Mistral 5). Back-off and the
// batch row budget: drafter_lookup.h. Unit: tests/lookup_host_unit.cpp.
#pragma once
#include <algorithm>
#include <vector>

namespace lkb {
// A history of tokens (prompt + every emitted token, the pending one last) with an index of its 4-token grams: a chain per
// hash bucket, newest first (LZ77 style), 4 bytes per token beside the tokens. find(): the longest earlier match (<= 32 tokens)
// of the history's suffix, the newest one on ties, as k_lk_scan's max over (length, end); only candidates whose last 4 tokens
// equal the suffix's are seen (matches shorter than 4 never draft: every policy's minimum is >= 4), and at most `cand` of
// them, newest first: in very repetitive text an older, longer match may be missed (fewer drafts, never other text)
struct Hist {
    static constexpr int G = 4, MAXM = 32, BITS = 16;
    int cand = 64;
    std::vector<int> t, prev;  // tokens; prev[j]: the next older indexed end in j's bucket, -1
    std::vector<int> head;     // bucket -> the newest indexed end, -1
    int known = 0;             // ends < known are indexed; an end needs a token after it (j < size - 1)
    struct Match { int len = 0, j = -1; };
    static unsigned bucket(const int* p) {
        unsigned long long h = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < G; i++) h = (h ^ (unsigned)p[i]) * 0xff51afd7ed558ccdull, h ^= h >> 29;
        return (unsigned)(h >> (64 - BITS));
    }
    void clear() { t.clear(), prev.clear(), head.assign(1u << BITS, -1), known = 0; }
    void add(const int* p, int n) {
        if (head.empty()) head.assign(1u << BITS, -1);
        t.insert(t.end(), p, p + n);
        for (; known < (int)t.size() - 1; known++) {
            prev.push_back(-1);
            if (known >= G - 1) { int& h = head[bucket(&t[known - G + 1])]; prev[known] = h, h = known; }
        }
    }
    void set(const int* p, int n) { clear(), add(p, n); }
    void cut(int n) {          // back to the first n tokens: the chains give up their newest ends first
        for (; known > std::max(0, n - 1); prev.pop_back()) if (--known >= G - 1) head[bucket(&t[known - G + 1])] = prev[known];
        if (n < (int)t.size()) t.resize(n);
    }
    int size() const { return (int)t.size(); }
    Match find() const {
        Match b;
        const int n = (int)t.size();
        if (n < G + 1 || head.empty()) return b;
        for (int j = head[bucket(&t[n - G])], c = 0; j >= 0 && c < cand; j = prev[j], c++) {
            int s = 0;
            while (s < MAXM && j - s >= 0 && t[j - s] == t[n - 1 - s]) s++;
            if (s > b.len) b = {s, j};
            if (s == MAXM) break;
        }
        return b;
    }
    int follow(const Match& m) const { return m.j < 0 ? 0 : (int)t.size() - 1 - m.j; }   // tokens after the match's end
};
// k_lk_emit's rule without regions or corpus: lmax drafts for a match of >= hi tokens, llo for >= mmin, else none; never past the history
inline int lk_len(int s, int follow, int mmin, int llo, int hi, int lmax) { return s < mmin ? 0 : std::max(0, std::min(s >= hi ? lmax : llo, follow)); }

}  // namespace lkb
