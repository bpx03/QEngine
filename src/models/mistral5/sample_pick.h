// The sampling rule over all logits of a row, on the host: for the tokens that the cards could not prove (sample_rule.h), masks and bans. No CUDA: tests/mistral5_pick_unit.cpp
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "engine.h"
#include "sample_rule.h"

namespace m5 {

// The rule over all logits: x(id) is the logit's sum without the norm factor f
template <class X> inline int pick_rule(const X& x, float f, const SmpRow& r, const unsigned* mask, const Sampling& s) {
    const float ff = r.it > 0.f ? f * r.it : 1.f;
    auto each = [&](const auto& fn) {
        if (!mask) { for (int i = 0; i < VOCAB; i++) fn(i, x(i)); return; }
        for (int w = 0; w < VOCAB / 32; w++) for (unsigned m = mask[w]; m; m &= m - 1) { const int i = 32 * w + __builtin_ctz(m); fn(i, x(i)); }
    };
    std::vector<int> ban = s.ban;
    std::sort(ban.begin(), ban.end());
    auto on = [&](int i) { return ban.empty() || !std::binary_search(ban.begin(), ban.end(), i); };
    float top = -INFINITY; int bi = -1;
    each([&](int i, float v) { if (v > top && on(i)) top = v, bi = i; });
    if (bi < 0 || !(r.it > 0.f)) return bi;
    float low = fmaf(top, ff, r.lnp);                      // z of the kept set is at least this
    std::vector<std::pair<float, int>> c;                  // {-z, id}: ascending is the order of the rule
    auto all_from = [&](float z0) { c.clear(); each([&](int i, float v) { if (v * ff >= z0 && on(i)) c.push_back({-(v * ff), i}); }); };
    const float zt = top * ff;
    double above = 0;
    auto nucleus = [&](double Z) {                         // of c in order: the fewest whose mass reaches top_p, with all that equal the last one
        size_t n = 0;
        for (above = 0; n < c.size() && (n == 0 || above < (double)r.top_p * Z || c[n].first == c[n - 1].first); n++) above += std::exp((double)(-c[n].first - zt));
        return n;
    };
    if (r.flags & SF_TOPK) {                               // one pass; c is a heap, the worst kept token in front (a sort of the whole vocabulary took 18 ms)
        float left = INFINITY;                             // -z of the best token that found no place
        each([&](int i, float v) {
            const std::pair<float, int> q{-(v * ff), i};
            const bool full = (int)c.size() == r.top_k;
            if (full && !(q < c.front())) { left = std::min(left, q.first); return; }
            if (v != v || !on(i)) return;
            if (full) std::pop_heap(c.begin(), c.end()), left = std::min(left, c.back().first), c.back() = q; else c.push_back(q);
            std::push_heap(c.begin(), c.end());
        });
        if (left == c.front().first) all_from(-left);      // as good as the worst kept one: they stay too
        std::sort(c.begin(), c.end());
        if (r.flags & SF_TOPP) { double Z = 0; for (auto& q : c) Z += std::exp((double)(-q.first - zt)); c.resize(nucleus(Z)); }
    } else if (r.flags & SF_TOPP) {
        double Z = 0;
        each([&](int i, float v) { if (v == v && on(i)) Z += std::exp((double)(v * ff - zt)); });
        for (float d : {8.f, 16.f, INFINITY}) {            // mostly few tokens are enough
            all_from(zt - d);
            std::sort(c.begin(), c.end());
            const size_t n = nucleus(Z);
            if (n == c.size() && d < INFINITY && above < (double)r.top_p * Z) continue;
            c.resize(n);
            break;
        }
    } else all_from(low);
    float best = -INFINITY; int tok = bi;
    for (auto& q : c) if (-q.first >= low) {
        const float v = fmaf(x(q.second), ff, gumbel(r.key, (unsigned)q.second));
        if (v > best || (v == best && q.second < tok)) best = v, tok = q.second;
    }
    return tok;
}

}  // namespace m5
