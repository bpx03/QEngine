// Which routed experts change places (moe_promote.cuh): the rule, on the host. No CUDA here: tests/mistral5_promote_unit.cpp compiles it. From PR #216 by auggiesoft, reshaped: one list for all layers
// with the largest gains first and a bound on the whole list, so that a pass stops the steps for a few ms at most, wherever the picks changed.
#pragma once
#include "engine.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace m5 {
struct PromoSwap { int layer, hot, cold; float gain; };
constexpr double PROMO_A = 2.4;           // the picks fall with the rank as exp(-A rank / 512)
// hits [layers][nexp]: picks by place; first: the number that the expert of a place had at the start, its rank in moe_heat.h; places below `hot` lie in VRAM. What an expert is worth: its picks and `prior`
// percent of what its rank lets expect of so many rows (promo_expect), so that experts which nobody asked for lately go in the order of moe_heat.h: the next prompt reads nearly all of the likely ones.
// In a layer the best of the others goes against the worst of these, the next one against the next one, as long as it is worth more than `margin` picks more; of all layers the `most` largest gains
inline float promo_expect(int rank, int nexp, double picks) { const double x = (rank + 0.5) / nexp; return (float)(picks / nexp * PROMO_A * std::exp(-PROMO_A * x) / (1 - std::exp(-PROMO_A))); }
inline std::vector<PromoSwap> promo_pick(const unsigned* hits, const unsigned short* first, int layers, int nexp, int hot, const PromoCfg& c) {
    std::vector<PromoSwap> v;
    if (hot <= 0 || hot >= nexp || c.most <= 0) return v;
    std::vector<int> in, out;
    std::vector<float> w(nexp), exp(nexp);
    unsigned long long sum = 0;
    for (int e = 0; e < nexp; e++) sum += hits[e];         // (every layer has the same number of picks)
    for (int e = 0; e < nexp; e++) exp[e] = promo_expect(e, nexp, (double)sum) * c.prior / 100.f;
    for (int l = 0; l < layers; l++) {
        const unsigned* h = hits + (size_t)l * nexp;
        const unsigned short* f = first + (size_t)l * nexp;
        in.clear(), out.clear();
        for (int e = 0; e < nexp; e++) w[e] = h[e] + exp[f[e]];
        for (int e = hot; e < nexp; e++) if (h[e]) in.push_back(e);
        if (in.empty()) continue;
        for (int e = 0; e < hot; e++) out.push_back(e);
        const size_t k = std::min({in.size(), out.size(), (size_t)c.most});
        std::partial_sort(in.begin(), in.begin() + k, in.end(), [&](int a, int b) { return w[a] != w[b] ? w[a] > w[b] : f[a] < f[b]; });
        std::partial_sort(out.begin(), out.begin() + k, out.end(), [&](int a, int b) { return w[a] != w[b] ? w[a] < w[b] : f[a] > f[b]; });
        for (size_t i = 0; i < k && w[in[i]] > w[out[i]] + c.margin; i++) v.push_back({l, out[i], in[i], w[in[i]] - w[out[i]]});
    }
    std::stable_sort(v.begin(), v.end(), [](const PromoSwap& a, const PromoSwap& b) { return a.gain > b.gain; });
    if ((int)v.size() > c.most) v.resize(c.most);
    return v;
}
// How often the counts are halved: every row picks `top` experts of a layer; sum: the picks of one layer. A prompt of 100,000 tokens then counts as much as the last `window` rows
inline int promo_shift(unsigned long long sum, int top, const PromoCfg& c) {
    int s = 0;
    while (sum > 2ull * top * std::max(c.window, 1)) sum >>= 1, s++;
    return s;
}
}  // namespace m5
