// The sampling rule, the same arithmetic on the cards and on the host (no CUDA names: tests/mistral5_layout_unit.cpp compiles it too).
//   token = argmax over the kept set of z + G(seed, position, token), z = logit / temperature, ties to the lowest id (Gumbel-max: exactly a draw from the softmax over the kept set)
//   kept set: the top_k largest z; of those the smallest set whose mass reaches top_p; of those z >= largest z + ln(min_p). Tokens with the same z stay or go together: a token is in if
//   fewer than top_k have a larger z, and if those hold less than top_p of the mass, which is what the cards can count (cut by id at the edge, they called a token proven that the host dropped)
// The noise depends on the seed of the conversation, the position of the token and its id, on nothing else: the text does not depend on drafts, places or batches, and a draft counts if it
// equals the token that the rule gives. If a larger set contains the kept one and its argmax is in the kept one, that is the kept one's argmax too: the cards search
// the set with min_p against the best logit they know, then prove that the winner is in the kept set (kernels/head_sample.cuh), else the host applies the rule to all logits.
// Only +, *, fma and bit operations, so that cards and host get the same bits.
#pragma once
#include <cmath>
#include <cstring>
#ifdef __CUDACC__
#define M5_HD __host__ __device__ __forceinline__
#else
#define M5_HD inline
#endif

namespace m5 {

constexpr unsigned SF_TOPK = 1, SF_TOPP = 2, SF_TOP = 4;   // SmpRow::flags: a top_k, a top_p; the host wants to know the best token too (masks and bans)
struct SmpRow {                        // of a row of a step
    float it;                          // 1 / temperature, 0: greedy
    float lnp;                         // ln(min_p), -inf: none
    float top_p; int top_k;
    unsigned long long key;            // noise_key
    unsigned flags, pad;
};

M5_HD unsigned long long mix64(unsigned long long h) {     // finalizer of splitmix64
    h ^= h >> 30, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 27, h *= 0x94D049BB133111EBull;
    return h ^ h >> 31;
}
M5_HD unsigned long long noise_key(unsigned long long seed, int pos) { return mix64(mix64(seed + 0x9E3779B97F4A7C15ull) + 0xD1B54A32D192ED03ull * (unsigned long long)(unsigned)pos); }
M5_HD float bits_f(unsigned u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f; memcpy(&f, &u, 4); return f;
#endif
}
M5_HD unsigned f_bits(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    unsigned u; memcpy(&u, &f, 4); return u;
#endif
}
M5_HD float ln_pos(float x) {          // ln of a normal positive number, relative error about 1e-7
    const unsigned u = f_bits(x) - 0x3f3504f3u;                         // mantissa in [sqrt(1/2), sqrt(2))
    const int e = (int)u >> 23;
    const float m = bits_f((u & 0x7fffffu) + 0x3f3504f3u), s = (m - 1.f) / (m + 1.f), t = s * s;
    float p = 0.11111111f;             // 2 atanh(s)
    p = fmaf(p, t, 0.14285715f), p = fmaf(p, t, 0.2f), p = fmaf(p, t, 0.33333334f);
    return fmaf((float)e, 0.69314718f, 2.f * fmaf(p * t, s, s));
}
M5_HD float gumbel(unsigned long long key, unsigned id) {  // -ln(E), E = -ln(1 - u): small u, the large values, keep all their bits
    const unsigned x = (unsigned)(mix64(key + 0x9E3779B97F4A7C15ull * (id + 1ull)) >> 32);
    const float u = fmaf((float)x, 2.3283064e-10f, 1.1641532e-10f);     // (x + 1/2) / 2^32
    float q = 0.1f;                    // ln(1 - u) as a series below 1/4
    q = fmaf(q, u, 0.11111111f), q = fmaf(q, u, 0.125f), q = fmaf(q, u, 0.14285715f), q = fmaf(q, u, 0.16666667f), q = fmaf(q, u, 0.2f), q = fmaf(q, u, 0.25f), q = fmaf(q, u, 0.33333334f), q = fmaf(q, u, 0.5f), q = fmaf(q, u, 1.f);
    const float v = 1.f - u;
    const float E = u < 0.25f ? u * q : -ln_pos(v > 5.9604645e-8f ? v : 5.9604645e-8f);
    return -ln_pos(E);
}
// Which candidate the drafter of a sampled row proposes: the largest of these scores. x: the drafter's logit, t: the temperature. The drafter knows the distribution roughly and the noise exactly;
// its own error does not shrink with the temperature, so t goes with the noise. Fitted on sampled replies (tools/mistral5/m5_draft_replay.py); a network over the same values gets no more drafts
// right. softmax(scores) is the probability that MTP_CHANCE_S (step_mtp.cuh) is made for
// Tight filters keep few tokens, the reply is nearly greedy and the noise, which counts among those few only, leads the drafter to tokens that cannot come: then a draft is the most likely token.
// Limits from a simulation (tests/mistral5_layout_unit.cpp has the clear cases): top_p breaks even a little above 0.5
inline bool noise_helps(float temp, float top_p, int top_k, float min_p) { return temp > 0.f && top_p > 0.5f && (top_k <= 0 || top_k > 3) && min_p < 0.3f; }
M5_HD float draft_score(float x, float t, unsigned long long key, unsigned id) { return fmaf(0.70f, x, 0.49f * t * gumbel(key, id)); }

}  // namespace m5
