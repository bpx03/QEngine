// The sampling rule of a row. A token depends on its row's logits, the conversation's seed and the token's position, on nothing else:
// not on drafts, batches or cards. A draft counts if it equals the token this rule gives.
//   v = soft cap of the logit + bias - penalties (counts of the reply so far and of the rows before it in the step); masked or banned: out
//   z = v / temperature; temperature 0: the largest v, ties to the lowest id
//   kept: the top_k largest z (ties to the lowest id); of those the smallest set whose mass reaches top_p; of those z >= largest + ln(min_p)
//   token = argmax over the kept set of z + G(seed, position, id): exactly a draw from the softmax over the kept set
// Masses are integers: exp(z - largest) * 2^32, 0 from 32 below the largest on. No CUDA names: host code includes it too.
#pragma once
#include <cstdint>
#include <cstring>
#include "format.h"

namespace gl {

struct SampleRow {
    float it;                                                // 1 / temperature, 0: greedy
    float top_p, min_p;
    int top_k;                                               // 0: all
    uint64_t key;                                            // noise_key(seed, position of the token)
    const float* bias;                                       // [VOCAB] or null
    const uint16_t* count;                                   // [VOCAB] occurrences in the reply, null: no penalties
    float presence, frequency;
    int mask;                                                // row of the mask buffer, -1: every token
    int before;                                              // rows of its conversation before it in the step: their drafts count as said
    int ban[7], bans;
};

GL_HD uint64_t mix64(uint64_t h) {                           // finalizer of splitmix64
    h ^= h >> 30, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 27, h *= 0x94D049BB133111EBull;
    return h ^ h >> 31;
}
GL_HD uint64_t noise_key(uint64_t seed, int pos) { return mix64(mix64(seed + 0x9E3779B97F4A7C15ull) + 0xD1B54A32D192ED03ull * (uint64_t)(uint32_t)pos); }
GL_HD float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
GL_HD uint32_t f_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
GL_HD float ln_pos(float x) {                                // ln of a normal positive number, relative error about 1e-7
    const uint32_t u = f_bits(x) - 0x3f3504f3u;              // mantissa in [sqrt(1/2), sqrt(2))
    const int e = (int)u >> 23;
    const float m = bits_f((u & 0x7fffffu) + 0x3f3504f3u), s = (m - 1.f) / (m + 1.f), t = s * s;
    float p = 0.11111111f;                                   // 2 atanh(s)
    p = p * t + 0.14285715f, p = p * t + 0.2f, p = p * t + 0.33333334f;
    return (float)e * 0.69314718f + 2.f * (p * t * s + s);
}
GL_HD float gumbel(uint64_t key, uint32_t id) {              // -ln(-ln(1 - u)): small u, the large values, keep all their bits
    const uint32_t x = (uint32_t)(mix64(key + 0x9E3779B97F4A7C15ull * (id + 1ull)) >> 32);
    const float u = ((float)x + 0.5f) * 2.3283064e-10f;
    float q = 0.1f;                                          // -ln(1 - u) as a series below 1/4
    q = q * u + 0.11111111f, q = q * u + 0.125f, q = q * u + 0.14285715f, q = q * u + 0.16666667f, q = q * u + 0.2f, q = q * u + 0.25f, q = q * u + 0.33333334f, q = q * u + 0.5f, q = q * u + 1.f;
    const float v = 1.f - u, E = u < 0.25f ? u * q : -ln_pos(v > 5.9604645e-8f ? v : 5.9604645e-8f);
    return -ln_pos(E);
}

}  // namespace gl
