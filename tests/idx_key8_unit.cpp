// CPU unit test of the INT8 indexer key format (src/models/qfn/attention_key8.h, FLASH_IDX_BITS=8): the record layout, the rounding and
// range of a key, the two score chains the kernels use (values scaled as they are read: k_idx_score, k_idx_score_t; the
// scale applied to the finished relu sum: k_idx_score_mma) and the top-512 pick against unquantized keys.
#include "models/qfn/attention_key8.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

using namespace qe_idx8;
constexpr int NH = 4;  // query heads (engine.h IDX_NH)

// a key record as the kernels store it (idx_key_put): VALUES INT8, the scale at SCALE_OFF, zero behind it
static void pack(const float* x, unsigned char* rec) {
    float mx = 0.f;
    for (int i = 0; i < VALUES; i++) mx = std::fmax(mx, std::fabs(x[i]));
    const float sc = scale_of(mx);
    memset(rec, 0, RECORD);
    for (int i = 0; i < VALUES; i++) ((signed char*)rec)[i] = (signed char)quant(x[i], sc);
    memcpy(rec + SCALE_OFF, &sc, sizeof sc);
}
static float scale_at(const unsigned char* rec) { float s; memcpy(&s, rec + SCALE_OFF, sizeof s); return s; }
// the kernels' score of one key block: sum over the heads of relu(q_h . key) / sqrt(128)
static double score_f(const float* q, const float* key) {
    double s = 0;
    for (int h = 0; h < NH; h++) {
        double a = 0;
        for (int i = 0; i < VALUES; i++) a += (double)q[h * VALUES + i] * key[i];
        s += a > 0 ? a : 0;
    }
    return s / std::sqrt((double)VALUES);
}
// values scaled as they are read (k_idx_score, k_idx_score_t) / the scale applied once to the relu sum (k_idx_score_mma)
static double score_8(const float* q, const unsigned char* rec, bool scale_last) {
    const signed char* k = (const signed char*)rec;
    const float sc = scale_at(rec);
    double s = 0;
    for (int h = 0; h < NH; h++) {
        double a = 0;
        for (int i = 0; i < VALUES; i++) a += (double)q[h * VALUES + i] * (scale_last ? (double)k[i] : (double)((float)k[i] * sc));
        s += a > 0 ? a : 0;
    }
    return (scale_last ? s * sc : s) / std::sqrt((double)VALUES);
}

int main() {
    EXPECT(RECORD % 16 == 0 && SCALE_OFF == VALUES && RECORD >= SCALE_OFF + (int)sizeof(float));  // 16-byte aligned records that hold the scale
    EXPECT(scale_of(0.f) == 1.f && scale_of(127.f) == 1.f && scale_of(-1.f) == 1.f);
    EXPECT(scale_of(INFINITY) == 1.f && scale_of(NAN) == 1.f);  // no scale is 0, NaN or inf
    EXPECT(quant(0.f, 1.f) == 0 && quant(126.5f, 1.f) == 126 && quant(127.4f, 1.f) == 127 && quant(-127.4f, 1.f) == -127);
    EXPECT(quant(1e9f, 1.f) == 127 && quant(-1e9f, 1.f) == -127 && quant(INFINITY, 1.f) == 127 && quant(NAN, 1.f) == 0);
    {  // an all-zero key
        std::vector<float> z(VALUES, 0.f);
        unsigned char rec[RECORD];
        pack(z.data(), rec);
        EXPECT(scale_at(rec) == 1.f);
        for (int i = 0; i < RECORD; i++) EXPECT(i >= SCALE_OFF || rec[i] == 0);
        for (int i = SCALE_OFF + 4; i < RECORD; i++) EXPECT(rec[i] == 0);  // the padding
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int N = 8192, TOP = 512;  // key blocks of one layer, the indexer's pick
    std::vector<float> keys((size_t)N * VALUES), q(NH * VALUES);
    std::vector<unsigned char> recs((size_t)N * RECORD);
    for (float& v : q) v = nd(rng);
    double worst_el = 0, worst_sc = 0, sum_rel = 0;
    int cases = 0;
    std::vector<double> sf(N), s8(N);
    for (int t = 0; t < N; t++) {
        // a layer-normed key: unit rms, then a gain per value over the range of the checkpoint's k_layernorm (0 to 2.1)
        float* x = keys.data() + (size_t)t * VALUES;
        double ss = 0;
        for (int i = 0; i < VALUES; i++) { x[i] = nd(rng); ss += (double)x[i] * x[i]; }
        const float rn = (float)(1.0 / std::sqrt(ss / VALUES));
        for (int i = 0; i < VALUES; i++) x[i] *= rn * (1.05f + 1.05f * std::sin((float)i));
        unsigned char* rec = recs.data() + (size_t)t * RECORD;
        pack(x, rec);
        const signed char* k = (const signed char*)rec;
        const float sc = scale_at(rec);
        float mx = 0.f;
        int qmax = 0;
        for (int i = 0; i < VALUES; i++) {
            mx = std::fmax(mx, std::fabs(x[i]));
            qmax = std::max(qmax, std::abs((int)k[i]));
            const double e = std::fabs((double)k[i] * sc - x[i]);
            EXPECT(e <= 0.5 * sc * (1 + 1e-5));  // round to nearest: at most half a step
            worst_el = std::fmax(worst_el, e / sc);
        }
        EXPECT(qmax == 127);                     // the largest value uses the whole range
        EXPECT(std::fabs(sc * 127.f - mx) <= 1e-5f * mx);
        // the scale is positive, so it factors out of the relu sum: both kernel chains give the same score
        const double a = score_8(q.data(), rec, false), b = score_8(q.data(), rec, true);
        EXPECT(std::fabs(a - b) <= 1e-4 * (1 + std::fabs(a)));
        // against the unquantized key: every head's dot is off by at most (scale / 2) * sum |q|
        sf[t] = score_f(q.data(), x);
        s8[t] = a;
        double bound = 0;
        for (int h = 0; h < NH; h++) {
            double sq = 0;
            for (int i = 0; i < VALUES; i++) sq += std::fabs(q[h * VALUES + i]);
            bound += 0.5 * sc * sq;
        }
        EXPECT(std::fabs(a - sf[t]) <= bound / std::sqrt((double)VALUES) * (1 + 1e-5));
        if (sf[t] > 1.0) { sum_rel += std::fabs(a - sf[t]) / sf[t]; cases++; worst_sc = std::fmax(worst_sc, std::fabs(a - sf[t]) / sf[t]); }
    }
    // the indexer's pick: the TOP highest-scoring blocks from INT8 keys against the pick from the unquantized keys
    auto top = [&](const std::vector<double>& s) {
        std::vector<int> id(N);
        for (int i = 0; i < N; i++) id[i] = i;
        std::partial_sort(id.begin(), id.begin() + TOP, id.end(), [&](int a, int b) { return s[a] > s[b]; });
        id.resize(TOP);
        std::sort(id.begin(), id.end());
        return id;
    };
    const std::vector<int> tf = top(sf), t8 = top(s8);
    std::vector<int> both;
    std::set_intersection(tf.begin(), tf.end(), t8.begin(), t8.end(), std::back_inserter(both));
    printf("idx_key8_unit: %d keys, worst element error %.3f steps, score error mean %.3f %% worst %.3f %% (%d scores above 1), "
           "top-%d pick: %zu of %d blocks the same as with unquantized keys\n", N, worst_el, cases ? 100 * sum_rel / cases : 0.0,
           100 * worst_sc, cases, TOP, both.size(), TOP);
    EXPECT(cases > N / 2 && sum_rel / cases < 0.01);  // typical scores move by well under a percent
    EXPECT((int)both.size() >= TOP * 97 / 100);       // and the pick changes only at near-ties
    if (fails) {
        fprintf(stderr, "%d failure(s)\n", fails);
        return 1;
    }
    printf("idx_key8_unit: ok\n");
    return 0;
}
