// DSV4 split plan (src/models/dsv4/engine_plan.h): 3 cards give exactly the numbers the engine had before the planner
// (shares, head rows, and the layer cut of the old two-loop search on random cards), 2 and 4 cards the even split,
// 5-8 cards complete and near-even shares; DSV4_NC is read strictly (2, 3 and 4). CPU only (ctest).
#include "models/dsv4/engine_plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

using namespace dsv4;

static int fails = 0;
#define CHECK(c, ...)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            fails++;                                           \
            printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); \
            printf(__VA_ARGS__);                               \
            printf("\n");                                      \
        }                                                      \
    } while (0)

constexpr int OG = 8, D = 5120, V = 129280, NL = 40, DS_T0 = 37;

static void shares() {
    const AttnShares s3 = attn_shares(3, OG, D);
    const int ng[3] = {2, 3, 3}, g0[3] = {0, 2, 5}, nn[3] = {1696, 1728, 1696}, n0[3] = {0, 1696, 3424};
    for (int i = 0; i < 3; i++)
        CHECK(s3.ng[i] == ng[i] && s3.g0[i] == g0[i] && s3.nn[i] == nn[i] && s3.n0[i] == n0[i], "position %d: %d@%d %d@%d", i,
              s3.ng[i], s3.g0[i], s3.nn[i], s3.n0[i]);
    const AttnShares s4 = attn_shares(4, OG, D);
    for (int i = 0; i < 4; i++)
        CHECK(s4.ng[i] == 2 && s4.g0[i] == 2 * i && s4.nn[i] == 1280 && s4.n0[i] == 1280 * i, "position %d", i);
    const AttnShares s2 = attn_shares(2, OG, D);
    for (int i = 0; i < 2; i++)
        CHECK(s2.ng[i] == 4 && s2.g0[i] == 4 * i && s2.nn[i] == 2560 && s2.n0[i] == 2560 * i, "2 cards position %d", i);
    for (int nc = 2; nc <= MAXCARDS; nc++) {
        const AttnShares s = attn_shares(nc, OG, D);
        int g = 0, n = 0;
        for (int i = 0; i < nc; i++) {
            CHECK(s.g0[i] == g && s.n0[i] == n, "%d cards: position %d does not follow the one before", nc, i);
            CHECK(s.ng[i] >= 1 && s.ng[i] <= att_max_groups(nc, OG) && std::abs(s.ng[i] * nc - OG) < nc, "%d cards: %d groups", nc, s.ng[i]);
            CHECK(s.nn[i] % WOB_UNIT == 0 && s.nn[i] <= att_max_rows(nc, D) && std::abs(s.nn[i] * nc - D) <= nc * WOB_UNIT, "%d cards: %d rows", nc, s.nn[i]);
            CHECK(s.ng[0] <= s.ng[i], "%d cards: the owner has the larger share", nc);
            g += s.ng[i];
            n += s.nn[i];
        }
        CHECK(g == OG && n == D, "%d cards: %d groups, %d rows", nc, g, n);
        for (int o = 0; o < nc; o++) {
            int ord[MAXCARDS];
            share_order(nc, o, ord);
            CHECK(ord[0] == o, "owner first");
            for (int i = 2; i < nc; i++) CHECK(ord[i] > ord[i - 1] && ord[i] != o, "%d cards, owner %d", nc, o);
        }
        CHECK(head_row(nc, 0, V) == 0 && head_row(nc, nc, V) == V, "head ends");
        for (int k = 0; k < nc; k++) {
            const int r = head_row(nc, k + 1, V) - head_row(nc, k, V);
            CHECK(head_row(nc, k, V) % 8 == 0 && std::abs(r * nc - V) < 16 * nc, "%d cards: head slice %d has %d rows", nc, k, r);
        }
    }
    const int hr[4] = {0, 43088, 86184, 129280};   // V * k / 3 / 8 * 8
    for (int k = 0; k < 4; k++) CHECK(head_row(3, k, V) == hr[k], "head row %d: %d", k, head_row(3, k, V));
    for (int k = 0; k <= 4; k++) CHECK(head_row(4, k, V) == 32320 * k, "head row %d of 4", k);
}

struct Est {
    double pre[NL + 1] = {}, cap[MAXCARDS] = {};
    bool per_layer = false;
};
// the search the engine had for 3 cards, word for word
static double old_search(const Est& E, bool dspark, int& ba, int& bb) {
    const double *cap = E.cap, *pre = E.pre;
    double best = -1e30;
    ba = 1, bb = 2;
    auto acorr = [&](int L) { return 124e6 + 42.3e6 * (NL - L) - (117.4e6 - 32.7e6) * L; };
    for (int x = 1; x < NL - 1; x++)
        for (int y = x + 1; y < (dspark ? DS_T0 + 1 : NL); y++) {
            const double c0 = cap[0] - acorr(x), c1 = cap[1] - acorr(y - x), c2 = cap[2] - acorr(NL - y);
            double m = std::min({c0 - pre[x], c1 - (pre[y] - pre[x]), c2 - (pre[NL] - pre[y])});
            if (E.per_layer) m = std::min({(c0 - pre[x]) / x, (c1 - (pre[y] - pre[x])) / (y - x), (c2 - (pre[NL] - pre[y])) / (NL - y)});
            if (m > best) best = m, ba = x, bb = y;
        }
    return best;
}
static double spare(const Est& E, int nc, int k, int a, int b) {
    const double v = E.cap[k] - share_correction(nc, b - a, NL) - (E.pre[b] - E.pre[a]);
    return E.per_layer ? v / (b - a) : v;
}
static void cuts() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0, 1);
    for (int t = 0; t < 3000; t++) {
        Est E;
        for (int l = 0; l < NL; l++) E.pre[l + 1] = E.pre[l] + (t % 7 ? 180e6 + 200e6 * u(rng) : 250e6);   // (t % 7 == 0: ties)
        for (double& c : E.cap) c = t % 5 ? (14 + 9 * u(rng)) * 1e9 : 20e9;
        if (t % 11 == 0) E.cap[2] = 1e9;
        E.per_layer = t & 1;
        const bool ds = t & 2;
        int a, b;
        const double o = old_search(E, ds, a, b);
        std::vector<int> cut;
        const double n = layer_cut(3, NL, ds ? DS_T0 : NL - 1, [&](int k, int x, int y) { return spare(E, 3, k, x, y); }, cut);
        CHECK(n == o && cut[0] == 0 && cut[1] == a && cut[2] == b && cut[3] == NL, "case %d: %d %d, was %d %d", t, cut[1], cut[2], a, b);
    }
    // this box's shape (dev numbers): the third card also holds the drafter and the head's logits
    for (int nc = 4; nc <= 6; nc++)
        for (int t = 0; t < 4; t++) {
            Est E;
            for (int l = 0; l < NL; l++) E.pre[l + 1] = E.pre[l] + 250e6;
            for (double& c : E.cap) c = 21e9;
            E.cap[nc - 1] = 15e9;
            E.per_layer = t & 1;
            const bool ds = t & 2;
            std::vector<int> cut;
            const double v = layer_cut(nc, NL, ds ? DS_T0 : NL - 1, [&](int k, int x, int y) { return spare(E, nc, k, x, y); }, cut);
            double m = 1e300;
            for (int k = 0; k < nc; k++) {
                CHECK(cut[k + 1] > cut[k], "%d cards: card %d has no layer", nc, k);
                m = std::min(m, spare(E, nc, k, cut[k], cut[k + 1]));
            }
            CHECK(cut[0] == 0 && cut[nc] == NL && (!ds || cut[nc - 1] <= DS_T0) && m == v, "%d cards: cut ends", nc);
            for (int k = 1; k < nc; k++)   // no neighbouring cut is better
                for (int d : {-1, 1}) {
                    std::vector<int> c2 = cut;
                    c2[k] += d;
                    if (c2[k] <= c2[k - 1] || c2[k] >= c2[k + 1] || (ds && c2[nc - 1] > DS_T0)) continue;
                    double m2 = 1e300;
                    for (int q = 0; q < nc; q++) m2 = std::min(m2, spare(E, nc, q, c2[q], c2[q + 1]));
                    CHECK(m2 <= v, "%d cards: moving cut %d by %d is better", nc, k, d);
                }
        }
    std::vector<int> cut;   // nothing fits: the fallback start, as before
    CHECK(layer_cut(3, NL, NL - 1, [](int, int, int) { return -1e31; }, cut) == -1e30 && cut == std::vector<int>({0, 1, 2, NL}), "fallback");
}

static void count() {
    std::string e;
    CHECK(card_count(nullptr, 4, e) == 3 && card_count("", 8, e) == 3 && e.empty(), "unset = 3 whatever is visible");
    CHECK(card_count("2", 4, e) == 2 && card_count("3", 4, e) == 3 && card_count("4", 4, e) == 4 && card_count("4", 6, e) == 4 && e.empty(),
          "2, 3 and 4");
    for (const char* v : {"5", "8", "0", "-4", "4x", "four", "3.5"}) {
        e.clear();
        CHECK(card_count(v, 8, e) == 0 && e.find(v) != std::string::npos, "DSV4_NC=%s", v);
    }
    e.clear();
    CHECK(card_count("4", 3, e) == 0 && e.find("found 3") != std::string::npos, "%s", e.c_str());
    e.clear();
    CHECK(card_count("2", 1, e) == 0 && e.find("found 1") != std::string::npos, "%s", e.c_str());
}

int main() {
    shares();
    cuts();
    count();
    if (fails) {
        printf("dsv4_plan_unit: %d checks FAILED\n", fails);
        return 1;
    }
    printf("dsv4_plan_unit: passed\n");
}
