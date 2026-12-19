// [qfn2-ecdecay-p2p] regression test of the prior-seed rescale (bug: the host-backed rule switched the decay at the first
// tick but kept the seeds of the old decay). Seeds made with decay d0 and rescaled to d1 must equal the seeds ec_init makes
// with d1; empty entries stay empty; the identity rescale changes nothing; a missing rescale is detected.
// [q4-ec-adapt] the FLASH_EC_ADAPT pieces: the mid-run decay switch (rescale_at) and the miss-bound trigger with hysteresis.
#include <cmath>
#include <cstdio>
#include <vector>

#include "models/qfn/tier_seed.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    const std::vector<double> prior = {0.0, 1e-6, 3.2e-4, 0.01, 0.07, 0.5};
    const double pairs[][2] = {{0.999, 0.99}, {0.99, 0.999}, {0.999, 0.999}, {0.995, 0.9}};
    for (const auto& d : pairs) {
        std::vector<double> ls(prior.size(), -1e300), want(prior.size(), -1e300);
        for (size_t i = 0; i < prior.size(); i++)
            if (prior[i] > 0) { ls[i] = ec_seed::seed(prior[i], d[0]); want[i] = ec_seed::seed(prior[i], d[1]); }
        std::vector<double> old = ls;
        ec_seed::rescale(ls, d[0], d[1]);
        double worst = 0;
        for (size_t i = 0; i < prior.size(); i++) {
            if (prior[i] > 0) worst = std::fmax(worst, std::fabs(ls[i] - want[i]));
            else EXPECT(ls[i] == -1e300);  // (empty entries untouched)
        }
        EXPECT(worst < 1e-12);
        if (d[0] == d[1]) EXPECT(ls == old);
        // the bug: seeds kept at the old decay are off by the shift (10x the count for 0.999 -> 0.99)
        if (d[0] != d[1]) EXPECT(std::fabs((old[3] - want[3]) + ec_seed::shift(d[0], d[1])) < 1e-12 && std::fabs(old[3] - want[3]) > 0.05);
        printf("ec_seed: %.3f -> %.3f: max |rescaled - ec_init(d1)| %.2e, unrescaled off by %.3f (log)\n", d[0], d[1], worst,
               old[3] - want[3]);
    }
    // [q4-ec-adapt] mid-run decay switch: the count at the switch's clock is scaled by (1 - d0) / (1 - d1) and decays by d1
    // afterwards; empty entries stay empty
    for (const auto& d : pairs) {
        const long long now = 123457;
        const double l0 = std::log(d[0]), l1 = std::log(d[1]);
        const std::vector<double> cnt = {0.5, 3.0, 41.0, 997.0};
        std::vector<double> ls;
        for (double c : cnt) ls.push_back(std::log(c) - (double)now * l0);  // (as ec_collect stores them)
        ls.push_back(-1e300);
        ec_seed::rescale_at(ls, l0, l1, now);
        const double k = (1.0 - d[0]) / (1.0 - d[1]);
        double worst = 0;
        for (size_t i = 0; i < cnt.size(); i++) {
            worst = std::fmax(worst, std::fabs(std::exp(ls[i] + (double)now * l1) / (cnt[i] * k) - 1.0));
            worst = std::fmax(worst, std::fabs(std::exp(ls[i] + (double)(now + 10) * l1) / (cnt[i] * k * std::pow(d[1], 10)) - 1.0));
        }
        EXPECT(worst < 1e-9);
        EXPECT(ls.back() == -1e300);
        printf("ec_adapt: rescale_at %.3f -> %.3f at clock %lld: max rel error %.2e\n", d[0], d[1], now, worst);
    }
    // [q4-ec-adapt] round trip on at clock t1, off at t2 > t1 (counts touched in between): the policy comes back exactly,
    // and the counts equal a run that stayed on the old decay, scaled by k1 = (1-d0)/(1-d1) then 1/k1 (= unchanged when
    // nothing was touched)
    {
        ec_seed::Adapt a;
        ec_seed::AdaptPolicy p0;
        p0.logd = std::log(0.999);
        p0.c = 16;
        p0.cb = 16;
        a.fast = true;  // (as note() leaves it at a switch on)
        const ec_seed::AdaptPolicy p1 = a.next(p0);
        EXPECT(p1.logd == std::log(0.99) && p1.c == 64 && p1.cb == 128);
        std::vector<double> ls = {std::log(5.0) - 1000.0 * p0.logd, -1e300};
        ec_seed::rescale_at(ls, p0.logd, p1.logd, 1000);
        a.fast = false;
        const ec_seed::AdaptPolicy p2 = a.next(p1);
        EXPECT(p2.logd == p0.logd && p2.c == p0.c && p2.cb == p0.cb);
        ec_seed::rescale_at(ls, p1.logd, p2.logd, 1500);
        const double want = 5.0 * std::pow(0.999, 500);  // (printed only: the count had it never switched)
        const double got = std::exp(ls[0] + 1500.0 * p2.logd);
        const double k1 = (1.0 - 0.999) / (1.0 - 0.99);
        const double mid = 5.0 * k1 * std::pow(0.99, 500) / k1;  // (500 launches at 0.99 in between; k1 on, 1 / k1 off: they cancel)
        EXPECT(std::fabs(got / mid - 1.0) < 1e-9 && ls[1] == -1e300);
        // a base that already has more admissions (QFN host-backed rule: 0.99 / 16 / 128, Windows) keeps them
        ec_seed::Adapt b;
        ec_seed::AdaptPolicy q0;
        q0.logd = std::log(0.99);
        q0.c = 16;
        q0.cb = 256;
        b.fast = true;
        const ec_seed::AdaptPolicy q1 = b.next(q0);
        EXPECT(q1.c == 64 && q1.cb == 256 && q1.logd == q0.logd);
        printf("ec_adapt: round trip 0.999/16/16 -> 0.99/64/128 -> 0.999/16/16, count at t2 %.4f (%.4f had it never switched)\n", got, want);
    }
    // [q4-ec-adapt] trigger, misses and cold-group reads per decode launch as measured on a 24 GB card (1-card server,
    // RULER): 128K ~160 of ~414 off-policy (39 %), ~70 of ~414 on-policy (17 %); 32K 13-52 of ~460 (3-11 %); short ~0
    {
        ec_seed::Adapt a;
        int first_on = -1;
        for (int i = 0; i < 40; i++)  // 128K off-policy: on at the first launch the dwell allows
            if (a.note(160, 414) && first_on < 0) first_on = i;
        EXPECT(a.fast && a.flips == 1 && first_on == ec_seed::Adapt::kDwell - 1);
        for (int i = 0; i < 400; i++) a.note(i % 2 ? 67 : 74, 414);  // on-policy: stays on
        EXPECT(a.fast && a.flips == 1);
        for (int i = 0; i < 400; i++) a.note(13 + (i * 7) % 40, 460);  // 32K band (mean 7 %): stays on
        EXPECT(a.fast && a.flips == 1);
        int off_at = -1;
        for (int i = 0; i < 60; i++)  // short context, cache warm (0.7 %): off
            if (a.note(2, 300) && off_at < 0) off_at = i;
        EXPECT(!a.fast && a.flips == 2 && off_at >= 0 && off_at <= 40);
        for (int i = 0; i < 400; i++) a.note(i % 3 ? 0 : 4, 300);  // short context, a few misses: stays off
        EXPECT(!a.fast && a.flips == 2);
        EXPECT(a.launches == 1300 && a.fast_launches >= 840 && a.fast_launches < 860);
        printf("ec_adapt: trigger on after %d launches at 39 %%, stays on at 17 %% and 3-11 %%, off after %d at 0.7 %%, %lld switches, "
               "%lld of %lld launches miss-bound\n", first_on + 1, off_at + 1, a.flips, a.fast_launches, a.launches);
    }
    {  // 32K band from the start: on (the cache fills faster before a long prompt)
        ec_seed::Adapt a;
        for (int i = 0; i < 100; i++) a.note(13 + (i * 7) % 40, 460);
        EXPECT(a.fast && a.flips == 1);
    }
    {  // batched short-context steps, many reads, 4-5 % misses: never on (rate below kOnRate)
        ec_seed::Adapt a;
        for (int i = 0; i < 400; i++) EXPECT(!a.note(80 + i % 30, 2000));
    }
    {  // few cold groups (50 %, 10 misses per launch): below kOnMin
        ec_seed::Adapt a;
        for (int i = 0; i < 400; i++) EXPECT(!a.note(10, 20));
    }
    {  // nothing switches within the dwell, whatever the counts
        ec_seed::Adapt a;
        for (int i = 0; i < ec_seed::Adapt::kDwell - 1; i++) EXPECT(!a.note(400, 414));
        EXPECT(a.note(400, 414) && a.fast);
        for (int i = 0; i < ec_seed::Adapt::kDwell - 1; i++) EXPECT(!a.note(0, 414));
    }
    {  // hysteresis edges: just below the on rate never switches on; just above the off rate stays on
        ec_seed::Adapt b;
        for (int i = 0; i < 1000; i++) EXPECT(!b.note(24, 414));  // 5.8 %
        ec_seed::Adapt c;
        for (int i = 0; i < 100; i++) c.note(160, 414);
        for (int i = 0; i < 1000; i++) EXPECT(!c.note(9, 414));  // 2.2 %
        EXPECT(c.fast);
    }
    printf(fails ? "ec_seed_unit: %d FAILED\n" : "ec_seed_unit: all passed\n", fails);
    return fails ? 1 : 0;
}
