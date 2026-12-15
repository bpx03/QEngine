// [qfn2-ecdecay-p2p] regression test of the prior-seed rescale (bug: the host-backed rule switched the decay at the first
// tick but kept the seeds of the old decay). Seeds made with decay d0 and rescaled to d1 must equal the seeds ec_init makes
// with d1; empty entries stay empty; the identity rescale changes nothing; a missing rescale is detected.
#include <cmath>
#include <cstdio>
#include <vector>

#include "flash/ec_seed.h"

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
    printf(fails ? "ec_seed_unit: %d FAILED\n" : "ec_seed_unit: all passed\n", fails);
    return fails ? 1 : 0;
}
