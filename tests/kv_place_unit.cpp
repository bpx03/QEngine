// [q4-ondemand] the on-demand placement / refill rules (src/models/qfn/kv_place.h) on small models: no GPU. Call sites:
// capi_kv.inc admit_place, tier_cache.cuh ec_refill (Qwen4 and Flash-Next, FLASH_EC_REFILL).
#include "models/qfn/kv_place.h"
#include <cstdio>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

int main() {
    using kvplace::admit_evict;
    using kvplace::place_top;
    using kvplace::refill_pick;
    {   // place_top: lowest gap, else packed
        EXPECT(place_top({}, 255, 512) == 255);                          // empty pool
        EXPECT(place_top({{0, 255}}, 255, 512) == 510);                  // [ondemand-m] M1: an idle 128K region below: top doubles
        EXPECT(place_top({{0, 10}, {50, 60}}, 30, 512) == 60);           // gap [10, 50) takes it: the top stays at 60
        EXPECT(place_top({{0, 10}, {50, 60}}, 45, 512) == 105);          // no gap of 45 below 60: above it
        EXPECT(place_top({{0, 300}, {400, 500}}, 150, 512) == 512);      // no gap, packed: 400 + 150 capped at np
        EXPECT(place_top({{100, 200}}, 50, 512) == 200);                 // the gap at the bottom
    }
    {   // admit_evict: [ondemand-m] M1 shape: idle 128K at [0, 255), a new 128K prompt
        EXPECT(admit_evict(255, 510, 255, false, true, true, 0, 256, true, false));   // leaves (whole copy): top 510 -> 255
        EXPECT(admit_evict(255, 510, 255, false, true, false, 1500, 1600, true, false));   // write within the prompt's bound
        EXPECT(!admit_evict(255, 510, 255, false, true, false, 1500, 256, true, false));   // write above the bound: stays
        EXPECT(!admit_evict(255, 510, 255, true, true, true, 0, 256, true, false));   // cache short already: the timers' job, not admission's
        EXPECT(!admit_evict(255, 510, 255, false, false, true, 0, 256, true, false)); // the rise leaves the cache not short: stays in VRAM
        EXPECT(admit_evict(255, 256, 255, false, true, true, 0, 256, true, false));   // a rise of one period that makes it short: leaves
        EXPECT(!admit_evict(255, 255, 0, false, true, true, 0, 256, true, false));    // no rise: nothing leaves
        EXPECT(!admit_evict(255, 510, 510, false, true, true, 0, 256, true, false));  // its leaving does not lower the top: stays
        // (review M1) the archive cannot take the copy without pushing others out: stays; a parked reply leaves only whole
        EXPECT(!admit_evict(255, 510, 255, false, true, false, 1500, 1600, false, false));
        EXPECT(!admit_evict(255, 510, 255, false, true, false, 1500, 1600, true, true));
        EXPECT(admit_evict(255, 510, 255, false, true, true, 0, 256, false, true));   // whole: no write, leaves either way
    }
    {   // admit_probe: only rises of at least 1/16 of the pool ask the workers
        EXPECT(!kvplace::admit_probe(255, 255, 512));      // no rise
        EXPECT(!kvplace::admit_probe(255, 256, 512));      // a short chat's one period: no probe (ramp_1c)
        EXPECT(!kvplace::admit_probe(0, 31, 512));         // 31 of 512 periods: below 1/16
        EXPECT(kvplace::admit_probe(0, 32, 512));          // 1/16 of the pool
        EXPECT(kvplace::admit_probe(0, 66, 512));          // a 32K RULER prompt
        EXPECT(kvplace::admit_probe(255, 510, 512));       // [ondemand-m] M1: a second 128K prompt
    }
    {   // refill_quiet: no refill within quiet_ms of a decode launch
        EXPECT(kvplace::refill_quiet(1000.0, -1.0, 100.0));    // no decode yet (load, first prompt)
        EXPECT(!kvplace::refill_quiet(1000.0, 950.0, 100.0));  // a decode 50 ms ago: another user is decoding
        EXPECT(kvplace::refill_quiet(1000.0, 900.0, 100.0));   // 100 ms quiet: a prompt alone
        EXPECT(kvplace::refill_quiet(1000.0, 0.0, 100.0));     // long idle
    }
    {   // refill_pick: best scores first, ineligible skipped, ties by index, k capped
        const std::vector<double> s = {1.0, 5.0, 3.0, 5.0, -1e300, 2.0};
        const std::vector<char> e = {1, 1, 0, 1, 1, 1};
        EXPECT((refill_pick(s, e, 3) == std::vector<int>{1, 3, 5}));
        EXPECT((refill_pick(s, e, 10) == std::vector<int>{1, 3, 5, 0, 4}));
        EXPECT(refill_pick(s, e, 0).empty());
        EXPECT(refill_pick({}, {}, 4).empty());
    }
    printf(fails ? "kv_place_unit: %d FAILED\n" : "kv_place_unit: all passed\n", fails);
    return fails ? 1 : 0;
}
