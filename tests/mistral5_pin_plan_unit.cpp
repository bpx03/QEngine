// Review of a87960862, M2: the three cards pin their cold experts at once; the host-RAM check must count what all of them pin, not one card.
// Sizes from the review (bench/review9/review_a87960862.md): per card 3.02 / 4.39 / 2.60 GiB (VRAM hog 3,000 MB), all experts cold 15.0 / 16.0 / 15.6 GiB.
#include "models/mistral5/load_pins.h"

#include <cstdio>
#include <thread>
#include <vector>

static int fails = 0;
static void run(const char* name, std::vector<double> gib, double room_gb, bool all_fit) {
    m5::PinPlan p;
    p.room = room_gb * 1e9;
    std::vector<int> ok(gib.size());
    std::vector<std::thread> t;
    for (size_t r = 0; r < gib.size(); r++) t.emplace_back([&, r] { ok[r] = p.take(gib[r] * 1073741824., 4e9); });
    for (auto& x : t) x.join();
    int n = 0;
    double pinned = 0;
    for (size_t r = 0; r < gib.size(); r++) n += ok[r], pinned += ok[r] ? gib[r] * 1073741824. : 0;
    const bool good = all_fit ? n == (int)gib.size() : pinned + 4e9 < p.room && n < (int)gib.size();
    printf("%s: headroom %.1f GB, %d of %zu cards may pin, %.1f GB pinned: %s\n", name, room_gb, n, gib.size(), pinned / 1e9, good ? "ok" : "FAIL");
    fails += !good;
}
int main() {
    run("hog 3,000 MB, headroom 9 GB (10.7 GB together)", {3.02, 4.39, 2.60}, 9.0, false);
    run("all experts cold, headroom 21 GB (47.9 GB together)", {15.0, 16.0, 15.6}, 21.0, false);
    run("hog 3,000 MB, headroom 60 GB", {3.02, 4.39, 2.60}, 60.0, true);
    run("all experts cold, headroom 100 GB", {15.0, 16.0, 15.6}, 100.0, true);
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
