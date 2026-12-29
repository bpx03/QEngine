// Which prompts share a prefill batch, and the turn of a prompt with images ([img-cutin], src/models/qfn/prefill_pick.h), and where the
// rows of its new images go (src/common/img_place.h): no GPU. Call sites: capi_prefill.inc qe_prefill_multi_caps, start_begin.
#include "common/img_place.h"
#include "models/qfn/prefill_pick.h"
#include <cstdio>
#include <deque>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using pfpick::In;

static const int T = 3584, B = 4096, PFM = 512, MOST = 8;
static In text(int n, int i = 0) { In x; x.i = i; x.n = n; return x; }
static In image(int n, int i) { In x = text(n, i); x.alone = true; return x; }

// one pass as the server and the C API make it: the shared batch, else (none, or fewer than two prompts in it) the first prompt alone.
// Returns what each prompt got
static std::vector<int> pass(std::vector<In>& q, bool bound, bool turn = true) {
    std::vector<int> got(q.size(), 0);
    std::vector<pfpick::Out> pk;
    if (!(turn && pfpick::own_pass(q))) pk = pfpick::pick(q, T, B, PFM, MOST, bound);
    if (pk.size() < 2) pk = {{0, std::min(q[0].n - q[0].i, B)}};
    for (auto& x : pk) q[x.idx].i += x.m, got[x.idx] = x.m;
    return got;
}
// passes until the image turn is read, while two new text turns arrive before each pass (younger: behind it), the long prompt last
static int passes_to_image(bool turn, bool bound) {
    std::deque<In> cut = {image(60030, 60000)};
    In big = text(400000, 100000);
    for (int k = 1; k <= 50; k++) {
        cut.push_back(text(60300, 60000));
        cut.push_back(text(60200, 60000));
        std::vector<In> q(cut.begin(), cut.end());
        q.push_back(big);
        pass(q, bound, turn);
        big = q.back();
        q.pop_back();
        cut.clear();
        for (auto& x : q) {
            if (x.i < x.n) cut.push_back(x);
            else if (x.alone) return k;
        }
    }
    return -1;
}

int main() {
    for (bool bound : {false, true}) {
        EXPECT(passes_to_image(false, bound) == -1);   // the rule before: passed over as long as two text turns come
        EXPECT(passes_to_image(true, bound) == 1);     // its turn: the next pass
        // beside the long prompt alone: its own pass, the long prompt goes on in the next one
        std::vector<In> q = {image(60030, 60000), text(400000, 100000)};
        EXPECT((pass(q, bound) == std::vector<int>{30, 0}));
        q.erase(q.begin());
        EXPECT((pass(q, bound) == std::vector<int>{4096}));
        // the long prompt leads (it is owed rows): not held by an image turn behind it
        q = {text(400000, 100000), image(60030, 60000)};
        EXPECT((pass(q, bound) == std::vector<int>{4096, 0}));
        // a long prompt with images leads: its turn, not the text turns' batch
        q = {image(400000, 100000), text(300), text(200)};
        EXPECT((pass(q, bound) == std::vector<int>{4096, 0, 0}));
        q = {text(300), text(200), image(400000, 100000)};
        EXPECT((pass(q, bound) == std::vector<int>{300, 200, 0}));
        q = {image(500, 500), text(300), text(200)};   // (a prompt that is done waits for its finish: nobody's turn)
        EXPECT((pass(q, bound) == std::vector<int>{0, 300, 200}));
    }
    {   // a row cap (--fill-passes) on a prompt that has no place in the batch: its turn is a whole pass all the same (Admission.batch_order gives it none)
        std::vector<In> q = {image(200000, 100000), text(5000), text(5000)};
        q[0].cap = 2048;
        EXPECT(pfpick::own_pass(q));
        EXPECT((pass(q, true) == std::vector<int>{4096, 0, 0}));
        q = {text(1500), text(1500), image(200000, 100000)};   // behind the others: they share, it gets nothing
        q[2].cap = 2048;
        EXPECT((pass(q, true) == std::vector<int>{1500, 1500, 0}));
        // a prompt with a forced format has `alone` as well (qe_prefill_multi_caps: con), whatever else is in flight with it
        q = {image(700, 0), image(60030, 60000), text(300), text(200)};
        EXPECT((pass(q, false) == std::vector<int>{700, 0, 0, 0}));
        q.erase(q.begin());
        EXPECT((pass(q, false) == std::vector<int>{30, 0, 0}));
        q.erase(q.begin());
        EXPECT((pass(q, false) == std::vector<int>{300, 200}));
    }
    {   // the picker itself, as it was inside qe_prefill_multi_caps
        auto m = [](const std::vector<In>& q, bool bound) { std::vector<int> v; for (auto& x : pfpick::pick(q, T, B, PFM, MOST, bound)) { v.push_back(x.idx); v.push_back(x.m); } return v; };
        EXPECT((m({text(1000), text(20000)}, true) == std::vector<int>{0, 1000, 1, 2560}));    // copy-bound: the long prompt fills up, whole chunks
        EXPECT((m({text(1000), text(20000)}, false) == std::vector<int>{0, 1000}));            // else a cut part joins nobody
        EXPECT((m({text(3000), text(900)}, false) == std::vector<int>{0, 3000, 1, 900}));      // the last one ends within B: its tail too
        EXPECT((m({text(3000), text(1100)}, false) == std::vector<int>{0, 3000}));
        In a = text(9000, 1000), b = text(500), c = text(20000);
        a.ck = 1700, b.skip = true, c.cap = 1300;
        EXPECT((m({a, b, c}, true) == std::vector<int>{0, 700, 2, 1024}));                     // to the checkpoint, left out, capped to whole chunks
        a.ck = 1000;                                                                           // (a checkpoint that is behind does not count)
        EXPECT((m({a}, true) == std::vector<int>{0, 3584}));
        EXPECT((m({text(20000), text(300)}, true) == std::vector<int>{0, 3584}));              // full
        EXPECT((int)m(std::vector<In>(12, text(10)), false).size() == 2 * MOST);
        EXPECT(m({}, true).empty() && !pfpick::own_pass({}));
    }
    {   // the image table: images in the reused part take no rows
        const int I = 1 << 30;
        const std::vector<int> ids = {5, I + 9, I + 8, 6, I + 7, 7};
        EXPECT(qe_img::image_rows(ids.data(), 6, I) == 3);
        EXPECT(qe_img::image_rows(ids.data(), 5, I) == 3);
        EXPECT(qe_img::image_rows(ids.data(), 4, I) == 2);   // resumed at 4: one row to copy, from row 2 of the caller's
        EXPECT(qe_img::image_rows(ids.data(), 0, I) == 0);
        std::vector<int> d;
        qe_img::dev_ids(ids.data(), 6, 0, 40, I, 3, d);
        EXPECT((d == std::vector<int>{5, I + 40, I + 41, 6, I + 42, 7}));   // nothing reused: as before
        qe_img::dev_ids(ids.data(), 6, 4, 40, I, 3, d);
        EXPECT((d == std::vector<int>{5, 3, 3, 6, I + 40, 7}));             // resumed at 4
        qe_img::dev_ids(ids.data(), 6, 2, 40, I, 3, d);
        EXPECT((d == std::vector<int>{5, 3, I + 40, 6, I + 41, 7}));        // inside an image
        qe_img::dev_ids(ids.data(), 6, 5, 0, I, 3, d);
        for (int t : d) EXPECT(t < I);                                      // all images in the caches: no id names a row of the table
    }
    printf(fails ? "%d failed\n" : "prefill_pick_unit: all passed\n", fails);
    return fails != 0;
}
