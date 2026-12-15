#include <algorithm>
#include <cstdio>

#include "flash/flash_ycond.h"

static int fails = 0;
#define EXPECT(c)                                                            \
    do {                                                                     \
        if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; }         \
    } while (0)

static ycond::Plan plan_old(int m, int maxm, int hc_dec_max, bool uq, bool split_ok, bool fuse, bool r2) {
    const bool hcs = split_ok && uq && m <= hc_dec_max;
    const bool mid = uq && m > hc_dec_max;
    const bool flush = !hcs && (m > maxm || !fuse || !r2);
    return ycond::Plan{hcs, mid, flush};
}

int main() {
    const int MAXM = 64;
    const int ceils[] = {0, 8, 16, 32, 40, 48, 63, 64, 65, 128, 4096, -1};
    int old_bad = 0, new_bad = 0;
    for (int raw : ceils) {
        const int cm = ycond::ceiling(raw, MAXM);
        EXPECT(cm >= 0 && cm <= MAXM);
        if (raw == 0) EXPECT(cm == 0);
        if (raw == -1) EXPECT(cm == MAXM);
        for (int m = 1; m <= MAXM; m++) {
            for (int fuse = 0; fuse <= 1; fuse++) {
                for (int r2 = 0; r2 <= 1; r2++) {
                    const ycond::Plan p = ycond::plan(m, cm, true, true, fuse != 0, r2 != 0);
                    EXPECT(p.hcs != p.flush);
                    EXPECT(!(p.hcs && p.mid));
                    EXPECT(!p.mid || p.flush);
                    EXPECT(p.hcs == (m <= cm));
                    EXPECT(p.mid == (m > cm));
                    const ycond::Plan o = plan_old(m, MAXM, cm, true, true, fuse != 0, r2 != 0);
                    if (!(o.hcs != o.flush) || (o.mid && !o.flush)) old_bad++;
                    if (!(p.hcs != p.flush) || (p.mid && !p.flush)) new_bad++;
                    if (o.flush) EXPECT(p.flush);
                    if (fuse && r2 && cm < MAXM && m > cm && m <= MAXM) EXPECT(o.flush != p.flush);
                }
            }
            for (int split_ok = 0; split_ok <= 1; split_ok++) {
                const ycond::Plan q = ycond::plan(m, cm, false, split_ok != 0, true, true);
                EXPECT(!q.hcs);
                EXPECT(!q.mid);
            }
        }
        for (int m = MAXM + 1; m <= 4096; m += 97) {
            const ycond::Plan p = ycond::plan(m, cm, true, true, true, true);
            EXPECT(!p.hcs);
            EXPECT(p.flush);
        }
    }
    EXPECT(new_bad == 0);
    EXPECT(old_bad > 0);
    printf("yflush_unit: %s (the pre-48cbd44 rule breaks the split-path invariant on %d table rows)\n", fails ? "FAIL" : "ok", old_bad);
    return fails ? 1 : 0;
}
