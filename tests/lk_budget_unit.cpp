#include "models/qfn/drafter_lookup.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

static int total(const std::vector<int>& v) { int t = 0; for (int x : v) t += x; return t; }

int main() {
    EXPECT(lkb::cap(32, 8, 2) == 10);
    EXPECT(lkb::cap(32, 4, 2) == 22);
    EXPECT(lkb::cap(32, 1, 2) == 31);
    EXPECT(lkb::cap(32, 0, 2) == 31);
    EXPECT(lkb::cap(32, 10, 2) == 4);
    EXPECT(lkb::cap(32, 11, 2) == 2);
    EXPECT(lkb::cap(32, 16, 2) == 2);
    EXPECT(lkb::cap(32, 8, 3) == 3);
    EXPECT(lkb::cap(32, 1, 5) == 31);

    {
        std::vector<int> rows(8, 3), lims(8, 2);
        rows[0] = 9; lims[0] = 8;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 9 && lims[0] == 8);
        EXPECT(total(rows) == 30);
    }
    {
        std::vector<int> rows(8, 3), lims(8, 2);
        rows[0] = 11; lims[0] = 10;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 11);
        EXPECT(total(rows) == 32);
    }
    {
        std::vector<int> rows = {9, 9, 9, 3}, lims = {8, 8, 8, 2};
        lkb::fit(rows, lims, 2, 24);
        EXPECT(total(rows) <= 24);
        EXPECT(rows[3] == 3 && lims[3] == 2);
        EXPECT(rows[0] >= 3 && rows[1] >= 3 && rows[2] >= 3);
        for (size_t i = 0; i < rows.size(); i++) EXPECT(lims[i] <= rows[i] - 1);
    }
    {
        std::vector<int> rows(11, 3), lims(11, 2);
        rows[5] = 9; lims[5] = 8;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[5] == 3 && lims[5] == 2);
        EXPECT(total(rows) == 33);
    }
    {
        std::vector<int> rows = {20, 3}, lims = {19, 2};
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 20 && lims[0] == 19);
    }
    {
        EXPECT(!lkb::scan_win(0, 0, 0).ok && !lkb::scan_win(1, 0, 0).ok && !lkb::scan_win(5, 1, 0).ok && lkb::scan_win(2, 0, 0).ok);
        const lkb::ScanWin a = lkb::scan_win(100, 0, 0);
        EXPECT(a.nc == 100 && a.start == 0 && a.total == 100 && lkb::scan_pos(a, 0, 0) == 0 && lkb::scan_pos(a, 0, 98) == 98);
        const lkb::ScanWin b = lkb::scan_win(100, 0, 30);
        EXPECT(b.nc == 30 && b.start == 70 && lkb::scan_pos(b, 0, 0) == 70 && lkb::scan_pos(b, 0, 28) == 98);
        const lkb::ScanWin c = lkb::scan_win(100, 0, 500);
        EXPECT(c.nc == 100 && c.start == 0);
        const lkb::ScanWin w = lkb::scan_win(10, 100, 30);
        EXPECT(w.nc == 30 && w.total == 100 && w.start == -20);
        EXPECT(lkb::scan_pos(w, 100, 0) == 80 && lkb::scan_pos(w, 100, 19) == 99 && lkb::scan_pos(w, 100, 20) == 0 && lkb::scan_pos(w, 100, 28) == 8);
        const lkb::ScanWin x = lkb::scan_win(10, 100, 0);
        EXPECT(x.nc == 100 && lkb::scan_pos(x, 100, 0) == 10 && lkb::scan_pos(x, 100, 98) == 8);
        const lkb::ScanWin y = lkb::scan_win(50, 100, 20);
        EXPECT(y.start == 30 && lkb::scan_pos(y, 100, 0) == 30 && lkb::scan_pos(y, 100, 18) == 48);
        const lkb::ScanWin z = lkb::scan_win(2, 7, 7);
        EXPECT(z.nc == 7 && lkb::scan_pos(z, 7, 0) == 2 && lkb::scan_pos(z, 7, 5) == 0);
    }
    {
        srand(11);
        long long checked = 0;
        for (int round = 0; round < 400; round++) {
            const int cap = 8 + rand() % 120;
            lkb::Ring rg{cap, 0, 0, false};
            std::vector<int> cd(cap + 64, -1);
            int stamp = 0;
            bool wrapped_seen = false;
            for (int add = 0; add < 60; add++) {
                int n = 1 + rand() % (round % 3 == 0 ? cap + 5 : cap / 3 + 1);
                if (n > cap - 1) n = cap - 1;
                const int wp = rg.begin(n);
                EXPECT(wp >= 0 && wp + n + 1 <= cap);
                for (int i = 0; i < n; i++) cd[wp + i] = ++stamp;
                cd[wp + n] = -1;
                rg.end(n);
                wrapped_seen |= rg.wrapped;
                const int head = rg.head(), ring = rg.size_word();
                EXPECT(rg.pos <= rg.fill && rg.fill <= cap);
                if (!rg.wrapped) EXPECT(head == rg.fill && ring == 0);
                else EXPECT(head == rg.pos && ring == rg.fill);
                for (int scan : {0, 1, 2, 5, cap / 2, cap, cap * 3}) {
                    const lkb::ScanWin win = lkb::scan_win(head, ring, scan);
                    const int tot = ring > 0 ? ring : head;
                    EXPECT(win.ok == (head >= 2 && tot >= 2));
                    if (!win.ok) continue;
                    EXPECT(win.total == tot && win.nc >= 1 && win.nc <= tot);
                    EXPECT(win.nc == ((scan > 0 && tot > scan) ? scan : tot));
                    int prev = -1;
                    bool saw_last = false, saw_first = false;
                    for (int jj = 0; jj < win.nc - 1; jj++) {
                        const int j = lkb::scan_pos(win, ring, jj);
                        checked++;
                        EXPECT(j >= 0 && j < tot);
                        if (prev >= 0) EXPECT(j == (ring > 0 ? (prev + 1) % tot : prev + 1));
                        prev = j;
                        EXPECT(j != head - 1);
                        if (ring == 0) EXPECT(j >= head - win.nc && j <= head - 2);
                        if (j == wp + n - 1) saw_last = true;
                        if (j == wp) saw_first = true;
                    }
                    if (win.nc >= 2) EXPECT(prev == (head - 2 + tot) % tot);
                    if (head == wp + n + 1) {
                        EXPECT(win.nc < 2 || saw_last);
                        if (win.nc - 1 >= n) EXPECT(saw_first);
                    }
                }
            }
            if (round == 0) EXPECT(wrapped_seen);
        }
        EXPECT(checked > 100000);
    }
    {
        lkb::Ring rg{20, 0, 0, false};
        EXPECT(rg.begin(5) == 0); rg.end(5);
        EXPECT(rg.pos == 6 && rg.fill == 6 && !rg.wrapped && rg.head() == 6 && rg.size_word() == 0);
        EXPECT(rg.begin(10) == 6); rg.end(10);
        EXPECT(rg.pos == 17 && rg.fill == 17 && !rg.wrapped);
        EXPECT(rg.begin(5) == 0 && rg.wrapped); rg.end(5);
        EXPECT(rg.pos == 6 && rg.fill == 17 && rg.head() == 6 && rg.size_word() == 17);
        EXPECT(rg.begin(19) == 0); rg.end(19);
        EXPECT(rg.pos == 20 && rg.fill == 20 && rg.head() == 20);
    }
    {  // [q4-lk-dfl-adapt] the match length grows past the history threshold only
        EXPECT(lkb::dfl_hi(1000, 16, 32, 8192) == 16);
        EXPECT(lkb::dfl_hi(8192, 16, 32, 8192) == 16);
        EXPECT(lkb::dfl_hi(8193, 16, 32, 8192) == 32);
        EXPECT(lkb::dfl_hi(32377, 16, 32, 8192) == 32);  // the RULER failure: a 16-token match at 32K drafts no more
        EXPECT(lkb::dfl_hi(32377, 16, 32, 0) == 16);     // ctx 0: off
        EXPECT(lkb::dfl_hi(32377, 16, 8, 8192) == 16);   // a shorter hi_long never lowers hi
    }
    {  // [q4-lk-dfl-adapt] back-off: a failed lookup step (< half accepted) turns lookup off, doubling per failure in a row
        lkb::LkAdapt s;
        EXPECT(lkb::lk_allowed(s));
        lkb::lk_after_step(s, true, 16, 17, 16, 256);  // full accept
        EXPECT(lkb::lk_allowed(s) && s.miss == 0);
        lkb::lk_after_step(s, true, 16, 12, 16, 256);  // 11 of 16: not a failure, no back-off
        EXPECT(lkb::lk_allowed(s) && s.miss == 0);
        lkb::lk_after_step(s, true, 16, 6, 16, 256);   // 5 of 16: the RULER case
        EXPECT(!lkb::lk_allowed(s) && s.off == 16 && s.miss == 1);
        for (int i = 0; i < 15; i++) lkb::lk_after_step(s, false, 7, 8, 16, 256);  // drafter steps count down
        EXPECT(!lkb::lk_allowed(s) && s.off == 1);
        lkb::lk_after_step(s, false, 7, 3, 16, 256);
        EXPECT(lkb::lk_allowed(s));
        lkb::lk_after_step(s, true, 16, 1, 16, 256);   // second failure in a row: 32 steps
        EXPECT(s.off == 32 && s.miss == 2);
        for (int i = 0; i < 32; i++) lkb::lk_after_step(s, false, 7, 8, 16, 256);
        for (int k = 3; k <= 8; k++) {  // later failures double up to the cap
            lkb::lk_after_step(s, true, 16, 2, 16, 256);
            EXPECT(s.off == std::min(256, 16 << (k - 1)));
            while (s.off) lkb::lk_after_step(s, false, 7, 8, 16, 256);
        }
        lkb::lk_after_step(s, true, 16, 17, 16, 256);  // a full accept ends the run of failures
        EXPECT(s.miss == 0 && lkb::lk_allowed(s));
        lkb::lk_after_step(s, true, 16, 3, 16, 256);
        EXPECT(s.off == 16);
        while (s.off) lkb::lk_after_step(s, false, 7, 8, 16, 256);
        lkb::lk_after_step(s, true, 16, 10, 16, 256);  // 9 of 16: not a failure, ends the run
        EXPECT(s.miss == 0 && lkb::lk_allowed(s));
        lkb::lk_after_step(s, true, 16, 2, 16, 256);   // so the next failure starts at the base again
        EXPECT(s.off == 16 && s.miss == 1);
        lkb::LkAdapt z;                                 // base 0: back-off disabled
        lkb::lk_after_step(z, true, 16, 1, 0, 256);
        EXPECT(lkb::lk_allowed(z));
        lkb::LkAdapt big;                               // long runs of failures do not overflow
        for (int i = 0; i < 100; i++) lkb::lk_after_step(big, true, 16, 1, 16, 256);
        EXPECT(big.off == 256 && big.miss == 20);
    }
    if (fails) return 1;
    printf("lk_budget_unit: ok\n");
    return 0;
}
