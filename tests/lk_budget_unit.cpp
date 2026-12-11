#include "lk_budget.h"
#include <cstdio>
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
    if (fails) return 1;
    printf("lk_budget_unit: ok\n");
    return 0;
}
