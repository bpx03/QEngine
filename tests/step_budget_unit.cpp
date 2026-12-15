#include <algorithm>
#include <cstdio>
#include <vector>

#include "flash/step_budget.h"

static int fails = 0;
#define EXPECT(c) \
    do { if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; } } while (0)

static void write_slot(std::vector<int>& buf, int slot, int cnt, int tok) {
    for (int t = 0; t < cnt; t++) buf[(size_t)flashstep::offset(slot) + t] = tok + t;
}

int main() {
    EXPECT(flashstep::kRows == 64 && flashstep::kStride == 64 && flashstep::kDrafts == 63);
    EXPECT(flashstep::kRows <= flashstep::kStride);

    for (int rows = 1; rows <= flashstep::kRows; rows++)
        for (int lim = 0; lim <= 64; lim++) {
            const int n = flashstep::tokens(rows, lim);
            EXPECT(flashstep::fits(n));
            EXPECT(n >= 1 && n <= rows);
            EXPECT(!flashstep::overlaps(0, n));
            EXPECT(!flashstep::overlaps(3, n));
        }

    {
        std::vector<int> buf((size_t)flashstep::kStride * 4, -1);
        const int n = flashstep::tokens(flashstep::kRows, 55);
        EXPECT(n == 56);
        for (int slot = 0; slot < 4; slot++) write_slot(buf, slot, n, 1000 * slot);
        for (int slot = 0; slot < 4; slot++)
            for (int t = 0; t < flashstep::kStride; t++) {
                const int got = buf[(size_t)flashstep::offset(slot) + t];
                if (t < n) EXPECT(got == 1000 * slot + t);
                else EXPECT(got == -1);
            }
    }

    {
        std::vector<int> buf((size_t)flashstep::kStride * 2, -1);
        buf[(size_t)flashstep::kStride] = 4242;
        EXPECT(flashstep::overlaps(0, flashstep::kStride + 1));
        EXPECT(!flashstep::fits(flashstep::kStride + 1));
        write_slot(buf, 0, flashstep::kStride + 1, 7);
        EXPECT(buf[(size_t)flashstep::kStride] == 7 + flashstep::kStride);
    }

    EXPECT(flashstep::accepted(flashstep::kRows + 1, 64) == flashstep::kDrafts);
    EXPECT(flashstep::tokens(flashstep::kRows + 1, 64) == flashstep::kStride);
    for (int rows = flashstep::kRows + 1; rows <= 4096; rows += 511)
        EXPECT(flashstep::tokens(rows, 4096) == flashstep::kStride);

    EXPECT(flashstep::accepted(64, 3) == 3 && flashstep::tokens(64, 3) == 4);
    EXPECT(flashstep::accepted(64, 0) == 0 && flashstep::tokens(64, 0) == 1);
    EXPECT(flashstep::accepted(1, 63) == 0 && flashstep::tokens(1, 63) == 1);

    if (fails) {
        printf("step_budget_unit: %d failures\n", fails);
        return 1;
    }
    printf("step_budget_unit: ok\n");
    return 0;
}
