// Exercise the same specialization selector as the slot/window kernel launch, without CUDA.
#include "flash/slot_down.h"
#include <cstdio>
#include <cstring>

int main() {
    struct Case { int wf; bool int8; int kernel; const char* label; };
    const Case cases[] = {
        {0, false, 0, ""},  // linear INT4 with FP16 scales: keep the tunable kernels
        {1, true, 1, "INT8"},
        {1, false, 1, "NF4"},
        {4, false, 4, "INT6"},
        {5, false, 5, "kf"},
    };
    for (auto c : cases) {
        int kernel = 0;
        const bool record = slot_down_record(c.wf, [&]<int WF>() { kernel = WF; });
        if (record != (c.kernel != 0) || kernel != c.kernel ||
            (record && std::strcmp(slot_down_label(c.wf, c.int8), c.label))) {
            std::fprintf(stderr, "wf=%d int8=%d: record=%d kernel=%d label=%s\n",
                         c.wf, c.int8, record, kernel, record ? slot_down_label(c.wf, c.int8) : "-");
            return 1;
        }
    }
}
