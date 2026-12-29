#pragma once
// Where a multimodal prompt's image rows go in the image table (img_table.h): host only, no CUDA headers, so the C APIs that
// keep CUDA out (src/models/mistral5/capi.cpp) include it alone.
#include <algorithm>
#include <utility>
#include <vector>

namespace qe_img {

// the first table row of a gap of `n` rows that the image prompts in flight leave (`used`: their [first row, row count),
// any order; empty spans ignored), else the row after the last of them. So the table grows with the rows in flight, not with
// the number of image requests (before: always after the highest row in flight, so overlapping requests pushed it up for
// as long as the overlap lasted). The 27B engine has the same rule (Engine::img_range). Placed in a gap, base + n stays at or
// below a span's start, so a grow is only needed for the fallback, where rows [0, base) are all that must be kept (grow's keep).
inline int first_gap(std::vector<std::pair<int, int>> used, int n) {
    std::sort(used.begin(), used.end());
    int base = 0;
    for (auto& [a, k] : used) {
        if (k <= 0) continue;
        if (base + n <= a) break;
        base = std::max(base, a + k);
    }
    return base;
}

// image rows among the first `n` ids of a prompt (ids >= first_id: common.h kImgToken)
inline int image_rows(const int* ids, int n, int first_id) {
    int c = 0;
    for (int i = 0; i < n; i++) c += ids[i] >= first_id;
    return c;
}
// the device ids of a prompt whose image rows start at table row `base`: image positions (>= first_id) in their order. The rows before
// `from` are in the caches and never read: their images have no table row and become `pad`, a token of text, so that no id of a prompt
// can name a row that is not its own
inline void dev_ids(const int* ids, int n, int from, int base, int first_id, int pad, std::vector<int>& out) {
    out.assign(ids, ids + n);
    for (int i = 0, j = 0; i < n; i++)
        if (ids[i] >= first_id) out[i] = i < from ? pad : first_id + base + j++;
}

}  // namespace qe_img
