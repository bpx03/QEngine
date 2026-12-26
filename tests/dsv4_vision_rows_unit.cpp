// The rows of images in DeepSeek's engine (src/models/dsv4/vision_rows.h): found by their ids, kept while the last requests need them, given up in the order of their last use. No GPU:
//   g++ -std=c++20 -O1 -I src -o /tmp/di tests/dsv4_vision_rows_unit.cpp && /tmp/di
#include <cstdio>
#include "models/dsv4/vision_rows.h"
using namespace dsv4;
static int bad = 0;
static void res(const char* what, bool ok) { bad += !ok; printf("%-110s %s\n", what, ok ? "ok" : "FAILED"); }
int main() {
    constexpr int W = 4;
    auto ids = [](int img, int n) { std::vector<int> v; for (int i = 0; i < n; i++) v.push_back(IMG_TOKEN + img * 1000 + i); return v; };
    auto rows = [](int img, int n) { std::vector<uint16_t> v; for (int i = 0; i < n * W; i++) v.push_back((uint16_t)(img * 100 + i)); return v; };
    ImageRows s(W, 100 * W * 2);   // room for 100 rows
    auto put = [&](std::initializer_list<int> imgs, int n) { std::vector<int> a; std::vector<uint16_t> r; for (int g : imgs) { auto x = ids(g, n); auto y = rows(g, n); a.insert(a.end(), x.begin(), x.end()); a.push_back(0); r.insert(r.end(), y.begin(), y.end()); } s.add(a.data(), r.data(), (int)a.size()); };
    auto right = [&](int g, int n) { auto a = ids(g, n); auto r = rows(g, n); for (int i = 0; i < n; i++) if (!s.row(a.data(), i) || memcmp(s.row(a.data(), i), &r[i * W], W * 2)) return false; return true; };
    const std::vector<int> text{1, 2, 129279};
    res("empty: text has all it needs, an image position has not", s.empty() && s.missing(text.data(), 3) == -1 && s.missing(ids(1, 1).data(), 1) == 0);
    put({1}, 40), put({2}, 40);
    res("two images, every row found by its id", right(1, 40) && right(2, 40) && s.bytes() == 80 * W * 2);
    put({1}, 40);
    res("the same rows again: kept once", s.bytes() == 80 * W * 2 && right(1, 40));
    put({3}, 40);
    res("no room: the one used longest ago goes (2, as 1 was used again)", !s.row(ids(2, 1).data(), 0) && right(1, 40) && right(3, 40));
    std::vector<int> mix = text; mix.push_back(ids(1, 1)[0]); mix.push_back(7); mix.push_back(ids(2, 5)[4]);
    res("missing() names the first position without a row", s.missing(mix.data(), (int)mix.size()) == 5);
    put({1, 4, 5}, 40);
    res("a request larger than the room keeps all of its own rows", right(1, 40) && right(4, 40) && right(5, 40) && !s.row(ids(3, 1).data(), 0));
    put({6}, 10);
    res("an image that two requests brought: gone only with the last of them", right(6, 10) && !s.row(ids(4, 1).data(), 0) && s.bytes() == 10 * W * 2);
    put({7}, 30), put({8}, 30), put({7, 8}, 30), put({9}, 40);
    res("rows that lay in two runs stay together for the request that needs both", right(7, 30) && right(8, 30) && right(9, 40));
    {   // two positions with the same id (30 bits: with 100,000 positions some always do), in one image and in two
        ImageRows t(W, 100 * W * 2);
        const int A = IMG_TOKEN + 5, B = IMG_TOKEN + 6, C = IMG_TOKEN + 7, p[] = {9, A, B, A, C, 9, 9, C, A, 9};
        const int q[] = {A, B, A, C, 0, C, A, 0};
        const uint16_t r[] = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6};
        t.add(q, r, 8);
        int k = 0; bool ok = t.missing(p, 10) == -1;
        for (int i = 0; i < 10; i++) if (p[i] >= IMG_TOKEN) k++, ok = ok && t.row(p, i) && t.row(p, i)[0] == k;
        res("the same id at several positions: every position has its own row", ok && k == 6);
    }
    puts(bad ? "FAILED" : "all passed");
    return bad != 0;
}
