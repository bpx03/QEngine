// The basis of the drafts' screen (src/models/glimmer/drafter_basis.h) and the INT4 rounding of the head in it (format.h). No GPU:
//   cd src/models/glimmer && g++ -std=c++20 -O2 -o /tmp/gb ../../../tests/glimmer_basis_unit.cpp drafter_basis.cpp && /tmp/gb [DRAFTER/model.safetensors]
// With the checkpoint's file: the basis was made for it
#include "../src/models/glimmer/drafter_basis.h"
#include "../src/models/glimmer/format.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>

using namespace gl;
static int failed = 0;
static void res(const char* what, bool ok) { printf("%-100s %s\n", what, ok ? "OK" : "FAILED"), failed += !ok; }

int main(int argc, char** argv) {
    const DraftBasis* b = draft_basis();
    res("the program holds a basis of whole groups for rows of 6,656", !memcmp(b->magic, "GLBASIS1", 8) && b->width == 6656 && b->rank > 0 && b->rank % GRP == 0);
    if (failed) return 1;
    const int R = b->rank, H = b->width;
    std::vector<float> p((size_t)R * H);
    for (size_t i = 0; i < p.size(); i++) {
        uint16_t s, o;
        memcpy(&s, b->scales() + i / GRP * 2, 2), memcpy(&o, b->offsets() + i / GRP * 2, 2);
        p[i] = (((uint8_t)b->codes()[i / 2] >> 4 * (i & 1) & 15) + h2f(o)) * h2f(s);
    }
    double len = 0, cross = 0;
    for (int i = 0; i < R; i++) for (int j = i; j < R; j += i % 16 ? R : 1) {   // every length, the angles of every sixteenth row
        double a = 0;
        for (int k = 0; k < H; k++) a += (double)p[(size_t)i * H + k] * p[(size_t)j * H + k];
        if (i == j) len = std::max(len, fabs(a - 1)); else cross = std::max(cross, fabs(a));
    }
    printf("rows: length off by at most %.3f, largest product of two %.3f\n", len, cross);
    res("its rows are orthonormal, but for their rounding", len < 0.05 && cross < 0.05);

    // the mark does not depend on how the tensors are cut
    std::vector<uint32_t> w(1000);
    std::mt19937 rng(3);
    for (auto& x : w) x = rng();
    uint64_t at = 0, a2 = 0;
    const uint64_t one = mark_add(0, at, w.data(), 4000);
    res("the checkpoint's mark is one of all words in a row", mark_add(mark_add(0, a2, w.data(), 1000), a2, w.data() + 250, 3000) == one && one);
    if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary);
        uint64_t n = 0;
        f.read((char*)&n, 8);
        std::string head(f ? n : 0, 0);
        f.read(head.data(), n);
        uint64_t mark = 0, pos = 0;
        for (const char* t : MARK_TENSORS) {
            const size_t i = head.find("\"" + std::string(t) + "\""), k = i == std::string::npos ? i : head.find("data_offsets", i);
            if (k == std::string::npos) { res("the checkpoint has the tensors of the mark", false); return 1; }
            const char* q = strchr(head.c_str() + k, '[') + 1;
            char* e;
            const size_t from = strtoull(q, &e, 10), to = strtoull(e + 1, nullptr, 10);
            std::vector<char> d(to - from);
            f.seekg(8 + n + from), f.read(d.data(), d.size());
            mark = mark_add(mark, pos, d.data(), d.size());
        }
        res("the basis belongs to this checkpoint", mark == b->drafter);
    }

    // INT4 rows: every value within half a step of its group, whatever the group's range
    Int4Rows m(4, 1024);
    double worst = 0;
    for (int r = 0; r < 4; r++) for (int g = 0; g < 4; g++) {
        float v[GRP];
        for (float& x : v) x = ((int)(rng() % 20001) - 10000) * 1e-4f * powf(10.f, -(float)r) + (g == 1 ? 0.3f : 0.f);
        if (g == 3) for (float& x : v) x = 0.f;
        m.put(r, g, v);
        for (int i = 0; i < GRP; i++) {
            const size_t at = (size_t)r * 1024 + g * GRP + i;
            const float s = h2f(m.s[r * 4 + g]), y = ((m.q[at / 2] >> 4 * (at & 1) & 15) + h2f(m.o[r * 4 + g])) * s;
            worst = std::max(worst, (double)fabsf(y - v[i]) / s);
        }
    }
    printf("INT4 rows: largest error %.3f of a step\n", worst);
    res("rounded rows lie within a step's half, but for the scale's own rounding", worst < 0.52);

    // the rounding to fp16 itself: near a value of the normal range as it should be, 0 below it, 65,504 above
    double off = 0;
    for (int i = 0; i < 200000; i++) {
        const float x = ldexpf(1.f + (float)(rng() % 8388608) / 8388608.f, (int)(rng() % 29) - 14) * (rng() & 1 ? 1.f : -1.f);
        if (fabsf(x) <= 65504.f) off = std::max(off, (double)fabsf(h2f(f2h_rn(x)) - x) / fabsf(x));
    }
    res("fp16: within half a step of every normal value", off <= 0x1p-11);
    res("fp16: 0 for what is smaller (the offset of a group whose lowest value is -1e-6: before, -64,448)", !f2h_rn(-1e-6f / 0.067f) && !f2h_rn(1e-9f) && !f2h_rn(0.f) && h2f(f2h_rn(0x1p-14f)) == 0x1p-14f);
    res("fp16: the largest for what is larger", h2f(f2h_rn(70000.f)) == 65504.f && h2f(f2h_rn(-1e9f)) == -65504.f && h2f(f2h_rn(65504.f)) == 65504.f);
    float near0[GRP];
    for (int i = 0; i < GRP; i++) near0[i] = i ? i * 1e-3f : -1e-6f;
    Int4Rows line(1, GRP);
    line.put(0, 0, near0);
    double most = 0;
    for (int i = 0; i < GRP; i++) most = std::max(most, (double)fabsf(((line.q[i / 2] >> 4 * (i & 1) & 15) + h2f(line.o[0])) * h2f(line.s[0]) - near0[i]) / h2f(line.s[0]));
    res("a group whose lowest value is just below 0: every value within half a step", most < 0.52);
    printf(failed ? "%d cases FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
