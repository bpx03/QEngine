// The basis of the drafts' screen, decoded once from its text
#include "drafter_basis.h"
#include <vector>

static const char* const TEXT[] = {
#include "drafter_basis.inc"
};

const gl::DraftBasis* gl::draft_basis() {
    static const std::vector<uint64_t> data = [] {
        std::vector<uint64_t> v;
        size_t n = 0;
        for (const char* t : TEXT) n += strlen(t);
        v.resize(n / 4 * 3 / 8 + 2);
        unsigned char* o = reinterpret_cast<unsigned char*>(v.data());
        auto six = [](char c) { return c >= 'a' ? c - 'a' + 26 : c >= 'A' ? c - 'A' : c >= '0' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : 0; };
        for (const char* t : TEXT) for (; *t; t += 4, o += 3) {
            const unsigned w = six(t[0]) << 18 | six(t[1]) << 12 | six(t[2]) << 6 | six(t[3]);
            o[0] = (unsigned char)(w >> 16), o[1] = (unsigned char)(w >> 8), o[2] = (unsigned char)w;
        }
        return v;
    }();
    return reinterpret_cast<const DraftBasis*>(data.data());
}
