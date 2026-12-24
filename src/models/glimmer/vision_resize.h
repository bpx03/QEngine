// The checkpoint's resize: the Lanczos filter (3 lobes, widened when shrinking) of 8-bit pixels in fixed point, columns first and
// rounded to 8 bits in between: the same bytes as Pillow's Image.resize(LANCZOS), which the processor uses, on several threads.
// Host only.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>

namespace glv {

// f(first, last) on up to n threads. Fewer when the system gives no more; an exception of any of them is thrown here, after all ended
template <class F> void on_threads(int n, int items, F&& f) {
    n = std::max(1, std::min(n, items));
    std::vector<std::exception_ptr> err(n);
    auto part = [&](int i) { try { f((int)((int64_t)items * i / n), (int)((int64_t)items * (i + 1) / n)); } catch (...) { err[i] = std::current_exception(); } };
    std::vector<std::thread> th;
    th.reserve(n);
    int i = 1;
    try { for (; i < n; i++) th.emplace_back(part, i); } catch (const std::system_error&) {}
    for (int j = i; j < n; j++) part(j);
    part(0);
    for (auto& t : th) t.join();
    for (auto& e : err) if (e) std::rethrow_exception(e);
}

struct Taps {
    int n = 0;                                  // most taps of a pixel
    std::vector<int> first, count;
    std::vector<int32_t> w;                     // [out][n], 22 bits after the point
    Taps(int in, int out) {
        const double scale = (double)in / out, f = std::max(scale, 1.0), sup = 3.0 * f;
        n = (int)std::ceil(sup) * 2 + 1;
        first.resize(out), count.resize(out), w.assign((size_t)out * n, 0);
        std::vector<double> k(n);
        const double pi = 3.14159265358979323846;
        auto sinc = [&](double x) { return x == 0 ? 1.0 : std::sin(x * pi) / (x * pi); };
        for (int i = 0; i < out; i++) {
            const double c = (i + 0.5) * scale;
            const int a = std::max((int)(c - sup + 0.5), 0), b = std::min((int)(c + sup + 0.5), in);
            double s = 0;
            for (int j = a; j < b; j++) {
                const double x = (j - c + 0.5) * (1.0 / f);
                k[j - a] = x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0;
                s += k[j - a];
            }
            first[i] = a, count[i] = b - a;
            for (int j = 0; j < b - a; j++) { const double v = (s != 0 ? k[j] / s : k[j]) * (1 << 22); w[(size_t)i * n + j] = (int32_t)(v < 0 ? v - 0.5 : v + 0.5); }
        }
    }
};
inline uint8_t clip8(int32_t v) { v >>= 22; return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

// RGB [h][w][3] -> [oh][ow][3]
inline void resize(const uint8_t* in, int w, int h, uint8_t* out, int ow, int oh, int threads) {
    std::vector<uint8_t> mid;
    const uint8_t* src = in;
    int y0 = 0;
    const Taps ty(h, oh);
    if (ow != w) {
        y0 = oh == h ? 0 : ty.first[0];
        const int y1 = oh == h ? h : ty.first[oh - 1] + ty.count[oh - 1];
        const Taps tx(w, ow);
        uint8_t* dst = out;
        if (oh != h) mid.resize((size_t)(y1 - y0) * ow * 3), dst = mid.data();
        on_threads(threads, y1 - y0, [&](int a, int b) {
            for (int y = a; y < b; y++) {
                const uint8_t* s = in + (size_t)(y + y0) * w * 3;
                uint8_t* d = dst + (size_t)y * ow * 3;
                for (int x = 0; x < ow; x++) {
                    const int32_t* k = &tx.w[(size_t)x * tx.n];
                    const uint8_t* p = s + (size_t)tx.first[x] * 3;
                    int32_t r = 1 << 21, g = 1 << 21, bl = 1 << 21;
                    for (int j = 0, m = tx.count[x]; j < m; j++) r += p[3 * j] * k[j], g += p[3 * j + 1] * k[j], bl += p[3 * j + 2] * k[j];
                    d[3 * x] = clip8(r), d[3 * x + 1] = clip8(g), d[3 * x + 2] = clip8(bl);
                }
            }
        });
        src = dst;
    }
    if (oh == h) { if (ow == w) std::copy(in, in + (size_t)w * h * 3, out); return; }
    on_threads(threads, oh, [&](int a, int b) {
        std::vector<int32_t> acc((size_t)ow * 3);
        for (int y = a; y < b; y++) {
            std::fill(acc.begin(), acc.end(), 1 << 21);
            for (int j = 0; j < ty.count[y]; j++) {
                const uint8_t* s = src + (size_t)(ty.first[y] + j - y0) * ow * 3;
                const int32_t k = ty.w[(size_t)y * ty.n + j];
                for (int x = 0; x < ow * 3; x++) acc[x] += s[x] * k;
            }
            uint8_t* d = out + (size_t)y * ow * 3;
            for (int x = 0; x < ow * 3; x++) d[x] = clip8(acc[x]);
        }
    });
}

// (rows, columns) of cells of 28 pixels (`cell`; 56: a pair of video frames): the pair around the image's own size (shrunk to max_tokens cells when larger) whose shape
// is nearest to the image's; the first of equals in the order floor / floor, floor / ceil, ceil / floor, ceil / ceil
inline void cells(int w, int h, int max_tokens, int& rows, int& cols, int cell = 28) {
    double ch = h / (double)cell, cw = w / (double)cell;
    const double r = cw / ch;
    if (ch * cw > max_tokens) ch = std::sqrt(max_tokens / r), cw = ch * r;
    double best = 1e300;
    rows = cols = 0;
    for (int a : {(int)std::floor(ch), (int)std::ceil(ch)})
        for (int b : {(int)std::floor(cw), (int)std::ceil(cw)}) {
            if (a < 1 || b < 1 || (int64_t)a * b > max_tokens) continue;
            const double d = std::fabs((double)a / b - (double)h / w);
            if (d < best) best = d, rows = a, cols = b;
        }
    if (!rows) rows = std::max(1, (int)std::nearbyint(ch)), cols = std::max(1, (int)std::nearbyint(cw));
}

}  // namespace glv
