// Weight and activation layouts of Muse Glimmer 1.5, and the host reference (kernels/, tools/glimmer/go_bench.cu).
// Weights (INT4, group 256, value = (q + offset) * scale, q 0..15). A byte holds two rows and needs ONE logic operation
// per row to become int8: the low nibble (row g) is q itself, the high one (row g + 8) is q ^ 8 and enters in place as
// 16 (q - 8), so that row's scale is scale / 16 and its offset is offset + 8.
//   tile = 16 rows; chunk = 64 columns = 512 bytes: 16 bytes per lane. Lane = 4 g + t; its word 2 s + h (s, h = 0, 1)
//   holds columns 32 s + 16 h + 4 t + e in byte e: the A fragment of one m16n8k32 step per two words.
//   scales: per tile and group 8 x {scale / grid, offset (row g), the same of row g + 8}, fp16: 64 bytes.
//   grid: per row a power of two, as small as its weights allow: scale * 127 * sum |q + offset| of every group stays below 2^22 grid
//   units, so no activation can overflow a term.
// Activations (INT8, one scale per token): chunk of 64 columns = 4 slots of 16 bytes; byte 16 t + 4 j + e = column
// 16 j + 4 t + e: slot t is the B fragment of lane t for two k32 steps.
//   sums: [group][token] sum of the int8 values of 256 columns (fp32, exact); sx: [token] scale.
// Result: y = sx * grid * sum over groups of round(scale / grid * (sum q x + offset * sums)): every group's term is rounded to an
// integer in one fixed way (`term` in kernels/format.cuh) and added as int32. So a row's bits do not depend on the kernel, on
// how the columns are shared among blocks, on the number of rows, or on the card that computes them.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#define GL_HD __host__ __device__ __forceinline__
#else
#define GL_HD inline
#endif

namespace gl {

constexpr int GRP = 256;                      // weight group (columns)
constexpr uint32_t MAGIC_BITS = 0x4B400000u;  // 1.5 * 2^23: an int32 sum started here is a float; |sum| < 2^22
constexpr float MAGIC = 12582912.f;
static_assert(256 * 128 * 127 < (1 << 22), "the sum of a group fits the magic constant");

// Rows of HID fp32 values (the residual, the norms' weights): thread j of 416 has columns 16 j .. 16 j + 15. In memory the first four values of a warp's 32 threads lie together, then their
// second four, ..: a load or store instruction of the warp is 512 contiguous bytes. A store costs by the lines it touches: 26 KB of a row take one SM 830 cycles, with a thread's 64 bytes together 2,420
constexpr int f32_at(int col) { return col / 512 * 512 + col % 16 / 4 * 128 + col % 512 / 16 * 4 + col % 4; }
GL_HD constexpr int x_pos(int k) { return (k & ~63) | ((k >> 2) & 3) << 4 | ((k >> 4) & 3) << 2 | (k & 3); }

inline float h2f(uint16_t h) {   // fp16 -> fp32
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) { f = (float)m * 0x1p-24f; uint32_t b; memcpy(&b, &f, 4); b |= s; memcpy(&f, &b, 4); return f; }
    const uint32_t b = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | m << 13;
    memcpy(&f, &b, 4);
    return f;
}

inline uint16_t f2h_rn(float f) {   // rounded to even, in fp16's normal range; smaller values: 0, larger ones: its largest, 65,504
    uint32_t b;
    memcpy(&b, &f, 4);
    if ((b >> 23 & 255) < 113) return 0;
    if ((b & 0x7fffffffu) > 0x477fe000u) return (uint16_t)((b >> 16 & 0x8000) | 0x7bff);
    b += 0xfff + (b >> 13 & 1);
    return (uint16_t)((b >> 16 & 0x8000) | (((b >> 23 & 255) - 112) << 10) | (b >> 13 & 1023));
}
inline uint16_t f2h(float f) {   // exact values of fp16's normal range (scales over a power of two), and 0
    uint32_t b;
    memcpy(&b, &f, 4);
    return b << 1 ? (uint16_t)((b >> 16 & 0x8000) | (((b >> 23 & 255) - 112) << 10) | (b >> 13 & 1023)) : 0;
}

// source: the checkpoint's rows (low nibble = even column) -> tiles. rowmap(r): checkpoint row stored as matrix row r
// (or < 0: a row of zeros)
struct Src { const uint8_t* q; const uint16_t *s, *o; };   // packed [N][K / 2], scale and offset [N][K / 256] (fp16 bits)

template <class RowMap>
inline void pack(int N, int K, RowMap rowmap, uint8_t* w, uint16_t* sc, float* grid /* [N] */) {
    const int G = K / GRP, C = K / 64;
#pragma omp parallel for
    for (int tile = 0; tile < N / 16; tile++)
        for (int half = 0; half < 2; half++)
            for (int g = 0; g < 8; g++) {
                int row = 0;
                const Src src = rowmap(tile * 16 + half * 8 + g, row);
                uint8_t* tw = w + (size_t)tile * C * 512;
                for (int k = 0; k < K; k++) {
                    const int nib = src.q ? ((src.q[(size_t)row * (K / 2) + k / 2] >> (4 * (k & 1))) & 15) ^ (half * 8) : 0;
                    const int c = k >> 6, t = (k >> 2) & 3, wd = (k >> 4) & 3, e = k & 3;
                    uint8_t* b = tw + c * 512 + (g * 4 + t) * 16 + wd * 4 + e;
                    *b = half ? (uint8_t)((*b & 0x0f) | nib << 4) : (uint8_t)nib;   // half 0 first: writes the byte
                }
                float top = 0.f;
                for (int i = 0; i < G && src.q; i++) {
                    const uint8_t* p = src.q + (size_t)row * (K / 2) + i * (GRP / 2);
                    const float o = h2f(src.o[(size_t)row * G + i]);
                    int n[16] = {};
                    for (int k = 0; k < GRP / 2; k++) n[p[k] & 15]++, n[p[k] >> 4]++;
                    float a = 0.f;
                    for (int v = 0; v < 16; v++) a += n[v] * fabsf(v + o);
                    top = std::max(top, a * 127.f * h2f(src.s[(size_t)row * G + i]));
                }
                const float gr = grid[tile * 16 + half * 8 + g] = top > 0.f ? exp2f(ceilf(log2f(top * 1.0001f)) - 22.f) : 1.f;
                for (int i = 0; i < G; i++) {
                    uint16_t* d = sc + ((size_t)tile * G + i) * 32 + g * 4 + half * 2;
                    d[0] = src.q ? f2h(h2f(src.s[(size_t)row * G + i]) / gr) : 0;
                    d[1] = src.q ? src.o[(size_t)row * G + i] : 0;
                }
            }
}

// Rows of fp32 values as an INT4 module of the checkpoint's kind: a scale and an offset per row and 256 columns
struct Int4Rows {
    int n, K;
    std::vector<uint8_t> q;
    std::vector<uint16_t> s, o;
    Int4Rows(int n_, int K_) : n(n_), K(K_), q((size_t)n_ * K_ / 2), s((size_t)n_ * K_ / GRP), o(s.size()) {}
    void put(int row, int g, const float* v) {               // columns g * 256 ..
        const auto [lo, hi] = std::minmax_element(v, v + GRP);
        const uint16_t s2 = f2h_rn(std::max((*hi - *lo) / 15.f, 0x1p-14f)), o2 = f2h_rn(*lo / h2f(s2));
        const float inv = 1.f / h2f(s2), of = h2f(o2);
        s[(size_t)row * (K / GRP) + g] = s2, o[(size_t)row * (K / GRP) + g] = o2;
        uint8_t* b = &q[((size_t)row * K + g * GRP) / 2];
        auto code = [&](float x) { return std::clamp((int)lrintf(x * inv - of), 0, 15); };
        for (int i = 0; i < GRP / 2; i++) b[i] = (uint8_t)(code(v[2 * i]) | code(v[2 * i + 1]) << 4);
    }
};

// host reference of one output row straight from the checkpoint's arrays: exact integer sums, fp64 afterwards
inline void ref_row(const Src& src, int row, int K, const int8_t* xi /* [T][K], column order */, const float* sx, int T, double* y) {
    const int G = K / GRP;
    std::vector<int8_t> q(K);
    for (int k = 0; k < K; k++) q[k] = (int8_t)((src.q[(size_t)row * (K / 2) + k / 2] >> (4 * (k & 1))) & 15);
    for (int t = 0; t < T; t++) {
        const int8_t* x = xi + (size_t)t * K;
        double a = 0;
        for (int g = 0; g < G; g++) {
            int32_t p = 0, s = 0;
            for (int k = g * GRP; k < (g + 1) * GRP; k++) p += (int32_t)q[k] * x[k], s += x[k];
            a += (double)h2f(src.s[(size_t)row * G + g]) * ((double)p + (double)h2f(src.o[(size_t)row * G + g]) * s);
        }
        y[t] = a * sx[t];
    }
}

}  // namespace gl
