// Weight and value layouts of the image tower; host and device (vision_kernels.cuh, vision.cu, tests).
// Matrix = blocks of 128 rows = 8 tiles of 16 rows; a block = chunks of 64 columns; a chunk = its 8 tiles one after another (so what a
// kernel loads per stage is one run of bytes); a tile's chunk = the codes of its 32 lanes, then its scales. Lane =
// 4 g + t reads what one warp lane needs as the A fragments (rows g and g + 8) of four m16n8k16 steps; column of step s, half h,
// element e = 16 t + 4 s + 2 h + e, so that lane t finds its B fragments as 32 bytes in the plain order of a patch's values, and
// needs the scales of one group of 32 columns (t / 2) only.
//   W_I4   16 bytes a lane: word s, nibble (row / 8 + 2 h) + 4 e; scales 8 bytes per (g, group): {scale, minimum} of g and g + 8
//   W_I8   32 bytes a lane: word 2 s + h, byte 2 e + row / 8, stored + 128; scales 4 bytes per (g, group): g and g + 8
//   W_F16  64 bytes a lane: halves 16 s + ..: word (row / 8 + 2 h) of the step, element e
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define GLV_HD __host__ __device__ __forceinline__
#else
#define GLV_HD inline
#endif

namespace glv {

enum { W_I4 = 0, W_I8 = 1, W_F16 = 2 };
constexpr int code_lane(int wt) { return 16 << wt; }
constexpr int code_bytes(int wt) { return 512 << wt; }
constexpr int scale_lane(int wt) { return wt == W_I4 ? 8 : wt == W_I8 ? 4 : 0; }
constexpr int tile_bytes(int wt) { return code_bytes(wt) + 16 * scale_lane(wt); }
constexpr int BLOCK_ROWS = 128;
GLV_HD size_t tile_at(int wt_tile_bytes, int chunks, int tile, int chunk) { return (((size_t)(tile >> 3) * chunks + chunk) * 8 + (tile & 7)) * wt_tile_bytes; }
constexpr size_t mat_bytes(int wt, int rows, int cols) { return (size_t)(rows / 16) * (cols / 64) * tile_bytes(wt); }

// values: strips of 64 patches; [strip][16 heads][12 groups of 8 dimensions][32 lanes][16 halves]: lane (g, t) holds dimension g,
// patches 16 i + 8 h + 2 t + e
GLV_HD size_t val_pos(int patch, int dim) {
    const int d = dim % 96, k = patch & 63;
    return ((size_t)(patch >> 6) * 16 + dim / 96) * 6144 + (d >> 3) * 512 + (((d & 7) * 4 + ((k >> 1) & 3)) * 16 + (k >> 4) * 4 + ((k >> 3) & 1) * 2 + (k & 1));
}

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t b;
    float f;
    if (e == 0) { f = (float)m * 0x1p-24f; memcpy(&b, &f, 4); b |= s; }
    else b = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | m << 13;
    memcpy(&f, &b, 4);
    return f;
}
inline uint16_t f2h(float f) {   // round to nearest even
    uint32_t b;
    memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000, a = b & 0x7fffffff;
    if (a >= 0x477ff000) return (uint16_t)(s | 0x7c00);
    if (a < 0x38800000) { float x; memcpy(&x, &a, 4); x = x * 0x1p24f + 8388608.f; uint32_t r; memcpy(&r, &x, 4); return (uint16_t)(s | (r - 0x4b000000)); }
    const uint32_t m = a - 0x38000000, r = m >> 13, rest = m & 0x1fff;
    return (uint16_t)(s | (r + (rest > 0x1000 || (rest == 0x1000 && (r & 1)))));
}
inline float bf2f(uint16_t v) { const uint32_t b = (uint32_t)v << 16; float f; memcpy(&f, &b, 4); return f; }

// one checkpoint matrix (or a part of its rows)
struct Src {
    const uint8_t* q = nullptr;                             // W_I4: [N][K / 2], low nibble = even column; W_I8: int8 [N][K]
    const uint16_t *s = nullptr, *o = nullptr;              // [N][K / 32] fp16 scale, minimum
    const uint16_t* bf = nullptr;                           // W_F16: bf16 [N][K]
    const float* f = nullptr;                               // W_F16, instead of bf
};
// tiles [t0, t1) of a matrix with K columns; row(r): the checkpoint row stored as matrix row r; col0: skipped columns
template <class Row> void pack_tiles(int wt, const Src& a, int K, int t0, int t1, Row&& row, char* w) {
    const int C = K / 64, TB = tile_bytes(wt), CB = code_bytes(wt), CL = code_lane(wt);
    for (int tl = t0; tl < t1; tl++)
        for (int i = 0; i < 16; i++) {
            const size_t r = row(tl * 16 + i);
            const int g = i & 7, half = i >> 3;
            for (int c = 0; c < C; c++) {
                char* d = w + tile_at(TB, C, tl, c);
                for (int x = 0; x < 64; x++) {
                    const int t = x >> 4, s = (x >> 2) & 3, h = (x >> 1) & 1, e = x & 1, k = c * 64 + x;
                    uint8_t* l = reinterpret_cast<uint8_t*>(d) + (g * 4 + t) * CL;
                    if (wt == W_I4) {
                        const int nib = half + 2 * h + 4 * e, v = (a.q[r * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
                        uint8_t& b = l[s * 4 + nib / 2];
                        b = (uint8_t)(nib & 1 ? (b & 0x0f) | v << 4 : (b & 0xf0) | v);
                    } else if (wt == W_I8) l[s * 8 + h * 4 + e * 2 + half] = (uint8_t)(a.q[r * K + k] ^ 0x80);
                    else reinterpret_cast<uint16_t*>(l)[s * 8 + (half + 2 * h) * 2 + e] = f2h(a.f ? a.f[r * K + k] : bf2f(a.bf[r * K + k]));
                }
                for (int gr = 0; gr < 2 && wt != W_F16; gr++) {
                    uint16_t* z = reinterpret_cast<uint16_t*>(d + CB + (g * 2 + gr) * scale_lane(wt));
                    const size_t j = r * (K / 32) + c * 2 + gr;
                    if (wt == W_I4) z[half * 2] = a.s[j], z[half * 2 + 1] = a.o[j];
                    else z[half] = a.s[j];
                }
            }
        }
}
// Order of the rows in a matrix, so that what one thread holds of a patch (rows g and g + 8 of the four tiles of a warp) lies side by
// side in memory: matrix row r is written to column wide_col(r), and is therefore checkpoint row wide_col(r).
GLV_HD int wide_col(int r) { return r / 64 * 64 + (r & 7) * 8 + (r >> 4 & 3) * 2 + (r >> 3 & 1); }
// q and k: rows g and g + 8 of a tile are the dimensions j and j + 48 that turn together; both go to columns next to each other
inline int pair_row(int r) { const int h = r / 96, i = r % 96; return h * 96 + i / 16 * 8 + (i & 7) + (i & 8 ? 48 : 0); }
GLV_HD int pair_col(int r) { return r / 16 * 16 + (r & 7) * 2 + (r >> 3 & 1); }

// the patches of a pair of gh x gw cells of 28 pixels (both even), window by window as an image's, but the four cells of a row together: f(patch row, patch column)
template <class F> void video_order(int gh, int gw, F&& f) {
    for (int wy = 0; wy < gh; wy += 16)
        for (int wx = 0; wx < gw; wx += 16)
            for (int y = wy; y < std::min(wy + 16, gh); y += 2)
                for (int x = wx; x < std::min(wx + 16, gw); x += 2)
                    for (int c = 0; c < 4; c++)
                        for (int a = 0; a < 4; a++) f(2 * (y + (c >> 1)) + (a >> 1), 2 * (x + (c & 1)) + (a & 1));
}

}  // namespace glv
