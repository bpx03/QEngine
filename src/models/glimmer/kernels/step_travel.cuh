// h of the FFN (19,968 columns) on several cards: every card has a part of the columns and needs all of them in front of `down`. The columns that are on the card when the largest value of a row is
// known are INT8 at once, and the product begins with them; the others come behind it, in UN_REST parts with a gate (a counter of rows) each. first: of every card the unit of 16 columns from which
// on its columns travel so. Used by step_stream.cuh and step_half.cuh.
#pragma once
#include "../step_plan.h"
#include "exchange.cuh"
#include "step_norm.cuh"

namespace gl {

// INT8 columns of h travel in the order in which the products read them (x_pos), so that whoever receives them only stores them. By whole warps: 16 values of a lane as the row has them -> the 16
// that lie at this lane's place
DI uint4 turned(const uint4& q) {
    const int lane = threadIdx.x;
    const bool a = lane & 1, b = lane & 2;
    const uint32_t x = __shfl_xor_sync(0xffffffffu, a ? q.x : q.y, 1), y = __shfl_xor_sync(0xffffffffu, a ? q.z : q.w, 1);
    const uint32_t p0 = a ? x : q.x, p1 = a ? q.y : x, p2 = a ? y : q.z, p3 = a ? q.w : y;
    const uint32_t c = __shfl_xor_sync(0xffffffffu, b ? p0 : p2, 2), d = __shfl_xor_sync(0xffffffffu, b ? p1 : p3, 2);
    return b ? make_uint4(c, d, p2, p3) : make_uint4(p0, p1, c, d);
}
DI int sum16(const uint4& q) {
    const uint32_t v[4] = {q.x, q.y, q.z, q.w};
    int sum = 0;
#pragma unroll
    for (int t = 0; t < 4; t++) sum += (int)(int8_t)v[t] + (int)(int8_t)(v[t] >> 8) + (int)(int8_t)(v[t] >> 16) + ((int)v[t] >> 24);
    return sum;
}
// 16 turned values to unit j of a row (j modulo 32: the lane), the sum of a group of 256 by half a warp. By whole warps; not every half has something to store
DI void put_turned(bool write, const uint4& q, int sum, int j, int row, int K, int8_t* xq, float* xs, int lds) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (!write) return;
    *reinterpret_cast<uint4*>(xq + (size_t)row * K + (size_t)j * 16) = q;
    if ((j & 15) == 0) xs[(size_t)(j >> 4) * lds + row] = (float)sum;
}
// Part c of the columns of a row of h that came behind its largest value, by a warp. While the weights stream in, every trip to memory takes 2 us: so all words are asked for at once, and again
// all that were not there; no trip waits for another one. Every part has a gate of its own: the products go on with it while the next one is on the link
DI void travel_rest(const Link& l, const int* first, const Int8Rows& x, unsigned* rest, int row, int c) {
    const int lane = threadIdx.x & 31, half = lane >> 4, in = (lane & 15) * 16;
    const size_t base = (size_t)row * FFN;
    int g0[NG_MAX - 1] = {}, n[NG_MAX - 1] = {};              // groups of 256 columns of the others
#pragma unroll
    for (int g = 0; g < NG_MAX; g++) {
        if (g >= l.ng || g == l.rank) continue;
        const int k = g < l.rank ? g : g - 1, a = first[g] >> 4, e = l.at[g + 1] >> 4;
        g0[k] = part_at(a, e, c), n[k] = part_at(a, e, c + 1) - g0[k];
    }
    static_assert(NG_MAX == 4, "three others");
    const int n1 = n[0] + n[1], all_n = n1 + n[2];
    constexpr int M = 8;                                     // words of a lane at a time
#pragma unroll 1
    for (int p0 = 0; p0 < all_n; p0 += 2 * M) {
        uint4 q[M];
        int gr[M];
#pragma unroll
        for (int i = 0; i < M; i++) {                        // a group for each half of the warp
            const int p = p0 + 2 * i + half;
            gr[i] = p < n[0] ? g0[0] + p : p < n1 ? g0[1] + p - n[0] : p < all_n ? g0[2] + p - n1 : -1;
            q[i] = make_uint4(0, 0, 0, 0);
            if (gr[i] >= 0) q[i] = ld4v(l.in + base + gr[i] * GRP + in);
        }
        unsigned gone = 0;                                   // passed on already: each as it comes, not behind the others of its batch: around a ring those may wait for this very word
        for (Patience wait;; wait()) {
            bool all = true;
#pragma unroll
            for (int i = 0; i < M; i++) {
                if (gr[i] < 0) continue;
                if (!arrived(q[i], EMPTY8)) all = false, q[i] = ld4v(l.in + base + gr[i] * GRP + in);
                else if (!(gone >> i & 1) && passed(l, gr[i] * 16)) gone |= 1u << i, st4v(l.pass + base + gr[i] * GRP + in, q[i]);
            }
            if (all) break;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < M; i++) {
            if (gr[i] >= 0 && !l.host) st4v(l.in + base + gr[i] * GRP + in, make_uint4(EMPTY8, EMPTY8, EMPTY8, EMPTY8));
            put_turned(gr[i] >= 0, q[i], gr[i] >= 0 ? sum16(q[i]) : 0, max(gr[i], 0) * 16 + (lane & 15), row, FFN, x.q, x.xs, x.lds);
        }
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(rest + c, 1u);
}
// This card's columns of a row of h to the others, by warp s of UN_SEND, in their order, so that the first part is there first. Behind the gate: a fence in front of it would wait until they are
// through the link. And slowly: a link that is completely full holds up every load of the card, on all SMs (a product takes 3 to 4 times as long beside it), at two thirds of its rate it costs 2 to
// 4 %. space: cycles between two stores (512 bytes to every other card) of the card: the rows of a step take turns, their gates open at about the same time
DI void travel_send(const Link& l, const int* first, const Int8Rows& x, int row, int T, int s, int space) {
    const int lane = threadIdx.x & 31;
    const int u0 = first[l.rank], n = l.at[l.rank + 1] - u0, steps = (n + 31) >> 5;   // units of 16 columns; stores of a warp
    const size_t base = (size_t)row * FFN;
    const unsigned c0 = (unsigned)clock();
    constexpr int M = 5;                                     // words of a lane, asked for at once
#pragma unroll 1
    for (int k0 = s; k0 < steps; k0 += UN_SEND * M) {
        uint4 q[M];
#pragma unroll
        for (int i = 0; i < M; i++) {
            const int u = (k0 + UN_SEND * i) * 32 + lane;
            q[i] = make_uint4(0, 0, 0, 0);
            if (u < n) q[i] = ld4v(reinterpret_cast<const char*>(x.q) + base + (size_t)(u0 + u) * 16);
        }
#pragma unroll
        for (int i = 0; i < M; i++) {
            const int k = k0 + UN_SEND * i, u = k * 32 + lane;
            if (k >= steps) break;
            while ((unsigned)clock() - c0 < (unsigned)((k * T + row) * space)) {}
            if (u < n) send4(l, base + (size_t)(u0 + u) * 16, q[i]);
        }
    }
}

}  // namespace gl
