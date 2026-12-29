// Sparse MQA over the selected rows: softmax(q . k / 16) over at most 2,048 rows, no position term. Piece of engine_cards.cuh.
// A half-warp owns 4 rows, 16 values per lane; a block covers 32 rows and leaves {sums, normaliser, largest logit} per
// head, Merge joins the 64 partials and rounds the output to block FP8 (the input of wo).
struct AttnP { const char* kv; const int* ids; const float* q; float* part; bf16* out; const Ctl* ctl; int nh, topk, fq; Pages pg; unsigned where; const char* hk = nullptr; };   // hk: K/V in host memory, ids ~row are read there (KvC); ids = 0: rows 0..pos, all in the first page
struct AttnSm { float4 sm[2][384]; float sz[4][6], sx[4][6]; };
constexpr int ATTN_POOL = sizeof(AttnSm);                // SP: one piece for the jobs of the launch (shared_pool); with a piece for each, a block less fits on an SM beside the routed w2
template <bool SP> DI AttnSm& attn_sm() { if constexpr (SP) return *(AttnSm*)shared_pool<ATTN_POOL>(); else { __shared__ AttnSm s; return s; } }
// Groups of heads of the partials (Shape::NGRP): the shares of the cards, or groups of 4
DI int group_heads(int g) { return NGRP * 4 == XHEADS ? 4 : g ? NHQL : HEADM; }
DI int group_first(int g) { return NGRP * 4 == XHEADS ? g * 4 : g ? g * NHQL + (HEADM - NHQL) : 0; }
static_assert(NGRP * 4 == XHEADS || HEADM + (NG - 1) * NHQL == XHEADS, "card 0 may have more heads, the others have the same");
template <int SP> struct AttnSPT : AttnP {                                  // split cache: kv, ids, part of the rows this card holds; q [row][QAS], part [row][NGRP groups of heads]
    const int* nown; int turn;                           // rows of the selection on this card
    DI int rows(int row) const { return ids ? nown[row] : at_held<SP>(turn, min((int)ctl->pos[row] + 1, topk)); }
};
using AttnSP = AttnSPT<1>;
template <int F, int SP = 0> struct Attn {       // F: the form of the rows; SP: row = 3 x row of the step + group of heads (6, 5, 5: the heads of card 0, 1, 2)
    std::conditional_t<SP != 0, AttnSPT<SP>, AttnP> p;
    static constexpr int blocks = 64;   // of 128 threads
    DI void run(int blk, int row_, u64*) const {
        constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
        AttnSm& S = attn_sm<(SP != 0)>();
        float4 (&sm)[2][384] = S.sm;
        float (&sz)[4][6] = S.sz, (&sx)[4][6] = S.sx;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, d16 = lane & 15, half = lane >> 4;
        if (warp >= 4) return;
        const int r0 = (blk * 4 + warp) * 8 + half * 4;
        int row = row_, n, nh = p.nh;
        const char* kv = p.kv;
        const float* qs = p.q;
        if constexpr (SP) {
            const int hg = row_ % NGRP;                  // the 6, 5, 5 heads of three cards, else 4 (one card: the 4 groups are all its own)
            row = row_ / NGRP, n = p.rows(row), nh = group_heads(hg), qs += (size_t)row * 4096 + group_first(hg) * 256;
        } else n = min((int)p.ctl->pos[row] + 1, p.topk), qs += row * YS;
        float4* pt = (float4*)(p.part + ((size_t)row_ * PTS + blk * 392) * 4);   // 384 x 4 sums, 6 normalisers, 6 maxima
        if (blk * 32 >= n) {
            for (int i = threadIdx.x; i < 392; i += 128) pt[i] = i < 386 ? make_float4(0.f, 0.f, 0.f, 0.f) : make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            return;
        }
        constexpr int WW = RAW ? 8 : K4 ? 2 : 4;   // words of 16 values
        unsigned kw[4][WW], vw[4][WW], sc[4], sv[4];   // sv: 4 bits: the scales of V, sc: those of K
        // The 16 values of a lane are four pieces of four; at4(i): where piece i lies in a head's 64. 4 bits: half of a 16-byte piece of the row, values of four groups (kv_form.h)
        auto at4 = [&](int i) { return K4 ? ((d16 & 1) * 4 + i) * 8 + (d16 >> 1) : d16 * 4 + i; };
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const bool on = r0 + r < n;
            const int sq = (int)p.ctl->seq[row], id = !on ? 0 : !p.ids ? at_row<SP>(p.pg, sq, r0 + r, p.pg.kv) : SP ? p.ids[row * KSEL + r0 + r] : at_row<SP>(p.pg, sq, p.ids[row * KSEL + r0 + r], p.pg.kv);   // SP: Own has put row numbers of the pool; row 0 of the pool is always valid
            const char* rp = SP && id < 0 ? p.hk + (size_t)~id * KvF<F>::kvb : kv + (size_t)id * KvF<F>::kvb;   // (only Need writes ~row)
            if constexpr (K4) {
                const uint2 a = __ldcs((const uint2*)(rp + d16 * 8)), b = __ldcs((const uint2*)(rp + 128 + d16 * 8)), c = __ldcs((const uint2*)(rp + K4_SC + (d16 & 1) * 8));
                kw[r][0] = a.x, kw[r][1] = a.y, vw[r][0] = b.x, vw[r][1] = b.y, sc[r] = c.x, sv[r] = c.y;
                continue;
            }
#pragma unroll
            for (int k = 0; k < WW / 4; k++) {
                const uint4 a = ldcs(rp + d16 * 4 * WW + k * 16), b = ldcs(rp + (RAW ? 512 : 256) + d16 * 4 * WW + k * 16);
                kw[r][4 * k] = a.x, kw[r][4 * k + 1] = a.y, kw[r][4 * k + 2] = a.z, kw[r][4 * k + 3] = a.w;
                vw[r][4 * k] = b.x, vw[r][4 * k + 1] = b.y, vw[r][4 * k + 2] = b.z, vw[r][4 * k + 3] = b.w;
            }
            sc[r] = RAW ? 0u : __ldcs((const unsigned*)(rp + 512) + (d16 >> 3));
        }
        auto val = [&](const unsigned (&w)[WW], int i) { return K4 ? k4_16(w[i >> 3], (i >> 2 & 1) * 8 + k4_bit(i & 3)) : RAW ? ((i & 1) ? hi(w[i >> 1]) : lo(w[i >> 1])) : dec8(w[i >> 2], i & 3); };
        float e[6][4];
#pragma unroll
        for (int h = 0; h < 6; h++) {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 q = h < nh ? ((const float4*)(qs + h * 256))[at4(i)] : make_float4(0.f, 0.f, 0.f, 0.f);
                if constexpr (K4) {                      // codes as 16 + code: 23.5 x the sum of q goes off, the same for every row; then the scale of the piece's group
                    const float off = -23.5f * (q.x + q.y + q.z + q.w);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        float t = off;
                        t += val(kw[r], 4 * i) * q.x, t += val(kw[r], 4 * i + 1) * q.y, t += val(kw[r], 4 * i + 2) * q.z, t += val(kw[r], 4 * i + 3) * q.w;
                        d[r] += t * k4_tiny(sc[r], i);
                    }
                    continue;
                }
                const float qq[4] = {q.x * KvF<F>::qf, q.y * KvF<F>::qf, q.z * KvF<F>::qf, q.w * KvF<F>::qf};
#pragma unroll
                for (int r = 0; r < 4; r++) d[r] += val(kw[r], 4 * i) * qq[0] + val(kw[r], 4 * i + 1) * qq[1] + val(kw[r], 4 * i + 2) * qq[2] + val(kw[r], 4 * i + 3) * qq[3];
            }
            float m = -1e30f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                e[h][r] = K4 ? wsum(d[r] * 0x1p112f, 16) * 0.0625f : wsum(d[r] * KvF<F>::sc(sc[r]), 16) * 0.0625f;
                if (r0 + r >= n) e[h][r] = -1e30f;
                m = fmaxf(m, e[h][r]);
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            if (lane == 0) sx[warp][h] = m;
        }
        // (one barrier less, with sums relative to each warp's own maximum, needs 146 registers: a block less per SM, slower)
        __syncthreads();
        auto top = [&](int h) { return fmaxf(fmaxf(sx[0][h], sx[1][h]), fmaxf(sx[2][h], sx[3][h])); };
#pragma unroll
        for (int h = 0; h < 6; h++) {
            const float m = top(h);
#pragma unroll
            for (int r = 0; r < 4; r++) e[h][r] = expf(fmaxf(e[h][r] - m, -200.f));
        }
        float4 mine[6][4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v[4][4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if constexpr (K4) {
                    const float vs = k4_tiny(sv[r], i) * 0x1p112f;
#pragma unroll
                    for (int j = 0; j < 4; j++) v[r][j] = (val(vw[r], 4 * i + j) - 23.5f) * vs;
                    continue;
                }
                const float vs = RAW ? 1.f : e8((sc[r] >> 8) & 255u, 60) * 0x1p60f;
#pragma unroll
                for (int j = 0; j < 4; j++) v[r][j] = val(vw[r], 4 * i + j) * vs;
            }
#pragma unroll
            for (int h = 0; h < 6; h++) {
                float a[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    a[j] = e[h][0] * v[0][j] + e[h][1] * v[1][j] + e[h][2] * v[2][j] + e[h][3] * v[3][j];
                    a[j] += __shfl_xor_sync(0xffffffffu, a[j], 16);
                }
                if (!half) {   // the first half of the warps stores, the second adds to its slot after the barrier below
                    if (warp < 2) sm[warp][h * 64 + at4(i)] = make_float4(a[0], a[1], a[2], a[3]);
                    else mine[h][i] = make_float4(a[0], a[1], a[2], a[3]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 6; h++) {
            const float z = wsum(d16 == 0 ? e[h][0] + e[h][1] + e[h][2] + e[h][3] : 0.f);
            if (lane == 0) sz[warp][h] = z;
        }
        __syncthreads();
        if (warp >= 2 && !half)
#pragma unroll
            for (int h = 0; h < 6; h++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4& m = sm[warp - 2][h * 64 + at4(i)];
                    const float4 a = m, b = mine[h][i];
                    m = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                }
        __syncthreads();
        for (int i = threadIdx.x; i < 384; i += 128) {
            const float4 a = sm[0][i], b = sm[1][i];
            pt[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        if (threadIdx.x < 6) {
            const int h = threadIdx.x;
            ((float*)(pt + 384))[h] = (sz[0][h] + sz[1][h]) + (sz[2][h] + sz[3][h]);
            ((float*)(pt + 386))[h] = top(h);
        }
    }
};
// 64 partials: 8 lanes x 8 partials per output word, all loads in one round (24 blocks of 128 threads)
struct Merge {
    AttnP p;
    static constexpr int blocks = 24;
    DI void run(int blk, int row, u64*) const {
        __shared__ float mb[4];
        if (threadIdx.x >= 128) return;
        const int t = blk * 128 + threadIdx.x, i = t >> 3, l = t & 7, h = i >> 6;
        if (i >= p.nh * 64) return;
        float4 a[8]; float z[8], m[8], g = -1e30f;
        const float4* pt = (const float4*)(p.part + (size_t)row * PTS * 4);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float4* q = pt + (size_t)(8 * l + k) * 392;
            a[k] = q[i], z[k] = ((const float*)(q + 384))[h], m[k] = ((const float*)(q + 386))[h];
        }
#pragma unroll
        for (int k = 0; k < 8; k++) g = fmaxf(g, m[k]);
        g = wmax(g, 8);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float f = expf(fmaxf(m[k] - g, -200.f));
            a[k].x *= f, a[k].y *= f, a[k].z *= f, a[k].w *= f, z[k] *= f;
        }
#pragma unroll
        for (int o = 4; o; o >>= 1)
#pragma unroll
            for (int k = 0; k < o; k++) a[k].x += a[k + o].x, a[k].y += a[k + o].y, a[k].z += a[k + o].z, a[k].w += a[k + o].w, z[k] += z[k + o];
        const float nn = 1.f / wsum(z[0], 8), v[4] = {wsum(a[0].x, 8), wsum(a[0].y, 8), wsum(a[0].z, 8), wsum(a[0].w, 8)};
        float o = l < 4 ? v[l] * nn : 0.f;
        if (!finite_(o)) mark_bad((unsigned*)&p.ctl->bad[row], p.where);
        // block FP8 over 32 values = 2 warps (a warp finishes 16)
        const int warp = threadIdx.x >> 5;
        const float mx = wmax(fabsf(o));
        if ((threadIdx.x & 31) == 0) mb[warp] = mx;
        __syncthreads();
        if (p.fq) o = fpe(o, fp8_grid(fmaxf(mb[warp & ~1], mb[warp | 1])));
        if (l < 4) p.out[row * XOS + 4 * i + l] = f2b(o);
    }
};
