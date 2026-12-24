// The head of the drafts behind a screen: it only has to find a place's best 16 tokens, so it does not read all of its 690 MB.
//   screen    a low-rank product scores every token: the row's SCREEN_RANK coordinates in a basis of the space the drafter's rows lie in, times the head in the
//             same basis (INT4, made at the load). Products and INT8 rows are the usual kernels
//   k_pick    the tokens of a place with the best scores
//   k_exact   their exact logits, from the whole head's rows: the bits its product would give; the best 16 of them
// arch: public (kernel bench in tools/glimmer)
// A token the screen misses is a draft less, never another text. Several cards: each screens its slice of the vocabulary and sends its best 16.
#pragma once
#include "drafter.cuh"
#include "sample_cards.cuh"

namespace gl {

constexpr int SCREEN_RANK = 768, PICK = 256, PICK_MOST = 512;   // whole groups; tokens wanted per place on one card; most that a place's list holds
constexpr int D_LISTS = 6;                                    // lists of 16 that k_choices merges: 4 of one card, 2 of each of several
static_assert(SCREEN_RANK % GRP == 0 && D_LISTS * CANDS * 2 <= D_RANK, "whole groups; a thread of k_choices per entry");
static_assert(D_LISTS >= 2 * NG_MAX, "lists_of: two of each card");
// Of every card's slice: nine of ten of a place's best 16 have ids in the first third of the vocabulary, so a third of one card's number is too few there
inline int pick_of(int cards) { return cards == 1 ? PICK : cards == 2 ? 224 : 192; }
inline int lists_of(int cards) { return cards == 1 ? 4 : 2; }

// The rows in the basis as INT8 rows, one scale per row: a thread has 4 columns, two warps a group
__global__ void __launch_bounds__(SCREEN_RANK / 4) k_low8(const bf16* __restrict__ x, const Int8Rows o) {
    constexpr int W = SCREEN_RANK / 128;
    __shared__ float mx[W];
    __shared__ int sum[W];
    const int tid = threadIdx.x, row = blockIdx.x;
    const uint2 v = reinterpret_cast<const uint2*>(x + (size_t)row * SCREEN_RANK)[tid];
    const float2 p = b2(v.x), q = b2(v.y);
    float m = fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(q.x), fabsf(q.y)));
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((tid & 31) == 0) mx[tid >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < W; i++) m = fmaxf(m, mx[i]);
    if (tid == 0) o.amax[row] = m;
    const float inv = 1.f / a8_scale(m);
    const int a = a8(p.x, inv), b = a8(p.y, inv), c = a8(q.x, inv), d = a8(q.y, inv);
    *reinterpret_cast<uint32_t*>(o.q + (size_t)row * SCREEN_RANK + x_pos(4 * tid)) = bytes4(a, b, c, d);
    int s = a + b + c + d;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    if ((tid & 31) == 0) sum[tid >> 5] = s;
    __syncthreads();
    if (tid < W / 2) o.xs[(size_t)tid * o.lds + row] = (float)(sum[2 * tid] + sum[2 * tid + 1]);
}

// z [row][VOCAB]: scores; this card's columns are c0 .. c0 + cn - 1 (whole groups of 64). One block per row 1 .. B - 1 of every block of the drafter.
// list [place][PICK_MOST], count [place]: at least `want` tokens, all whose score lies within a distance of the best one; fewer, but 16 at least, if the next ones are too many for the list
__global__ void __launch_bounds__(S_TH) k_pick(const float* __restrict__ z, int c0, int cn, int B, int want, int* __restrict__ list, int* __restrict__ count) {
    __shared__ float gm[S_NG], sv[S_TH / 32];
    __shared__ int bins[H_BINS], si[S_TH / 32], near[S_NG], ln, n;
    const int tid = threadIdx.x, q = blockIdx.x, ng = cn / S_GRP;
    const float* r = z + (size_t)(q / (B - 1) * B + 1 + q % (B - 1)) * VOCAB + c0;
    list += (size_t)q * PICK_MOST;
    float top = -1e38f, low = 1e38f;
    for (int g = tid; g < ng; g += S_TH) {
        float x = -1e38f;
#pragma unroll
        for (int i = 0; i < S_GRP / 4; i++) { const float4 f = reinterpret_cast<const float4*>(r + (size_t)g * S_GRP)[i]; x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
        gm[g] = x, top = fmaxf(top, x), low = fminf(low, x);
    }
    if (tid < H_BINS) bins[tid] = 0;
    if (tid == 0) ln = n = 0;
    int at = 0;
    s_best(top, at, sv, si);
    low = -low, at = 0, s_best(low, at, sv, si), low = -low;
    if (!(top - low < 1e30f)) { if (tid == 0) count[q] = 0; return; }   // not finite: no drafts worth anything
    // a distance within which `want` groups have a token, then a finer one within which there are `want` tokens
    auto reach = [&](float step, int most) {                 // bins to take: `want` entries, or fewer where one more bin would be too many
        int b = 0;
        for (int c = bins[0]; b < H_BINS - 1 && c < want && (c < CANDS || c + bins[b + 1] <= most); c += bins[++b]) {}
        return b;
    };
    const float s1 = fmaxf((top - low) * (1.f / H_BINS), 1e-6f);
    for (int g = tid; g < ng; g += S_TH) atomicAdd(bins + min(H_BINS - 1, (int)((top - gm[g]) / s1)), 1);
    __syncthreads();
    const float D = (reach(s1, S_NG) + 1.01f) * s1, s2 = D * (1.f / H_BINS);
    __syncthreads();
    if (tid < H_BINS) bins[tid] = 0;
    for (int g = tid; g < ng; g += S_TH) if (top - gm[g] < D) near[atomicAdd(&ln, 1)] = g;
    __syncthreads();
    auto each = [&](const auto& f) {
        for (int e = tid; e < ln * S_GRP; e += S_TH) {
            const int i = near[e / S_GRP] * S_GRP + e % S_GRP;
            const float d = top - r[i];
            if (d < D) f(min(H_BINS - 1, (int)(d / s2)), i);
        }
    };
    each([&](int b, int) { atomicAdd(bins + b, 1); });
    __syncthreads();
    const int last = reach(s2, PICK_MOST);
    each([&](int b, int i) { if (b <= last) { const int k = atomicAdd(&n, 1); if (k < PICK_MOST) list[k] = c0 + i; } });
    __syncthreads();
    if (tid == 0) count[q] = min(n, PICK_MOST);
}

DI int dot4(uint32_t a, uint32_t b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// m: the head, x: the rows it is multiplied with (INT8). A block = a place and one of `mine` equal shares of its list. The best 16 tokens to val, id
// [place * lists + share][16]. Several cards: card 0 has lists 0 .. mine - 1 of a place, those of card 1, 2, .. come with k_exact_in; the others send theirs
__global__ void __launch_bounds__(N_TH) k_exact(const __grid_constant__ Mat m, const __grid_constant__ Act x, int B, int mine, int lists, const int* __restrict__ list, const int* __restrict__ count,
                                               float* __restrict__ val, int* __restrict__ id, const __grid_constant__ HeadWords w, int rank) {
    constexpr int P = 4, MOST = PICK_MOST / 2;                // tokens at once
    __shared__ int part[N_TH / 32][P];
    __shared__ float zs[MOST];
    __shared__ int is[MOST];
    const int tid = threadIdx.x, q = blockIdx.x / mine, l = blockIdx.x % mine, row = q / (B - 1) * B + 1 + q % (B - 1);
    val += ((size_t)q * lists + l) * CANDS, id += ((size_t)q * lists + l) * CANDS;
    auto words = [&](int card, int share) { return w.in[card] + (size_t)q * (H_MOST + 1) + share * CANDS; };
    const int all = count[q], n = all > l ? (all - l + mine - 1) / mine : 0, G = m.K / GRP, gr = tid >> 4;
    list += (size_t)q * PICK_MOST + l;
    // a thread: 16 bytes of the row, the same columns of every token's row. A token's tile holds it with another one, in the low or the high halves of the bytes
    const uint4 a = reinterpret_cast<const uint4*>(x.q + (size_t)row * m.K)[tid];
    const float xs = x.xs[(size_t)gr * x.ldt + row], sx = a8_scale(x.amax[row]);
    uint4 nw[P];
    uint2 ns[P];
    int nt[P];
    auto ask = [&](int i) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const int t = nt[p] = i + p < n ? list[(size_t)(i + p) * mine] : -1;
            if (t < 0) continue;
            const size_t g = (size_t)(t >> 4) * G;
            nw[p] = ld_stream(m.w + g * 128 + (tid >> 2) * 32 + (t & 7) * 4 + (tid & 3));
            if ((tid & 15) == 0) ns[p] = m.sc[(g + gr) * 8 + (t & 7)];
        }
    };
    ask(0);
#pragma unroll 1
    for (int i = 0; i < n; i += P) {
        uint4 c[P];
        uint2 s[P];
        int t[P], v[P];
#pragma unroll
        for (int p = 0; p < P; p++) c[p] = nw[p], s[p] = ns[p], t[p] = nt[p];
        if (i + P < n) ask(i + P);
#pragma unroll
        for (int p = 0; p < P; p++) {
            const uint32_t k = t[p] & 8 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;   // as `frag`
            v[p] = dot4(c[p].x & k, a.x, dot4(c[p].y & k, a.y, dot4(c[p].z & k, a.z, dot4(c[p].w & k, a.w, 0))));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) v[p] += __shfl_xor_sync(0xffffffffu, v[p], o);
            v[p] = (tid & 15) || t[p] < 0 ? 0 : (int)term(MAGIC_BITS + (uint32_t)v[p], xs, t[p] & 8 ? sc_hi(s[p].y) : sc_lo(s[p].x));
            v[p] += __shfl_xor_sync(0xffffffffu, v[p], 16);
            if ((tid & 31) == 0) part[tid >> 5][p] = v[p];
        }
        __syncthreads();
        if (tid < P && i + tid < n) {
            uint32_t u = sum_start(G);
#pragma unroll
            for (int k = 0; k < N_TH / 32; k++) u += (uint32_t)part[k][tid];
            const int tk = list[(size_t)(i + tid) * mine];
            zs[i + tid] = sum_out(u, m.grid[tk], sx), is[i + tid] = tk;
        }
        __syncthreads();
    }
    auto give = [&](int k, float z, int t) { if (rank) st8v(words(rank, l) + k, __float_as_uint(z), (uint32_t)t); else val[k] = z, id[k] = t; };
    for (int e = tid; e < n; e += N_TH) {
        int k = 0;
        for (int i = 0; i < n; i++) k += zs[i] > zs[e] || (zs[i] == zs[e] && is[i] < is[e]);
        if (k < CANDS) give(k, zs[e], is[e]);
    }
    if (tid < CANDS && tid >= n) give(tid, -1e38f, (rank * mine + l) * CANDS + tid);   // fewer than 16: tokens of their own that nothing chooses
}
static_assert(HID / 16 == N_TH, "a thread per 16 bytes of a row");
// Card 0, behind its own lists: those of the other cards, a block per place, a thread per entry. As blocks of k_exact, which fill an SM each, they kept the SMs while they waited
constexpr int IN_TH = 2 * (NG_MAX - 1) * CANDS;
__global__ void __launch_bounds__(IN_TH) k_exact_in(int mine, int lists, float* __restrict__ val, int* __restrict__ id, const __grid_constant__ HeadWords w) {
    const int e = mine * CANDS + threadIdx.x, l = e / CANDS;  // entry of the place's lists
    if (l >= lists) return;
    uint2* p = w.in[l / mine] + (size_t)blockIdx.x * (H_MOST + 1) + l % mine * CANDS + e % CANDS;
    uint2 v = ld8v(p);
    for (Patience wait; v.y == EMPTY16; v = ld8v(p)) wait();
    st8v(p, EMPTY16, EMPTY16);
    const size_t at = (size_t)blockIdx.x * lists * CANDS + e;
    val[at] = __uint_as_float(v.x), id[at] = (int)v.y;
}
}  // namespace gl
