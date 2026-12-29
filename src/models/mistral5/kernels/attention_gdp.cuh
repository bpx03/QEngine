// GDP delta rule, one token: decay, three Householder writes, read, output gate. Piece of engine_cards.cuh.
// Two forms with the same sums: Delta16, a warp for 2 value rows of a head, 16 lanes for the 128 keys of each (one-row steps, and several rows where its blocks find places); DeltaR, a warp for 4 rows,
// 8 lanes each. The per-head output norm leaves as 16 partial sums of squares, one per 4 value rows; wo applies it.
//   S *= exp(-exp(A_log) softplus(w_decay x + dt_bias));  S += beta_h (v_h - S k_h) k_h^T, h = 0..2;  o = S q
//   k = k / sqrt(sum k^2 + 1e-6), q the same times 128^-0.5; out = o * silu(gate x) * norm weight
struct DeltaP { float* S; const float *y, *db, *ea, *dt; const bf16* onw; bf16* out; float* ss; const Ctl* ctl; int g; u64 sp; };   // ea = exp(A_log); the state of a sequence: S + Ctl::st[g][sequence] * sp, of a row of the step: S + Ctl::rst[g][row] * sp
DI float* state_of(const DeltaP& p, int seq) { return p.S + (size_t)p.ctl->st[p.g][seq] * p.sp; }
struct Delta { static constexpr int WPB = 4, WPH = 16, blocks = GHC * WPH / WPB; };   // DeltaR and k_commit: warps of a block and of a head
// The rows of a sequence one after the other: its first row's blocks take all of them, the state stays in registers. Only a row whose token is
// certain (Ctl::keep) is written back; the later ones wait in y and db for k_commit, so taking them back costs nothing. y, db: of this layer alone.
template <bool COMMIT> DI void delta_rows(const DeltaP& p, int wi, int lane, float* state, int from, int to, bool keep) {
    const int h = wi >> 4, row = (wi & 15) * 4 + (lane >> 3), part = lane & 7;
    float4* Sp = (float4*)state + (h * GV + row) * 32 + part * 4;
    float4 S[4];
#pragma unroll
    for (int i = 0; i < 4; i++) S[i] = Sp[i];
    const float nw = COMMIT ? 0.f : lo(p.onw[h * 64 + row]);
    auto dot = [&](const float4* a, const float4* b) {
        float d[4];
#pragma unroll
        for (int i = 0; i < 4; i++) d[i] = a[i].x * b[i].x + a[i].y * b[i].y + a[i].z * b[i].z + a[i].w * b[i].w;
        return wsum((d[0] + d[1]) + (d[2] + d[3]), 8);
    };
#pragma unroll 1
    for (int slot = from; slot < to; slot++) {
        const float *y = p.y + slot * YS, *db = p.db + slot * DBS;
        float4 K[3][4];
        float v[3], be[3], nk[3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float4* kp = (const float4*)(y + GQR + (h * 3 + j) * 128) + part * 4;
#pragma unroll
            for (int i = 0; i < 4; i++) K[j][i] = kp[i];
            v[j] = y[4 * GQR + (h * 3 + j) * 64 + row];
            be[j] = db[GHC + h * 3 + j];
        }
        const float d0 = db[h] + p.dt[h];
        const float dec = expf(-p.ea[h] * (fmaxf(d0, 0.f) + log1pf(expf(-fabsf(d0)))));
#pragma unroll
        for (int i = 0; i < 4; i++) S[i].x *= dec, S[i].y *= dec, S[i].z *= dec, S[i].w *= dec;
#pragma unroll
        for (int j = 0; j < 3; j++) nk[j] = rsqrtf(dot(K[j], K[j]) + 1e-6f), be[j] = 1.f / (1.f + expf(-be[j]));
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float e = (v[j] - dot(S, K[j]) * nk[j]) * nk[j] * be[j];
#pragma unroll
            for (int i = 0; i < 4; i++) S[i].x += e * K[j][i].x, S[i].y += e * K[j][i].y, S[i].z += e * K[j][i].z, S[i].w += e * K[j][i].w;
        }
        if (COMMIT) continue;
        if (keep && slot == from)
#pragma unroll
            for (int i = 0; i < 4; i++) Sp[i] = S[i];
        const float4* qp = (const float4*)(y + h * 128) + part * 4;
        float4 Q[4];
#pragma unroll
        for (int i = 0; i < 4; i++) Q[i] = qp[i];
        const float gate = y[NCONV + h * 64 + row];
        const float o = dot(S, Q) * rsqrtf((dot(Q, Q) + 1e-6f) * 128.f) * gate;
        const float ss = wsum(part == 0 ? o * o : 0.f);
        if (lane == 0) p.ss[slot * SSS + wi] = ss;
        if (part == 0) p.out[slot * XOS + h * 64 + row] = f2b(o * nw);
    }
    if (COMMIT)
#pragma unroll
        for (int i = 0; i < 4; i++) Sp[i] = S[i];
}
struct DeltaR {
    DeltaP p; const Ctl* ctl; int nr;
    static constexpr int WPB = Delta::WPB, blocks = Delta::blocks;
    DI void run(int blk, int row, u64*) const {
        const int wb = threadIdx.x >> 5, wi = blk * WPB + wb;
        if (wb >= WPB || wi >= GHC * Delta::WPH) return;
        const Ctl& z = *ctl;                              // all it asks Ctl for in one trip: volatile, or the compiler moves a load behind the branch that needs it
        const unsigned kp = ldv(z.keep + row), pg = ldv((const unsigned*)&z.rst[p.g][row]);
        unsigned sg[8];                                   // a sequence has at most 8 rows
#pragma unroll
        for (int k = 0; k < 8; k++) sg[k] = row + k < nr ? ldv(z.seg + row + k) : 0xffffffffu;
        if (sg[0] != (unsigned)row) return;
        int to = row + 1;
#pragma unroll
        for (int k = 1; k < 8; k++) to += to == row + k && sg[k] == (unsigned)row;
        delta_rows<false>(p, wi, threadIdx.x & 31, p.S + (size_t)pg * p.sp, row, to, kp != 0);
    }
};
// The k-th conversation of the step: its first row, the row behind its last one, whether the state takes the first row at once, the page of its state. A warp reads the entries of all rows in one trip, a
// lane each, so blocks can be counted by conversations: those that have none come last and hold no place of a working one
struct FirstRow { int row, to; unsigned keep, page; };
DI bool first_row(FirstRow& f, const Ctl& z, int g, int nr, int k) {   // false: fewer conversations
    const int lane = threadIdx.x & 31;
    const unsigned sg = ldv(z.seg + lane), kp = ldv(z.keep + lane), pg = ldv((const unsigned*)&z.rst[g][lane]);
    unsigned m = __ballot_sync(0xffffffffu, lane < nr && sg == (unsigned)lane);
    if (__popc(m) <= k) return false;
    for (; k; k--) m &= m - 1;
    f.row = __ffs(m) - 1, m &= m - 1, f.to = m ? __ffs(m) - 1 : nr;
    f.keep = __shfl_sync(0xffffffffu, kp, f.row), f.page = __shfl_sync(0xffffffffu, pg, f.row);
    return true;
}
struct DeltaRF {                                          // DeltaR by conversations: with 9 to 16 rows half of its blocks and more have no first row [m5-many-seqs]
    DeltaP p; const Ctl* ctl; int nr;
    static constexpr int WPB = Delta::WPB, blocks = Delta::blocks;
    DI void run(int blk, int k, u64*) const {
        const int wb = threadIdx.x >> 5, wi = blk * WPB + wb;
        FirstRow f;
        if (wb >= WPB || wi >= GHC * Delta::WPH || !first_row(f, *ctl, p.g, nr, k)) return;
        delta_rows<false>(p, wi, threadIdx.x & 31, p.S + (size_t)f.page * p.sp, f.row, f.to, f.keep != 0);
    }
};
// The delta rule with 16 lanes for the 128 keys of a value row (DeltaR: 8) and twice the warps: half the products a warp, one shuffle more. What does not hang on the state (decay, betas,
// norms) is worked out while the state is on its way. Same sums in the same order as delta_rows: ((d0 + d1) + (d2 + d3)) by part, then the tree over the 8 parts; the squares of four value rows as
// wsum adds them, (r0 + r2) + (r1 + r3).
// MR: steps of several rows, the first row's warps take all rows of its sequence as in DeltaR. One set of blocks for all rows: blocks(T) for every row that can be a first one
template <bool MR> struct Delta16 {
    DeltaP p; int nr;
    static constexpr int RU = MAXR, NF = 2, WPH = GV / 2, WARPS = GHC * WPH;
    static int blocks(int T) { return (WARPS + T / 32 - 1) / (T / 32); }   // of a row
    struct Pre { float4 K[3][NF], Q[NF]; float v[3], be[3], nk[3], dec, nq, gate; };
    DI static float dot(const float4* a, const float4* b) {
        float d[NF];
#pragma unroll
        for (int i = 0; i < NF; i++) d[i] = a[i].x * b[i].x + a[i].y * b[i].y + a[i].z * b[i].z + a[i].w * b[i].w;
        float s = d[0] + d[1];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
#pragma unroll
        for (int o = 8; o > 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        return s;
    }
    DI void run(int blk, int, u64*) const {
        __shared__ float sq[MR ? 8 : 1][8][2];             // [row][warp][value row]
        const int lane = threadIdx.x & 31, W = blockDim.x >> 5, wb = threadIdx.x >> 5, per = (WARPS + W - 1) / W, row0 = MR ? blk / per : 0, wi = blk % per * W + wb;
        const Ctl& z = *p.ctl;
        // all it asks Ctl for in one trip: volatile, or the compiler moves a load behind the branch that needs it. The inputs of the first row travel beside it
        const unsigned kp = MR ? ldv(z.keep + row0) : 1u, pg = ldv((const unsigned*)&z.rst[p.g][row0]);
        unsigned sg[8];                                   // a sequence has at most 8 rows
#pragma unroll
        for (int k = 0; k < 8; k++) sg[k] = MR && row0 + k < nr ? ldv(z.seg + row0 + k) : 0xffffffffu;
        const bool on = wi < WARPS;
        const int w = on ? wi : 0, h = w / WPH, row = w % WPH * 2 + (lane >> 4), part = lane & 15;
        const float nw = lo(p.onw[h * 64 + row]), ea = p.ea[h], dt = p.dt[h];
        auto pre = [&](Pre& a, int slot) {
            const float *y = p.y + slot * YS, *db = p.db + slot * DBS;
            const float4* qp = (const float4*)(y + h * 128) + part * NF;
#pragma unroll
            for (int i = 0; i < NF; i++) a.Q[i] = qp[i];
            float b[3];
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const float4* k = (const float4*)(y + GQR + (h * 3 + j) * 128) + part * NF;
#pragma unroll
                for (int i = 0; i < NF; i++) a.K[j][i] = k[i];
                a.v[j] = y[4 * GQR + (h * 3 + j) * 64 + row], b[j] = db[GHC + h * 3 + j];
            }
            const float d0 = db[h] + dt;
            a.gate = y[NCONV + h * 64 + row];
            a.dec = expf(-ea * (fmaxf(d0, 0.f) + log1pf(expf(-fabsf(d0)))));
#pragma unroll
            for (int j = 0; j < 3; j++) a.nk[j] = rsqrtf(dot(a.K[j], a.K[j]) + 1e-6f), a.be[j] = 1.f / (1.f + expf(-b[j]));
            a.nq = rsqrtf((dot(a.Q, a.Q) + 1e-6f) * 128.f);
        };
        float4 S[NF];
        float4* Sp = nullptr;
        int to = row0 + 1;
        if (MR && sg[0] != (unsigned)row0) return;
#pragma unroll
        for (int k = 1; k < 8; k++) to += MR && to == row0 + k && sg[k] == (unsigned)row0;
        Sp = (float4*)(p.S + (size_t)pg * p.sp) + (h * GV + row) * 32 + part * NF;
#pragma unroll
        for (int i = 0; i < NF; i++) S[i] = Sp[i];
        Pre a;
        pre(a, row0);
#pragma unroll 1
        for (int slot = row0; slot < to; slot++) {
#pragma unroll
            for (int i = 0; i < NF; i++) S[i].x *= a.dec, S[i].y *= a.dec, S[i].z *= a.dec, S[i].w *= a.dec;
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const float e = (a.v[j] - dot(S, a.K[j]) * a.nk[j]) * a.nk[j] * a.be[j];
#pragma unroll
                for (int i = 0; i < NF; i++) S[i].x += e * a.K[j][i].x, S[i].y += e * a.K[j][i].y, S[i].z += e * a.K[j][i].z, S[i].w += e * a.K[j][i].w;
            }
            if (kp && slot == row0 && on)
#pragma unroll
                for (int i = 0; i < NF; i++) Sp[i] = S[i];
            const float o = dot(S, a.Q) * a.nq * a.gate;
            if (part == 0) {
                sq[slot - row0][wb][lane >> 4] = o * o;
                if (on) p.out[slot * XOS + h * 64 + row] = f2b(o * nw);
            }
            if (slot + 1 < to) pre(a, slot + 1);
        }
        __syncthreads();
        if (on && !(wb & 1))
            for (int r = lane; r < to - row0; r += 32) p.ss[(row0 + r) * SSS + (wi >> 1)] = (sq[r][wb][0] + sq[r][wb + 1][0]) + (sq[r][wb][1] + sq[r][wb + 1][1]);
    }
};
// Rows [from, to) of the last step into the recurrent state of their sequence, all GDP layers. Grid: ranges x layers x 32 blocks of 4 warps
struct CommitP { int n, seq[MAXR], from[MAXR], to[MAXR], layers; DeltaP l[32]; };
template <int = 0> __global__ void k_commit(const __grid_constant__ CommitP p) {
    const int b = blockIdx.x / Delta::blocks, i = b / p.layers;
    delta_rows<true>(p.l[b % p.layers], blockIdx.x % Delta::blocks * 4 + (threadIdx.x >> 5), threadIdx.x & 31, state_of(p.l[b % p.layers], p.seq[i]), p.from[i], p.to[i], true);
}
