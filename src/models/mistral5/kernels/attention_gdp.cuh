// GDP delta rule, one token: decay, three Householder writes, read, output gate. Piece of kernels.cuh.
// A warp owns 4 value rows of one head, 8 lanes x 16 key values per row: few registers, so the expert GEMV beside it keeps
// its blocks per SM. Nothing crosses a warp (the per-head output norm leaves as 16 partial sums of squares, wo applies it).
//   S *= exp(-exp(A_log) softplus(w_decay x + dt_bias));  S += beta_h (v_h - S k_h) k_h^T, h = 0..2;  o = S q
//   k = k / sqrt(sum k^2 + 1e-6), q the same times 128^-0.5; out = o * silu(gate x) * norm weight
struct DeltaP { float* S; const float *y, *db, *ea, *dt; const bf16* onw; bf16* out; float* ss; const Ctl* ctl; int g; u64 sp; };   // ea = exp(A_log); the state of a sequence: S + Ctl::st[g][sequence] * sp
DI float* state_of(const DeltaP& p, int seq) { return p.S + (size_t)p.ctl->st[p.g][seq] * p.sp; }
struct Delta {
    DeltaP p;
    static constexpr int WPB = 4, WPH = 16, blocks = GHC * WPH / WPB;
    DI void run(int blk, int slot, u64*) const {
        const int lane = threadIdx.x & 31, wb = threadIdx.x >> 5, wi = blk * WPB + wb;
        if (wb >= WPB || wi >= GHC * WPH) return;
        const int h = wi >> 4, row = (wi & 15) * 4 + (lane >> 3), part = lane & 7;
        const float *y = p.y + slot * YS, *db = p.db + slot * DBS;
        float4* Sp = (float4*)state_of(p, p.ctl->seq[slot]) + (h * GV + row) * 32 + part * 4;
        float4 S[4], K[3][4], Q[4];
        float v[3], be[3];
#pragma unroll
        for (int i = 0; i < 4; i++) S[i] = Sp[i];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float4* kp = (const float4*)(y + GQR + (h * 3 + j) * 128) + part * 4;
#pragma unroll
            for (int i = 0; i < 4; i++) K[j][i] = kp[i];
            v[j] = y[4 * GQR + (h * 3 + j) * 64 + row];
            be[j] = db[GHC + h * 3 + j];
        }
        const float gate = y[NCONV + h * 64 + row], d0 = db[h] + p.dt[h];
        const float dec = expf(-p.ea[h] * (fmaxf(d0, 0.f) + log1pf(expf(-fabsf(d0)))));
#pragma unroll
        for (int i = 0; i < 4; i++) S[i].x *= dec, S[i].y *= dec, S[i].z *= dec, S[i].w *= dec;
                auto dot = [&](const float4* a, const float4* b) {   // 4 chains of 4, then a tree: the latency counts, not the op count
            float d[4];
#pragma unroll
            for (int i = 0; i < 4; i++) d[i] = a[i].x * b[i].x + a[i].y * b[i].y + a[i].z * b[i].z + a[i].w * b[i].w;
            return wsum((d[0] + d[1]) + (d[2] + d[3]), 8);
        };
        float nk[3];
#pragma unroll
        for (int j = 0; j < 3; j++) nk[j] = rsqrtf(dot(K[j], K[j]) + 1e-6f), be[j] = 1.f / (1.f + expf(-be[j]));
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float e = (v[j] - dot(S, K[j]) * nk[j]) * nk[j] * be[j];
#pragma unroll
            for (int i = 0; i < 4; i++) S[i].x += e * K[j][i].x, S[i].y += e * K[j][i].y, S[i].z += e * K[j][i].z, S[i].w += e * K[j][i].w;
        }
        const float4* qp = (const float4*)(y + h * 128) + part * 4;
#pragma unroll
        for (int i = 0; i < 4; i++) Sp[i] = S[i], Q[i] = qp[i];
        const float o = dot(S, Q) * rsqrtf((dot(Q, Q) + 1e-6f) * 128.f) * gate;
        const float ss = wsum(part == 0 ? o * o : 0.f);
        if (lane == 0) p.ss[slot * SSS + wi] = ss;
        if (part == 0) p.out[slot * XOS + h * 64 + row] = f2b(o * lo(p.onw[h * 64 + row]));
    }
};
// The same for the rows of a sequence one after the other: its first row's blocks take all of them, the state stays in registers. Only a row whose token is
// certain (Ctl::keep) is written back; the later ones wait in y and db for k_commit, so taking them back costs nothing. y, db: of this layer alone.
template <bool COMMIT> DI void delta_rows(const DeltaP& p, int wi, int lane, int seq, int from, int to, bool keep) {
    const int h = wi >> 4, row = (wi & 15) * 4 + (lane >> 3), part = lane & 7;
    float4* Sp = (float4*)state_of(p, seq) + (h * GV + row) * 32 + part * 4;
    float4 S[4];
#pragma unroll
    for (int i = 0; i < 4; i++) S[i] = Sp[i];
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
        if (part == 0) p.out[slot * XOS + h * 64 + row] = f2b(o * lo(p.onw[h * 64 + row]));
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
        if (wb >= WPB || wi >= GHC * Delta::WPH || (int)ctl->seg[row] != row) return;
        int to = row + 1;
        while (to < nr && (int)ctl->seg[to] == row) to++;
        delta_rows<false>(p, wi, threadIdx.x & 31, ctl->seq[row], row, to, ctl->keep[row] != 0);
    }
};
// Rows [from, to) of the last step into the recurrent state of their sequence, all GDP layers. Grid: ranges x layers x 32 blocks of 4 warps
struct CommitP { int n, seq[MAXR], from[MAXR], to[MAXR], layers; DeltaP l[32]; };
__global__ void k_commit(const __grid_constant__ CommitP p) {
    const int b = blockIdx.x / Delta::blocks, i = b / p.layers;
    delta_rows<true>(p.l[b % p.layers], blockIdx.x % Delta::blocks * 4 + (threadIdx.x >> 5), threadIdx.x & 31, p.seq[i], p.from[i], p.to[i], true);
}
