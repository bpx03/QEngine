// k_pf_attn_h (attention_history.cuh) for few jobs: a short prompt piece behind a long history [m5-pf-attn-lists]. Piece of kernels_base.cuh.
// There a block has 4 or 8 warps and a warp a ring of three pieces, so a job (a pair of tokens x half of the heads) has one piece of its rows on the way while it works. Here a block has as few jobs at
// once as give every job a place, each with a ring of R pieces (odd: K, V, K ..), R - 2 of them on the way.
// The addresses and the token bits of a tile are copies themselves, asked for so early that the wait for the rows covers them, and stay in shared memory until they are used. A load that misses L1 comes
// back only when everything that the same warp ordered before it is there: read into registers directly behind 4 KB of rows, as there, they made every tile wait for
// its youngest piece, and a deep ring gained less than it could (64 tokens, us a launch: 187 with 3 pieces, 137 with 23; so 106, with TEAM 2 76: bench/results/mistral5/law_prompts_runs.md).
// TEAM 2: once nobody waits for rows, a tile is as long as the instructions of its warp. Two warps halve them: each takes 128 of the 256 columns, of K for the logits, whose two halves are then added up
// by both, and of V for the outputs. The step between (softmax) both do.
// The same rows in the same order, the same products and sums, lane by lane: same bits. Only what differs from k_pf_attn_h is commented.
template <int F, int R, int J, int TEAM = 1> struct HcSm {
    static constexpr int SB = HSm<F>::SB, VB = HSm<F>::VB, PC = 16 * VB, A = (R - 1) / 2, NS = A + 1;   // A: a tile's K is asked for A tiles ahead; NS: tiles whose scales and token bits are held
    static constexpr int SC = R * PC, TM = SC + NS * 16 * SB, AD = TM + NS * 16, LG = AD + NS * 64, JB = LG + (TEAM > 1 ? 2048 : 0), WB = JB + (TEAM > 1 ? 16 : 0);   // LG: logits [half][rows / 8][lane][4]; JB: numbers of jobs
    DI static int ad(int k) { return AD + (int)((unsigned)k % NS) * 64; }
};
// Groups of copies, the same in every tile (empty ones count too), so that the number of younger ones is a constant: {K of tile j, its scales and token bits, the addresses of tile j + A}, {V of j}
template <int F, int R, int J, int TEAM = 1> __global__ void __launch_bounds__(J * TEAM * 32) k_pf_attn_hl(const __grid_constant__ PfAttnH p) {   // a block per SM
    constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
    using S = HcSm<F, R, J, TEAM>;
    static_assert(R % 2 == 1 && R >= 3 && S::WB * J <= 101376 && (TEAM == 1 || TEAM == 2));
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, team = warp / TEAM, me = warp % TEAM;
    char* sm = smem + team * S::WB;
    constexpr int NC = 2 / TEAM;                         // halves of the columns that a warp has
    auto half_of = [&](int q) { return TEAM > 1 ? me : q; };
    auto meet = [&] { if (TEAM > 1) bar_team(team, TEAM); else __syncwarp(); };   // what the team has copied is there for all of it, what it has read may be overwritten
    for (int turn = 0;; turn++) {
        int j = lane || me ? 0 : atomicAdd(p.job, 1);
        if (TEAM > 1) {                                  // two places by turn (one would do: every job has a meeting behind this one)
            if (threadIdx.x % (TEAM * 32) == 0) ((int*)(sm + S::JB))[turn & 1] = j;
            meet();
            j = ((const int*)(sm + S::JB))[turn & 1];
        } else j = __shfl_sync(0xffffffffu, j, 0);
        if (j >= p.jobs) return;
        const int HV = (p.nh + 7) >> 3, grp = j / HV, h = j % HV * 8 + g, nt = p.nt[grp].x, rA = p.nt[grp].y, rB = rA + 1;
        const unsigned* ad = p.ad + (size_t)grp * p.cap;
        const unsigned char* tm = p.tm + (size_t)grp * p.cap;
        const __half* hq = h < p.nh ? p.q[h] : nullptr;
        const int hs = h < p.nh ? p.qs[h] : 0;
        auto list = [&](int k) { if (k < nt && lane < 4 && !me) cp16(sm + S::ad(k) + lane * 16, ad + k * 16 + lane * 4); };   // the addresses of tile k
        constexpr int NA = (K4 ? 4 : 8) / TEAM;          // rows that a lane copies its 16 bytes of
        struct Rows { unsigned a[NA]; };                 // their addresses
        auto rows = [&](int k) {
            const uint4* w = (const uint4*)(sm + S::ad(k)) + (lane >> 4) * 2 + me;
            Rows r;
            if constexpr (K4) {                          // four or two rows a lane, a piece of 8 lanes
                const unsigned* u = (const unsigned*)(sm + S::ad(k)) + (lane >> 3) * 4 + me * NA;
                if constexpr (NA == 4) { const uint4 v = *(const uint4*)u; r.a[0] = v.x, r.a[1] = v.y, r.a[2] = v.z, r.a[3] = v.w; }
                else { const uint2 v = *(const uint2*)u; r.a[0] = v.x, r.a[1] = v.y; }
                return r;
            }
#pragma unroll
            for (int i = 0; i < NA; i += 4) { const uint4 v = w[i >> 2]; r.a[i] = v.x, r.a[i + 1] = v.y, r.a[i + 2] = v.z, r.a[i + 3] = v.w; }
            return r;
        };
        auto copy = [&](int k, int half, const Rows& r) {   // half 0: K of tile k with its scales and token bits, 1: V
            if (k >= nt) return;
            char* d = sm + (int)((unsigned)(k * 2 + half) % R) * S::PC + (K4 ? (lane >> 3) * 4 + me * NA : (lane >> 4) * 8 + me * NA) * S::VB + (lane & (K4 ? 7 : 15)) * 16;
#pragma unroll
            for (int i = 0; i < NA; i++) {
                const char* a = p.rows.ptr(r.a[i]) + half * S::VB + (lane & (K4 ? 7 : 15)) * 16;
#pragma unroll
                for (int x = 0; x < (K4 ? 1 : S::VB / 256); x++) cp16(d + i * S::VB + x * 256, a + x * 256);
            }
            if (half) return;
            const int at = (int)((unsigned)k % S::NS);
            if (lane == 8 && !me) cp16(sm + S::TM + at * 16, tm + k * 16);
            if (K4 && (lane & 8) == 0 && me == TEAM - 1) { const int row = (lane >> 4) * 8 + (lane & 7); cp16(sm + S::SC + at * 256 + row * 16, p.rows.ptr(*(const unsigned*)(sm + S::ad(k) + row * 4)) + K4_SC); }
            if (F == KV_FP8 && (lane & 8) == 0 && me == TEAM - 1) { const int row = (lane >> 4) * 8 + (lane & 7); cp8(sm + S::SC + at * 128 + row * 8, p.rows.ptr(*(const unsigned*)(sm + S::ad(k) + row * 4)) + 512); }   // (a variable index into Rows would put it on the stack)
        };
        auto commit = [&] { __syncwarp(); cp_commit(); };   // groups count by warp: a warp still split by a lane's branch would close two
        auto keys = [&](int k) {                         // K of tile k
            copy(k, 0, rows(k));
            __syncwarp();
            list(k + S::A);                              // into the place of tile k - 1, whose V has been asked for
            commit();
        };
        auto values = [&](int k) {                       // V of tile k
            copy(k, 1, rows(k));
            commit();
        };
#pragma unroll
        for (int k = 0; k < S::A; k++) list(k);          // the first addresses in one trip, beside the queries
        commit();
        unsigned qf[8 * NC][4];
#pragma unroll
        for (int k = 0; k < 8 * NC; k++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = (r & 1) ? rB : rA;
                qf[k][r] = row >= 0 && row < p.T && hq ? *(const unsigned*)(hq + (size_t)row * hs + (K4 ? k4_qcol(half_of(k >> 3) * 8 + (k & 7), t) : half_of(k >> 3) * 128 + t * 32 + (k & 7) * 4) + (r >> 1) * 2) : 0u;
            }
        struct { float o[16 * NC][4], xA, xB, zA, zB; } s;
        cp_wait();
        for (int k = 0; k < S::A; k++) meet(), keys(k), values(k);   // pieces 0 .. R - 2
#pragma unroll
        for (int n = 0; n < 16 * NC; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) s.o[n][i] = 0.f;
        s.xA = s.xB = -1e30f, s.zA = s.zB = 0.f;
        for (int k = 0; k < nt; k++) {
            const int f = k * 2, at = (int)((unsigned)k % S::NS);
            cp_wait_grp<R - 2>();                        // K of this tile is there, and the addresses that keys() reads
            meet();
            keys(k + S::A);
            unsigned m0[2];
#pragma unroll
            for (int n = 0; n < 2; n++) m0[n] = *(const unsigned short*)(sm + S::TM + at * 16 + n * 8 + 2 * t);
            const char *kp = sm + f % R * S::PC, *vp = sm + (f + 1) % R * S::PC;
            float l[2][2][4], L[2][4], fV[2][2][2];      // l [rows][half of the columns]; in a team the own half comes first
#pragma unroll
            for (int i = 0; i < 16; i++) l[i >> 3][i >> 2 & 1][i & 3] = 0.f;
            uint4 s4[2][2];                              // 4 bits: the scale bytes of rows n * 8 + 2 t + i
            if constexpr (K4) {
                uint4 z[2][2];
#pragma unroll
                for (int i = 0; i < 4; i++) z[i >> 1][i & 1] = *(const uint4*)(kp + ((i >> 1) * 8 + g) * S::VB + ((i & 1) * 4 + t) * 16), s4[i >> 1][i & 1] = *(const uint4*)(sm + S::SC + at * 256 + ((i >> 1) * 8 + 2 * t + (i & 1)) * 16);
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float x[2][4] = {};
                    k4_logits(x, z, qf + c * 8, s4, half_of(c));
#pragma unroll
                    for (int i = 0; i < 8; i++) l[i >> 2][c][i & 3] = x[i >> 2][i & 3];
                }
            } else
#pragma unroll
            for (int y = 0; y < (RAW ? 4 : 2); y++) {
                uint4 z[2][NC];
#pragma unroll
                for (int i = 0; i < 2 * NC; i++) z[i / NC][i % NC] = *(const uint4*)(kp + (i / NC * 8 + g) * S::VB + (half_of(i % NC) * 128 + t * 32) * (S::VB / 256) + y * 16);
#pragma unroll
                for (int i = 0; i < (RAW ? 2 : 4); i++)
#pragma unroll
                    for (int x = 0; x < 2 * NC; x++) {
                        const int n = x / NC, c = x % NC;
                        const unsigned w[4] = {z[n][c].x, z[n][c].y, z[n][c].z, z[n][c].w};
                        if (RAW) mma(l[n][c], qf[c * 8 + y * 2 + i], hp(lo(w[2 * i]), hi(w[2 * i])), hp(lo(w[2 * i + 1]), hi(w[2 * i + 1])));
                        else mma(l[n][c], qf[c * 8 + y * 4 + i], h_two(__byte_perm(w[i], 0u, 0x4140u)), h_two(__byte_perm(w[i], 0u, 0x4342u)));
                    }
            }
            if (TEAM > 1) {                              // the other half's logits; V of this tile is there, and the place of its K is free
                float4* lg = (float4*)(sm + S::LG) + lane;
#pragma unroll
                for (int n = 0; n < 2; n++) lg[(me * 2 + n) * 32] = make_float4(l[n][0][0], l[n][0][1], l[n][0][2], l[n][0][3]);
                cp_wait_grp<R - 2>();
                meet();
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    const float4 v = lg[((me ^ 1) * 2 + n) * 32];
                    const float u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) { const float own = l[n][0][i]; l[n][0][i] = me ? u[i] : own, l[n][1][i] = me ? own : u[i]; }
                }
                values(k + S::A);
            }
            float yA = s.xA, yB = s.xB;
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    float f0 = 1.f, f1 = 1.f;
                    fV[0][n][i] = fV[1][n][i] = 1.f;
                    if (K4) f0 = f1 = 0x1p112f;
                    else if (!RAW) {
                        const uint2 sc = *(const uint2*)(sm + S::SC + at * 128 + (n * 8 + 2 * t + i) * 8);
                        f0 = e8(sc.x & 255u, 8), f1 = e8(sc.y & 255u, 8), fV[0][n][i] = e8(sc.x >> 8 & 255u, 8), fV[1][n][i] = e8(sc.y >> 8 & 255u, 8);
                    }
                    const unsigned m = m0[n] >> (8 * i);
                    L[n][i] = m & 1u ? (l[n][0][i] * f0 + l[n][1][i] * f1) * 0.0625f : -1e30f, L[n][2 + i] = m & 2u ? (l[n][0][2 + i] * f0 + l[n][1][2 + i] * f1) * 0.0625f : -1e30f;
                    yA = fmaxf(yA, L[n][i]), yB = fmaxf(yB, L[n][2 + i]);
                }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) yA = fmaxf(yA, __shfl_xor_sync(0xffffffffu, yA, d)), yB = fmaxf(yB, __shfl_xor_sync(0xffffffffu, yB, d));
            if (__ballot_sync(0xffffffffu, yA != s.xA || yB != s.xB)) {
                const float fA = expf(fmaxf(s.xA - yA, -200.f)), fB = expf(fmaxf(s.xB - yB, -200.f));
#pragma unroll
                for (int n = 0; n < 16 * NC; n++) s.o[n][0] *= fA, s.o[n][1] *= fA, s.o[n][2] *= fB, s.o[n][3] *= fB;
                s.zA *= fA, s.zB *= fB, s.xA = yA, s.xB = yB;
            }
            float eA = 0.f, eB = 0.f;
            unsigned pf[NC][4];
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const __half2 a = __floats2half2_rn(expf(fmaxf(L[n][0] - yA, -200.f)), expf(fmaxf(L[n][1] - yA, -200.f))), b = __floats2half2_rn(expf(fmaxf(L[n][2] - yB, -200.f)), expf(fmaxf(L[n][3] - yB, -200.f)));
                const float a0 = __half2float(a.x), a1 = __half2float(a.y), b0 = __half2float(b.x), b1 = __half2float(b.y);
                eA += a0 + a1, eB += b0 + b1;
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float f0 = TEAM > 1 ? me ? fV[1][n][0] : fV[0][n][0] : fV[c][n][0], f1 = TEAM > 1 ? me ? fV[1][n][1] : fV[0][n][1] : fV[c][n][1];
                    pf[c][2 * n] = hp(a0 * f0, a1 * f1), pf[c][2 * n + 1] = hp(b0 * f0, b1 * f1);
                }
            }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) eA += __shfl_xor_sync(0xffffffffu, eA, d), eB += __shfl_xor_sync(0xffffffffu, eB, d);
            s.zA += eA, s.zB += eB;
            if (TEAM == 1) {
                cp_wait_grp<R - 2>();                    // V of this tile
                __syncwarp();
                values(k + S::A);
            }
            if constexpr (K4) {
                uint4 z[4];
#pragma unroll
                for (int i = 0; i < 4; i++) z[i] = *(const uint4*)(vp + ((i >> 1) * 8 + 2 * t + (i & 1)) * S::VB + g * 16);
                const unsigned w[2][2] = {{pf[0][0], pf[0][1]}, {pf[0][2], pf[0][3]}};
#pragma unroll
                for (int c = 0; c < NC; c++) k4_values(s.o + c * 16, z, w, s4, half_of(c));
                continue;
            }
#pragma unroll
            for (int c = 0; c < NC; c++)
#pragma unroll
                for (int y = 0; y < S::VB / 256; y++) {
                    uint4 z[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) z[i] = *(const uint4*)(vp + ((i >> 1) * 8 + 2 * t + (i & 1)) * S::VB + (half_of(c) * 128 + g * 16) * (S::VB / 256) + y * 16);
#pragma unroll
                    for (int n = 0; n < (RAW ? 8 : 16); n++) {
                        const int w = n / (RAW ? 2 : 4), b = n % (RAW ? 2 : 4);
                        auto word = [&](const uint4& v) { return w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w; };
                        const unsigned v0 = word(z[0]), v1 = word(z[1]), v2 = word(z[2]), v3 = word(z[3]), sel = 0x4400u + 0x1111u * b;
                        if (RAW) mma(s.o[c * 16 + y * 8 + n], pf[c], b ? hp(hi(v0), hi(v1)) : hp(lo(v0), lo(v1)), b ? hp(hi(v2), hi(v3)) : hp(lo(v2), lo(v3)));
                        else mma(s.o[c * 16 + n], pf[c], h_two(__byte_perm(v0, v1, sel) & 0x00FF00FFu), h_two(__byte_perm(v2, v3, sel) & 0x00FF00FFu));
                    }
                }
        }
        if (h >= p.nh) continue;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (rA + r < 0 || rA + r >= p.T) continue;
            char* d = p.out[h] + (size_t)(rA + r) * p.os[h];
            if constexpr (K4) {
#pragma unroll
                for (int c = 0; c < NC; c++) k4_partial(d, s.o + c * 16, r, half_of(c), t);
            } else
#pragma unroll
            for (int c = 0; c < NC; c++) {
                unsigned m = 0u;
#pragma unroll
                for (int n = 0; n < 16; n++) m = max(m, lk_mag(s.o[c * 16 + n][2 * r], s.o[c * 16 + n][2 * r + 1]));
                const bf16 step = lk_step(m);
                const float is = 1.f / lo(step);
                auto i16 = [&](int n, int i) { return __float_as_uint(fmaf(s.o[c * 16 + n][2 * r + i], is, 12582912.f)); };
                ((bf16*)(d + 512))[half_of(c) * 4 + t] = step;
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int n = 0; n < 16; n += 2) *(unsigned*)(d + (half_of(c) * 128 + t * 32 + i * 16 + n) * 2) = (i16(n, i) & 0xffffu) | i16(n + 1, i) << 16;
            }
            if (t == 0 && !me) *(float2*)(d + 528) = r ? make_float2(s.xB, s.zB) : make_float2(s.xA, s.zA);
        }
    }
}
