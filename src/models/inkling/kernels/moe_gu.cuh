// Inkling engine: expert GEMV gate / up (NVFP4, MXFP8), routed-entry order. Lines 2687-3172 of src/inkling/ink.cu before the split.
// Holds: fp4pair, fp8pair, e4m3f, fp4dot16, fp4dec32, fp4dot16d, fp8dot16, swz4, act_fn, A_gu4, b_gu4, k_gu4, fp4dot16x2, b_gu4pr, k_gu4p, OrdBuf and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace ink after head_argmax.cuh; not a standalone header.
// ---- expert GEMV (decode form; prefill runs it per token). Codes decoded by bit placement into fp16:
// e2m1 code bits -> fp16 exponent / mantissa top bit: fp16 value = e2m1 value * 2^-14 (exact, 0.5 included);
// e4m3 byte -> fp16 (s, e, m placed at bits 15, 10.., 7..): fp16 value = e4m3 value * 2^-8 (subnormals exact).
__device__ __forceinline__ float2 fp4pair(uint32_t t) {   // elements of nibbles 0 and 4 of t
    const uint32_t h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    return __half22float2(*(const __half2*)&h);
}
__device__ __forceinline__ float2 fp8pair(uint32_t t) {   // bytes 0 and 2 of t
    const uint32_t h = ((t & 0x007f007fu) << 7) | ((t & 0x00800080u) << 8);
    return __half22float2(*(const __half2*)&h);
}
__device__ __forceinline__ float e4m3f(uint32_t b) {   // one e4m3 byte, exact
    return fp8pair(b).x * 256.f;
}
// 16 e2m1 values (8 bytes = 2 words) . x[0..15] (fp32), unscaled (* 2^-14)
__device__ __forceinline__ float fp4dot16(uint32_t w0, uint32_t w1, const float* x) {
    const float4 a = *(const float4*)x, b = *(const float4*)(x + 4), c = *(const float4*)(x + 8), d = *(const float4*)(x + 12);
    float2 p0 = fp4pair(w0), p1 = fp4pair(w0 >> 4), p2 = fp4pair(w0 >> 8), p3 = fp4pair(w0 >> 12);
    float s = p0.x * a.x + p1.x * a.y + p2.x * a.z + p3.x * a.w + p0.y * b.x + p1.y * b.y + p2.y * b.z + p3.y * b.w;
    p0 = fp4pair(w1), p1 = fp4pair(w1 >> 4), p2 = fp4pair(w1 >> 8), p3 = fp4pair(w1 >> 12);
    s += p0.x * c.x + p1.x * c.y + p2.x * c.z + p3.x * c.w + p0.y * d.x + p1.y * d.y + p2.y * d.z + p3.y * d.w;
    return s;
}
// 32 e2m1 values of a 16 B unit decoded (fp4pair order of fp4dot16: words x, y, z, w, pairs of nibbles k, k + 4)
__device__ __forceinline__ void fp4dec32(const uint4 c, float2* pd) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) pd[4 * j + k] = fp4pair(w[j] >> (4 * k));
}
// fp4dot16 on decoded values (the same expression)
__device__ __forceinline__ float fp4dot16d(const float2* p, const float* x) {
    const float4 a = *(const float4*)x, b = *(const float4*)(x + 4), c = *(const float4*)(x + 8), d = *(const float4*)(x + 12);
    float s = p[0].x * a.x + p[1].x * a.y + p[2].x * a.z + p[3].x * a.w + p[0].y * b.x + p[1].y * b.y + p[2].y * b.z + p[3].y * b.w;
    s += p[4].x * c.x + p[5].x * c.y + p[6].x * c.z + p[7].x * c.w + p[4].y * d.x + p[5].y * d.y + p[6].y * d.z + p[7].y * d.w;
    return s;
}
// 16 e4m3 values (one uint4) . x[0..15], unscaled (* 2^-8)
__device__ __forceinline__ float fp8dot16(uint4 u, const float* x) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float4 a = *(const float4*)(x + 4 * j);
        const float2 p = fp8pair(w[j]), q = fp8pair(w[j] >> 8);
        s += p.x * a.x + q.x * a.y + p.y * a.z + q.y * a.w;
    }
    return s;
}
// float4 slot swizzle for the expert kernels' shared x / activations (review M2): lanes read slots 8 apart; the XOR
// spreads them over the 8 float4 bank groups of a 128 B row
__device__ __forceinline__ int swz4(int s) { return s ^ ((s >> 3) & 7); }
__device__ __forceinline__ float act_fn(float g, float u) {
    return 4.f * tanhf(g / 4.f) * (1.f / (1.f + expf(-g))) * 25.f * tanhf(u / 25.f);
}
// gate/up: grid (I/8, TOPK, T), warp -> intermediate index i (rows 2i gate, 2i+1 up). act = wts * f2[e] * act_fn
// (the routing weight and the down factor folded in, so the down kernel only sums).
// NVFP4 gate/up: a warp owns GP gate/up pairs (2 GP rows) and keeps its 32-element x blocks in registers across
// them (one x load per 2 GP code loads); grid (I / (8 GP), TOPK, T)
constexpr int GP = 2;   // A/B (before [ink-gu4-bal], which needs GP 2): 2 pairs per warp -4.4 % (512) / -3.9 % (4K) vs 4; 1: +0.5 %; 8: +0.1 %
struct A_gu4 {
    const uint8_t* cod;
    const uint8_t* scl;
    const float* f13;
    const float* f2;
    const float* x;
    const float* sc;
    const float* bias;
    int* ids;
    float* wts;
    float* act;
    int tfast;   // verify rows: grid (T, TOPK, chunks), rows fastest (rows sharing an expert read its chunk from L2)
    int ia = 0, ldi = I;   // [ink-tp-dec1] the rank's intermediate columns [ia, ia + ldi) (codes / scales hold only these)
};
template <int GP>
__device__ __forceinline__ void b_gu4(const A_gu4& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& cod = A_.cod;
    const auto& scl = A_.scl;
    const auto& f13 = A_.f13;
    const auto& f2 = A_.f2;
    const auto& x = A_.x;
    const auto& sc = A_.sc;
    const auto& bias = A_.bias;
    const auto& ids = A_.ids;
    const auto& wts = A_.wts;
    const auto& act = A_.act;

    const int t = bid_.z, s = bid_.y, lane = threadIdx.x & 31;
    const int i0 = A_.ia + (bid_.x * 8 + (threadIdx.x >> 5)) * GP;
    __shared__ int esh[2];
    float* xs = xbuf_h();   // loaded while warp 0 selects the experts
    for (int c = threadIdx.x; c < H / 4; c += 256) ((float4*)xs)[swz4(c)] = ((const float4*)(x + (size_t)t * H))[c];
    int e;
    float wsel;
    if (sc) {
        block_topk(sc, bias, t, s, ids, wts, bid_.x == 0 && s == 0, esh);
        e = esh[0];
        wsel = __int_as_float(esh[1]);
    } else {   // selected by the router's last block
        e = ids[t * TOPK + s];
        wsel = wts[t * TOPK + s];
        BSYNC(256);   // x staging
    }
    const size_t r0 = (size_t)e * 2 * A_.ldi + 2 * (i0 - A_.ia);
    float acc[2 * GP];
#pragma unroll
    for (int r = 0; r < 2 * GP; r++) acc[r] = 0.f;
    // [ink-gu4-bal] H / 32 = 72 units per row: units 0..63 by all lanes for every row, the 8 x 2 GP tail units spread
    // over the lanes (lane -> row lane / 8, unit 64 + lane % 8) instead of 8 lanes doing all rows
    static_assert(H / 32 > 64 && 2 * GP * (H / 32 - 64) == 32, "tail units = lanes");
    constexpr int NIT = 2;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
        const int b = it * 32 + lane;   // 16 B = 32 elements = 2 scale groups
        if (b < H / 32) {
            float xv[32];
#pragma unroll
            for (int k = 0; k < 8; k++) *(float4*)(xv + 4 * k) = ((const float4*)xs)[swz4(b * 8 + k)];
            uint4 c[2 * GP];
            uint16_t sc[2 * GP];
#pragma unroll
            for (int r = 0; r < 2 * GP; r++) {
                c[r] = *(const uint4*)(cod + (r0 + r) * (H / 2) + b * 16);
                sc[r] = *(const uint16_t*)(scl + (r0 + r) * (H / 16) + 2 * b);
            }
#pragma unroll
            for (int r = 0; r < 2 * GP; r++)
                acc[r] += fp4dot16(c[r].x, c[r].y, xv) * e4m3f(sc[r] & 255) + fp4dot16(c[r].z, c[r].w, xv + 16) * e4m3f(sc[r] >> 8);
        }
    }
    {
        const int rr = lane >> 3, b = 64 + (lane & 7);
        float xv[32];
#pragma unroll
        for (int k = 0; k < 8; k++) *(float4*)(xv + 4 * k) = ((const float4*)xs)[swz4(b * 8 + k)];
        const uint4 c = *(const uint4*)(cod + (r0 + rr) * (H / 2) + b * 16);
        const uint16_t scv = *(const uint16_t*)(scl + (r0 + rr) * (H / 16) + 2 * b);
        const float v = fp4dot16(c.x, c.y, xv) * e4m3f(scv & 255) + fp4dot16(c.z, c.w, xv + 16) * e4m3f(scv >> 8);
#pragma unroll
        for (int r = 0; r < 2 * GP; r++)
            if (r == rr) acc[r] += v;
    }
    const float fe = 16384.f * f13[e], wf = wsel * f2[e];
#pragma unroll
    for (int r = 0; r < 2 * GP; r++) acc[r] = warp_sum(acc[r]);
    if (lane < GP) {
        float g = acc[0], u = acc[1];
#pragma unroll
        for (int q = 1; q < GP; q++)
            if (lane == q) {
                g = acc[2 * q];
                u = acc[2 * q + 1];
            }
        act[((size_t)t * TOPK + s) * I + i0 + lane] = wf * act_fn(g * fe, u * fe);
    }
}
template <int GPT = GP>
__global__ void __launch_bounds__(256) k_gu4(const __grid_constant__ A_gu4 A_) {
    b_gu4<GPT>(A_, A_.tfast ? dim3(blockIdx.z, blockIdx.y, blockIdx.x) : dim3(blockIdx), gridDim);
}
// [ink-gu4-pair] verify gate / up: the routed (row, slot) entries of one expert taken two at a time (occurrence
// ranks 0+1, 2+3, .. in row order): the block of the even occurrence loads the expert chunk's codes once and runs the
// b_gu4 arithmetic for both rows (decoded values shared, every sum the same expression in the same order), the odd
// occurrence's block exits. Grid and per-output arithmetic as k_gu4mb (bitwise).
__device__ __forceinline__ void fp4dot16x2(uint32_t w0, uint32_t w1, const float* x, const float* y, float& sx, float& sy) {
    const float4 a = *(const float4*)x, b = *(const float4*)(x + 4), c = *(const float4*)(x + 8), d = *(const float4*)(x + 12);
    const float4 a2 = *(const float4*)y, b2 = *(const float4*)(y + 4), c2 = *(const float4*)(y + 8), d2 = *(const float4*)(y + 12);
    float2 p0 = fp4pair(w0), p1 = fp4pair(w0 >> 4), p2 = fp4pair(w0 >> 8), p3 = fp4pair(w0 >> 12);
    float s = p0.x * a.x + p1.x * a.y + p2.x * a.z + p3.x * a.w + p0.y * b.x + p1.y * b.y + p2.y * b.z + p3.y * b.w;
    float t = p0.x * a2.x + p1.x * a2.y + p2.x * a2.z + p3.x * a2.w + p0.y * b2.x + p1.y * b2.y + p2.y * b2.z + p3.y * b2.w;
    p0 = fp4pair(w1), p1 = fp4pair(w1 >> 4), p2 = fp4pair(w1 >> 8), p3 = fp4pair(w1 >> 12);
    s += p0.x * c.x + p1.x * c.y + p2.x * c.z + p3.x * c.w + p0.y * d.x + p1.y * d.y + p2.y * d.z + p3.y * d.w;
    t += p0.x * c2.x + p1.x * c2.y + p2.x * c2.z + p3.x * c2.w + p0.y * d2.x + p1.y * d2.y + p2.y * d2.z + p3.y * d2.w;
    sx = s;
    sy = t;
}
// the pair body: entries me (leader) and nx (its partner, same expert), chunk cz of I / (8 GP)
__device__ __forceinline__ void b_gu4pr(const A_gu4& A_, const int me, const int nx, const int cz) {
    constexpr int GP_ = GP;
    const auto& cod = A_.cod;
    const auto& scl = A_.scl;
    const int t = me / TOPK, s = me % TOPK, lane = threadIdx.x & 31;
    const int i0 = A_.ia + (cz * 8 + (threadIdx.x >> 5)) * GP_;
    const int e = A_.ids[me];
    const int t2 = nx / TOPK, s2 = nx % TOPK;
    float* xs = xbuf_h();
    float* xs2 = xbuf2_h();
    for (int c = threadIdx.x; c < H / 4; c += 256) {
        ((float4*)xs)[swz4(c)] = ((const float4*)(A_.x + (size_t)t * H))[c];
        ((float4*)xs2)[swz4(c)] = ((const float4*)(A_.x + (size_t)t2 * H))[c];
    }
    BSYNC(256);
    const size_t r0 = (size_t)e * 2 * A_.ldi + 2 * (i0 - A_.ia);
    float acc[2 * GP_], acc2[2 * GP_];
#pragma unroll
    for (int r = 0; r < 2 * GP_; r++) acc[r] = acc2[r] = 0.f;
#pragma unroll
    for (int it = 0; it < 2; it++) {
        const int b = it * 32 + lane;
        if (b < H / 32) {
            float xv[32], yv[32];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                *(float4*)(xv + 4 * k) = ((const float4*)xs)[swz4(b * 8 + k)];
                *(float4*)(yv + 4 * k) = ((const float4*)xs2)[swz4(b * 8 + k)];
            }
            uint4 c[2 * GP_];
            uint16_t sc[2 * GP_];
#pragma unroll
            for (int r = 0; r < 2 * GP_; r++) {
                c[r] = *(const uint4*)(cod + (r0 + r) * (H / 2) + b * 16);
                sc[r] = *(const uint16_t*)(scl + (r0 + r) * (H / 16) + 2 * b);
            }
#pragma unroll
            for (int r = 0; r < 2 * GP_; r++) {
                float d0, d1, f0, f1;
                fp4dot16x2(c[r].x, c[r].y, xv, yv, d0, f0);
                fp4dot16x2(c[r].z, c[r].w, xv + 16, yv + 16, d1, f1);
                acc[r] += d0 * e4m3f(sc[r] & 255) + d1 * e4m3f(sc[r] >> 8);
                acc2[r] += f0 * e4m3f(sc[r] & 255) + f1 * e4m3f(sc[r] >> 8);
            }
        }
    }
    {
        const int rr = lane >> 3, b = 64 + (lane & 7);
        float xv[32], yv[32];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            *(float4*)(xv + 4 * k) = ((const float4*)xs)[swz4(b * 8 + k)];
            *(float4*)(yv + 4 * k) = ((const float4*)xs2)[swz4(b * 8 + k)];
        }
        const uint4 c = *(const uint4*)(cod + (r0 + rr) * (H / 2) + b * 16);
        const uint16_t scv = *(const uint16_t*)(scl + (r0 + rr) * (H / 16) + 2 * b);
        float d0, d1, f0, f1;
        fp4dot16x2(c.x, c.y, xv, yv, d0, f0);
        fp4dot16x2(c.z, c.w, xv + 16, yv + 16, d1, f1);
        const float v = d0 * e4m3f(scv & 255) + d1 * e4m3f(scv >> 8);
        const float v2 = f0 * e4m3f(scv & 255) + f1 * e4m3f(scv >> 8);
#pragma unroll
        for (int r = 0; r < 2 * GP_; r++)
            if (r == rr) {
                acc[r] += v;
                acc2[r] += v2;
            }
    }
    const float fe = 16384.f * A_.f13[e];
#pragma unroll
    for (int r = 0; r < 2 * GP_; r++) {
        acc[r] = warp_sum(acc[r]);
        acc2[r] = warp_sum(acc2[r]);
    }
    if (lane < GP_) {
        float g = acc[0], u = acc[1], g2 = acc2[0], u2 = acc2[1];
#pragma unroll
        for (int q = 1; q < GP_; q++)
            if (lane == q) {
                g = acc[2 * q];
                u = acc[2 * q + 1];
                g2 = acc2[2 * q];
                u2 = acc2[2 * q + 1];
            }
        A_.act[((size_t)t * TOPK + s) * I + i0 + lane] = A_.wts[me] * A_.f2[e] * act_fn(g * fe, u * fe);
        A_.act[((size_t)t2 * TOPK + s2) * I + i0 + lane] = A_.wts[nx] * A_.f2[e] * act_fn(g2 * fe, u2 * fe);
    }
}
__global__ void __launch_bounds__(256, 2) k_gu4p(const __grid_constant__ A_gu4 A_) {
    const int t = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, nr = gridDim.x;
    const int me = t * TOPK + s, e = A_.ids[me];
    // occurrence rank of (t, s) among the entries of expert e (row order), and the next occurrence
    int rk, nx;
    {   // each warp: lane c holds entries c and c + 32 (T * TOPK <= 64), ballots give the rank and the next one
        const int n = nr * TOPK;
        const unsigned m0 = __ballot_sync(0xffffffffu, lane < n && A_.ids[lane] == e);
        const unsigned m1 = __ballot_sync(0xffffffffu, lane + 32 < n && A_.ids[lane + 32] == e);
        const unsigned long long mm = ((unsigned long long)m1 << 32) | m0;
        rk = __popcll(mm & ((1ull << me) - 1ull));
        const unsigned long long above = me < 63 ? mm & ~((2ull << me) - 1ull) : 0ull;
        nx = above ? __ffsll((long long)above) - 1 : -1;
    }
    if (rk & 1) return;   // served by the block of the previous occurrence
    if (nx < 0) {   // a single entry: the per-row b_gu4 (same arithmetic)
        b_gu4<GP>(A_, dim3(blockIdx.z, s, t), gridDim);
        return;
    }
    b_gu4pr(A_, me, nx, blockIdx.z);
}
// [ink-b-xord] per-application order of the routed entries (one 256-thread block, n = T x TOPK <= 256): entries
// counting-sorted by expert id (entry order inside an expert) -> srt; pair jobs for gate / up (2 consecutive users of
// an expert: leader | (partner + 1) << 16), MU-user jobs for down (sorted position | users << 16), in expert-id order.
// The job counts go to cnt[0] / cnt[1]; the kernels' grids are sized for n jobs (graph-safe), extra blocks exit.
struct OrdBuf {
    int cnt[4];
    int srt[MROW * TOPK];
    int pj[MROW * TOPK];
    int dj[MROW * TOPK];
};
__global__ void __launch_bounds__(256) k_order(const int* __restrict__ ids, const int n, const int mu, OrdBuf* __restrict__ ob) {
    __shared__ int sid[MROW * TOPK], cnt[NE], ps[NE], pp[NE], pd[NE], ssrt[MROW * TOPK];
    const int i = threadIdx.x;
    for (int k = i; k < NE; k += 256) cnt[k] = 0;
    __syncthreads();
    int e = -1;
    if (i < n) {
        e = ids[i];
        sid[i] = e;
        atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (i < 32) {   // exclusive scans over the 128 experts (4 per lane): sorted positions, pair jobs, down jobs
        int a[4], b[4], c[4], sa = 0, sb = 0, sc = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int m = cnt[4 * i + q];
            a[q] = sa; b[q] = sb; c[q] = sc;
            sa += m; sb += (m + 1) >> 1; sc += (m + mu - 1) / mu;
        }
        int xa = sa, xb = sb, xc = sc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int ya = __shfl_up_sync(0xffffffffu, xa, o), yb = __shfl_up_sync(0xffffffffu, xb, o),
                      yc = __shfl_up_sync(0xffffffffu, xc, o);
            if (i >= o) { xa += ya; xb += yb; xc += yc; }
        }
        xa -= sa; xb -= sb; xc -= sc;   // exclusive
#pragma unroll
        for (int q = 0; q < 4; q++) {
            ps[4 * i + q] = xa + a[q];
            pp[4 * i + q] = xb + b[q];
            pd[4 * i + q] = xc + c[q];
        }
        if (i == 31) {
            ob->cnt[0] = xb + sb;
            ob->cnt[1] = xc + sc;
        }
    }
    __syncthreads();
    int rk = 0, pos = 0;
    if (i < n) {
        for (int j = 0; j < i; j++) rk += sid[j] == e;
        pos = ps[e] + rk;
        ssrt[pos] = i;
        ob->srt[pos] = i;
    }
    __syncthreads();
    if (i < n) {
        const int m = cnt[e];
        if (!(rk & 1)) ob->pj[pp[e] + (rk >> 1)] = i | ((rk + 1 < m ? ssrt[pos + 1] + 1 : 0) << 16);
        if (rk % mu == 0) ob->dj[pd[e] + rk / mu] = pos | (min(mu, m - rk) << 16);
    }
}
// [ink-b-xord] gate / up over the ordered pair jobs: grid (n jobs, I / (8 GP)), jobs fastest (the users of an expert
// are neighbours in launch order: L2). Per output the k_gu4p arithmetic (pair body / b_gu4 single), bitwise.
__global__ void __launch_bounds__(256, 2) k_gu4o(const __grid_constant__ A_gu4 A_, const OrdBuf* __restrict__ ob) {
    if ((int)blockIdx.x >= ob->cnt[0]) return;
    const int jb = ob->pj[blockIdx.x], me = jb & 0xffff, nx = (jb >> 16) - 1;
    if (nx < 0) b_gu4<GP>(A_, dim3(blockIdx.y, me % TOPK, me / TOPK), gridDim);
    else b_gu4pr(A_, me, nx, blockIdx.y);
}
template <int MB>
__global__ void __launch_bounds__(256, MB) k_gu4mb(const __grid_constant__ A_gu4 A_) {
    b_gu4<GP>(A_, A_.tfast ? dim3(blockIdx.z, blockIdx.y, blockIdx.x) : dim3(blockIdx), gridDim);
}

struct A_gu8 {
    const uint8_t* cod;
    const uint8_t* scl;
    const float* x;
    const float* sc;
    const float* bias;
    int* ids;
    float* wts;
    float* act;
    int tfast;
    int ia = 0, ldi = I;   // [ink-tp-dec1] as A_gu4
};
__device__ __forceinline__ void b_gu8(const A_gu8& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& cod = A_.cod;
    const auto& scl = A_.scl;
    const auto& x = A_.x;
    const auto& sc = A_.sc;
    const auto& bias = A_.bias;
    const auto& ids = A_.ids;
    const auto& wts = A_.wts;
    const auto& act = A_.act;

    const int t = bid_.z, s = bid_.y, lane = threadIdx.x & 31, i = A_.ia + bid_.x * 8 + (threadIdx.x >> 5);
    __shared__ int esh[2];
    int e;
    float wsel;
    if (sc) {
        block_topk(sc, bias, t, s, ids, wts, bid_.x == 0 && s == 0, esh);
        e = esh[0];
        wsel = __int_as_float(esh[1]);
    } else {   // selected by the router's last block
        e = ids[t * TOPK + s];
        wsel = wts[t * TOPK + s];
        BSYNC(256);   // x staging
    }
    const float* xs = x + (size_t)t * H;
    const size_t r0 = (size_t)e * 2 * A_.ldi + 2 * (i - A_.ia);
    float d[2];
#pragma unroll
    for (int g = 0; g < 2; g++) {
        const uint8_t* cr = cod + (r0 + g) * H;
        const uint8_t* sr = scl + (r0 + g) * (H / 32);
        float acc = 0.f;
#pragma unroll
        for (int it = 0; it < 5; it++) {
            const int b = it * 32 + lane;   // 16 B = 16 elements, scale per 32 = b / 2
            if (b < H / 16) acc += fp8dot16(*(const uint4*)(cr + b * 16), xs + b * 16) * __uint_as_float((uint32_t)sr[b >> 1] << 23);
        }
        d[g] = warp_sum(acc) * 256.f;
    }
    if (lane == 0) act[((size_t)t * TOPK + s) * I + i] = wsel * act_fn(d[0], d[1]);
}
__global__ void __launch_bounds__(256) k_gu8(const __grid_constant__ A_gu8 A_) {
    b_gu8(A_, A_.tfast ? dim3(blockIdx.z, blockIdx.y, blockIdx.x) : dim3(blockIdx), gridDim);
}
// [ink-tp-x8sh] MXFP8 gate / up of row steps (> 8 rows) over user jobs (expert, <= 4 users; from k_order in
// expert-id order; plain and <= 8 rows keep b_gu8: the CW form loses there, +0.5 % plain). b_gu8 is L1-bound (ncu: L1/TEX 98 %, DRAM 32 %): every warp reads 4 B of fp32 x per
// weight byte and uses it for 2 rows. Here a warp owns CW columns (2 CW rows) and each user's x unit is read once
// for all of them; the expert rows' 16 B units are read once for all users. Per output the b_gu8 expression in the
// same order (sum over the 5 lane steps, warp_sum, x 256): bitwise. grid (jobs, ldi / (8 CW)); extra blocks exit.
constexpr int X8RW = 4;   // [ink-tp-x8sh] hidden rows per warp of k_dn8r
constexpr int X8CW = 4;   // columns per warp (TP_UNIT 32 / (8 X8CW) must divide)
template <int CW>
__global__ void __launch_bounds__(256, 2) k_gu8s(const __grid_constant__ A_gu8 A_, const OrdBuf* __restrict__ ob) {
    if ((int)blockIdx.x >= ob->cnt[1]) return;
    const int jb = ob->dj[blockIdx.x], pos = jb & 0xffff, nu = jb >> 16;
    const int lane = threadIdx.x & 31, i0 = A_.ia + (blockIdx.y * 8 + (threadIdx.x >> 5)) * CW;
    int me[4];
#pragma unroll
    for (int u = 0; u < 4; u++) me[u] = ob->srt[pos + min(u, nu - 1)];
    const int e = A_.ids[me[0]];
    const size_t r0 = (size_t)e * 2 * A_.ldi + 2 * (i0 - A_.ia);
    float acc[2 * CW][4];
#pragma unroll
    for (int r = 0; r < 2 * CW; r++)
#pragma unroll
        for (int u = 0; u < 4; u++) acc[r][u] = 0.f;
#pragma unroll
    for (int it = 0; it < 5; it++) {
        const int b = it * 32 + lane;
        if (b < H / 16) {
            uint4 w[2 * CW];
            float sv[2 * CW];
#pragma unroll
            for (int r = 0; r < 2 * CW; r++) {
                w[r] = *(const uint4*)(A_.cod + (r0 + r) * H + b * 16);
                sv[r] = __uint_as_float((uint32_t)A_.scl[(r0 + r) * (H / 32) + (b >> 1)] << 23);
            }
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (u < nu) {
                    float xr[16];
                    const float4* xp = (const float4*)(A_.x + (size_t)(me[u] / TOPK) * H + b * 16);
#pragma unroll
                    for (int q = 0; q < 4; q++) *(float4*)(xr + 4 * q) = xp[q];
#pragma unroll
                    for (int r = 0; r < 2 * CW; r++) acc[r][u] += fp8dot16(w[r], xr) * sv[r];
                }
        }
    }
#pragma unroll
    for (int u = 0; u < 4; u++)
        if (u < nu) {
            float g[CW], v[CW];
#pragma unroll
            for (int c = 0; c < CW; c++) {
                g[c] = warp_sum(acc[2 * c][u]) * 256.f;
                v[c] = warp_sum(acc[2 * c + 1][u]) * 256.f;
            }
            if (lane < CW) {
                float gg = g[0], vv = v[0];
#pragma unroll
                for (int c = 1; c < CW; c++)
                    if (lane == c) {
                        gg = g[c];
                        vv = v[c];
                    }
                A_.act[(size_t)me[u] * I + i0 + lane] = A_.wts[me[u]] * act_fn(gg, vv);
            }
        }
}

