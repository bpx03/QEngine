// Shared GEMV kernels (27B, Flash-Next / Qwen4): launchers. Lines 1596-2100 of gemv.cu before the shared-kernels split.
// Holds: pick_warps, glu_interleave_rows, repack_q8, gemv_q8h, prefetch_l2, gemv_w8_ks / push / conv / w8v_set / w8, tile_w8 and the remaining launchers.
// Piece of gemv.cu, included there at file scope in the old order; not a standalone file.
int pick_warps(int tiles, int units, bool w4, bool int8) {
    // Aim for ~2k resident warps on 82 SMs so enough loads are in flight. Matrices with <= 512
    // tiles (N <= 8192: down, qkv, o, DeltaNet in) can use fewer, longer K slices
    // (QE_GEMV_NW_SMALL, e.g. 4): the m <= 8 GEMV is as fast and the skinny kernel benefits.
    // fp16-accumulate path (QE_GEMV_H16): 5 slices measured best for its kernels over m = 1..32 (7: m = 24/32
    // 20-25% slower on these matrices; 4: m = 12/16 7% slower); the bf16 path keeps its default
    static const int nw_small = env_int("QE_GEMV_NW_SMALL", gemv_h16_on() ? 5 : 0);
    static const int wtgt = env_int("QE_GEMV_WTGT", 2048);  // (q27_1card experiment: resident-warp target)
    static const int nwf = env_int("QE_GEMV_NW_FORCE", 0);  // (q27_1card experiment: every W4 GEMV takes nw)
    // (INT8 matrices keep the old rule: the INT8 head with QE_HEAD4R=0, the Q8 checkpoint's layers; review M2)
    if (w4 && !int8 && nwf > 0) return std::min({nwf, units, kW4hwMaxWarps});  // (<= 5: one split for every kernel and row count; re-review N4)
    // [q27-gemv-nw] 1-card shapes where the ~2,048-warp rule picks a bad split (sweep over 1..32 rows):
    // DeltaNet in (1,024 tiles x 40 groups) 2 -> 4, full-attention qkv (896 x 40) 3 -> 5, the INT4 verify head
    // (>= 8,192 tiles x 40) 1 -> 4; every row count of a shape keeps one split (batch == alone). QE_GEMV_NW_RULE=0: off
    static const bool nw_rule = env_int("QE_GEMV_NW_RULE", 1) != 0;
    if (w4 && !int8 && nw_rule && units == 40) {
        if (tiles == 1024) return 4;
        if (tiles == 896) return 5;
        if (tiles >= 8192) return 4;
    }
    int wpt = (wtgt + tiles - 1) / tiles;
    if (w4 && nw_small > 0 && tiles <= 512 && wpt > nw_small) wpt = nw_small;
    if (wpt > kMaxWarps) wpt = kMaxWarps;
    if (wpt > units) wpt = units;
    if (wpt < 1) wpt = 1;
    return wpt;
}

void glu_interleave_rows(const int32_t* src_q, const bf16* src_s, int n, int k, int32_t* dst_q,
                         bf16* dst_s, cudaStream_t st, int bits) {
    CHECK(n % 16 == 0 && (bits == 4 || bits == 8), "glu rows %d bits %d", n, bits);
    glu_rows_kernel<<<n, 256, 0, st>>>(src_q, src_s, n, k, dst_q, dst_s, k * bits / 32);
}

void repack_q8(const int32_t* src_q, const bf16* src_s, int n, int k, uint4* dst_q, bf16* dst_s, cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 128 == 0, "repack_q8 %d %d", n, k);
    const size_t words = (size_t)n * k / 4;
    repack_q8_kernel<<<(words + 255) / 256, 256, 0, st>>>(src_q, n, k, reinterpret_cast<uint32_t*>(dst_q));
    const size_t ns = (size_t)n * (k / 128);
    repack_scales_kernel<<<(ns + 255) / 256, 256, 0, st>>>(src_s, n, k, dst_s);
}

// Q8 decode GEMV on XH activations (the H16 path of an INT8 checkpoint): <= 32 rows per launch (more: row blocks of
// 32, every row's result is independent of the others), NT = 1 prefetching kernel / NT = 2..4 per-chunk kernels
static void gemv_q8h(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st, __half* yh,
                     int ldyh) {
    for (int r0 = 0; r0 < m; r0 += kMaxGemvW4Tokens) {
        const int mm = std::min(kMaxGemvW4Tokens, m - r0);
        const __half* x0 = xh + (size_t)r0 * ldx;
        __half* yh0 = yh ? yh + (size_t)r0 * ldyh : nullptr;
        // GLU: y is the bf16 activation buffer [m][ldy]
        float* y0 = w.glu ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(y) + (size_t)r0 * ldy) : y + (size_t)r0 * ldy;
        const int tiles = w.n / 16, nw = pick_warps(tiles, w.k / 128, true, true), ntt = (mm + 7) / 8;
        CHECK(ntt == 1 || nw <= kW4hwMaxWarps, "gemv_q8h slices %d", nw);
        if (ntt == 1) gemv_q8h_kernel1<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu, yh0, ldyh);
        else if (ntt == 2) gemv_q8h_kernel2<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu, yh0, ldyh);
        else if (ntt == 3) gemv_q8h_kernel3<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu, yh0, ldyh);
        else gemv_q8h_kernel4<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu, yh0, ldyh);
    }
}

void prefetch_l2(const void* p, size_t bytes, cudaStream_t st) {
    prefetch_l2_kernel<<<16, 256, 0, st>>>((const char*)p, bytes);
}

// [qfn-bdec-rks] 9..32 rows (the engine uses it from FLASH_KS_MIN_ROWS = 17), K split over ks blocks per tile (the slices' partials at y + i * ystride, summed by the
// caller: another sum order than gemv_w8), the warps gemv_w8 picks (at most one per 128-group of a slice)
void gemv_w8_ks(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, int ks, size_t ystride) {
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m > 8 && m <= 32 && ks >= 1 && ks <= w.k / 128, "gemv_w8_ks");
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    uint4* xp = g_xpack[dev];
    CHECK(xp && w.k <= kXpackMaxK, "gemv workspace (k=%d)", w.k);
    const int tiles = w.n / 16, ntiles = m <= 16 ? 2 : (m + 7) / 8;
    const int nw = std::min(pick_warps(tiles, w.k / 128, true, true), std::max(1, w.k / 128 / ks));
    const int items = ntiles * (w.k / 32) * 32;
    xpack_kernel<<<(items + 255) / 256, 256, 0, st>>>(x, ldx, w.k, m, ntiles, xp, true);
    const dim3 g(tiles, ks);
    if (ntiles == 2) gemv_w8p_kernel<2><<<g, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, ystride);
    else if (ntiles == 3) gemv_w8p_kernel<3><<<g, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, ystride);
    else gemv_w8p_kernel<4><<<g, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, ystride);
}

// [q35-w8v] gemv_w8v_set's values are read at every call, so a setter call takes effect for the launches and graph
// captures after it ([f8-w8v], qwen4_review F8; graphs captured before it keep the old choice). Only the env overrides
// are cached, and a set QE_W8V_* wins over the setter (unset or invalid: the setter's value). The setter and the GEMVs
// may run on different host threads, so the four values are published as ONE 64-bit atomic ([f18-fix], f1_f8_review
// L1): a reader sees either the old tuple or the new one, never a mix. Layout: pw 8 bits, d 8, tmin 24, tmax 24
// (each clamped at store; tmax = 0xFFFFFF means no upper bound). Clamping keeps the behaviour: pw <= 0 is off, d <= 1
// is the 1-group kernel, tmin <= 0 matches every tile count, and a GEMV has far fewer than 2^24 tiles.
struct W8vCfg { int pw, d, tmin, tmax; };
static constexpr uint32_t kW8vTMaxNone = 0xFFFFFFu;
static constexpr uint64_t w8v_pack(int pw, int d, int tmin, int tmax) {
    auto cl = [](int v, uint32_t hi) { return v <= 0 ? 0ull : (uint64_t)((uint32_t)v < hi ? (uint32_t)v : hi); };
    return cl(pw, 0xFFu) | cl(d, 0xFFu) << 8 | cl(tmin, 0xFFFFFFu) << 16 | cl(tmax, kW8vTMaxNone) << 40;
}
static std::atomic<uint64_t> g_w8v{w8v_pack(0, 1, 0, kW8vTMaxNone)};
static W8vCfg w8v_cfg() {
    static const int e_pw = env_int("QE_W8V_PW", INT_MIN), e_d = env_int("QE_W8V_D", INT_MIN);
    static const int e_min = env_int("QE_W8V_MIN_TILES", INT_MIN), e_max = env_int("QE_W8V_MAX_TILES", INT_MIN);
    const uint64_t v = g_w8v.load(std::memory_order_relaxed);
    const uint32_t tm = (uint32_t)(v >> 40) & 0xFFFFFFu;
    const int pw = (int)(v & 0xFF), d = (int)(v >> 8 & 0xFF), tmin = (int)(v >> 16 & 0xFFFFFF);
    const int tmax = tm == kW8vTMaxNone ? (1 << 30) : (int)tm;
    auto pick = [](int e, int g) { return e != INT_MIN ? e : g; };
    return {pick(e_pw, pw), pick(e_d, d), pick(e_min, tmin), pick(e_max, tmax)};
}
void gemv_w8_push(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, const FzAr& fz) {  // no caller since dead-flags; kept: gemv.cuh is in the GEMM tune key
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= 8 && fz.ngpu > 1 && w.n / 16 * kFzWords <= fz.hwp, "gemv_w8_push");
    const W8vCfg c = w8v_cfg();
    const int vpw = c.pw, vmin = c.tmin, vmax = c.tmax;
    const int tiles = w.n / 16, nw = pick_warps(tiles, w.k / 128, true, true);
    const int pw = vpw > 0 && vpw < nw && tiles >= vmin && tiles <= vmax ? vpw : nw;
    gemv_w8v_kernel<1, false, true><<<tiles, pw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, nw, W8ConvArgs(), fz);
}
void gemv_w8_conv(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, const W8ConvArgs& cv) {
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= 8 && cv.ch % 16 == 0 && cv.ch <= w.n, "gemv_w8_conv");
    const W8vCfg c = w8v_cfg();
    const int vpw = c.pw, vmin = c.tmin, vmax = c.tmax;
    const int tiles = w.n / 16, nw = pick_warps(tiles, w.k / 128, true, true);
    const int pw = vpw > 0 && vpw < nw && tiles >= vmin && tiles <= vmax ? vpw : nw;  // pw = nw: gemv_w8_kernel's warps
    gemv_w8v_kernel<1, true><<<tiles, pw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, nw, cv);
}
void gemv_w8v_set(int pw, int d, int tmin, int tmax) {
    g_w8v.store(w8v_pack(pw, d, tmin, tmax), std::memory_order_relaxed);  // one store: the tuple is never torn
}

void gemv_w8(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= kMaxBatchRows, "gemv_w8");
    static const bool s_on = env_int("QE_W8S", 1);
    if (m > 32 && !(s_on && pick_warps(w.n / 16, w.k / 128, true, true) == 1)) {  // two calls (rows independent)
        gemv_w8(w, x, ldx, y, ldy, 32, st);
        gemv_w8(w, x + (size_t)32 * ldx, ldx, y + (size_t)32 * ldy, ldy, m - 32, st);
        return;
    }
    const int tiles = w.n / 16;
    const int nw = pick_warps(tiles, w.k / 128, true, true);
    if (m <= 8) {
        // [q35-w8v] QE_W8V_PW = physical warps per tile (0: gemv_w8_kernel), QE_W8V_D = weight groups in flight (1..3)
        // (defaults from gemv_w8v_set, the caller's measured choice, read at every call; the env overrides it: w8v_cfg)
        const W8vCfg c = w8v_cfg();
        const int vpw = c.pw, vd = c.d, vmin = c.tmin, vmax = c.tmax;
        if (vpw > 0 && vpw < nw && tiles >= vmin && tiles <= vmax) {
            if (vd <= 1) gemv_w8v_kernel<1><<<tiles, vpw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, nw);
            else if (vd == 2) gemv_w8v_kernel<2><<<tiles, vpw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, nw);
            else gemv_w8v_kernel<3><<<tiles, vpw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, nw);
            return;
        }
        static const int hoist = env_int("QE_W8_HOIST", 0);  // [q35-w8hoist] loads one group ahead (bit-identical)
        if (hoist) gemv_w8h_kernel<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m);
        else gemv_w8_kernel<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m);
        return;
    }
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    uint4* xp = g_xpack[dev];
    CHECK(xp && w.k <= kXpackMaxK, "gemv workspace (k=%d)", w.k);
    const int ntiles = m <= 16 ? 2 : (m + 7) / 8;
    const int items = ntiles * (w.k / 32) * 32;
    xpack_kernel<<<(items + 255) / 256, 256, 0, st>>>(x, ldx, w.k, m, ntiles, xp, true);
    // staged-activation kernel for single-slice matrices (the lm_head vocab shard): 9..32 rows
    // (QE_W8S=0 restores gemv_w8p). 8 warps x 1 tile, 3 stages measured best (4/16 warps,
    // 2 tiles per warp and 4 stages within 1-2 %, 16 warps x 2 tiles spills at NT = 4)
    if (s_on && nw == 1) {
        constexpr int WB = 8;
        const int blocks = (tiles + WB - 1) / WB;
        // 33..64 rows (batched steps with one draft per sequence beyond 16 sequences): same kernel, NT 5..8
        static const int wb_hi = env_int("QE_W8S_WB", 8);  // warps per block, 33..64 rows
        if (ntiles > 4 && wb_hi == 4) {
            const int b4 = (tiles + 3) / 4;
            if (ntiles == 5) gemv_w8s_kernel<5, 4, 1, 3><<<b4, 128, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else if (ntiles == 6) gemv_w8s_kernel<6, 4, 1, 2><<<b4, 128, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else if (ntiles == 7) gemv_w8s_kernel<7, 4, 1, 2><<<b4, 128, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else gemv_w8s_kernel<8, 4, 1, 2><<<b4, 128, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            return;
        }
        if (ntiles > 4) {
            if (ntiles == 5) gemv_w8s_kernel<5, WB, 1, 3><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else if (ntiles == 6) gemv_w8s_kernel<6, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else if (ntiles == 7) gemv_w8s_kernel<7, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            else gemv_w8s_kernel<8, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
            return;
        }
        if (ntiles == 2) gemv_w8s_kernel<2, WB, 1, 3><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
        else if (ntiles == 3) gemv_w8s_kernel<3, WB, 1, 3><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
        else gemv_w8s_kernel<4, WB, 1, 3><<<blocks, WB * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, tiles);
        return;
    }
    if (ntiles == 2) gemv_w8p_kernel<2><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m);
    else if (ntiles == 3) gemv_w8p_kernel<3><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m);
    else gemv_w8p_kernel<4><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m);
}

// pre-quantized INT8 (row-major int8 [N][K], bf16 scales [N][K/128], as quantize_w8 computes them) -> the W8 layout;
// the same fragment index math as quantize_w8_kernel, so a checkpoint storing quantize_w8's values loads bit-identical
__global__ void tile_w8_kernel(const int8_t* __restrict__ src, const bf16* __restrict__ ssrc, int N, int K,
                               uint8_t* __restrict__ q, bf16* __restrict__ s) { QE_IDLE_PROBE_SITE;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K) return;
    const int row = (int)(i / K), k = (int)(i % K);
    const int rt = row >> 4, rr = row & 15;
    const int ks = k >> 4, col = k & 15;
    const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
    const int ln = (rr & 7) * 4 + tq;
    const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
    const size_t base = (((size_t)rt * (K >> 5) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8;
    q[base + ai] = (uint8_t)src[i];
    if ((k & 127) == 0) s[((size_t)rt * (K >> 7) + (k >> 7)) * 16 + rr] = ssrc[(size_t)row * (K >> 7) + (k >> 7)];
}

// [q35-i4a-pf8] the INT4 W4 layout (repack_w4) -> the W8 layout (tile_w8) with the same codes (q in [-8, 7] as int8)
// and the same group scales: exact. The scale layouts of W4 and W8 coincide ([16-row tile][group][16]), so the W8
// matrix reuses w.s. One thread per W4 word (8 nibbles).
__global__ void w4_to_w8_kernel(const uint32_t* __restrict__ src, int N, int K, uint8_t* __restrict__ q) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * K / 8) return;
    const int j = idx & 3, lane = (idx >> 2) & 31;
    const size_t chunk_id = idx >> 7;
    const int chunks = K >> 6;
    const int r = chunk_id / chunks, c = chunk_id % chunks;
    const int g = lane >> 2, t = lane & 3;
    const int k0 = c * 64 + j * 16 + 2 * t;
    const int row0 = r * 16 + g;
    const uint32_t v = src[idx];
    // nibble order of repack_w4_kernel: a0 (row, k0) a2 (row+8, k0) a4 (row, k0+8) a6 (row+8, k0+8) a1 (row, k0+1)
    // a3 (row+8, k0+1) a5 (row, k0+9) a7 (row+8, k0+9)
    const int dr[8] = {0, 8, 0, 8, 0, 8, 0, 8}, dk[8] = {0, 0, 8, 8, 1, 1, 9, 9};
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int row = row0 + dr[n], kk = k0 + dk[n];
        const int rt = row >> 4, rr = row & 15;
        const int ks = kk >> 4, col = kk & 15;
        const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
        const int ln = (rr & 7) * 4 + tq;
        const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
        const size_t base = (((size_t)rt * (K >> 5) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8;
        q[base + ai] = (uint8_t)(int8_t)((int)((v >> (4 * n)) & 15u) - 8);
    }
}

W8 w4_to_w8(const W4& w, uint4* dst_q, cudaStream_t st) {
    CHECK(w.bits == 4 && !w.glu && w.n % 16 == 0 && w.k % 128 == 0, "w4_to_w8 %d %d", w.n, w.k);
    const size_t words = (size_t)w.n * w.k / 8;
    w4_to_w8_kernel<<<(unsigned)((words + 255) / 256), 256, 0, st>>>(reinterpret_cast<const uint32_t*>(w.q), w.n, w.k,
                                                                     reinterpret_cast<uint8_t*>(dst_q));
    W8 o;
    o.q = dst_q; o.s = w.s; o.n = w.n; o.k = w.k;
    return o;
}

void tile_w8(const int8_t* src, const bf16* ssrc, int n, int k, uint4* dst_q, bf16* dst_s, cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 128 == 0, "tile_w8 %d %d", n, k);
    const size_t e = (size_t)n * k;
    tile_w8_kernel<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(src, ssrc, n, k, (uint8_t*)dst_q, dst_s);
}

void quantize_w8(const bf16* src, int n, int k, uint4* dst_q, bf16* dst_s, cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 128 == 0, "quantize_w8 %d %d", n, k);
    const size_t warps = (size_t)n * (k / 128);
    quantize_w8_kernel<<<(warps * 32 + 255) / 256, 256, 0, st>>>(src, n, k, (uint8_t*)dst_q, dst_s);
}

void quantize_w4_rtn(const bf16* src, int n, int k, int32_t* dst_q, bf16* dst_s, cudaStream_t st) {
    CHECK(k % 128 == 0, "rtn k %d", k);
    const size_t warps = (size_t)n * (k / 128);
    quantize_rtn_kernel<<<(warps * 32 + 255) / 256, 256, 0, st>>>(src, n, k, dst_q, dst_s);
}

void gemv_workspace_init() {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!g_xpack[dev]) {
        CUDA_CHECK(cudaMalloc(&g_xpack[dev], (size_t)kMaxBatchRows * kXpackMaxK * 2));
        skinny_init();
        gemv_x_init();
        // The DeltaNet ab projection (gemv_w16h) runs on a second stream beside dn_in (gemv_w4hw). Left to
        // the driver the two get different smem carveouts (w16h: 13 KB/block x 5 -> presumably the 100 KB
        // one, w4hw: 5 x 8.5 KB -> 64 KB); an SM cannot run blocks of both configs at once, so dn_in loses the
        // SMs holding ab blocks until they drain (engine pattern, 24 rows 25 -> 42 us/call, 32 rows 45 ->
        // 59). One carveout for both (50 % -> 64 KB on w16h; 64 %+ on w4hw costs it L1) removes that, bit
        // for bit the same results. QE_W16H_CARVE=-1: driver default
        static const int carve = env_int("QE_W16H_CARVE", 50);
        if (carve >= 0) gemv_set_carveout(carve, 1);
    }
}


int g_w4hw3_mode = -1;  // microbench override: -1 rule, 0 uncapped NT=3, 1 capped (5 blocks/SM)

static int sm_count() {
    static int n[16] = {};
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!n[dev]) CUDA_CHECK(cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev));
    return n[dev];
}

bool gemv_h16_on() {
    static const bool on = env_int("QE_GEMV_H16", 1);  // default on, 0 disables
    return on;
}

void xh_pack(const bf16* x, int ldx, int K, int m, __half* xh, int ldxh, cudaStream_t st) {
    CHECK(K % 64 == 0 && ldxh % 64 == 0, "xh_pack %d %d", K, ldxh);
    const size_t n = (size_t)m * K;
    xh_pack_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, ldx, K, m, xh, ldxh);
}

void gemv_w4h(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st,
              __half* yh, int ldyh) {
    if (w.bits == 8) {
        CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= kMaxBatchRows && ldx % 64 == 0 &&
              (reinterpret_cast<uintptr_t>(xh) & 127) == 0 && (!yh || ldyh % 64 == 0),
              "gemv_q8h %d %d %d %d", w.n, w.k, m, ldx);
        gemv_q8h(w, xh, ldx, y, ldy, m, st, yh, ldyh);
        return;
    }
    if (m > kMaxGemvW4Tokens) {  // 33..64 rows: the wide kernel (same numerics)
        CHECK(m <= kMaxBatchRows, "gemv_w4h rows %d", m);
        if (gemv_w4hx(w, xh, ldx, y, ldy, m, st, yh, ldyh)) return;
        // its reduction buffer does not hold the shape (the INT4 head, qkv at 5 slices; review H2): two calls (rows are
        // independent, same slices: same numerics). GLU: y is the bf16 activation buffer [m][ldy]
        gemv_w4h(w, xh, ldx, y, ldy, kMaxGemvW4Tokens, st, yh, ldyh);
        float* y1 = w.glu ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(y) + (size_t)kMaxGemvW4Tokens * ldy)
                          : y + (size_t)kMaxGemvW4Tokens * ldy;
        gemv_w4h(w, xh + (size_t)kMaxGemvW4Tokens * ldx, ldx, y1, ldy, m - kMaxGemvW4Tokens, st,
                 yh ? yh + (size_t)kMaxGemvW4Tokens * ldyh : nullptr, ldyh);
        return;
    }
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= kMaxGemvW4Tokens && ldx % 64 == 0 &&
          (reinterpret_cast<uintptr_t>(xh) & 127) == 0 && (!yh || ldyh % 64 == 0),
          "gemv_w4h %d %d %d %d", w.n, w.k, m, ldx);
    const int tiles = w.n / 16;
    const int ntt = (m + 7) / 8;
    const int nw = pick_warps(tiles, w.k / 128, true);
    // 25..32 rows on matrices of >= 352 tiles (gate_up, DeltaNet in, qkv): tile pairs per warp (gemv_x.cu), the
    // B fragments feed twice the mma: 32 rows gate_up 66 -> 56 us, dn_in 47 -> 37, qkv 45 -> 36 (QE_W4HP=0 off)
    static const bool hp_on = env_int("QE_W4HP", 1);
    if (hp_on && m >= 25 && tiles >= 352 && gemv_w4hx(w, xh, ldx, y, ldy, m, st, yh, ldyh)) return;
    if (ntt > 1 && skinny_use(w.n, m) && skinny_w4h(w, xh, ldx, y, ldy, m, st, yh, ldyh)) return;
    CHECK(ntt == 1 || nw <= kW4hwMaxWarps, "gemv_w4hw slices %d", nw);
#define QE_W4H(NT_) gemv_w4hw##NT_<<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, xh, ldx, y, ldy, m, w.glu, yh, ldyh)
    static const int pack = std::max(1, std::min(8, env_int("QE_GEMV_PACK", 1)));  // [q27-gemv-pack] tiles per block where nw = 1 (1: off; <= 8: 256 threads)
    if (ntt == 1 && nw == 1 && pack > 1)
        gemv_w4h_kernel<1><<<(tiles + pack - 1) / pack, pack * 32, 0, st>>>(w.q, w.s, w.k, xh, ldx, y, ldy, m, w.glu, yh, ldyh, pack, tiles);
    else if (ntt == 1) gemv_w4h_kernel<1><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, xh, ldx, y, ldy, m, w.glu, yh, ldyh);
    else if (ntt == 2) QE_W4H(2);
    // NT = 3: the 5-blocks/SM kernel only where it saves a wave (4 x SMs < tiles <= 5 x SMs: dn_in);
    // elsewhere the uncapped one is 2-6 % faster (down/qkv/o at 24 rows)
    else if (ntt == 3 && (g_w4hw3_mode == 1 || (g_w4hw3_mode < 0 && tiles > 4 * sm_count() && tiles <= 5 * sm_count())))
        QE_W4H(3);
    else if (ntt == 3) QE_W4H(3w);
    else QE_W4H(4);
#undef QE_W4H
}

void gemv_w4(const W4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    if (w.bits == 8) {  // Q8 on bf16 activations (QE_GEMV_H16=0): row blocks of <= 32
        CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= kMaxBatchRows, "gemv_q8 %d %d %d", w.n, w.k, m);
        const int tiles = w.n / 16, nw = pick_warps(tiles, w.k / 128, true, true);
        for (int r0 = 0; r0 < m; r0 += kMaxGemvW4Tokens) {
            const int mm = std::min(kMaxGemvW4Tokens, m - r0), ntt = (mm + 7) / 8;
            const bf16* x0 = x + (size_t)r0 * ldx;
            float* y0 = w.glu ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(y) + (size_t)r0 * ldy) : y + (size_t)r0 * ldy;
            if (ntt == 1) gemv_q8_kernel<1><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu);
            else if (ntt == 2) gemv_q8_kernel<2><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu);
            else if (ntt == 3) gemv_q8_kernel<3><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu);
            else gemv_q8_kernel<4><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x0, ldx, y0, ldy, mm, w.glu);
        }
        return;
    }
    if (m > kMaxGemvW4Tokens && m <= kMaxBatchRows) {  // 33..64 rows (draft head of a wide step): two calls
        gemv_w4(w, x, ldx, y, ldy, 32, st);
        gemv_w4(w, x + (size_t)32 * ldx, ldx, y + (size_t)32 * ldy, ldy, m - 32, st);
        return;
    }
    CHECK(w.n % 16 == 0 && w.k % 128 == 0 && m >= 1 && m <= kMaxGemvW4Tokens, "gemv_w4 %d %d %d",
          w.n, w.k, m);
    const int tiles = w.n / 16;
    const int nw = pick_warps(tiles, w.k / 128, true);
    if (m <= 8) {
        gemv_w4_kernel<1><<<tiles, nw * 32, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m, w.glu);
        return;
    }
    if (skinny_use(w.n, m) && skinny_w4(w, x, ldx, y, ldy, m, st)) return;
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    uint4* xp = g_xpack[dev];
    CHECK(xp && w.k <= kXpackMaxK, "gemv workspace (k=%d)", w.k);
    // 8-token mma tiles: 2 (m <= 16), 3 (m <= 24) or 4 - past 16 rows the kernel is no longer bound
    // by DRAM, so a padding tile costs real time
    const int ntt = (m + 7) / 8, ntiles = ntt <= 2 ? 2 : ntt;
    const int items = ntiles * (w.k / 32) * 32;
    xpack_kernel<<<(items + 255) / 256, 256, 0, st>>>(x, ldx, w.k, m, ntiles, xp, false);
    static const int rt_env = env_int("QE_GEMV_RT", 1);
    const int rt = tiles % rt_env == 0 ? rt_env : 1;
    const int nwr = pick_warps(tiles / rt, w.k / 128, true);
#define QE_W4P(NT_, RT_) gemv_w4p_kernel<NT_, RT_><<<tiles / RT_, nwr * 32, 0, st>>>(w.q, w.s, w.k, xp, y, ldy, m, w.glu)
    if (ntiles == 2) {
        if (rt == 4) QE_W4P(2, 4); else if (rt == 2) QE_W4P(2, 2); else QE_W4P(2, 1);
    } else if (ntiles == 3) {
        if (rt == 4) QE_W4P(3, 4); else if (rt == 2) QE_W4P(3, 2); else QE_W4P(3, 1);
    } else {
        if (rt == 4) QE_W4P(4, 4); else if (rt == 2) QE_W4P(4, 2); else QE_W4P(4, 1);
    }
#undef QE_W4P
}

void gemv_w16(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st,
              int ksplit, size_t ystride) {
    CHECK(w.n % 16 == 0 && w.k % 16 == 0 && m >= 1 && m <= kMaxBatchRows, "gemv_w16 %d %d %d",
          w.n, w.k, m);
    if (m > 32) {  // 33..64 rows: two calls (rows are independent)
        gemv_w16(w, x, ldx, y, ldy, 32, st, ksplit, ystride);
        gemv_w16(w, x + (size_t)32 * ldx, ldx, y + (size_t)32 * ldy, ldy, m - 32, st, ksplit, ystride);
        return;
    }
    const int tiles = w.n / 16;
    const int nw = pick_warps(tiles * ksplit, w.k / 16 / ksplit);
    if (m <= 8)
        gemv_w16_kernel<1><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, x, ldx, y, ldy, m, ystride);
    else if (m <= 16)
        gemv_w16_kernel<2><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, x, ldx, y, ldy, m, ystride);
    else if (m <= 24)
        gemv_w16_kernel<3><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, x, ldx, y, ldy, m, ystride);
    else
        gemv_w16_kernel<4><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, x, ldx, y, ldy, m, ystride);
}


void gemv_w16h(const W16& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st,
               int ksplit, size_t ystride) {
    CHECK(w.n % 16 == 0 && w.k % 64 == 0 && m >= 1 && m <= kMaxBatchRows && ldx % 64 == 0,
          "gemv_w16h %d %d %d", w.n, w.k, m);
    if (m > 32) {  // 33..64 rows: two calls (rows are independent)
        gemv_w16h(w, xh, ldx, y, ldy, 32, st, ksplit, ystride);
        gemv_w16h(w, xh + (size_t)32 * ldx, ldx, y + (size_t)32 * ldy, ldy, m - 32, st, ksplit, ystride);
        return;
    }
    const int tiles = w.n / 16;
    const int nw = pick_warps(tiles * ksplit, w.k / 16 / ksplit);
    if (m <= 8)
        gemv_w16h_kernel<1><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, xh, ldx, y, ldy, m, ystride);
    else if (m <= 16)
        gemv_w16h_kernel<2><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, xh, ldx, y, ldy, m, ystride);
    else if (m <= 24)
        gemv_w16h_kernel<3><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, xh, ldx, y, ldy, m, ystride);
    else
        gemv_w16h_kernel<4><<<dim3(tiles, ksplit), nw * 32, 0, st>>>(w.w, w.k, xh, ldx, y, ldy, m, ystride);
}

void w16_to_h(const W16& src, uint4* dst, cudaStream_t st) {
    const size_t n = (size_t)src.n * src.k / 2;
    w16_to_h_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(reinterpret_cast<const uint32_t*>(src.w),
                                                                reinterpret_cast<uint32_t*>(dst), n);
}

void repack_w4(const int32_t* src_q, const bf16* src_s, int n, int k, uint4* dst_q, bf16* dst_s,
               cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 128 == 0, "repack_w4 %d %d", n, k);
    size_t words = (size_t)n * k / 8;
    repack_w4_kernel<<<(words + 255) / 256, 256, 0, st>>>(src_q, n, k,
                                                         reinterpret_cast<uint32_t*>(dst_q));
    size_t ns = (size_t)n * (k / 128);
    repack_scales_kernel<<<(ns + 255) / 256, 256, 0, st>>>(src_s, n, k, dst_s);
}

void repack_w16(const bf16* src, int n, int k, uint4* dst, cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 16 == 0, "repack_w16 %d %d", n, k);
    size_t words = (size_t)n * k / 2;
    repack_w16_kernel<<<(words + 255) / 256, 256, 0, st>>>(src, n, k,
                                                          reinterpret_cast<uint32_t*>(dst));
}

// shared-memory carveout preference (percent, -1 = driver default) of the decode GEMV kernels on the current
// device; which: 0 all, 1 gemv_w16h only (the engine default, gemv_workspace_init), 2 the INT4 ones only
void gemv_set_carveout(int pct, int which) {
    const int v = pct < 0 ? (int)cudaSharedmemCarveoutDefault : pct;
    const auto a = cudaFuncAttributePreferredSharedMemoryCarveout;
    if (which != 1) {
        CUDA_CHECK(cudaFuncSetAttribute(gemv_w4hw2, a, v));
        CUDA_CHECK(cudaFuncSetAttribute(gemv_w4hw3, a, v));
        CUDA_CHECK(cudaFuncSetAttribute(gemv_w4hw3w, a, v));
        CUDA_CHECK(cudaFuncSetAttribute(gemv_w4hw4, a, v));
        CUDA_CHECK(cudaFuncSetAttribute(gemv_w4h_kernel<1>, a, v));
    }
    if (which == 2) return;
    CUDA_CHECK(cudaFuncSetAttribute(gemv_w16h_kernel<1>, a, v));
    CUDA_CHECK(cudaFuncSetAttribute(gemv_w16h_kernel<2>, a, v));
    CUDA_CHECK(cudaFuncSetAttribute(gemv_w16h_kernel<3>, a, v));
    CUDA_CHECK(cudaFuncSetAttribute(gemv_w16h_kernel<4>, a, v));
}

// debug: resident blocks per SM of the wide kernels at a given block size

void gemv_occupancy_report(int threads) {
    int b2, b3, b4, h1, p4;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, gemv_w4hw2, threads, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b3, gemv_w4hw3, threads, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b4, gemv_w4hw4, threads, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h1, gemv_w4h_kernel<1>, threads, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p4, gemv_w8p_kernel<4>, threads, 0));
    printf("threads %d: w4h<1> %d, w4hw<2> %d, w4hw<3> %d, w4hw<4> %d, w8p<4> %d blocks/SM\n", threads, h1,
           b2, b3, b4, p4);
}
