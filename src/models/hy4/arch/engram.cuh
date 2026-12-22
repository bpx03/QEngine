// ---------------------------------------------------------------- engram

// packed rows -> emb [n * 24][256] fp32. Row format egB: 4 fp16 scales (per 64) then 256 B-bit codes (element i at
// bits [B i, B i + B) little endian). fmt[r] picks the codebook (bits) of row r.
__global__ void k_eg_decode(const uint8_t* rows, const int* roff, const uint8_t* rbits, int nrows,
                            const float* cb2, const float* cb3, const float* cb4, float* emb) {
    int r = blockIdx.x, t = threadIdx.x;   // 256 threads
    if (r >= nrows) return;
    const uint8_t* p = rows + roff[r];
    int bits = rbits[r];
    const float* cb = bits == 2 ? cb2 : bits == 3 ? cb3 : cb4;
    float sc = __half2float(((const __half*)p)[t >> 6]);
    const uint8_t* c = p + 8;
    int bit = bits * t;
    uint32_t w = c[bit >> 3] | ((uint32_t)c[(bit >> 3) + 1] << 8);
    int code = (w >> (bit & 7)) & ((1 << bits) - 1);
    emb[(size_t)r * EG_HD + t] = cb[code] * sc;
}
// FP8 engram rows (native, check mode): 256 e4m3 + 8 e8m0 scales per row
__global__ void k_eg_decode_fp8(const uint8_t* rows, int nrows, float* emb) {
    int r = blockIdx.x, t = threadIdx.x;
    const uint8_t* p = rows + (size_t)r * 264;
    __half_raw h = __nv_cvt_fp8_to_halfraw(p[t], __NV_E4M3);
    emb[(size_t)r * EG_HD + t] = __half2float(__half(h)) * e8m0f(p[256 + (t >> 5)]);
}
// gate: kv [n][25600] (keys 4 x 5120, value 5120); h [n][4][5120] += sigmoid(ssqrt(dot)) * value
// block per (row, stream)
__global__ void k_eg_gate(const float* kv, const float* bias, const float* qk, const float* sc_,
                          const float* gam, const uint8_t* live, float* h) {
    __shared__ float red[4][32];
    int i = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
    // [hy4-engram] a masked token -- pad, or the image / video placeholder -- gets no residual:
    // its hash ran, the output is suppressed. live == nullptr means every row is live.
    if (live && !live[i]) return;
    const float* key = kv + (size_t)i * (HC + 1) * D + (size_t)s * D;
    const float* val = kv + (size_t)i * (HC + 1) * D + (size_t)HC * D;
    const float* kb = bias + (size_t)s * D;        // the fused bias: keys 0..HC-1, then the value
    const float* vb = bias + (size_t)HC * D;
    const float* sc = sc_ + (size_t)s * D;
    const float* gamma = gam;
    float* hs = h + ((size_t)i * HC + s) * D;
    const float* q = qk + (size_t)s * D;
    float a = 0.f, b = 0.f, c = 0.f, e = 0.f;
    for (int d = t; d < D; d += blockDim.x) {
        const float kd = key[d] + kb[d], vd = val[d] + vb[d];   // lin32 adds no bias
        a += hs[d] * hs[d];
        b += kd * kd;
        c += hs[d] * q[d] * kd;
        e += vd * vd;                              // for the signal's weightless norm
    }
    a = warp_sum(a);
    b = warp_sum(b);
    c = warp_sum(c);
    e = warp_sum(e);
    if ((t & 31) == 0) {
        red[0][t >> 5] = a;
        red[1][t >> 5] = b;
        red[2][t >> 5] = c;
        red[3][t >> 5] = e;
    }
    __syncthreads();
    __shared__ float gate_s, vstd_s;
    if (t < 32) {
        int nw = blockDim.x >> 5;
        float A = warp_sum(t < nw ? red[0][t] : 0.f), B = warp_sum(t < nw ? red[1][t] : 0.f),
              C = warp_sum(t < nw ? red[2][t] : 0.f), Ev = warp_sum(t < nw ? red[3][t] : 0.f);
        if (t == 0) {
            // norm_query and norm_key at the bf16 epsilon, their weights folded into qk at load
            float rstd = rsqrtf(A / (float)D + EG_EPSBF) * rsqrtf(B / (float)D + EG_EPSBF);
            float dot = C * rstd * EG_DOT_SCALE;
            float sq = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            // torch's sign(0) is 0, so this is a branch rather than copysignf, which would give +sq
            gate_s = sigmoidf_(dot > 0.f ? sq : (dot < 0.f ? -sq : 0.f));
            vstd_s = rsqrtf(Ev / (float)D + EG_EPS32);   // the signal norm, fp32 epsilon
        }
    }
    __syncthreads();
    const float g = gate_s;
    // [hy4-engram] result = (gate + unified_per_hc_scales) * signal, signal = unified_pre_gamma *
    // rms(value_proj(e)) with a WEIGHTLESS norm at the fp32 epsilon. DSV4 wrote g * val[d]: no
    // per-stream scale and an unnormalized value.
    const float vr = vstd_s;
    for (int d = t; d < D; d += blockDim.x)
        hs[d] += (g + sc[d]) * gamma[d] * (val[d] + vb[d]) * vr;
}

// [hy4-engram] Engram table rows -> the memory vector. rows is [m][EG_NS * EG_ROWS][EG_HD] bf16
// as gathered from the table, hn is lookup_per_head_norms in the same column order eg_hash emits.
// Every row is RMS-normalized on its own, with its own head's weights, and lands at its column's
// offset, so emb is [m][EG_DIM] with EG_DIM = EG_NS * EG_ROWS * EG_HD.
//
// The epsilon is the op-math dtype's (float32): this norm runs in fp32, which is what
// nn.RMSNorm(eps=None) resolves against. norm_key / norm_query use the bf16 one instead -- see
// EG_EPSBF in k_eg_gate.
__global__ void k_eg_rows(const bf16* rows, const float* hn, int m, float* emb) {
    constexpr int COLS = EG_NS * EG_ROWS;
    const int i = blockIdx.x / COLS, j = blockIdx.x % COLS;
    if (i >= m) return;
    const int t = threadIdx.x;                       // 128 threads, EG_HD = 96 of them with data
    const bf16* r = rows + ((size_t)i * COLS + j) * EG_HD;
    const float v = t < EG_HD ? __bfloat162float(r[t]) : 0.f;
    float ss = warp_sum(v * v);
    __shared__ float red[4];
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) red[0] = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    const float rstd = rsqrtf(red[0] / (float)EG_HD + EG_EPS32);
    if (t < EG_HD) emb[(size_t)i * EG_DIM + (size_t)j * EG_HD + t] = v * rstd * hn[(size_t)j * EG_HD + t];
}

// [hy4-p2d] INT8 Engram table rows -> normalized memory vector [m][EG_DIM].
// rows is [m][COLS][EG_HD] int8; scales is optional [m][COLS] bf16 per-row symmetric scale
// (nullptr = scale-free RMSNorm, invariant for non-zero rows to ~5e-7 and exact for zero rows,
// allowing disk mode to issue 1 NVMe page fault per row instead of 2).
__global__ void k_eg_rows_i8(const int8_t* rows, const bf16* scales, const float* hn, int m, float* emb) {
    constexpr int COLS = EG_NS * EG_ROWS;
    const int i = blockIdx.x / COLS, j = blockIdx.x % COLS;
    if (i >= m) return;
    const int t = threadIdx.x;
    const size_t row_idx = (size_t)i * COLS + j;
    const int8_t* r = rows + row_idx * EG_HD;
    const float sc = scales ? __bfloat162float(scales[row_idx]) : 1.f;
    const float v = t < EG_HD ? (float)r[t] * sc : 0.f;
    float ss = warp_sum(v * v);
    __shared__ float red[4];
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) red[0] = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    const float rstd = rsqrtf(red[0] / (float)EG_HD + EG_EPS32);
    if (t < EG_HD) emb[(size_t)i * EG_DIM + (size_t)j * EG_HD + t] = v * rstd * hn[(size_t)j * EG_HD + t];
}

// ---------------------------------------------------------------- misc

// embedding rows (bf16 host-pinned table rows copied to dev) -> h [n][4][5120] = row (all 4 streams), pre = e0
__global__ void k_embed(const bf16* rows, int n, float* h, float* pre) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    float v = __bfloat162float(rows[t]);
    for (int s = 0; s < HC; s++) h[((size_t)i * HC + s) * D + d] = v;
    if (d < HC) pre[i * HC + d] = d == 0 ? 1.f : 0.f;
}
// argmax over V (first max), block of 1024 per row
__global__ void k_argmax(const float* x, int V_, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* r = x + (size_t)blockIdx.x * V_;
    float best = -INFINITY;
    int b = 0;
    for (int j = threadIdx.x; j < V_; j += 1024)
        if (r[j] > best) {
            best = r[j];
            b = j;
        }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (threadIdx.x < o) {
            float ov = bv[threadIdx.x + o];
            int oi = bi[threadIdx.x + o];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}
// log-softmax NLL of the target per row (ppl check): block per row
__global__ void k_nll(const float* x, int V_, const int* tgt, float* nll) {
    __shared__ float red[32];
    __shared__ float mx_s;
    const float* r = x + (size_t)blockIdx.x * V_;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) m = fmaxf(m, r[j]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
        t = warp_max(t);
        if (threadIdx.x == 0) mx_s = t;
    }
    __syncthreads();
    float M_ = mx_s, s = 0.f;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) s += expf(r[j] - M_);
    s = warp_sum(s);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        nll[blockIdx.x] = logf(t) + M_ - r[tgt[blockIdx.x]];
    }
}

