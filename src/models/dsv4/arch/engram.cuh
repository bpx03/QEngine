// DSV4 kernels: engram (DSV4-only conditional memory rows).
// Holds: k_eg_decode, k_eg_decode_fp8, k_eg_gate.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/moe.cuh; not standalone.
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
__global__ void k_eg_gate(const float* kv, const float* qk, float* h, const uint8_t* mask) {
    // [dsv4-vision-eg] official engram_mask = ~image_mask: a row whose position is an image token takes no
    // Engram gate contribution (the block returns before reading/writing h). mask == nullptr gates every row
    // exactly as before -- the pure-text path is bit-identical (the added check changes no arithmetic).
    int i = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
    if (mask != nullptr && mask[i]) return;
    __shared__ float red[3][32];
    const float* key = kv + (size_t)i * (HC + 1) * D + (size_t)s * D;
    const float* val = kv + (size_t)i * (HC + 1) * D + (size_t)HC * D;
    float* hs = h + ((size_t)i * HC + s) * D;
    const float* q = qk + (size_t)s * D;
    float a = 0.f, b = 0.f, c = 0.f;
    for (int d = t; d < D; d += blockDim.x) {
        a += hs[d] * hs[d];
        b += key[d] * key[d];
        c += hs[d] * q[d] * key[d];
    }
    a = warp_sum(a);
    b = warp_sum(b);
    c = warp_sum(c);
    if ((t & 31) == 0) {
        red[0][t >> 5] = a;
        red[1][t >> 5] = b;
        red[2][t >> 5] = c;
    }
    __syncthreads();
    __shared__ float gate_s;
    if (t < 32) {
        int nw = blockDim.x >> 5;
        float A = warp_sum(t < nw ? red[0][t] : 0.f), B = warp_sum(t < nw ? red[1][t] : 0.f),
              C = warp_sum(t < nw ? red[2][t] : 0.f);
        if (t == 0) {
            float rstd = rsqrtf(A / (float)D + EPS) * rsqrtf(B / (float)D + EPS);
            float dot = C * rstd * 0.013975424859373685f;   // 5120^-0.5
            float sq = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            gate_s = sigmoidf_(copysignf(sq, dot));
        }
    }
    __syncthreads();
    float g = gate_s;
    for (int d = t; d < D; d += blockDim.x) hs[d] += g * val[d];
}

