static __global__ void __launch_bounds__(128) k_gdn_conv_single_sm86(const float* __restrict__ proj,
        const bf16* __restrict__ cw, float* const* __restrict__ th, float* const* __restrict__ tp,
        const int* __restrict__ rslot, const int* __restrict__ bpn, float* __restrict__ cv,
        const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dtb,
        float* __restrict__ qk, float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    constexpr int ch = 8192;
    const int r = blockIdx.y, t = threadIdx.x, c = blockIdx.x * 128 + t;
    if (blockIdx.x == 64) {
        if (t < 32) {
            const float a = ab[r * dn_ab_ld(32) + 32 + t], b = ab[r * dn_ab_ld(32) + t];
            const float xa = a + dtb[t];
            gb[r * 64 + t] = __expf(A[t] * (xa > 20.f ? xa : log1pf(__expf(xa))));
            gb[r * 64 + 32 + t] = sigm(b);
        }
        return;
    }
    const int slot = rslot[r], n = bpn[r];
    const float x = proj[r * 12288 + c];
    const uint2 wi = __ldg(reinterpret_cast<const uint2*>(cw) + c);
    const bf16* w = reinterpret_cast<const bf16*>(&wi);
    float* hist = th[slot] + c;
    float* pend = tp[slot] + c;
    float h0, h1, h2;
    if (n == 1) {
        h0 = hist[ch]; h1 = hist[ch * 2]; h2 = pend[0];
    } else {
        h0 = hist[0]; h1 = hist[ch]; h2 = hist[ch * 2];
        for (int i = 0; i < n; ++i) { h0 = h1; h1 = h2; h2 = pend[i * ch]; }
    }
    hist[0] = h0; hist[ch] = h1; hist[ch * 2] = h2;
    pend[0] = x;
    const float v = silu(__bfloat162float(w[0]) * h0 + __bfloat162float(w[1]) * h1
                       + __bfloat162float(w[2]) * h2 + __bfloat162float(w[3]) * x);
    cv[r * ch + c] = v;
    if (c < 4096) {
        __shared__ float sums[4];
        float ss = v * v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (!(t & 31)) sums[t >> 5] = ss;
        __syncthreads();
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) a += sums[i];
        const float norm = v * rsqrtf(a + 1e-6f);
        qk[r * 4096 + c] = c < 2048 ? norm * rsqrtf(128.f) : norm;
    }
}

static __global__ void __launch_bounds__(128) k_gdn_rec_single_sm86(const float* __restrict__ cv,
        const float* __restrict__ qk, const float* __restrict__ gb, float* const* __restrict__ tS,
        float* const* __restrict__ tp, const int* __restrict__ rslot, const int* __restrict__ bpn,
        const unsigned* __restrict__ stepcs, float* __restrict__ o) { QE_IDLE_PROBE_SITE;
    const int hv = blockIdx.x, cg = blockIdx.y;
    const int row = blockIdx.z, t = threadIdx.x;
    const int col = cg * 8 + t / 16, kb = (t & 15) * 8;
    const int slot = rslot[row], n = bpn[row], idx = row * 4096 + hv * 128 + col;
    const float* qp = qk + row * 4096 + hv / 2 * 128;
    const float* kp = qp + 2048;
    const float v = cv[row * 8192 + 4096 + hv * 128 + col];
    const float decay = gb[row * 64 + hv], beta = gb[row * 64 + 32 + hv];
    const unsigned par = stepcs[slot] & 1u;
    float* base = tS[slot];
    float* pending = tp[slot] + hv * DREC;
    const int soff = (hv * 128 + col) * 128 + kb;
    float s[8];
    s_load8<1>(base, soff, s);
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp + kb));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + kb + 4));
    const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp + kb));
    const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + kb + 4));
    float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float kv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    auto commit = [&](int j) {
        const float* old = pending + ((1 - par) * MAXP + j) * 32 * DREC;
        const float prev = old[128 + col];
        const float2 gb0 = *reinterpret_cast<const float2*>(old + 256);
        float2 prevk[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prevk[i] = reinterpret_cast<const float2*>(old + kb)[i];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] *= gb0.y;
            mem += s[i] * (i & 1 ? prevk[i / 2].y : prevk[i / 2].x);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (prev - mem) * gb0.x;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += (i & 1 ? prevk[i / 2].y : prevk[i / 2].x) * delta;
    };
    if (n == 1) commit(0);
    else for (int j = 0; j < n; ++j) commit(j);
    s_store8<1>(base, soff, s);
    float* next = pending + par * MAXP * 32 * DREC;
    if (!cg && t < 128) {
        next[t] = kp[t];
        if (!t) *reinterpret_cast<float2*>(next + 256) = make_float2(beta, decay);
    }
    if ((t & 15) == 0) next[128 + col] = v;
    float mem = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s[i] *= decay; mem += s[i] * kv[i]; }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
    const float delta = (v - mem) * beta;
    float out = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s[i] += kv[i] * delta; out += s[i] * qv[i]; }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
    if ((t & 15) == 0) o[idx] = out;
}

// Qwen4 DeltaNet decode: write the normalized output in the packed MMA input layout.
static __global__ void k_gdn_out_pack(const float* __restrict__ o, const float* __restrict__ z, int ldz,
        const bf16* __restrict__ w, bf16* __restrict__ out, __half* __restrict__ packed) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int index = (t * 32 + hv) * 128 + j;
    const float v = o[index];
    const float ss = block_sum<128>(v * v, red);
    const float n = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
    const float r = __bfloat162float(w[j]) * n * sigm(z[(size_t)t * ldz + hv * 128 + j]);
    const bf16 b = __float2bfloat16(r);
    out[index] = b;
    const int d = hv * 128 + j;
    const int off = (d / 32) * 256 + t * 32 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + (d & 1);
    packed[off] = __float2half_rn(__bfloat162float(b));
}

template<int Sel>
static __device__ __forceinline__ unsigned out_pair(unsigned w) {
    const unsigned v = __byte_perm(w ^ 0x80808080u, 0x64646464u, Sel);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const unsigned*>(&h);
}

static __device__ __forceinline__ void out_mma(float* c, unsigned lo, unsigned hi, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(out_pair<0x4140>(lo)), "r"(out_pair<0x4342>(lo)),
          "r"(out_pair<0x4140>(hi)), "r"(out_pair<0x4342>(hi)), "r"(b0), "r"(b1));
}

static __global__ void __launch_bounds__(320, 2) k_gdn_out_packed(
        const uint4* __restrict__ q, const bf16* __restrict__ s, const uint4* __restrict__ x,
        float* __restrict__ y) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, id = warp % 5;
    const int lo = id * 32 / 5, hi = (id + 1) * 32 / 5;
    const bool second = warp >= 5;
    const int start = second ? hi - 3 : lo, end = second ? hi : hi - 3;
    const uint4* qp = q + (size_t)r * 4096 + lane;
    const bf16* sp = s + (size_t)r * 512 + g;
    __shared__ float2 tail[5][3][8], scales[5][3][8], parts[5][8];
    float a0 = 0.f, a2 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = start + i;
        if (j >= end) break;
        float c[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 w;
            asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(qp + (j * 4 + k) * 32));
            const uint4 b = __ldg(x + (j * 4 + k) * 32 + t);
            out_mma(c, w.x, w.y, b.x, b.y);
            out_mma(c, w.z, w.w, b.z, b.w);
        }
        const float s0 = __bfloat162float(sp[j * 16]), s8 = __bfloat162float(sp[j * 16 + 8]);
        if (second) {
            if (!t) {
                tail[id][i][g] = make_float2(c[0], c[2]);
                scales[id][i][g] = make_float2(s0, s8);
            }
        } else {
            a0 = __fmaf_rn(c[0], s0, a0);
            a2 = __fmaf_rn(c[2], s8, a2);
        }
    }
    __syncthreads();
    if (!second && !t) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float2 c = tail[id][i][g], sc = scales[id][i][g];
            a0 = __fmaf_rn(c.x, sc.x, a0);
            a2 = __fmaf_rn(c.y, sc.y, a2);
        }
        parts[id][g] = make_float2(a0, a2);
    }
    __syncthreads();
    if (warp || t) return;
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        const float2 c = parts[i][g];
        a0 += c.x; a2 += c.y;
    }
    y[r * 16 + g] = a0;
    y[r * 16 + g + 8] = a2;
}
