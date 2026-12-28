// A CTA owns one original warp's tiles. W warps compute QK concurrently,
// then four warps divide the V columns and replay all W tiles in order.
template<int W = 5>
__global__ void __launch_bounds__(W*32) sm86_qd_tiles(
        const float* __restrict__ qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
        const float* __restrict__ ks, const float* __restrict__ vs, const int* __restrict__ pos0,
        const __grid_constant__ AttnDst dst, const __grid_constant__ Xchg xq,
        const int* __restrict__ sel, const int* __restrict__ nsel,
        const int* __restrict__ rpos, const int* __restrict__ rbase) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8 && HD == 256 && IDX_R == 4 && MAXM >= 4 && (W == 4 || W == 5));
    constexpr int pitch = HD;
    __shared__ __align__(16) unsigned char sm[W][2][QD_KEYS * pitch];
    __shared__ float2 mx[W][4], scale[W][4], partial[W][32];
    __shared__ uint2 prob[W][32];
    const int kvh = blockIdx.x, z = blockIdx.z, group = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int pos = rpos ? *rpos : *pos0, ns = sel ? *nsel : -1;
    const int tail = (pos + 1) & ~3;
    const int nk = ns < 0 ? pos + 1 : 4 * ns + (pos + 1 - tail);
    const int tiles = (nk + 15) / 16;
    // The four CTAs partition the stock split's tiles by its original warp index.
    const int first = z * tiles / 8 + group, end = (z + 1) * tiles / 8;
    if (rbase) kv_region<false>((size_t)*rbase, kc, vc, ks, vs);
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    float accum[4][4] = {};
    uint2 qf[16];
    auto read_q = [&]() {
        const float* query = qb + (kvh * HPG + g) * HD;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 a = __ldcg(reinterpret_cast<const float2*>(query + j * 16 + 2 * t));
            const float2 b = __ldcg(reinterpret_cast<const float2*>(query + j * 16 + 2 * t + 8));
            qf[j] = make_uint2(f2h2(a.x / 16.f, a.y / 16.f), f2h2(b.x / 16.f, b.y / 16.f));
        }
    };
    for (int start = first; start < end; start += 4 * W) {
        const int tile = start + warp * 4, k0 = tile * 16;
        const int n = min(W, (end - start + 3) / 4);
        auto index = [&](int local) {
            const int it = k0 + local;
            if (it >= nk) return 0;
            if (ns < 0) return it;
            return (it >> 2) < ns ? sel[it >> 2] * 4 + (local & 3) : tail + (local & 3);
        };
        const int root = index((lane >> 3) * 4);
        const int l0 = index(g), l1 = index(g + 8);
        const float kg = ks[l0 * NKV + kvh] * 256.f;
        const float kg8 = ks[l1 * NKV + kvh] * 256.f;
        const float vg = vs[l0 * NKV + kvh] * 256.f;
        const float vg8 = vs[l1 * NKV + kvh] * 256.f;
        if (start != first) __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = (lane >> 3) * 4 + j;
                const bool ok = tile < end && k0 + key < nk;
                const uint8_t* ptr = (b ? vc : kc) + ((ok ? root + j : 0) * NKV + kvh) * HD;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = (lane & 7) * 16 + h * 128;
                    unsigned addr = __cvta_generic_to_shared(sm[warp][b] + key * pitch + (col ^ ((key & 7) * 16)));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                                "r"(addr), "l"(ptr + col), "r"(ok ? 16 : 0) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if (start == first) read_q();
        float sc[4] = {};
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t a[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (j * 16 + t * 2) ^ (g * 16);
                const auto* q = reinterpret_cast<const unsigned short*>(sm[warp][0] + (g + h * 8) * pitch + col);
                auto expand = [](unsigned word) {
                    unsigned x = __byte_perm(word, 0, 0x1100);
                    return ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                };
                a[h] = expand(q[0]);
                a[h + 2] = expand(q[4]);
            }
            mma16(sc, a, qf[j].x, qf[j].y);
        }
        sc[0] = (warp < n && k0 + g < nk) ? sc[0] * kg : -INFINITY;
        sc[1] = (warp < n && k0 + g < nk) ? sc[1] * kg : -INFINITY;
        sc[2] = (warp < n && k0 + g + 8 < nk) ? sc[2] * kg8 : -INFINITY;
        sc[3] = (warp < n && k0 + g + 8 < nk) ? sc[3] * kg8 : -INFINITY;
        float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int x = 4; x <= 16; x *= 2) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
        }
        if (g == 0) mx[warp][t] = make_float2(mxa, mxb);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float pa = ma, pb = mb;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if (warp == w) { pa = ma; pb = mb; }
            ma = fmaxf(ma, mx[w][t].x);
            mb = fmaxf(mb, mx[w][t].y);
        }
        const float na = fmaxf(pa, mxa), nb = fmaxf(pb, mxb);
        const float ca = na == -INFINITY ? 1.f : __expf(pa - na);
        const float cb = nb == -INFINITY ? 1.f : __expf(pb - nb);
        if (g == 0) scale[warp][t] = make_float2(ca, cb);
        sc[0] = na == -INFINITY ? 0.f : __expf(sc[0] - na);
        sc[1] = nb == -INFINITY ? 0.f : __expf(sc[1] - nb);
        sc[2] = na == -INFINITY ? 0.f : __expf(sc[2] - na);
        sc[3] = nb == -INFINITY ? 0.f : __expf(sc[3] - nb);
        const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
        const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
        partial[warp][lane] = make_float2(sc[0] + n0 + sc[2] + n2, sc[1] + n1 + sc[3] + n3);
        const uint32_t u = f2h2(sc[0] * vg, sc[1] * vg);
        const uint32_t v = f2h2(sc[2] * vg8, sc[3] * vg8);
        uint2 pv;
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pv.x) : "r"(u));
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pv.y) : "r"(v));
        prob[warp][lane] = pv;
        __syncthreads();
        if (warp >= 4) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if (w >= n) break;
            const float2 c = scale[w][t];
            const uint2 p = prob[w][lane];
            const float2 ls = partial[w][lane];
            la = __fmaf_rn(la, c.x, ls.x);
            lb = __fmaf_rn(lb, c.y, ls.y);
#pragma unroll
            for (int dp = 0; dp < 4; dp += 2) {
                const int key = lane & 15, col = ((warp * 4 + dp + (lane >> 4)) * 16) ^ ((key & 7) * 16);
                const unsigned addr = __cvta_generic_to_shared(sm[w][1] + key * pitch + col);
                unsigned val[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3]) : "r"(addr));
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t a[4];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned x = val[pair * 2 + h];
                        a[2 * h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                        a[2 * h + 1] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                        accum[dp + pair][2*h] *= c.x;
                        accum[dp + pair][2*h+1] *= c.y;
                    }
                    mma16(accum[dp + pair], a, p.x, p.y);
                }
            }
        }
    }
    float* out = dst.o[z];
    if (warp == 0) {
        la += __shfl_xor_sync(0xffffffffu, la, 8);
        lb += __shfl_xor_sync(0xffffffffu, lb, 8);
        la += __shfl_xor_sync(0xffffffffu, la, 16);
        lb += __shfl_xor_sync(0xffffffffu, lb, 16);
        if (g == 0) {
            auto* stats = reinterpret_cast<float2*>(out + 4 * NQ * HD);
            const int r = (kvh * HPG + t * 2) * 4 + group;
            stats[r] = make_float2(ma, la);
            stats[r + 4] = make_float2(mb, lb);
        }
    }
    if (warp < 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = warp * 64 + i * 16 + 2 * g;
            const int row = (kvh * HPG + t * 2) * 4 + group;
            *reinterpret_cast<float2*>(out + row*HD + d) = make_float2(accum[i][0], accum[i][2]);
            *reinterpret_cast<float2*>(out + (row+4)*HD + d) = make_float2(accum[i][1], accum[i][3]);
        }
    }
    // The next kernel is on the same stream and no peer consumes this exchange.
    if (threadIdx.x == 0 && kvh == 0 && z == 0 && group == 0) *xq.seq = *xq.seq + 1;
}

template<int Pack>
__global__ void sm86_qd_end(const __grid_constant__ AttnDst src,
                            const float* __restrict__ gate, bf16* __restrict__ output, const __grid_constant__ Xchg xc) { QE_IDLE_PROBE_SITE;
    __shared__ float as[8][Pack][32];
    __shared__ float2 ml[8];
    const int h = blockIdx.x, z = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* from = src.o[z] + h * 4 * HD;
    const float2* stats = reinterpret_cast<const float2*>(src.o[z] + NQ * 4 * HD) + h * 4;
    float maxima = -INFINITY;
    float2 parts[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        parts[w] = stats[w];
        maxima = fmaxf(maxima, parts[w].x);
    }
    float l = 0.f;
    float m[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        m[w] = parts[w].x == -INFINITY ? 0.f : __expf(parts[w].x - maxima);
        if (parts[w].x != -INFINITY) l += m[w] * parts[w].y;
    }
    if (lane == 0) {
        ml[z] = make_float2(maxima, l);
    }
#pragma unroll
    for (int j = 0; j < Pack; ++j) {
        const int d = (blockIdx.y * Pack + j) * 32 + lane;
        float a = __fmul_rn(m[0], from[d]);
#pragma unroll
        for (int w = 1; w < 4; ++w) a = __fadd_rn(a, __fmul_rn(m[w], from[w * HD + d]));
        as[z][j][lane] = a;
    }
    __syncthreads();
    if (z < Pack) {
        const int d = (blockIdx.y * Pack + z) * 32 + lane;
        float M = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) M = fmaxf(M, ml[i].x);
        float a = 0.f, L = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (ml[i].x != -INFINITY) {
            const float c = __expf(ml[i].x - M);
            a += c * as[i][z][lane];
            L += c * ml[i].y;
        }
        float a2 = 0.f, L2 = 0.f;
        if (M != -INFINITY) {
            const float c = __expf(M - M);
            a2 += c * a;
            L2 += c * L;
        }
        output[h * HD + d] = __float2bfloat16((a2 / L2) * sigm(gate[h * HD + d]));
    }
    if (threadIdx.x == 0 && h == 0 && blockIdx.y == 0) *xc.seq = *xc.seq + 1;
}
