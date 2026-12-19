// Shared collectives (27B, Flash-Next / Qwen4, GLM): copy-engine prefill all-reduce. Lines 2190-2409 of comm.cu before the shared-kernels split.
// Holds: ce kernels, ce_ar_ok, ce_pack / ce_sum / ce_wait, ce_rs_copy, ce_finish, ce_ag_copy.
// Piece of comm.cu, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- copy-engine prefill all-reduce
__global__ void __launch_bounds__(512) ce_pack_kernel(const float* __restrict__ partial, int m, int h4,
                                                      uint2* __restrict__ stage) { QE_IDLE_PROBE_SITE;
    for (int r = blockIdx.x; r < m; r += gridDim.x)
        for (int i = threadIdx.x; i < h4; i += blockDim.x)
            stage[(size_t)r * h4 + i] = pack_bf16x4(reinterpret_cast<const float4*>(partial)[(size_t)r * h4 + i]);
}
__device__ __forceinline__ void ce_wait_flags(const unsigned* fl, int ngpu, int rank, unsigned seq) {
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            // 16-bit sequence numbers (the copy engine writes values of a ring v[i] = i)
            for (unsigned ws = 0; (short)(unsigned short)((*reinterpret_cast<const volatile unsigned*>(fl + g * kCeSlots + seq % kCeSlots) - seq) & 0xFFFFu) < 0;) {
                __nanosleep(64);
                QE_WD_POLL(ws, kWdCeFlags, g, seq, ld_acquire_sys(fl + g * kCeSlots + seq % kCeSlots));
            }
    __threadfence_system();  // acquire: the rows the flags cover are read after this
}
__global__ void __launch_bounds__(512) ce_sum_kernel(const float* __restrict__ partial, bool pb, int m, int h,
                                                     Comm c, int rank, int rs_off, unsigned seq) { QE_IDLE_PROBE_SITE;
    const int h4 = h >> 2;  // (the RS rows of the peers landed: ce_wait(kind 0) before this kernel)
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    const uint2* pb4 = reinterpret_cast<const uint2*>(partial);
    for (int r = ob + blockIdx.x; r < oe; r += gridDim.x)
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const size_t idx = (size_t)r * h4 + i;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < c.ngpu; g++) {  // fixed GPU order, own term rounded to bf16 (as the SM path)
                const float4 x = g == rank ? unpack_bf16x4(pb ? pb4[idx] : pack_bf16x4(p4[idx]))
                                           : unpack_bf16x4(__ldcv(c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i));
                v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
            }
            c.prs2[rank][(size_t)rs_off * h4 + idx] = pack_bf16x4(v);
        }
}
// one warp spins (it fits next to a GEMM block on an SM: no SM is taken from the GEMM's grid)
__global__ void ce_wait_kernel(Comm c, int rank, unsigned seq, int kind) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) ce_wait_flags(c.cfl[rank] + kind * c.ngpu * kCeSlots, c.ngpu, rank, seq);
}
__global__ void ce_flag_kernel(unsigned* p, unsigned v) { QE_IDLE_PROBE_SITE;
    __threadfence_system();
    st_release_sys(p, v);
}

// copy-engine all-reduce, owner-finished (CE + OwnFin): after the RS copies, the owner sums its rows,
// updates ITS residual rows, applies the norm and writes the int8 (G > 0) / bf16 (wxn or G == 0) rows
// into its own receive buffers; the AG copies then send exactly those rows to the peers (int8 is 1.1 B per
// element instead of the 2 B of the bf16 sums) and no GPU runs ar_finish over all rows.
template <bool PB, int GG>
__global__ void __launch_bounds__(512) ce_finish_kernel(float* __restrict__ resid, const float* __restrict__ partial,
                                                        int m, int h, Comm c, int rank, const bf16* __restrict__ norm_w,
                                                        float eps, int rs_off, bool wxn) { QE_IDLE_PROBE_SITE;
    const int h4 = h >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    const uint2* pb4 = reinterpret_cast<const uint2*>(partial);
    auto pk = [&](size_t idx) { if constexpr (PB) return pb4[idx]; else return pack_bf16x4(p4[idx]); };
    float4* r4 = reinterpret_cast<float4*>(resid);
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
        constexpr int G = GG;
        constexpr int L = G > 0 ? G / 4 : 1;
        constexpr int NREC = G > 0 ? (128 / G + 1) / 2 : 1;
        __shared__ float s_w2[16];
        for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
            float4 keep[4];
            float q = 0.f;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int i = threadIdx.x + it * blockDim.x;
                if (i < h4) {
                    const int idx = r * h4 + i;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (int g = 0; g < c.ngpu; g++) {
                        const uint2* src = c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i;
                        const float4 x = g == rank ? unpack_bf16x4(pk(idx)) : unpack_bf16x4(__ldcv(src));
                        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                    }
                    const float4 vb = unpack_bf16x4(pack_bf16x4(v));
                    float4 rr = r4[idx];
                    rr.x += vb.x; rr.y += vb.y; rr.z += vb.z; rr.w += vb.w;
                    r4[idx] = rr;
                    keep[it] = rr;
                    q += rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if ((threadIdx.x & 31) == 0) s_w2[threadIdx.x >> 5] = q;
            __syncthreads();
            float tot = 0.f;
            for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += s_w2[w];
            const float rs = rsqrtf(tot / h + eps);
            const size_t orow = (size_t)rs_off + r;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int i = threadIdx.x + it * blockDim.x;
                if (i >= h4) continue;
                const float4 rr = keep[it];
                const int col = i * 4;
                const bf162 o0 = __floats2bfloat162_rn(rr.x * rs * (1.f + __bfloat162float(norm_w[col])),
                                                       rr.y * rs * (1.f + __bfloat162float(norm_w[col + 1])));
                const bf162 o1 = __floats2bfloat162_rn(rr.z * rs * (1.f + __bfloat162float(norm_w[col + 2])),
                                                       rr.w * rs * (1.f + __bfloat162float(norm_w[col + 3])));
                if (G == 0 || wxn) {
                    uint2 w2;
                    w2.x = *reinterpret_cast<const uint32_t*>(&o0);
                    w2.y = *reinterpret_cast<const uint32_t*>(&o1);
                    c.pxn[rank][orow * h4 + i] = w2;
                }
                if constexpr (G > 0) {
                    const float2 f0 = __bfloat1622float2(o0), f1 = __bfloat1622float2(o1);
                    float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
                    for (int d = 1; d < L; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
                    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
                    const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f0.y * inv);
                    const int q2 = __float2int_rn(f1.x * inv), q3 = __float2int_rn(f1.y * inv);
                    int sum = q0 + q1 + q2 + q3;
#pragma unroll
                    for (int d = 1; d < L; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
                    if ((i % L) == 0) {
                        const int sub = (col % 128) / G;
                        const float2 rec = make_float2(sc, __int_as_float((int)0x4B400000 - 8 * sum));
                        const size_t recf = (size_t)(h / 128) * NREC * 4;  // x_to_i8 record floats per row
                        const size_t off = orow * recf + ((size_t)(col / 128) * NREC + sub / 2) * 4 + (sub & 1) * 2;
                        *reinterpret_cast<float2*>(c.pxsc[rank] + off) = rec;
                    }
                    const uint32_t a = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                                       ((uint32_t)(q3 & 0xFF) << 24);
                    const uint32_t b = __shfl_xor_sync(0xffffffffu, a, 2);
                    const int ip = i & 3;
                    uint32_t out;
                    if ((ip & 2) == 0) out = (a & 0xFF) | ((b & 0xFF) << 8) | (((a >> 8) & 0xFF) << 16) | (((b >> 8) & 0xFF) << 24);
                    else out = ((b >> 16) & 0xFF) | (((a >> 16) & 0xFF) << 8) | (((b >> 24) & 0xFF) << 16) | ((a >> 24) << 24);
                    const int j = 2 * (ip & 1) + (ip >> 1);
                    reinterpret_cast<uint32_t*>(c.pxq[rank] + orow * h + (col & ~15))[j] = out;
                }
            }
            __syncthreads();  // s_w2 of the next row
        }
}

bool ce_ar_ok(const Comm& c, int m, int h, int rs_off) {
    // (no peer access: comm_select_path allocated these for 27B on 3 cards; the copies are driver-staged peer copies)
    return (c.p2p || c.xfer == kXferHost) && c.cfl[0] && c.pstage[0] && c.prs1[0] && h == c.ll_hidden && m <= c.rs_rows && rs_off + m <= c.rs_rows &&
           m >= 3 * c.ngpu && m > kMaxGemvW4Tokens;
}
void ce_pack(const float* partial, int m, int h, const Comm& c, int rank, int rs_off, cudaStream_t st, int blocks) {
    ce_pack_kernel<<<blocks > 0 ? std::min(m, blocks) : m, 512, 0, st>>>(
        partial, m, h >> 2, c.pstage[rank] + (size_t)rs_off * (h >> 2));
}
void ce_sum(const float* partial, bool part_bf16, int m, int h, const Comm& c, int rank, int rs_off,
            unsigned seq, cudaStream_t st) {
    ce_sum_kernel<<<std::max(1, std::min(m / c.ngpu, env_int("QE_CE_SUM_BLOCKS", 64))), 512, 0, st>>>(
        partial, part_bf16, m, h, c, rank, rs_off, seq);
}
void ce_wait(const Comm& c, int rank, unsigned seq, cudaStream_t st, int kind) {
    if (env_int("QE_CE_NOWAIT", 0)) return;  // (debug: no device-side wait)
    ce_wait_kernel<<<1, 32, 0, st>>>(c, rank, seq, kind);
}
void ce_flag(unsigned* p, unsigned v, cudaStream_t st) { ce_flag_kernel<<<1, 1, 0, st>>>(p, v); }
CeCopy ce_rs_copy(const Comm& c, int rank, int peer, int m, int h, int rs_off, const void* src_rows, unsigned seq) {
    (void)rs_off;
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(peer), oe = owner_begin(peer + 1);
    const size_t row = (size_t)h * 2;
    CeCopy x;
    x.dst = c.prs1[peer] + (size_t)rank * c.rs_own * (h >> 2);
    x.src = static_cast<const char*>(src_rows) + (size_t)ob * row;
    x.bytes = (size_t)(oe - ob) * row;
    x.flag = c.cfl[peer] + rank * kCeSlots + seq % kCeSlots;
    x.dev = c.dev[peer];
    return x;
}
void ce_finish(float* resid, const float* partial, bool pb, int m, int h, const Comm& c, int rank, const bf16* norm_w,
               float eps, int rs_off, int G, bool wxn, cudaStream_t st) {
    const int nb = std::max(1, std::min(m / c.ngpu, env_int("QE_CE_SUM_BLOCKS", 64)));
    auto go = [&](auto pbt, auto gt) {
        ce_finish_kernel<decltype(pbt)::value, decltype(gt)::value><<<nb, 512, 0, st>>>(resid, partial, m, h, c, rank,
                                                                                       norm_w, eps, rs_off, wxn);
    };
    auto gsel = [&](auto pbt) {
        if (G == 0) go(pbt, std::integral_constant<int, 0>{});
        else if (G == 32) go(pbt, std::integral_constant<int, 32>{});
        else if (G == 64) go(pbt, std::integral_constant<int, 64>{});
        else if (G == 128) go(pbt, std::integral_constant<int, 128>{});
        else CHECK(false, "ce_finish G %d", G);
    };
    if (pb) gsel(std::true_type{});
    else gsel(std::false_type{});
}
int ce_of_copies(const Comm& c, int rank, int peer, int m, int h, int rs_off, int G, bool wxn, CeCopy* out) {
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1), rows = oe - ob;
    const size_t r0 = (size_t)rs_off + ob;
    int n = 0;
    if (G > 0) {
        const size_t recf = (size_t)(h / 128) * ((128 / G + 1) / 2) * 4;
        out[n++] = CeCopy{c.pxq[peer] + r0 * h, c.pxq[rank] + r0 * h, (size_t)rows * h, nullptr, c.dev[peer]};
        out[n++] = CeCopy{c.pxsc[peer] + r0 * recf, c.pxsc[rank] + r0 * recf, (size_t)rows * recf * 4, nullptr, c.dev[peer]};
    }
    if (G == 0 || wxn)
        out[n++] = CeCopy{c.pxn[peer] + r0 * (h >> 2), c.pxn[rank] + r0 * (h >> 2), (size_t)rows * h * 2, nullptr, c.dev[peer]};
    return n;
}
CeCopy ce_ag_copy(const Comm& c, int rank, int peer, int m, int h, int rs_off, unsigned seq) {
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    const size_t off = ((size_t)rs_off + ob) * (h >> 2);
    CeCopy x;
    x.dst = c.prs2[peer] + off;
    x.src = c.prs2[rank] + off;
    x.bytes = (size_t)(oe - ob) * h * 2;
    x.flag = c.cfl[peer] + (c.ngpu + rank) * kCeSlots + seq % kCeSlots;
    x.dev = c.dev[peer];
    return x;
}

