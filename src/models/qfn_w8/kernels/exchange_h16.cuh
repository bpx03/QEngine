// Flash-Next / Qwen4 kernels: q / partial exchanges in fp16 records. Lines 3530-3671 of flash_kernels.cuh before the R4 split.
// Holds: k_qxsend*, k_qxlocal16, k_xsend16, k_qsa_comb16.
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_indexer.cuh; not a standalone header.
// QSA variant B: q is computed for the local heads only; every card sends its 8 heads' q rows ([MAXM][8][HD]) to
// both peers (receive buffer [2 slots][ngpu][MAXM][8][HD]); the attention waits for the peer's flag per block.
__global__ void k_qxsend(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 4; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 4), r = idx % (qper(p) / 4);
        reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD)[r];
    }
    xsend_done(xc, peer, s, p);
}
// fp16 exchange formats (prefill chunks, tensor-core attention only): q heads as fp16 * 1/16 ([t][8][HD] halves in the
// slot), partials as the normalized output in fp16 + (max, sum) fp32: a record of XP16 floats per (row, head)
constexpr int XP16 = HD / 2 + 4;  // 128 floats of halves, m, l, pad (16-byte aligned records)
__global__ void k_qxsend16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        far_st_wt_u4(reinterpret_cast<uint4*>(dst) + idx,
                     make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k)));
    }
    xsend_done(xc, peer, s, p);
}
// [q35-xll] k_qxsend16 with the exchange number in each 16-byte word (6 fp16 q values + s): no fence, no flag
__global__ void k_qxsend16_ll(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    const int qp = qper(p);
    uint4* dst = reinterpret_cast<uint4*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qp);
    const int rw = QPC(p) * kQllHW;  // [qfn4-xllq3] words per row of this card's QPC heads
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * rw; idx += gridDim.y * blockDim.x) {
        const int t = idx / rw, w = idx % rw, hh = w / kQllHW, wj = w % kQllHW;
        const float* src = qb + ((size_t)t * (NQ + 4) + p.q0 + hh) * HD;
        constexpr float k = 1.f / 16.f;
        unsigned u[3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int c = 6 * wj + 2 * j;
            u[j] = c < HD ? f2h2(src[c] * k, src[c + 1] * k) : 0u;
        }
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + idx), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(xll_tag(s)) : "memory");
    }
}
// FLASH_QX_LOCAL: the q heads of owner `peer` (computed on this card into qb) in the fp16 format of k_qxsend16, into this
// card's own receive slot of that owner; the last block of an owner raises this card's own flag word for it
__global__ void k_qxlocal16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int owner = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + qbeg(p, owner)) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.scnt + owner, 1u) == gridDim.y - 1) {
            xc.scnt[owner] = 0u;
            __threadfence();
            qe_st_release_sys(xc.flags[p.rank] + owner, s);
        }
    }
}
// ahead: exchanges of this kind sent but not yet consumed here (pipelined QSA chunks, prefill-r3)
__global__ void k_xsend16(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p, int ahead = 0) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1 + ahead;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int qpc = QPC(p), h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qpc * 32; idx += gridDim.y * blockDim.x) {
        const int rec = idx >> 5, l8 = idx & 31, t = rec / qpc, hl = rec - t * qpc;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        const float L = src[HD + 1], inv = L > 0.f ? 1.f / L : 0.f;
        const float2* s2 = reinterpret_cast<const float2*>(src) + 4 * l8;  // records of HD + 2 floats: 8-byte aligned
        const float2 a0 = s2[0], a1 = s2[1], b0 = s2[2], b1 = s2[3];
        const float4 a = make_float4(a0.x, a0.y, a1.x, a1.y), b = make_float4(b0.x, b0.y, b1.x, b1.y);
        float* rd = dst + (size_t)rec * XP16;
        reinterpret_cast<uint4*>(rd)[l8] = make_uint4(f2h2(a.x * inv, a.y * inv), f2h2(a.z * inv, a.w * inv), f2h2(b.x * inv, b.y * inv), f2h2(b.z * inv, b.w * inv));
        if (l8 == 0) *reinterpret_cast<float2*>(rd + HD / 2) = make_float2(src[HD], L);
    }
    xsend_done(xc, peer, s, p);
}
// as k_qsa_comb2 with the peers' partials in the fp16 format
__global__ void k_qsa_comb16(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                             bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    const float* own = part + ((size_t)t * NQ + h) * (HD + 2);
    float M = __ldcg(own + HD);
    for (int g = 0; g < p.ngpu; g++)
        if (g != p.rank) M = fmaxf(M, __ldcg(rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16 + HD / 2));
    float a = 0.f, L = 0.f;
    {
        const float mg = __ldcg(own + HD);
        if (mg != -INFINITY) {
            const float c = __expf(mg - M);
            a += c * __ldcg(own + d);
            L += c * __ldcg(own + HD + 1);
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const float* rec = rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16;
        const float mg = __ldcg(rec + HD / 2);
        if (mg == -INFINITY) continue;
        const float w = __expf(mg - M) * __ldcg(rec + HD / 2 + 1);
        a += w * __half2float(reinterpret_cast<const __half*>(rec)[d]);
        L += w;
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);  // (as k_qsa_comb2)
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
