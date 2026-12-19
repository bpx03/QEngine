// gpt-oss kernels: attention (decode, one row). Lines 907-1248 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_attn, k_attn_win, k_attn_comb.
// A piece of kernels.cuh, included there inside namespace gptoss after step_rows.cuh; not a standalone header.
// ---------------------------------------------------------------- attention (decode, one row)
// Block = (KV head, key split). A lane holds 16 dims of one of the 8 query heads of the group (lane = head * 4 +
// chunk); a warp takes every 8th key of the split: 32 B of K and 32 B of V per lane and key, online softmax in fp32.
// Output: unnormalised partials (m, l, o[64]) per (query head, split); the sink is added in k_attn_comb.
// Split rule (context length only): ns = min(NSPLIT, ceil(keys / SPLIT_MIN)), equal ranges.
// EP >= 1 (round 10; same values and sums as EP = 0, measured at R = 8 with 4K keys: the block's fixed part was 2 / 3
// of the kernel):
//  - the group's 8 x 64 q values are staged once per block (128 loads of 16 B) and read by the lanes as 4 conflict-free
//    16 B shared loads; EP = 0: 16 scalar loads per lane = 32 cache lines per warp instruction, 8 warps;
//  - the warps' outputs go to shared memory in a rotated order (word j * 32 + ((lane + 2 j) & 31)): the 32 lanes of a
//    store and the 32 consecutive elements of a merge load each hit 32 banks (EP = 0: 2 banks per store);
//  - each warp's merge factor exp(m_w - M) is made once (64 expf per block instead of 4,096), the merge has no
//    branch, and a key costs one expf instead of two;
//  - a warp's keys come in tiles of 4 (1 KB of K and V), copied to shared memory by cp.async one tile ahead (two
//    buffers per warp in the warp's `so` row, which is free until the loop ends); the first tile is asked for
//    before q is staged. EP = 0 has one key's loads in flight per warp (4 dependent DRAM round trips at 4K keys);
//    the kernel was bound by the loads in flight per SM (4 blocks by registers), not by its bytes or arithmetic.
template <int EP, int MB = 4>
__global__ void __launch_bounds__(256, EP ? MB : 0) k_attn(const float* q, const bf16* Kb, const bf16* Vb, int kvn, const int* posp,
                                              int sliding, float* apart) {
    __shared__ float sm[8][8], sl[8][8];
    __shared__ __align__(16) float so[8][512];
    __shared__ float sf[8][8], sM[8];
    __shared__ __align__(16) float4 sq[128];
    const int kh = blockIdx.x, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = lane >> 2, c = lane & 3;
    const int pos = posp[blockIdx.z];                        // row blockIdx.z of the step: its own position, query and partials
    const size_t kbase = sliding ? (size_t)posp[2 * MAXR + blockIdx.z] * RING_ROWS : (size_t)posp[MAXR + blockIdx.z];
    q += (size_t)blockIdx.z * kvn * 512;
    apart += (size_t)blockIdx.z * kvn * 8 * NSPLIT * APW;
    int k0 = 0, k1 = 0;
    if (sliding) {
        k0 = max(0, pos - 127) + split * 32;
        k1 = min(pos + 1, k0 + 32);
    } else {
        const int nk = pos + 1;
        const int ns = min(NSPLIT, (nk + SPLIT_MIN - 1) / SPLIT_MIN);
        if (split < ns) {
            const int per = (nk + ns - 1) / ns;
            k0 = split * per;
            k1 = min(nk, k0 + per);
        }
    }
    float* ap = apart + ((size_t)(kh * 8) * NSPLIT + split) * APW;   // + head * NSPLIT * APW
    if (k0 >= k1) {
        if (threadIdx.x < 8) {
            float* p = ap + (size_t)threadIdx.x * NSPLIT * APW;
            p[0] = NEG_INF;
            p[1] = 0.f;
        }
        return;
    }
    float qv[16], o[16];
    float m = NEG_INF, l = 0.f;
    // one key: 64-dim dot per query head (lanes of a head add up by shuffles), online softmax step
    auto key_step = [&](const uint4 ka, const uint4 kb, const uint4 va, const uint4 vb) {
        const uint32_t kw[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
        const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++)
            d += qv[2 * j] * __uint_as_float(kw[j] << 16) + qv[2 * j + 1] * __uint_as_float(kw[j] & 0xffff0000u);
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        const float s = d * 0.125f;
        const float mn = fmaxf(m, s);
        float fa, fp;
        if (EP) {
            // one of the two arguments is 0 and expf(0) is 1: one expf per key, the same two factors. The other
            // factor is written (x - mn) + 1: 1 for a finite score, NaN for +inf - +inf as expf gives; a NaN score
            // stays in the smaller argument (review r10 L2).
            const bool up = s > m;
            const float ex = expf((up ? m : s) - mn);
            const float one = ((up ? s : m) - mn) + 1.f;
            fa = up ? ex : one;
            fp = up ? one : ex;
        } else {
            fa = expf(m - mn);
            fp = expf(s - mn);
        }
        l = l * fa + fp;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            o[2 * j] = o[2 * j] * fa + fp * __uint_as_float(vw[j] << 16);
            o[2 * j + 1] = o[2 * j + 1] * fa + fp * __uint_as_float(vw[j] & 0xffff0000u);
        }
        m = mn;
    };
#pragma unroll
    for (int j = 0; j < 16; j++) o[j] = 0.f;
    if (EP) {
        // tile t of the warp = keys k0 + warp + 8 (4 t + i), i = 0..3; buffer t & 1 = 64 slots of 16 B:
        // K of key i at slots 8 i .. 8 i + 7, V at 32 + 8 i ..; a lane copies one K and one V slot
        uint4* stg = (uint4*)so[warp];
        auto stage = [&](int t) {
            const int key = k0 + warp + 8 * (4 * t + (lane >> 3));
            if (key < k1) {
                const size_t row = kbase + (sliding ? (size_t)(key & 255) : (size_t)key);
                const size_t off = (row * kvn + kh) * 64 + (lane & 7) * 8;
                cp16(stg + (t & 1) * 64 + lane, Kb + off);
                cp16(stg + (t & 1) * 64 + 32 + lane, Vb + off);
            }
            cp_commit();
        };
        stage(0);
        if (threadIdx.x < 128) {
            const int t = threadIdx.x;   // float4 t of the group = (head t >> 4, chunk (t >> 2) & 3, quarter t & 3)
            sq[(t & 3) * 32 + (t >> 4) * 4 + ((t >> 2) & 3)] = ((const float4*)(q + kh * 8 * 64))[t];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 v = sq[i * 32 + lane];
            qv[4 * i] = v.x;
            qv[4 * i + 1] = v.y;
            qv[4 * i + 2] = v.z;
            qv[4 * i + 3] = v.w;
        }
        for (int t = 0; k0 + warp + 32 * t < k1; t++) {
            if (k0 + warp + 32 * (t + 1) < k1) {
                stage(t + 1);
                cp_wait1();
            } else {
                cp_wait0();
            }
            // a lane reads slots that other lanes copied: the wait covers a thread's own copies, the barrier the
            // warp's (review r10 M1)
            __syncwarp();
            const uint4* tb = stg + (t & 1) * 64 + c * 2;
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (k0 + warp + 8 * (4 * t + i) < k1) key_step(tb[8 * i], tb[8 * i + 1], tb[32 + 8 * i], tb[32 + 8 * i + 1]);
            __syncwarp();   // every lane is done with this buffer before the tile after next, or the merge stores, overwrite it
        }
    } else {
        const float* qp = q + (kh * 8 + hh) * 64 + c * 16;
#pragma unroll
        for (int j = 0; j < 16; j++) qv[j] = qp[j];
        for (int key = k0 + warp; key < k1; key += 8) {
            const size_t row = kbase + (sliding ? (size_t)(key & 255) : (size_t)key);
            const uint4* kp = (const uint4*)(Kb + (row * kvn + kh) * 64 + c * 16);
            const uint4* vp = (const uint4*)(Vb + (row * kvn + kh) * 64 + c * 16);
            key_step(kp[0], kp[1], vp[0], vp[1]);
        }
    }
    if (c == 0) {
        sm[warp][hh] = m;
        sl[warp][hh] = l;
    }
#pragma unroll
    for (int j = 0; j < 16; j++) so[warp][EP ? j * 32 + ((lane + 2 * j) & 31) : hh * 64 + c * 16 + j] = o[j];
    __syncthreads();
    if (EP) {
        // a warp without keys (m = NEG_INF) gets the factor -0 and its l and o are taken as +0: its terms are -0 and
        // x + (-0) is x for every x, both zeros included, so the merge needs no branch (EP = 0 skips such warps; a
        // live factor is never -0; review r10 L1)
        if (threadIdx.x < 64) {
            const int w = threadIdx.x >> 3, h2 = threadIdx.x & 7;
            float M = NEG_INF;
#pragma unroll
            for (int w2 = 0; w2 < 8; w2++) M = fmaxf(M, sm[w2][h2]);
            sf[w][h2] = sm[w][h2] > NEG_INF ? expf(sm[w][h2] - M) : -0.f;
            if (w == 0) sM[h2] = M;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            const int h2 = threadIdx.x;
            float L = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) L += (__float_as_int(sf[w][h2]) < 0 ? 0.f : sl[w][h2]) * sf[w][h2];
            float* p = ap + (size_t)h2 * NSPLIT * APW;
            p[0] = sM[h2];
            p[1] = L;
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int e = threadIdx.x + 256 * i, h2 = e >> 6;
            // element e = (head h2, chunk (e >> 4) & 3, j = e & 15) sits at the rotated word of its (lane, j)
            const int ei = (e & 15) * 32 + ((h2 * 4 + ((e >> 4) & 3) + 2 * (e & 15)) & 31);
            float O = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) O += (__float_as_int(sf[w][h2]) < 0 ? 0.f : so[w][ei]) * sf[w][h2];
            ap[(size_t)h2 * NSPLIT * APW + 2 + (e & 63)] = O;
        }
        return;
    }
    for (int e = threadIdx.x; e < 512; e += 256) {
        const int h2 = e >> 6;
        float M = NEG_INF;
        for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w][h2]);
        float L = 0.f, O = 0.f;
        for (int w = 0; w < 8; w++)
            if (sm[w][h2] > NEG_INF) {
                const float f = expf(sm[w][h2] - M);
                L += sl[w][h2] * f;
                O += so[w][e] * f;
            }
        float* p = ap + (size_t)h2 * NSPLIT * APW;
        p[2 + (e & 63)] = O;
        if ((e & 63) == 0) {
            p[0] = M;
            p[1] = L;
        }
    }
}
// One-kernel attention for the sliding layers (plan D3): block = KV head, its window (<= 128 rows of K and V, 32 KB)
// staged in shared memory, warp = one of the 8 query heads. Pass 1: a lane scores keys lane, lane + 32, ... (64-dim
// dots from shared memory); the warp takes the max and writes exp(s - max) per key. Pass 2: a lane owns 2 output
// dims and walks the keys in order. The sink goes into the denominator; the result is written as bf16: no combine.
__global__ void __launch_bounds__(256) k_attn_win(const float* q, const bf16* Kb, const bf16* Vb, int kvn, const int* posp,
                                                  const float* sinks, bf16* ao) {
    __shared__ __align__(16) bf16 ks[128 * 64];
    __shared__ __align__(16) bf16 vs[128 * 64];
    __shared__ float ps[8][128];
    const int kh = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *posp;
    const int k0 = max(0, pos - 127), nk = pos + 1 - k0;
    for (int u = threadIdx.x; u < nk * 8; u += 256) {   // 16 B units: key = u / 8
        const size_t row = (size_t)((k0 + (u >> 3)) & 255);
        const size_t off = (row * kvn + kh) * 64 + (u & 7) * 8;
        ((uint4*)ks)[u] = *(const uint4*)(Kb + off);
        ((uint4*)vs)[u] = *(const uint4*)(Vb + off);
    }
    __syncthreads();
    const int qh = kh * 8 + warp;
    const float4* qp = (const float4*)(q + qh * 64);
    float sc[4];
    float m = NEG_INF;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int key = lane + 32 * i;
        sc[i] = NEG_INF;
        if (key < nk) {
            const uint4* kp = (const uint4*)(ks + key * 64);
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint4 kv = kp[j];
                const float4 qa = qp[2 * j], qb = qp[2 * j + 1];
                d += qa.x * __uint_as_float(kv.x << 16) + qa.y * __uint_as_float(kv.x & 0xffff0000u) +
                     qa.z * __uint_as_float(kv.y << 16) + qa.w * __uint_as_float(kv.y & 0xffff0000u);
                d += qb.x * __uint_as_float(kv.z << 16) + qb.y * __uint_as_float(kv.z & 0xffff0000u) +
                     qb.z * __uint_as_float(kv.w << 16) + qb.w * __uint_as_float(kv.w & 0xffff0000u);
            }
            sc[i] = d * 0.125f;
            m = fmaxf(m, sc[i]);
        }
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int key = lane + 32 * i;
        const float pv = key < nk ? expf(sc[i] - m) : 0.f;
        ps[warp][key] = pv;
        l += pv;
    }
    l = warp_sum(l);
    __syncwarp();
    float o0 = 0.f, o1 = 0.f;
    const float* pw = ps[warp];
    for (int key = 0; key < nk; key++) {
        const uint32_t v = *(const uint32_t*)(vs + key * 64 + 2 * lane);
        const float pv = pw[key];
        o0 += pv * __uint_as_float(v << 16);
        o1 += pv * __uint_as_float(v & 0xffff0000u);
    }
    const float inv = 1.f / (l + expf(sinks[qh] - m));
    *(bf162*)(ao + qh * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * inv, o1 * inv);
}
// merges the splits of one query head and adds the sink to the denominator: out = O / (L + exp(sink - M)), as bf16
// EP = 1 (round 10): the splits' (m, l) are loaded by all threads at once, the factors exp(m_s - M) are made once per
// split, and a thread issues its o loads 16 splits at a time and adds them without a branch (EP = 0: an expf per
// thread and split and a branch per term; 17 us per full layer at R = 8, 10 us at R = 1, where the two warps of a
// block run alone on their SM and every dependent step shows). Same values, same sums in the same order.
template <int EP>
__global__ void __launch_bounds__(64) k_attn_comb(const float* apart, const float* sinks, const int* posp, int sliding, bf16* ao,
                                                  const void* pf, size_t pfb) {
    tail_pf(pf, pfb, blockIdx.x * 64 + threadIdx.x, gridDim.x * 64);
    const int qh = blockIdx.x, d = threadIdx.x;
    apart += (size_t)blockIdx.y * gridDim.x * NSPLIT * APW;   // row blockIdx.y of the step
    ao += (size_t)blockIdx.y * gridDim.x * 64;
    const int nk = posp[blockIdx.y] + 1;   // the split rule of k_attn
    const int nsp = sliding ? min(SSPLIT, (min(nk, 128) + 31) / 32) : min(NSPLIT, (nk + SPLIT_MIN - 1) / SPLIT_MIN);
    const float* ap = apart + (size_t)qh * NSPLIT * APW;
    if (EP && nsp > 8) {   // up to 8 splits (every sliding layer, full layers up to 256 keys) the plain loop below is as fast or faster
        // an empty split has m = NEG_INF and l = +0 (its o words are not written): factor -0, o taken as +0, so its
        // terms are -0 and x + (-0) is x for every x, both zeros included: the sums need no branch (EP = 0 skips such
        // splits). A live split's factor is never -0 (it may be +0 by underflow: then v * 0 is added as in EP = 0), so
        // the factor's sign bit tells the two apart (review r10 L1).
        __shared__ float cl[NSPLIT], cf[NSPLIT], cM[2];
        float ms[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int s = d + 64 * i;
            if (s < nsp) {
                ms[i] = ap[s * APW];
                cl[s] = ap[s * APW + 1];
            }
        }
        float mx = fmaxf(ms[0], ms[1]);
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((d & 31) == 0) cM[d >> 5] = mx;
        __syncthreads();
        const float M = fmaxf(cM[0], cM[1]);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int s = d + 64 * i;
            if (s < nsp) cf[s] = ms[i] > NEG_INF ? expf(ms[i] - M) : -0.f;
        }
        __syncthreads();
        float L = 0.f, O = 0.f;
        for (int s0 = 0; s0 < nsp; s0 += 16) {
            float v[16], f[16], lv[16];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const bool on = s0 + j < nsp;
                f[j] = on ? cf[s0 + j] : -0.f;
                lv[j] = on ? cl[s0 + j] : 0.f;
                v[j] = ap[(s0 + j) * APW + 2 + d];   // inside the head's NSPLIT partials for every j
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                L += lv[j] * f[j];
                O += (__float_as_int(f[j]) < 0 ? 0.f : v[j]) * f[j];
            }
        }
        ao[qh * 64 + d] = __float2bfloat16_rn(O / (L + expf(sinks[qh] - M)));
        return;
    }
    float M = NEG_INF;
    for (int s = 0; s < nsp; s++) M = fmaxf(M, ap[s * APW]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < nsp; s++)
        if (ap[s * APW] > NEG_INF) {
            const float f = expf(ap[s * APW] - M);
            L += ap[s * APW + 1] * f;
            O += ap[s * APW + 2 + d] * f;
        }
    ao[qh * 64 + d] = __float2bfloat16_rn(O / (L + expf(sinks[qh] - M)));
}

