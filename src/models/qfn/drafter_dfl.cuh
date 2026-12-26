// [q35-dflash-build] DFlash2 block drafter of Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-DFlash2):
// QE_Q35 builds only, default on (FLASH_DFLASH=0: MTP). Included at the end of engine.cu (Worker internals).
// Our own forward, adapted from the 27B engine's DFlash2 kernels (src/models/q27/drafter_dflash.cu) to this checkpoint's shapes:
// 5 Qwen3-style layers, hidden 2048, 16 q / 2 kv heads x 128 with q / k norm, MLP 6144, causal block of 8 rows (anchor
// + 7 mask rows), sliding window 2048 over a context ring of K / V projected (fc 10240 -> 2048, hidden_norm) from the
// block input (attention-input HC mix x_) of target layers 20 / 24 / 28 / 32 / 36, two-tap grouped dynamic convolutions
// around attention and MLP, top-16 candidates of the draft head re-ranked by the rank-256 codebook selector.
// The block is causal: its first b rows (b = FLASH_DFLASH_B) give the same drafts as a b-row block, so every block
// size runs the 8-row pass and the step verifies b - 1 drafts. Layer weights INT4 RTN g128 (FLASH_DFLASH_W4=0: INT8), draft head INT8, replicated on every
// card; the drafts of rank 0 go to every rank. The drafter only proposes: the target's verify step decides (lossless).
#pragma once

namespace dfq {
constexpr int DH = 2048, DNQ = 16, DNKV = 2, DHD = 128, NL = 5, NT = 5, BLK = 8, ND = BLK - 1, WIN = 2048, DTOPK = 16,
              RANK = 256, GS = 16, G = DH / GS, KP = 4 * G, RING = WIN + 64, SPLITS = 32, DINTER = 6144,
              QKV = (DNQ + 2 * DNKV) * DHD, KVW = 2 * DNKV * DHD, MASKTOK = 248077, CTXR = 256;
constexpr int TAPL[NT] = {20, 24, 28, 32, 36};
constexpr float EPS = 1e-6f;
struct Ring {
    bf16* k[NL];
    bf16* v[NL];
    int* tag;
};

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }

// trunk hook: x rows [0, mc) (bf16 [mc][DH]) are batch rows off.. of n; the last cap rows of the batch -> tap rows
__global__ void k_tap(const bf16* __restrict__ x, int mc, int off, int base, int cap, int j, bf16* __restrict__ tap) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, d = off + r - base;
    if (d < 0 || d >= cap) return;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)r * DH);
    uint4* o = reinterpret_cast<uint4*>(tap + ((size_t)d * NT + j) * DH);
    for (int i = threadIdx.x; i < DH / 8; i += blockDim.x) o[i] = s[i];
}

// [q35-dfl-ctx] context-parallel worker: batch row off + r sits at tap row *rel + off + r of the window [0, cap) (the
// prompt's last cap positions), written to both TP ranks' D3 tap buffers (one is on the peer card)
__global__ void k_tap_rel(const bf16* __restrict__ x, int off, const int* __restrict__ rel, int cap, int j, bf16* __restrict__ t0,
                          bf16* __restrict__ t1) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, d = *rel + off + r;
    if (d < 0 || d >= cap) return;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)r * DH);
    uint4* o0 = reinterpret_cast<uint4*>(t0 + ((size_t)d * NT + j) * DH);
    uint4* o1 = t1 ? reinterpret_cast<uint4*>(t1 + ((size_t)d * NT + j) * DH) : nullptr;
    for (int i = threadIdx.x; i < DH / 8; i += blockDim.x) {
        const uint4 v = s[i];
        o0[i] = v;
        if (o1) o1[i] = v;
    }
}
// [q35-dfl-ctx] multi-prompt batch: batch row off + r -> tap row map[off + r] (-1: not kept); [q35-dfl-rev M5] rows past
// the map's lim entries (a batch larger than MAPN) and tap rows past cap are never touched
__global__ void k_tap_map(const bf16* __restrict__ x, int off, const int* __restrict__ map, int lim, int cap, int j, bf16* __restrict__ tap) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (off + r >= lim) return;
    const int d = map[off + r];
    if (d < 0 || d >= cap) return;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)r * DH);
    uint4* o = reinterpret_cast<uint4*>(tap + ((size_t)d * NT + j) * DH);
    for (int i = threadIdx.x; i < DH / 8; i += blockDim.x) o[i] = s[i];
}
constexpr int MAPN = 32768;  // rows of a multi-prompt batch the map covers (larger batches: no capture)

// decode verify rows: x rows [0, m) at positions *pos + r -> tap ring rows (*pos + r) % TR (the catch-up source)
constexpr int TR = 512;
__global__ void k_tap_pos(const bf16* __restrict__ x, const int* __restrict__ pos, int j, bf16* __restrict__ ring) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, d = (*pos + r) % TR;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)r * DH);
    uint4* o = reinterpret_cast<uint4*>(ring + ((size_t)d * NT + j) * DH);
    for (int i = threadIdx.x; i < DH / 8; i += blockDim.x) o[i] = s[i];
}
// tap ring rows of positions *pos + r, r < m -> contiguous tap rows [0, m)
__global__ void k_tap_gather(const bf16* __restrict__ ring, const int* __restrict__ pos, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, d = (*pos + r) % TR;
    const uint4* s = reinterpret_cast<const uint4*>(ring + (size_t)d * NT * DH);
    uint4* o = reinterpret_cast<uint4*>(out + (size_t)r * NT * DH);
    for (int i = threadIdx.x; i < NT * DH / 8; i += blockDim.x) o[i] = s[i];
}
constexpr int RMS_T = DH / 16;  // 128 threads: 4 float4 each
__global__ void __launch_bounds__(RMS_T) k_rms(const float* __restrict__ x, int ldx, const bf16* __restrict__ w,
                                               bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[RMS_T / 32];
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * ldx);
    float4 v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = xr[threadIdx.x + i * RMS_T];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < RMS_T / 32; i++) t += sh[i];
    const float r = rsqrtf(t / DH + EPS);
    bf16* o = out + (size_t)blockIdx.x * DH;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int c = (threadIdx.x + i * RMS_T) * 4;
        const float* vv = reinterpret_cast<const float*>(&v[i]);
        bf16 res[4];
#pragma unroll
        for (int j = 0; j < 4; j++) res[j] = __float2bfloat16(bfr(vv[j] * r) * __bfloat162float(w[c + j]));
        *reinterpret_cast<uint2*>(o + c) = *reinterpret_cast<const uint2*>(res);
    }
}

// two-tap grouped dynamic conv over the block rows (causal in t): y[t] = sum_o (base[o] + dyn[t][c][o][g]) * x[t - o]
__global__ void k_conv(const float* __restrict__ xf, const bf16* __restrict__ xb, const float* __restrict__ dyn, int c,
                       const bf16* __restrict__ base, bf16* __restrict__ out, float* __restrict__ add) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    const float* d = dyn + (size_t)t * KP + c * 2 * G;
    const int ch = blockIdx.y * blockDim.x + threadIdx.x;
    const int g = ch / GS;
    float acc = 0.f;
#pragma unroll
    for (int o = 0; o < 2; o++) {
        if (t - o < 0) continue;
        const size_t ix = (size_t)(t - o) * DH + ch;
        const float v = xf ? bfr(xf[ix]) : __bfloat162float(xb[ix]);
        acc += __bfloat162float(base[o * DH + ch]) * v;
        acc += bfr(d[o * G + g]) * v;
    }
    if (add) add[(size_t)t * DH + ch] += bfr(acc);
    else out[(size_t)t * DH + ch] = __float2bfloat16(acc);
}

__device__ __forceinline__ float head_norm_rope(float x, const bf16* w, const float* inv, int p, float* sh, bool rope) {
    const int d = threadIdx.x;
    float ss = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float r = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / DHD + EPS);
    const float y = bfr(bfr(x * r) * __bfloat162float(w[d]));
    if (!rope) return y;
    __syncthreads();
    sh[4 + d] = y;
    __syncthreads();
    const int i = d & 63;
    const float fr = (float)p * inv[i];
    double s, cs;
    sincos((double)fr, &s, &cs);
    const float cb = bfr((float)cs), sb = bfr((float)s);
    const float rot = d < 64 ? -sh[4 + d + 64] : sh[4 + d - 64];
    return bfr(bfr(y * cb) + bfr(rot * sb));
}

__global__ void __launch_bounds__(128) k_qkv_block(const float* __restrict__ proj, const bf16* __restrict__ qn,
                                                   const bf16* __restrict__ kn, const float* __restrict__ inv,
                                                   const int* __restrict__ pos, bf16* __restrict__ q, bf16* __restrict__ k,
                                                   bf16* __restrict__ v) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[4 + DHD];
    const int t = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const float* pr = proj + (size_t)t * QKV;
    const int p = *pos + t;
    if (hh < DNQ) {
        q[((size_t)t * DNQ + hh) * DHD + d] = __float2bfloat16(head_norm_rope(pr[hh * DHD + d], qn, inv, p, sh, true));
    } else if (hh < DNQ + DNKV) {
        const int h = hh - DNQ;
        k[((size_t)t * DNKV + h) * DHD + d] = __float2bfloat16(head_norm_rope(pr[(DNQ + h) * DHD + d], kn, inv, p, sh, true));
    } else {
        const int h = hh - DNQ - DNKV;
        v[((size_t)t * DNKV + h) * DHD + d] = __float2bfloat16(pr[(DNQ + DNKV + h) * DHD + d]);
    }
}

// context rows: kv fp32 [m][k 256 | v 256] of layer l at positions *pos + row0 + t -> the ring (tags when last layer)
__global__ void __launch_bounds__(128) k_kv_ctx(const float* __restrict__ kv, const bf16* __restrict__ kn,
                                                const float* __restrict__ inv, const int* __restrict__ pos, int row0,
                                                Ring ring, int l, int tags) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[4 + DHD];
    const int t = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const int p = *pos + row0 + t, row = p % RING;
    const float* pr = kv + (size_t)t * KVW;
    if (hh < DNKV) {
        ring.k[l][((size_t)row * DNKV + hh) * DHD + d] = __float2bfloat16(head_norm_rope(pr[hh * DHD + d], kn, inv, p, sh, true));
    } else {
        const int h = hh - DNKV;
        ring.v[l][((size_t)row * DNKV + h) * DHD + d] = __float2bfloat16(pr[(DNKV + h) * DHD + d]);
    }
    if (tags && hh == 0 && d == 0) ring.tag[row] = p;
}

constexpr int APART = DHD + 2;
constexpr int RPER = (RING + SPLITS - 1) / SPLITS;  // 66
constexpr int QPK = DNQ / DNKV;                     // 8 q heads per kv head
static_assert(RPER <= 256, "k_attn lists a split's rows in one pass of 256 threads");
// grid (2 kv heads, SPLITS + 1): split s < SPLITS = ring rows [s * RPER, ..), the last = the block's own keys (causal:
// query row t sees block keys j <= t). Warp t = query row t for the 8 q heads of the kv head.
__global__ void __launch_bounds__(256) k_attn(const bf16* __restrict__ q, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                              Ring ring, int l, const int* __restrict__ pos, float* __restrict__ work) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) bf16 Ks[RPER][DHD];
    __shared__ __align__(16) bf16 Vs[RPER][DHD];
    __shared__ int Ps[RPER];
    __shared__ int nrow;
    __shared__ int wcnt[8];
    const int kvh = blockIdx.x, s = blockIdx.y, t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int apos = *pos, qpos = apos + t;
    int n = 0;
    if (s < SPLITS) {
        const int r0 = s * RPER, r1 = min(r0 + RPER, RING);
        const int r = r0 + threadIdx.x;
        const int p = r < r1 ? ring.tag[r] : -1;
        const bool vis = p >= 0 && p < apos && apos - p < WIN;
        const unsigned bal = __ballot_sync(0xffffffffu, vis);
        if (lane == 0) wcnt[t] = __popc(bal);
        __syncthreads();
        int off = 0;
        for (int w = 0; w < t; w++) off += wcnt[w];
        if (vis) Ps[off + __popc(bal & ((1u << lane) - 1))] = r;
        if (threadIdx.x == 0) {
            int tot = 0;
            for (int w = 0; w < 8; w++) tot += wcnt[w];
            nrow = tot;
        }
        __syncthreads();
        n = nrow;
        const bf16* K = ring.k[l];
        const bf16* V = ring.v[l];
        for (int i = threadIdx.x; i < n * (DHD / 8); i += blockDim.x) {
            const int j = i / (DHD / 8), c = (i % (DHD / 8)) * 8;
            const size_t o = ((size_t)Ps[j] * DNKV + kvh) * DHD + c;
            *reinterpret_cast<uint4*>(&Ks[j][c]) = *reinterpret_cast<const uint4*>(K + o);
            *reinterpret_cast<uint4*>(&Vs[j][c]) = *reinterpret_cast<const uint4*>(V + o);
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x) Ps[j] = ring.tag[Ps[j]];
        __syncthreads();
    } else {
        n = BLK;
        for (int i = threadIdx.x; i < n * (DHD / 8); i += blockDim.x) {
            const int j = i / (DHD / 8), c = (i % (DHD / 8)) * 8;
            const size_t o = ((size_t)j * DNKV + kvh) * DHD + c;
            *reinterpret_cast<uint4*>(&Ks[j][c]) = *reinterpret_cast<const uint4*>(kb + o);
            *reinterpret_cast<uint4*>(&Vs[j][c]) = *reinterpret_cast<const uint4*>(vb + o);
        }
        __syncthreads();
    }
    // block z = q head hq of the kv head; warp t = query row t: one key per lane (dot over 128 dims from shared memory),
    // softmax over the keys, then P V with lane = 4 output dims
    const int hq = blockIdx.z;
    __shared__ __align__(16) bf16 Qs[BLK][DHD];
    __shared__ float S[BLK][RPER > BLK ? RPER : BLK];
    for (int i = threadIdx.x; i < BLK * (DHD / 8); i += blockDim.x) {
        const int r = i / (DHD / 8), c = (i % (DHD / 8)) * 8;
        *reinterpret_cast<uint4*>(&Qs[r][c]) = *reinterpret_cast<const uint4*>(q + ((size_t)r * DNQ + kvh * QPK + hq) * DHD + c);
    }
    __syncthreads();
    const float scale = rsqrtf((float)DHD);
    const bf162* qa = reinterpret_cast<const bf162*>(&Qs[t][0]);
    float mx = -INFINITY;
    for (int j = lane; j < n; j += 32) {
        const bool ok = s < SPLITS ? qpos - Ps[j] < WIN : j <= t;
        float dt = -INFINITY;
        if (ok) {
            const bf162* ka = reinterpret_cast<const bf162*>(&Ks[j][0]);
            float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 16
            for (int c = 0; c < DHD / 2; c++) {
                const int cc = (c + lane) & (DHD / 2 - 1);  // (rotated: lanes on other keys hit other banks)
                const float2 qf = __bfloat1622float2(qa[cc]), kk = __bfloat1622float2(ka[cc]);
                acc0 = fmaf(qf.x, kk.x, acc0);
                acc1 = fmaf(qf.y, kk.y, acc1);
            }
            dt = (acc0 + acc1) * scale;
        }
        S[t][j] = dt;
        mx = fmaxf(mx, dt);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float ls = 0.f;
    for (int j = lane; j < n; j += 32) {
        const float e = mx == -INFINITY ? 0.f : __expf(S[t][j] - mx);
        S[t][j] = e;
        ls += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
    __syncwarp();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; j++) {
        const float pj = S[t][j];
        if (pj == 0.f) continue;
        const bf162 va = *reinterpret_cast<const bf162*>(&Vs[j][lane * 4]), vb2 = *reinterpret_cast<const bf162*>(&Vs[j][lane * 4 + 2]);
        acc[0] = fmaf(pj, __low2float(va), acc[0]);
        acc[1] = fmaf(pj, __high2float(va), acc[1]);
        acc[2] = fmaf(pj, __low2float(vb2), acc[2]);
        acc[3] = fmaf(pj, __high2float(vb2), acc[3]);
    }
    float* w = work + (((size_t)s * DNQ + kvh * QPK + hq) * BLK + t) * APART;
#pragma unroll
    for (int i = 0; i < 4; i++) w[lane * 4 + i] = acc[i];
    if (lane == 0) w[DHD] = mx, w[DHD + 1] = ls;
}
// [q27-dfl-attn-mma] port (the 27B drafter's tensor-core attention): block z = a group of 4 q heads of the kv head,
// 32 pairs = 8 query rows x 4 heads, <= 72 keys per split; the block's own keys causal
constexpr int AMQ = 4;
constexpr int AM_K = 72, AM_KS = DHD + 8, AM_VT = 80, AM_PB = 88, AM_PAIRS = BLK * AMQ;
static_assert(RPER <= AM_K && BLK <= AM_K && AM_PAIRS == 32, "attn_mma shapes");
// (S reuses the K rows' room once the scores are in registers, P the Q pairs' room: two blocks per SM)
static_assert(AM_PAIRS * AM_K * 4 <= AM_K * AM_KS * 2, "attn_mma aliasing");
// (Q fragments straight from global memory: ~46 KB, two blocks per SM)
constexpr size_t AM_SMEM = (size_t)AM_K * AM_KS * 2 + (size_t)DHD * AM_VT * 2 + (size_t)AM_PAIRS * AM_PB * 2 + AM_K * 4 + AM_PAIRS * 8;
static_assert(AM_SMEM + 64 <= 48 * 1024, "attn_mma: within the default dynamic smem (no per-device attribute; review L5)");
__device__ __forceinline__ void am_mma_q(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(256) k_attn_mma(const bf16* __restrict__ q, const bf16* __restrict__ kb,
                                                       const bf16* __restrict__ vb, Ring ring, int l,
                                                       const int* __restrict__ pos, float* __restrict__ work) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char amq_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(amq_sm);                       // [AM_K][AM_KS]
    bf16* Vt = Ks + AM_K * AM_KS;                                   // [DHD][AM_VT] (V transposed)
    float* Ss = reinterpret_cast<float*>(Ks);                       // [32][AM_K], over the K rows after the scores
    bf16* Pb = Vt + DHD * AM_VT;                                 // [32][AM_PB]
    int* Pp = reinterpret_cast<int*>(Pb + AM_PAIRS * AM_PB);        // [AM_K]
    float* Ms = reinterpret_cast<float*>(Pp + AM_K);                // [32]
    float* Ls = Ms + AM_PAIRS;                                      // [32]
    __shared__ int nrow, wcnt[8];
    const int kvh = blockIdx.x, s = blockIdx.y, hg = blockIdx.z, hb = kvh * QPK + hg * AMQ, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int apos = *pos;
    int n;
    const bf16 *Ksrc, *Vsrc;
    if (s < SPLITS) {
        const int r0 = s * RPER, r1 = min(r0 + RPER, RING);
        const int* tag = ring.tag;
        const int r = r0 + tid;
        const int p = r < r1 ? tag[r] : -1;
        const bool vis = p >= 0 && p < apos && apos - p < WIN;
        const unsigned bal = __ballot_sync(0xffffffffu, vis);
        if (lane == 0) wcnt[w] = __popc(bal);
        __syncthreads();
        int off = 0;
        for (int x = 0; x < w; x++) off += wcnt[x];
        if (vis) Pp[off + __popc(bal & ((1u << lane) - 1))] = r;
        if (tid == 0) {
            int tot = 0;
            for (int x = 0; x < 8; x++) tot += wcnt[x];
            nrow = tot;
        }
        __syncthreads();
        n = nrow;
        Ksrc = ring.k[l];
        Vsrc = ring.v[l];
    } else {
        n = BLK;
        if (tid < BLK) Pp[tid] = tid;
        __syncthreads();
        Ksrc = kb;
        Vsrc = vb;
    }
    // stage K rows, V transposed (zero padding: P V reads keys up to 80), Q pairs
    for (int i = tid; i < AM_K * (DHD / 8); i += blockDim.x) {
        const int j = i % AM_K, c = (i / AM_K) * 8;  // (consecutive threads: consecutive keys, so the transposed V stores spread over the banks)
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (j < n) {
            const size_t o = ((size_t)Pp[j] * DNKV + kvh) * DHD + c;
            kv = *reinterpret_cast<const uint4*>(Ksrc + o);
            vv = *reinterpret_cast<const uint4*>(Vsrc + o);
        }
        *reinterpret_cast<uint4*>(Ks + j * AM_KS + c) = kv;
        const bf16* ve = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
        for (int e = 0; e < 8; e++) Vt[(c + e) * AM_VT + j] = ve[e];
    }
    for (int i = tid; i < DHD * (AM_VT - AM_K); i += blockDim.x) Vt[(i / (AM_VT - AM_K)) * AM_VT + AM_K + i % (AM_VT - AM_K)] = __float2bfloat16(0.f);
    __syncthreads();
    if (s < SPLITS)  // positions of the listed rows (window bound per query row)
        for (int j = tid; j < n; j += blockDim.x) Pp[j] = ring.tag[Pp[j]];
    else if (tid < BLK) Pp[tid] = -1;  // (the block's own keys: always visible)
    __syncthreads();
    // S = Q K^T: warp w takes key tiles w and w + 8, both pair tiles
    const float scale = rsqrtf((float)DHD);
    const int nt_n = (n + 7) / 8;
    float cs[2][2][4];  // [key tile w, w + 8][pair tile][fragment]
#pragma unroll
    for (int x = 0; x < 2; x++) {
        const int nt = w + 8 * x;
        if (nt >= nt_n) break;
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            float* c = cs[x][mt];
            c[0] = c[1] = c[2] = c[3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < DHD; kk += 16) {
                // pair p = t * 4 + hq is q row (t * DNQ + kvh * 4 + hq): pairs p and p + 8 are 2 query rows apart
                const int p0 = mt * 16 + g;
                const bf16* qa = q + ((size_t)(p0 / AMQ) * DNQ + hb + p0 % AMQ) * DHD + kk + 2 * tq;
                const bf16* qb = qa + (size_t)2 * DNQ * DHD;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(qa);
                a[1] = *reinterpret_cast<const uint32_t*>(qb);
                a[2] = *reinterpret_cast<const uint32_t*>(qa + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(qb + 8);
                const bf16* kr = Ks + (nt * 8 + g) * AM_KS + kk + 2 * tq;
                am_mma_q(c, a, *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
    }
    __syncthreads();  // (K rows read: their room takes S)
#pragma unroll
    for (int x = 0; x < 2; x++) {
        const int nt = w + 8 * x;
        if (nt >= nt_n) break;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int pr = mt * 16 + g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                const int p = j < n ? Pp[j] : 0;
                const bool ok = j < n && (p >= 0 ? apos + pr / AMQ - p < WIN : j <= pr / AMQ);  // (block keys: causal)
                Ss[pr * AM_K + j] = ok ? cs[x][mt][e] * scale : -INFINITY;
            }
    }
    for (int i = tid; i < AM_PAIRS * AM_K; i += blockDim.x)  // key tiles past n
        if (i % AM_K >= nt_n * 8) Ss[i] = -INFINITY;
    __syncthreads();
    // softmax per pair: 8 threads per pair
    {
        const int pr = tid >> 3, sub = tid & 7;
        float mx = -INFINITY;
        for (int j = sub; j < AM_K; j += 8) mx = fmaxf(mx, Ss[pr * AM_K + j]);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.f;
        for (int j = sub; j < 80; j += 8) {
            const float x = j < AM_K ? Ss[pr * AM_K + j] : -INFINITY;
            const bf16 pb = __float2bfloat16(mx == -INFINITY || x == -INFINITY ? 0.f : __expf(x - mx));
            Pb[pr * AM_PB + j] = pb;
            sum += __bfloat162float(pb);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (sub == 0) Ms[pr] = mx, Ls[pr] = sum;
    }
    __syncthreads();
    // O = P V: 2 pair tiles x 16 dim tiles, 4 per warp, k over 80 keys
#pragma unroll
    for (int x = 0; x < 4; x++) {
        const int tile = w * 4 + x, mt = tile >> 4, nt = tile & 15;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 80; kk += 16) {
            const bf16* pa = Pb + (mt * 16 + g) * AM_PB + kk + 2 * tq;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(pa);
            a[1] = *reinterpret_cast<const uint32_t*>(pa + 8 * AM_PB);
            a[2] = *reinterpret_cast<const uint32_t*>(pa + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(pa + 8 * AM_PB + 8);
            const bf16* vr = Vt + (nt * 8 + g) * AM_VT + kk + 2 * tq;
            am_mma_q(c, a, *reinterpret_cast<const uint32_t*>(vr), *reinterpret_cast<const uint32_t*>(vr + 8));
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int pr = mt * 16 + g + (e >> 1) * 8, d = nt * 8 + 2 * tq + (e & 1);
            const int t = pr / AMQ, hq = pr % AMQ;
            work[(((size_t)s * DNQ + hb + hq) * BLK + t) * APART + d] = c[e];
        }
    }
    if (tid < AM_PAIRS) {
        const int t = tid / AMQ, hq = tid % AMQ;
        float* wp = work + (((size_t)s * DNQ + hb + hq) * BLK + t) * APART;
        wp[DHD] = Ms[tid];
        wp[DHD + 1] = Ls[tid];
    }
}

__global__ void __launch_bounds__(128) k_attn_combine(const float* __restrict__ work, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s <= SPLITS; s++) {
        const float* w = work + (((size_t)s * DNQ + h) * BLK + t) * APART;
        if (w[DHD + 1] > 0.f) M = fmaxf(M, w[DHD]);
    }
    float a = 0.f, l = 0.f;
    for (int s = 0; s <= SPLITS; s++) {
        const float* w = work + (((size_t)s * DNQ + h) * BLK + t) * APART;
        if (!(w[DHD + 1] > 0.f)) continue;
        const float f = __expf(w[DHD] - M);
        a += w[d] * f;
        l += w[DHD + 1] * f;
    }
    out[(size_t)t * DNQ * DHD + h * DHD + d] = __float2bfloat16(a / l);
}

// act[t][i] = bf16(silu(bf16(gate)) * bf16(up)); gu fp32 [t][gate DINTER | up DINTER]
__global__ void k_silu_mul(const float* __restrict__ gu, bf16* __restrict__ act) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DINTER) return;
    const float g = bfr(gu[(size_t)t * 2 * DINTER + i]), u = bfr(gu[(size_t)t * 2 * DINTER + DINTER + i]);
    act[(size_t)t * DINTER + i] = __float2bfloat16(bfr(g / (1.f + __expf(-g))) * u);
}
// block tokens: tok[0] = anchor[acc ? *acc : 0], tok[1..7] = mask; then x[t] = embedding row (fp32)
__global__ void k_set_tok(int* __restrict__ tok, const int* __restrict__ anchor, const int* __restrict__ acc) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i < BLK) tok[i] = i == 0 ? anchor[acc ? *acc : 0] : MASKTOK;
}
__global__ void k_emb_block(const bf16* __restrict__ emb, const int* __restrict__ tok, float* __restrict__ x) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    const bf16* e = emb_row(emb, tok[t]);
    for (int d = threadIdx.x; d < DH; d += blockDim.x) x[(size_t)t * DH + d] = __bfloat162float(e[d]);
}
__global__ void k_ring_inval(Ring ring, int from) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < RING && ring.tag[r] >= from) ring.tag[r] = -1;
}
__global__ void k_ring_fill_test(Ring ring) { QE_IDLE_PROBE_SITE;  // bench: every row holds position r
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < RING) ring.tag[r] = r;
}

// top-16 of the values a block holds (E per thread): out in descending order
template <int E>
__device__ void block_top16(float (&v)[E], int (&id)[E], float* outv, int* outid) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ int win;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int rd = 0; rd < DTOPK; rd++) {
        float bv = -INFINITY;
        int bi = INT_MAX;
#pragma unroll
        for (int e = 0; e < E; e++)
            if (v[e] > bv || (v[e] == bv && id[e] < bi)) bv = v[e], bi = id[e];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sv[wp] = bv, si[wp] = bi;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < nw; i++)
                if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) bv = sv[i], bi = si[i];
            outv[rd] = bv;
            outid[rd] = bi;
            win = bi;
        }
        __syncthreads();
        const int wn = win;
#pragma unroll
        for (int e = 0; e < E; e++)
            if (id[e] == wn) v[e] = -INFINITY, id[e] = INT_MAX;
        __syncthreads();
    }
}
constexpr int TKC = 2048, TKE = TKC / 256;
__global__ void __launch_bounds__(256) k_topk_chunk(const float* __restrict__ logits, int ld, int v, const int* __restrict__ map,
                                                    float* __restrict__ chunk) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, c = blockIdx.y;
    float val[TKE];
    int id[TKE];
#pragma unroll
    for (int e = 0; e < TKE; e++) {
        const int i = c * TKC + e * 256 + threadIdx.x;
        if (i < v) val[e] = logits[(size_t)r * ld + i], id[e] = map ? map[i] : i;
        else val[e] = -INFINITY, id[e] = INT_MAX;
    }
    __shared__ float ov[DTOPK];
    __shared__ int oi[DTOPK];
    block_top16<TKE>(val, id, ov, oi);
    if (threadIdx.x < DTOPK) {
        float* o = chunk + (((size_t)r * gridDim.y + c) * DTOPK + threadIdx.x) * 2;
        o[0] = ov[threadIdx.x];
        o[1] = __int_as_float(oi[threadIdx.x]);
    }
}
template <int E>
__global__ void __launch_bounds__(256) k_topk_merge(const float* __restrict__ src, int groups, int rstride, int gstride,
                                                    float* __restrict__ pairs, float* __restrict__ unary, int* __restrict__ cand) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    float val[E];
    int id[E];
#pragma unroll
    for (int e = 0; e < E; e++) {
        const int i = e * 256 + threadIdx.x, g = i / DTOPK, k = i % DTOPK;
        if (g < groups) {
            const float* p = src + (((size_t)r * rstride + (size_t)g * gstride) * DTOPK + k) * 2;
            val[e] = p[0], id[e] = __float_as_int(p[1]);
        } else {
            val[e] = -INFINITY, id[e] = INT_MAX;
        }
    }
    __shared__ float ov[DTOPK];
    __shared__ int oi[DTOPK];
    block_top16<E>(val, id, ov, oi);
    if (threadIdx.x < DTOPK) {
        if (pairs) {
            float* o = pairs + ((size_t)r * DTOPK + threadIdx.x) * 2;
            o[0] = ov[threadIdx.x];
            o[1] = __int_as_float(oi[threadIdx.x]);
        } else {
            unary[r * DTOPK + threadIdx.x] = ov[threadIdx.x];
            cand[r * DTOPK + threadIdx.x] = oi[threadIdx.x];
        }
    }
}
__global__ void k_cb_fetch(const bf16* __restrict__ pred_cb, const bf16* __restrict__ succ_cb, const int* __restrict__ anchor,
                           const int* __restrict__ cand, int nc, bf16* __restrict__ pc, bf16* __restrict__ sc, int V) { QE_IDLE_PROBE_SITE;
    const int b = blockIdx.x;
    auto cl = [V](int t) { return t >= 0 && t < V ? t : 0; };
    const uint4* src;
    uint4* dst;
    if (b <= nc) {
        const int tk = cl(b == 0 ? *anchor : cand[b - 1]);
        src = reinterpret_cast<const uint4*>(pred_cb + (size_t)tk * RANK);
        dst = reinterpret_cast<uint4*>(pc + (size_t)b * RANK);
    } else {
        const int i = b - nc - 1;
        src = reinterpret_cast<const uint4*>(succ_cb + (size_t)cl(cand[i]) * RANK);
        dst = reinterpret_cast<uint4*>(sc + (size_t)i * RANK);
    }
    dst[threadIdx.x] = src[threadIdx.x];  // 32 x 16 B = one row
}
// [q4-dfl-adapt] per-step draft length: the selector's own confidence in each draft (softmax of the 16 candidates'
// scores: p of the one it took) -> acceptance estimate q = cal(p) (piecewise linear over CB bins), survival S_k = prod
// q_1..q_k, expected tokens E_k = 1 + S_1 + .. + S_k; the step verifies the k maximizing E_k / cost[k] (cost[k]: the
// measured step time with k + 1 verify rows; the picker compares it with the MTP step cost, so both in ms). k -> tokens[BLK] (rank 0's goes to every rank with the drafts).
constexpr int CB = 10;
struct Adapt {
    float cost[BLK];      // step cost with k drafts verified, k = 0..ND
    float cal[ND][CB + 1];  // acceptance estimate of draft j at p = i / CB (linear between)
    int on;               // 0: fixed length (kmax)
    int kmax;             // most drafts verified (FLASH_DFLASH_B - 1)
    int kfix;             // test: always this many (-1: off)
};
__device__ __forceinline__ float ad_cal(const Adapt& a, int j, float p) {
    const float x = fminf(fmaxf(p, 0.f), 1.f) * CB;
    const int i = min((int)x, CB - 1);
    return a.cal[j][i] + (a.cal[j][i + 1] - a.cal[j][i]) * (x - i);
}
// sequential selector: row j takes the candidate maximizing unary + sum_r P[pred][r] hp[j][r] S[c][r]; drafts -> tokens[1 + j]
__global__ void __launch_bounds__(256) k_select(const float* __restrict__ unary, const int* __restrict__ cand,
                                                const float* __restrict__ hp, const bf16* __restrict__ pc,
                                                const bf16* __restrict__ sc, int m, int* __restrict__ tokens, int V,
                                                float* __restrict__ conf, const Adapt ad) { QE_IDLE_PROBE_SITE;
    __shared__ float part[8][DTOPK];
    __shared__ int best;
    const int r = threadIdx.x, lane = r & 31, wp = r >> 5;
    int prow = 0;
    for (int j = 0; j < m; j++) {
        const float a = __bfloat162float(pc[(size_t)prow * RANK + r]) * bfr(hp[j * RANK + r]);
        float s[DTOPK];
#pragma unroll
        for (int k = 0; k < DTOPK; k++) s[k] = a * __bfloat162float(sc[((size_t)j * DTOPK + k) * RANK + r]);
#pragma unroll
        for (int k = 0; k < DTOPK; k++)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
        if (lane == 0)
#pragma unroll
            for (int k = 0; k < DTOPK; k++) part[wp][k] = s[k];
        __syncthreads();
        if (r == 0) {
            int bk = 0;
            float bs = -INFINITY, xs[DTOPK];
            for (int k = 0; k < DTOPK; k++) {
                float x = unary[j * DTOPK + k];
                for (int w = 0; w < 8; w++) x += part[w][k];
                xs[k] = x;
                if (x > bs) bs = x, bk = k;
            }
            best = bk;
            const int c = cand[j * DTOPK + bk];
            const bool ok = c >= 0 && c < V;
            tokens[1 + j] = ok ? c : tokens[0];
            float se = 0.f;  // [q4-dfl-adapt] (the same scores: no effect on the drafts)
            for (int k = 0; k < DTOPK; k++) se += xs[k] == -INFINITY ? 0.f : __expf(xs[k] - bs);
            conf[j] = ok && se > 0.f && bs > -INFINITY ? 1.f / se : 0.f;  // (review N4: a replaced draft has no confidence)
        }
        __syncthreads();
        prow = 1 + j * DTOPK + best;
        __syncthreads();
    }
    if (r == 0) {  // [q4-dfl-adapt] the step length
        int kb = ad.kmax;
        if (ad.kfix >= 0) kb = min(ad.kfix, ad.kmax);
        else if (ad.on) {
            float s = 1.f, e = 1.f, bv = 1.f / ad.cost[0];
            kb = 0;
            for (int j = 0; j < min(m, ad.kmax); j++) {
                s *= ad_cal(ad, j, conf[j]);
                e += s;
                const float v = e / ad.cost[j + 1];
                if (v > bv) bv = v, kb = j + 1;
            }
        }
        tokens[BLK] = kb;
    }
}
__global__ void k_take_row0(const float* __restrict__ g, int n, int* __restrict__ tokens) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i >= 1 && i < n) tokens[i] = __float_as_int(g[i]);  // (drafts 1..7 and [q4-dfl-adapt] the length, word BLK, when n = BLK + 1)
}
static_assert(BLK == 8 && EM_WORDS >= EM_DFLK + BLK, "em_ holds the length + 7 confidences; host code reads 7 of them (review N1)");
// [q4-dfl-adapt] the step length -> em[EM_DFLK], this card's confidences -> em[EM_DFLK + 1 + j] (float bits, logging)
__global__ void k_dfl_emit(const int* __restrict__ tokens, const float* __restrict__ conf, int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i == 0) em[EM_DFLK] = tokens[BLK];
    else if (i <= ND) em[EM_DFLK + i] = __float_as_int(conf[i - 1]);
}
}  // namespace dfq

struct Worker::Dfl {
    struct DW {  // a block weight: INT8 (gemv_w8) or INT4 RTN g128 (gemv_w4, FLASH_DFLASH_W4=1)
        W8 w8;
        W4 w4;
        bool i4 = false;
    };
    struct Lw {
        bf16 *in_ln, *post_ln, *qn, *kn, *acb, *mcb;
        DW akp, mkp, qkv, o, gu, down;
        W8 kv;  // k | v rows (context passes, INT8)
    } L[dfq::NL];
    W8 fc;
    W16 selh;
    bf16 *hn, *norm;
    float* inv;
    const bf16 *pred_cb, *succ_cb;  // mapped pinned host [V][256] (shared by the workers of the process)
    W8 head;
    W4 head4;  // FLASH_DFLASH_HEAD4=1: the INT4 screen head's leading (draft vocabulary) rows instead
    const int* hmap = nullptr;
    int hreal = 0;   // head rows that count (the balanced head pads with copies)
    int tapcap = 0;  // prefill rows kept for the context
    dfq::Ring ring;
    bf16* tap;  // [tapcap][5][DH]
    bf16* tring;  // [TR][5][DH] decode tap rows by position
    int* lpos;    // catch-up start (device)
    bf16* d3tap = nullptr;  // [q35-dfl-ctx] [tapcap][5][DH]: the D3 prompt's last rows, written by the context-parallel workers
    bf16* d3host = nullptr;  // [cp-host] D3 without peer access: the tap rows of both C workers, pinned mapped host memory
    bool d3cap = false;     // [q35-dfl-rev H1] both context-parallel workers capture into the D3 tap buffers (every TP rank the same)
    int* tmap = nullptr;    // [q35-dfl-ctx] [MAPN] multi-prompt batch row -> tap row
    // [q35-dfl-ctx] per slot: its ring (K / V of the NL layers + tags) in pinned host memory. [q35-dfl-rev L2 / L3] with
    // its ctx_pos (tags >= ctx are not trusted on a restore); a buffer stays allocated for the slot (valid: holds a ring)
    struct Store {
        char* h = nullptr;
        int ctx = 0;
        bool valid = false;
    };
    std::map<int, Store> store;
    bool dirty = true;  // [q35-dfl-rev M6] the live ring changed since it was saved to / restored from its slot's store
    // [q35-dfl-rev M6 / L1 / L2] the tap ring (by position, written by every single-sequence step) holds tr_slot's rows of
    // positions [tr_lo, tr_hi) (one unbroken run of its steps); other slots' catch-ups never read it
    int tr_slot = -1, tr_lo = 0, tr_hi = 0;
    int ctx_pos = 0;  // host: positions below it are in the ring (decode)
    float *y, *kvp, *x, *dyn, *proj, *ov, *gu, *work, *logits, *tk, *pairs, *pairs_all, *unary, *hp, *tokg, *conf;
    dfq::Adapt ad{};  // [q4-dfl-adapt] per-step length rule (fixed at load: the choice never depends on timing)
    bf16 *th, *h, *hc, *q, *kb, *vb, *att, *act, *hid, *pc, *sc;
    int *tok, *cand, *cpos, *bpos, *anch;
    size_t bytes = 0;
    std::vector<void*> mem;  // its device allocations (dfl_drop)
};

namespace {
struct DflNoMem {
    size_t bytes;
};
// [q35-dfl-rev M2] a checkpoint that does not match (missing tensor, dtype, shape, layer count): MTP, never a crash
struct DflBad : std::runtime_error {
    using std::runtime_error::runtime_error;
};
std::mutex g_dfl_cb_mu;
bf16* g_dfl_cb[2] = {nullptr, nullptr};
int g_dfl_cb_n = 0;  // [q35-dfl-rev L4] workers holding the codebooks (freed with the last one)
void dfl_cb_unref_locked() {
    if (g_dfl_cb_n > 0 || !g_dfl_cb[0]) return;
    for (int i = 0; i < 2; i++) if (g_dfl_cb[i]) { cudaFreeHost(g_dfl_cb[i]); g_dfl_cb[i] = nullptr; }
}
}  // namespace

void* Worker::dfl_alloc(size_t bytes) {
    void* p = dalloc_try(bytes);
    if (!p) throw DflNoMem{bytes};
    return p;
}

// called from load() (before the expert budget: the drafter is part of the start-up fit). No room: a log line, MTP.
void Worker::dfl_load(const SafeTensors& st) {
#ifndef QE_Q35
    (void)st;
    if (p_.rank == 0) fprintf(stderr, "[flash] FLASH_DFLASH: the DFlash2 drafter exists for Qwen4-35B-A3B builds only: MTP drafts\n");
    return;
#else
    using namespace dfq;
    static_assert(H == DH, "the drafter's taps are the target's x_ rows");
    const W8 hw = dlm_.q ? dlm_ : lm_;
    if (!p_.last() || p_.pp() || !hw.q) {
        if (p_.rank == 0) fprintf(stderr, "[flash] FLASH_DFLASH: no draft head on this layout (pipeline stages / no INT8 draft rows): MTP drafts\n");
        return;
    }
    const size_t a0 = allocs_.size();
    const size_t w0 = wbytes_;
    Dfl* d = new Dfl();
    auto A = &Worker::dfl_alloc;
    // [q35-dfl-rev M2] every check throws DflBad (caught below: allocations freed, MTP); st.get throws for a missing name
    auto need = [](bool ok, const std::string& what) { if (!ok) throw DflBad("dflash: " + what); };
    auto B = [&](const std::string& n) -> const bf16* {
        const TensorInfo& t = st.get(n);
        need(t.dtype == "BF16", n + " dtype " + t.dtype);
        return reinterpret_cast<const bf16*>(t.data);
    };
    auto shape = [&](const std::string& n, long long r, long long c) {
        const TensorInfo& t = st.get(n);
        need(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == c && t.nbytes == (size_t)(r * c * 2),
             n + " shape / size (want BF16 [" + std::to_string(r) + ", " + std::to_string(c) + "])");
    };
    auto bfv = [&](const std::string& n, size_t cnt) {
        need(st.get(n).nbytes == cnt * 2, n + " size");
        bf16* p = (bf16*)dfl_alloc(cnt * 2);
        CUDA_CHECK(cudaMemcpy(p, B(n), cnt * 2, cudaMemcpyHostToDevice));
        return p;
    };
    static const bool w4 = env_int("FLASH_DFLASH_W4", 1) != 0;
    auto dw = [&](int n, int k, const std::vector<Bf16Block>& bl) {
        Dfl::DW r;
        if (!w4) { r.w8 = load_w8(n, k, bl, this, A, st_); return r; }
        std::vector<bf16> h((size_t)n * k, __float2bfloat16(0.f));
        for (auto& b : bl)
            for (int i = 0; i < b.rows; i++) memcpy(&h[(size_t)(b.dr + i) * k + b.dc], b.src + (size_t)i * b.ld, b.cols * 2);
        bf16* dsrc = (bf16*)g_s1.get(dev_, h.size() * 2);
        CUDA_CHECK(cudaMemcpyAsync(dsrc, h.data(), h.size() * 2, cudaMemcpyHostToDevice, st_));
        int32_t* tq = (int32_t*)g_s2.get(dev_, w4_qbytes(n, k));
        bf16* ts = (bf16*)g_s3.get(dev_, w4_sbytes(n, k));
        quantize_w4_rtn(dsrc, n, k, tq, ts, st_);
        r.w4.n = n;
        r.w4.k = k;
        r.w4.q = (const uint4*)dfl_alloc(w4_qbytes(n, k));
        r.w4.s = (const bf16*)dfl_alloc(w4_sbytes(n, k));
        repack_w4(tq, ts, n, k, (uint4*)r.w4.q, (bf16*)r.w4.s, st_);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        r.i4 = true;
        return r;
    };
    bool cb_ref = false;  // (this worker took a codebook reference)
    try {
        {  // [q35-dfl-rev M2] the load scratch at its largest size first, without the fatal CUDA_CHECK of Scratch::get
            const size_t s1 = std::max((size_t)2 * DINTER * DH, (size_t)DH * NT * DH) * 2;
            const size_t s2 = w4_qbytes(2 * DINTER, DH), s3 = std::max(w4_sbytes(2 * DINTER, DH), w4_sbytes(DH, DINTER));
            if (!g_s1.reserve(dev_, s1)) throw DflNoMem{s1};
            if (!g_s2.reserve(dev_, s2)) throw DflNoMem{s2};  // [q35-dfl-rev2 N3] the size that failed
            if (!g_s3.reserve(dev_, s3)) throw DflNoMem{s3};
        }
        shape("fc.weight", DH, NT * DH);
        d->fc = load_w8(DH, NT * DH, {{B("fc.weight"), NT * DH, DH, NT * DH, 0, 0}}, this, A, st_);
        d->hn = bfv("hidden_norm.weight", DH);
        d->norm = bfv("norm.weight", DH);
        shape("candidate_selector.hidden_projection.weight", RANK, DH);
        d->selh = load_w16(RANK, DH, {{B("candidate_selector.hidden_projection.weight"), DH, RANK, DH, 0, 0}}, this, A, st_);
        for (int l = 0; l < NL; l++) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = d->L[l];
            L.in_ln = bfv(p + "input_layernorm.weight", DH);
            L.post_ln = bfv(p + "post_attention_layernorm.weight", DH);
            L.qn = bfv(p + "self_attn.q_norm.weight", DHD);
            L.kn = bfv(p + "self_attn.k_norm.weight", DHD);
            L.acb = bfv(p + "attention_conv.base_kernel", 4 * DH);
            L.mcb = bfv(p + "mlp_conv.base_kernel", 4 * DH);
            shape(p + "attention_conv.kernel_projection.weight", KP, DH);
            shape(p + "mlp_conv.kernel_projection.weight", KP, DH);
            L.akp = dw(KP, DH, {{B(p + "attention_conv.kernel_projection.weight"), DH, KP, DH, 0, 0}});
            L.mkp = dw(KP, DH, {{B(p + "mlp_conv.kernel_projection.weight"), DH, KP, DH, 0, 0}});
            shape(p + "self_attn.q_proj.weight", DNQ * DHD, DH);
            shape(p + "self_attn.k_proj.weight", DNKV * DHD, DH);
            shape(p + "self_attn.v_proj.weight", DNKV * DHD, DH);
            const std::vector<Bf16Block> qb = {{B(p + "self_attn.q_proj.weight"), DH, DNQ * DHD, DH, 0, 0},
                                               {B(p + "self_attn.k_proj.weight"), DH, DNKV * DHD, DH, DNQ * DHD, 0},
                                               {B(p + "self_attn.v_proj.weight"), DH, DNKV * DHD, DH, (DNQ + DNKV) * DHD, 0}};
            L.qkv = dw(QKV, DH, qb);
            if (!L.qkv.i4) {  // view of the k | v rows: whole 16-row tiles from row 2048
                L.kv = L.qkv.w8;
                L.kv.n = KVW;
                L.kv.q = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(L.qkv.w8.q) + w8_qbytes(DNQ * DHD, DH));
                L.kv.s = L.qkv.w8.s + (size_t)DNQ * DHD * (DH / 128);
            } else {
                L.kv = load_w8(KVW, DH, {{B(p + "self_attn.k_proj.weight"), DH, DNKV * DHD, DH, 0, 0},
                                         {B(p + "self_attn.v_proj.weight"), DH, DNKV * DHD, DH, DNKV * DHD, 0}}, this, A, st_);
            }
            shape(p + "self_attn.o_proj.weight", DH, DNQ * DHD);
            L.o = dw(DH, DNQ * DHD, {{B(p + "self_attn.o_proj.weight"), DNQ * DHD, DH, DNQ * DHD, 0, 0}});
            shape(p + "mlp.gate_proj.weight", DINTER, DH);
            shape(p + "mlp.up_proj.weight", DINTER, DH);
            shape(p + "mlp.down_proj.weight", DH, DINTER);
            L.gu = dw(2 * DINTER, DH, {{B(p + "mlp.gate_proj.weight"), DH, DINTER, DH, 0, 0},
                                       {B(p + "mlp.up_proj.weight"), DH, DINTER, DH, DINTER, 0}});
            L.down = dw(DH, DINTER, {{B(p + "mlp.down_proj.weight"), DINTER, DH, DINTER, 0, 0}});
        }
        need(!st.has("layers.5.input_layernorm.weight"), "more than 5 layers");
        {
            std::vector<float> inv(DHD / 2);
            for (int i = 0; i < DHD / 2; i++) inv[i] = (float)(1.0 / std::pow(1e7, (double)(2 * i) / DHD));
            d->inv = (float*)dfl_alloc(inv.size() * 4);
            CUDA_CHECK(cudaMemcpy(d->inv, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice));
        }
        // codebooks: mapped pinned host memory, once per process (read ~57 KB per pass over the bus)
        {
            std::lock_guard<std::mutex> lk(g_dfl_cb_mu);
            const char* nm[2] = {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"};
            for (int i = 0; i < 2; i++) {
                const TensorInfo& t = st.get(nm[i]);
                need(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] >= VOCAB && t.shape[1] == RANK &&
                         t.nbytes == (size_t)t.shape[0] * RANK * 2, std::string(nm[i]) + " shape / size");
            }
            for (int i = 0; i < 2; i++) {
                if (g_dfl_cb[i]) continue;
                const TensorInfo& t = st.get(nm[i]);
                bf16* hp = nullptr;
                if (cudaHostAlloc((void**)&hp, (size_t)VOCAB * RANK * 2, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    (void)cudaGetLastError();
                    throw DflNoMem{0};
                }
                memcpy(hp, t.data, (size_t)VOCAB * RANK * 2);
                g_dfl_cb[i] = hp;
            }
            g_dfl_cb_n++;
            cb_ref = true;
            bf16* dp[2];
            for (int i = 0; i < 2; i++) CUDA_CHECK(cudaHostGetDevicePointer((void**)&dp[i], g_dfl_cb[i], 0));
            d->pred_cb = dp[0];
            d->succ_cb = dp[1];
        }
        d->head = hw;
        static const bool h4 = env_int("FLASH_DFLASH_HEAD4", 0) != 0;
        if (h4 && lm4_.q && ndraft_ > 0) {  // rows permuted: this slice's draft tokens first (map lmap_)
            d->head4 = lm4_;
            d->head4.n = ndraft_;
            d->head.n = ndraft_;
            d->hmap = lmap_;
            d->hreal = ndraft_;
        } else if (dlm_.q) { d->hmap = dmap_; d->hreal = dlm_real_; }
        else { d->head.n = ndraft_; d->hmap = lmap_; d->hreal = ndraft_; }
        {  // FLASH_DFLASH_HEAD=N: only the N most frequent draft tokens (the head's leading rows; all cards together)
            const int hn = env_int("FLASH_DFLASH_HEAD", 0);
            if (hn > 0) {
                const int mine = ((hn + p_.ngpu - 1) / p_.ngpu + 15) / 16 * 16;
                if (mine < d->hreal) { d->hreal = mine; d->head.n = mine; d->head4.n = d->head4.q ? mine : 0; }
            }
        }
        need(d->hreal > 0 && (d->hreal + TKC - 1) / TKC * DTOPK <= 2048, "draft head of " + std::to_string(d->hreal) + " rows");
        d->tapcap = std::max(MAXM, std::min(WIN, env_int("FLASH_DFLASH_PTAP", WIN)));
        auto fb = [&](size_t n) { return (float*)dfl_alloc(n * 4); };
        auto bb = [&](size_t n) { return (bf16*)dfl_alloc(n * 2); };
        d->tap = bb((size_t)d->tapcap * NT * DH);
        d->tring = bb((size_t)TR * NT * DH);
        d->tmap = (int*)dfl_alloc((size_t)MAPN * 4);
        // [q35-dfl-ctx] 2 cards (D3 possible): the D3 tap buffer (optional: none, D3 prompts start with an empty ring)
        // (FLASH_DFLASH_TEST_D3OOM=rank, test only: that rank's allocation fails; dfl_agree then frees the others', review H1)
        if (p_.ngpu == 2 && env_int("FLASH_DFLASH_D3TAP", 1) && env_int("FLASH_DFLASH_TEST_D3OOM", -1) != p_.rank)
            d->d3tap = (bf16*)dalloc_try((size_t)d->tapcap * NT * DH * 2);
        d->lpos = (int*)dfl_alloc(16);
        d->y = fb((size_t)CTXR * DH);
        d->th = bb((size_t)CTXR * DH);
        d->kvp = fb((size_t)CTXR * KVW);
        d->x = fb((size_t)BLK * DH);
        d->dyn = fb((size_t)BLK * KP);
        d->proj = fb((size_t)BLK * QKV);
        d->ov = fb((size_t)BLK * DH);
        d->gu = fb((size_t)BLK * 2 * DINTER);
        d->work = fb((size_t)(SPLITS + 1) * DNQ * BLK * APART);
        d->logits = fb((size_t)ND * d->head.n);
        const int nc = (d->hreal + TKC - 1) / TKC;
        d->tk = fb((size_t)ND * nc * DTOPK * 2);
        d->pairs = fb((size_t)ND * DTOPK * 2);
        d->pairs_all = fb((size_t)p_.ngpu * ND * DTOPK * 2);
        d->unary = fb((size_t)ND * DTOPK);
        d->hp = fb((size_t)ND * RANK);
        d->tokg = fb((size_t)p_.ngpu * (BLK + 1));
        d->conf = fb(ND);
        d->h = bb((size_t)BLK * DH);
        d->hc = bb((size_t)BLK * DH);
        d->q = bb((size_t)BLK * DNQ * DHD);
        d->kb = bb((size_t)BLK * DNKV * DHD);
        d->vb = bb((size_t)BLK * DNKV * DHD);
        d->att = bb((size_t)BLK * DNQ * DHD);
        d->act = bb((size_t)BLK * DINTER);
        d->hid = bb((size_t)BLK * DH);
        d->pc = bb((size_t)(1 + ND * DTOPK) * RANK);
        d->sc = bb((size_t)ND * DTOPK * RANK);
        d->tok = (int*)dfl_alloc((BLK + 1) * 4);  // (word BLK: [q4-dfl-adapt] the step length)
        d->cand = (int*)dfl_alloc(ND * DTOPK * 4);
        d->cpos = (int*)dfl_alloc(16);
        d->bpos = (int*)dfl_alloc(16);
        d->anch = (int*)dfl_alloc(16);
        const size_t kvb = (size_t)RING * DNKV * DHD * 2;
        for (int l = 0; l < NL; l++) d->ring.k[l] = bb(kvb / 2), d->ring.v[l] = bb(kvb / 2);
        d->ring.tag = (int*)dfl_alloc(RING * 4);
        CUDA_CHECK(cudaMemset(d->ring.tag, 0xff, RING * 4));
        if (env_int("FLASH_DFLASH_TEST_OOM", -1) == p_.rank) throw DflNoMem{1};  // test only
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {  // out of memory (DflNoMem), a checkpoint that does not match (DflBad, st.get): free, MTP
        std::string why;
        try { throw; }
        catch (const DflNoMem& e) {
            char b[160];
            snprintf(b, sizeof b, "does not fit (%.1f MB more requested after %.2f GB)", e.bytes / 1048576.0, (wbytes_ - w0) / 1e9);
            why = b;
        } catch (const std::exception& e) { why = std::string("checkpoint not usable (") + e.what() + ")"; }
        (void)cudaGetLastError();
        CUDA_CHECK(cudaDeviceSynchronize());
        for (size_t i = a0; i < allocs_.size(); i++) cudaFree(allocs_[i].first);
        allocs_.resize(a0);
        fprintf(stderr, "[flash] WARNING: GPU%d: DFlash2 drafter %s: MTP drafts only\n", dev_, why.c_str());
        wbytes_ = w0;
        delete d;
        std::lock_guard<std::mutex> lk(g_dfl_cb_mu);
        if (cb_ref) g_dfl_cb_n--;
        dfl_cb_unref_locked();
        return;
    }
    d->bytes = wbytes_ - w0;
    for (size_t i = a0; i < allocs_.size(); i++) d->mem.push_back(allocs_[i].first);
    dfl_ = d;
    dfl_adapt_setup();
    // (lookup steps beside the drafter: FLASH_LK_DFL, default on; alloc_state sets lk_dfl_)
    if (p_.rank == 0)
        fprintf(stderr, "[flash] DFlash2 drafter: %.2f GB per card (%s weights, ring %d rows, %d prefill tap rows), codebooks %.2f GB "
                "pinned host, block %d (%s%d drafts per step; FLASH_DFLASH_B%s), draft head %d rows\n", d->bytes / 1e9, w4 ? "INT4" : "INT8", RING, d->tapcap,
                2.0 * VOCAB * RANK * 2 / 1e9, dfl_b_, d->ad.on ? "0.." : "", dfl_b_ - 1,
                d->ad.on ? ", length per step from the drafter's confidence, FLASH_DFLASH_ADAPT=0: fixed" : "", d->hreal);
#endif
}

#ifdef QE_Q35
// [q4-dfl-adapt] FLASH_DFLASH_ADAPT (default 1): the block picks each step's draft count 0..FLASH_DFLASH_B - 1 (default
// block 8); 0: every step verifies FLASH_DFLASH_B - 1 drafts (default block 6, the 2.2.0 behaviour). The cost table is
// fixed per card count (measured step times by verified drafts; FLASH_DFLASH_COSTS=c0,..,c7 overrides), so greedy
// output never depends on timing. Calibration: acceptance by confidence bin per draft position (measured, see
//); FLASH_DFLASH_CAL=identity: q = p.
void Worker::dfl_adapt_setup() {
    using namespace dfq;
    Adapt& a = dfl_->ad;
    a.on = env_int("FLASH_DFLASH_ADAPT", 1) != 0;
    dfl_b_ = std::max(2, std::min(BLK, env_int("FLASH_DFLASH_B", a.on ? BLK : 6)));
    a.kmax = dfl_b_ - 1;
    a.kfix = env_int("FLASH_DFLASH_KFIX", -1);  // test: every step verifies this many (cost table measurements)
    // GPU step time (ms) by verified drafts 0..7, A-KF, short context, 2026-12-12 ( 'Cost table': 1 card
    // mean of short code and narrative, TP2 short code); MTP k=2 steps 6.63 / 4.97 ms ([q4-dfl1c] MTP-only runs)
    static const float c1[BLK] = {5.82f, 6.36f, 6.80f, 7.19f, 7.71f, 8.22f, 8.63f, 9.02f};
    static const float c2[BLK] = {4.62f, 4.95f, 5.26f, 5.51f, 5.86f, 6.19f, 6.51f, 6.78f};
    for (int k = 0; k < BLK; k++) a.cost[k] = (p_.ngpu > 1 ? c2 : c1)[k];
    dfl_tm_ = env_double("FLASH_DFLASH_MTPCOST", p_.ngpu > 1 ? 4.97 : 6.63);
    if (const char* s = env_str("FLASH_DFLASH_COSTS")) {
        std::vector<float> v;
        for (char* e = nullptr; *s; s = *e ? e + 1 : e) {
            v.push_back(strtof(s, &e));
            if (e == s || (*e && *e != ',') || !std::isfinite(v.back())) { v.clear(); break; }  // (review N2)
        }
        if (v.size() == (size_t)BLK && *std::min_element(v.begin(), v.end()) > 0) std::copy(v.begin(), v.end(), a.cost);
        else if (p_.rank == 0) fprintf(stderr, "[flash] FLASH_DFLASH_COSTS: want %d comma-separated positive ms values, ignored\n", BLK);
    }
    // acceptance of draft j + 1 (drafts before it accepted) at confidence i / 10, measured with 7 drafts every step on
    // the [q4-dfl1c] training prompts (code EN / PL, club code, math, 3 English prose, Polish prose, 27.7K agent;
    // 2,601 steps; bins under 40 samples pooled over positions, made monotone): 'Calibration'
    static const float cal[ND][CB + 1] = {
        {0.050f, 0.062f, 0.098f, 0.188f, 0.290f, 0.353f, 0.445f, 0.535f, 0.625f, 0.804f, 0.919f},
        {0.050f, 0.060f, 0.096f, 0.185f, 0.252f, 0.324f, 0.434f, 0.532f, 0.643f, 0.816f, 0.935f},
        {0.050f, 0.060f, 0.069f, 0.075f, 0.202f, 0.367f, 0.440f, 0.497f, 0.641f, 0.853f, 0.950f},
        {0.050f, 0.060f, 0.088f, 0.162f, 0.256f, 0.320f, 0.422f, 0.539f, 0.665f, 0.842f, 0.936f},
        {0.050f, 0.060f, 0.088f, 0.166f, 0.260f, 0.339f, 0.441f, 0.539f, 0.641f, 0.827f, 0.953f},
        {0.050f, 0.060f, 0.088f, 0.166f, 0.260f, 0.339f, 0.441f, 0.539f, 0.641f, 0.826f, 0.950f},
        {0.050f, 0.060f, 0.088f, 0.166f, 0.260f, 0.339f, 0.441f, 0.539f, 0.641f, 0.828f, 0.954f}};
    const bool ident = env_str("FLASH_DFLASH_CAL") && !strcmp(env_str("FLASH_DFLASH_CAL"), "identity");
    for (int j = 0; j < ND; j++)
        for (int i = 0; i <= CB; i++) a.cal[j][i] = ident ? (float)i / CB : cal[j][i];
}
#endif

void Worker::dfl_tap(int li, int mc, int off, int n) {
    if ((!dfl_ && !cpt_cap_) || mc <= 0) return;
    int j = -1;
    for (int i = 0; i < dfq::NT; i++) if (dfq::TAPL[i] == li) j = i;
    if (j < 0) return;
    if (!dfl_) {  // [q35-dfl-ctx] a context-parallel worker: rows of the prompt's last positions to the TP ranks
        dfq::k_tap_rel<<<mc, 256, 0, st_>>>(x_, off, cpt_rel_d_, cpt_cap_, j, cpt_dst_[0], cpt_dst_[1]);
        KCHK("dfl tap rel");
        return;
    }
    if (pf_ && pfm_) {  // [q35-dfl-ctx] a multi-prompt batch: the rows dfl_multi_plan mapped
        dfq::k_tap_map<<<mc, 256, 0, st_>>>(x_, off, dfl_->tmap, dfq::MAPN, dfl_->tapcap, j, dfl_->tap);
        KCHK("dfl tap map");
        return;
    }
    if (!pf_) {  // decode verify rows: by position into the tap ring (the step's ring pass or a later catch-up reads them)
        dfq::k_tap_pos<<<mc, 256, 0, st_>>>(x_, curpos_, j, dfl_->tring);
        KCHK("dfl tap pos");
        return;
    }
    const int base = std::max(0, n - dfl_->tapcap);
    if (off + mc <= base) return;
    dfq::k_tap<<<mc, 256, 0, st_>>>(x_, mc, off, base, dfl_->tapcap, j, dfl_->tap);
    KCHK("dfl tap");
}

void Worker::dfl_ctx(int rows, const int* pos, int row0) {
    using namespace dfq;
    Dfl& d = *dfl_;
    const bf16* src = ctx_src_ ? ctx_src_ : d.tap;
    d.dirty = true;  // (graph replays of dfl_next: spec_launch sets it)
    for (int r = 0; r < rows; r += CTXR) {
        const int mb = std::min(CTXR, rows - r);
        gemv_w8_rows(d.fc, src + (size_t)r * NT * DH, NT * DH, d.y, DH, mb, st_);
        k_rms<<<mb, RMS_T, 0, st_>>>(d.y, DH, d.hn, d.th);
        for (int l = 0; l < NL; l++) {
            gemv_w8_rows(d.L[l].kv, d.th, DH, d.kvp, KVW, mb, st_);
            k_kv_ctx<<<dim3(mb, 2 * DNKV), 128, 0, st_>>>(d.kvp, d.L[l].kn, d.inv, pos, row0 + r, d.ring, l, l == NL - 1);
        }
    }
    KCHK("dfl ctx");
}

void Worker::dfl_block(const int* anchor, const int* acc, const int* pos, int* em) {
    using namespace dfq;
    auto dgemv = [](const Dfl::DW& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
        if (w.i4) gemv_w4(w.w4, x, ldx, y, ldy, m, st);
        else gemv_w8(w.w8, x, ldx, y, ldy, m, st);
    };
    Dfl& d = *dfl_;
    cudaStream_t st = st_;
    k_set_tok<<<1, 32, 0, st>>>(d.tok, anchor, acc);
    k_emb_block<<<BLK, 256, 0, st>>>(embed_, d.tok, d.x);
    for (int l = 0; l < NL; l++) {
        auto& L = d.L[l];
        k_rms<<<BLK, RMS_T, 0, st>>>(d.x, DH, L.in_ln, d.h);
        dgemv(L.akp, d.h, DH, d.dyn, KP, BLK, st);
        k_conv<<<dim3(BLK, DH / 256), 256, 0, st>>>(nullptr, d.h, d.dyn, 0, L.acb, d.hc, nullptr);
        dgemv(L.qkv, d.hc, DH, d.proj, QKV, BLK, st);
        k_qkv_block<<<dim3(BLK, DNQ + 2 * DNKV), 128, 0, st>>>(d.proj, L.qn, L.kn, d.inv, pos, d.q, d.kb, d.vb);
        static const bool amma = env_int("FLASH_DFLASH_ATTN_MMA", 1) != 0;
        if (amma) k_attn_mma<<<dim3(DNKV, SPLITS + 1, QPK / AMQ), 256, AM_SMEM, st>>>(d.q, d.kb, d.vb, d.ring, l, pos, d.work);
        else k_attn<<<dim3(DNKV, SPLITS + 1, QPK), 256, 0, st>>>(d.q, d.kb, d.vb, d.ring, l, pos, d.work);
        k_attn_combine<<<dim3(DNQ, BLK), 128, 0, st>>>(d.work, d.att);
        dgemv(L.o, d.att, DNQ * DHD, d.ov, DH, BLK, st);
        k_conv<<<dim3(BLK, DH / 256), 256, 0, st>>>(d.ov, nullptr, d.dyn, 1, L.acb + 2 * DH, nullptr, d.x);
        k_rms<<<BLK, RMS_T, 0, st>>>(d.x, DH, L.post_ln, d.h);
        dgemv(L.mkp, d.h, DH, d.dyn, KP, BLK, st);
        k_conv<<<dim3(BLK, DH / 256), 256, 0, st>>>(nullptr, d.h, d.dyn, 0, L.mcb, d.hc, nullptr);
        dgemv(L.gu, d.hc, DH, d.gu, 2 * DINTER, BLK, st);
        k_silu_mul<<<dim3(DINTER / 256, BLK), 256, 0, st>>>(d.gu, d.act);
        dgemv(L.down, d.act, DINTER, d.ov, DH, BLK, st);
        k_conv<<<dim3(BLK, DH / 256), 256, 0, st>>>(d.ov, nullptr, d.dyn, 1, L.mcb + 2 * DH, nullptr, d.x);
    }
    KCHK("dfl layers");
    k_rms<<<ND, RMS_T, 0, st>>>(d.x + DH, DH, d.norm, d.hid);  // rows 1..7
    if (d.head4.q) gemv_w4(d.head4, d.hid, DH, d.logits, d.head.n, ND, st);
    else gemv_w8(d.head, d.hid, DH, d.logits, d.head.n, ND, st);
    const int nc = (d.hreal + TKC - 1) / TKC;
    k_topk_chunk<<<dim3(ND, nc), 256, 0, st>>>(d.logits, d.head.n, d.hreal, d.hmap, d.tk);
    if (nc * DTOPK <= 256) k_topk_merge<1><<<ND, 256, 0, st>>>(d.tk, nc, nc, 1, d.pairs, nullptr, nullptr);
    else if (nc * DTOPK <= 1024) k_topk_merge<4><<<ND, 256, 0, st>>>(d.tk, nc, nc, 1, d.pairs, nullptr, nullptr);
    else k_topk_merge<8><<<ND, 256, 0, st>>>(d.tk, nc, nc, 1, d.pairs, nullptr, nullptr);
    const float* g = d.pairs;
    if (p_.ngpu > 1) {
        allgather_small(d.pairs, ND * DTOPK * 2, d.pairs_all, comm_, p_.rank, ctr_, st);
        g = d.pairs_all;
    }
    k_topk_merge<1><<<ND, 256, 0, st>>>(g, p_.ngpu, 1, ND, nullptr, d.unary, d.cand);
    gemv_w16(d.selh, d.hid, DH, d.hp, RANK, ND, st);
    k_cb_fetch<<<1 + 2 * ND * DTOPK, 32, 0, st>>>(d.pred_cb, d.succ_cb, d.tok, d.cand, ND * DTOPK, d.pc, d.sc, VOCAB);
    k_select<<<1, 256, 0, st>>>(d.unary, d.cand, d.hp, d.pc, d.sc, ND, d.tok, VOCAB, d.conf, d.ad);
    if (p_.ngpu > 1) {  // every card verifies rank 0's drafts ([q4-dfl-adapt] and takes its step length)
        // ([q4-dfl-adapt] review L6: the length word only when it is used, so FLASH_DFLASH_ADAPT=0 runs the 2.2.0 kernels)
        const int nw = d.ad.on || d.ad.kfix >= 0 ? BLK + 1 : BLK;
        allgather_small(reinterpret_cast<const float*>(d.tok), nw, d.tokg, comm_, p_.rank, ctr_, st);
        k_take_row0<<<1, 32, 0, st>>>(d.tokg, nw, d.tok);
    }
    static const bool cdump = env_str("FLASH_DFLASH_CALDUMP") != nullptr;
    if (em && (d.ad.on || d.ad.kfix >= 0 || cdump)) k_dfl_emit<<<1, 32, 0, st>>>(d.tok, d.conf, em);
    KCHK("dfl block");
}

void Worker::dfl_reset(int from) {
    if (!dfl_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    dfq::k_ring_inval<<<(dfq::RING + 255) / 256, 256, 0, st_>>>(dfl_->ring, std::max(0, from));
    KCHK("dfl reset");
    dfl_->dirty = true;
}

void Worker::dfl_prefill_end(int pos, int n) {
    if (!dfl_ || n <= 0) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    // a new prompt (position 0) or another slot's: nothing of the ring belongs to it; else rows from pos on are rewritten
    // ([q35-dfl-ctx] another slot's ring waits in its store; this slot's comes back; [q35-dfl-rev M6] not when this batch
    // rewrites the whole window: a chunked prompt beside a decode then costs no restore per chunk)
    // ([q35-dfl-rev2 L2] keep=0 only when the batch covers the attention window: with FLASH_DFLASH_PTAP < WIN the
    // rows below pos inside the window stay)
    dfl_bind(cur_slot_, n >= dfq::WIN ? 0 : pos);
    if (dfl_->tr_slot == cur_slot_) dfl_->tr_slot = -1;  // (its tap-ring rows below pos + n: of the old history)
    dfl_->ctx_pos = pos + n;
    if (pos == 0) dfl_sel_.erase(cur_slot_);  // a new conversation: the drafter choice starts over
    const int rows = std::min(n, dfl_->tapcap);
    const int p0 = pos + n - rows;
    CUDA_CHECK(cudaMemcpyAsync(dfl_->cpos, &p0, 4, cudaMemcpyHostToDevice, st_));
    dfl_ctx(rows, dfl_->cpos, 0);
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::dfl_first(int tok, int pos, int* drafts) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int hv[2] = {tok, pos};
    CUDA_CHECK(cudaMemcpyAsync(dfl_->anch, &hv[0], 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(dfl_->bpos, &hv[1], 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    dfl_block(dfl_->anch, nullptr, dfl_->bpos);
    int t[dfq::BLK + 1];
    CUDA_CHECK(cudaMemcpyAsync(t, dfl_->tok, dfq::BLK * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (int i = 0; i < dfl_b_ - 1; i++) drafts[i] = t[1 + i];
    if (const char* fn = env_str("FLASH_DFLASH_DUMP"); fn && p_.rank == 0 && pos <= dfl_->tapcap) {
        // debug: the prompt's tap rows (bf16 [pos][5][2048]), the block's hidden rows 1..7 (bf16 [7][2048]), its tokens
        std::vector<uint16_t> tp((size_t)pos * dfq::NT * dfq::DH), hd((size_t)dfq::ND * dfq::DH);
        CUDA_CHECK(cudaMemcpy(tp.data(), dfl_->tap, tp.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hd.data(), dfl_->hid, hd.size() * 2, cudaMemcpyDeviceToHost));
        if (FILE* f = fopen(fn, "wb")) {
            const int hdr[3] = {pos, tok, dfq::BLK};
            fwrite(hdr, 4, 3, f);
            fwrite(t, 4, dfq::BLK, f);
            fwrite(hd.data(), 2, hd.size(), f);
            fwrite(tp.data(), 2, tp.size(), f);
            fclose(f);
        }
    }
}

double Worker::dfl_bench(int iters, double* ctx_ms) {
    using namespace dfq;
    CUDA_CHECK(cudaSetDevice(dev_));
    std::vector<int> tags(RING);  // (restored after: the bench runs after the prompt's prefill)
    CUDA_CHECK(cudaMemcpy(tags.data(), dfl_->ring.tag, RING * 4, cudaMemcpyDeviceToHost));
    k_ring_fill_test<<<(RING + 255) / 256, 256, 0, st_>>>(dfl_->ring);
    const int hv[3] = {1000, RING - 1, RING - 1 - BLK};
    CUDA_CHECK(cudaMemcpy(dfl_->anch, &hv[0], 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dfl_->bpos, &hv[1], 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dfl_->cpos, &hv[2], 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto timed = [&](const std::function<void()>& fn) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        comm_begin_unit(ctr_, st_);
        fn();
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        for (int i = 0; i < 5; i++) CUDA_CHECK(cudaGraphLaunch(ge, st_));
        CUDA_CHECK(cudaEventRecord(a, st_));
        for (int i = 0; i < iters; i++) CUDA_CHECK(cudaGraphLaunch(ge, st_));
        CUDA_CHECK(cudaEventRecord(b, st_));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return (double)ms / iters;
    };
    const double blk = timed([&] { dfl_block(dfl_->anch, nullptr, dfl_->bpos); });
    if (ctx_ms) *ctx_ms = timed([&] { dfl_ctx(BLK, dfl_->cpos, 0); });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaMemcpy(dfl_->ring.tag, tags.data(), RING * 4, cudaMemcpyHostToDevice));
    return blk;
}

// a single-sequence spec step after k_accept: ring rows of the step's kv + 1 verify rows (k_accept left their first
// position in mposd_; rows past the accepted ones get positions >= the anchor's, hidden until rewritten), the block
// anchored at the emitted token (posd_[0]), then the next verify rows [emitted token, kd drafts]
void Worker::dfl_next(int kv, int kd) {
    dfq::k_tap_gather<<<kv + 1, 256, 0, st_>>>(dfl_->tring, mposd_, dfl_->tap);
    dfl_ctx(kv + 1, mposd_, 0);
    dfl_block(otok_, acc_, posd_, em_);
    k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dfl_->tok + 1, kd, em_);
    KCHK("dfl next");
}

// MTP layer K / V (+ indexer keys) of the m verify rows at positions *mposd_ + i: row i = (trunk row i, emitted token
// i), as the MTP fill writes them; nothing else of the MTP block (no draft). Rows past the accepted ones are rewritten
// by later steps. FLASH_DFLASH_MTPKV=0: off (the MTP cache then misses the rows of DFlash steps)
void Worker::dfl_mtpkv(int m) {
    static const bool on = env_int("FLASH_DFLASH_MTPKV", 1) != 0;
    if (!on || !has_mtp_ || !Rsave_) return;
    curpos_ = mposd_;
    k_mtp_prep<<<dim3(m, HC + 1), 256, 0, st_>>>(embed_, otok_, Rsave_, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
    gemv_w8_rows(mtp_fce_, mtp_en_, H, mtp_fe_, H, m, st_);
    for (int r0 = 0; r0 < m * HC; r0 += kMaxBatchRows)
        gemv_w8(mtp_fch_, mtp_hn_ + (size_t)r0 * H, H, mtp_fh_ + (size_t)r0 * H, H, std::min(kMaxBatchRows, m * HC - r0), st_);
    k_mtp_comb<<<m, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rm_);
    float* Rt = R_;
    float* Rt2 = R2_;
    R_ = Rm_;
    R2_ = Rm2_;
    hc_read(mtp_.hca, m, true);
    qsa_kv(mtp_, m);
    ypend_ = false;
    R_ = Rt;
    R2_ = Rt2;
    curpos_ = posd_;
    KCHK("dfl mtp kv");
}

// the drafter of the next single-sequence step (host side, before its launch)
int Worker::dfl_pick() {
    static const int mode_env = env_int("FLASH_DFLASH_MODE", -1);  // test: 1 always DFlash2, 0 always MTP
    if (mode_env == 2) return dfl_steps_[0] + dfl_steps_[1] < 30 ? 1 : 0;  // test: 30 DFlash2 steps, then MTP
    if (mode_env >= 0) return mode_env;
    // (review L9: no entry made here; none: a conversation starts on MTP, [q4-dfl-adapt] on DFlash2 with the adaptive length)
    const auto it = dfl_sel_.find(cur_slot_);
    return it == dfl_sel_.end() ? (dfl_->ad.on ? 1 : 0) : it->second.mode;
}

// [q4-dfl-adapt] the picker with the adaptive length: both modes judged in tokens per unit of step cost (DFlash2: the
// cost table at the verified count, MTP: dfl_tm_), all from counts and fixed tables (every rank picks the same). DFlash2
// leaves when its rate EMA < lo x the MTP rate (this conversation's MTP tokens per step once seen, else a prior of 2.0);
// MTP goes back on a short try every nexp MTP steps (doubled after each failed try, up to kExploreMax), or at once when
// the MTP rate rose 1.3x above the one it was left at.
void Worker::dfl_account_rate(DflSel& s, int md, int n) {
    static const double a = env_double("FLASH_DFLASH_EMA", 0.1), ad = env_double("FLASH_DFLASH_EMA_D", 0.04);
    static const double lo = env_double("FLASH_DFLASH_RLO", 0.9), mprior = env_double("FLASH_DFLASH_MTP_PRIOR", 2.0);
    // (review L2: own names; the old picker's FLASH_DFLASH_LO / _EXPLORE / _EXPLORE_MAX keep their meaning with ADAPT=0)
    static const int kDwell = env_int("FLASH_DFLASH_DWELL", 12), kShort = env_int("FLASH_DFLASH_DWELL0", 6),
                     kDwellM = env_int("FLASH_DFLASH_DWELLM", 8), kExplore = env_int("FLASH_DFLASH_REXPLORE", 48),
                     kExploreMax = env_int("FLASH_DFLASH_REXPLORE_MAX", 384);
    const double ae = std::max(md == 1 ? ad : a, 1.0 / (s.have[md] + 1));
    // MTP step cost at the session's chain length (review L3): the measured k=2 step, plus the verify rows' difference
    // from the cost table and ~0.32 ms per extra chain pass ([q35-dflash] MTP chain cost, 1 card)
    const int mk = std::min(7, std::max(1, dfl_mtpk_));
    const double tm = std::max(1.0, dfl_tm_ + (dfl_->ad.cost[mk] - dfl_->ad.cost[2]) + 0.32 * (mk - 2));
    const double cst = md == 1 ? dfl_->ad.cost[std::min(7, std::max(0, dfl_lkv_))] : tm;
    s.tok[md] = (1 - ae) * s.tok[md] + ae * n;
    s.cst[md] = (1 - ae) * s.cst[md] + ae * cst;
    s.have[md]++;
    s.run++;
    const int dwell = s.mode == 1 ? (s.tryx ? kShort : kDwell) : kDwellM;
    if (md != s.mode || s.run < dwell) return;
    const double mt = s.mq > 0 ? s.mq : mprior;  // MTP tokens per step of this conversation (last MTP period) or the prior
    bool sw;
    if (s.mode == 1) {
        const double rd = s.tok[1] / s.cst[1], rm = mt / tm;
        sw = rd < lo * rm;
        if (s.tryx) {
            s.nexp = sw ? std::min(2 * (s.nexp > 0 ? s.nexp : kExplore), kExploreMax) : 0;
            if (!sw) s.tryx = false;
        }
    } else {
        s.mq = s.tok[0];
        const int ex = s.nexp > 0 ? s.nexp : kExplore;
        s.tryx = s.run >= ex || (s.mq0 > 0 && s.tok[0] > 1.3 * s.mq0);
        sw = s.tryx;
    }
    static const bool lg = env_int("FLASH_DFLASH_LOG", 0) != 0;
    if (sw) {
        if (lg && p_.rank == 0)
            fprintf(stderr, "[dflash] slot %d pos %d: %s -> %s%s (rate DFlash2 %.3f MTP %.3f tok/ms, tok/step %.2f / %.2f)\n", cur_slot_, spos_,
                    s.mode ? "DFlash2" : "MTP", s.mode ? "MTP" : "DFlash2", s.tryx ? " (try)" : "",
                    s.have[1] ? s.tok[1] / s.cst[1] : 0.0, mt / tm, s.tok[1], mt);
        if (s.mode == 1) s.tryx = false;
        else s.mq0 = s.tok[0];
        s.mode ^= 1;
        s.run = 0;
        s.have[s.mode] = 0;
    }
}

// MTP k=2 tokens per step on the same text as a function of DFlash2 b6 tokens per step (fixed-text runs, 1 card,
// 2026-12-05: 3 prose prompts, the 800-word essay, a Polish code task, code, math)
static double dfl_mtp_of(double d) {
    static const double D[] = {1.0, 1.96, 2.17, 2.20, 2.56, 3.27, 3.95, 4.17, 7.0};
    static const double M[] = {1.0, 1.82, 1.91, 1.96, 2.13, 2.48, 2.56, 2.58, 2.9};
    if (d <= D[0]) return M[0];
    for (int i = 1; i < 9; i++)
        if (d <= D[i]) return M[i - 1] + (M[i] - M[i - 1]) * (d - D[i - 1]) / (D[i] - D[i - 1]);
    return M[8];
}
// the DFlash2 tokens per step at which both modes give the same tokens per ms: d = c * mtp_of(d), c = the step cost ratio
static double dfl_breakeven(double c) {
    double lo = 1.0, hi = 7.0;
    for (int i = 0; i < 40; i++) {
        const double m = 0.5 * (lo + hi);
        (m < c * dfl_mtp_of(m) ? lo : hi) = m;
    }
    return 0.5 * (lo + hi);
}

// a finished step emitted n tokens: a sample of its mode when it and the drafts it verified came from the same mode
// (EMAs of tokens and GPU ms per step). No probes: the running mode's tokens per step against the break-even of the
// measured step cost ratio, the other mode's tokens per step predicted from the fixed-text pairs (dfl_mtp_of). DFlash2
// below 0.97 x break-even -> MTP; MTP above 1.03 x the MTP value at break-even -> DFlash2; at least kDwell samples
// of the new mode before the next decision
void Worker::dfl_account(int n) {
    const auto lm = dfl_launch_.front();
    dfl_launch_.pop_front();
    const auto ins = dfl_sel_.try_emplace(cur_slot_);
    DflSel& s = ins.first->second;
    if (ins.second && dfl_->ad.on) s.mode = 1;  // [q4-dfl-adapt] (as dfl_pick: a conversation starts on DFlash2)
    static const int kDwell = env_int("FLASH_DFLASH_DWELL", 12);
    // [q35-dfl-samp] DFlash2's tokens per step: a slower EMA (a 10-step EMA dips below break-even in one comment section
    // of a code reply); both EMAs start as running means (weight max(a, 1 / samples))
    static const double a = env_double("FLASH_DFLASH_EMA", 0.1), ad = env_double("FLASH_DFLASH_EMA_D", 0.04);
    static const double lo = env_double("FLASH_DFLASH_LO", 0.97), hi = env_double("FLASH_DFLASH_HI", 1.03);
    if (lk_dfl_) {  // [q4-lk-dfl-adapt] back-off after a failed lookup step (counts only: the same on every rank)
        auto& st = lkad_[cur_slot_];
        lkb::LkAdapt la{st.first, st.second};
        // (only past the history threshold: at short history a failed step is an edit point inside a copy, and the next
        // copy run should still be taken; replay of the edit set: back-off at every length -6 points)
        const bool longh = lk_dfl_ctx_ > 0 && spos_ > lk_dfl_ctx_;
        lkb::lk_after_step(la, lm.second == kLkStep, dfl_lkv_, n, longh ? lk_dfl_off_ : 0, lk_dfl_offmax_);
        st = {la.off, la.miss};
    }
    if (lm.second == kLkStep) {  // [q4-lk-dfl] a lookup step: no drafter statistics or rate sample; the next step's drafts
        dfl_lksteps_++;
        dfl_lktoks_ += n;
        if (lm.first == 1 && (dfl_->ad.on || dfl_->ad.kfix >= 0)) dfl_kv_ = std::min(dfl_b_ - 1, std::max(0, em_h_[EM_DFLK]));
        if (lm.first == 1) for (int j = 0; j < 7; j++) memcpy(&dfl_pc_[j], &em_h_[EM_DFLK + 1 + j], 4);
        if (lm.first == 1 && dfl_slot_ == cur_slot_) dfl_->ctx_pos = spos_;
        return;
    }
    dfl_steps_[lm.first]++;
    dfl_toks_[lm.first] += n;
    if (lm.first == 1) {  // [q4-dfl-adapt] the next step verifies the count the block picked (rank 0's on every rank)
        dfl_kvh_[std::min(7, std::max(0, dfl_lkv_))]++;
        static const char* cdf = env_str("FLASH_DFLASH_CALDUMP");  // per DFlash2 step verifying DFlash2 drafts: kv a p1..p7
        if (cdf && p_.rank == 0 && lm.second == 1) {
            static FILE* cf = fopen(cdf, "a");
            if (cf) {
                fprintf(cf, "%d %d", dfl_lkv_, n - 1);
                for (int j = 0; j < 7; j++) fprintf(cf, " %.4f", dfl_pc_[j]);
                fprintf(cf, "\n");
                fflush(cf);  // (review N3: debug file, written per step, never closed)
            }
        }
        for (int j = 0; j < 7; j++) memcpy(&dfl_pc_[j], &em_h_[EM_DFLK + 1 + j], 4);
        if (dfl_->ad.on || dfl_->ad.kfix >= 0) dfl_kv_ = std::min(dfl_b_ - 1, std::max(0, em_h_[EM_DFLK]));
    }
    // (its ring pass covered the accepted rows; review L9: the live ring is this slot's, spec_launch bound it)
    if (lm.first == 1 && dfl_slot_ == cur_slot_) dfl_->ctx_pos = spos_;
    if (lm.first != lm.second) return;
    const int md = lm.first;
    if (dfl_->ad.on) { dfl_account_rate(s, md, n); return; }
    // (no GPU-time EMA: per-rank times made TP ranks pick different drafters, 48dad985e; f1_f8_review N4 removed the
    // EMA that stayed behind unread)
    const double ae = std::max(md == 1 ? ad : a, 1.0 / (s.have[md] + 1));
    s.tok[md] = (1 - ae) * s.tok[md] + ae * n;
    s.have[md]++;
    s.run++;
    if (md == 1) { s.psum += n; s.pn++; }
    static const int kShort = env_int("FLASH_DFLASH_DWELL0", 6), kFirstTry = env_int("FLASH_DFLASH_FIRSTTRY", 24),
                     kExplore = env_int("FLASH_DFLASH_EXPLORE", 96), kDwellM = env_int("FLASH_DFLASH_DWELLM", 8),
                     kExploreMax = env_int("FLASH_DFLASH_EXPLORE_MAX", 1536);
    const int dwell = s.mode == 1 ? (s.tryx ? kShort : kDwell) : kDwellM;
    if (md != s.mode || s.run < dwell) return;
    // (every rank must pick the same mode: the decision uses only the emitted counts, identical on all ranks, and a
    // fixed step cost ratio, measured 2026-12-05: 1 card 7.9 / 6.47 ms, TP2 6.16 / 4.93 ms; per-rank GPU times differ)
    const double c = p_.ngpu > 1 ? 1.25 : 1.22;
    const double be = dfl_breakeven(c);
    bool sw;
    if (s.mode == 1) {
        sw = s.tok[1] < lo * be;
        if (s.tryx) {  // [q35-dfl-samp] a failed re-try doubles the MTP steps before the next one; a kept one resets them
            s.nexp = sw ? std::min(2 * (s.nexp > 0 ? s.nexp : kExplore), kExploreMax) : 0;
            if (!sw) s.tryx = false;
        }
        if (sw && s.have[0]) {  // this conversation's DFlash2 / MTP tokens-per-step ratio, against the MTP EMA before
            // [q35-dfl-samp] the DFlash2 period's mean, not its EMA at the dip that ends it (a ratio taken at the dip
            // kept MTP for the rest of a code reply whose period averaged ~3.8 tok/step)
            const double qd = (s.pn ? s.psum / s.pn : s.tok[1]) / s.tok[0];
            s.q = s.q < 0 ? qd : 0.5 * s.q + 0.5 * qd;
            s.mq = s.tok[0];
        }
    } else {
        // predicted DFlash2 tokens per step: this conversation's ratio once seen (other languages sit far below the
        // fixed-text pairs: Polish prose 1.5 vs MTP 2.0), else the pairs
        const double pd = s.q > 0 ? s.q * s.tok[0] : -1.0;
        const bool pred = pd > 0 ? pd > hi * be : s.tok[0] > hi * dfl_mtp_of(be);
        // exploratory try (short): no ratio seen yet, the MTP rate rose well above the one the ratio was seen at, or
        // [q35-dfl-samp] every nexp MTP steps (kExplore, doubled after each failed try up to kExploreMax): a ratio
        // learned in one dip otherwise kept MTP for the rest of the reply (MTP k=2 never reaches 1.3x of ~2.6 tok/step)
        const int ex = s.nexp > 0 ? s.nexp : kExplore;
        s.tryx = !pred && (s.q < 0 ? s.run >= kFirstTry : s.run >= ex || (s.run >= kExplore && s.tok[0] > 1.3 * s.mq));
        sw = pred || s.tryx;
    }
    static const bool lg = env_int("FLASH_DFLASH_LOG", 0) != 0;
    if (sw) {
        if (lg && p_.rank == 0)
            fprintf(stderr, "[dflash] slot %d pos %d: %s -> %s%s (tok/step DFlash2 %.2f MTP %.2f, ratio %.2f, cost ratio %.3f, break-even %.2f)\n",
                    cur_slot_, spos_, s.mode ? "DFlash2" : "MTP", s.mode ? "MTP" : "DFlash2", s.tryx ? " (try)" : "", s.tok[1], s.tok[0], s.q, c, be);
        if (s.mode == 1) s.tryx = false;
        s.mode ^= 1;
        s.run = 0;
        s.have[s.mode] = 0;  // (fresh EMA of the new mode's text)
        s.psum = 0;
        s.pn = 0;
    }
}

// debug FLASH_DFLASH_REF: verify row i (position posd_[0] + i) "emits" the reference token at position posd_[0] + i + 1
__global__ void k_dfl_ref(int* __restrict__ otok, const int* __restrict__ posd, const int* __restrict__ ref, int nref, int m) {
    const int i = threadIdx.x;
    if (i < m) {
        const int p = posd[0] + i + 1;
        otok[i] = p < nref ? ref[p] : EOS;
    }
}
void Worker::dfl_ref_rows(int m) {
    k_dfl_ref<<<1, 32, 0, st_>>>(otok_, posd_, dfl_ref_, dfl_nref_, m);
    KCHK("dfl ref");
}
void Worker::dfl_set_ref(const std::vector<int>& ids) {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_ref_ = (int*)dalloc(ids.size() * 4);
    dfl_nref_ = (int)ids.size();
    CUDA_CHECK(cudaMemcpy(dfl_ref_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
}

// before a DFlash2 step (eager, outside its graph): the ring rows of positions [ctx_pos, spos_) that MTP-drafted steps
// left in the tap ring only (their verify rows; at most the last TR positions and only this slot's unbroken run of steps,
// [q35-dfl-rev L2]; older ones stay holes). [q35-dfl-rev L1] a start above ctx_pos (batched steps, a long MTP stretch, a
// broken run) first forgets every row from ctx_pos on: rejected draft rows there would otherwise turn visible
void Worker::dfl_catchup() {
    Dfl& d = *dfl_;
    const int trl = d.tr_slot == cur_slot_ ? d.tr_lo : spos_;
    // ([q35-dfl-rev2 L3] the previous step's verify rows, up to MAXP past spos_, alias the slots of the oldest MAXP
    // positions of the window)
    const int from = std::max({d.ctx_pos, trl, spos_ - dfq::TR + MAXP});
    if (from > d.ctx_pos && d.ctx_pos < spos_) dfl_reset(d.ctx_pos);
    const int rows = spos_ - from;
    if (rows > 0) {
        d.ctx_pos = from;
        CUDA_CHECK(cudaMemcpyAsync(d.lpos, &d.ctx_pos, 4, cudaMemcpyHostToDevice, st_));
        for (int r = 0; r < rows; r += dfq::CTXR) {
            const int mb = std::min(dfq::CTXR, rows - r);
            const int p0 = from + r;
            if (r) CUDA_CHECK(cudaMemcpyAsync(d.lpos, &p0, 4, cudaMemcpyHostToDevice, st_));
            dfq::k_tap_gather<<<mb, 256, 0, st_>>>(d.tring, d.lpos, d.tap);
            dfl_ctx(mb, d.lpos, 0);
            CUDA_CHECK(cudaStreamSynchronize(st_));  // (the host position word is reused)
        }
    }
    d.ctx_pos = spos_;
}

// [q35-dfl-rev M6] a single-sequence step of cur_slot_ writes tap-ring rows of positions [spos_, spos_ + m): the run of
// the slot's rows goes on, or a new run starts here (another slot's steps, a prefill or batched steps in between)
void Worker::dfl_tr_step(int m) {
    Dfl& d = *dfl_;
    if (d.tr_slot != cur_slot_ || spos_ < d.tr_lo || spos_ > d.tr_hi) { d.tr_slot = cur_slot_; d.tr_lo = spos_; }
    d.tr_hi = spos_ + m;
}

// [q35-dfl-ctx] ---------------------------------------------------------------------------------------------------
void Worker::dfl_ctx_src(int rows, const int* pos, const bf16* src) {
    ctx_src_ = src;
    dfl_ctx(rows, pos, 0);
    ctx_src_ = nullptr;
}

// the live ring becomes slot's: the ring of the slot it held goes to that slot's store (pinned host, allocated on first
// use and kept; no memory: not kept), slot's stored ring comes back (none: empty); then positions >= keep are forgotten.
// Same trust as the old same-slot rule: rows below keep belong to this slot's history (the caller's prefill / step
// position). [q35-dfl-rev M6] the save is skipped when the live ring did not change since its slot's copy; the copies
// are stream-ordered on st_ without a host wait (host code touches a store buffer only after dfl_store_sync)
void Worker::dfl_bind(int slot, int keep) {
    using namespace dfq;
    if (!dfl_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    Dfl& d = *dfl_;
    static const bool on = env_int("FLASH_DFLASH_STORE", 1) != 0;
    const size_t kvb = (size_t)RING * DNKV * DHD * 2, tot = 2 * NL * kvb + RING * 4;
    auto xfer = [&](char* h, bool save) {
        const cudaMemcpyKind k = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (int l = 0; l < NL; l++) {
            char* hk = h + (size_t)(2 * l) * kvb;
            char* hv = hk + kvb;
            CUDA_CHECK(cudaMemcpyAsync(save ? (void*)hk : (void*)d.ring.k[l], save ? (const void*)d.ring.k[l] : (const void*)hk, kvb, k, st_));
            CUDA_CHECK(cudaMemcpyAsync(save ? (void*)hv : (void*)d.ring.v[l], save ? (const void*)d.ring.v[l] : (const void*)hv, kvb, k, st_));
        }
        char* ht = h + 2 * NL * kvb;
        CUDA_CHECK(cudaMemcpyAsync(save ? (void*)ht : (void*)d.ring.tag, save ? (const void*)d.ring.tag : (const void*)ht, RING * 4, k, st_));
    };
    int ctx = keep;
    if (slot != dfl_slot_) {
        if (on && dfl_slot_ >= 0) {
            Dfl::Store& o = d.store[dfl_slot_];
            if (d.dirty || !o.valid) {
                if (!o.h && cudaHostAlloc((void**)&o.h, tot, cudaHostAllocDefault) != cudaSuccess) { (void)cudaGetLastError(); o.h = nullptr; }
                if (o.h) xfer(o.h, true);
                o.valid = o.h != nullptr;
            }
            o.ctx = d.ctx_pos;
        }
        auto it = d.store.find(slot);
        if (on && keep > 0 && it != d.store.end() && it->second.valid) {
            xfer(it->second.h, false);
            ctx = std::min(keep, it->second.ctx);
            d.dirty = false;  // (the reset below drops only rows the stored copy does not trust either: tags >= its ctx)
        } else {
            ctx = 0;
            d.dirty = true;
        }
        dfl_slot_ = slot;
        const bool dirty = d.dirty;
        dfl_reset(ctx);
        d.dirty = dirty;
    } else {
        ctx = std::min(keep, d.ctx_pos);
        dfl_reset(ctx);
    }
    d.ctx_pos = std::max(0, ctx);  // (the tap ring's rows are read for this slot only: dfl_catchup)
}

// host code reads or writes a store buffer: the stream-ordered copies of dfl_bind / dfl_copy are done
void Worker::dfl_store_sync() { CUDA_CHECK(cudaStreamSynchronize(st_)); }
void Worker::dfl_dirty() { if (dfl_) dfl_->dirty = true; }

void Worker::dfl_forget(int y) {
    if (!dfl_) return;
    auto it = dfl_->store.find(y);
    if (it != dfl_->store.end()) it->second.valid = false;  // ([q35-dfl-rev L3] the pinned buffer stays for the slot)
    if (dfl_slot_ == y) dfl_slot_ = -1;  // (the live ring is stale for y: its next bind starts empty)
    if (dfl_->tr_slot == y) dfl_->tr_slot = -1;
}
void Worker::dfl_copy(int x, int y) {
    using namespace dfq;
    if (!dfl_ || x == y) return;
    static const bool on = env_int("FLASH_DFLASH_STORE", 1) != 0;
    Dfl& d = *dfl_;
    const size_t kvb = (size_t)RING * DNKV * DHD * 2, tot = 2 * NL * kvb + RING * 4;
    auto src = d.store.find(x);
    if (!on || (dfl_slot_ != x && (src == d.store.end() || !src->second.valid))) { dfl_forget(y); return; }
    Dfl::Store& h = d.store[y];
    src = d.store.find(x);  // (the insert above may not move it, but read it again after)
    CUDA_CHECK(cudaSetDevice(dev_));  // ([q35-dfl-rev2 N2] before the host allocation, as dfl_bind)
    if (!h.h && cudaHostAlloc((void**)&h.h, tot, cudaHostAllocDefault) != cudaSuccess) { (void)cudaGetLastError(); h.h = nullptr; }
    if (!h.h) { dfl_forget(y); return; }
    if (dfl_slot_ == x) {  // x's ring is the live one: saved into y's store (stream-ordered)
        for (int l = 0; l < NL; l++) {
            CUDA_CHECK(cudaMemcpyAsync(h.h + (size_t)(2 * l) * kvb, d.ring.k[l], kvb, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaMemcpyAsync(h.h + (size_t)(2 * l + 1) * kvb, d.ring.v[l], kvb, cudaMemcpyDeviceToHost, st_));
        }
        CUDA_CHECK(cudaMemcpyAsync(h.h + 2 * NL * kvb, d.ring.tag, RING * 4, cudaMemcpyDeviceToHost, st_));
        h.ctx = d.ctx_pos;
    } else {
        dfl_store_sync();  // (a save into x's buffer may still be in flight)
        memcpy(h.h, src->second.h, tot);
        h.ctx = src->second.ctx;
    }
    h.valid = true;
    if (dfl_slot_ == y) dfl_slot_ = -1;  // (the live ring was y's old one: the next bind loads the copy)
    if (d.tr_slot == y) d.tr_slot = -1;
}

// [park-lossless] the drafter's context of an archived state: the ring rows of positions [max(0, ctx - WIN), ctx), all its
// attention can see (K, V per layer, then the tags; the same on every card: card 0's copy serves all, as its drafts do)
static_assert(dfq::WIN == Worker::DFL_WIN && 2 * dfq::NL * dfq::DNKV * dfq::DHD * 2 + 4 == Worker::DFL_ROW, "engine.h: DFL_WIN / DFL_ROW");
int Worker::dfl_arch_ctx(int s, int pos) {
    static const bool on = env_int("FLASH_DFLASH_STORE", 1) != 0;
    if (!dfl_ || !on || pos <= 0) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (dfl_slot_ == s) {
        if (s == cur_slot_ && sv_live_ && spos_ == pos) dfl_catchup(), dfl_dirty();  // (rows of MTP-drafted steps)
        return std::max(0, std::min(pos, dfl_->ctx_pos));
    }
    const auto it = dfl_->store.find(s);
    return it == dfl_->store.end() || !it->second.valid ? 0 : std::max(0, std::min(pos, it->second.ctx));
}
void Worker::dfl_arch_pieces(int s, int ctx, std::vector<Piece>& out) {
    using namespace dfq;
    if (!dfl_ || ctx <= 0) return;
    Dfl& d = *dfl_;
    const size_t rb = (size_t)DNKV * DHD * 2, kvb = (size_t)RING * rb;
    char* const h = dfl_slot_ == s ? nullptr : d.store.at(s).h;  // (the live ring, else the slot's stored one)
    const int n = std::min(ctx, (int)WIN), r0 = (ctx - n) % RING, n0 = std::min(n, RING - r0);
    auto runs = [&](char* b, size_t w) {  // the window wraps at most once
        out.push_back({b + (size_t)r0 * w, (size_t)n0 * w});
        if (n > n0) out.push_back({b, (size_t)(n - n0) * w});
    };
    for (int l = 0; l < NL; l++) {
        runs(h ? h + (size_t)(2 * l) * kvb : (char*)d.ring.k[l], rb);
        runs(h ? h + (size_t)(2 * l + 1) * kvb : (char*)d.ring.v[l], rb);
    }
    runs(h ? h + 2 * NL * kvb : (char*)d.ring.tag, 4);
}
void Worker::dfl_arch_load(int y, int ctx, const char* src) {
    if (!dfl_ || ctx <= 0) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_bind(y, 0);  // (the live ring becomes y's, empty; another slot's goes to its store)
    std::vector<Piece> ps;
    dfl_arch_pieces(y, ctx, ps);
    for (auto& q : ps) {
        CUDA_CHECK(cudaMemcpyAsync(q.p, src, q.n, cudaMemcpyHostToDevice, st_));
        src += q.n;
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    dfl_->ctx_pos = ctx;
    dfl_->dirty = true;
    if (dfl_->tr_slot == y) dfl_->tr_slot = -1;
}

double Worker::dfl_host_bytes(int slots, int ranks) {
    using namespace dfq;
    const double ring = 2.0 * NL * RING * DNKV * DHD * 2 + RING * 4;
    return 2.0 * VOCAB * RANK * 2 + (double)slots * ranks * ring;
}

bf16* Worker::dfl_d3buf() const { return dfl_ ? dfl_->d3tap : nullptr; }
int Worker::dfl_tapcap() const { return dfl_ ? dfl_->tapcap : 0; }

void Worker::cp_tap_set(bf16* dst0, bf16* dst1, int cap) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!cpt_rel_d_) cpt_rel_d_ = (int*)dalloc_try(16);
    if (!cpt_rel_d_ || !dst0 || cap <= 0) { cpt_cap_ = 0; return; }
    const int far = -(1 << 30);  // (no row lands until cp_tap_win)
    CUDA_CHECK(cudaMemcpy(cpt_rel_d_, &far, 4, cudaMemcpyHostToDevice));
    cpt_dst_[0] = dst0;
    cpt_dst_[1] = dst1;
    cpt_cap_ = cap;
    cpt_lo_ = 1 << 30;
}

// after a prompt [t0, t1) the TP ranks did not prefill themselves (D3 hand-over, or the pipeline prefill's state
// hand-over; the TP ranks bound to its slot, the prefill workers synchronized). Runs on every TP rank with a drafter
// (review H1: the drafter-mode reset and the bind before any early return, so the ranks' picker states never differ).
// d3 and a capture on (dfl_d3_cap, all ranks or none): the rows of its last tapcap positions (at most from t0) into the
// ring; else [t0, t1) stay holes (no stale or foreign rows: ctx_pos = t1)
void Worker::dfl_ext_end(int t0, int t1, bool d3) {
    if (!dfl_ || t1 <= t0) return;
    Dfl& d = *dfl_;
    if (t0 == 0) dfl_sel_.erase(cur_slot_);  // a new conversation: the drafter choice starts over
    const int lo = t1 - d.tapcap, p0 = std::max(t0, lo), rows = t1 - p0;
    const bool cap = d3 && d.d3cap && d.d3tap;
    dfl_bind(cur_slot_, cap && rows >= dfq::WIN ? 0 : t0);  // (the capture covers the window: the old rows need not come back; [q35-dfl-rev2 L2] WIN, rows <= tapcap)
    if (cap) {
        CUDA_CHECK(cudaMemcpyAsync(d.cpos, &p0, 4, cudaMemcpyHostToDevice, st_));
        if (d.d3host)  // [cp-host] both C workers' rows, from host memory
            CUDA_CHECK(cudaMemcpyAsync(d.d3tap, d.d3host, (size_t)d.tapcap * dfq::NT * dfq::DH * 2, cudaMemcpyHostToDevice, st_));
        dfl_ctx_src(rows, d.cpos, d.d3tap + (size_t)(p0 - lo) * dfq::NT * dfq::DH);
    }
    d.ctx_pos = t1;
    d.dirty = true;  // (ctx_pos rose over the reset holes: the slot's stored copy must not trust its old rows there)
    if (d.tr_slot == cur_slot_) d.tr_slot = -1;  // (its tap-ring rows below t1: of the old history)
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void Worker::dfl_d3_cap(bool on) { if (dfl_) dfl_->d3cap = on && dfl_->d3tap; }
// review H1: the D3 tap buffer on every TP rank or on none (a rank whose allocation failed: the others free theirs)
bool Worker::dfl_d3_capon() const { return dfl_ && dfl_->d3cap; }
void Worker::dfl_d3_free(const char* why) {
    if (!dfl_ || !dfl_->d3tap) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    void* p = dfl_->d3tap;
    for (size_t i = 0; i < allocs_.size(); i++)
        if (allocs_[i].first == p) { wbytes_ -= allocs_[i].second; dfl_->bytes -= allocs_[i].second; allocs_.erase(allocs_.begin() + i); break; }
    dfl_->mem.erase(std::remove(dfl_->mem.begin(), dfl_->mem.end(), p), dfl_->mem.end());
    CUDA_CHECK(cudaFree(p));
    dfl_->d3tap = nullptr;
    dfl_->d3cap = false;
    fprintf(stderr, "[flash] GPU%d: DFlash2 D3 capture off (%s): D3 prompts start the drafter without the prompt's rows\n", dev_, why);
}

void Worker::dfl_agree(Worker* const* W, int ng) {
    bool any = false, all = true;
    for (int r = 0; r < ng; r++) { any = any || W[r]->dfl_on(); all = all && W[r]->dfl_on(); }
    if (any && !all) for (int r = 0; r < ng; r++) W[r]->dfl_drop();
    bool d3all = true;
    for (int r = 0; r < ng; r++) d3all = d3all && W[r]->dfl_d3buf();
    if (!d3all) for (int r = 0; r < ng; r++) W[r]->dfl_d3_free();
    {  // [q35-dfl-ctx] big prefill batches on every rank or on none (per-rank pool sizes differ by a few periods; the
        // callers size batches from W[0]). [q35-dfl-rev2 M1] every multi-rank build (QFN too): only lowers pfbn_ to
        // pfbn_mid_ when the ranks disagree, a no-op otherwise
        bool bany = false, ball = true;
        for (int r = 0; r < ng; r++) { bany = bany || W[r]->pf_big_on(); ball = ball && W[r]->pf_big_on(); }
        if (bany && !ball) {
            for (int r = 0; r < ng; r++) W[r]->pf_big_off();
            fprintf(stderr, "[flash] big prefill batches off on every card (a card's KV pool has no room for their tails)\n");
        }
        // [q4-two-small-r3fix] (review M3) the rows themselves on every rank: a rank whose big batch is in own memory (the disk tier's,
        // pf_big_on() false) next to one whose big batch is in its KV tails (dropped above to its middle rows) kept 8,192 rows while
        // the other ran 4,096, and batches sized from rank 0 could write past the other's tails' room. Every rank takes the smallest
        if (ng > 1) {
            std::vector<std::pair<int, int>> rows;
            for (int r = 0; r < ng; r++) rows.push_back(W[r]->pf_rows());
            const int was = rows[0].first;
            if (qe_disktier::agree_rows(rows)) {
                for (int r = 0; r < ng; r++) W[r]->pf_rows_set(rows[r].first, rows[r].second);
                fprintf(stderr, "[flash] prefill batches of %d rows on every card (the cards' big batches differed; rank 0 had %d)\n",
                        rows[0].first, was);
            }
        }
    }
}
void Worker::dfl_cp_setup(Worker* const* W, Worker* const* C) {
    const bool bufs = W[0]->dfl_d3buf() && W[1]->dfl_d3buf();
    // [cp-host] without peer access the C workers cannot store into the other card's drafter: both write their rows into
    // one pinned mapped host buffer (beside their own card's), and each TP rank copies it in at the hand-over (dfl_ext_end)
    if (bufs && (C[0]->cph_ || C[1]->cph_)) {
        const size_t hb = (size_t)W[0]->dfl_tapcap() * dfq::NT * dfq::DH * 2;
        bf16* h = nullptr;
        if (cudaHostAlloc((void**)&h, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
        for (int r = 0; r < 2; r++) C[r]->cp_tap_set(h ? W[r]->dfl_d3buf() : nullptr, h, h ? W[0]->dfl_tapcap() : 0);
        for (int r = 0; r < 2; r++) if (W[r]->dfl_) W[r]->dfl_->d3host = h;
    } else if (bufs) for (int r = 0; r < 2; r++) C[r]->cp_tap_set(W[r]->dfl_d3buf(), W[1 - r]->dfl_d3buf(), W[0]->dfl_tapcap());
    const bool on = bufs && C[0]->cp_tap_on() && C[1]->cp_tap_on();
    if (bufs && !on) for (int r = 0; r < 2; r++) C[r]->cp_tap_set(nullptr, nullptr, 0);
    for (int r = 0; r < 2; r++) W[r]->dfl_d3_cap(on);
    // [q35-dfl-rev2 L4] no capture: the D3 tap buffers (~42 MB per card) go back to the pool / expert cache
    if (bufs && !on) for (int r = 0; r < 2; r++) W[r]->dfl_d3_free("a context-parallel worker could not take the capture");
}

// a multi-prompt batch: each segment keeps its last rows, the tap rows shared out evenly (a short segment's spare rows go
// to the others); the map batch row -> tap row is uploaded before the batch (outside its graph)
void Worker::dfl_multi_plan(const PfSeg* sg, int nseg, int n) {
    Dfl& d = *dfl_;
    dfl_mq_.assign(nseg, 0);
    if (n > dfq::MAPN || nseg <= 0) {  // (no capture: every map row -1)
        CUDA_CHECK(cudaMemsetAsync(d.tmap, 0xff, (size_t)std::min(n, dfq::MAPN) * 4, st_));
        return;
    }
    int left = d.tapcap;
    // [q35-dfl-rev L7] water-filling, first over the prompts that end in this batch (their window is complete now), then
    // what is left over the others (a prompt that goes on in a later batch gets its window's end from that batch)
    for (int pass = 0; pass < 2; pass++) {
        std::vector<bool> done(nseg, false);
        int open = 0;
        for (int j = 0; j < nseg; j++) {
            done[j] = sg[j].end != (pass == 0);
            open += !done[j];
        }
        while (left > 0 && open > 0) {
            const int share = std::max(1, left / open);
            int used = 0;
            for (int j = 0; j < nseg; j++) {
                if (done[j]) continue;
                const int add = std::min(sg[j].n - dfl_mq_[j], std::min(share, left - used));
                dfl_mq_[j] += add;
                used += add;
                if (dfl_mq_[j] >= sg[j].n) { done[j] = true; open--; }
            }
            left -= used;
            if (!used) break;
        }
    }
    std::vector<int> map(n, -1);
    for (int j = 0, row = 0, t = 0; j < nseg; row += sg[j].n, j++)
        for (int r = sg[j].n - dfl_mq_[j]; r < sg[j].n; r++) map[row + r] = t++;
    CUDA_CHECK(cudaMemcpyAsync(d.tmap, map.data(), (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (map is on the stack)
}

void Worker::dfl_multi_end(const PfSeg* sg, int nseg) {
    Dfl& d = *dfl_;
    if ((int)dfl_mq_.size() != nseg) return;
    const int s0 = dfl_slot_;
    for (int j = 0, t = 0; j < nseg; t += dfl_mq_[j], j++) {
        const int q = dfl_mq_[j];
        if (q <= 0) {  // ([q35-dfl-rev L6] no rows kept: the slot's ring must not keep rows from pos on as its own)
            if (dfl_slot_ == sg[j].slot) { dfl_reset(sg[j].pos); d.ctx_pos = std::min(d.ctx_pos, sg[j].pos); }
            else if (d.store.count(sg[j].slot)) d.store[sg[j].slot].ctx = std::min(d.store[sg[j].slot].ctx, sg[j].pos);
            if (d.tr_slot == sg[j].slot) d.tr_slot = -1;
            continue;
        }
        dfl_bind(sg[j].slot, q >= dfq::WIN ? 0 : sg[j].pos);  // [q35-dfl-rev2 L2] the window, not tapcap  // ([q35-dfl-rev M6] the whole window rewritten: no restore)
        if (d.tr_slot == sg[j].slot) d.tr_slot = -1;
        const int p0 = sg[j].pos + sg[j].n - q;
        CUDA_CHECK(cudaMemcpyAsync(d.cpos, &p0, 4, cudaMemcpyHostToDevice, st_));
        dfl_ctx_src(q, d.cpos, d.tap + (size_t)t * dfq::NT * dfq::DH);
        d.ctx_pos = sg[j].pos + sg[j].n;
        if (sg[j].pos == 0) dfl_sel_.erase(sg[j].slot);
        CUDA_CHECK(cudaStreamSynchronize(st_));  // (p0 is on the stack)
    }
    (void)s0;
    dfl_mq_.clear();
}

// another rank has no drafter (it did not fit there): every rank must take the same steps, so this one drops its own
void Worker::dfl_drop(bool failed_load) {
    if (!dfl_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    drop_graphs(nullptr, 1.0);
    for (void* p : dfl_->mem) {
        for (size_t i = 0; i < allocs_.size(); i++)
            if (allocs_[i].first == p) { wbytes_ -= allocs_[i].second; allocs_.erase(allocs_.begin() + i); break; }
        cudaFree(p);
    }
    for (auto& kv : dfl_->store) if (kv.second.h) cudaFreeHost(kv.second.h);
    // [q35-dfl-rev2 N1] the DFlash2 steps' timing events (kept while a step's ev0_ / ev1_ / ev1p_ may still name them)
    for (cudaEvent_t& x : dfl_ev_)
        if (x && x != ev0_ && x != ev1_ && x != ev1p_) { CUDA_CHECK(cudaEventDestroy(x)); x = nullptr; }
    delete dfl_;
    dfl_ = nullptr;
    {  // [q35-dfl-rev L4] the codebooks go with the last drafter of the process
        std::lock_guard<std::mutex> lk(g_dfl_cb_mu);
        g_dfl_cb_n--;
        dfl_cb_unref_locked();
    }
    lk_on_ = lk_avail_;  // (review M1: the FLASH_DFLASH=0 setup)
    lk_dfl_ = false;     // [q4-lk-dfl] (the MTP policy of lookup steps again)
    if (!failed_load) fprintf(stderr, "[flash] GPU%d: DFlash2 drafter dropped (another card has none): MTP drafts\n", dev_);
}
