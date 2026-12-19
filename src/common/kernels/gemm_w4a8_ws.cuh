//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): warp-specialized W4A8. Lines 2958-3366 of gemm.cu before the gemm split.
//@ Holds: the warp-specialized W4A8 kernel.
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- warp-specialized variant
// gemm_i8t_kernel with a ninth (producer) warp that issues every cp.async (x tile, scale
// records, weight scale rows) into the NST-deep stage ring; the eight MMA warps only ldmatrix /
// LDS / ld.global.nc (packed weights) and execute neither cp.async.wait nor __syncthreads in
// the K loop. Per stage buffer s: named barrier FULL(s) (producer arrives after its
// cp.async.wait, consumers sync) and EMPTY(s) (consumers arrive after the stage, producer syncs
// before refilling). Ids: 0 = __syncthreads, 1..NST FULL, NST + 1..2 NST EMPTY.
constexpr int kWsThreads = kThreads + 32;
__device__ __forceinline__ void bar_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int count) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(count) : "memory");
}
template <int WT, int TB, int G, int NST = STAGES>
constexpr size_t i8ws_smem() {
    return (size_t)NST * TB * 128 + (size_t)NST * ((128 / G + 1) / 2) * TB * 16 + (NST + 1) * 8 * 64;
}

template <int WT, int TB, int G, int NST = STAGES>
__global__ void __launch_bounds__(kWsThreads, 1) gemm_i8ws_kernel(const uint4* __restrict__ wq,
                                                                 const bf16* __restrict__ ws, int N, int K,
                                                                 const int8_t* __restrict__ x,
                                                                 const float4* __restrict__ xsc, int T,
                                                                 float* __restrict__ c, int ldc, bool glu,
                                                                 int* __restrict__ ctr, float* __restrict__ wsp,
                                                                 int full, int parts, int grp_rows) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit;
    constexpr int SUB = BKI / G, KS = 4 / SUB;  // sub-groups per stage, k32 steps per sub-group
    constexpr int NREC = (SUB + 1) / 2;         // float4 records {sx0, C0, sx1, C1} per token and stage
    constexpr int WR = 8 / WT, MT = TB / WT / 16, ROWS = block_rows<WT>();
    static_assert(MT >= 1 && TB % (16 * WT) == 0, "token tile");
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert((SUB * MT) % 2 == 0, "tile ring parity");
    static_assert(2 * NST < 16, "named barrier ids");
    uint4* xs = dyn_smem;                                                       // [NST][TB * 8]
    float4* srec = reinterpret_cast<float4*>(dyn_smem + NST * TB * 8);         // [NST][TB][NREC]
    uint4* ssm = dyn_smem + NST * TB * 8 + NST * NREC * TB;                    // [NST + 1][row warp][4 x 16 B]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool producer = warp == 8;
    const int wr = producer ? 0 : warp % WR, wt = producer ? 0 : warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;
    const int tokw = wt * (TB / WT);  // first token of the warp within the block tile

    for (;;) {
        if (tid == 0) s_unit = atomicAdd(ctr, 1);
        __syncthreads();
        const int u = s_unit;
        if (u >= total) break;
        int tile, kb, ke, part;
        if (u < full) {
            tile = u; kb = 0; ke = nkt; part = -1;
        } else {
            const int r = (u - full) / parts;
            part = (u - full) % parts;
            tile = full + r;
            kb = part * nkt / parts;
            ke = (part + 1) * nkt / parts;
        }
        const int nk = ke - kb;
        int rbi, tbi;
        {
            const int GRP = min(grp_rows, rb);
            const int tbn = (T + TB - 1) / TB, grp = tile / (GRP * tbn);
            const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
            tbi = idx / gsz;
            rbi = grp * GRP + idx % gsz;
        }
        const int row0 = rbi * ROWS + wr * 32;
        const int tok0 = tbi * TB;

        if (producer) {
            auto load_stage = [&](int stage, int kc) {
                uint4* xb = xs + stage * TB * 8;
                for (int idx = lane; idx < TB * 8; idx += 32) {
                    const int r = idx >> 3, ch = idx & 7;
                    const int tok = tok0 + r;
                    const int8_t* src = x + (size_t)min(tok, T - 1) * K + (kb + kc) * BKI + ch * 16;
                    cp_async16(&xb[swz(r, ch)], src, tok < T);
                }
                for (int idx = lane; idx < TB * NREC; idx += 32) {  // records: [token][NREC]
                    const int tl = idx / NREC, r = idx % NREC, tok = tok0 + tl;
                    const float4* src = xsc + ((size_t)min(tok, T - 1) * groups + kb + kc) * NREC + r;
                    cp_async16(srec + (stage * TB + tl) * NREC + r, src, tok < T);
                }
                for (int idx = lane; idx < WR * 4; idx += 32) {  // weight scale rows: 2 x 16 scales per row warp
                    const int wrr = idx >> 2, piece = idx & 3;
                    const int rt = (rbi * ROWS + wrr * 32) / 16 + (piece >> 1);
                    const bf16* sp = ws + (size_t)(rt < N / 16 ? rt : 0) * groups * 16 + (size_t)(kb + kc) * 16 + (piece & 1) * 8;
                    cp_async16(ssm + ((kc % (NST + 1)) * 8 + wrr) * 4 + piece, sp, true);
                }
            };
            for (int kc = 0; kc < nk; kc++) {
                const int s = kc % NST;
                if (kc >= NST) bar_sync(1 + NST + s, kWsThreads);  // EMPTY(s): stage kc - NST consumed
                load_stage(s, kc);
                cp_async_commit();
                if (kc >= 1) {
                    cp_async_wait<1>();  // stage kc - 1 landed
                    bar_arrive(1 + (kc - 1) % NST, kWsThreads);  // FULL(kc - 1)
                }
            }
            if (nk > 0) {
                cp_async_wait<0>();
                bar_arrive(1 + (nk - 1) % NST, kWsThreads);
            }
            // consume the EMPTY arrivals of the last min(nk, NST) stages (every generation must
            // complete, or the next unit's barriers start with a stale count: hang)
            for (int j = max(0, nk - NST); j < nk; j++) bar_sync(1 + NST + j % NST, kWsThreads);
        } else {
            float acc[MT][4][4];
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;

            const int rt0 = row0 / 16;
            const bool v0 = rt0 < N / 16, v1 = rt0 + 1 < N / 16;
            const uint4* wp0 = wq + (size_t)(v0 ? rt0 : 0) * (K / 64) * 32 + lane;
            const uint4* wp1 = wq + (size_t)(v1 ? rt0 + 1 : 0) * (K / 64) * 32 + lane;
            // packed weight words of the stage in registers, the next stage's loads in flight
            uint4 qcur[4], qnxt[4];
            auto load_wreg = [&](int kcs, uint4 qd[4]) {
                const size_t ci = (size_t)(kb + kcs) * 2;
                qd[0] = __ldg(wp0 + ci * 32);
                qd[1] = __ldg(wp0 + (ci + 1) * 32);
                qd[2] = __ldg(wp1 + ci * 32);
                qd[3] = __ldg(wp1 + (ci + 1) * 32);
            };
            if (nk > 0) load_wreg(0, qnxt);
            uint32_t cc[2][4][4];  // ring of integer accumulator sets (tile parity)
            float3 rec_p[2];       // record of the pending (last) tile of the previous stage
            auto load_sw = [&](int kcs, float swf[4][2]) {  // weight scales: tile n/2, rows (n & 1) * 8 + 2t, +1
                const bf16* s0 = reinterpret_cast<const bf16*>(ssm + ((kcs % (NST + 1)) * 8 + wr) * 4);
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(s0 + n * 8 + 2 * t));
                    swf[n][0] = f.x;
                    swf[n][1] = f.y;
                }
            };
            auto flush = [&](int m, const uint32_t cm[4][4], const float3 r[2], const float swf[4][2]) {
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float f = __int_as_float(cm[n][e]);
                        const float3 rr = r[e >> 1];
                        acc[m][n][e] = fmaf(fmaf(f, rr.x, rr.y), swf[n][e & 1], acc[m][n][e]);
                    }
            };

            for (int kc = 0; kc < nk; kc++) {
                bar_sync(1 + kc % NST, kWsThreads);  // FULL(kc)
#pragma unroll
                for (int i = 0; i < 4; i++) qcur[i] = qnxt[i];
                if (kc + 1 < nk) load_wreg(kc + 1, qnxt);
                float sw[4][2];
                load_sw(kc, sw);

                const int stage = kc % NST;
                const uint4* xb = xs + stage * TB * 8;
                const float2* rb0 = reinterpret_cast<const float2*>(srec + (stage * TB + tokw + g) * NREC);
                auto load_rec = [&](int sub, int m, float3 r[2]) {  // (sx, -M sx, C) of tokens g, g + 8 of tile m
                    const float2 ra = rb0[(m * 16) * NREC * 2 + sub], rc = rb0[(m * 16 + 8) * NREC * 2 + sub];
                    r[0] = make_float3(ra.x, -kMagic * ra.x, ra.y);
                    r[1] = make_float3(rc.x, -kMagic * rc.x, rc.y);
                };
                float3 rec[2][2];  // ring: tiles j - 1, j (slot j & 1)
#pragma unroll
                for (int sub = 0; sub < SUB; sub++) {
                    uint32_t bw[4][KS][2];
                    constexpr uint32_t M4 = 0x0F0F0F0Fu;
#pragma unroll
                    for (int i = 0; i < 2; i++)  // 16-row tile i
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            const int s = sub * KS + ks;  // k32 step of the stage: chunk s / 2, words (s & 1) * 2, +1
                            const uint4 q = qcur[2 * i + (s >> 1)];
                            const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                            bw[2 * i][ks][0] = w0 & M4;            bw[2 * i][ks][1] = w1 & M4;
                            bw[2 * i + 1][ks][0] = (w0 >> 4) & M4; bw[2 * i + 1][ks][1] = (w1 >> 4) & M4;
                        }
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        const int j = sub * MT + m;  // tile index within the stage
                        load_rec(sub, m, rec[j & 1]);
                        const float3* rj = rec[j & 1];
                        const uint32_t cg = __float_as_uint(rj[0].z), cg8 = __float_as_uint(rj[1].z);
                        uint32_t (*cj)[4] = cc[j & 1];
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            uint32_t a[4];
                            const int r = tokw + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                            ldmatrix_x4(a, &xb[swz(r, 2 * (sub * KS + ks) + (lane >> 4))]);
                            if (ks == 0) {
#pragma unroll
                                for (int n = 0; n < 4; n++) mma_s8u8_init(cj[n], a, bw[n][ks][0], bw[n][ks][1], cg, cg8);
                            } else {
#pragma unroll
                                for (int n = 0; n < 4; n++) mma_s8u8(cj[n], a, bw[n][ks][0], bw[n][ks][1]);
                            }
                        }
                        if (j == 0) {
                            if (kc > 0) {  // last tile of the previous stage, with that stage's weight scales
                                float swp[4][2];
                                load_sw(kc - 1, swp);
                                flush(MT - 1, cc[1], rec_p, swp);
                            }
                        } else {
                            flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; h++) rec_p[h] = rec[1][h];
                bar_arrive(1 + NST + kc % NST, kWsThreads);  // EMPTY(kc)
            }
            if (nk > 0) {
                float swp[4][2];
                load_sw(nk - 1, swp);
                flush(MT - 1, cc[1], rec_p, swp);
            }

            if (part >= 0) {  // split tile: fp32 partial [TB tokens][ROWS] for sk_reduce_kernel (tokmajor)
                float* pw = wsp + ((size_t)(tile - full) * parts + part) * ROWS * TB;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int n = 0; n < 4; n++) {
                        const int lt = tokw + m * 16 + g, lr = wr * 32 + n * 8 + 2 * t;
                        *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                        *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                    }
            } else if (glu) {
                bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if (!(i == 0 ? v0 : v1)) continue;
                    const int col = (row0 + i * 16) / 2 + 2 * t;
#pragma unroll
                    for (int m = 0; m < MT; m++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int tk = tok0 + tokw + m * 16 + g + h * 8;
                            if (tk < T) {
                                const float g0 = acc[m][2 * i][2 * h], g1 = acc[m][2 * i][2 * h + 1];
                                const float u0 = acc[m][2 * i + 1][2 * h], u1 = acc[m][2 * i + 1][2 * h + 1];
                                *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col) = __floats2bfloat162_rn(
                                    g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                            }
                        }
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    if (!((n < 2) ? v0 : v1)) continue;
                    const int r = row0 + n * 8 + 2 * t;
#pragma unroll
                    for (int m = 0; m < MT; m++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int tk = tok0 + tokw + m * 16 + g + h * 8;
                            if (tk < T)
                                *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                    make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                        }
                }
            }
        }
        __syncthreads();  // smem stages are reused by the next unit's prologue
    }
}

// c[t][n] = sum_z part[z][t][n] (fixed order: deterministic split-K)
__global__ void splitk_reduce_kernel(const float* __restrict__ part, int ks, int t, int n,
                                     size_t zstride, float* __restrict__ c, int ldc, bool glu) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (glu) {  // one thread per (token, activation column)
        if (i >= (size_t)t * (n / 2)) return;
        const int r = i / (n / 2), a = i % (n / 2);
        const int gr = (a / 8) * 16 + a % 8;
        float gv = 0.f, uv = 0.f;
        for (int z = 0; z < ks; z++) {
            gv += part[z * zstride + (size_t)r * n + gr];
            uv += part[z * zstride + (size_t)r * n + gr + 8];
        }
        reinterpret_cast<bf16*>(c)[(size_t)r * ldc + a] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
        return;
    }
    if (i >= (size_t)t * n) return;
    const int r = i / n, col = i % n;
    float v = 0.f;
    for (int z = 0; z < ks; z++) v += part[z * zstride + (size_t)r * n + col];
    c[(size_t)r * ldc + col] = v;
}

// per-thread device scratch, freed when the (GPU pool) thread exits
// Grown thread-local GEMM buffers are retired, not freed: batched decode graphs (QE_DEC_GEMM) captured
// earlier keep their pointers, and a later, larger prefill must not free memory they still use
// (growth is rare: the buffers reach their prefill-chunk size after the first chunks).
static void tl_retire(void* p) {
    static std::mutex mu;
    static std::vector<void*> keep;
    std::lock_guard<std::mutex> g(mu);
    keep.push_back(p);
}
// Lazily grown per-thread GEMM workspaces are allocated after the expert cache took the free VRAM (they live in the
// FLASH_EC_MARGIN_MB margin, next to the cached graphs). Two guards, both per device (the engine loads a card on one
// thread and serves it on another, so thread-local state set at load would not reach the serving thread):
// - gemm_reserve_ws (load time, before the expert budget) allocates named blocks for the largest prefill-chunk
//   shapes; the first growth of a buffer with that name on that device takes its block (at the block's full size), so
//   in normal serving these buffers do not allocate at all;
// - a growth that still runs out of memory asks the device's engine to free memory (gemm_set_oom_hook: Flash-Next
//   drops its cached CUDA graphs, whose memory the driver then hands back) and retries once; only a second failure
//   is fatal.
constexpr int kTlDevs = 16;
int (*g_oom_hook[kTlDevs])(void*) = {};
void* g_oom_ctx[kTlDevs] = {};
std::mutex g_tl_res_mu;
std::map<std::pair<int, std::string>, std::pair<void*, size_t>> g_tl_res;  // (device, buffer name) -> reserved block
// several engine workers on one card, each on its own serving thread (the PP hybrid: a TP rank and a pipeline stage):
// their reservations are kept side by side (each thread's first growth takes one), not replaced
std::map<std::pair<int, std::string>, std::vector<std::pair<void*, size_t>>> g_tl_res_more;
bool g_tl_res_multi = false;
void tl_reserve_multi(bool on) { std::lock_guard<std::mutex> g(g_tl_res_mu); g_tl_res_multi = on; }
int tl_dev() { int d = 0; cudaGetDevice(&d); return d; }
void tl_set_oom_hook(int (*fn)(void*), void* ctx) {
    const int d = tl_dev();
    if (d >= 0 && d < kTlDevs) { g_oom_hook[d] = fn; g_oom_ctx[d] = ctx; }
}
// returns the bytes allocated (>= bytes: a reserved block may be larger)
static size_t tl_alloc(void** p, size_t bytes, const char* what) {
    const int dev = tl_dev();
    // test hook: QE_TEST_TL_OOM=n skips the reserved blocks and makes the n-th growth of each thread (1-based) fail
    // once as out of memory
    static const int inj = env_int("QE_TEST_TL_OOM", 0);
    if (inj <= 0) {
        std::lock_guard<std::mutex> g(g_tl_res_mu);
        auto it = g_tl_res.find({dev, what});
        if (it != g_tl_res.end() && it->second.second >= bytes) {
            *p = it->second.first;
            const size_t n = it->second.second;
            g_tl_res.erase(it);
            return n;
        }
        auto im = g_tl_res_more.find({dev, what});
        if (im != g_tl_res_more.end())
            for (size_t k = 0; k < im->second.size(); k++)
                if (im->second[k].second >= bytes) {
                    *p = im->second[k].first;
                    const size_t n = im->second[k].second;
                    im->second.erase(im->second.begin() + k);
                    return n;
                }
    }
    thread_local int calls = 0;
    const bool fake = inj > 0 && ++calls == inj;
    // [q4int2-cpws] a growth can come inside a graph capture on this thread (D3 server: a C worker's / TP rank's first
    // larger prefill batch): cudaMalloc is not a stream operation, so it runs with this thread's capture mode relaxed
    // for the call (the block is never freed, tl_retire keeps it: graphs that use it stay valid)
    auto malloc_relaxed = [](void** q, size_t b) {
        cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed;
        (void)cudaThreadExchangeStreamCaptureMode(&m);
        const cudaError_t e = cudaMalloc(q, b);
        (void)cudaThreadExchangeStreamCaptureMode(&m);
        return e;
    };
    cudaError_t r = fake ? cudaErrorMemoryAllocation : malloc_relaxed(p, bytes);
    // the engine frees memory (Flash-Next: resident expert groups to host memory, then its cached graphs) and the
    // growth is retried while the hook still frees something (VRAM taken by another process can need several rounds)
    for (int t = 0; t < 8 && r == cudaErrorMemoryAllocation && dev >= 0 && dev < kTlDevs && g_oom_hook[dev]; t++) {
        (void)cudaGetLastError();
        const int n = g_oom_hook[dev](g_oom_ctx[dev]);
        fprintf(stderr, "[gemm] GPU%d %s: out of memory growing to %.1f MB: %s, retrying%s\n", dev, what, bytes / 1048576.0,
                n > 0 ? "memory freed by the engine" : n == 0 ? "nothing left to free" : "inside a graph capture, nothing freed",
                fake ? " (QE_TEST_TL_OOM)" : "");
        fflush(stderr);
        r = malloc_relaxed(p, bytes);
        if (n <= 0) break;
    }
    if (r != cudaSuccess)
        fprintf(stderr, "[gemm] GPU%d %s: growing to %.1f MB failed (%s)\n", dev, what, bytes / 1048576.0, cudaGetErrorString(r));
    CUDA_CHECK(r);
    return bytes;
}
static thread_local bool g_tl_res_throw = false;  // [q4-i59 M2] (qe_ws_oom_throw)
static void tl_reserve(const char* what, size_t bytes) {
    void* p = nullptr;
    if (const cudaError_t r = cudaMalloc(&p, bytes); r == cudaErrorMemoryAllocation && g_tl_res_throw) {
        (void)cudaGetLastError();
        throw QeDevOom();
    } else {
        CUDA_CHECK(r);
    }
    std::lock_guard<std::mutex> g(g_tl_res_mu);
    auto& slot = g_tl_res[{tl_dev(), what}];
    if (slot.first && g_tl_res_multi) { g_tl_res_more[{tl_dev(), what}].push_back({p, bytes}); return; }
    if (slot.first) CUDA_CHECK(cudaFree(slot.first));
    slot = {p, bytes};
}
