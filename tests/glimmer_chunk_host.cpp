// The prompt products of Muse Glimmer 1.5 (src/models/glimmer/kernels/prefill_chunk.cuh), the kernel's own source, on the CPU (tests/cuda_host). No GPU:
//   F="-std=c++20 -O1 -g -w -no-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address --param asan-instrumentation-with-call-threshold=0 --param asan-stack=0 --param asan-globals=0"
//   g++ $F -Itests/cuda_host -o /tmp/gchunk tests/glimmer_chunk_host.cpp -lpthread && /tmp/gchunk
// Against a plain reference written from format.h: every value and every place beside them, the largest values, the counters (0 at the end); no read behind an array (each ends at a page nobody may touch);
// no two warps at the same bytes of shared memory without a barrier or a flag between them; no hang when copies land late. Run it after every change of the kernel and for every order of its instructions
// that a search proposes (tools/kernelsearch), before any card: a flag that is set too early gives right values most of the time.
//   gchunk SEED WATCH CASES..   single cases E,K,N,T,blocks,more: ending (g: silu(gate) up, b: plain), columns, rows of the matrix, tokens, blocks, rows of the sums behind the last token; WATCH 1: with the race check
//   LATE=1: a copy lands only when its place has been asked for 30 times. FAULT=1: nobody waits for readers, FAULT=2: nobody waits for copies: both must be found, and the run without arguments checks that they are
// -DCHUNK_HEADER='"FILE"' -DKS_..=..: another form of the kernel
#ifndef CHUNK_HEADER
#define CHUNK_HEADER "../src/models/glimmer/kernels/prefill_chunk.cuh"
#endif
#include "cuda_runtime.h"
#include <sys/mman.h>
#include <cassert>
#include "../src/models/glimmer/kernels/format.cuh"
using bf16_ = __nv_bfloat16;
inline float __bfloat162float(bf16_ b) { return __uint_as_float((uint32_t)b.x << 16); }
inline bf16_ __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
inline void __threadfence_block() {}
inline int atomicCAS(int* p, int a, int b) { int o = a; __atomic_compare_exchange_n(p, &o, b, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return o; }
inline int atomicAdd(int* p, int v) { onhost::B->steps++; return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicInc(unsigned* p, unsigned most) { unsigned o = *p; while (!__atomic_compare_exchange_n(p, &o, o >= most ? 0 : o + 1, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)); return o; }
// ---- the ring's barriers and flags (prefill_chunk.cuh, behind #ifndef GL_ON_HOST)
namespace ring {
using namespace onhost;
static int fault = 0;                                         // put in on purpose
static bool late = false;
struct Pend { unsigned bar; int iw; std::vector<std::pair<unsigned, const char*>> c; };
inline thread_local std::vector<Pend> pend;                  // copies on their way: they land, and arrive at their barrier, at any later time
inline thread_local std::map<unsigned, Clocks> put;           // by flag byte: what its warp had done
ONHOST_RAW inline bool read_by_all(unsigned word, unsigned want) { const uint32_t* z = (const uint32_t*)(gl::sm + word); return z[0] == want && z[1] == want; }   // the flags themselves are no data: not watched
ONHOST_RAW inline void set(unsigned at, unsigned v) { gl::sm[at] = (char)v; }
ONHOST_RAW inline void done(size_t i) {
    const Pend q = pend[i];
    pend.erase(pend.begin() + i);
    for (auto& [at, g] : q.c) memcpy(gl::sm + at, g, 16);
    arrive(q.bar, 1, q.iw);
}
ONHOST_RAW inline void land(unsigned bar = 0) {
    static thread_local int asked = 0, lazy = 0;
    if (late) {
        if (!bar || ++asked < 30) return;
        asked = 0;
        for (size_t i = 0; i < pend.size();) if (pend[i].bar == bar) done(i); else i++;
        return;
    }
    if (lazy > 0) { lazy--; return; }
    if (B->rnd() % 64 == 0) { lazy = B->rnd() % 400; return; }   // nothing comes for a while
    for (int n = B->rnd() % 24; n > 0 && !pend.empty(); n--) done(B->rnd() % std::min<size_t>(pend.size(), 300));
}
}  // namespace ring
namespace gl {
inline uint4 ldg4(const char* p) { return *reinterpret_cast<const uint4*>(p); }
inline uint2 ldg2(const char* p) { assert(!((uintptr_t)p & 7)); return *reinterpret_cast<const uint2*>(p); }
inline void run_end() {}
ONHOST_RAW inline void spin() {                              // the other warps, and now and then the other blocks, get their turn
    static thread_local int n = 0;
    if (++n % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(20)), onhost::B->steps++;
    onhost::home();
}
inline void ring_init(unsigned bar) { onhost::bar_init(bar, 256); }
ONHOST_RAW inline void ring_sent(unsigned bar) {
    using namespace onhost;
    for (auto& [at, g] : me->copies) seen(sm + at, 16, true, __builtin_return_address(0));
    ring::pend.push_back({bar, me->tid >> 5, me->copies}), me->copies.clear();
    meet(nullptr, 0, nullptr, 0, [](auto&) {});
}
ONHOST_RAW inline uint32_t ring_come(unsigned bar, unsigned parity) {
    using namespace onhost;
    uint32_t ok = 0;
    meet(&ok, 0, &ok, 1, [&](auto& b) { ring::land(bar); const bool r = ring::fault == 2 || arrived(bar, parity, me->tid >> 5); for (auto& o : b.out) o[0] = r; });
    return ok;
}
ONHOST_RAW inline uint32_t ring_held(unsigned word, unsigned want) {
    using namespace onhost;
    uint32_t ok = 0;
    meet(&ok, 0, &ok, 1, [&](auto& b) {
        ring::land();
        const bool gone = ring::fault == 1, r = gone || ring::read_by_all(word, want);   // the look is missing: also what it would have learnt
        if (r && !gone) for (unsigned i = 0; i < 8; i++) B->w[me->tid >> 5].t.join(ring::put[word + i]);
        for (auto& o : b.out) o[0] = r;
    });
    return !ok;
}
ONHOST_RAW inline void ring_left(unsigned word, int warp, unsigned want) {
    using namespace onhost;
    meet(nullptr, 0, nullptr, 0, [&](auto&) { ring::set(word + warp, want); Clocks& c = ring::put[word + warp]; c.join(B->w[warp].t); B->w[warp].t.c[warp]++; });
}
}  // namespace gl
#include CHUNK_HEADER
using namespace gl;

template <class T> struct Buf {                               // ends at a page without access; `n` elements
    char* base; size_t all; T* p; size_t n;
    explicit Buf(size_t n_) : n(n_) {
        const size_t b = (n * sizeof(T) + 15) / 16 * 16, pg = 4096;
        all = (b + pg - 1) / pg * pg + 2 * pg;
        base = (char*)mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        mprotect(base, pg, PROT_NONE), mprotect(base + all - pg, pg, PROT_NONE);
        p = (T*)(base + all - pg - b);
    }
    ~Buf() { munmap(base, all); }
    Buf(const Buf&) = delete;
};
static std::mt19937 rnd(1);
static size_t stay_bytes = STAY_BYTES;
static bool quiet = false;
template <int EPI, int K> static int run(int N, int T, int blocks, int more, bool watch, int seed) {
    constexpr int G = K / GRP;
    using P = ChunkShape<4, 4, 4, 2>;
    const int ldt = (T + more + 3) / 4 * 4, wide = EPI == E_GLU ? N / 2 : N, ldy = wide + 16;
    Buf<uint8_t> w((size_t)N * K / 2); Buf<uint16_t> sc((size_t)N * G * 2); Buf<float> grid(N);
    Buf<int8_t> q((size_t)T * K); Buf<float> xs((size_t)G * ldt + CHUNK_PAD), amax(T);
    Buf<uint16_t> y((size_t)T * ldy); Buf<float> am(T);
    Buf<uint32_t> ctr(CHUNK_CTR(blocks)); Buf<uint4> ws((size_t)blocks * P::PART);
    for (size_t i = 0; i < w.n; i++) w.p[i] = (uint8_t)rnd();
    for (size_t i = 0; i < sc.n; i += 2) sc.p[i] = f2h_rn(0x1p-6f * (1 + rnd() % 1000 * 1e-3f)), sc.p[i + 1] = f2h_rn(-8.f + (int)(rnd() % 100) * 0.03f);
    for (int i = 0; i < N; i++) grid.p[i] = exp2f(-(int)(rnd() % 5) - 8);
    for (size_t i = 0; i < q.n; i++) q.p[i] = (int8_t)((int)(rnd() % 255) - 127);
    if (seed % 3 == 0) for (size_t i = 0; i < q.n; i++) q.p[i] = i / K % 2 ? 127 : -127;   // largest sums
    for (size_t i = 0; i < xs.n; i++) xs.p[i] = NAN;
    for (int t = 0; t < T; t++) {
        amax.p[t] = 0.5f + rnd() % 1000 * 0.01f;
        for (int g = 0; g < G; g++) { int s = 0; for (int k = 0; k < GRP; k++) s += q.p[(size_t)t * K + g * GRP + k]; xs.p[(size_t)g * ldt + t] = (float)s; }
    }
    memset(y.p, 0xff, y.n * 2), memset(am.p, 0, T * 4), memset(ctr.p, 0, ctr.n * 4), memset(ws.p, 0x7e, ws.n * 16);
    const Mat m{(const uint4*)w.p, (const uint2*)sc.p, grid.p, N, K};
    const Act x{q.p, xs.p, ldt, nullptr, amax.p, T};
    const ChunkPlan pl = chunk_plan<4, 4, 4, 2>(N, K, T, blocks, stay_bytes);
    onhost::Report rep;
    int bad = 0;
    ring::pend.clear(), ring::put.clear();
    if (!onhost::launch(blocks, 256, [&] { k_chunk<4, 4, 4, 2, EPI, K>(m, x, y.p, ldy, pl, ctr.p, ws.p, am.p); }, rep, watch, seed * 7)) { if (!quiet) printf("FAULT %s\n", rep.fault.c_str()); return 1; }
    // reference: column k of a row's group from the layout of pack(), format.h
    std::vector<uint16_t> want(y.n, 0xffff); std::vector<float> wam(T, 0.f);
    std::vector<int> qv(K), xv(K);
    std::vector<std::vector<float>> val(N, std::vector<float>(T));
    for (int t = 0; t < T; t++) {
        const int8_t* xr = q.p + (size_t)t * K;
        for (int k = 0; k < K; k++) xv[k] = xr[x_pos(k)];
        for (int row = 0; row < N; row++) {
            const int tile = row / 16, half = row >> 3 & 1, g = row & 7;
            const uint8_t* tw = w.p + (size_t)tile * (K / 64) * 512;
            uint32_t f = sum_start(G);
            for (int gr = 0; gr < G; gr++) {
                int c = 0;
                for (int k = gr * GRP; k < (gr + 1) * GRP; k++) { const uint8_t b = tw[(k >> 6) * 512 + (g * 4 + (k >> 2 & 3)) * 16 + (k >> 4 & 3) * 4 + (k & 3)]; c += (half ? (int)(int8_t)(b & 0xf0) : b & 15) * xv[k]; }
                const uint16_t* d = sc.p + ((size_t)tile * G + gr) * 32 + g * 4 + half * 2;
                const uint32_t two = d[0] | (uint32_t)d[1] << 16;
                f += term(MAGIC_BITS + (uint32_t)c, xs.p[(size_t)gr * ldt + t], half ? sc_hi(two) : sc_lo(two));
            }
            val[row][t] = sum_out(f, grid.p[row], a8_scale(amax.p[t]));
        }
        if (EPI == E_GLU) for (int c = 0; c < wide; c++) { const uint16_t v = __float2bfloat16(silu(val[c / 8 * 16 + c % 8][t]) * val[c / 8 * 16 + 8 + c % 8][t]).x; want[(size_t)t * ldy + c] = v; wam[t] = std::max(wam[t], fabsf(__bfloat162float({v}))); }
        else for (int r = 0; r < N; r++) want[(size_t)t * ldy + r] = __float2bfloat16(val[r][t]).x;
    }
    size_t d = 0, da = 0, dc = 0, first = 0;
    for (size_t i = 0; i < y.n; i++) if (want[i] != y.p[i]) { if (!d) first = i; d++; }
    if (EPI == E_GLU) for (int t = 0; t < T; t++) da += wam[t] != am.p[t];
    for (size_t i = 0; i < ctr.n; i++) dc += ctr.p[i] != 0;
    bad = d || da || dc || !rep.races.empty();
    if (quiet) return bad;
    printf("%s K %5d N %5d T %4d blocks %2d (full %d, %d units in %d parts, stay %d): %zu of %zu values, %zu largest, %zu counters wrong, %zu races  %s\n", EPI == E_GLU ? "glu" : "bf ", K, N, T, blocks, pl.full, pl.pieces / pl.parts, pl.parts, pl.stay, d, y.n, da, dc, rep.races.size(), bad ? "BAD" : "ok");
    if (d) printf("   first at token %zu column %zu\n", first / ldy, first % ldy);
    int shown = 0;
    for (auto& r : rep.races) if (shown++ < 4) printf("   race: %s with %s, %ld times\n", onhost::where(r.first.first).c_str(), onhost::where(r.first.second).c_str(), r.second);
    fflush(stdout);
    return bad;
}
static int one(const char* text, bool watch, int seed) {
    char e; int K, N, T, b, more;
    if (sscanf(text, "%c,%d,%d,%d,%d,%d", &e, &K, &N, &T, &b, &more) != 6) { printf("not a case: %s\n", text); exit(2); }
    if (e == 'g') return K == 512 ? run<E_GLU, 512>(N, T, b, more, watch, seed) : K == 2048 ? run<E_GLU, 2048>(N, T, b, more, watch, seed) : run<E_GLU, 6656>(N, T, b, more, watch, seed);
    return K == 512 ? run<E_BF, 512>(N, T, b, more, watch, seed) : K == 1024 ? run<E_BF, 1024>(N, T, b, more, watch, seed) : K == 4096 ? run<E_BF, 4096>(N, T, b, more, watch, seed) : run<E_BF, 19968>(N, T, b, more, watch, seed);
}
static int cases(const char* what, int seed, bool watch, const std::vector<const char*>& v) {
    int bad = 0;
    printf("== %s\n", what), rnd.seed(seed);
    for (const char* c : v) bad += one(c, watch, ++seed);
    return bad;
}
int main(int c, char** v) {
    if (const char* f = getenv("FAULT")) ring::fault = atoi(f);
    ring::late = getenv("LATE") != nullptr;
    int bad = 0, n = 0;
    if (c > 3) {
        const int seed = atoi(v[1]);
        rnd.seed(seed);
        for (int i = 3; i < c; i++, n++) bad += one(v[i], atoi(v[2]), seed + i);
        printf("%d of %d cases bad\n", bad, n);
        return bad != 0;
    }
    const std::vector<const char*> edges = {"b,512,256,65,1,0", "b,512,256,66,2,3", "b,512,512,127,4,0", "b,512,512,129,5,2", "b,1024,256,160,4,0", "b,1024,256,192,7,0",
                                            "g,512,256,65,1,0", "g,512,512,97,3,0", "g,2048,256,113,4,0", "g,2048,512,130,7,1", "b,4096,256,129,8,0", "b,4096,256,67,16,0"};
    const std::vector<const char*> races = {"b,512,512,129,3,0", "b,1024,256,193,2,0", "b,1024,512,100,4,0", "g,512,512,130,3,0", "g,2048,256,70,8,0", "b,4096,256,70,8,0"};
    const std::vector<const char*> lates = {"b,512,512,129,3,0", "b,1024,512,100,4,0", "g,2048,256,70,8,0"}, stays = {"b,1024,512,330,5,0"};
    n = (int)(edges.size() + races.size() + lates.size() + stays.size());
    bad += cases("edges of rows, units, pieces", 1, false, edges);
    bad += cases("race check", 11, true, races);
    ring::late = true, bad += cases("copies that land late, race check", 41, true, lates), ring::late = false;
    stay_bytes = 262144, bad += cases("some token tiles stay in L2", 21, false, stays), stay_bytes = STAY_BYTES;
    printf("%d of %d cases bad\n", bad, n);
    int wrong = !(a8_scale_q(INFINITY) != a8_scale_q(INFINITY));   // an FFN that has overflowed: no number, so that the row is reported (0 until 160fb0d18: wrong text without a word)
    for (uint32_t v = 0; v < 0x7f80u; v++) wrong += a8_scale(__uint_as_float(v << 16)) != a8_scale_q(__uint_as_float(v << 16));
    printf("a8_scale_q: %d of %d values wrong\n", wrong, 0x7f81), bad += wrong != 0;
    quiet = true;                                            // and does this test notice anything?
    int found = 0, planted = 0;
    for (int f : {1, 2}) for (const char* t : {"b,1024,512,100,4,0", "g,512,512,130,3,0"}) ring::fault = f, planted++, found += one(t, true, 31 + f) != 0;
    printf("faults put in on purpose: %d of %d found\n", found, planted);
    return bad || found != planted;
}
