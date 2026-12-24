// The products of a step of 17 to 32 rows on one card, in the forms that won in tools/glimmer/round_bench.cu (bench/results/glimmer/round1_runs.md, R7 and R8):
//   o, down      8 tiles a round, a tile on two warps, 256 columns a stage, all loads of a stage in front of its products; at 25 to 32 rows the block's other warps copy the rows' bytes
//   first product  8 warps with a tile each, the same otherwise
// gate_up stays with the chunk kernel of step.cuh (it won at every number of rows). A step of 20 rows 20.54 -> 19.94 ms, of 24 rows 20.75 -> 20.31. At 25 to 32 rows
// 21.1 -> 20.7 ms: there a form bound by its own cycles loses at the engine's clock (down without helper warps: +0.4 to +0.7 ms), so forms are judged behind a load (GL_HEAT of the bench).
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "step_round.h"
#include "config.h"
#define GL_ROUND_PRODUCTS_ONLY
#include "kernels/step_round.cuh"

namespace gl {
namespace {
int round_bits() {
    static const int v = getenv("GLIMMER_ROUND") ? atoi(getenv("GLIMMER_ROUND")) : 63;   // 0: the kernels of step.cuh; bits 1 first product, 2 o, 4 down at 17 to 24 rows, 8, 16, 32 the same at 25 to 32
    return v;
}
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("round product: ") + cudaGetErrorString(e)); }
template <int NT, int W, int TW, bool HW = false> void go(cudaStream_t s, int dev, int sms, const Mat& m, const Act& x, void* y, int ldy, float* amax) {
    using P = RdShape<1, NT, W, 4, W * TW>;
    auto* k = k_round<1, NT, W, 4, E_BF, 0, false, TW, true, HW>;
    static bool set[16] = {};
    if (!set[dev & 15]) { ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM)); set[dev & 15] = true; }
    RoundP p;
    p.depth = 2;
    k<<<sms, P::TH, P::SMEM, s>>>(m, x, y, ldy, amax, p);
}
}  // namespace

bool round_product(cudaStream_t s, int dev, int sms, const Mat& m, const Act& x, int epi, void* y, int ldy, float* amax) {
    const int T = x.T, on = T <= 24 ? round_bits() : round_bits() >> 3;   // bits 1, 2, 4: 17 to 24 rows; 8, 16, 32: the same products at 25 to 32
    if (!on || epi != E_BF || T <= 16 || T > 32 || sms < 64) return false;
    const bool first = m.K == HID && m.N == RAW, o = m.K == 4096 && m.N == HID, down = m.K == FFN && m.N == HID;
    if (!((first && (on & 1)) || (o && (on & 2)) || (down && (on & 4)))) return false;
    if (m.N / 16 > 8 * sms) return false;                    // one round of 8 tiles an SM
    if (first) { if (T <= 24) go<3, 8, 1>(s, dev, sms, m, x, y, ldy, amax); else go<4, 8, 1>(s, dev, sms, m, x, y, ldy, amax); }
    else if (T <= 24) go<3, 8, 2>(s, dev, sms, m, x, y, ldy, amax);
    else go<4, 8, 2, true>(s, dev, sms, m, x, y, ldy, amax);   // four row tiles: the warps without a tile copy the rows' bytes (at the engine's clock the form without them loses)
    return true;
}
}  // namespace gl
