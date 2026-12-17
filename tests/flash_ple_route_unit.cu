// [qfn-ple-w8] CPU sentinel for the PLE launcher route (Worker::ple / Worker::ple_b) and the ngpu = 6 plan,
// linked against plan.cu like flash_tp5_plan_unit: no CUDA call, a real ctest entry that passes without a GPU.
// Pins the dispatch that the TP6 micro-window crash was: an INT8 checkpoint loads the PLE key / value into
// ple_key8 / ple_val8 only, the W4 pair stays empty (q null, n = k = 0), and a route that ignored the loaded
// weight sent gemm_w4 / gemv_w4h to a zero-block grid (rb = (0 + 31) / 32 = 0, tiles = 0 / 16 = 0): invalid
// argument, caught by the PCHK after ple. The W8 route must hold for prefill AND decode rows, whatever the
// QE_Q35 define says; the W4 routes only exist for a checkpoint that loaded them.
#include "flash/flash.h"
#include "flash/pp_plan.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#define require(ok, why) do { if (!(ok)) { std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,why); throw std::runtime_error(why); } } while (0)
using namespace flash;
int main() {
    try {
        // the INT8-checkpoint state after load_layer: the W8 pair loaded, the W4 pair default-empty
        W8 key8; key8.q = reinterpret_cast<const uint4*>(1); key8.s = reinterpret_cast<const bf16*>(1); key8.n = RW; key8.k = H;
        W4 empty;  // gemv.cuh: q = nullptr, s = nullptr, n = 0, k = 0 (what L.ple_key stays as on an INT8 checkpoint)
        require(!empty.q && empty.n == 0 && empty.k == 0, "empty W4 descriptor shape");
        require(ple_route(key8, true) == PleRoute::W8, "INT8 PLE prefill rows must take the W8 route (zero-block gemm_w4 otherwise)");
        require(ple_route(key8, false) == PleRoute::W8, "INT8 PLE decode rows must take the W8 route (zero-block gemv_w4h otherwise)");
        // the zero-block launches the crash was: an empty W4 grid at ANY rank count, prefill or decode
        require((empty.n + 31) / 32 == 0 && empty.n / 16 == 0, "empty W4 must yield a zero-block grid (gemm_cfg rb, gemv tiles)");
        // a BF16 / W4 checkpoint (no W8 pair): the prefill GEMM and the decode GEMV routes, by row kind
        W8 none;
        require(ple_route(none, true) == PleRoute::W4Gemm && ple_route(none, false) == PleRoute::W4Gemv,
                "W4 checkpoints keep the gemm_w4 (prefill) / gemv_w4h (decode) routes");
        // the loaded PLE shapes take a non-zero grid on the W8 route: key [RW x H], value [H x H]
        require(RW / 16 >= 1 && H / 16 >= 1 && RW % 16 == 0 && H % 16 == 0, "PLE W8 tiles are non-zero");
        // the ngpu = 6 plan the window ran (the PCHK printed ngpu=6): even TP6 splits, and 0 / 7 rejected
        for (int n = 1; n <= 6; ++n) {
            const auto plans = make_plan(n, std::vector<double>(n, 1.0));
            require((int)plans.size() == n, "one plan per rank");
            std::vector<int> qs(NQ);
            for (int r = 0; r < n; ++r) {
                const Plan& p = plans[r];
                require(p.q1 - p.q0 >= 1, "empty q range");
                for (int h = p.q0; h < p.q1; ++h) { ++qs[h]; require(q_owner(h, n) == r, "Q owner inverse"); }
            }
            for (int count : qs) require(count == 1, "Q split gap/overlap");
            if (n == 6) for (const Plan& p : plans) require(p.q1 - p.q0 == NQ / 6, "Flash-Next TP6 even q split");
        }
        for (int n : {0, 7}) {
            bool rejected = false;
            try { make_plan(n, std::vector<double>(n, 1.0)); } catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "invalid TP count accepted");
        }
        std::printf("flash_ple_route_unit: PLE route + ngpu=6 planning rules passed with no CUDA call\n");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "flash_ple_route_unit: %s\n", e.what()); return 1; }
}
