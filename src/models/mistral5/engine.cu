// Mistral 5 Nano engine: the host code of the one library, for any number of cards, and the kernels that do not depend on it. Pieces are included in a fixed order inside namespace m5; they are not
// standalone headers. The kernels for 1, 2, 3 and 4 cards: engine_cards1.cu .. engine_cards4.cu. See AGENTS.md.
#include "engine_base.cuh"

// The fatal paths of the common headers (memory_vmm.h, img_table.h: CUDA_CHECK, CHECK). This engine has no device watchdog (kernels/watchdog.cu):
// they throw like MCHECK, and the server library treats it as a stopped card (capi_srv.h)
[[noreturn]] void qe_fatal_cuda(int err, const char* file, int line) {
    char b[512];
    snprintf(b, sizeof b, "mistral5: CUDA: %s (%s:%d)", cudaGetErrorString((cudaError_t)err), file, line);
    throw std::runtime_error(b);
}
[[noreturn]] void qe_fatal_check() { throw std::runtime_error("mistral5: a check of a common header failed (the line before)"); }

namespace m5 {
#ifdef M5_TEST_MAP
#include "step_rank_map.cuh"
#endif
#include "step_vram.cuh"
#include "exchange_hop.cuh"
#include "load.cuh"
#include "load_place.cuh"
#include "moe_placer.cuh"
#include "step_pool.cuh"
#include "load_own.cuh"
#include "step_cache.cuh"
#include "step_graph.cuh"
#include "step_lane.cuh"
#include "step_sample.cuh"
#include "step_call.cuh"
#include "step_mtp_stat.cuh"
#include "step_mtp.cuh"
#include "step_batch.cuh"
#include "prefill.cuh"
#include "moe_promote.cuh"
#include "prefill_stage.cuh"
#include "prefill_lane.cuh"
#include "step_uneven.cuh"
#include "step_steer.cuh"
#include "step_taps.cuh"
#include "step.cuh"
#include "memory_need.cuh"
#include "step_profile.cuh"
#include "step_check.cuh"
#include "prefill_check.cuh"
#include "step_fault.cuh"
#include "step_rows_check.cuh"
#include "step_batch_check.cuh"
#include "step_mtp_check.cuh"
#include "step_sample_check.cuh"
#include "step_steer_check.cuh"

}  // namespace m5
