// The device code of Mistral 5 Nano for one card (engine_cards.cuh): an object of the one library.
#include "engine_base.cuh"
#define M5_XTAB_ON 1   // the routed experts lie by a table of places (Shape::places, kernels/moe_tab.cuh)
namespace m5 {
namespace cards1 {
constexpr int NG = 1;
#include "engine_cards.cuh"
}
std::unique_ptr<Engine::Impl> cards_new1(const Config& c) { return std::make_unique<cards1::CardsImpl>(c); }
}  // namespace m5
