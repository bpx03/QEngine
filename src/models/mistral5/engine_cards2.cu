// The device code of Mistral 5 Nano for two cards (engine_cards.cuh): an object of the one library.
#include "engine_base.cuh"
#define M5_SWAPS_MEMBER unsigned* hits = nullptr; const unsigned short* tie = nullptr;   // experts change places (Shape::swaps, kernels/moe_promote.cuh)
namespace m5 {
namespace cards2 {
constexpr int NG = 2;
#include "engine_cards.cuh"
}
std::unique_ptr<Engine::Impl> cards_new2(const Config& c) { return std::make_unique<cards2::CardsImpl>(c); }
}  // namespace m5
