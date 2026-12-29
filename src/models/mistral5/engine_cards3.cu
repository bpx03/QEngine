// The device code of Mistral 5 Nano for three cards (engine_cards.cuh): an object of the one library.
#include "engine_base.cuh"
#ifdef M5_XTAB                      // test builds: the table of places here too
#define M5_XTAB_ON 1
#endif
namespace m5 {
namespace cards3 {
constexpr int NG = 3;
#include "engine_cards.cuh"
}
std::unique_ptr<Engine::Impl> cards_new3(const Config& c) { return std::make_unique<cards3::CardsImpl>(c); }
}  // namespace m5
