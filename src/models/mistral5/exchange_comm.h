// The choice between peer access (P2P) and pinned host memory for what travels between the cards. exchange_comm.cu
#pragma once
#include <cstddef>
namespace m5 {
struct LinkPick { bool p2p, host; };           // p2p: prompts copy from card to card; host: the receive buffers of the decode steps lie in host memory
LinkPick link_pick(int ng, int hidden, const int* dev);   // dev: the card of every rank (step_rank.cuh); logs it; with p2p false the engine never touches a peer's memory (QE_P2P=0: peer access is not even enabled)
void* link_alloc(size_t bytes, int card);      // zeroed pinned host memory on the card's NUMA node, at the same address on all cards; throws
void link_free(void* p);
}  // namespace m5
