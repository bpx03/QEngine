// The choice between peer access (P2P) and pinned host memory for what travels between the cards. exchange_comm.cu
#pragma once
#include <cstddef>
#include <vector>
namespace m5 {
struct LinkPick { bool p2p, host, peers; };    // peers: peer access is switched on, so cudaMalloc memory of a card is mapped for all others, whichever way the rows go. p2p: prompts copy from card to card; host: the receive buffers of the decode steps lie in host memory. Each for itself: prompts can go through host memory
                                               // while the steps store into the peers' receive buffers. Prompts through host memory and `host`: the engine never touches a peer's memory
// dev: the card of every rank (step_rank.cuh); pulls: bytes of the copies from each peer in a block of a prompt chunk (Prefill::lane_pulls; empty: no prompts), small: the same for a short turn; both are timed.
// by_host: prompts through host memory, nothing is timed (Config::prompts_host). Logs the choice
LinkPick link_pick(int ng, int hidden, const int* dev, const std::vector<unsigned long long>& pulls, const std::vector<unsigned long long>& small, bool by_host);
// Do a card's routed experts lie in memory that only this card can see (a VMM range), instead of cudaMalloc? Always when some of them are in host RAM. On four cards with peer access also when all of them
// fit: cudaMalloc memory is mapped for every peer, and what a card can map has a limit of its own (4 x RTX 3080 20 GB, driver 615.71.09: about 10.5 GB a card with three peers), so the start ended with "out
// of memory" beside 9 GB of free VRAM (#191). No card reads another's experts. 2 and 3 cards stay as they are: nobody has met the limit there
inline bool experts_own_memory(int cards, bool peers, bool vmm, int hot, int all) { return hot < all || (cards == 4 && peers && vmm); }
constexpr const char* PEER_ROOM = "the room for memory that the other cards can reach is used up";   // in the message of a start that failed for that limit; capi.cpp then tries once more with Config::prompts_host
void* link_alloc(size_t bytes, int card);      // zeroed pinned host memory on the card's NUMA node, at the same address on all cards; throws
void link_free(void* p);
}  // namespace m5
