// What a card holds: weights, scratch of a step, K/V pool. Included by engine.cu.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../common/memory_host.h"
#include "../../common/vram_free.h"
#include "attention_plan.h"
#include "config.h"
#include "drafter_basis.h"
#include "drafter_tree.h"
#include "engine.h"
#include "kernels/attention.cuh"
#include "kernels/attention_moves.cuh"
#include "kernels/drafter.cuh"
#include "kernels/drafter_head.cuh"
#include "kernels/drafter_pick.cuh"
#include "kernels/exchange.cuh"
#include "kernels/load_pack.cuh"
#include "kernels/prefill_chunk.cuh"
#include "kernels/prefill_products.cuh"
#include "kernels/sample.cuh"
#include "kernels/sample_cards.cuh"
#include "kernels/step_half.cuh"
#include "kernels/step_norm.cuh"
#include "kernels/step_products.cuh"
#include "kernels/step_quant.cuh"
#include "kernels/step_rows.cuh"
#include "kernels/step_stream.cuh"
#include "kv_copies.h"
#include "kv_pool.h"
#include "exchange_order.h"
#include "exchange_team.h"
#include "../../common/memory_vmm.h"
#include "vision.h"

namespace gl {

inline void ck(cudaError_t e, const char* file, int line) { if (e != cudaSuccess) throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + cudaGetErrorString(e)); }
#define GL_CK(x) ck((x), __FILE__, __LINE__)

struct Memory {                                              // of an engine, freed with it; the cards are filled by a thread each
    std::vector<void*> dev, pin;
    std::mutex m;
    void free_all() { for (void* p : dev) cudaFree(p); for (void* p : pin) cudaFreeHost(p); dev.clear(), pin.clear(); }
};
inline void keep(std::vector<void*> Memory::* v, void* p);
inline Memory*& memory() { static Memory* m = nullptr; return m; }   // of the engine that is being built or used
template <class T> T* dev_alloc(size_t n) { void* p; GL_CK(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 256))); keep(&Memory::dev, p); return static_cast<T*>(p); }
template <class T> T* pin_alloc(size_t n) { void* p; GL_CK(cudaHostAlloc(&p, std::max<size_t>(n * sizeof(T), 256), cudaHostAllocPortable)); keep(&Memory::pin, p); return static_cast<T*>(p); }
inline void keep(std::vector<void*> Memory::* v, void* p) { if (Memory* m = memory()) { std::lock_guard<std::mutex> l(m->m); (m->*v).push_back(p); } }
inline void lose(std::vector<void*> Memory::* v, void* p) { if (Memory* m = memory()) { std::lock_guard<std::mutex> l(m->m); std::erase(m->*v, p); } }
inline void dev_free(void* p) { lose(&Memory::dev, p); cudaFree(p); }
inline void pin_free(void* p) { lose(&Memory::pin, p); cudaFreeHost(p); }

struct Layer {
    Mat qkvg, o, glu, down;
    const float *in, *post_att, *pre_ffn, *post_ffn;         // 1 + norm weight
};

static_assert(TREE_BRANCHES == TAIL_COPIES, "a private copy per branch");
constexpr int MAX_TWICE = TREE_BRANCHES * D_B;                // a branch has up to 16 ancestors: only the first one goes on behind the drafter's places
constexpr size_t WS_BYTES = PF_WS;                            // partial units of the chunk products
// GLIMMER_KEEP_GB="a,b,c": card memory that stays free for other programs (a desktop: the Windows launcher puts 1.5 on a card that drives a display). The K/V pool of a card, the
// copies of old keys and the image tower's memory on card 1 keep it (Card::keep). Whose value is whose: keep_of, exchange_cards.h
inline const std::vector<double>& keep_list() {
    static const std::vector<double> v = [] {
        std::vector<double> r;
        const char* p = getenv("GLIMMER_KEEP_GB");            // GB of a card left free for other programs, one value a card in the order of --devices; at least 0.6
        for (; p && *p; p = strchr(p, ','), p = p ? p + 1 : nullptr) r.push_back(atof(p) * 1e9);
        return r;
    }();
    return v;
}
// Windows: commit (RAM + pagefile) that is left: WDDM charges every byte of card memory to it, and past it any allocation fails, also the
// server's threads. Elsewhere no such limit. What a system-managed pagefile can still grow by is in it (src/compat/win/qe_win_commit.h). commit_margin: left for the server, CUDA graphs, the spare host slabs and the image tower (its pinned
// weights, its buffers on each card); measured behind the pools at the start: 3.2 / 3.9 / 4.6 GB on 1 / 2 / 3 cards, so the margin is 3 GB + 0.8 GB a card
inline double commit_left() {
#ifdef _WIN32
    return (double)qe_win_commit_free(nullptr);
#else
    return 1e30;
#endif
}
inline double commit_margin(int cards) { return 3e9 + 0.8e9 * cards; }
// Behind the start: host copies of idle conversations stop where 3 GB are left (the image tower's weights, read at the first image, take 1.7 of them), pages that the K/V pool
// takes back and the tower's chunks, which the start had counted in, where 1 GB is
constexpr double COMMIT_COPIES = 3e9, COMMIT_LEAST = 1e9;
inline bool commit_short(double bytes) { return commit_left() < COMMIT_COPIES + bytes; }   // for so much more of host copies
// GLIMMER_EMBED_VRAM=1: the embedding (0.69 GB) on every card instead of in pinned host memory, which the system can never page out; the K/V pool of each card
// is smaller by as much (one 24 GB card: 157,696 of 1,329,664 positions). Speed and tokens the same. Windows default: 1 on one card below 48 GB of RAM, else 0
inline bool embed_on_cards(int cards) {
    static const int v = [] {
        const char* e = getenv("GLIMMER_EMBED_VRAM");         // 1: the token embedding (0.69 GB) on every card, 0: in pinned host memory
        return e && *e ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    if (v >= 0) return v;
#ifdef _WIN32
    return cards == 1 && qe_hostmem::total() < (size_t)48e9;
#else
    (void)cards;
    return false;
#endif
}
constexpr int PLAN_SLOTS = 4;                                 // steps that may be queued: their plans live until the cards have read them

// The step's tables, one block copied to the card before its first kernel
struct StepTables {
    int *ids, *sel, *before, *off[3], *off0;                 // attention plans: window, global, global of the selected rows; off0: rows are only stored
    AttSeg* seg[3];
    AttSplit* split[3];
    AttTok *tok, *tok_sel;
    int2* twice;                                             // [MAX_TWICE], AttP::twice
    int segs;                                                // entries of each seg
    SteerRow *steer, *steer_sel;                             // by row; by selected row
    WzP* wz;                                                 // the window layers' plan of k_winzero, when the step is one that it takes
    uint32_t* copies;                                        // [COPY_PLACES]: of fronts, card 1 only; behind `plain` bytes
    size_t bytes, plain;
};
constexpr size_t COPY_PLACES = 8192;                          // copies that a step of up to 64 rows can name: 2M positions of history

constexpr int D_RAW = (HEADS + 2 * D_KV) * 128, D_ROWS = PASS_ROWS, D_CTX = 512;   // the drafter: q, k, v rows; rows of a pass (its conversations: pass_blocks); context rows of a pass
static_assert(D_B == DRAFTS + 1);

struct DraftLayer {
    Mat akp[2], mkp[2], qkv, o, glu, down;                   // akp, mkp: kernel projections of the two convolutions, on 8 bits, on 4: one of them, both with Config::arms
    const float *in, *post, *qn, *kn;
    const bf16 *aconv, *mconv;                               // base kernels [input, output][tap][HID]
};
struct Drafter {
    bool on = false;
    int kv0 = 0, nkv = D_KV;                                 // K/V heads of this card; its rings: [layer][head]
    int rows_before = 0;                                     // of the pass before
    bf16* feat = nullptr;                                    // several cards: [context row][HID], sums of the feature projection
    Mat fc[TAPS], selh;                                      // feature projection by tap; hidden projection of the selector
    const float *hidden_norm = nullptr, *norm = nullptr;
    DraftLayer layers[D_LAYERS];
    Codebooks books{};
    float* h = nullptr;                                      // [row][HID]
    bf16 *x = nullptr, *dyn = nullptr, *y = nullptr, *hp = nullptr;
    Int8Rows q8{};
    bool screened = false;                                   // else the drafts read the whole head; the same on all cards
    Mat basis{}, screen{};                                   // [SCREEN_RANK][HID]; this card's slice of the head in it, [tokens][SCREEN_RANK]
    bf16* low = nullptr;                                     // [row][SCREEN_RANK]
    Int8Rows low8{};
    int *list = nullptr, *count = nullptr;                   // the screen's best tokens of a place [PICK_MOST], how many
    float* gmx = nullptr;                                    // [place][S_NG] largest score of every 64 tokens (k_pick_max)
    float* top = nullptr;                                    // [place][D_LISTS][16]
    int* cand = nullptr;
    Choices* out = nullptr;                                  // pinned, by block
};

struct Slot {
    int n = 0;                                               // positions that have pages
    std::vector<uint32_t> pages[KV_HEADS], ring, dring;      // global pages by K/V head; window rings; the drafter's
    float *bias = nullptr, *bias_h = nullptr;                // [VOCAB], when a reply first needs them; host copies
    uint16_t *count = nullptr, *count_h = nullptr;
    uint32_t *pt = nullptr, *rt = nullptr, *drt = nullptr;   // device tables [K/V head][PT_N], [window layer * 2 + K/V head], [drafter layer * 8 + K/V head]
};

// What travels between the cards in a gathered step (kernels/exchange_link.cuh), by layer: the attention's output, o's and down's output rows, the FFN's
// largest values and INT8 rows
enum { X_ATT, X_O, X_TOP, X_FFN, X_DOWN, X_CTX, X_GATE, X_KINDS };   // X_CTX: features of the drafter's context rows, once per step; X_GATE: gates for the cards with a K/V head
constexpr int GATE_ROWS = 32;                                // up to so many card 1 computes the gates: beyond, they arrive later than the attention needs them (one link for two cards)
constexpr int HALF_ROWS = 16;                                // beyond, the tiles on a part of the SMs take longer than the launches they save
constexpr int RANGE_MIN = 113;                                // rows from which on a chunk is cut by tokens instead (prefill_ranges.cuh): a third of a matrix takes tiles of 128 for them
constexpr size_t X_ROW_B[X_KINDS] = {4096 * 2, HID * 2, NG_MAX * 4, FFN, HID * 2, HID * 2, KV_HEADS * GATE_H * 2};
constexpr int MARKS = 1024;                                  // events of a card, more than a prompt chunk needs
constexpr int X_INST[3][X_KINDS] = {{1, 1, 2, 1, 1, 2, 1}, {2, 2, 4, 2, 2, 4, 2}, {5, 5, 5, 5, 5, 0, 0}};   // instances that take turns: P2P, host memory, there the drafter's (5 layers)

struct Card {
    int dev = 0, sms = 82, rank = 0;
    double keep = KEEP_LEAST;                                // bytes that stay free for other programs (GLIMMER_KEEP_GB)
    int kv0 = 0, nkv = KV_HEADS;                             // K/V heads it holds for the global layers and computes in a gathered step
    int g0 = 0, gn = 0;                                      // K/V heads whose gates it computes (Impl::gates): card 1 of three both, card 1 of four head 0, card 2 head 1
    bool whole = true;                                       // all weights: it can take ranges of a prompt. Else only its rows of the matrices
    bool rings() const { return whole || nkv; }               // it has window rings
    int R = 0;                                               // rows its buffers hold
    bool several = false;                                    // the engine runs on more than one card
    cudaStream_t s = nullptr, copies = nullptr;
    cudaEvent_t step_ev = nullptr, copy_ev = nullptr;
    char* tables_h[PLAN_SLOTS] = {};
    cudaEvent_t tables_ev[PLAN_SLOTS] = {};
    int tables_at = 0;
    int rows_before = 0;                                     // of the gathered step before
    std::map<int, cudaGraphExec_t> graphs;                   // of steps up to 64 rows, by rows; of the drafter: -blocks
    unsigned stall = 0;                                      // tests: state of the random delays, 0: none
    // prompt chunks by token ranges (prefill_ranges.cuh). Rows of the whole chunk: k and v by window layer (and the last one); q, gate, k, v and output of this
    // card's K/V head; the output columns of the heads of other cards; residual rows with a wanted result
    cudaStream_t xs = nullptr;                               // copies to other cards
    cudaEvent_t marks[MARKS] = {};
    cudaEvent_t clock[2] = {};                                // around the FFN of a layer of the last chunk, `clock_rows` rows (0: read)
    int clock_rows = 0;
    double took = 0., pace = 1.;                             // its time over the expected one; over the fastest card's
    unsigned mark_at = 0;
    bf16 *kvw = nullptr, *gq = nullptr, *ga = nullptr, *gr[KV_HEADS] = {};
    float* hw = nullptr;
    char* words[X_KINDS] = {};                               // receive rows [instance][row] (P2P)
    // weights
    std::vector<Layer> layers;
    Mat head{};
    const float* final_norm = nullptr;
    EmbedTable emb{};
    // scratch of a step
    float *h = nullptr, *amax_o = nullptr, *amax_f = nullptr;
    unsigned* ready = nullptr;                                // [2 halves of a layer][2]: gates of k_half
    char* scratch = nullptr;                                  // of its dry passes
    char* hwords = nullptr;                                   // kernels/step_stream.cuh: bf16 columns of h, [tile of 8 columns][H_ROWS][16 bytes]: this card's, with P2P the others' of the first wave
    SyncSet* sync = nullptr;                                  // [2], they take turns; so do the places of the sums
    uint4* sums[2] = {};
    Int8Rows x{};                                            // input of qkvg, glu, head
    bf16 *raw = nullptr, *ao = nullptr, *ffn = nullptr, *y = nullptr, *tap = nullptr;   // tap: [row][TAPS][HID]
    int8_t *ao8 = nullptr, *ffn8 = nullptr;
    float *ao_s = nullptr, *ffn_s = nullptr, *logits = nullptr;
    uint4* ws = nullptr;
    unsigned* ctr = nullptr;
    float4* rope = nullptr;
    float* inv = nullptr;
    AttP att{};
    int qtiles = 0;                                          // row tiles att.q8 and att.qs hold, all K/V heads together
    char *tables = nullptr, *block_tables = nullptr;         // device copies of StepTables: steps and context rows; the drafter's blocks
    SampleRow *smp = nullptr, *smp_h = nullptr;               // of the sampled rows; host copy
    float* vectors = nullptr;                                 // steering
    float* held_max = nullptr;                                // [slot]: largest values of those rows' INT8 form, NaN: not finite
    float* zmax = nullptr;                                    // [wanted row]: largest values of the head's input rows, NaN: not finite
    float *held = nullptr, *one = nullptr;                    // [slot][VOCAB]: logits of a prompt's end; [VOCAB]: the copy a rule works on
    uint32_t* masks = nullptr;                                // pinned [slot][8][VOCAB / 32]
    Drafter d;
    int* chosen = nullptr;                                    // pinned: tokens of the sampled rows
    // K/V
    KvPool pool;
    qe_vmm::Range vm;                                         // its memory; empty: one block that never changes
    uint32_t pages0 = 0;                                     // of the pool at the start
    size_t top = 0;                                          // bytes the pool may have mapped, less than its range: the graphs have the rest (0: all)
    int calm = 0, press = 0, eased = 0;                      // looks in a row that found room for the pool to grow; that found too little free memory; enough of it since
    double aim = 0, free0 = 1e18;                            // free bytes wanted now; the least there was beside the whole pool
    std::vector<Slot> slots;
};

// where the pieces of 128 values lie in the raw rows (config.h, RAW): of both K/V heads, of one (its RAW_H rows)
constexpr AttAt RAW_ALL{{16, 36}, {0, 52}, {32, 34}, {33, 35}}, RAW_HEAD[2] = {{{16}, {0}, {32}, {33}}, {{2}, {18}, {0}, {1}}};
struct RowPlace { int slot, first, pos, copy; };              // of a row of a step with trees: its run's first position, its own, its private copy (0: none)
constexpr int IMG_REST_MS = 1500;                             // longer than the memory guard's second and than a refused start waits for its next try (server/core/generator.py: 0.5 s)
struct Tower {                                                // vision_work.cuh
    std::unique_ptr<glv::Vision> v;
    int max_tokens = 0;
    int n = 0, rank[NG_MAX] = {};                            // its cards: cards[rank[i]], card 0 first
    uint32_t first[NG_MAX] = {}, pages[NG_MAX] = {};         // the stretch of the pool it has on each, 0: none
    size_t copies_bytes = 0, copies_had = 0;                 // card 1 of three: its block at the end of the copies of old keys, 0: none; what was mapped there before
    int shut[NG_MAX] = {};                                   // calls for which a card is left out: it had no block after all
    cudaEvent_t slice[NG_MAX][2] = {};                       // ends of its last two slices of work, by card
    int at = 0;
    // It begins no new pass before these times: somebody waits for the memory that it works in. [0] the memory guard, for another program: only time ends that rest;
    // [1] a start or a reply that needs `want` pages: a start that got as many ends it, a smaller one does not
    std::chrono::steady_clock::time_point until[2]{};
    int want = 0;
    void rest(int pages = 0) {                               // 0: the memory guard
        const auto now = std::chrono::steady_clock::now();
        if (pages) want = now < until[1] ? std::max(want, pages) : pages;
        until[pages != 0] = now + std::chrono::milliseconds(IMG_REST_MS);
    }
    void got(int pages) { if (pages >= want) until[1] = {}; }
    bool rests() const { return std::chrono::steady_clock::now() < std::max(until[0], until[1]); }
};

class Packer;
struct Range { int card, t0, n; };                            // rows [t0, t0 + n) of a chunk
struct PlanAt { const int* off; const AttSeg* seg; const AttSplit* split; const AttTok* tok; };   // an attention launch's tables on the card
struct FrontRun { int halves = 0, most = 1 << 30; std::vector<uint32_t> at; };   // AttRun::front, front_most; places of the copies, [page * 2 + K/V head]
struct Fronts {                                               // kv_fronts.cuh
    bool can = false;
    FrontSet set;
    KvCopies copies;
    qe_vmm::Range vm;                                         // their memory on card 1
    int pause = 0;                                            // looks until it may grow again
    int idle = 0; long seen = 0;                              // looks since a chunk or a step last had fronts; how many of them had at the last look
    bf16* q = nullptr; char* out = nullptr;                   // card 1, chunks: [K/V head][row][RAW_H]; [K/V head][fold, first half][row][FRONT_B]
    char *words = nullptr, *in[KV_HEADS] = {};                // steps: q rows on card 1; fronts on the card of each head
    cudaEvent_t sent[KV_HEADS] = {};                          // behind the last copies, by the head they are of
    bool any[KV_HEADS] = {};
    int halves = 0;                                           // of the last chunk
    unsigned dice = 0;                                        // FrontSet::shake
    double bytes = 0;                                         // of copies sent for it
    long chunks = 0, steps = 0, shifts = 0;                   // so far with fronts; copies sent
};
struct Engine::Impl {
    Config cfg;
    int ng = 1;
    Card cards[NG_MAX];
    Card& c = cards[0];                                      // drafter, logits, sampling
    const int blocks = pass_blocks;                          // of a pass of the drafter: its tables and results have room for them
    bool p2p = false;                                        // the cards reach each other's memory
    char *host_words[X_KINDS] = {}, *draft_words[X_KINDS] = {};   // without P2P: [instance][row], for all cards; the drafter's
    struct Shares { int o[NG_MAX + 1], glu[NG_MAX + 1], down[NG_MAX + 1], head[NG_MAX + 1]; } shares{};   // of a gathered step, in units of 16 columns (Link::at); head: tokens
    HeadWords head_words{};
    std::vector<int> synced;                                 // [slot]: the window rows before this position lie on all cards, both K/V heads
    Memory mem;
    Tower tower;
    const void* const** slabs = nullptr;                     // pinned: address of the tower's row table, null before the first image
    char* borrow(Card& k, size_t bytes, uint32_t& first, uint32_t& pages);   // one stretch of the pool of the current card, null: too few free pages
    size_t copies_room();                                    // vision_work.cuh: card 1's memory for the tower
    char* borrow_copies(size_t bytes);
    void return_copies();
    bool tower_back(int i);
    bool clear(Card& c, uint32_t first, uint32_t n);         // memory_guard.cuh
    uint32_t map_pool(Card& c, size_t bytes);
    bool pool_leaves(bool all);                              // memory_guard.cuh: at the start, for the graphs
    int nwant = 0;                                           // wanted rows of the last step
    int logit_rows = 0;                                      // rows the logits buffer holds
    float* logits_h = nullptr;

    explicit Impl(const Config& c);
    void start();
    int step_rows = 0;                                       // rows of the last step
    std::vector<RowPlace> places;                            // of those rows, if the step had a tree
    void tails(Card& c, const std::vector<RowPlace>& w, bool back);

    void sample(float* z, const float* amax, std::vector<SampleRow>& rows, std::vector<int>& out);
    void load(Card& c);
    void open_links();
    void choose_parts();
    void read_pace();
    // three cards: card 1 has no K/V head and computes the attention's gates for the others, which need them last (if it has all weights). Four: cards 1 and 2, a head each (Card::g0, gn)
    // Decided once per step, never by layer: in host memory a step without gates leaves their words as the one before
    bool gates = false;
    int rows_cols = ROWS_COLS;                               // one card: steps of up to so many rows cut the INT8 rows behind gate_up by columns over all SMs (kernels/step_rows.cuh); 0: never. GLIMMER_ROWS
    bool zero_told = false;                                  // its first use has been printed
    int zero_lo = 0, zero_hi = 1 << 20;                      // measurements: only in these window layers
    int zero_rt = 0, zero_ga = WZ_GA;                        // its pieces' row tiles and its form (wz_plan)
    int halves = HALF_ROWS;                                  // three cards with P2P: steps of up to so many rows run a layer in halves (kernels/step_half.cuh); 0: never. GLIMMER_HALVES
    int least_sms = 1 << 30, most_sms = 0;                   // of all cards
    bool streams = false;                                    // several cards with P2P: there is memory for the products behind the attention as one launch (kernels/step_stream.cuh). GLIMMER_ONE
    bool streamed(int rows) const { return streams && rows <= std::min(now.one, 32) && rows >= std::max(now.from, 1) && rows <= least_sms; }   // decided once per step, the same on all cards
    int stream_waves(const Card& c, int which, int rows, Wave* w) const;
    Tune now, was;                                           // now: in use; was: as the start decided it
    bool halved(int step_rows) const;                        // decided once per step, the same on all cards
    bool gated(int step_rows) const { return gates && step_rows <= GATE_ROWS; }
    struct RawForm { int row0, n; AttAt at; };                // this card's rows of the first product in a gathered step, and where the pieces lie in them
    RawForm raw_form(const Card& c, bool gated) const;
    char* gate_words(const Card& at, int layer, bool old = false) const;   // [row][K/V head][GATE_H], where card `at` reads them
    int whole_cards() const { int n = 0; for (int r = 0; r < ng; r++) n += cards[r].whole; return n; }
    Link link(const Card& k, int kind, int layer, const int* at, bool drafter = false) const;
    // host memory: a card's own words, all or (layer >= 0) those that the exchanges of that layer clear; of the target's layers, DRAFTER, or of X_CTX
    enum Whose { TARGET, DRAFTER, CONTEXT };
    // part: of the target's layers only those sent before a layer's largest values (EARLY: attention, gates, o), or the others (LATE)
    enum Part { ALL, EARLY, LATE };
    Clear own_words(const Card& k, int layer, Whose w = TARGET, Part part = ALL) const;
    Routes via = choose_routes(1, nullptr, nullptr);         // GLIMMER_ROUTE: the card that passes a card's words on to the third one; -1: they go to both directly
    void store_rates(bool first, const bool (&to)[NG_MAX][NG_MAX], double* rate);   // bytes a tick, all cards at once
    void open_routes();
    int link_pace();                                         // Tune::space by the measured rate of the links
    void each(const std::function<void(Card&)>& f) { team.run([&](int r) { f(cards[r]), submit(cards[r]); }); }   // on every card, by its own host thread
    // Windows (WDDM) keeps launches back until a batch of them is full: a card would wait for rows that another one has not been told to compute. Asking for a stream's state sends them
    // off. submit_all: behind what one thread launched on every card
#ifdef _WIN32
    static void submit(const Card& k) { for (cudaStream_t s : {k.s, k.copies, k.xs}) if (s) (void)cudaStreamQuery(s); }
    void submit_all() { for (int r = 0; r < ng; r++) on(cards[r]), submit(cards[r]); on(c); }
#else
    static void submit(const Card&) {}
    void submit_all() {}
#endif
    void on(const Card& k) const { GL_CK(cudaSetDevice(k.dev)); }
    void load_drafter(Card& c, Packer& pk);
    void load_screen(Card& c, Packer& pk, uint64_t mark);     // mark: of the drafter's checkpoint (drafter_basis.h)
    int draft_head(Card& c, int T, int B);                   // the best tokens of every place, on card 0; in so many lists of 16
    void draft(const std::vector<Block>& blocks, int first, int B);   // a pass; its results from d.out[first] on; B: rows of a block
    void draft_blocks(Card& c, std::vector<AttRun> runs, const std::vector<int>& slot, const std::vector<int>& ids, int first, int B);
    void draft_attend(Card& c, int l, const bf16* raw, bool store, const StepTables& D, const int* off, const AttTok* tok, bool dec);
    struct Context;
    void context_rows(const Context& x);
    std::vector<Order::Use> draft_uses(const Card& c, const std::vector<AttRun>& runs, const std::vector<int>& slot, bool read) const;
    void features(Card& c, const int* sel, int r, int n, bool gathered);
    int ctx_uses = 0, ctx_rows[X_INST[1][X_CTX]] = {};       // uses of X_CTX; rows of the last ones
    void replay(Card& c, int key, const std::function<void()>& launch);
    void window(int slot, int pos, const std::vector<char*>& units, bool save);
    void page(int slot, int page, char* const* units, bool save);
    char* next_tables(Card& c);
    void upload(Card& c, char* host, char* card, size_t bytes);
    void attention_launch(Card& c, bool global, bool dec, const AttP& a, int format, int keys = KEYS_ALL);   // format: KvFormat of the keys
    void alloc(Card& c);
    void alloc_pool(Card& c);                                // its K/V pool: behind alloc of every card (Windows: by the commit that is left)
    double commit_cap = 0, commit_seen = 0;                  // Windows: bytes of K/V pool a card may take by the commit left (0: no such limit); the commit left then
    StepTables tables(char* base, int rows, int segs) const;
    void product(Card& c, const Mat& m, const Act& x, int epi, void* y, int ldy, float* amax_out);
    void note_product(const Card& c, const Mat& m, const Act& x, int epi, const void* y, int ldy, const float* amax_out);
    Fronts front;
    Card& key_card(int h) { return cards[h * (ng - 1)]; }   // that of K/V head h
    int front_parts() const { return MAX_PARTS + (int)((size_t)cfg.max_rows * FFN * sizeof(bf16) / PART_B); }   // room for parts behind a front: into the FFN's rows, which nobody needs during an attention
    void open_fronts();
    bool more_copies();
    void give_copies();
    int copies_of(const Run& r, int pages, std::vector<uint32_t>& at, bool use);
    int send_copies(const Run& r, int pages, std::vector<uint32_t>& at, bool evict = true);
    int step_halves() const { return front.set.halves ? front.set.halves : (int)lrint(0.65 * att_set.segs); }   // 6 1/2 of 20 segments: both sides of a step fit one round of the SMs
    void after_copies(Card& c, cudaStream_t s);
    void shake_fronts();
    void sync_copies();
    void front_launch(Card& k, int l, const PlanAt& p, const bf16* q, char* words, char* const out[KV_HEADS], size_t half, int T, const std::vector<FrontRun>& fr);
    struct Step;                                             // rows of a step, the same on all cards (step.cuh)
    void keep_copies(const Step& s);
    std::vector<Range> choose_fronts(const Step& s, std::vector<FrontRun>& fr);
    bool step_fronts(const Step& s, std::vector<FrontRun>& fr);
    void compute(Card& c, const Step& s);
    struct AttRows;
    struct Rows;
    void attend(Card& c, int l, const AttRows& r, bool dec);
    void stream_layer(Card& c, int l, const Rows& r, const float* next);
    void block(Card& c, int l, const Rows& r, const float* next);
    void head_of(Card& c, int rows, int want0);
    void head_rows(Card& c, const Int8Rows& x, int rows, int first);
    void whole_rows(int first, int n);
    void alloc_ranges(Card& c);
    std::vector<Range> cut_ranges(const Step& s, const std::vector<int>* front = nullptr, double* ms = nullptr, bool even = false) const;   // front: key tiles of card 1's fronts, by run; even: as if the cards were equally fast
    void forward_ranges(const Step& s);
    void sync_window(int slot, int pos, std::vector<cudaEvent_t>& arrived);
    std::unique_ptr<Order> order;                            // tests: GLIMMER_ORDER
    void note(cudaStream_t s, const char* what, const std::vector<Order::Use>& u) { if (order) order->launch(s, what, u); }
    void joined(cudaStream_t s) { if (order) order->joined(s); }
    std::vector<Order::Use> kv_uses(const Card& c, int l, const Step& st, int from, int to, bool read) const;
    cudaEvent_t mark(Card& c, cudaStream_t s);
    void wait(Card& c, cudaStream_t s, cudaEvent_t e);
    void after(Card& c, cudaStream_t s, cudaEvent_t e, cudaStream_t first);   // s waits for what `first` has so far
    cudaEvent_t send(Card& a, const void* src, Card& b, void* dst, size_t bytes, cudaEvent_t ready);
    std::vector<Range> last_ranges;                          // of the last forward, if it was a chunk by ranges: who has the drafter's inputs of its rows
    void forward(const std::vector<Run>& runs);
    int att_at[NG_MAX + 1] = {};                             // the attention's output by card, in units of 16 columns
    Team team;                                               // last: its threads end first
};

}  // namespace gl
