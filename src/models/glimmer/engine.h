// Muse Glimmer 1.5 30B: the engine as main.cpp and the C API see it. No CUDA types.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "sample_rule.h"

namespace gl {

struct Config {
    std::string model;                                       // directory of the INT4 checkpoint
    std::string drafter;                                     // directory of the drafter; empty: <model>-assistant, "off": none
    bool raw_embedding = true;                               // the drafter reads token embeddings without the target's norm
    int block = 0;                                           // tests: rows of a drafter's block (8, 12, 16), 0: by the number of conversations
    std::vector<int> devices{0};
    std::vector<int> named;                                  // the cards as the user named them, where `devices` is a choice of them in another order (choose_cards): GLIMMER_KEEP_GB goes by these. Empty: devices
    int slots = 16;                                          // conversations with K/V on the cards
    int max_rows = 2048;                                     // rows of a step (prompt tokens and drafts of all conversations)
    double pool_gb = 0;                                      // K/V pool per card, 0: what is free, less a margin
    bool arms = false;                                       // measurements: what Engine::tune changes is loaded in all its forms
};
// What a start decides and a measurement compares in one process (glimmer_run --arms). -1: as at the start
struct Tune {
    int kp4 = -1;                                            // the drafter's kernel projections on 4 bits, 0: on 8
    int screen = -1, pick = -1;                              // 0: the drafts read the whole head; tokens of a place (one card) or of a slice whose logits are exact
    int segs = -1, shared = -1;                              // attention_plan.h, AttSet. Other segments: other bits
    int chunk = -1, ranges = -1;                             // 0: prompt products by tiles only (kernels/prefill_products.cuh), same bits; rows from which on several cards cut a chunk by tokens (RANGE_MIN)
    // the drafter's head (kernels/drafter_pick.cuh), same drafts: blocks a place that read the screen's scores (0: one, k_pick); rows of the head at once in the exact logits with
    // one barrier a block (0: k_exact)
    int dpick = -1, dexact = -1;
    int zero = -1;                                           // rounds of one conversation of up to so many rows have their window attention by k_winzero (kernels/attention_zero.cuh): one card 32, three
                                                             // with P2P 32; 0: never. GLIMMER_ZERO
    // several cards with P2P, kernels/step_stream.cuh: steps of `from` to `one` rows run the products behind the attention in that form (one = 0: none)
    int one = -1, from = -1;
    int apart = -1;                                          // three cards, steps of up to 16 rows (kernels/step_half.cuh): 1: down begins with this card's columns of h, the others come part by part; 0: with all of them
    int help = -1;                                           // three cards, up to 16 rows: 1: the block's warp without a tile asks for the rows and their sums for all its tiles (kernels/step_early.cuh)
    int gates = -1;                                          // three cards, up to 16 rows: 1: card 1 computes the next layer's gates in the launch of down, its tiles send them (kernels/step_half.cuh)
    int near = -1, space = -1;                               // down begins with the columns of h that are on the card; pace of what travels then: cycles between two stores of an SM, times rows (0: a full link)
    int pace = -1, ahead = -1, far = -1, hold = -1;          // weights asked for before the rows are there: loads on their way for each loading warp (0: all at once), groups ahead at most, more of them in L2, not before the launch in front is through
    int waves = -1, wo = -1, wd = -1, shape = -1;            // waves of gate_up, o, down; digits of `kind` in unit_shape (step_plan.h) for o, gate_up, down, first product, from the right
};

struct SteerRow { int vec = -1, mode = 0, lo = 0, hi = -1; float scale = 1.f; };   // a selection of src/common/steer.h; vec -1: none
struct Run {                                                 // consecutive tokens of one conversation in a step
    int slot;
    int pos;                                                 // position of the first; all earlier ones are in the K/V cache
    const int* ids;
    int n;
    int want;                                                // the last `want` rows need logits (0: none)
    SteerRow steer = {};                                     // of all its rows
    // A tree of drafts: the row of the run that each row follows (parent[0] = -1, else an earlier one). A row that does not follow the one before it
    // starts a branch. All rows wanted. The K/V of the first chain is the conversation's, a branch's only after accept(). null: one chain
    const int* parent = nullptr;
};
constexpr int TREE_BRANCHES = 24;                             // branches of a step beside each run's first chain

struct Sampling { float temperature = 1.f, top_p = 0.95f, min_p = 0.f; int top_k = 64; uint64_t seed = 0; };   // temperature 0: greedy

constexpr int DRAFTS = 15, CANDS = 16;                        // places the drafter proposes tokens for; candidates of a place
struct Choices {                                             // what the drafter says about the places behind a token (drafter_tree.h)
    int id[DRAFTS][CANDS];                                   // candidates
    float first[CANDS], next[DRAFTS - 1][CANDS][CANDS];      // scores (natural logarithm, no common zero): of place 0; of place j + 1 behind candidate a of place j
    int places = DRAFTS;                                     // of how many places: fewer with five and more conversations at once, 0: no drafter pass was made
};
struct Block {                                               // drafts for one conversation
    int slot;
    int pos, token;                                          // the last token and its position; it is not computed yet
    int row, n;                                              // rows [row, row + n) of the last step hold positions pos - n .. pos - 1: new context
    const int* rows = nullptr;                               // [n] those rows, if they do not follow each other (a tree's path)
};

constexpr int GRAPH_ROWS = 64;                                // steps up to here run as CUDA graphs, if all their rows are wanted; they read the weights once

// Three cards: card 1 takes the oldest keys of long histories (kv_fronts.cuh). Everything here keeps the bits
struct FrontSet {
    int chunks = 0, steps = 0;                               // in prompt chunks; in steps of 17 to 64 rows (with P2P)
    int least = 20480;                                       // conversations with so many positions; a chunk then has fronts if the cut model says that it gains 3 %
    int least_step = 53248, step_work = 3600;                // the same for steps, and 1,000 rows x positions of a step: fewer do not pay for the way of the fronts (measured: 64 rows from 57K on, 17 from 190K)
    int halves = 0;                                          // card 1 takes so many halves of the (20) key segments; 0: chunks by the cut model, steps 6 1/2 segments
    int idle = 120;                                          // looks (about a second each) without a use of the copies until all of them go: 200K tokens are back in 12 ms
    int shake = 0;                                           // tests: before every chunk and step another share at random, copies are lost, their area shrinks and grows
};

struct Gpu;
std::vector<Gpu> gpus(const std::vector<int>& asked, int& present);   // what CUDA says about these cards (exchange_cards.h)
bool embedding_on_cards(int cards);                          // does the embedding lie on the cards if the engine runs on so many (GLIMMER_EMBED_VRAM)
void leave(const std::vector<int>& cards);                    // gives back what CUDA itself holds on cards that no engine uses

class Engine {
public:
    explicit Engine(const Config& c);
    ~Engine();
    void use() const;                                        // makes the engine's card the calling thread's: at the start of every call from outside
    int cards() const;                                       // it runs on
    int kv_heads() const;                                    // K/V heads on the card that holds the images' block (0): 2 on one card, 1 on each of two or three cards
    bool alive() const;                                      // false: CUDA has a lasting error, nothing works any more
    // ---- K/V of a slot: global pages (512 positions of both K/V heads) and the window rings (last 4,096 positions). Positions [0, n) of a
    // slot have pages. A slot starts empty
    bool grow(int slot, int n);                              // pages for [0, n), rings; false: the pool is full (nothing taken)
    void truncate(int slot, int n);                          // gives back the global pages behind n; n = 0: everything
    bool fork(int from, int to, int n);                      // `to` (empty) shares the full pages of [0, n) and copies the last one; no rings yet
    bool own(int slot, int n);                               // makes the page of position n the slot's own before it is written; false: pool full
    int pages_free() const;                                  // global pages (both K/V heads) that could be taken now
    int pages_of_rings() const;                             // what the rings of a slot cost, in global pages
    void copy_window(int from, int to, int pos);             // the last 2,048 positions before pos of all rings, on the card
    // Host copies, on a stream of their own behind the steps launched so far. A window: the last 2,048 positions before `pos` of all rings, win_units()
    // units; a global page: PAGE_UNITS. Units are UNIT_B bytes of pinned memory (host_unit). The rings may move on by 2,048 positions meanwhile
    static constexpr int SLAB_UNITS = 118, PAGE_UNITS = 4;   // of a slab: a window in the default format of the K/V cache
    static int win_units();                                  // of a window: 118, GLIMMER_KV=16: 192, 4: 88
    static constexpr size_t UNIT_B = 33 * 17024, UNIT_AT = (UNIT_B + 4095) / 4096 * 4096;   // bytes of a unit; from one to the next in a slab: whole pages, pinned in pieces
    void save_window(int slot, int pos, const std::vector<char*>& units);
    void load_window(int slot, int pos, const std::vector<char*>& units);
    void save_page(int slot, int page, char* const* units);
    void load_page(int slot, int page, char* const* units);
    void copies_done();                                      // waits for all of them
    // Other programs on the cards (memory_guard.cuh). To be asked about once a second
    int memory_short();                                      // free global pages that memory_give would need to give such a program its memory, 0: nobody is short
    double memory_give(int spare);                           // shrinks the pool by free pages, but for so many global ones; those in use move; bytes
    double memory_take();                                    // grows it again, up to its size at the start, once memory has been free for a while; bytes
    char* host_slab(bool aside);                             // pinned memory for SLAB_UNITS units, null: refused. Any thread; aside: while another one launches steps, which must not wait (memory_slab.h)
    void host_free(char* slab);
    double host_most() const;                                // bytes of host memory that may be pinned in all (Windows; elsewhere: no such limit)
    long long pool_positions() const;                        // of all conversations together
    // Computes the rows of all runs in one step. Results in the order of the runs' wanted rows
    void forward(const std::vector<Run>& runs);
    void poison();                                           // tests: overwrites the free pages' memory (all slots must be empty)
    void displace();                                         // tests: all pages in use move together, as for the tower's block; their old places are overwritten
    void repeat(int slot, int have, int n);                  // tests: a deep history from positions [0, have), both multiples of 512: their pages again and again up to n
    void tune(const Tune& t);                                // between two replies; the drafter's pass is recorded anew. The rest of Tune needs Config::arms
    double warmup();                                         // records the graphs of all steps up to GRAPH_ROWS rows, with vectors both forms, and of the drafter; seconds. Slot 0 must be empty. The pool may get smaller
    int max_rows() const;
    void set_vectors(const std::vector<float>& w, int n);    // steering: [n][2 modes][LAYERS][HID] (steer_pack). Once, before warmup()
    const float* logits(int first, int n);                   // host copy of rows [first, first + n) of the last step, [n][VOCAB], before the soft cap
    void accept(const std::vector<int>& rows);               // of the last step, one per tree: the path that ends in this row is the text; before the next step or context
    // Tokens by the rule of sample_rule.h; -1: the row's logits are not finite. For the first wanted rows of the last step. bias and count of a row are
    // filled in from the slot's tables (set_bias, add_count) if its fields are not null
    std::vector<int> choose(std::vector<SampleRow> rows);
    // The first token of a reply is chosen later than its prompt is computed (its mask may come then): the logits of wanted row i aside
    void hold(int slot, int i);
    int choose_held(int slot, SampleRow row);
    void held_logits(int slot, float* out);                  // [VOCAB], raw
    uint32_t* masks(int slot);                               // pinned [8][VOCAB / 32]: SampleRow::mask = slot * 8 + row
    float* bias_table(int slot);                             // device tables [VOCAB] of a slot, zeroed when first asked for
    uint16_t* count_table(int slot);
    void set_bias(int slot, const std::vector<std::pair<int, float>>& v);   // replaces all
    void add_count(int slot, const int* ids, int n, bool fresh);            // fresh: from zero
    bool can_draft() const;
    void context(const std::vector<Block>& b);               // only takes the rows into the drafter's context (prompt chunks)
    // launches the drafter for these conversations behind the last step; draft_wait: its results by block, until the next draft()
    void draft(const std::vector<Block>& b);
    const Choices* draft_wait();
    // ---- images (vision.h). Their rows are named by ids IMG_TOKEN + image_row(job, i) + r in a run. Calls marked * from any thread
    bool images_init(int max_tokens);                        // once, before the first image; false: the checkpoint has no tower
    int image_tokens(int w, int h) const;                    // * positions of an image, 0: unusable
    int images_submit(int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key);   // * as qe_vision_submit (server/qe_capi.h)
    int images_job(int n, const unsigned long long* key);    // * as qe_vision_job: those that are not in the cache are absent, image_count 0
    int video_tokens(int w, int h) const;                    // * positions of a pair of frames, 0: unusable
    int video_submit(int n, const char* const* rgb, int w, int h, const unsigned long long* key);   // * as qe_video_submit: every pair is an image of the job
    int image_count(int job, int i) const;                   // * positions of image i, 0: absent, -1: no such image or job
    bool images_hold(int job);                               // * its rows stay until images_release; false: no such job
    void images_release(int job);                            // * after the last kernel that reads them has ended
    int images_state(int job) const;                         // 1: all rows are there, 0: not yet, -1: failed
    long images_made() const;                                // computed since the start, of all jobs
    int image_row(int job, int i) const;
    bool images_work(int pages);                             // a slice of the tower's work behind the steps so far, on all of its cards; it may borrow so many free global pages. False: nothing (more) to do now
    bool images_pages_back();                                // what it borrowed returns to the pool (and to card 1's copies); false: nothing, or still in use
    int images_pages() const;                                // global pages of the pool it has
    bool images_busy() const;                                // * images wait for the tower or are in it
    bool images_ahead() const;                               // it has work that needs no waiting prompt: a pass that runs, pairs of a video
    bool images_held() const;                                // it has memory of a card
    void images_rest(int pages = 0);                         // somebody needs that memory: for 1.5 s it begins no new pass, and its blocks go back behind the one that runs. A start or a
                                                             // reply: the pages it needs; 0: the memory guard, for another program
    void images_got(int pages);                              // a start got the pages it needs: the rest that was asked for so many, or fewer, ends (never the guard's)
    void images_finish();                                    // now, the caller waits: the pass that runs goes on to its end, and all of the tower's blocks go back
    bool images_rests() const;
    bool images_read(bool quiet);                            // * the tower's weights behind the start, a piece at a time while `quiet` (Vision::read_ahead); true: no more calls needed
    std::vector<int8_t> draft_rows();                        // the drafter's last rows of the first block of the last pass, but for the known token: INT8 [places][HID]
    std::vector<uint16_t> taps(int rows);                    // residual rows the drafter reads, of the last step: [rows][TAPS][HID] bf16
    void sync();
    // measurements and tests of the fronts
    bool can_front() const;
    void set_front(const FrontSet& s);
    FrontSet front_set() const;
    void forget_copies();                                    // the next chunk finds none
    std::string front_text() const;                          // the last chunk: rows by card, share of card 1, bytes of copies sent
    double copies_bytes() const;                             // memory of card 1 they have now
    struct Impl;
private:
    void record(const SteerRow& steer);                      // the graphs of all steps up to GRAPH_ROWS rows, with this selection or none
    std::unique_ptr<Impl> p;
};

}  // namespace gl
