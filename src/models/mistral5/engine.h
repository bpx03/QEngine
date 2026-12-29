// Mistral 5 Nano 95B-A7B on 1 to 4 cards, as many as the start is given (Config::cards): the engine API used by main.cpp and the server library. Layout and rules: AGENTS.md.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "kv_pool.h"
#include "state_split.h"

namespace m5 {

constexpr float RSCALE = 3.16f;                         // sum of the expert weights
constexpr int STEP_MAX = 8;                             // tokens a slot gets from one step at most (a pass of MTPR rows: kernels/drafter.cuh asserts it); the server's run-ahead bound (capi_srv.h)
constexpr int KSEL = 2048;                              // rows the sparse MQA attends to
// prefill: the first position whose token attends to gathered rows, from Config::gather: a whole unit of tokens
inline int gather_start(int gather, int ctx, int unit) { return (std::min(std::max(gather, 0), ctx) + unit - 1) / unit * unit; }
constexpr int OUTN = 4096;                              // tokens that are kept per row, in host memory
constexpr size_t out_words(int seqs, int rows) { return (size_t)(rows > seqs ? rows : seqs) * OUTN; }   // the head writes row r of a step at r * OUTN + position % OUTN
constexpr int MAXR = 32;                                // rows per step the buffers and the control block allow

// Activation steering of a sequence (src/common/steer.h): the vector (-1: off), mode 0 add / 1 project, the blocks lo..hi, the request's scale. The cards read it in this form
struct Steer { int vec = -1, mode = 1, lo = 0, hi = -1; float scale = 1.f; };
constexpr const char* STEER_LAYERS = "a layer is a block here, a mixer with the FFN behind it, 40 in all; params.json counts every mixer and every FFN, 72 in all";

struct PromoCfg {                      // experts that change places (moe_promote.h)
    int every = 32;                    // tokens between two looks at the counts
    int most = 32;                     // pairs of a pass
    int margin = 8;                    // so many more picks than the one that goes (4, 8 and windows of 1,024 and 4,096 rows: the same speed, 8 with a third fewer swaps than 4)
    int prior = 100;                   // percent, see promo_pick
    int window = 1024;                 // rows whose picks count: with twice as many the counts are halved
};
struct Config {
    std::string model = "models/Mistral-5-Nano";
    std::vector<float> steer;   // steering vectors [vector][add, project][blocks][H] (qsteer::steer_pack); empty: none, and Engine::steer does nothing
    Steer steer0;               // what every sequence starts with; the graphs that are captured ahead are those for it
    int cards = 0;         // cards of the split, the first ones that the process sees; 0: all of them, at most MAXCARDS (engine_cards)
    int ctx = 16384;       // K/V rows per conversation
    int seqs = 1;          // conversations with a state of their own; run() decodes all of them together, one row each
    int rows = 1;          // most rows of a step(), at least seqs; with seqs > 1 rounded up to a size of step_plan.h; 1: plain decoding only, no buffers for steps with several rows
    bool gdp8 = true;      // GDP projections: INT8 g128 ("fast"); false: bf16 as in the checkpoint ("original")
    // the lossy steps of the prefill: 1 on (faster), 0 off, -1 follows gdp8. The engine works on resolved()
    int exp8 = -1;         // the routed experts read their inputs rounded to INT8; 0: bf16
    int gdpx8 = -1;        // the GDP projections read their input rounded to INT8, only with gdp8; 0: bf16
    int link16 = -1;       // partials travel as int16 with a step per 32 values (error 3e-5); 0: fp32
    int mtp = 0;           // most drafts of a step of generate(), from the MTP layer (1..7); 0: the layer is not loaded
    // lookup drafts beside the MTP drafts (needs mtp; step_plan.h lk_cand): copies of what followed an earlier match of the text's end in the conversation's history (Engine::lookup).
    // A match of >= lk_hi tokens gives up to lk_max drafts at once, one of >= lk_min up to lk_lo if the MTP layer's first draft is its first token. 0: off here (m5_run: --lookup); the server sets 1 (M5_LOOKUP=0: off)
    int lookup = 0, lk_min = 6, lk_lo = 4, lk_hi = 12, lk_max = 7;
    // the 512 directions of the cheap draft head: "weights": derived at load (load_basis.cuh); a file made from texts of the model (tools/mistral5/m5_draft.py basis), about 1 % faster;
    // "full": drafts read the 4-bit screen of the full head
    std::string mtp_basis = "weights";
    int kv_form = KV_FP8;  // the K/V rows (kv_form.h): 8 bits as published, 16, 4
    bool kv_split = true;  // K/V and index rows split over the cards by position (kv_split.h): a third of the bytes per token; false: a copy on each card, up to 3 % faster with 8 and more conversations
    // K/V rows in host memory (needs kv_split): index rows and a cache of kv_cache rows per layer on the cards (step_pool.cuh). ram_tokens: the pool's positions at most (0: what the host-RAM
    // plan and the VRAM give); ram_gib: the same in GiB of host memory
    bool kv_ram = false; long long ram_tokens = 0; double ram_gib = 0; int kv_cache = 32768;
    int kv_uneven = -1, kv_blocks[MAXCARDS] = {};   // kv_ram on 3 cards: blocks of 32 positions that the cards hold of every page (kv_split.h KvMap): 0 equal; 1 kv_blocks, by turn; -1 uneven where that makes the pool clearly larger (kv_plan.h). kv_split_arg() reads them
    // routed experts per MoE layer whose slices live in host RAM, read over PCIe (the least routed: moe_heat.h); -1: 3 cards none, 2 cards as many as VRAM needs (M5_COLD_KEEP_GB);
    // -2: as many as VRAM needs on 3 cards too (the server's fallback when not even a 4,096 context fits beside all experts, capi.cpp)
    int cold = -1;
    double cold_keep = 0;  // two cards, K/V rows in host RAM by default: GiB that the experts leave free on a card (M5_COLD_KEEP_GB goes before it; 0: COLD_KEEP_GB)
    long long ram_most = 0;   // positions of the pool at most (0: what fits)
    bool ram_must = false; // the start fails where the host has no room for the rows of one whole context, instead of a shorter one (the server then tries the cards)
    bool promote = true; PromoCfg promo;   // where the kernels can (Shape::swaps, two cards): experts in host RAM that the router picks often change places with rarely picked ones in VRAM (moe_promote.cuh; same text)
    bool fp8_act = true;   // the vendor's dynamic FP8 rounding of activations; false: test only, with K/V rows in BF16
    int chunk = 8192;      // rows of a prefill chunk; 0: no prefill buffers, the prompt goes in token by token
    int gather = 16384;    // prefill: tokens from this position on attend to the gathered union of their selections, earlier ones to all rows under a mask
    int topk = KSEL;       // rows the indexer selects; smaller values: test only
    // pages of the pool (kv_pool.h) that holds K/V rows and recurrent states: 0: every sequence has its whole context; more: that many, dealt out with give(); -1: as many as fit
    int pool = 0;
    bool prompts_host = false;   // four cards: rows of a prompt go through host memory whatever the start would measure, so the pool is not mapped for the peers (capi.cpp, after a start that failed for PEER_ROOM)
    bool whole = false;    // four cards, pool -1: a pool too small for ctx for lack of VRAM is an error (capi.cpp plans again), not a shorter context
    bool warm = true;      // seqs > 1: the graphs of all sizes of a step and of the passes are captured at the start, else on first use while every conversation waits
    bool taps = false;     // test only: copies of the streams and expert ids for dump_taps
    Config resolved() const {
        Config c = *this;
        if (gdpx8 > 0 && !gdp8) throw std::runtime_error("mistral5: INT8 GDP inputs (gdpx8, --pf-gdp int8) need INT8 GDP weights (gdp8, --gdp int8)");
        if (!fp8_act && c.kv_form == KV_FP8) c.kv_form = KV_BF16;   // (nothing rounded: only the index keys and queries still are, they select)
        for (int* v : {&c.exp8, &c.gdpx8, &c.link16}) if (*v < 0) *v = gdp8;
        if (c.cards == 1) c.link16 = 0;   // one card: no link, so no partial is rounded for one; the card computes every token itself and whole (no owner form)
        return c;
    }
};

struct Row { int seq, pos, tok; bool sure = true; const unsigned* mask = nullptr; };   // a row of a step; sure: its token is certain (a first row may go into the state at once); mask: VOCAB bits, the tokens that may follow the row

// How a sequence gets its tokens (sample_rule.h). The text depends on these values and the positions alone, not on drafts or other sequences
struct Sampling {
    float temp = 0.f;                                  // 0: greedy
    float top_p = 1.f; int top_k = 0; float min_p = 0.f;   // 1, 0, 0: off
    unsigned long long seed = 0;
    std::vector<int> ban;                              // tokens that never come
    std::unordered_map<int, float> bias;               // added to a token's logit; -100 and less: it never comes
    float presence = 0.f, frequency = 0.f;             // logit -= frequency * n + presence for a token that came n > 0 times
    std::unordered_map<int, int> seen;                 // how often a token came; commit() counts on
    bool adjusts() const { return presence != 0.f || frequency != 0.f || !bias.empty(); }
    bool filter() const { return temp > 0.f && (top_p < 1.f || top_k > 0); }
};
struct Draft { int tok; float conf; };                 // conf: the drafter's probability of it
struct DraftLog { int depth; bool right; float conf; };   // a draft whose forerunners all held
struct SpecOpt {                                       // of generate()
    int tok = 0;           // the token that the sequence goes on with: the next row of its first step
    int eos = -1;          // the text ends with this token
    int depth = 5;         // most drafts of a step
    bool adapt = true;     // a step gets as many as pay by the drafter's own probabilities; false: always `depth`
    std::vector<DraftLog>* log = nullptr;
};
enum class Stop { length, eos, context };              // why generate() ended: gen tokens, the end token, no position left
struct SpecStats { long long tokens = 0, steps = 0, rows = 0, passes = 0, hist[8] = {}; double secs = 0, worst = 0, host = 0; Stop stop = Stop::length; long long lk_steps = 0, lk_drafts = 0, lk_held = 0; };   // rows: of all steps; passes: of the drafter; hist: steps by accepted drafts; worst: the longest step, s; host: s spent on tokens the host chose; lk_*: steps with copied drafts, those drafts, the ones that held (in rows and tokens too)

struct Gen {                                           // a sequence that decodes round by round, see Engine::round
    int seq = 0, tok = 0, left = 0;                    // the token it goes on with; tokens that may still come
    SpecOpt o;                                         // eos, depth, adapt, log
    std::vector<int> drafts; std::vector<float> conf;  // of the next step; the caller may put others in their place between two rounds
    const unsigned* masks = nullptr;                   // [row of the step][VOCAB / 32]: what may follow the row; 0: anything
    std::vector<int> out;                              // new tokens, the caller takes them away
    void (*ready)(Gen&) = nullptr; void* user = nullptr;   // called when a step's tokens are in `out`
    Stop stop = Stop::length;                          // why round() returned false
    SpecStats st;
};

struct BatchOut { int seq = -1; std::vector<int> toks; bool end = false, bad = false; Stop stop = Stop::length; int rows = 0, first = 0; bool lk = false; };   // lk: its drafts were copies (lookup)   // of a batch_step(): end: the conversation has left the batch; bad: by a NaN or Inf; else stop tells why; rows, first: its rows in the step, the first of them (for logits())
struct BatchSeq {                                      // a conversation of the batch
    int id, tok, left, eos;
    std::vector<int> dr; std::vector<float> conf, P;   // drafts for its next step, the drafter's probabilities, the chances that the drafts up to this one all hold
    float first = 0.8f;                                // running average of the first draft's chance
    bool full = false;                                 // `left` ends with the context
    bool hold = false;                                 // sits out the next steps
    int depth = 7;                                     // most drafts of a step
    const unsigned* masks = nullptr;                   // as Gen::masks, for its next step
    bool planned = false;                              // it came with masks: the caller plans its drafts, the engine offers only those of the MTP layer (as in round())
};
struct BatchStats { long long steps = 0, rows = 0, places = 0, tokens = 0, drafts = 0, held = 0, passes = 0, fills = 0; double secs = 0; long long lk_drafts = 0, lk_held = 0; };   // places: rows with the gaps; held: drafts that were right; lk_*: of them the copied ones (lookup)

class Engine {
public:
    explicit Engine(const Config& c);
    ~Engine();
    void reset(const std::vector<std::vector<int>>& prompts);   // one prompt per sequence; clears all state
    // reset, then the prompts but their last tokens in chunks (rows > 1: equal lengths); the next step reads the last token. Seconds
    double prefill_prompts(const std::vector<std::vector<int>>& prompts);
    // The same for prompts of any lengths, all in chunks; from there only step(), batch_step() and generate(), not run()
    double prefill_each(const std::vector<std::vector<int>>& prompts);
    // One sequence beside the others, which keep their state and can go on between two calls. begin: empties it (also after a NaN); prefill_more: the next n tokens of its prompt in chunks, from
    // any position on; next: the token after them. The state is the same bit for bit however a prompt is cut into calls that end at multiples of 32 of the conversation. The prompt's last token goes through a step. Seconds
    void begin(int seq, int pos = 0);                           // pos: it goes on after that many tokens, whose rows and state are put into its pages by move()
    double prefill_more(int seq, const int* toks, int n, int next, int rest = 0);   // rest: so many tokens are sure to follow (the drafter's cache then lacks rows that nobody will read)
    // Pieces of several sequences in one chunk: each from its next_pos(); at most prefill_chunk() rows in all, and the sequences may hold at most prefill_room() positions
    // together (one alone may hold more). Per piece 0, or where a NaN or Inf was (as bad_at): then that sequence cannot go on, the others have their rows
    struct Piece { int seq; const int* toks; int n, next, rest = 0; };
    std::vector<unsigned> prefill_multi(const std::vector<Piece>& v);
    int prefill_room() const;
    int prefill_chunk() const;
    // Decode steps of every sequence; seconds until the last token is out. Not after step() or generate() until the next reset. A NaN in one sequence stops all and throws; the others
    // can go on from next_pos() with step(). Conversations that come and go on their own use step()
    double run(int steps);
    // One step over up to Config::rows rows of any sequences; the rows of a sequence are neighbours, at most 8, at consecutive positions from next_pos(seq). Row i
    // sees the rows of its sequence before it. Returns the argmax after every row, -1: NaN or Inf. The step stays open until commit(). A sequence needs its places inside one
    // group of 8; place_rows() of step_plan.h tells whether a set of rows fits. A step that does not fit throws and changes nothing
    std::vector<int> step(const std::vector<Row>& rows);
    // {sequence, rows of it that count, from the first}: every sequence of the step once, also those with 0 rows; the rows that do not count leave no trace. A wrong list throws and changes nothing
    void commit(const std::vector<std::pair<int, int>>& accepted);
    // Decoding of one sequence, greedy or by sampling(), with drafts of the MTP layer: up to gen tokens after o.tok, fewer at the end token or the end of the context (SpecStats::stop). Token for token the text of plain steps. The sequence can go on
    // from there (next_pos, its last token as o.tok). Its MTP rows have to be complete: the prefill and generate() see to that, run() and step() do not
    std::vector<int> generate(int seq, int gen, const SpecOpt& o, SpecStats* st = nullptr);
    // One step of it with the drafts for the next one; false: the text has ended, g.stop says why. A NaN or Inf throws, the tokens before it are in g.out
    bool round(Gen& g);
    // The same as rows that all count, up to 8 per step, with their MTP rows: a prompt without the prefill. toks: the tokens after next_pos; next: the token after them
    void feed(int seq, const std::vector<int>& toks, int next);
    struct Feed { int seq; std::vector<int> toks; int next; };
    std::vector<unsigned> feed_multi(const std::vector<Feed>& v);   // the same for several sequences in shared steps; per piece 0 or where a NaN or Inf was
    // Greedy decoding of many conversations together, with drafts if Config::mtp is set; every text is the one the conversation has alone. batch_add: after its prompt, tok is the token it goes on with;
    // it leaves after `left` tokens, its end token or batch_drop(), and others can come and go between two steps. batch_step: at least one token of every conversation; depth: most drafts of one, 0: none
    void batch_add(int seq, int tok, int left, int eos = -1);
    void batch_add(const Gen& g);                               // goes on where round() stopped, with its drafts and masks; g.o.depth 0: no drafts for it
    // Lookup drafts (Config::lookup): the history a sequence's matches are searched in, its tokens so far with the one it goes on with last; round() and batch_step() add theirs.
    // on = false: no copied drafts for it. reset() and begin() empty it; a sequence without one gets MTP drafts only. n = 0: its reply has ended, the history waits for the conversation's next turn
    void lookup(int seq, const int* toks, int n, bool on = true);
    BatchSeq* batch_at(int seq);                                // 0: not in the batch
    void batch_drop(int seq);
    // ready: called as soon as the tokens are certain, before the passes for the next drafts
    std::vector<BatchOut> batch_step(int depth = 7, const std::function<void(const std::vector<BatchOut>&)>& ready = {});
    BatchStats batch_stats(bool clear = false);
    void batch_plan(bool learns);                               // test: a new planner, once the batch is empty; false: that of 2.6.2 (M5_PLAN=0)
    std::string batch_costs() const;                            // what the choice of drafts works with: ms of a step, a pass and a fill pass by rows
    void sampling(int seq, const Sampling& s, bool go_on = false);
    Sampling sampling_of(int seq) const;                        // the sequence's rule as it is now, its counts included (a reply that waits outside the pool takes it along)   // from the next step of the sequence on; a reset makes it greedy. go_on: what has come so far stays counted
    // All logits after a row of the last step() [VOCAB], as the cards give them; their factor. Until the next step
    float logits(int row, std::vector<float>& out);
    long long host_picks() const;                               // tokens that the host chose from all logits
    void warm(int rows, bool sampled);                          // captures the graphs of generate() ahead: steps of 1 .. rows rows
    bool check_sample(const std::vector<int>& ids, int draws);  // step_sample_check.cuh
    int cards() const;                                          // of the split
    const Shape& shape() const;                                 // what each of them holds, and the sizes that follow
    int context() const;                                        // Config::ctx, or less where the pool of Config::pool -1 has no room for it
    int pool_pages() const;                                     // Config::pool: how many there are, the spare sequence's included
    int state_span() const;                                     // pages that a page of a recurrent state takes (Config::kv_ram: 3 to 5; 4-bit rows on the cards: 2; else 1; KvPool's sr)
    const KvEnds& pool_ends() const;                            // the pool of an uneven split, for KvPool; empty: state_span() counts
    const KvMap& split_map() const;                               // which card holds which position, for JointRoom
    const std::string& ram_line() const;
    int host_unpin(int top);                                    // Config::kv_ram: host rows above the slab of page `top` given back (only pages nobody holds, nothing in flight); pages released
    bool host_room(const PageSet& p);                           // Config::kv_ram: the host rows of these pages pinned; false: the host has no memory for them now
    int host_ahead(int top, bool pin);                          // Config::kv_ram: a piece of the work that host_room would have for page `top`, while nobody waits: 0 none is left, 1 done, 2 the next one needs the driver: again with pin, behind the driver gate
    // Pages lent to the vision encoder (capi.cpp qe_vram_lend): the card's pool chunks that lie wholly inside them go to the driver; bytes. remap_pages: all such chunks mapped
    // again (zeroed); false: the driver has not got the memory now. page_bytes, pool_chunk: VRAM of a page and of a chunk on a card
    size_t unmap_pages(int card, const std::vector<int>& lent);
    bool remap_pages(int card);
    size_t page_bytes(int card) const;
    size_t pool_chunk() const;
    long long free_bytes(int card) const;                       // cudaMemGetInfo of the card
    // Rows of the image table, bf16 [n][H] in host memory, at rows base..base+n-1; the device ids of a prompt name them as kImgToken + row (img_table.h dev_ids)
    void image_rows(int base, const void* rows, int n);
    void give(int seq, const PageSet& p);                       // the pages of a sequence from now on: before begin(), and more of them as it grows; its rows need a page before they are computed
    // Pages to host memory and back, for the archive (step_pool.cuh). mark: a point in the work issued so far; move waits for it, then copies on streams of its own and returns when all is done.
    // move may run on one thread beside the engine's; snapshot puts a copy of the sequence's recurrent state into other pages, in order with the steps
    struct Mark;
    struct Move { int page, rows, pos; char* host; };           // rows: positions of K/V in the page; 0: a page of a state after `pos` tokens. host: kv_bytes() or state_bytes() / Shape::SPG
    std::shared_ptr<Mark> mark();
    void move(const std::vector<Move>& v, bool out, const Mark* after);
    void snapshot(int seq, const StPages& to);
    // The steering of a sequence from its next prompt token or step on, until the next call; begin() and reset() leave it. The rows of one conversation all have to be computed with the same one
    void steer(int seq, const Steer& s);
    static int model_blocks();                                  // the layers of a steering vector
    bool check_steer(const std::vector<int>& ids);              // step_steer_check.cuh
    size_t kv_bytes() const;
    size_t cold_bytes() const;                                  // host memory of the routed experts kept there (Config::cold), all cards                                    // of a page, all cards
    size_t state_bytes() const;                                 // of a state as it is kept in host memory, all cards
    int next_pos(int seq) const;                                // positions of a sequence that count so far
    int room(int seq) const;                                    // positions that are left in its context
    bool broken() const;                                        // a card has stopped, only a new process helps
    bool alive(int seq) const;                                  // false: NaN or Inf in one of its rows, only a reset helps it
    const unsigned short* hidden(int card, int row) const;      // device memory: head input of a row of the last step(), bf16 [3072], before the common RMS factor
    int token(int row, int pos) const;                          // argmax after position `pos` (of the last 4,096 positions)
    int launches() const;                                       // kernel launches per step
    std::string vram() const;                                   // one line per card
    double step_experts() const;                                // distinct routed experts in the last MoE block of the last step with several rows
    unsigned long long head_rows() const;                       // rows the head screen could not rule out (all steps and cards)
    // per-block comparison with a dump of tools/mistral5/m5_model.py; iso: every block starts from the dumped streams
    void check(const std::string& dump, bool iso, const std::vector<int>& split = {});   // split: chunk lengths, through the prefill
    void check_paths(const std::vector<int>& ids);              // state and last row after a prompt: prefill against token by token
    // the indexer's selection of the last step (last MQA layer, every row and card) against a sort on the host, and the prefill's
    // for the last rows; the sequence cannot go on after it
    bool check_select();
    bool check_rows(const std::vector<std::vector<int>>& ids, int rows, bool several = false);   // steps with several rows against one row at a time (step_rows_check.cuh); several: only the parts with several texts in a step
    bool check_fault(const std::string& kind, const std::vector<int>& ids);   // provoked faults (step_fault.cuh); false: not handled
    void dump_taps(const std::string& jobs, const std::string& dir);          // step_taps.cuh, needs Config::taps
    bool weight_watch(bool end);                                 // copies the block weights to the host, later compares the cards with them (test only)
    void poison(int seq);                                        // a NaN into its recurrent state (test only)
    void state_hash();                                           // one line per sequence, card and layer: hashes of its state (test only)
    bool check_mtp(const std::vector<int>& ids, int n);          // step_mtp_check.cuh
    bool check_batch(const std::vector<std::vector<int>>& ids);
    bool check_multi(const std::vector<std::vector<int>>& ids, int piece);   // prefill_multi against each prompt alone, also with a NaN in one (prefill_check.cuh)   // step_batch_check.cuh
    bool check_cuts(const std::vector<std::vector<int>>& ids, int hist);   // the state behind a prompt that starts after hist tokens, whatever its cuts and lanes and beside other prompts (prefill_check.cuh)
    void dump_mtp(const std::vector<int>& ids, int np, int n, int depth, bool pf, const std::string& path);   // step_mtp_check.cuh
    void dump_drafts(const std::string& jobs, const std::string& dir, int depth);   // step_mtp_check.cuh
    void prefill_profile(bool on);                           // stage table of every prefill from now on (slightly slower)
    void prefill_turns(const std::vector<int>& text, int hist, const std::vector<int>& modes, int n);   // times of chunks behind a history by the forms of the exchanges (M5_PF_X), n each (test only)
    void prefill_bench();                                       // rates of the prefill GEMMs and of the links alone
    void profile() const;                                       // stage table of the last 4 steps (M5_PROF builds)
    // Draft passes, bench and test (step_mtp_stat.cuh): their forms from now on; what every pass took, by kind and rows; a log of every draft read from a batch pass
    // {sequence, next position, depth, token, probability x 16383} (nullptr: off); stage tables of the last 4 passes (M5_PROF builds)
    void pass_set(int form);
    std::string pass_stats(bool clear = false);
    void pass_log(std::vector<std::array<int, 5>>* log);
    void profile_passes() const;
    struct Impl;

private:
    std::vector<int> step_sized(const std::vector<Row>& rows, int size);   // step() on at least that many places
    double prefill(int row, const std::vector<int>& prompt, int pos, int next = 0, int rest = 0);   // next: the token after them, for the MTP cache
    std::unique_ptr<Impl> m;
};

std::string need_table(double free, int form = KV_FP8);                             // m5_run --need: what a start reckons with on 1 to 4 cards of so many free GiB; touches no card
int context_that_fits(const Config& c);                         // a first guess from the free memory of the cards, for one conversation with the MTP layer
bool rows_to_host(Config& c, int ctx, double image);   // two cards: K/V rows in host RAM for a context of ctx (kv_ram, cold_keep, ram_most); image: bytes of the largest image, 0: none. false: the cards have room for all experts, c stays as it is
struct StartNeed;
StartNeed start_need(const Config& c);                          // what the start plan (memory_start.h) reckons with: the free memory of the card with the least, bytes of the parts
int engine_cards(int asked);                                    // cards of a start that asks for so many (Config::cards): 0: all that the process sees, at most MAXCARDS. Throws, with what to do, where they are not there or the system cannot run that number

}  // namespace m5
