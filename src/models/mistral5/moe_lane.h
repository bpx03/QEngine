// The CPU lane: routed experts of a prompt chunk computed on the host, where their weights lie, for experts that few rows of the chunk use. No CUDA here:
// tests/mistral5_cpu_lane_unit.cpp compiles it too.
// A job is one expert on one share (a half of 2,048 rows of w1 = columns of w2, the two-card shape, which one card runs twice) with a list of rows. For every row the lane
// stores what k_pf_exp1, k_pf_level and k_pf_exp2 (kernels/prefill_gemm8.cuh) would store for it on that share: 768 bf16 values, bit for bit, from the same packed bytes
// (k_pack's layout: the home of a half is what the copy engine would bring to the card) and the same int8 latents.
// Rules of this file:
// - A result depends on the job's bytes alone: not on the form (AVX-512, AVX2, scalar), the number of workers, the cuts or the other jobs of the list. Change the three
//   forms together (moe_lane.cpp: scalar, moe_lane_impl.inc: the two vector forms); after a change run tests/mistral5_cpu_lane_unit.cpp.
// - The sums are integers: int32 over a row of w1 in any order; w2 in any order INSIDE a slab of 128 columns only: at a slab's border the sum moves to the next slab's
//   unit by a shift, and a shift to the right rounds down. So w2 is cut at slab borders, and parts hand over the sums of their slabs, never a moved sum.
// - An entry with an input of tanh from 0.6 on is not computed: the card takes approximate instructions there (ex2, rcp), which no CPU repeats. The lane sees such an input
//   exactly, marks the entry (CARD_TANH) and leaves it to the card. Real inputs stay below 0.5.
// - Lane or copy is the caller's choice, by counters. The lane never decides anything by time.
// - One host thread submits and releases lists (the owner of the place table). A list's `ready` word is written last, after every result and flag of the list.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "state_split.h"

namespace m5 {
namespace lane {
constexpr int ROWS = SP_ROWS / 2, LATS = SP_LAT;           // a share: rows of w1 = columns of w2; rows of w2 = columns of w1
constexpr int SLAB = 128, NSLAB = ROWS / SLAB;             // XS8 of the kernels: a step of w2's input per token and slab
constexpr int NB1 = LATS / 32, NB2 = ROWS / 32;            // blocks of 32 columns of w1, of w2
constexpr int W1_CHUNK = 8 * 256 + 128, W1_TILE = NB1 / 8 * W1_CHUNK, W2_PIECE = 128 + 32 * 64;
constexpr size_t W1_BYTES = (size_t)ROWS / 16 * W1_TILE, W2_BYTES = (size_t)(LATS / 128) * NB2 * W2_PIECE;   // 835,584 B each: the home of a half is 1,671,168 B
static_assert(ROWS == 2048 && LATS == 768 && W1_BYTES + W2_BYTES == 1671168);

// ---- k_pack's layout (kernels/format.cuh, load_pack.cuh). Codes are 4 bits: bit 3 the sign, bits 0-2 the magnitude; a block of 32 has a scale byte
constexpr int xl8(int c) { return (c & ~31) | (c & 1) << 4 | ((c >> 1) & 3) << 2 | ((c >> 3) & 3); }   // place of latent c in a row of w1's inputs (x8 of k_pf_route)
constexpr int cpos4(int r) { const int t = (r >> 4) & 7, i = r & 7, h = (r >> 3) & 1; return (2 * (t >> 1) + (i >> 2)) * 16 + (i & 3) * 4 + 2 * (t & 1) + h; }
constexpr size_t w1_code(int r, int c) {                   // nibble number of row r (of the share), column c: tiles of 16 rows, 3 chunks of (8 blocks x 256 B, 128 B of scales)
    const int g = r & 7, wd = (r >> 3) & 1, b = c >> 5, cc = c & 31, t = (cc >> 1) & 3, j = (cc & 1) << 2 | ((cc >> 4) & 1) << 1 | ((cc >> 3) & 1);
    return ((size_t)(r >> 4) * W1_TILE + (b >> 3) * W1_CHUNK + (b & 7) * 256 + (g * 4 + t) * 8 + wd * 4) * 2 + j;
}
constexpr size_t w1_scale(int r, int b) { return (size_t)(r >> 4) * W1_TILE + (b >> 3) * W1_CHUNK + 2048 + ((r & 7) * 4 + ((b & 7) >> 1)) * 4 + 2 * ((r >> 3) & 1) + (b & 1); }
constexpr size_t W2_STEP = (size_t)NB2 * W2_PIECE;        // bytes from a part of 128 rows to the next where a share lies alone (Job::w2_step)
constexpr size_t w2_code(int r, int c, size_t step = W2_STEP) { return ((size_t)(r >> 7) * step + (size_t)(c >> 5) * W2_PIECE + 128 + (c & 31) * 64) * 2 + cpos4(r & 127); }   // row r of 768, column c of the share: pieces of 128 rows x 32 columns
constexpr size_t w2_scale(int r, int b, size_t step = W2_STEP) { return (size_t)(r >> 7) * step + (size_t)b * W2_PIECE + cpos4(r & 127); }

enum Form { SCALAR = 0, AVX2 = 1, AVX512 = 2 };            // AVX2: with FMA; AVX512: F, BW, VL, VNNI, VBMI. Compilers other than GCC build the scalar form only
enum : uint8_t { DONE = 0, CARD_TANH = 1, CARD_WIDE = 2 };   // an entry's flag; not 0: the lane did not compute it, its `out` is zero, the card has to
// CARD_TANH: an input of tanh from 0.6 on. CARD_WIDE: a row of w1 has blocks more than 3 bits apart (the load refuses such a checkpoint: seen in tests only)

struct Row {
    const int8_t* x8;                                      // the token's 768 latents as k_pf_route leaves them: int8, latent c at xl8(c)
    float f, ew;                                           // their step / 16 and the expert's weight of the token (the pair of k_pf_plan's `fu`)
    uint16_t* out;                                         // 768 values in row order: the bf16 that k_pf_exp2 stores for the entry on this share
    uint8_t* flag;                                         // one byte: DONE, or why the card has to compute the entry
};
struct Tap {                                               // test only: what the kernels keep in registers, arrays over the job's rows; any may be null
    int32_t* s1;                                           // [n][ROWS] w1's sums, row order
    uint8_t *a8, *e, *e0;                                  // [n][ROWS] w2's input bytes in row order and [n][NSLAB] their exponents, after k_pf_level; e0: the exponents before it. Not for flagged entries
    int32_t* s2;                                           // [n][LATS] w2's sums. Not for flagged entries
};
struct Job {
    int layer, expert, share;                              // the caller's names of the job; the lane does not read them
    const uint8_t *w1, *w2;                                // the share's two matrices at their home, W1_BYTES and W2_BYTES
    const uint8_t *lo1, *lo2;                              // row scales as k_pf_low makes them over the share's blocks: [ROWS], [LATS] (low() below)
    const Row* rows;
    int n;                                                 // rows of the job, at least 1
    uint16_t cut1 = 0, cut2 = 0;                           // bit s (1..15): a part of w1's rows / of w2's columns starts at slab s; parts go to the workers one by one (cuts())
    const Tap* tap = nullptr;
    // w2 of a share: six parts of 128 rows, each NB2 blocks of 32 columns side by side; w2_step: bytes from a part to the next. A share that lies alone: W2_STEP. One card keeps the whole w2 of an expert in one
    // home ([6 parts][128 blocks][W2_PIECE]): share h is the blocks h x 64 .. of EVERY part, so w2 = home + h x 64 x W2_PIECE and w2_step = 128 x W2_PIECE
    size_t w2_step = W2_STEP;
};
// What the caller polls. Jobs, rows and everything they point to stay as they are until `ready`
struct List {
    std::atomic<uint32_t> ready{0};                        // 1: every result and flag of the list is stored
    std::atomic<uint32_t> done{0};                         // entries (rows of jobs) done so far
    uint32_t entries = 0;                                  // of the list
};
struct Cfg {
    int workers = 0;                                       // threads of the pool; 0: the caller's thread does everything in wait()
    const int* cpus = nullptr;                             // workers[i] is pinned to cpus[i]; null: not pinned
    long spins = -1;                                       // empty looks at the queue before a worker sleeps; -1: it spins for ever
    int form = -1;                                         // a Form, or -1: M5_LANE_FORM, else the best one of this CPU
    int fault = 0;                                         // test only, vector forms: 1 one wrong code of w1, 2 one of w2, 3 one slab border of w2 without its shift
};
class Lane {
public:
    explicit Lane(const Cfg& c);
    ~Lane();                                               // every submitted list has to be ready
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;
    List* submit(const Job* jobs, int n);                  // the work list in; returns at once
    // Other work on the same workers (the lane of a step, moe_lane_step.h): fn(ctx, part) is called once for every part 0 .. parts - 1, on any thread, in any order; `done` counts the
    // parts that returned, `ready` is written behind the last one. first: in front of everything that waits (a step's layer waits for it; a prompt chunk's jobs do not). ctx and all it
    // points to stay as they are until `ready`. Released like any list. The rule of ONE submitter holds across both kinds: the step's placer and a prompt chunk's host thread never
    // call at the same time (the placer is paused around a chunk: Engine::Impl::placer_pause), and wait() / work() are the submitter's too
    List* submit_calls(void (*fn)(void* ctx, int part), void* ctx, int parts, bool first);
    bool work();                                           // the caller's thread takes one part of a job, if one waits
    void wait(List* l);                                    // the caller's thread works until l is ready
    void release(List* l);                                 // a ready list back to the lane
    Form form() const;                                     // the form that runs
private:
    struct Impl;
    Impl* p;
};
// The pool's threads for a process that may use `cpus` processors: half of them, at most 16. They spin while a reply is written, and the threads that write it and drive the card need the rest (discussion
// #164). One RTX 3090, code / prose tok/s with 16 of 20 processors (AVX2) 92 / 76, with 10 119 / 120; with 32 of 48 (AVX-512) 153 / 139, with 16 158 / 145, and a prompt of 521 tokens 296 -> 313 ms
inline int pool_threads(int cpus) { return cpus / 2 < 1 ? 1 : cpus / 2 > 16 ? 16 : cpus / 2; }
bool form_has(Form f);                                     // this build and this CPU can run it
Form form_best();                                          // chosen once: M5_LANE_FORM if it names a form that can run, else the widest one
const char* form_name(Form f);
int low(const uint8_t* w1, const uint8_t* w2, uint8_t* lo1, uint8_t* lo2);   // k_pf_low for a share at its home; returns the rows of w1 that are more than 3 bits wide (the load's refusal)
uint16_t cuts(int parts);                                  // 1..16 parts of whole slabs, as even as they come
int slot_row(int i);                                       // row in its slab of the i-th value in the lane's own order of w1's rows (its tiles' lanes); for tests
}  // namespace lane
}  // namespace m5
