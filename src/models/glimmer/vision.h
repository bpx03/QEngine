// Images of Muse Glimmer 1.5: decoded pixels -> embedding rows of the text model.
// arch: public. Host-only header (no CUDA types), so C API files include it. Implementation: vision.cu, kernels in vision_kernels.cuh.
//
//   Vision v(model_dir, {0, 1, 2});           reads config.json only: no weights, no CUDA call, no memory
//   int n = Vision::tokens(w, h);             image positions in the prompt: <|image_start|> n x <|patch|> <|image_end|>
//   auto j = v.submit(images);                any thread; pixels are resized on CPU threads, cached images are done at once
//   while (!v.done(j)) {                      the engine's worker, between its steps
//       if (v.plan(free_bytes))               a batch waits for memory: what each card could lend now
//           for (card c) { v.lend_seg(c, ..) up to v.need(c).segs times; n = v.need(c).work; v.lend(c, .., n); }
//       v.advance(streams, budget_us);        launches about budget_us of work on the engine's own streams, never blocks
//   }
//   v.row(j, i) + r                           names row r of image i: the device id kImgToken + that number, valid until release(j)
//   v.release(j);                             the prompt is computed (or dropped): its rows may leave the cache (see hold)
//
// Rules for the engine:
//   - One stream per card orders everything. The tower writes into lent memory behind what the stream given to advance() holds by then: so
//     kernels that still use that memory may be queued there, but on no other stream. Blocks that take_segs() returns while a batch runs may
//     have readers queued on that stream as well: whoever writes them on another one (a restore from the archive) first waits for an event of it.
//   - plan() counts the block the tower still has as room; `avail` is only what the card could lend beside it. While a planned batch waits for
//     memory, go on calling plan() with what is free now: a batch that can no longer have its memory is formed again, smaller, or waits.
//   - plan() gives the same false for "the weights are still being read" and "not even one image fits": a deadline is the engine's to keep.
//   - plan() and advance() leave one of the tower's cards as the thread's current one.
//   - Pairs of a video are dealt whole over the cards that have room (cards with the most room first, as many pairs each): give every card's room in
//     `avail`, 0 for a card that must not be used now.
//   - Options::peer is the engine's own decision about its links, not what the driver offers.
// For whoever changes the tower: the rows of a pair of video frames must not depend on its batch or card (the server's batches follow the clock). So its
// products run in whole units, never in pieces, and every pair starts at a multiple of 64 patches of the list (vision.cu, Impl::list, Impl::mul);
// `vision_run --cards 3 --deal` compares every pair with the pair alone. An image's rows do depend on its batch, as they always did.
//
// Rows are bf16 [6656] in pinned host memory that every card reads, already scaled as the token embeddings are AFTER the
// embedding norm (rms 1): a second norm changes nothing but the last bit. No positions of their own: the text model counts
// image positions as ordinary tokens.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct CUstream_st;

namespace glv {

constexpr int HID = 6656;                       // width of a row
constexpr int MAX_TOKENS = 4096;                // per image (processor_config.json)
constexpr int SLAB = 8192;                      // rows per slab of the cache; an image never crosses a slab

struct Key { uint64_t a = 0, b = 0; };          // of the image's content; {0, 0}: submit computes it from the pixels
inline bool operator==(const Key& x, const Key& y) { return x.a == y.a && x.b == y.b; }

struct Image { const uint8_t* rgb; int w, h; Key key; const uint8_t* rgb2 = nullptr; };   // decoded, RGB, no padding; read until submit returns.
                                                // rgb2: the second of two frames of a video (vision_video.cuh); its positions: pair_tokens()

struct Need {                                   // of the planned batch on one card
    size_t work = 0;                            // one contiguous block, until take_work() returns it: required. 60 MiB smaller
                                                // when every weight block is on the card (so lend the segments first). Zero when
                                                // the block of the last batch is still here and large enough; else take that one back
    int segs = 0;                               // blocks of SEG bytes for weights not on the card yet: optional, any number;
};                                              // a missing one costs its copy again for every batch
constexpr size_t SEG = 30u << 20;               // one layer of the tower
constexpr int SEGS = 55;                        // all weights

struct Options {
    size_t cache_bytes = (size_t)2 << 30;       // embedding cache, pinned host memory, grows with use; least recently used first. Images in use
                                                // may take more, as far as the host can spare it, until they are released
    int max_tokens = MAX_TOKENS;
    int threads = 8;                            // CPU threads of the resize
    bool peer = true;                           // the cards may read each other's memory: the engine's decision about its links. False (also with
                                                // QE_P2P=0): what travels between them goes through pinned memory
    bool cut_images = true;                     // an image may be cut over the cards (K and V travel). False: images on the first card alone, with the
                                                // bits of one card. Pairs of a video are never cut: each card takes whole ones, nothing travels
};

class Vision {
public:
    Vision(const std::string& model_dir, std::vector<int> cards, Options o = {});
    ~Vision();
    static bool present(const std::string& model_dir);            // the checkpoint has a vision tower
    static void grid(int w, int h, int max_tokens, int& rows, int& cols);
    // positions of a w x h image, 0: unusable (a side below 1 or above 65,535). max_tokens is held to 1..MAX_TOKENS here, so a prompt
    // built with it fits the rows submit() makes under the same Options::max_tokens
    static int tokens(int w, int h, int max_tokens = MAX_TOKENS);
    static int pair_tokens(int w, int h, int max_tokens = MAX_TOKENS);   // of two frames of a video, at most 256

    // ---- any thread; job ids are > 0. The calls behind the C API (server/qe_capi.h, tier 9b)
    enum { GONE = -1, UNUSABLE = -2, NO_ROOM = -3 };              // NO_ROOM: no host memory, or the tower could not be read
    int submit(const std::vector<Image>& images);                 // job, UNUSABLE or NO_ROOM. Returns after the resize (CPU), before any
                                                                  // GPU work; the engine wakes its worker afterwards
    // absent: images that are not in the cache stay in the job without rows, count() 0: for a prompt whose K/V has their positions already
    int submit_cached(const std::vector<Key>& keys, bool absent = false);   // job, or GONE if one of them is not in the cache (any more)
    int images(int job) const;                                    // of the job, -1: no such job
    int count(int job, int image) const;                          // rows of the image; 0: absent
    bool done(int job) const;                                     // every row of the job is written (or it failed)
    bool failed(int job) const;                                   // its rows will never come; a later submit tries again
    int row(int job, int image) const;                            // cache row of the image's first row
    const void* rows(int job, int image) const;                   // the same in host memory
    // A job starts with one hold and ends with the last release; its rows stay where they are until then. A prompt that reads
    // them takes a hold of its own and releases it when its last kernel that reads them has ENDED: the server may release first
    bool hold(int job);                                           // false: no such job
    void release(int job);

    // The weights before the first image (1.2 s of its wait), gently: one thread, a piece of 30 MB at a time, pinned piece by piece, and a piece begins only
    // while `quiet` was true at the last call (the server calls it some times a second: nobody asks for anything). An image that comes takes the rest
    // with all threads. Only where the host has the memory to spare. True: nothing more to call for (read, failed, or not to be read ahead). With
    // GLIMMER_TOWER_REST_S the same call gives them back after so long without an image (and says false: it wants to be asked on)
    bool read_ahead(bool quiet = true);
    // ---- the engine's worker
    bool busy() const;                                            // images wait for, or are in, GPU work
    bool running() const;                                         // a pass has begun and is not through
    bool ahead() const;                                           // a pass runs, or pairs of a video come next: work that needs no waiting prompt. An image's bits depend on its
                                                                  // batch, so a batch of images begins only when their prompt is there with all of them
    long made() const;                                            // images computed since the start
    // Forms the next batch from the queued images: as many as fit into avail[card] bytes, the largest block each card could lend now, or
    // into the block of the last batch. True: it waits for lend(). False: nothing to do now (none queued, one running, weights still being
    // read, not even one image fits, or no host memory for its tables: those images have failed)
    bool plan(const size_t* avail);
    Need need(int card) const;                                    // of the planned batch; zero on a card it does not use
    void lend_seg(int card, void* seg);                           // memory of the card; stays the engine's. 256-byte aligned
    void lend(int card, void* work, size_t bytes);
    void* take_work(int card);                                    // back to the engine; null while the batch runs
    // Weights stay in their segments for the next image until the engine wants the memory: between any two steps, costs nothing but
    // the copy at the next image. Returns up to n segments; while a batch runs only those it has already used
    std::vector<void*> take_segs(int card, int n);
    int held_segs(int card) const;
    // Launches the next kernels on the engine's streams (one per card, in the order of `cards`), about budget_us of GPU time and
    // at least one layer; <= 0: all of it. Weights and exchanges run on streams of its own. False: nothing left to launch
    bool advance(CUstream_st* const* streams, int budget_us = 0);

    // for the kernels: [slab] -> bf16 rows on every card; id = kImgToken + r lies at slab r / SLAB, row r % SLAB.
    // The table is written by the host before the job is done and never moves. Null before the first image
    const void* const* slabs() const;

    size_t test_residual(int card, int& p0, int& p1) const;       // tests: offset in the work block of the residual [p0, p1)[1536], fp32
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

}  // namespace glv
