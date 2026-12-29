// The image tower of Muse Glimmer 1.5 (vision.h): weights, batches, launches.
#include "vision_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#ifdef _WIN32
#include <malloc.h>                                           // _aligned_malloc
#endif

#include "../../common/common.h"
#include "../../common/json.h"
#include "../../common/load_safetensors.h"
#include "../../common/memory_host.h"
#include "vision.h"
#include "vision_cache.h"
#include "vision_layout.h"
#include "vision_resize.h"
#include "vision_video.cuh"

namespace glv {
namespace {
constexpr int LAYERS = 50, D = 1536, FF = 8960, A1 = 4096, MLP = 4096, STEPS = SEGS;   // MLP: patches per slice of the wide products
constexpr float Q_MUL = 1.4426950408889634f / 9.797958971132712f;                       // log2(e) / sqrt(96)
bool full_layer(int l) { return l % 4 == 3 || l == LAYERS - 1; }

// ---- a weight block: layer l in block l, the adapter and the projection in the last five
constexpr size_t O_KQ = 0, O_O = O_KQ + mat_bytes(W_I4, 2 * D, D), O_F1 = O_O + mat_bytes(W_I4, D, D), O_V = O_F1 + mat_bytes(W_I4, FF, D),
                 O_F2 = O_V + mat_bytes(W_I8, D, D), O_B = O_F2 + mat_bytes(W_I8, D, FF), O_N = O_B + (5 * D + FF) * 4, O_END = O_N + 4 * D * 4;
static_assert(O_END <= SEG);
constexpr int B_KQ = 0, B_O = 2 * D, B_V = 3 * D, B_F2 = 4 * D, B_F1 = 5 * D;            // biases, in floats
struct Piece { int seg; size_t off; int mat, row0, rows; };                             // mat: fc1, fc2, projection
constexpr size_t dense(int rows, int cols) { return mat_bytes(W_F16, rows, cols); }
constexpr Piece TAIL[] = {{50, 0, 0, 0, 2048}, {51, 0, 0, 2048, 2048}, {52, 0, 1, 0, 2048}, {53, 0, 1, 2048, 2048},
                          {52, dense(2048, A1), 2, 0, 1536}, {53, dense(2048, A1), 2, 1536, 1536}, {54, 0, 2, 3072, 1536}, {54, dense(1536, A1), 2, 4608, 1536}, {54, 2 * dense(1536, A1), 2, 6144, 512}};
constexpr int TAIL_COLS[] = {4 * D, A1, A1};
static_assert(dense(2048, 4 * D) <= SEG && dense(2048, A1) + dense(1536, A1) <= SEG && 2 * dense(1536, A1) + dense(512, A1) <= SEG);
constexpr int seg_last_use(int s) { return s == 52 ? 53 : s; }                          // step that reads block s last
// ---- what every batch copies in first
constexpr size_t H_PATCH = 0, H_TAB = H_PATCH + dense(D, 640), H_PRE = H_TAB + 1024 * D * 2, H_POST = H_PRE + 2 * D * 4, H_END = H_POST + 2 * D * 4;
constexpr size_t H_FRAME[2] = {H_END, H_END + dense(D, 640)}, H_VEND = H_END + 2 * dense(D, 640);   // a video: the halves of the patch matrix; only its batches copy them

constexpr int CTRS = ShapeOf<W_I4>::type::W * ShapeOf<W_I4>::type::PER;                    // counters per SM: a warp of a unit in pieces has one
constexpr size_t PIECE = 2 * ShapeOf<W_I4>::type::PART * 16;                             // room for partial sums, per SM: two rounds of pieces
static_assert(ShapeOf<W_I8>::type::PART * ShapeOf<W_I8>::type::PER * 16 <= PIECE && ShapeOf<W_F16>::type::PART * 16 <= PIECE && ShapeOf<W_F16>::type::W <= CTRS && ShapeOf<W_I8>::type::W <= CTRS);

constexpr size_t up(size_t v, size_t a = 256) { return (v + a - 1) / a * a; }
// ordinary host memory on page borders, to be pinned in parts (cudaHostRegister)
#ifdef _WIN32
void* plain_alloc(size_t n) { return _aligned_malloc(n, 4096); }
void plain_free(void* p) { _aligned_free(p); }
#else
void* plain_alloc(size_t n) { return std::aligned_alloc((size_t)2 << 20, up(n, (size_t)2 << 20)); }
void plain_free(void* p) { free(p); }
#endif

Key hash_pixels(const uint8_t* p, size_t n, int w, int h) {
    uint64_t s[8];
    for (int i = 0; i < 8; i++) s[i] = 0x9E3779B97F4A7C15ull * (i + 1) ^ ((uint64_t)w << 32 | (uint32_t)h);
    auto mix = [](uint64_t a, uint64_t b) { return mul_fold(a ^ 0xA0761D6478BD642Full, b ^ 0xE7037ED1A0B428DBull); };
    size_t i = 0;
    for (; i + 64 <= n; i += 64)
        for (int j = 0; j < 8; j++) { uint64_t v; memcpy(&v, p + i + j * 8, 8); s[j] = mix(s[j], v); }
    uint64_t t[8] = {};
    if (i < n) memcpy(t, p + i, n - i);
    for (int j = 0; j < 8; j++) s[j] = mix(s[j], t[j] + n);
    Key k{mix(mix(s[0], s[1]), mix(s[2], s[3])), mix(mix(s[4], s[5]), mix(s[6], s[7]))};
    k.b = mix(k.a, k.b), k.a = mix(k.b, k.a ^ n);
    if (!k.a && !k.b) k.a = 1;
    return k;
}

struct Seg { void* p = nullptr; bool valid = false; cudaEvent_t ev = nullptr; };       // on a card
struct Card {
    int dev = 0, grid = 0;
    bool ready = false;                                     // streams, events, kernel limits exist
    cudaStream_t copy = nullptr, pull = nullptr;            // weights; K and V of the other cards
    cudaEvent_t kv = nullptr, pulled = nullptr, fin = nullptr, order = nullptr, out = nullptr, in[2] = {}, step_ev[STEPS] = {};
    char* stage = nullptr; int turn = 0;                    // without peer access: two pinned pieces for what comes from the other cards
    char* work = nullptr; size_t work_bytes = 0;            // lent
    bool lent = false;                                      // memory came since the last copy of weights: kernels of its last user may still be queued
    std::vector<void*> spare;                               // lent blocks without weights yet
    Seg seg[SEGS];
    // batch
    int p0 = 0, p1 = 0;                                     // its patches
    int kv0 = 0, kvn = 0;                                   // the patches whose K and V it holds: [kv0, kv0 + kvn), all of the list or (pairs) its own
    size_t need = 0;
    char* host = nullptr; size_t host_bytes = 0;            // pinned: tables of the batch
    int fetched = 0, slot = 0, slot_of[2] = {-1, -1};
    int units[2] = {}, need_a[2] = {}, need_b[2] = {};      // window layers, full layers
    std::chrono::steady_clock::time_point shut{};           // before this it takes no pairs: no memory for its streams or tables
    size_t o_pos, o_pic, o_pics, o_rope, o_units[2], o_dst, o_ctr, o_ws, o_scrap, o_x, o_n, o_b, o_q, o_k, o_v, o_ring, o_px, o_x0, o_head;
    char* seg_at(int s) const { return seg[s].valid ? (char*)seg[s].p : work + o_ring + (slot_of[0] == s ? 0 : SEG); }
};
struct Job { std::vector<std::shared_ptr<Entry>> im; int holds = 1; };
constexpr int SLABS = 4096;                                 // most of them, ever
constexpr size_t SLAB_BYTES = (size_t)SLAB * HID * 2, STAGE = 4u << 20;   // STAGE: a piece of K and V on its way through the host
}  // namespace

struct Vision::Impl {
    std::string dir;
    Options opt;
    std::vector<Card> card;
    mutable std::mutex mu;
    Cache cache;
    std::vector<bf16*> slab = std::vector<bf16*>(SLABS);    // host memory of the slabs, null: none
    const void** table = nullptr;                           // the same for the cards
    std::vector<bf16*> gone; std::thread unpinner; bool unpinning = false;   // slabs that left the cache, on their way back to the system
    std::map<int, Job> jobs;
    int next_job = 1;
    std::vector<std::shared_ptr<Entry>> queue, run;         // waiting; in the batch
    bool planned = false;
    int step = -1;                                          // of the batch; STEPS: all launched
    int N = 0;                                              // patches of the batch, padded to whole strips
    std::vector<std::pair<int, int>> ranges[2];             // windows, images
    std::vector<uint32_t> pos; std::vector<uint16_t> pic;
    bool pairs = false;                                     // the batch holds pairs of video frames
    std::vector<int> first;                                 // [image of the batch]: its first patch; one more: the end
    long made = 0;                                          // images computed
    using Clock = std::chrono::steady_clock;
    const bool log_passes = env_int("QE_VISION_LOG", 0) != 0;   // a line per pass
    Clock::time_point pass_planned, pass_begun, pass_ended; int pass_slices = 0;
    // weights on the host
    std::thread loader;
    std::atomic<int> weights{0};                            // 0 not read, 1 being read, 2 there, -1 failed
    Clock::time_point used = Clock::now();                  // the last image job's begin or end (rest)
    bool rested = false;                                    // the weights went back once (rest): never again read ahead
    char *hw = nullptr, *hh = nullptr;                      // SEGS blocks; H_VEND
    // Read behind the start (read_ahead): a piece begins only while `go`; an image that waits sets `hurry`: the rest with all threads
    std::atomic<bool> go{true}, hurry{false}, stop{false};
    bool reg[SEGS] = {};                                    // hw is ordinary memory, pinned block by block: these are
    bool whole = false;                                     // or, where the system refuses that, one block from cudaHostAlloc
    std::mutex reg_mu;
    void free_weights() {                                   // (no loader runs)
        if (hw && whole) cudaFreeHost(hw);
        else if (hw) {
            cudaSetDevice(card[0].dev);
            for (int i = 0; i < SEGS; i++) if (reg[i]) cudaHostUnregister(hw + (size_t)i * SEG);
            plain_free(hw);
        }
        if (hh) cudaFreeHost(hh);
        hw = hh = nullptr, whole = false;
        std::fill(reg, reg + SEGS, false);
    }

    Impl(const std::string& d, std::vector<int> cards, Options o)
        : dir(d), opt(o), cache((int)std::max<size_t>(1, o.cache_bytes / SLAB_BYTES)) {
        for (int c : cards) { card.emplace_back(); card.back().dev = c; }
        opt.peer = opt.peer && env_int("QE_P2P", 1) != 0;
    }
    ~Impl() {
        stop = true;
        if (loader.joinable()) loader.join();
        if (unpinner.joinable()) unpinner.join();
        for (auto& c : card) {
            if (!c.ready) continue;
            cudaSetDevice(c.dev);
            cudaStreamSynchronize(c.copy), cudaStreamSynchronize(c.pull);
            cudaStreamDestroy(c.copy), cudaStreamDestroy(c.pull);
            for (auto e : {c.kv, c.pulled, c.fin, c.order, c.out, c.in[0], c.in[1]}) cudaEventDestroy(e);
            for (auto e : c.step_ev) cudaEventDestroy(e);
            for (auto& s : c.seg) cudaEventDestroy(s.ev);
            for (char* h : {c.host, c.stage}) if (h) cudaFreeHost(h);
        }
        for (auto* v : {&slab, &gone}) for (auto* s : *v) if (s) cudaFreeHost(s);
        if (table) cudaFreeHost(table);
        free_weights();
    }

    // ================================================================ host side
    static void* pinned(size_t n, int dev) {                // null: no memory
        void* p = nullptr;
        cudaSetDevice(dev);
        if (cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        return p;
    }
    // One more slab for the cache; false: no memory. Pinning 109 MB takes long and the engine's worker needs the lock between its steps:
    // it is open meanwhile. Above the limit (images in use fill the cache) only what the host can spare
    bool grow(std::unique_lock<std::mutex>& g) {
        const bool first = !table, over = cache.slabs() >= cache.limit();
        if (cache.slabs() >= SLABS) return false;
        g.unlock();
        const void** t = first ? (const void**)pinned(SLABS * sizeof(void*), card[0].dev) : nullptr;
        if (t) std::fill(t, t + SLABS, nullptr);
        bf16* p = (first && !t) || (over && qe_hostmem::headroom(true) < SLAB_BYTES) ? nullptr : (bf16*)pinned(SLAB_BYTES, card[0].dev);
        g.lock();
        if (t && table) cudaFreeHost(t);                    // (two first images at once)
        else if (t) table = t;
        if (!p || cache.slabs() >= SLABS) { if (p) gone.push_back(p), give_back(); return false; }
        const int s = cache.grow();
        table[s] = slab[s] = p;
        return true;
    }
    void shrink() {                                         // (mu held) slabs above the limit whose images nobody uses any more
        for (int s; (s = cache.shrink()) >= 0;) gone.push_back(slab[s]), table[s] = slab[s] = nullptr;
        give_back();
    }
    void give_back() {                                      // (mu held) on a thread of its own: unpinning may wait for the cards
        if (gone.empty() || unpinning) return;
        if (unpinner.joinable()) unpinner.join();           // (it has ended)
        unpinning = true;
        try {
            unpinner = std::thread([this] {
                cudaSetDevice(card[0].dev);
                for (std::vector<bf16*> v;; v.clear()) {
                    { std::lock_guard<std::mutex> g(mu); v.swap(gone); if (v.empty()) { unpinning = false; return; } }
                    for (auto* s : v) cudaFreeHost(s);
                }
            });
        } catch (const std::system_error&) { unpinning = false; }   // no thread now: the next slab tries again
    }
    bf16* rows_of(const Entry& e) const { return slab[e.slab] + (size_t)e.at * HID; }

    // The loader thread: safetensors -> pinned blocks, each pinned by itself before its first piece, whoever asked for them. behind: behind the start, gently:
    // this thread alone, a piece (30 MiB, or less) at a time and only while `go`; else, or once an image waits, with all threads. The first error ends it
    void load(bool behind) {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            SafeTensors st;
            std::ifstream f(dir + "/model.safetensors.index.json");
            std::stringstream ss;
            ss << f.rdbuf();
            const Json idx = Json::parse(ss.str());
            std::map<std::string, std::set<std::string>> files;
            for (auto& [k, v] : idx["weight_map"].obj)
                if (k.find("vision") != std::string::npos) files[v.str].insert(k);
            if (files.empty()) throw std::runtime_error("no vision tensors in the checkpoint");
            for (auto& [n, names] : files) st.open(dir + "/" + n, &names);
            hw = qe_hostmem::available(true) < SEGS * SEG + H_VEND ? nullptr : (char*)plain_alloc(SEGS * SEG), hh = (char*)pinned(H_VEND, card[0].dev);
            if (!hw || !hh) throw std::runtime_error("no host memory for the image tower (1.7 GB)");
            // Block b is pinned. Pinning stops the launches of every card: 1.7 GB in one call for 0.65 s, a block that nobody has touched yet for 10 ms, one whose pages are there for 4.
            // So: the pages first, one block at a time, and as long a pause behind each, in which the steps launch. All of it takes less time than one call ("pin")
            std::vector<std::mutex> at(SEGS);
            auto pinned_now = [&](int b) {                  // false: the system refuses
                std::lock_guard<std::mutex> own(at[b]);     // (some blocks have several writers: they begin when it is pinned)
                if (whole || reg[b]) return true;
                char* const m = hw + (size_t)b * SEG;
                for (size_t q = 0; q < SEG; q += 4096) const_cast<volatile char*>(m)[q] = 0;
                std::lock_guard<std::mutex> g(reg_mu);
                const auto t = Clock::now();
                cudaSetDevice(card[0].dev);
                if (cudaHostRegister(m, SEG, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) { cudaGetLastError(); return false; }
                reg[b] = true;
                std::this_thread::sleep_for(Clock::now() - t);
                return true;
            };
            if (!pinned_now(0)) {                           // some systems do not pin memory that is there already: then all of it in one call, and the launches stand once
                plain_free(hw), hw = (char*)pinned(SEGS * SEG, card[0].dev), whole = true;
                if (!hw) throw std::runtime_error("no pinned host memory for the image tower (1.7 GB)");
            }
            auto pin = [&](int b) { if (!pinned_now(b)) throw std::runtime_error("no pinned host memory for the image tower"); };
            const std::string V = "model.vision_tower.", L = V + "layers.";
            auto u16 = [&](const std::string& n) { return (const uint16_t*)st.get(n).data; };
            auto src = [&](const std::string& n, int wt, int rows, int cols) {
                Src s;
                const std::string codes = n + (wt == W_I4 ? ".weight_packed" : ".weight");
                if (st.get(codes).nbytes != (wt == W_I4 ? (size_t)rows * cols / 2 : (size_t)rows * cols * (wt == W_F16 ? 2 : 1)))
                    throw std::runtime_error(codes + ": unexpected size (the engine reads the INT4 package of the model)");
                if (wt == W_F16) s.bf = u16(codes);
                else s.q = (const uint8_t*)st.get(codes).data, s.s = u16(n + ".weight_scale");
                if (wt == W_I4) s.o = u16(n + ".weight_min");
                return s;
            };
            auto floats = [&](const std::string& n, int cnt, float* d, bool pairs) { const uint16_t* a = u16(n); for (int i = 0; i < cnt; i++) d[pairs ? pair_col(i) : i] = bf2f(a[pairs ? pair_row(i) : i]); };
            auto same = [](int r) { return r; };
            std::atomic<int> next{0};
            std::mutex em;
            std::string err;                                // of the first piece that failed: nobody begins another one then, all of them go away
            std::atomic<bool> failed{false};
            std::vector<std::thread> th;
            const int nt = std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
            th.reserve(nt);
            std::function<void(bool)> work = [&](bool gentle) {
                for (int l; !stop && !failed && (l = next++) < LAYERS + 10;) try {
                    while (gentle && !hurry && !stop && !go) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    if (stop) return;
                    if (gentle && hurry) {                  // an image waits: the others take what is left (only this thread starts them)
                        gentle = false;
                        try { for (int i = 1; i < nt; i++) th.emplace_back(work, false); } catch (const std::system_error&) {}
                    }
                    pin(l < LAYERS ? l : l < LAYERS + 9 ? TAIL[l - LAYERS].seg : 0);
                    if (l < LAYERS) {
                        const std::string p = L + std::to_string(l) + ".";
                        char* d = hw + (size_t)l * SEG;
                        pack_tiles(W_I4, src(p + "attn.k_proj", W_I4, D, D), D, 0, D / 16, pair_row, d + O_KQ);
                        pack_tiles(W_I4, src(p + "attn.q_proj", W_I4, D, D), D, 0, D / 16, pair_row, d + O_KQ + mat_bytes(W_I4, D, D));
                        pack_tiles(W_I4, src(p + "attn.proj", W_I4, D, D), D, 0, D / 16, wide_col, d + O_O);
                        pack_tiles(W_I4, src(p + "mlp.fc1", W_I4, FF, D), D, 0, FF / 16, wide_col, d + O_F1);
                        pack_tiles(W_I8, src(p + "attn.v_proj", W_I8, D, D), D, 0, D / 16, same, d + O_V);
                        pack_tiles(W_I8, src(p + "mlp.fc2", W_I8, D, FF), FF, 0, D / 16, wide_col, d + O_F2);
                        float *b = (float*)(d + O_B), *n = (float*)(d + O_N);
                        floats(p + "attn.k_proj.bias", D, b + B_KQ, true), floats(p + "attn.q_proj.bias", D, b + B_KQ + D, true);
                        floats(p + "attn.proj.bias", D, b + B_O, false), floats(p + "attn.v_proj.bias", D, b + B_V, false);
                        floats(p + "mlp.fc2.bias", D, b + B_F2, false), floats(p + "mlp.fc1.bias", FF, b + B_F1, false);
                        floats(p + "norm1.weight", D, n, false), floats(p + "norm1.bias", D, n + D, false);
                        floats(p + "norm2.weight", D, n + 2 * D, false), floats(p + "norm2.bias", D, n + 3 * D, false);
                    } else if (l < LAYERS + 9) {
                        const Piece& t = TAIL[l - LAYERS];
                        const char* nm[] = {"model.vision_adapter.fc1", "model.vision_adapter.fc2", "model.vision_projection"};
                        const int K = TAIL_COLS[t.mat];
                        pack_tiles(W_F16, src(nm[t.mat], W_F16, t.mat == 2 ? HID : A1, K), K, 0, t.rows / 16, [&](int r) { return wide_col(r) + t.row0; }, hw + (size_t)t.seg * SEG + t.off);
                    } else {                                // an image is two equal frames: the halves of the patch matrix add up
                        const uint16_t* a = src(V + "patch_embedder.patch_embedding", W_F16, D, 1176).bf;
                        std::vector<float> sum((size_t)D * 640, 0.f), one[2] = {sum, sum};
                        for (int r = 0; r < D; r++)
                            for (int k = 0; k < 588; k++) {
                                const size_t i = (size_t)r * 640 + k;
                                sum[i] = (one[0][i] = bf2f(a[r * 1176 + k])) + (one[1][i] = bf2f(a[r * 1176 + 588 + k]));
                            }
                        Src q;
                        q.f = sum.data();
                        pack_tiles(W_F16, q, 640, 0, D / 16, wide_col, hh + H_PATCH);
                        for (int f = 0; f < 2; f++) q.f = one[f].data(), pack_tiles(W_F16, q, 640, 0, D / 16, wide_col, hh + H_FRAME[f]);
                        if (st.get(V + "patch_embedder.position_embedding_table.weight").nbytes != 1024 * D * 2) throw std::runtime_error("unexpected position table");
                        memcpy(hh + H_TAB, u16(V + "patch_embedder.position_embedding_table.weight"), 1024 * D * 2);
                        floats(V + "ln_pre.weight", D, (float*)(hh + H_PRE), false), floats(V + "ln_pre.bias", D, (float*)(hh + H_PRE) + D, false);
                        floats(V + "ln_post.weight", D, (float*)(hh + H_POST), false), floats(V + "ln_post.bias", D, (float*)(hh + H_POST) + D, false);
                    }
                } catch (const std::exception& e) { std::lock_guard<std::mutex> g(em); if (!failed) err = e.what(), failed = true; }
            };
            const bool calm = behind && !hurry;
            try { for (int i = 1; i < nt && !calm; i++) th.emplace_back(work, false); } catch (const std::system_error&) {}   // fewer threads do it too
            work(calm);
            for (auto& t : th) t.join();
            if (stop) throw std::runtime_error("the engine ends");
            if (!err.empty()) throw std::runtime_error(err);
            fprintf(stderr, "glimmer: image tower read: %.2f GB of pinned host memory, %.1f s%s\n", (SEGS * SEG + H_VEND) / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                    !behind ? "" : hurry ? " (begun behind the start, ended by an image)" : " (behind the start, while nobody asked for anything)");
            weights = 2;
        } catch (const std::exception& e) {
            if (!stop) fprintf(stderr, "glimmer: image tower not read: %s; an image after %d s tries again\n", e.what(), RETRY_S);
            free_weights();
            failed_at = std::chrono::steady_clock::now();
            weights = -1;
        }
    }
    // (mu held) GLIMMER_TOWER_REST_S: the weights' pinned host memory back to the system after `after` seconds without an image job; the next fresh
    // image reads them again (submit, start_loader). Their last copies to a card are waited for
    bool rest(double after) {
        if (weights != 2 || !jobs.empty() || !queue.empty() || !run.empty() || std::chrono::duration<double>(Clock::now() - used).count() < after) return false;
        for (auto& c : card) if (c.ready) cudaSetDevice(c.dev), cudaStreamSynchronize(c.copy), cudaStreamSynchronize(c.pull);
        if (loader.joinable()) loader.join();               // (it has ended: weights == 2)
        free_weights();
        weights = 0, rested = true;
        fprintf(stderr, "glimmer: image tower: its %.2f GB of pinned host memory given back after %.0f s without images (GLIMMER_TOWER_REST_S); the next image reads them again\n",
                (SEGS * SEG + H_VEND) / 1e9, after);
        return true;
    }
    static constexpr int RETRY_S = 60;
    std::chrono::steady_clock::time_point failed_at;
    bool start_loader(bool behind = false) {                // (mu held) false: it failed a moment ago
        if (weights == 1 && !behind) hurry = true;          // (it reads gently: now with all threads)
        if (weights > 0) return true;
        if (weights < 0) {
            if (std::chrono::steady_clock::now() - failed_at < std::chrono::seconds(RETRY_S)) return false;
            loader.join();
        }
        weights = 1, hurry = !behind;
        try { loader = std::thread([this, behind] { load(behind); }); }
        catch (const std::system_error&) { weights = 0; return false; }   // no thread now: the next image tries again
        return true;
    }

    // ================================================================ a batch
    template <int WT, int EPI, class F> static void lim_mul(F&& lim) { using P = typename ShapeOf<WT>::type; lim(k_mul<WT, EPI, P>, m_smem<WT, P>()); }
    bool open_card(Card& c) {                               // false: no memory for it now; what it got stays for the next try
        if (c.ready) return true;
        CUDA_CHECK(cudaSetDevice(c.dev));
        cudaDeviceProp pr;
        CUDA_CHECK(cudaGetDeviceProperties(&pr, c.dev));
        c.grid = pr.multiProcessorCount;
        bool ok = true;
        auto got = [&](cudaError_t e) { if (e != cudaSuccess) (void)cudaGetLastError(), ok = false; return e == cudaSuccess; };
        for (auto* s : {&c.copy, &c.pull}) if (!*s && !got(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking))) *s = nullptr;
        std::vector<cudaEvent_t*> ev{&c.kv, &c.pulled, &c.fin, &c.order, &c.out, &c.in[0], &c.in[1]};
        for (auto& e : c.step_ev) ev.push_back(&e);
        for (auto& s : c.seg) ev.push_back(&s.ev);
        for (auto* e : ev) if (!*e && !got(cudaEventCreateWithFlags(e, cudaEventDisableTiming))) *e = nullptr;
        for (auto& o : card) {                              // direct copies between the cards; without it (or refused) the driver goes through the host
            int can = 0;
            if (opt.peer && o.dev != c.dev && cudaDeviceCanAccessPeer(&can, c.dev, o.dev) == cudaSuccess && can && cudaDeviceEnablePeerAccess(o.dev, 0) != cudaSuccess) (void)cudaGetLastError();
        }
        if (!opt.peer && card.size() > 1 && !c.stage) ok &= (c.stage = (char*)pinned(2 * STAGE, c.dev)) != nullptr;
        auto lim = [&](auto* k, int b) { got(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
        lim_mul<W_I4, E_ROPE>(lim), lim_mul<W_I4, E_ADD>(lim), lim_mul<W_I4, E_GELU>(lim), lim_mul<W_I8, E_VAL>(lim), lim_mul<W_I8, E_ADD>(lim);
        lim_mul<W_F16, E_ADD>(lim), lim_mul<W_F16, E_GELU>(lim), lim_mul<W_F16, E_F32>(lim);
        lim(k_attn, A_SMEM);
        return c.ready = ok;
    }
    bool tables(Card& c) {                                  // pinned memory for the tables of the batch, laid out as in the work block; false: none
        if (c.host_bytes >= c.o_ctr) return true;
        if (c.host) CUDA_CHECK(cudaFreeHost(c.host));
        c.host_bytes = c.o_ctr + c.o_ctr / 2;
        c.host = (char*)pinned(c.host_bytes, c.dev);
        if (!c.host) c.host_bytes = 0;
        return c.host;
    }
    int missing(const Card& c) const { int n = 0; for (auto& s : c.seg) n += !s.valid; return n; }

    // offsets inside the work block of card c; returns its size
    size_t layout(Card& c, int max_dim, int npics, size_t nu0, size_t nu1) {
        const size_t n = c.p1 - c.p0;
        size_t o = 0;
        auto at = [&](size_t b) { const size_t r = o; o += up(b); return r; };
        c.o_pos = at((size_t)N * 4), c.o_pic = at((size_t)N * 2), c.o_pics = at((size_t)npics * 2 * sizeof(Pic)), c.o_rope = at((size_t)(max_dim + 1) * 24 * 8);
        c.o_units[0] = at(nu0 * sizeof(Range)), c.o_units[1] = at(nu1 * sizeof(Range)), c.o_dst = at(n / 4 * 8);
        c.o_ctr = at((CTRS * c.grid + 2) * 4), c.o_ws = at((size_t)c.grid * PIECE);
        c.o_scrap = pairs ? at((size_t)HID * 2) : 0;
        c.o_x = at(n * D * 4), c.o_n = at(n * D * 2);
        // one region, three uses: pixels and patches at the start; q, k, v; the wide activations (and the last rows)
        c.o_b = o;
        c.o_q = o, c.o_k = o + up(n * D * 2), c.o_v = c.o_k + up((size_t)c.kvn * D * 2);
        const size_t head = pairs ? H_VEND : H_END;
        c.o_head = o, c.o_x0 = o + up(head), c.o_px = c.o_x0 + up(n * 640 * 2);
        const size_t qkv = up(n * D * 2) + 2 * up((size_t)c.kvn * D * 2), wide = std::min<size_t>(n, MLP) * FF * 2, start = up(head) + up(n * 1280) + up(((size_t)N * 588 + 256 * npics) * (pairs ? 2 : 1)), last = n / 4 * HID * 4;
        o += up(std::max(std::max(qkv, wide), std::max(start, last)));
        c.o_ring = o;
        if (missing(c) > (int)c.spare.size()) o += 2 * SEG;
        return c.need = o;
    }
    static size_t units_of(const std::vector<std::pair<int, int>>& r, int p0, int p1) {
        size_t n = 0;
        for (auto [a, b] : r) { const int x = std::max(a, p0), y = std::min(b, p1); if (x < y) n += (size_t)((y - x + 127) / 128) * 16; }
        return n;
    }
    // The list of the first `images` of the queue: one behind the other, window by window. Returns its length.
    // A pair of a video begins at a multiple of 64 patches, so its strips of keys and values (64 patches each, counted from the list's start) lie as if it
    // were alone: with the products in whole units (mul) its rows have the same bits in every batch and on every card. The 16 to 48 patches between two
    // pairs are a tiny image of their own (the corner of the pair before them, a window and a range: nobody else sees them); their rows go nowhere (o_scrap)
    int list(int images) {
        pairs = queue[0]->pair;
        first.assign(images + 1, 0);
        for (int k = 0; k < 2; k++) ranges[k].clear();
        int p = 0;
        for (int i = 0; i < images; i++) {
            const Entry& e = *queue[i];
            first[i] = p;
            ranges[1].push_back({p, p + e.patches()});
            for (int wy = 0; wy < e.gh; wy += 16)
                for (int wx = 0; wx < e.gw; wx += 16) { const int m = std::min(16, e.gh - wy) * std::min(16, e.gw - wx) * 4; ranges[0].push_back({p, p + m}); p += m; }
            if (pairs && i + 1 < images && p % 64) { const int g = 64 - p % 64; ranges[0].push_back({p, p + g}), ranges[1].push_back({p, p + g}), p += g; }
        }
        return first[images] = p;
    }
    bool try_batch(int images, int cards_used, const size_t* avail) {
        // cards with the most room first
        std::vector<int> by(card.size());
        for (size_t i = 0; i < by.size(); i++) by[i] = (int)i;
        std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return avail[a] > avail[b]; });
        by.resize(cards_used);
        std::sort(by.begin(), by.end());
        int dim = 0;
        const int n = list(images);
        for (int i = 0; i < images; i++) dim = std::max(dim, 2 * std::max(queue[i]->gh, queue[i]->gw));
        N = (n + 63) / 64 * 64;
        for (auto& c : card) c.p0 = c.p1 = 0, c.need = 0, c.kv0 = 0, c.kvn = N;
        if (pairs && cards_used > images) return false;
        for (int i = 0; i < cards_used; i++) {
            Card& c = card[by[i]];
            // an image: equal ranges of patches. Pairs: whole ones, as many a card: no card needs K or V of another one, and keeps only its own
            auto cut = [&](int j) { return j == cards_used ? n : pairs ? first[(int)((int64_t)images * j / cards_used)] : (int)((int64_t)n * j / cards_used + 64) / 128 * 128; };
            c.p0 = cut(i), c.p1 = cut(i + 1);
            if (pairs) c.kv0 = c.p0, c.kvn = (c.p1 - c.p0 + 63) / 64 * 64;
            if (c.p0 >= c.p1) return false;
            if (!c.grid) { cudaDeviceProp pr; CUDA_CHECK(cudaGetDeviceProperties(&pr, c.dev)); c.grid = pr.multiProcessorCount; }
            if (layout(c, dim, images, units_of(ranges[0], c.p0, c.p1), units_of(ranges[1], c.p0, c.p1)) > avail[by[i]]) return false;
        }
        return true;
    }
    bool plan(const size_t* free) {
        std::lock_guard<std::mutex> g(mu);
        poll();
        std::vector<size_t> avail(card.size());             // the block of the last batch serves as well as a new one
        for (size_t i = 0; i < card.size(); i++) avail[i] = std::max(free[i], card[i].work_bytes);
        if (!run.empty()) {
            if (!planned) return false;
            bool fits = true;
            for (size_t i = 0; i < card.size(); i++) fits &= need_now(card[i]) <= avail[i];
            if (fits) return true;
            planned = false;                                // its memory went to somebody else: anew, from what there is now
            for (auto& e : run) e->st = Entry::Queued;
            queue.insert(queue.begin(), run.begin(), run.end()), run.clear();
            for (size_t i = queue.size(); i--;) if (!queue[i]->refs) cache.drop(queue[i]), queue.erase(queue.begin() + i);   // released meanwhile
        }
        if (weights < 0) for (auto& e : queue) e->st = Entry::Failed;
        if (weights < 0) queue.clear();
        if (!queue.empty() && !weights) start_loader();     // (rest took them while this image was on its way here)
        if (queue.empty() || weights != 2) return false;
        if (queue[0]->pair) for (size_t i = 0; i < card.size(); i++) if (Clock::now() < card[i].shut) avail[i] = 0;
        if (queue[0]->pair) {                               // as many cards as have room for a pair, then as many pairs as fit, the same number a card:
            int most = 0, n = 0;                            // with one more on one card the others would wait for it (10 pairs on three cards take as long as 12)
            const int cards = (int)card.size();
            while (most < (int)queue.size() && most < 256 && queue[most]->pair && (!most || n + queue[most]->patches() + 48 <= 32768 * cards)) n += queue[most++]->patches() + 48;
            for (int c = std::min(cards, most); c >= 1; c--)
                for (int k = most; k >= c; k = (k - 1) / c * c)   // all that wait, if they fit (a pass more takes longer), else a multiple of the cards
                    if (try_batch(k, c, avail.data())) return start_batch(k);
            return false;
        }
        if (!opt.cut_images) for (size_t i = 1; i < avail.size(); i++) avail[i] = 0;
        int most = 0, n = 0;
        while (most < (int)queue.size() && most < 256 && queue[most]->pair == queue[0]->pair && (!most || n + queue[most]->patches() <= 32768)) n += queue[most++]->patches();
        for (int k = most; k >= 1; k = k > 1 ? k / 2 : 0) {
            n = 0;
            for (int i = 0; i < k; i++) n += queue[i]->patches();
            const int want = std::max(1, std::min((int)card.size(), n / SPLIT_MIN));
            for (int c = want; c >= 1; c--)
                if (try_batch(k, c, avail.data())) return start_batch(k);
            for (int c = want + 1; c <= (int)card.size(); c++)
                if (try_batch(k, c, avail.data())) return start_batch(k);
        }
        return false;
    }
    static constexpr int SPLIT_MIN = 1024;                  // patches per card below which another card does not help

    bool start_batch(int k) {                               // false: no memory for what it needs beside the lent; its images have failed
        run.assign(queue.begin(), queue.begin() + k), queue.erase(queue.begin(), queue.begin() + k);
        pos.assign(N, 0x00010001u), pic.assign(N, 0);
        int p = 0;
        for (int i = 0; i < k; i++) {
            Entry& e = *run[i];
            e.st = Entry::Running;
            if (e.pair) {
                p = first[i];
                video_order(e.gh, e.gw, [&](int y, int x) { pos[p] = (uint32_t)(y + 1) << 16 | (uint32_t)(x + 1), pic[p++] = (uint16_t)i; });
                for (; p < first[i + 1]; p++) pic[p] = (uint16_t)i;   // the patches up to the next pair: the corner of this one
                continue;
            }
            for (int wy = 0; wy < e.gh; wy += 16)
                for (int wx = 0; wx < e.gw; wx += 16)
                    for (int y = wy; y < std::min(wy + 16, e.gh); y++)
                        for (int x = wx; x < std::min(wx + 16, e.gw); x++)
                            for (int a = 0; a < 4; a++, p++) pos[p] = (uint32_t)(2 * y + (a >> 1) + 1) << 16 | (2 * x + (a & 1) + 1), pic[p] = (uint16_t)i;
        }
        for (auto& c : card) {
            for (int f = 0; f < 2; f++) {
                c.need_a[f] = c.p0, c.need_b[f] = c.p1;
                for (auto [a, b] : ranges[f]) if (a < c.p1 && b > c.p0) c.need_a[f] = std::min(c.need_a[f], a), c.need_b[f] = std::max(c.need_b[f], b);
            }
            c.fetched = 0, c.slot = 0, c.slot_of[0] = c.slot_of[1] = -1;
        }
        step = -1, planned = true, pass_planned = Clock::now(), pass_slices = 0;
        Card* without = nullptr;
        for (auto& c : card) if (c.p1 > c.p0 && planned && !(open_card(c) && tables(c))) planned = false, without = &c;
        if (planned) return true;
        bool others = false;
        for (auto& c : card) others |= &c != without && Clock::now() >= c.shut;
        if (pairs && others) {                              // another card can do it, now or when it has room: from the queue again, without this one
            fprintf(stderr, "glimmer: image tower: no memory for the streams or tables on card %d: the others do its part for %d s\n", without->dev, RETRY_S);
            without->shut = Clock::now() + std::chrono::seconds(RETRY_S);
            for (auto& e : run) e->st = Entry::Queued;
            queue.insert(queue.begin(), run.begin(), run.end()), run.clear();
            for (auto& c : card) c.p0 = c.p1 = 0;
            return false;
        }
        fprintf(stderr, "glimmer: image tower: no memory for the streams or tables of a batch: %d image(s) failed\n", k);
        for (auto& e : run) e->st = Entry::Failed;
        run.clear();
        for (auto& c : card) c.p0 = c.p1 = 0;
        return false;
    }
    size_t need_now(const Card& c) const { return c.p1 > c.p0 ? c.o_ring + (missing(c) > (int)c.spare.size() ? 2 * SEG : 0) : 0; }

    // ---------------------------------------------------------------- launches
    template <int WT, int EPI> void mul(Card& c, cudaStream_t s, Mul m) {
        using P = typename ShapeOf<WT>::type;
        const int grid = c.grid * P::PER;
        // pairs: no unit in pieces. Which units are cut depends on the batch's size, and pieces add up in another order than a whole unit
        const Plan p = plan_mul(m.N, m.K, m.T, P::ROWS, P::TOK, grid, pairs ? 0 : (int)(c.grid * PIECE / (P::PART * 16)));
        k_mul<WT, EPI, P><<<grid, P::TH, m_smem<WT, P>(), s>>>(m, p, (unsigned*)(c.work + c.o_ctr), (float4*)(c.work + c.o_ws));
    }
    void fetch(Card& c, cudaStream_t st, int upto) {        // weight blocks in order: into lent memory far ahead, into the ring one ahead
        for (; c.fetched < SEGS; c.fetched++) {
            const int s = c.fetched;
            Seg& g = c.seg[s];
            if (g.valid) continue;
            void* dst;
            if (!c.spare.empty()) {
                if (s > upto + 6) return;
                g.p = dst = c.spare.back(), c.spare.pop_back(), g.valid = true;
            } else {
                if (s > upto) return;
                const int old = c.slot_of[c.slot];
                if (old >= 0) CUDA_CHECK(cudaStreamWaitEvent(c.copy, c.step_ev[seg_last_use(old)]));
                dst = c.work + c.o_ring + c.slot * SEG, c.slot_of[c.slot] = s, c.slot ^= 1;
            }
            if (c.lent) {                                   // what used the memory before may still be queued on the engine's stream
                CUDA_CHECK(cudaEventRecord(c.order, st));
                CUDA_CHECK(cudaStreamWaitEvent(c.copy, c.order));
                c.lent = false;
            }
            CUDA_CHECK(cudaMemcpyAsync(dst, hw + (size_t)s * SEG, s < LAYERS ? O_END : SEG, cudaMemcpyHostToDevice, c.copy));
            CUDA_CHECK(cudaEventRecord(g.ev, c.copy));
        }
    }
    void prepare(Card& c, cudaStream_t s) {
        const int n = c.p1 - c.p0;
        char* h = c.host;
        memcpy(h + c.o_pos, pos.data(), (size_t)N * 4), memcpy(h + c.o_pic, pic.data(), (size_t)N * 2);
        fetch(c, s, 0);
        size_t px = c.o_px;
        int dim = 0;
        for (size_t i = 0; i < run.size(); i++) {
            const Entry& e = *run[i];
            const size_t b = (size_t)e.patches() * 14 * 14 * 3;    // of a frame
            const int q = first[i], frames = pairs ? 2 : 1;
            dim = std::max(dim, 2 * std::max(e.gh, e.gw));
            for (int f = 0; f < frames; f++) ((Pic*)(h + c.o_pics))[f * run.size() + i] = {(const uint8_t*)(c.work + px + f * b), 2 * e.gh, 2 * e.gw};
            if (q < c.p1 && q + e.patches() > c.p0) CUDA_CHECK(cudaMemcpyAsync(c.work + px, rows_of(e), b * frames, cudaMemcpyHostToDevice, s));
            px += up(b * frames);
        }
        for (int i = 0; i <= dim; i++)
            for (int j = 0; j < 24; j++) { const double a = i * std::pow(10000.0, -j / 24.0); ((float2*)(h + c.o_rope))[i * 24 + j] = make_float2((float)std::cos(a), (float)std::sin(a)); }
        for (int f = 0; f < 2; f++) {                       // long ranges first; the query tiles of a head together: they read the same keys
            auto r = ranges[f];
            std::stable_sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.second - a.first > b.second - b.first; });
            Range* u = (Range*)(h + c.o_units[f]);
            int k = 0;
            for (auto [a, b] : r) {
                const int x = std::max(a, c.p0), y = std::min(b, c.p1);
                for (int hd = 0; hd < 16 && x < y; hd++)
                    for (int q = x; q < y; q += 128) u[k++] = {q, hd << 16 | std::min(128, y - q), a, b};
            }
            c.units[f] = k;
        }
        bf16** dst = (bf16**)(h + c.o_dst);
        for (int per = pairs ? 16 : 4, cut = pairs ? 2 : 1, i = 0; i < n / per; i++) {
            const int p = c.p0 + per * i;
            const Entry& e = *run[pic[p]];
            if (p >= first[pic[p]] + e.patches()) { dst[i] = (bf16*)(c.work + c.o_scrap); continue; }   // between two pairs
            dst[i] = rows_of(e) + (size_t)((((pos[p] >> 16) - 1) >> cut) * (pairs ? e.gw / 2 : e.gw) + (((pos[p] & 0xffff) - 1) >> cut)) * HID;
        }
        char* w = c.work;
        CUDA_CHECK(cudaMemcpyAsync(w, h, c.o_ctr, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(w + c.o_head, hh, pairs ? H_VEND : H_END, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemsetAsync(w + c.o_ctr, 0, (CTRS * c.grid + 2) * 4, s));
        const uint32_t* ps = (uint32_t*)(w + c.o_pos) + c.p0;
        const uint16_t* pi = (uint16_t*)(w + c.o_pic) + c.p0;
        k_place<<<n, 256, 0, s>>>((Pic*)(w + c.o_pics), ps, pi, (bf16*)(w + c.o_head + H_TAB), (float*)(w + c.o_x));
        for (int f = 0; f < (pairs ? 2 : 1); f++) {         // a pair: each frame with its half of the matrix, one after the other through the same memory
            k_patch<<<n, 128, 0, s>>>((Pic*)(w + c.o_pics) + f * run.size(), ps, pi, (f16*)(w + c.o_x0));
            mul<W_F16, E_ADD>(c, s, {w + c.o_head + (pairs ? H_FRAME[f] : H_PATCH), nullptr, D, 640, (f16*)(w + c.o_x0), n, w + c.o_x, D, 0});
        }
        k_norm<2><<<n, 128, 0, s>>>((float*)(w + c.o_x), (float*)(w + c.o_head + H_PRE), (float*)(w + c.o_head + H_PRE) + D, nullptr);
    }
    // K and V of a layer: products, then the parts of the other cards' that this card's queries see
    void layer_kv(Card& c, cudaStream_t s, int l) {
        const char* g = c.seg_at(l);
        char* w = c.work;
        const int n = c.p1 - c.p0;
        const float *b = (const float*)(g + O_B), *nw = (const float*)(g + O_N);
        CUDA_CHECK(cudaStreamWaitEvent(s, c.seg[l].ev));
        f16* x = (f16*)(w + c.o_n);
        k_norm<0><<<n, 128, 0, s>>>((float*)(w + c.o_x), nw, nw + D, x);
        const float2* rp = (float2*)(w + c.o_rope);
        const uint32_t* ps = (uint32_t*)(w + c.o_pos) + c.p0;
        mul<W_I4, E_ROPE>(c, s, {g + O_KQ, b + B_KQ, D, D, x, n, (f16*)(w + c.o_k) + (size_t)(c.p0 - c.kv0) * D, D, 0, rp, ps, 1.f});
        mul<W_I8, E_VAL>(c, s, {g + O_V, b + B_V, D, D, x, n, w + c.o_v, 0, 0, nullptr, nullptr, 0.f, c.p0 - c.kv0});
        if (n < N) CUDA_CHECK(cudaEventRecord(c.kv, s));
        mul<W_I4, E_ROPE>(c, s, {g + O_KQ + mat_bytes(W_I4, D, D), b + B_KQ + D, D, D, x, n, w + c.o_q, D, 0, rp, ps, Q_MUL});
    }
    bool pulls(const Card& c, int f) const { return c.need_a[f] < c.p0 || c.need_b[f] > c.p1; }
    // rows of card o to card c. Without peer access never by the driver's choice: other parts of the process may have switched it on
    void bring(Card& c, Card& o, size_t to, size_t from, size_t n) {
        if (opt.peer) { CUDA_CHECK(cudaMemcpyPeerAsync(c.work + to, c.dev, o.work + from, o.dev, n, c.pull)); return; }
        for (size_t at = 0; at < n; at += STAGE) {
            const size_t b = std::min(STAGE, n - at);
            char* h = c.stage + (c.turn ^= 1) * STAGE;
            CUDA_CHECK(cudaStreamWaitEvent(o.pull, c.in[c.turn]));   // the piece before it has left the buffer
            CUDA_CHECK(cudaMemcpyAsync(h, o.work + from + at, b, cudaMemcpyDeviceToHost, o.pull));
            CUDA_CHECK(cudaEventRecord(o.out, o.pull));
            CUDA_CHECK(cudaStreamWaitEvent(c.pull, o.out));
            CUDA_CHECK(cudaMemcpyAsync(c.work + to + at, h, b, cudaMemcpyHostToDevice, c.pull));
            CUDA_CHECK(cudaEventRecord(c.in[c.turn], c.pull));
        }
    }
    void layer_pull(Card& c, int l) {
        const int f = full_layer(l);
        if (c.p1 <= c.p0 || !pulls(c, f)) return;
        CUDA_CHECK(cudaSetDevice(c.dev));
        CUDA_CHECK(cudaStreamWaitEvent(c.pull, c.kv));      // the copies land where this card's last layer had its wide activations: it must be through
        for (auto& o : card) {
            if (&o == &c || o.p1 <= o.p0) continue;
            const int a = std::max(c.need_a[f], o.p0), b = std::min(c.need_b[f], o.p1);
            if (a >= b) continue;
            CUDA_CHECK(cudaStreamWaitEvent(opt.peer ? c.pull : o.pull, o.kv));
            const size_t ck = (size_t)c.kv0 * D * 2, ok = (size_t)o.kv0 * D * 2;   // (0 where anything travels)
            bring(c, o, c.o_k + (size_t)a * D * 2 - ck, o.o_k + (size_t)a * D * 2 - ok, (size_t)(b - a) * D * 2);
            const size_t v0 = (size_t)(a / 64) * 64 * D * 2, v1 = (size_t)((b + 63) / 64) * 64 * D * 2;
            bring(c, o, c.o_v + v0 - ck, o.o_v + v0 - ok, v1 - v0);
        }
        CUDA_CHECK(cudaEventRecord(c.pulled, c.pull));
    }
    void layer_rest(Card& c, cudaStream_t s, int l) {
        const char* g = c.seg_at(l);
        char* w = c.work;
        const int n = c.p1 - c.p0, f = full_layer(l);
        const float *b = (const float*)(g + O_B), *nw = (const float*)(g + O_N);
        f16* x = (f16*)(w + c.o_n);
        float* r = (float*)(w + c.o_x);
        if (pulls(c, f)) CUDA_CHECK(cudaStreamWaitEvent(s, c.pulled));
        const size_t kv = (size_t)c.kv0 * D;               // the kernel counts keys and values from the list's start
        k_attn<<<c.grid, A_TH, A_SMEM, s>>>((f16*)(w + c.o_q), (f16*)(w + c.o_k) - kv, (f16*)(w + c.o_v) - kv, x, c.p0, (Range*)(w + c.o_units[f]), c.units[f], c.grid, (unsigned*)(w + c.o_ctr));
        mul<W_I4, E_ADD>(c, s, {g + O_O, b + B_O, D, D, x, n, r, D, 0});
        k_norm<0><<<n, 128, 0, s>>>(r, nw + 2 * D, nw + 3 * D, x);
        for (auto& o : card)                                // the wide activations go where K and V are: the others have read them
            if (&o != &c && o.p1 > o.p0 && o.need_a[f] < c.p1 && o.need_b[f] > c.p0) CUDA_CHECK(cudaStreamWaitEvent(s, o.pulled));
        for (int a = 0; a < n; a += MLP) {
            const int t = std::min(MLP, n - a);
            f16* y = (f16*)(w + c.o_b);
            mul<W_I4, E_GELU>(c, s, {g + O_F1, b + B_F1, FF, D, x + (size_t)a * D, t, y, FF, 0});
            mul<W_I8, E_ADD>(c, s, {g + O_F2, b + B_F2, D, FF, y, t, r + (size_t)a * D, D, 0});
        }
    }
    void tail(Card& c, cudaStream_t s, int st) {            // steps 50..54
        char* w = c.work;
        const int n = c.p1 - c.p0, m = n / (pairs ? 16 : 4);
        f16 *x = (f16*)(w + c.o_n), *y1 = (f16*)(w + c.o_x), *y2 = y1 + (size_t)m * A1;
        float* z = (float*)(w + c.o_b);
        if (st == 50) {
            CUDA_CHECK(cudaMemcpyAsync(w + c.o_b, hh + H_POST, 2 * D * 4, cudaMemcpyHostToDevice, s));
            if (pairs) {
                k_norm<2><<<n, 128, 0, s>>>((float*)(w + c.o_x), (float*)(w + c.o_b), (float*)(w + c.o_b) + D, nullptr);
                k_pool<<<m, 256, 0, s>>>((float*)(w + c.o_x), x);
            } else k_norm<1><<<n, 128, 0, s>>>((float*)(w + c.o_x), (float*)(w + c.o_b), (float*)(w + c.o_b) + D, x);
        }
        CUDA_CHECK(cudaStreamWaitEvent(s, c.seg[st].ev));
        for (const Piece& t : TAIL) {
            const int at = t.mat < 2 ? t.seg : std::max(t.seg, 53);   // the projection needs both halves of fc2
            if (at != st) continue;
            const char* g = c.seg_at(t.seg) + t.off;
            if (t.mat == 0) mul<W_F16, E_GELU>(c, s, {g, nullptr, t.rows, 4 * D, x, m, y1, A1, t.row0});
            else if (t.mat == 1) mul<W_F16, E_GELU>(c, s, {g, nullptr, t.rows, A1, y1, m, y2, A1, t.row0});
            else mul<W_F16, E_F32>(c, s, {g, nullptr, t.rows, A1, y2, m, z, HID, t.row0});
        }
        if (st == STEPS - 1) {
            k_out<<<m, 256, 0, s>>>(z, (bf16**)(w + c.o_dst));
            CUDA_CHECK(cudaEventRecord(c.fin, s));
        }
    }
    double step_us(int st) const {                          // rough time of a step on the fullest card, for the budget
        double us = 0;
        for (auto& c : card) {
            const double n = c.p1 - c.p0, keys = full_layer(st) ? c.need_b[1] - c.need_a[1] : std::min(1024, N);
            us = std::max(us, st < LAYERS ? n * (36.9e6 / 60e6 + keys * 3072 / 42e6) : n * 0.1);
        }
        return us;
    }
    // A launch failed in the middle of a step: the step cannot be repeated (a layer would add to the residual twice). The images of the batch have failed; what was
    // launched for them ends first: it still writes to their rows' place and reads the lent memory
    void drop_run(cudaStream_t const* streams) {
        for (size_t i = 0; i < card.size(); i++) {
            Card& c = card[i];
            if (c.p1 <= c.p0) continue;
            (void)cudaSetDevice(c.dev);
            for (cudaStream_t s : {streams[i], c.copy, c.pull}) if (s) (void)cudaStreamSynchronize(s);
            for (Seg& b : c.seg) if (b.valid) c.spare.push_back(b.p), b.p = nullptr, b.valid = false;   // (the copy of one may be what failed)
            c.p0 = c.p1 = 0;
        }
        (void)cudaGetLastError();
        fprintf(stderr, "glimmer: image tower: a launch failed: %zu image(s) failed\n", run.size());
        for (auto& e : run) e->st = Entry::Failed;
        run.clear(), planned = false;
    }
    bool advance(cudaStream_t const* streams, int budget) {
        std::lock_guard<std::mutex> g(mu);
        poll();
        if (run.empty() || step >= STEPS) return false;
        if (planned) for (auto& c : card) if (c.work_bytes < need_now(c)) return true;   // still to be lent
        planned = false;
        try { return launch(streams, budget); } catch (...) { drop_run(streams); throw; }
    }
    bool launch(cudaStream_t const* streams, int budget) {  // (mu held)
        double used = 0;
        auto each = [&](auto&& f) { for (size_t i = 0; i < card.size(); i++) if (card[i].p1 > card[i].p0) { CUDA_CHECK(cudaSetDevice(card[i].dev)); f(card[i], streams[i]); } };
        if (step < 0) each([&](Card& c, cudaStream_t s) { prepare(c, s); }), step = 0, pass_begun = Clock::now();
        pass_slices++;
        do {
            const int st = step;
            if (st < LAYERS) {
                each([&](Card& c, cudaStream_t s) { layer_kv(c, s, st); });
                for (auto& c : card) layer_pull(c, st);
                each([&](Card& c, cudaStream_t s) { layer_rest(c, s, st); });
            } else each([&](Card& c, cudaStream_t s) { tail(c, s, st); });
            each([&](Card& c, cudaStream_t s) { CUDA_CHECK(cudaEventRecord(c.step_ev[st], s)); fetch(c, s, st + 1); });
            used += step_us(st);
        } while (++step < STEPS && (budget <= 0 || used + step_us(step) <= budget));
        return step < STEPS;
    }
    void poll() {                                           // (mu held) the batch's end
        if (run.empty() || step < STEPS) return;
        for (auto& c : card)
            if (c.p1 > c.p0) {
                const cudaError_t e = cudaEventQuery(c.fin);
                if (e == cudaErrorNotReady) return;
                CUDA_CHECK(e);
            }
        for (auto& e : run) e->st = Entry::Ready, e->place = e->n, made++;   // (its pixels are gone)
        if (log_passes) {
            const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const Clock::time_point now = Clock::now();
            std::string per;
            for (auto& c : card) per += (per.empty() ? "" : " / ") + std::to_string(c.p1 - c.p0);
            fprintf(stderr, "glimmer: tower pass: %zu %s, patches by card %s; %.0f ms from its first launch to its end, in %d slices; planned %.1f ms before the launch, %.1f ms after the pass before; %zu wait\n",
                    run.size(), pairs ? "pair(s)" : "image(s)", per.c_str(), ms(pass_begun, now), pass_slices, ms(pass_planned, pass_begun),
                    pass_ended == Clock::time_point{} ? 0. : ms(pass_ended, pass_planned), queue.size());
            pass_ended = now;
        }
        run.clear();
        for (auto& c : card) c.p0 = c.p1 = 0;
        shrink();
    }
};

// ================================================================ the interface
Vision::Vision(const std::string& d, std::vector<int> cards, Options o) : p(new Impl(d, std::move(cards), o)) {
    if (!present(d)) throw std::runtime_error(d + ": no image tower this engine knows");
}
Vision::~Vision() = default;
bool Vision::present(const std::string& dir) {
    std::ifstream f(dir + "/config.json");
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        const Json j = Json::parse(ss.str());
        if (!j.has("vision_config")) return false;
        const Json& v = j["vision_config"];
        return v["hidden_size"].i() == D && v["num_hidden_layers"].i() == LAYERS && v["intermediate_size"].i() == FF && v["patch_size"].i() == 14;
    } catch (...) { return false; }
}
void Vision::grid(int w, int h, int max_tokens, int& r, int& c) { cells(w, h, std::max(1, std::min(max_tokens, MAX_TOKENS)), r, c); }
int Vision::tokens(int w, int h, int max_tokens) {
    if (w < 1 || h < 1 || w > 65535 || h > 65535) return 0;
    int r, c;
    grid(w, h, max_tokens, r, c);
    return r * c;
}

int Vision::pair_tokens(int w, int h, int max_tokens) {
    if (w < 1 || h < 1 || w > 65535 || h > 65535) return 0;
    int r, c;
    cells(w, h, std::max(1, std::min(max_tokens, FRAME_TOKENS)), r, c, 56);
    return r * c;
}

bool Vision::read_ahead(bool quiet) {
    p->go = quiet;
    // GLIMMER_TOWER_REST_S: seconds without an image after which the weights' 1.7 GB of pinned host memory go back to the system, checked here while nobody
    // asks for anything (quiet); the next fresh image waits for them again (0.3 s from the file cache). 0: never. Windows default: 120 below 48 GB of RAM, else 0.
    // While it is on, the server keeps asking (false), and they are not read ahead again
    static const double rest = [] {
        const char* e = getenv("GLIMMER_TOWER_REST_S");       // seconds without an image until the tower's pinned weights (1.7 GB) go back; 0: never
        if (e && *e) return std::max(0., atof(e));
#ifdef _WIN32
        return qe_hostmem::total() < (size_t)48e9 ? 120. : 0.;
#else
        return 0.;
#endif
    }();
    if (rest > 0 && quiet) { std::lock_guard<std::mutex> g(p->mu); p->rest(rest); }
    const bool done = rest <= 0;                            // nothing more to call for
    if (p->weights == 2 || p->weights < 0) return done;     // (failed: an image tries again)
    if (p->weights == 1 || !quiet) return false;
    if (p->rested) return done;
    if (qe_hostmem::headroom(true) < SEGS * SEG + H_VEND) return done;   // (its margin stays free: 8 GB or more) the first image reads them
    // GLIMMER_TOWER_AHEAD: 1 read behind the start, 0 at the first image. Windows default: behind the start only with 64 GB of RAM or more: its
    // 1.7 GB are pinned there, which the system can never page out, also when no image ever comes (a 16-32 GB machine: the first image waits for them)
    static const int ahead = [] {
        const char* e = getenv("GLIMMER_TOWER_AHEAD");        // 1: the tower's weights are read behind the start, 0: by the first image
        if (e && *e) return atoi(e) != 0 ? 1 : 0;
#ifdef _WIN32
        return qe_hostmem::total() >= (size_t)64e9 ? 1 : 0;
#else
        return 1;
#endif
    }();
    if (!ahead) return done;
    std::lock_guard<std::mutex> g(p->mu);
    if (!p->weights) p->start_loader(true);
    return false;
}
int Vision::submit(const std::vector<Image>& images) {
    Impl& v = *p;
    for (auto& i : images) if (!i.rgb || !tokens(i.w, i.h)) return UNUSABLE;
    struct Fresh { std::shared_ptr<Entry> e; const Image* im; uint8_t* to; };
    Job j;
    std::vector<Fresh> fresh;
    std::vector<Key> keys;
    for (auto& i : images) keys.push_back(i.key == Key{} ? hash_pixels(i.rgb, (size_t)i.w * i.h * 3, i.w, i.h) : i.key);
    bool ok = true, reads = false;                          // reads: the weights are there or on their way (asked once: a failure from now on is the job's)
    std::unique_lock<std::mutex> g(v.mu);
    v.used = Impl::Clock::now();                            // (rest: not while the lock is open below and these images stand in no queue yet)
    for (size_t i = 0; ok && i < images.size(); i++) {
        std::shared_ptr<Entry> e;
        do {                                                // (grow opens the lock: another submit may bring the image meanwhile)
            e = v.cache.find(keys[i]);
            if (e && e->st == Entry::Failed) v.cache.drop(e), e = nullptr;
            if (e) break;
            int r, c;
            const bool pair = images[i].rgb2;
            if (pair) cells(images[i].w, images[i].h, std::max(1, std::min(v.opt.max_tokens, FRAME_TOKENS)), r, c, 56);
            else grid(images[i].w, images[i].h, v.opt.max_tokens, r, c);
            if (!(ok = reads = reads || v.start_loader())) break;
            const size_t px = pair ? (size_t)r * c * 56 * 56 * 6 : 0;   // both frames; an image's are smaller than its rows
            if ((e = v.cache.add(keys[i], r * c, (int)((px + HID * 2 - 1) / (HID * 2))))) e->pair = pair, e->gh = r << pair, e->gw = c << pair, fresh.push_back({e, &images[i], reinterpret_cast<uint8_t*>(v.rows_of(*e))});
            else ok = v.grow(g) || v.cache.evict();
        } while (ok && !e);
        if (e) e->refs++, j.im.push_back(e);
    }
    auto leave = [&] {                                      // no job: what it brought goes, but for images that another job has found here meanwhile
        for (auto& e : j.im) e->refs--;
        for (auto& f : fresh) if (!f.e->refs) v.cache.drop(f.e);
        fresh.erase(std::remove_if(fresh.begin(), fresh.end(), [](const Fresh& f) { return !f.e->refs; }), fresh.end());
        v.shrink();
    };
    if (!ok) leave();
    g.unlock();
    bool made = true;
    try {                                                   // the pixels wait where the rows will be
        for (auto& f : fresh)
            for (int i = 0; i <= f.e->pair; i++)            // (the two may be the same frame: the last of an odd number)
                resize(i ? f.im->rgb2 : f.im->rgb, f.im->w, f.im->h, f.to + i * (size_t)f.e->patches() * 14 * 14 * 3, f.e->gw * 28, f.e->gh * 28, v.opt.threads);
    } catch (const std::exception&) { made = false; }       // no memory or no threads
    g.lock();
    for (auto& f : fresh) {
        f.e->st = made ? Entry::Queued : Entry::Failed;
        if (!f.e->refs) v.cache.drop(f.e);                  // (the other job has left as well)
        else if (made) v.queue.push_back(f.e);
    }
    if (ok && !made) leave();
    if (!ok || !made) return NO_ROOM;
    v.jobs[v.next_job] = std::move(j);
    v.used = Impl::Clock::now();
    return v.next_job++;
}
int Vision::submit_cached(const std::vector<Key>& keys, bool absent) {
    std::lock_guard<std::mutex> g(p->mu);
    Job j;
    for (auto& k : keys) {
        auto e = p->cache.find(k);
        if (!e || e->st == Entry::Failed) {
            if (!absent) return GONE;
            e = std::make_shared<Entry>(), e->st = Entry::Ready;   // (in no slab, no row: nothing waits for it)
        }
        j.im.push_back(e);
    }
    for (auto& e : j.im) e->refs++;
    p->jobs[p->next_job] = std::move(j);
    p->used = Impl::Clock::now();
    return p->next_job++;
}
int Vision::images(int job) const { std::lock_guard<std::mutex> g(p->mu); auto it = p->jobs.find(job); return it == p->jobs.end() ? -1 : (int)it->second.im.size(); }
int Vision::count(int job, int i) const { std::lock_guard<std::mutex> g(p->mu); return p->jobs.at(job).im.at(i)->n; }
bool Vision::done(int job) const {
    std::lock_guard<std::mutex> g(p->mu);
    p->poll();
    for (auto& e : p->jobs.at(job).im) if (e->st < Entry::Ready) return false;
    return true;
}
bool Vision::failed(int job) const { std::lock_guard<std::mutex> g(p->mu); for (auto& e : p->jobs.at(job).im) if (e->st == Entry::Failed) return true; return false; }
int Vision::row(int job, int i) const { std::lock_guard<std::mutex> g(p->mu); return p->jobs.at(job).im.at(i)->row(); }
const void* Vision::rows(int job, int i) const { std::lock_guard<std::mutex> g(p->mu); return p->rows_of(*p->jobs.at(job).im.at(i)); }
bool Vision::hold(int job) {
    std::lock_guard<std::mutex> g(p->mu);
    auto it = p->jobs.find(job);
    if (it == p->jobs.end()) return false;
    it->second.holds++;
    return true;
}
void Vision::release(int job) {
    std::lock_guard<std::mutex> g(p->mu);
    auto it = p->jobs.find(job);
    if (it == p->jobs.end() || --it->second.holds) return;
    for (auto& e : it->second.im)
        if (!--e->refs && e->st == Entry::Queued) {         // nobody waits for it any more
            p->queue.erase(std::remove(p->queue.begin(), p->queue.end(), e), p->queue.end());
            p->cache.drop(e);
        }
    p->jobs.erase(it);
    p->used = Impl::Clock::now();
    p->shrink();
}
long Vision::made() const { std::lock_guard<std::mutex> g(p->mu); return p->made; }
bool Vision::busy() const { std::lock_guard<std::mutex> g(p->mu); p->poll(); return !p->queue.empty() || !p->run.empty(); }
bool Vision::running() const { std::lock_guard<std::mutex> g(p->mu); p->poll(); return !p->run.empty() && !p->planned; }
bool Vision::ahead() const { std::lock_guard<std::mutex> g(p->mu); p->poll(); return !p->run.empty() || (!p->queue.empty() && p->queue[0]->pair); }
bool Vision::plan(const size_t* avail) { return p->plan(avail); }
Need Vision::need(int i) const {
    std::lock_guard<std::mutex> g(p->mu);
    const Card& c = p->card[i];
    if (!p->planned || c.p1 <= c.p0) return {};
    return {c.work_bytes >= p->need_now(c) ? 0 : p->need_now(c), std::max(0, p->missing(c) - (int)c.spare.size())};
}
void Vision::lend_seg(int i, void* s) { std::lock_guard<std::mutex> g(p->mu); p->card[i].spare.push_back(s), p->card[i].lent = true; }
void Vision::lend(int i, void* w, size_t bytes) {
    std::lock_guard<std::mutex> g(p->mu);
    Card& c = p->card[i];
    CHECK(bytes >= p->need_now(c), "image tower: %zu bytes lent, %zu needed", bytes, p->need_now(c));
    c.work = (char*)w, c.work_bytes = bytes, c.lent = true;
}
void* Vision::take_work(int i) {
    std::lock_guard<std::mutex> g(p->mu);
    p->poll();
    Card& c = p->card[i];
    if (!p->run.empty() && !p->planned) return nullptr;     // (a planned batch that has not started gives it back)
    void* w = c.work;
    c.work = nullptr, c.work_bytes = 0;
    return w;
}
std::vector<void*> Vision::take_segs(int i, int n) {
    std::lock_guard<std::mutex> g(p->mu);
    p->poll();
    Card& c = p->card[i];
    std::vector<void*> out;
    const bool running = !p->run.empty() && c.work;
    while (!running && (int)out.size() < n && !c.spare.empty()) out.push_back(c.spare.back()), c.spare.pop_back();
    for (int s = SEGS - 1; s >= 0 && (int)out.size() < n; s--) {
        Seg& g = c.seg[s];
        if (!g.valid || (running && seg_last_use(s) >= p->step)) continue;
        CUDA_CHECK(cudaEventSynchronize(g.ev));             // (its copy has long ended; the kernels that read it run on the engine's stream)
        out.push_back(g.p);
        g.p = nullptr, g.valid = false;
    }
    return out;
}
int Vision::held_segs(int i) const { std::lock_guard<std::mutex> g(p->mu); int n = (int)p->card[i].spare.size(); for (auto& s : p->card[i].seg) n += s.valid; return n; }
bool Vision::advance(CUstream_st* const* s, int budget) { return p->advance(s, budget); }
const void* const* Vision::slabs() const { std::lock_guard<std::mutex> g(p->mu); return p->table; }
size_t Vision::test_residual(int i, int& a, int& b) const { const Card& c = p->card[i]; a = c.p0, b = c.p1; return c.o_x; }

}  // namespace glv
