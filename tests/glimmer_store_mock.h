// A host version of gl::Engine for tests of the conversation store (src/models/glimmer/capi_srv.cpp), no GPU. Every K/V position (global
// pages by K/V head, every ring, host copies) holds the hash of the tokens up to it. forward() compares every position its rows can see:
// a wrong page, a stale ring, a lost or late copy shows at once. Tokens follow from the hash, so texts can be checked too.
// To be included by one source file. LAZY: host copies run as late as the real streams allow: at a host wait, or before a load. Written for the review of a6f5dc352.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include "../src/models/glimmer/capi_srv.h"
#include "../src/models/glimmer/config.h"
#include "../src/models/glimmer/kv_pool.h"

namespace gl {
using u64 = uint64_t;
constexpr int RINGS = 78, DRINGS = 40, NR = RINGS + DRINGS, RT = 64;
struct Mock {
    std::function<std::vector<int>(int)> ids_of;              // slot -> tokens of its conversation
    long bad = 0, show = 4;                                   // steps that saw something wrong; how many to print
    bool drafter = true;
    std::mt19937 rnd{5};
    long long passes = 0, tables = 0;                         // of the drafter: passes with a block; blocks
    long long dstale = 0, dpos = 0, rows = 0;                 // drafter: positions its drafts look at, of them never computed; rows computed
    long long saves = 0;                                      // windows copied to host memory
};
inline Mock M;
inline void (*TAKES)(int rows, int drafts) = nullptr;         // a step of so many rows, or a drafter's pass for so many conversations, takes its time (glimmer_fake_lib.cpp)
inline bool LAZY = true;
inline int CARD_KV_HEADS = 2;                                 // K/V heads of the mock's card: 2 like one card; 1 like a card of two or three (the images' room)
inline int WINDOW_UNITS = Engine::SLAB_UNITS;                 // host units of a window: more than a slab has with GLIMMER_KV=16 (the mock writes into the first 118)
inline u64 hstep(u64 h, int id) { return (mix64(h * 0x9E3779B97F4A7C15ull + (u64)id + 77) & ~0xffffull) | (id & 0xffff); }   // the last token in the low bits
inline bool LOOP = false;                                     // a token follows from the one before it alone: the text soon repeats itself
inline int ENDS = 0;                                          // one token in so many is an end token, 0: none
inline int SWITCH = 0, PERIOD = 0;                            // with LOOP: one token in so many leaves the loop; one long loop of so many tokens instead of short ones
inline int next_token(u64 h) { if (LOOP && SWITCH && mix64(h ^ 0x5157) % SWITCH == 0) return (int)(mix64(h + 3) % 2000) + 10; if (LOOP && PERIOD) return (int)((h & 0xffff) + 77) % PERIOD + 10; if (LOOP) return (int)(mix64((h & 0xffff) + 5) % 2000) + 10; const u64 x = mix64(h ^ 0xabcdef); return ENDS && x / 5000 % ENDS == 0 ? END_OF_TURN : (int)(x % 5000) + 10; }
struct MSlot { int n = 0; std::vector<uint32_t> pages[2], ring, dring, more; };
inline int MORE_RINGS = 0;                                    // ring pages beside those that hold the hashes: 78 with GLIMMER_KV=16. Taken with the rings and given back with them
struct Engine::Impl {
    Config cfg; KvPool pool; std::vector<MSlot> slots;
    std::vector<std::vector<u64>> mem;                       // page -> 4096 values
    std::deque<std::function<void()>> q;                     // copies not yet run
    std::vector<u64> rowh; std::vector<u64> held; std::vector<Run> last;
    std::vector<Choices> said; std::vector<uint32_t> block;
    struct Row { int slot, pos, copy; std::vector<u64> path; };   // of the last step: in a branch (copy > 0) the hashes from the run's first position on
    std::vector<Row> places;
    // private copies as the kernels have them: two whole tiles of 64 keys, [ring, global]. What no step wrote there is what an earlier one left
    struct Tail { std::vector<u64> t[2] = {std::vector<u64>(128, 0xbad1ull), std::vector<u64>(128, 0xbad2ull)}; };
    std::vector<Tail> tail = std::vector<Tail>(TREE_BRANCHES + 1);
    void drain() { while (!q.empty()) q.front()(), q.pop_front(); }
    void add(std::function<void()> f) { q.push_back(std::move(f)); if (!LAZY) drain(); }
};
Engine::Engine(const Config& c) : p(new Impl) {
    p->cfg = c; p->slots.resize(c.slots); p->held.resize(c.slots);
    const uint32_t pages = (uint32_t)c.pool_gb; p->pool.resize(pages); p->mem.resize(pages);
    for (auto& m : p->mem) m.assign(4096, 0xdeadull);
}
Engine::~Engine() {}
long long Engine::pool_positions() const { return (long long)p->pool.size() / 2 * 512; }
bool Engine::grow(int slot, int n) {
    MSlot& s = p->slots.at(slot);
    const int have = (int)s.pages[0].size(), need = (n + 511) / 512;
    const int ring = s.ring.empty() ? RINGS : 0, dring = s.dring.empty() ? DRINGS : 0, more = s.ring.empty() ? MORE_RINGS : 0;
    if (p->pool.free_pages() < (uint32_t)(ring + dring + more + std::max(0, need - have) * 2)) return false;
    for (int i = 0; i < ring; i++) s.ring.push_back(p->pool.take());
    for (int i = 0; i < dring; i++) s.dring.push_back(p->pool.take());
    for (int i = 0; i < more; i++) s.more.push_back(p->pool.take());
    for (auto& v : s.pages) while ((int)v.size() < need) v.push_back(p->pool.take());
    s.n = std::max(s.n, n); return true;
}
void Engine::truncate(int slot, int n) {
    MSlot& s = p->slots.at(slot);
    const size_t keep = (n + 511) / 512;
    if (n && s.pages[0].size() <= keep) { s.n = std::min(s.n, n); return; }
    p->drain();
    for (auto& v : s.pages) while (v.size() > keep) p->pool.drop(v.back()), v.pop_back();
    if (!n) for (auto* v : {&s.ring, &s.dring, &s.more}) { for (uint32_t q : *v) p->pool.drop(q); v->clear(); }
    s.n = std::min(s.n, n);
}
inline bool FORK_FAILS = false;                               // a branch that finds no page
bool Engine::fork(int from, int to, int n) {
    const MSlot& a = p->slots.at(from); MSlot& b = p->slots.at(to);
    if (n > a.n || !b.pages[0].empty()) throw std::runtime_error("fork: positions without pages, or a slot in use");
    const int full = n / 512, part = n % 512 != 0;
    if ((part && p->pool.free_pages() < 2) || FORK_FAILS) return false;
    for (int k = 0; k < 2; k++) {
        for (int i = 0; i < full; i++) p->pool.share(a.pages[k][i]), b.pages[k].push_back(a.pages[k][i]);
        if (part) { b.pages[k].push_back(p->pool.take()); p->mem[b.pages[k][full]] = p->mem[a.pages[k][full]]; }
    }
    b.n = n; return true;
}
bool Engine::own(int slot, int n) {
    MSlot& s = p->slots.at(slot); const size_t i = n / 512;
    for (int k = 0; k < 2; k++) {
        if (i >= s.pages[k].size() || p->pool.owners(s.pages[k][i]) == 1) continue;
        const uint32_t q = p->pool.take(), old = s.pages[k][i];
        if (q == KvPool::NONE) return false;
        p->mem[q] = p->mem[old]; s.pages[k][i] = q, p->pool.drop(old);
    }
    return true;
}
int Engine::pages_free() const { return (int)p->pool.free_pages() / 2; }
int Engine::pages_of_rings() const { return (NR + MORE_RINGS) / 2; }
// another program that wants so many global pages of the card (below 0: gives them back)
inline int WANTED = 0;
int Engine::memory_short() { return std::max(0, WANTED); }
double Engine::memory_give(int spare) {                      // the last pages go; those in use move, as in memory_guard.cuh
    const uint32_t n = (uint32_t)std::max(0, std::min(2 * WANTED, (int)p->pool.free_pages() - 2 * spare)), size = p->pool.size(), keep = size - n;
    WANTED = 0;
    p->drain();
    for (uint32_t q = keep; q < size; q++) if (p->pool.owners(q)) {
        for (uint32_t b : p->block) if (b == q) throw std::runtime_error("memory_give: the tower's block is in the way");
        const uint32_t r = p->pool.take_outside(keep, n);
        if (r == KvPool::NONE) throw std::runtime_error("memory_give: no place for a page");
        p->mem[r] = p->mem[q], p->pool.move(q, r);
        for (MSlot& s : p->slots) for (auto* v : {&s.pages[0], &s.pages[1], &s.ring, &s.dring, &s.more}) std::replace(v->begin(), v->end(), q, r);
    }
    for (uint32_t q = keep; q < size; q++) p->mem[q].assign(4096, 0xdeadull);
    p->pool.resize(keep);
    return n;
}
double Engine::memory_take() { const int n = std::min<int>(2 * std::max(0, -WANTED), (int)p->mem.size() - (int)p->pool.size()); WANTED = 0; if (n > 0) p->pool.resize(p->pool.size() + n); return std::max(n, 0); }
// images: a job is ready after so many slices of work, which need a block of the pool
struct MockJob { std::vector<int> counts; int slices, holds; bool fails; int need = 20; };   // need: global pages of the block
inline std::map<int, MockJob> JOBS;
inline int BLOCK_PAGES = 0;
bool Engine::images_hold(int j) { return JOBS.count(j) && ++JOBS[j].holds; }
void Engine::images_release(int j) { if (--JOBS.at(j).holds < 0) throw std::runtime_error("an image job released twice"); }
int Engine::images_state(int j) const { const auto i = JOBS.find(j); return i == JOBS.end() || (i->second.fails && !i->second.slices) ? -1 : !i->second.slices; }
int Engine::image_row(int j, int i) const { return 100000 * j + 5000 * i; }
inline long MADE = 0;                                         // images computed, for the clock of a prompt that waits
long Engine::images_made() const { return MADE; }
int Engine::images_pages() const { return BLOCK_PAGES; }
bool Engine::images_pages_back() { if (!BLOCK_PAGES) return false; for (int i = 0; i < 2 * BLOCK_PAGES; i++) p->pool.drop(p->block[i]); p->block.clear(), BLOCK_PAGES = 0; return true; }
bool Engine::images_busy() const { for (const auto& j : JOBS) if (j.second.slices > 0) return true; return false; }
bool Engine::images_held() const { return BLOCK_PAGES > 0; }
bool Engine::images_ahead() const { return images_busy(); }
void Engine::images_rest(int) {}                                // (tests/glimmer_tower_room.cpp plays the tower's rests with its own code)
void Engine::images_got(int) {}
void Engine::images_finish() { images_pages_back(); }
bool Engine::images_rests() const { return false; }
bool Engine::images_work(int pages) {
    for (auto& j : JOBS) if (j.second.slices) {
        if (BLOCK_PAGES < j.second.need) {                    // `pages`: free beside the block the tower has
            if (pages < j.second.need) return false;
            images_pages_back(), BLOCK_PAGES = j.second.need;
            for (int i = 0; i < 2 * BLOCK_PAGES; i++) p->block.push_back(p->pool.take());
        }
        if (p->pool.free_pages() > 1u << 30) throw std::runtime_error("the tower took more than there is");
        j.second.slices--;
        return true;
    }
    return false;
}
void win(Engine::Impl* p, int slot, int pos, std::vector<char*> u, bool save) {
    MSlot& s = p->slots.at(slot);
    if (u.size() < (size_t)NR) throw std::runtime_error("window: too few units");
    const int t0 = std::max(0, pos - 2048) / 64, t1 = (pos + 63) / 64;
    std::vector<uint32_t> pg = s.ring; pg.insert(pg.end(), s.dring.begin(), s.dring.end());
    p->add([=] { for (int i = 0; i < NR; i++) for (int t = t0; t < t1; t++) {
        u64* d = p->mem[pg[i]].data() + (t % RT) * 64; char* h = u[i] + (size_t)(t - t0) * 512;
        if (save) memcpy(h, d, 512); else memcpy(d, h, 512); } });
    if (!save) p->drain();
}
void Engine::copy_window(int from, int to, int pos) {
    const MSlot &a = p->slots.at(from), &c = p->slots.at(to);
    if (a.ring.size() != c.ring.size() || a.dring.size() != c.dring.size()) throw std::runtime_error("copy_window: a slot without rings");
    for (int t = std::max(0, pos - 2048) / 64; t < (pos + 63) / 64; t++)
        for (int i = 0; i < NR; i++) {
            const uint32_t x = i < RINGS ? a.ring[i] : a.dring[i - RINGS], y = i < RINGS ? c.ring[i] : c.dring[i - RINGS];
            std::copy_n(p->mem[x].begin() + t % RT * 64, 64, p->mem[y].begin() + t % RT * 64);
        }
}
void Engine::save_window(int s, int pos, const std::vector<char*>& u) { M.saves++; win(p.get(), s, pos, u, true); }
void Engine::load_window(int s, int pos, const std::vector<char*>& u) { win(p.get(), s, pos, u, false); }
void pgc(Engine::Impl* p, int slot, int page, char* const* un, bool save) {
    const MSlot& s = p->slots.at(slot); char* u[4] = {un[0], un[1], un[2], un[3]}; const uint32_t a = s.pages[0].at(page), b = s.pages[1].at(page);
    p->add([=] { for (int k = 0; k < 2; k++) for (int j = 0; j < 2; j++) { u64* d = p->mem[k ? b : a].data() + j * 256; char* h = u[k * 2 + j]; if (save) memcpy(h, d, 2048); else memcpy(d, h, 2048); } });
    if (!save) p->drain();
}
void Engine::save_page(int s, int g, char* const* u) { pgc(p.get(), s, g, u, true); }
void Engine::load_page(int s, int g, char* const* u) { pgc(p.get(), s, g, u, false); }
void Engine::copies_done() { p->drain(); }
char* Engine::host_slab(bool) { return (char*)malloc(SLAB_UNITS * UNIT_AT); }
int Engine::win_units() { return WINDOW_UNITS; }
void Engine::host_free(char* s) { free(s); }
uint32_t* Engine::masks(int) { static std::vector<uint32_t> m(32 * 8 * (VOCAB / 32), ~0u); return m.data(); }
void Engine::use() const {}
int Engine::cards() const { return 1; }
int Engine::kv_heads() const { return CARD_KV_HEADS; }
int Engine::max_rows() const { return p->cfg.max_rows; }
void Engine::sync() {}
static void store(Engine::Impl* p, MSlot& s, int pos, u64 h) {
    for (int k = 0; k < 2; k++) { const uint32_t q = s.pages[k][pos / 512]; if (p->pool.owners(q) != 1) { M.bad++; if (M.bad <= M.show) printf("  WRITE INTO A SHARED PAGE pos %d\n", pos); } p->mem[q][pos % 512] = h; }
    for (uint32_t q : s.ring) p->mem[q][pos % 4096] = h;
}
void Engine::accept(const std::vector<int>& rows) {
    for (int r : rows) {                                      // k_tails(back = 1): whole tiles, from the first position's to the end row's
        const Impl::Row& w = p->places.at(r);
        if (!w.copy) continue;
        MSlot& s = p->slots[w.slot];
        const int t0 = w.pos / 64, t1 = (w.pos + (int)w.path.size() - 1) / 64;
        for (int t = t0; t <= t1; t++) for (int k = 0; k < 64; k++) {
            for (uint32_t q : s.ring) p->mem[q][t % RT * 64 + k] = p->tail[w.copy].t[0][(t - t0) * 64 + k];
            for (int h = 0; h < 2; h++) { const uint32_t q = s.pages[h].at(t / 8); if (p->pool.owners(q) != 1) M.bad++; p->mem[q][t % 8 * 64 + k] = p->tail[w.copy].t[1][(t - t0) * 64 + k]; }
        }
    }
}
void Engine::forward(const std::vector<Run>& runs) {
    p->rowh.clear(); p->last = runs; p->places.clear();
    if (TAKES) { int n = 0; for (const Run& r : runs) n += r.n; TAKES(n, 0); }
    int copies = 0;
    std::vector<int> seen;
    for (const Run& r : runs) {
        MSlot& s = p->slots.at(r.slot);
        if (std::count(seen.begin(), seen.end(), r.slot)) throw std::runtime_error("forward: a slot twice");
        seen.push_back(r.slot), M.rows += r.n;
        const std::vector<int> ids = M.ids_of(r.slot);
        if (r.parent) {                                       // a tree: its first chain goes into the K/V, a branch only when it is accepted
            std::vector<int> at;
            int copy = 0;
            if (r.want != r.n || r.n < 1) throw std::runtime_error("forward: a tree's rows are all wanted");
            const size_t first = p->places.size();
            for (int i = 0; i < r.n; i++) {
                const int q = r.parent[i];
                if (i ? q < 0 || q >= i : q != -1) throw std::runtime_error("forward: a tree's row must follow an earlier one");
                at.push_back(i ? at[q] + 1 : 0);
                if (r.pos + at[i] >= s.n || at[i] > 63) throw std::runtime_error("forward: a tree outside its slot, or too deep");
                if (i && q != i - 1 && (copy = ++copies) > TREE_BRANCHES) throw std::runtime_error("forward: too many branches");
                Impl::Row w{r.slot, r.pos, copy, {}};
                if (i) w.path = p->places[first + q].path;
                u64 h = 1;
                if (i) h = w.path.back(); else for (int k = 0; k < r.pos; k++) h = hstep(h, ids.at(k));
                h = hstep(h, r.ids[i]), w.path.push_back(h), p->rowh.push_back(h), p->places.push_back(w);
                if (copy) {                                   // a new branch: k_tails(back = 0), one tile, only if the first position is inside one; then its ancestors and its rows
                    Impl::Tail& c = p->tail[copy];
                    if (q != i - 1 && r.pos % 64) for (int k = 0; k < 64; k++) c.t[0][k] = p->mem[s.ring[0]][r.pos / 64 % RT * 64 + k], c.t[1][k] = p->mem[s.pages[0][r.pos / 512]][r.pos / 64 % 8 * 64 + k];
                    for (size_t k = 0; k < w.path.size(); k++) c.t[0][r.pos % 64 + k] = c.t[1][r.pos % 64 + k] = w.path[k];
                }
            }
            u64 h = 1;                                        // what the rows see
            int wrong = 0;
            for (int i = 0; i < r.pos; i++) { h = hstep(h, ids.at(i)); for (int k = 0; k < 2; k++) wrong += p->mem[s.pages[k][i / 512]][i % 512] != h; if (i >= r.pos - 2047) for (uint32_t q : s.ring) wrong += p->mem[q][i % 4096] != h; }
            if (wrong) { M.bad++; if (M.bad <= M.show) printf("  WRONG K/V before a tree: slot %d at %d\n", r.slot, r.pos); }
            for (int i = 0; i < r.n && !p->places[first + i].copy; i++) store(p.get(), s, r.pos + i, p->places[first + i].path.back());
            continue;
        }
        if (r.n <= 0 || r.pos < 0 || r.pos + r.n > s.n || r.want > r.n) throw std::runtime_error("forward: run outside its slot or the step");
        for (int i = 0; i < r.n; i++) p->places.push_back({r.slot, r.pos, 0, {}});
        std::vector<u64> H(r.pos + r.n);
        u64 h = 1;
        for (int i = 0; i < r.pos + r.n; i++) H[i] = h = hstep(h, i < r.pos || r.ids[i - r.pos] >= IMG_TOKEN ? ids.at(i) : r.ids[i - r.pos]);
        auto ck = [&](const char* what, bool own_rows) {
            int g = 0, w = 0, w0 = -1, d = 0, last = r.pos + (own_rows ? r.n : 0);
            for (int i = 0; i < last; i++) for (int k = 0; k < 2; k++) g += p->mem[s.pages[k][i / 512]][i % 512] != H[i];
            for (int i = std::max(0, r.pos - 2047); i < last; i++) if (!own_rows || i >= r.pos + r.n - 4096) { bool b = false; for (uint32_t q : s.ring) b |= p->mem[q][i % 4096] != H[i]; if (b) { w++; if (w0 < 0) w0 = i; } d += p->mem[s.dring[0]][i % 4096] != H[i]; }
            if (own_rows) return;
            if (g || w) { M.bad++; if (M.bad <= M.show) printf("  WRONG K/V (%s): slot %d, step at %d + %d: %d global rows, %d window positions wrong, first %d\n", what, r.slot, r.pos, r.n, g, w, w0); }
        };
        ck("before the step", false);
        for (int i = r.pos; i < r.pos + r.n; i++) {
            for (int k = 0; k < 2; k++) { const uint32_t q = s.pages[k][i / 512]; if (p->pool.owners(q) != 1) { M.bad++; if (M.bad <= M.show) printf("  WRITE INTO A SHARED PAGE slot %d pos %d\n", r.slot, i); } p->mem[q][i % 512] = H[i]; }
            for (uint32_t q : s.ring) p->mem[q][i % 4096] = H[i];
        }
        for (int i = r.pos + r.n - r.want; i < r.pos + r.n; i++) p->rowh.push_back(H[i]);
    }
}
void Engine::hold(int slot, int i) { p->held[slot] = p->rowh.at(i); }
int Engine::choose_held(int slot, SampleRow) { return next_token(p->held[slot]); }
void Engine::held_logits(int, float*) {}
float* Engine::bias_table(int) { return nullptr; }
uint16_t* Engine::count_table(int) { return nullptr; }
void Engine::add_count(int, const int*, int, bool) {}
const float* Engine::logits(int, int) { static std::vector<float> z(64 * 202048); return z.data(); }
std::vector<int> Engine::choose(std::vector<SampleRow> rows) { if (rows.size() > p->rowh.size()) throw std::runtime_error("choose"); std::vector<int> o; for (size_t i = 0; i < rows.size(); i++) o.push_back(next_token(p->rowh[i])); return o; }
bool Engine::can_draft() const { return M.drafter; }
void ctx(Engine::Impl* p, const Block& b) {
    if (!b.rows && b.row < 0) throw std::runtime_error("draft: rows");
    if (b.rows) for (int i = 0; i < b.n; i++) if (b.rows[i] < 0 || b.rows[i] >= (int)p->places.size() || p->places[b.rows[i]].slot != b.slot) throw std::runtime_error("draft: rows of a path");
    if (!b.rows && b.row + b.n > [&] { int t = 0; for (auto& r : p->last) t += r.n; return t; }()) throw std::runtime_error("draft: rows");
    MSlot& s = p->slots[b.slot]; const std::vector<int> ids = M.ids_of(b.slot); u64 h = 1; std::vector<u64> H; for (int i = 0; i < b.pos; i++) H.push_back(h = hstep(h, ids.at(i)));
    for (int i = b.pos - b.n; i < b.pos; i++) for (uint32_t q : s.dring) p->mem[q][i % 4096] = H[i];
}
void Engine::context(const std::vector<Block>& b) { for (auto& x : b) ctx(p.get(), x); }
void Engine::draft(const std::vector<Block>& b) {
    p->said.clear();
    const int with = (int)std::count_if(b.begin(), b.end(), [](const Block& x) { return x.token >= 0; }), places = with <= 4 ? DRAFTS : with == 5 ? 11 : 7;   // shorter blocks, as the engine's
    M.passes += with > 0, M.tables += with;
    if (TAKES && with) TAKES(0, with);
    for (auto& x : b) {
        ctx(p.get(), x);
        if (x.token < 0) continue;                            // only context
        MSlot& s = p->slots[x.slot]; const std::vector<int> ids = M.ids_of(x.slot); u64 h = 1; int stale = 0; for (int i = 0; i < x.pos; i++) { h = hstep(h, ids.at(i)); if (i >= x.pos - 2032) stale += p->mem[s.dring[0]][i % 4096] != h; }
        M.dstale += stale, M.dpos += std::min(x.pos, 2032);
        h = hstep(h, x.token);
        // the text's token is candidate 0, 1 or 2 with falling scores, or none; the others are decoys
        Choices c;
        for (int j = 0; j < DRAFTS; j++) {
            const int t = next_token(h), at = (int)(M.rnd() % 100), k = at < (LOOP ? 98 : 70) ? 0 : at < 85 ? 1 : at < 95 ? 2 : -1;   // LOOP: nearly sure, as the real one is of copied text
            for (int i = 0; i < CANDS; i++) c.id[j][i] = i == k ? t : 6000 + 20 * j + i;
            for (int a = 0; a < (j ? CANDS : 1); a++) for (int i = 0; i < CANDS; i++) (j ? c.next[j - 1][a][i] : c.first[i]) = i == 0 ? (LOOP ? 12.f : 4.f) : i == 1 ? 3.f : i == 2 ? 2.f : -4.f;
            h = hstep(h, t);
        }
        for (int j = places; j < DRAFTS; j++) for (int i = 0; i < CANDS; i++) { c.id[j][i] = -7; for (int a = 0; a < CANDS; a++) c.next[j - 1][a][i] = NAN; }   // nobody may read these
        c.places = places;
        p->said.push_back(c);
    }
}
const Choices* Engine::draft_wait() { return p->said.data(); }
}  // namespace gl
