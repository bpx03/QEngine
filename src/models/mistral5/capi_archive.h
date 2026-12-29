// The archive of conversations in host memory: what was computed for earlier requests, so that a new one only computes what is new. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
// A conversation is its tokens, the K/V rows of all of them in pages like the pool's (kv_pool.h), and the recurrent state at a few positions (K/V can be cut anywhere, a recurrent state cannot
// go back). Full pages are shared between conversations that have them in common; the last, partial page belongs to one conversation.
// Rules
// - put() stores the index entry at once, before its bytes are copied: a follow-up finds it, and its copy back waits for that copy out (Handle::next_copy).
// - Least recently used out first, no priority, no disk. An entry that cannot fit is not stored; nothing is dropped for it then.
// - An entry goes when a longer one has all of its rows and the state at its end. One that leaves it earlier does not replace it, also not from the end of its prompt: that may be another text for
//   the reply, but as well a side request of the client, and the conversation goes on behind its own reply. What nobody uses again goes as the least recently used one.
// - Rows and states depend on the steering they were computed with (Conv::sel, [m5-steer]): find() and put() only see entries with the same one. The pages that stay in the pool (Handle::warm)
//   are found through their entry, so they are kept apart too.
// - Memory is counted by what the system has given or will give for it (HostBlob::cost); dropping an entry frees only what no other entry and no running request holds.
#pragma once
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../../common/memory_host.h"
#include "../../common/steer.h"
#include "kv_pool.h"

namespace m5 {

// M5_ARCHIVE_MIN_TOKENS: a conversation whose part behind the shared system prompt is shorter than this is not kept (0: every one is)
inline bool skip_archive(int min_tokens, int tokens, int sys_tokens) { return min_tokens > 0 && std::max(0, tokens - sys_tokens) < min_tokens; }

// Host memory of the archive. Rules
// - 4 KB pages, never MADV_HUGEPAGE. When the host has no free blocks of 2 MB left (a page cache that fills the memory: every day) the kernel compacts memory inside every first write to such a page: saving 45 MB
//   took 50 to 800 ms instead of 3 to 10, and the next turn of the conversation waits for it. Copies are as fast with 4 KB pages; only the first write costs more, about 8 ms for the 80 MB of a turn
// - So a block that nobody holds any more is kept (spare) and written again: no page fault, 1 ms for the 80 MB. The copier keeps a few blocks ready while it has nothing to do (ready, idle)
// - Spare memory is the archive's: held() + spare() stay within its budget (limit). A host that is short gets it back before a conversation goes (Archive::guard); what was spare for KEEP_S seconds goes back too
// - Without an archive (limit 0) nothing is kept
class HostMem {
public:
    struct Block { char* p = nullptr; size_t size = 0, touched = 0; };   // touched: bytes that the system has given for it
    static constexpr double KEEP_S = 30;
    static constexpr size_t PIECE = 1 << 20;               // of a block that is made ready: a copy that arrives waits for one piece at most
private:
    struct Size { std::vector<Block> v; size_t low = 0; int ready = 0; };   // spare ones; the fewest of them since `looked`; how many the copier keeps
    std::mutex mu;
    std::map<size_t, Size> by;
    std::atomic<long long> spare_{0}, limit_{0};
    long long slack = 0;                                   // under mu: what the last look at the budget (Archive::fits) left beyond the bytes it was asked for
    std::chrono::steady_clock::time_point looked = std::chrono::steady_clock::now();
    std::mutex work; Block making;                         // of idle(): the block that is made ready
    static void unmap(const Block& b) { if (b.p) munmap(b.p, b.size), qe_hostmem::charged() -= (long long)b.touched; }
    Block pop(Size& s, size_t i) {                         // under mu
        const Block b = s.v[i];
        s.v[i] = s.v.back(), s.v.pop_back(), s.low = std::min(s.low, s.v.size()), spare_ -= (long long)b.touched;
        return b;
    }
    static char* fresh(size_t size) {
        void* q = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (q == MAP_FAILED) return nullptr;
        madvise(q, size, MADV_NOHUGEPAGE);                 // (also where the host gives large pages to everybody)
        return (char*)q;
    }
public:
    static HostMem& get() { static HostMem* m = new HostMem; return *m; }   // (never destroyed: a blob may go after it)
    static std::atomic<long long>& held() { static std::atomic<long long> v{0}; return v; }   // of the blobs in use: what is written, or what their blocks had before if that is more
    static std::atomic<long long>& due() { static std::atomic<long long> v{0}; return v; }    // of that, what is still to come from the system: the host does not show it as used yet
    long long spare() const { return spare_; }
    void limit(size_t bytes) {
        limit_ = (long long)bytes;
        if (bytes) return;
        std::lock_guard<std::mutex> w(work);
        { std::lock_guard<std::mutex> l(mu); for (auto& [n, s] : by) s.ready = 0; }
        spare_ -= (long long)making.touched, unmap(making), making = {};
        trim(~(size_t)0);
    }
    // blocks of a size that the copier keeps ready: n, or none where all of it together would be more than a 32nd of the budget
    void ready(std::initializer_list<std::pair<size_t, int>> v) {
        long long sum = 0;
        for (auto [size, n] : v) sum += (long long)size * n;
        std::lock_guard<std::mutex> l(mu);
        for (auto [size, n] : v) by[size].ready = sum <= limit_ / 32 ? n : 0;
    }
    void room(long long left) { std::lock_guard<std::mutex> l(mu); slack = left; }
    // A block for `bytes` of its `size`: the spare one that fits best, else fresh memory. One that has more than `bytes` counts with all it has, so not one with more than twice of that (a short conversation would
    // hold it), and not one whose rest the budget has no room for. Throws bad_alloc
    Block take(size_t size, size_t bytes) {
        {
            std::lock_guard<std::mutex> l(mu);
            if (const auto s = by.find(size); s != by.end() && !s->second.v.empty()) {
                std::vector<Block>& v = s->second.v;
                const size_t most = std::min(2 * bytes + PIECE, bytes + (size_t)std::max(slack, 0ll));
                size_t k = v.size();
                for (size_t i = 0; i < v.size(); i++) {
                    if (v[i].touched > most) continue;
                    if (k == v.size()) { k = i; continue; }
                    const bool in = v[i].touched >= bytes, was = v[k].touched >= bytes;
                    if (in != was ? in : in ? v[i].touched < v[k].touched : v[i].touched > v[k].touched) k = i;
                }
                if (k < v.size()) {
                    if (v[k].touched > bytes) slack -= (long long)(v[k].touched - bytes);
                    return pop(s->second, k);
                }
            }
        }
        size_t room = qe_hostmem::headroom();
        if (spare_ > 0 && room < 4ull << 30) room = qe_hostmem::headroom(true);   // (the first one is up to 100 ms old)
        // spare blocks of another size are in the way: fits() counted them as room. What was handed out and is not written yet is still to come off the host
        const long long over = std::max(held() + spare_ + (long long)bytes - limit_, (long long)bytes + due() - (long long)std::min<size_t>(room, 1ull << 60));
        if (over > 0) trim((size_t)over);
        char* p = fresh(size);
        if (!p && trim(~(size_t)0)) p = fresh(size);
        if (!p) throw std::bad_alloc();
        return {p, size, 0};
    }
    void give(const Block& b) {
        {
            std::lock_guard<std::mutex> l(mu);
            if (b.touched && limit_ > 0) { by[b.size].v.push_back(b), spare_ += (long long)b.touched; return; }
        }
        unmap(b);
    }
    void list(std::vector<std::pair<char*, size_t>>& v) { std::lock_guard<std::mutex> l(mu); for (auto& [size, s] : by) for (const Block& b : s.v) v.push_back({b.p, b.size}); }
    size_t trim(size_t bytes) {                            // at least so many spare bytes back to the system, as far as there are any; how many went
        std::vector<Block> v;
        size_t n = 0;
        {
            std::lock_guard<std::mutex> l(mu);
            for (auto& [size, s] : by) while (n < bytes && !s.v.empty()) v.push_back(pop(s, s.v.size() - 1)), n += v.back().touched;
        }
        for (const Block& b : v) unmap(b);
        return n;
    }
    void expire(double keep_s = KEEP_S) {                  // called about once a second: back to the system what nobody has needed for keep_s
        const auto now = std::chrono::steady_clock::now();
        std::vector<Block> v;
        {
            std::lock_guard<std::mutex> l(mu);
            if (std::chrono::duration<double>(now - looked).count() < keep_s) return;
            size_t n = 0;                                  // at most so much a call, 15 to 20 ms: the thread that calls hands out the replies' tokens
            for (auto& [size, s] : by) while (n < 256 << 20 && s.low > (size_t)s.ready) { const size_t k = s.low - 1; v.push_back(pop(s, 0)), n += v.back().touched, s.low = k; }
            if (n < 256 << 20) { looked = now; for (auto& [size, s] : by) s.low = s.v.size(); }
        }
        for (const Block& b : v) unmap(b);
    }
    // The copier with nothing to copy: a piece of work, a millisecond or two. False: nothing is left to do
    bool idle() {
        std::lock_guard<std::mutex> w(work);
        size_t want = making.size;
        {
            std::unique_lock<std::mutex> l(mu);
            if (spare_ > 0 && held() + spare_ > limit_) for (auto& [size, s] : by) if (!s.v.empty()) {   // more than the budget: other sizes were needed
                const Block b = pop(s, 0);
                l.unlock(), unmap(b);
                return true;
            }
            for (auto& [size, s] : by) {
                int n = 0;
                for (const Block& b : s.v) n += b.touched == b.size;
                if (!want && n < s.ready && held() + spare_ + (long long)size <= limit_) want = size;
            }
        }
        if (!want || qe_hostmem::headroom() < 8 * want || held() + spare_ > limit_) {   // (the host or the budget is short: a block that is not ready goes at once)
            spare_ -= (long long)making.touched, unmap(making), making = {};
            return false;
        }
        if (!making.p) { if (char* p = fresh(want)) making = {p, want, 0}; else return false; }
        const size_t n = std::min(PIECE, making.size - making.touched);
        // by writing to it, not by MADV_POPULATE_WRITE: that holds the lock of the whole address space for the piece, and the server's Python needs it for its own memory (about 2 ms a turn)
        for (size_t i = 0; i < n; i += 4096) ((volatile char*)making.p)[making.touched + i] = 0;
        making.touched += n, spare_ += (long long)n, qe_hostmem::charged() += (long long)n;
        if (making.touched < making.size) return true;
        std::lock_guard<std::mutex> l(mu);
        by[making.size].v.push_back(making), making = {};
        return true;
    }
};
struct HostBlob {
    char* p = nullptr; size_t size = 0, bytes = 0;         // mapped; written
    static std::atomic<long long>& held() { return HostMem::held(); }
    static std::atomic<long long>& due() { return HostMem::due(); }
    HostMem::Block b; size_t fresh = 0; bool late = false;   // fresh: bytes that its block has not got from the system yet; late: until written()
    HostBlob(size_t size_, size_t bytes_) : size(size_), bytes(bytes_), b(HostMem::get().take(size_, bytes_)) {
        p = b.p, fresh = bytes > b.touched ? bytes - b.touched : 0, late = true;
        held() += cost(), due() += fresh, qe_hostmem::charged() += fresh;
    }
    size_t cost() const { return b.touched + fresh; }
    void written() { if (late) late = false, due() -= fresh; }
    ~HostBlob() {
        held() -= cost();
        if (late) due() -= fresh, qe_hostmem::charged() -= fresh;   // nobody wrote it
        else b.touched += fresh;
        if (b.touched > size) qe_hostmem::charged() -= b.touched - size, b.touched = size;   // (tests: small memory for a large conversation)
        HostMem::get().give(b);
    }
    HostBlob(const HostBlob&) = delete;
    HostBlob& operator=(const HostBlob&) = delete;
};
using Blob = std::shared_ptr<HostBlob>;
struct Saved { int pos = 0; enum Kind { system, part, prompt, reply } kind = part; Blob b; };     // after the tokens [0, pos)
struct Conv {
    std::vector<int> toks;             // whose rows are in kv
    std::vector<Blob> kv;              // a blob per page
    std::vector<Saved> st;             // ascending
    int prompt = 0;                    // tokens of the request's prompt
    bool system = false;               // only the part shared by many conversations
    int failed = 0;                    // requests that started from it and ended by a fault that says nothing about its rows
    unsigned long long use = 0;
    qsteer::SteerSel sel;              // the steering its rows were computed with
};
// Rows that both have as the same pages in host memory. Such a page came from a conversation that both started from, so all tokens up to its end are the same too
inline int same_rows(const Conv& a, const Conv& b, int page) { size_t i = 0; while (i < a.kv.size() && i < b.kv.size() && a.kv[i] == b.kv[i]) i++; return (int)std::min({i * page, a.toks.size(), b.toks.size()}); }
struct Hit { std::shared_ptr<Conv> c; Saved st; int common = 0; };   // common: tokens in common with any entry

constexpr int CK_EVERY = 8192, CK_MIN = 512, CK_PARTS = 3, CK_PROMPTS = 4, CK_REPLY = 2, CK_REPLY_EVERY = 256;   // states: Flash-Next's rules (src/models/qfn/capi_prefill.inc), and two in the reply, see capi_srv.h
// Where a prompt of n tokens that starts with c known ones stops for a state, ascending multiples of 32 below n - 1: the end of the system part, the point where it leaves a known conversation,
// nothing else: every stop ends a chunk, and a chunk goes over the whole history (332K tokens: about 0.2 s), so further states are kept where a chunk ends anyway (part_here). The state at n - 1 needs no stop
inline std::vector<int> prompt_stops(int n, int c, int system, int common) {
    std::vector<int> v;
    auto add = [&](int x, int least) { x = x / 32 * 32; if (x >= least && x > c && x < n - 1) v.push_back(x); };
    add(system, CK_MIN);
    add(std::min(common, n - 1), c + CK_MIN);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}
// Whether a prompt of n tokens (the last one included) keeps a state where a chunk ended at `to`: near its end, not too close to the last one kept
inline bool part_here(int to, int n, int last) { return to % 32 == 0 && n - to < CK_PARTS * CK_EVERY && to - last >= CK_EVERY / 2; }
// The states a conversation keeps: that of the system part, the last CK_PARTS inside its prompt, the last CK_PROMPTS prompt ends (for a branch some turns back), the last CK_REPLY of the reply, and
// the one at `start`, the end of the reply that it started from: it may be a branch, and the conversation it left goes on there
inline void thin_states(std::vector<Saved>& v, int start = 0) {
    std::sort(v.begin(), v.end(), [](const Saved& a, const Saved& b) { return a.pos < b.pos; });
    int left[4] = {1, CK_PARTS, CK_PROMPTS, CK_REPLY};
    for (int i = (int)v.size() - 1; i >= 0; i--) if (!(v[i].kind == Saved::reply && v[i].pos == start) && --left[v[i].kind] < 0) v.erase(v.begin() + i);
}

class Archive {
    mutable std::mutex mu;
    std::vector<std::shared_ptr<Conv>> v;
    size_t cap = 0;
    unsigned long long tick = 0;
    static int common(const std::vector<int>& a, const int* b, int n, int from) {   // the first `from` are known to be the same
        const int m = std::min((int)a.size(), n);
        return (int)(std::mismatch(a.begin() + from, a.begin() + m, b + from).first - a.begin());
    }
    void oldest() { v.erase(std::min_element(v.begin(), v.end(), [](auto& a, auto& b) { return a->use < b->use; })), dropped++; }
    size_t free_now() const {
        const long long h = HostBlob::held(), d = HostBlob::due(), room = std::min((long long)cap - h, (long long)std::min<size_t>(qe_hostmem::headroom(true), 1ull << 60) + HostMem::get().spare() - d);
        return room > 0 ? (size_t)room : 0;
    }
public:
    int page = 0;                                          // positions of a page (Shape::KVPG), set before the first conversation
    std::atomic<long long> dropped{0}; long long refused = 0;   // dropped: qe_pool_counters reads it on another thread
    explicit Archive(double gb) : cap((size_t)(std::max(gb, 0.) * 1073741824.)) { HostMem::get().limit(cap); }
    ~Archive() { v.clear(), HostMem::get().limit(0); }
    bool on() const { return cap > 0; }
    // the longest start of ids[0, n) with a state; at most n - 1 tokens, the last one always runs
    Hit find(const int* ids, int n, bool touch, const qsteer::SteerSel& sel) {
        std::lock_guard<std::mutex> l(mu);
        Hit h;
        const Conv* r = nullptr;                           // the entry with the most tokens in common so far: many entries are branches of one conversation, their tokens are compared once
        for (auto& c : v) {
            if (c->sel != sel) continue;
            const int same = r ? same_rows(*r, *c, page) : 0, m = same > h.common ? h.common : common(c->toks, ids, n, same);
            if (!r || m > h.common) r = c.get(), h.common = m;
            for (const Saved& s : c->st) if (s.pos <= std::min(m, n - 1) && s.pos > h.st.pos) h.c = c, h.st = s;
        }
        if (h.c && touch) h.c->use = ++tick;
        return h;
    }
    bool fits(size_t bytes) {                              // makes room, the least recently used ones go
        std::lock_guard<std::mutex> l(mu);
        if (bytes > cap) { refused++; return false; }
        size_t n;
        while ((n = free_now()) < bytes && !v.empty()) oldest();
        HostMem::get().room((long long)n - (long long)bytes);
        if (n >= bytes) return true;
        refused++;
        return false;
    }
    void put(std::shared_ptr<Conv> c) {
        std::lock_guard<std::mutex> l(mu);
        std::erase_if(v, [&](const std::shared_ptr<Conv>& o) {
            if (o->system != c->system || o->sel != c->sel) return false;
            const int n = (int)o->toks.size(), end = o->st.empty() ? 0 : o->st.back().pos;
            if (n > (int)c->toks.size() || common(o->toks, c->toks.data(), n, same_rows(*o, *c, page)) < n) return false;
            return o->system || !end || std::any_of(c->st.begin(), c->st.end(), [&](const Saved& q) { return q.pos == end; });
        });
        c->use = ++tick;
        v.push_back(std::move(c));
    }
    void drop(const std::shared_ptr<Conv>& c) { std::lock_guard<std::mutex> l(mu); std::erase(v, c); }
    // A row of c is broken: what shares its rows behind the first `system` ones (its side requests, its branches) goes too, else they fail one after the other. Entries that share only the system
    // part are other conversations and stay
    void drop_all(const std::shared_ptr<Conv>& c, int system) {
        std::lock_guard<std::mutex> l(mu);
        std::erase_if(v, [&](const std::shared_ptr<Conv>& o) { return o == c || same_rows(*o, *c, page) > system; });
    }
    void clear() { { std::lock_guard<std::mutex> l(mu); v.clear(); } HostMem::get().trim(~(size_t)0); }
    // The process ends: the memory goes back by a few threads, 24 ms a GiB; the system's own way, one thread after the process has gone, takes 60 to 90, 11 s for 128 GiB, and who starts the next model waits for it. Only
    // the memory goes, the mappings stay: a copy that still runs reads zeros and harms nobody. Nothing of the archive may be used after it
    void end() {
        std::vector<std::shared_ptr<Conv>> all;
        { std::lock_guard<std::mutex> l(mu); all = v; }
        std::vector<std::pair<char*, size_t>> b, piece;
        std::set<const HostBlob*> seen;
        auto add = [&](const Blob& x) { if (x && seen.insert(x.get()).second) b.push_back({x->p, x->size}); };
        for (const auto& c : all) { for (const Blob& x : c->kv) add(x); for (const Saved& q : c->st) add(q.b); }
        HostMem::get().list(b);
        for (auto [p, n] : b) for (size_t a = 0; a < n; a += 4 << 20) piece.push_back({p + a, std::min<size_t>(4 << 20, n - a)});
        std::atomic<size_t> at{0};
        std::vector<std::thread> t;
        for (int i = 0; i < 4; i++) t.emplace_back([&] { for (size_t k; (k = at++) < piece.size();) madvise(piece[k].first, piece[k].second, MADV_DONTNEED); });   // (more threads are not faster)
        for (auto& x : t) x.join();
    }
    void guard() {                                         // the host is short of memory: gives back until it is not, spare memory first
        bool was = false;
        for (size_t d; (d = qe_hostmem::deficit(true)) > 0; was = true) {
            if (HostMem::get().trim(std::min<size_t>(d, 256 << 20))) continue;
            std::lock_guard<std::mutex> l(mu);
            if (v.empty()) break;
            oldest();
        }
        if (was) HostMem::get().trim(~(size_t)0);          // (what is left of the last one that went)
        HostMem::get().expire();
    }
    int size() const { std::lock_guard<std::mutex> l(mu); return (int)v.size(); }
};

}  // namespace m5
