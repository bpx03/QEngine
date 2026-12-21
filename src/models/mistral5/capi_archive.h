// The archive of conversations in host memory: what was computed for earlier requests, so that a new one only computes what is new. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
// A conversation is its tokens, the K/V rows of all of them in pages like the pool's (kv_pool.h), and the recurrent state at a few positions (K/V can be cut anywhere, a recurrent state cannot
// go back). Full pages are shared between conversations that have them in common; the last, partial page belongs to one conversation.
// Rules
// - put() stores the index entry at once, before its bytes are copied: a follow-up finds it, and its copy back waits behind the copy out (one queue, capi_srv.cpp).
// - Least recently used out first, no priority, no disk. An entry that cannot fit is not stored; nothing is dropped for it then.
// - An entry goes when a longer one continues it, or one that continued from the end of its prompt: the client sent another text for the reply.
// - Memory is counted by what is really written (HostBlob::bytes); dropping an entry frees only what no other entry and no running request holds.
#pragma once
#include <sys/mman.h>

#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../../common/memory_host.h"
#include "kv_pool.h"

namespace m5 {

inline bool archive_thp() {
    static const bool on = [] {
        const char* t = std::getenv("M5_ARCHIVE_THP");   // 1 (default): MADV_HUGEPAGE on archive blobs; 0: 4 KB pages (avoids THP compaction stalls)
        return !(t && *t && std::atoi(t) == 0);
    }();
    return on;
}
// M5_ARCHIVE_MIN_TOKENS (> 0): skip archiving finished conversations whose tail past their system prefix is shorter than this (shared system entries and parked replies stay independent)
inline bool skip_archive(int min_tokens, int tokens, int sys_tokens) {
    const int tail = tokens > sys_tokens ? tokens - sys_tokens : 0;
    return min_tokens > 0 && tail < min_tokens;
}

struct HostBlob {                      // pageable memory; huge pages unless M5_ARCHIVE_THP=0
    char* p = nullptr; size_t size = 0, bytes = 0;   // mapped; written
    static std::atomic<long long>& held() { static std::atomic<long long> v{0}; return v; }        // written bytes of all blobs
    static std::atomic<long long>& due() { static std::atomic<long long> v{0}; return v; }         // of those, the ones that are still to be written: the host does not show them as used yet
    bool late = false;
    HostBlob(size_t size_, size_t bytes_) : size(size_), bytes(bytes_) {
        void* q = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (q == MAP_FAILED) throw std::bad_alloc();
        if (archive_thp()) madvise(q, size, MADV_HUGEPAGE);
        p = (char*)q, late = true, held() += bytes, due() += bytes, qe_hostmem::charged() += bytes;
    }
    void written() { if (late) late = false, due() -= bytes; }
    ~HostBlob() { written(), munmap(p, size), held() -= bytes, qe_hostmem::charged() -= bytes; }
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
    unsigned long long use = 0;
};
struct Hit { std::shared_ptr<Conv> c; Saved st; int common = 0; };   // common: tokens in common with any entry

constexpr int CK_EVERY = 8192, CK_MIN = 512, CK_PARTS = 3, CK_PROMPTS = 4, CK_REPLY = 2, CK_REPLY_EVERY = 256;   // states: Flash-Next's rules (src/models/qfn/capi_prefill.inc), and two in the reply, see capi_srv.h
// Where a prompt of n tokens that starts with c known ones stops for a state, ascending multiples of 32 below n - 1: the end of the system part, the point where it leaves a known conversation,
// the last few multiples of CK_EVERY. The state at n - 1 needs no stop
inline std::vector<int> prompt_stops(int n, int c, int system, int common) {
    std::vector<int> v;
    auto add = [&](int x, int least) { x = x / 32 * 32; if (x >= least && x > c && x < n - 1) v.push_back(x); };
    add(system, CK_MIN);
    add(std::min(common, n - 1), c + CK_MIN);
    for (int k = 0, x = (n - 2) / CK_EVERY * CK_EVERY; k < CK_PARTS && x > 0; k++, x -= CK_EVERY) add(x, c + CK_MIN);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}
// The states a conversation keeps: that of the system part, the last CK_PARTS inside its prompt, the last CK_PROMPTS prompt ends (for a branch some turns back), the last CK_REPLY of the reply
inline void thin_states(std::vector<Saved>& v) {
    std::sort(v.begin(), v.end(), [](const Saved& a, const Saved& b) { return a.pos < b.pos; });
    int left[4] = {1, CK_PARTS, CK_PROMPTS, CK_REPLY};
    for (int i = (int)v.size() - 1; i >= 0; i--) if (--left[v[i].kind] < 0) v.erase(v.begin() + i);
}

class Archive {
    mutable std::mutex mu;
    std::vector<std::shared_ptr<Conv>> v;
    size_t cap = 0;
    unsigned long long tick = 0;
    static int common(const std::vector<int>& a, const int* b, int n) { const int m = std::min((int)a.size(), n); return (int)(std::mismatch(a.begin(), a.begin() + m, b).first - a.begin()); }
    void oldest() { v.erase(std::min_element(v.begin(), v.end(), [](auto& a, auto& b) { return a->use < b->use; })), dropped++; }
    size_t free_now() const {
        const long long h = HostBlob::held(), d = HostBlob::due(), room = std::min((long long)cap - h, (long long)std::min<size_t>(qe_hostmem::headroom(true), 1ull << 60) - d);
        return room > 0 ? (size_t)room : 0;
    }
public:
    long long dropped = 0, refused = 0;
    explicit Archive(double gb) : cap((size_t)(std::max(gb, 0.) * 1073741824.)) {}
    bool on() const { return cap > 0; }
    // the longest start of ids[0, n) with a state; at most n - 1 tokens, the last one always runs
    Hit find(const int* ids, int n, bool touch) {
        std::lock_guard<std::mutex> l(mu);
        Hit h;
        for (auto& c : v) {
            const int m = common(c->toks, ids, n);
            h.common = std::max(h.common, m);
            for (const Saved& s : c->st) if (s.pos <= std::min(m, n - 1) && s.pos > h.st.pos) h.c = c, h.st = s;
        }
        if (h.c && touch) h.c->use = ++tick;
        return h;
    }
    bool fits(size_t bytes) {                              // makes room, the least recently used ones go
        std::lock_guard<std::mutex> l(mu);
        if (bytes > cap) { refused++; return false; }
        while (free_now() < bytes && !v.empty()) oldest();
        if (free_now() >= bytes) return true;
        refused++;
        return false;
    }
    void put(std::shared_ptr<Conv> c) {
        std::lock_guard<std::mutex> l(mu);
        std::erase_if(v, [&](const std::shared_ptr<Conv>& o) {
            if (o->system != c->system) return false;
            const int m = common(o->toks, c->toks.data(), (int)c->toks.size());
            return m == (int)o->toks.size() || (!o->system && o->prompt > 0 && m >= o->prompt && c->prompt > o->prompt);
        });
        c->use = ++tick;
        v.push_back(std::move(c));
    }
    void drop(const std::shared_ptr<Conv>& c) { std::lock_guard<std::mutex> l(mu); std::erase(v, c); }
    void clear() { std::lock_guard<std::mutex> l(mu); v.clear(); }
    void guard() {                                         // the host is short of memory: gives back until it is not
        std::lock_guard<std::mutex> l(mu);
        while (!v.empty() && qe_hostmem::deficit(true) > 0) oldest();
    }
    int size() const { std::lock_guard<std::mutex> l(mu); return (int)v.size(); }
};

}  // namespace m5
