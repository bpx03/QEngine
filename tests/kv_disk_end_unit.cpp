// The save when the server ends (--disk-cache, Flash-Next and Qwen4): more conversations than the host archive holds are all written, and what cannot be is
// named. CPU only: the engine's disk-cache module as it is (capi_kv_disk.inc) with its writer thread and real files, in a struct with a small pool and archive.
#include <unistd.h>
#include <atomic>
static std::atomic<int> g_files{0}, g_fail{0}, g_tries{0}, g_one{0};  // files written; > 0: so many of the next writes fail; writes tried; > 0: this one fails
static int slow_sync(int) { usleep(10000); if (++g_tries == g_one || g_fail > 0) { if (g_fail > 0) g_fail--; errno = EIO; return -1; } g_files++; return 0; }  // a slow disk
#include <fcntl.h>
#define fdatasync slow_sync
#include "common/env.h"
#include "models/qfn/kv_disk.h"
#include "models/qfn/kv_evict.h"

#include <dirent.h>
#include <limits.h>
#include <sys/file.h>
#include <sys/statvfs.h>

#include <csignal>
#include <functional>
#include <list>
#include <map>
#include <random>
#include <set>
#include <sstream>

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static bool kv4_mode() { return true; }
static double yarn_factor() { return 1; }
static const char* qe_internal_build_id() { return "test"; }

struct HBlob {
    std::vector<char*> p;
    std::vector<size_t> n;
    size_t bytes = 0;
    ~HBlob() { for (char* x : p) delete[] x; }
    void alloc(const std::vector<size_t>& s) { for (size_t x : s) p.push_back(new char[x]), n.push_back(x), bytes += x; }
};
struct Seg : HBlob { int t0 = 0, t1 = 0; };
struct State : HBlob { int pos = 0, prev_m = 0, kind = 0, dctx = 0; bool pend = false; size_t tail = 0; };
struct Conv {
    int id = 0, slot = -1, kv_n = 0;
    std::vector<int> toks;
    std::vector<std::shared_ptr<Seg>> segs;
    std::shared_ptr<State> end;
    std::vector<std::shared_ptr<State>> ck;
    unsigned long long used = 0;
    long long steer = -1;
    std::string dk_path;
    uint64_t dk_sig = 0;
    double dk_ms = -1e18;
    bool dk_no = false;
};
struct Slot { Conv* conv = nullptr; int base = 0; std::vector<int> hist; bool active = false, paused = false, fault = false, synced = false, dirty = false; };
struct Pin { std::vector<int> toks; long long steer = -1; std::shared_ptr<Seg> kv; std::shared_ptr<State> st; };

constexpr int ROW = 100, STATE = 3000;  // bytes of a token and of a state on each of the two cards
struct Worker {
    static constexpr int PEND_MAX = 8;
    struct Piece { char* p; size_t n; };
    std::vector<char> kv, st;
    std::string dfl_file_;
    Worker() : kv(200000 * ROW), st(32 * STATE) {}
    void kv_pieces_at(int base, int a, int z, std::vector<Piece>& out) { out.push_back({&kv[(size_t)(base + a) * ROW], (size_t)(z - a) * ROW}); }
    void state_sizes_of(int, bool, std::vector<Piece>& out, int = 0, int = -1) const { out.push_back({nullptr, STATE}); }
    bool kv_stream() const { return true; }
    bool dfl_on() const { return false; }
    static size_t dfl_tail(int) { return 0; }
};

struct FE {
    int ng = 2, period = 1, layout = 0, ctx = 1 << 20, next_id = 1, ckpt_min = 8, ckpt_keep = 3, ckpt_tail = 2;
    unsigned long long tick = 0;
    size_t budget = 0;
    std::vector<Worker*> W;
    std::list<Conv> convs;
    std::vector<Slot> sl;
    std::list<Pin> pins;
    std::list<int> pfs;
    struct Steer { std::string name; };
    std::vector<Steer> steer;
    std::vector<uint64_t> steer_hash;
    enum Room { ROOM_REQUIRED, ROOM_NONE };
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static void steer_unkey(long long, int& v, int& m, int& l, int& h, float& s) { v = m = l = h = 0, s = 1; }
    long long steer_key() const { return -1; }
    void drain() {}
    size_t eff_budget() const { return budget; }
    static size_t bytes_of(const std::vector<Worker::Piece>& ps) { size_t n = 0; for (auto& p : ps) n += p.n; return n; }
    // the bytes the archive holds, and the room it makes, as the engine does it (capi_kv.inc): a resident's rows, then its states, then archived conversations;
    // what the writer holds stays in use
    size_t aused() const {
        std::set<const void*> s;
        size_t n = 0;
        const auto add = [&](const HBlob* b) { if (b && s.insert(b).second) n += b->bytes; };
        for (auto& c : convs) { for (auto& g : c.segs) add(g.get()); add(c.end.get()); for (auto& x : c.ck) add(x.get()); }
        std::vector<const void*> h;
        if (dk) dk->held(h);
        for (const void* p : h) if (s.insert(p).second) n += held_bytes.count(p) ? held_bytes.at(p) : 0;
        return n;
    }
    std::map<const void*, size_t> held_bytes;  // (blob: its bytes; the writer knows only addresses)
    static size_t copy_have(const Conv& c) { size_t n = 0; for (auto& g : c.segs) n += g->bytes; if (c.end) n += c.end->bytes; for (auto& x : c.ck) n += x->bytes; return n; }
    void write_need(int s, size_t& all, size_t& card) { card = (sl[s].hist.size() - sl[s].conv->kv_n) * ROW + STATE, all = 2 * card; }
    static kve::Rank rank(const Conv& c) { kve::Rank r{c.used}; if (c.slot >= 0) r.spare = !c.segs.empty() ? 2 : kve::spare_states(c) ? 1 : 0; return r; }
    bool make_room(size_t need, const Conv* keep, Room mode) {
        const auto may = [&](const Conv& c) { return mode != ROOM_NONE && &c != keep; };
        return kve::make_room(need, budget, [&] { return aused(); }, [&] { std::vector<const void*> h; if (dk) dk->held(h); return kve::freeable(convs, may, h, [](const HBlob& b) { return b.bytes; }); },
            [&]() -> Conv* { return mode == ROOM_NONE ? nullptr : kve::copy_victim(convs, [&](const Conv& c) { return &c == keep; }, rank); },
            [&](Conv* v) {
                const int s = rank(*v).spare;
                if (v->slot >= 0) sl[v->slot].synced = false;
                if (s == 2) kve::drop_rows(*v); else if (s == 1) kve::drop_spare_states(*v); else if (v->slot >= 0) kve::drop_copy(*v);
                else convs.remove_if([&](const Conv& x) { return &x == v; });
            });
    }
    template <class B> std::shared_ptr<B> new_blob(const std::vector<size_t>& s, const Conv* keep, Room mode = ROOM_REQUIRED) {
        size_t n = 0;
        for (size_t x : s) n += x;
        if (!make_room(n, keep, mode)) return nullptr;
        auto b = std::make_shared<B>();
        b->alloc(s);
        held_bytes[b.get()] = n;
        return b;
    }
    bool sync(int s, int upto = 1 << 30, bool end = true, Room mode = ROOM_REQUIRED) {
        Slot& q = sl[s];
        Conv* c = q.conv;
        const int hn = q.hist.size(), t1 = std::min(hn, upto), t0 = c->kv_n;
        if (t1 > t0) {
            const size_t n = (size_t)(t1 - t0) * ROW;
            auto g = new_blob<Seg>({n, n}, c, mode);
            if (!g) return false;
            for (int r = 0; r < ng; r++) memcpy(g->p[r], &W[r]->kv[(size_t)(q.base + t0) * ROW], n);
            g->t0 = t0, g->t1 = t1;
            c->segs.push_back(g), c->kv_n = t1;
        }
        if (t1 < hn || !end) return true;
        c->toks = q.hist;
        c->end = new_blob<State>({STATE, STATE}, c, mode);
        if (!c->end) return false;
        for (int r = 0; r < ng; r++) memcpy(c->end->p[r], &W[r]->st[s * STATE], STATE);
        c->end->pos = hn, c->end->pend = true;
        return q.synced = true;
    }
#include "models/qfn/capi_kv_disk.inc"

    // qe_persist and qe_disk_flush (capi_control.inc) in the order of the server's end (server/core/app.py)
    void persist() {
        for (int s = 0; s < (int)sl.size(); s++) if (sl[s].conv && !sl[s].synced && !sl[s].active) sync(s, 1 << 30, true, ROOM_NONE);
        dk_persist();
    }
    template <class T> static void flushed(T& e) { if constexpr (requires { e.dk_end_s; }) e.dk_end_s = 60; }  // (2.7.2 has no such thing)
    void end() {
        for (int k = 0; k < 2; k++) persist(), dk->wait(60), flushed(*this);
        dk_reap();
    }
    int top = 0;
    void chat(int n, unsigned seed) {  // a conversation of n tokens in the next slot
        const int s = sl.size();
        sl.push_back({});
        convs.push_back({});
        Slot& q = sl[s];
        q.conv = &convs.back(), q.conv->id = next_id++, q.conv->slot = s, q.conv->used = ++tick, q.base = top, top += n;
        std::mt19937 rng(seed);
        for (int i = 0; i < n; i++) q.hist.push_back(rng() % 100000);
        for (Worker* w : W) {
            for (size_t i = 0; i < (size_t)n * ROW; i++) w->kv[(size_t)q.base * ROW + i] = (char)rng();
            for (int i = 0; i < STATE; i++) w->st[s * STATE + i] = (char)rng();
        }
    }
    void archive(int s) { EXPECT(sync(s)); sl[s].conv->slot = -1, sl[s] = Slot{}; }
    bool has(int s) const {  // the file of slot s's conversation is there and holds what the pool holds
        const Slot& q = sl[s];
        for (auto& x : dk_idx) {
            if (x.m.toks != q.hist) continue;
            const int fd = open(x.path.c_str(), O_RDONLY);
            bool ok = fd >= 0;
            for (size_t i = 0; ok && i < x.m.blobs.size(); i++)
                for (int r = 0; ok && r < ng; r++) {
                    const auto& b = x.m.blobs[i];
                    std::vector<char> v(b.size[r]);
                    ok = kvd::read_blob(fd, x.m, i, r, v.data()) && !memcmp(v.data(), b.kind == kvd::KV_SEG ? &W[r]->kv[(size_t)(q.base + b.a) * ROW] : &W[r]->st[s * STATE], v.size());
                }
            if (fd >= 0) close(fd);
            return ok;
        }
        return false;
    }
    int saved() const { int n = 0; for (int s = 0; s < (int)sl.size(); s++) n += sl[s].conv && has(s); return n; }
    FE(std::vector<Worker*> w, size_t b) : budget(b), W(std::move(w)) { dk_init("/tmp"); }
    ~FE() { if (dk_load) dk_load->th.join(); dk.reset(); if (dk_lock >= 0) close(dk_lock); }
};

static std::string g_dir;
static void fresh(const char* gb) { if (system(("rm -rf " + g_dir + "/* " + g_dir + "/.qfk.lock").c_str())) {} setenv("FLASH_DISK_CACHE_GB", gb, 1); g_files = 0; }
static std::string said(const std::function<void()>& f) {  // what f writes into the log
    fflush(stderr);
    const std::string p = g_dir + "/log";
    const int old = dup(2), fd = open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    dup2(fd, 2), f(), fflush(stderr), dup2(old, 2), close(old);
    std::string t(lseek(fd, 0, SEEK_END), 0);
    if (pread(fd, t.data(), t.size(), 0) < 0) t.clear();
    close(fd), unlink(p.c_str());
    return t;
}
static int count(const std::string& t, const char* x) { int n = 0; for (size_t i = 0; (i = t.find(x, i)) != std::string::npos; i++) n++; return n; }

int main() {
    char tmpl[] = "/tmp/kv_end_XXXXXX";
    g_dir = mkdtemp(tmpl);
    setenv("FLASH_DISK_CACHE", g_dir.c_str(), 1);
    Worker a, b;
    constexpr size_t ARCHIVE = 3500000;  // bytes; a chat of 3,000 tokens takes 0.6 MB: room for five
    const auto fill = [](FE& e) { for (int i = 0; i < 20; i++) e.chat(2500 + 50 * i, 100 + i); };

    {   // 20 chats, 18 of them in the pool, two in the archive only
        fresh("1");
        FE e({&a, &b}, ARCHIVE);
        fill(e);
        e.archive(4), e.archive(7);
        const std::string t = said([&] { e.end(); });
        const int n = e.saved(), gone = count(t, "is NOT saved");
        printf("20 chats, an archive for 5: %d of 18 in the pool have a file after the end, %d of the others named in the log; %d files on the disk, %d written\n", n, gone, (int)e.dk_idx.size(), (int)g_files);
        EXPECT(n == 18 && gone == 0 && e.dk_idx.size() == 20 && g_files == 20 && count(t, "persisted 20 of 20") == 1);
        EXPECT(e.dk_used == (uint64_t)e.dk_b && e.dk_inflight == 0);
    }
    {   // one larger than the archive: named, with its tokens; the others are saved
        fresh("1");
        FE e({&a, &b}, ARCHIVE);
        for (int i = 0; i < 8; i++) e.chat(i == 3 ? 20000 : 3000, 200 + i);
        const std::string t = said([&] { e.end(); });
        printf("one of 8 larger than the archive: %d saved, named: %d\n", e.saved(), count(t, "(20000 tokens) is NOT saved"));
        EXPECT(e.saved() == 7 && count(t, "(20000 tokens) is NOT saved: the host archive") == 1 && count(t, "is NOT saved") == 1 && count(t, "persisted 7 of 8") == 1);
    }
    {   // a disk limit smaller than what is to be saved: it ends, the chats used last have their files, the others are named, nothing written in this save is removed by it
        fresh("0.003");  // (3.2 MB: five)
        FE e({&a, &b}, ARCHIVE);
        fill(e);
        int first = 0;
        std::string t = said([&] { e.persist(), e.dk->wait(60), first = g_files, FE::flushed(e), e.persist(), e.dk->wait(60), e.dk_reap(); });
        const int n = e.saved();
        printf("a disk limit for 5: %d of 20 saved, %d named, %d files written by the last save\n", n, count(t, "is NOT saved"), g_files - first);
        EXPECT(n >= 4 && n <= 5 && count(t, "is NOT saved") == 20 - n && g_files - first <= n && e.dk_used <= e.dk_budget);
        for (int s = 0; s < 20; s++) EXPECT(e.has(s) == (s >= 20 - n));
    }
    for (int k : {1, 4, 9}) {  // one write of the last save fails: it costs its own chat only
        fresh("1");
        FE e({&a, &b}, ARCHIVE);
        for (int i = 0; i < 18; i++) e.chat(2500 + 50 * i, 300 + i);
        const std::string t = said([&] { e.persist(), e.dk->wait(60), FE::flushed(e), g_tries = 0, g_one = k, e.persist(), g_one = 0, e.dk->wait(60), e.dk_reap(); });
        printf("write %d of the last save fails: %d of 18 saved, %d named\n", k, e.saved(), count(t, "is NOT saved"));
        EXPECT(e.saved() == 17 && count(t, "is NOT saved") == 1 && count(t, "persisted 17 of 18") == 1);
    }
    {   // a disk that is dead: given up after a few writes, all are named, nobody waits for ever; a reply that still runs is named
        fresh("1");
        FE e({&a, &b}, ARCHIVE);
        fill(e);
        e.sl[2].active = true;
        g_fail = 1000, g_tries = 0;
        const std::string t = said([&] { e.end(); });
        g_fail = 0;
        printf("a dead disk: %d saved, %d named, %d writes tried\n", e.saved(), count(t, "is NOT saved"), (int)g_tries);
        EXPECT(g_tries < 20 && e.saved() == 0 && count(t, "is NOT saved") == 20 && count(t, "is NOT saved: a reply is still running") == 1 && count(t, "persisted 0 of 20") == 1);
    }
    {   // the idle save (nobody has said that the server ends) does not wait for the disk
        fresh("1");
        FE e({&a, &b}, ARCHIVE);
        fill(e);
        const double t0 = FE::now_ms();
        e.persist();
        const size_t q = e.dk->queued();
        EXPECT(q >= 3 && FE::now_ms() - t0 < 5000);
        e.dk->wait(60), e.dk_reap();
        printf("the idle save: %d files, %zu of them queued when it was back\n", (int)e.dk_idx.size(), q);
        EXPECT(e.dk_idx.size() < 20);
        e.sl[0].hist.push_back(1), e.sl[0].synced = false, e.sl[0].conv->used = ++e.tick;  // (a new turn; then the server ends)
        const std::string t = said([&] { e.end(); });
        EXPECT(e.saved() == 20 && e.dk_idx.size() == 20 && count(t, "persisted 20 of 20") == 1);
    }
    if (system(("rm -rf " + g_dir).c_str())) {}
    printf("kv_disk_end_unit: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
