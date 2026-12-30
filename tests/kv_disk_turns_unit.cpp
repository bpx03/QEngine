// FLASH_DISK_QUEUE: conversations that come back while the disk cache's reader is busy wait for their turn instead of being read from scratch. CPU only: the
// engine's own functions (capi_kv_disk_turns.inc) in a struct with a pretended clock, disk and archive.
#include "models/qfn/kv_disk.h"
#include "models/qfn/kv_disk_turns.h"

#include <functional>
#include <map>
#include <memory>
#include <thread>

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static double g_now = 0;
static int g_slept = 0;
#define usleep(us) (g_now += (us) / 1000.0, g_slept++)

#define utimensat(...) (void)0

struct FE {
    struct HBlob { size_t bytes = 0; };
    struct Seg : HBlob {};
    struct State : HBlob {};
    struct Conv {
        int id = 0, kv_n = 0;
        long long steer = -1, used = 0;
        std::vector<int> toks;
        std::vector<std::shared_ptr<Seg>> segs;
        std::shared_ptr<State> end;
        std::vector<std::shared_ptr<State>> ck;
        bool dk_no = false;
        std::string dk_path;
        uint64_t dk_sig = 0;
        uint64_t bytes() const { return (segs.empty() ? 0 : segs[0]->bytes) + (end ? end->bytes : 0); }
    };
    struct DkEnt { std::string path; kvd::Meta m; double last_s = 0, fail_ms = -1e18; };
    struct DkLoad {
        std::string path;
        kvd::Meta m;
        int L = 0;
        long long steer = -1;
        bool whole = true, ok = true, damaged = false;
        std::vector<std::pair<size_t, std::shared_ptr<HBlob>>> items;
        std::thread th;
        double t0 = 0, ms = 0, end = 0;
        uint64_t bytes = 0;
    };
    struct DkPlan { DkEnt* e = nullptr; int L = 0; bool whole = false; };
    struct Slot { bool active = true; };
    struct Src { int L = 0; };
    std::list<std::unique_ptr<DkLoad>> dk_loads;
    std::list<DkEnt> dk_idx;
    std::list<Conv> convs;
    kvd::Turns dk_turns;
    std::list<int> pfs;
    std::vector<Slot> sl{1};
    std::map<std::string, bool> damaged, stuck;
    std::vector<std::string> began;
    size_t most = 0;
    int ckpt_min = 512, next_id = 1;
    long long tick = 0;
    double dk_load_ms = 30000;
    uint64_t room = 8000000000ull;
    static double now_ms() { return g_now; }
    static double wall_s() { return g_now / 1000; }
    long long steer_key() const { return -1; }
    size_t eff_budget() const { return room; }
    static uint64_t dk_sig(const Conv&) { return 1; }
    void dk_count() {}
    void dk_drop(const std::string& p) { dk_idx.remove_if([&](const DkEnt& x) { return x.path == p; }); }
    Conv* conv(int chat) {
        for (auto& c : convs)
            if (c.toks[0] == chat) return &c;
        return nullptr;
    }
    Src best(const int* ids, int, bool) { Conv* c = conv(ids[0]); return {c ? (int)c->toks.size() : 0}; }
    DkPlan dk_plan(const int* ids, int n) {
        for (auto& x : dk_idx)
            if (x.m.toks[0] == ids[0] && (int)x.m.toks.size() < n) return {&x, (int)x.m.toks.size(), true};
        return {};
    }
    bool dk_begin(const DkPlan& pl, long long) {  // takes its room in the archive now, the least recently used chat goes first
        const uint64_t need = dk_need(pl);
        const auto used = [&] { uint64_t u = 0; for (auto& c : convs) u += c.bytes(); for (auto& l : dk_loads) u += l->bytes; return u; };
        while (used() + need > room) {
            auto v = convs.end();
            for (auto c = convs.begin(); c != convs.end(); ++c)
                if (c->bytes() && (v == convs.end() || c->used < v->used)) v = c;
            if (v == convs.end()) return false;
            convs.erase(v);
        }
        auto l = std::make_unique<DkLoad>();
        l->path = pl.e->path, l->m = pl.e->m, l->L = pl.L, l->t0 = g_now, l->bytes = need, l->ok = !damaged.count(l->path), l->damaged = !l->ok;
        l->ms = l->bytes / 8.5e5, l->end = stuck.count(l->path) ? 1e18 : g_now + l->ms;
        for (size_t i = 0; i < l->m.blobs.size(); i++) {
            std::shared_ptr<HBlob> b;
            if (l->m.blobs[i].kind == kvd::KV_SEG) b = std::make_shared<Seg>(); else b = std::make_shared<State>();
            b->bytes = l->m.blobs[i].size[0];
            l->items.push_back({i, b});
        }
        l->th = std::thread([] {});
        began.push_back(l->path);
        dk_loads.push_back(std::move(l));
        most = std::max(most, dk_loads.size());
        return true;
    }
    void dk_reap() {
        for (auto it = dk_loads.begin(); it != dk_loads.end();) {
            if ((*it)->end > g_now) { ++it; continue; }
            auto l = std::move(*it);
            it = dk_loads.erase(it);
            dk_commit(std::move(l));
        }
    }
    ~FE() { for (auto& l : dk_loads) l->th.join(); }
    FE() = default;
    FE(FE&&) = default;
#include "models/qfn/capi_kv_disk_turns.inc"

    void file(int chat, int tokens, uint64_t bytes) {
        DkEnt x;
        x.path = "f" + std::to_string(chat);
        x.m.toks.assign(tokens, chat);
        kvd::BlobMeta s, e;
        s.kind = kvd::KV_SEG, s.a = 0, s.b = tokens, s.size = {bytes};
        e.kind = kvd::END_STATE, e.a = tokens, e.size = {4096};
        x.m.blobs = {s, e};
        dk_idx.push_back(x);
    }
};

struct Chat { int id, tokens; double at, leaves = 1e18, back = 1e18; std::string how; double done = -1; int asks = 0; };
// the server: every chat asks when it comes and again `pause` ms after each "wait" (0: 0.1 s times the chats that wait, as our server
// does; < 0: 0.5 s, doubled up to 4 s, as the released one)
static void serve(FE& e, std::vector<Chat*> cs, double until = 100000, double pause = 100) {
    std::map<Chat*, double> next;
    for (Chat* c : cs) next[c] = c->at;
    for (double t0 = g_now; g_now < t0 + until; g_now += 10) {
        bool open = false;
        for (Chat* c : cs) {
            if (c->done >= 0) continue;
            open = true;
            if (g_now < next[c] || (g_now >= c->leaves && g_now < c->back)) continue;
            std::vector<int> ids(c->tokens + 30, c->id);
            c->asks++;
            const double t = g_now;
            if (e.dk_wait_turn(ids.data(), (int)ids.size())) { next[c] = g_now + (pause > 0 ? pause : pause < 0 ? std::min(4000., 250. * (1 << std::min(c->asks, 5))) : 100. * std::count_if(cs.begin(), cs.end(), [](const Chat* x) { return x->done < 0; })); EXPECT(g_now == t); continue; }  // (others run: it never sleeps)
            c->done = g_now - c->at;
            c->how = e.conv(c->id) ? "disk" : "scratch";
            if (auto* x = e.conv(c->id)) x->segs.clear(), x->end = nullptr;  // (it runs in a slot now: its copy is the first to go)
        }
        if (!open) return;
    }
}
static FE make(int readers) { FE e; e.dk_turns.readers = readers; g_now = 0; return e; }
constexpr uint64_t MB = 1000000;

int main() {
    {   // one reader, busy with a 2 GB chat; three chats of 32k come: all from disk, in the order they came
        FE e = make(1);
        e.file(1, 200000, 2000 * MB);
        for (int c : {2, 3, 4}) e.file(c, 32000, 260 * MB);
        Chat a{1, 200000, 0}, b{2, 32000, 100}, c{3, 32000, 150}, d{4, 32000, 200};
        serve(e, {&a, &d, &c, &b});
        EXPECT(b.how == "disk" && c.how == "disk" && d.how == "disk");
        EXPECT((e.began == std::vector<std::string>{"f1", "f2", "f3", "f4"}));
        EXPECT(e.most == 1 && d.done < 4000 && e.dk_turns.q.empty());
    }
    {   // three readers: beside each other
        FE e = make(3);
        e.file(1, 200000, 2000 * MB);
        for (int c : {2, 3, 4}) e.file(c, 32000, 260 * MB);
        Chat a{1, 200000, 0}, b{2, 32000, 100}, c{3, 32000, 150}, d{4, 32000, 200};
        serve(e, {&a, &b, &c, &d});
        EXPECT(e.most == 3 && b.how == "disk" && c.how == "disk" && d.how == "disk" && d.done < 1000);
    }
    {   // a damaged file: from scratch at the next ask; the one behind it goes on
        FE e = make(1);
        for (int c : {1, 2, 3}) e.file(c, 32000, 260 * MB);
        e.damaged["f2"] = true;
        Chat a{1, 32000, 0}, b{2, 32000, 10}, c{3, 32000, 20};
        serve(e, {&a, &b, &c});
        EXPECT(b.how == "scratch" && b.done < 900 && c.how == "disk");
    }
    {   // cheaper from scratch: 2,100 tokens do not wait behind 2 GB, and free nobody's place
        FE e = make(1);
        e.file(1, 200000, 2000 * MB), e.file(2, 2100, 110 * MB);
        Chat a{1, 200000, 0}, b{2, 2100, 50};
        serve(e, {&a, &b});
        EXPECT(b.how == "scratch" && b.done == 0 && b.asks == 1 && a.how == "disk");
        FE f = make(1);  // (with a free reader it is read back, as without the queue)
        f.file(2, 2100, 110 * MB);
        Chat g{2, 2100, 0};
        serve(f, {&g});
        EXPECT(g.how == "disk");
    }
    {   // a reader that hangs: 20 s for the one behind it, 30 s for its own prompt, never the server's 60 s
        FE e = make(1);
        e.file(1, 200000, 2000 * MB), e.file(2, 300000, 300 * MB);
        e.stuck["f1"] = true;
        Chat a{1, 200000, 0}, b{2, 300000, 100};
        serve(e, {&a, &b});
        EXPECT(a.how == "scratch" && a.done >= 29000 && a.done < 31000);
        EXPECT(b.how == "scratch" && b.done >= 19900 && b.done < 21000);
    }
    {   // a client that leaves is passed over; one that comes back late does not start its 20 s again
        FE e = make(1);
        e.file(1, 900000, 6000 * MB), e.file(2, 32000, 260 * MB), e.file(3, 900000, 260 * MB);
        e.stuck["f1"] = true;
        e.dk_load_ms = 1e9;
        Chat a{1, 900000, 0, 50}, b{2, 32000, 10, 200}, c{3, 900000, 20, 2000, 55000};
        serve(e, {&a, &b, &c}, 58000);
        EXPECT(c.how == "scratch" && c.done < 55200 && c.asks < 25);
        FE f = make(1);
        f.file(1, 900000, 6000 * MB), f.file(2, 300000, 260 * MB), f.file(3, 300000, 260 * MB);
        Chat g{1, 900000, 0}, h{2, 300000, 10, 500}, k{3, 300000, 20};
        serve(f, {&g, &h, &k}, 15000);
        EXPECT(k.how == "disk" && h.done < 0 && f.began.size() == 2);
    }
    {   // a chat too large to be read beside others keeps its place: nobody passes it, and it comes when the others are read
        FE e = make(3);
        e.file(1, 200000, 1500 * MB), e.file(2, 900000, 6000 * MB);
        for (int c : {3, 4}) e.file(c, 200000, 260 * MB);
        Chat a{1, 200000, 0}, b{2, 900000, 10}, c{3, 200000, 20}, d{4, 200000, 30};
        serve(e, {&a, &b, &c, &d});
        EXPECT(e.began.size() >= 2 && e.began[0] == "f1" && e.began[1] == "f2" && b.how == "disk" && c.how == "disk" && d.how == "disk");
    }
    {   // two prompts of one chat: one read
        FE e = make(2);
        e.file(1, 32000, 260 * MB);
        Chat a{1, 32000, 0}, b{1, 32100, 10};
        serve(e, {&a, &b});
        EXPECT(e.began.size() == 1 && a.how == "disk" && b.how == "disk");
    }
    {   // nothing runs: short naps, so the server does not spin
        FE e = make(1);
        e.sl[0].active = false;
        e.file(1, 32000, 260 * MB);
        std::vector<int> ids(32030, 1);
        g_slept = 0;
        while (e.dk_wait_turn(ids.data(), (int)ids.size())) {}
        EXPECT(g_slept > 50 && g_slept < 400 && e.conv(1));
    }
    for (double pause : {100., 800., 0., -1.}) {  // an archive of 3 GB, 16 chats of 0.7 GB: one read each, none pushed out before its prompt starts
        FE e = make(3);
        e.room = 3000 * MB;
        std::vector<Chat> v;
        for (int c = 1; c <= 16; c++) e.file(c, 100000, 700 * MB), v.push_back({c, 100000, c * 270.});
        std::vector<Chat*> p;
        for (auto& c : v) p.push_back(&c);
        serve(e, p, 100000, pause);
        printf("16 chats, 3 GB archive, pause %.0f ms: %zu reads, %d from scratch\n", pause, e.began.size(), (int)std::count_if(v.begin(), v.end(), [](const Chat& c) { return c.how != "disk"; }));
        EXPECT(e.began.size() == 16 && std::all_of(v.begin(), v.end(), [](const Chat& c) { return c.how == "disk"; }));
    }
    {   // two chats of 60 % of the archive each: one after the other
        FE e = make(3);
        for (int c : {1, 2}) e.file(c, 700000, 4800 * MB);
        Chat a{1, 700000, 0}, b{2, 700000, 10};
        serve(e, {&a, &b}, 100000, 800);
        EXPECT(e.began.size() == 2 && a.how == "disk" && b.how == "disk" && b.done < 14000);
    }
    {   // a chat read back whose client has left holds the reader for 5 s, no longer
        FE e = make(1);
        e.file(1, 200000, 850 * MB), e.file(2, 200000, 850 * MB);
        Chat a{1, 200000, 0, 500}, b{2, 200000, 10};
        serve(e, {&a, &b}, 20000);
        EXPECT(b.how == "disk" && b.done > 6500 && b.done < 7500);
    }
    for (bool gone : {false, true}) {  // the file is removed while it is read: the chat must not believe that it is on disk
        FE e = make(1);
        e.file(1, 32000, 260 * MB);
        std::vector<int> ids(32030, 1);
        EXPECT(e.dk_wait_turn(ids.data(), (int)ids.size()) == 1);
        if (gone) e.dk_drop("f1");
        g_now = 1000;
        e.dk_reap();
        EXPECT(e.conv(1) && e.conv(1)->dk_path == (gone ? "" : "f1") && (e.conv(1)->dk_sig != 0) == !gone && !e.conv(1)->dk_no);
        EXPECT(e.dk_wait_turn(ids.data(), (int)ids.size()) == 0);
    }
    printf("kv_disk_turns_unit: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
