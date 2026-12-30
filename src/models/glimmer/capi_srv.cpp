#include "capi_srv.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "attention_plan.h"
#include "config.h"
#include "drafter_tree.h"

namespace gl {

static bool ends(int t) { return t == END_OF_TEXT || t == END_OF_TURN; }
constexpr int PAGE = 512, WIN = 2048, BACK = 4096 - WIN;       // positions of a page, of a window; how far a ring can be taken back
constexpr int CLOSE_BY = 256;                                      // a kept point so close before another one makes that one unnecessary
// Where the newest message of a prompt begins: behind the end of the turn before it. The prompt ends with the header of the reply, behind the newest message's own end; 0: there is no turn before
static int newest(const std::vector<int>& ids, int n) {
    int ends = 0;
    for (int i = n - 1; i >= 0; i--) if (ids[i] == END_OF_TURN && ++ends == 2) return i + 1;
    return 0;
}
static int whole_tiles(int n) { return (n + 63) / 64 * 64; }

HostUnits::HostUnits(Engine& e, size_t bytes, bool ahead) : e_(e), limit_(bytes / Engine::UNIT_AT) {
    if (ahead) ahead_ = std::thread([this] {
        std::unique_lock<std::mutex> l(m_);
        while (!stop_) {
            if (free_.size() >= spare() || !grow(l, true)) wake_.wait_for(l, std::chrono::seconds(1));
        }
    });
}
HostUnits::~HostUnits() {
    { std::lock_guard<std::mutex> l(m_); stop_ = true; }
    wake_.notify_one();
    if (ahead_.joinable()) ahead_.join();
    for (auto& s : slabs_) e_.host_free(s.first);
}
bool HostUnits::grow(std::unique_lock<std::mutex>& l, bool aside) {   // one slab, without the lock while the system works on it
    if (total_ + Engine::SLAB_UNITS > limit_) return false;
    total_ += Engine::SLAB_UNITS;
    l.unlock();
    char* p = e_.host_slab(aside);
    l.lock();
    if (!p) { total_ -= Engine::SLAB_UNITS; return false; }
    slabs_[p] = Engine::SLAB_UNITS;
    for (int i = 0; i < Engine::SLAB_UNITS; i++) free_.push_back(p + i * Engine::UNIT_AT);
    return true;
}
bool HostUnits::take(int n, std::vector<char*>& out, bool now) {
    std::unique_lock<std::mutex> l(m_);
    while (free_.size() < (size_t)n) if (!(now || !ahead_.joinable()) || !grow(l, false)) { wake_.notify_one(); return false; }
    out.insert(out.end(), free_.end() - n, free_.end()), free_.resize(free_.size() - n);
    if (free_.size() < spare()) wake_.notify_one();
    return true;
}
void HostUnits::give(std::vector<char*>& v) {
    std::lock_guard<std::mutex> l(m_);
    free_.insert(free_.end(), v.begin(), v.end()), v.clear();
}
size_t HostUnits::shrink() {
    std::lock_guard<std::mutex> l(m_);
    std::map<char*, int> in;                                  // free units by slab
    auto slab = [&](char* u) { return std::prev(slabs_.upper_bound(u))->first; };
    for (char* u : free_) in[slab(u)]++;
    size_t bytes = 0;
    for (auto& x : in) if (x.second == slabs_[x.first]) {
        free_.erase(std::remove_if(free_.begin(), free_.end(), [&](char* u) { return slab(u) == x.first; }), free_.end());
        total_ -= x.second, bytes += x.second * Engine::UNIT_AT;
        e_.host_free(x.first);
        x.second = -1;
    }
    for (auto& x : in) if (x.second < 0) slabs_.erase(x.first);
    return bytes;
}

Sessions::Sessions(Engine& e, int slots, size_t host_bytes, bool ahead, const char* model_dir) : e_(e), host_(e, host_bytes, ahead), slots_(slots, nullptr), replies_(slots), io_(slots), reused_(slots, 0) {
    const char* d = getenv("QE_DISK_CACHE");
    if (d && *d) {
        disk_dir_ = d;
        const double gb = getenv("QE_DISK_CACHE_GB") ? strtod(getenv("QE_DISK_CACHE_GB"), nullptr) : 200.0;
        disk_budget_ = (size_t)(std::max(0.0, gb) * (double)(1ull << 30));
        const char* kv = getenv("GLIMMER_KV");
        disk_fp_ = "v2|kv=" + std::string(kv ? kv : "8") + "|win=" + std::to_string(Engine::win_units()) + "|unit=" + std::to_string(Engine::UNIT_B) + "|page=" + std::to_string(Engine::PAGE_UNITS)
            + "|arch=" + std::to_string(HID) + "x" + std::to_string(LAYERS) + "x" + std::to_string(KV_HEADS);
        if (model_dir && *model_dir) {
            std::error_code ec;
            const std::filesystem::path canon = std::filesystem::canonical(model_dir, ec);
            disk_fp_ += "|model=" + (ec ? std::string(model_dir) : canon.string());
            std::vector<std::string> weights;
            for (const auto& e : std::filesystem::directory_iterator(model_dir, ec)) if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") weights.push_back(e.path().filename().string());
            std::sort(weights.begin(), weights.end());
#ifndef _WIN32
            auto stat_into = [&](const std::string& name) {
                struct stat st;
                if (stat((std::filesystem::path(model_dir) / name).c_str(), &st) == 0) disk_fp_ += "|w=" + name + ":" + std::to_string((long long)st.st_size) + ":" + std::to_string((long long)st.st_mtime);
            };
            for (const auto& w : weights) stat_into(w);
            stat_into("config.json");
#endif
        } else disk_fp_ += "|model=";
        std::error_code ec;
        std::filesystem::create_directories(disk_dir_, ec);
        if (!ec) disk_restore();
    }
}

Reply& Sessions::reply(int slot) {
    if (slot < 0 || slot >= (int)replies_.size() || !replies_[slot]) throw std::runtime_error("no running conversation in this slot");
    return *replies_[slot];
}
int Sessions::active() const { int n = 0; for (const auto& r : replies_) n += r != nullptr; return n; }

// Where a prompt can go on: the longest beginning it shares with a conversation at which a window is at hand. At least its last token is computed
static bool same(const SteerRow& a, const SteerRow& b) { return a.vec < 0 ? b.vec < 0 : a.vec == b.vec && a.mode == b.mode && a.lo == b.lo && a.hi == b.hi && a.scale == b.scale; }
static int common(const std::vector<int>& a, const int* b, int most) {
    int l = 0;
    while (l < most && a[l] == b[l]) l++;
    return l;
}
Sessions::Match Sessions::best(const int* ids, int n, const SteerRow& steer, const Conv* self) const {
    Match m;
    int worth = 0;
    auto take = [&](const Match& x, int w) { if (w > worth) m = x, worth = w; };
    for (const auto& p : convs_) {
        Conv& c = *p;
        if (&c == self || !same(c.steer, steer)) continue;
        const int l = common(c.ids, ids, std::min({n - 1, c.done, (int)c.ids.size()}));
        if (c.holds(l)) {
            if (!c.busy && l >= c.done) take({&c, l, false, nullptr}, 2 * l + 1);   // rather in place than as a branch
            else take({&c, l, true, nullptr}, 2 * l);
        }
        for (const Kept& k : c.kept) if (k.pos <= l) {
            // the global pages up to there: on the card, or all of them in host memory
            bool ok = c.slot >= 0;
            if (!ok) { ok = true; for (int i = 0; i * PAGE < k.pos && ok; i++) { const auto q = c.pages.find(i); ok = q != c.pages.end() && q->second.n >= std::min(PAGE, k.pos - i * PAGE); } }
            if (ok) take({&c, k.pos, true, &k}, 2 * k.pos);
        }
    }
    return m;
}
int Sessions::probe(const int* ids, int n, const SteerRow& steer) const { return best(ids, n, steer).pos; }

void Sessions::wait_copies() {
    if (!copies_) return;
    e_.copies_done(), copies_ = 0;
    for (const auto& c : convs_) c->saving = 1 << 30;
}
void Sessions::give_up(Conv& c) {
    if (c.slot < 0) return;
    if (!c.kept.empty()) keep_head(c);
    wait_copies();
    e_.truncate(c.slot, 0);
    slots_[c.slot] = nullptr, c.slot = -1, c.low = c.high = c.held = 0, counters[2]++;
}
void Sessions::drop(Conv* c) {
    c->mark = false, give_up(*c);
    wait_copies();
    disk_write(*c);   // write-on-evict: a complete host copy goes to disk as it leaves host memory (see disk_write)
    convs_.erase(std::find_if(convs_.begin(), convs_.end(), [&](const auto& p) { return p.get() == c; }));
}
int Sessions::needs(const Conv* c, int n) const { return std::max(0, (n + PAGE) / PAGE + 1 - (c ? c->held : 0)) + (c && c->held ? 0 : e_.pages_of_rings()); }   // + 1: the last page of another one, made its own
int Sessions::promised(const Conv* except) const {
    int n = 0;
    for (const auto& r : replies_) if (r && !r->computed && r->c != except) n += needs(r->c, (int)r->c->ids.size());
    return n;
}
int Sessions::spared() const {
    int n = promised(nullptr);
    for (const auto& r : replies_) if (r && r->computed) n += std::min(8, r->limit / PAGE + 2);
    return n;
}
// Who gives up its memory first: a conversation that another one has gone on from (its last reply is lost with it, no more), then the least recently used
static bool sooner(const Conv& a, const Conv& b) { return a.left != b.left ? a.left : a.used < b.used; }
// Another conversation of those that stay on the card has the same prompt but for its last page, and can be taken back at least as far: without c, a prompt that parts from it near its
// end still goes on from there. Only c's own last reply is lost with it. left: tokens that may still be read; a pair for which they may not do is not looked at
static bool covered(const Conv& c, const std::vector<Conv*>& stay, long long& left) {
    constexpr int TAIL = 64;
    const auto back_to = [](const Conv& x) { return std::max(x.high - BACK, x.low ? x.low + WIN : 0); };   // the earliest position its rings hold a window for
    const int first = back_to(c);
    if (c.prompt < 2 * WIN || first >= c.prompt) return false;
    for (const Conv* o : stay) {
        if (o == &c || !same(c.steer, o->steer) || back_to(*o) > first) continue;
        const int pos = std::max({2 * WIN, first, c.prompt - PAGE, o->prompt - PAGE});
        if (pos > std::min({c.done, c.prompt, o->done, o->prompt}) || !o->holds(pos) || !c.holds(pos)) continue;
        const int *a = c.ids.data(), *b = o->ids.data();
        if (memcmp(a + pos - TAIL, b + pos - TAIL, TAIL * sizeof(int))) continue;   // they part further in front (agents with one system message): known without a look at all of it
        if (left < pos) continue;
        int i = 0;
        while (i < pos && !memcmp(a + i, b + i, std::min(PAGE, pos - i) * sizeof(int))) i += PAGE;
        left -= std::min(i + PAGE, pos);
        if (i >= pos) return true;
    }
    return false;
}
bool Sessions::make_room(int pages, const Conv* except) {
    while (e_.pages_free() < pages) {
        if (e_.images_pages_back()) continue;                 // the tower's block costs nothing to give up
        Conv* v = nullptr;
        for (const auto& p : convs_) if (p->slot >= 0 && !p->busy && p.get() != except && p.get() != source_ && (!v || sooner(*p, *v))) v = p.get();
        if (!v) { if (e_.images_pages()) e_.images_rest(std::max(1, pages - promised(nullptr))); return false; }   // the tower works in the pages that are missing: the next try gets them
        save_pages(*v, 1 << 30, EVICT);                       // mostly there already
        if (v->kept.empty() || v->kept.back().pos < v->done) keep(*v, v->done);
        give_up(*v);
        if (v->kept.empty()) drop(v);                         // no host memory: nothing to come back to
    }
    return true;
}
// The stand-in is safe from this choice, not from make_room behind it: when pages are short too, the least recently used one goes, whoever it stands in for
int Sessions::free_slot(const Match& m) {
    for (size_t i = 0; i < slots_.size(); i++) if (!slots_[i]) return (int)i;
    std::vector<Conv*> idle;
    for (Conv* c : slots_) if (!c->busy && c != m.c && c != source_) idle.push_back(c);
    if (idle.empty()) return -1;
    std::sort(idle.begin(), idle.end(), [](const Conv* a, const Conv* b) { return sooner(*a, *b); });
    Conv* v = idle[0];
    if (keep_distinct && !v->left) {                          // rather one that another one stands in for, the least recently used of them
        // who stays: not a running one, its rings move on with every token; not one that is the next to go (Conv::left), as the source is when the prompt goes on from its end (branch)
        std::vector<Conv*> stay;
        for (Conv* c : slots_) if (!c->busy && !c->left && !(c == m.c && m.pos >= c->turn())) stay.push_back(c);
        long long left = compare_most;
        for (Conv* c : idle) if (covered(*c, stay, left)) { stood_in += c != v, v = c; break; }
        compared += compare_most - left;
    }
    const int s = v->slot;
    save_pages(*v, 1 << 30, EVICT);
    if (v->kept.empty() || v->kept.back().pos < v->done) keep(*v, v->done);
    give_up(*v);
    if (v->kept.empty()) drop(v);
    return s;
}
Units Sessions::host_take(int units, const Conv* except, Host how) {
    std::vector<char*> out;
    while (!host_.take(units, out, how == EVICT)) {
        if (how != EVICT) return nullptr;
        Conv* v = nullptr;                                    // a host copy whose conversation is not running
        for (const auto& p : convs_) if (!p->busy && p.get() != except && p.get() != source_ && (!p->kept.empty() || !p->pages.empty()) && (!v || sooner(*p, *v))) v = p.get();
        if (!v) return nullptr;
        wait_copies();
        if (v->slot < 0) drop(v); else unsave(*v);
    }
    return Units(new HostBlock{host_, std::move(out)});
}
bool Sessions::keep(Conv& c, int pos, Host how) {
    if (pos <= 0 || !c.holds(pos)) return false;
    for (const Kept& k : c.kept) if (k.pos == pos) return true;
    Kept k{pos, host_take(Engine::win_units(), &c, how)};
    // free host memory is short: the last prompt's end and the reply's end are worth more than the newest message's begin
    if (!k.b && how == SPARE_ONLY) for (size_t i = 0; i < c.kept.size(); i++) {
        Kept& h = c.kept[i];
        if (h.pos != c.head || h.pos == c.system || h.pos == c.start || h.b.use_count() > 1) continue;
        wait_copies(), k.b = std::move(h.b), c.kept.erase(c.kept.begin() + i);
        break;
    }
    if (!k.b) return false;
    e_.save_window(c.slot, pos, k.b->units), copies_++, c.saving = std::min(c.saving, pos);
    c.kept.insert(std::upper_bound(c.kept.begin(), c.kept.end(), pos, [](int p, const Kept& x) { return p < x.pos; }), std::move(k));
    // five points: the system message, the newest message's begin, where the last prompt went on (the reply before it: a side request behind that one may
    // have become this conversation, and the client's next turn parts from it there), the last prompt, the last reply
    for (size_t i = 0; i < c.kept.size() && c.kept.size() > 4;) {
        const int at = c.kept[i].pos;
        if (at == c.system || at == c.head || at == c.start || at == c.turn() || at == c.done || at == pos) i++; else c.kept.erase(c.kept.begin() + i);
    }
    return true;
}
int Sessions::save_pages(Conv& c, int most, Host how) {
    int made = 0;
    for (int i = 0; c.slot >= 0 && i * PAGE < c.done && made < most; i++) {
        const int n = std::min(PAGE, c.done - i * PAGE);
        PageCopy& p = c.pages[i];
        if (p.n >= n) continue;
        if (!p.b || p.b.use_count() > 1) {                    // (another conversation has other tokens behind the common ones)
            Units b = host_take(Engine::PAGE_UNITS, &c, how);
            if (!b) { if (!p.b) c.pages.erase(i); break; }
            p.b = std::move(b);
        }
        e_.save_page(c.slot, i, p.b->units.data()), copies_++, made++;
        p.n = n;
    }
    return made;
}
bool Sessions::save_some(int pages) {
    for (const auto& p : convs_) {
        Conv& c = *p;
        if (c.busy || c.slot < 0) continue;
        int made = save_pages(c, pages, SPARE_ONLY);
        if (made < pages && (c.kept.empty() || c.kept.back().pos < c.done)) { const size_t had = copies_; keep(c, c.done, SPARE_ONLY), made += copies_ > (long long)had; }
        if (made) return true;
    }
    return false;
}
void Sessions::squeeze(size_t limit, size_t bytes) {
    host_.set_limit(limit);
    size_t back = bytes ? host_.shrink() : 0;
    while (back < bytes) {
        // copies of conversations that are on the card first (nothing is lost yet), then conversations that are nowhere else, the oldest ones
        Conv* v = nullptr;
        for (const auto& p : convs_) if (!p->busy && (!p->kept.empty() || !p->pages.empty()) && (!v || (p->slot >= 0) > (v->slot >= 0) || ((p->slot >= 0) == (v->slot >= 0) && sooner(*p, *v)))) v = p.get();
        if (!v) return;
        wait_copies();
        if (v->slot < 0) drop(v); else unsave(*v);
        back += host_.shrink();
    }
}

double Sessions::share_memory() {
    const int n = e_.memory_short();
    if (!n) return e_.memory_take();
    collect();                                                // pages move: no pass may read them
    e_.images_pages_back();                                   // the tower's block cannot move; at work it keeps it until this pass is through
    if (e_.images_pages()) e_.images_rest();
    const int spare = spared();
    make_room(n + spare, nullptr);                            // idle conversations to host memory; what is in use stays
    return -e_.memory_give(spare);
}

bool Sessions::stow(Conv& c) {
    if (!keep(c, c.done)) return false;
    save_pages(c, 1 << 30, EVICT);
    int have = 0;
    for (const auto& p : c.pages) have += p.second.n;
    if (have < c.done) return false;
    give_up(c);
    return true;
}
// The disk cache (QE_DISK_CACHE): the host archive on files, q27-shaped. Header: magic, the K/V-format signature, the
// conversation's ids and kept points, then the pages and windows themselves, one unit at a time. A file whose signature
// differs (another GLIMMER_KV, another window size) is refused, as q27 refuses another fingerprint. Write-on-evict:
// save_some already keeps the host copies current, so the file is written only when a complete copy leaves host memory
// (drop) or at a persist (spill), never after every page: one write per residency, not one per turn.
namespace {
constexpr char kDiskMagic[8] = {'G', 'L', 'I', 'M', '0', '0', '0', '1'};
uint64_t disk_fnv(const std::vector<int>& ids) { uint64_t h = 1469598103934665603ull; for (int t : ids) h ^= (uint64_t)(uint32_t)t, h *= 1099511628211ull; return h; }
template <class T> bool disk_get(std::ifstream& f, T& v) { return (bool)(f.read(reinterpret_cast<char*>(&v), sizeof v)); }
template <class T> bool disk_put(FILE* f, T v) { return fwrite(reinterpret_cast<const char*>(&v), sizeof v, 1, f) == 1; }
bool disk_units(FILE* f, const std::vector<char*>& u) { for (char* p : u) if (fwrite(p, 1, Engine::UNIT_AT, f) != Engine::UNIT_AT) return false; return true; }
bool disk_units(std::ifstream& f, const std::vector<char*>& u) { for (char* p : u) if (!f.read(p, Engine::UNIT_AT)) return false; return true; }
bool disk_sync(FILE* f) {
    if (fflush(f) != 0) return false;
#ifndef _WIN32
    return fdatasync(fileno(f)) == 0;
#else
    return true;
#endif
}
}  // namespace
void Sessions::disk_prune_generations(const std::filesystem::path& keep, const std::string& hash) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(disk_dir_, ec)) {
        if (!e.is_regular_file(ec) || e.path().extension() != ".bin" || e.path() == keep) continue;
        if (disk_loaded_.count(e.path())) continue;   // a file backing a live restored conversation is not prunable
        const std::string stem = e.path().stem().string();
        const size_t cut = stem.rfind('_');
        if (cut != std::string::npos && stem.compare(0, cut, hash) == 0) std::filesystem::remove(e.path(), ec);
    }
}
bool Sessions::disk_write(Conv& c) {
    wait_copies();
    if (disk_dir_.empty() || !c.done) return false;
    bool complete = false;
    for (const Kept& k : c.kept) if (k.pos == c.done) complete = true;
    if (!complete) return false;
    for (int i = 0; i * PAGE < c.done; i++) { const auto q = c.pages.find(i); if (q == c.pages.end() || q->second.n < std::min(PAGE, c.done - i * PAGE)) return false; }
    const uint64_t hash = disk_fnv(c.ids);
    const std::string hash_s = std::to_string(hash);
    std::filesystem::path path = std::filesystem::path(disk_dir_) / (hash_s + "_" + std::to_string(c.done) + ".bin");
    if (disk_written_.count({hash, c.done})) {
        for (const auto& loaded : disk_loaded_) {   // restored from a file whose stem generation != done: that file already backs this conv, do not rewrite a second one
            const std::string stem = loaded.stem().string();
            const size_t cut = stem.rfind('_');
            if (cut != std::string::npos && stem.compare(0, cut, hash_s) == 0 && std::filesystem::exists(loaded)) { disk_prune_generations(loaded, hash_s); return true; }
        }
        if (std::filesystem::exists(path)) { disk_prune_generations(path, hash_s); return true; }
    }
    const std::filesystem::path tmp = path.string() + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(kDiskMagic, 1, 8, f) == 8 && disk_put(f, (uint32_t)disk_fp_.size()) && fwrite(disk_fp_.data(), 1, disk_fp_.size(), f) == disk_fp_.size()
        && disk_put(f, c.done) && disk_put(f, (int)c.ids.size()) && disk_put(f, c.prompt) && disk_put(f, c.system) && disk_put(f, c.head) && disk_put(f, c.start)
        && disk_put(f, c.born) && disk_put(f, c.line) && disk_put(f, c.used)
        && disk_put(f, c.steer.vec) && disk_put(f, c.steer.mode) && disk_put(f, c.steer.lo) && disk_put(f, c.steer.hi) && disk_put(f, c.steer.scale)
        && fwrite(reinterpret_cast<const char*>(c.ids.data()), sizeof(int), c.ids.size(), f) == c.ids.size()
        && disk_put(f, (uint32_t)c.pages.size());
    for (const auto& [i, p] : c.pages) ok &= disk_put(f, i) && disk_put(f, std::min(PAGE, c.done - i * PAGE)) && disk_units(f, p.b->units);
    ok &= disk_put(f, (uint32_t)c.kept.size());
    for (const Kept& k : c.kept) ok &= disk_put(f, k.pos) && disk_units(f, k.b->units);
    const bool synced = ok && disk_sync(f);
    const bool closed = fclose(f) == 0;
    if (!synced || !closed) { std::error_code ec; std::filesystem::remove(tmp, ec); return false; }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return false; }
#ifndef _WIN32
    if (int dfd = open(disk_dir_.c_str(), O_RDONLY | O_DIRECTORY); dfd >= 0) {
        const int rc = fdatasync(dfd);
        close(dfd);
        if (rc != 0) fprintf(stderr, "[glimmer] disk cache: dir fsync failed (%d), the rename may not survive a crash\n", rc);
    } else fprintf(stderr, "[glimmer] disk cache: dir open failed for fsync\n");
#endif
    disk_written_.insert({hash, c.done});
    disk_prune_generations(path, hash_s);
    disk_room(path);
    return true;
}
int Sessions::spill() {
    wait_copies();
    int written = 0;
    for (const auto& p : convs_) written += disk_write(*p) ? 1 : 0;
    return written;
}
void Sessions::disk_info(size_t& n, size_t& bytes) const {
    n = bytes = 0;
    if (disk_dir_.empty()) return;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(disk_dir_, ec))
        if (e.is_regular_file(ec) && e.path().extension() == ".bin") n++, bytes += (size_t)e.file_size(ec);
}
void Sessions::disk_room(const std::filesystem::path& keep) {
    std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> files;
    size_t total = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(disk_dir_, ec))
        if (e.is_regular_file(ec) && e.path().extension() == ".bin") files.push_back({e.path(), e.last_write_time(ec)}), total += (size_t)e.file_size(ec);
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    for (const auto& file : files) {
        const auto& p = file.first;
        if (total <= disk_budget_) break;
        if (p == keep) continue;
        std::error_code ec2;
        const size_t sz = (size_t)std::filesystem::file_size(p, ec2);
        if (std::filesystem::remove(p, ec2) && !ec2) total -= sz;
    }
}
void Sessions::disk_restore() {
    struct Entry { std::filesystem::path p; std::filesystem::file_time_type t; };
    std::vector<Entry> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(disk_dir_, ec))
        if (e.is_regular_file(ec) && e.path().extension() == ".bin") files.push_back({e.path(), e.last_write_time(ec)});
    std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) { return a.t < b.t; });
    int swept = 0;
    for (const auto& e : std::filesystem::directory_iterator(disk_dir_, ec))
        if (e.is_regular_file(ec) && e.path().extension() == ".tmp") {
            if (std::filesystem::remove(e.path(), ec)) swept++;
            else fprintf(stderr, "[glimmer] disk cache: stale temp kept, remove failed: %s\n", e.path().c_str());
        }
    if (swept) fprintf(stderr, "[glimmer] disk cache: swept %d stale temp file(s)\n", swept);
    // Validate headers FIRST so an invalid newest file can never win the generation contest and make a
    // valid older conversation get pruned unread (T008C). Invalid files are kept aside, never pruned.
    std::map<std::string, std::pair<int, std::filesystem::path>> best;   // hash prefix -> (done, path) among VALID files
    std::set<std::filesystem::path> superseded, keep, invalid;
    for (const auto& e : files) {
        std::ifstream vf(e.p, std::ios::binary);
        char mg[8]; uint32_t fl;
        bool ok = vf.read(mg, 8) && !memcmp(mg, kDiskMagic, 8) && disk_get(vf, fl) && fl <= 4096;
        std::string fp;
        if (ok) { fp.assign(fl, '\0'); ok = vf.read(&fp[0], fl) && fp == disk_fp_; }
        int done = 0, nids = 0, prompt = 0, system = 0, head = 0, start = 0; int64_t born = 0, line = 0, used = 0;
        if (ok) ok = disk_get(vf, done) && disk_get(vf, nids) && disk_get(vf, prompt) && disk_get(vf, system)
            && disk_get(vf, head) && disk_get(vf, start) && disk_get(vf, born) && disk_get(vf, line) && disk_get(vf, used)
            && done > 0 && nids > 0 && nids <= (1 << 20) && done <= nids;
        const std::string stem = e.p.stem().string();
        const size_t cut = stem.rfind('_');
        int sd = 0; char* end = nullptr;
        const long v = strtol(stem.c_str() + cut + 1, &end, 10);
        const bool sdok = (end != stem.c_str() + cut + 1 && *end == '\0' && v > 0);
        if (!ok || cut == std::string::npos || cut == 0 || cut + 1 >= stem.size() || !sdok) { invalid.insert(e.p); continue; }
        sd = (int)v;
        auto& slot = best[stem.substr(0, cut)];
        if (slot.second.empty()) slot = {sd, e.p};
        else if (sd > slot.first) { superseded.insert(slot.second); slot = {sd, e.p}; }
        else superseded.insert(e.p);
    }
    for (const auto& kv : best) keep.insert(kv.second.second);
    for (const auto& p : invalid) fprintf(stderr, "[glimmer] disk cache: invalid file kept aside: %s\n", p.c_str());
    int loaded = 0;
    for (const auto& e : files) {
        if (!keep.count(e.p)) continue;
        std::ifstream f(e.p, std::ios::binary);
        if (!f) continue;
        char mg[8]; uint32_t fl;
        if (!f.read(mg, 8) || memcmp(mg, kDiskMagic, 8) || !disk_get(f, fl) || fl > 4096) continue;
        std::string fp(fl, '\0');
        if (!f.read(&fp[0], fl) || fp != disk_fp_) continue;   // another build / quant / context: refuse the stale file
        int done, nids, prompt, system, head, start; int64_t born, line, used;
        if (!disk_get(f, done) || !disk_get(f, nids) || !disk_get(f, prompt) || !disk_get(f, system) || !disk_get(f, head) || !disk_get(f, start)
            || !disk_get(f, born) || !disk_get(f, line) || !disk_get(f, used) || done <= 0 || nids <= 0 || nids > (1 << 20) || done > nids) continue;
        SteerRow steer; if (!disk_get(f, steer.vec) || !disk_get(f, steer.mode) || !disk_get(f, steer.lo) || !disk_get(f, steer.hi) || !disk_get(f, steer.scale)) continue;
        std::vector<int> ids(nids);
        if (!f.read(reinterpret_cast<char*>(ids.data()), (size_t)nids * sizeof(int))) continue;
        uint32_t npages;
        if (!disk_get(f, npages) || npages != (uint32_t)((done + PAGE - 1) / PAGE)) continue;
        auto conv = std::make_unique<Conv>();
        conv->ids = std::move(ids), conv->done = done, conv->prompt = prompt, conv->system = system, conv->head = head, conv->start = start;
        conv->born = born, conv->line = line, conv->used = ++clock_, conv->steer = steer;
        bool ok = true;
        for (uint32_t i = 0; i < npages; i++) {
            int idx, n; if (!ok || !disk_get(f, idx) || !disk_get(f, n) || idx != (int)i || n < std::min(PAGE, done - (int)i * PAGE)) { ok = false; break; }
            std::vector<char*> u; if (!host_.take(Engine::PAGE_UNITS, u, true)) { ok = false; break; }
            PageCopy pc{Units(new HostBlock{host_, std::move(u)}), std::min(PAGE, done - (int)i * PAGE)}; if (!disk_units(f, pc.b->units)) { ok = false; break; }
            conv->pages[i] = std::move(pc);
        }
        uint32_t nkept;
        if (!ok || !disk_get(f, nkept) || nkept > 16) continue;   // Units freed with conv
        for (uint32_t i = 0; i < nkept; i++) {
            int pos; if (!ok || !disk_get(f, pos) || pos <= 0 || pos > done) { ok = false; break; }
            std::vector<char*> u; if (!host_.take(Engine::win_units(), u, true)) { ok = false; break; }
            Kept k{pos, Units(new HostBlock{host_, std::move(u)})}; if (!disk_units(f, k.b->units)) { ok = false; break; }
            conv->kept.push_back(std::move(k));
        }
        if (!ok || conv->pages.size() != npages || conv->kept.empty() || conv->kept.back().pos != done) continue;
#ifndef _WIN32
        utimensat(AT_FDCWD, e.p.c_str(), nullptr, 0);
#endif
        disk_written_.insert({disk_fnv(conv->ids), done});
        disk_loaded_.insert(e.p);
        convs_.push_back(std::move(conv)), loaded++;
    }
    int pruned = 0;
    for (const auto& p : superseded) {
        if (std::filesystem::remove(p, ec)) pruned++;
        else fprintf(stderr, "[glimmer] disk cache: superseded file kept, remove failed: %s\n", p.c_str());
    }
    if (loaded || pruned) fprintf(stderr, "[glimmer] disk cache %s: %d conversations restored, %d superseded pruned\n", disk_dir_.c_str(), loaded, pruned);
}
bool Sessions::branch(const Match& m, Conv& c) {
    Conv& from = *m.c;
    const Conv* const before = source_;
    source_ = &from;
    bool ok;
    if (from.slot >= 0) ok = e_.fork(from.slot, c.slot, m.pos) && e_.grow(c.slot, m.pos);
    else {
        ok = e_.grow(c.slot, m.pos), counters[1]++;
        for (int i = 0; ok && i * PAGE < m.pos; i++) e_.load_page(c.slot, i, from.pages.at(i).b->units.data());
    }
    source_ = before;
    if (!ok) { e_.truncate(c.slot, 0), c.done = c.low = c.high = c.held = 0; return false; }
    if (m.k) e_.load_window(c.slot, m.pos, m.k->b->units), copies_++;
    else e_.copy_window(from.slot, c.slot, m.pos);
    c.done = c.high = m.pos, c.low = std::max(0, m.pos - WIN), c.held = (m.pos + PAGE - 1) / PAGE;
    if (from.slot < 0 && !from.busy && m.pos >= from.done) {  // the same conversation, back on the card: its host copies go with it
        c.pages = std::move(from.pages), c.kept = std::move(from.kept), c.line = from.line;
        from.pages.clear(), from.kept.clear();
        drop(&from);
        return true;
    }
    if (m.pos >= from.turn()) from.left |= !from.busy, c.line = from.line;
    for (const auto& p : from.pages) if ((p.first + 1) * PAGE <= m.pos && p.second.n == PAGE) c.pages[p.first] = p.second;
    // windows only up to where both have the same tokens: another system message of the same length ends at the same position with other K/V
    for (const Kept& k : from.kept) if (k.pos <= m.pos && (k.pos == m.pos || k.pos == c.system || k.pos == c.head)) c.kept.push_back(k);
    return true;
}
void Sessions::join(Conv& c) {
    const Match m = best(c.ids.data(), (int)c.ids.size(), c.steer, &c);
    if (m.pos < c.done + 64 || (m.c && !m.branch)) return;     // an idle conversation cannot match better than at begin()
    wait_copies(), unsave(c);                                 // what it shared with the conversation it began from
    e_.truncate(c.slot, 0), c.done = c.low = c.high = c.held = 0;
    if (branch(m, c)) reused_[c.slot] = c.start = m.pos;
}
// A client that never sends the reasoning back leaves a conversation behind with every turn, each with windows of its own in host memory
void Sessions::thin(const Conv& c) {
    for (;;) {
        Conv* v = nullptr;
        int n = 0;
        for (const auto& p : convs_) if (p->left && !p->busy && p->line == c.line && p.get() != source_) { n++; if (!v || p->used < v->used) v = p.get(); }
        if (n <= 3) return;
        drop(v);
    }
}
Conv* Sessions::ahead(const Conv& c) const {
    for (const auto& r : replies_) {
        if (!r || r->computed || r->c == &c || !same(r->c->steer, c.steer)) continue;
        Conv& o = *r->c;
        if (o.done < c.done || (o.done == c.done && o.born > c.born)) continue;   // a strict order: of two prompts one is ahead, never both
        const int l = common(o.ids, c.ids.data(), (int)std::min(o.ids.size(), c.ids.size()) - 1);
        if (l >= c.done + 256 && o.done < l) return &o;
    }
    return nullptr;
}

int Sessions::begin(const int* ids, int n, int system_end, const SteerRow& steer, const Sampling& s, int job, int least) {
    if (n < 1) return -1;
    collect();                                                // pages may move below: no pass may read them
    Match m;
    struct Guard { const Conv*& p; ~Guard() { p = nullptr; } } guard{source_};
    const int others = promised(nullptr);                     // free pages the prompts in flight are going to take
    int asked = 0;                                            // pages this start needs beside them
    const auto room = [&](int pages, const Conv* c) { asked = pages; return make_room(pages + others, c); };
    int slot = -1;
    Units window;                                             // of a prompt that takes a conversation's place at a kept point
    for (bool again = false;; again = true) {
        m = best(ids, n, steer), source_ = m.c;
        if (m.pos < least) return IMAGES_DUE;
        if (m.c && !m.branch) { if (room(needs(m.c, n), m.c)) break; return -1; }
        slot = free_slot(m);
        if (slot >= 0 && room(needs(nullptr, n) - (m.c && m.c->slot >= 0 ? m.pos / PAGE : 0), m.c)) break;
        if (again || !m.c || m.c->slot < 0 || m.c->busy) return -1;
        // the conversation it would branch from is itself in the way: to host memory with it, or (no room there) its place is taken
        const Units kept = m.k ? m.k->b : nullptr;            // (stow changes the list m.k points into)
        if (!stow(*m.c)) {
            if (!m.c->holds(m.pos)) window = kept;
            m = {m.c, m.c->holds(m.pos) || window ? m.pos : 0, false, nullptr};
            if (m.pos < least) return IMAGES_DUE;
            if (!room(needs(m.c, n), m.c)) return -1;
            break;
        }
    }
    Conv* c = m.c;
    if (m.c && !m.branch) {
        cut(*c, m.pos);
        if (window) e_.load_window(c->slot, m.pos, window->units), copies_++, c->high = m.pos, c->low = std::max(0, m.pos - WIN), wait_copies();   // perhaps its last owner: with it the units go, and every card copies on a stream of its own
    } else {
        convs_.push_back(std::make_unique<Conv>());
        c = convs_.back().get();
        c->slot = slot, c->steer = steer, c->born = c->line = ++clock_, slots_[slot] = c, counters[0]++;
        c->ids.assign(ids, ids + n), c->system = system_end > 0 && system_end < n ? system_end : 0, c->head = newest(c->ids, n);
        if (m.c && !branch(m, *c)) m.pos = 0;
        if (m.pos < least) { drop(c); return IMAGES_DUE; }
    }
    const int at = m.pos;
    c->ids.assign(ids, ids + n), c->same = std::min(c->same, at);
    if (!c->born) c->born = ++clock_;
    c->busy = true, c->left = false, c->used = ++clock_, c->system = system_end > 0 && system_end < n ? system_end : 0, c->prompt = n, c->start = at, c->head = newest(c->ids, n);
    const auto beside = [&](int pos) { return pos <= c->head && c->head - pos <= CLOSE_BY; };
    c->mark = c->head > at && !(c->system && beside(c->system)) && std::none_of(c->kept.begin(), c->kept.end(), [&](const Kept& k) { return beside(k.pos); });
    thin(*c);
    replies_[c->slot] = std::make_unique<Reply>();
    replies_[c->slot]->c = c, replies_[c->slot]->smp = s, replies_[c->slot]->io = io(c->slot), replies_[c->slot]->fresh = !least;
    io_[c->slot].fill(0);
    if (job) {
        Reply& r = *replies_[c->slot];
        for (int i = 0; i < n; i++) if (ids[i] >= IMG_TOKEN) { if (i && ids[i - 1] >= IMG_TOKEN) r.images.back().n++; else r.images.push_back({i, 1, -1}); }
        if (e_.images_hold(job)) r.job = job;                 // else it waits for a job that is gone: images_state says so
        else r.job = -1;
    }
    reused_[c->slot] = at;
    e_.images_got(std::max(1, asked));                        // it has its pages: the tower goes on, if it rested for this start
    return c->slot;
}

void Sessions::cut(Conv& c, int at) {
    wait_copies();
    for (auto i = c.pages.begin(); i != c.pages.end();) {
        i->second.n = std::min(i->second.n, at - i->first * PAGE);
        if (i->second.n <= 0) i = c.pages.erase(i); else ++i;
    }
    for (size_t i = 0; i < c.kept.size();) if (c.kept[i].pos > at) c.kept.erase(c.kept.begin() + i); else i++;
    if (at < c.done && c.slot >= 0) e_.truncate(c.slot, at), c.held = std::min(c.held, (at + PAGE - 1) / PAGE);
    if (!at) c.low = c.high = 0;
    c.done = std::min(c.done, at);
}

int Sessions::prefill_pos(int slot) const { return replies_.at(slot) ? replies_[slot]->c->done : -1; }
static double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool Sessions::image_rows(Reply& r, int& k) {
    if (!r.job || r.ready || k <= 0) return true;
    int next = -1;                                            // the first position that needs an image
    for (const ImageRun& i : r.images) if (i.pos + i.n > r.c->done) { next = std::max(i.pos, r.c->done); break; }
    if (next < 0) { r.ready = true; return true; }            // all of them lie in what was reused
    if (e_.images_state(r.job) == 1) {
        for (size_t i = 0; i < r.images.size(); i++) r.images[i].row = e_.image_row(r.job, (int)i);
        r.ready = true, r.waits = 0;
        return true;
    }
    k = std::min(k, next - r.c->done);
    if (k > 0) return true;
    if (!r.waits) r.waits = seconds();
    return false;
}
void Sessions::image_slice(bool nap) {
    constexpr int BLOCK = 180;                                // global pages: 392 MB, more than the largest image needs
    // the replies keep some pages to grow into. In a pool so full that a prompt's images get none for 5 s they lend those too: who needs one then waits for the pass (step)
    bool starved = false;
    for (const auto& r : replies_) if (r && r->waits > 0) r->starved |= seconds() - std::max(r->waits, made_at_) > 5., starved |= r->starved;   // (it stays so: else a video gets a pass or two every 5 s)
    const int leave = starved ? promised(nullptr) : spared();
    if (!e_.images_pages() && !e_.images_rests()) make_room(BLOCK + leave, nullptr);   // as far as possible: with less the batches are smaller
    if (e_.pages_free() < leave) e_.images_pages_back();      // the replies have grown into them: between two passes, a smaller block
    // what is free beside the block it has. If nothing comes of it, that block may be too small: back with it, unless it is at work
    const bool more = e_.images_work(std::clamp(e_.pages_free() - leave, 0, 2 * BLOCK));
    if (more && !e_.images_rests()) return;
    e_.images_pages_back();                                   // (a pass that runs keeps them)
    if (nap && !more) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
bool Sessions::image_work() {
    for (const auto& r : replies_) if (r && r->waits > 0) return true;   // (a prompt waits: its calls bring the slices)
    if (!e_.images_ahead()) {                                 // the last pass is through: what it worked in goes back. Images wait for their prompt
        if (e_.images_held()) e_.images_pages_back();
        return e_.images_held();
    }
    image_slice(false);                                       // (the server's loop waits by itself when it has nothing else to do)
    return true;
}
void Sessions::image_done(Reply& r) {
    if (r.job > 0) e_.images_release(r.job);
    r.job = 0;
}
void Sessions::keep_head(Conv& c) {                           // only into free host memory: no other conversation goes for it
    if (c.mark && c.done >= c.head) keep(c, c.head, SPARE_ONLY), c.mark = false;
}
bool Sessions::fits(Conv& c, int k) {
    // a longer prompt or reply: from head + BACK on the rings do not hold the window before the newest message; 256 positions earlier, so that no step waits for the copy
    if (whole_tiles(c.done + k) > c.head + BACK - 256) keep_head(c);
    if (whole_tiles(c.done + k) > c.saving + BACK) wait_copies();   // these rows, or a branch's tiles, would overwrite what a copy still reads
    const int pages = (c.done + k + PAGE - 1) / PAGE - (c.done + PAGE - 1) / PAGE + 2 + (c.done ? 0 : e_.pages_of_rings());
    if (e_.pages_free() < pages) make_room(pages, &c);        // if that fails, own() and grow() say what is missing
    if (!e_.own(c.slot, c.done) || !e_.grow(c.slot, c.done + k)) return false;
    c.held = std::max(c.held, (c.done + k + PAGE - 1) / PAGE);
    return true;
}
// The next tokens of a prompt as a run, or, while another prompt computes a beginning they share, tokens of that one. The rows need no
// logits but the last one's; a step that is a graph computes them all
bool Sessions::add_prompt(int slot, int most, std::vector<Run>& runs, std::vector<Part>& parts, int& rows) {
    Conv* c = reply(slot).c;
    if (reply(slot).fresh) {
        for (Conv* o; reply(c->slot).fresh && (o = ahead(*c));) c = o;
        if (reply(c->slot).fresh) join(*c);
    }
    for (const Part& p : parts) if (p.slot == c->slot) return true;   // its rows are in this step already
    int k = std::min((int)c->ids.size() - c->done, most);
    if (c->system > c->done && c->done + k > c->system + BACK) k = c->system + BACK - c->done;   // the window at the system message's end is still in the rings then
    if (c->mark && c->head > c->done && c->done + k > c->head + BACK) k = c->head + BACK - c->done;   // and the one at the newest message's begin (keep_head)
    if (k <= 0 || !image_rows(reply(c->slot), k)) return true;
    if (!fits(*c, k)) return false;
    const bool last = c->done + k == (int)c->ids.size();
    const int* ids = c->ids.data() + c->done;
    if (reply(c->slot).ready) {                               // images: rows in place of their contents
        std::vector<int> m(ids, ids + k);
        for (const ImageRun& i : reply(c->slot).images) for (int q = std::max(i.pos, c->done); q < std::min(i.pos + i.n, c->done + k); q++) m[q - c->done] = IMG_TOKEN + i.row + q - i.pos;
        mapped_.push_back(std::move(m)), ids = mapped_.back().data();
    }
    runs.push_back({c->slot, c->done, ids, k, last, c->steer}), parts.push_back({c->slot, k, rows, last});
    rows += k;
    return true;
}
void Sessions::parts_done(const std::vector<Part>& parts, bool all_wanted, std::vector<Block>& blocks) {
    int want = 0;
    for (const Part& p : parts) {
        Reply& r = reply(p.slot);
        Conv& c = *r.c;
        const int n = (int)c.ids.size();
        c.done += p.k, c.high = std::max(c.high, c.done), c.used = ++clock_, r.fresh = false;
        // the next step overwrites the logits and the drafter's rows: both are taken now. The token is chosen by first()
        if (p.last) e_.hold(p.slot, all_wanted ? p.row + p.k - 1 : want++), r.computed = true;
        // the drafter's context: the rows it will look at, those before the prompt's end and those of the windows kept at the system message's end and (keep_head) at the newest message's begin
        const int from = c.done - p.k;
        auto ctx = [&](int lo, int hi) { lo = std::max(lo, from), hi = std::min(hi, c.done); if (e_.can_draft() && lo < hi) blocks.push_back({p.slot, hi, -1, p.row + lo - from, hi - lo}); };
        int lo = 0, hi = 0;                                   // from the first one on; windows that overlap are one block
        const int head = c.mark ? c.head : 0;
        for (int at : {std::min(c.system, head), std::max(c.system, head), n}) if (at) {
            const int begin = at == n ? n - WIN - 2 : at - WIN;   // 2: Conv::turn()
            if (hi && begin > hi) ctx(lo, hi), hi = 0;
            lo = hi ? std::min(lo, begin) : begin, hi = at;
        }
        ctx(lo, hi);
    }
}
int Sessions::prefill_multi(const std::vector<int>& slots, int budget, std::vector<int>& done) {
    done.assign(slots.size(), 0);
    std::vector<Run> runs;
    std::vector<Part> parts;
    int rows = 0;
    mapped_.clear();
    budget = std::min(budget, e_.max_rows());
    for (size_t i = 0; i < slots.size(); i++)
        if (!reply(slots[i]).computed && rows < budget && !add_prompt(slots[i], budget - rows, runs, parts, rows)) {
            const bool tower = e_.images_pages();
            if (tower) e_.images_finish();                    // (as in step)
            if (!tower || !add_prompt(slots[i], budget - rows, runs, parts, rows)) done[i] = -1;
        }
    if (!runs.empty()) {
        const bool all = rows <= GRAPH_ROWS;
        if (all) for (Run& u : runs) u.want = u.n;
        e_.forward(runs);
        std::vector<Block> ctx;
        parts_done(parts, all, ctx);
        if (!ctx.empty()) e_.context(ctx);
        for (const Part& p : parts) keep_system(p);
        // beside replies the call lasts as long as the chunk: the server gives the replies time in proportion to it, and a chunk that seems to cost nothing
        // is followed by the next one after a single step
        if (std::any_of(replies_.begin(), replies_.end(), [](const auto& r) { return r && r->first >= 0; })) e_.sync();
    }
    for (size_t i = 0; i < slots.size(); i++) if (reply(slots[i]).computed) done[i] = 1;
    bool waits = false;
    for (const auto& r : replies_) waits |= r && r->waits > 0;
    if (waits) {
        image_slice();
        if (const long m = e_.images_made(); m != made_) made_ = m, made_at_ = seconds();   // a long video is hundreds of images: as long as they come, nobody gives up
    }
    for (size_t i = 0; i < slots.size(); i++) {               // why a prompt ends here: for qe_slot_fault
        Reply& r = reply(slots[i]);
        if (done[i] == -1) r.fault = "KV pool full: no room for this prompt next to the running sequences";
        if (done[i] || !(r.waits > 0)) continue;
        const bool failed = e_.images_state(r.job) < 0;
        const double now = seconds(), idle = now - std::max(r.waits, made_at_);
        if (failed || idle > image_wait || now - r.waits > image_most)
            done[i] = -3, r.fault = failed ? "the images could not be computed" : idle > image_wait ? "no memory for the images on the card within 180 s" : "the images were not ready within 30 minutes";
    }
    return rows;
}
int Sessions::prefill(int slot, int budget) {
    std::vector<int> d{reply(slot).computed};
    while (!d[0] && budget > 0) {
        const int k = prefill_multi({slot}, budget, d);
        if (!k) break;
        budget -= k;
    }
    return d[0];
}
void Sessions::keep_system(const Part& p) {                   // behind the drafter's rows: its rings belong to the window
    Conv& c = *reply(p.slot).c;
    if (c.system && c.done >= c.system && c.done - p.k < c.system) keep(c, c.system);
}
SampleRow Sessions::row_of(const Reply& r, int slot, int pos, int before) const {
    SampleRow o{};
    o.it = r.smp.temperature > 0.f ? 1.f / r.smp.temperature : 0.f, o.top_p = r.smp.top_p, o.min_p = r.smp.min_p, o.top_k = r.smp.top_k;
    o.key = noise_key(r.smp.seed, pos), o.before = before;
    o.mask = r.constrained ? slot * 8 + std::min(before, 7) : -1;
    if (r.bias) o.bias = e_.bias_table(slot);
    if (r.presence != 0.f || r.frequency != 0.f) o.count = e_.count_table(slot), o.presence = r.presence, o.frequency = r.frequency;
    for (int b : r.ban) if (o.bans < 7) o.ban[o.bans++] = b;
    return o;
}
int Sessions::first(int slot) {
    Reply& r = reply(slot);
    Conv& c = *r.c;
    if (r.first >= 0) return r.first;
    if (!r.computed) throw std::runtime_error("first: the prompt is not computed");
    const int n = c.done;
    if (r.capture) r.captured.resize(VOCAB), e_.held_logits(slot, r.captured.data());
    if (!r.force.empty()) r.first = r.force.front(), r.force.erase(r.force.begin());
    else r.first = e_.choose_held(slot, row_of(r, slot, n, 0));
    image_done(r);                                            // the choice has waited for the step
    if (r.first < 0) { r.fault = "non-finite values in the logits of the prompt's last token"; return -1; }
    c.ids.push_back(r.first), r.limit--;
    if (r.presence != 0.f || r.frequency != 0.f) e_.add_count(slot, &r.first, 1, false);
    if (e_.can_draft() && r.limit > 0 && !ends(r.first)) collect(), e_.draft({{slot, n, r.first, 0, 0}}), drafting_ = {slot}, look(r);
    keep(c, c.turn(), SPARE_ONLY);                            // the next turn may part from here (reasoning left out, a side request). Behind the drafts: nobody waits for it
    if (r.constrained || r.tell_drafts) collect();
    return r.first;
}
void Sessions::trim(int slot, int pos) {
    Conv& c = *reply(slot).c;
    if (pos < c.prompt || pos > (int)c.ids.size()) throw std::runtime_error("trim: not inside the reply");
    c.ids.resize(pos), c.same = std::min(c.same, pos), c.done = std::min(c.done, pos);        // rings and pages behind it are simply written again; no host copy reaches that far
}

void Sessions::collect() {
    if (drafting_.empty()) return;
    const Choices* q = e_.draft_wait();
    for (size_t i = 0; i < drafting_.size(); i++) if (drafting_[i] >= 0 && replies_[drafting_[i]]) {
        Reply& r = *replies_[drafting_[i]];
        r.said.assign(1, q[i]);
        if (r.constrained || r.tell_drafts) chain(r);
    }
    drafting_.clear();
}
// What would follow if the text went on as it did after the longest earlier occurrence of its end. Called while the card computes the drafts
void Sessions::look(Reply& r) {
    Conv& c = *r.c;
    r.copy.clear();
    if (r.no_lookup) return;
    if (c.same < c.seen.size()) c.seen.cut(c.same);           // the tokens behind `same` are others now
    c.seen.add(c.ids.data() + c.seen.size(), (int)c.ids.size() - c.seen.size()), c.same = (int)c.ids.size();
    const lkb::Hist::Match m = c.seen.find();
    if (m.j < 0) return;
    for (int i = m.j + 1; i < (int)c.ids.size() && (int)r.copy.size() < GRAPH_ROWS && c.ids[i] < VOCAB; i++) r.copy.push_back(c.ids[i]);
    if (r.copy.size() < 8) r.copy.clear();                    // the drafter's own places
}
static float heat(const Sampling& s) { return s.top_k == 1 ? 0.f : s.temperature; }   // of the drafts: one candidate (the server's greedy with penalties) has no noise to follow
void Sessions::chain(Reply& r) {                              // the most probable drafts, one behind the other, for callers that look at them
    r.drafts.clear();
    if (!r.said.empty()) {
        DraftTree t(r.said[0], heat(r.smp), r.smp.seed, r.c->done, DRAFTS, 1);
        while (t.next() > 0.f) t.take(), r.drafts.push_back(t.nodes.back().tok);
    }
    r.io[0] = std::min(7, (int)r.drafts.size());              // a step with masks has 8 rows
    std::copy_n(r.drafts.begin(), r.io[0], r.io + 1);
}
void Sessions::step(const std::vector<int>& slots, std::vector<std::vector<int>>& out) {
    out.assign(slots.size(), {});
    collect();
    const double t_plan = seconds();
    std::vector<Run> runs;
    std::vector<SampleRow> rows;
    mapped_.clear();
    std::vector<int> of;                                      // run -> index in slots
    // ---- the drafts: chains that are given, and trees that compete for the rows
    struct Take { std::vector<int> ids, parent; int deepest = 1, copies = 0, places = DRAFTS; };
    std::vector<Take> in(slots.size());
    std::vector<DraftTree> trees;
    std::vector<int> tree(slots.size(), -1);
    trees.reserve(slots.size());
    const int per = GRAPH_ROWS / std::max(1, (int)slots.size()), most = std::min(TREE_MOST, 1 + TREE_BRANCHES / std::max(1, (int)slots.size()));
    int used = 0;
    double depth = 0;                                         // history of the replies, thousands of tokens
    for (size_t i = 0; i < slots.size(); i++) {
        Reply& r = reply(slots[i]);
        const Conv& c = *r.c;
        const int room = std::max(0, std::min({r.limit, GRAPH_ROWS, context - 8 - (int)c.ids.size()}) - 1), given = std::min({room, DRAFTS, per - 1});
        std::vector<int>& d = in[i].ids;
        d = {c.ids.back()};
        if (r.constrained) d.insert(d.end(), r.io + 17, r.io + 17 + std::clamp(r.io[16], 0, std::min(given, 7)));
        else if (!r.force.empty()) d.insert(d.end(), r.force.begin(), r.force.begin() + std::min<size_t>(given, r.force.size() - 1));   // the step ends with the last forced token: the server counts them
        else if (!r.said.empty() && room) {
            // one chain where rows count on those before them (penalties, a caller that reads their logits), and where the rows' key segments change
            const bool alike = seg_tiles(true, c.done) == seg_tiles(true, c.done + room), near = alike || seg_tiles(true, c.done) == seg_tiles(true, c.done + DRAFTS);
            const bool one = r.presence != 0.f || r.frequency != 0.f || r.capture || !near;
            in[i].places = r.said[0].places, tree[i] = (int)trees.size(), trees.emplace_back(r.said[0], heat(r.smp), r.smp.seed, c.done, alike || one ? room : std::min(room, DRAFTS), one ? 1 : most, r.copy.data(), (int)r.copy.size());
        }
        used += (int)d.size(), depth += c.done / 1000. / slots.size();
    }
    std::vector<DraftTree*> all;
    for (DraftTree& t : trees) all.push_back(&t);
    Planned planned;
    const bool tg = together.uses(e_.cards(), (int)slots.size(), depth);
    if (tg) {                                                 // every conversation with its own history (drafter_tree.h)
        std::vector<TreeOf> each;
        for (size_t i = 0; i < slots.size(); i++) each.push_back({tree[i] >= 0 ? &trees[tree[i]] : nullptr, reply(slots[i]).c->done / 1000., (int)in[i].ids.size()});
        const StepPrice& table = step_table(e_.cards(), together.old, (int)slots.size());
        if (together.learn) learned_.start(table);
        planned = grow_together(each, GRAPH_ROWS, rate_.at((int)slots.size()), together.learn ? learned_.price(table) : table, together, together.learn ? learned_.nudge() : 0);
    } else grow_trees(all, used, GRAPH_ROWS, (int)slots.size(), depth, step_table(e_.cards(), together.old, (int)slots.size()));
    for (size_t i = 0; i < slots.size(); i++) {
        Reply& r = reply(slots[i]);
        Conv& c = *r.c;
        Take& d = in[i];
        if (tree[i] >= 0) trees[tree[i]].rows(c.ids.back(), d.ids, d.parent, d.deepest); else d.deepest = (int)d.ids.size();
        bool room = fits(c, d.deepest);
        if (!room && d.deepest > 1) d.ids.resize(1), d.parent.clear(), d.deepest = 1, room = fits(c, 1);   // no page for the drafts: the text goes on without them
        if (!room && e_.images_pages()) e_.images_finish(), room = fits(c, 1);   // the image tower works in the pages that are left: the step waits for its pass, the reply does not end
        if (!room) {
            r.fault = "KV pool full: the reply ends here, no idle conversation is left to give up its memory";
            continue;
        }
        const int n = (int)d.ids.size();
        bool forks = false;
        std::vector<int> at(n, 0);                            // place of a row behind the last token
        for (int j = 1; j < n; j++) { const int q = d.parent.empty() ? j - 1 : d.parent[j]; at[j] = at[q] + 1, forks |= q != j - 1, d.copies += at[j] > d.places; }
        if (!forks) d.parent.clear();
        runs.push_back({c.slot, c.done, d.ids.data(), n, n, c.steer, forks ? d.parent.data() : nullptr}), of.push_back((int)i);
        for (int j = 0; j < n; j++) rows.push_back(row_of(r, c.slot, c.done + at[j] + 1, forks ? 0 : j));
    }
    // rows that are left go to the prompts in flight: 0.13 ms each here, 0.28 in a chunk of their own
    const size_t replies = runs.size();
    used = (int)rows.size();
    std::vector<Part> parts;
    if (replies) {
        std::vector<Reply*> wait;
        for (const auto& r : replies_) if (r && !r->computed) wait.push_back(r.get());
        auto left = [](const Reply* r) { return r->c->ids.size() - r->c->done; };
        std::sort(wait.begin(), wait.end(), [&](const Reply* a, const Reply* b) { return left(a) < left(b); });
        for (Reply* r : wait) {
            if (used >= GRAPH_ROWS) break;
            const size_t had = runs.size();
            add_prompt(r->c->slot, GRAPH_ROWS - used, runs, parts, used);   // no pages: its own call will say so
            if (runs.size() > had) runs.back().want = runs.back().n;
        }
    }
    if (runs.empty()) return;
    const double t_step = seconds();
    e_.forward(runs);
    host_s[0] += t_step - t_plan, host_s[2] += 1;
    runs.resize(replies);
    std::vector<Block> ctx;
    parts_done(parts, true, ctx);
    int at = 0;
    for (const Run& u : runs) {
        Reply& r = reply(u.slot);
        if (r.capture) { const float* z = e_.logits(at, u.n); r.captured.assign(z, z + (size_t)u.n * VOCAB); }
        at += u.n;
    }
    const std::vector<int> ch = e_.choose(rows);
    const double t_tail = seconds();
    // the step's price by rows follows what it took; steps with prompt rows or given drafts teach nothing (other rows than the planner counted)
    if (tg && together.learn && parts.empty() && !e_.images_pages() && !e_.images_busy() && planned.rows == (int)rows.size()) learned_.teach(planned.rows, (t_tail - t_step) * 1e3 - planned.history_ms);
    std::vector<Block> blocks;
    std::vector<std::vector<int>> paths(runs.size());         // rows whose tokens the text takes
    std::vector<int> ended;                                   // the last ones of the trees
    bool told = false;
    at = 0;
    for (size_t j = 0; j < runs.size(); j++, at += runs[j - 1].n) {
        const Run& u = runs[j];
        Reply& r = reply(u.slot);
        Conv& c = *r.c;
        std::vector<int> t;
        bool branch = false;                                  // the text has left the tree's first chain
        const size_t f = std::min<size_t>(r.force.size(), u.n);
        for (int row = 0; row >= 0;) {
            const bool forced = t.size() < f;
            const int x = forced ? r.force[t.size()] : ch[at + row];
            if (x < 0) { r.fault = "non-finite values in the logits"; break; }
            t.push_back(x), paths[j].push_back(at + row);
            if (!forced && (x == r.cut_after || ends(x))) break;   // tokens behind the end would only spoil the kept end of the reply
            const int before = row;                           // the draft behind it that says this token
            row = -1;
            for (int i = before + 1; i < u.n && row < 0; i++) if ((u.parent ? u.parent[i] : i - 1) == before && u.ids[i] == x) row = i;
            branch |= row > before + 1;
        }
        // an accepted branch comes back as whole tiles: the keys behind its last row, in the same tile, are anybody's
        c.high = std::max({c.high, c.done + in[of[j]].deepest, branch ? whole_tiles(c.done + (int)t.size()) : 0});
        if (t.empty()) continue;
        if (u.parent) ended.push_back(paths[j].back());
        const int a = (int)t.size();
        r.force.erase(r.force.begin(), r.force.begin() + std::min<size_t>(f, a));
        c.ids.insert(c.ids.end(), t.begin(), t.end()), c.done += a, c.used = ++clock_;
        if (r.presence != 0.f || r.frequency != 0.f) e_.add_count(u.slot, t.data(), a, false);
        int same = 0;
        while (same < std::min(a, (int)r.copy.size()) && t[same] == r.copy[same]) same++;
        const bool all = same && (same == a || (same == (int)r.copy.size() && a == same + 1));   // the step's last token may lie behind the copy's end
        r.left |= !all && r.run + same >= 32, r.run = all ? r.run + a : 0, r.copying = r.run >= GRAPH_ROWS && !r.left;
        const int copies = in[of[j]].copies, found = std::max(0, a - 1 - in[of[j]].places);   // copies: behind the drafter's places
        r.limit -= a, r.steps++, r.drafted += u.n - 1 - copies, r.accepted += a - 1 - found, r.looked += copies, r.found += found, r.drafts.clear(), r.said.clear();
        out[of[j]] = std::move(t);
        if (e_.can_draft() && r.limit > 0 && !ends(c.ids.back())) {
            // a text that recites (reasoning does, with the prompt) goes on nearly always: the drafter gets its context rows only, and is back behind the very
            // step in which the text leaves the copy. A wrong guess costs six times what a right one saves; in an edit one in seven is wrong, and in other texts a
            // short copy ends at once. Beside other replies the pass is made anyway
            bool alone = r.copying && runs.size() == 1 && !r.constrained && !r.tell_drafts;
            if (alone) look(r), alone = (int)r.copy.size() > DRAFTS;
            (alone ? ctx : blocks).push_back({u.slot, c.done, alone ? -1 : c.ids.back(), 0, a, paths[j].data()});
            if (alone) r.said.assign(1, Choices{}), r.said[0].places = 0; else drafting_.push_back(u.slot);
        } else if (e_.can_draft()) ctx.push_back({u.slot, c.done, -1, 0, a, paths[j].data()});   // the reply ends here: the drafts of the next turn look at these rows too
        told |= r.constrained || r.tell_drafts;
    }
    const double t_walk = seconds();
    if (!ended.empty()) e_.accept(ended);
    host_s[3] += t_walk - t_tail, host_s[4] += seconds() - t_walk;
    blocks.insert(blocks.end(), ctx.begin(), ctx.end());      // behind the replies' blocks: the drafts keep their order
    if (!blocks.empty()) e_.draft(blocks);
    host_s[1] += seconds() - t_tail;
    for (int i : drafting_) if (i >= 0) look(reply(i));
    for (const Part& p : parts) keep_system(p);
    if (told) collect();                                      // the caller plans the next step with them
}

void Sessions::release(int slot) {
    Reply& r = reply(slot);
    Conv& c = *r.c;
    c.busy = c.left = false, c.used = ++clock_;
    if ((int)c.ids.size() > c.done) c.ids.resize(c.done), c.same = std::min(c.same, c.done);     // the last token, or the rest of a dropped prompt, was never computed
    c.prompt = std::min(c.prompt, c.done);
    if (r.job > 0) e_.sync(), image_done(r);                  // dropped before its first token: a step may still read the rows
    for (int& d : drafting_) if (d == slot) d = -1;           // its drafts are for nobody (the slot may start another reply before they are read)
    replies_[slot].reset();
    if (!c.done) { drop(&c); return; }
    // copies behind the reply, into host memory that is free: when the slot is needed for another conversation, nothing is left to copy
    keep(c, c.done, SPARE_ONLY), save_pages(c, 1 << 30, SPARE_ONLY);
}
void Sessions::forget() {
    for (size_t i = 0; i < convs_.size();) if (!convs_[i]->busy) drop(convs_[i].get()); else i++;
}
bool Sessions::room_for(int n) const {
    int have = e_.pages_free() + e_.images_pages(), slot = 0;
    for (const Conv* c : slots_) {
        if (!c || !c->busy) slot = 1;
        if (c && !c->busy) have += (c->done + PAGE - 1) / PAGE + e_.pages_of_rings();   // shared pages count twice: an upper bound
    }
    return slot && have >= needs(nullptr, n) + promised(nullptr);
}

}  // namespace gl
