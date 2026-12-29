// Images: the tower (vision.h) computes between the steps, in memory it borrows. Included by engine.cu.
// A card with a K/V pool lends free pages of it. The pool's pages lie anywhere, the tower needs one stretch: the pages in use there move elsewhere in the
// pool first (copies inside the card). The stretch stays with the tower until the pool runs short or the tower rests. Card 1 of three has no pool: there
// the tower gets the end of the memory of the copies of old keys (kv_fronts.cuh), in new chunks as far as that card's margin allows, else in place of copies.
// Images are computed on card 0 alone; the pairs of a video are dealt whole over all of these cards. Every card reads the rows from host memory.
// Nothing stays on a card: the weights cross for every pass, the blocks go back when the tower has no more work (Sessions::image_work). A pass that runs keeps
// its blocks; whoever needs that memory meanwhile (a prompt's start, the memory guard) lets the tower rest: it begins no new pass and gives them back behind this one.
#pragma once
#include "vision.h"

namespace gl {

static_assert(glv::HID == HID && glv::SLAB == IMG_SLAB && glv::SEGS > 0, "the tower's rows are the embedding's");
constexpr int IMG_SLICE_US = 15000;                           // work of the tower per call: what a step of the replies waits for it
constexpr size_t IMG_COPIES_MOST = (size_t)360 * PAGE_B;      // most of card 1's memory for a pass: what a card with a pool lends at most (capi_srv.cpp, image_slice)
constexpr int IMG_SHUT = 50;                                  // calls for which a card that had no block after all is left out of the plans

char* Engine::Impl::borrow(Card& k, size_t bytes, uint32_t& first, uint32_t& pages) {
    const uint32_t n = (uint32_t)((bytes + PAGE_B - 1) / PAGE_B);
    uint32_t used = 0;
    if (k.pool.free_pages() < n) return nullptr;
    const uint32_t at = k.pool.stretch(n, used);
    if (at == KvPool::NONE) return nullptr;
    if (used && !clear(k, at, n)) return nullptr;
    k.pool.take_stretch(at, n);
    first = at, pages = n;
    return k.att.pool + at * PAGE_B;                         // the tower's kernels go behind the copies, on the same stream
}

// ---- card 1 of three. Whole chunks; the copies that lie there are lost (a prompt that wants them sends them again)
static size_t fresh_chunks(const qe_vmm::Range& vm, double keep) {   // bytes that could be mapped now and leave the card's margin free
    size_t f = 0, t = 0;
    if (qe_mem_info(&f, &t) != cudaSuccess || (double)f <= keep) return 0;
    const double room = std::min((double)f - keep, commit_left() - COMMIT_LEAST);   // (Windows: the commit left too; the tower's own buffers are in the margin of the start)
    if (room <= 0) return 0;
    return std::min((size_t)(room / vm.chunk) * vm.chunk, vm.total - vm.mapped_bytes());
}
size_t Engine::Impl::copies_room() {
    if (!front.can || front.pause) return tower.copies_bytes;   // (pause: another program took memory of this card a moment ago)
    on(cards[1]);                                            // (a block that the tower has there lies in what is mapped: a larger one takes its place)
    return std::min(IMG_COPIES_MOST, front.vm.mapped_bytes() + fresh_chunks(front.vm, cards[1].keep)) / front.vm.chunk * front.vm.chunk;
}
char* Engine::Impl::borrow_copies(size_t bytes) {
    Card& k = cards[1];
    on(k);
    const size_t ch = front.vm.chunk, want = (bytes + ch - 1) / ch * ch, had = front.vm.mapped_bytes(), fresh = std::min(want, fresh_chunks(front.vm, k.keep));
    if (had + fresh < want) return nullptr;
    sync_copies(), on(k);                                    // nobody writes or reads a copy; the new chunks are zeroed on the stream of the tower's kernels
    if (fresh) front.vm.map_upto(had + fresh, k.s, nullptr, p2p);
    const size_t now = front.vm.mapped_bytes(), keep = now < want ? 0 : now - want;
    if (now < want) {                                        // the card had no memory after all
        front.vm.release_above(had);
        return nullptr;
    }
    if (keep < had) front.copies.resize((uint32_t)(keep / PAGE_B));
    tower.copies_bytes = want, tower.copies_had = had;
    return front.vm.base + keep;
}
void Engine::Impl::return_copies() {
    Card& k = cards[1];
    on(k);
    GL_CK(cudaStreamSynchronize(k.s)), joined(k.s);          // the tower's last kernels
    front.vm.release_above(std::min(tower.copies_had, front.vm.mapped_bytes()));   // what was mapped for it
    front.copies.resize((uint32_t)(front.vm.mapped_bytes() / PAGE_B));
    tower.copies_bytes = 0;
}
// The block of tower card i goes back; false: it has none there, or works in it
bool Engine::Impl::tower_back(int i) {
    Tower& t = tower;
    Card& k = cards[t.rank[i]];
    if (!(k.nkv ? t.pages[i] != 0 : t.copies_bytes != 0) || !t.v->take_work(i)) return false;   // the tower's last kernels may still be queued on the step stream: whatever uses the pages next goes behind them
    if (k.nkv) { for (uint32_t j = 0; j < t.pages[i]; j++) k.pool.drop(t.first[i] + j); t.pages[i] = 0; }
    else return_copies();
    return true;
}

void Engine::displace() {
    const uint32_t n = p->c.pool.free_pages();
    uint32_t first = 0, pages = 0;
    char* b = p->borrow(p->c, n * PAGE_B, first, pages);
    if (!b) throw std::runtime_error("displace: no free page");
    GL_CK(cudaMemsetAsync(b, 0xff, n * PAGE_B, p->c.s));
    for (uint32_t i = 0; i < n; i++) p->c.pool.drop(first + i);
}

bool Engine::images_init(int max_tokens) {
    Tower& t = p->tower;
    if (t.v) return true;
    if (!glv::Vision::present(p->cfg.model)) return false;
    glv::Options o;
    o.max_tokens = max_tokens > 0 ? max_tokens : glv::MAX_TOKENS, o.peer = false, o.cut_images = false;
    // GLIMMER_IMAGE_CACHE_GB: the cache of image rows, pinned host memory that grows with use; 2 GB (2^31 bytes). Windows default: a 32nd of the RAM, at most that
    // (16 GB of RAM: 0.5 GB, 4 slabs of 8,192 rows; images in use may still take more)
    const char* ce = getenv("GLIMMER_IMAGE_CACHE_GB");
#ifdef _WIN32
    const double cache = ce && *ce ? atof(ce) * 1e9 : std::min((double)o.cache_bytes, qe_hostmem::total() / 32.);
#else
    const double cache = ce && *ce ? atof(ce) * 1e9 : (double)o.cache_bytes;
#endif
    o.cache_bytes = (size_t)std::max(0., cache);
    t.max_tokens = o.max_tokens;
    // its cards: card 0 (images), then every other one that has memory to lend. QE_VISION_CARDS=1: card 0 alone, as up to build 4
    const char* e = getenv("QE_VISION_CARDS");
    const int most = e && atoi(e) > 0 ? atoi(e) : NG_MAX;
    std::vector<int> devs;
    for (int r = 0; r < p->ng && t.n < most; r++) {
        const Card& k = p->cards[r];
        if (r && !k.nkv && !(p->ng == 3 && r == 1 && p->front.can)) continue;
        t.rank[t.n++] = r, devs.push_back(k.dev);
    }
    t.v = std::make_unique<glv::Vision>(p->cfg.model, devs, o);
    for (int i = 0; i < t.n; i++) { p->on(p->cards[t.rank[i]]); for (cudaEvent_t& ev : t.slice[i]) GL_CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
    use();                                                   // (no v->read_ahead() here: the server asks for it while nobody asks for anything, images_read)
    if (t.n > 1) fprintf(stderr, "[glimmer] image tower: the pairs of a video on %d cards (QE_VISION_CARDS=1: on one), images on card %d\n", t.n, p->c.dev);
    return true;
}
bool Engine::images_read(bool quiet) { return !p->tower.v || p->tower.v->read_ahead(quiet); }
bool Engine::images_busy() const { return p->tower.v && p->tower.v->busy(); }
int Engine::image_tokens(int w, int h) const { return p->tower.v ? glv::Vision::tokens(w, h, p->tower.max_tokens) : 0; }
static std::vector<glv::Key> keys_of(int n, const unsigned long long* key) {
    std::vector<glv::Key> k;
    for (int i = 0; i < n; i++) k.push_back({key[2 * i], key[2 * i + 1]});
    return k;
}
int Engine::images_job(int n, const unsigned long long* key) { return !p->tower.v || n < 1 || !key ? glv::Vision::UNUSABLE : p->tower.v->submit_cached(keys_of(n, key), true); }
int Engine::images_submit(int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key) {
    if (!p->tower.v || n < 1) return glv::Vision::UNUSABLE;
    if (!rgb) return p->tower.v->submit_cached(keys_of(n, key));
    std::vector<glv::Image> v;
    for (int i = 0; i < n; i++) v.push_back({reinterpret_cast<const uint8_t*>(rgb[i]), w[i], h[i], key ? glv::Key{key[2 * i], key[2 * i + 1]} : glv::Key{}});
    return p->tower.v->submit(v);
}
int Engine::video_tokens(int w, int h) const { return p->tower.v ? glv::Vision::pair_tokens(w, h, p->tower.max_tokens) : 0; }
int Engine::video_submit(int n, const char* const* rgb, int w, int h, const unsigned long long* key) {
    if (!p->tower.v || n < 1 || !rgb || !key) return glv::Vision::UNUSABLE;
    std::vector<glv::Image> v;
    for (int i = 0; i < n; i++) v.push_back({reinterpret_cast<const uint8_t*>(rgb[2 * i]), w, h, {key[2 * i], key[2 * i + 1]}, reinterpret_cast<const uint8_t*>(rgb[2 * i + 1])});
    for (auto& i : v) if (!i.rgb2 || i.key == glv::Key{}) return glv::Vision::UNUSABLE;
    return p->tower.v->submit(v);
}
int Engine::image_count(int job, int i) const { return p->tower.v && i >= 0 && i < p->tower.v->images(job) ? p->tower.v->count(job, i) : -1; }
bool Engine::images_hold(int job) { return p->tower.v && p->tower.v->hold(job); }
void Engine::images_release(int job) { if (p->tower.v) p->tower.v->release(job); }
int Engine::images_state(int job) const {
    if (!p->tower.v || p->tower.v->images(job) < 0 || p->tower.v->failed(job)) return -1;
    return p->tower.v->done(job);
}
int Engine::image_row(int job, int i) const { return p->tower.v->row(job, i); }
long Engine::images_made() const { return p->tower.v ? p->tower.v->made() : 0; }
bool Engine::images_held() const { for (int i = 0; i < p->tower.n; i++) if (p->tower.pages[i]) return true; return p->tower.copies_bytes != 0; }
bool Engine::images_ahead() const { return p->tower.v && p->tower.v->ahead(); }
void Engine::images_rest(int pages) { p->tower.rest(pages); }
void Engine::images_got(int pages) { p->tower.got(pages); }
void Engine::images_finish() {
    if (!images_held()) return;
    cudaStream_t s[NG_MAX] = {};
    for (int i = 0; i < p->tower.n; i++) s[i] = p->cards[p->tower.rank[i]].s;
    try { p->tower.v->advance(s, 0); } catch (const std::exception&) {}   // all that is left of the pass (none: nothing). An error: its images have failed, its launches have ended (vision.cu, drop_run)
    use();
    while (images_held() && !images_pages_back()) {
        if (!p->tower.v->running()) return;                  // no pass, and nothing came back: a block that the tower no longer knows (its return broke off). No reason to wait
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
bool Engine::images_rests() const { return p->tower.rests(); }
int Engine::images_pages() const {                           // of the pool: the most on a card, in global pages
    int n = 0;
    for (int i = 0; i < p->tower.n; i++) if (const Card& k = p->cards[p->tower.rank[i]]; k.nkv) n = std::max(n, ((int)p->tower.pages[i] + k.nkv - 1) / k.nkv);
    return n;
}
bool Engine::images_pages_back() {
    bool any = false;
    for (int i = 0; i < p->tower.n; i++) any |= p->tower_back(i);
    if (any) use();
    return any;
}
bool Engine::images_work(int pages) {
    Tower& t = p->tower;
    if (!t.v || !t.v->busy()) return false;
    for (int i = 0; i < t.n; i++) {                           // at most two slices wait on the streams
        if (t.n > 1) p->on(p->cards[t.rank[i]]);
        if (cudaEventQuery(t.slice[i][t.at]) == cudaErrorNotReady) { use(); return false; }
    }
    size_t avail[NG_MAX] = {};
    for (int i = 0; i < t.n; i++) {
        const Card& k = p->cards[t.rank[i]];
        if (t.shut[i] > 0) t.shut[i]--;
        else avail[i] = k.nkv ? (size_t)std::max(0, pages) * k.nkv * PAGE_B : p->copies_room();
    }
    if (!t.rests() && t.v->plan(avail))
        for (int i = 0; i < t.n; i++)
            if (const size_t need = t.v->need(i).work) {
                Card& k = p->cards[t.rank[i]];
                p->tower_back(i);                             // the last block, if it was too small
                p->on(k);
                char* b = k.nkv ? p->borrow(k, need, t.first[i], t.pages[i]) : p->borrow_copies(need);
                if (b) t.v->lend(i, b, k.nkv ? (size_t)t.pages[i] * PAGE_B : t.copies_bytes);
                else t.shut[i] = IMG_SHUT;                    // none: the next call plans again, without this card for a while
            }
    cudaStream_t s[NG_MAX] = {};
    for (int i = 0; i < t.n; i++) s[i] = p->cards[t.rank[i]].s;
    const bool more = t.v->advance(s, IMG_SLICE_US);
    for (int i = 0; i < t.n; i++) {
        const Card& k = p->cards[t.rank[i]];
        p->on(k);
        GL_CK(cudaEventRecord(t.slice[i][t.at], k.s));
    }
    t.at ^= 1;
    use();
    return more;
}

}  // namespace gl
