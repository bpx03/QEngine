// The embedding cache of the image tower: places for the rows of images in slabs of pinned host memory. Host only, no CUDA: the
// caller owns the memory of the slabs and says when there is one more (grow). Not thread-safe: the caller holds its lock.
#pragma once
#include <algorithm>
#include <map>
#include <memory>
#include <vector>
#include "vision.h"

namespace glv {

// The halves of a 128-bit product, one over the other (keys of images). In parts: for compilers without a type of 128 bits
inline uint64_t mul_fold_parts(uint64_t a, uint64_t b) {
    const uint64_t a0 = (uint32_t)a, a1 = a >> 32, b0 = (uint32_t)b, b1 = b >> 32, m = a1 * b0 + (a0 * b0 >> 32), n = a0 * b1 + (uint32_t)m;
    return (a * b) ^ (a1 * b1 + (m >> 32) + (n >> 32));
}
inline uint64_t mul_fold(uint64_t a, uint64_t b) {
#ifdef __SIZEOF_INT128__
    const unsigned __int128 m = (unsigned __int128)a * b;
    return (uint64_t)m ^ (uint64_t)(m >> 64);
#else
    return mul_fold_parts(a, b);
#endif
}

struct Entry {
    Key key;
    int slab = 0, at = 0, n = 0;                // rows [at, at + n) of the slab
    int place = 0;                              // rows that are kept for it there: the pixels of two frames, which wait there, take more than their rows
    int gh = 0, gw = 0;                         // cells of 28 pixels
    bool pair = false;                          // two frames of a video: 16 patches a row (vision_video.cuh)
    int patches() const { return gh * gw * 4; }
    int refs = 0;                               // jobs that use it
    enum State { Pixels, Queued, Running, Ready, Failed } st = Pixels;
    uint64_t used = 0;
    int row() const { return slab * SLAB + at; }
};

class Cache {
public:
    explicit Cache(int limit) : limit_(limit < 1 ? 1 : limit) {}   // slabs after which old images leave first
    std::shared_ptr<Entry> find(const Key& k) {
        auto it = by_key_.find({k.a, k.b});
        if (it == by_key_.end()) return nullptr;
        it->second->used = ++clock_;
        return it->second;
    }
    // a place for n rows, or null: it takes one more slab (grow), or an image less (evict). Images in use never move or leave; if
    // they fill every slab, the limit gives way
    std::shared_ptr<Entry> add(const Key& k, int n, int place = 0) {
        place = std::max(n, place);
        do {
            for (int s = 0; s < (int)slabs_.size(); s++) {
                if (!slabs_[s].there) continue;
                int at = 0;
                for (auto& [a, e] : slabs_[s].im) {
                    if (at + place <= a) break;
                    at = a + e->place;
                }
                if (at + place > SLAB) continue;
                auto e = std::make_shared<Entry>();
                e->key = k, e->slab = s, e->at = at, e->n = n, e->place = place, e->used = ++clock_;
                slabs_[s].im[at] = e, by_key_[{k.a, k.b}] = e;
                return e;
            }
        } while (live_ >= limit_ && evict());
        return nullptr;
    }
    int grow() {                                // the caller has memory for one more slab: its number (that of a slab that left, if any)
        size_t s = 0;
        while (s < slabs_.size() && slabs_[s].there) s++;
        if (s == slabs_.size()) slabs_.emplace_back();
        slabs_[s].there = true, live_++;
        return (int)s;
    }
    // more slabs than the limit: one without an image in use leaves with its images, the least recently used first; the caller frees
    // its memory. Its number, or -1
    int shrink() {
        int o = -1;
        uint64_t when = ~0ull;
        for (int s = 0; live_ > limit_ && s < (int)slabs_.size(); s++) {
            uint64_t last = 0;
            bool used = !slabs_[s].there;
            for (auto& [a, e] : slabs_[s].im) used |= e->refs || e->st < Entry::Ready, last = std::max(last, e->used);
            if (!used && last < when) o = s, when = last;
        }
        if (o < 0) return -1;
        while (!slabs_[o].im.empty()) drop(std::shared_ptr<Entry>(slabs_[o].im.begin()->second));
        slabs_[o].there = false, live_--;
        return o;
    }
    bool evict() {                              // the least recently used image that no job uses
        std::shared_ptr<Entry> o;
        for (auto& [k, e] : by_key_) if (!e->refs && e->st >= Entry::Ready && (!o || e->used < o->used)) o = e;
        if (o) drop(o);
        return (bool)o;
    }
    void drop(const std::shared_ptr<Entry>& e) {
        auto& im = slabs_[e->slab].im;
        auto a = im.find(e->at);
        if (a != im.end() && a->second == e) im.erase(a);   // (it may have left before, and another image has its place)
        auto it = by_key_.find({e->key.a, e->key.b});
        if (it != by_key_.end() && it->second == e) by_key_.erase(it);
    }
    int slabs() const { return live_; }
    int limit() const { return limit_; }
    size_t images() const { return by_key_.size(); }
private:
    struct Slab { bool there = false; std::map<int, std::shared_ptr<Entry>> im; };
    int limit_, live_ = 0;
    std::map<std::pair<uint64_t, uint64_t>, std::shared_ptr<Entry>> by_key_;
    std::vector<Slab> slabs_;                   // numbers never change: a row's id holds its slab's
    uint64_t clock_ = 0;
};

}  // namespace glv
