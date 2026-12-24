// Pages of the K/V pool of a card (attention_plan.h: 512 positions of one K/V head, or one window ring), shared by reference
// between conversations. Host code, no CUDA; test: tests/glimmer_pool_unit.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gl {

// ---- memory of a pool (memory_guard.cuh)
// What is mapped of `bytes`: whole chunks for a pool that can give memory back, else exactly its pages (a card with the window rings of all slots and nothing more needs every one)
inline uint64_t pool_mapped(uint64_t bytes, uint64_t page, uint64_t chunk, bool gives) { return gives ? bytes / chunk * chunk : bytes / page * page; }
// What stays of `had` when another program misses `missing` bytes: whole chunks, never less than `least` (pages in use)
inline uint64_t pool_stays(double least, double had, double missing, uint64_t chunk) { return (uint64_t)std::ceil(std::max(least, had - missing) / (double)chunk) * chunk; }

class KvPool {
public:
    static constexpr uint32_t NONE = ~0u;
    void resize(uint32_t pages) {                            // more pages, or fewer: pages past the end vanish once they are free
        for (uint32_t i = (uint32_t)ref_.size(); i < pages; i++) ref_.push_back(0), version_.push_back(0), free_.push_back(i);
        limit_ = pages;
        free_.insert(free_.end(), held_back_.begin(), held_back_.end()), held_back_.clear();   // those past the end are set aside again
    }
    uint32_t size() const { return limit_; }
    uint32_t free_pages() const {
        uint32_t n = 0;
        for (uint32_t p : free_) n += p < limit_;
        return n;
    }
    uint32_t take() {                                        // one page with one owner, NONE: the pool is full
        while (!free_.empty()) {
            const uint32_t p = free_.back();
            free_.pop_back();
            if (p >= limit_) { held_back_.push_back(p); continue; }
            ref_[p] = 1, version_[p]++;
            return p;
        }
        return NONE;
    }
    // changes when the page is taken or written: whoever keeps a copy compares it (kv_copies.h)
    uint32_t version(uint32_t p) const { return version_[p]; }
    void written(uint32_t p) { version_[p]++; }
    void share(uint32_t p) { ref_[p]++; }
    void drop(uint32_t p) { if (--ref_[p] == 0) free_.push_back(p); }
    int owners(uint32_t p) const { return ref_[p]; }
    // ---- a stretch of pages side by side
    uint32_t stretch(uint32_t n, uint32_t& used) const {      // the one with the fewest pages in use (used), the last of those; NONE: the pool is smaller
        if (!n || n > limit_) return NONE;
        uint32_t u = 0, at = NONE;
        used = ~0u;
        for (uint32_t i = 0; i < limit_; i++) {
            u += ref_[i] > 0;
            if (i >= n) u -= ref_[i - n] > 0;
            if (i + 1 >= n && u <= used) used = u, at = i + 1 - n;
        }
        return at;
    }
    uint32_t take_outside(uint32_t first, uint32_t n) {       // a free page that is not in the stretch
        for (size_t i = free_.size(); i-- > 0;) {
            const uint32_t p = free_[i];
            if (p >= limit_ || (p >= first && p < first + n)) continue;
            free_.erase(free_.begin() + i), ref_[p] = 1, version_[p]++;
            return p;
        }
        return NONE;
    }
    void move(uint32_t from, uint32_t to) { ref_[to] = ref_[from], ref_[from] = 0, free_.push_back(from); }   // all owners, to a page just taken
    void take_stretch(uint32_t first, uint32_t n) {           // free pages: one owner each
        std::erase_if(free_, [&](uint32_t p) { return p >= first && p < first + n; });
        for (uint32_t p = first; p < first + n; p++) ref_[p] = 1, version_[p]++;
    }
private:
    std::vector<int> ref_;
    std::vector<uint32_t> version_;
    std::vector<uint32_t> free_, held_back_;
    uint32_t limit_ = 0;
};

}  // namespace gl
