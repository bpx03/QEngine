// Copies of full global pages on a card that holds no conversations (three cards: card 1). They are the oldest pages of the conversations: that card computes the
// beginning of the global attention's sums from them, the cards with the conversations go on from there. A copy can go at any time. It is found by the page's
// number and version (KvPool::version changes when a page is taken or written), so nobody has to say that a page is no longer what it was.
// Host code, no CUDA; test: tests/glimmer_pool_unit.cpp
#pragma once
#include <cstdint>
#include <vector>
#include "kv_pool.h"

namespace gl {

class KvCopies {
public:
    static constexpr uint32_t NONE = KvPool::NONE;
    void resize(uint32_t places) {                           // fewer: the copies past the end are gone
        for (uint32_t i = places; i < size(); i++) forget(i);
        std::erase_if(free_, [&](uint32_t i) { return i >= places; });
        const uint32_t had = size();
        of_.resize(places);
        std::vector<uint32_t> v;                             // the lowest places are taken first: those at the end are the first ones to go
        for (uint32_t i = places; i-- > had;) v.push_back(i);
        free_.insert(free_.begin(), v.begin(), v.end());
    }
    uint32_t size() const { return (uint32_t)of_.size(); }
    uint32_t unused() const { return (uint32_t)free_.size(); }
    void next_step() { step_++; }                             // what the steps before used may be replaced from now on
    // the place of the copy of page `page` of K/V head `head`, for use in this step; NONE: there is none. use = false: only asked
    uint32_t find(int head, uint32_t page, uint32_t version, bool use = true) {
        const auto& v = at_[head];
        if (page >= v.size() || v[page] == NONE || of_[v[page]].version != version) return NONE;
        if (use) of_[v[page]].used = step_;
        return v[page];
    }
    // a place for a new copy: that of an outdated copy of the same page, a free one, or the one that was not used for the longest time. NONE: this step uses them all
    uint32_t place(int head, uint32_t page, uint32_t version) {
        auto& v = at_[head];
        if (page >= v.size()) v.resize(page + 1, NONE);
        uint32_t best = v[page];
        if (best == NONE && !free_.empty()) best = free_.back(), free_.pop_back();
        else if (best == NONE) {
            for (uint32_t i = 0; i < size(); i++) if (of_[i].used < step_ && (best == NONE || of_[i].used < of_[best].used)) best = i;
            if (best == NONE) return NONE;
            forget(best);
        }
        of_[best] = {head, page, version, step_}, v[page] = best;
        return best;
    }
    // places whose page is not what it was, or nobody's any more, are free again
    void sweep(const KvPool& p0, const KvPool& p1) {
        for (uint32_t i = size(); i-- > 0;) if (const Copy& c = of_[i]; c.used) {
            const KvPool& p = c.head ? p1 : p0;
            if (c.used < step_ && (p.version(c.page) != c.version || !p.owners(c.page))) forget(i), free_.push_back(i);
        }
    }
private:
    struct Copy { int head = 0; uint32_t page = 0, version = 0; uint64_t used = 0; };   // used: the last step that did, 0: a free place
    void forget(uint32_t i) { Copy& c = of_[i]; if (c.used) at_[c.head][c.page] = NONE; c = {}; }
    std::vector<Copy> of_;
    std::vector<uint32_t> free_, at_[2];                      // [K/V head][page] -> place
    uint64_t step_ = 1;
};

}  // namespace gl
