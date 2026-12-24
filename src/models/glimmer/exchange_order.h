// Checks the order of a prompt chunk's launches over several cards (GLIMMER_ORDER=1, tests): the engine reports every launch and copy with the memory it reads
// and writes, every event and every wait. Two uses of the same bytes, one of them a write, must be ordered by streams and events; luck with
// the timing does not count. Host code, no CUDA; test of the checker: tests/glimmer_order_unit.cpp.
// Not covered: what kernels of a gathered step exchange among each other (exchange_link.cuh); GLIMMER_STALL is the test for that.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gl {

class Order {
public:
    struct Use { const void* at; size_t bytes; bool write; size_t stride = 0; int rows = 1; };   // rows of `bytes`, `stride` apart
    void launch(const void* stream, const char* what, const std::vector<Use>& uses) {
        std::lock_guard<std::mutex> l(m_);
        const int s = id(stream);
        const long long now = ++clock_[s][s];
        launches_++;
        for (const Use& u : uses) {
            if (!u.at || !u.bytes || u.rows < 1) continue;
            const Rect r{(uintptr_t)u.at, u.bytes, u.rows > 1 ? u.stride : u.bytes, u.rows};
            // the past uses near it: buckets of 1 MB
            for (uintptr_t b = r.at >> 20; b <= (r.end() - 1) >> 20; b++) {
                std::vector<Past>& v = past_[b];
                std::vector<Past> keep;
                for (const Past& p : v) {
                    const bool before = p.time <= clock_[s][p.stream], meet = (p.write || u.write) && overlap(p.r, r);
                    if (meet && !before) report(p, what, u.write);
                    if (!(before && u.write && inside(p.r, r))) keep.push_back(p);   // whoever is ordered behind this write is behind that use too
                }
                keep.push_back({r, s, now, u.write, what});
                v.swap(keep);
            }
        }
    }
    void record(const void* event, const void* stream) { std::lock_guard<std::mutex> l(m_); at_[event] = clock_[id(stream)]; }
    void wait(const void* stream, const void* event) {
        std::lock_guard<std::mutex> l(m_);
        const auto e = at_.find(event);
        if (e == at_.end()) { printf("ORDER: a wait for an event that was never recorded\n"), bad_++; return; }
        std::vector<long long>& c = clock_[id(stream)];
        for (size_t i = 0; i < c.size(); i++) c[i] = std::max(c[i], e->second[i]);
    }
    void joined(const void* stream) {                        // the host has waited for this stream: whatever is launched from now on is behind it
        std::lock_guard<std::mutex> l(m_);
        const std::vector<long long> c = clock_[id(stream)];
        for (auto& k : clock_) for (size_t i = 0; i < c.size(); i++) k[i] = std::max(k[i], c[i]);
        host_.resize(STREAMS, 0);
        for (size_t i = 0; i < c.size(); i++) host_[i] = std::max(host_[i], c[i]);
    }
    int bad() const { return bad_; }
    long long launches() const { return launches_; }
private:
    static constexpr int STREAMS = 16;
    struct Rect { uintptr_t at; size_t bytes, stride; int rows; uintptr_t end() const { return at + (rows - 1) * stride + bytes; } };
    struct Past { Rect r; int stream; long long time; bool write; const char* what; };
    static bool overlap(const Rect& a, const Rect& b) {
        if (a.at >= b.end() || b.at >= a.end()) return false;
        if (a.rows == 1 || b.rows == 1 || a.stride != b.stride) return touches(a, b);
        const long long d = (long long)(b.at - a.at), s = (long long)a.stride;   // same stride: column ranges, one row and the next
        const long long c = ((d % s) + s) % s;
        return c < (long long)a.bytes || c + (long long)b.bytes > s;
    }
    static bool touches(const Rect& a, const Rect& b) {       // one of them in single rows; different strides: by the row
        const Rect &f = a.rows <= b.rows ? a : b, &g = a.rows <= b.rows ? b : a;
        for (int i = 0; i < f.rows; i++) {
            const uintptr_t lo = f.at + i * f.stride, hi = lo + f.bytes;
            if (hi <= g.at || lo >= g.end()) continue;
            const long long k = lo < g.at ? 0 : (long long)((lo - g.at) / g.stride);
            for (long long j = k; j <= k + 1 && j < g.rows; j++) { const uintptr_t x = g.at + j * g.stride; if (x < hi && lo < x + g.bytes) return true; }
        }
        return false;
    }
    static bool inside(const Rect& a, const Rect& b) {        // a within b
        if (b.rows == 1 || b.stride == b.bytes) return a.at >= b.at && a.end() <= b.end();
        return a.stride == b.stride && a.bytes == b.bytes && a.at >= b.at && a.end() <= b.end() && (a.at - b.at) % b.stride == 0;
    }
    void report(const Past& p, const char* what, bool write) {
        if (bad_++ < 20) printf("ORDER: %s (%s) and %s (%s) use the same memory in no order\n", p.what, p.write ? "writes" : "reads", what, write ? "writes" : "reads");
    }
    int id(const void* s) {
        const auto i = ids_.find(s);
        if (i != ids_.end()) return i->second;
        const int n = (int)ids_.size();
        if (n >= STREAMS) { printf("ORDER: more streams than expected\n"), bad_++; return STREAMS - 1; }
        host_.resize(STREAMS, 0), clock_.push_back(host_);
        return ids_[s] = n;
    }
    std::mutex m_;
    std::map<const void*, int> ids_;
    std::vector<std::vector<long long>> clock_;               // [stream]: what it is ordered behind, by stream
    std::map<const void*, std::vector<long long>> at_;        // events
    std::vector<long long> host_;                             // what the host has waited for
    std::map<uintptr_t, std::vector<Past>> past_;
    int bad_ = 0;
    long long launches_ = 0;
};

}  // namespace gl
