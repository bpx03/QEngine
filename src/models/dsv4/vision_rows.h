// [dsv4-images] Images in a prompt. The server's encoder (server/features/vision_deepseek.py) makes the rows; every position of an image has an id of its own, made of
// the image's content (>= IMG_TOKEN), so whatever compares prompts token by token (the held sequence, the archive, shared prefixes) tells images apart by itself.
// Four things are different at such a position: its embedding row comes from here, it chooses its experts with the vendor's bias_vl (k_route), it takes nothing from the
// Engram table and no n-gram reaches over it (eg_hash, k_eg_gate), and no draft copies it. Host only: tests/dsv4_vision_rows_unit.cpp
#pragma once
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace dsv4 {
constexpr int IMG_TOKEN = 1 << 30;   // = kImgToken (common.h), IMG_TOKEN of server/features/vision_input.py

// The rows of the images of the last requests. A conversation that is computed again needs them again: the server brings the rows of a request before every call that may
// compute its prompt, so what is dropped here is only what no waiting call needs
class ImageRows {
    struct Run { std::vector<int> ids; std::vector<uint16_t> rows; };   // of one add(): rows [ids][width], bf16
    std::list<Run> runs;   // the least recently used first
    std::unordered_map<int, std::pair<std::list<Run>::iterator, size_t>> at;
    size_t width, bytes_ = 0, most;
public:
    explicit ImageRows(size_t width_, size_t most_ = (size_t)1 << 30) : width(width_), most(most_) {}
    const uint16_t* row(int id) const { auto i = at.find(id); return i == at.end() ? nullptr : i->second.first->rows.data() + i->second.second * width; }
    // the first id of ids[0, n) that is an image position without a row; -1: none
    int missing(const int* ids, int n) const { for (int i = 0; i < n; i++) if (ids[i] >= IMG_TOKEN && !at.count(ids[i])) return i; return -1; }
    bool empty() const { return at.empty(); }
    size_t bytes() const { return bytes_; }
    void add(const int* ids, const uint16_t* rows, int n) {
        if (n <= 0) return;
        if (missing(ids, n) < 0) {   // all there: used now
            const auto r = at[ids[0]].first;
            runs.splice(runs.end(), runs, r);
            bool one = true;
            for (int i = 1; i < n && one; i++) one = at[ids[i]].first == r;
            if (one) return;   // (else they lie in several runs that can go one by one: a run of its own for this request)
        }
        runs.push_back({std::vector<int>(ids, ids + n), std::vector<uint16_t>(rows, rows + (size_t)n * width)});
        const auto r = std::prev(runs.end());
        for (int i = 0; i < n; i++) at[ids[i]] = {r, (size_t)i};
        bytes_ += r->rows.size() * 2;
        while (bytes_ > most && runs.size() > 1) {   // never the one that was just added
            const auto o = runs.begin();
            for (int id : o->ids) if (auto i = at.find(id); i != at.end() && i->second.first == o) at.erase(i);
            bytes_ -= o->rows.size() * 2;
            runs.erase(o);
        }
    }
};
}  // namespace dsv4
