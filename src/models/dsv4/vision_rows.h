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
    struct Run { std::vector<uint64_t> keys; std::vector<uint16_t> rows; };   // of one add(): rows [keys][width], bf16
    std::list<Run> runs;   // the least recently used first
    std::unordered_map<uint64_t, std::pair<std::list<Run>::iterator, size_t>> at;
    size_t width, bytes_ = 0, most;
public:
    explicit ImageRows(size_t width_, size_t most_ = (size_t)1 << 30) : width(width_), most(most_) {}
    // the id of position i with the id in front of it, if that is of an image too: an id alone has 30 bits, two of 100,000 positions often share one
    static uint64_t key(const int* ids, int i) { return (uint64_t)(uint32_t)(i > 0 && ids[i - 1] >= IMG_TOKEN ? ids[i - 1] : 0) << 32 | (uint32_t)ids[i]; }
    // the row of position i of the tokens at ids (all of them from the prompt's start on), nullptr: not here
    const uint16_t* row(const int* ids, int i) const { auto f = at.find(key(ids, i)); return f == at.end() ? nullptr : f->second.first->rows.data() + f->second.second * width; }
    // the first of the tokens ids[0, n) that is an image position without a row; -1: none
    int missing(const int* ids, int n) const { for (int i = 0; i < n; i++) if (ids[i] >= IMG_TOKEN && !at.count(key(ids, i))) return i; return -1; }
    bool empty() const { return at.empty(); }
    size_t bytes() const { return bytes_; }
    // the image positions of a request in order, any token below IMG_TOKEN where text lies between two of them; rows: of the image positions only
    void add(const int* ids, const uint16_t* rows, int n) {
        std::vector<uint64_t> k;
        for (int i = 0; i < n; i++) if (ids[i] >= IMG_TOKEN) k.push_back(key(ids, i));
        if (k.empty()) return;
        if (missing(ids, n) < 0) {   // all there: used now
            const auto r = at[k[0]].first;
            runs.splice(runs.end(), runs, r);
            bool one = true;
            for (size_t i = 1; i < k.size() && one; i++) one = at[k[i]].first == r;
            if (one) return;   // (else they lie in several runs that can go one by one: a run of its own for this request)
        }
        runs.push_back({k, std::vector<uint16_t>(rows, rows + k.size() * width)});
        const auto r = std::prev(runs.end());
        for (size_t i = 0; i < k.size(); i++) at[k[i]] = {r, i};
        bytes_ += r->rows.size() * 2;
        while (bytes_ > most && runs.size() > 1) {   // never the one that was just added
            const auto o = runs.begin();
            for (uint64_t k1 : o->keys) if (auto i = at.find(k1); i != at.end() && i->second.first == o) at.erase(i);
            bytes_ -= o->rows.size() * 2;
            runs.erase(o);
        }
    }
};
}  // namespace dsv4
