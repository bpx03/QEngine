// FLASH_DISK_QUEUE=N (0: off): at most N saved conversations are read back at once, the others wait for their turn in the order they came. Without it one is read
// at a time and a conversation that comes meanwhile is read from scratch. Host only, no engine types (tests/kv_disk_turns_unit.cpp). Scheduler thread only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <list>
#include <string>

namespace kvd {
struct Turns {
    struct Ask {
        uint64_t key = 0;       // the prompt
        std::string path;       // what it wants read: the file, how far, all of it?
        int L = 0;
        bool whole = false;
        long long steer = -1;
        uint64_t bytes = 0;
        double t0 = 0, seen = 0;  // first and latest time it asked
        bool begun = false, waited = false;
        double over = -1;       // when its read ended, until its prompt starts
    };
    int readers = 0;
    double limit = 20000;               // ms: the longest wait for a turn. The server gives a request up 60 s after its first refusal
    double gone = 5000, keep = 120000;  // no ask for `gone`: it is passed over (its client left, or it waits for a seat); its first time is known for `keep`
    double hold = 5000;                 // a conversation that is read back but not started yet still takes its reader's place, else the next one could push it out
    double rate = 8.5e5, tok = 10;      // bytes per ms of one reader (measured, then followed); tokens per ms of a prompt read alone from scratch
    std::list<Ask> q;

    Ask* find(uint64_t key) {
        for (auto& a : q)
            if (a.key == key) return &a;
        return nullptr;
    }
    void drop(uint64_t key) { q.remove_if([&](const Ask& a) { return a.key == key; }); }
    // is waiting shorter than reading `tokens` from scratch? Before it: `left` bytes of the reads under way and everyone who came earlier
    bool pays(const Ask& me, int tokens, uint64_t left) const {
        for (auto& a : q) {
            if (a.key == me.key) break;
            if (!a.begun && me.seen - a.seen <= gone) left += a.bytes;
        }
        return left / (rate * std::max(1, readers)) + me.bytes / rate < tokens / tok;
    }
    // a read has ended well: its conversation is in the archive
    void over(const std::string& path, int L, double now) {
        for (auto& a : q)
            if (a.begun && a.path == path && a.L == L) a.over = now;
    }
    // the next read to begin, strictly in the order they came; null: none now. A read beside others leaves half of the archive (`room`) to the conversations in it
    Ask* next(double now, int running, uint64_t running_bytes, uint64_t room) {
        q.remove_if([&](const Ask& a) { return now - a.seen > keep; });
        for (auto a = q.begin(); a != q.end(); ++a) {
            const auto held = [&](const Ask& x) { return x.over >= 0 && now - x.over <= hold; };
            if (held(*a) && std::none_of(q.begin(), a, [&](const Ask& x) { return held(x) && x.path == a->path && x.L == a->L; })) running++, running_bytes += a->bytes;
        }
        if (running >= readers) return nullptr;
        for (auto& a : q)
            if (!a.begun && now - a.seen <= gone) return !running || running_bytes + a.bytes <= room / 2 ? &a : nullptr;
        return nullptr;
    }
};
}  // namespace kvd
