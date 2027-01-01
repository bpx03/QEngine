// Conversations of the Glimmer engine (src/models/glimmer/capi_srv.cpp) over a mock engine (glimmer_store_mock.h), no GPU:
//   g++ -std=c++20 -O2 -o /tmp/gs tests/glimmer_store_unit.cpp src/models/glimmer/capi_srv.cpp -lpthread && /tmp/gs [random runs] [first seed]
// Random clients, single cases with fixed expectations, and speculative steps against the rule. The first two were written for the review
// of a6f5dc352, where they fail (74 of 300 random runs). "R ..": from the review of 07440606b..004271364, where they fail.
#include <tuple>
#include <thread>
#include <chrono>
#include "glimmer_store_mock.h"
#include <cstring>
#include <map>
#include <numeric>

using namespace gl;
static int failed = 0;
static void res(const std::string& what, bool ok, const std::string& more = "") { printf("%-100s %s  %s\n", what.c_str(), ok ? "OK    " : "FAILED", more.c_str()), failed += !ok; }
static std::vector<int> text(int seed, int n) { std::mt19937 r(seed); std::vector<int> v(n); for (int& x : v) x = 10 + r() % 5000; return v; }
static std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static std::vector<int> image(int key, int n) { return std::vector<int>(n, IMG_TOKEN + key); }   // positions of an image, as the server names them
static int ROWS = 2048;                                       // rows of a chunk at most
static Config config(int slots, int pages) { Config c; c.max_rows = ROWS; c.slots = slots, c.pool_gb = pages; return c; }

struct Env {
    Engine e;
    Sessions s;
    Env(int slots, int pages, double host_gb) : e(config(slots, pages)), s(e, slots, (size_t)(host_gb * 1e9)) {
        M.bad = 0, M.dstale = M.dpos = M.rows = M.saves = 0, M.rnd.seed(5), JOBS.clear(), BLOCK_PAGES = 0;
        M.ids_of = [this](int slot) { for (auto& c : s.all()) if (c->slot == slot) return c->ids; throw std::runtime_error("ids_of"); };
    }
    int begin(const std::vector<int>& p, int sys, int job = 0) { return s.begin(p.data(), (int)p.size(), sys, {}, {}, job); }
    int start(const std::vector<int>& p, int sys) { const int i = begin(p, sys); if (i < 0 || s.prefill(i, 1 << 30) != 1) return -1; s.first(i); return i; }
    std::vector<int> reply(int i, int n) { std::vector<int> t{s.running(i)->first}; while ((int)t.size() < n) { std::vector<std::vector<int>> o; s.step({i}, o); if (o[0].empty()) break; t.insert(t.end(), o[0].begin(), o[0].end()); } return t; }
    bool talk(const std::vector<int>& p, int sys, int n) { const int i = start(p, sys); if (i < 0) return false; reply(i, n), s.release(i); return true; }
};

// Two system messages with as many tokens, one of which differs (a date, a folder, an id). The second conversation branches off inside the first one's; its reply moves the
// window on, and a third conversation begins from what was kept at the end of "its" system message (review 3 of 09cfdfe69, H2: it was the first one's)
static void same_length() {
    int bad = 0, n = 0;
    for (int late = 0; late < 2; late++) for (int at : {1500, 2500, 2990}) for (int longer : {20, 3000}) {
        LAZY = late;
        Env v(8, 6000, 8);
        const auto s1 = text(1, 3000);
        auto s2 = s1;
        s2[at]++;
        const bool ok = v.talk(cat(s1, text(2, 300)), 3000, 20) && v.talk(cat(s2, text(3, 300)), 3000, longer) && v.talk(cat(s2, text(4, 300)), 3000, 20);
        n++, bad += !ok || M.bad;
    }
    LAZY = false;
    res("R3 H2: another system message of the same length is another one, " + std::to_string(n) + " cases", !bad, std::to_string(bad) + " bad");
}

// A client puts a short note at the end of its newest message (time left, a status) and takes it away with the next request. The texts part inside that message, in front of the
// reply: behind a reply longer than a window the rings do not reach back so far. At most the newest message and the reply are computed again, however long the history is
static void moving_note() {
    int bad = 0, n = 0, most = 0;
    std::string what;
    for (int late = 0; late < 2; late++) for (int sys : {0, 3001}) for (int kind = 0; kind < 3; kind++) {   // replies: all long; one long one behind several short ones; long messages too
        LAZY = late;
        Env v(4, 6000, 8);
        std::vector<int> h = text(1, 3000);
        h.push_back(END_OF_TURN);
        int before = 0;
        bool ok = true;
        for (int turn = 0; turn < 9; turn++) {
            const int longer = kind == 1 ? (turn % 4 == 3 ? 3000 : 60) : 2600, size = kind == 2 ? 2500 : 400;
            const auto m = text(10 + turn, size);
            auto p = cat(cat(h, m), text(50 + turn, 20));     // with the note
            p.push_back(END_OF_TURN), p = cat(p, text(99, 3));
            const int i = v.start(p, sys);
            if (i < 0) { ok = false; break; }
            const int again = (int)p.size() - v.s.reused(i);
            if (turn && again > before + size + 24 + 256) { ok = false; most = std::max(most, again); if (what.empty()) what = "turn " + std::to_string(turn) + ": " + std::to_string(again) + " of " + std::to_string(p.size()) + " computed again, " + std::to_string(before + size + 24) + " are new or changed"; }
            v.reply(i, longer), v.s.release(i);
            before = size + 24 + longer + 1;                  // the message without its note, the header, what the client sends of the reply
            h = cat(h, m), h.push_back(END_OF_TURN), h = cat(cat(h, text(99, 3)), text(200 + turn, longer)), h.push_back(END_OF_TURN);
        }
        n++, bad += !ok || M.bad;
    }
    LAZY = false;
    res("a note that moves with the newest message: only that message and the reply again, " + std::to_string(n) + " cases", !bad, std::to_string(bad) + " bad; " + what);
}

// What clients cost: windows saved a turn, and prompt tokens computed when host memory has room for few windows. kind 0: everything comes back, `k` tool results a turn;
// 1: the reasoning is left out, `sent` tokens of the reply come back
static void client(const std::string& what, int kind, int turns, int reply, int size, int k, int sent, double windows, double most_saves, long long most_rows) {
    LAZY = true;
    Env v(windows < 90 ? 4 : 8, 9000, windows * 118 * Engine::UNIT_AT / 1e9);
    auto h = text(1, 3000);
    h.push_back(END_OF_TURN);
    long long again = 0;
    bool ok = true;
    for (int t = 0; t < turns && ok; t++) {
        for (int j = 0; j < (t ? k : 1); j++) h = cat(h, text(1000 + 10 * t + j, size)), h.push_back(END_OF_TURN);
        const auto p = cat(h, text(99, 2));
        const int i = v.start(p, 3001);
        if (i < 0) { ok = false; break; }
        again += (long long)p.size() - v.s.reused(i);
        auto r = v.reply(i, reply);
        v.s.release(i);
        if (kind) r = text(7000 + t, sent); else r.pop_back();
        h = cat(p, r), h.push_back(END_OF_TURN);
    }
    const double saves = M.saves / (double)turns;
    LAZY = false;
    res(what, ok && !M.bad && saves <= most_saves && again <= most_rows, std::to_string(saves).substr(0, 4) + " windows saved a turn, " + std::to_string(again) + " prompt tokens computed");
}
// An agent with several tool results a turn whose conversation leaves the card between two turns: the next turn goes on behind the reply before it
static void leaves_the_card() {
    int bad = 0, n = 0;
    std::string what;
    LAZY = true;
    for (int results : {1, 2, 3}) for (int reply : {100, 700, 1500}) {
        Env v(2, 6000, 6);
        auto h = text(1, 3000);
        h.push_back(END_OF_TURN), h = cat(h, text(2, 500)), h.push_back(END_OF_TURN);
        int lost = 0;
        for (int t = 0; t < 6; t++) {
            const auto p = cat(h, text(99, 2));
            const int i = v.start(p, 3001);
            lost += t && (int)p.size() - v.s.reused(i) > results * 301 + 3;
            auto r = v.reply(i, reply);
            v.s.release(i), r.pop_back(), h = cat(p, r), h.push_back(END_OF_TURN);
            for (int j = 0; j < results; j++) h = cat(h, text(100 + 10 * t + j, 300)), h.push_back(END_OF_TURN);
            for (int k = 0; k < 2; k++) v.talk(cat(text(700 + 10 * t + k, 1001), text(99, 2)), 0, 20);   // two others take both slots
        }
        n++, bad += lost || M.bad;
        if (lost && what.empty()) what = std::to_string(results) + " results, replies of " + std::to_string(reply) + ": " + std::to_string(lost) + " of 5 turns computed the reply again";
    }
    LAZY = false;
    res("an agent whose conversation leaves the card between two turns goes on behind its last reply, " + std::to_string(n) + " cases", !bad, std::to_string(bad) + " bad; " + what);
}
// Questions about two long documents, each with an ending of its own, more of them about the second one than there are slots. Then the first one again. The least recently used
// conversation is the only one that can be taken back to the first document's end; keep_distinct gives up one of the many about the second one instead
static void two_documents() {
    for (int late = 0; late < 2; late++) for (int distinct = 0; distinct < 2; distinct++) {
        LAZY = late;
        int bad = 0, n = 0, least_a = 1 << 30, least_b = 1 << 30;
        for (int slots : {4, 8}) for (int more : {0, 1, 2}) {
            Env v(slots, 6000, 4);
            v.s.keep_distinct = distinct;
            const auto a = text(1, 12000), b = text(2, 6000);
            const auto ask = [&](const std::vector<int>& doc, int q) { auto p = cat(doc, text(100 + q, 40)); p.push_back(END_OF_TURN), p = cat(p, text(99, 3)); const int i = v.start(p, 0), at = i < 0 ? -1 : v.s.reused(i); if (i >= 0) v.reply(i, 60), v.s.release(i); return at; };
            ask(a, 0);
            for (int q = 0; q < slots + more; q++) ask(b, 1 + q);
            const int at_a = ask(a, 50), at_b = ask(b, 51);
            least_a = std::min(least_a, at_a), least_b = std::min(least_b, at_b);
            n++, bad += M.bad || (distinct && (at_a < 12000 || at_b < 6000));
        }
        LAZY = false;
        res(std::string("another question about a document, behind more about another one than there are slots") + (distinct ? ", keep_distinct" : "") + (late ? ", late copies" : ""), !bad,
            "at least " + std::to_string(least_a) + " of 12000 and " + std::to_string(least_b) + " of 6000 reused, " + std::to_string(n) + " cases");
    }
}
// A stand-in has to stay. Four slots: another conversation (the least recently used one), two questions about a document of 12,000 tokens, the second one branched off from the first. The first one can be
// taken back to the document's end, but it is no stand-in for the second one when it runs and its reply is going to be long, when the start that needs a slot goes on from its end, or when
// somebody has gone on from there before. In all three the next question finds the document, as with the least recently used order
static void stand_in_stays() {
    const auto doc = text(1, 12000), other = text(2, 9000);
    const auto turn = [](std::vector<int> p) { p.push_back(END_OF_TURN); return cat(p, text(99, 3)); };
    const auto ask = [&](int q) { return turn(cat(doc, text(100 + q, 40))); };
    const char* const what[] = {"it is running, a long reply", "the start goes on from its end", "another one has gone on from its end, the start parts from its question"};
    for (int kind = 0; kind < 3; kind++) for (int distinct = 0; distinct < 2; distinct++) {
        int bad = 0, least = 1 << 30;
        for (int late = 0; late < 2; late++) {
            LAZY = late;
            Env v(4, 6000, 4);
            v.s.keep_distinct = distinct;
            bool ok = v.talk(other, 0, 20);
            if (!kind) {
                const int one = v.start(ask(1), 0);
                v.reply(one, 500), ok &= v.talk(ask(2), 0, 20);
                const int two = v.start(text(3, 3000), 0);
                ok &= v.talk(text(4, 3000), 0, 20);           // needs a slot
                v.reply(one, 2500), v.s.release(one), v.s.release(two);
            } else {
                ok &= v.talk(ask(1), 0, 20) && v.talk(ask(2), 0, 20);
                if (kind == 1) ok &= v.talk(text(3, 3000), 0, 20);
                ok &= v.talk(turn(cat(ask(1), text(50, 60))), 0, 20);   // the first one's next turn, without its reply. kind 1: needs a slot
                if (kind == 2) ok &= v.talk(turn(cat(cat(doc, text(101, 30)), text(51, 40))), 0, 20);   // the first question, its end changed: needs a slot
                ok &= v.talk(text(4, 3000), 0, 20);           // needs a slot: the first one goes
            }
            const int i = v.start(ask(5), 0), at = i < 0 ? -1 : v.s.reused(i);
            least = std::min(least, at), bad += !ok || M.bad || at < 12000;
        }
        LAZY = false;
        res(std::string("no stand-in: ") + what[kind] + (distinct ? ", keep_distinct" : ""), !bad, "at least " + std::to_string(least) + " of 12000 reused");
    }
}
// What the search for a stand-in may cost: tokens compared for one slot. Agents that part 3,000 tokens before their prompts' end: none. Near-copies: one prompt. Prompts that differ in one
// token far in front, with the same end: every pair is looked at, up to the limit
static void stand_in_cost() {
    for (int kind = 0; kind < 3; kind++) {
        Env v(6, 12000, 4);
        v.s.keep_distinct = true;
        if (kind == 2) v.s.compare_most = 50000;
        const auto base = text(1, 20000);
        long long most = 0, all = 0;
        int bad = 0;
        for (int q = 0; q < 14; q++) {
            auto p = base;
            if (kind == 0) p.resize(17000), p = cat(p, text(100 + q, 3000)); else if (kind == 1) p = cat(p, text(100 + q, 40)); else p[10000 + q] = 5100 + q, p = cat(p, text(9, 40));
            p.push_back(END_OF_TURN), p = cat(p, text(99, 3));
            const long long had = v.s.compared;
            bad += !v.talk(p, 0, 5);
            most = std::max(most, v.s.compared - had), all += v.s.compared - had;
        }
        const long long limit = kind == 0 ? 0 : kind == 1 ? 20044 : 50000;
        res(std::string("the search for a stand-in, ") + (kind == 0 ? "agents with one system message" : kind == 1 ? "near-copies" : "one other token far in front"), !bad && !M.bad && most <= limit && (kind == 0 || all > 0),
            std::to_string(most) + " tokens compared for a slot at most, " + std::to_string(limit) + " allowed");
    }
}
// Random questions about four documents, most about the first one, and next turns behind some replies, in four slots
static void questions() {
    long long rows[2] = {0, 0}, all = 0;
    long bad = 0;
    for (int seed = 1; seed <= 4; seed++) for (int distinct = 0; distinct < 2; distinct++) {
        LAZY = seed & 1;
        std::mt19937 r(seed);
        auto R = [&](int a, int b) { return a + (int)(r() % (unsigned)(b - a + 1)); };
        Env v(4, 6000, 4);
        v.s.keep_distinct = distinct;
        std::vector<std::vector<int>> told;
        for (int k = 0; k < 30; k++) {
            auto p = !told.empty() && !R(0, 4) ? told[told.size() - 1 - R(0, std::min<int>((int)told.size(), 6) - 1)] : text(900 + (R(0, 1) ? 0 : R(1, 3)), 5000);
            p = cat(p, text(1000 * seed + k, R(5, 300))), p.push_back(END_OF_TURN), p = cat(p, text(99, 3));
            const int i = v.start(p, 0);
            if (i < 0) { bad++; continue; }
            rows[distinct] += (long long)p.size() - v.s.reused(i), all += distinct * (long long)p.size();
            u64 h = 1;
            for (int x : p) h = hstep(h, x);
            auto t = v.reply(i, R(2, 100));
            for (int x : t) bad += x != next_token(h), h = hstep(h, x);
            v.s.release(i), t.pop_back(), p = cat(p, t), p.push_back(END_OF_TURN), told.push_back(p);
        }
        bad += M.bad;
    }
    LAZY = false;
    res("random questions about four documents in four slots: keep_distinct computes less again", !bad && rows[1] < rows[0], std::to_string(rows[0]) + " prompt tokens computed without it, " + std::to_string(rows[1]) + " with it, of " + std::to_string(all));
}
static void clients() {
    leaves_the_card();
    two_documents(), stand_in_stays(), stand_in_cost(), questions();
    client("a chat that goes on in place saves two windows a turn", 0, 12, 300, 400, 1, 0, 90, 2.2, 1 << 20);
    client("an agent with three tool results a turn saves no more", 0, 12, 300, 1000, 3, 0, 90, 2.2, 1 << 20);
    client("a client that leaves the reasoning out saves no more", 1, 30, 1000, 400, 1, 400, 90, 2.1, 1 << 20);
    client("host memory for 12 windows: the prompt's and the reply's end go before the newest message's begin", 1, 12, 3000, 3000, 1, 400, 12.1, 99, 65000);
}

// The next turn goes on behind the reply. The drafter's context has to hold the rows of the reply's last step too, whether it ended at its limit or with an end token, alone or beside another one
static void last_step() {
    for (int late = 0; late < 2; late++) for (int how = 0; how < 4; how++) {   // at the limit; with an end token; beside another reply; back from host memory
        LAZY = late;
        long long stale = 0;
        int n = 0, bad = 0, short_of = 0;
        for (int limit : {2, 3, 9, 16, 31, 64, 97}) for (int seed = 0; seed < 3; seed++, n++) {
            Env v(3, 6000, 4);
            M.rnd.seed(seed);
            const auto p = text(400 + seed, 900 + 37 * seed);
            const int beside = how == 2 ? v.start(text(1, 700), 0) : -1, i = v.start(p, 0);
            ENDS = how == 1 ? 20 : 0;
            v.s.set_limit(i, limit - 1);
            std::vector<int> told{v.s.running(i)->first};
            while ((int)told.size() < limit && told.back() != END_OF_TURN) {
                std::vector<std::vector<int>> o;
                if (beside >= 0) v.s.step({beside, i}, o); else v.s.step({i}, o);
                told.insert(told.end(), o.back().begin(), o.back().end());
            }
            ENDS = 0, v.s.release(i);
            if (beside >= 0) v.s.release(beside);
            if (how == 3) for (int k = 0; k < 3; k++) v.talk(text(50 + k, 3000), 0, 5);   // it has left the card
            M.dstale = 0;
            const auto next = cat(cat(p, told), text(500 + seed, 30));
            const int j = v.start(next, 0);
            short_of += v.s.reused(j) < (int)(p.size() + told.size()) - 1;
            v.reply(j, 20), v.s.release(j);
            stale += M.dstale, bad += M.bad != 0;
        }
        LAZY = false;
        const std::vector<std::string> what = {"at its limit", "with an end token", "beside another one", "at its limit, back from host memory"};
        res("a reply that ended " + what[how] + (late ? ", late copies" : "") + ": the next turn's drafts have the context of its last step", !stale && !bad && !short_of,
            std::to_string(stale) + " looks at rows never computed in " + std::to_string(n) + " turns");
    }
}

static void cases() {
    last_step();
    const double unit = Engine::UNIT_AT;
    { LAZY = false; Env v(8, 6000, 20);
      const auto sys = text(1, 3000);
      bool ok = v.talk(cat(sys, text(2, 9000)), 3000, 40) && v.talk(cat(sys, text(3, 500)), 3000, 40);
      ok &= v.talk(cat({sys.begin(), sys.begin() + 2500}, text(4, 900)), 2600, 40);
      res("H1: a branched conversation is not taken back behind what its rings hold", ok && !M.bad); }
    { LAZY = false; Env v(2, 6000, unit * (118 * 6 + 4 * 10) / 1e9);
      const auto a = text(1, 2000);
      bool ok = true;
      for (int k = 1; k < 5; k++) ok &= v.talk(text(k, 2000), 0, 20);
      ok &= v.talk(cat(a, text(9, 300)), 0, 20);
      res("H2: host memory full, the source of the new prompt is only there, and the oldest", ok && !M.bad); }
    { LAZY = false; Env v(3, 6000, unit * 118 * 4 / 1e9);
      const auto sys = text(1, 3000);
      bool ok = v.talk(cat(sys, text(2, 9000)), 3000, 20) && v.talk(text(3, 14000), 0, 20) && v.talk(text(4, 2000), 0, 20) && v.talk(cat(sys, text(5, 800)), 3000, 20);
      res("H2: host memory full, the source is on the card", ok && !M.bad); }
    { LAZY = false; Env v(1, 6000, 20);
      const auto sys = text(1, 100);
      const bool a = v.talk(cat(sys, text(2, 3000)), 100, 20), b = v.talk(cat(sys, text(3, 500)), 100, 20), c = v.talk(cat(sys, text(2, 3000)), 100, 20);
      res("H5: one slot, its idle conversation is the source of the new one", a && b && c && !M.bad); }
    { LAZY = false; Env v(4, 2 * 59 * 2 + 2 * 60, 20);        // rings of two conversations and 30,720 positions
      const auto sys = text(1, 3000);
      const bool a = v.talk(cat(sys, text(2, 21000)), 3000, 20), b = v.s.room_for(20000), c = v.talk(cat(sys, text(3, 17000)), 3000, 20);
      res("H5: the idle source holds the pages the new prompt needs", a && b && c && !M.bad); }
    for (double gb : {0., 0.3}) {
      LAZY = false; Env v(4, 6000, gb);
      for (int i = 0; i < 4; i++) v.talk(text(10 + i, 3000), 0, 10);
      int k = 0;
      while (k < 1000 && v.s.save_some(64)) k++;
      res("H6: saving comes to an end with " + std::to_string(gb).substr(0, 3) + " GB of host memory", k < 1000, std::to_string(k) + " calls"); }
    { LAZY = true; Env v(8, 6000, 20);
      const auto sys = text(1, 5000);
      const bool ok = v.talk(cat(sys, text(2, 9000)), 5000, 20) && v.talk(cat(sys, text(3, 700)), 5000, 20);
      res("M1: the system message's window is copied before the next chunk overwrites it", ok && !M.bad); }
    { LAZY = false; Env v(4, 2 * 59 * 2 + 2 * 60, 20);
      const auto a = text(1, 20000), b = text(2, 20000);
      const int i = v.begin(a, 0), ra = v.s.prefill(i, 4096);
      const bool room = v.s.room_for(20000);
      const int j = v.begin(b, 0), rb = v.s.prefill(i, 1 << 30);
      v.s.first(i), v.s.release(i);
      res("M2: free pages are promised once: the second prompt waits, then fits", ra == 0 && !room && j < 0 && rb == 1 && v.talk(b, 0, 20) && !M.bad); }
    { LAZY = false; Env v(8, 6000, 20);
      const auto sys = text(1, 3000);
      v.talk(cat(sys, text(2, 9000)), 3000, 20), M.dstale = M.dpos = 0;
      v.talk(cat(sys, text(3, 300)), 3000, 20);
      res("M7: a conversation that starts at the kept system message has the drafter's context", M.dstale == 0, std::to_string(100 * M.dstale / std::max(1ll, M.dpos)) + " % never computed"); }
    { LAZY = false; ENDS = 40; Env v(8, 6000, 20);
      long ends = 0, behind = 0;
      for (int k = 0; k < 30; k++) {
          const int i = v.start(text(200 + k, 300), 0);
          for (int st = 0; st < 40; st++) { std::vector<std::vector<int>> o; v.s.step({i}, o); for (size_t j = 0; j < o[0].size(); j++) if (o[0][j] == END_OF_TURN) ends++, behind += j + 1 != o[0].size(); }
          v.s.release(i);
      }
      ENDS = 0;
      res("M8: a step ends with the end token, also when drafts behind it are right", ends > 50 && !behind && !M.bad, std::to_string(ends) + " end tokens, " + std::to_string(behind) + " with tokens behind them"); }
    { LAZY = false; LOOP = true; Env v(8, 6000, 20);
      size_t most = 0;
      bool ok = true;
      for (int k = 0; k < 6; k++) {                           // two turns each: the index of copies follows the text when it is cut and goes on
          auto p = text(300 + k, 500 + 700 * k);
          for (int turn = 0; turn < 2; turn++) {
              const int i = v.start(p, 0);
              std::vector<int> t{v.s.running(i)->first};
              while (t.size() < 600) { std::vector<std::vector<int>> o; v.s.step({i}, o); most = std::max(most, o[0].size()); t.insert(t.end(), o[0].begin(), o[0].end()); }
              u64 h = 1;
              for (int x : p) h = hstep(h, x);
              for (int x : t) ok &= x == next_token(h), h = hstep(h, x);
              v.s.release(i), p.insert(p.end(), t.begin(), t.begin() + 300), p.push_back(77);
          }
      }
      LOOP = false;
      res("a text that repeats itself: copies behind the drafter's places, steps of more than 16 tokens", ok && most > 16 && !M.bad, "up to " + std::to_string(most) + " tokens per step"); }
    { LAZY = false; Env v(8, 6000, 20);
      const auto p = text(1, 9000);
      const int i = v.begin(p, 0);
      v.s.prefill(i, 4096), v.s.release(i);
      const int j = v.begin(p, 0);
      res("L1: a cancelled prompt sent again goes on in place", i == j && v.s.reused(j) == 4096 && v.s.conversations() == 1); }
    { LAZY = true; Env v(4, 6000, 2);                         // the older of two has not begun, the newer one has
      const auto sys = text(1, 3000);
      const int a = v.begin(cat(sys, text(2, 500)), 3000), b = v.begin(cat(sys, text(3, 500)), 3000);
      v.s.prefill(b, 700);
      bool ok = false;
      for (int k = 0; k < 20 && !ok; k++) ok = v.s.prefill(a, 700) == 1;
      ok &= v.s.prefill(b, 1 << 30) == 1;
      res("two prompts with one system message, the newer one has begun: none waits for ever", ok && M.rows == 4000 && !M.bad, std::to_string(M.rows) + " rows, 4,000 are needed"); }
    // side requests of a client (a title, a suggestion): beside a conversation of 20,000 tokens, which goes on behind its own reply
    for (int where = 0; where < 2; where++) for (int n : {300, 3000}) for (int host = 0; host < 2; host++) for (int late = 0; late < 2; late++) {
      LAZY = late; Env v(4, 6000, 4);
      const auto p = text(1, 20000);
      const int i = v.start(p, 3000);
      auto told = v.reply(i, n);
      v.s.release(i);
      auto main = cat(p, told);
      if (host) { for (int k = 0; k < 4; k++) v.talk(text(50 + k, 3000), 0, 20); }   // it has left the card
      auto side = where ? cat({main.begin(), main.end() - 1}, text(7, 60)) : cat({p.begin(), p.end() - 1}, text(7, 60));
      const int j = v.start(side, 3000), from = v.s.reused(j);
      v.reply(j, where ? 3000 : 40), v.s.release(j);
      main.pop_back();                                        // the last token was never computed
      const auto next = cat(main, text(8, 500));
      const int a = v.start(next, 3000), at = v.s.reused(a);
      res(std::string("a side request ") + (where ? "behind" : "in place of") + " a reply of " + std::to_string(n) + (host ? ", conversation in host memory" : "") + (late ? ", late copies" : ""),
          at >= (int)main.size() && from >= (where ? (int)main.size() : 19990) && !M.bad, std::to_string(from) + " of " + std::to_string(side.size()) + " reused, then " + std::to_string(at) + " of " + std::to_string(main.size())); }
    { LAZY = true; Env v(4, 2 * 59 * 3 + 2 * 60, 4);          // another program takes most of the card while a reply runs, and gives it back
      const auto idle = text(1, 9000), p = text(2, 6000);
      v.talk(idle, 0, 20);
      const int i = v.start(p, 0), size = v.e.pages_free();
      WANTED = 100000;
      const double gave = v.s.share_memory();
      const auto told = v.reply(i, 300);
      const int left = v.e.pages_free();
      v.s.release(i);
      WANTED = -100000;
      const double took = v.s.share_memory();
      const int j = v.start(cat(idle, text(3, 50)), 0), at = v.s.reused(j);
      u64 h = 1;
      bool ok = gave < 0 && took > 0 && left <= 8 && size > 60 && told.size() >= 300 && at >= 8998;
      for (int x : p) h = hstep(h, x);
      for (int x : told) ok &= x == next_token(h), h = hstep(h, x);
      res("another program takes the card's memory beside a reply and gives it back", ok && !M.bad, std::to_string(-(int)gave / 2) + " pages given, " + std::to_string((int)took / 2) + " back; the idle conversation came back with " + std::to_string(at) + " of 9000 tokens"); }
    { LAZY = true; Env v(4, 6000, 4);                         // the same prompt again, behind a long reply
      const auto p = text(1, 20000);
      const int i = v.start(p, 3000);
      v.reply(i, 5000), v.s.release(i);
      const int j = v.start(p, 3000);
      res("the same prompt again behind a long reply", v.s.reused(j) >= 19990 && !M.bad, std::to_string(v.s.reused(j)) + " of 20000 reused"); }
    { LAZY = true; Env v(8, 6000, 6);                         // a client that leaves the reasoning out: every turn parts from the last one at its prompt's end
      const auto other = text(2, 30000);
      v.talk(other, 0, 20);
      auto p = text(1, 9000);
      int least = 1 << 30;
      for (int turn = 0; turn < 30; turn++) {
          const int had = (int)p.size(), i = v.start(p, 3000);
          if (turn) least = std::min(least, v.s.reused(i) - had);
          v.reply(i, 700), v.s.release(i), p = cat(p, text(100 + turn, 400));
      }
      const int i = v.start(cat(other, text(3, 100)), 0);
      res("30 turns without their reasoning: another conversation stays on the card, one host copy of the history", v.s.reused(i) >= 30000 && least >= -403 && !v.s.counters[1] && !M.bad && v.s.host_used() < 1.6e9,
          std::to_string(v.s.host_used() / 1000000) + " MB of host memory, " + std::to_string(v.s.counters[1]) + " returns"); }
    // images: the text in front of one is computed at once, the rest waits; other prompts and replies go on
    { LAZY = true; Env v(4, 6000, 2);
      JOBS[7] = {{300, 200}, 5, 1, false};
      const auto p = cat(cat(cat(cat(text(1, 700), image(1, 300)), text(2, 50)), image(2, 200)), text(3, 80));
      const int a = v.begin(p, 0, 7), first = v.s.prefill(a, 4096), at = v.s.prefill_pos(a);
      const bool other = v.talk(text(5, 900), 0, 20);
      int calls = 0;
      while (v.s.prefill(a, 4096) == 0 && calls < 50) calls++;
      bool ok = first == 0 && at == 700 && other && calls < 20 && v.s.first(a) >= 0 && JOBS[7].holds == 1;
      v.s.release(a);
      const int b = v.begin(cat(p, text(6, 100)), 0, 7);      // the next turn: the images lie in what is reused
      ok &= v.s.reused(b) == (int)p.size() && v.s.prefill(b, 4096) == 1 && v.s.first(b) >= 0 && JOBS[7].holds == 1;
      v.s.release(b);
      res("a prompt waits only from its first image on; the next turn does not wait", ok && !M.bad, std::to_string(calls) + " calls"); }
    { LAZY = true; Env v(4, 2 * 59 * 3 + 2 * 40, 2);          // the tower's block and the K/V compete for a small pool
      v.talk(text(1, 9000), 0, 20);
      JOBS[3] = {{1000}, 4, 1, false};
      const bool ok = [&] { const int a = v.begin(cat(image(1, 1000), text(2, 60)), 0, 3); int r = 0; for (int k = 0; k < 50 && !(r = v.s.prefill(a, 4096)); k++) {} const bool g = r == 1 && v.s.first(a) >= 0; v.s.release(a); return g; }();
      const bool again = v.talk(cat(text(1, 9000), text(9, 8000)), 0, 20);
      res("the tower's block comes from the pool and returns when the pool is short", ok && again && !M.bad && JOBS[3].holds == 1); }
    { LAZY = true; Env v(4, 2 * 59 * 2 + 2 * 190, 2);         // a block for a large image after one for a small image: both do not fit beside each other
      JOBS[5] = {{100}, 2, 1, false, 20}, JOBS[6] = {{400}, 3, 1, false, 175};
      auto one = [&](int job, int n, int key) { const int a = v.begin(cat(image(key, n), text(key, 60)), 0, job); int r = 0; for (int k = 0; k < 50 && !r; k++) r = v.s.prefill(a, 4096); const bool g = r == 1 && v.s.first(a) >= 0; v.s.release(a); return g; };
      const bool small = one(5, 100, 1), large = one(6, 400, 2);
      res("a large image after a small one, whose block is in the way", small && large && !M.bad); }
    // Two or three cards: a card with a pool holds one K/V head, so its pool page is half a global page and the largest image's block needs 2 * BLOCK
    // of them. A pool where room for BLOCK pages leaves 186 free pages must not stop there: a block of 190 pages (above BLOCK) never fits, and the
    // prompt waits until image_wait ends it
    { LAZY = true; CARD_KV_HEADS = 1; Env v(4, 870, 2);
      v.talk(text(1, 300), 0, 20);                            // the least recently used: 60 pages of the pool (rings and one page)
      v.talk(text(2, 65000), 0, 20);                          // the next one: 186 pages
      JOBS[21] = {{100}, 1, 1, false, 190};
      v.s.image_wait = .2;
      const auto p = cat(cat(text(3, 2048), image(21, 100)), text(4, 60));
      const int a = v.begin(p, 0, 21);
      const auto t0 = std::chrono::steady_clock::now();
      int r = 0;
      while (!r && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) { r = v.s.prefill(a, 4096); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
      const bool ok = r == 1 && v.s.first(a) >= 0;
      v.s.release(a);
      CARD_KV_HEADS = 2;
      res("an image block above BLOCK pages on a card of one K/V head: room for 2 * BLOCK makes it fit", ok && !M.bad && JOBS[21].holds == 1,
          std::to_string(r) + " after " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) + " s, " + std::to_string(v.e.pages_free()) + " pool pages free"); }
    { LAZY = true; Env v(4, 6000, 2);
      JOBS[4] = {{100}, 2, 1, true};
      const int a = v.begin(cat(image(1, 100), text(2, 60)), 0, 4), b = v.begin(text(3, 500), 0);
      std::vector<int> d;
      bool bdone = false;
      int r = 0;
      for (int k = 0; k < 20 && !(r < 0 && bdone); k++) { v.s.prefill_multi({a, b}, 100, d); if (d[0] < 0) r = d[0]; bdone |= d[1] == 1; }
      const bool why = !v.s.running(a)->fault.empty();
      v.s.release(a);
      res("images that fail end their prompt only", r == -3 && bdone && why && JOBS[4].holds == 1 && v.s.first(b) >= 0 && !M.bad); }
    // [gl15-img-again] images that are absent: the start wants their K/V, or it refuses and leaves nothing behind
    { LAZY = true; Env v(4, 6000, 2);
      JOBS[11] = {{3000, 200}, 2, 1, false}, JOBS[12] = {{0, 200}, 0, 1, false};
      const auto p = cat(cat(cat(text(1, 700), image(1, 3000)), text(2, 50)), cat(image(2, 200), text(3, 80)));
      const int end = 3700, a = v.begin(p, 700, 11);
      int r = 0;
      for (int k = 0; k < 50 && !r; k++) r = v.s.prefill(a, 4096);
      bool ok = r == 1 && v.s.first(a) >= 0;
      v.reply(a, 30), v.s.release(a);
      const auto go = [&](const std::vector<int>& q, int least, int job) { return v.s.begin(q.data(), (int)q.size(), 700, {}, {}, job, least); };
      const auto done = [&](int b) { const bool g = b >= 0 && v.s.reused(b) >= end && v.s.prefill(b, 4096) == 1 && v.s.first(b) >= 0; v.reply(b, 20), v.s.release(b); return g; };
      ok &= done(go(cat(p, text(6, 100)), end, 12));
      res("an absent image whose K/V is there: the prompt starts and is right", ok && !M.bad && JOBS[12].holds == 1);
      const int had = v.s.conversations(), free = v.e.pages_free();
      auto other = p;
      other[5]++;
      const int no = go(cat(other, text(6, 100)), end, 12);
      FORK_FAILS = true;                                     // the beginning is there, and the way to it fails behind the choice
      auto side = cat(p, text(8, 100));
      const int late = go(side, end, 12);
      FORK_FAILS = false;
      res("its K/V is not there, or is lost at the start: refused, no conversation, page or hold stays", no == Sessions::IMAGES_DUE && late == Sessions::IMAGES_DUE && v.s.conversations() == had && v.e.pages_free() == free && JOBS[12].holds == 1 && !v.s.active(),
          std::to_string(no) + " " + std::to_string(late) + ", " + std::to_string(v.s.conversations() - had) + " conversations, " + std::to_string(free - v.e.pages_free()) + " pages");
      // beside a prompt that is further on in the same text it does not leave what it has for a branch that could fail
      const auto more = cat(p, text(9, 3000));
      const int x = v.begin(more, 700), y = go(cat(more, text(10, 90)), end, 12);
      std::vector<int> d;
      FORK_FAILS = true;
      for (int k = 0; k < 50 && !(v.s.running(x)->computed && v.s.running(y)->computed); k++) v.s.prefill_multi({x, y}, 1024, d);
      FORK_FAILS = false;
      res("beside another prompt with the same text: both are right", v.s.running(x)->computed && v.s.running(y)->computed && v.s.first(x) >= 0 && v.s.first(y) >= 0 && !M.bad); }
    // a prompt with a long video waits as long as its images come, not 180 s in all; a tower that brings nothing ends it
    { LAZY = true; Env v(4, 6000, 2);
      v.s.image_wait = .15;
      JOBS[8] = {{100}, 30, 1, false}, JOBS[9] = {{100}, 1 << 20, 1, false};
      auto wait_for = [&](int job, bool comes) {
          const int a = v.begin(cat(image(job, 100), text(job, 60)), 0, job);
          const auto t0 = std::chrono::steady_clock::now();
          int r = 0;
          while (!r && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) { r = v.s.prefill(a, 4096), MADE += comes; std::this_thread::sleep_for(std::chrono::milliseconds(15)); }
          const std::string why = v.s.running(a)->fault;
          v.s.release(a);
          return std::make_tuple(r, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), why);
      };
      const auto [r, s, w] = wait_for(8, true);
      res("images that keep coming are waited for, longer than the limit without one", r == 1 && s > .3, std::to_string(r) + " after " + std::to_string(s) + " s " + w);
      const auto [r2, s2, w2] = wait_for(9, false);
      res("none for that long: the prompt ends and says why", r2 == -3 && s2 < 1. && w2.find("no memory for the images") == 0, std::to_string(r2) + " after " + std::to_string(s2) + " s " + w2);
      JOBS.erase(9); }
    // five agents with one system message (3,000 tokens) and 500 tokens each start at the same moment: it is computed once
    for (int how = 0; how < 3; how++) {
      LAZY = how & 1; Env v(6, 6000, 2);
      std::vector<int> slot, d;
      for (int i = 0; i < 5; i++) slot.push_back(v.begin(cat(text(1, 3000), text(50 + i, 500)), 3000));
      int calls = 0;
      for (int left = 5; left && calls < 100; calls++) {
          left = 0;
          if (how == 0) { v.s.prefill_multi(slot, 2048, d); for (int x : d) left += x != 1; }
          else for (int i = 4; i >= 0; i--) if (v.s.prefill(slot[i], how == 1 ? 1 << 30 : 700) != 1) { left++; if (how == 2) break; }
      }
      const std::vector<std::string> n = {"in one batch", "one by one, the newest first", "the same in pieces of 700"};
      res("five prompts at once with one system message, " + n[how], M.rows == 5500 && !M.bad, std::to_string(M.rows) + " rows computed, 5,500 are needed, 17,500 without sharing"); }
}

// Trees and copied drafts (review of 07440606b..004271364)
static void trees() {
    // the client sends the prompt again without the reply (reasoning left out): the window goes back by up to 2,048 positions of the ring
    for (int late = 0; late < 2; late++) {
        LAZY = late;
        int all = 0, wrong = 0, place = 0, inside = 0;
        for (int n : {100, 1960, 1992, 2000, 2010, 2020, 2030, 2040, 2045, 2049, 2059}) for (int seed = 0; seed < 3; seed++, all++) {
            Env v(2, 700, 2);
            M.rnd.seed(1000 * seed + n), M.show = 0;
            auto p = text(n * 7 + seed, 2300 + 13 * seed);
            const int i = v.start(p, 0);
            v.s.set_limit(i, n - 1);
            for (int made = 1; made < n;) { std::vector<std::vector<int>> o; v.s.step({i}, o); made += (int)o[0].size(); }
            v.s.release(i), inside += M.bad != 0, M.bad = 0;
            const int j = v.start(cat(p, text(n + 99, 200)), 0);
            place += v.s.reused(j) >= (int)p.size() - 2, wrong += M.bad != 0;
            M.show = 4;
        }
        res(std::string("R M1: a turn taken back by about 2,000 tokens sees its own keys") + (late ? ", late host copies" : ""), !wrong && !inside && place == all,
            std::to_string(wrong) + " of " + std::to_string(all) + " next turns and " + std::to_string(inside) + " replies saw wrong ones; " + std::to_string(place) + " kept the prompt");
    }
    LAZY = false;
    // while a text is copied the drafter makes no tables, only its context goes on; it is back behind the step in which the text leaves the copy
    for (int sw : {0, 400, 60}) {
      LOOP = true, SWITCH = sw, PERIOD = 501;                 // every token has its place in one loop: a passage of a file
      long long steps = 0, tokens = 0, early = 0, tables = 0, stale = 0, late = 0;   // of the text behind the first passage, which nothing can be copied from
      bool ok = true;
      for (int seed = 0; seed < 12; seed++) {
          Env v(2, 6000, 0);
          M.passes = M.tables = 0;
          const auto p = text(seed, 700 + 50 * seed);
          const int i = v.start(p, 0);
          u64 h = 1;
          for (int x : p) h = hstep(h, x);
          ok &= v.s.running(i)->first == next_token(h), h = hstep(h, next_token(h));
          for (int made = 1; made < 1500;) {
              const long long had = M.tables;
              const bool alone = v.s.running(i)->copying;
              std::vector<std::vector<int>> o;
              v.s.step({i}, o);
              for (int x : o[0]) ok &= x == next_token(h), h = hstep(h, x);
              if (made > 700) steps++, tokens += o[0].size(), early += alone && o[0].size() < 16, tables += M.tables - had;
              made += (int)o[0].size();
              late += !v.s.running(i)->copying && M.tables == had;   // not copying any more, and no table for the next step
          }
          stale += M.dstale, ok &= !M.bad;
      }
      LOOP = false, SWITCH = PERIOD = 0;
      ok &= !stale && !late && (sw == 60 ? tables * 10 >= steps * 9 : sw ? tables < steps : !tables) && early <= 12;   // an edit keeps its drafter; 12 replies: each is taken in at most once
      res("copies without the drafter, " + (sw ? "a text that leaves the copy once in " + std::to_string(sw) + " tokens" : std::string("a text that is copied to its end")), ok,
          std::to_string(tables) + " tables for " + std::to_string(steps) + " steps of " + std::to_string(tokens / steps) + " tokens; the copy ended early in " + std::to_string(early) + ", the drafter came back late in " + std::to_string(late)); }
    { LOOP = true, PERIOD = 501; Env v(2, 6000, 0);            // beside another reply everybody keeps the drafter
      const int a = v.start(text(1, 700), 0), b = v.start(text(2, 900), 0);
      long long steps = 0, copying = 0;
      M.tables = 0;
      for (int made = 0; made < 3000; steps++) { std::vector<std::vector<int>> o; v.s.step({a, b}, o); made += (int)(o[0].size() + o[1].size()), copying += v.s.running(a)->copying; }
      LOOP = false, PERIOD = 0;
      res("copies beside another reply: every step has the drafter's tables for both", copying > 5 && M.tables == 2 * steps && !M.bad, std::to_string(M.tables) + " tables for " + std::to_string(steps) + " steps, " + std::to_string(copying) + " of them while copying"); }
    { std::string more;
      bool ok = true;
      LOOP = true;
      for (int seed = 0; seed < 6; seed++) {
          int got[2];
          for (int drafter = 0; drafter < 2; drafter++) {
              Env v(1, NR + 2 * 4 + 2, 0);                    // 2,048 positions and a spare page per head
              M.drafter = drafter;
              const auto p = text(seed, 900 + 37 * seed);
              got[drafter] = (int)(p.size() + v.reply(v.start(p, 0), 1 << 30).size());
          }
          ok &= got[0] == got[1], more += (seed ? ", " : "") + std::to_string(got[1]) + " of " + std::to_string(got[0]);
      }
      LOOP = false, M.drafter = true;
      res("R L1: in a pool that runs full a reply ends where it ends without drafts", ok, more + " tokens"); }
    { LOOP = true; Env v(2, 6000, 0);
      size_t most[2] = {};
      long long looked[2] = {}, found[2] = {};
      for (int off = 0; off < 2; off++) {
          const int i = v.start(text(300, 1200), 0);
          v.s.set_no_lookup(i, off);
          for (int st = 0; st < 60; st++) { std::vector<std::vector<int>> o; v.s.step({i}, o); most[off] = std::max(most[off], o[0].size()); }
          looked[off] = v.s.running(i)->looked, found[off] = v.s.running(i)->found, v.s.release(i);
      }
      LOOP = false;
      res("R L2: a reply without lookup drafts gets none, and copies are counted apart", most[0] > 16 && looked[0] >= found[0] && found[0] > 0 && most[1] <= 16 && !looked[1], "steps of up to " + std::to_string(most[0]) + " and " + std::to_string(most[1]) + " tokens, " + std::to_string(found[0]) + " of " + std::to_string(looked[0]) + " copies taken"); }
    { std::vector<int> d[2];                                  // the server's greedy with penalties: temperature 1 and one candidate
      for (int as = 0; as < 2; as++) for (int seed = 0; seed < 20; seed++) {
          Env v(2, 6000, 0);
          M.rnd.seed(seed);
          Sampling smp;
          smp.temperature = as, smp.top_k = as, smp.seed = 7 + seed;
          const auto p = text(seed, 900);
          const int i = v.s.begin(p.data(), (int)p.size(), 0, {}, smp);
          v.s.running(i)->presence = 0.5f, v.s.running(i)->tell_drafts = true;
          v.s.prefill(i, 1 << 30), v.s.first(i);
          d[as].insert(d[as].end(), v.s.running(i)->drafts.begin(), v.s.running(i)->drafts.end());
      }
      res("R L3: greedy as temperature 1 with one candidate has the drafts of greedy", !d[0].empty() && d[0] == d[1], std::to_string(d[0].size()) + " drafts"); }
    { std::string more;
      bool ok = true;
      LOOP = true;
      for (int drafter = 0; drafter < 2; drafter++) for (int seed = 0; seed < 8; seed++) {
          Env v(2, 6000, 0);
          M.drafter = drafter, v.s.context = 1500;
          const auto p = text(seed, 900 + 31 * seed);
          const int i = v.start(p, 0);
          int all = (int)p.size() + 1;
          while (all + 8 < 1500) { std::vector<std::vector<int>> o; v.s.step({i}, o); all += (int)o[0].size(); }   // the server's rule for the end (job.py)
          ok &= all == 1492, more += drafter ? (seed ? ", " : "") + std::to_string(all) : "";
      }
      LOOP = false, M.drafter = true;
      res("R L4: a reply ends 8 tokens before the end of the context, with drafts too", ok, more + " tokens"); }
}

// forced tokens, cuts, constrained drafts, limits, switched inside a reply, against the rule
static void steps() {
    LAZY = false;
    long bad = 0, n = 0, cuts = 0, forced = 0, constrained = 0;
    for (int seed = 0; seed < 300; seed++) {
        std::mt19937 r(seed);
        auto R = [&](int a, int b) { return a + (int)(r() % (unsigned)(b - a + 1)); };
        Env v(4, 4000, 2);
        const int N = R(1, 4);
        std::vector<std::vector<int>> F(N);
        std::vector<uint64_t> h(N);
        std::vector<int> sl(N), left(N);
        auto take = [&](int i, const std::vector<int>& t, int cut, int lim) {
            if (t.empty() || (int)t.size() > lim) bad++;
            for (size_t k = 0; k < t.size(); k++) {
                int want = next_token(h[i]);
                const bool f = !F[i].empty();
                if (f) want = F[i].front(), F[i].erase(F[i].begin()), forced++;
                bad += t[k] != want, n++, h[i] = hstep(h[i], t[k]);
                if (!f && t[k] == cut && k + 1 != t.size()) bad++;
                cuts += !f && t[k] == cut;
            }
        };
        for (int i = 0; i < N; i++) {
            const auto p = text(1000 * seed + i, R(1, 700));
            h[i] = 1;
            for (int x : p) h[i] = hstep(h[i], x);
            sl[i] = v.start(p, 0), left[i] = 200, take(i, {v.s.running(sl[i])->first}, -1, 1);
            v.s.set_limit(sl[i], left[i]);
        }
        for (int st = 0; st < 40; st++) {
            std::vector<int> who, w2, cut(N, -1);
            for (int i = 0; i < N; i++) if (left[i] > 0 && R(0, 3)) {
                Reply& q = *v.s.running(sl[i]);
                uint64_t g = h[i];
                std::vector<int> next;
                for (int k = 0; k < 8; k++) next.push_back(next_token(g)), g = hstep(g, next.back());
                if (!R(0, 5) && F[i].empty()) { for (int k = R(1, 20); k > 0; k--) F[i].push_back(40 + k); q.force = F[i]; }
                q.cut_after = cut[i] = R(0, 2) ? -1 : next[R(0, 7)], q.constrained = !R(0, 2);
                if (q.constrained) { constrained++, v.s.refresh_drafts(sl[i]), q.io[16] = R(0, 9); for (int k = 0; k < 7; k++) q.io[17 + k] = R(0, 5) ? next[k] : 9; }
                q.tell_drafts = !R(0, 3), who.push_back(sl[i]), w2.push_back(i);
            }
            if (who.empty()) continue;
            std::vector<std::vector<int>> o;
            v.s.step(who, o);
            for (size_t k = 0; k < who.size(); k++) take(w2[k], o[k], cut[w2[k]], left[w2[k]]), left[w2[k]] -= (int)o[k].size();
        }
        bad += M.bad;
    }
    res("speculative steps", !bad, std::to_string(n) + " tokens, " + std::to_string(forced) + " forced, " + std::to_string(cuts) + " cuts, " + std::to_string(constrained) + " constrained steps, " + std::to_string(bad) + " errors");
}

// every kept window against its conversation's tokens; the drafter's rings too, where a prompt was computed over the whole window
static long long POINTS = 0, AT_HEAD = 0, WRONG = 0, STALE = 0;
static void look_at_points(Env& v) {
    v.e.copies_done();
    for (const auto& c : v.s.all()) {
        std::vector<u64> H(c->ids.size() + 1);
        u64 h = 1;
        for (size_t i = 0; i < c->ids.size(); i++) H[i] = h = hstep(h, c->ids[i]);
        for (const Kept& k : c->kept) {
            const bool head = k.pos == c->head && k.pos != c->system && k.pos != c->start;
            POINTS++, AT_HEAD += head;
            if (k.pos > c->done || k.pos > (int)c->ids.size()) { WRONG++; continue; }
            int bad = 0, stale = 0;
            for (int i = 0; i < NR; i++) for (int p = std::max(0, k.pos - 2048); p < k.pos; p++) {
                u64 x;
                memcpy(&x, k.b->units[i] + (size_t)(p / 64 - std::max(0, k.pos - 2048) / 64) * 512 + (p % 64) * 8, 8);
                (i < RINGS ? bad : stale) += x != H[p];
            }
            WRONG += bad > 0, STALE += head && M.drafter && (!c->start || c->start + 2048 <= c->head) && stale > 0;
        }
    }
}
// More conversations than the pool has room for (GLIMMER_KV=16: 98 pages of rings a conversation and K/V head, 800 pages): those that fit run, a start that does not is refused and takes
// nothing, qe_can_admit says so before, and it runs when another one has ended. All texts are those of a run alone
static void fewer_at_once() {
    for (int more : {0, 78}) {
        MORE_RINGS = more, WINDOW_UNITS = more ? 192 : Engine::SLAB_UNITS, LAZY = false;
        Env v(16, 800, 4);
        std::vector<std::vector<int>> p;
        for (int i = 0; i < 8; i++) p.push_back(text(20 + i, 900 + 200 * i));
        std::vector<int> waits(8), run;
        std::iota(waits.begin(), waits.end(), 0);
        std::map<int, int> slot;
        int most = 0, refused = 0;
        bool ok = true;
        for (int round = 0; round < 40 && (!waits.empty() || !run.empty()); round++) {
            for (size_t k = 0; k < waits.size();) {
                const int i = waits[k], free = v.e.pages_free();
                const bool said = v.s.room_for((int)p[i].size());
                const int s = v.begin(p[i], 0);
                if (s < 0) { refused++, ok &= !said && v.e.pages_free() >= free; break; }   // (idle conversations may have made room)
                ok &= said && v.s.prefill(s, 1 << 30) == 1, v.s.first(s), slot[i] = s, run.push_back(i), waits.erase(waits.begin() + k);
            }
            most = std::max(most, (int)run.size());
            if (run.empty()) { ok = false; break; }
            const int i = run.front();
            const auto t = v.reply(slot[i], 40);
            u64 h = 1;
            for (int x : p[i]) h = hstep(h, x);
            for (int x : t) ok &= x == next_token(h), h = hstep(h, x);
            v.s.release(slot[i]), run.erase(run.begin());
        }
        res("8 conversations in 800 pages, " + std::to_string((NR + more) / 2) + " of rings a K/V head: fewer at once, all are served", ok && waits.empty() && run.empty() && refused > 0 && !M.bad && most == 800 / (NR + more + 6),
            std::to_string(most) + " at once, " + std::to_string(refused) + " starts refused");
    }
    MORE_RINGS = 0, WINDOW_UNITS = Engine::SLAB_UNITS;
}
// GLIMMER_SPARE_SLABS=1: the thread that keeps host memory free keeps room for a whole window, which takes 192 units with GLIMMER_KV=16 and a slab has 118. Copies never wait for a slab themselves
static void spare_room() {
#ifndef _WIN32
    setenv("GLIMMER_SPARE_SLABS", "1", 1);
    for (int window : {Engine::SLAB_UNITS, 192}) {
        WINDOW_UNITS = window;
        Engine e(config(1, 100));
        HostUnits u(e, (size_t)1e9, true);
        std::vector<char*> v;
        bool got = false;
        for (int i = 0; i < 400 && !got; i++) if (!(got = u.take(window, v, false))) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        res("one spare slab: a window of " + std::to_string(window) + " units finds room without waiting for one", got, std::to_string(v.size()) + " units");
        u.give(v);
    }
    unsetenv("GLIMMER_SPARE_SLABS"), WINDOW_UNITS = Engine::SLAB_UNITS;
#endif
}
static void random_runs(long runs, long seed0) {
    long badruns = 0, refused = 0, begins = 0, idle_refused = 0, full = 0, stuck = 0;
    long long reused = 0, prompts = 0, back = 0, stood_in = 0;
    auto base = text(1, 30000);
    for (int i = 700; i < 30000; i += 700 + i % 900) base[i] = END_OF_TURN;
    for (long run = seed0; run < seed0 + runs; run++) {
        std::mt19937 r(run);
        auto R = [&](int a, int b) { return a + (int)(r() % (unsigned)(b - a + 1)); };
        const int slots = R(1, 6);
        const double host = R(0, 5) ? R(1, 40) * 66e6 : 0;
        const int every = std::vector<int>{40, 300, 1500, 4000}[run / 2 % 4];   // one token in so many ends a turn
        ROWS = std::vector<int>{2048, 512, 4096, 256}[run / 8 % 4];
        LAZY = r() & 1, LOOP = run % 3 == 0, SWITCH = run % 6 ? 60 : 0;   // every third run with texts that copy themselves
        WINDOW_UNITS = run % 5 == 4 ? 192 : Engine::SLAB_UNITS, MORE_RINGS = run % 5 == 4 ? 78 : 0;   // every fifth run: windows larger than a slab, rings of two pages (GLIMMER_KV=16)
        std::string why;
        const int sys = run % 2 ? 0 : 200 + (int)(run * 7919 % 3800);   // every second run: four system messages of this length that differ in one token
        auto system = [&](int which) { std::vector<int> v(base.begin(), base.begin() + sys); if (which) v[sys - 1 - (run * 31 * which) % std::min(sys, 1500)] += which; return v; };
        try {
            Env v(slots, 2 * ((NR + MORE_RINGS) / 2 * slots + R(20, 160)), host / 1e9);
            Sessions& s = v.s;
            s.keep_distinct = run / 32 % 2;
            struct Live { std::vector<int> p, out, want; int state = 0, left = 0; };
            std::map<int, Live> live;
            std::vector<std::vector<int>> hist;
            const int total = v.e.pages_free();
            auto truth = [](const std::vector<int>& p, int n) { uint64_t h = 1; for (int x : p) h = hstep(h, x); std::vector<int> o; for (int i = 0; i < n; i++) o.push_back(next_token(h)), h = hstep(h, o.back()); return o; };
            for (int op = 0; op < 120 && !M.bad && why.empty(); op++) {
                if (op % 8 == 7) look_at_points(v);
                const int k = R(0, 99);
                if (k < 22) {
                    std::vector<int> p;
                    const bool about = s.keep_distinct && R(0, 1);   // a question about one document: near-copies, which the other prompts of these runs never are
                    if (about) p.assign(base.begin(), base.begin() + 4500 + run % 4 * 700);
                    else if (!hist.empty() && R(0, 9) < 7) { p = hist[R(0, (int)hist.size() - 1)]; const int m = R(0, 9); if (m < 3) p.resize(R(1, (int)p.size())); else if (m < 5) p.resize(std::max(1, (int)p.size() - R(1, 60))); }
                    else if (sys) p = system(R(0, 3));
                    else p.assign(base.begin(), base.begin() + R(1, 3000));
                    for (int i = about ? R(5, 300) : R(0, 3) ? R(0, 900) : R(0, 7000); i > 0; i--) p.push_back(r() % every ? 10 + r() % 5000 : END_OF_TURN);
                    p.resize(std::min<size_t>(p.size(), 20000));
                    if (!R(0, 5)) { int& x = p[R(0, (int)p.size() - 1)]; if (x != END_OF_TURN) x = 10 + (x + 1) % 5000; }   // one token is another one, the length stays
                    const bool room = s.room_for((int)p.size());
                    begins++;
                    const int slot = v.begin(p, sys && (int)p.size() > sys ? sys : R(0, 1) ? R(0, (int)std::min<size_t>(p.size() - 1, 4000)) : 0);
                    if (slot < 0) { refused++; if (room && live.empty()) idle_refused++; continue; }
                    if (live.count(slot)) throw std::runtime_error("the slot of a running one");
                    reused += s.reused(slot), prompts += p.size();
                    live[slot] = {p, {}, truth(p, 260), 0, R(1, 80)};
                } else if (k < 50) {
                    std::vector<int> w, d;
                    for (auto& x : live) if (!x.second.state) w.push_back(x.first);
                    if (w.empty()) continue;
                    const long long had = M.rows;
                    if (R(0, 1)) s.prefill_multi(w, R(0, 3) ? 512 : R(100, 5000), d); else { w.resize(1), d = {s.prefill(w[0], R(0, 3) ? 512 : R(100, 5000))}; }
                    if (M.rows == had && std::all_of(d.begin(), d.end(), [](int x) { return !x; })) stuck++, why = "a prompt call without progress";
                    for (size_t j = 0; j < w.size(); j++) {
                        if (d[j] < 0) { full++, s.release(w[j]), live.erase(w[j]); break; }
                        if (d[j] == 1) live[w[j]].state = 1, live[w[j]].out.push_back(s.first(w[j]));
                    }
                } else if (k < 88) {
                    std::vector<int> sl;
                    for (auto& x : live) if (x.second.state) sl.push_back(x.first);
                    if (sl.empty()) continue;
                    if (!R(0, 9)) {                           // forced tokens from here on: another truth
                        Live& l = live[sl[0]];
                        std::vector<int> f(R(1, 40));
                        for (int& x : f) x = 10 + r() % 5000;
                        s.running(sl[0])->force = f;
                        l.want = cat(cat(l.out, f), truth(cat(cat(l.p, l.out), f), 260)), l.left += (int)f.size();
                    }
                    std::vector<std::vector<int>> o;
                    s.step(sl, o);
                    for (size_t j = 0; j < sl.size(); j++) {
                        Live& l = live[sl[j]];
                        if (o[j].empty()) { if (s.running(sl[j])->fault.empty()) throw std::runtime_error("no token and no fault"); full++, l.left = 0; }
                        for (int x : o[j]) { if (l.out.size() < l.want.size() && x != l.want[l.out.size()]) why = "another token"; l.out.push_back(x), l.left--; }
                    }
                    for (int i : sl) if (live[i].left <= 0) {
                        Live& l = live[i];
                        if (!R(0, 4) && l.out.size() > 2) { const int cut = (int)(l.p.size() + l.out.size()) - 1; s.trim(i, cut), l.out.resize(cut - l.p.size()); }
                        s.release(i), hist.push_back(cat(l.p, l.out)), live.erase(i);
                    }
                } else if (k < 93) {
                    if (live.empty()) continue;
                    auto it = std::next(live.begin(), R(0, (int)live.size() - 1));
                    s.release(it->first), hist.push_back(it->second.p), live.erase(it);
                } else if (k < 97) s.save_some(R(1, 20));
                else if (k == 97) WANTED = R(-60, 60), s.share_memory();
                else if (k < 99) s.squeeze((size_t)(R(0, 1) * host), R(0, 200) * 1000000);
                else s.forget();
            }
            for (auto& x : live) s.release(x.first);
            back += s.counters[1], stood_in += s.stood_in, s.forget(), WANTED = -100000, s.share_memory();
            if (why.empty() && (v.e.pages_free() != total || s.host_used())) why = "pages or host memory lost";
        } catch (const std::exception& x) { why = x.what(); }
        if (M.bad || !why.empty()) { badruns++; if (badruns < 6) printf("  run %ld: %ld bad steps; %s\n", run, M.bad, why.c_str()); }
    }
    LOOP = false, SWITCH = 0, ROWS = 2048;
    res("kept windows hold their conversation's tokens", !WRONG && !STALE && (runs < 100 || AT_HEAD > 100), std::to_string(POINTS) + " looked at, " + std::to_string(AT_HEAD) + " of them at a newest message's begin, " + std::to_string(WRONG) + " wrong, " + std::to_string(STALE) + " of those without the drafter's rows");
    res("in random runs with keep_distinct another one than the least recently used gives up its slot", runs < 100 || stood_in > 0, std::to_string(stood_in) + " times");
    WINDOW_UNITS = Engine::SLAB_UNITS, MORE_RINGS = 0;
    res(std::to_string(runs) + " random runs", !badruns && !idle_refused, std::to_string(badruns) + " bad; " + std::to_string(begins) + " prompts, " + std::to_string(refused) + " told to wait, " + std::to_string(idle_refused) + " of them with nothing running; " +
        std::to_string(reused) + " of " + std::to_string(prompts) + " tokens reused, " + std::to_string(back) + " returns from host memory, pool full " + std::to_string(full));
}

int main(int argc, char** argv) {
    cases(), same_length(), moving_note(), clients(), trees(), steps(), fewer_at_once(), spare_room(), random_runs(argc > 1 ? atol(argv[1]) : 200, argc > 2 ? atol(argv[2]) : 1);
    printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed != 0;
}
