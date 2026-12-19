// qe_ledger.h: one step ledger for every engine (refactor R3.1).
//
// What it records, per step kind (e.g. "mtp3", "dfl6", "R4"), phase and card:
//   - GPU time of each phase from CUDA events on the card's work stream (Marks below), graph captures included;
//   - host time of each phase (the engine passes milliseconds from its own clocks);
//   - bytes the phase moved (when the engine knows them; else the floor comes from tools/<m>/floor.json);
//   - per kind: steps, sampled steps, GPU / host ms per step, tokens.
// Output: one JSON file per process (format "qe-ledger-1"), read by tools/ledger.py (per-phase table: measured,
// bytes, floor from hw.json, gap = measured / floor, share of the step, "where does the time go").
//
// Switches (read once, host side):
//   QE_LEDGER=<path>       on; the JSON goes to <path> ("1": ./qe_ledger_<pid>.json). Unset or "0": off.
//   QE_LEDGER_EVERY=<n>    read the events of every n-th step of a kind (default 1). Steps in between still carry the
//                          event nodes in their graphs, so the GPU cost is the same; only the host reads are skipped.
//   -DQE_LEDGER_BUILD=0    compile every call to nothing (on() is a constant false).
//
// Cost when off: on() is one load of a static bool. Marks record nothing and never touch a stream, so captured graphs
// and eager launches are the same as without the ledger; no device code changes (proof: tools/sass_diff.sh EMPTY).
// When on, a capture gets one event-record node per mark (cudaEventRecordExternal); the step costs a little more
// (tools/ledger.py prints the ledger's own overhead when the dump has a ledger-off step time to compare with).
//
// Phase names are the canonical role names ( "Canonical file names"): hc, attention, attention_<sub>,
// moe, router, tier_lane, drafter, head, exchange, step_<sub>, plus arch/ names for model-only components (engram).
#pragma once
#include <cuda_runtime.h>
#if defined(_WIN32)
#include <process.h>
#define QE_LEDGER_PID() ((long)_getpid())
#else
#include <unistd.h>
#define QE_LEDGER_PID() ((long)getpid())
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#ifndef QE_LEDGER_BUILD
#define QE_LEDGER_BUILD 1
#endif

namespace qe_ledger {

inline const std::string& out_path() {
    static const std::string p = [] {
        const char* v = std::getenv("QE_LEDGER");
        if (!v || !*v || !std::strcmp(v, "0")) return std::string();
        if (!std::strcmp(v, "1")) return "qe_ledger_" + std::to_string(QE_LEDGER_PID()) + ".json";
        return std::string(v);
    }();
    return p;
}

inline bool on() {
#if QE_LEDGER_BUILD
    static const bool v = !out_path().empty();
    return v;
#else
    return false;
#endif
}

inline int every() {
    static const int e = [] {
        const char* v = std::getenv("QE_LEDGER_EVERY");
        const int n = v && *v ? std::atoi(v) : 1;
        return n < 1 ? 1 : n;
    }();
    return e;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// floor resource of a phase: the key of its ceiling in hw.json
//   vram (bytes / HBM read), dram (host RAM read by the GPU or the CPU lane), link (PCIe / P2P), nvme,
//   tensor (dense math), latency (chains of small launches: no byte floor; tools/<m>/floor.json gives one), host
struct PhaseDef {
    std::string name, res, note;
};

struct Cell {
    double gpu_ms = 0, host_ms = 0, bytes = 0;
    long n = 0;  // marks / calls summed into the cell
};

struct Kind {
    long steps = 0, sampled = 0;
    double gpu_ms = 0, host_ms = 0, tokens = 0, rows = 0;  // sums over all steps of the kind
};

class Ledger {
  public:
    ~Ledger() { dump(); }

    void model(const char* m) {
        std::lock_guard<std::mutex> g(mu_);
        model_ = m;
    }
    // declare a phase once (name, floor resource, one-line note); repeated calls keep the first
    void phase(const char* name, const char* res, const char* note = "") {
        std::lock_guard<std::mutex> g(mu_);
        for (auto& p : phases_)
            if (p.name == name) return;
        phases_.push_back({name, res, note});
    }
    // add to one cell; kind = step kind, card = physical device id (or -1 for the host)
    void add(const std::string& kind, const std::string& phase, int card, double gpu_ms, double host_ms = 0,
             double bytes = 0, long n = 1) {
        std::lock_guard<std::mutex> g(mu_);
        Cell& c = cells_[std::make_tuple(kind, phase, card)];
        c.gpu_ms += gpu_ms;
        c.host_ms += host_ms;
        c.bytes += bytes;
        c.n += n;
    }
    // one finished step of a kind (host side: its wall / GPU ms, tokens it emitted, rows it ran)
    void step(const std::string& kind, double gpu_ms, double host_ms, double tokens, double rows) {
        std::lock_guard<std::mutex> g(mu_);
        Kind& k = kinds_[kind];
        k.steps++;
        k.gpu_ms += gpu_ms;
        k.host_ms += host_ms;
        k.tokens += tokens;
        k.rows += rows;
    }
    // one step of the kind whose GPU phase cells were read (tools/ledger.py divides GPU cells by this count and host
    // cells by the step count, so a run may sample the GPU on a subset of the steps)
    void sampled(const std::string& kind) {
        std::lock_guard<std::mutex> g(mu_);
        kinds_[kind].sampled++;
    }
    // optional scope prefix of every kind ("<scope>/<kind>"), e.g. the prompt of a runner job
    void scope(const std::string& s) {
        std::lock_guard<std::mutex> g(mu_);
        scope_ = s;
    }
    std::string k(const std::string& kind) {
        std::lock_guard<std::mutex> g(mu_);
        return scope_.empty() ? kind : scope_ + "/" + kind;
    }
    // sample this step of the kind? (every QE_LEDGER_EVERY-th, counted per kind)
    bool sample(const std::string& kind) {
        std::lock_guard<std::mutex> g(mu_);
        return (seen_[kind]++ % every()) == 0;
    }
    void meta(const char* key, const std::string& v) {
        std::lock_guard<std::mutex> g(mu_);
        meta_[key] = v;
    }

    // write the JSON (also at exit); safe to call more than once (rewrites the file)
    void dump() {
        if (!on()) return;
        std::lock_guard<std::mutex> g(mu_);
        if (cells_.empty() && kinds_.empty()) return;
        FILE* f = std::fopen(out_path().c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "[ledger] cannot write %s\n", out_path().c_str());
            return;
        }
        std::fprintf(f, "{\"format\": \"qe-ledger-1\", \"model\": \"%s\", \"pid\": %ld, \"every\": %d,\n", esc(model_).c_str(),
                     QE_LEDGER_PID(), every());
        std::fprintf(f, " \"meta\": {");
        bool first = true;
        for (auto& [k, v] : meta_) {
            std::fprintf(f, "%s\"%s\": \"%s\"", first ? "" : ", ", esc(k).c_str(), esc(v).c_str());
            first = false;
        }
        std::fprintf(f, "},\n \"phases\": [");
        for (size_t i = 0; i < phases_.size(); i++)
            std::fprintf(f, "%s\n  {\"name\": \"%s\", \"res\": \"%s\", \"note\": \"%s\"}", i ? "," : "",
                         esc(phases_[i].name).c_str(), esc(phases_[i].res).c_str(), esc(phases_[i].note).c_str());
        std::fprintf(f, "],\n \"kinds\": {");
        first = true;
        for (auto& [k, v] : kinds_) {
            std::fprintf(f, "%s\n  \"%s\": {\"steps\": %ld, \"sampled\": %ld, \"gpu_ms\": %.6f, \"host_ms\": %.6f, "
                            "\"tokens\": %.1f, \"rows\": %.1f}",
                         first ? "" : ",", esc(k).c_str(), v.steps, v.sampled, v.gpu_ms, v.host_ms, v.tokens, v.rows);
            first = false;
        }
        std::fprintf(f, "},\n \"cells\": [");
        first = true;
        for (auto& [key, c] : cells_) {
            std::fprintf(f, "%s\n  {\"kind\": \"%s\", \"phase\": \"%s\", \"card\": %d, \"gpu_ms\": %.6f, \"host_ms\": %.6f, "
                            "\"bytes\": %.0f, \"n\": %ld}",
                         first ? "" : ",", esc(std::get<0>(key)).c_str(), esc(std::get<1>(key)).c_str(), std::get<2>(key),
                         c.gpu_ms, c.host_ms, c.bytes, c.n);
            first = false;
        }
        std::fprintf(f, "]}\n");
        std::fclose(f);
        if (!said_) {
            said_ = true;
            std::fprintf(stderr, "[ledger] wrote %s (tools/ledger.py reads it)\n", out_path().c_str());
        }
    }

  private:
    static std::string esc(const std::string& s) {
        std::string o;
        for (char ch : s) {
            if (ch == '"' || ch == '\\') o += '\\';
            if ((unsigned char)ch >= 0x20) o += ch;
        }
        return o;
    }
    std::mutex mu_;
    std::string model_;
    std::vector<PhaseDef> phases_;
    std::map<std::tuple<std::string, std::string, int>, Cell> cells_;
    std::map<std::string, Kind> kinds_;
    std::map<std::string, long> seen_;
    std::map<std::string, std::string> meta_;
    std::string scope_;
    bool said_ = false;
};

inline Ledger& get() {
    static Ledger L;
    return L;
}

// Marks: GPU phase boundaries on ONE stream of ONE card. A list is opened before the step body runs (or is captured),
// point(st, phase) is called where `phase` ends, close() returns the list. The time between two consecutive marks is
// charged to the later mark's phase. Inside a stream capture a mark becomes an event-record node of the graph
// (cudaEventRecordExternal), so every replay of that graph re-records the same events: keep the list per graph and
// read it after the replay finished (collect). Events of captured lists are never reused by another list.
// Not thread-safe: one Marks per worker / card.
class Marks {
  public:
    struct M {
        cudaEvent_t ev;
        const char* phase;  // string literal (nullptr = the list's start mark)
    };
    using List = std::vector<M>;

    // reserve events outside any capture (cudaEventCreate is not a stream operation, but keep captures clean)
    void reserve(int dev, int n) {
        if (!on()) return;
        dev_ = dev;
        int cur = -1;
        cudaGetDevice(&cur);
        if (cur != dev) cudaSetDevice(dev);
        while ((int)free_.size() < n) {
            cudaEvent_t e;
            if (cudaEventCreate(&e) != cudaSuccess) {
                cudaGetLastError();
                break;
            }
            free_.push_back(e);
        }
        if (cur != dev && cur >= 0) cudaSetDevice(cur);
    }
    void open(cudaStream_t st) {
        if (!on()) return;
        cur_.clear();
        open_ = true;
        point(st, nullptr);
    }
    bool is_open() const { return open_; }
    void point(cudaStream_t st, const char* phase) {
        if (!open_) return;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        if (free_.empty()) {  // out of reserved events: the rest of this list is dropped (its time goes to the last mark)
            dropped_++;
            return;
        }
        cudaEvent_t e = free_.back();
        free_.pop_back();
        const cudaError_t r = cs == cudaStreamCaptureStatusActive ? cudaEventRecordWithFlags(e, st, cudaEventRecordExternal)
                                                                  : cudaEventRecord(e, st);
        if (r != cudaSuccess) {
            cudaGetLastError();
            free_.push_back(e);
            return;
        }
        cur_.push_back({e, phase});
    }
    // end the list; captured = it belongs to a graph (kept for every replay), else its events return to the pool
    // after collect_eager
    List close() {
        open_ = false;
        List l;
        l.swap(cur_);
        return l;
    }
    // after the work of `l` finished (the caller synchronized): charge consecutive marks to the later mark's phase
    void collect(const List& l, const std::string& kind, int card) {
        if (l.size() < 2) return;
        Ledger& L = get();
        for (size_t i = 1; i < l.size(); i++) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, l[i - 1].ev, l[i].ev) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            L.add(kind, l[i].phase ? l[i].phase : "?", card, ms);
        }
    }
    // an eager list: read it, then give its events back
    void collect_eager(List& l, const std::string& kind, int card) {
        collect(l, kind, card);
        release(l);
    }
    void release(List& l) {
        for (auto& m : l) free_.push_back(m.ev);
        l.clear();
    }
    // a captured list whose graph is gone: free its events (CUDA defers the release until pending work completes)
    void destroy(List& l) {
        for (auto& m : l) cudaEventDestroy(m.ev);
        l.clear();
    }
    long dropped() const { return dropped_; }

  private:
    int dev_ = -1;
    bool open_ = false;
    std::vector<cudaEvent_t> free_;
    List cur_;
    long dropped_ = 0;
};

}  // namespace qe_ledger
