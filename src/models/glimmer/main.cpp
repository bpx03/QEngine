// glimmer_run: the engine on the command line. Tests and measurements; the server uses the library.
//   glimmer_run --ids FILE [--model DIR] [--tokens N] [--devices 0,1,2] [--ref FILE] MODE        (the work is done in another thread than the start, as in the server)
//     --nll              negative log-likelihood of the text, every row's logits, steps of 64 rows; --from N: of the tokens behind N, the ones before it as a prompt;
//                        a hash of all these logits, to compare numbers of cards at any length
//     --bits             the logits of the text's last rows from chunks of different sizes: every bit must be equal; --ref: to those in FILE, written by
//                        the first run (one card, then several)
//     --gen N            continuation; --temp T --seed S (default greedy); drafts: --drafts N (most of a step, default 63), --branches N (default 8; 1: a chain),
//                        --fixed: always as many, else what pays; --no-copies: none of earlier text; --stops: ignore end tokens
//     --taps FILE        the drafter's inputs: argmax ids [N] int32, then taps [N][5][6656] bf16 (tools/glimmer/gl_draft.py)
//     --anchors DIR      --gen tokens for every line of FILE (a prompt), then the drafter's candidates at every position of the reply (tools/glimmer/draft_replay.py);
//                        --rows: also its last rows at every fourth one (tools/glimmer/draft_basis.py)
//     --turns N          sessions: N conversations of three turns with replies of 60 tokens, all replies of a turn at once, or --at-once M; --beside: their prompts
//                        together, in pieces beside running replies; every text must equal
//                        the one of a run without any reuse; --drafts and --temp as above
//     --many N           N conversations at once (prompts: the lines of FILE), --gen tokens each: tok/s while all of them run
//     --deep N           a history of about N tokens: the text's first part repeated (its pages, computed once), the last 4,096 tokens computed at
//                        the real depth; then chunks and steps by rows (ms), and a continuation of --gen tokens with drafts
//     --arms LIST        settings against each other in one process: --gen tokens for every line of FILE (a prompt), greedy and, with --temp, at that temperature too, by every
//                        arm in turn, --rounds N times. "-;kp4=0;pick=128,draft=-0.5": arms by ';', - as at the start; kp4, screen, pick, segs, shared, chunk, ranges, dpick, dexact, zero, one, from, waves, pace, ahead, far, hold, shape, apart, gates, help, near, wo, wd, space: Tune (engine.h); front=0, 1, 2 (prompts only): old keys on
//                        card 1 (start with GLIMMER_FRONT=1);
//                        draft: ms added to the planner's price of a draft; deep: GLIMMER_DEPTH_PRICE. Texts must be equal but for other `segs`
//     --fronts LIST      three cards, card 1 with the oldest keys (kv_fronts.cuh; start with GLIMMER_FRONT=1): at every history of LIST chunks (--chunks) and steps with
//                        every setting in turn (--kinds chunks,cold,many,steps; few: fewer settings), ms and whether the logits are those without it. --kinds small: steps
//                        of 1, 8, 16 rows, which have no fronts, off and on by turns (--rounds), alone and behind a chunk of 600; also without GLIMMER_FRONT, as a baseline
//     --pairs LIST       prompt chunks (--chunks) behind every history of LIST with every setting of --tune (as for --arms) in turn, --rounds N times: best ms of each, and whether the logits
//                        are those of the first setting
//     --kl DIR           quality (tools/glimmer/gl_kl.py): for the texts of DIR/cases.txt ("NAME PROMPT_TOKENS FILE") the logits of every place behind the prompt, before the soft
//                        cap, to DIR/NAME.TAG.f32 (--tag, default "engine"): by steps of one row; and by steps of 16 rows, by such steps with wrong branches of drafts beside
//                        them, and by prompt chunks, whose bits are compared with those (if they differ: files of their own)
//     --speed            prompt chunks (--chunks 2048,600,..) and steps by rows: ms, tok/s; --by LIST: steps by rows for these arms in turn, --rounds times
//     --together LIST    steps of several conversations behind every history of LIST, by conversations (--convs 1,2,4,..) and rows of each (--each 1,4,8,..), and
//                        the drafter's pass behind them: ms (main_together.h)
//     --together-many LIST   conversations at once (LIST: 1,4,6) through the server's planner, with every setting of --tg "0;1;1,deep=0.86,least=13" (GLIMMER_TOGETHER) in turn,
//                        --rounds times (each with seeds of its own), --gen tokens each; --behind K --long FILE: every prompt behind the first K tokens of FILE;
//                        --each-prompt: every line of FILE as the first prompt in turn. In --tg also old=1 (the table of before: STEP_OLD, a lone reply on three cards by the table of several), again=1 (learn anew)
// FILE: token ids, separated by spaces or commas.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include "attention_plan.h"
#include "capi_srv.h"
#include "config.h"
#include "drafter_tree.h"
#include "engine.h"
#include "main_together.h"

using namespace gl;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double nll(const float* z, int id) {
    double m = -1e30, s = 0;
    std::vector<double> v(VOCAB);
    for (int i = 0; i < VOCAB; i++) v[i] = SOFTCAP * std::tanh((double)z[i] * OUT_MULT / SOFTCAP), m = std::max(m, v[i]);
    for (double x : v) s += std::exp(x - m);
    return m + std::log(s) - v[id];
}

// rows of the rule for the tokens behind positions pos .. pos + n - 1
static std::vector<SampleRow> rule(const Sampling& s, int pos, int n, bool greedy = false) {
    std::vector<SampleRow> v(n);
    for (int j = 0; j < n; j++) {
        v[j] = SampleRow{};
        v[j].it = greedy || !(s.temperature > 0.f) ? 0.f : 1.f / s.temperature, v[j].top_p = s.top_p, v[j].min_p = s.min_p, v[j].top_k = s.top_k;
        v[j].key = noise_key(s.seed, pos + j + 1), v[j].mask = -1, v[j].before = j;
    }
    return v;
}

static std::vector<int> numbers(std::string t) {
    for (char& ch : t) if (ch == ',') ch = ' ';
    std::vector<int> v;
    char* e;
    for (const char* p = t.c_str();; p = e) { const long x = strtol(p, &e, 10); if (e == p) return v; v.push_back((int)x); }
}

struct Arm { std::string name; Tune t; double draft = 0.; int deep = -1, front = -1; };
static Arm arm_of(const std::string& s) {
    Arm a{s};
    std::istringstream f(s);
    for (std::string w; std::getline(f, w, ',');) if (w != "-") {
        const size_t q = w.find('=');
        const std::string k = w.substr(0, q), v = q == std::string::npos ? "" : w.substr(q + 1);
        const std::map<std::string, int*> all{{"kp4", &a.t.kp4}, {"screen", &a.t.screen}, {"pick", &a.t.pick}, {"segs", &a.t.segs}, {"shared", &a.t.shared}, {"chunk", &a.t.chunk}, {"ranges", &a.t.ranges}, {"dpick", &a.t.dpick}, {"dexact", &a.t.dexact}, {"zero", &a.t.zero}, {"one", &a.t.one}, {"from", &a.t.from}, {"waves", &a.t.waves}, {"pace", &a.t.pace}, {"ahead", &a.t.ahead}, {"far", &a.t.far}, {"hold", &a.t.hold}, {"shape", &a.t.shape}, {"apart", &a.t.apart}, {"gates", &a.t.gates}, {"help", &a.t.help}, {"near", &a.t.near}, {"wo", &a.t.wo}, {"wd", &a.t.wd}, {"space", &a.t.space}, {"deep", &a.deep}, {"front", &a.front}};
        if (v.empty() || (k != "draft" && !all.count(k))) throw std::runtime_error("--arms: " + w);
        if (k == "draft") a.draft = atof(v.c_str()); else *all.at(k) = atoi(v.c_str());
    }
    return a;
}

int main(int argc, char** argv) try {
    Config c;
    c.model = "models/Muse-Glimmer-1.5-30B-INT4";
    std::string ids_file, mode, out, ref_file, tag = "engine";
    int n = 0, gen = 0, drafts = GRAPH_ROWS - 1, at_once = 0;
    int branches = 8;
    bool beside = false, fixed = false, copies = true;
    int deep = 0, from = 0, rounds = 1;
    std::string list;
    std::vector<int> depths, tg_convs, tg_each;
    std::string tg_arms = "0;1", long_file;
    int behind = 0;
    bool each_prompt = false;
    int twin = 0;
    std::string kinds = "chunks,cold,steps";
    std::vector<int> sizes{2048, 600, 256};
    bool stops = false, rows = false;
    Sampling smp;
    smp.temperature = 0.f;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { if (++i >= argc) throw std::runtime_error(a + ": value missing"); return argv[i]; };
        if (a == "--model") c.model = val();
        else if (a == "--ids") ids_file = val();
        else if (a == "--device" || a == "--devices") { c.devices.clear(); for (const char* p = val(); *p; p += *p == ',') c.devices.push_back((int)strtol(p, const_cast<char**>(&p), 10)); }
        else if (a == "--ref") ref_file = val();
        else if (a == "--chunks") { sizes.clear(); for (const char* p = val(); *p; p += *p == ',') sizes.push_back((int)strtol(p, const_cast<char**>(&p), 10)); }
        else if (a == "--tokens") n = atoi(val());
        else if (a == "--from") from = atoi(val()) / 64 * 64;
        else if (a == "--gen") { gen = atoi(val()); if (mode.empty()) mode = a; }
        else if (a == "--deep") mode = a, deep = atoi(val());
        else if (a == "--arms") mode = a, list = val(), c.arms = true;
        else if (a == "--rounds") rounds = atoi(val());
        else if (a == "--by") list = val(), c.arms = true;
        else if (a == "--fronts") { mode = a; for (const char* p = val(); *p; p += *p == ',') depths.push_back((int)strtol(p, const_cast<char**>(&p), 10)); }
        else if (a == "--together") mode = a, depths = numbers(val());
        else if (a == "--convs") tg_convs = numbers(val());
        else if (a == "--together-many") mode = a, tg_convs = numbers(val());
        else if (a == "--tg") tg_arms = val();
        else if (a == "--each-prompt") each_prompt = true;
        else if (a == "--twin") twin = atoi(val());
        else if (a == "--behind") behind = atoi(val());
        else if (a == "--long") long_file = val();
        else if (a == "--each") tg_each = numbers(val());
        else if (a == "--pairs") { mode = a; for (const char* p = val(); *p; p += *p == ',') depths.push_back((int)strtol(p, const_cast<char**>(&p), 10)); }
        else if (a == "--tune") list = val();
        else if (a == "--kinds") kinds = val();
        else if (a == "--at-once") at_once = atoi(val());
        else if (a == "--beside") beside = true;
        else if (a == "--turns") mode = a, gen = atoi(val());
        else if (a == "--many") mode = a, at_once = atoi(val());
        else if (a == "--drafts") drafts = atoi(val());
        else if (a == "--branches") branches = atoi(val());
        else if (a == "--fixed") fixed = true;
        else if (a == "--no-copies") copies = false;
        else if (a == "--block") c.block = atoi(val());
        else if (a == "--drafter") c.drafter = val();
        else if (a == "--temp") smp.temperature = atof(val());
        else if (a == "--seed") smp.seed = strtoull(val(), nullptr, 10);
        else if (a == "--stops") stops = true;
        else if (a == "--rows") rows = true;
        else if (a == "--normed-embedding") c.raw_embedding = false;
        else if (a == "--taps" || a == "--anchors" || a == "--kl") mode = a, out = val();
        else if (a == "--tag") tag = val();
        else if (a == "--pool-gb") c.pool_gb = atof(val());
        else if (a == "--nll" || a == "--bits" || a == "--speed") mode = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<int> ids;
    { std::ifstream f(ids_file); std::string t; while (std::getline(f, t)) for (int v : numbers(t)) ids.push_back(v); }
    if (n > 0 && (int)ids.size() > n) ids.resize(n);
    n = (int)ids.size();
    if ((n < 2 && mode != "--kl") || mode.empty()) { fprintf(stderr, "usage: glimmer_run --ids FILE [--tokens N] --nll | --bits | --gen N | --speed\n"); return 2; }
    double t0 = now();
    if (tg_arms.find("pack=1") != std::string::npos) pass_blocks = PACK_TO;   // an arm packs the drafter's passes (GLIMMER_DRAFT_PACK): room for them
    Engine e(c);
    fprintf(stderr, "ready after %.1f s, %d tokens\n", (now() - t0) / 1e3, n);
    auto work = [&]() -> int {
    // prompt [from, to) of slot s in chunks; logits of the last `want` rows of the last chunk
    auto feed = [&](int s, int from, int to, int chunk, int want) {
        chunk = std::min(chunk, e.max_rows());
        for (int p = from; p < to; p += chunk) { const int k = std::min(chunk, to - p); e.forward({{s, p, ids.data() + p, k, p + k == to ? want : 0}}); }
    };
    // continues a text whose last token out.back() is at `pos`, up to `gen` tokens. ctx: the last step's rows the drafter has not seen
    struct Stats { std::vector<int> hit = std::vector<int>(GRAPH_ROWS + 1, 0), seen = hit; int steps = 0, rows = 0; double ms = 0, draft = 0, verify = 0; };
    const int nd = e.can_draft() ? drafts : 0;
    StepPrice price = step_table(e.cards(), false, 1);
    // --twin 1|2 --arms "A;B": every round of a reply (greedy, and at --temp) under setting A and under setting B from the same state, logits compared bit by bit; exit 1 if a round
    // differs. A: the kernel under test, B: the reference. 1: goes on with what B stored (a fault of a round's rows shows in that round), 2: with what A stored (a fault of the
    // stored keys shows in a later one). --arms "-": as at the start against the launches of build 4 (window attention by k_attention; three cards: 17 to 32 rows one by one, fewer in halves without own columns first, helper warp and early gates)
    long twins = 0, twins_bad = 0, by_rows[17] = {};              // rounds by rows, in fours
    int twin_rows = GRAPH_ROWS;
    Tune twin_a, twin_b;
    twin_b.one = twin_b.apart = twin_b.gates = twin_b.help = twin_b.zero = 0;
    auto twin_step = [&](const std::vector<Run>& step, const std::vector<int>& out) {
        const Run& u = step[0];
        std::vector<float> z[2];                             // under A, under B
        for (int i = 0; i < 2; i++) {
            const int old = twin == 1 ? i : 1 - i;
            e.tune(old ? twin_b : twin_a), e.forward(step);
            const float* l = e.logits(0, u.n);
            z[old].assign(l, l + (size_t)u.n * VOCAB);
        }
        twins++;
        long d = 0;
        std::string rows;
        for (int r = 0; r < u.n; r++) { long k = 0; for (size_t j = (size_t)r * VOCAB; j < (size_t)(r + 1) * VOCAB; j++) k += memcmp(&z[0][j], &z[1][j], 4) != 0; d += k; if (k) rows += " " + std::to_string(r); }
        if (!d) return;
        twins_bad++;
        printf("TWIN: round %ld at %d, %d rows: %ld logits differ, rows%s; parents", twins, u.pos, u.n, d, rows.c_str());
        for (int r = 0; r < u.n; r++) printf(" %d", u.parent[r]);
        printf("; tokens");
        for (int r = 0; r < u.n; r++) printf(" %d", u.ids[r]);
        printf("; %zu tokens of the reply before it\n", out.size() - 1), fflush(stdout);
    };
    auto follow = [&](std::vector<int>& out, int pos, std::vector<int> ctx, const std::vector<int>& before) {   // before: the text in front of out, for copies
        Stats r;
        lkb::Hist seen;
        if (copies) seen.set(before.data(), (int)before.size()), seen.add(out.data(), (int)out.size());
        const double t0 = now();
        for (bool end = false; (int)out.size() < gen && !end; r.steps++) {
            std::vector<int> in{out.back()}, parent{-1}, depth;
            int deepest = 1;
            const double t1 = now();
            if (nd) {
                e.draft({{0, pos, in[0], 0, (int)ctx.size(), ctx.data()}});
                const lkb::Hist::Match m = copies ? seen.find() : lkb::Hist::Match{};
                DraftTree t(*e.draft_wait(), smp.temperature, smp.seed, pos, seg_tiles(true, pos) == seg_tiles(true, pos + GRAPH_ROWS) ? GRAPH_ROWS - 1 : DRAFTS,
                            seg_tiles(true, pos) == seg_tiles(true, pos + DRAFTS) ? branches : 1, m.j < 0 ? nullptr : &seen.t[m.j + 1], seen.follow(m));
                if (fixed) while ((int)t.nodes.size() < nd && t.next() > 0.f) t.take();
                else grow_trees({&t}, 1, 1 + nd, 1, pos / 1000., price);
                t.rows(in[0], in, parent, deepest);
            }
            const double t2 = now();
            const int n = (int)in.size();
            for (int i = 0; i < n; i++) depth.push_back(i ? depth[parent[i]] + 1 : 0);
            if (const std::vector<Run> step{{0, pos, in.data(), n, n, {}, parent.data()}}; twin && n <= twin_rows) twin_step(step, out); else e.forward(step);
            by_rows[std::min(16, (n + 3) / 4)]++;
            std::vector<SampleRow> sr;
            for (int d : depth) sr.push_back(rule(smp, pos + d, 1)[0]);
            const std::vector<int> ch = e.choose(sr);
            ctx.clear();
            for (int row = 0; row >= 0 && !end;) {
                const int x = ch[row], d = depth[row];
                ctx.push_back(row), out.push_back(x), end = !stops && (x == END_OF_TEXT || x == END_OF_TURN);
                int next = -1;
                bool any = false;
                for (int i = row + 1; i < n; i++) if (parent[i] == row) { any = true; if (in[i] == x) next = i; }
                r.seen[d] += any, r.hit[d] += next >= 0, row = next;
            }
            e.accept({ctx.back()});
            if (copies) seen.add(out.data() + out.size() - ctx.size(), (int)ctx.size());
            pos += (int)ctx.size(), r.rows += n;
            r.draft += t2 - t1, r.verify += now() - t2;
        }
        r.ms = now() - t0;
        return r;
    };
    auto count = [](int from, int n) { std::vector<int> v(n); for (int i = 0; i < n; i++) v[i] = from + i; return v; };
    // a prompt's continuation
    auto reply = [&](const std::vector<int>& ids, std::vector<int>& out) {
        const int n = (int)ids.size();
        if (!e.grow(0, n + gen + 64)) throw std::runtime_error("no room");
        int k = 0;
        for (int p = 0; p < n; p += k) {
            k = std::min(e.max_rows(), n - p);
            e.forward({{0, p, ids.data() + p, k, p + k == n}});
            if (nd && p + k < n) e.context({{0, p + k, -1, 0, k}});
        }
        out = e.choose(rule(smp, n - 1, 1));
        return follow(out, n, count(0, k), ids);
    };
    // 16 tokens t as a path through several branches of a tree of drafts, beside wrong ones: the rows of the path
    auto branches_of = [](const int* t, std::vector<int>& in, std::vector<int>& parent) {
        std::vector<int> path(16);
        auto put = [&](int after, int tok) { in.push_back(tok), parent.push_back(after); return (int)in.size() - 1; };
        path[0] = put(-1, t[0]);
        for (int i = 0, at = 0; i < 3; i++) at = put(at, t[1] ^ (5 + i));                 // the first chain is wrong
        for (int i = 1; i < 5; i++) path[i] = put(path[i - 1], t[i]);
        put(path[4], t[5] ^ 1);
        for (int i = 5; i < 10; i++) path[i] = put(path[i - 1], t[i]);
        put(path[7], t[8] ^ 1);
        for (int i = 10; i < 16; i++) path[i] = put(i == 10 ? path[9] : path[i - 1], t[i]);
        put(put(path[10], t[11] ^ 1), t[12]);
        return path;
    };
    if (mode == "--nll") {
        if (!e.grow(0, n)) throw std::runtime_error("no room");
        double sum = 0, part = 0;
        int hit = 0;
        uint64_t hash = 0;
        if (from >= n - 1) throw std::runtime_error("--from: behind the text");
        if (from) feed(0, 0, from, 2048, 0);
        for (int p = from; p < n; p += 64) {
            if (p > from && (p - from) % 1024 == 0) printf("  tokens %6d - %6d: NLL %.4f\n", p - 1024, p - 1, (sum - part) / 1024), part = sum;
            const int k = std::min(64, n - p);
            e.forward({{0, p, ids.data() + p, k, k}});
            const float* z = e.logits(0, k);
            uint64_t rows[64] = {};
#pragma omp parallel for
            for (int i = 0; i < k; i++) { uint64_t h = 1469598103934665603ull; for (int j = 0; j < VOCAB; j++) { uint32_t w; memcpy(&w, z + (size_t)i * VOCAB + j, 4); h = (h ^ w) * 1099511628211ull; } rows[i] = h; }
            for (int i = 0; i < k; i++) hash = (hash ^ rows[i]) * 1099511628211ull;
#pragma omp parallel for reduction(+ : sum, hit)
            for (int i = 0; i < k; i++) if (p + i + 1 < n) {
                const float* r = z + (size_t)i * VOCAB;
                sum += nll(r, ids[p + i + 1]), hit += std::max_element(r, r + VOCAB) - r == ids[p + i + 1];
            }
        }
        printf("NLL %.4f over %d tokens, top-1 = next token %d of %d; logits %016llx\n", sum / (n - 1 - from), n - 1 - from, hit, n - 1 - from, (unsigned long long)hash);
    } else if (mode == "--bits") {
        const int want = std::min(16, n - 1), back = std::min(48, n - 1);
        std::vector<float> ref;
        int bad = 0, arms = 0;
        if (!ref_file.empty()) if (std::ifstream f(ref_file, std::ios::binary); f) { ref.resize((size_t)want * VOCAB); f.read((char*)ref.data(), ref.size() * 4); if (!f) throw std::runtime_error(ref_file + ": too short"); }
        struct Arm { const char* what; int chunk, last; bool other; };
        for (const Arm& a : {Arm{"chunks of 2,048, last 16 rows as a step", 2048, 16, false}, {"chunks of 64", 64, 0, false}, {"chunks of 600", 600, 0, false}, {"chunks of 2,048", 2048, 0, false}, {"chunks of 1,515, last one of 42", 1515, 0, false},
                             {"chunks of 777, last 48 rows beside another conversation", 777, 48, true},
                             {"last 17 rows as a step, all wanted", 2048, 17, false}, {"last 24 rows", 2048, 24, false}, {"last 25 rows", 2048, 25, false}, {"last 32 rows", 2048, 32, false}, {"last 40 rows", 2048, 40, false},
                             {"last row", 2048, 1, false}, {"last 2 rows", 2048, 2, false}, {"last 3 rows", 2048, 3, false}, {"last 5 rows", 2048, 5, false}, {"last 8 rows", 2048, 8, false}, {"last 9 rows", 2048, 9, false}, {"last 10 rows", 2048, 10, false}, {"last 12 rows", 2048, 12, false}, {"last 15 rows", 2048, 15, false}}) {
            if (!a.last && n % a.chunk && n % a.chunk < want) continue;   // the last chunk has fewer rows than are compared
            e.poison();                                       // nothing may depend on what was in the pages before
            if (!e.grow(0, n) || !e.grow(1, n)) throw std::runtime_error("no room");
            const int last = a.last ? std::min(a.last, back) : 0;
            const float* z;
            const int got = last && last < want ? last : want;   // logits to compare
            if (!last) feed(0, 0, n, a.chunk, want), z = e.logits(0, want);   // (a last chunk of fewer rows gives fewer logits: sizes are chosen so that it does not)
            else {
                feed(0, 0, n - last, a.chunk, 0);
                if (a.other) { feed(1, 0, n / 3, a.chunk, 0); e.forward({{1, n / 3, ids.data() + n / 3, 7, 3}, {0, n - last, ids.data() + n - last, last, want}}); z = e.logits(3, want); }
                else { const int all = last > 16 ? last : got; e.forward({{0, n - last, ids.data() + n - last, last, all}}), z = e.logits(all - got, got); }
            }
            if (ref.empty()) {
                ref.assign(z, z + (size_t)want * VOCAB);
                if (!ref_file.empty()) std::ofstream(ref_file, std::ios::binary).write((const char*)ref.data(), ref.size() * 4), printf("reference written: %s\n", ref_file.c_str());
            }
            long d = 0;
            const size_t skip = (size_t)(want - got) * VOCAB, count = (size_t)got * VOCAB;
            for (size_t i = 0; i < count; i++) d += memcmp(&ref[skip + i], &z[i], 4) != 0;
            printf("%-58s %ld of %zu logits differ  %s\n", a.what, d, count, d ? "FAILED" : "OK"), fflush(stdout);
            if (d) {                                         // which rows: the first thing to know about a fault
                printf("    rows that differ (of %d):", got);
                for (int r = 0; r < got; r++) if (memcmp(&ref[skip + (size_t)r * VOCAB], &z[(size_t)r * VOCAB], (size_t)VOCAB * 4)) printf(" %d", r);
                printf("\n");
            }
            arms++, bad += d != 0;
            e.truncate(0, 0), e.truncate(1, 0);
        }
        // a kept point: positions [0, at) from one piece, then the rest in one piece; moved: into another slot, shared pages and the window
        // through host memory, while the first slot has gone on
        for (int moved = 0; moved < 3; moved++) for (int at : {700, 1024, 1333}) {
            e.poison();
            if (at >= n - want || !e.grow(0, n)) continue;
            const int to = std::min(n, 2048);
            int slot = 0;
            if (moved == 2) feed(0, 0, at, e.max_rows(), 0), e.grow(1, 600), e.displace();   // its pages lie elsewhere now
            else if (moved) {
                feed(0, 0, to, e.max_rows(), 0);
                std::vector<char*> u;
                while ((int)u.size() < Engine::win_units()) { char* p = e.host_slab(false); for (int i = 0; i < Engine::SLAB_UNITS; i++) u.push_back(p + i * Engine::UNIT_AT); }
                e.save_window(0, at, u);
                if (!e.fork(0, 1, at) || !e.grow(1, n)) throw std::runtime_error("no room");
                e.load_window(1, at, u);
                slot = 1;
            } else feed(0, 0, at, e.max_rows(), 0);
            feed(slot, at, n, e.max_rows(), want);
            const float* z = e.logits(0, want);
            long d = 0;
            for (size_t i = 0; i < ref.size(); i++) d += memcmp(&ref[i], &z[i], 4) != 0;
            printf("from a kept point at %4d%-34s %ld of %zu logits differ  %s\n", at, moved == 2 ? ", its pages moved" : moved ? ", in another slot" : "", d, ref.size(), d ? "FAILED" : "OK"), fflush(stdout);
            arms++, bad += d != 0;
            e.copies_done(), e.truncate(0, 0), e.truncate(1, 0);
        }
        // a tree of drafts: the last 16 tokens as a path through several branches, beside wrong ones; then its first ten tokens accepted, the rest as a step
        for (int back = 0; back < (n >= 700 ? 2 : 0); back++) {
            e.poison();
            if (!e.grow(0, n + DRAFTS) || !e.grow(1, n)) throw std::runtime_error("no room");
            feed(0, 0, n - 16, e.max_rows(), 0), feed(1, 0, n / 2, e.max_rows(), 0);
            const int* t = ids.data() + n - 16;
            std::vector<int> in, parent;
            const std::vector<int> path = branches_of(t, in, parent);
            const int m = (int)in.size();
            // back: only one run; else another conversation's rows in front of it, a tree too
            const int two[4] = {ids[n / 2], ids[n / 2 + 1] ^ 1, ids[n / 2 + 1], ids[n / 2 + 2]}, twop[4] = {-1, 0, 0, 2};
            std::vector<Run> run;
            if (!back) run.push_back({1, n / 2, two, 4, 4, {}, twop});
            run.push_back({0, n - 16, in.data(), m, m, {}, parent.data()});
            e.forward(run);
            const int first = back ? 0 : 4;
            long d = 0;
            const float* z = e.logits(0, first + m);
            for (int i = 0; i < 16; i++) for (int v = 0; v < VOCAB; v++) d += want == 16 && memcmp(&ref[(size_t)i * VOCAB + v], &z[(size_t)(first + path[i]) * VOCAB + v], 4) != 0;
            if (back) e.accept({path[9]}); else e.accept({3, first + path[9]});
            e.forward({{0, n - 6, t + 10, 6, 6}});
            z = e.logits(0, 6);
            long d2 = 0;
            for (size_t i = 0; i < (size_t)6 * VOCAB; i++) d2 += want == 16 && memcmp(&ref[(size_t)10 * VOCAB + i], &z[i], 4) != 0;
            printf("%-58s %ld and, behind an accepted branch, %ld logits differ  %s\n", back ? "a tree of drafts alone" : "a tree of drafts beside another one", d, d2, d + d2 ? "FAILED" : "OK"), fflush(stdout);
            arms++, bad += d + d2 != 0;
            e.truncate(0, 0), e.truncate(1, 0);
        }
        // steering: a step of up to 32 rows (three cards: launches of its own) against the same rows inside a step of 40, all 40 steered
        // Two vectors, loaded once (a recorded step keeps the address of what it was recorded with): 0 values within +-1, for mode 1 (its direction is taken out) of length 1; 1 ones
        {
            const size_t M = (size_t)LAYERS * HID;
            std::vector<float> v(4 * M, 1.f);
            for (size_t i = 0; i < 2 * M; i++) v[i] = (float)((int)((uint32_t)i * 2654435761u >> 24) - 128) / 128.f;
            for (int l = 0; l < LAYERS; l++) { float* u = v.data() + M + (size_t)l * HID; double s = 0; for (int i = 0; i < HID; i++) s += (double)u[i] * u[i]; for (int i = 0; i < HID; i++) u[i] = (float)(u[i] / sqrt(s)); }
            e.set_vectors(v, 2);
        }
        if (n >= 100) for (const auto& [k, mode] : {std::pair{8, 0}, {12, 1}, {16, 0}, {16, 1}, {24, 0}, {24, 1}, {32, 1}}) {
            SteerRow st;
            st.vec = 0, st.mode = mode, st.lo = 3, st.hi = LAYERS - 5, st.scale = mode ? 1.f : 0.5f;
            std::vector<float> want40;
            long d = 0, plain = 0;
            for (int parts = 0; parts < 2; parts++) {
                e.poison();
                if (!e.grow(0, n)) throw std::runtime_error("no room");
                feed(0, 0, n - 40, 2048, 0);
                const int* t = ids.data() + n - 40;
                if (parts) e.forward({{0, n - 40, t, 40 - k, 40 - k, st}}), e.forward({{0, n - k, t + 40 - k, k, k, st}}); else e.forward({{0, n - 40, t, 40, 40, st}});
                const float* z = e.logits(parts ? 0 : 40 - k, k);
                if (!parts) want40.assign(z, z + (size_t)k * VOCAB);
                else for (size_t i = 0; i < want40.size(); i++) d += memcmp(&want40[i], &z[i], 4) != 0;
                if (k <= want) for (size_t i = 0; i < want40.size(); i++) plain += parts && memcmp(&ref[(size_t)(want - k) * VOCAB + i], &z[i], 4) != 0;
                e.truncate(0, 0);
            }
            const bool ok = !d && (k > want || plain);        // (and the vector does something)
            printf("steered (%s), the last %2d of 40 rows as a step%-9s %ld of %zu logits differ  %s\n", mode ? "out" : "add", k, "", d, want40.size(), ok ? "OK" : "FAILED"), fflush(stdout);
            arms++, bad += !ok;
        }
        // rows whose residual overflows must be reported, the others of the same step not
        if (!e.grow(0, 16) || !e.grow(1, 16)) throw std::runtime_error("no room");
        SteerRow st;
        st.vec = 1, st.lo = 10, st.hi = 10, st.scale = 1e30f;
        e.forward({{0, 0, ids.data(), 8, 8}, {1, 0, ids.data(), 8, 8, st}});
        std::vector<SampleRow> sr = rule({}, 0, 16, true);
        for (int j = 0; j < 16; j++) sr[j].it = j % 2 ? 1.f : 0.f;
        const std::vector<int> lost = e.choose(sr);
        int wrong = 0;
        for (int j = 0; j < 16; j++) wrong += (lost[j] < 0) != (j >= 8);
        printf("%-58s %d of 16 rows wrong  %s\n", "8 rows with an overflow beside 8 good ones, reported", wrong, wrong ? "FAILED" : "OK");
        arms++, bad += wrong != 0;
        e.truncate(0, 0), e.truncate(1, 0);
        printf("arms that fail: %d of %d\n", bad, arms);
        return bad ? 1 : 0;
    } else if (mode == "--kl") {
        std::ifstream list(out + "/cases.txt");
        std::string name, file;
        int np = 0, bad = 0, texts = 0;
        while (list >> name >> np >> file) {
            std::ifstream f(out + "/" + file);
            std::string all((std::istreambuf_iterator<char>(f)), {});
            const std::vector<int> t = numbers(all);
            const int to = (int)t.size() - 1, first = np - 1, m = to - first;                // rows first .. to - 1: what they say about the tokens behind the prompt
            if (np < 1 || m < 1) throw std::runtime_error(out + "/" + file + ": no text behind the prompt");
            if (!e.grow(0, to + 64)) throw std::runtime_error("no room");
            for (int p = 0; p < first; p += e.max_rows()) e.forward({{0, p, t.data() + p, std::min(e.max_rows(), first - p), 0}});
            std::vector<float> z((size_t)m * VOCAB), y(z.size());
            for (int i = 0; i < m; i++) e.forward({{0, first + i, t.data() + first + i, 1, 1}}), memcpy(&z[(size_t)i * VOCAB], e.logits(0, 1), VOCAB * 4);
            auto save = [&](const std::string& what, const std::vector<float>& v) {
                const std::string path = out + "/" + name + "." + tag + what + ".f32";
                std::ofstream o(path, std::ios::binary);
                if (!o.write((const char*)v.data(), v.size() * 4)) throw std::runtime_error(path + ": cannot be written");
            };
            save("", z);
            printf("%s: %d + %d tokens", name.c_str(), np, m);
            for (const char* way : {"chain", "tree", "chunk"}) {
                const std::string w = way;
                for (int i = 0; i < m;) {
                    const int k = std::min(w == "chunk" ? 48 : 16, m - i), p = first + i;
                    if (w == "chunk") {                       // 600 or 1,500 rows (as many as a step may have), the last ones wanted: the kernels of a prompt
                        const int from = std::max(0, p + k - std::min(e.max_rows(), i / 48 % 2 ? 1500 : 600));
                        e.truncate(0, from);
                        if (!e.grow(0, to + 64)) throw std::runtime_error("no room");
                        e.forward({{0, from, t.data() + from, p + k - from, k}});
                        memcpy(&y[(size_t)i * VOCAB], e.logits(0, k), (size_t)k * VOCAB * 4);
                    } else if (w == "tree" && k == 16 && seg_tiles(true, p) == seg_tiles(true, p + 15)) {
                        std::vector<int> in, parent;
                        const std::vector<int> path = branches_of(t.data() + p, in, parent);
                        e.forward({{0, p, in.data(), (int)in.size(), (int)in.size(), {}, parent.data()}});
                        const float* r = e.logits(0, (int)in.size());
                        for (int j = 0; j < 16; j++) memcpy(&y[(size_t)(i + j) * VOCAB], r + (size_t)path[j] * VOCAB, VOCAB * 4);
                        e.accept({path[15]});
                    } else {
                        e.forward({{0, p, t.data() + p, k, k}});
                        memcpy(&y[(size_t)i * VOCAB], e.logits(0, k), (size_t)k * VOCAB * 4);
                    }
                    i += k;
                }
                long d = 0;
                for (size_t i = 0; i < z.size(); i++) d += memcmp(&z[i], &y[i], 4) != 0;
                printf("; %s: %ld of %zu logits differ", way, d, z.size());
                if (d) bad++, save("-" + w, y);
            }
            printf("\n"), fflush(stdout);
            e.truncate(0, 0), texts++;
        }
        printf("%d texts; other bits than by single steps in %d of %d cases\n", texts, bad, 3 * texts);
        if (!texts) throw std::runtime_error(out + "/cases.txt: no texts");
        return bad != 0;
    } else if (mode == "--taps") {
        if (!e.grow(0, n)) throw std::runtime_error("no room");
        std::vector<int> am;
        std::vector<uint16_t> tp;
        for (int p = 0; p < n; p += 64) {
            const int k = std::min(64, n - p);
            e.forward({{0, p, ids.data() + p, k, k}});
            for (int x : e.choose(rule({}, p, k, true))) am.push_back(x);
            const auto t = e.taps(k);
            tp.insert(tp.end(), t.begin(), t.end());
        }
        std::ofstream f(out, std::ios::binary);
        f.write((const char*)am.data(), am.size() * 4), f.write((const char*)tp.data(), tp.size() * 2);
        printf("%s: %d tokens\n", out.c_str(), n);
    } else if (mode == "--turns") {
        // prompts cut from the file: a common beginning of 700 tokens ("system message"), then a part of their own; each turn adds the reply and 150 tokens
        const int N = gen, group = at_once > 0 ? std::min(at_once, N) : N, sys = 700, turns = 3, reply = 60;
        std::vector<std::vector<int>> text[2];                // [reuse][conversation]: all tokens of the replies
        double ttft = 0, dec = 0;
        long long toks = 0, reusedn = 0, promptn = 0;
        int fewest = group;                                   // conversations at once where the pool had no room for the whole group
        for (int reuse = 0; reuse < 2; reuse++) {
            Sessions s(e, c.slots, (size_t)8 << 30);
            std::vector<std::vector<int>> hist(N);
            text[reuse].assign(N, {});
            for (int i = 0; i < N; i++) hist[i].assign(ids.begin(), ids.begin() + sys), hist[i].insert(hist[i].end(), ids.begin() + 800 + 211 * i, ids.begin() + 800 + 211 * i + 900 + 300 * i);
            for (int t = 0; t < turns; t++)
                for (int g0 = 0, g1; g0 < N; g0 = g1) {       // the conversations g0 .. g1 - 1 run at once
                    g1 = std::min(N, g0 + (reuse ? group : 1));
                    if (!reuse) s.forget();
                    std::vector<int> slots(N), left(N, reply);
                    const double tg = now();
                    const bool mix = reuse && beside;
                    auto first = [&](int i, double t1) { text[reuse][i].push_back(s.first(slots[i])), left[i]--; if (reuse) ttft += now() - t1; };
                    std::vector<char> ready(N, 0);
                    for (int i = g0; i < g1; i++) {
                        const double t1 = now();
                        slots[i] = s.begin(hist[i].data(), (int)hist[i].size(), sys, {}, smp);
                        if (slots[i] < 0 && i > g0) { fewest = std::min(fewest, i - g0), g1 = i; break; }   // no room beside the others: it waits until they have ended, as in the server's queue
                        if (slots[i] < 0) throw std::runtime_error("no room for a single conversation");
                        if (reuse) reusedn += s.reused(slots[i]), promptn += hist[i].size();
                        if (mix) continue;
                        if (s.prefill(slots[i], 1 << 30) != 1) throw std::runtime_error("pool full");
                        first(i, t1), ready[i] = 1;
                    }
                    const double t1 = now();
                    for (;;) {
                        std::vector<int> run, sl, wait, ws, d;
                        for (int i = g0; i < g1; i++) if (!ready[i]) wait.push_back(i), ws.push_back(slots[i]);
                        if (!wait.empty()) {
                            s.prefill_multi(ws, 300, d);
                            for (size_t k = 0; k < d.size(); k++) { if (d[k] < 0) throw std::runtime_error("pool full"); if (d[k]) first(wait[k], tg), ready[wait[k]] = 1; }
                        }
                        for (int i = g0; i < g1; i++) if (ready[i] && left[i] > 0) run.push_back(i), sl.push_back(slots[i]);
                        if (run.empty()) { if (wait.empty()) break; continue; }
                        std::vector<std::vector<int>> o;
                        s.step(sl, o);
                        for (size_t k = 0; k < run.size(); k++) {
                            if (o[k].empty()) throw std::runtime_error("a reply ended: " + s.running(sl[k])->fault);
                            for (int x : o[k]) if (left[run[k]]-- > 0) text[reuse][run[k]].push_back(x), toks += reuse;
                        }
                    }
                    if (reuse) dec += now() - t1;
                    for (int i = g0; i < g1; i++) {
                        s.release(slots[i]);
                        // odd conversations: the client leaves the reply's first 20 tokens out ("reasoning"), so the texts part at the prompt's end
                        hist[i].insert(hist[i].end(), text[reuse][i].end() - reply + (i & 1 ? 20 : 0), text[reuse][i].end());
                        hist[i].insert(hist[i].end(), ids.begin() + 100 * (t + 1) + 37 * i, ids.begin() + 100 * (t + 1) + 37 * i + 150);
                    }
                    if (reuse && t == 1) while (s.save_some(64)) {}
                }
            if (reuse) printf("slots opened %lld, brought back from host memory %lld, given up %lld; host memory %.2f GB\n", s.counters[0], s.counters[1], s.counters[2], s.host_used() / 1e9);
            s.forget();
        }
        if (fewest < group) printf("the pool has no room for %d conversations at once: down to %d, the others waited\n", group, fewest);
        int bad = 0;
        for (int i = 0; i < N; i++) if (text[0][i] != text[1][i]) {
            size_t k = 0;
            while (k < text[0][i].size() && text[0][i][k] == text[1][i][k]) k++;
            printf("conversation %d differs at token %zu of %zu\n", i, k, text[0][i].size()), bad++;
        }
        printf("%d of %d conversations differ from the run without reuse; %lld of %lld prompt tokens reused; first token %.1f ms on average; %d replies at once: %.1f tok/s\n", bad, N, reusedn, promptn, ttft / (N * turns), group, toks / dec * 1e3);
        return bad ? 1 : 0;
    } else if (mode == "--gen") {
        std::vector<int> out;
        e.warmup();                                          // as the server does: no graph is built while the clock runs
        const Stats r = reply(ids, out);
        for (int x : out) printf("%d ", x);
        const double made = out.size() - 1.;
        printf("\n%d tokens in %d steps, %.2f per step of %.1f rows; %.1f tok/s; drafting %.2f ms, verifying %.2f ms per step\n", (int)made, r.steps, made / r.steps, (double)r.rows / r.steps, made / r.ms * 1e3, r.draft / r.steps, r.verify / r.steps);
        if (nd) { printf("accepted at place 1 .. %d, given all before were:", DRAFTS); for (int j = 0; j < DRAFTS; j++) printf(r.seen[j] >= 5 ? " %.2f" : " -", (double)r.hit[j] / std::max(1, r.seen[j])); printf("\n"); }
    } else if (mode == "--arms") {
        std::vector<Arm> arms;
        { std::istringstream f(list); for (std::string w; std::getline(f, w, ';');) arms.push_back(arm_of(w)); }
        struct Sum { Stats s; double tokens = 0.; int same = 0, runs = 0; };
        std::vector<Sum> sum(arms.size());
        const float warm = smp.temperature;
        const bool deep0 = deep_prices;
        const FrontSet front0 = e.front_set();
        if (!e.can_front()) for (const Arm& a : arms) if (a.front > 0) throw std::runtime_error("--arms: front: three cards with all weights, not GLIMMER_FRONT=0");
        if (twin && arms.size() == 2) twin_a = arms[0].t, twin_b = arms[1].t, twin_rows = GRAPH_ROWS, arms.resize(1);
        else if (twin && (arms.size() != 1 || arms[0].name != "-")) throw std::runtime_error("--twin: --arms \"A;B\" (A under test, B the reference), or \"-\"");
        const int na = (int)arms.size();
        std::ifstream f(ids_file);
        std::string line;
        int turn = 0, bad = 0;
        for (const Arm& a : arms) e.tune(a.t), e.warmup();
        printf("prompt | temperature | arm | tok/s | tokens per step | rows | drafting ms | verifying ms | text\n");
        for (int k = 0; std::getline(f, line); k++) {
            const std::vector<int> t = numbers(line);
            if (t.size() < 2) continue;
            const int np = (int)t.size(), last = std::min(np, 256), base = np - last;   // every arm computes the prompt's last rows again; the K and V before them are those of the start's settings
            e.tune({}), e.truncate(0, 0);
            if (!e.grow(0, np + gen + 64)) throw std::runtime_error("no room");
            for (int p = 0, m; p < base; p += m) { m = std::min(e.max_rows(), base - p), e.forward({{0, p, t.data() + p, m, 0}}); if (nd) e.context({{0, p + m, -1, 0, m}}); }
            for (int way = 0; way < (warm > 0.f ? 2 : 1); way++) {
                std::map<int, std::vector<int>> text;       // by the segments: the first one of an arm with so many
                smp.temperature = way ? warm : 0.f;
                for (int r = 0; r < rounds; r++, turn++) for (int i = 0; i < na; i++) {
                    const int j = turn & 1 ? na - 1 - i : i;
                    const Arm& a = arms[j];
                    FrontSet fs = front0;
                    if (a.front >= 0) fs.chunks = a.front > 0, fs.steps = a.front == 1;
                    e.set_front(fs), e.tune(a.t), deep_prices = a.deep < 0 ? deep0 : a.deep, price = step_table(e.cards(), false, 1);
                    for (double& d : price.draft) if (d > 0.) d += a.draft;
                    e.truncate(0, base);
                    if (!e.grow(0, np + gen + 64)) throw std::runtime_error("no room");
                    if (nd) e.draft({{0, np, t.back(), 0, 0}}), e.draft_wait();   // its pass is recorded before the clock runs
                    e.forward({{0, base, t.data() + base, last, 1}});
                    std::vector<int> made = e.choose(rule(smp, np - 1, 1));
                    const Stats s = follow(made, np, count(0, last), t);
                    const double m = made.size() - 1.;
                    made.resize(std::min((int)made.size(), gen));
                    const auto& first = text.emplace(a.t.segs, made).first->second;
                    const bool same = first == made;
                    printf("%d | %g | %s | %.1f | %.2f | %.1f | %.2f | %.2f | %s\n", k, smp.temperature, a.name.c_str(), m / s.ms * 1e3, m / s.steps, (double)s.rows / s.steps, s.draft / s.steps, s.verify / s.steps, same ? "same" : "ANOTHER ONE"), fflush(stdout);
                    Sum& u = sum[j];
                    u.tokens += m, u.s.steps += s.steps, u.s.rows += s.rows, u.s.ms += s.ms, u.s.draft += s.draft, u.s.verify += s.verify, u.same += same, u.runs++, bad += !same;
                }
            }
        }
        if (twin) printf("--twin %d: %ld of %ld rounds of up to %d rows differ\n", twin, twins_bad, twins, twin_rows), bad += twins_bad > 0;
        printf("rounds of all arms by rows:");
        for (int i = 1; i < 17; i++) if (by_rows[i]) printf("  %d-%d: %ld", 4 * i - 3, 4 * i, by_rows[i]);
        printf("\narm | tok/s | tokens per step | rows | drafting ms | verifying ms | same texts\n");
        for (int j = 0; j < na; j++) { const Sum& u = sum[j]; const double n = std::max(1, u.s.steps); printf("%s | %.1f | %.3f | %.2f | %.3f | %.3f | %d of %d\n", arms[j].name.c_str(), u.tokens / u.s.ms * 1e3, u.tokens / n, u.s.rows / n, u.s.draft / n, u.s.verify / n, u.same, u.runs); }
        return bad ? 1 : 0;
    } else if (mode == "--anchors") {
        // the drafter at every position of a reply, for replays of draft policies on the host (tools/glimmer/draft_replay.py). One prompt per line of FILE
        std::ifstream f(ids_file);
        std::string line;
        for (int k = 0; std::getline(f, line); k++) {
            std::vector<int> t = numbers(line);
            if (t.size() < 2) continue;
            const int np = (int)t.size();
            std::vector<int> made;
            const Stats r = reply(t, made);
            t.insert(t.end(), made.begin(), made.end());
            const int all = (int)t.size();
            std::ofstream o(out + "/" + std::to_string(k) + ".anc", std::ios::binary);
            const int head[6] = {np, all, (int)sizeof(Choices), (int)smp.seed, (int)(smp.temperature * 1000.f), r.steps};
            o.write((const char*)head, sizeof head), o.write((const char*)t.data(), t.size() * 4);
            std::ofstream w = rows ? std::ofstream(out + "/" + std::to_string(k) + ".rows", std::ios::binary) : std::ofstream();   // (`open` is a macro of the Windows layer)
            // the reply again in steps of 64 rows; the block at the text's token p + 1 has the rows up to p as context
            for (int p = np - 1; p + 1 < all; p += 64) {
                const int n = std::min(64, all - 1 - p);
                e.forward({{0, p, t.data() + p, n, n}});
                for (int j = 0; j < n; j++) {
                    e.draft({{0, p + j + 1, t[p + j + 1], j, 1}});
                    o.write((const char*)e.draft_wait(), sizeof(Choices));
                    if (rows && (p + j) % 4 == 0) { const auto x = e.draft_rows(); w.write((const char*)x.data(), x.size()); }
                }
            }
            printf("prompt %d: %d + %d tokens, %.2f per step of %.1f rows, %.1f tok/s\n", k, np, all - np, (made.size() - 1.) / r.steps, (double)r.rows / r.steps, (made.size() - 1.) / r.ms * 1e3), fflush(stdout);
            e.truncate(0, 0);
        }
    } else if (mode == "--many") {
        // N conversations at once, prompts: the lines of FILE in turn. Timed while all of them run; then each text's hash, which must not depend on N
        std::ifstream f(ids_file);
        std::string line;
        std::vector<std::vector<int>> prompt, text(at_once);
        while (std::getline(f, line)) { std::vector<int> v; const char* p = line.c_str(); char* q; for (long x; (x = strtol(p, &q, 10)), q != p; p = q) v.push_back((int)x); if (v.size() > 1) prompt.push_back(v); }
        Sessions s(e, c.slots, (size_t)1 << 30);
        std::vector<int> slot;
        for (int i = 0; i < at_once; i++) {
            const std::vector<int>& v = prompt[i % prompt.size()];
            Sampling m = smp;
            m.seed += i / prompt.size();
            slot.push_back(s.begin(v.data(), (int)v.size(), 0, {}, m));
            if (slot[i] < 0 || s.prefill(slot[i], 1 << 30) != 1) throw std::runtime_error("no room");
            text[i].push_back(s.first(slot[i])), s.set_limit(slot[i], gen - 1);
        }
        long tokens = 0, steps = 0, rows = 0;
        const double t1 = now();
        double all = 0;
        std::vector<char> over(at_once, 0);
        for (int left = at_once; left;) {
            std::vector<int> run, who;
            for (int i = 0; i < at_once; i++) if (!over[i]) run.push_back(slot[i]), who.push_back(i);
            long had = 0, has = 0;
            for (int i : run) had += s.running(i)->drafted + s.running(i)->looked;
            std::vector<std::vector<int>> o;
            s.step(run, o);
            for (int i : run) has += s.running(i)->drafted + s.running(i)->looked;
            if (left == at_once) { steps++, rows += has - had + left; for (const auto& t : o) tokens += t.size(); }
            for (size_t k = 0; k < run.size(); k++) {
                std::vector<int>& t = text[who[k]];
                t.insert(t.end(), o[k].begin(), o[k].end());
                if (o[k].empty() || (int)t.size() >= gen || t.back() == END_OF_TEXT || t.back() == END_OF_TURN) { if (left == at_once) all = now() - t1; over[who[k]] = 1, left--; }
            }
        }
        printf("%d conversations at once: %.1f tok/s together, %.1f each; %.2f tokens and %.1f rows per step of %.2f ms (%ld steps); hashes", at_once, tokens / all * 1e3, tokens / all * 1e3 / at_once, (double)tokens / steps, (double)rows / steps, all / steps, steps);
        for (const auto& t : text) { uint64_t h = 1; for (int x : t) h = mix64(h * 31 + (uint64_t)x); printf(" %06x", (unsigned)(h & 0xffffff)); }
        printf("\nhost in a step: %.3f ms from the drafts to the step's launch, %.3f ms from its tokens to the drafts' launch (%.0f steps)\n", s.host_s[0] / s.host_s[2] * 1e3, s.host_s[1] / s.host_s[2] * 1e3, s.host_s[2]);
    } else if (mode == "--together") {
        return together_mode(e, ids, depths, tg_convs, tg_each);
    } else if (mode == "--together-many") {
        std::vector<std::vector<int>> prompt;
        { std::ifstream f(ids_file); for (std::string l; std::getline(f, l);) { const std::vector<int> v = numbers(l); if (v.size() > 1) prompt.push_back(v); } }
        std::vector<int> prefix;
        if (behind > 0) { std::ifstream f(long_file); for (std::string l; std::getline(f, l) && (int)prefix.size() < behind;) for (int v : numbers(l)) prefix.push_back(v); if ((int)prefix.size() < behind) throw std::runtime_error("--long: fewer tokens than --behind"); prefix.resize(behind); }
        std::vector<std::string> arms;
        { std::istringstream f(tg_arms); for (std::string w; std::getline(f, w, ';');) arms.push_back(w); }
        const int usual = draft_pack;
        draft_pack = pass_blocks > 8, e.warmup(), draft_pack = usual;   // the packed passes are recorded before the clock runs
        return together_many(e, c.slots, prompt, prefix, tg_convs, arms, gen, smp, rounds, each_prompt);
    } else if (mode == "--pairs") {
        std::vector<Arm> arms;
        { std::istringstream f(list); for (std::string w; std::getline(f, w, ';');) arms.push_back(arm_of(w)); }
        const int base = n / 512 * 512, W = 16;               // as below: the text's pages again and again; rows whose logits are compared
        if (!e.grow(0, base)) throw std::runtime_error("no room");
        feed(0, 0, base, 2048, 0);
        const FrontSet front0 = e.front_set();
        if (!e.can_front()) for (const Arm& a : arms) if (a.front > 0) throw std::runtime_error("--tune: front: three cards with all weights, not GLIMMER_FRONT=0");
        int bad = 0, all = 0;
        for (int H : depths) {
            const int at = base + (std::max(H, base) - base) / 4096 * 4096;
            e.repeat(0, base, at);
            if (!e.grow(0, at + e.max_rows())) throw std::runtime_error("no room");
            for (int k : sizes) {
                std::vector<double> best(arms.size(), 1e30);
                std::vector<float> ref;
                for (int r = 0; r <= rounds; r++) for (size_t i = 0; i < arms.size(); i++) {   // the first round is not timed
                    FrontSet fs = front0;
                    if (arms[i].front >= 0) fs.chunks = arms[i].front > 0, fs.steps = arms[i].front == 1;
                    e.set_front(fs), e.tune(arms[i].t);
                    for (int q = 0; q < (r ? 2 : 1); q++) { e.sync(), t0 = now(), e.forward({{0, at, ids.data(), k, W}}), e.sync(); if (r) best[i] = std::min(best[i], now() - t0); }
                    if (r) continue;
                    const float* z = e.logits(0, W);
                    if (ref.empty()) { ref.assign(z, z + (size_t)W * VOCAB); continue; }
                    const bool d = memcmp(ref.data(), z, ref.size() * 4) != 0;
                    all++, bad += d;
                    if (d) printf("OTHER LOGITS: %d rows at %d, %s\n", k, at, arms[i].name.c_str());
                }
                printf("%7d %5d rows ", at, k);
                for (size_t i = 0; i < arms.size(); i++) printf("  %s: %8.2f ms", arms[i].name.c_str(), best[i]);
                printf("\n"), fflush(stdout);
            }
        }
        printf("PAIRS: %d of %d cases with other logits\n", bad, all);
        return bad != 0;
    } else if (mode == "--fronts") {
        if (!e.can_front() && kinds != "small") { fprintf(stderr, "no fronts: three cards with all weights, not GLIMMER_FRONT=0\n"); return 2; }
        const FrontSet usual = e.front_set();
        const int base = n / 512 * 512, W = 16;               // the text's pages, again and again up to a history; rows whose logits are compared
        if (!e.grow(0, base)) throw std::runtime_error("no room");
        feed(0, 0, base, 2048, 0);
        const bool few = kinds.find("few") != std::string::npos;   // then with the usual limits, too
        struct Arm { std::string what; FrontSet s; bool cold; };
        auto arm = [&](const std::string& what, const std::function<void(FrontSet&)>& f, bool cold = false) { FrontSet s = usual; s.chunks = 1, s.steps = 1; if (!few) s.least = s.least_step = s.step_work = 0; f(s); return Arm{what, s, cold}; };
        auto off = [](FrontSet& s) { s.chunks = s.steps = 0; };
        int bad = 0, all = 0;
        for (int H : depths) {
            const int at = base + (std::max(H, base) - base) / 4096 * 4096;   // the rings' places match
            e.repeat(0, base, at);
            if (!e.grow(0, at + 2048)) throw std::runtime_error("no room");
            // forward of k rows behind the history; every arm starts from the same tiles: the windows hold the same rows, and an arm writes only what the next one writes again
            auto run = [&](const std::vector<Arm>& v, int k, int reps) {
                std::vector<float> ref;
                for (const Arm& a : v) {
                    e.set_front(a.s);
                    double best = 1e30;
                    const int want = k > 64 ? W : k;         // steps as replies have them: every row wanted, as a graph
                    if (!a.cold) for (int r = 0; r < (k > 64 ? 1 : 2); r++) e.forward({{0, at, ids.data(), k, want}}), e.sync();   // the copies are there, the graph is recorded
                    for (int r = 0; r < reps; r++) {
                        if (a.cold) e.forget_copies();
                        e.sync(), t0 = now(), e.forward({{0, at, ids.data(), k, want}}), e.sync(), best = std::min(best, now() - t0);
                    }
                    const float* z = e.logits(0, want);
                    long d = 0;
                    if (ref.empty()) ref.assign(z, z + (size_t)want * VOCAB); else d = memcmp(ref.data(), z, ref.size() * 4) != 0;
                    bad += d, all++;
                    printf("%7d %5d rows  %-34s %8.2f ms  %s%s\n", at, k, a.what.c_str(), best, k > 64 ? e.front_text().c_str() : "", d ? "   OTHER LOGITS" : ""), fflush(stdout);
                }
            };
            for (int k : sizes) {
                if (kinds.find("chunks") != std::string::npos) {
                    std::vector<Arm> v{arm("off", off), arm("on", [](FrontSet&) {})};
                    for (int h : few ? std::vector<int>{} : std::vector<int>{6, 8, 10, 12, 14}) v.push_back(arm("halves " + std::to_string(h), [h](FrontSet& s) { s.halves = h; }));
                    v.push_back(arm("off again", off));
                    run(v, k, k > 1000 ? 2 : 3);
                }
                if (kinds.find("cold") != std::string::npos) run({arm("off", off), arm("on, no copies yet", [](FrontSet&) {}, true), arm("on", [](FrontSet&) {})}, k, 2);
            }
            if (kinds.find("many") != std::string::npos) for (int k : sizes) {   // a chunk of four conversations with histories of 1/4 to 4/4
                std::vector<Run> v;
                for (int s = 0; s < 4; s++) {
                    const int pos = base + (std::max(at * (s + 1) / 4, base) - base) / 4096 * 4096;
                    if (s < 3) { e.truncate(s + 1, 0); if (!e.fork(0, s + 1, base) || !e.grow(s + 1, base)) throw std::runtime_error("no room"); e.repeat(s + 1, base, pos); if (!e.grow(s + 1, pos + k)) throw std::runtime_error("no room"); }
                    v.push_back({s < 3 ? s + 1 : 0, s < 3 ? pos : at, ids.data(), k / 4, 4});
                }
                std::vector<float> ref;
                for (const Arm& a : {arm("4 conversations, off", off), arm("4 conversations, on", [](FrontSet&) {}), arm("4 conversations, off again", off)}) {
                    e.set_front(a.s);
                    double best = 1e30;
                    e.forward(v);
                    for (int r = 0; r < 3; r++) e.sync(), t0 = now(), e.forward(v), e.sync(), best = std::min(best, now() - t0);
                    const float* z = e.logits(0, W);
                    long d = 0;
                    if (ref.empty()) ref.assign(z, z + (size_t)W * VOCAB); else d = memcmp(ref.data(), z, ref.size() * 4) != 0;
                    bad += d, all++;
                    printf("%7d %5d rows  %-34s %8.2f ms  %s%s\n", at, k, a.what.c_str(), best, e.front_text().c_str(), d ? "   OTHER LOGITS" : ""), fflush(stdout);
                }
            }
            if (kinds.find("small") != std::string::npos) for (int chunk : {0, 600}) for (int k : {1, 8, 16}) {
                std::vector<double> ms[3];                    // off, on, off
                std::vector<float> ref;
                int d = 0;
                for (int r = 0; r < std::max(rounds, 2); r++) for (int i = 0; i < 3; i++) {
                    FrontSet f = usual;
                    f.chunks = f.steps = i == 1 && e.can_front();
                    e.set_front(f);
                    if (chunk) e.forward({{0, at, ids.data(), chunk, W}});
                    for (int j = 0; j < 9; j++) { e.sync(), t0 = now(), e.forward({{0, at, ids.data(), k, k}}), e.sync(); if (j) ms[i].push_back(now() - t0); }
                    const float* z = e.logits(0, k);
                    if (ref.empty()) ref.assign(z, z + (size_t)k * VOCAB); else d += memcmp(ref.data(), z, ref.size() * 4) != 0;
                }
                bad += d > 0, all++;
                double q[3][3];
                for (int i = 0; i < 3; i++) { std::sort(ms[i].begin(), ms[i].end()); for (int j = 0; j < 3; j++) q[i][j] = ms[i][ms[i].size() * (j + 1) / 4]; }
                printf("%7d %5d rows  %-24s off %7.3f  %s %7.3f  off %7.3f ms (medians of %zu; middle half %.3f to %.3f): %+.3f ms%s\n", at, k, chunk ? "behind a chunk of 600" : "alone", q[0][1], e.can_front() ? "on" : "off", q[1][1], q[2][1], ms[0].size(),
                       q[0][0], q[0][2], q[1][1] - (q[0][1] + q[2][1]) / 2, d ? "   OTHER LOGITS" : ""), fflush(stdout);
            }
            if (kinds.find("steps") != std::string::npos) for (int k : {17, 20, 24, 28, 32, 40, 48, 64}) {
                std::vector<Arm> v{arm("off", off)};
                if (few) v.push_back(arm("on", [](FrontSet&) {}));
                for (int h : few ? std::vector<int>{} : std::vector<int>{12, 13, 14}) v.push_back(arm("halves " + std::to_string(h), [h](FrontSet& s) { s.halves = h; }));
                v.push_back(arm("off again", off));
                run(v, k, 5);
            }
        }
        printf("FRONTS: %d of %d arms with other logits; copies on card 1: %.2f GB\n", bad, all, e.copies_bytes() / 1e9);
        return bad != 0;
    } else if (mode == "--deep") {
        const int tail = std::min(n - 512, 4096), base = (n - tail) / 512 * 512, d0 = std::max(base, base + (deep - n) / 4096 * 4096);   // the rings' places match
        if (!e.grow(0, base)) throw std::runtime_error("no room");
        for (int p = 0; p < base; p += 2048) { const int k = std::min(2048, base - p); e.forward({{0, p, ids.data() + p, k, 0}}); }
        e.repeat(0, base, d0);
        const int end = d0 + n - base;                       // of the prompt
        if (!e.grow(0, end + gen + 64)) throw std::runtime_error("no room");
        auto at = [&](int p) { return ids.data() + base + p - d0; };
        for (int p = d0; p < end;) {
            const int k = std::min(2048, end - p);
            e.sync(), t0 = now();
            e.forward({{0, p, at(p), k, p + k == end}});
            e.sync();
            printf("chunk of %4d tokens at %6d: %8.1f ms, %6.0f tok/s\n", k, p, now() - t0, k / (now() - t0) * 1e3), fflush(stdout);
            if (p + k < end) e.context({{0, p + k, -1, 0, k}});
            p += k;
        }
        std::vector<int> out = e.choose(rule(smp, end - 1, 1));
        // the same row as part of steps: time, and the same token
        for (int k : {600, 1, 8, 16, 32, 64}) {
            double best = 1e30;
            for (int r = 0; r < 3; r++) { e.sync(), t0 = now(); e.forward({{0, end - k, at(end - k), k, k <= 64 ? k : 1}}); e.sync(); best = std::min(best, now() - t0); }
            const std::vector<int> x = e.choose(rule(smp, end - std::min(k, 64), k <= 64 ? k : 1));
            printf("%3d rows at %6d: %7.2f ms%s\n", k, end - k, best, x.back() == out[0] ? "" : "   ANOTHER TOKEN"), fflush(stdout);
        }
        if (gen > 0) {
            e.forward({{0, end - 64, at(end - 64), 64, 64}});
            const Stats r = follow(out, end, count(0, 64), ids);
            printf("%d tokens in %d steps at %d: %.1f tok/s, %.2f ms per step\nTEXT", (int)out.size() - 1, r.steps, end, (out.size() - 1) / r.ms * 1e3, r.ms / r.steps);
            for (int x : out) printf(" %d", x);
            printf("\n");
        }
    } else {
        if (!e.grow(0, n + 256)) throw std::runtime_error("no room");
        for (int chunk : sizes) {
            if (chunk > n) continue;
            double best = 1e30;
            const int at = (n - chunk) / 2048 * 2048;
            if (chunk == 2048) feed(0, 0, at, 2048, 0);
            for (int r = 0; r < 3; r++) { e.sync(); t0 = now(); e.forward({{0, at, ids.data() + at, chunk, 1}}); e.sync(); best = std::min(best, now() - t0); }
            printf("chunk of %4d tokens at %6d: %7.2f ms, %6.0f tok/s\n", chunk, at, best, chunk / best * 1e3), fflush(stdout);
        }
        auto median = [&](const std::function<void()>& f) { std::vector<double> v; for (int r = 0; r < 7; r++) { e.sync(), t0 = now(); f(), e.sync(); v.push_back(now() - t0); } std::sort(v.begin(), v.end()); return v[3]; };
        if (!list.empty()) {                                  // steps by rows, the arms in turn
            std::vector<Arm> arms;
            { std::istringstream f(list); for (std::string w; std::getline(f, w, ';');) arms.push_back(arm_of(w)); }
            printf("steps at %d, ms by rows (median of 7), the arms in turn\n", n - 64);
            for (int r = 0; r < rounds; r++) for (const Arm& a : arms) {
                e.tune(a.t);
                printf("%-28s", a.name.c_str());
                for (int k : {4, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40}) { auto step = [&] { e.forward({{0, n - 64, ids.data() + n - 64, k, k}}); }; step(), printf(" %d: %.2f", k, median(step)), fflush(stdout); }
                printf("\n");
            }
            return 0;
        }
        printf("steps at %d, ms by rows (median of 7):", n - 64);
        for (int k = 1; k <= 64; k += k < 4 ? 3 : 4) printf(" %d: %.2f", k, median([&] { e.forward({{0, n - 64, ids.data() + n - 64, k, k}}); })), fflush(stdout);
        printf("\ndrafts behind them, ms by conversations, 5 new rows each:");
        for (int k = 1; k <= 8 && e.can_draft(); k++) printf(" %d: %.2f", k, median([&] { std::vector<Block> v; for (int i = 0; i < k; i++) v.push_back({0, n - 40, 1, 5 * i, 5}); e.draft(v); })), fflush(stdout);
        printf("\n");
    }
    return 0;
    };
    int rc = 1;
    std::thread([&] { try { e.use(), rc = work(); } catch (const std::exception& x) { fprintf(stderr, "error: %s\n", x.what()); } }).join();
    return rc;
} catch (const std::exception& x) { fprintf(stderr, "error: %s\n", x.what()); return 1; }
