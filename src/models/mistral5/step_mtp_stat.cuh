// Draft passes: the switches of their forms, what every pass took by kind and rows, the stage table of the last passes (M5_PROF). Piece of engine.cu; bench and test only but
// PassForms. Ledger: bench/results/mistral5/mtp_pass_runs.md.
// - Forms (PassForms, pass_forms()): the first value from the environment, `Engine::pass_set` sets it between two rounds, so that one process runs all arms in turn.
// - Stamps (M5_PASS_STAMP=1 at the start): card 0 writes its clock at the start of a pass's inputs and at every draft into host memory, [tag & 7][PST]. Off: no pointer in the graphs.
// - One engine a process uses these tables (they are static): m5_run and the server's library both do.
constexpr int PST = PSTW;                                    // words per tag: [0] the inputs' launch began, [1 + row] the row's draft is done (ns of card 0's globaltimer)
constexpr int pass_form(int ng) { return ng == 3 ? 7 : 0; }  // measured on three cards only
struct PassForms {
    // M5_PASS_FORM, bits. A pass of one conversation: 1 the rows from host memory (Need) in the launch of put and routed w1, not in one of their own; 2 a pass of one row computes q, k, v with the
    // one-row kernel (no conversion of the inputs in front). Passes over several conversations, up to 8 rows: 4 as 1
    int form = 0;
};
static int env_form(const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; }
static PassForms first_forms(int ng) {
    PassForms f;
    f.form = env_form("M5_PASS_FORM", pass_form(ng));          // bits of a draft pass (7 on three cards, else 0): 1 one conversation: its rows from host memory in the launch of put and routed w1, 2 q / k / v of a one-row pass by the one-row kernel, 4 as 1 for passes over several conversations; 0: all as before
    return f;
}
static PassForms& pass_forms(int ng) {                       // by number of cards: a process may start one engine after another
    static std::array<PassForms, MAXCARDS + 1> f = [] { std::array<PassForms, MAXCARDS + 1> a; for (int n = 0; n <= MAXCARDS; n++) a[n] = first_forms(n); return a; }();
    return f[ng];
}
static bool pass_stamp_on() {
    static const bool on = env_form("M5_PASS_STAMP", 0) != 0;   // 1: card 0 notes the start and the end of every draft pass in host memory, for the times of Engine::pass_stats
    return on;
}
// which: 0 the passes of one conversation (Impl::mt), 1 those of many (Impl::mb). A context has to be current at the first call
static volatile u64* pass_stamps(int which) {
    static volatile u64* p[2] = {nullptr, nullptr};
    static std::mutex mu;
    if (!pass_stamp_on()) return nullptr;
    std::lock_guard<std::mutex> l(mu);
    if (!p[which]) {
        void* q = nullptr;
        CU(cudaHostAlloc(&q, 8 * PST * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(q, 0, 8 * PST * 8);
        p[which] = (volatile u64*)q;
    }
    return p[which];
}

// ---- times. kind: 0 the first pass of a round, 1 a further pass of the chain
struct PassStat { long long n = 0, nc = 0; double host = 0, card = 0, gap = 0, hmin = 1e9, cmin = 1e9; };
static PassStat g_pstat[2][2][MAXR + 1];
static std::vector<std::array<int, 5>>* g_dlog = nullptr;  // every draft read from a batch pass: sequence, its next position, depth, token, probability x 16383
// host: launch call to the last draft read, ms; card: stamps (< 0: none); gap: from the result before (the step, or the pass before) to the launch call
static void pass_note(int path, int kind, int rows, double host, double card, double gap) {
    PassStat& s = g_pstat[path][kind][std::min(rows, MAXR)];
    s.n++, s.host += host, s.gap += gap, s.hmin = std::min(s.hmin, host);
    if (card > 0 && card < 100) s.nc++, s.card += card, s.cmin = std::min(s.cmin, card);
}
static double stamp_ms(const volatile u64* st, unsigned tag, const std::vector<int>& rows) {   // first inputs to the last of these rows' drafts
    if (!st) return -1;
    const volatile u64* q = st + (size_t)(tag & 7) * PST;
    u64 b = q[0], e = 0;
    for (int r : rows) { const u64 v = q[1 + r]; e = std::max(e, v); }
    return e > b ? (double)(e - b) * 1e-6 : -1;
}
std::string Engine::pass_stats(bool clear) {
    static const char* PN[2] = {"one", "many"}; static const char* KN[2] = {"first", "chain"};
    std::string s = "passes: conversations, kind, rows, count; ms from launch call to the last draft read (mean, least); ms on card 0 from the inputs' launch to the last draft (mean, least; -: no stamps); us between the result before and the launch call\n";
    char t[200];
    for (int p = 0; p < 2; p++) for (int k = 0; k < 2; k++) for (int r = 0; r <= MAXR; r++) {
        const PassStat& q = g_pstat[p][k][r];
        if (!q.n) continue;
        if (q.nc) snprintf(t, sizeof t, "  %-4s %-5s %2d %6lld  host %.4f %.4f  card %.4f %.4f  gap %.1f\n", PN[p], KN[k], r, q.n, q.host / q.n, q.hmin, q.card / q.nc, q.cmin, q.gap / q.n * 1e3);
        else snprintf(t, sizeof t, "  %-4s %-5s %2d %6lld  host %.4f %.4f  card - -  gap %.1f\n", PN[p], KN[k], r, q.n, q.host / q.n, q.hmin, q.gap / q.n * 1e3);
        s += t;
    }
    if (clear) for (auto& a : g_pstat) for (auto& b : a) for (auto& c : b) c = PassStat{};
    return s;
}
void Engine::pass_set(int form) { pass_forms(m->ng).form = form; }
void Engine::pass_log(std::vector<std::array<int, 5>>* log) { g_dlog = log; }

// ---- stage tables (M5_PROF): the launches of each of the last PROF_S passes with the blocks that its own graph had
struct PassSlot { std::array<int, 3> key{}; unsigned tag = 0; int rows = 0; bool fill = false, set = false; };
static std::map<std::array<int, 3>, std::vector<Lab>> g_plabs[2][MAXCARDS];
static PassSlot g_pslot[2][PROF_S];
static void pass_slot(int which, unsigned tag, const std::array<int, 3>& key, int rows, bool fill) {
#ifdef M5_PROF
    g_pslot[which][tag % PROF_S] = {key, tag, rows, fill, true};
#endif
}
#ifdef M5_PROF
static void pass_table(const std::vector<Card>& C, int which) {
    constexpr double CEIL = 892.7;
    const int ng = (int)C.size();
    std::vector<std::vector<u64>> lg(ng);
    for (int r = 0; r < ng; r++) {
        if (!C[r].plog) return;
        C[r].use();
        lg[r].resize((size_t)PROF_S * PROF_L * PROF_B * PROF_E);
        CU(cudaMemcpy(lg[r].data(), C[r].plog, lg[r].size() * 8, cudaMemcpyDeviceToHost));
    }
    std::vector<PassSlot> sl;
    for (const PassSlot& x : g_pslot[which]) if (x.set) sl.push_back(x);
    std::sort(sl.begin(), sl.end(), [](const PassSlot& a, const PassSlot& b) { return (int)(a.tag - b.tag) < 0; });
    for (const PassSlot& x : sl) {
        const int s = x.tag % PROF_S;
        auto at = [&](int r, size_t i, int b, int k) { return lg[r][(((size_t)s * PROF_L + i) * PROF_B + b) * PROF_E + k]; };
        const std::vector<Lab>* L[MAXCARDS];
        bool have = true;
        for (int r = 0; r < ng; r++) { auto it = g_plabs[which][r].find(x.key); have &= it != g_plabs[which][r].end(); if (have) L[r] = &it->second; }
        if (!have) continue;
        printf("\npass %u (%s), %d rows%s: us per launch on card 0: span, gap before it, MB, floor = MB / %.1f GB/s, over = span + gap - floor | spans of the cards | exchange: sent, received after the launch's start\n",
               x.tag, which ? "many conversations" : "one conversation", x.rows, x.fill ? ", fill" : "", CEIL);
        double pe[MAXCARDS] = {}, first[MAXCARDS] = {}, sp[MAXCARDS] = {}, gp[MAXCARDS] = {}, fl0 = 0;
        const size_t i0 = which ? 1 : 0;                   // many: the first launch moves the tag while it runs, its marks lie in two slots
        for (size_t i = i0; i < L[0]->size(); i++) {
            double span[MAXCARDS], gap[MAXCARDS], snt = 0, rcv = 0;
            for (int r = 0; r < ng; r++) {
                const Lab& l = (*L[r])[i];
                u64 a = ~0ull, b = 0;
                for (int k = 0; k < std::min(l.blocks, PROF_B); k++) if (at(r, i, k, 0)) a = std::min(a, at(r, i, k, 0)), b = std::max(b, at(r, i, k, 1));
                if (a == ~0ull) { span[r] = gap[r] = 0; continue; }
                span[r] = (double)(b - a) * 1e-3, gap[r] = pe[r] ? ((double)a - pe[r]) * 1e-3 : 0;
                if (!pe[r]) first[r] = (double)a;
                pe[r] = (double)b, sp[r] += span[r], gp[r] += gap[r];
                if (r == 0) {
                    u64 s2 = 0, s3 = 0;
                    for (int k = 0; k < std::min(l.blocks, PROF_B); k++) s2 = std::max(s2, at(0, i, k, 2)), s3 = std::max({s3, at(0, i, k, 3), at(0, i, k, 4), at(0, i, k, 5)});
                    if (s2 > a && s2 < b + 1000000) snt = (double)(s2 - a) * 1e-3;
                    if (s3 > a && s3 < b + 1000000) rcv = (double)(s3 - a) * 1e-3;
                }
            }
            const Lab& l = (*L[0])[i];
            const double fl = l.bytes * 1e-6 / CEIL * 1e3;
            fl0 += fl;
            printf("  %-28s %5d blocks %7.2f %6.2f %7.3f MB %6.2f %7.2f |", l.name.c_str(), l.blocks, span[0], gap[0], l.bytes * 1e-6, fl, span[0] + gap[0] - fl);
            for (int r = 0; r < ng; r++) printf(" %7.2f", span[r]);
            if (snt > 0 || rcv > 0) printf(" | %.2f %.2f", snt, rcv);
            printf("\n");
            for (const Sub& q : l.sub) {                   // a job's blocks: first start, first ready (its wait is over), last ready, last end, after the launch's first start
                u64 st = ~0ull, a = ~0ull, b = ~0ull, c = 0, d = 0;
                for (int k = 0; k < std::min(l.blocks, PROF_B); k++) if (at(0, i, k, 0)) st = std::min(st, at(0, i, k, 0));
                for (int k = q.first; k < std::min(q.first + q.n, PROF_B); k++) if (at(0, i, k, 0)) { const u64 rd = at(0, i, k, 6); a = std::min(a, at(0, i, k, 0)), b = std::min(b, rd), c = std::max(c, rd), d = std::max(d, at(0, i, k, 1)); }
                if (a == ~0ull || !q.n) continue;
                printf("      %-10s %5d blocks  start %7.2f  ready %7.2f .. %7.2f  end %7.2f\n", q.name, q.n, (a - st) * 1e-3, b > st ? (b - st) * 1e-3 : 0., c > st ? (c - st) * 1e-3 : 0., (d - st) * 1e-3);
            }
        }
        printf("  pass %u: card 0 first start to last end %.2f us = spans %.2f + gaps %.2f; bytes at the rate %.2f us; the other cards, us:", x.tag, (pe[0] - first[0]) * 1e-3, sp[0], gp[0], fl0);
        for (int r = 1; r < ng; r++) printf(" %.2f", (pe[r] - first[r]) * 1e-3);
        printf("\n");
    }
}
#endif
void Engine::profile_passes() const {
#ifdef M5_PROF
    m->c[0].use();
    for (const Card& k : m->c) { k.use(); CU(cudaStreamSynchronize(k.s)); }
    if (m->cfg.mtp) pass_table(m->mt, 0), pass_table(m->mb, 1);
#endif
}
