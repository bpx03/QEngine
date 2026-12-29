// Test only (`--check-rows N`): steps with several rows against the same tokens one at a time, bit by bit. Piece of engine.cu.
//   blocks   1 .. 8 rows: the streams of every row after every block, the head input and the choice
//   commit   the state after 0 .. R accepted rows: recurrent state, what the conv needs of the ring, K/V, index keys
//   mixed    rows of two or more sequences of different lengths in one step, partly taken back; all places of Config::rows
//   list     commit() refuses a list that is not complete, and nothing has changed then
//   nan      NaN in one sequence ends that sequence, the others go on as if nothing had happened; after run() too
struct RowsCheck {
    Engine& g; Engine::Impl& e;
    int bad = 0, runs = 0;
    const Shape& sh = e.sh; const int ng = e.ng;
    void verdict(const std::string& name, bool ok, const std::string& note = "") { runs++, bad += !ok; printf("  %-72s %s%s\n", name.c_str(), ok ? "ok" : "FAILED", note.empty() ? "" : (": " + note).c_str()); fflush(stdout); }
    static u64 mix(u64 h, const void* p, size_t n) { const u64* v = (const u64*)p; for (size_t i = 0; i < n / 8; i++) h = (h ^ v[i]) * 1099511628211ull, h ^= h >> 29; return h; }
    std::vector<char> get(Card& k, const void* p, u64 n) { k.use(); std::vector<char> v(n); CU(cudaMemcpy(v.data(), p, n, cudaMemcpyDefault)); return v; }
    // hash of the state of sequence s after n positions, one per kind and card: S, ring, K/V, index keys
    std::array<u64, 4> state(int s, int n) {
        std::array<u64, 4> h{1, 1, 1, 1};
        e.sync_all();
        for (Card& k : e.c) for (size_t b = 0; b < k.L.size(); b++) {
            const Layer& l = k.L[b];
            if (l.S) {
                const u64 sb = (u64)sh.GHC * GV * GK * 4;
                h[0] = mix(h[0], get(k, e.gdp_state(k, l, s), sb).data(), sb);
                for (int o = std::max(0, n - 3); o < n; o++) h[1] = mix(h[1], get(k, e.ring(k, l, s) + (size_t)(o & (HRING - 1)) * sh.NCONV, sh.NCONV * 4).data(), sh.NCONV * 4);
            } else {
                const u64 rb = k.kvb(), ib = k.ixb(), m = k.held(n);
                h[2] = mix(h[2], e.rows(k, l, s, (int)m, false).data(), rb * m);
                auto x = e.rows(k, l, s, (int)m, true);
                if (m & 3) for (int r = m & 3; r < 4; r++) { char* t = x.data() + (m / 4) * 4 * ib; memset(t + r * 128, 0, 128), memset(t + 512 + r * 4, 0, 4); }   // places of later positions
                h[3] = mix(h[3], x.data(), x.size());
            }
        }
        return h;
    }
    // Page 0 of the pool holds the spare sequence's K/V rows, of which a step writes only position 0; every attention with nothing selected reads it. All other bytes stay zero as pool_init() left
    // them, also those of the pages 1 .. sr - 1 (K/V in host memory: the pool deals them out, the engine's own sequences do not get them): else a state was written there
    void page0() {
        std::string note;
        e.sync_all();
        for (Card& k : e.c) {
            auto v = get(k, k.pool, (u64)e.sr * k.pb);
            auto clear = [&](const char* p, u64 n) { memset(v.data() + (p - k.pool), 0, n); };
            bool nan = false;                                // bf16 rows: a NaN or Inf in the row that attention reads is one in every conversation
            auto finite = [&](const char* p, u64 n) { const unsigned short* q = (const unsigned short*)(v.data() + (p - k.pool)); for (u64 i = 0; k.form == KV_BF16 && i < n / 2; i++) nan |= (q[i] & 0x7F80) == 0x7F80; };
            auto own = [&](const Layer& l) { if (!k.ram) finite(l.kv, k.kvb()), clear(l.kv, k.kvb()); clear(l.ik, 4 * k.ixb()); };   // a tile of four index rows
            for (size_t b = 0; b < k.L.size(); b++) if (e.blocks[b].mqa) own(k.L[b]);
            if (e.cfg.mtp) own(e.mt[k.r].L[0]);
            const size_t n = v.size() - std::count(v.begin(), v.end(), 0);
            if (n) note += (note.empty() ? "" : ", ") + std::to_string(n) + " bytes on card " + std::to_string(k.r);
            if (nan) note += (note.empty() ? "" : ", ") + std::string("NaN or Inf in the spare sequence's rows on card ") + std::to_string(k.r);
        }
        verdict("page 0 of the pool: only the spare sequence's own rows", note.empty(), note);
    }
    static std::string diff(const std::array<u64, 4>& a, const std::array<u64, 4>& b) {
        static const char* const n[4] = {"recurrent state", "conv ring", "K/V", "index keys"};
        std::string s;
        for (int i = 0; i < 4; i++) if (a[i] != b[i]) s += std::string(s.empty() ? "" : ", ") + n[i];
        return s.empty() ? s : s + " differ";
    }
    // the launches of a step one block at a time; after every block the streams of every row (card 0), at the end the head input and the choice
    struct Trace { std::vector<std::vector<std::vector<char>>> streams; std::vector<std::vector<char>> x; std::vector<unsigned> tok; };
    Trace trace(const std::vector<Row>& rows, bool mr) {
        const int R = (int)rows.size();
        Trace t;
        RowTab w{};
        w.n = R;
        for (int i = 0; i < R; i++) w.pos[i] = rows[i].pos, w.tok[i] = rows[i].tok, w.seq[i] = rows[i].seq, w.seg[i] = i && rows[i].seq == rows[i - 1].seq ? w.seg[i - 1] : i, w.keep[i] = w.seg[i] == (unsigned)i;
        const unsigned tag = ++e.step;
        e.tab[tag & 7] = w;
        const int cap = e.bucket(rows.back().pos + 1);
        // A thread per card: the first use of a kernel loads it, which can wait until the card is idle, and a card waits for the launches of the others. From one thread that
        // was a deadlock, and the waiting kernel gave up after WAIT_NS
        auto all = [&](auto f) { par(ng, [&](int r) { Card& k = e.c[r]; k.use(); k.nr = R, k.mr = mr; f(k); }); };
        all([&](Card& k) { e.launch_begin(k); });
        for (int b = 0; b < (int)e.blocks.size(); b++) {
            all([&](Card& k) { mr ? e.rows_block(k, b, cap) : e.launch_block(k, b, cap); });
            e.sync_all();
            t.streams.emplace_back();
            for (int i = 0; i < R; i++) t.streams.back().push_back(get(e.c[0], e.c[0].R + (size_t)i * RREC, RREC * 4));
        }
        for (int i = 0; i < R; i++) t.x.push_back(get(e.c[0], e.c[0].x1 + (size_t)i * RS, H * 2));
        all([&](Card& k) { e.launch_end(k); });
        e.sync_all();
        for (int i = 0; i < R; i++) t.tok.push_back((unsigned)e.outr[i]);
        return t;
    }
    std::vector<std::vector<int>> heads(const std::vector<std::vector<int>>& ids, int n) {   // the first n + 1 tokens of every text
        std::vector<std::vector<int>> h;
        for (auto& x : ids) h.emplace_back(x.begin(), x.begin() + n + 1);
        return h;
    }
    void blocks(const std::vector<std::vector<int>>& ids, int R) {
        const int n = (int)ids[0].size() - R - 1;
        g.prefill_prompts(heads(ids, n));
        std::vector<Trace> one;
        for (int i = 0; i < R; i++) one.push_back(trace({{0, n + i, ids[0][n + i]}}, false));
        g.prefill_prompts(heads(ids, n));
        std::vector<Row> rows;
        for (int i = 0; i < R; i++) rows.push_back({0, n + i, ids[0][n + i]});
        const Trace t = trace(rows, true);
        std::string note;
        for (int b = 0; b < (int)e.blocks.size() && note.empty(); b++) for (int i = 0; i < R; i++) if (memcmp(t.streams[b][i].data(), one[i].streams[b][0].data(), (size_t)HCW * 64)) {
            double d = 0, q = 0;
            const float *x = (const float*)t.streams[b][i].data(), *y = (const float*)one[i].streams[b][0].data();
            for (int j = 0; j < RREC; j++) d += ((double)x[j] - y[j]) * ((double)x[j] - y[j]), q += (double)y[j] * y[j];
            char s[160];
            snprintf(s, sizeof s, "%sblock %d (%c%c) row %d, relative L2 %.1e", note.empty() ? "" : "; ", b, e.blocks[b].mqa ? '*' : 'M', e.blocks[b].ffn ? e.blocks[b].ffn : ' ', i, std::sqrt(d / q));
            note += s;
        }
        for (int i = 0; i < R; i++) if (t.x[i] != one[i].x[0] && note.empty()) note = "head input of row " + std::to_string(i);
        for (int i = 0; i < R; i++) if (t.tok[i] != one[i].tok[0] && note.empty()) note = "choice of row " + std::to_string(i);
        verdict("blocks: " + std::to_string(R) + " rows of one sequence from position " + std::to_string(n) + " = one-row step", note.empty(), note);
    }
    // every sequence alone, a row per step: the argmax after every token and the state after every count
    struct Ref { std::vector<std::vector<int>> arg; std::vector<std::vector<std::array<u64, 4>>> st; };
    Ref alone(const std::vector<std::vector<int>>& ids, int n, int len) {
        Ref r;
        g.prefill_prompts(heads(ids, n));
        for (int s = 0; s < (int)ids.size(); s++) {
            r.arg.emplace_back(), r.st.push_back({state(s, n)});
            for (int i = 0; i < len; i++) r.arg[s].push_back(g.step({{s, n + i, ids[s][n + i]}})[0]), g.commit({{s, 1}}), r.st[s].push_back(state(s, n + i + 1));
        }
        return r;
    }
    void commits(const std::vector<std::vector<int>>& ids, const Ref& ref, int n, int R) {
        for (int a = 0; a <= R; a++) for (int sure = 0; sure <= (a > 0); sure++) {
            g.prefill_prompts(heads(ids, n));
            std::vector<Row> rows;
            for (int i = 0; i < R; i++) rows.push_back({0, n + i, i < std::max(a, 1) ? ids[0][n + i] : (ids[0][n + i] + 7 + i) % VOCAB, sure != 0});   // the rows that go are wrong drafts
            const auto o = g.step(rows);
            g.commit({{0, a}});
            std::string note = diff(state(0, n + a), ref.st[0][a]);
            for (int i = 0; i < a; i++) if (o[i] != ref.arg[0][i]) note += " choice of row " + std::to_string(i);
            if (g.step({{0, n + a, ids[0][n + a]}, {0, n + a + 1, ids[0][n + a + 1]}})[1] != ref.arg[0][a + 1]) note += " the step after it";
            g.commit({{0, 2}});
            verdict("commit: " + std::to_string(a) + " of " + std::to_string(R) + " rows" + (sure ? ", first row certain" : ""), note.empty(), note);
        }
    }
    // rows that sit out g - 1 steps: the receive slots of the all-reduces then hold words of g steps ago, whose 8-bit tag may be the one that is waited for (g = 236: 236 * 137 = 76 mod 256)
    void gaps(const std::vector<int>& id) {
        const std::vector<std::vector<int>> ids(e.cfg.seqs, id);
        const int len = 250, n = (int)id.size() - len - 2;
        std::vector<int> want;
        g.prefill_prompts(heads(ids, n));
        for (int i = 0; i < len; i++) want.push_back(g.step({{0, n + i, id[n + i]}})[0]), g.commit({{0, 1}});
        const auto end = state(0, n + len);
        for (int gap : {1, 2, 235, 236}) {
            std::string note;
            g.prefill_prompts(heads(ids, n));
            for (int i = 0, s = 0; i < len; s++) {
                const int R = s % gap == 0 && i + 4 <= len ? 4 : 1;
                std::vector<Row> rows;
                for (int k = 0; k < R; k++) rows.push_back({0, n + i + k, id[n + i + k]});
                const auto o = g.step(rows);
                g.commit({{0, R}});
                for (int k = 0; k < R; k++) if (o[k] != want[i + k]) note += " choice at step " + std::to_string(s) + ", row " + std::to_string(k);
                i += R;
            }
            note += diff(state(0, n + len), end);
            verdict("gap: 4 rows in every " + std::to_string(gap) + ". step, one row in the others", note.empty(), note.substr(0, 160));
        }
    }
    // random rows of all sequences in a step, random numbers of them accepted; kill: from the third step on one sequence has a NaN in its state
    // wide: most rows of a sequence in a step
    void mixed(const std::vector<std::vector<int>>& ids, const Ref& ref, int n, int len, int cap, unsigned seed, int kill, int wide = 6) {
        std::mt19937 rng(seed);
        const int S = (int)ids.size();
        g.prefill_prompts(heads(ids, n));
        std::vector<int> at(S, 0);
        std::string note;
        std::vector<int> held((cap + 7) / 8);                        // most sequences that a group of 8 places had in a step
        int steps = 0, most = 0, places = 0, ended = -1;
        while (note.empty() && steps < 400) {
            if (kill >= 0 && steps == 2) { e.sync_all(); e.c[ng - 1].use(); const float nan = std::nanf(""); CU(cudaMemcpy(e.gdp_state(e.c[ng - 1], e.c[ng - 1].L[5], kill) + 777, &nan, 4, cudaMemcpyHostToDevice)); }
            std::vector<Row> rows;
            std::vector<std::pair<int, int>> acc;
            std::vector<int> size;
            const int first = (int)(rng() % S);
            for (int k = 0; k < S; k++) {
                const int s = (first + k) % S, left = len - at[s];
                if (!left || !g.alive(s)) continue;
                int m = std::min<int>(1 + rng() % wide, left);
                for (size.push_back(m); m && !place_rows(size, cap).n;) size.back() = --m;   // what still fits, gaps included
                if (!m) { size.pop_back(); continue; }
                const int a = (int)(rng() % (m + 1));
                for (int i = 0; i < m; i++) { const int p = n + at[s] + i, t = ids[s][p]; rows.push_back({s, p, i < std::max(a, 1) ? t : (t + 11) % VOCAB, a > 0 && (seed & 1)}); }
                acc.push_back({s, a});
            }
            if (rows.empty()) break;
            const Places pl = place_rows(size, cap);
            std::vector<int> in(held.size());
            for (int a : pl.at) in[a / 8]++;
            for (size_t i = 0; i < in.size(); i++) held[i] = std::max(held[i], in[i]);
            places = std::max(places, pl.n);
            const auto o = g.step(rows);
            g.commit(acc);
            steps++, most = std::max(most, (int)rows.size());
            size_t q = 0;
            for (auto [s, a] : acc) {
                const size_t b = q;
                while (q < rows.size() && rows[q].seq == s) q++;
                if (s == kill && steps > 2) { if (!g.alive(s) && ended < 0) ended = steps; if (o[b] >= 0) note += " a broken sequence gave a token"; continue; }
                for (int i = 0; i < a; i++) if (o[b + i] != ref.arg[s][at[s] + i]) note += " step " + std::to_string(steps) + ": sequence " + std::to_string(s) + ", row " + std::to_string(i);
                at[s] += a;
            }
        }
        for (int s = 0; s < S; s++) if (s != kill) {
            if (g.next_pos(s) != n + at[s] || !g.alive(s)) note += " position of sequence " + std::to_string(s);
            const std::string d = diff(state(s, n + at[s]), ref.st[s][at[s]]);
            if (!d.empty()) note += " sequence " + std::to_string(s) + ": " + d;
        }
        if (kill >= 0) {
            if (ended < 0) note += " the broken sequence did not end";
            bool refused = false;
            try { g.step({{kill, g.next_pos(kill), 5}}); } catch (const std::exception&) { refused = true; }
            if (!refused) note += " the broken sequence went on";
        }
        std::string h;
        for (int x : held) h += (h.empty() ? "" : "/") + std::to_string(x);
        if (S >= 8 && note.empty() && (places < cap || *std::min_element(held.begin(), held.end()) < 2)) note = "the plan leaves places or groups out";
        verdict((kill < 0 ? "mixed: " : "NaN in sequence " + std::to_string(kill) + ": ") + std::to_string(S) + " sequences, " + std::to_string(steps) + " steps, up to " + std::to_string(most) + " rows on " + std::to_string(places) + " places, sequences in a group " + h, note.empty(), note);
    }
    static bool throws(const std::function<void()>& f, const char* what = "") { try { f(); } catch (const std::exception& x) { return strstr(x.what(), what) != nullptr; } return false; }
    // commit() with lists that are not right: refused, nothing moves, and the right one is still taken
    void lists(const std::vector<std::vector<int>>& ids, const Ref& ref, int n) {
        const int S = std::min<int>((int)ids.size(), 2);
        using A = std::vector<std::pair<int, int>>;
        std::vector<std::pair<const char*, A>> bad_lists = {{"a missing sequence", S > 1 ? A{{0, 2}} : A{}}, {"a doubled sequence", S > 1 ? A{{0, 2}, {1, 1}, {0, 1}} : A{{0, 2}, {0, 1}}}, {"too many rows of the last sequence", S > 1 ? A{{0, 1}, {1, 4}} : A{{0, 4}}}};
        for (auto& [name, l] : bad_lists) {
            std::string note;
            g.prefill_prompts(heads(ids, n));
            std::vector<Row> rows;
            A right;
            for (int s = 0; s < S; s++) { right.push_back({s, 2}); for (int i = 0; i < 3; i++) rows.push_back({s, n + i, ids[s][n + i]}); }
            g.step(rows);
            if (!throws([&] { g.commit(l); })) note += " taken";
            for (int s = 0; s < S; s++) if (g.next_pos(s) != n) note += " sequence " + std::to_string(s) + " moved";
            if (throws([&] { g.commit(right); })) note += " the right list is refused after it";
            for (int s = 0; s < S; s++) { const std::string d = diff(state(s, n + 2), ref.st[s][2]); if (!d.empty() || g.next_pos(s) != n + 2) note += " sequence " + std::to_string(s) + " after the right list: " + d; }
            verdict(std::string("list: ") + name, note.empty(), note);
        }
    }
    // a NaN while run() decodes all sequences: it ends its own one, the others go on with step()
    void run_nan(const std::vector<std::vector<int>>& ids, int n) {
        const int N = 12, kill = 1;
        std::vector<int> want;
        g.prefill_prompts(heads(ids, n));
        g.run(N);
        for (int i = 0; i < N; i++) want.push_back(g.token(0, n + i));
        g.prefill_prompts(heads(ids, n));
        const float nan = std::nanf("");
        e.sync_all(), e.c[ng - 1].use();
        CU(cudaMemcpy(e.gdp_state(e.c[ng - 1], e.c[ng - 1].L[5], kill) + 777, &nan, 4, cudaMemcpyHostToDevice));
        std::string note;
        if (!throws([&] { g.run(8); }, "NaN")) note += " no error";
        if (g.alive(kill)) note += " the broken sequence counts as alive";
        if (!g.alive(0)) note += " sequence 0 counts as broken";
        const int d = g.next_pos(0) - n;
        if (d < 1 || d > 8) note += " sequence 0 moved by " + std::to_string(d);
        else {
            for (int i = 0; i < d; i++) if (g.token(0, n + i) != want[i]) note += " token " + std::to_string(i);
            if (!throws([&] { g.run(1); }, "NaN") || g.next_pos(0) != n + d) note += " run() goes on with a broken sequence";
            for (int i = d; i < N && note.empty(); i++) { if (g.step({{0, n + i, want[i - 1]}})[0] != want[i]) note += " step at token " + std::to_string(i); g.commit({{0, 1}}); }
        }
        if (!throws([&] { g.step({{kill, g.next_pos(kill), 5}}); }, "NaN")) note += " the broken sequence went on";
        verdict("NaN in sequence 1 during run(), the others go on with step()", note.empty(), note);
    }
    // experts of the last block: exactly TOPK for one row, also after a step with more
    void experts(const std::vector<std::vector<int>>& ids, int n, int R) {
        g.prefill_prompts(heads(ids, n));
        std::vector<Row> rows;
        for (int i = 0; i < R; i++) rows.push_back({0, n + i, ids[0][n + i]});
        g.step(rows), g.commit({{0, R}});
        e.sync_all();
        const double many = g.step_experts();
        g.step({{0, n + R, ids[0][n + R], false}}), g.commit({{0, 1}});
        e.sync_all();
        const double one = g.step_experts();
        verdict("experts of a step: " + std::to_string((int)many) + " with " + std::to_string(R) + " rows, then " + std::to_string((int)one) + " with one", one == TOPK && many > TOPK && many <= R * TOPK);
    }
};
bool Engine::check_rows(const std::vector<std::vector<int>>& ids, int R, bool several) {
    MCHECK(m->pf && m->tab, "--check-rows needs prefill buffers and at least 2 rows");
    const size_t least = R >= 4 ? 254 : 101;                         // gaps() goes 250 tokens on, after two at least
    for (auto& x : ids) MCHECK(x.size() == ids[0].size() && x.size() >= least, "texts of equal length, %zu tokens at least", least);
    RowsCheck c{*this, *m};
    const int S = (int)ids.size(), len = 24, n = (int)ids[0].size() - len - 4;
    MCHECK(!several || (S > 1 && R >= 6), "--several needs two texts and --check-rows 6 at least");
    for (int r = 1; r <= std::min(R, 8) && !several; r++) c.blocks(ids, r);
    const auto ref = c.alone(ids, n, len);
    if (!several) {
        c.commits(ids, ref, n, std::min(R, 4));
        if (R >= 8) c.commits(ids, ref, n, 8);
        if (R >= 4) c.gaps(ids[0]);
    }
    for (unsigned s = 1; s <= 4; s++) c.mixed(ids, ref, n, len, R, s, -1);
    if (S >= 8) c.mixed(ids, ref, n, len, R, 7, -1, 1);              // as a batch without drafts
    c.lists(ids, ref, n);
    if (!several) c.experts(ids, n, std::min(R, 8));
    if (S > 1) {
        c.run_nan(ids, n);
        c.mixed(ids, ref, n, len, R, 5, 1);
        c.mixed(ids, ref, n, len, R, 6, -1);         // all sequences are whole again after a reset
    }
    c.page0();
    printf("rows: %d of %d ok\n", c.runs - c.bad, c.runs);
    return !c.bad;
}

void Engine::poison(int seq) {
    const int ng = m->ng;
    Impl& e = *m;
    e.sync_all();
    e.c[ng - 1].use();
    const float nan = std::nanf("");
    CU(cudaMemcpy(e.gdp_state(e.c[ng - 1], e.c[ng - 1].L[5], seq) + 777, &nan, 4, cudaMemcpyHostToDevice));
}
// One line per sequence and card: a hash of every layer's state, GDP state or K/V. Tells in which block two runs part
void Engine::state_hash() {
    const Shape& sh = m->sh;
    Impl& e = *m;
    e.sync_all();
    for (int s = 0; s < e.cfg.seqs; s++) for (Card& k : e.c) {
        k.use();
        printf("state %d card %d:", s, k.r);
        for (const Layer& l : k.L) {
            const u64 n = l.S ? (u64)sh.GHC * GV * GK * 4 : k.held(e.spos[s]) * k.kvb();
            std::vector<char> v(l.S ? n : 0);
            if (l.S) CU(cudaMemcpy(v.data(), e.gdp_state(k, l, s), n, cudaMemcpyDeviceToHost)); else v = e.rows(k, l, s, k.held(e.spos[s]), false);
            printf(" %04x", (unsigned)(RowsCheck::mix(1, v.data(), n) & 0xffff));
        }
        printf("\n");
    }
}
// Memory of the cards: a copy of all block weights in host memory (about 50 GB), later compared word by word. A cell that has changed before the copy shows in the hash, which is the same in every good run
bool Engine::weight_watch(bool end) {
    const int ng = m->ng;
    Impl& e = *m;
    static std::map<const char*, std::vector<char>> keep[MAXCARDS];
    if (!end) for (auto& k : keep) k.clear();
    e.sync_all();
    if (!end) e.promo.reset();                             // (the copy goes by place)
    int bad = 0;
    u64 sum[MAXCARDS];
    for (u64& x : sum) x = 1;
    for (Card& k : e.c) for (size_t b = 0; b < k.L.size(); b++) {
        k.use();
        const Layer& l = k.L[b];
        const struct { const char *name, *p; u64 n; } w[] = {{"gdp", l.gdp.p, l.gdp.bytes()}, {"wo", l.wo.p, l.wo.bytes()}, {"db", l.db.p, l.db.bytes()}, {"iq", l.iq.p, l.iq.p ? l.iq.bytes() : 0}, {"rd", l.rd.p, l.rd.p ? l.rd.bytes() : 0}, {"up", l.up.p, l.up.p ? l.up.bytes() : 0},
            {"s1", l.s1.p, l.s1.p ? l.s1.bytes() : 0}, {"s2", l.s2.p, l.s2.p ? l.s2.bytes() : 0}, {"fs1", l.fs1.p, l.fs1.p ? l.fs1.bytes() : 0}, {"fs2", l.fs2.p, l.fs2.p ? l.fs2.bytes() : 0}, {"fup", l.fup, l.fup ? ng * l.up.bytes() : 0}, {"fwo", l.fwo, l.fwo ? ng * l.wo.bytes() : 0}, {"ew1", l.ew1.p, l.ew1.p ? l.ew1.bytes() * NEXP : 0}, {"ew2", l.ew2.p, l.ew2.p ? l.ew2.bytes() * NEXP : 0}};
        for (auto& q : w) {
            if (!q.p || !q.n) continue;
            auto& v = keep[k.r][q.p];
            if (!end) { v.resize(q.n); CU(cudaMemcpy(v.data(), q.p, q.n, cudaMemcpyDeviceToHost)); sum[k.r] = RowsCheck::mix(sum[k.r], v.data(), q.n); continue; }
            std::vector<unsigned> x(q.n / 4);
            CU(cudaMemcpy(x.data(), q.p, q.n, cudaMemcpyDeviceToHost));
            const unsigned* y = (const unsigned*)v.data();
            for (u64 i = 0; i < q.n / 4; i++) if (x[i] != y[i] && bad++ < 20) printf("weights changed: card %d block %zu %s word %llu: %08x -> %08x, bits %08x\n", k.r, b, q.name, i, y[i], x[i], x[i] ^ y[i]);
        }
    }
    if (!end) { printf("weights as loaded, a hash per card (the same in every run of a mode):"); for (int r = 0; r < m->ng; r++) printf(" %016llx", sum[r]); printf("\n"); }
    if (end) printf("weights compared: %d words changed\n", bad);
    return !bad;
}
