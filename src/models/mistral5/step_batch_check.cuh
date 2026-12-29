// Test only (`--check-batch`): what batches and their passes have to keep apart. Piece of engine.cu. 3 prompts or more, of fewer tokens than the context less 60.
//   cache    the MTP cache after a batch with drafts against passes over single rows, bit by bit, the texts, and a share of drafts that were right
//   reuse    a sequence whose conversation has left gets another one while the others go on
//   end      why a conversation ended; one whose context is full ends alone and cannot come back, the others go on
//   flag     a prompt goes into a sequence whose number is the place of another conversation's NaN
//   tags     a full pass 256 passes after the last one does not take the words of that one for new
//   NaN      in the streams of a pass: gone after a reset
bool Engine::check_batch(const std::vector<std::vector<int>>& ids) {
    const Shape& sh = m->sh; const int ng = m->ng;
    Impl& e = *m;
    const int S = e.cfg.seqs, N = 60, D = e.cfg.mtp;
    MCHECK(S >= 3 && D && e.pf && (int)ids.size() == S, "--check-batch: three prompts, --mtp and a prefill");
    RowsCheck c{*this, e};
    // one sequence starts anew while the others keep their states. The engine has no call for it yet; the server's will have to do the same
    auto fill = [&](int s, const std::vector<int>& p) {
        e.sync_all();
        for (Card& k : e.c) {
            k.use();
            for (const Layer& l : k.L) if (l.S) {
                CU(cudaMemset(e.gdp_state(k, l, s), 0, sh.SBYTES + sh.RBYTES));
            }
            CU(cudaDeviceSynchronize());
        }
        e.sbad[s] = 0;
        prefill(s, {p.begin(), p.end() - 1}, 0, p.back());
        e.spos[s] = (int)p.size() - 1;
    };
    auto cache = [&](int s, int n) {                       // hash of the MTP layer's K/V and index keys of a sequence after n positions, all cards
        u64 h = 1;
        e.sync_all();
        for (const Card& d : e.mt) {
            const Layer& l = d.L[0];
            const u64 rb = d.kvb(), ib = d.ixb(), m = d.held(n);
            h = c.mix(h, e.rows(d, l, s, m, false).data(), rb * m), h = c.mix(h, e.rows(d, l, s, m / 4 * 4, true).data(), ib * (m / 4 * 4));
        }
        return h;
    };
    auto alone = [&](int s, const std::vector<int>& p, int n) {   // plain steps of one row, each with a pass of its own
        fill(s, p);
        std::vector<int> t;
        for (int i = 0, at = (int)p.size() - 1; i < n; i++, at++) {
            t.push_back(step({{s, at, i ? t.back() : p.back()}})[0]), commit({{s, 1}});
            e.mtp_wait(e.mtp_launch({{at, t.back(), e.last.at[0]}}, s, at));
        }
        return t;
    };
    std::vector<std::vector<int>> want(S), txt(S);
    std::vector<u64> rows(S);
    std::vector<BatchOut> end(S);
    auto round = [&] { for (auto& o : batch_step(D)) { auto& t = txt[o.seq]; t.insert(t.end(), o.toks.begin(), o.toks.end()); if (o.end) end[o.seq] = o; } };
    auto begin = [&](int s, const std::vector<int>& p, int n, int eos = -1) { txt[s].clear(), end[s] = {}, batch_add(s, p.back(), n, eos); };
    auto all = [&] { while (e.batch && !e.batch->s.empty()) round(); };
    auto drops = [&] { for (int s = 0; s < S; s++) batch_drop(s); };
    auto start = [&](const std::vector<int>& a, size_t n) { return std::vector<int>(a.begin(), a.begin() + std::min(n, a.size())); };
    prefill_each(ids);
    for (int s = 0; s < S; s++) want[s] = alone(s, ids[s], N), rows[s] = cache(s, (int)ids[s].size() - 1 + N);

    for (int n : {3, S}) {
        prefill_each(ids);
        batch_stats(true);
        for (int s = 0; s < n; s++) begin(s, ids[s], N);
        batch_stats(true);
        all();
        const BatchStats st = batch_stats();
        int same = 0, ok = 0;
        for (int s = 0; s < n; s++) same += txt[s] == want[s], ok += cache(s, (int)ids[s].size() - 1 + N) == rows[s];
        const std::string who = std::to_string(n) + " conversations: ";
        c.verdict(who + "texts as alone", same == n, std::to_string(same) + " of " + std::to_string(n));
        c.verdict(who + "rows of the MTP cache as from single passes", ok == n, std::to_string(ok) + " of " + std::to_string(n));
        c.verdict(who + "half of the drafts right", st.held > 0 && 2 * st.held >= st.drafts, std::to_string(st.held) + " of " + std::to_string(st.drafts));
    }
    {
        prefill_each(ids);
        for (int s = 0; s < 3; s++) begin(s, ids[s], s ? N : 15);
        while (!end[0].end) round();
        const bool first = txt[0] == start(want[0], 15), others = !end[1].end && !end[2].end;
        fill(0, ids[S - 1]), begin(0, ids[S - 1], N);      // the last prompt was alone in another sequence
        all();
        c.verdict("a sequence with another conversation: its text", first && others && txt[0] == want[S - 1]);
        c.verdict("a sequence with another conversation: its MTP cache", cache(0, (int)ids[S - 1].size() - 1 + N) == rows[S - 1]);
        c.verdict("a sequence with another conversation: the others go on", txt[1] == want[1] && txt[2] == want[2]);
    }
    {
        size_t at = 10;                                    // the end token: one that comes here for the first time
        while (at + 1 < want[1].size() && std::find(want[1].begin(), want[1].begin() + at, want[1][at]) != want[1].begin() + at) at++;
        std::vector<int> full;
        while ((int)full.size() < e.cfg.ctx - 4) full.push_back(ids[0][full.size() % ids[0].size()]);
        const auto tail = alone(0, full, 5);               // positions ctx - 5 .. ctx - 1
        prefill_each(ids);
        fill(0, full);
        begin(0, full, N), begin(1, ids[1], N, want[1][at]), begin(2, ids[2], N);
        while (!end[0].end) round();
        c.verdict("the end of the context: text", txt[0] == tail && room(0) == 0);
        std::string note = "taken";
        bool refused = false;
        try { begin(0, {tail.back()}, N); } catch (const std::exception& x) { refused = true, note = x.what(); }
        c.verdict("a conversation with a full context is refused", refused && !e.dead, note);
        note.clear();
        try { all(); } catch (const std::exception& x) { note = x.what(), drops(); }
        c.verdict("the others go on", note.empty() && txt[2] == want[2] && txt[1] == start(want[1], at + 1), note);
        prefill_each(ids);
        fill(0, full);
        begin(0, full, N), begin(1, ids[1], N, want[1][at]), begin(2, ids[2], N);
        all();
        c.verdict("why they ended: context, end token, length", end[0].stop == Stop::context && end[1].stop == Stop::eos && end[2].stop == Stop::length && !end[0].bad && !end[1].bad && !end[2].bad);
    }
    {
        prefill_each(ids);
        poison(1);
        const bool lost = step({{1, next_pos(1), ids[1].back()}})[0] < 0;   // sequence 1 in place 0
        commit({{1, 1}});
        std::string note;
        try { fill(0, ids[0]); } catch (const std::exception& x) { note = x.what(); }
        c.verdict("a prompt after another conversation's NaN", lost && !alive(1) && alive(0) && note.empty(), note);
    }
    {
        prefill_each(ids);
        for (int s = 0; s < 3; s++) begin(s, ids[s], N);
        round(), drops();                                  // the main step whose head inputs the passes read
        const std::vector<BatchRow> x{{0, next_pos(0) - 1, want[0][0], 0}};
        e.batch_wait(e.batch_launch(x, 1, false), 0);
        e.sync_all();
        const double t0 = now_s();
        for (int i = 0; i < 255; i++) { e.batch_launch(x, 1, true); if (i % 4 == 3) e.sync_all(); }   // the rows travel in a ring of 8
        e.sync_all();
        const double t1 = now_s();
        int old = 0, words = 0;
        for (Card& d : e.mb) for (int idx : {2, 3}) for (int g = 0; g < ng; g++) if (g != d.r) {
            unsigned cnt;
            memcpy(&cnt, c.get(d, e.cnt(d), 4).data(), 4);
            const auto v = c.get(d, d.recv + (size_t)(idx % NSL * ng + g) * ARW * 16, ARW * 16);
            for (int w = 0; w < HCW; w++) { unsigned z; memcpy(&z, v.data() + w * 16 + 12, 4), words++, old += z >> 24 == ar_tag(cnt + 1, idx); }
        }
        c.verdict("old words with the tag of the next full pass", !old, std::to_string(old) + " of " + std::to_string(words));
        const std::vector<BatchRow> y(std::min(S, 8), x[0]);
        const double t2 = now_s();
        for (int i = 0; i < 200; i++) { e.batch_launch(y, (int)y.size(), true); if (i % 4 == 3) e.sync_all(); }
        e.sync_all();
        const BatchCosts k(e.cfg.gdp8);
        printf("  fill pass: %.3f ms of 1 row, %.3f of %zu; the choice of drafts takes %.3f and %.3f\n", (t1 - t0) * 1e3 / 255, (now_s() - t2) * 1e3 / 200, y.size(), k.fill[0], k.fill[size_for((int)y.size())]);
    }
    {
        auto drafts = [&] {
            prefill_each(ids);
            for (int s = 0; s < 3; s++) begin(s, ids[s], N);
            round();
            std::vector<std::vector<int>> d;
            for (auto& q : e.batch->s) d.push_back(q.dr);
            drops();
            return d;
        };
        const auto good = drafts();
        e.sync_all();
        for (Card& d : e.mb) { d.use(); CU(cudaMemset(d.R, 0xff, (size_t)d.rows * RREC * 4)); CU(cudaDeviceSynchronize()); }
        c.verdict("NaN in the streams of the passes: the same drafts after a reset", !good[0].empty() && drafts() == good);
    }
    c.page0();
    printf("batch: %d of %d ok\n", c.runs - c.bad, c.runs);
    return !c.bad;
}
