// Test only. Piece of engine.cu.
// `--mtp-dump`: passes of the MTP drafter over a given text, for the comparison with tools/mistral5/m5_draft.py (`check`).
// The text goes in row by row (pf: the first np tokens through the prefill), and every row's pass gets the text's next token. From position np on, n anchors: a chain of `depth` passes
// with the text's tokens. File: int32 {np, n, depth, H}, then per anchor and pass {draft, probability (fp32), head input fp32 [H]}.
void Engine::dump_mtp(const std::vector<int>& ids, int np, int n, int depth, bool pf, const std::string& path) {
    Impl& e = *m;
    MCHECK(e.cfg.mtp && np > 0 && np + n + depth <= (int)ids.size(), "a text of %zu tokens, %d + %d + %d needed", ids.size(), np, n, depth);
    std::ofstream f(path, std::ios::binary);
    const int head[4] = {np, n, depth, H};
    f.write((const char*)head, sizeof head);
    if (pf) prefill_prompts({std::vector<int>(ids.begin(), ids.begin() + np)});
    else reset({ids});
    double ms[2] = {};
    int cnt[2] = {};
    for (int p = pf ? np - 1 : 0; p < np + n - 1; p++) {       // row p of the main step; the anchor is p + 1
        step({{0, p, ids[p]}}), commit({{0, 1}});
        e.sync_all();
        const bool on = p + 1 >= np;
        for (int j = 0; j < (on ? depth : 1); j++) {
            // the chain takes the text's tokens, so the next pass gets its row from here, with the head input of the pass before
            const double t0 = now_s();
            const unsigned tag = e.mtp_launch({{p + j, ids[p + 1 + j], j ? -1 : 0}}, 0, p + j);
            const Draft d = e.mtp_wait(tag);
            if (p > 20) ms[j > 0] += now_s() - t0, cnt[j > 0]++;
            if (!on) continue;
            e.sync_all();
            e.c[0].use();
            std::vector<bf16> h(H);
            std::vector<float> q(SSS), v(H);
            CU(cudaMemcpy(h.data(), e.mx[0].h, H * 2, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(q.data(), e.mt[0].sso, SSS * 4, cudaMemcpyDeviceToHost));
            double s = 0;
            for (int i = 0; i < 32; i++) s += q[i];
            const float k = (float)(1 / std::sqrt(s / H + 1e-5));
            for (int i = 0; i < H; i++) { const uint32_t w = (uint32_t)h[i] << 16; memcpy(&v[i], &w, 4), v[i] *= k; }
            f.write((const char*)&d.tok, 4), f.write((const char*)&d.conf, 4), f.write((const char*)v.data(), H * 4);
        }
    }
    printf("MTP passes, launched and waited for one at a time: first %.4f ms, further %.4f ms, %zu launches\n", ms[0] * 1e3 / std::max(cnt[0], 1), ms[1] * 1e3 / std::max(cnt[1], 1), e.mt[0].labs.size());
}

// `--check-mtp N`: N tokens after a prompt with drafts against plain steps: the text and, bit by bit, the state; stops inside the rows that a step has accepted (number of tokens, end token) and
// going on from there; the rows of the MTP cache against passes over single rows; run() and step() in turn; the end of the context; a NaN. adapt: adaptive number of drafts, else always the most
bool Engine::check_mtp(const std::vector<int>& ids, int N) {
    MCHECK(N >= 48, "--check-mtp: at least 48 tokens");
    RowsCheck c{*this, *m};
    Impl& e = *m;
    const int np = (int)ids.size();
    auto cache = [&](int n) {                                // hash of the MTP layer's K/V and index keys after n positions, all cards
        u64 h = 1;
        e.sync_all();
        for (const Card& d : e.mt) {
            const Layer& l = d.L[0];
            const u64 rb = d.kvb(), ib = d.ixb(), m = d.held(n);
            h = c.mix(h, e.rows(d, l, 0, m, false).data(), rb * m), h = c.mix(h, e.rows(d, l, 0, m / 4 * 4, true).data(), ib * (m / 4 * 4));
        }
        return h;
    };
    std::vector<int> want;
    prefill_prompts({ids});
    for (int i = 0; i < N; i++) run(1), want.push_back(token(0, np - 1 + i));
    const auto end = c.state(0, np - 1 + N);
    prefill_prompts({ids});
    for (int i = 0; i < N; i++) {                            // the MTP cache, a pass per row
        const int p = np - 1 + i;
        step({{0, p, i ? want[i - 1] : ids.back()}}), commit({{0, 1}});
        e.mtp_wait(e.mtp_launch({{p, want[i], e.last.at[0]}}, 0, p));
    }
    const u64 rows = cache(np - 1 + N);
    // up to the last position of the context: a prompt that leaves 17 tokens, plain steps against drafts
    std::vector<int> full, tail;
    if (e.cfg.ctx <= 8192) {
        while ((int)full.size() < e.cfg.ctx - 16) full.push_back(ids[full.size() % ids.size()]);
        prefill_prompts({full});
        for (int p = next_pos(0); p < e.cfg.ctx; p++) tail.push_back(step({{0, p, tail.empty() ? full.back() : tail.back()}})[0]), commit({{0, 1}});
    }
    for (bool adapt : {true, false}) {
        const std::string how = adapt ? "adaptive" : "5 drafts";
        auto opt = [&](int tok, int eos = -1) { SpecOpt o; o.tok = tok, o.eos = eos, o.adapt = adapt; return o; };
        auto same = [&](const std::vector<int>& a, size_t from) { return from + a.size() <= want.size() && std::equal(a.begin(), a.end(), want.begin() + from); };
        prefill_prompts({ids});
        SpecStats st;
        const auto a = generate(0, N, opt(ids.back()), &st);
        std::string d = c.diff(c.state(0, np - 1 + N), end);
        if (cache(np - 1 + N) != rows) d += " rows of the MTP cache";
        c.verdict(how + ": " + std::to_string(N) + " tokens after " + std::to_string(np) + ", text and state", a == want && d.empty(), a == want ? d : "text");
        const long long took = st.tokens - st.steps;             // drafts that held
        c.verdict(how + ": " + std::to_string(took) + " drafts held in " + std::to_string(st.steps) + " steps, at least one in four tokens", took * 4 >= N);
        // slices of 1 .. 7 tokens: most end inside the accepted rows
        prefill_prompts({ids});
        std::mt19937 rng(3);
        std::string note;
        int n = 0, slices = 0;
        while (n < N && note.empty()) {
            const int k = std::min(N - n, 1 + (int)(rng() % 7));
            const auto b = generate(0, k, opt(n ? want[n - 1] : ids.back()));
            if ((int)b.size() != k || !same(b, n) || next_pos(0) != np - 1 + n + k) note = "slice at token " + std::to_string(n);
            n += k, slices++;
        }
        if (note.empty()) note = c.diff(c.state(0, np - 1 + N), end) + (cache(np - 1 + N) != rows ? " rows of the MTP cache" : "");
        c.verdict(how + ": the same in " + std::to_string(slices) + " slices", note.empty(), note);
        // every distinct token of the text as the end token
        std::set<int> seen;
        int stops = 0, inside = 0;
        note.clear();
        for (int i = 0; i < N && stops < 24 && note.empty(); i++) {
            if (!seen.insert(want[i]).second || i % 5 == 0) continue;
            prefill_prompts({ids});
            SpecStats q;
            const auto b = generate(0, N, opt(ids.back(), want[i]), &q);
            if ((int)b.size() != i + 1 || !same(b, 0) || next_pos(0) != np + i) note = "end token at " + std::to_string(i);
            const auto e2 = generate(0, std::min(16, N - i - 1), opt(want[i]));
            if (!same(e2, i + 1)) note = "text after the end token at " + std::to_string(i);
            stops++, inside += q.tokens > q.steps;
        }
        if (note.empty() && !inside) note = "no step before an end token had a draft that held";
        c.verdict(how + ": " + std::to_string(stops) + " end tokens, " + std::to_string(inside) + " after steps with drafts that held, and the text after them", note.empty(), note);
        if (!tail.empty()) {
            note.clear();
            long long steps = 0;
            prefill_prompts({full});
            try {
                const auto b = generate(0, 64, opt(full.back()), &st);
                steps = st.steps;
                if (b != tail) note += " " + std::to_string(b.size()) + " tokens, " + std::to_string(tail.size()) + " expected, or another text";
                if (st.stop != Stop::context || next_pos(0) != e.cfg.ctx) note += " stop reason or position";
                if (!generate(0, 4, opt(tail.back()), &st).empty() || st.stop != Stop::context) note += " tokens behind the end";
            } catch (const std::exception& x) { note += x.what(); }
            c.verdict(how + ": the last " + std::to_string(tail.size()) + " tokens of the context, " + std::to_string(steps) + " steps", note.empty(), note);
        }
        // run(), then drafts; after step() the other way round is refused until a reset
        note.clear();
        prefill_prompts({ids});
        run(8);
        if (next_pos(0) != np + 7) note += " position after run()";
        try { if (!same(generate(0, std::min(40, N - 8), opt(want[7])), 8)) note += " text after run()"; } catch (const std::exception& x) { note += x.what(); }
        c.verdict(how + ": run() and then drafts", note.empty(), note);
        note = c.throws([&] { run(1); }) && !e.dead ? "" : "taken";
        prefill_prompts({ids});
        if (c.throws([&] { run(1); }) || token(0, np - 1) != want[0]) note += " run() after a reset";
        c.verdict(how + ": run() after step() is refused until a reset", note.empty(), note);
        prefill_prompts({ids});
        generate(0, 20, opt(ids.back()));
        m->sync_all(), m->c[NG - 1].use();
        const float nan = std::nanf("");
        CU(cudaMemcpy(m->gdp_state(m->c[NG - 1], m->c[NG - 1].L[5], 0) + 777, &nan, 4, cudaMemcpyHostToDevice));
        bool threw = false;
        try { generate(0, 20, opt(want[19])); } catch (const std::exception& x) { threw = strstr(x.what(), "NaN") != nullptr; }
        c.verdict(how + ": a NaN in the state ends the sequence", threw && !alive(0) && !m->dead);
        prefill_prompts({ids});
        c.verdict(how + ": whole again after a reset", same(generate(0, 40, opt(ids.back())), 0));
    }
    printf("mtp: %d of %d ok\n", c.runs - c.bad, c.runs);
    return !c.bad;
}
