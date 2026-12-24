// Test only (--check-sample N): the sampler of the cards against the rule on the host and against the softmax of the row's logits. Piece of engine.cu.
bool Engine::check_sample(const std::vector<int>& ids, int draws) {
    Impl& e = *m;
    MCHECK(e.tab && e.cfg.rows >= 8 && ids.size() > 400, "--check-sample needs --mtp 7 and a prompt of more than 400 tokens");
    int runs = 0, bad = 0;
    auto verdict = [&](const std::string& what, bool ok, const std::string& note = "") { runs++, bad += !ok; printf("%-92s %s %s\n", what.c_str(), ok ? "ok" : "FAILED", note.c_str()); fflush(stdout); };
    char t[256];
    // the noise: mean and variance of a Gumbel variable, cards and host alike in every bit by the picks below
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 1 << 20; i++) { const double g = gumbel(noise_key(7, i >> 10), i & 1023); m1 += g, m2 += g * g; }
    m1 /= 1 << 20, m2 = m2 / (1 << 20) - m1 * m1;
    snprintf(t, sizeof t, "noise: mean %.4f (0.5772), variance %.4f (1.6449)", m1, m2);
    verdict(t, std::abs(m1 - 0.5772) < 0.006 && std::abs(m2 - 1.6449) < 0.015);
    // positions in the prompt: the flattest of 96, a middle one, the sharpest
    const int np = (int)ids.size() - 97;
    prefill_prompts({{ids.begin(), ids.begin() + np}});
    std::vector<float> x;
    std::vector<std::pair<double, int>> ent;
    auto probs = [&](float T, std::vector<double>& p) {
        const float f = logits(0, x);
        const float top = *std::max_element(x.begin(), x.end());
        p.resize(VOCAB);
        double Z = 0;
        for (int i = 0; i < VOCAB; i++) Z += p[i] = std::exp((double)(x[i] - top) * f / T);
        for (double& q : p) q /= Z;
    };
    std::vector<double> p;
    for (int q = np - 1; q < np + 95; q++) {
        step({{0, q, ids[q]}});
        probs(1.f, p);
        double h = 0;
        for (double v : p) if (v > 0) h -= v * std::log(v);
        ent.push_back({h, q}), commit({{0, 1}});
    }
    std::sort(ent.begin(), ent.end());
    struct S { float T, top_p; int top_k; float min_p; };
    const S rules[] = {{1.f, 1.f, 0, 0.005f}, {1.f, 1.f, 0, 0.f}, {0.6f, 1.f, 0, 0.05f}, {1.f, 0.9f, 0, 0.f}, {0.7f, 0.8f, 20, 0.f}, {1.f, 1.f, 40, 0.01f}};
    for (size_t w : {ent.size() - 1, ent.size() / 2, (size_t)0}) {
        const int q = ent[w].second;
        prefill_prompts({{ids.begin(), ids.begin() + q + 1}});
        for (const S& r : rules) {
            std::map<int, int> hist;
            int same = 0;
            const long long h0 = e.host_picks; const u64 c0 = head_rows();
            Sampling s; s.temp = r.T, s.top_p = r.top_p, s.top_k = r.top_k, s.min_p = r.min_p;
            for (int i = 0; i < draws; i++) {
                s.seed = 1000 + i, sampling(0, s);
                const int a = step({{0, q, ids[q], false}})[0];
                hist[a]++;
                if (i < 400) { const long long n = e.host_picks; same += e.host_pick(e.last.at[0], q + 1, s, nullptr, RowAdj{s, nullptr, 0}) == a; e.host_picks = n; }
                if (i == draws - 1) probs(r.T, p);
                commit({{0, 0}});
            }
            const double cand = (double)(head_rows() - c0) / draws, host = 100. * (e.host_picks - h0) / draws;
            // the kept set by a plain sort, then chi-square over tokens expected at least 8 times, the others in one bin
            std::vector<int> o(VOCAB);
            std::iota(o.begin(), o.end(), 0);
            std::sort(o.begin(), o.end(), [&](int a, int b) { return p[a] > p[b]; });
            if (r.top_k) for (size_t i = r.top_k; i < o.size(); i++) p[o[i]] = 0;
            double Z = 0, above = 0;
            for (double v : p) Z += v;
            for (int i : o) { const double v = p[i]; if (above >= r.top_p * Z || v < r.min_p * p[o[0]] * 0.999999) p[i] = 0; above += v; }
            Z = 0;
            int kept = 0, outside = 0;
            for (double v : p) Z += v, kept += v > 0;
            double chi = 0, rest_p = 1; int rest_n = draws, bins = 0;
            for (int i : o) {
                const double ex = p[i] / Z * draws;
                if (ex < 8) break;
                const int n = hist.count(i) ? hist[i] : 0;
                chi += (n - ex) * (n - ex) / ex, rest_p -= p[i] / Z, rest_n -= n, bins++;
            }
            for (auto& [i, n] : hist) if (!(p[i] > 0)) outside += n;
            if (rest_p * draws >= 8) chi += (rest_n - rest_p * draws) * (rest_n - rest_p * draws) / (rest_p * draws), bins++;
            const int df = std::max(bins - 1, 1);
            const double z = bins > 1 ? (std::pow(chi / df, 1. / 3) - (1 - 2. / (9 * df))) / std::sqrt(2. / (9 * df)) : 0;   // Wilson-Hilferty
            snprintf(t, sizeof t, "entropy %.2f, T %.1f top_p %.1f top_k %d min_p %.3f: %d of 400 as the host, %d kept, z %.2f", ent[w].first, r.T, r.top_p, r.top_k, r.min_p, same, kept, z);
            char n[128];
            snprintf(n, sizeof n, "(%d bins, %d outside, %.0f logits, %.1f %% by the host)", bins, outside, cand, host);
            verdict(t, same == std::min(draws, 400) && !outside && z < 4, n);
        }
    }
    // several rows in a step, masks and bans: every row as the host's rule
    prefill_prompts({{ids.begin(), ids.begin() + np}});
    std::mt19937 rng(5);
    std::vector<unsigned> mask(VOCAB / 32);
    for (int kind = 0; kind < 6; kind++) {                 // 0 plain, 1 a mask with half of the tokens, 2 a narrow mask, 3 bans, 4 penalties (the drafts of the step count too), 5 a bias up and down
        int good = 0, all = 0, moved = 0;
        for (int i = 0; i < 12; i++) {
            Sampling s; s.temp = i % 4 == 3 ? 0.f : 1.f, s.min_p = 0.005f, s.seed = i, s.top_p = i % 4 == 2 ? 0.9f : 1.f;
            for (unsigned& w : mask) w = kind == 1 ? rng() : kind == 2 ? (rng() % 64 ? 0u : 1u << (rng() % 32)) : ~0u;
            if (kind == 3) s.ban = {ids[np], ids[np + 1], ids[np + 3], 2};
            if (kind == 4) { s.presence = 0.7f, s.frequency = i % 3 * 0.5f; for (int k = 0; k < np + 4; k++) s.seen[ids[k]]++; }
            if (kind == 5) for (int k = 0; k < 4; k++) s.bias[ids[np + k]] = i % 3 == 2 ? -100.f : -3.f, s.bias[ids[k]] = i % 2 ? 4.f : -4.f;
            sampling(0, s);
            std::vector<Row> rows;
            const int n = 1 + i % 8, q = np - 1;
            for (int k = 0; k < n; k++) rows.push_back({0, q + k, ids[q + k], k == 0 && i % 2, kind == 1 || kind == 2 ? mask.data() : nullptr});
            const auto a = step(rows);
            for (int k = 0; k < n; k++) {
                const RowAdj adj{s, rows.data() + 1, k};
                Sampling plain = s;
                plain.bias.clear(), plain.presence = plain.frequency = 0.f;
                all++, good += e.host_pick(e.last.at[k], q + k + 1, s, rows[k].mask, adj) == a[k] && allowed(a[k], rows[k].mask, s) && adj.of(a[k]) > -1e30f;
                moved += e.host_pick(e.last.at[k], q + k + 1, plain, rows[k].mask, RowAdj{plain, nullptr, 0}) != a[k];
            }
            commit({{0, rows[0].sure ? 1 : 0}});
            if (rows[0].sure) prefill_prompts({{ids.begin(), ids.begin() + np}});
        }
        snprintf(t, sizeof t, "steps of 1 to 8 rows, %s: %d of %d rows as the host", kind == 0 ? "no mask" : kind == 1 ? "half of the tokens allowed" : kind == 2 ? "few tokens allowed" : kind == 3 ? "bans" : kind == 4 ? "penalties" : "bias", good, all);
        verdict(t, good == all && (kind < 4 || moved > 2), kind < 4 ? "" : (std::to_string(moved) + " other tokens than without").c_str());
    }
    // a mask without any token: the reply gets the end token, and the engine goes on
    prefill_prompts({{ids.begin(), ids.begin() + np}});
    std::fill(mask.begin(), mask.end(), 0u);
    Sampling s0; s0.temp = 1.f, s0.seed = 4;
    int got = -5;
    sampling(0, s0);
    try { got = step({{0, np - 1, ids[np - 1], true, mask.data()}})[0], commit({{0, 1}}); } catch (const std::exception& x) { printf("  %s\n", x.what()); }
    verdict("a mask that allows no token gives the end token", got == 2 && !e.dead);
    printf("sample: %d of %d ok\n", runs - bad, runs);
    return !bad;
}
