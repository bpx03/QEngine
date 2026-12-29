// Checks of the steering ([m5-steer], kernels/steer.cuh) that need no reference (test only, m5_run --check-steer). Piece of engine.cu.
// Vector 0 has one direction d for all blocks. With the scale that takes d out exactly once, no write leaves anything along d, so what a stream has along d is what the embedding had, times the
// stream's ret of every write: known in advance, for the steps and for the prefill. Vector 1 has a direction per block: added in the last block alone, it changes the streams by wc x scale x w and
// nothing else. A row without a vector beside a steered one keeps its bits.
bool Engine::check_steer(const std::vector<int>& ids) {
    const int ng = m->ng;
    Impl& e = *m;
    const int nb = (int)e.blocks.size(), n = (int)ids.size() - 1;
    MCHECK(e.cfg.seqs == 2 && e.tab && e.pf && !e.cfg.mtp && n > 64 && e.cfg.steer.size() >= (size_t)4 * nb * H, "--check-steer: two sequences, a prefill, no drafter, two vectors");
    bool good = true;
    auto say = [&](bool ok, const char* fmt, auto... a) { good &= ok; printf("  %s: ", ok ? "ok    " : "FAILED"), printf(fmt, a...), printf("\n"), fflush(stdout); };
    auto vec = [&](int v, int mode, int b) { return e.cfg.steer.data() + ((size_t)(v * 2 + mode) * nb + b) * H; };
    std::vector<double> d(H);
    double al = 0;                                         // w = sqrt(al) d
    for (int i = 0; i < H; i++) al += (double)vec(0, 1, 0)[i] * vec(0, 1, 0)[i];
    for (int i = 0; i < H; i++) d[i] = vec(0, 1, 0)[i] / std::sqrt(al);
    const Steer off{}, out{0, 1, 0, nb - 1, (float)(1 / al)};
    auto along = [&](const float* r) { double x = 0; for (int i = 0; i < H; i++) x += r[i] * d[i]; return x; };
    auto norm = [&](const float* r) { double x = 0; for (int i = 0; i < H; i++) x += (double)r[i] * r[i]; return std::sqrt(x); };
    auto emb = [&](int tok) { double x = 0; for (int i = 0; i < H; i++) { const uint32_t u = (uint32_t)e.emb[(size_t)tok * H + i] << 16; float v; memcpy(&v, &u, 4); x += v * d[i]; } return x; };
    auto kept = [&](int k, int upto) { double x = 1; for (int b = 0; b < upto; b++) { x *= e.c[0].L[b].wmix.ret[k]; if (e.blocks[b].ffn) x *= e.c[0].L[b].wffn.ret[k]; } return x; };
    using Streams = std::array<std::vector<float>, 3>;
    auto streams = [&](int card, int row) {                // of a row of the last step
        std::vector<float> t(RREC);
        Card& k = e.c[card];
        k.use();
        CU(cudaMemcpy(t.data(), k.R + (size_t)e.last.at[row] * RREC, RREC * 4, cudaMemcpyDeviceToHost));
        Streams s;
        for (int q = 0; q < 3; q++) for (int i = 0; i < H; i++) s[q].push_back(t[i / ARV * 16 + q * ARV + i % ARV]);
        return s;
    };
    auto trial = [&](std::vector<int> seqs) {              // the same token once more, taken back afterwards
        std::vector<Row> r;
        for (int s : seqs) r.push_back({s, e.spos[s], ids[n], false});
        step(r), e.sync_all();
    };
    auto undo = [&](std::vector<int> seqs) { std::vector<std::pair<int, int>> a; for (int s : seqs) a.push_back({s, 0}); commit(a); };
    auto fill = [&](const Steer& s0, const Steer& s1) { for (int s = 0; s < 2; s++) begin(s), steer(s, s ? s1 : s0), prefill_more(s, ids.data(), n, ids[n]); };

    // ---- project: the prefill, every row of the last chunk on its owner; then a step
    for (int on = 0; on < 2; on++) {
        fill(on ? out : off, on ? out : off);
        const auto ln = e.pf->lanes();
        double worst = 0, most = 0;
        int rows = 0;
        const int first = n - (ln.back().t0 + ln.back().T);
        for (int r = 0; r < ng; r++) for (const PfLane& l : ln) {
            const int a = e.pf->lo(l.T, r), z = e.pf->lo(l.T, r + 1);
            std::vector<float> x((size_t)(z - a) * 3 * H);
            if (x.empty()) continue;
            e.c[r].use();
            CU(cudaMemcpy(x.data(), e.pf->c[r].R + (u64)l.l * e.pf->own * 3 * H, x.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = a; i < z; i++, rows++) for (int k = 0; k < 3; k++) {
                const float* p = &x[((size_t)(i - a) * 3 + k) * H];
                const double want = kept(k, nb - 1) * emb(ids[first + l.t0 + i]), len = norm(p);
                worst = std::max(worst, std::fabs(along(p) - want) / len), most = std::max(most, std::fabs(along(p)) / len);
            }
        }
        if (on) say(worst < 2e-4, "prefill, %d tokens: along the direction the streams differ from the embedding's part by %.1e of their length at most", rows, worst);
        else say(worst > 2e-3, "prefill without the vector: %.1e at most, so the test sees it", worst);
        trial({0});
        for (int g = 0; g < ng; g++) {
            const Streams s = streams(g, 0);
            worst = 0;
            for (int k = 0; k < 3; k++) worst = std::max(worst, std::fabs(along(s[k].data()) - kept(k, nb) * emb(ids[n])) / norm(s[k].data()));
            if (on || !g) say(on ? worst < 2e-4 : worst > 2e-3, "step%s, card %d: %.1e", on ? "" : " without the vector", g, worst);
        }
        undo({0});
    }

    // ---- both in one step: the row without a vector keeps its bits, the steered one is as alone
    fill(off, out);
    trial({0});
    const Streams a0 = streams(0, 0);
    undo({0}), trial({1});
    const Streams a1 = streams(0, 0);
    undo({1}), trial({0, 1});
    say(streams(0, 0) == a0 && streams(0, 1) == a1, "a row without a vector and a steered one in one step: as alone, bit for bit");
    bool eq = true;
    for (int g = 1; g < ng; g++) eq &= streams(g, 0) == streams(0, 0) && streams(g, 1) == streams(0, 1);
    say(eq, "their streams are the same on all cards");
    undo({0, 1});

    // ---- two choices in one chunk and in one step: the states and the streams as alone. Also two vectors, two modes, bands that overlap in part and one that ends before the last block
    auto pair = [&](const char* what, const Steer& a, const Steer& b) {
        std::vector<u64> h[2][2];
        Streams s[2][2];
        for (int j = 0; j < 2; j++) {
            begin(0), steer(0, a), begin(1), steer(1, b);
            if (j) prefill_multi({{0, ids.data(), n, ids[n]}, {1, ids.data(), n, ids[n]}});
            else for (int q = 0; q < 2; q++) prefill_more(q, ids.data(), n, ids[n]);
            for (int q = 0; q < 2; q++) h[j][q] = state_words(e, q);
            if (j) { trial({0, 1}); for (int q = 0; q < 2; q++) s[j][q] = streams(ng - 1, q); undo({0, 1}); }
            else for (int q = 0; q < 2; q++) { trial({q}), s[j][q] = streams(ng - 1, 0), undo({q}); }
        }
        say(h[0][0] == h[1][0] && h[0][1] == h[1][1] && h[0][0] != h[0][1], "%s, one chunk: the states as alone, bit for bit, and not the same", what);
        say(s[0][0] == s[1][0] && s[0][1] == s[1][1] && s[0][0] != s[0][1], "%s, one step: the streams as alone, bit for bit, and not the same", what);
    };
    pair("none beside a vector", off, out);
    pair("project in blocks 10..30 beside none", {0, 1, 10, 30, 6.f}, off);
    pair("two vectors, project in 5..20 and 10..39", {0, 1, 5, 20, 6.f}, {1, 1, 10, nb - 1, 6.f});
    pair("add in 3..12 beside project in 0..39", {1, 0, 3, 12, 1.f}, {1, 1, 0, nb - 1, 6.f});
    pair("one vector, two scales", {0, 1, 0, nb - 1, 6.f}, {0, 1, 0, nb - 1, 5.f});

    // ---- add, a direction per block: in the last block alone
    fill(off, off);
    trial({0, 1});
    const Streams b0 = streams(0, 0);
    say(streams(0, 1) == b0, "two sequences with the same prompt have the same streams");
    undo({0, 1});
    const float* w = vec(1, 0, nb - 1);
    const Steer add{1, 0, nb - 1, nb - 1, (float)(norm(b0[0].data()) / norm(w))};
    steer(1, add);
    trial({0, 1});
    const Streams b1 = streams(0, 1);
    say(streams(0, 0) == b0, "the row beside an added vector keeps its bits");
    undo({0, 1});
    for (int k = 0; k < 3; k++) {
        const float wc = e.blocks[nb - 1].ffn ? e.c[0].L[nb - 1].wffn.wc[k] : e.c[0].L[nb - 1].wmix.wc[k];
        double err = 0, len = 0;
        for (int i = 0; i < H; i++) { const double x = (double)wc * add.scale * w[i]; err += (b1[k][i] - (double)b0[k][i] - x) * (b1[k][i] - (double)b0[k][i] - x), len += x * x; }
        say(len > 0 && std::sqrt(err / len) < 1e-3, "add in the last block, stream %d: the difference is wc x scale x w up to %.1e", k, std::sqrt(err / len));
    }
    steer(1, off);
    printf("steering: %s\n", good ? "all ok" : "FAILED");
    return good;
}
