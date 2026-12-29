// Stage table from the per-block timestamps of an M5_PROF build: the last PROF_S steps. Piece of engine.cu.
void Engine::profile() const {
    const int ng = m->ng;
#ifdef M5_PROF
    constexpr double CEIL = 892.7;   // GB/s per card, measured read ceiling
    struct Acc { double span = 0, gap = 0, wait = 0, excess = 0, mb = 0; int n = 0, blocks = 0; };
    std::map<std::string, std::array<Acc, MAXCARDS>> acc;
    std::vector<std::string> order;
    const auto& C = m->c;
    const size_t NL = C[0].labs.size();
    std::vector<std::vector<u64>> lg(ng);
    for (int r = 0; r < ng; r++) {
        C[r].use();
        lg[r].resize((size_t)PROF_S * PROF_L * PROF_B * PROF_E);
        CU(cudaMemcpy(lg[r].data(), C[r].plog, lg[r].size() * 8, cudaMemcpyDeviceToHost));
    }
    auto at = [&](int r, int s, size_t i, int b, int k) { return lg[r][(((size_t)s * PROF_L + i) * PROF_B + b) * PROF_E + k]; };
    auto wait = [&](int r, int s, size_t i) {
        const int a = C[r].labs[i].ar;
        if (a < 0) return 0.;
        // (four cards: the wait for the third peer has no mark of its own and is not in it)
        const u64 t = at(r, s, i, a, 2), v = std::max({at(r, s, i, a, 3), at(r, s, i, a, 4), at(r, s, i, a, 5)});
        return v > t ? (v - t) * 1e-3 : 0.;
    };
    double tot[MAXCARDS] = {}, gaps[MAXCARDS] = {}, waits[MAXCARDS] = {}, exc[MAXCARDS] = {};
    for (int r = 0; r < ng; r++)
        for (int s = 0; s < PROF_S; s++) {
            u64 pe = 0;
            for (size_t i = 1; i < NL; i++) {
                const Lab& l = C[r].labs[i];
                u64 a = ~0ull, b = 0;
                for (int k = 0; k < std::min(l.blocks, PROF_B); k++) if (at(r, s, i, k, 0)) a = std::min(a, at(r, s, i, k, 0)), b = std::max(b, at(r, s, i, k, 1));   // 0: a block only a larger context bucket has
                if (!acc.count(l.name)) order.push_back(l.name);
                Acc& q = acc[l.name][r];
                double mn = wait(0, s, i);
                for (int c = 1; c < ng; c++) mn = std::min(mn, wait(c, s, i));
                const double w = wait(r, s, i), g = pe ? ((double)a - (double)pe) * 1e-3 : 0;
                q.span += (b - a) * 1e-3, q.gap += g, q.wait += w, q.excess += w - mn, q.mb += l.bytes * 1e-6, q.n++, q.blocks = l.blocks;
                gaps[r] += g, tot[r] += (b - a) * 1e-3, waits[r] += w, exc[r] += w - mn;
                pe = b;
            }
        }
    printf("\nprofile of %d steps. us per launch: span, idle gap before it, floor = MB / %.1f GB/s; ms over = (span + gap - floor) per step, card 0\n", PROF_S, CEIL);
    printf("%-20s %4s %6s %8s %7s %6s %7s %8s |", "launch", "n", "blocks", "MB", "span", "gap", "floor", "ms over");
    for (int r = 0; r < ng; r++) printf("   span%d", r);
    printf(" | wait on the other cards above the fastest, by card\n");
    for (auto& n : order) {
        auto& a = acc[n];
        const double k = a[0].n, fl = a[0].mb / k / CEIL * 1e3;
        printf("%-20s %4.0f %6d %8.3f %7.2f %6.2f %7.2f %8.3f |", n.c_str(), k / PROF_S, a[0].blocks, a[0].mb / k, a[0].span / k, a[0].gap / k, fl, ((a[0].span + a[0].gap) / k - fl) * k / PROF_S * 1e-3);
        for (const Acc& x : a) printf(" %7.2f", x.span / k);
        printf(" |");
        for (const Acc& x : a) printf(" %.2f", x.excess / k);
        printf("\n");
    }
    for (auto& n : order) {
        size_t i0 = 0;
        while (C[0].labs[i0].name != n) i0++;
        const auto& sub = C[0].labs[i0].sub;
        if (sub.empty()) continue;
        printf("%s: us after the first block's start (first start, first ready, last ready, last end)\n", n.c_str());
        for (size_t j = 0; j < sub.size(); j++) {
            double a0 = 0, r0 = 0, r1 = 0, e1 = 0, sn = 0, rc = 0; int k = 0, x3 = 0;
            for (int s = 0; s < PROF_S; s++) for (size_t i = 1; i < NL; i++) if (C[0].labs[i].name == n) {
                const Sub& q = C[0].labs[i].sub[j];
                u64 st = ~0ull, a = ~0ull, b = ~0ull, c = 0, d = 0;
                for (int x = 0; x < std::min(C[0].labs[i].blocks, PROF_B); x++) if (at(0, s, i, x, 0)) st = std::min(st, at(0, s, i, x, 0));
                for (int x = q.first; x < std::min(q.first + q.n, PROF_B); x++) if (at(0, s, i, x, 0)) { const u64 rd = at(0, s, i, x, 6); a = std::min(a, at(0, s, i, x, 0)), b = std::min(b, rd), c = std::max(c, rd), d = std::max(d, at(0, s, i, x, 1)); }
                if (a == ~0ull) continue;
                u64 s2 = 0, s3 = 0;                      // exchanges: the last block to have sent its words, to have received all of them
                for (int x = q.first; x < std::min(q.first + q.n, PROF_B); x++) s2 = std::max(s2, at(0, s, i, x, 2)), s3 = std::max({s3, at(0, s, i, x, 3), at(0, s, i, x, 4), at(0, s, i, x, 5)});
                if (s2 > st && s3 > st) sn += (s2 - st) * 1e-3, rc += (s3 - st) * 1e-3, x3++;
                a0 += (a - st) * 1e-3, r0 += b > st ? (b - st) * 1e-3 : 0, r1 += c > st ? (c - st) * 1e-3 : 0, e1 += (d - st) * 1e-3, k++;
            }
            if (k) printf("    %-10s %4d blocks  %7.2f %7.2f %7.2f %7.2f", sub[j].name, sub[j].n, a0 / k, r0 / k, r1 / k, e1 / k);
            if (k) printf(x3 ? "   sent %.2f received %.2f\n" : "\n", sn / std::max(x3, 1), rc / std::max(x3, 1));
        }
    }
    // M5_PROF_BLOCKS=NAME: the blocks of every job of the launches whose name starts with NAME, card 0, all recorded steps: when they start, how long they live, when they end (quartiles)
    if (const char* want = getenv("M5_PROF_BLOCKS"); want && *want) for (auto& n : order) {
        if (n.rfind(want, 0) != 0) continue;
        size_t i0 = 0;
        while (C[0].labs[i0].name != n) i0++;
        const auto& sub = C[0].labs[i0].sub;
        printf("%s: blocks of a job, us after the launch's first start: start | life | end, each least, quartiles, most\n", n.c_str());
        for (size_t j = 0; j < sub.size(); j++) {
            std::vector<double> a, b, e;
            for (int s = 0; s < PROF_S; s++) for (size_t i = 1; i < NL; i++) if (C[0].labs[i].name == n) {
                const Sub& q = C[0].labs[i].sub[j];
                u64 st = ~0ull;
                for (int x = 0; x < std::min(C[0].labs[i].blocks, PROF_B); x++) if (at(0, s, i, x, 0)) st = std::min(st, at(0, s, i, x, 0));
                for (int x = q.first; x < std::min(q.first + q.n, PROF_B); x++) if (at(0, s, i, x, 0)) a.push_back((at(0, s, i, x, 0) - st) * 1e-3), b.push_back((at(0, s, i, x, 1) - at(0, s, i, x, 0)) * 1e-3), e.push_back((at(0, s, i, x, 1) - st) * 1e-3);
            }
            if (a.empty()) continue;
            auto qs = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); const size_t m = v.size() - 1; char t[96]; snprintf(t, 96, "%5.1f %5.1f %5.1f %5.1f %5.1f", v[0], v[m / 4], v[m / 2], v[m * 3 / 4], v[m]); return std::string(t); };
            printf("    %-10s %4d blocks  %s | %s | %s\n", sub[j].name, sub[j].n, qs(a).c_str(), qs(b).c_str(), qs(e).c_str());
        }
    }
    for (int r = 0; r < ng; r++) printf("card %d: spans %.3f ms + gaps %.3f ms per step; exchange waits %.3f ms, of it %.3f ms above the fastest card\n", r, tot[r] / PROF_S * 1e-3, gaps[r] / PROF_S * 1e-3, waits[r] / PROF_S * 1e-3, exc[r] / PROF_S * 1e-3);
#endif
}
