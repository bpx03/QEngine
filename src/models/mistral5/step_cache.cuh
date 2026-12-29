// The split K/V cache (Config::kv_split), host side: its buffers for steps and passes, and reads of it for the checks. Piece of engine.cu. The jobs of its launches: step_split.cuh.
// buffers for R rows of a step; only the main step's Card gets the scores and the scratch, the passes share what has no short tags
static void split_init(Card& k, int R) {
    k.rsc = k.rx(kv_rsc_bytes(*k.km, R, k.ctx, k.counts), true), k.hx = k.rx(R * k.shape->HXB);
    k.qa = k.mal<float>((u64)R * QAS), k.own = k.mal<int>((u64)R * KSEL), k.nown = k.mal<int>(R), k.hint = k.mal<unsigned>((u64)(k.seqs + 1) * 64, true), k.csc = k.mal<float>((u64)R * CANDS, true), k.cpo = k.mal<int>((u64)R * CANDS);
}
// a row's scores by position and its selected positions from all cards, after a step with topk_on; for the checks. n: positions
static void topk_read(const std::vector<Card>& v, int row, int n, int cap, std::vector<float>& s, std::vector<int>& sel) {
    s.assign(n, 0.f), sel.clear();
    for (const Card& k : v) {
        k.use();
        const int h = k.held(n);
        int m = 0;
        CU(cudaMemcpy(&m, k.nown + row, 4, cudaMemcpyDeviceToHost));
        MCHECK(m >= 0 && m <= KSEL, "card %d selected %d rows", k.r, m);
        std::vector<float> x(h);
        std::vector<int> a(m);
        CU(cudaMemcpy(x.data(), k.isc + (size_t)row * score_stride(k, cap), (size_t)h * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(a.data(), k.sel + (size_t)row * KSEL, (size_t)m * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < h; i++) s[k.km->pos(k.turn, i)] = x[i];
        sel.insert(sel.end(), a.begin(), a.end());
    }
    std::sort(sel.begin(), sel.end());
}
// K/V rows (or index rows, whole tiles of 4) of the first n positions of a sequence, in the order of the positions, from all cards; for the checks
std::vector<char> Engine::Impl::cache(const std::vector<Card>& v, size_t layer, int seq, int n, bool index) {
    const u64 b = index ? v[0].ixb() : v[0].kvb(), m = index ? (n + 3) / 4 * 4 : n;
    std::vector<char> x(m * b);
    for (int g = 0; g < (v[0].split ? ng : 1); g++) {
        const Card& k = v[g];
        const int h = k.held((int)m), step = k.split ? KVBL : std::max(h, 1);
        const std::vector<char> y = rows(k, k.L[layer], seq, h, index);
        for (int i = 0; i < h; i += step) memcpy(x.data() + (k.split ? k.km->pos(k.turn, i) : i) * b, y.data() + i * b, std::min(step, h - i) * b);
    }
    return x;
}
