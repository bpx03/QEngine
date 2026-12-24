// The split K/V cache (Config::kv_split): buffers and jobs of its launches, for steps, MTP passes and passes over many conversations. Piece of engine.cu.
// Kernels and the order of the exchanges: kernels/attention_split.cuh. Which card holds what: kv_split.h. The prefill puts the rows of all cards together (prefill.cuh, Pieces).
// cap (a context bucket) counts positions; KvMap::most(cap) is the most rows of it that a card holds: kv_held(0, cap) with the equal split.
static int split_scan(const Card& c, int cap) { return c.km->even ? kv_held(0, cap) : c.held(cap); }   // rows that a launch for `cap` positions has scan blocks for
static int split_words(const Card& c, int cap) {           // words of scores that the peers send for a row at most
    if (c.km->even) return ng_pick(0, cap / 4, cap / 4, cap / 32 * 9);   // peers x rows of a card / 8 x 3 (2 cards: a quarter more than needed)
    int n = 0;
    for (int t = 0; t < NG; t++) if (t != c.turn) n += (c.km->held(t, cap) + 7) / 8 * 3;
    return n;
}
// The scan on tensor cores and the selection by a cutoff (attention_topk.cuh); M5_SCAN_TC=0: the scalar scan and lists of candidates. Unrounded activations (test) have only that one
static bool topk_on(const Card& c) {
    static const bool on = !getenv("M5_SCAN_TC") || atoi(getenv("M5_SCAN_TC"));
    return on && c.split && !c.raw;
}
// Card::counts: no launch wants the scores of all positions, so the buffers have the size that this selection uses [m5-vram-scores]. The passes of the MTP layer have the other scan, where they scan at all
static bool mtp_window() { static const bool on = !getenv("M5_MTP_WIN") || atoi(getenv("M5_MTP_WIN")); return on; }   // 0: the passes score and select over the whole history, as the main steps do
static bool counts_only(const Card& c, const Config& f) { return topk_on(c) && (!f.mtp || mtp_window()) && env_int("M5_SCORES", 1); }   // 0: decode steps: buffers for the scores of all positions of all cards, as before
static int score_stride(const Card& c, int cap) { return topk_on(c) ? kv_score_rows(*c.km, c.r, cap) : cap; }   // floats from a row's scores to the next one's, in a launch for `cap` positions
// buffers for R rows of a step; only the main step's Card gets the scores and the scratch, the passes share what has no short tags
static void split_init(Card& k, int R) {
    k.rsc = k.rx(kv_rsc_bytes(*k.km, R, k.ctx, k.counts), true), k.hx = k.rx(R * HXB);
    k.qa = k.mal<float>((u64)R * QAS), k.own = k.mal<int>((u64)R * KSEL), k.nown = k.mal<int>(R), k.hint = k.mal<unsigned>((u64)(k.seqs + 1) * 64, true), k.csc = k.mal<float>((u64)R * CANDS, true), k.cpo = k.mal<int>((u64)R * CANDS);
}
template <bool RAW, int SP = 1> struct SplitJobs {         // SP: kernels/kv_place.cuh
    KvPut<RAW, SP> put; ScanSP sc; ScIn<SP> in; QAll qa; Own<SP> own; AttnSPT<SP> at; MergeS<SP> mg; Need need; CandP cd; IndexPut<SP> ix; ScanTP st; SelectG<SP> sg;   // need: Config::kv_ram only; ix, st, sg: topk_on
    AttnW<RAW, SP> attn(int nblk) const { return {at, in.r0, in.nr, nblk}; }
};
// v: the cards whose receive buffers belong together; at: -1: all rows of the step, else only this one, in buffers for a single row; idx: of the exchanges, below 40 in a main step
template <bool RAW, int SP = 1> static SplitJobs<RAW, SP> split_jobs(std::array<Card, NG>& v, const Card& c, const Card& scratch, const Layer& l, int nh, int cap, const Config& cfg, const unsigned* cnt, int idx, int at, unsigned where) {
    const int r = c.r, o = std::max(at, 0);
    const u64 rs = kv_rstr(*c.km, c.ctx, c.counts);
    const int sr = score_stride(c, cap);
    const float* yq = c.y + nh * 256 + 512;
    SplitJobs<RAW, SP> j{};
    HxP e{};
    for (int i = 0; i < NG - 1; i++) {                     // peer i of this card
        const int g = (r + 1 + i) % NG, me = from_of(r, g);
        e.wr[g] = v[g].hx + (u64)me * HXH * HXW * 16 - o * HXB;
        j.sc.wr[i] = v[g].rsc + me * scratch.rows * rs - o * rs;
        j.in.rd[i] = scratch.rsc + i * scratch.rows * rs - o * rs, j.in.turn[i] = kv_turn(g);
    }
    e.rd = c.hx - o * HXB, e.cnt = cnt, e.rank = r, e.idx = 2 * idx;
    static_cast<ScanP&>(j.sc) = {l.ik, yq, c.ydb, l.kw, l.kb, c.ctl, c.isc, cfg.fp8_act, c.pages(), cap};
    j.sc.cnt = cnt, j.sc.rstr = rs, j.sc.turn = c.turn, j.sc.topk = cfg.topk, j.sc.idx = idx;
    j.in.sc = c.isc, j.in.ctl = c.ctl, j.in.cnt = cnt, j.in.rstr = rs, j.in.cap = cap, j.in.topk = cfg.topk, j.in.idx = idx, j.in.r0 = o, j.in.nr = at < 0 ? c.nr : 1;
    float* qa = scratch.qa - (size_t)o * QAS;
    int *own = scratch.own - (size_t)o * KSEL, *nown = scratch.nown - o;
    j.qa = {e, c.y, qa}, j.own = {c.sel, own, nown, c.ctl, cfg.topk, c.turn, c.pages(), cap > cfg.topk ? 2 * c.lastk : (int)c.ram};
    // K/V in host memory: Own lists the rows also without a selection, Need puts them into the cache, the attention reads the cache (or host memory for ~row)
    static_cast<AttnP&>(j.at) = {c.ram ? l.kc.d : l.kv, cap > cfg.topk || c.ram ? own : nullptr, qa, c.part - (size_t)o * NGRP * PTS * 4, c.xo, c.ctl, nh, cfg.topk, cfg.fp8_act, c.pages(), where, l.kv};
    j.need = {l.kc, own, nown, c.ctl};
    for (int i = 0; i < NG - 1; i++) j.cd.wr[i] = j.sc.wr[i], j.cd.rd[i] = j.in.rd[i], j.cd.pt[i] = j.in.turn[i];
    j.cd.turn = c.turn, j.cd.sc = c.isc, j.cd.own = own, j.cd.ctl = c.ctl, j.cd.cnt = cnt, j.cd.rstr = rs, j.cd.cap = cap, j.cd.topk = cfg.topk, j.cd.idx = idx, j.cd.cs = scratch.csc, j.cd.cp = scratch.cpo, j.cd.sel = c.sel, j.cd.g = c.selg;
    j.at.nown = nown, j.at.turn = c.turn, j.mg = {j.at, e};
    j.ix.p = {l.ik, c.ydb, l.kw, l.kb, c.ctl, c.pages(), c.turn};
    SgP sg{c.ctl, cnt, c.selg, scratch.hint, {}, {}, rs, cfg.topk, c.turn, idx};
    for (int i = 0; i < NG - 1; i++) sg.wr[i] = j.sc.wr[i], sg.rd[i] = j.in.rd[i];
    j.st = {l.ik, yq, c.ydb, c.ctl, c.isc, c.pages(), sr, cfg.topk, c.turn, c.nr, c.spread(164), sg};
    j.sg.p = {sg, c.isc, own, nown, c.sel, c.pages(), sr, c.nr <= 8};
    MCHECK((u64)rs >= SelectG<SP>::bytes, "receive buffer of a selection: %llu bytes", rs);
    static_cast<KvP&>(j.put.p) = {l.kv, l.ik, c.y, c.ydb, l.kw, l.kb, c.ctl, nh, c.pages(), l.kc.map}, j.put.p.turn = c.turn;
    return j;
}
// Up to this context bucket the scan is short and runs behind the queries, in their launch, on SCAN_NB blocks; above it has a launch of its own
constexpr int SCAN_BESIDE = 16384, SCAN_NB = 41;
// a row's scores by position and its selected positions from all cards, after a step with topk_on; for the checks. n: positions
static void topk_read(const std::array<Card, NG>& v, int row, int n, int cap, std::vector<float>& s, std::vector<int>& sel) {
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
// calls f(RAW, SP) with the kernels of this card's K/V cache. An uneven split (K/V in host memory) has no unrounded form
template <class F> static void split_pick(const Card& c, const F& f) {
    if (c.raw) f(std::true_type{}, std::integral_constant<int, 1>{});
#if M5_NG == 3
    else if (c.split && !c.km->even) f(std::false_type{}, std::integral_constant<int, 2>{});
#endif
    else f(std::false_type{}, std::integral_constant<int, 1>{});
}
// K/V rows (or index rows, whole tiles of 4) of the first n positions of a sequence, in the order of the positions, from all cards; for the checks
std::vector<char> Engine::Impl::cache(const std::array<Card, NG>& v, size_t layer, int seq, int n, bool index) {
    const u64 b = index ? v[0].ixb() : v[0].kvb(), m = index ? (n + 3) / 4 * 4 : n;
    std::vector<char> x(m * b);
    for (int g = 0; g < (v[0].split ? NG : 1); g++) {
        const Card& k = v[g];
        const int h = k.held((int)m), step = k.split ? KVBL : std::max(h, 1);
        const std::vector<char> y = rows(k, k.L[layer], seq, h, index);
        for (int i = 0; i < h; i += step) memcpy(x.data() + (k.split ? k.km->pos(k.turn, i) : i) * b, y.data() + i * b, std::min(step, h - i) * b);
    }
    return x;
}
