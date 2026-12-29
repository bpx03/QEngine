// The split K/V cache (Config::kv_split): jobs of its launches, for steps, MTP passes and passes over many conversations. Piece of engine_cards.cuh; its buffers: step_cache.cuh.
// Kernels and the order of the exchanges: kernels/attention_split.cuh. Which card holds what: kv_split.h. The prefill puts the rows of all cards together (prefill.cuh, Pieces).
// cap (a context bucket) counts positions; KvMap::most(cap) is the most rows of it that a card holds: kv_held(0, cap, NG) with the equal split.
static int split_scan(const Card& c, int cap) { return c.km->even ? kv_held(0, cap, NG) : c.held(cap); }   // rows that a launch for `cap` positions has scan blocks for
static int split_words(const Card& c, int cap) {           // words of scores that the peers send for a row at most
    if (c.km->even) return NG == 4 ? cap / 32 * 9 : NG > 1 ? cap / 4 : 0;   // peers x rows of a card / 8 x 3 (2 cards: a quarter more than needed)
    int n = 0;
    for (int t = 0; t < NG; t++) if (t != c.turn) n += (c.km->held(t, cap) + 7) / 8 * 3;
    return n;
}
template <int F, int SP = 1> struct SplitJobs {            // F: the form of the K/V rows (kv_form.h); SP: kernels/kv_place.cuh
    KvPut<F, SP> put; ScanSP sc; ScIn<SP> in; QAll qa; Own<SP> own; AttnSPT<SP> at; MergeS<SP> mg; NeedOf<F> need; CandP cd; IndexPut<SP> ix; ScanTP st; SelectG<SP> sg;   // need: Config::kv_ram only; ix, st, sg: topk_on
    AttnW<F, SP> attn(int nblk) const { return {at, in.r0, in.nr, nblk}; }
};
// v: the cards whose receive buffers belong together; at: -1: all rows of the step, else only this one, in buffers for a single row; idx: of the exchanges, below 40 in a main step
template <int F, int SP = 1> static SplitJobs<F, SP> split_jobs(std::vector<Card>& v, const Card& c, const Card& scratch, const Layer& l, int nh, int cap, const Config& cfg, const unsigned* cnt, int idx, int at, unsigned where) {
    const int r = c.r, o = std::max(at, 0);
    const u64 rs = kv_rstr(*c.km, c.ctx, c.counts);
    const int sr = score_stride(c, cap);
    const float* yq = c.y + nh * 256 + 512;
    SplitJobs<F, SP> j{};
    HxP e{};
    for (int i = 0; i < NG - 1; i++) {                     // peer i of this card
        const int g = (r + 1 + i) % NG, me = from_of(r, g);
        e.wr[g] = v[g].hx + (u64)me * HXH * HXW * 16 - o * HXB;
        j.sc.wr[i] = v[g].rsc + me * scratch.rows * rs - o * rs;
        j.in.rd[i] = scratch.rsc + i * scratch.rows * rs - o * rs, j.in.turn[i] = kv_turn(g, NG);
    }
    e.rd = c.hx - o * HXB, e.cnt = cnt, e.rank = r, e.idx = 2 * idx;
    static_cast<ScanP&>(j.sc) = {l.ik, yq, c.ydb, l.kw, l.kb, ctl(c), c.isc, cfg.fp8_act, c.pages(), cap};
    j.sc.cnt = cnt, j.sc.rstr = rs, j.sc.turn = c.turn, j.sc.topk = cfg.topk, j.sc.idx = idx;
    j.in.sc = c.isc, j.in.ctl = ctl(c), j.in.cnt = cnt, j.in.rstr = rs, j.in.cap = cap, j.in.topk = cfg.topk, j.in.idx = idx, j.in.r0 = o, j.in.nr = at < 0 ? c.nr : 1;
    float* qa = scratch.qa - (size_t)o * QAS;
    int *own = scratch.own - (size_t)o * KSEL, *nown = scratch.nown - o;
    j.qa = {e, c.y, qa}, j.own = {c.sel, own, nown, ctl(c), cfg.topk, c.turn, c.pages(), cap > cfg.topk ? 2 * c.lastk : (int)c.ram};
    // K/V in host memory: Own lists the rows also without a selection, Need puts them into the cache, the attention reads the cache (or host memory for ~row)
    static_cast<AttnP&>(j.at) = {c.ram ? l.kc.d : l.kv, cap > cfg.topk || c.ram ? own : nullptr, qa, c.part - (size_t)o * NGRP * PTS * 4, c.xo, ctl(c), nh, cfg.topk, cfg.fp8_act, c.pages(), where, l.kv};
    j.need = {l.kc, own, nown, ctl(c)};
    for (int i = 0; i < NG - 1; i++) j.cd.wr[i] = j.sc.wr[i], j.cd.rd[i] = j.in.rd[i], j.cd.pt[i] = j.in.turn[i];
    j.cd.turn = c.turn, j.cd.sc = c.isc, j.cd.own = own, j.cd.ctl = ctl(c), j.cd.cnt = cnt, j.cd.rstr = rs, j.cd.cap = cap, j.cd.topk = cfg.topk, j.cd.idx = idx, j.cd.cs = scratch.csc, j.cd.cp = scratch.cpo, j.cd.sel = c.sel, j.cd.g = c.selg;
    j.at.nown = nown, j.at.turn = c.turn, j.mg = {j.at, e};
    j.ix.p = {l.ik, c.ydb, l.kw, l.kb, ctl(c), c.pages(), c.turn};
    SgP sg{ctl(c), cnt, c.selg, scratch.hint, {}, {}, rs, cfg.topk, c.turn, idx};
    for (int i = 0; i < NG - 1; i++) sg.wr[i] = j.sc.wr[i], sg.rd[i] = j.in.rd[i];
    j.st = {l.ik, yq, c.ydb, ctl(c), c.isc, c.pages(), sr, cfg.topk, c.turn, c.nr, c.spread(164), sg};
    j.sg.p = {sg, c.isc, own, nown, c.sel, c.pages(), sr, c.nr <= 8};
    MCHECK((u64)rs >= SelectG<SP>::bytes, "receive buffer of a selection: %llu bytes", rs);
    static_cast<KvP&>(j.put.p) = {l.kv, l.ik, c.y, c.ydb, l.kw, l.kb, ctl(c), nh, c.pages(), l.kc.map}, j.put.p.turn = c.turn;
    return j;
}
// Up to this context bucket the scan is short and runs behind the queries, in their launch, on SCAN_NB blocks; above it has a launch of its own
constexpr int SCAN_BESIDE = 16384, SCAN_NB = 41;
// calls f(F, SP) with the kernels of this card's K/V cache: the one place where the form that the start chose becomes a template argument. An uneven split (K/V in host memory) has no 16-bit form (kv_uneven_can)
template <int F, class G> static void split_pick_as(const Card& c, const G& f) {
    constexpr std::integral_constant<int, F> form{};
    if constexpr (uneven_can(NG) && kv_uneven_can(F)) if (c.split && !c.km->even) { f(form, std::integral_constant<int, 2>{}); return; }
    f(form, std::integral_constant<int, 1>{});
}
template <class G> static void kv_pick(const Card& c, const G& f) {   // f(form)
    if (c.form == KV_BF16) f(std::integral_constant<int, KV_BF16>{}); else if (c.form == KV_K4) f(std::integral_constant<int, KV_K4>{}); else f(std::integral_constant<int, KV_FP8>{});
}
template <class G> static void split_pick(const Card& c, const G& f) { kv_pick(c, [&](auto form) { split_pick_as<decltype(form)::value>(c, f); }); }
