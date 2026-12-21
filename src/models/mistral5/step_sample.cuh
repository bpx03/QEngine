// Sampling on the host side: parameters of a row, the rule over all logits for rows that the cards could not prove, masks and bans. Piece of engine.cu. The rule: sample_rule.h.
static SmpRow smp_row(const Sampling& s, int pos, const unsigned* mask) {   // pos: of the token that is chosen
    SmpRow r{};
    if (mask || !s.ban.empty() || s.adjusts()) r.flags |= SF_TOP;
    if (!(s.temp > 0.f)) return r;
    r.it = 1.f / s.temp, r.lnp = s.min_p > 0.f ? logf(std::min(s.min_p, 1.f)) : -INFINITY, r.top_p = s.top_p, r.top_k = s.top_k, r.key = noise_key(s.seed, pos);
    r.flags |= (s.top_k > 0 ? SF_TOPK : 0u) | (s.top_p < 1.f ? SF_TOPP : 0u);
    return r;
}
static bool allowed(int id, const unsigned* mask, const Sampling& s) {
    return (!mask || (mask[id >> 5] >> (id & 31) & 1)) && std::find(s.ban.begin(), s.ban.end(), id) == s.ban.end();
}
// What penalties and bias add to the logits of a row; more: the drafts before it in the step, which count as if they had come. If nothing is added to the best token and to the winner, and nothing
// anywhere is raised, then both stay what they are: the bounds of all others only fall. So the cards' choice holds, unless top_k or top_p are on, whose set could grow
struct RowAdj {
    const Sampling& s; const Row* more; int n;
    bool on() const { return s.adjusts(); }
    bool up() const { if (s.presence < 0.f || s.frequency < 0.f) return true; for (auto& b : s.bias) if (b.second > 0.f) return true; return false; }
    float of(int id) const {
        int c = 0;
        if (s.presence != 0.f || s.frequency != 0.f) { if (auto i = s.seen.find(id); i != s.seen.end()) c = i->second; for (int k = 0; k < n; k++) c += more[k].tok == id; }
        const auto b = s.bias.find(id);
        const float x = b == s.bias.end() ? 0.f : b->second <= -100.f ? -INFINITY : b->second;
        return c ? x - s.frequency * c - s.presence : x;
    }
    template <class F> void each(const F& f) const {
        std::set<int> ids;
        for (auto& b : s.bias) ids.insert(b.first);
        if (s.presence != 0.f || s.frequency != 0.f) { for (auto& c : s.seen) ids.insert(c.first); for (int k = 0; k < n; k++) if (more[k].tok < VOCAB) ids.insert(more[k].tok); }
        for (int id : ids) f(id, of(id));
    }
};
// The rule over all logits: x(id) is the logit's sum without the norm factor f
template <class X> static int pick_rule(const X& x, float f, const SmpRow& r, const unsigned* mask, const Sampling& s) {
    const float ff = r.it > 0.f ? f * r.it : 1.f;
    auto each = [&](const auto& fn) {
        if (!mask) { for (int i = 0; i < VOCAB; i++) fn(i, x(i)); return; }
        for (int w = 0; w < VOCAB / 32; w++) for (unsigned m = mask[w]; m; m &= m - 1) { const int i = 32 * w + __builtin_ctz(m); fn(i, x(i)); }
    };
    std::vector<int> ban = s.ban;
    std::sort(ban.begin(), ban.end());
    auto on = [&](int i) { return ban.empty() || !std::binary_search(ban.begin(), ban.end(), i); };
    float top = -INFINITY; int bi = -1;
    each([&](int i, float v) { if (v > top && on(i)) top = v, bi = i; });
    if (bi < 0 || !(r.it > 0.f)) return bi;
    float low = fmaf(top, ff, r.lnp);                      // z of the kept set is at least this
    std::vector<std::pair<float, int>> c;                  // {-z, id}: ascending is the order of the rule
    auto all_from = [&](float z0) { c.clear(); each([&](int i, float v) { if (v * ff >= z0 && on(i)) c.push_back({-(v * ff), i}); }); };
    if (r.flags & (SF_TOPK | SF_TOPP)) {
        const float zt = top * ff;
        size_t cut = SIZE_MAX;
        for (float d : {8.f, 16.f, INFINITY}) {            // mostly few rows are enough
            all_from(zt - d);
            const bool full = d == INFINITY || ((r.flags & SF_TOPK) && (int)c.size() >= r.top_k);
            if ((r.flags & SF_TOPK) && !full && !(r.flags & SF_TOPP)) continue;
            if ((r.flags & SF_TOPK) && !full) continue;
            std::sort(c.begin(), c.end());
            if ((r.flags & SF_TOPK) && (int)c.size() > r.top_k) c.resize(r.top_k);
            cut = c.size();
            if (!(r.flags & SF_TOPP)) break;
            double Z = 0, above = 0;
            if (r.flags & SF_TOPK) for (auto& q : c) Z += std::exp((double)(-q.first - zt));
            else each([&](int i, float v) { if (on(i)) Z += std::exp((double)(v * ff - zt)); });
            size_t n = 0;
            for (; n < c.size() && (n == 0 || above < (double)r.top_p * Z); n++) above += std::exp((double)(-c[n].first - zt));
            cut = n;
            if (n < c.size() || full || above >= (double)r.top_p * Z) break;
        }
        c.resize(std::min(cut, c.size()));
    } else all_from(low);
    float best = -INFINITY; int tok = bi;
    for (auto& q : c) if (-q.first >= low) {
        const float v = fmaf(x(q.second), ff, gumbel(r.key, (unsigned)q.second));
        if (v > best || (v == best && q.second < tok)) best = v, tok = q.second;
    }
    return tok;
}

void Engine::Impl::row_logits(int at) {                    // of the place `at` of the last step, into hdots
    for (Card& k : c) {
        k.use();
        k_head_all<<<164, 384, 0, k.s>>>(k.head.p, k.x1 + (size_t)at * RS, k.ss1 + (size_t)at * SSS, VR[k.r], k.dots);
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(hdots[k.r], k.dots, (HROWS + 1) * 4, cudaMemcpyDeviceToHost, k.s));
    }
    sync_all();
}
int Engine::Impl::host_pick(int at, int pos, const Sampling& s, const unsigned* mask, const RowAdj& adj) {
    const double t0 = now_s();
    row_logits(at);
    host_picks++;
    const float f = hdots[0][HROWS];
    std::vector<std::pair<float*, float>> was;
#if M5_NG == 3
    if (adj.on()) adj.each([&](int id, float x) { const int g = id < VR0[1] ? 0 : id < VR0[2] ? 1 : 2; float* q = hdots[g] + (id - VR0[g]); was.push_back({q, *q}), *q += x / f; });
    const float *a = hdots[0], *b = hdots[1] - VR0[1], *d = hdots[2] - VR0[2];
    auto x = [=](int i) { return i < VR0[1] ? a[i] : i < VR0[2] ? b[i] : d[i]; };
#else
    if (adj.on()) adj.each([&](int id, float x) { const int g = id < VR0[1] ? 0 : 1; float* q = hdots[g] + (id - VR0[g]); was.push_back({q, *q}), *q += x / f; });
    const float *a = hdots[0], *b = hdots[1] - VR0[1];
    auto x = [=](int i) { return i < VR0[1] ? a[i] : b[i]; };
#endif
    int t = pick_rule(x, f, smp_row(s, pos, mask), mask, s);
    if (t < 0 && mask && (!s.ban.empty() || adj.on())) {    // the mask allows only tokens that are banned: the mask wins
        for (auto& q : was) *q.first = q.second;
        Sampling r = s;
        r.ban.clear();
        t = pick_rule(x, f, smp_row(r, pos, mask), mask, r);
    }
    host_secs += now_s() - t0;
    if (t < 0) fprintf(stderr, "mistral5: the mask or the bans allow no token at position %d: the end token\n", pos);   // a broken mask ends its reply, nothing else
    return t < 0 ? 2 : t;
}

void Engine::sampling(int seq, const Sampling& s, bool go_on) {
    Impl& e = *m;
    MCHECK(e.tab, "sampling needs Config::rows > 1");
    MCHECK(seq >= 0 && seq < e.cfg.seqs, "sequence %d of %d", seq, e.cfg.seqs);
    for (int t : s.ban) MCHECK(t >= 0 && t < VOCAB, "token id %d out of range", t);
    Sampling x = s;
    for (auto& b : s.bias) MCHECK(b.first >= 0 && b.first < VOCAB && !std::isnan(b.second), "bias of token id %d", b.first);
    if (!(x.temp > 0.f) || !std::isfinite(x.temp) || x.top_k == 1) x.temp = 0.f;   // one candidate: the best token
    else x.temp = std::max(x.temp, 1e-3f);
    if (!(x.top_p > 0.f && x.top_p < 1.f)) x.top_p = 1.f;
    if (x.top_k < 0 || x.top_k >= VOCAB) x.top_k = 0;
    if (!(x.min_p > 0.f)) x.min_p = 0.f;
    if (go_on) x.seen = std::move(e.samp[seq].seen);
    e.samp[seq] = std::move(x);
}
Sampling Engine::sampling_of(int seq) const {
    MCHECK(m->tab && seq >= 0 && seq < m->cfg.seqs, "sequence %d of %d", seq, m->cfg.seqs);
    return m->samp[seq];
}
float Engine::logits(int row, std::vector<float>& out) {
    Impl& e = *m;
    e.alive();
    MCHECK(row >= 0 && row < (int)e.last.at.size(), "row %d of %zu", row, e.last.at.size());
    e.row_logits(e.last.at[row]);
    out.resize(VOCAB);
    for (int g = 0; g < NG; g++) std::copy(e.hdots[g], e.hdots[g] + VR[g], out.begin() + VR0[g]);
    return e.hdots[0][HROWS];
}
long long Engine::host_picks() const { return m->host_picks; }
void Engine::warm(int rows, bool sampled) {
    Impl& e = *m;
    e.alive();
    for (int b : e.buckets) for (int r = 1; r <= std::min(rows, e.cfg.rows); r++) {
        e.capture(r, b, r > 1, sampled, e.cfg.seqs > 1);
        if (e.cfg.mtp) e.mtp_capture(r, b);
    }
}
