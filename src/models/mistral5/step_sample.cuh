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
void Engine::Impl::row_logits(int at) {                    // of the place `at` of the last step, into hdots
    for (Card& k : c) {
        k.use();
        head_all(k, k.x1 + (size_t)at * RS, k.ss1 + (size_t)at * sh.SSS);
        CU(cudaMemcpyAsync(hdots[k.r], k.dots, (sh.VRM + 1) * 4, cudaMemcpyDeviceToHost, k.s));
    }
    sync_all();
}
int Engine::Impl::host_pick(int at, int pos, const Sampling& s, const unsigned* mask, const RowAdj& adj) {
    const double t0 = now_s();
    row_logits(at);
    host_picks++;
    const float f = hdots[0][sh.VRM];
    std::vector<std::pair<float*, float>> was;
    auto of = [this](int id) { int g = ng - 1; while (id < sh.VR0[g]) g--; return hdots[g] + (id - sh.VR0[g]); };
    if (adj.on()) adj.each([&](int id, float x) { float* q = of(id); was.push_back({q, *q}), *q += x / f; });
    const float* a[MAXCARDS];                              // card g's rows, from the vocabulary's first
    for (int g = 0; g < MAXCARDS; g++) a[g] = g < ng ? hdots[g] - sh.VR0[g] : nullptr;
    const int v1 = ng > 1 ? sh.VR0[1] : VOCAB, v2 = ng > 2 ? sh.VR0[2] : VOCAB, v3 = ng > 3 ? sh.VR0[3] : VOCAB;
    auto x = [=](int i) { return i < v1 ? a[0][i] : i < v2 ? a[1][i] : i < v3 ? a[2][i] : a[3][i]; };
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
    const Shape& sh = m->sh; const int ng = m->ng;
    Impl& e = *m;
    e.alive();
    MCHECK(row >= 0 && row < (int)e.last.at.size(), "row %d of %zu", row, e.last.at.size());
    e.row_logits(e.last.at[row]);
    out.resize(VOCAB);
    for (int g = 0; g < ng; g++) std::copy(e.hdots[g], e.hdots[g] + sh.VR[g], out.begin() + sh.VR0[g]);
    return e.hdots[0][sh.VRM];
}
long long Engine::host_picks() const { return m->host_picks; }
void Engine::warm(int rows, bool sampled) {
    Impl& e = *m;
    e.alive();
    for (int b : e.buckets) for (int r = 1; r <= std::min(rows, e.cfg.rows); r++) {
        e.capture(r, b, r > 1, sampled, e.cfg.seqs > 1, e.steered(0));
        if (e.cfg.mtp) e.mtp_capture(r, e.pass_bucket(b));
    }
}
