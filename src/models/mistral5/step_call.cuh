// Steps with several rows, the host side: step() and commit(). Piece of engine.cu. The rules and the launches: step_rows.cuh.
int Engine::next_pos(int seq) const { MCHECK(seq >= 0 && seq < m->cfg.seqs, "sequence %d of %d", seq, m->cfg.seqs); return m->spos[seq]; }
int Engine::room(int seq) const { return m->cfg.ctx - next_pos(seq); }
bool Engine::broken() const { return m->dead; }
bool Engine::alive(int seq) const { MCHECK(seq >= 0 && seq < m->cfg.seqs, "sequence %d of %d", seq, m->cfg.seqs); return !m->sbad[seq]; }
const unsigned short* Engine::hidden(int card, int row) const { MCHECK(row >= 0 && row < (int)m->last.at.size(), "row %d of %zu", row, m->last.at.size()); return m->c.at(card).x1 + (size_t)m->last.at[row] * RS; }

std::vector<int> Engine::step(const std::vector<Row>& rows) { return step_sized(rows, 0); }
std::vector<int> Engine::step_sized(const std::vector<Row>& rows, int places) {
    const Shape& sh = m->sh;
    Impl& e = *m;
    e.alive();
    MCHECK(e.tab, "step() needs Config::rows > 1");
    MCHECK(!e.last.open, "the last step() has not been committed");
    MCHECK(!rows.empty() && (int)rows.size() <= e.cfg.rows, "%zu rows, at most %d", rows.size(), e.cfg.rows);
    // the rows of a sequence have to lie in one group of 8 (they see each other's raw projections there): gaps are filled with rows of the spare sequence
    std::vector<int> at(rows.size()), size;
    int n = 0;
    std::set<int> seen;
    for (size_t i = 0, j; i < rows.size(); i = j) {
        const int s = rows[i].seq;
        MCHECK(s >= 0 && s < e.cfg.seqs && seen.insert(s).second, "sequence %d of %d, or its rows are not together", s, e.cfg.seqs);
        MCHECK(!e.sbad[s], "sequence %d cannot go on after a NaN or Inf, reset it", s);
        for (j = i; j < rows.size() && rows[j].seq == s; j++) {
            MCHECK(rows[j].pos == e.spos[s] + (int)(j - i), "sequence %d: row at position %d, %d expected", s, rows[j].pos, e.spos[s] + (int)(j - i));
            MCHECK(e.tok_ok(rows[j].tok), "token id %d out of range", rows[j].tok);
            MCHECK(rows[j].pos < (int)e.pages[s].size() * sh.KVPG, "sequence %d has no page for position %d", s, rows[j].pos);
        }
        MCHECK(j - i <= 8, "at most 8 rows of a sequence in a step");
        size.push_back((int)(j - i)), n = std::max(n, rows[j - 1].pos + 1);
    }
    const Places pl = place_rows(size, e.cfg.rows);
    MCHECK(pl.n, "%zu rows of %zu sequences do not fit into Config::rows = %d places: the rows of a sequence need a place in one group of 8", rows.size(), size.size(), e.cfg.rows);
    const int cap = e.bucket(n), R = std::max(pl.n, std::min(places, e.cfg.rows));
    const bool solo = e.cfg.seqs > 1 && size.size() == 1 && R <= 8, mr = R > 1 || !rows[0].sure || (e.cfg.seqs > 1 && !solo);
    RowTab t{};
    t.n = R;
    for (int i = 0; i < R; i++) t.seq[i] = e.cfg.seqs, t.seg[i] = i;
    for (size_t s = 0, q = 0; s < size.size(); s++) for (int k = 0; k < size[s]; k++, q++) {
        const int i = at[q] = pl.at[s] + k;
        t.pos[i] = rows[q].pos, t.tok[i] = rows[q].tok, t.seq[i] = rows[q].seq, t.seg[i] = pl.at[s], t.keep[i] = !k && rows[q].sure;
    }
    // sampled rows, masks and bans: the rule of the sequence, the noise of the token's position
    bool smp = false;
    for (size_t q = 0; q < rows.size(); q++) smp |= e.samp[rows[q].seq].temp > 0.f;
    if (smp) {
        for (int i = 0; i < R; i++) t.smp[i] = SmpRow{};
        for (size_t q = 0; q < rows.size(); q++) t.smp[at[q]] = smp_row(e.samp[rows[q].seq], rows[q].pos + 1, rows[q].mask);
    }
    const bool st = e.any_steered(rows);
    const int kind = mr + 2 * smp + 4 * solo + 8 * st;
    e.capture(R, cap, mr, smp, solo, st);
    e.last.n = R, e.last.mr = mr;
    const unsigned tag = ++e.step;
    e.tab[tag & 7] = t;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::vector<int> out(rows.size());
    try {
        e.placer_wake();
        for (Card& k : e.c) { k.use(); CU(cudaGraphLaunch(k.graph.at({R, cap, kind}), k.s)); }
        const double t0 = now_s();
        for (size_t i = 0; i < rows.size(); i++) {
            u64 w;
            for (u64 q = 1; ((w = e.outr[at[i]]) >> 32) != tag; q++)
                if (!(q & 0xfffff)) {
                    for (Card& k : e.c) { k.use(); const cudaError_t x = cudaStreamQuery(k.s); MCHECK(!x || x == cudaErrorNotReady, "card %d stopped: %s; restart the process", k.r, cudaGetErrorString(x)); }
                    MCHECK(now_s() - t0 < STALL_S, "no token for %g s; restart the process", STALL_S);
                }
            const unsigned bad = (unsigned)w >> BAD_SHIFT;
            out[i] = bad ? -1 - (int)bad : (int)(w & (VOCAB - 1));
            const Sampling& s = e.samp[rows[i].seq];
            size_t i0 = i;                                 // its sequence's first row: the drafts behind it count for penalties
            while (i0 && rows[i0 - 1].seq == rows[i].seq) i0--;
            const RowAdj adj{s, rows.data() + i0 + 1, (int)(i - i0)};
            if (bad || !((w & SMP_OPEN) || rows[i].mask || !s.ban.empty() || adj.on())) continue;
            // not proven on the cards, or the winner or the best token is not allowed: the rule over all logits
            int top = out[i];
            if (smp) {
                for (u64 q = 1; ((w = e.outt[at[i]]) >> 32) != tag; q++) if (!(q & 0xfffff)) MCHECK(now_s() - t0 < STALL_S, "no token for %g s; restart the process", STALL_S);
                top = (int)(w & (VOCAB - 1));
            }
            const bool open = (e.outr[at[i]] & SMP_OPEN) != 0;
            if (open || (s.filter() && (rows[i].mask || !s.ban.empty() || adj.on())) || !allowed(out[i], rows[i].mask, s) || !allowed(top, rows[i].mask, s) || (adj.on() && (adj.up() || adj.of(out[i]) != 0.f || adj.of(top) != 0.f)))
                out[i] = e.host_pick(at[i], rows[i].pos + 1, s, rows[i].mask, adj);
        }
    } catch (...) { e.dead = true; throw; }
    for (size_t i = 0; i < rows.size(); i++) if (out[i] < 0 && t.keep[at[i]]) e.sbad[rows[i].seq] = -1 - out[i];   // in the state already
    e.last.rows = rows, e.last.at = std::move(at), e.last.out = out, e.last.open = true;
    for (int& x : out) x = std::max(x, -1);
    return out;
}

void Engine::commit(const std::vector<std::pair<int, int>>& accepted) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.last.open, "commit() without a step()");
    CommitRows p;
    const auto& rows = e.last.rows;
    const std::string err = commit_error(rows, accepted);    // before anything changes: the step stays open
    MCHECK(err.empty(), "commit(): %s", err.c_str());
    for (auto [s, n] : accepted) {
        size_t i = 0;
        while (rows[i].seq != s) i++;
        for (int q = 0; q < n; q++) if (e.last.out[i + q] < 0 && !e.sbad[s]) e.sbad[s] = -1 - e.last.out[i + q];
        if (Sampling& x = e.samp[s]; x.presence != 0.f || x.frequency != 0.f) for (int q = 0; q < n; q++) if (e.last.out[i + q] >= 0) x.seen[e.last.out[i + q]]++;
        e.spos[s] += n;
        if (n > (int)rows[i].sure && !e.sbad[s]) p.seq[p.n] = s, p.from[p.n] = e.last.at[i] + rows[i].sure, p.to[p.n++] = e.last.at[i] + n;
    }
    e.last.open = false;
    if (!p.n) return;
    for (Card& k : e.c) {
        k.use();
        e.commit_rows(k, p);
    }
}
double Engine::step_experts() const {
    const Card& k = m->c[0];
    if (!k.un) return 0;
    if (m->last.n ? !m->last.mr : m->cfg.seqs == 1) return TOPK;      // the one-row kernels make no list
    const int most = TOPK * (m->last.n ? m->last.n : m->cfg.seqs);    // behind it lie entries of earlier steps
    UnionL u;
    k.use();
    CU(cudaMemcpy(&u, k.un, sizeof u, cudaMemcpyDeviceToHost));
    int n = 0;
    while (n < most && u.id[n] >= 0) n++;
    return n;
}
