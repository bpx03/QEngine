// Inkling engine: Engine entry points. Lines 10024-10461 of src/inkling/ink.cu before the split.
// Holds: Engine::reset, Engine::pos, Engine::slots, Engine::select, tp_rows, Engine::slot_pos, Engine::step_rows, Engine::spec_rows and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace ink after exchange_tp_engine.cuh; not a standalone header.
void Engine::reset() {
    if (TP_OUTER) return tp_all_v(p_->tpc, [](Engine& e, int) { e.reset(); });
    p_->reset();
    CU(cudaStreamSynchronize(p_->st));
}
int Engine::pos() const { return p_->pos; }
int Engine::slots() const { return p_->S; }
void Engine::select(int slot) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.select(slot); });
    p_->select(slot);
}
// [ink-tp-dec1] run a row call on every rank with its own output arrays, check that they agree, return rank 0's
template <class F>
static void tp_rows(TpCtx* t, int nout, int* out, F f, const char* what) {
    std::vector<std::vector<int>> o(t->N, std::vector<int>(std::max(nout, 1)));
    tp_all_v(t, [&](Engine& e, int r) { f(e, r, o[r].data()); });
    for (int r = 1; r < t->N; r++) ICHECK(o[r] == o[0], "TP: rank %d %s differ", r, what);
    std::copy(o[0].begin(), o[0].begin() + nout, out);
}
int Engine::slot_pos(int slot) const { return slot == p_->cur ? p_->pos : p_->spos.at(slot); }
void Engine::step_rows(const int* slots, const int* toks, int n, int* out) {
    if (TP_OUTER) tp_rows(p_->tpc, n, out, [=](Engine& e, int, int* o) { e.step_rows(slots, toks, n, o); }, "step_rows tokens");
    else p_->step_rows(slots, toks, n, out);
    if (own_)   // [ink-samp-dev] a -2 (filtered row the device could not settle): the host pick of that row
        for (int i = 0; i < n; i++) {
            const bool fb = out[i] == -2;
            if (fb) out[i] = filt_host(slots[i], i);
            fb_note(slots[i], 1, fb);
        }
}
void Engine::spec_rows(const int* slots, const int* anchors, int n, int* out, int* nout, const unsigned char* nodraft) {
    if (TP_OUTER) {
        std::vector<int> no(n);
        if (p_->tpc->R[0]->bs_dbg) hts(4);
        tp_pol_copy(p_->tpc);   // [ink-n4-hosthop]
        tp_rows(p_->tpc, n * VR, out, [&](Engine& e, int r, int* o) {
            std::vector<int> nn(n);
            e.spec_rows(slots, anchors, n, o, nn.data(), nodraft);
            if (r == 0) no = nn;
            for (int i = 0; i < n; i++)   // emitted tokens only (the rest of each VR block is not written)
                for (int j = nn[i]; j < VR; j++) o[i * VR + j] = 0;
        }, "spec_rows tokens");
        std::copy(no.begin(), no.end(), nout);
        if (p_->tpc->R[0]->bs_dbg) hts(3);
    } else
        p_->spec_rows(slots, anchors, n, out, nout, nodraft);
    if (!own_) return;
    // [ink-samp-dev] a -2 is always a slot's last emitted token (a draft never equals it): the host pick of that row
    // (rows of the step: slot z holds 1 + last_k[z] rows from f_z)
    const Impl* q0 = p_->tpc ? p_->tpc->R[0] : p_;
    for (int z = 0, f = 0; z < n; z++) {
        const int kz = z < (int)q0->last_k.size() ? q0->last_k[z] : 0;
        const bool fb = nout[z] >= 1 && out[z * VR + nout[z] - 1] == -2;
        if (fb) out[z * VR + nout[z] - 1] = filt_host(slots[z], f + nout[z] - 1);
        fb_note(slots[z], nout[z], fb);
        f += 1 + kz;
    }
}
void Engine::last_spec_drafts(int* k) const { std::copy(p_->last_k.begin(), p_->last_k.end(), k); }
std::string Engine::spec_rows_stats(bool reset) {
    Impl& q = *p_;
    char b[256];
    snprintf(b, sizeof b, "steps %lld rows/step %.2f tok/step %.2f step %.2f ms drafter %.2f ms", q.bs_steps,
             q.bs_steps ? (double)q.bs_rows / q.bs_steps : 0., q.bs_steps ? (double)q.bs_tok / q.bs_steps : 0.,
             q.bs_steps ? q.bs_vms / q.bs_steps : 0., q.bs_dr ? q.bs_dms / q.bs_dr : 0.);
    if (reset) {
        q.bs_steps = q.bs_rows = q.bs_tok = q.bs_dr = 0;
        q.bs_dms = q.bs_vms = 0;
    }
    return b;
}
void Engine::set_bpol(int v) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.set_bpol(v); });
    p_->bpol = v;
}
void Engine::step_rows_k(const int* slots, const int* nrows, const int* toks, int n, int* arg, int* acc) {
    if (TP_OUTER) {
        int tot = 0;
        for (int i = 0; i < n; i++) tot += nrows[i];
        std::vector<int> ac(n);
        tp_rows(p_->tpc, tot, arg, [&](Engine& e, int r, int* o) {
            std::vector<int> a(n);
            e.step_rows_k(slots, nrows, toks, n, o, a.data());
            if (r == 0) ac = a;
        }, "step_rows_k tokens");
        std::copy(ac.begin(), ac.end(), acc);
    } else
        p_->step_rows_k(slots, nrows, toks, n, arg, acc);
    if (!own_) return;
    for (int i = 0, f = 0; i < n; f += nrows[i], i++) {   // [ink-samp-dev] the emitted last row of each slot
        const bool fb = arg[f + acc[i]] == -2;
        if (fb) arg[f + acc[i]] = filt_host(slots[i], f + acc[i]);
        fb_note(slots[i], acc[i] + 1, fb);
    }
}
int Engine::save_prefix() { TP_NOT("save_prefix"); return p_->pf_save(); }
bool Engine::restore_prefix(int id) { TP_NOT("restore_prefix"); return p_->pf_restore(id); }   // review tp H1
void Engine::prepare_host_copies(size_t bytes) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [bytes](Engine& e, int) { e.prepare_host_copies(bytes); });   // [ink-tp-srv]
    p_->staging(bytes);
}
size_t Engine::archive_bytes() const { return p_->parch_bytes; }
void Engine::fake_depth(int n) {   // bench only: decode as if n tokens were in the cache (zero K / V, zero states)
    if (TP_OUTER) return tp_all_v(p_->tpc, [n](Engine& e, int) { e.fake_depth(n); });
    ICHECK(n >= 0 && n < p_->o.max_ctx, "fake depth %d >= max_ctx %d", n, p_->o.max_ctx);
    p_->reset();
    Impl& q = *p_;
    for (int a = 0; a < NAPP; a++) {   // zero K / V: reset() keeps the caches (a real context rewrites every slot it reads)
        if (q.tpc) {   // [ink-tp-dec1] the rank's K / V allocation
            CU(cudaMemsetAsync(q.A0[a].K0, 0, q.A0[a].kvb, q.st));
            CU(cudaMemsetAsync(q.A0[a].V0, 0, q.A0[a].kvb, q.st));
            if (q.A0[a].scb) CU(cudaMemsetAsync(q.A0[a].Sc0, 0, (size_t)q.nkvA() * q.A0[a].cap * q.A0[a].scb, q.st));
            continue;
        }
        CU(cudaMemsetAsync(q.A[a].K, 0, NKV * q.A[a].plane(), q.st));
        CU(cudaMemsetAsync(q.A[a].V, 0, NKV * q.A[a].plane(), q.st));
        if (q.A[a].scb) CU(cudaMemsetAsync(q.A[a].Sc, 0, (size_t)NKV * q.A[a].cap * q.A[a].scb, q.st));
    }
    if (q.dr_on)
        for (int i = 0; i < 3; i++) {
            CU(cudaMemsetAsync(q.DK[i], 0, (size_t)NKV * q.dcap[i] * HD, q.st));
            CU(cudaMemsetAsync(q.DV[i], 0, (size_t)NKV * q.dcap[i] * HD, q.st));
            CU(cudaMemsetAsync(q.DKS[i], 0, (size_t)NKV * q.dcap[i] * 4, q.st));
            CU(cudaMemsetAsync(q.DVS[i], 0, (size_t)NKV * q.dcap[i] * 4, q.st));
        }
    p_->pos = n;
    CU(cudaStreamSynchronize(p_->st));
}
// prefill in chunks; hid (optional): final normed hidden fp32 for every token [n][H]
void Engine::prefill(const int* ids, int n, float* hid) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int k) { e.prefill(ids, n, k == 0 ? hid : nullptr); });
    if (p_->tps && !p_->pfx) {   // [ink-tp-dec1] fallback (expert shares outside the prefill GEMM tiles): decode steps
        for (int i = 0; i < n; i++) {
            p_->step(ids[i]);
            if (hid) {
                CU(cudaMemcpyAsync(hid + (size_t)i * H, p_->FIN, H * 4, cudaMemcpyDeviceToHost, p_->st));
                CU(cudaStreamSynchronize(p_->st));
            }
        }
        p_->last_T = 1;
        return;
    }
    // [ink-pf-cut] last application cut when only the last row matters (INK_NOCUT=1 off; INK_CUTTEST=1 also with
    // hidden rows requested: only the last row of the returned rows is valid then)
    static const bool nocut = getenv("INK_NOCUT") != nullptr, cuttest = getenv("INK_CUTTEST") != nullptr;
    // [ink-pf-cutdr] with the drafter: tail of W rows (INK_CUTW, default 1024; INK_NOCUTDR=1 off)
    static const bool nocutdr = getenv("INK_NOCUTDR") != nullptr;
    static const int cutw = getenv("INK_CUTW") ? std::max(16, atoi(getenv("INK_CUTW"))) : 1024;
    if (n <= 0) return;   // review2 M3
    p_->ring_finalize();   // [ink-srv-gap] (a pending snapshot's rows must be copied before a prefill writes rows)
    // [ink-tp-pf] TP ranks: no cut (layer_cut is the one-card form)
    const bool cutok = (!hid || cuttest) && !nocut && !(p_->dr_on && nocutdr) && !p_->dumping && p_->pfx && !p_->FMH && !p_->tps;   // M2: drafter tests read FMH
    p_->cut_s = p_->dr_on ? cutw : Engine::Impl::CUT_S;
    // [ink-pf-wave] up to 2 x capacity: one chunk or capacity + rest; longer: chunks of chs rows (wave-filling split
    // size), a remainder that fits the capacity runs as one chunk
    std::vector<int> lens;
    if (n > p_->ch && n <= 2 * p_->ch)
        lens = {p_->ch, n - p_->ch};   // capacity first: a prefix of capacity rows chunks like the cold run (restore == cold)
    else
        for (int i = 0; i < n;) {
            const int T = n - i <= p_->ch ? n - i : p_->chs;
            lens.push_back(T);
            i += T;
        }
    // the tail chunk (cut 2) needs >= 2 x CUT_S rows so its last row and end conv states see a computed history;
    // chunks before it: K / V only (cut 1); a short last chunk after it runs in full
    // review2 M1: with the drafter the tail chunk must hold W exact rows (+ CUT_S of history), else the tail goes on
    // the chunk before and the short last chunk runs in full (exact rows = W + last chunk)
    const int nch = (int)lens.size(), need = p_->dr_on ? p_->cut_s + Engine::Impl::CUT_S : 2 * Engine::Impl::CUT_S;
    const int ct = lens.back() >= need ? nch - 1 : nch - 2;
    for (int i = 0, c = 0; c < nch; i += lens[c], c++) {
        const int T = lens[c];
        p_->cut = !cutok || ct < 0 ? 0 : c < ct ? 1 : c == ct ? 2 : 0;
        struct CutReset {   // review2 L1: never leave a cut level set after an exception
            Engine::Impl* p;
            ~CutReset() { p->cut = 0; }
        } cr{p_};
        p_->forward(ids + i, T);
        if (hid) CU(cudaMemcpyAsync(hid + (size_t)i * H, p_->FIN, (size_t)T * H * 4, cudaMemcpyDeviceToHost, p_->st));
        p_->last_T = T;
    }
    p_->pf_last_row();   // review2 L3: FIN / FINB row 0 = the last row (after a cut prefill the other rows are not valid)
    CU(cudaStreamSynchronize(p_->st));
}
// a token outside [0, V) means non-finite logits (the head returns -1 on NaN): an error, never a token id downstream
static int checked_token(int id) {
    ICHECK(id >= 0 && id < V, "non-finite logits: head returned token %d (step aborted)", id);
    return id;
}
int Engine::argmax() {   // greedy (the sampled first token: sample_last)
    if (TP_OUTER) return tp_all_i(p_->tpc, [](Engine& e, int) { return e.argmax(); }, "argmax");
    p_->HSAMP[0] = 0.f;
    p_->samp_up();
    return checked_token(p_->argmax_last(p_->last_T));
}
void Engine::set_sampling(int slot, float temperature, unsigned long long seed) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.set_sampling(slot, temperature, seed); });
    Impl& q = *p_;
    q.sT.at(slot) = temperature > 0.f ? 1.f / temperature : 0.f;
    q.sS.at(slot) = (unsigned)(seed ^ (seed >> 32));
}
void Engine::set_steering(int slot, int vec, int mode, int lo, int hi, float scale) {   // [ink-steer]
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.set_steering(slot, vec, mode, lo, hi, scale); });
    p_->set_steering(slot, vec, mode, lo, hi, scale);
}
void Engine::set_filter(int slot, int top_k, float top_p, float min_p) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.set_filter(slot, top_k, top_p, min_p); });
    Impl& q = *p_;
    int K = 0;
    // top_k 2..64: K; no top_k: the 64-list, certified by min_p (its set inside the list) or, top_p alone, by the tail bound
    if (filter_on_device(top_k, top_p, min_p)) K = top_k >= 2 ? top_k : min_p > 0.f ? (FK_MAX | FK_CERT) : (FK_MAX | FK_ZT);
    if (top_k == 1 || (!K && (top_k > 0 || (top_p > 0.f && top_p < 1.f) || (min_p > 0.f && min_p < 1.f)))) {   // review L8
        static std::atomic<bool> said{false};   // (review2 L6: TP rank threads)
        if (!said.exchange(true)) fprintf(stderr, "[ink] set_filter: top_k %d top_p %.3f min_p %.3f is not a device filter: this slot samples without it (the C API picks such tokens on the host)\n", top_k, top_p, min_p);
    }
    q.sK.at(slot) = q.loR ? K : 0;
    q.fb_ema.at(slot) = 0.f;
    q.sTP.at(slot) = top_p > 0.f && top_p < 1.f ? top_p : 1.f;
    q.sMP.at(slot) = min_p > 0.f && min_p < 1.f ? min_p : 0.f;
}
// review M2: the per-slot host-pick rate of filtered slots (owner side, rank 0's state; copied to the ranks with the
// policy state): an EMA over the slot's emitted tokens, a pick counts 1
void Engine::fb_note(int slot, int ntok, bool fb) {
    Impl* q = p_;
    if (slot < 0 || slot >= (int)q->fb_ema.size() || !(q->sK[slot] & 0xff) || !(q->sT[slot] > 0.f) || ntok <= 0) return;
    q->filt_tok += ntok;
    float& e = q->fb_ema[slot];
    for (int i = 0; i < ntok; i++) e = 0.9f * e + (fb && i == ntok - 1 ? 0.1f : 0.f);
}
bool Engine::filter_ready() const {
    const Impl* q = p_->tpc ? p_->tpc->R[0] : p_;
    return q->loR != nullptr;
}
long long Engine::filter_fallbacks() const { return p_->filt_fb; }
std::string Engine::filter_stats() const {   // candidates per filtered row (rank 0): < 64 / 256 / 1K / 4K / FCAP / overflow
    const Impl* q = p_->tpc ? p_->tpc->R[0] : p_;
    if (!q->fcR) return "off";
    std::vector<unsigned> f(MROW * 16);
    int d0 = 0;
    CU(cudaGetDevice(&d0));
    CU(cudaSetDevice(q->dev));
    CU(cudaStreamSynchronize(q->st));   // review L6
    CU(cudaMemcpy(f.data(), q->fcR, f.size() * 4, cudaMemcpyDeviceToHost));
    CU(cudaSetDevice(d0));
    unsigned long long b[6] = {};   // (32-bit counters per row: statistics only, they wrap after 4G rows)
    for (int j = 0; j < MROW; j++)
        for (int i = 0; i < 6; i++) b[i] += f[j * 16 + 8 + i];
    char o[256];
    snprintf(o, sizeof o, "candidates <64 %llu, <256 %llu, <1K %llu, <4K %llu, <=%d %llu, overflow %llu", b[0], b[1], b[2], b[3], FCAP, b[4], b[5]);
    return o;
}
// [ink-samp-dev] host pick of a filtered row the device could not settle (token -2: candidate list overflow, uncertified
// min_p set): the full head of the row, then the device rule (top_k, min_p, top_p; Gumbel-max with the same noise)
int Engine::filt_host(int slot, int row) {
    const Impl* q = p_->tpc ? p_->tpc->R[0] : p_;
    const float iT = q->sT.at(slot);
    const unsigned sd = q->sS.at(slot);
    const int Kf = q->sK.at(slot), K = Kf & 0xff;
    const float tp = q->sTP.at(slot), mp = q->sMP.at(slot);
    const int ps = slot_pos(slot) - 1;   // the row's position (the step advanced the slot past it)
    std::vector<float> x(V);
    row_logits(row, x.data());
    p_->filt_fb++;
    if (p_->filt_fb % 100 == 0)
        fprintf(stderr, "[ink] filtered sampling: %lld rows picked on the host of %lld filtered tokens\n", p_->filt_fb, p_->filt_tok);
    // review M1: non-finite logits fault as on the greedy / host paths (-1); NaN rows sort last (a strict weak order)
    for (float& v : x)
        if (!std::isfinite(v)) v = -INFINITY;
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    auto higher = [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
    const bool all = (Kf & (FK_CERT | FK_ZT)) != 0;
    const int mx = (int)(std::max_element(x.begin(), x.end()) - x.begin());
    if (!std::isfinite(x[mx])) return -1;
    // top_p alone: the normaliser of the whole vocabulary (its kept set is a prefix of the sorted rows)
    double zall = 0;
    if (Kf & FK_ZT)
        for (int v = 0; v < V; v++) zall += std::exp((double)(x[v] - x[mx]) * (double)iT);
    std::vector<double> qv;
    size_t m = 0;
    // the largest t rows in order (t = K, or 256, 1,024, .. without top_k: nth_element + sort of the head only)
    for (size_t t = all ? 256 : (size_t)std::min(K, V);; t *= 4) {
        const size_t tt = std::min(t, (size_t)V);
        std::iota(idx.begin(), idx.end(), 0);
        if (tt < (size_t)V) std::nth_element(idx.begin(), idx.begin() + tt, idx.end(), higher);
        std::sort(idx.begin(), idx.begin() + tt, higher);
        qv.resize(tt);
        for (size_t i = 0; i < tt; i++) qv[i] = std::exp((double)(x[idx[i]] - x[idx[0]]) * (double)iT);
        m = tt;
        bool done = !all || tt == (size_t)V;
        if (mp > 0.f) {
            m = 1;
            while (m < tt && qv[m] >= (double)mp) m++;
            done = done || m < tt;
        }
        if (tp < 1.f && done) {
            double sum = 0, acc = 0;
            if (Kf & FK_ZT) sum = zall;
            else
                for (size_t i = 0; i < m; i++) sum += qv[i];
            size_t u = 0;
            while (u < m && acc < (double)tp * sum) acc += qv[u++];
            m = std::max<size_t>(u, 1);
        } else if (tp < 1.f && (Kf & FK_ZT) && mp <= 0.f) {   // top_p alone: done once the prefix reaches top_p of Z
            double acc = 0;
            size_t u = 0;
            while (u < tt && acc < (double)tp * zall) acc += qv[u++];
            if (acc >= (double)tp * zall) {
                m = std::max<size_t>(u, 1);
                done = true;
            }
        }
        if (done) break;
    }
    auto gum = [](uint32_t seed, int step, int r) {   // == the device gumbel()
        uint32_t h = seed ^ (uint32_t)step * 0x9E3779B9u ^ (uint32_t)r * 0x85EBCA6Bu;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        const float u = ((h >> 9) + 0.5f) * (1.f / 8388608.f);
        return -logf(-logf(u));
    };
    float bv = -INFINITY;
    int br = idx[0];
    for (size_t i = 0; i < m; i++) {
        const float v = x[idx[i]] * iT + gum(sd, ps, idx[i]);
        if (v > bv || (v == bv && idx[i] < br)) {
            bv = v;
            br = idx[i];
        }
    }
    return br;
}
int Engine::sample_last() {   // after a prefill: the next token with the selected slot's sampling (noise at position pos - 1)
    if (own_) {   // [ink-samp-dev] the owner (one card / TP outer) settles a -2 on the host
        int t;
        if (TP_OUTER) t = tp_all_i(p_->tpc, [](Engine& e, int) { return e.sample_last_raw(); }, "sampled token");
        else t = sample_last_raw();
        return t == -2 ? checked_token(filt_host((p_->tpc ? p_->tpc->R[0] : p_)->cur, 0)) : t;
    }
    return sample_last_raw();
}
int Engine::sample_last_raw() {
    Impl& q = *p_;
    if (!(q.sT[q.cur] > 0.f)) return argmax();
    q.pf_last_row();
    q.samp_row(0, q.cur);
    q.sampP(q.HSAMP)[0] = q.pos - 1;
    q.samp_up();
    q.tp_head_begin();   // review tp H2
    q.head(1, q.sampP(q.DSAMP));
    CU(cudaStreamSynchronize(q.st));
    return q.hpos[1] == -2 ? -2 : checked_token(q.hpos[1]);
}
void Engine::row_logits(int row, float* out) {   // full head of FINB row `row` (capped logits), e.g. host-side filtered sampling
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.row_logits(row, out); });   // [ink-tp-srv] each rank its vocab rows
    Impl& q = *p_;
    const int V0 = q.tps ? q.sh.v0 : 0, NV = q.tps ? q.sh.v1 - q.sh.v0 : V;   // head12 holds rows [V0, V0 + NV)
    ICHECK(row >= 0 && row < MROW, "row_logits row %d", row);
    if (q.last_T > 1 && row == 0) q.pf_last_row();
    G12Args ga = q.head12;
    GemvArgs& g = ga.a;
    g.W = q.unemb;
    g.x0 = g.x1 = g.x2 = q.FINB + (size_t)row * H;
    g.N = NV;
    g.r1 = g.r2 = NV;
    g.y = q.LOG;
    g.bmax = q.BMAX;
    const int nb = (NV + 15) / 16;
    q.go(k_gemv12<H, true>, 0, dim3(nb), 256, A_gemv12{ga});
    CU(cudaMemcpyAsync(out + V0, q.LOG, (size_t)NV * 4, cudaMemcpyDeviceToHost, q.st));
    CU(cudaStreamSynchronize(q.st));
    for (int v = V0; v < V0 + NV; v++) out[v] = 30.f * tanhf(out[v] * (1.f / 30.f));   // the device head_cap expression (review2 L1)
}
int Engine::step(int id) {
    int t;
    if (TP_OUTER) t = tp_all_i(p_->tpc, [id](Engine& e, int) { return e.step(id); }, "step token");
    else {
        p_->last_T = 1;
        t = p_->step(id);
    }
    if (t == -2) return own_ ? checked_token(filt_host((p_->tpc ? p_->tpc->R[0] : p_)->cur, 0)) : -2;   // [ink-samp-dev]
    return checked_token(t);
}
// development: counts of V cache values outside fp16's normal range (|v| < 2^-14, nonzero; |v| > 65504)
void Engine::v_stats(long long* tot, long long* sub, long long* zero, long long* big) {
    TP_NOT("v_stats");   // review tp H1 (walks NKV heads)
    ICHECK(!p_->kf.packed(), "v_stats reads BF16 rows (INK_KV=%s)", p_->kf.name);
    for (int ap = 0; ap < NAPP; ap++) {
        const AppState& s = p_->A[ap];
        const int n = s.ring ? std::min(p_->pos, s.cap) : p_->pos;
        std::vector<uint16_t> v((size_t)NKV * s.cap * HD);
        CU(cudaMemcpy(v.data(), s.V, v.size() * 2, cudaMemcpyDeviceToHost));
        for (int h = 0; h < NKV; h++)
            for (int k = 0; k < n; k++)
                for (int d = 0; d < HD; d++) {
                    const float x = fabsf(bf2f(v[((size_t)h * s.cap + k) * HD + d]));
                    (*tot)++;
                    if (x == 0.f) (*zero)++;
                    else if (x < 6.103515625e-05f) (*sub)++;
                    else if (x > 65504.f) (*big)++;
                }
    }
}
void Engine::last_hidden(float* out) {   // final normed hidden (fp32) of the last decode step
    if (TP_OUTER) return tp_all_v(p_->tpc, [out](Engine& e, int k) { if (k == 0) e.last_hidden(out); });
    CU(cudaMemcpyAsync(out, p_->FIN, H * 4, cudaMemcpyDeviceToHost, p_->st));
    CU(cudaStreamSynchronize(p_->st));
}
void Engine::row_hidden(int row, float* out) {   // [ink-tp-tcx] tests: final normed hidden (fp32) of a row of the last row step
    if (TP_OUTER) return tp_all_v(p_->tpc, [row, out](Engine& e, int k) { if (k == 0) e.row_hidden(row, out); });
    ICHECK(row >= 0 && row < MROW, "row_hidden row %d", row);
    CU(cudaMemcpyAsync(out, p_->FIN + (size_t)row * H, H * 4, cudaMemcpyDeviceToHost, p_->st));
    CU(cudaStreamSynchronize(p_->st));
}
void Engine::set_dump(bool on) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [on](Engine& e, int) { e.set_dump(on); });   // review tp H1: every rank (same step path)
    p_->dumping = on;
    p_->dump.clear();
    p_->route.clear();
}
const std::vector<int>& Engine::routed() const { return p_->route; }
const std::vector<float>& Engine::dumped() const { return p_->dump; }
void Engine::sync() {
    if (TP_OUTER) return tp_all_v(p_->tpc, [](Engine& e, int) { e.sync(); });
    CU(cudaStreamSynchronize(p_->st));
}
void Engine::set_ab(int v) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [v](Engine& e, int) { e.set_ab(v); });   // review tp H1
    ICHECK(!p_->kf.packed() || !v, "A/B variants run on BF16 K / V rows (INK_KV=%s)", p_->kf.name);
    p_->ab = v;
    if (p_->gstep) {
        CU(cudaGraphExecDestroy(p_->gstep));
        p_->gstep = nullptr;
    }
    for (auto& kv : p_->vgraph) CU(cudaGraphExecDestroy(kv.second));   // review L3: verify / drafter graphs too
    p_->vgraph.clear();
    p_->vpend_drain();   // [ink-vp-vasync]
    if (p_->dgraph) {
        CU(cudaGraphExecDestroy(p_->dgraph));
        p_->dgraph = nullptr;
    }
}

