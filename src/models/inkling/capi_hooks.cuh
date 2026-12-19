// Inkling engine: Engine methods of the server: pool / lazy slots, bind, rings, drafts, spec bench and stats. Lines 10463-10819 of src/inkling/ink.cu before the split.
// Holds: Engine::max_ctx, Engine::pool, Engine::slot_lazy, Engine::slot_backed, Engine::slots_backed, Engine::pool_live, Engine::pool_rows_at and more (each top-level name is in the piece).
// A piece of engine.cu, included there after the namespace close (it opens its own namespace ink blocks) after step_api.cuh; not a standalone header.

namespace ink {
int Engine::max_ctx() const { return p_->o.max_ctx; }
int Engine::pool() const { return p_->POOL; }
// [dyn-slots-r4] (TP engines are never lazy: every slot backed, the whole pool mapped)
bool Engine::slot_lazy() const { return p_->lazy; }
bool Engine::slot_backed(int slot) const { return !p_->lazy || (slot >= 0 && slot < p_->S && p_->lz_back[slot]); }
int Engine::slots_backed() const { return p_->lz_nback(); }
int Engine::pool_live() const { return p_->lazy ? p_->lz_live : p_->POOL; }
int Engine::pool_rows_at(int nbacked) const { return p_->rows_at(nbacked); }
bool Engine::back_slot(int slot) { return p_->back_slot(slot); }
bool Engine::unback_slot(int slot) { return p_->unback_slot(slot); }
int Engine::pool_regrow() { return p_->pool_regrow(); }
void Engine::lazy_counters(long long* out) const {
    const Impl& q = *p_;
    const long long v[6] = {q.lz_maps, q.lz_unmaps, q.lz_map_us, q.lz_map_max_us, q.lz_refused, q.lz_pool_mb_out};
    for (int i = 0; i < 6; i++) out[i] = v[i];
}
// review tp H1: the pool / ring methods walk all NKV heads and change one rank's slot state: not in TP yet (a server
// step will dispatch them per rank over the rank's heads [kv0, kv0 + nkv))
// [ink-tp-srv] TP: every rank the same call on its own heads (pool rows / rings of its K / V heads; conv states and the
// drafter replicated). Blobs: rows_save = the ranks' blobs back to back (rank r: pool_row_bytes(r) x n bytes; a blob of
// m rows splits by the ranks' row bytes); ring_save = a header ("TPRB", N, N sizes) + the ranks' blobs.
static constexpr uint32_t TP_RING_MAGIC = 0x42525054u;
void Engine::bind(int slot, int base, int pos, int lim) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.bind(slot, base, pos, lim); });
    p_->bind(slot, base, pos, lim);
}
void Engine::copy_rows(int src, int dst, int n) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int) { e.copy_rows(src, dst, n); });
    p_->copy_rows(src, dst, n);
}
void Engine::rows_save(int src, int n, std::vector<unsigned char>& out) const {
    if (TP_OUTER) {
        TpCtx* t = p_->tpc;
        std::vector<size_t> off(t->N + 1, 0);
        for (int k = 0; k < t->N; k++) off[k + 1] = off[k] + t->R[k]->pool_row_bytes() * (size_t)std::max(n, 0);
        out.resize(off[t->N]);
        unsigned char* o = out.data();
        return tp_all_v(t, [&](Engine& e, int k) { e.p_->rows_save_raw(src, n, o + off[k]); });
    }
    p_->rows_save(src, n, out);
}
void Engine::rows_load(const std::vector<unsigned char>& in, int dst, int n) {
    if (TP_OUTER) {
        TpCtx* t = p_->tpc;
        size_t per = 0;
        std::vector<size_t> pr(t->N);
        for (int k = 0; k < t->N; k++) per += pr[k] = t->R[k]->pool_row_bytes();
        ICHECK(per == 0 || in.size() % per == 0, "rows_load: TP blob size");
        const size_t m = per ? in.size() / per : 0;
        std::vector<size_t> off(t->N + 1, 0);
        for (int k = 0; k < t->N; k++) off[k + 1] = off[k] + pr[k] * m;
        const unsigned char* b = in.data();
        return tp_all_v(t, [&](Engine& e, int k) { e.p_->rows_load_raw(b + off[k], m, dst, n); });
    }
    p_->rows_load(in, dst, n);
}
static void tp_ring_blob(int N, const std::vector<std::vector<unsigned char>>& v, std::vector<unsigned char>& out);
void Engine::ring_save(std::vector<unsigned char>& out) const {
    if (TP_OUTER) {
        TpCtx* t = p_->tpc;
        const_cast<Engine*>(this)->ring_finalize();   // (a pending snapshot first)
        std::vector<std::vector<unsigned char>> v(t->N);
        tp_all_v(t, [&](Engine& e, int k) { e.p_->ring_save(v[k]); });
        return tp_ring_blob(t->N, v, out);
    }
    p_->ring_save(out);
}
static void tp_ring_blob(int N, const std::vector<std::vector<unsigned char>>& v, std::vector<unsigned char>& out) {
    size_t n = 8 + 8 * (size_t)N;
    for (auto& x : v) n += x.size();
    out.resize(n);
    const uint32_t hd[2] = {TP_RING_MAGIC, (uint32_t)N};
    memcpy(out.data(), hd, 8);
    size_t o = 8 + 8 * (size_t)N;
    for (int k = 0; k < N; k++) {
        const uint64_t z = v[k].size();
        memcpy(out.data() + 8 + 8 * k, &z, 8);
        memcpy(out.data() + o, v[k].data(), v[k].size());
        o += v[k].size();
    }
}
void Engine::ring_load(const std::vector<unsigned char>& in, int n) {
    if (TP_OUTER) {
        TpCtx* t = p_->tpc;
        uint32_t hd[2] = {0, 0};
        ICHECK(in.size() >= 8, "ring_load: empty TP blob");
        memcpy(hd, in.data(), 8);
        ICHECK(hd[0] == TP_RING_MAGIC && (int)hd[1] == t->N, "ring_load: not a TP%d ring blob", t->N);
        std::vector<std::vector<unsigned char>> v(t->N);
        size_t o = 8 + 8 * (size_t)t->N;
        for (int k = 0; k < t->N; k++) {
            uint64_t z = 0;
            memcpy(&z, in.data() + 8 + 8 * k, 8);
            ICHECK(o + z <= in.size(), "ring_load: TP blob size");
            v[k].assign(in.data() + o, in.data() + o + z);
            o += z;
        }
        ICHECK(o == in.size(), "ring_load: TP blob has %zu trailing bytes", in.size() - o);   // review tp3 L4
        return tp_all_v(t, [&](Engine& e, int k) { e.ring_load(v[k], n); });
    }
    p_->ring_load(in, n);
}
void Engine::ring_save_async(std::vector<unsigned char>& out) {
    if (TP_OUTER) {   // review tp3 M2: every rank's async snapshot; the TP blob is assembled by ring_finalize
        TpCtx* t = p_->tpc;
        ring_finalize();
        t->pend.assign(t->N, {});
        out.clear();
        t->pend_out = &out;
        return tp_all_v(t, [t](Engine& e, int k) { e.ring_save_async(t->pend[k]); });
    }
    p_->ring_save_async(out);
}
void Engine::ring_finalize() {
    if (TP_OUTER) {
        TpCtx* t = p_->tpc;
        tp_all_v(t, [](Engine& e, int) { e.ring_finalize(); });
        if (t->pend_out) {
            std::vector<unsigned char>* o = t->pend_out;
            t->pend_out = nullptr;
            bool ok = true;
            for (auto& x : t->pend) ok = ok && !x.empty();   // a rank that dropped its copy: the whole snapshot is dropped
            if (ok) tp_ring_blob(t->N, t->pend, *o);
            else o->clear();
            t->pend.clear();
        }
        return;
    }
    p_->ring_finalize();
}
int Engine::slot_base(int slot) const { return p_->sbase.at(slot); }
int Engine::slot_lim(int slot) const { return p_->slim.at(slot); }
bool Engine::drafter_on() const { return p_->dr_on; }
// [ink-pf8] the dense attention weights' form: 8 = INT8 g128 from dense8.safetensors, 9 = INT8 RTN at load, 15 = G15
int Engine::dense_form() const { return p_->dense8 ? (p_->dense8_st ? 8 : 9) : 15; }
int Engine::cards() const { return p_->tps ? p_->sh.N : 1; }
// [ink-samp-dev] the owner settles a -2 (a filtered row left to the host; always the last emitted token, row n - 1)
int Engine::spec_step(int anchor, int k, int* out, float* probs) {
    const int n = spec_step_raw(anchor, k, out, probs);
    if (own_ && n >= 1 && out[n - 1] == -2) out[n - 1] = checked_token(filt_host(p_->cur, n - 1));
    return n;
}
static int tok_or_host(int id) { return id == -2 ? -2 : checked_token(id); }
int Engine::spec_step_raw(int anchor, int k, int* out, float* probs) {
    if (TP_OUTER) {   // [ink-tp-dec1] every rank the same step (policy state from rank 0, drafts replicated)
        TpCtx* t = p_->tpc;
        std::vector<std::vector<int>> o(t->N, std::vector<int>(DB));
        tp_pol_copy(t);   // [ink-n4-hosthop]
        const int n = tp_all_i(t, [&](Engine& e, int r) { return e.spec_step_raw(anchor, k, o[r].data(), r == 0 ? probs : nullptr); }, "spec tokens");
        for (int r = 1; r < t->N; r++) ICHECK(std::equal(o[r].begin(), o[r].begin() + n, o[0].begin()), "TP: rank %d spec tokens differ", r);
        std::copy(o[0].begin(), o[0].begin() + n, out);
        return n;
    }
    Impl& q = *p_;
    if (q.tps) q.tp_pol_sync();
    ICHECK(anchor >= 0 && anchor < V, "anchor %d", anchor);
    q.last_T = 1;
    if (k == 1 || k == 0 || !q.dr_on) {   // drafter off (also when the memory fit turned it off): a plain step
        out[0] = tok_or_host(q.step(anchor));
        return 1;
    }
    {   // review L5: never more rows than the context has left (plain step() still works there)
        const int room = q.slim[q.cur] - q.pos;
        if (k < 0) k = -std::min(-k, std::max(room, 1));
        else k = std::min(k, std::max(room, 1));
        if (k == -1) k = 1;   // review L6: one row = a plain step, no drafter block
    }
    {   // [ink-attn-tb-r4] the rows of one verify step on one side of the attention-form threshold
        for (int t0 : {q.tb_min - 1, q.tbl_min - 1}) {
            const int ak = k < 0 ? -k : k;
            if (t0 > 0 && q.pos < t0 && q.pos + ak > t0) k = k < 0 ? -std::max(t0 - q.pos, 1) : std::max(t0 - q.pos, 1);
            if (k == -1) k = 1;
        }
    }
    if (k == 1 || k == 0) {
        out[0] = tok_or_host(q.step(anchor));
        return 1;
    }
    int toks[DB];
    toks[0] = anchor;
    if (k < 0 && q.pol && q.pos >= q.pol_min && (q.e_tp <= 0 || q.plain_left > 0 || q.since_tp >= 256)) {   // [ink-dpol] plain step (also measures it)
        if (q.plain_left > 0) q.plain_left--;
        q.since_tp = 0;
        q.st_pl++;
        const auto tp = std::chrono::steady_clock::now();
        out[0] = tok_or_host(q.step(anchor));
        Impl::ema(q.e_tp, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count(), 0.2);
        return 1;
    }
    double dms = 0;
    if (k < 0) {   // adaptive: prompt lookup on a long match, else the drafter with the confidence stop
        const int kmax = std::min(-k, VR);
        std::vector<int> d;
        const int ml = q.lk_min > 0 ? q.lookup(anchor, kmax - 1, d) : 0;
        if (ml >= q.lk_min && q.lk_min > 0 && !d.empty()) {
            k = 1 + (int)d.size();
            for (int j = 1; j < k; j++) toks[j] = d[j - 1];
            CU(cudaMemcpyAsync(q.DTOK, toks, k * 4, cudaMemcpyHostToDevice, q.st));
            q.st_lk++;
        } else {
            q.set_stop(q.tau, q.kmin);
            q.dr_stage(q.pos, anchor);
            const auto td = std::chrono::steady_clock::now();
            q.draft_run();
            dms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
            if (q.tps) q.tp_bcast_draft(&dms, true);
            q.st_dms += dms;
            q.st_dn++;
            for (int j = 1; j < DB; j++) toks[j] = q.hdr[j];
            int m = 0;
            float pr = 1.f;
            while (m < kmax - 1) {
                pr *= q.hdp[m + 1];
                if (pr < q.tau) break;
                m++;
            }
            k = std::max(std::min(q.kmin, kmax), 1 + m);
            if (q.tau1 > 0.f && q.hdp[1] < q.tau1) k = 1;   // [ink-tau1] first draft unlikely: a one-row verify
            if (q.pol && q.pos >= q.pol_min && q.e_tp > 0 && q.e_tv[k] > 0) {   // [ink-dpol] k cap: expected tokens / verify ms vs plain
                double E[VR + 1], c = 1.0;
                E[1] = 1.0;
                for (int j = 2; j <= k; j++) E[j] = E[j - 1] + (c *= q.hdp[j - 1]);
                if (E[k] / q.e_tv[k] < Impl::POL_M / q.e_tp) {
                    int kb = 1;
                    double best = Impl::POL_M / q.e_tp;   // k = 1 -> a one-row verify
                    for (int j = 2; j < k; j++)
                        if (q.e_tv[j] > 0 && E[j] / q.e_tv[j] > best) best = E[j] / q.e_tv[kb = j];
                    if (kb != k) q.st_kcap++;
                    k = kb;
                    if (k == 1) {   // review r4b M1: the cap compared with the plain rate, so take a plain step
                        out[0] = tok_or_host(q.step(anchor));
                        return 1;
                    }
                }
            }
            if (probs)
                for (int j = 1; j < DB; j++) probs[j - 1] = q.hdp[j];
        }
    } else {
        q.set_stop(0.f, 0);
        q.dr_stage(q.pos, anchor);
        q.draft_run();
        if (q.tps) q.tp_bcast_draft(nullptr, true);
        for (int j = 1; j < DB; j++) toks[j] = q.hdr[j];
        if (probs)
            for (int j = 1; j < DB; j++) probs[j - 1] = q.hdp[j];
    }
    q.st_steps++;
    q.st_rows += k;
    q.st_kh[k]++;
    const auto tv = std::chrono::steady_clock::now();
    const int acc = q.verify(toks, k);
    const double vms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count();
    q.st_vms += vms;
    if (q.pol && q.pos >= q.pol_min && dms > 0) {   // [ink-dpol] drafted steps: costs and achieved rate; plain steps while spec loses
        if (!q.rr_cold) Impl::ema(q.e_tv[k], vms, 0.2);   // [ink-tp-vseen] steady-state times only
        Impl::ema(q.e_rn, acc + 1, 0.1, false);
        if (!q.rr_cold) Impl::ema(q.e_rt, vms + dms, 0.1);
        q.since_tp++;
        if (++q.n_ds >= 16 && q.e_tp > 0 && q.e_rt > 0 && q.e_rn > 0) {   // a decision on >= 16 fresh drafted steps
            if (q.e_rn / q.e_rt < Impl::POL_M / q.e_tp) {   // spec loses: plain blocks of growing length, then re-measure
                q.plain_left = q.plain_run;
                q.plain_run = std::min(2 * q.plain_run, 1024);
                q.n_ds = 0;
                q.e_rn = q.e_rt = 0;
            } else
                q.plain_run = 32;
        }
    }
    q.st_ah[acc + 1]++;
    q.st_tok += acc + 1;
    for (int j = 0; j <= acc; j++) out[j] = tok_or_host(q.hres[j]);
    return acc + 1;
}
void Engine::draft_probe(int anchor, float* probs) {   // tests: one drafter block at pos() (its rows' K / V are rewritten later)
    TP_NOT("draft_probe");   // review tp H1
    Impl& q = *p_;
    ICHECK(q.dr_on, "draft_probe needs the drafter");
    q.set_stop(0.f, 0);
    q.dr_stage(q.pos, anchor);
    q.dr_block();
    CU(cudaMemcpyAsync(probs, q.DPROB, DB * 4, cudaMemcpyDeviceToHost, q.st));
    CU(cudaStreamSynchronize(q.st));
}
void Engine::draft_at(int ap, int anchor, int* drafts, float* probs) {
    TP_NOT("draft_at");   // review tp H1
    Impl& q = *p_;
    ICHECK(q.dr_on && q.FMH, "draft_at needs the drafter and INK_DR_TEST=1");
    ICHECK(ap >= 1 && ap <= q.pos, "draft_at position %d (pos %d)", ap, q.pos);
    q.set_stop(0.f, 0);
    CU(cudaMemcpyAsync(q.FM, q.FMH + (size_t)(ap - 1) * H, H * 2, cudaMemcpyDeviceToDevice, q.st));
    q.dr_stage(ap, anchor);
    q.dr_block();
    float pr[DB];
    CU(cudaMemcpyAsync(q.hres, q.DTOK, DB * 4, cudaMemcpyDeviceToHost, q.st));
    CU(cudaMemcpyAsync(pr, q.DPROB, DB * 4, cudaMemcpyDeviceToHost, q.st));
    CU(cudaStreamSynchronize(q.st));
    for (int j = 1; j < DB; j++) {
        drafts[j - 1] = q.hres[j];
        if (probs) probs[j - 1] = pr[j];
    }
}
}  // namespace ink

namespace ink {
void Engine::bench_spec(int k, int n, double* verify_ms, double* draft_ms) {
    if (TP_OUTER) return tp_all_v(p_->tpc, [=](Engine& e, int r) {
        double v = 0, d = 0;
        e.bench_spec(k, n, &v, &d);
        if (r == 0) {
            *verify_ms = v;
            *draft_ms = d;
        }
    });
    Impl& q = *p_;
    if (!q.dr_on) {   // review r4 M1: the memory fit turned the drafter off (no drafter buffers)
        *verify_ms = *draft_ms = 0.0;
        return;
    }
    int toks[DB];
    for (int j = 0; j < DB; j++) toks[j] = 1000 + 37 * j;
    CU(cudaMemcpy(q.DTOK, toks, DB * 4, cudaMemcpyHostToDevice));
    for (int w = 0; w < 3; w++) q.verify(toks, k);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++) q.verify(toks, k);
    *verify_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n;
    q.set_stop(0.f, 0);
    q.dr_stage(q.pos, toks[0]);
    for (int w = 0; w < 3; w++) q.draft_run();
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++) q.draft_run();
    *draft_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n;
}
}  // namespace ink

namespace ink {
std::string Engine::spec_stats(bool reset) {
    Impl& q = *p_;
    char b[512];
    int n = snprintf(b, sizeof b, "steps %lld (lookup %lld) rows/step %.2f tok/step %.2f verify %.2f ms drafter %.2f ms | k hist", q.st_steps,
                     q.st_lk, q.st_steps ? (double)q.st_rows / q.st_steps : 0., q.st_steps ? (double)q.st_tok / q.st_steps : 0.,
                     q.st_steps ? q.st_vms / q.st_steps : 0., q.st_dn ? q.st_dms / q.st_dn : 0.);
    for (int k = 1; k <= VR; k++) n += snprintf(b + n, sizeof b - n, " %lld", q.st_kh[k]);
    n += snprintf(b + n, sizeof b - n, " | emitted hist");
    for (int k = 1; k <= VR; k++) n += snprintf(b + n, sizeof b - n, " %lld", q.st_ah[k]);
    n += snprintf(b + n, sizeof b - n, " | policy plain %lld k-cap %lld", q.st_pl, q.st_kcap);
    if (reset) {
        q.st_pl = q.st_kcap = 0;
        q.st_steps = q.st_lk = q.st_rows = q.st_tok = q.st_dn = 0;
        q.st_dms = q.st_vms = 0;
        for (int k = 0; k <= VR; k++) q.st_kh[k] = q.st_ah[k] = 0;
    }
    return b;
}
}  // namespace ink
