// Engine construction, reset, captured steps and the decode loop. Piece of engine.cu.
Engine::Impl::Impl(const Config& x) : Impl(x, nullptr) {
    int n = 0;
    CU(cudaGetDeviceCount(&n));
    MCHECK(n >= NG, "%d cards needed, %d visible", NG, n);
    MCHECK(cfg.mtp >= 0 && cfg.mtp < MTPR, "0..%d drafts", MTPR - 1);
    cfg.rows = rows_alloc(cfg);
    MCHECK(cfg.seqs >= 1 && cfg.rows <= MAXR, "1..%d sequences and rows", MAXR);
    MCHECK(cfg.topk >= 1 && cfg.topk <= KSEL, "topk must be 1..%d", KSEL);
    MCHECK(NG == 3 || cfg.kv_split, "a copy of the K/V cache on every card (--kv copy, M5_KV=copy) needs 3 cards: the attention of a card holds at most 6 heads");
    link = link_pick(NG, H);
    cudaGetLastError();        // peer access "already enabled" is no error, also not for the next check of this thread
    MCHECK(cfg.ctx <= SEL_NB * 4096, "context of at most %d positions", SEL_NB * 4096);
    int sel = SEL_NB;                                      // the blocks of a selection in a launch of its own that every card holds at once: four per SM, so a card with fewer than 64 SMs lowers the context
    for (int r = 0; r < NG; r++) {
        CU(cudaSetDevice(r));
        Card k{};
        k.r = r;
        sel = std::min(sel, on_card<Js<Dep<Select>>>(k, 128, true));
    }
    if (cfg.ctx > sel * 4096) fprintf(stderr, "mistral5: WARNING context %d -> %d tokens: the cards hold %d blocks of the selection at once, one per 4,096 tokens\n", cfg.ctx, sel * 4096, sel), cfg.ctx = sel * 4096;
    cfg.ctx = std::max(4096, (cfg.ctx + 4095) / 4096 * 4096);
    for (int b = cfg.topk == KSEL ? KSEL : 4096; b < cfg.ctx; b *= 2) buckets.push_back(b);
    buckets.push_back(cfg.ctx);
    const size_t ring = out_words(cfg.seqs, cfg.rows);
    MCHECK((size_t)(cfg.rows - 1) * OUTN + OUTN <= ring, "ring of %zu tokens for %d rows", ring, cfg.rows);   // Finish writes row r of a step at r * OUTN + position % OUTN
    CU(cudaHostAlloc((void**)&out, ring * 8, cudaHostAllocPortable | cudaHostAllocMapped));
    if (cfg.rows > 1) {
        CU(cudaHostAlloc((void**)&tab, 8 * sizeof(RowTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&outr, cfg.rows * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)tab, 0, 8 * sizeof(RowTab)), memset((void*)outr, 0, cfg.rows * 8);
        CU(cudaHostAlloc((void**)&outt, cfg.rows * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)outt, 0, cfg.rows * 8);
        for (float*& d : hdots) CU(cudaHostAlloc((void**)&d, (HROWS + 1) * 4, cudaHostAllocPortable));
        samp.resize(cfg.seqs);
    }
    if (cfg.mtp) {
        CU(cudaHostAlloc((void**)&mtab, 8 * sizeof(MtpTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&mout, 8 * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)mtab, 0, 8 * sizeof(MtpTab)), memset((void*)mout, 0, 8 * 8);
        CU(cudaHostAlloc((void**)&btab, 8 * sizeof(RowTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&bsrc, 8 * sizeof(MtpSrc), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&bout, 8 * MAXR * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)btab, 0, 8 * sizeof(RowTab)), memset((void*)bout, 0, 8 * MAXR * 8);
    }
    par(NG, [&](int r) {
        Card& k = c[r];
        k.r = r, k.seqs = cfg.seqs, k.rows = cfg.rows, k.ctx = cfg.ctx, k.raw = !cfg.fp8_act, k.split = cfg.kv_split, k.turn = kv_turn(r), k.km = &km, k.hrx = link.host;
        k.use();
        CU(cudaStreamCreate(&k.s));
        const u64 R = k.rows;
        k.ctl = k.mal<Ctl>(1, true), k.sig = k.mal<unsigned>(NSIG, true), k.recv = k.rx(R * RBT);
        k.fstr = cfg.pool ? 1 : cfg.ctx, k.forced = k.mal<unsigned>(R * k.fstr);   // prompts of reset(): with a pool the sequences begin()
        k.R = k.mal<float>(R * RREC, true);
        k.ss1 = k.mal<float>(R * SSS, true), k.ss2 = k.mal<float>(R * SSS, true), k.ssl = k.mal<float>(R * SSS, true), k.sso = k.mal<float>(R * SSS, true);
        k.y = k.mal<float>(R * YS), k.ydb = k.mal<float>(R * DBS), k.yrd = k.mal<float>(R * RDS, true), k.w2p = k.mal<float>(R * W2S);
        k.pwo = k.mal<float>(R * RS, true), k.psh = k.mal<float>(R * NPS * RS, true), k.pup = k.mal<float>(R * RS, true);   // the all-reduce pads 3,072 to 3,075
        k.isc = k.mal<float>(R * cfg.ctx, true), k.part = k.mal<float>(R * PTS * 4 * (k.split ? NGRP : 1)), k.ew = k.mal<float>(R * ISS);
        k.x1 = k.mal<bf16>(R * RS, true), k.x2 = k.mal<bf16>(R * RS, true), k.xo = k.mal<bf16>(R * XOS), k.lat = k.mal<bf16>(R * LAT), k.latn = k.mal<bf16>(R * LAT);
        k.a1 = k.mal<bf16>(A1S), k.as = k.mal<bf16>(ASS);   // steps with several rows keep lists instead
        k.ids = k.mal<int>(R * ISS), k.sel = k.mal<int>((u64)R * KSEL * (M5_CHK + 1)), k.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
        if (k.split) split_init(k, (int)R);
        k.best = k.mal<float2>(R * HWARPS), k.cand = k.mal<float2>(R * NCAND), k.full = k.mal<float2>(R * HWARPS), k.ub = k.mal<float>(R * HROWS), k.top = k.mal<float>(R);
        const std::vector<float2> lowest(R * HWARPS, float2{-1e30f, 0.f});
        CU(cudaMemcpy(k.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
        if (R > 1) {
            const u64 G = (R + 7) / 8;
            k.xp = k.mal<unsigned>(G * 8 * H / 2), k.xq = k.mal<unsigned>(G * 8 * H / 2), k.xs = k.mal<float>(G * 12 * 32), k.rout = k.mal<float>(R);
            if (cfg.gdp8) k.gpart = k.mal<float>(gdp_part((NCONV + GHC * GV) / 16, 0, 0));
            k.un = k.mal<UnionL>(1);
            k.nz = k.mal<float2>(R * NZW), k.thr = k.mal<float4>(R), k.win = k.mal<float4>(R), k.cs = k.mal<float4>(R * HWARPS), k.ab = k.mal<float4>(R * HWARPS), k.dots = k.mal<float>(HROWS + 1);
            k.le = {k.mal<unsigned>(R * TOPK * EPC * 32), k.mal<unsigned>(R * TOPK * EPC, true), EPC, 0}, k.lf = {k.mal<unsigned>(R * (DFR / 32) * 32), k.mal<unsigned>(R * (DFR / 32), true), DFR / 32, 0};
        }
#ifdef M5_PROF
        k.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
    });
    if (cfg.mtp) par(NG, [&](int r) { c[r].use(), mtp_init(r); });
    load();
    if (cfg.mtp) par(NG, [&](int r) { c[r].use(), batch_init(r); });
    MCHECK(cfg.chunk >= 0 && cfg.chunk <= 65536, "chunk of 0..65536 rows");
    if (cfg.chunk) pf.reset(new Prefill(*this, cfg.chunk));
    pool_init();
    if (cfg.taps) tap_init();
    for (int b : buckets) capture(cfg.seqs, b, cfg.seqs > 1);
    if (cfg.warm && cfg.seqs > 1) batch_warm();
}
Engine::Impl::~Impl() {
    pf.reset();
    if (dead) return;
    for (auto* v : {&mt, &mb}) for (Card& d : *v) for (auto& g : d.graph) cudaSetDevice(d.r), cudaStreamSynchronize(d.s), cudaGraphExecDestroy(g.second);
    for (Card& k : c) {
        if (!k.s) continue;
        cudaSetDevice(k.r);
        cudaStreamSynchronize(k.s);
        for (auto& g : k.graph) cudaGraphExecDestroy(g.second);
        for (void* p : k.mem) cudaFree(p);
        for (void* p : k.hmem) link_free(p);
        cudaStreamDestroy(k.s);
    }
    for (int r = 0; r < NG; r++) { cudaSetDevice(r); if (xs[r]) cudaStreamDestroy(xs[r]); for (char* p : stage[r]) if (p) cudaFreeHost(p); }
    for (int r = 0; r < NG; r++) { for (char* p : regs[r]) cudaHostUnregister(p); if (hkv[r]) free_kv(hkv[r], hlen[r]); }
    for (int r = 0; r < NG; r++) if (!vr[r].empty()) cudaSetDevice(r), vr[r].free_all();
    for (int r = 0; r < NG; r++) for (auto& g : xr[r]) cudaSetDevice(r), g.free_all();
    if (img) cudaFreeHost(img);
    if (emb) cudaFreeHost(emb);
    if (out) cudaFreeHost((void*)out);
    if (mtab) cudaFreeHost(mtab);
    if (mout) cudaFreeHost((void*)mout), cudaFreeHost(btab), cudaFreeHost(bsrc), cudaFreeHost((void*)bout);
    if (tab) cudaFreeHost(tab), cudaFreeHost((void*)outr), cudaFreeHost((void*)outt);
    for (float* d : hdots) if (d) cudaFreeHost(d);
}

int Engine::Impl::bucket(int n) const {   // the smallest captured capacity for n rows
    for (int b : buckets) if (n <= b) return b;
    fail(__FILE__, __LINE__, "context full: %d positions, %d allowed", n, cfg.ctx);
}
void Engine::Impl::capture(int rows, int b, bool mr, bool smp, bool solo) {   // the step with that many rows and that index capacity, unless it is there already
    const int kind = mr + 2 * smp + 4 * solo;
    if (c[0].graph.count({rows, b, kind})) return;
    const int p = pos;
    pos = b - 1;   // bytes in the labels: a full bucket
    par(NG, [&](int r) {
        Card& k = c[r];
        k.use();
        k.nr = rows, k.mr = mr, k.smp = smp, k.solo = solo;
        cudaGraph_t g;
        CU(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
        launch_begin(k);
        for (int i = 0; i < (int)blocks.size(); i++) { k.mr ? rows_block(k, i, b) : launch_block(k, i, b); if (taps) tap_block(k, i); }
        launch_end(k);
        CU(cudaStreamEndCapture(k.s, &g));
        CU(cudaGraphInstantiate(&k.graph[{rows, b, kind}], g, 0));
        CU(cudaGraphDestroy(g));
    });
    pos = p;
}
// control block and dependency counters from the host (the card is idle)
void Engine::Impl::sync_ctl(Card& k, const unsigned* pos0, const unsigned* tok0, const unsigned* nforce) {
    Ctl x;
    CU(cudaMemcpy(&x, k.ctl, sizeof x, cudaMemcpyDeviceToHost));
    x.step = x.base = step;
    for (int i = 0; i < MAXR; i++) x.pos[i] = pos0[i], x.tok[i] = tok0[i], x.nforce[i] = nforce[i], x.bad[i] = 0, x.seq[i] = x.seg[i] = i, x.keep[i] = 1;
    CU(cudaMemcpy(k.ctl, &x, sizeof x, cudaMemcpyHostToDevice));
    CU(cudaMemset(k.sig, 0, NSIG * 4));
}

Engine::Engine(const Config& c) : m(new Impl(c)) {}
Engine::~Engine() = default;

void Engine::reset(const std::vector<std::vector<int>>& prompts) {
    Impl& e = *m;
    e.alive();
    MCHECK((int)prompts.size() == e.cfg.seqs, "%zu prompts for %d rows", prompts.size(), e.cfg.seqs);
    MCHECK(!e.cfg.pool, "reset() with pages that are dealt out: use begin()");
    unsigned pos0[MAXR] = {}, tok0[MAXR] = {}, nf[MAXR] = {};
    for (int i = 0; i < e.cfg.seqs; i++) {
        MCHECK(!prompts[i].empty() && (int)prompts[i].size() <= e.cfg.ctx, "prompt of %zu tokens, context %d", prompts[i].size(), e.cfg.ctx);
        for (int t : prompts[i]) MCHECK(t >= 0 && t < VOCAB, "token id %d out of range", t);
        tok0[i] = prompts[i][0], nf[i] = (unsigned)prompts[i].size();
    }
    e.sync_all();
    for (Card& k : e.c) {
        k.use();
        for (int i = 0; i < e.cfg.seqs; i++) CU(cudaMemcpy(k.forced + (size_t)i * k.fstr, prompts[i].data(), prompts[i].size() * 4, cudaMemcpyHostToDevice));
        for (size_t b = 0; b < k.L.size(); b++) if (!e.blocks[b].mqa) {
            for (int i = 0; i < k.seqs; i++) CU(cudaMemset(e.gdp_state(k, k.L[b], i), 0, SBYTES + RBYTES));   // the ring lies behind the state
        }
        if (e.cfg.mtp) CU(cudaMemset(e.mb[k.r].R, 0, (size_t)k.rows * RREC * 4));   // a pass replaces them as 0 x old + new: a NaN would stay
        e.sync_ctl(k, pos0, tok0, nf);
        CU(cudaDeviceSynchronize());
    }
    memset((void*)e.out, 0, (size_t)e.cfg.seqs * OUTN * 8);
    e.pos = 0;
    e.spos.assign(e.cfg.seqs, 0), e.sbad.assign(e.cfg.seqs, 0), e.last = {}, e.batch.reset(), e.apart = false;
    e.samp.assign(e.cfg.seqs, {});
    e.lk.clear();
}

void Engine::begin(int seq, int pos) {
#ifdef M5_SELCHK
    for (auto& k : this->m->c) { int o[10]; k.use(); cudaDeviceSynchronize(); cudaMemcpy(o, (int*)k.selg + (size_t)k.rows * SEL_G, 40, cudaMemcpyDeviceToHost); fprintf(stderr, "SELCHK card %d: %d differ, %d rows compared; first: layer %d row %d n %d place %d new %d old %d, scores %.9g %.9g\n", k.r, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], *(float*)(o + 8), *(float*)(o + 9)); }
#endif
    Impl& e = *m;
    e.alive();
    MCHECK(seq >= 0 && seq < e.cfg.seqs && !e.last.open, "sequence %d of %d", seq, e.cfg.seqs);
    if (e.spos.empty()) {                                  // never reset: the cards get the host's step tag
        const unsigned z[MAXR] = {};
        e.sync_all();
        for (Card& k : e.c) k.use(), e.sync_ctl(k, z, z, z);
        e.spos.assign(e.cfg.seqs, 0), e.sbad.assign(e.cfg.seqs, 0);
    }
    batch_drop(seq);
    const bool nan = e.sbad[seq];
    if (nan) e.sync_all();
    for (Card& k : e.c) {
        k.use();
        for (Layer& l : k.L) if (l.S && !pos) {
            CU(cudaMemsetAsync(e.gdp_state(k, l, seq), 0, SBYTES + RBYTES, k.s));
        }
        if (nan && e.cfg.mtp) CU(cudaMemsetAsync(e.mb[k.r].R, 0, (size_t)k.rows * RREC * 4, k.s));   // as in reset()
    }
    e.spos[seq] = pos, e.sbad[seq] = 0, e.apart = true;
    if (e.tab) e.samp[seq] = {};
    if (LkSeq* l = e.lks(seq)) *l = LkSeq{};
}

double Engine::run(int steps) {
    Impl& e = *m;
    e.alive();
    if (steps <= 0) return 0;
    MCHECK(!e.last.n, "run() after step() needs a reset: it goes on from its own rows on the cards");
    MCHECK(!e.apart, "run() after prefill_each(): the sequences are at different positions, use batch_step()");
    for (int s = 0; s < e.cfg.seqs; s++) check_bad(e.sbad[s], s, "an earlier position");
    e.bucket(e.pos + steps);
    constexpr int AHEAD = 4;   // steps queued beyond the last token the host has seen
    const double t0 = now_s();
    const int from = e.pos, R = e.cfg.seqs;
    auto word = [&](int row, int p) { return (u64)e.out[(size_t)row * OUTN + p % OUTN]; };
    auto bad = [&](u64 w) { return (unsigned)w >> BAD_SHIFT; };
    int done[NG] = {};
    if (e.tab) for (int i = 0; i < 8; i++) e.tab[i].n = 0;   // the rows go on from what is on the cards
    try {
        par(NG, [&](int r) {
            Card& k = e.c[r];
            k.use();
            auto seen = [&](int p) {   // the tokens of position p are out; are all rows still finite?
                bool ok = true;
                const double t1 = now_s();
                for (int row = 0; row < R; row++) {
                    for (u64 n = 0; (word(row, p) >> 32) != (u64)p + 1; n++)
                        if ((n & 0xfffff) == 0xfffff) {
                            const cudaError_t q = cudaStreamQuery(k.s);
                            if (q != cudaErrorNotReady && (word(row, p) >> 32) != (u64)p + 1) MCHECK(!q, "card %d stopped: %s; restart the process", r, cudaGetErrorString(q));
                            MCHECK(now_s() - t1 < STALL_S, "no token for %g s; restart the process", STALL_S);
                        }
                    ok &= !bad(word(row, p));
                }
                return ok;
            };
            for (int i = from; i < from + steps; i++) {
                if (i - AHEAD >= from && !seen(i - AHEAD)) break;   // every card stops at the same step: they read the same word
                CU(cudaGraphLaunch(k.graph.at({R, e.bucket(i + 1), R > 1}), k.s));
                done[r]++;
            }
            for (int p = std::max(from, from + done[r] - AHEAD); p < from + done[r]; p++) seen(p);   // bounded, unlike the next line
            CU(cudaStreamSynchronize(k.s));
        });
    } catch (...) {
        e.dead = true;         // a waiting card gives up after WAIT_NS, so this ends on every card
        throw;
    }
    const double t = now_s() - t0;
    e.pos += done[0], e.step += done[0];
    for (int& p : e.spos) p += done[0];
    const int p0 = std::max(from, e.pos - AHEAD);
    for (int p = p0; p < e.pos; p++) for (int row = 0; row < R; row++) if (!e.sbad[row]) e.sbad[row] = bad(word(row, p));
    for (int p = p0; p < e.pos; p++) for (int row = 0; row < R; row++) check_bad(bad(word(row, p)), row, "position " + std::to_string(p));
    return t;
}
int Engine::token(int row, int p) const {
    MCHECK(p >= 0 && p < m->pos && p >= m->pos - OUTN, "no token kept for position %d", p);
    return (int)(m->out[(size_t)row * OUTN + p % OUTN] & ((1u << BAD_SHIFT) - 1));
}
int Engine::context() const { return m->cfg.ctx; }
int Engine::launches() const { return (int)m->c[0].labs.size(); }
std::string Engine::vram() const {
    std::string s;
    for (Card& k : m->c) {
        size_t f = 0, t = 0;
        k.use();
        CU(cudaMemGetInfo(&f, &t));
        char b[160];
        snprintf(b, sizeof b, "card %d: engine %.2f GiB, free %.2f of %.2f GiB\n", k.r, k.used / 1073741824., f / 1073741824., t / 1073741824.);
        s += b;
    }
    return s;
}
u64 Engine::head_rows() const {
    u64 n = 0;
    for (Card& k : m->c) { Ctl x; k.use(); CU(cudaMemcpy(&x, k.ctl, sizeof x, cudaMemcpyDeviceToHost)); n += x.head_rows; }
    return n;
}
// Bytes of a card that do not depend on the context (with the prefill's two windows of K/V rows), and bytes per token of context: 1,956 of the pool's pages and 632 that grow with Config::ctx
// (index rows of the prefill in fp16, the peers' index rows, the decode steps' scores of 32 rows). Measured with the server's 32 rows and the MTP layer ("Prompts
// together"); steps of at most 8 rows need 0.35 GiB and 192 B per token less. The rest stays free. The context has to fit the pool once
int context_that_fits(const Config& c) {
#if M5_NG == 3
    const double FIX[2][NG] = {{18.73, 18.72, 18.35}, {19.20, 19.19, 18.82}};
    const double ROWS = c.rows > 8 ? 0. : 0.35, TOK = (c.kv_ram ? 1.016 : c.kv_split ? 2.527 : 6.35) - (c.rows > 8 ? 0. : 0.19);   // GiB; KiB per token (K/V in host RAM: 632 + 396 index + 12 map, computed)
    if (c.cold == -2) {   // experts in host RAM as far as VRAM is short (capi.cpp's fallback): they leave M5_COLD_KEEP_GB free beside pool_spare, as on 2 cards (0.68 GiB of buffers measured there)
        const double keep = env_double("M5_COLD_KEEP_GB", COLD_KEEP_GB);
        return (int)std::max((keep - 0.68 + ROWS - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK - SPG * KVPG, 0.);
    }
#else
    // 2 cards: the experts leave M5_COLD_KEEP_GB free beside pool_spare (load.cuh), whatever the card has; of that 0.68 GiB are buffers that do not depend on the context
    // (measured with the server's 32 rows and the MTP layer: a 655,360 context and a pool of 1,060,864 positions in 4 GiB). Per token 2,970 B of the pool's pages (1,024 rows of
    // 9 layers per card in a page of 2,048 positions) and 632 that grow with Config::ctx; K/V in host RAM: 632 + 594 index + 12 map, computed. With M5_COLD set: a rough guess
    const double keep = env_double("M5_COLD_KEEP_GB", COLD_KEEP_GB), FIX[2][NG] = {{21.0, 21.0}, {21.0, 21.0}};
    const double ROWS = c.rows > 8 ? 0. : 0.35, TOK = (c.kv_ram ? 1.209 : 3.518) - (c.rows > 8 ? 0. : 0.19);
    if (c.cold < 0) return (int)std::max((keep - 0.68 + ROWS - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK - SPG * KVPG, 0.);
#endif
    double n = 1 << 20;
    for (int g = 0; g < NG; g++) {
        size_t f = 0, t = 0;
        CU(cudaSetDevice(g));
        CU(cudaMemGetInfo(&f, &t));
        n = std::min(n, (f / 1073741824. - pool_spare(g) + ROWS - FIX[!c.gdp8][g] - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK);
    }
    return (int)std::max(n, 0.);
}
