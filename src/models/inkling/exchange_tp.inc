// Inkling engine: TP-N collectives of a rank. Lines 4083-4621 of src/inkling/ink.cu before the split.
// Holds: rep_up, tp_ar / tp_arC / tp_arP, all-gather and reduce-scatter rows, layer_sp, plain-step push collectives, screen encode, draft broadcast, tp_chk / tp_tick / policy sync, tp_max.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after state.cuh; not a standalone header.
    // replicated uploads: the first rank on a device uploads, the others share the copy
    template <class F>
    void* rep_up(const void* hp, size_t n, int kind, F up) {
        if (!tpc) return up();
        std::lock_guard<std::mutex> l(tpc->rep_mu);
        auto k = std::make_tuple(dev, hp, n, kind);
        auto it = tpc->rep.find(k);
        if (it != tpc->rep.end()) return it->second;
        void* d = up();
        tpc->rep[k] = d;
        return d;
    }
    // collective idx (0 .. 2 NAPP - 1 per step): sum of every rank's partial rows `part` (nr rows), then the epilogue
    void tp_ar(int idx, float* part, int nr, int epi, float* out, float* cst = nullptr, const float* cw = nullptr, const float* add = nullptr) {
        A_tpar a{};
        a.t.n = sh.N;
        a.t.rank = sh.rank;
        a.t.push = tpc->push;
        a.t.step = tstep;
        a.t.rd = trw;
        a.t.ab = tpc->abort_d;
        a.t.chk = tchk;
        a.part = part;
        a.idx = idx;
        a.nr = nr;
        a.epi = epi;
        a.out = out;
        a.cst = cst;
        a.cw = cw;
        a.add = add;
        if (tpc->push) {
            for (int g = 0; g < sh.N; g++) a.t.src[g] = tpc->R[g]->trw;
        } else {
            const int sl = idx % TP_SLOTS;
            CU(cudaEventRecord(tev[sl], st));
            tpc->bar.wait();   // every rank recorded this collective's event before anyone waits on it
            for (int g = 0; g < sh.N; g++) {
                if (g != sh.rank) CU(cudaStreamWaitEvent(st, tpc->R[g]->tev[sl], 0));
                a.t.src[g] = part == WOP ? (const void*)tpc->R[g]->WOP : part == GATH ? (const void*)tpc->R[g]->GATH
                           : (DPT && part >= DPT && part < DPT + (size_t)2 * NDS * DB * H) ? (const void*)(tpc->R[g]->DPT + (part - DPT))   // [ink-tp-drv2b]
                           : (const void*)tpc->R[g]->MOP;
            }
        }
        if (tpcc_y) {   // [ink-tp-tpcc] + the conv chain
            a.out2 = tpcc_y;
            k_tpartC<<<nr, TPA_W, 0, st>>>(A_tpc{a, tpcc_h, DRT});
        } else if (tpc->push && epi == 0 && nr >= tpart_min) k_tpart<<<nr, TPA_W, 0, st>>>(a);   // [ink-tp-art]
        else k_tpar<<<nr, TPT, 0, st>>>(a);
    }
    // [ink-tp-tpcc] row all-reduce + verify conv chain in one launch (push transport, trailer form); else tp_ar + the chain
    float* tpcc_y = nullptr;
    float* tpcc_h = nullptr;
    bool moC = false;
    int tpcc = getenv("INK_TPCC") ? atoi(getenv("INK_TPCC")) : 1;
    bool tp_arC(int idx, float* part, int nr, float* sum, float* cst, const float* cw, const float* add, float* y, float* hist) {
        if (!tpcc || !tpc->push || nr < tpart_min) return false;
        tpcc_y = y;
        tpcc_h = hist;
        tp_ar(idx, part, nr, 0, sum, cst, cw, add);
        tpcc_y = tpcc_h = nullptr;
        if (tpcc_chk && tpcc_buf) {   // INK_TPCC_CHK=1: the old chain on the same sums, every output bit compared (buffers from init: review7 M1)
            k_tpchain<<<dim3((H + 255) / 256, convseg ? nseg_h : 1), 256, 0, st>>>(sum, nr, cst, cw, add, tpcc_buf, tpcc_buf + (size_t)MROW * H, DRT);
            k_cmpbits<<<(nr * H + 255) / 256, 256, 0, st>>>(y, tpcc_buf, nr * H, tpcc_bad, nullptr);
            k_cmpbits<<<(nr * H + 255) / 256, 256, 0, st>>>(hist, tpcc_buf + (size_t)MROW * H, nr * H, tpcc_bad + 1, tpcc_bad + 2);
        }
        return true;
    }
    bool tpcc_chk = getenv("INK_TPCC_CHK") != nullptr;
    float* tpcc_buf = nullptr;
    unsigned long long* tpcc_bad = nullptr;
    int tpart_min = getenv("INK_TPART") ? atoi(getenv("INK_TPART")) : 2;   // [ink-tp-art] trailer form from this many rows (epilogue 0, push transport; INK_TPART=99: off)
    // [ink-tp-pf] prefill all-reduce of T rows (copy engines, any N, any transport): every rank copies its partial rows
    // into each peer's receive rows (slot by call parity), records "sent", meets the others at the host barrier, waits for
    // the peers' "sent", sums in rank order (k_tpsumP), records "free". A copy into a peer's slot first waits for that
    // peer's "free" of the slot's previous use (recorded before an earlier barrier).
    float* tpP = nullptr;    // [C][H] this rank's partial rows
    float* tpRX = nullptr;   // [2][N - 1][C][H] receive rows (peer g at g - (g > rank))
    // review tp2 L6: events, slot parities and receive rows per prefill sub-chunk (ps() = the current view's sub-chunk;
    // rows at pf_r0, the view's first row), so one sub-chunk's slot reuse never waits for another sub-chunk's progress
    static constexpr int PS_MAX = 6;
    cudaEvent_t tpES[PS_MAX][2] = {}, tpEF[PS_MAX][2] = {};
    int tpsl_[PS_MAX] = {};
    int pf_r0 = 0;
    int pf_sub = 0;
    int ps() const { return pf_sub; }
    float* tp_rx(int slot, int g, int r0 = 0) { return tpRX + ((size_t)slot * (sh.N - 1) + (g - (g > sh.rank))) * (size_t)pcap * H + (size_t)r0 * H; }
    void tp_arP(int T, float* out) {
        const int sl = tpsl_[ps()];
        tpsl_[ps()] ^= 1;
        const size_t nb = (size_t)T * H * 4;
        for (int g = 0; g < sh.N; g++) {
            if (g == sh.rank) continue;
            Impl& q = *tpc->R[g];
            CU(cudaStreamWaitEvent(st, q.tpEF[ps()][sl], 0));
            CU(cudaMemcpyAsync(q.tp_rx(sl, sh.rank, pf_r0), tpP, nb, cudaMemcpyDefault, st));
        }
        CU(cudaEventRecord(tpES[ps()][sl], st));
        tpc->bar.wait();
        A_tpsumP a{};
        a.n = sh.N;
        a.n4 = (size_t)T * H / 4;
        a.out = (float4*)out;
        for (int g = 0; g < sh.N; g++) {
            if (g == sh.rank) {
                a.src[g] = (const float4*)tpP;
                continue;
            }
            CU(cudaStreamWaitEvent(st, tpc->R[g]->tpES[ps()][sl], 0));
            a.src[g] = (const float4*)tp_rx(sl, g, pf_r0);
        }
        k_tpsumP<<<(int)std::min<size_t>((a.n4 + 255) / 256, 82 * 8), 256, 0, st>>>(a);
        CU(cudaEventRecord(tpEF[ps()][sl], st));
    }
    // [ink-tp-sp] sequence-parallel rows of the TP prefill: rank r runs the row-local work (residual mixes, message
    // gates, norms, convs, router) on rows [a_r, a_r+1) only; the head / expert-split GEMM stages see all rows through an
    // all-gather of their bf16 / fp16 inputs, and their fp32 partials come back as a reduce-scatter of the rank's rows
    // + a 3-row conv halo + the chunk's last 3 rows (every rank keeps the conv states)
    bool sp_on = !(getenv("INK_TPSP") && atoi(getenv("INK_TPSP")) == 0);
    // [ink-pf3-qkv] TP prefill qkv: one GEMM per input (q side / K / V, or one for a shared input) into the rank's
    // compact P layout (ldp NPr; consumers take the shifts) for sub-chunks of <= INK_PF3QKV rows (at 2K +1.7 %, at
    // 4K-row sub-chunks (8K chunk) -4 %). Default OFF (full-layout runs everywhere): run6 c = 1 306.8 / 307.6 vs
    // 317.5 / 319.2 tok/s off (-3.4 %, 2026-11-25); INK_PF3QKV=1 = opt-in at 2048 rows, N > 1 = N rows
    int pcq = !getenv("INK_PF3QKV") ? 0 : atoi(getenv("INK_PF3QKV")) == 1 ? 2048 : atoi(getenv("INK_PF3QKV"));
    int spm = 0xff;   // stage mask of layer_ (one call = all stages)
    bool sp = false;  // inside layer_sp: the TP branches leave the collectives to it
    bool sp_h0 = false;   // the rank's rows start at row 0 (conv history = the stored state)
    enum { SP_IN = 1, SP_ATT = 2, SP_C1 = 4, SP_MIN = 8, SP_MOE = 16, SP_C2 = 32 };
    enum { SPB_XB = 0, SPB_X16 = 3, SPB_IDS, SPB_WTS, SPB_FIN, SPB_FINB, SPB_TAP, SPB_N = SPB_TAP + 3 };
    void* spb[SPB_N] = {};   // base pointers of the gathered buffers (immutable after alloc; peers read them)
    cudaEvent_t agF[PS_MAX][2] = {}, agS[PS_MAX][2] = {};
    int agsl_[PS_MAX] = {};
    int sp_a(int T, int r) const { return (int)((long long)T * r / sh.N); }
    bool sp_ok(int T) const { return sp_on && tps && pfx && !vR && sh.N > 1 && T >= 64 * sh.N && !dumping; }
    // all-gather in place: rows [a_r, a_r+1) of each listed buffer from this rank into every peer's same buffer
    struct AgItem {
        int id;
        void* x;
        size_t rb;
    };
    void tp_agP(int T, std::initializer_list<AgItem> it) {
        tp_ag_send(T, it);
        tp_ag_wait();
    }
    int ag_last = 0;
    // review tp2 L8: the outgoing copies run on a copy stream (cps; per sub-chunk), so the compute stream goes on with
    // the own rows while they fly; the compute stream waits for this rank's own sends before it rewrites those rows
    cudaStream_t cps = nullptr;
    cudaEvent_t rsR[PS_MAX][2] = {};
    void tp_ag_wait() {   // the peers' rows are in, this rank's rows are out (stream order)
        for (int g = 0; g < sh.N; g++) CU(cudaStreamWaitEvent(st, tpc->R[g]->agS[ps()][ag_last], 0));
    }
    void tp_ag_send(int T, std::initializer_list<AgItem> it) {
        const int sl = agsl_[ps()];
        ag_last = sl;
        agsl_[ps()] ^= 1;
        CU(cudaEventRecord(agF[ps()][sl], st));   // this rank's earlier reads of the buffers are before this point
        tpc->bar.wait();
        const int a = sp_a(T, sh.rank), b = sp_a(T, sh.rank + 1);
        CU(cudaStreamWaitEvent(cps, agF[ps()][sl], 0));   // this rank's rows are written (stream order before agF)
        for (int g = 0; g < sh.N; g++) {
            if (g == sh.rank) continue;
            const Impl& q = *tpc->R[g];
            CU(cudaStreamWaitEvent(cps, q.agF[ps()][sl], 0));
            for (const AgItem& x : it) {
                const size_t off = (size_t)((char*)x.x - (char*)spb[x.id]) + (size_t)a * x.rb;
                CU(cudaMemcpyAsync((char*)q.spb[x.id] + off, (char*)x.x + (size_t)a * x.rb, (size_t)(b - a) * x.rb, cudaMemcpyDefault, cps));
            }
        }
        CU(cudaEventRecord(agS[ps()][sl], cps));
        tpc->bar.wait();
    }
    // reduce-scatter of tpP's T rows: this rank gets the rank-order sums of rows [a - 3, b) and [T - 3, T) in out
    void sp_rows(int T, int r, int* lo, int* hi, int* tl) const {
        *lo = std::max(0, sp_a(T, r) - 3);
        *hi = sp_a(T, r + 1);
        *tl = std::max(*hi, T - 3);
    }
    void tp_rsP(int T, float* out) {
        tp_rs_send(T);
        tp_rs_recv(T, out);
    }
    // this rank's rows nobody else needs (computed after the send): [a, min(b, T) - 3)
    void sp_priv(int T, int* p0, int* p1) const {
        *p0 = sp_a(T, sh.rank);
        *p1 = std::max(*p0, sp_a(T, sh.rank + 1) - 3);
    }
    int rs_last = 0;
    void tp_rs_send(int T) {   // rows of tpP the peers need: all but this rank's private rows must be computed
        const int sl = tpsl_[ps()];
        tpsl_[ps()] ^= 1;
        rs_last = sl;
        CU(cudaEventRecord(rsR[ps()][sl], st));   // the rows the peers need are computed
        CU(cudaStreamWaitEvent(cps, rsR[ps()][sl], 0));
        for (int g = 0; g < sh.N; g++) {
            if (g == sh.rank) continue;
            Impl& q = *tpc->R[g];
            int lo, hi, tl;
            sp_rows(T, g, &lo, &hi, &tl);
            CU(cudaStreamWaitEvent(cps, q.tpEF[ps()][sl], 0));
            float* d = q.tp_rx(sl, sh.rank, pf_r0);
            CU(cudaMemcpyAsync(d + (size_t)lo * H, tpP + (size_t)lo * H, (size_t)(hi - lo) * H * 4, cudaMemcpyDefault, cps));
            if (T > tl) CU(cudaMemcpyAsync(d + (size_t)tl * H, tpP + (size_t)tl * H, (size_t)(T - tl) * H * 4, cudaMemcpyDefault, cps));
        }
        CU(cudaEventRecord(tpES[ps()][sl], cps));
        tpc->bar.wait();
    }
    void tp_rs_recv(int T, float* out) {   // after this rank's private rows: wait for the peers, sum the rank's rows
        const int sl = rs_last;
        for (int g = 0; g < sh.N; g++) CU(cudaStreamWaitEvent(st, tpc->R[g]->tpES[ps()][sl], 0));   // (own: tpP free again)
        int lo, hi, tl;
        sp_rows(T, sh.rank, &lo, &hi, &tl);
        for (int k = 0; k < 2; k++) {
            const int r0 = k ? tl : lo, r1 = k ? T : hi;
            if (r1 <= r0) continue;
            A_tpsumP a{};
            a.n = sh.N;
            a.n4 = (size_t)(r1 - r0) * H / 4;
            a.out = (float4*)(out + (size_t)r0 * H);
            for (int g = 0; g < sh.N; g++) a.src[g] = (const float4*)((g == sh.rank ? tpP : tp_rx(sl, g, pf_r0)) + (size_t)r0 * H);
            k_tpsumP<<<(int)std::min<size_t>((a.n4 + 255) / 256, 82 * 8), 256, 0, st>>>(a);
        }
        CU(cudaEventRecord(tpEF[ps()][sl], st));
    }
    // row buffers of the row-local stages advanced by r rows (r < 0 undoes)
    void sp_shift(int r) {
        auto adv = [&](auto*& ptr, size_t per_row) { ptr += (ptrdiff_t)r * (ptrdiff_t)per_row; };
        for (float** q : {&XA[0], &XA[1], &XA[2], &XG[0], &XG[1], &XG[2], &Rr, &ATT, &MI, &MIG, &XMF, &MO, &FIN}) adv(*q, H);
        for (bf16** q : {&XB[0], &XB[1], &XB[2], &FINB}) adv(*q, H);
        adv(SC, NE);
        adv(IDS, TOPK);
        adv(WTS, TOPK);
        adv(pX16, H);
    }
    // one application with sequence-parallel rows (stages of layer_ by mask, the collectives in between)
    void layer_sp(int l, int p, int T, const float* hin, const std::vector<const float*>& bs, float* const* msg, float* hout) {
        const Layer& y = L[l];
        const AppState& s = A[app(l, p)];
        const int a = sp_a(T, sh.rank), n = sp_a(T, sh.rank + 1) - a;
        const size_t o = (size_t)a * H;
        std::vector<const float*> bss;
        for (auto b : bs) bss.push_back(b + o);
        float* ms[4] = {};
        if (msg)
            for (int k = 0; k < 4; k++) ms[k] = msg[k] + o;
        struct SpGuard {   // review tp2 H1: a throwing stage leaves no shift / mask behind
            Impl* p;
            int sh = 0;
            ~SpGuard() {
                if (sh) p->sp_shift(-sh);
                p->sp = false;
                p->spm = 0xff;
                p->sp_h0 = false;
            }
        } g{this};
        auto rows = [&](int m) {   // a row-local stage on this rank's rows
            sp_shift(a);
            g.sh = a;
            spm = m;
            sp_h0 = a == 0;
            layer_(l, p, n, hin + o, bss, msg ? ms : nullptr, hout + o);
            sp_shift(-a);
            g.sh = 0;
        };
        auto all = [&](int m) {
            spm = m;
            layer_(l, p, T, hin, bs, msg, hout);
        };
        sp = true;
        rows(SP_IN);
        const bool shared_in = !y.full && !msg;
        // the XB rows go out now; the qkv GEMM runs this rank's rows first and waits for the peers' rows after them,
        // the wo GEMM the rows the peers need first (reduce-scatter sent), then the private rows (tp_rs_recv after)
        if (shared_in) tp_ag_send(T, {{SPB_XB, XB[0], (size_t)H * 2}});
        else tp_ag_send(T, {{SPB_XB, XB[0], (size_t)H * 2}, {SPB_XB + 1, XB[1], (size_t)H * 2}, {SPB_XB + 2, XB[2], (size_t)H * 2}});
        all(SP_ATT);
        tp_rs_recv(T, ATT);
        rows(SP_C1 | SP_MIN);
        k_cstate<<<(H + 255) / 256, 256, 0, st>>>(ATT, H, T, H, s.ast);
        tp_agP(T, {{SPB_X16, pX16, (size_t)H * 2}, {SPB_IDS, IDS, (size_t)TOPK * 4}, {SPB_WTS, WTS, (size_t)TOPK * 4}});
        all(SP_MOE);
        tp_rs_recv(T, MO);
        rows(SP_C2);
        k_cstate<<<(H + 255) / 256, 256, 0, st>>>(MO, H, T, H, s.mst);
        sp = false;
        spm = 0xff;
        (void)y;
    }
    // ---- [ink-tpf-ppush] / [ink-tpf-pred] plain-step collectives (one row + conv): the producer's output threads
    // push their values to the peers, receive the peers' values, sum in rank order and apply the conv (kernels/exchange_push.cuh);
    // no collective kernel. QE_TP_PP=0: the k_tpar collectives.
    bool tp_pp = !getenv("QE_TP_PP") || atoi(getenv("QE_TP_PP")) != 0;
    uint2* trw8 = nullptr;    // push: receive words of the producer pushes [TP8_SLOTS][N][H]
    // every rank runs the producer of a collective kind (0: wo, 1: down)? Else a rank would push nothing: k_tpar.
    bool tp_all_prod(int kind) const {
        for (int g = 0; g < sh.N; g++) {
            const TpShard& x = tpc->R[g]->sh;
            if (kind == 0 ? x.ce <= x.cb : x.nu() <= 0) return false;
        }
        return true;
    }
    bool tp_ppush(int kind) const { return tps && tp_pp && tpc->push && tp_all_prod(kind); }
    // producer arguments of collective idx (sum, conv1 with state cst, + add -> out); np 0: the producer writes its
    // partial row and tp_ar1 launches k_tpar
    TpPush tp_push_args(int idx, int kind, float* out, float* cst, const float* cw, const float* add) const {
        TpPush p{};
        if (!tp_ppush(kind)) return p;
        p.step = tstep;
        p.idx = idx;
        p.rd8 = trw8 + (size_t)(idx % TP8_SLOTS) * sh.N * H;
        p.ab = tpc->abort_d;
        p.chk = tchk;
        p.out = out;
        p.cst = cst;
        p.cw = cw;
        p.add = add;
        p.n = sh.N;
        p.rank = sh.rank;
        for (int g = 0; g < sh.N; g++)
            if (g != sh.rank) p.dst[p.np++] = tpc->R[g]->trw8 + ((size_t)(idx % TP8_SLOTS) * sh.N + sh.rank) * H;
        return p;
    }
    // [ink-vp-cpush] row steps of nr <= INK_TPCW (<= TPC_MAXR) rows: the column-major producer push (np 0: not used)
    uint4* trwC = nullptr;   // push: receive words [TPC_SLOTS][N][TPC_RW][H]
    int tpcw = getenv("INK_TPCW") ? atoi(getenv("INK_TPCW")) : TPC_MAXR;
    TpCol tp_col_args(int idx, int kind, int nr, float* sum, float* cst, const float* cw, const float* add, float* y, float* hist) const {
        TpCol p{};
        if (!tps || !tpc->push || !trwC || nr < 1 || nr > std::min(tpcw, TPC_MAXR) || !tp_all_prod(kind)) return p;
        p.step = tstep;
        p.idx = idx;
        p.rd = trwC + (size_t)(idx % TPC_SLOTS) * sh.N * TPC_RW * H;
        p.ab = tpc->abort_d;
        p.chk = tchk;
        p.sum = sum;
        p.y = y;
        p.hist = hist;
        p.cst = cst;
        p.cw = cw;
        p.add = add;
        p.rt = DRT;
        p.n = sh.N;
        p.rank = sh.rank;
        p.nr = nr;
        for (int g = 0; g < sh.N; g++)
            if (g != sh.rank) p.dst[p.np++] = tpc->R[g]->trwC + ((size_t)(idx % TPC_SLOTS) * sh.N + sh.rank) * TPC_RW * H;
        return p;
    }
    void tpc_check(int nr, const float* sum, const float* cst, const float* cw, const float* add, const float* y, const float* hist) {
        if (!tpcc_chk || !tpcc_buf) return;   // INK_TPCC_CHK=1: the old chain on the same sums, every output bit compared
        k_tpchain<<<dim3((H + 255) / 256, convseg ? nseg_h : 1), 256, 0, st>>>(sum, nr, cst, cw, add, tpcc_buf, tpcc_buf + (size_t)MROW * H, DRT);
        k_cmpbits<<<(nr * H + 255) / 256, 256, 0, st>>>(y, tpcc_buf, nr * H, tpcc_bad, nullptr);
        k_cmpbits<<<(nr * H + 255) / 256, 256, 0, st>>>(hist, tpcc_buf + (size_t)MROW * H, nr * H, tpcc_bad + 1, tpcc_bad + 2);
    }
    void tp_ar1(int idx, int kind, float* part, float* out, float* cst, const float* cw, const float* add) {
        if (tp_ppush(kind)) return;   // the producer did the sum + conv
        tp_ar(idx, part, 1, 1, out, cst, cw, add);
    }
    unsigned long long* BKEY = nullptr;   // [ink-tp-dec1] the rank's best head key per row
    // the drafter's base logits read the 8-bit screen plane of the WHOLE vocabulary: h2's plane on one card; a TP
    // rank (vocab part in h2) holds a full copy for its replicated drafter (shared by the ranks of a device), or with
    // the split drafter ([ink-tp-drv2a], review5 L3) only the rows of its 64-token chunks (pointers offset by row)
    const uint8_t *dscr = nullptr, *dseb = nullptr;
    void screen_encode(const uint16_t* src, int rows, std::vector<uint8_t>& scr, std::vector<uint8_t>& eb) {
        scr.resize((size_t)rows * H);
        eb.resize(rows);
        const int nth = (int)std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int i = 0; i < nth; i++) {
            const size_t r0 = (size_t)rows * i / nth, r1 = (size_t)rows * (i + 1) / nth;
            th.emplace_back([&, r0, r1] { exp12_encode_screen(src + r0 * H, r1 - r0, H, scr.data() + r0 * H, eb.data() + r0); });
        }
        for (auto& x : th) x.join();
    }
    void tp_dr_screen() {
        const Tens& ue = f.get("model.llm.unembed.weight", "BF16", {VPAD, H});
        if (dr_split()) {   // review5 L3: the split drafter reads only this rank's 64-token chunks [drc0, drc1) of the plane
            const int r0 = drc0() * MKC_CH, r1 = std::min(drc1() * MKC_CH, V);
            std::vector<uint8_t> scr, eb;
            screen_encode((const uint16_t*)ue.p + (size_t)r0 * H, r1 - r0, scr, eb);
            dscr = upraw2<uint8_t>(scr.data(), scr.size()) - (size_t)r0 * HEAD_K;   // indexed by vocabulary row
            dseb = upraw2<uint8_t>(eb.data(), eb.size()) - r0;
            drs_plane = true;
            return;
        }
        dscr = (const uint8_t*)rep_up(ue.p, (size_t)V * H, 8, [&] {
            std::vector<uint8_t> scr, eb;
            screen_encode((const uint16_t*)ue.p, V, scr, eb);
            void* e = upraw2<uint8_t>(eb.data(), eb.size());
            std::lock_guard<std::mutex> l(dseb_mu());
            dseb_map()[std::make_pair(dev, (const void*)ue.p)] = e;
            return (void*)upraw2<uint8_t>(scr.data(), scr.size());
        });
        std::lock_guard<std::mutex> l(dseb_mu());
        dseb = (const uint8_t*)dseb_map()[std::make_pair(dev, (const void*)ue.p)];
    }
    static std::mutex& dseb_mu() {
        static std::mutex m;
        return m;
    }
    static std::map<std::pair<int, const void*>, void*>& dseb_map() {
        static std::map<std::pair<int, const void*>, void*> m;
        return m;
    }
    // [ink-tp-dec1] the drafts of rank 0 on every rank (the replicated drafter is not bitwise the same on every card:
    // cuBLAS / launch-order effects; a different draft on one rank changed the verify rows and hung the collectives):
    // host drafts + probabilities, the drafter time the policy uses, and (dtok) the device drafts k_accept compares
    double tp_dms = 0;
    // [ink-n4-hosthop] the split drafter ends every layer with a rank-order all-reduce and its drafts / probabilities in
    // k_mkmerge on the gathered row: the same bits on every rank by construction, so no host hand-off (no barriers) and
    // the policy's state is copied by the outer engine before the call (tp_pol_copy). INK_HHOP=0: the old hand-off;
    // INK_HHCHK=1: the old hand-off + every rank's drafts / probabilities compared with rank 0's (counts at exit)
    bool hh = !getenv("INK_HHOP") || atoi(getenv("INK_HHOP"));
    bool hh_chk = getenv("INK_HHCHK") && atoi(getenv("INK_HHCHK"));
    unsigned long long hh_n = 0, hh_bad = 0;
    bool tp_hh() const { return tps && hh && dr_split(); }
    void tp_bcast_draft(double* dms, bool dtok, int nb = 1) {
        if (tp_hh() && !hh_chk) return;
        tp_dms = dms ? *dms : 0;
        tpc->bar.wait();
        if (sh.rank) {
            const Impl& r = *tpc->R[0];
            if (hh_chk && tp_hh()) {
                hh_n++;
                bool diff = false;   // review night4 L1: only the written entries (drafts 1..7, probabilities 1..7 per slot)
                for (int z = 0; z < nb; z++)
                    for (int j = 1; j < DB; j++) diff = diff || hdr[z * DB + j] != r.hdr[z * DB + j] || memcmp(&hdp[z * 16 + j], &r.hdp[z * 16 + j], 4);
                if (diff) {
                    if (!hh_bad) fprintf(stderr, "[ink] INK_HHCHK rank %d: drafts differ from rank 0 (block %llu)\n", sh.rank, hh_n);
                    hh_bad++;
                }
            }
            memcpy(hdr, r.hdr, 1024);
            memcpy(hdp, r.hdp, 1024);
            if (dms) *dms = r.tp_dms;
        }
        tpc->bar.wait();
        if (sh.rank && dtok) CU(cudaMemcpyAsync(DTOK, hdr, DB * 4, cudaMemcpyHostToDevice, st));
    }
    // [ink-tp-dec1] tag wrap (tags = step x 256 + collective + 1, 32 bits: alias after 2^24 steps): every rank counts its
    // step launches (the same call sequence on every rank) and, past the limit, all ranks zero their receive words and
    // step counters between two calls (QE_TP_CLEAR = limit, tests)
    long long tp_launch = 0;
    // review6 L2: at most 2^22 launches between clears (tags below ~1e-19 as fp32: k_tpart leaves untagged payload words in
    // the receive rows that a later k_tpar polls)
    long long tp_clear_at = std::min(getenv("QE_TP_CLEAR") ? atoll(getenv("QE_TP_CLEAR")) : (1ll << 22), 1ll << 22);
    long long tp_clears = 0;
    void tp_reset_words() {   // review tp M2: after a drain (no collective in flight on any rank)
        if (!tps || !tpc->push) return;
        CU(cudaMemset(trw, 0, (size_t)TP_SLOTS_ALL * sh.N * MROW * TPW * 16));
        CU(cudaMemset(trw8, 0, (size_t)TP8_SLOTS * sh.N * H * 8));   // [ink-tpf-ppush]
        if (trwC) CU(cudaMemset(trwC, 0, (size_t)TPC_SLOTS * sh.N * TPC_RW * H * 16));   // [ink-vp-cpush]
        CU(cudaMemset(tstep, 0, 4));
        CU(cudaDeviceSynchronize());
        tp_launch = 0;
    }
    void tp_chk() {   // [ink-tp-r2-fmt] every rank's hashes == rank 0's (all calls since the last compare finished)
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(tchk_h, tchk, sizeof tchk_h, cudaMemcpyDeviceToHost));
        if (sh.rank == sh.N - 1 && getenv("QE_TP_CHK_FAULT") && tchk_calls >= atoll(getenv("QE_TP_CHK_FAULT"))) tchk_h[7] ^= 1u;   // gate self-test
        tpc->bar.wait();
        const Impl& r = *tpc->R[0];
        for (int i = 0; i < 256; i++)
            if (tchk_h[i] != r.tchk_h[i]) {
                fprintf(stderr, "[ink] QE_TP_CHK MISMATCH rank %d collective %d after %lld calls: %08x != rank 0 %08x\n", sh.rank, i,
                        tchk_calls, tchk_h[i], r.tchk_h[i]);
                fflush(stderr);
                _exit(86);
            }
        tchk_cmp++;
        if (sh.rank == 0 && tchk_cmp % 1000 == 0) fprintf(stderr, "[ink] QE_TP_CHK %lld compares, %lld calls: equal\n", tchk_cmp, tchk_calls);
        tpc->bar.wait();
    }
    void tp_tick() {
        if (tchk && ++tchk_calls % tchk_every == 0) tp_chk();
        if (!tps || !tpc->push) return;
        tp_launch += 2;   // at most two step-counter increments per call (body + an extra head)
        if (tp_launch < tp_clear_at) return;
        CU(cudaStreamSynchronize(st));
        tpc->bar.wait();   // nobody is inside a collective
        CU(cudaMemset(trw, 0, (size_t)TP_SLOTS_ALL * sh.N * MROW * TPW * 16));
        CU(cudaMemset(trw8, 0, (size_t)TP8_SLOTS * sh.N * H * 8));   // [ink-tpf-ppush]
        if (trwC) CU(cudaMemset(trwC, 0, (size_t)TPC_SLOTS * sh.N * TPC_RW * H * 16));   // [ink-vp-cpush]
        CU(cudaMemset(tstep, 0, 4));
        CU(cudaDeviceSynchronize());
        tpc->bar.wait();
        tp_launch = 0;
        tp_clears++;
    }
    // [ink-tp-dec1] the spec policy's host state (timings) of rank 0 on every rank before a step: identical decisions
    void tp_pol_sync() {
        if (tp_hh()) return;   // [ink-n4-hosthop] copied by the outer engine before the call (tp_pol_copy)
        tpc->bar.wait();
        if (sh.rank) tp_pol_from(*tpc->R[0]);
        tpc->bar.wait();
    }
    void tp_pol_from(const Impl& r) {
        {
            e_tp = r.e_tp;
            fb_ema = r.fb_ema;   // [ink-samp-dev] review M2
            std::copy(r.e_tv, r.e_tv + VR + 1, e_tv);
            e_rn = r.e_rn;
            e_rt = r.e_rt;
            plain_left = r.plain_left;
            since_tp = r.since_tp;
            n_ds = r.n_ds;
            plain_run = r.plain_run;
            memcpy(e_rows_b, r.e_rows_b, sizeof e_rows_b);
            memcpy(e_dr, r.e_dr, sizeof e_dr);
        }
    }
    void tp_max(int idx, unsigned long long* key, int* arg, int nr = 1) {
        A_tpmax a{};
        a.t.n = sh.N;
        a.t.rank = sh.rank;
        a.t.push = tpc->push;
        a.t.step = tstep;
        a.t.rd = trw;
        a.t.ab = tpc->abort_d;
        a.t.chk = tchk;
        a.key = key;
        a.idx = idx;
        a.arg = arg;
        a.nr = nr;
        if (tpc->push) {
            for (int g = 0; g < sh.N; g++) a.t.src[g] = tpc->R[g]->trw;
        } else {
            const int sl = idx % TP_SLOTS;
            CU(cudaEventRecord(tev[sl], st));
            tpc->bar.wait();
            for (int g = 0; g < sh.N; g++) {
                if (g != sh.rank) CU(cudaStreamWaitEvent(st, tpc->R[g]->tev[sl], 0));
                a.t.src[g] = tpc->R[g]->BKEY;
            }
        }
        k_tpmax<<<1, 32, 0, st>>>(a);
    }
    Layer L[NL];
    AppState A[NAPP];    // the selected slot's view (prefill / plain step); row steps use A0 + the row table
    AppState A0[NAPP];   // slot 0 = base of every per-slot array ([S][...])
    int S = 1, cur = 0;  // slots, selected slot
