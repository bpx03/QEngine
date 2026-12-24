// Per-block comparison of the engine with a dump of tools/mistral5/m5_model.py (one prompt, token by token). Piece of
// engine.cu. Free-running: the steps as they are, stopped after every block. iso: every block alone, from the dumped streams
// of the block before it (state zero, whole prompt). Relative L2 error over all tokens. split (with iso): the prefill kernels
// instead of the decode step, the prompt in chunks of these lengths, two lanes each.
struct Err { double d = 0, n = 0; void add(double y, double r) { d += (y - r) * (y - r), n += r * r; } double rel() const { return n > 0 ? std::sqrt(d / n) : 0; } };

void Engine::check(const std::string& dump, bool iso, const std::vector<int>& split) {
    Impl& e = *m;
    MCHECK(e.cfg.seqs == 1, "the check runs one row");
    SafeTensors st;
    st.open(dump);
    const TensorInfo& ti = st.get("tokens");
    const int T = (int)ti.shape[0], nb = (int)e.blocks.size();
    std::vector<int> ids((const int*)ti.data, (const int*)ti.data + T);
    auto ref = [&](int b, const std::string& n) { char s[8]; snprintf(s, sizeof s, "%02d.", b); return st.has(s + n) ? (const float*)st.get(s + n).data : nullptr; };
    auto get = [&](int r, const void* p, u64 bytes) { e.c[r].use(); std::vector<float> v(bytes / 4); CU(cudaMemcpy(v.data(), p, bytes, cudaMemcpyDeviceToHost)); return v; };
    auto sum3 = [&](auto member, int n) {
        std::vector<float> s(n, 0.f);
        for (int r = 0; r < NG; r++) { const auto v = get(r, e.c[r].*member, (u64)n * 4); for (int i = 0; i < n; i++) s[i] += v[i]; }
        return s;
    };
    struct Row { Err mix, shared, routed, ffn, streams, state, conv, kv, ik, score; int route = 0, sel = 0; };
    std::vector<Row> rows(nb);
    int top1 = 0;
    e.cfg.ctx >= T ? void() : fail(__FILE__, __LINE__, "context too small");
    const int cap = e.bucket(T);
    auto state = [&](int b) {   // recurrent state, conv history, K/V and index keys after the last token
        Row& w = rows[b];
        const Block& k = e.blocks[b];
        if (!k.mqa) {
            const float *S = ref(b, "state"), *cv = ref(b, "conv");
            for (int r = 0; r < NG; r++) {
                const auto v = get(r, e.gdp_state(e.c[r], e.c[r].L[b], 0), SBYTES), h = get(r, e.ring(e.c[r], e.c[r].L[b], 0), RBYTES);
                for (size_t i = 0; i < v.size(); i++) w.state.add(v[i], S[(size_t)r * GHC * GV * GK + i]);
                for (int o = 0; o < 3; o++) for (int i = 0; i < NCONV; i++) {
                    const int c = i < GQR ? r * GQR + i : i < 4 * GQR ? 3072 + r * 3 * GQR + i - GQR : 12288 + r * 3 * GOR + i - 4 * GQR;
                    w.conv.add(h[(size_t)((T - 3 + o) & (HRING - 1)) * NCONV + i], cv[(size_t)o * 16896 + c]);
                }
            }
        } else {
            const float *K = ref(b, "k"), *V = ref(b, "v"), *I = ref(b, "index_k");
            const bool raw = e.c[0].raw;
            const u64 rb = raw ? KvF<true>::kvb : KvF<false>::kvb, ib = raw ? KvF<true>::ixb : KvF<false>::ixb;
            const auto a = e.cache(e.c, b, 0, T, false), x = e.cache(e.c, b, 0, T, true);
            auto f8 = [](uint8_t c, int s) { const int ex = c >> 3 & 15, mn = c & 7; const double v = ex ? std::ldexp(1 + mn / 8., ex - 7) : std::ldexp(mn / 8., -6); return (c & 128 ? -v : v) * std::ldexp(1., s - 127); };
            auto bf = [](const char* p, int i) { uint16_t u; memcpy(&u, p + 2 * i, 2); const uint32_t z = (uint32_t)u << 16; float v; memcpy(&v, &z, 4); return (double)v; };
            for (int t2 = 0; t2 < T; t2++) {
                const char* p = (const char*)a.data() + t2 * rb;
                const uint8_t* u = (const uint8_t*)p;
                for (int i = 0; i < 256; i++) {
                    w.kv.add(raw ? bf(p, i) : f8(u[i], u[512 + i / 128 * 4]), K[t2 * 256 + i]);
                    w.kv.add(raw ? bf(p, 256 + i) : f8(u[256 + i], u[513 + i / 128 * 4]), V[t2 * 256 + i]);
                }
                const char* z = (const char*)x.data() + (t2 / 4) * 4 * ib;
                for (int i = 0; i < 128; i++) w.ik.add(raw ? bf(z, (t2 & 3) * 128 + i) : f8(((const uint8_t*)z)[(t2 & 3) * 128 + i], ((const uint8_t*)z)[512 + (t2 & 3) * 4]), I[t2 * 128 + i]);
            }
        }
    };
    auto after = [&](int b, int t) {   // compare block b after token t
        Row& w = rows[b];
        const Block& k = e.blocks[b];
        const float* q;
        const auto mx = sum3(&Card::pwo, H);
        q = ref(b, "mix") + (size_t)t * H;
        for (int i = 0; i < H; i++) w.mix.add(mx[i], q[i]);
        if (k.ffn) {
            const auto ps = sum3(&Card::psh, NPS * RS);
            auto u = sum3(&Card::pup, H);
            std::vector<double> a(H, 0.);
            for (int i = 0; i < H * (k.ffn == 'E' ? W2Shared::parts_of(e.c[0].L[b].s2.nb) : W2Dense::parts_of(DFR / 32)); i++) a[i % H] += ps[(size_t)(i / H) * RS + i % H];
            if (k.ffn == '-') std::fill(u.begin(), u.end(), 0.f);
            const float *f = ref(b, "ffn") + (size_t)t * H, *sh = ref(b, "shared"), *ro = ref(b, "routed");
            for (int i = 0; i < H; i++) {
                w.ffn.add((double)a[i] + u[i], f[i]);
                if (sh) w.shared.add(a[i], sh[(size_t)t * H + i]), w.routed.add(u[i], ro[(size_t)t * H + i]);
            }
        }
        if (k.ffn == 'E') {
            const auto v = get(0, e.c[0].ids, TOPK * 4);
            const int *a = (const int*)v.data(), *r = (const int*)ref(b, "route_ids") + t * TOPK;
            std::set<int> x;
            for (int i = 0; i < TOPK; i++) x.insert(e.ck_id(b, a[i]));
            w.route += x == std::set<int>(r, r + TOPK);
        }
        if (k.mqa) {
            const int n = std::min(t + 1, e.cfg.topk), K = (int)st.get("03.index_sel").shape[1];
            const int* r = (const int*)ref(b, "index_sel") + t * K;
            std::set<int> x, y;
            for (int i = 0; i < K; i++) if (r[i] >= 0) x.insert(r[i]);
            if (cap > e.cfg.topk && topk_on(e.c[0])) {
                std::vector<float> s;
                std::vector<int> v;
                topk_read(e.c, 0, t + 1, cap, s, v);
                y.insert(v.begin(), v.end());
                const float* sr = ref(b, "index_score") + (size_t)t * T;
                for (int i = 0; i <= t; i++) w.score.add(s[i], sr[i]);
            } else if (cap > e.cfg.topk) {
                const auto v = get(0, e.c[0].sel, n * 4), s = get(0, e.c[0].isc, (t + 1) * 4);
                y.insert((const int*)v.data(), (const int*)v.data() + n);
                const float* sr = ref(b, "index_score") + (size_t)t * T;
                for (int i = 0; i <= t; i++) w.score.add(s[i], sr[i]);
            } else for (int i = 0; i < n; i++) y.insert(i);
            w.sel += x == y;
        }
        const auto R = get(0, e.c[0].R, (u64)RREC * 4);
        q = ref(b, "streams") + (size_t)t * 3 * H;
        for (int s = 0; s < 3; s++) for (int i = 0; i < H; i++) w.streams.add(R[16 * (i / ARV) + 5 * s + i % ARV], q[s * H + i]);
        if (t + 1 == T) state(b);
    };
    reset({ids});
    auto all = [&](auto f) { for (Card& k : e.c) { k.use(); f(k); } };
    auto begin_direct = [&](int b, int t) {   // iso: step tag, position, dumped streams, the reads of block b
        e.step++, e.pos = t;
        std::vector<float> R(RREC, 0.f);
        const float *q = b ? ref(b - 1, "streams") + (size_t)t * 3 * H : nullptr, *em = (const float*)st.get("emb").data + (size_t)t * H;
        for (int s = 0; s < 3; s++) for (int i = 0; i < H; i++) R[16 * (i / ARV) + 5 * s + i % ARV] = q ? q[s * H + i] : em[i];
        all([&](Card& k) {
            CU(cudaMemcpy(k.R, R.data(), RREC * 4, cudaMemcpyHostToDevice));
            const unsigned p = t;
            CU(cudaMemcpy(&k.ctl->step, &e.step, 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(&k.ctl->pos[0], &p, 4, cudaMemcpyHostToDevice));
            unsigned n;                                  // the count behind the tags (Impl::cnt): no RowsIn moves it here
            CU(cudaMemcpy(&n, &k.ctl->cnt[0], 4, cudaMemcpyDeviceToHost));
            n++;
            CU(cudaMemcpy(&k.ctl->cnt[0], &n, 4, cudaMemcpyHostToDevice));
            k.labs.clear();
            launch(k, "read", 128, jobs(Ar{e.ar(k, 0, nullptr, nullptr, nullptr, &k.L[b].mix, e.blocks[b].ffn == 'E' ? &k.L[b].sc : nullptr, e.blocks[b].mqa)}, Ar::blocks), 0);
        });
    };
    if (!split.empty()) {
        MCHECK(e.pf, "--split runs the prefill kernels: not with --chunk 0");
        Impl::Prefill& pf = *e.pf;
        int total = 0;
        for (int len : split) { MCHECK(len > 0 && len <= pf.chunk, "--split: %d tokens, a chunk holds 1..%d", len, pf.chunk); total += len; }
        MCHECK(total == T, "--split: %d tokens, the dump has %d", total, T);
        auto near = [&](Err& err, bool done, const char* name, int b, const PfLane& n, int at) {   // sum of the partials of a lane; done: as they travel
            std::vector<float> s((size_t)n.T * H, 0.f);
            const bool own = strcmp(name, "mix") ? pf.own_ffn(b) : pf.own_wo(b);   // the owners' whole sums
            for (int r = 0; r < NG; r++) {
                if (own) {
                    const int a = pf.lo(n.T, r), m = pf.lo(n.T, r + 1) - a;
                    const auto v = get(r, pf.own_sums(pf.c[r], n.l), (u64)m * H * 4);
                    memcpy(s.data() + (size_t)a * H, v.data(), v.size() * 4);
                } else if (done && e.cfg.link16) {
                    const auto v = get(r, pf.c[r].pk + (size_t)n.t0 * LK16, (u64)n.T * LK16);
                    for (int t = 0; t < n.T; t++) {
                        const short* y = (const short*)((const char*)v.data() + (size_t)t * LK16);
                        for (int i = 0; i < H; i++) { const unsigned z = (unsigned)(uint16_t)y[H + i / 32] << 16; float f; memcpy(&f, &z, 4); s[(size_t)t * H + i] += y[i] * f; }
                    }
                } else { const auto v = get(r, pf.c[r].part + (size_t)n.t0 * H, s.size() * 4); for (size_t i = 0; i < s.size(); i++) s[i] += v[i]; }
            }
            const float* q = ref(b, name);
            if (q) for (size_t i = 0; i < s.size(); i++) err.add(s[i], q[(size_t)at * H + i]);
            return s;
        };
        pf.need_part();                                  // probe reads the shared expert's fp32 sums
        pf.lane_min = 16;
        for (int b = 0; b < nb; b++) {
            const Block& k = e.blocks[b];
            Row& w = rows[b];
            int at = 0;
            for (int len : split) {
                pf.start(len, ids.data() + at, at, 0);
                pf.latepk = false;                       // every lane goes alone here: nobody would fetch the packets that lane 0 leaves for later (coll)
                for (const PfLane& n : pf.lanes()) {
                    const float *q = b ? ref(b - 1, "streams") : nullptr, *em = (const float*)st.get("emb").data;
                    auto row0 = [&](int r) { return n.pos + pf.lo(n.T, r); };
                    for (int r = 0; r < NG; r++) {
                        const int m = row0(r + 1) - row0(r);
                        std::vector<float> R((size_t)m * 3 * H);
                        for (int i = 0; i < m; i++) for (int s = 0; s < 3; s++) memcpy(&R[((size_t)i * 3 + s) * H], q ? q + ((size_t)(row0(r) + i) * 3 + s) * H : em + (size_t)(row0(r) + i) * H, H * 4);
                        e.c[r].use();
                        if (m) CU(cudaMemcpy(pf.c[r].R + (size_t)n.l * pf.own * 3 * H, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
                    }
                    pf.coll(n, nullptr, 0, 2, b, true);
                    pf.s1(n, b);
                    pf.sync();
                    if (k.mqa) {
                        const int N = n.pos + n.T, words = (N + 1023) / 1024 * 32, K = (int)st.get("03.index_sel").shape[1];
                        const auto v = get(0, pf.c[0].mask, (u64)n.T * words * 4);
                        for (int t = 0; t < n.T; t++) {
                            std::set<int> x, y;
                            for (int i = 0; i < N; i++) if (((const unsigned*)v.data())[(size_t)t * words + i / 32] >> (i & 31) & 1) y.insert(i);
                            for (int i = 0; i < K; i++) { const int z = ((const int*)ref(b, "index_sel"))[(size_t)(n.pos + t) * K + i]; if (z >= 0) x.insert(z); }
                            w.sel += x == y;
                        }
                    }
                    if (b + 1 == nb) continue;
                    if (!pf.own_wo(b)) near(w.mix, true, "mix", b, n, n.pos);
                    pf.coll(n, &Layer::wmix, b, k.ffn ? 1 : 2, k.ffn ? b : b + 1);
                    if (pf.own_wo(b)) pf.sync(), near(w.mix, true, "mix", b, n, n.pos);
                    if (k.ffn) {
                        std::vector<float> sh;
                        pf.probe = [&] { sh = near(w.shared, false, "shared", b, n, n.pos); };
                        if (k.ffn == 'E') {
                            pf.s2(n, b);
                            pf.sync();
                            const auto v = get(0, pf.c[0].picked, (u64)n.T * TOPK * 4);
                            for (int t = 0; t < n.T; t++) {
                                const int *a = (const int*)v.data() + t * TOPK, *r = (const int*)ref(b, "route_ids") + (n.pos + t) * TOPK;
                                std::set<int> x;
                                for (int i = 0; i < TOPK; i++) x.insert(e.ck_id(b, a[i]));
                                w.route += x == std::set<int>(r, r + TOPK);
                            }
                        }
                        pf.s3(n, b);
                        pf.probe = nullptr;
                        pf.sync();
                        const auto f = near(w.ffn, true, "ffn", b, n, n.pos);
                        if (k.ffn == 'E') { const float* ro = ref(b, "routed") + (size_t)n.pos * H; for (size_t i = 0; i < f.size(); i++) w.routed.add((double)f[i] - sh[i], ro[i]); }
                        pf.coll(n, &Layer::wffn, b, 2, b + 1);
                    }
                    pf.sync();
                    for (int r = 0; r < NG; r++) {
                        const int m = row0(r + 1) - row0(r);
                        if (!m) continue;
                        const auto R = get(r, pf.c[r].R + (size_t)n.l * pf.own * 3 * H, (u64)m * 3 * H * 4);
                        const float* z = ref(b, "streams") + (size_t)row0(r) * 3 * H;
                        for (size_t i = 0; i < R.size(); i++) w.streams.add(R[i], z[i]);
                    }
                }
                at += len;
            }
            state(b);
        }
        printf("prefill kernels, %zu chunks\n", split.size());
    } else if (iso) {
        const unsigned z[MAXR] = {};
        for (int b = 0; b < nb; b++) {
            e.sync_all();
            all([&](Card& k) { e.sync_ctl(k, z, z, z); });
            for (int t = 0; t < T; t++) {
                begin_direct(b, t);
                all([&](Card& k) { e.launch_block(k, b, cap); });
                e.sync_all();
                after(b, t);
            }
        }
    } else {
        const float* lg = (const float*)st.get("logits").data;
        for (int t = 0; t < T; t++) {
            e.step++, e.pos = t;
            all([&](Card& k) { e.launch_begin(k); });
            for (int b = 0; b < nb; b++) {
                all([&](Card& k) { e.launch_block(k, b, cap); });
                e.sync_all();
                after(b, t);
            }
            all([&](Card& k) { e.launch_end(k); });
            e.sync_all();
            const float* q = lg + (size_t)t * VOCAB;
            top1 += (int)(e.out[t % OUTN] & ((1u << BAD_SHIFT) - 1)) == (int)(std::max_element(q, q + VOCAB) - q);
        }
        e.pos = T;
    }
    printf("%s, %s, GDP %s, FP8 activations %s, topk %d: relative L2 error over %d tokens\n", dump.c_str(), iso ? "every block from the dumped streams" : "free-running", e.cfg.gdp8 ? "INT8" : "bf16", e.cfg.fp8_act ? "on" : "off", e.cfg.topk, T);
    printf("%-9s %8s %8s %8s %8s %8s | %8s %8s | %8s %8s %8s | same experts, same index rows (of %d)\n", "block", "mixer", "shared", "routed", "ffn", "streams", "state", "conv", "K/V", "index k", "score", T);
    std::map<std::string, std::vector<double>> med;
    int rt = 0, rn = 0, sl = 0, sn = 0;
    for (int b = 0; b < nb; b++) {
        const Row& w = rows[b];
        const Block& k = e.blocks[b];
        printf("%02d %c%c     %8.1e %8.1e %8.1e %8.1e %8.1e | %8.1e %8.1e | %8.1e %8.1e %8.1e |", b, k.mqa ? '*' : 'M', k.ffn ? k.ffn : ' ', w.mix.rel(), w.shared.rel(), w.routed.rel(), w.ffn.rel(), w.streams.rel(), w.state.rel(), w.conv.rel(), w.kv.rel(), w.ik.rel(), w.score.rel());
        if (k.ffn == 'E') printf(" %d", w.route), rt += w.route, rn += T;
        if (k.mqa) printf(" %d", w.sel), sl += w.sel, sn += T;
        printf("\n");
        med[k.mqa ? "MQA mixer" : "GDP mixer"].push_back(w.mix.rel()), med["streams"].push_back(w.streams.rel());
        if (!k.mqa) med["GDP state"].push_back(w.state.rel());
        if (k.ffn == '-') med["dense"].push_back(w.ffn.rel());
        if (k.ffn == 'E') med[k.mqa ? "shared, MQA blocks" : "shared, M blocks"].push_back(w.shared.rel()), med[k.mqa ? "routed, MQA blocks" : "routed, M blocks"].push_back(w.routed.rel());
    }
    for (auto& x : med) { std::sort(x.second.begin(), x.second.end()); printf("%-20s median %.1e  max %.1e  (%zu blocks)\n", x.first.c_str(), x.second[x.second.size() / 2], x.second.back(), x.second.size()); }
    printf("same experts on %d of %d rows, same index rows on %d of %d\n", rt, rn, sl, sn);
    if (!iso) printf("argmax equal to the dump on %d of %d positions\n", top1, T);
}

bool Engine::check_select() {
    Impl& e = *m;
    const int cap = e.bucket(e.pos), n = e.pos;
    bool ok = true;
    if (cap <= e.cfg.topk) { printf("selection: every row is attended to\n"); return true; }
    if (topk_on(e.c[0])) for (int r = 0; r < e.cfg.seqs; r++) {
        std::vector<float> s;
        std::vector<int> a, id(n);
        topk_read(e.c, r, n, cap, s, a);
        std::iota(id.begin(), id.end(), 0);
        std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return s[x] > s[y]; });
        id.resize(std::min(n, e.cfg.topk));
        std::sort(id.begin(), id.end());
        const bool same = a == id;
        printf("selection, all cards, row %d: %zu of %d rows, %s\n", r, a.size(), n, same ? "equal to the host's" : "DIFFERENT from the host's");
        ok &= same;
    }
    else for (const Card& k : e.c) for (int r = 0; r < e.cfg.seqs; r++) {
        k.use();
        std::vector<float> s(n);
        const int K = std::min(n, e.cfg.topk);
        std::vector<int> a(K), id(n);
        CU(cudaMemcpy(s.data(), k.isc + (size_t)r * cap, n * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(a.data(), k.sel + (size_t)r * KSEL, K * 4, cudaMemcpyDeviceToHost));
        const float lo = *std::min_element(s.begin(), s.end()), hi = *std::max_element(s.begin(), s.end()), f = 16777215.f / (hi - lo);
        std::vector<unsigned> q(n);
        for (int i = 0; i < n; i++) id[i] = i, q[i] = std::min((unsigned)((s[i] - lo) * f), 0xffffffu);
        std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return q[x] > q[y]; });
        std::sort(id.begin(), id.begin() + K);
        const bool same = std::equal(a.begin(), a.end(), id.begin());
        printf("selection, card %d, row %d: %d of %d rows, %s\n", k.r, r, K, n, same ? "equal to the host's" : "DIFFERENT from the host's");
        ok &= same;
    }
    if (e.pf) ok &= e.pf->check_select(n);
    return ok;
}
