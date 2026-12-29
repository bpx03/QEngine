// Provoked faults, test only (m5_run --fault KIND): late events, NaN and Inf in the state, a card that stops. Nothing here runs
// unless asked for; the prefill offers one hook, Prefill::fault, called at the end of every stage. Piece of engine.cu.
__global__ void k_fault_trap() { __trap(); }
__global__ void k_fault_spin(int ms) { u64 a, b; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(a)); do asm volatile("mov.u64 %0, %globaltimer;" : "=l"(b)); while (b - a < ms * 1000000ull); }
__global__ void k_fault_copy(unsigned* d, const unsigned* s, u64 n) { for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) d[i] = s[i]; }
static void fault_nap(void* ms) { std::this_thread::sleep_for(std::chrono::milliseconds((long long)(intptr_t)ms)); }

// M5_TEST_CACHED=1 (K/V in host RAM): the rows of a conversation's pages that lie in the row caches, all layers and cards, against their host rows. Behind the cards' work, before the turn writes anything
void Engine::Impl::check_cached(const PageSet& p) {
    sync_all();
    long long n = 0, bad = 0;
    for (int r = 0; r < ng; r++) {
        Card& k = c[r];
        k.use();
        const u64 kb = k.kvb(), pr = k.pr();
        std::vector<const Layer*> v;
        for (const Layer& l : k.L) if (l.kc.map) v.push_back(&l);
        if (cfg.mtp) v.push_back(&mt[r].L[0]);
        for (const Layer* l : v) {
            std::vector<char> d(l->kc.P * kb);
            std::vector<unsigned long long> w(l->kc.P);
            std::vector<int> map(pr);
            CU(cudaMemcpy(d.data(), l->kc.d, d.size(), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(w.data(), l->kc.w, w.size() * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i < p.same; i++) {
                const u64 row0 = p.kv[i] * (k.kpb / kb);     // (the layers of a page lie one after the other)
                CU(cudaMemcpy(map.data(), l->kc.map + row0, pr * 4, cudaMemcpyDeviceToHost));
                for (u64 j = 0; j < pr; j++) if (const int s = map[j]; s != -1) n++, bad += s < 0 || (unsigned)w[s] != (unsigned)(row0 + j) || memcmp(d.data() + s * kb, l->kc.host + (row0 + j) * kb, kb);
            }
        }
    }
    fprintf(stderr, "mistral5: test: %lld rows of %d kept pages lie in the row caches, %lld of them not as in host memory\n", n, p.same, bad);
}

// kind  late   every stream of every card in turn lags at each of its stages, with more than SHARE_N tokens every card at single stages: the state after the prompt
//              and the head input of the last token must not change
//       nan    broken values in the state must end the sequence with an error, and the next sequence must be clean
//       stop   a kernel fault on the last card during the prefill; stall: that card hangs; dstall: all cards hang in front of a decode step (one
//              alone would leave the desktop card spinning). All must end in an error, not in a wait
//       graph  a graph that one card cannot make: an error, no empty entry, the steps so far go on, the next try makes it
//       chunk  an error of the host between two stages of a prompt chunk: nothing that was issued before it still runs when the call has ended, the engine goes on, the next prompt is right.
//              With QE_P2P=0 M5_XZC=2 also the stores that no card will read any more (Prefill::Out)
// late:N:I/K  only every K-th lag, from the I-th on: a long prompt takes some seconds a lag
// KIND:N  late: milliseconds of each delay (8: longer than the last block of all lanes at chunk 2,048); stop, stall: the stage
bool Engine::check_fault(const std::string& what, const std::vector<int>& ids) {
    const Shape& sh = m->sh; const int ng = m->ng;
    Impl& e = *m;
    const size_t colon = what.find(':');
    const std::string kind = what.substr(0, colon);
    const int arg = colon == std::string::npos ? 0 : atoi(what.c_str() + colon + 1);
    MCHECK(e.pf && e.cfg.seqs == 1 && ids.size() > 8, "one prompt and prefill buffers");
    Impl::Prefill& pf = *e.pf;
    const int n = (int)ids.size() - 1, nb = (int)e.blocks.size();
    int bad = 0, runs = 0;
    auto verdict = [&](const std::string& name, bool ok, const std::string& note) { runs++, bad += !ok; printf("  %-58s %s%s\n", name.c_str(), ok ? "ok" : "FAILED", note.empty() ? "" : (": " + note).c_str()); fflush(stdout); };

    if (kind == "late") {
        auto state = [&] {                               // hash of the recurrent state, conv history, K/V and index keys of all cards
            u64 h = 1469598103934665603ull;
            e.sync_all();
            std::vector<u64> v;
            auto add = [&](const void* p, u64 bytes) { v.resize(bytes / 8); CU(cudaMemcpy(v.data(), p, bytes / 8 * 8, cudaMemcpyDeviceToHost)); for (u64 x : v) h = (h ^ x) * 1099511628211ull, h ^= h >> 29; };
            auto addv = [&](const std::vector<char>& x) { for (size_t i = 0; i + 8 <= x.size(); i += 8) { u64 q; memcpy(&q, &x[i], 8), h = (h ^ q) * 1099511628211ull, h ^= h >> 29; } };
            for (Card& k : e.c) {
                k.use();
                for (int b = 0; b < nb; b++) {
                    const Layer& l = k.L[b];
                    if (e.blocks[b].mqa) addv(e.rows(k, l, 0, k.held(n), false)), addv(e.rows(k, l, 0, k.held(n) / 4 * 4, true));
                    else add(e.gdp_state(k, l, 0), sh.SBYTES), add(e.ring(k, l, 0), sh.RBYTES);
                }
            }
            return h;
        };
        // state after the prompt, then the head input of the last token (card 0) after one decode step
        auto result = [&] { const u64 h = state(); run(1); e.sync_all(); e.c[0].use(); std::vector<u64> v(H / 4); CU(cudaMemcpy(v.data(), e.c[0].x1, H * 2, cudaMemcpyDeviceToHost)); u64 g = 0; for (u64 x : v) g = (g ^ x) * 1099511628211ull, g ^= g >> 29; return std::array<u64, 2>{h, g}; };
        prefill_prompts({ids});
        const auto want = result();
        printf("prompt of %d tokens, chunk %d: state %016llx, head input %016llx\n", n, pf.chunk, want[0], want[1]);
        const bool shared = n > SHARE_N;                 // the cards share the selection: other lags than below
        int share = 0, shares = 1, lag = 0;
        if (const size_t at = what.find(':', colon + 1); colon != std::string::npos && at != std::string::npos) MCHECK(sscanf(what.c_str() + at, ":%d/%d", &share, &shares) == 2 && shares > 0 && share >= 0 && share < shares, "--fault late:N:I/K");
        auto same = [&](const std::string& name) {
            if (lag++ % shares != share) { pf.fault = nullptr; return; }
            std::string note;
            try {
                prefill_prompts({ids});
                const auto h = result();
                note = h[0] != want[0] ? "another state" : h[1] != want[1] ? "another head input" : "";
            } catch (const std::exception& x) { note = x.what(); if (e.dead) throw; }
            pf.fault = nullptr;
            verdict(name, note.empty(), note);
        };
        for (int i = 0; i < (shared ? 1 : 4); i++) same("plain run");
        const int MS = arg ? arg : 8;
        for (int s = 0; s < Impl::Prefill::NSTRM && !shared; s++) for (int r = 0; r < ng; r++) {
            if (!pf.stream(r, s)) continue;              // (nothing in host RAM: no stream for it)
            pf.fault = [&](int q, int strm, const char*) { if (q == r && strm == s) CU(cudaLaunchHostFunc(pf.stream(r, s), fault_nap, (void*)(intptr_t)MS)); };
            same("card " + std::to_string(r) + " late on the " + Impl::Prefill::stream_name(s));
        }
        // Above SHARE_N the selections of the peers come into the arena of a card. A lag of all stages hides an early one, as the stages write their
        // scratch after it; so a card stops between the write and the read of the scratch that lies in those bytes. Peer copies of all streams of a card
        // have been seen to run in the order of their issue, which no rule promises and which hides a missing event: here kernels pull
        if (shared && e.link.p2p) {                      // (without P2P a kernel cannot reach a peer; the staged copies run on streams of their own)
            pf.copy = [](cudaStream_t s, void* d, const void* p, u64 bytes) { k_fault_copy<<<64, 256, 0, s>>>((unsigned*)d, (const unsigned*)p, bytes / 4); CU(cudaGetLastError()); };
            same("kernels pull");
        }
        for (const char* at : {"GDP prep", "GDP scan", "MQA q k v", "MQA lists"}) for (int r = 0; r < ng && shared; r++) {
            pf.fault = [&](int q, int strm, const char* name) { if (q == r && !strm && !strcmp(name, at)) k_fault_spin<<<1, 1, 0, e.c[r].s>>>(4 * MS); };
            same("card " + std::to_string(r) + " late after " + at);
        }
        for (int r = 0; r < ng && shared && e.cfg.kv_split; r++) {   // the history's K/V rows are the last to arrive
            pf.fault = [&](int q, int strm, const char*) { if (q == r && strm == NLN + 1) CU(cudaLaunchHostFunc(pf.stream(r, strm), fault_nap, (void*)(intptr_t)(4 * MS))); };
            same("card " + std::to_string(r) + " late with the K/V rows of the history");
        }
        pf.copy = nullptr;
    } else if (kind == "nan") {
        const std::vector<int> p(ids.begin(), ids.begin() + std::min(n, 1025)), head(p.begin(), p.begin() + 512), rest(p.begin() + 512, p.end());
        MCHECK(p.size() > 600, "a prompt of at least 600 tokens");
        auto poke = [&](int r, void* at, auto v) { e.c[r].use(); CU(cudaMemcpy(at, &v, sizeof v, cudaMemcpyHostToDevice)); };
        auto clean = [&] { prefill_prompts({p}); run(8); std::vector<int> t; for (int i = 0; i < 8; i++) t.push_back(token(0, (int)p.size() - 1 + i)); return t; };
        const std::string last = "card " + std::to_string(ng - 1);
        auto expect = [&](const std::string& name, auto f) {
            std::string msg;
            try { f(); } catch (const std::exception& x) { msg = x.what(); }
            verdict(name, msg.find("NaN") != std::string::npos, msg.empty() ? "no error, the run went on" : msg);
        };
        const float nan = std::nanf(""), inf = INFINITY;
        const std::vector<int> want = clean();
        constexpr int q = 3;                             // the first MQA block; scale byte 195 decodes to infinity
        MCHECK(e.blocks[q].mqa && e.c[0].form == KV_FP8, "block %d is not MQA, or the cache is not FP8", q);
        auto vscale = [&] {                              // of the first row that the last card holds; Config::kv_ram: the host row, and its copy in the card's row cache if there is one
            Card& k = e.c[ng - 1];
            const Layer& L = k.L[q];
            if (!k.ram) { poke(ng - 1, L.kv + e.pages[0][0] * k.pb + 513, (unsigned char)195); return; }
            int s;
            k.use();
            CU(cudaDeviceSynchronize());
            const_cast<char*>(L.kv)[e.pages[0][0] * k.kpb + 513] = (char)195;
            CU(cudaMemcpy(&s, L.kc.map + e.pages[0][0] * k.pr(), 4, cudaMemcpyDeviceToHost));
            if (s >= 0) poke(ng - 1, L.kc.d + (u64)s * k.kvb() + 513, (unsigned char)195);
        };
        expect("prefill, NaN in the GDP state of block 5, " + last, [&] { reset({p}); poke(ng - 1, e.gdp_state(e.c[ng - 1], e.c[ng - 1].L[5], 0) + 777, nan); prefill(0, p, 0); });
        expect("prefill, Inf in the GDP state of block 0, card 0", [&] { reset({p}); poke(0, e.gdp_state(e.c[0], e.c[0].L[0], 0) + 9000, inf); prefill(0, p, 0); });
        expect("prefill, NaN in the conv history of block 8, card 0", [&] { reset({p}); prefill(0, head, 0); for (int i = 0; i < HRING; i++) poke(0, e.ring(e.c[0], e.c[0].L[8], 0) + i * sh.NCONV + 1100, nan); prefill(0, rest, 512); });
        expect("prefill, Inf as a V scale of block 3, " + last, [&] { reset({p}); prefill(0, head, 0); vscale(); prefill(0, rest, 512); });
        // in front of the GEMM that leaves a finished partial sum: bytes 0xff in its inputs, the latents or the sums of squares of 4 tokens
        auto partial = [&](int r, bool sq) { pf.fault = [&, r, sq](int q, int strm, const char* at) { if (q == r && !strm && !strcmp(at, "idle: latents")) CU(cudaMemsetAsync(sq ? (void*)pf.c[r].ss[pf.ownf ? r : 1] : (void*)pf.c[r].lx, 255, sq ? 16 : 4 * sh.LATR * 2, e.c[r].s)); }; try { prefill_prompts({p}); } catch (...) { pf.fault = nullptr; throw; } pf.fault = nullptr; };
        expect("prefill, NaN in a partial sum (latents), card " + std::to_string(std::min(1, ng - 1)), [&] { partial(std::min(1, ng - 1), false); });
        expect("prefill, NaN in a partial sum (sum of squares), " + last, [&] { partial(ng - 1, true); });
        expect("decode, NaN in the GDP state of block 5, " + last, [&] { prefill_prompts({p}); run(3); poke(ng - 1, e.gdp_state(e.c[ng - 1], e.c[ng - 1].L[5], 0) + 777, nan); run(8); });
        expect("decode, NaN in the GDP state of the last block, card 0", [&] { prefill_prompts({p}); poke(0, e.gdp_state(e.c[0], e.c[0].L[nb - 1], 0) + 5, nan); run(1); });
        expect("decode, NaN in the conv history of block 8, card 0", [&] { prefill_prompts({p}); for (int i = 0; i < HRING; i++) poke(0, e.ring(e.c[0], e.c[0].L[8], 0) + i * sh.NCONV + 1100, nan); run(8); });
        expect("decode, Inf as a V scale of block 3, " + last, [&] { prefill_prompts({p}); vscale(); run(8); });
        verdict("the next sequence is clean", clean() == want, "");
    } else if (kind == "stop" || kind == "stall" || kind == "dstall") {
        int at = 0;
        const int stage = arg ? arg : 60;
        // (in the very first prompt: every kernel is on the cards before it, preload_kernels)
        pf.fault = [&](int r, int strm, const char*) {
            if (r != ng - 1 || strm || ++at != stage) return;
            if (kind == "stop") k_fault_trap<<<1, 1, 0, e.c[ng - 1].s>>>();
            else CU(cudaLaunchHostFunc(e.c[ng - 1].s, fault_nap, (void*)(intptr_t)3600000));
        };
        std::string msg;
        const bool decode = kind == "dstall";
        if (decode) {
            pf.fault = nullptr;
            prefill_prompts({ids});
            for (Card& k : e.c) { k.use(); CU(cudaLaunchHostFunc(k.s, fault_nap, (void*)(intptr_t)3600000)); }
        }
        const double t0 = now_s();
        try { if (decode) run(8); else prefill_prompts({ids}); } catch (const std::exception& x) { msg = x.what(); }
        pf.fault = nullptr;
        printf("  %.1f s until the error\n", now_s() - t0);
        const std::string last = "card " + std::to_string(ng - 1);
        verdict(kind == "stop" ? "kernel fault on " + last : decode ? "all cards hang" : last + " hangs", msg.find(kind == "stop" ? last + " stopped" : decode ? "no token" : "finished nothing") != std::string::npos, msg);
        msg.clear();
        try { reset({ids}); } catch (const std::exception& x) { msg = x.what(); }
        verdict("the engine refuses further work", !msg.empty(), msg);
    } else if (kind == "graph") {
        const int b = e.buckets[0], gen = 8;
        auto text = [&] { prefill_prompts({ids}); run(gen); std::vector<int> t; for (int i = 0; i < gen; i++) t.push_back(token(0, n + i)); return t; };
        const std::vector<int> want = text();
        const std::array<int, 3> key{1, b, 4};               // the one-row step under another name: nobody has it
        for (int r = 0; r < ng; r++) {
            const int at = e.pos;
            std::string msg;
            graph_fault = r;
            try { e.capture(1, b, false, false, true); } catch (const std::exception& x) { msg = x.what(); }
            bool none = !made(e.c, key) && !e.c[r].graph.count(key) && e.pos == at;
            for (Card& k : e.c) for (auto& g : k.graph) none &= g.second != nullptr;
            verdict("card " + std::to_string(r) + " cannot make a graph", msg.find("cannot make the graph") != std::string::npos && none && !e.dead, msg);
            verdict("the steps go on", text() == want, "");
            e.capture(1, b, false, false, true);
            verdict("the next try makes it", made(e.c, key), "");
            for (Card& k : e.c) { k.use(); CU(cudaGraphExecDestroy(k.graph.at(key))); k.graph.erase(key); }
        }
    } else if (kind == "chunk") {
        auto text = [&] { prefill_prompts({ids}); run(8); std::vector<int> t; for (int i = 0; i < 8; i++) t.push_back(token(0, n + i)); return t; };
        const std::vector<int> want = text();
        for (int r = 0; r < ng; r++) for (int stage : {5, 60, 200}) {
            int at = 0, late = 0, busy = 0;
            pf.fault = [&](int q, int, const char*) {
                if (q != r || ++at != stage) return;
                for (auto& v : pf.outs) for (auto& o : v) if (o.s) { CU(cudaLaunchHostFunc(o.s, fault_nap, (void*)(intptr_t)100)); late++; }   // stores are still on their way when the error comes
                throw std::runtime_error("test: an error inside a chunk");
            };
            std::string msg;
            try { prefill_prompts({ids}); } catch (const std::exception& x) { msg = x.what(); }
            pf.fault = nullptr;
            for (auto& v : pf.outs) for (auto& o : v) busy += o.s && cudaStreamQuery(o.s) == cudaErrorNotReady;
            int rest = 0;                                  // the other streams of the chunk
            for (Card& k : e.c) { k.use(); for (int s = 0; s < Impl::Prefill::NSTRM; s++) if (cudaStream_t x = pf.stream(k.r, s)) rest += cudaStreamQuery(x) == cudaErrorNotReady; rest += pf.stage_query(k.r) == cudaErrorNotReady; }   // (the last: one card, experts copied ahead)
            const std::string name = "an error on card " + std::to_string(r) + " at stage " + std::to_string(stage);
            verdict(name + ": nothing runs on", msg.find("inside a chunk") != std::string::npos && !busy && !rest && !e.dead && (late || pf.zc < 2), std::to_string(busy) + " of " + std::to_string(late) + " streams of stores busy after it, " + std::to_string(rest) + " others");
            verdict(name + ": the next prompt", text() == want, "");
        }
    } else fail(__FILE__, __LINE__, "--fault late, nan, stop, stall, dstall, graph or chunk");
    printf("fault %s: %d of %d ok\n", kind.c_str(), runs - bad, runs);
    return !bad && runs;
}
