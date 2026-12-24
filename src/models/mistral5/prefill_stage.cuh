// Prompts on one card: a layer's routed experts that lie in host RAM are copied onto the card ahead of its products (the policy and the order of the streams: moe_stage.h, which the unit test
// replays without a card; this file gives it the streams). Piece of engine.cu, behind prefill.cuh; members of Engine::Impl::Prefill.
// The calls, all on the host thread that issues the chunk, in the order of the blocks:
//   stage_chunk(T)        a chunk of T tokens begins: nothing of it is issued yet
//   stage_before(r, k, b) right in front of the experts' launches of block b on card r (k.s is the stream they go to)
//   stage_after(r, k, b)  right behind the last launch of block b that reads the experts' weights (both pieces of w2)
//   stage_broke()         an error of the host ended the chunk; the placer is still held
// The map (Impl::xm, moe_place.h) is the host's; a place p of card r lies at xpr[r].base + p x xpb[r]. Copies go by device addresses on a stream of the policy's own (StageDev::s), the table
// words behind them on the same stream (Impl::tab_send). Slots: the free ones of the map (M5_XFREE at the start); every brought half is a copy and leaves with no write-back.
// One card only: with several cards the launches of a block are issued card by card, and the map is one for all. Off (M5_STAGE=0, the default until its checks are through): the base as it was,
// every half read where the table says, a half at home by the kernels through the link.
#ifdef M5_XTAB_ON
struct StageDev {
    Engine::Impl& e;
    Stage st;
    cudaStream_t s[NG] = {};
    std::vector<cudaEvent_t> ev; size_t at = 0;           // a ring: a wait takes the record that was issued last before it
    int least = STAGE_MIN; bool told = false;
    unsigned short* wb = nullptr; size_t wat = 0;         // pinned ring of WR table snapshots of a layer: one copy a layer instead of a 2-byte copy a word out of pageable memory (which may hold the host)
    static constexpr int WR = 64;                         // (two sends a block at most, and the host issues at most 8 blocks ahead)
    explicit StageDev(Engine::Impl& x) : e(x) {
        least = env_int("M5_STAGE_MIN", STAGE_MIN);       // prompts on one card: tokens of a chunk from which a layer's experts in host RAM are copied onto the card ahead of it (4096); shorter chunks read them where they lie
        st.top = env_int("M5_STAGE_TOP", STAGE_TOP);      // prompts on one card: of a layer's experts in the order of their use (moe_heat.h) only the first so many are copied ahead (448); the others are read where they lie if a chunk uses them
        int nl = 0;
        for (const Block& b : e.blocks) nl += b.ffn == 'E';
        st.init(&e.xm, std::min(nl, e.xlayers), NEXP, &HEAT[0][0], HEAT_LAYERS);
        for (int r = 0; r < NG; r++) {
            e.c[r].use();
            CU(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking));
        }
        MCHECK(e.blocks.back().ffn != 'E', "the staging needs a last block without routed experts: K waits for S behind the last MoE block of a chunk, and that block is always issued only if it is not the last");
        CU(cudaHostAlloc((void**)&wb, (size_t)WR * NEXP * 2 * sizeof(unsigned short), cudaHostAllocPortable));
        ev.resize(256);
        e.c[0].use();
        for (cudaEvent_t& v : ev) CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
    }
    ~StageDev() {
        if (st.copied) fprintf(stderr, "mistral5: prompts: %lld halves of routed experts were copied onto the card ahead of their layers, %lld left it again\n", st.copied, st.left);
        if (e.dead) return;                               // (after a stopped card nothing may wait or free)
        for (int r = 0; r < NG; r++) { e.c[r].use(); cudaStreamSynchronize(s[r]); cudaStreamDestroy(s[r]); }
        for (cudaEvent_t v : ev) cudaEventDestroy(v);
        cudaFreeHost(wb);
    }
    cudaEvent_t next() { return ev[at++ % ev.size()]; }
    // ---- what Stage asks of the streams (S = s[r], K = the card's own stream, on which the experts' launches go)
    void copies(const std::vector<XCopy>& v) {
        for (int r = 0; r < NG; r++) {
            e.c[r].use();
            const u64 pb = e.xpb[r];
            for (const XCopy& c : v) CU(cudaMemcpyAsync(e.xpr[r].base + (u64)c.to * pb, e.xpr[r].base + (u64)c.from * pb, pb, cudaMemcpyDeviceToDevice, s[r]));
        }
    }
    void words() {                                        // the layers whose words changed, each as one copy of its 1,024 words as the map has them now (only this thread changes the map while a chunk runs)
        const std::vector<int> v = e.xm.take_changed();
        std::vector<char> seen(e.xlayers, 0);
        for (int x : v) {
            const int l = x / (NEXP * 2);
            if (seen[l]) continue;
            seen[l] = 1;
            unsigned short* b = wb + (wat++ % WR) * (size_t)NEXP * 2;
            memcpy(b, &e.xm.at[(size_t)l * NEXP * 2], (size_t)NEXP * 2 * sizeof(unsigned short));
            for (int r = 0; r < NG; r++) { e.c[r].use(); CU(cudaMemcpyAsync(e.xtab[r] + (size_t)l * NEXP * 2, b, (size_t)NEXP * 2 * sizeof(unsigned short), cudaMemcpyHostToDevice, s[r])); }
        }
    }
    void k_waits_s() { for (int r = 0; r < NG; r++) { e.c[r].use(); const cudaEvent_t v = next(); CU(cudaEventRecord(v, s[r])); CU(cudaStreamWaitEvent(e.c[r].s, v, 0)); } }
    void s_waits_k() { for (int r = 0; r < NG; r++) { e.c[r].use(); const cudaEvent_t v = next(); CU(cudaEventRecord(v, e.c[r].s)); CU(cudaStreamWaitEvent(s[r], v, 0)); } }
};
static bool stage_wanted() { static const bool v = ng_pick(true, false, false, false) && XTAB && env_int("M5_STAGE", Engine::Impl::STAGE_DEF); return v; }   // 1: prompts on one card copy a layer's routed experts from host RAM onto the card ahead of its products (0: the kernels read them where they lie)
static StageDev& stage_dev(Engine::Impl& e, std::shared_ptr<void>& keep) {
    if (!keep) keep = std::shared_ptr<void>(new StageDev(e), [](void* q) { delete (StageDev*)q; });
    return *(StageDev*)keep.get();
}
#else
void Engine::Impl::Prefill::stage_chunk(int) {}
void Engine::Impl::Prefill::stage_before(int, Card&, int) {}
void Engine::Impl::Prefill::stage_after(int, Card&, int) {}
cudaError_t Engine::Impl::Prefill::stage_query(int) const { return cudaSuccess; }
void Engine::Impl::Prefill::stage_broke() {}
#endif
#ifdef M5_XTAB_ON
void Engine::Impl::Prefill::stage_chunk(int T) {
    if (!stage_wanted()) return;
    StageDev& d = stage_dev(e, stg);
    if (T >= d.least) e.placer_lend(env_int("M5_STAGE_SLOTS", 960));   // slots that the staging borrows from the exchange when a chunk of M5_STAGE_MIN tokens or more begins (960: what it was measured with; the placer is paused here: prefill.cuh Still)
    d.st.chunk(d, T, d.least, 0);
    if (d.st.on && !d.told) {
        d.told = true;
        fprintf(stderr, "mistral5: prompts: chunks from %d tokens copy the routed experts of a layer that lie in host RAM onto the card ahead of it: %zu free slots now (%.2f GiB; M5_XFREE), "
                "M5_STAGE=0: off, M5_STAGE_MIN\n", d.least, e.xm.free_slot.size() + d.st.in[0].size(), (double)(e.xm.free_slot.size() + d.st.in[0].size()) * e.xpb[0] / 1073741824.);
    }
    if (!d.st.on && !d.told && T >= d.least) {
        d.told = true;
        fprintf(stderr, "mistral5: prompts: no slot is free for the staging, so nothing is copied ahead of a long prompt's layers: it borrows slots from the exchange of experts (M5_SWAP, with homes kept: M5_XCOPY) or takes M5_XFREE=960\n");
    }
}
cudaError_t Engine::Impl::Prefill::stage_query(int r) const { return stg ? cudaStreamQuery(((const StageDev*)stg.get())->s[r]) : cudaSuccess; }
void Engine::Impl::Prefill::stage_broke() {               // nothing is thrown from here: an error is on its way already
    if (!stg || e.dead) return;
    try { sync(); StageDev& d = *(StageDev*)stg.get(); d.st.broke(d); sync(); }
    catch (...) { e.dead = false; }                       // a card has stopped: the caller's sync finds it again and says so (prefill)
}
static int stage_layer(const Engine::Impl& e, const Card& k, int r, int b) { return (int)((k.L[b].xt - e.xtab[r]) / (NEXP * 2)); }
void Engine::Impl::Prefill::stage_before(int r, Card& k, int b) {
    if (!stage_wanted() || r) return;
    StageDev& d = stage_dev(e, stg);
    const int l = stage_layer(e, k, r, b);
    if (l < d.st.layers) d.st.before(d, l, l + 1 < d.st.layers ? l + 1 : -1);
}
void Engine::Impl::Prefill::stage_after(int r, Card& k, int b) {
    if (!stage_wanted() || r) return;
    StageDev& d = stage_dev(e, stg);
    const int l = stage_layer(e, k, r, b);
    if (l < d.st.layers) d.st.after(d, l, l + 1 < d.st.layers ? l + 1 : -1);
}
#endif
