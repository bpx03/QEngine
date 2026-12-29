// The launches of a prompt's kernels that depend on the number of cards (PfRun, prefill_run.cuh). Piece of engine_cards.cuh.
struct CardsRun final : PfRun {
    void gemm_cards(int id, Card& k, const PfG& p, cudaStream_t s) override {
        PfGemms::each([&](auto i) {
            constexpr int I = decltype(i)::value;
            if (id == I) gemm<NG, (I & 15), (I >> 4 & 15), (I >> 8 != 0)>(k, p, s);
        });
    }
    void wo_shape(int i, Card& k, const PfG& p) override {
        [&]<size_t... I>(std::index_sequence<I...>) { ((void)((int)I == i && (gemm_as<NG, I8S, P_RAW, false, PF_I8W[I].wb, PF_I8W[I].n>(k, p, nullptr), true)), ...); }(std::make_index_sequence<std::size(PF_I8W)>());
    }
    void exp8(bool w2, Card& k, const PfG& p) override { if (w2) gemm8<NG, F4C, P_RAW>(k, p); else gemm8<NG, F4, P_EXP>(k, p); }
    void own(const PfOwnP& p, const StrP* st, int m, cudaStream_t s) override { if (st) k_pf_own_st<NG><<<m, 384, 0, s>>>(p, *st); else k_pf_own<NG><<<m, 384, 0, s>>>(p); }
    void lat(const PfLatP& p, unsigned blocks, cudaStream_t s) override { k_pf_lat<NG><<<blocks, 256, 0, s>>>(p); }
    void lat_own(const PfLatO& p, unsigned blocks, cudaStream_t s) override { k_pf_lat_own<NG><<<blocks, 256, 0, s>>>(p); }
    void route(const PfRouteP& p, unsigned blocks, cudaStream_t s) override { k_pf_route<NG><<<blocks, 256, 0, s>>>(p); }
    void sum10(const bf16* o, const int* inv, int T, float* y, int t0, int t1, unsigned blocks, cudaStream_t s) override { k_pf_sum10<NG><<<blocks, 256, 0, s>>>(o, inv, T, y, t0, t1); }
    void sum10(const float* o, const int* inv, int T, float* y, int t0, int t1, unsigned blocks, cudaStream_t s) override { k_pf_sum10<NG><<<blocks, 256, 0, s>>>(o, inv, T, y, t0, t1); }
    void prep_ready(int r) override { smem(r, (const void*)k_pf_prep<NG>, PF_PREP_SMEM); }
    void prep(const PfGdpP& p, u64 tag, int blocks, cudaStream_t s) override { k_pf_prep<NG><<<blocks, PREP_T, PF_PREP_SMEM, s>>>(p, tag); }
    void scan(const PfGdpP& p, cudaStream_t s) override { constexpr int VS = 16; k_pf_scan<NG, VS><<<GHC * 64 / VS, 320, 0, s>>>(p); }
    void hist(const float* y, int T, int pos, float* hist, cudaStream_t s) override { k_pf_hist<NG><<<grid(3 * NCONV, 256), 256, 0, s>>>(y, T, pos, hist); }
    void gate(const float* o, const float* y, const bf16* onw, int T, bf16* x, unsigned* bad, unsigned where, cudaStream_t s) override { k_pf_gate<NG><<<T, GHC / 2 * 32, 0, s>>>(o, y, onw, T, x, bad, where); }
    void mtp_in(const bf16* emb, const int* ids, const bf16* h, const bf16* ne, const bf16* nh, int c0, int fq, bf16* out, int T, cudaStream_t s) override { k_pf_mtp_in<NG><<<T, 384, 0, s>>>(emb, ids, h, ne, nh, c0, fq, out); }
    // by the form of the card's K/V cache: of its rows (kv_form.h), SP of kernels/kv_place.cuh
    template <class F> static void by_cache(const Card& k, const F& f) {
        using none = std::integral_constant<int, 0>;
        if (k.split) split_pick(k, f); else kv_pick(k, [&](auto form) { f(form, none{}); });
        ok();
    }
    void put(Card& k, const PfKvP& p, const PfPieces& s, int T) override { by_cache(k, [&](auto form, auto spl) { k_pf_kv<NG, decltype(form)::value, decltype(spl)::value><<<T, 160, 0, k.s>>>(p, s.of<NG>()); }); }
    void expand(Card& k, int n0, int n, __half* K, __half* V, __half* I, int part, const PfPieces& s, int step, unsigned blocks) override {
        by_cache(k, [&](auto form, auto spl) { k_pf_kvx<NG, decltype(form)::value, decltype(spl)::value><<<blocks, 256, 0, k.s>>>(n0, n, K, V, I, part, s.of<NG>(), step); });
    }
    void lists(Card& k, const PfListP& p, unsigned blocks) override {
        by_cache(k, [&](auto form, auto spl) {
            constexpr int W = decltype(form)::value;
            constexpr int P = decltype(spl)::value;
            if (p.mask) k_pf_lists<NG, W, P><<<blocks, 256, 0, k.s>>>(p); else k_pf_merge<NG, W, P><<<blocks, 256, 0, k.s>>>(p);
        });
    }
    void rest(Card& k, const PfRestP& p, int blocks) override { by_cache(k, [&](auto, auto spl) { k_pf_rest<NG, decltype(spl)::value><<<blocks, 256, 0, k.s>>>(p); }); }
    void attn_s(const PfAttnS& p, int T, cudaStream_t s) override { k_pf_attn_s<NG><<<T, p.nh * 32, 0, s>>>(p); }
};
