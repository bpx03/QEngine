// Launches of a prompt's kernels: the shape of a GEMM's blocks, shared memory, SMs of a card. Piece of engine_base.cuh. The kernels that depend on the number of cards are compiled with the jobs of a step for
// each number (prefill_cards.cuh in engine_cards.cuh) and called through the virtual functions of PfRun; the others, C = 0, are compiled once, where Prefill launches them.
constexpr int NLN = 2;                                   // lanes of a full chunk: while the collective of one runs, the others compute
// Shapes of the bf16 GEMM blocks: warps of 16 rows, groups of 8 tokens, and what a step of 64 columns costs in us: l for a block however empty its SM is,
// w of the SM's time per block (fitted to 240 launches of 150 to 4,096 tokens, bench/results/mistral5/kbench/g16.cu; of 30 cases 29 get their best shape).
// Every shape gives the same bits. One shape for all (16 x 16) left the last wave of blocks mostly empty: 24 of 64 ms of a 600-token chunk
struct PfShape { int wb, n; float l, w; };
// fitted to the choice, not to the time; PF_JOINW: shared w2 with latent up
constexpr PfShape PF_FP8W[] = {{8, 12, 1.5f, 1.25f}, {8, 8, 1.15f, .95f}, {4, 8, .7f, .5f}, {4, 4, .3f, .3f}}, PF_JOINW[] = {{8, 16, 4.8f, .5f}, {8, 12, 5.3f, .35f}, {4, 8, .1f, .7f}, {4, 4, 1.f, .45f}},
                  PF_BFW[] = {{8, 8, 1.4f, 1.f}, {4, 8, 1.f, .65f}, {4, 4, .8f, .6f}}, PF_I8W[] = {{16, 16, 3.6f, 3.8f}, {8, 8, 2.f, .74f}, {4, 8, 1.7f, .44f}, {4, 4, 1.6f, .27f}};   // PF_I8W: the owner's wo, from 1,408 and 201 tokens
// The forms of the GEMM that depend on the number of cards, by format, epilogue and JOIN: k_pf_gemm is compiled for these in every engine_cardsN.cu
constexpr int pf_id(int F, int EP, bool JOIN) { return F | EP << 4 | JOIN << 8; }
template <int... I> struct PfIds {
    static constexpr bool has(int id) { return ((id == I) || ...); }
    template <class G> static void each(const G& g) { (g(std::integral_constant<int, I>{}), ...); }
};
using PfGemms = PfIds<pf_id(I8S, P_RAW, false), pf_id(F4, P_EXP, false), pf_id(F4C, P_RAW, false), pf_id(BR, P_RD, false), pf_id(BR, P_ADD, false), pf_id(BR, P_ADD16, false),
                      pf_id(F8, P_ADD, false), pf_id(F8, P_ADD16, false), pf_id(F8, P_RAW, true), pf_id(F8, P_RAW16, true)>;
struct UnitLists { int* jl = nullptr; int T[NLN] = {}, next = 0; };   // unit lists of launches with units of two sizes (listed), the lane lengths they were made for (0: none), the one to replace next
struct PfRun {
    UnitLists ul[MAXCARDS];
    bool units = false;                                  // the chunk at work may take them (Prefill::gemm)
    virtual ~PfRun() = default;
    static void ok() { CU(cudaGetLastError()); }
    static unsigned grid(u64 n, int per) { return (unsigned)((n + per - 1) / per); }
    std::set<const void*> big[MAXCARDS];
    void smem(int r, const void* f, int bytes) {         // more than 48 KB of shared memory has to be asked for, once per kernel and card
        if (big[r].insert(f).second) CU(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    int nsm[MAXCARDS] = {};
    int sms(int r) { if (!nsm[r]) CU(cudaDeviceGetAttribute(&nsm[r], cudaDevAttrMultiProcessorCount, dev_of(r))); return nsm[r]; }   // SMs of a card

    template <int C, int F, int EP, bool JOIN> void gemm(Card& k, PfG p, cudaStream_t st) {
        if constexpr (F == F8 && JOIN) { if (!listed<C, F, EP>(k, p, st)) shaped_as<C, F, EP, JOIN, PF_JOINW>(k, p, st, std::make_index_sequence<std::size(PF_JOINW)>()); }
        else if constexpr (F == F8) shaped_as<C, F, EP, JOIN, PF_FP8W>(k, p, st, std::make_index_sequence<std::size(PF_FP8W)>());
        else if constexpr (F == BR) shaped_as<C, F, EP, JOIN, PF_BFW>(k, p, st, std::make_index_sequence<std::size(PF_BFW)>());
        else if constexpr (F == I8S) shaped_as<C, F, EP, JOIN, PF_I8W>(k, p, st, std::make_index_sequence<std::size(PF_I8W)>());
        else gemm_as<C, F, EP, JOIN, 16, 16>(k, p, st);
    }
    // The owner's shared w2 + latent up for a lane's third of 1,281 to 1,408 tokens, i.e. in every full chunk: 11 equal units of 128 tokens are 264 blocks, 18 more than three an SM, and the launch
    // ends with the SMs that got four. Seven units of 128 and then units of 96, the large ones first: 8 % shorter in the engine, same bits; a fresh prompt of 8,014 tokens
    // 322.7 -> 321.5 ms, a full chunk behind 20,000 tokens level
    static constexpr int UL_BIG = 7, UL_SMALL = 96, UL_FROM = 1281, UL_TO = 1408;
    template <int C, int F, int EP> bool listed(Card& k, PfG p, cudaStream_t st) {
        if (!units || p.ul || p.T < UL_FROM || p.T > UL_TO || sms(k.r) != 82) return false;   // (264 blocks are 18 too many for 82 SMs; other cards: shaped_as counts)
        static_assert(pf_units(UL_TO, UL_BIG, 128, UL_SMALL) <= PF_UL_MOST);
        UnitLists& q = ul[k.r];
        int i = 0;                                       // a list a length: the lanes of a chunk differ, and a list made again at every lane costs a launch each time (E1: the gain was gone)
        while (i < NLN && q.T[i] != p.T) i++;
        constexpr int LW = 3 * PF_UL_MOST + 1;           // words of a list, the last one its length
        if (i == NLN) {
            i = q.next, q.next = (i + 1) % NLN, q.T[i] = 0;
            k_pf_units<><<<1, 1, 0, st ? st : k.s>>>(q.jl + i * LW, q.jl + i * LW + LW - 1, p.T, UL_BIG, 128, UL_SMALL);
            ok();
            q.T[i] = p.T;                              // not before: a launch that failed (no room for its code) would leave the next chunk of this length an old list, and wrong sums without an error
        }
        p.ul = q.jl + i * LW, p.nu = p.ul + LW - 1, p.units = pf_units(p.T, UL_BIG, 128, UL_SMALL), p.utok = 128, p.estride = 0;
        gemm_as<C, F, EP, true, 8, 16>(k, p, st);           // all launches of a list and all that read it are on one stream: the compute stream
        return true;
    }
    // the shape whose launch should end first: full waves of the card, then a last one that is as deep as its fullest SM
    template <int C, int F, int EP, bool JOIN, const auto& S, size_t... I> void shaped_as(Card& k, const PfG& p, cudaStream_t st, std::index_sequence<I...>) {
        const int steps = (p.nb + 1) / 2 + (JOIN ? p.nb2 : 0);
        int best = 0; float least = 1e30f;
        ((void)[&] {
            const int per = fits<C, F, EP, JOIN, S[I].wb, S[I].n>(k.r), n = (int)(grid(p.rows, S[I].wb * 16) * grid(p.T, S[I].n * 8)), rest = n % (sms(k.r) * per);
            const float c = steps * (n / (sms(k.r) * per) * per * S[I].w + (rest ? std::max(S[I].l, (float)grid(rest, sms(k.r)) * S[I].w) : 0.f));
            if (c < least) least = c, best = (int)I;
        }(), ...);
        ((void)((int)I == best && (gemm_as<C, F, EP, JOIN, S[I].wb, S[I].n>(k, p, st), true)), ...);
    }
    // blocks of a shape an SM holds: by registers, threads and shared memory
    template <int C, int F, int EP, bool JOIN, int WB, int N> int fits(int r) {
        static int per = 0;
        if (!per) {
            cudaFuncAttributes a{};
            CU(cudaFuncGetAttributes(&a, k_pf_gemm<C, F, WB, EP, JOIN, N>));
            per = std::max(1, sm_blocks(a.numRegs, pf_smem(F, WB, N * 8), WB * 32));
        }
        return per;
    }
    template <int C, int F, int EP, bool JOIN, int WB, int N> void gemm_as(Card& k, PfG p, cudaStream_t st) {
        p.slabs = (int)grid(p.rows, WB * 16);
        if (!p.ul) p.units = (int)grid(p.T, N * 8), p.utok = N * 8;
        constexpr int sm = pf_smem(F, WB, N * 8);
        static_assert(sm <= 102400 && (!JOIN || F == F8));
        MCHECK(F != F8 || p.nb % 4 != 1, "a matrix of %d blocks of columns: the last turn of pf_weave_f8 takes two blocks and more", p.nb);
        smem(k.r, (const void*)k_pf_gemm<C, F, WB, EP, JOIN, N>, sm);
        k_pf_gemm<C, F, WB, EP, JOIN, N><<<p.units * p.slabs, WB * 32, sm, st ? st : k.s>>>(p);
        ok();
    }
    template <int C, int F, int EP> void gemm8(Card& k, PfG p) { if (p.utok == PF_TOK) gemm8_as<C, F, EP, PF_N>(k, p); else gemm8_as<C, F, EP, PF_N / 2>(k, p); }
    template <int C, int F, int EP, int N> void gemm8_as(Card& k, PfG p) {   // INT8 tensor cores, units only, of 8 N tokens; w1 (F4, P_EXP) or w2 (F4C, P_RAW)
        p.slabs = (int)grid(p.rows, 128);
        MCHECK(p.rows <= (EP == P_EXP ? SHAPE<C>.EXR : LAT) && (EP == P_EXP || p.nb <= SHAPE<C>.EXPC), "the experts of a prompt: %d rows, %d blocks of columns in one launch; the kernels hold for %d rows of an expert (one card runs them in pieces of that size)", p.rows, p.nb, SHAPE<C>.EXR);
        const auto go = [&](auto kern, int sm) { smem(k.r, (const void*)kern, sm); kern<<<p.units * p.slabs, 256, sm, k.s>>>(p); ok(); };
        if constexpr (EP == P_EXP) go(k_pf_exp1<C, N, LAT / 32, SHAPE<C>.EX8, N == PF_N ? 2 : 3>, Exp1S<N, LAT / 32>::END);
        else go(k_pf_exp2<C, N, SHAPE<C>.EXPC, SHAPE<C>.EX8, N == PF_N ? 2 : 3>, Exp2S<N, SHAPE<C>.EXPC>::END);
    }

    // ---- the kernels that depend on the number of cards. s: the stream; blocks as the caller counts them
    virtual void gemm_cards(int id, Card& k, const PfG& p, cudaStream_t s) = 0;      // id: pf_id, one of PfGemms; s: nullptr: the card's own
    virtual void wo_shape(int i, Card& k, const PfG& p) = 0;                         // the owner's wo in the i-th shape of PF_I8W (bench)
    virtual void exp8(bool w2, Card& k, const PfG& p) = 0;                           // INT8 experts
    virtual void own(const PfOwnP& p, const StrP* st, int m, cudaStream_t s) = 0;    // st: with steered rows among the m tokens
    virtual void lat(const PfLatP& p, unsigned blocks, cudaStream_t s) = 0;
    virtual void lat_own(const PfLatO& p, unsigned blocks, cudaStream_t s) = 0;
    virtual void route(const PfRouteP& p, unsigned blocks, cudaStream_t s) = 0;
    virtual void sum10(const bf16* o, const int* inv, int T, float* y, int t0, int t1, unsigned blocks, cudaStream_t s) = 0;
    virtual void sum10(const float* o, const int* inv, int T, float* y, int t0, int t1, unsigned blocks, cudaStream_t s) = 0;
    virtual void prep_ready(int r) = 0;                                              // the shared memory of prep on card r
    virtual void prep(const PfGdpP& p, u64 tag, int blocks, cudaStream_t s) = 0;
    virtual void scan(const PfGdpP& p, cudaStream_t s) = 0;
    virtual void hist(const float* y, int T, int pos, float* hist, cudaStream_t s) = 0;
    virtual void gate(const float* o, const float* y, const bf16* onw, int T, bf16* x, unsigned* bad, unsigned where, cudaStream_t s) = 0;
    virtual void mtp_in(const bf16* emb, const int* ids, const bf16* h, const bf16* ne, const bf16* nh, int c0, int fq, bf16* out, int T, cudaStream_t s) = 0;
    virtual void put(Card& k, const PfKvP& p, const PfPieces& s, int T) = 0;         // K/V and index rows of T tokens
    virtual void expand(Card& k, int n0, int n, __half* K, __half* V, __half* I, int part, const PfPieces& s, int step, unsigned blocks) = 0;
    virtual void lists(Card& k, const PfListP& p, unsigned blocks) = 0;
    virtual void rest(Card& k, const PfRestP& p, int blocks) = 0;
    virtual void attn_s(const PfAttnS& p, int T, cudaStream_t s) = 0;
};
