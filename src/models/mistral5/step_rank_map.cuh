// Which card a rank of the split runs on. Piece of engine.cu, test builds only (step_rank.cuh).
// Test builds (EXTRA=-DM5_TEST_MAP): M5_TEST_CARDS=0,1,2,0 puts rank 3 on card 0, beside rank 0, for a function test of a split over more cards than there are. Only without P2P (QE_P2P=0) and with part of
// the experts in host memory (--cold). A rank that shares a card gets a CUDA context of its own there: the card then takes turns between the two, so a kernel that polls for the other rank's words cannot keep
// its launch from starting (two ranks in one context hang: registry dsv4-nc4, qfn-tp4-3card-hang), and what a kernel keeps once per card (g_prep_tk, g_kvm) is kept once per rank. It says nothing about speed.
struct RankMap {
    int n = 0, dev[MAXCARDS]; CUcontext ctx[MAXCARDS] = {};
    RankMap() {
        for (int r = 0; r < MAXCARDS; r++) dev[r] = r;
        const char* s = getenv("M5_TEST_CARDS");           // test only, and only in builds with -DM5_TEST_MAP: the card of each rank (0,1,2,0): so many cards has the engine then
        if (!s) return;
        MCHECK(getenv("QE_P2P") && !atoi(getenv("QE_P2P")), "M5_TEST_CARDS needs QE_P2P=0: ranks on one card have no peer access to each other");
        for (bool more = true; more; s++) {
            char* e = nullptr;
            MCHECK(n < MAXCARDS, "M5_TEST_CARDS: at most %d cards, as 0,1,2,0", MAXCARDS);
            dev[n++] = (int)strtol(s, &e, 10);
            MCHECK(e != s && (*e == ',' || !*e), "M5_TEST_CARDS: a list of cards, as 0,1,2,0");
            more = *e, s = e;
        }
        for (int r = 0; r < n; r++) for (int q = 0; q < r && !ctx[r]; q++) if (dev[q] == dev[r]) {
            CUdevice d;
            CUcontext c = nullptr;
            MCHECK(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&d, dev[r]) == CUDA_SUCCESS && cuCtxCreate(&c, nullptr, 0, d) == CUDA_SUCCESS, "M5_TEST_CARDS: no second context on card %d", dev[r]);
            ctx[r] = c;
        }
        fprintf(stderr, "mistral5: TEST: ranks on cards");
        for (int r = 0; r < n; r++) fprintf(stderr, " %d%s", dev[r], ctx[r] ? " (context of its own)" : "");
        fprintf(stderr, "\n");
    }
};
static const RankMap& rank_map() { static const RankMap m; return m; }
int dev_of(int rank) { return rank_map().dev[rank]; }
cudaError_t use_rank(int rank) {
    const RankMap& m = rank_map();
    if (m.ctx[rank]) return cuCtxSetCurrent(m.ctx[rank]) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidDevice;
    return cudaSetDevice(m.dev[rank]);                     // (makes the card's primary context current)
}
