// Inkling engine: per-slot sampling and filtered rows. Lines 4796-4890 of src/inkling/ink.cu before the split.
// Holds: samp_row, filt_rows, samp_args, filt_thr, filt_tight, filt_pick.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after kv_pool.inc; not a standalone header.
    // [ink-srv-samp] per-slot sampling (1 / temperature, 0 = greedy; seed) and the per-row copy of a step: pinned HSAMP
    // = [MROW] 1 / T, [MROW] seeds, [4] a position; DSAMP the device copy (in the step's graph, like the row table)
    std::vector<float> sT;
    std::vector<unsigned> sS;
    // [ink-samp-dev] per-slot filter (sK = list size | FK_CERT, 0 = none; top_p; min_p) and its per-row copy after the
    // position words: [MROW] K, [MROW] top_p, [MROW] min_p
    std::vector<int> sK;
    std::vector<float> sTP, sMP;
    static constexpr int SAMP_N = 5 * MROW + 4;   // floats of HSAMP / DSAMP
    float *HSAMP = nullptr, *DSAMP = nullptr;
    float* sampT(float* b) const { return b; }
    unsigned* sampS(float* b) const { return (unsigned*)(b + MROW); }
    int* sampP(float* b) const { return (int*)(b + 2 * MROW); }
    int* sampK(float* b) const { return (int*)(b + 2 * MROW + 4); }
    float* sampTP(float* b) const { return b + 3 * MROW + 4; }
    float* sampMP(float* b) const { return b + 4 * MROW + 4; }
    void samp_row(int r, int sl) {
        HSAMP[r] = sT[sl];
        sampS(HSAMP)[r] = sS[sl];
        sampK(HSAMP)[r] = sT[sl] > 0.f ? sK[sl] : 0;
        sampTP(HSAMP)[r] = sTP[sl];
        sampMP(HSAMP)[r] = sMP[sl];
    }
    void samp_up() { CU(cudaMemcpyAsync(DSAMP, HSAMP, SAMP_N * 4, cudaMemcpyHostToDevice, st)); }
    // [ink-samp-dev] rows [0, k) of the staged step: any filtered row (the head launches its filter kernels)
    bool filt_rows(int k) const {
        if (!loR) return false;
        for (int r = 0; r < k; r++)
            if (HSAMP[r] > 0.f && (sampK(HSAMP)[r] & 0xff)) return true;
        return false;
    }
    float* loR = nullptr;
    unsigned *fcR = nullptr, *fhist = nullptr;
    unsigned long long *flist = nullptr, *FLOC = nullptr;
    double* ftail = nullptr;
    cudaEvent_t fev = nullptr;   // direct TP: this rank's list is ready
    // tests (review M3): INK_FFORCE=N: every filtered row at a position divisible by N goes to the host pick
    int filt_force = getenv("INK_FFORCE") ? atoi(getenv("INK_FFORCE")) : 0;
    void samp_args(HeadArgs& h, const int* rp) const {
        h.rT = sampT(DSAMP);
        h.rS = sampS(DSAMP);
        h.rP = rp;
        if (loR) {
            h.rK = sampK(DSAMP);
            h.rTP = sampTP(DSAMP);
            h.rMP = sampMP(DSAMP);
            h.lo = loR;
            h.fc = fcR;
            h.fhist = fhist;
            h.flist = flist;
            h.ftail = ftail;
        }
    }
    // [ink-samp-dev] the filter kernels of a head over nr rows: threshold passes (after the screen), then after the
    // rescore (and the TP argmax) the rank's top K, the exchange, the global pick into ARG
    void filt_thr(const HeadArgs& h, int nr) {
        k_fthr<0><<<dim3(48, nr), 256, 0, st>>>(h);
        k_fthr<1><<<dim3(48, nr), 256, 0, st>>>(h);
    }
    void filt_tight(const HeadArgs& h, int nr) {   // round A's list -> fc[1] = its K-th largest exact logit
        A_fsel a{};
        a.h = h;
        a.loc = FLOC;
        a.mode = 1;
        k_fsel<<<nr, 1024, 0, st>>>(a);
    }
    void filt_pick(const HeadArgs& h, int nr) {
        A_fsel a{};
        a.h = h;
        a.loc = FLOC;
        a.arg = ARG;
        a.idx = 2 * NAPP + 1;
        a.tp = tps ? 1 : 0;
        a.force = filt_force;
        if (tps) {
            a.t.n = sh.N;
            a.t.rank = sh.rank;
            a.t.push = tpc->push;
            a.t.step = tstep;
            a.t.rd = trw;
            a.t.ab = tpc->abort_d;
            if (tpc->push)
                for (int g = 0; g < sh.N; g++) a.t.src[g] = tpc->R[g]->trw;
        }
        k_fsel<<<nr, 1024, 0, st>>>(a);
        if (tps && !tpc->push) {
            CU(cudaEventRecord(fev, st));
            tpc->bar.wait();
            for (int g = 0; g < sh.N; g++) {
                if (g != sh.rank) CU(cudaStreamWaitEvent(st, tpc->R[g]->fev, 0));
                a.t.src[g] = tpc->R[g]->FLOC;
            }
        }
        k_fmerge<<<nr, 1024, 0, st>>>(a);
    }
