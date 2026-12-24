// Test only (`--taps`): greedy or sampled decode with the streams after five blocks and the expert ids written out, the
// inputs of the offline drafter tests (tools/mistral5/m5_draft.py). Piece of engine.cu. One step at a time, host-side sampler.
struct Engine::Impl::Taps {
    static constexpr int N = 5, at[N] = {0, 10, 19, 29, 39};
    float* R = nullptr;                // card 0: [N][RREC]
    int* ids = nullptr;                // card 0: [blocks][TOPK]
    float* logits[NG] = {};            // pinned, the rows of each card's part of the head
};
// exact bf16 logits of all rows, without the common norm factor
template <int = 0> __global__ void k_tap_logits(const char* head, const bf16* x, float* out, int rows) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float s = dot_bf(head + (size_t)r * H * 2, x, lane);
    if (lane == 0) out[r] = s;
}
void Engine::Impl::tap_init() {
    MCHECK(cfg.seqs == 1, "--taps runs one row");
    taps.reset(new Taps);
    c[0].use();
    taps->R = c[0].mal<float>((u64)Taps::N * RREC, true), taps->ids = c[0].mal<int>(blocks.size() * TOPK, true);
    for (int r = 0; r < NG; r++) CU(cudaHostAlloc((void**)&taps->logits[r], (size_t)VR[r] * 4, cudaHostAllocPortable | cudaHostAllocMapped));
}
void Engine::Impl::tap_block(Card& k, int b) {   // captured after the launches of block b
    if (k.r) return;
    if (blocks[b].ffn == 'E') CU(cudaMemcpyAsync(taps->ids + b * TOPK, k.ids, TOPK * 4, cudaMemcpyDeviceToDevice, k.s));
    for (int i = 0; i < Taps::N; i++) if (Taps::at[i] == b) CU(cudaMemcpyAsync(taps->R + (size_t)i * RREC, k.R, (size_t)RREC * 4, cudaMemcpyDeviceToDevice, k.s));
}

// jobs: lines "NAME IDS_FILE GEN TEMPERATURE MIN_P SEED" (temperature 0: greedy). Writes to dir: NAME.tok (int32, prompt and
// new tokens), NAME.R (fp32 [steps][5][3][H], the streams after the blocks Taps::at), NAME.ids (int32 [steps][blocks][10]).
void Engine::dump_taps(const std::string& jobs, const std::string& dir) {
    Impl& e = *m;
    MCHECK(e.taps, "the engine was built without taps");
    std::ifstream f(jobs);
    MCHECK(f.good(), "cannot open %s", jobs.c_str());
    for (std::string line; std::getline(f, line);) {
        std::istringstream is(line);
        std::string name, path;
        int gen = 0; double T = 0, min_p = 0; unsigned seed = 0;
        if (!(is >> name >> path >> gen >> T >> min_p >> seed)) continue;
        std::ifstream pf(path);
        std::vector<int> tok;
        for (int x; pf >> x;) tok.push_back(x);
        MCHECK(!tok.empty() && (int)tok.size() + gen <= e.cfg.ctx, "%s: %zu tokens + %d, context %d", path.c_str(), tok.size(), gen, e.cfg.ctx);
        std::ofstream fr(dir + "/" + name + ".R", std::ios::binary), fi(dir + "/" + name + ".ids", std::ios::binary);
        std::mt19937_64 rng(seed);
        const size_t np = tok.size();
        reset({tok});
        std::vector<float> R((size_t)Impl::Taps::N * RREC), out((size_t)Impl::Taps::N * 3 * H);
        std::vector<int> ids(e.blocks.size() * TOPK);
        std::vector<double> p(VOCAB);
        for (size_t t = 0; t < np + gen - 1; t++) {
            run(1);
            e.c[0].use();
            CU(cudaMemcpy(R.data(), e.taps->R, R.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(ids.data(), e.taps->ids, ids.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ids.size(); i++) if (e.blocks[i / TOPK].ffn == 'E') ids[i] = e.ck_id((int)(i / TOPK), ids[i]);   // checkpoint ids, not places (m5_heat.py reads them)
            for (int a = 0; a < Impl::Taps::N; a++) for (int s = 0; s < 3; s++) for (int i = 0; i < H; i++) out[((size_t)a * 3 + s) * H + i] = R[(size_t)a * RREC + 16 * (i / ARV) + 5 * s + i % ARV];
            fr.write((const char*)out.data(), out.size() * 4), fi.write((const char*)ids.data(), ids.size() * 4);
            if (t + 1 < np) continue;
            int next = token(0, (int)t);
            if (T > 0) {
                for (Card& k : e.c) { k.use(); k_tap_logits<><<<(VR[k.r] + 3) / 4, 128, 0, k.s>>>(k.head.p, k.x1, e.taps->logits[k.r], VR[k.r]); }
                e.sync_all();
                double ss = 0, best = -1e30, sum = 0;
                const float* s = out.data() + (size_t)(Impl::Taps::N - 1) * 3 * H;
                for (int i = 0; i < H; i++) { double v = 0; for (int j = 0; j < 3; j++) v += (double)e.c[0].out.c[j] * s[j * H + i]; ss += v * v; }
                const double scale = 1 / std::sqrt(ss / H + 1e-5) / T;
                for (int r = 0, i = 0; r < NG; r++) for (int j = 0; j < VR[r]; j++, i++) p[i] = e.taps->logits[r][j] * scale, best = std::max(best, p[i]);
                for (double& x : p) { x = std::exp(x - best); if (x < min_p) x = 0; sum += x; }   // min_p: relative to the largest probability
                double u = std::uniform_real_distribution<double>(0, sum)(rng);
                for (int i = 0; i < VOCAB; i++) if (p[i] > 0) { next = i; if ((u -= p[i]) < 0) break; }
                for (Card& k : e.c) { k.use(); CU(cudaMemcpy(&k.ctl->tok[0], &next, 4, cudaMemcpyHostToDevice)); }
            }
            tok.push_back(next);
            if (next == 2) break;
        }
        std::ofstream(dir + "/" + name + ".tok", std::ios::binary).write((const char*)tok.data(), tok.size() * 4);
        printf("taps %s: prompt %zu, new %zu\n", name.c_str(), np, tok.size() - np);
        fflush(stdout);
    }
}
