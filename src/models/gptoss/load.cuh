// gpt-oss engine: card load. Lines 683-1015 of src/gptoss/gptoss.cu before the split.
// Holds: Enc12 / encode12 (12-bit repack), Impl::load_rank, K/V row sizing (kvq, ctx_row_bytes, ctx_fit), Impl::alloc_ctx.
// A piece of engine.cu, included there inside namespace gptoss after state.cuh; not a standalone header.
struct Enc12 {
    std::vector<uint8_t> bp, np;
    std::vector<float> sc;
    std::vector<int> pptr;
    std::vector<uint16_t> pcol, pval;
};
static void encode12(const uint16_t* w, int N, int K, Enc12& o) {
    o.bp.assign((size_t)N * K, 0);
    o.np.assign((size_t)N * K / 2, 0);
    o.sc.resize(N);
    o.pptr.assign(N + 1, 0);
    o.pcol.clear();
    o.pval.clear();
    for (int r = 0; r < N; r++) {
        const uint16_t* wr = w + (size_t)r * K;
        int base = 0;
        for (int i = 0; i < K; i++) base = std::max(base, (wr[i] >> 7) & 0xFF);
        o.sc[r] = std::ldexp(1.f, base - 127);
        uint8_t* b = o.bp.data() + (size_t)r * K;
        uint8_t* n = o.np.data() + (size_t)r * (K / 2);
        for (int i = 0; i < K; i++) {
            const int e = (wr[i] >> 7) & 0xFF, off = base - e;
            const uint8_t sg = (wr[i] >> 8) & 0x80;
            if (e == 0 || off >= 15) {
                b[i] = sg | (15 << 3);
                if (wr[i] & 0x7FFF) {   // a true zero needs no patch
                    o.pcol.push_back((uint16_t)i);
                    o.pval.push_back(wr[i]);
                }
            } else {
                b[i] = sg | (off << 3) | ((wr[i] & 0x7F) >> 4);
                n[i / 2] |= (wr[i] & 0xF) << (4 * (i & 1));
            }
        }
        o.pptr[r + 1] = (int)o.pcol.size();
    }
}
// ---------------------------------------------------------------- load
void Impl::load_rank(Rank& r) {
    const int c = r.rank;
    r.kv0 = plan.kv0[c];
    r.kvn = plan.kvn[c];
    r.nq = r.kvn * (NH / NKV);
    r.nrows = (r.nq + 2 * r.kvn) * HD;
    r.ncol = r.nq * HD;
    r.jb0 = plan.jb0[c];
    r.KB = plan.jbn[c];
    r.NR = 2 * r.KB * 32;
    r.v0 = plan.v0[c];
    r.vn = plan.vn[c];
    GCHECK(r.KB <= 45 && r.kvn >= 1, "plan");
    if (r.KB > 32) cfg.row_union = false;   // the union down kernel keeps the single-row sum order for one block per lane only
    CU(cudaMemGetInfo(&r.free_before, &r.total));
    CU(cudaStreamCreate(&r.st));
    CU(cudaStreamCreate(&r.st2));
    for (int l = 0; l < MAXLN; l++) {
        CU(cudaEventCreateWithFlags(&r.evP[l], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&r.evH[l], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&r.evS[l], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&r.evD[l], cudaEventDisableTiming));
    }
    CB(cublasCreate(&r.blas));
    if (cfg.pf_gemm >= 4) gemm4_attr();   // review r5 L4: nothing of form 4 runs under GPTOSS_PF_GEMM=3
    CB(cublasSetStream(r.blas, r.st));
    const size_t grs = mx_rs(NBLK), drs = mx_rs(r.KB);
    const size_t gun = (size_t)NE * r.NR * grs, dnn = (size_t)NE * H * drs;
    uint8_t* tmp = r.halloc<uint8_t>(std::max(gun, dnn));
    std::vector<uint16_t> small((size_t)std::max(NE * r.NR, H * r.ncol));
    auto bf = [&](const std::string& n, size_t elems) { return (const uint16_t*)files.get(n, "BF16", elems * 2).p; };
    for (int L = 0; L < NL; L++) {
        const std::string p = "model.layers." + std::to_string(L) + ".";
        LayerW& w = r.L[L];
        // attention: [q rows of this card's heads | k rows | v rows]
        const uint16_t* wq = bf(p + "self_attn.q_proj.weight", (size_t)NH * HD * H);
        const uint16_t* wk = bf(p + "self_attn.k_proj.weight", (size_t)NKV * HD * H);
        const uint16_t* wv = bf(p + "self_attn.v_proj.weight", (size_t)NKV * HD * H);
        w.wqkv = r.alloc<bf16>((size_t)r.nrows * H, "attention");
        CU(cudaMemcpy(w.wqkv, wq + (size_t)r.kv0 * 8 * HD * H, (size_t)r.ncol * H * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(w.wqkv + (size_t)r.ncol * H, wk + (size_t)r.kv0 * HD * H, (size_t)r.kvn * HD * H * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(w.wqkv + (size_t)(r.ncol + r.kvn * HD) * H, wv + (size_t)r.kv0 * HD * H, (size_t)r.kvn * HD * H * 2,
                      cudaMemcpyHostToDevice));
        const uint16_t* bq = bf(p + "self_attn.q_proj.bias", NH * HD);
        const uint16_t* bk = bf(p + "self_attn.k_proj.bias", NKV * HD);
        const uint16_t* bv = bf(p + "self_attn.v_proj.bias", NKV * HD);
        memcpy(small.data(), bq + r.kv0 * 8 * HD, r.ncol * 2);
        memcpy(small.data() + r.ncol, bk + r.kv0 * HD, r.kvn * HD * 2);
        memcpy(small.data() + r.ncol + r.kvn * HD, bv + r.kv0 * HD, r.kvn * HD * 2);
        w.bqkv = r.up<bf16>(small.data(), r.nrows, "small");
        const uint16_t* wo = bf(p + "self_attn.o_proj.weight", (size_t)H * NH * HD);
        for (int i = 0; i < H; i++) memcpy(small.data() + (size_t)i * r.ncol, wo + (size_t)i * NH * HD + r.kv0 * 8 * HD, r.ncol * 2);
        w.wo = r.up<bf16>(small.data(), (size_t)H * r.ncol, "attention");
        if (cfg.dense12) {
            Enc12 e;
            auto put = [&](const uint16_t* src, int N, int K, D12& d) {
                encode12(src, N, K, e);
                d.bp = r.up<uint8_t>(e.bp.data(), e.bp.size(), "attention12");
                d.np = r.up<uint8_t>(e.np.data(), e.np.size(), "attention12");
                d.sc = r.up<float>(e.sc.data(), N, "small");
                d.pptr = r.up<int>(e.pptr.data(), N + 1, "small");
                e.pcol.push_back(0);
                e.pval.push_back(0);
                d.pcol = r.up<uint16_t>(e.pcol.data(), e.pcol.size(), "small");
                d.pval = r.up<uint16_t>(e.pval.data(), e.pval.size(), "small");
            };
            std::vector<uint16_t> qkv((size_t)r.nrows * H);
            memcpy(qkv.data(), wq + (size_t)r.kv0 * 8 * HD * H, (size_t)r.ncol * H * 2);
            memcpy(qkv.data() + (size_t)r.ncol * H, wk + (size_t)r.kv0 * HD * H, (size_t)r.kvn * HD * H * 2);
            memcpy(qkv.data() + (size_t)(r.ncol + r.kvn * HD) * H, wv + (size_t)r.kv0 * HD * H, (size_t)r.kvn * HD * H * 2);
            put(qkv.data(), r.nrows, H, w.qkv12);
            put(small.data(), H, r.ncol, w.wo12);   // small still holds this card's o_proj columns
        }
        w.bo = r.up<bf16>(bf(p + "self_attn.o_proj.bias", H), H, "small");
        w.n1 = r.up<bf16>(bf(p + "input_layernorm.weight", H), H, "small");
        w.n2 = r.up<bf16>(bf(p + "post_attention_layernorm.weight", H), H, "small");
        const uint16_t* sk = bf(p + "self_attn.sinks", NH);
        float sf[NH];
        for (int i = 0; i < r.nq; i++) {
            const uint32_t u = (uint32_t)sk[r.kv0 * 8 + i] << 16;
            memcpy(sf + i, &u, 4);
        }
        w.sinks = r.up<float>(sf, r.nq, "small");
        w.wr = r.up<bf16>(bf(p + "mlp.router.weight", (size_t)NE * H), (size_t)NE * H, "router");
        w.br = r.up<bf16>(bf(p + "mlp.router.bias", NE), NE, "small");
        // experts: gate_up rows [2 j0, 2 j1) of every expert, down blocks [jb0, jb0 + KB) of every row
        const uint8_t* gc = files.get(p + "mlp.experts.gate_up_proj_blocks", "U8", (size_t)NE * 2 * H * NBLK * 16, {NE, 2 * H, NBLK, 16}).p;
        const uint8_t* gs = files.get(p + "mlp.experts.gate_up_proj_scales", "U8", (size_t)NE * 2 * H * NBLK).p;
        const uint8_t* dc = files.get(p + "mlp.experts.down_proj_blocks", "U8", (size_t)NE * H * NBLK * 16, {NE, H, NBLK, 16}).p;
        const uint8_t* ds = files.get(p + "mlp.experts.down_proj_scales", "U8", (size_t)NE * H * NBLK).p;
        const size_t r0 = (size_t)2 * r.jb0 * 32;
        // row records: codes, 4-bit scale offsets, the row's smallest scale (kernels/format.cuh, mx_rs)
        auto record = [&](uint8_t* rec, const uint8_t* codes, const uint8_t* sc, int KB) {
            memcpy(rec, codes, (size_t)KB * 16);
            uint8_t lo = 255, hi = 0;
            for (int b2 = 0; b2 < KB; b2++) {
                lo = std::min(lo, sc[b2]);
                hi = std::max(hi, sc[b2]);
            }
            GCHECK(hi - lo <= 15 && lo >= 1, "MXFP4 scale range %d in one row (layer %d): the 4-bit scale offsets cannot hold it", hi - lo, L);
            uint8_t* t = rec + (size_t)KB * 16;
            memset(t, 0, mx_rs(KB) - (size_t)KB * 16);
            for (int b2 = 0; b2 < KB; b2++) t[b2 >> 1] |= (uint8_t)((sc[b2] - lo) << ((b2 & 1) * 4));
            t[(KB + 1) >> 1] = lo;
        };
        for (int e = 0; e < NE; e++)
            for (int row = 0; row < r.NR; row++) {
                const size_t src = (size_t)e * 2 * H + r0 + row;
                record(tmp + ((size_t)e * r.NR + row) * grs, gc + src * 1440, gs + src * 90, NBLK);
            }
        w.guc = r.up<uint8_t>(tmp, gun, "experts");
        for (size_t er = 0; er < (size_t)NE * H; er++) record(tmp + er * drs, dc + (er * NBLK + r.jb0) * 16, ds + er * NBLK + r.jb0, r.KB);
        w.dnc = r.up<uint8_t>(tmp, dnn, "experts");
        const uint16_t* bg = bf(p + "mlp.experts.gate_up_proj_bias", (size_t)NE * 2 * H);
        for (int e = 0; e < NE; e++) memcpy(small.data() + (size_t)e * r.NR, bg + (size_t)e * 2 * H + r0, r.NR * 2);
        w.bgu = r.up<bf16>(small.data(), (size_t)NE * r.NR, "small");
        w.bdn = r.up<bf16>(bf(p + "mlp.experts.down_proj_bias", (size_t)NE * H), (size_t)NE * H, "small");
        if (cfg.verbose && c == 0 && (L % 6 == 5)) fprintf(stderr, "gptoss: loaded layers 0..%d\n", L);
    }
    r.hptr.pop_back();
    CU(cudaFreeHost(tmp));
    r.nf = r.up<bf16>(bf("model.norm.weight", H), H, "small");
    r.lm = r.up<bf16>(bf("lm_head.weight", (size_t)VOCAB * H) + (size_t)r.v0 * H, (size_t)r.vn * H, "lm_head");
    r.invf = r.up<float>(invf, 32, "small");
    // sequence state
    const size_t kvrow = (size_t)r.kvn * HD;
    // ring sets [slot][sliding layer][256 rows] (RING_ROWS rows per set)
    r.Kr = r.alloc<bf16>((size_t)cfg.slots * RING_ROWS * kvrow, "kv", true);
    r.Vr = r.alloc<bf16>((size_t)cfg.slots * RING_ROWS * kvrow, "kv", true);
    r.aux.ss = r.alloc<uint2>(8, "scratch", true);
    r.aux.ready = r.alloc<uint2>(8, "scratch", true);
    r.aux.lg = r.alloc<uint2>(NE, "scratch", true);
    r.ord = r.alloc<int>(4 * MAXR, "scratch", true);     // the step's slots by expert id (k_order)
    r.ident = r.alloc<int>(4 * MAXR, "scratch", true);   // 0, 1, 2, ..: the order of a one-row step
    {
        int id[4 * MAXR];
        for (int i = 0; i < 4 * MAXR; i++) id[i] = i;
        CU(cudaMemcpy(r.ident, id, sizeof id, cudaMemcpyHostToDevice));
    }
    r.jobs.nu = r.alloc<int>(1, "scratch", true);
    r.jobs.ue = r.alloc<int>(4 * MAXR, "scratch", true);
    r.jobs.ucnt = r.alloc<int>(4 * MAXR, "scratch", true);
    r.jobs.uslot = r.alloc<int>(4 * MAXR * MAXR, "scratch", true);
    if (cfg.lm2) {
        // screen plane of this card's lm_head rows (see k_lm_screen)
        const uint16_t* lw = bf("lm_head.weight", (size_t)VOCAB * H) + (size_t)r.v0 * H;
        std::vector<uint8_t> sc((size_t)r.vn * H);
        std::vector<float> sb((size_t)2 * r.vn);
        for (int row = 0; row < r.vn; row++) {
            const uint16_t* wr = lw + (size_t)row * H;
            int base = 0;
            for (int i = 0; i < H; i++) base = std::max(base, (wr[i] >> 7) & 0xFF);
            uint8_t* o = sc.data() + (size_t)row * H;
            int n15 = 0;
            for (int i = 0; i < H; i++) {
                const int e = (wr[i] >> 7) & 0xFF, off = base - e;
                const uint8_t sg = (wr[i] >> 8) & 0x80;
                const bool out = e == 0 || off >= 15;
                o[i] = out ? sg : (uint8_t)(sg | ((15 - off) << 3) | ((wr[i] & 0x7F) >> 4));
                if (out && (wr[i] & 0x7FFF)) n15++;
            }
            sb[2 * row] = std::ldexp(1.f, base - 127);
            // an out-of-range weight is below 2^(base - 14) (15+ exponents under the largest) or a subnormal (below 2^-126)
            sb[2 * row + 1] = (float)n15 * std::ldexp(1.f, std::max(base - 14, 1) - 127);
        }
        r.s8 = r.up<uint8_t>(sc.data(), sc.size(), "lm_head");
        r.s8base = r.up<float>(sb.data(), sb.size(), "small");
        r.xmax = r.alloc<float>(MAXR, "scratch");
        r.lmlo = r.alloc<float>((size_t)MAXR * r.vn, "scratch");
        r.lmhi = r.alloc<float>((size_t)MAXR * r.vn, "scratch");
        r.lomax = r.alloc<float>((size_t)MAXR * ((r.vn + 31) / 32), "scratch");
        r.thr = r.alloc<float>(MAXR, "scratch");
        r.lbv = r.alloc<float>((size_t)MAXR * ((r.vn + 31) / 32 + 8), "scratch");   // rounded up to whole blocks of 8 warps
        r.lbi = r.alloc<int>((size_t)MAXR * ((r.vn + 31) / 32 + 8), "scratch");   // rounded up to whole blocks of 8 warps
        if (p2p) r.tb.rd = r.alloc<uint2>(4 * MAXR, "scratch", true);
    }
    r.pos = r.alloc<int>(3 * MAXR + 4, "scratch", true);   // the step's row table (kernels.cuh); [0] = position of row 0
    r.step = r.alloc<unsigned>(1, "scratch", true);
    if (cfg.step0) CU(cudaMemcpy(r.step, &cfg.step0, 4, cudaMemcpyHostToDevice));   // [gptoss-rel2-tagwrap] (tests)
    if (p2p) r.ar.rd = r.alloc<uint4>((size_t)AR_SLOTS * ngpu * MAXR * ARW, "scratch", true);
    // Round 14: the row-indexed buffers (residual, partials, sums, normed rows) hold a chunk, TC rows; everything one
    // compute step uses holds one lane, T rows (lane_cap). The peers' partials are kept for the own rows only (one
    // region per lane; the pull form GPTOSS_PF_AR=pull copies whole partials and keeps full buffers).
    const size_t TC = std::max(cfg.chunk, MAXR);   // rows of a prefill chunk or of a decode step
    const size_t T = std::max(lane_cap, MAXR);     // rows of one lane
    const size_t TP = !cfg.pf_rs ? TC : std::max<size_t>(lanes_on() ? (size_t)nlanes(cfg.chunk) * pp_lane : 0, TC / ngpu + 2);   // a region per lane a chunk can have (review r14 L6)
    r.Hs = r.alloc<float>(TC * H, "scratch");
    r.part = r.alloc<float>(TC * H, "scratch");
    r.SUM = r.alloc<float>(TC * H, "scratch");
    r.rinv = r.alloc<float>(T * 8, "scratch");
    for (int k = 0; k + 1 < ngpu; k++) r.PP[k] = r.alloc<float>(TP * H, "scratch");
    r.XN = r.alloc<bf16>(TC * H, "scratch");
    r.AO = r.alloc<bf16>(T * r.ncol, "scratch");
    r.q = r.alloc<float>((size_t)MAXR * r.ncol, "scratch");
    r.apart = r.alloc<float>((size_t)MAXR * r.nq * NSPLIT * APW, "scratch");
    r.rlog = r.alloc<float>(T * NE, "scratch");
    r.ids = r.alloc<int>(T * 4, "scratch");
    r.rw = r.alloc<float>(T * 4, "scratch");
    r.act = r.alloc<bf16>((size_t)MAXR * 4 * r.NR / 2, "scratch");
    r.logits = r.alloc<float>((size_t)MAXR * r.vn, "scratch");
    r.res = r.alloc<float>(2 * MAXR, "scratch");
    r.Y = r.alloc<float>(T * r.nrows, "scratch");
    r.Qf = r.alloc<float>(T * r.ncol, "scratch");
    r.Qg = r.alloc<float>(T * 512, "scratch");
    r.Og = r.alloc<float>(T * 512, "scratch");
    const size_t TF = cfg.pf_fused ? 4 * T : T;   // fused: all sorted rows of a chunk at once
    // the fp32 gate_up sums (off-switch forms only since round 14) are dead once the activations are made, before the
    // down sums are written: one buffer for both (one card: the gate_up rows, 5,760, are the larger side; review r14 M2)
    r.O = r.alloc<float>(TF * std::max<size_t>(H, r.NR), "scratch");
    r.GU = r.O;
    if (cfg.pf_fused) {
        r.pexp = r.alloc<int>(T * 4, "scratch");
        r.pinv = r.alloc<int>(T * 4, "scratch");
        r.punits = r.alloc<int>((T * 4 / 32 + NE) * 3, "scratch");
    }
    r.rt = r.alloc<int>(MAXLN * rt_stride, "scratch");
    r.roff = r.alloc<int>(NE + 1, "scratch");
    r.rsig = r.alloc<unsigned>(4, "scratch");
    r.rsig_host = r.halloc<unsigned>(4);
    r.pw = r.alloc<float>(T * 4, "scratch");
    r.prow = r.alloc<int>(T * 4, "scratch");
    r.G = r.alloc<bf16>(T * 4 * H, "scratch");
    r.A = r.alloc<bf16>(TF * (r.NR / 2), "scratch");
    r.Wd = r.alloc<bf16>((size_t)r.NR * H, "scratch");
    r.Dd = r.alloc<bf16>((size_t)H * r.KB * 32, "scratch");
    r.Ksc = r.alloc<bf16>((127 + T) * kvrow, "scratch");
    r.Vsc = r.alloc<bf16>((127 + T) * kvrow, "scratch");
    r.h_host = r.halloc<float>((size_t)MAXR * H * sizeof(float));
    r.res_host = r.halloc<float>(8 * MAXR);
    r.pos_host = r.halloc<int>((3 * MAXR + 4) * 4);
    {   // [srv-gptoss-capi]
        const int nb = (r.vn + SAMP_ROWS - 1) / SAMP_ROWS;
        GCHECK(nb * SAMP_K <= 4096, "sampled head: %d logit rows per card exceed k_samp_b's 4096 candidates (3 or more cards)", r.vn);
        r.sp = r.alloc<SampParam>(MAXR, "scratch");
        r.pen = r.alloc<float>((size_t)cfg.slots * r.vn, "scratch", true);
        r.sp_host = r.halloc<SampParam>(MAXR * sizeof(SampParam));
        r.sblk = r.alloc<float>((size_t)MAXR * nb * SAMP_OUT, "scratch");
        r.sout = r.alloc<float>((size_t)MAXR * SAMP_OUT, "scratch");
        r.sout_host = r.halloc<float>((size_t)MAXR * SAMP_OUT * 4);
        r.slog_host = r.halloc<float>((size_t)r.vn * 4, cudaHostAllocMapped | cudaHostAllocPortable);
    }
    if (!cfg.dflash_dir.empty()) df_load(r);   // [gptoss-r15-dflash] before the K/V pool is sized
    CU(cudaMemGetInfo(&r.free_mid, &r.total));
}

// ---- memory plan (review M2). After the weights and the chunk scratch are in, the context is what fits:
// per row and card: K + V of the 18 full layers (bf16); with the sgemm prefill attention (GPTOSS_PF_ATTN=sgemm) also
// the fp32 K / V copy of one head for the prefill scores and 512 floats of score scratch (so a prefill pass always
// has >= 64 query rows per score GEMM). The flash forms read K / V where they are (round 10: 16,384 -> 13,824 B per
// row on a 3-head card, +18.5 % rows).
// 8-bit store (GPTOSS_KV=fp8): 64 + 64 B of codes and 4 B of scales per (row, KV head, full layer): 7,128 B per row on a
// 3-head card instead of 13,824.
constexpr int KV8_PAD = 32;   // k_attn8 reads whole 32-key tiles: rows of slack behind the last row of the pool
// 12-bit K + 8-bit V (GPTOSS_KV=k12): + 32 B of K nibbles: 8,856 B per row on a 3-head card.
static bool kvq(int kv8) { return kv8 == 1 || kv8 == 3; }   // a packed store (int8 planes + scales)
// sgemm = false also for the C API pool (Config.ctx_all): there the sgemm scratch is sized by one conversation and
// is part of ctx_fit's fixed term (review r11 P6).
static size_t ctx_row_bytes(const Rank& r, bool sgemm, int kv8 = 0) {
    if (kvq(kv8)) return (size_t)(NL / 2) * r.kvn * (2 * HD + 4 + (kv8 == 3 ? HD / 2 : 0));
    return (size_t)(NL / 2) * r.kvn * HD * 2 * 2 + (sgemm ? 2 * HD * 4 + 512 * 4 : 0);
}
constexpr size_t SMIN = (size_t)8 * 1024 * (1024 + 127);   // floats: the sliding layers' score scratch
constexpr size_t RESERVE = (size_t)384 << 20;              // cuBLAS workspace, graph, driver
// seq > 0 (sgemm with the C API pool): rows of one conversation; its scratch is a fixed cost, not a cost per pool row.
// chunk: the prefill chunk; alloc_ctx sizes the sgemm scratch Kg / Vg by it (+ 128 rows), never below the 4,096 + 256
// rows budgeted before (review r14 L4: the 10,240-row default chunk took ~3 MB per card from the reserve). An upper bound:
// the chunk can still be cut after the fit (pinned staging fallbacks)
static long long ctx_fit(const Rank& r, bool sgemm, int kv8, size_t extra, int seq, int chunk) {
    const size_t sg_rows = std::max<size_t>(4096 + 256, (size_t)chunk + 128);
    const size_t fixed = RESERVE + extra + (sgemm ? SMIN * 4 + sg_rows * 2 * HD * 4 : 0) + (kvq(kv8) ? (KV8_PAD + 2 * MAXR) * ctx_row_bytes(r, false, kv8) : 0) +
                         (sgemm && seq ? (size_t)seq * (2 * HD * 4 + 512 * 4) : 0);
    return r.free_mid > fixed ? (long long)((r.free_mid - fixed) / ctx_row_bytes(r, sgemm && !seq, kv8)) : 0;
}
void Impl::alloc_ctx(Rank& r) {
    const size_t kvrow = (size_t)r.kvn * HD, T = cfg.chunk;
    if (kvq(cfg.kv8)) {
        const size_t rows = (size_t)cfg.max_ctx + KV8_PAD;
        if (cfg.kv8 == 3) r.K4 = r.alloc<uint32_t>((size_t)(NL / 2) * rows * r.kvn * 8, "kv");
        r.K8 = r.alloc<int8_t>((size_t)(NL / 2) * rows * kvrow, "kv");
        r.V8 = r.alloc<int8_t>((size_t)(NL / 2) * rows * kvrow, "kv");
        r.S8 = r.alloc<uint32_t>((size_t)(NL / 2) * rows * r.kvn, "kv");
        r.Kq = r.alloc<bf16>((size_t)MAXR * kvrow, "scratch");
        r.Vq = r.alloc<bf16>((size_t)MAXR * kvrow, "scratch");
    } else {
        r.Kf = r.alloc<bf16>((size_t)(NL / 2) * cfg.max_ctx * kvrow, "kv");
        r.Vf = r.alloc<bf16>((size_t)(NL / 2) * cfg.max_ctx * kvrow, "kv");
    }
    if (cfg.pf_attn == 0) {   // only the sgemm prefill attention reads these
        r.S = r.alloc<float>(smax, "scratch");
        r.Kg = r.alloc<float>((size_t)(pf_rows + T + 128) * HD, "scratch");
        r.Vg = r.alloc<float>((size_t)(pf_rows + T + 128) * HD, "scratch");
    }
    CU(cudaMemGetInfo(&r.free_after, &r.total));
}

