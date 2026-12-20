// DSV4 engine: forward pieces: dump, mHC mixes, Engram. Lines 6692-6855 of src/dsv4/dsv4.cu before the R5 split.
// Holds: dump, hc_mixes, engram (decode / prefill Engram rows).
// A piece of engine.cu, included there inside namespace dsv4 after kv.cuh; not a standalone header.
// ---------------------------------------------------------------- forward pieces

static void dump(Engine* E, Card& c, int l, const float* h, int n) {
    if (E->o.dump.empty()) return;
    std::vector<float> b((size_t)n * HC * D);
    DCK(cudaStreamSynchronize(c.st));
    DCK(cudaMemcpy(b.data(), h, b.size() * 4, cudaMemcpyDeviceToHost));
    char nm[512];
    if (E->dump_step < 0) snprintf(nm, sizeof nm, "%s/l%02d_p.f32", E->o.dump.c_str(), l);
    else snprintf(nm, sizeof nm, "%s/l%02d_d%03d.f32", E->o.dump.c_str(), l, E->dump_step);
    FILE* f = fopen(nm, "wb");
    fwrite(b.data(), 4, b.size(), f);
    fclose(f);
}

// mHC mixes of h [n] with (fn, scale, base) -> pre, post, comb
static void hc_mixes(Card& c, const Layer& W, int which, const float* h, int n, float* pre, float* post, float* comb) {
    if (n <= MAXR) {
        k_hc_dot<<<dim3(NMIX + 1, n), 256, 0, c.st>>>(h, W.hc_fn[which], c.mix, c.ss);
    } else {
        sgemm(c.blas, h, HC * D, W.hc_fn[which], HC * D, c.mix, NMIX, n, NMIX, HC * D);
        k_sumsq<<<n, 256, 0, c.st>>>(h, HC * D, c.ss);
    }
    k_hc_finish<<<cdiv((size_t)n * 32, 256), 256, 0, c.st>>>(c.mix, c.ss, W.hc_scale[which], W.hc_base[which], n, pre,
                                                               post, comb);
}

// [dsv4-dec5-egz] decode Engram rows read in place by the decode kernel from a mapped staging buffer per Engram layer
// (no H2D copy behind the admissions, no layer-14 wait for layer 1's copy); DSV4_NOEGZ=1 = the copy path
static const bool g_egz = getenv("DSV4_NOEGZ") == nullptr;
// [dsv4-dec5-egprof] decode Engram batches, times after the submit (g_egprof above)
static long long g_egp_sub = 0;
static int g_egp_rows = 0;
static long g_egp_n = 0;
static double g_egp[7][5] = {};
static double g_egq[2][4] = {};
// [dsv4-vision-fix] RAII guard for the Engram image mask's device buffer: cudaMallocAsync on construction,
// cudaFreeAsync on the same stream on destruction (ordered after all prior work, so the kernels see valid bytes).
struct EgMaskGuard {
    uint8_t* d = nullptr;
    cudaStream_t st = nullptr;
    ~EgMaskGuard() { if (d != nullptr) cudaFreeAsync(d, st); }   // no DCK: a failed free leaks a few bytes, never aborts
    EgMaskGuard() = default;
    EgMaskGuard(const EgMaskGuard&) = delete;
    EgMaskGuard& operator=(const EgMaskGuard&) = delete;
};

// engram for the tokens at positions s .. s + n - 1 (toks holds them): h += gate * value
static void engram(Engine* E, Card& c, const Layer& W, int l, int s, int n) {
    const int li = l == 1 ? 0 : 1;
    // [dsv4-vision-eg] official engram_mask = ~image_mask: rows whose position falls in an image span take no
    // Engram gate contribution. Empty for the pure-text path -> eg_mask stays nullptr -> the gate is bit-identical.
    // [dsv4-vision-fix] the mask must live in DEVICE memory (the kernel reads mask[i] on the GPU); a host pointer
    // causes an illegal memory access.  Built on the host, copied to a device buffer via cudaMallocAsync/cudaMemcpyAsync
    // on the compute stream, freed by the RAII guard on the same stream (ordered after all kernel launches).
    EgMaskGuard eg_mask_guard;
    eg_mask_guard.st = c.st;
    const uint8_t* eg_mask = nullptr;
    if (!E->images.empty()) {
        std::vector<uint8_t> eg_img_mask(n, 0);
        for (const ImageSpan& sp : E->images) {
            const int total = sp.n_h * (sp.n_w + 1) + 2;
            for (int i = 0; i < n; i++) {
                const int pos = s + i;
                if (pos >= sp.start && pos < sp.start + total) eg_img_mask[i] = 1;
            }
        }
        DCK(cudaMallocAsync((void**) &eg_mask_guard.d, n, c.st));
        DCK(cudaMemcpyAsync(eg_mask_guard.d, eg_img_mask.data(), n, cudaMemcpyHostToDevice, c.st));
        eg_mask = eg_mask_guard.d;
    }
    if (tl_cap) {   // R10 step graph (one row, NVMe rows): the decode thread stages the rows after the launch and raises
                    // egflag[li]; the graph waits for it, copies the 24 rows from the pinned staging and decodes them
        DCHECK(E->eg_nvme && n == 1, "graph engram needs NVMe rows and one row");
        float* emb = (float*)c.phase;
        float* kv = emb + (size_t)1024 * EG_ROWS * EG_HD;
        k_hwait<<<1, 1, 0, c.st>>>(E->d_egflag + li * 16, kseq(E));
        DCK(cudaMemcpyAsync(c.d_egrows, E->h_egrows + (size_t)li * 24 * 264, (size_t)24 * 264, cudaMemcpyHostToDevice, c.st));
        if (E->eg_q6k) k_eg_decode_q6k<<<24, 256, 0, c.st>>>(c.d_egrows, 24, emb);
        else k_eg_decode_fp8<<<24, 256, 0, c.st>>>(c.d_egrows, 24, emb);
        linq(c, W.e_wkv, emb, EG_DIM, 1, kv, (HC + 1) * D);
        k_eg_gate<<<dim3(1, HC), 256, 0, c.st>>>(kv, W.e_qk, c.h, eg_mask);
        return;
    }
    if (E->eg_nvme) {   // lossless rows fetched from NVMe (prefetched at the start of the forward)
        DCHECK(E->eg_batch_s == s && n <= E->eg_batch_n, "engram batch mismatch");
        auto tw = clk::now();
        if (g_egwait_all) E->egr.wait();
        else E->egr.wait(li);   // [dsv4-pf-egwait]: this layer's rows only (the batch's rows of the other layer may still be in flight)
        g_eg_wait += ms_since(tw);
        if (g_egprof && n <= MAXR && li == 0 && g_egp_sub) {   // [dsv4-dec5-egprof]: submit -> layer-1 rows done, arrival at layer 1
            const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
            const int R = std::min(n, 6);
            g_egp[R][0] += 1; g_egp[R][1] += (E->egr.tl_ns[0].load() - g_egp_sub) / 1e6;
            g_egp[R][2] += (std::chrono::duration_cast<std::chrono::nanoseconds>(tw.time_since_epoch()).count() - g_egp_sub) / 1e6;
            g_egp[R][3] += (now - g_egp_sub) / 1e6; g_egp[R][4] += g_egp_rows;
            if (++g_egp_n % 64 == 0) {
                std::string o;
                char b[160];
                for (int r = 1; r <= 6; r++) if (g_egp[r][0] > 0) {
                    const double k = g_egp[r][0];
                    snprintf(b, sizeof b, " R%d n %.0f rows %.0f: L1 rows done %.3f, host at layer 1 %.3f, wait end %.3f;", r, k, g_egp[r][4] / k, g_egp[r][1] / k, g_egp[r][2] / k, g_egp[r][3] / k);
                    o += b;
                }
                logf_("EGPROF (ms after submit, mean):%s\n", o.c_str());
                for (int q = 0; q < 2; q++)
                    logf_("EGPROF layer %d host ms per call: wait + evsync %.3f, of it evsync %.3f, stage + H2D enqueue %.3f (%.0f calls)\n",
                          q ? 14 : 1, g_egq[q][0] / std::max(1.0, g_egq[q][3]), g_egq[q][1] / std::max(1.0, g_egq[q][3]),
                          g_egq[q][2] / std::max(1.0, g_egq[q][3]), g_egq[q][3]);
            }
        }
        const int SUB = 1024;
        float* emb = (float*)c.phase;
        float* kv = emb + (size_t)SUB * EG_ROWS * EG_HD;
        if (g_egz && E->eg_q6k && n <= MAXR && E->h_egdz) {   // [dsv4-dec5-egz] decode: own mapped staging per Engram layer
            cudaEvent_t ev = li ? c.ev_eg1 : c.ev_eg;
            uint8_t* stg = E->h_egdz + (size_t)li * MAXR * 24 * 264;
            DCK(cudaEventSynchronize(ev));   // the previous pass's read of this layer's staging
            for (int i = 0; i < n; i++)
                for (int j = 0; j < 24; j++)
                    memcpy(stg + ((size_t)i * 24 + j) * 264,
                           E->h_egraw + (size_t)E->eg_map[((size_t)i * 2 + li) * 24 + j] * 264, 264);
            k_eg_decode_q6k_h<<<n * 24, 256, 0, c.st>>>(stg, n * 24, emb);
            DCK(cudaEventRecord(ev, c.st));
            linq(c, W.e_wkv, emb, EG_DIM, n, kv, (HC + 1) * D);
            k_eg_gate<<<dim3(n, HC), 256, 0, c.st>>>(kv, W.e_qk, c.h, eg_mask);
            return;
        }
        for (int i0 = 0; i0 < n; i0 += SUB) {
            int m = std::min(SUB, n - i0);
            const auto tev = g_egprof ? clk::now() : clk::time_point{};
            // pinned staging reuse: the previous copy out of it (never the stream: in run-ahead decode the stream waits on
            // the host); review dec5 M1: the copy may sit on another card's stream (layers 1 and 14 on different cards)
            for (auto& k : E->cards) DCK(cudaEventSynchronize(k.ev_eg));
            if (g_egprof && n <= MAXR) g_egq[li][0] += ms_since(tw), g_egq[li][1] += ms_since(tev), g_egq[li][3] += 1;
            const auto tcp = g_egprof ? clk::now() : clk::time_point{};
            for (int i = 0; i < m; i++)
                for (int j = 0; j < 24; j++)
                    memcpy(E->h_egrows + ((size_t)i * 24 + j) * 264,
                           E->h_egraw + (size_t)E->eg_map[((size_t)(i0 + i) * 2 + li) * 24 + j] * 264, 264);
            DCK(cudaMemcpyAsync(c.d_egrows, E->h_egrows, (size_t)m * 24 * 264, cudaMemcpyHostToDevice, c.st));
            DCK(cudaEventRecord(c.ev_eg, c.st));
            if (g_egprof && n <= MAXR) g_egq[li][2] += ms_since(tcp);
            if (E->eg_q6k) k_eg_decode_q6k<<<m * 24, 256, 0, c.st>>>(c.d_egrows, m * 24, emb);
            else k_eg_decode_fp8<<<m * 24, 256, 0, c.st>>>(c.d_egrows, m * 24, emb);
            linq(c, W.e_wkv, emb, EG_DIM, m, kv, (HC + 1) * D);
            // [crashfix-1218] the pure-text path leaves eg_mask == nullptr: pointer arithmetic on it is UB and hands
            // k_eg_gate a bogus non-null mask (nullptr + i0 != nullptr) -> the kernel reads it -> IMA. Pass nullptr
            // instead: the kernel's `mask != nullptr` check is exactly the gate-every-row (pre-mask) semantics.
            k_eg_gate<<<dim3(m, HC), 256, 0, c.st>>>(kv, W.e_qk, c.h + (size_t)i0 * HC * D, eg_mask ? eg_mask + i0 : nullptr);
        }
        return;
    }
    const EgTable& T = E->eg[li];
    const int SUB = 1024;
    float* emb = (float*)c.phase;
    float* kv = emb + (size_t)SUB * EG_ROWS * EG_HD;
    for (int i0 = 0; i0 < n; i0 += SUB) {
        int m = std::min(SUB, n - i0);
        // gather rows on the host (previous copy out of the pinned buffer finished; review dec5 M1: on any card)
        for (auto& k : E->cards) DCK(cudaEventSynchronize(k.ev_eg));
        size_t off = 0;
        int64_t r24[24];
        for (int i = 0; i < m; i++) {
            eg_hash(E, E->toks, s + i0 + i, li, r24);
            for (int j = 0; j < 24; j++) {
                int64_t r = r24[j];
                const uint8_t* src;
                int bits;
                size_t rb;
                auto it = T.hot_bits ? std::lower_bound(T.hot_ids.begin(), T.hot_ids.end(), r) : T.hot_ids.end();
                if (T.hot_bits && it != T.hot_ids.end() && *it == r) {
                    src = T.hot + (size_t)(it - T.hot_ids.begin()) * T.hot_rowbytes;
                    bits = T.hot_bits;
                    rb = T.hot_rowbytes;
                } else {
                    DCHECK(r >= 0 && (size_t)r < T.nrows, "engram row %lld", (long long)r);
                    src = T.base + (size_t)r * T.rowbytes;
                    bits = T.bits;
                    rb = T.rowbytes;
                }
                memcpy(E->h_egrows + off, src, rb);
                E->h_egoff[i * 24 + j] = (int)off;
                E->h_egbits[i * 24 + j] = (uint8_t)bits;
                off += (rb + 7) & ~(size_t)7;
            }
        }
        DCK(cudaMemcpyAsync(c.d_egrows, E->h_egrows, off, cudaMemcpyHostToDevice, c.st));
        DCK(cudaMemcpyAsync(c.d_egoff, E->h_egoff, (size_t)m * 24 * 4, cudaMemcpyHostToDevice, c.st));
        DCK(cudaMemcpyAsync(c.d_egbits, E->h_egbits, (size_t)m * 24, cudaMemcpyHostToDevice, c.st));
        DCK(cudaEventRecord(c.ev_eg, c.st));
        k_eg_decode<<<m * 24, 256, 0, c.st>>>(c.d_egrows, c.d_egoff, c.d_egbits, m * 24, c.d_cb + 2 * 16,
                                               c.d_cb + 3 * 16, c.d_cb + 4 * 16, emb);
        linq(c, W.e_wkv, emb, EG_DIM, m, kv, (HC + 1) * D);
        // [crashfix-1218] the pure-text path leaves eg_mask == nullptr: pointer arithmetic on it is UB and hands
        // k_eg_gate a bogus non-null mask (nullptr + i0 != nullptr) -> the kernel reads it -> IMA. Pass nullptr
        // instead: the kernel's `mask != nullptr` check is exactly the gate-every-row (pre-mask) semantics.
        k_eg_gate<<<dim3(m, HC), 256, 0, c.st>>>(kv, W.e_qk, c.h + (size_t)i0 * HC * D, eg_mask ? eg_mask + i0 : nullptr);
    }
}

