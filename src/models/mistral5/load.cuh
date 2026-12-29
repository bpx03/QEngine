// Loader: checkpoint (mmap) -> pinned staging -> repack on the card. Host RAM holds the embedding and the staging buffers
// only; the files stay in the page cache. Piece of engine.cu.
struct Stager {   // one per card: two staging buffers used in turn
    static constexpr u64 CAP = 96ull << 20;
    Card& c;
    char *host[2], *dev[2]; bf16* gs; cudaEvent_t ev[2]; int k = 0;
    explicit Stager(Card& c_) : c(c_) {
        for (int i = 0; i < 2; i++) {
            CU(cudaHostAlloc((void**)&host[i], CAP, 0));
            CU(cudaMalloc((void**)&dev[i], CAP));
            CU(cudaEventCreate(&ev[i]));
        }
        CU(cudaMalloc((void**)&gs, CAP / 64));
    }
    ~Stager() {
        cudaStreamSynchronize(c.s);
        for (int i = 0; i < 2; i++) cudaFreeHost(host[i]), cudaFree(dev[i]), cudaEventDestroy(ev[i]);
        cudaFree(gs);
    }
    struct Src { const char* p; u64 stride; u64 width; };                 // rows of a tensor slice
    // n copies (experts) or one: rows x width bytes of codes and of scales, packed into dst
    void pack(int fmt, int tc, int nb, int rows, int n, char* dst, u64 dstr, const std::function<Src(int)>& w, const std::function<Src(int)>& sc) {
        const Src w0 = w(0), s0 = sc ? sc(0) : Src{nullptr, 0, 0};
        const u64 wb = w0.width * rows, sb = (s0.width * rows + 255) & ~255ull, one = wb + sb;
        MCHECK(one * n <= CAP, "staging buffer too small: %llu bytes", one * n);
        k ^= 1;
        CU(cudaEventSynchronize(ev[k]));
        char* h = host[k];
        const int parts = std::min<u64>(6, one * n / (2 << 20) + 1);
        par(parts, [&](int t) {
            const int tot = n * rows;
            for (int i = (int)((long long)tot * t / parts), e = (int)((long long)tot * (t + 1) / parts); i < e; i++) {
                const int x = i / rows, r = i % rows;
                const Src a = w(x);
                memcpy(h + x * one + r * a.width, a.p + r * a.stride, a.width);
                if (sc) { const Src b = sc(x); memcpy(h + x * one + wb + r * b.width, b.p + r * b.stride, b.width); }
            }
        });
        CU(cudaMemcpyAsync(dev[k], h, one * n, cudaMemcpyHostToDevice, c.s));
        PackP p{};
        p.src = (unsigned char*)dev[k], p.sc = p.src + wb, p.dst = dst, p.gs = gs, p.fmt = fmt, p.tc = tc, p.rows = rows, p.nb = nb;
        p.rstr = w0.width, p.sstr = s0.width, p.cstr = p.scstr = one, p.dstr = dstr;
        if (fmt == I8) k_pack_steps<<<(rows * (nb / 4) + 255) / 256, 256, 0, c.s>>>(p);
        Mat m; m.rows = rows, m.nb = nb, m.fmt = fmt, m.tc = tc;
        MCHECK(tc == 2 || row_whole(fmt, tc, rows), "%d rows are no whole tiles", rows);
        const u64 words = (tc == 2 ? m.bytes() : row_at(fmt, tc, nb, rows)) / 4;
        k_pack<<<(unsigned)((words * n + 255) / 256), 256, 0, c.s>>>(p, words, n);
        CU(cudaGetLastError());
        CU(cudaEventRecord(ev[k], c.s));
    }
};

constexpr u64 KEEP_VA = 16ull << 20;                     // addresses behind the 512 experts of a layer's w1, for the places of moe_keep.cuh; Prefill::keep_init puts memory there
static int ahead_want() { return env_int("M5_COLD_AHEAD", -1); }   // prompts with experts in host RAM: how many of a layer are copied into VRAM ahead of it at most (80, two cards only); 0: none, and the kernels read them last
struct Ckpt {
    const SafeTensors& st;
    const TensorInfo& get(const std::string& n, const char* dtype, std::vector<long long> shape) const {
        MCHECK(st.has(n), "the checkpoint has no tensor %s", n.c_str());
        const TensorInfo& t = st.get(n);
        MCHECK(t.dtype == dtype && t.shape == shape, "tensor %s: unexpected type %s or shape", n.c_str(), t.dtype.c_str());
        return t;
    }
    std::vector<float> f32(const std::string& n, long long count) const {   // a small bf16 vector
        const TensorInfo& t = get(n, "BF16", {count});
        std::vector<float> v(count);
        for (long long i = 0; i < count; i++) { uint16_t u; memcpy(&u, t.data + 2 * i, 2); const uint32_t w = (uint32_t)u << 16; memcpy(&v[i], &w, 4); }
        return v;
    }
};
// perm: slot -> expert of the checkpoint (moe_heat.h, nullptr: the same order); xr: nullptr: cudaMalloc, else a VMM range per tensor that only this card sees (experts_own_memory), its first `hot` experts in VRAM and the rest, if any, in host memory
static void load_experts(Stager& sg, const Ckpt& ck, Layer& l, const std::string& f, int r, bool exp8, const unsigned short* perm, std::vector<qe_vmm::Range>* xr, int hot, int numa);
#include "load_basis.cuh"
// rows [r0, r0 + rows) and columns [c0, c0 + 32 nb) of a bf16 matrix of C columns at `data` (F8: its scales at `qd`) into the rows of m from `at` on
static void put_rows(Stager& sg, const Mat& m, int at, const char* data, const char* qd, long long C, int r0, int rows, int c0) {
    const int tr = m.tc ? 16 : 4, w = m.nb * 64, step = (int)std::min<u64>(rows, (Stager::CAP - 4096) / (w + m.nb * 4) / tr * tr);
    MCHECK(row_whole(m.fmt, m.tc, at) && row_whole(m.fmt, m.tc, rows) && at + rows <= m.rows, "rows %d .. %d of a matrix of %d are no whole tiles", at, at + rows, m.rows);
    for (int a = 0; a < rows; a += step) {
        const int n = std::min(step, rows - a);
        std::function<Stager::Src(int)> sc;
        if (qd) sc = [=](int) { return Stager::Src{qd + ((size_t)(r0 + a) * (C / 32) + c0 / 32) * 4, (u64)C / 32 * 4, (u64)m.nb * 4}; };
        sg.pack(m.fmt, m.tc, m.nb, n, 1, m.p + row_at(m.fmt, m.tc, m.nb, at + a), 0, [=](int) { return Stager::Src{data + ((size_t)(r0 + a) * C + c0) * 2, (u64)C * 2, (u64)w}; }, sc);
    }
}
static void put_tensor(Stager& sg, const Ckpt& ck, const Mat& m, int at, const std::string& name, long long R, long long C, int r0, int rows, int c0) {
    const TensorInfo& t = ck.get(name + ".weight", "BF16", {R, C});
    const TensorInfo* q = m.fmt == F8 ? &ck.get(name + ".qscale_weight", "F32", {R, C / 32}) : nullptr;
    put_rows(sg, m, at, t.data, q ? q->data : nullptr, C, r0, rows, c0);
}
static float sigmoidf(double x) { return (float)(1 / (1 + std::exp(-x))); }

void Engine::Impl::load_card(const SafeTensors& st, int r) {
    Card& k = c[r];
    k.use();
    Stager sg(k);
    const Ckpt ck{st};
    const int Er = sh.ER[r], Eb = Er / 32, nh = sh.NHQ[r], hfmt = cfg.gdp8 ? I8 : BF;
    auto mat = [&](int fmt, int tc, int rows, int nb, int copies = 1) {
        Mat m; m.rows = rows, m.nb = nb, m.fmt = fmt, m.tc = tc;
        MCHECK(rows % (tc ? 16 : 4) == 0 && m.tile() % 16 == 0, "bad tile: %d rows, %d blocks", rows, nb);
        m.p = k.mal<char>(m.bytes() * copies);
        return m;
    };
    auto slice = [&](int kind, int rows, int nb, int fmt = F8, int tc = 1) {   // that may go: Card::sl; kind -1: alone, at the end of load_card
        Mat m; m.rows = rows, m.nb = nb, m.fmt = fmt, m.tc = tc;
        m.p = kind < 0 ? k.lone<char>(m.bytes()) : k.slice(kind, m.bytes());
        return m;
    };
    // bf16 rows of a full input, with room behind them for the other cards' rows where the prefill lets the owner of a token compute those too (Prefill::load_owner fills it); the matrix is the card's own rows
    const bool all_rows = pf_owner();
    auto wide = [&](int rows, int all) { Mat m = mat(BF, 0, all_rows && all ? all : rows, 96); m.rows = rows; return m; };
    auto put_at = [&](Mat& m, int at, const char* data, const char* qd, long long C, int r0, int rows, int c0) { put_rows(sg, m, at, data, qd, C, r0, rows, c0); };
    auto put = [&](Mat& m, int at, const std::string& name, long long R, long long C, int r0, int rows, int c0) { put_tensor(sg, ck, m, at, name, R, C, r0, rows, c0); };
    // Cold experts (Config::cold, moe_heat.h): the routed experts of each MoE layer in the order of moe_heat.h, the least routed last; the gate rows and the bias in the same order,
    // so the router's ids are places in that order. The experts are loaded last: what the other weights leave free decides how many stay in VRAM (cold_hot)
    const bool cold = !places && (cfg.cold == -2 || (cfg.cold < 0 && cold_by_room(ng)));   // as many experts in host RAM as the card lacks room for
    if (r == 0) heat_room = cold;
    const bool heat = cold || (!places && cfg.cold > 0);   // (places: the experts keep the checkpoint's ids and lie by place, load_place.cuh)   // (-1: only two cards of 24 GB are too few for all experts)
    struct Later { int li, mi; std::string f; bool low; };
    std::vector<Later> later;
    int nmoe = 0;
    auto up = [&](const void* p, u64 b, u64 cap) { char* d = k.mal<char>(cap, true); CU(cudaMemcpy(d, p, b, cudaMemcpyHostToDevice)); return d; };
    auto vec = [&](const std::string& n, int len, int from = 0, int cnt = -1) { return (bf16*)up(ck.get(n, "BF16", {len}).data + from * 2, (cnt < 0 ? len : cnt) * 2, len == H && cnt < 0 ? RS * 2 : (cnt < 0 ? len : cnt) * 2); };
    auto read = [&](const std::string& logit, const std::string& norm) {
        Read q;
        const auto v = ck.f32(logit, 3);
        for (int i = 0; i < 3; i++) q.c[i] = sigmoidf(v[i]);
        q.nw = vec(norm, H);
        return q;
    };
    auto write = [&](const std::string& conn) {
        Write w;
        const auto a = ck.f32(conn + ".writer.discount.retention_logit", 3), b = ck.f32(conn + ".writer.write_logit", 3);
        for (int i = 0; i < 3; i++) w.ret[i] = 1 - 0.1f * sigmoidf(-a[i]), w.wc[i] = 2 * sigmoidf(b[i]);
        return w;
    };
    auto by_col = [&](Mat& m, int halves) {                            // the column halves of m, side by side again
        const int rows = m.rows / halves;
        const u64 b = (u64)rows / 128 * m.nb * halves * cpiece(F8);
        char* d = k.mal<char>(b);
        k_colpack8<<<(unsigned)((b / 2 + 255) / 256), 256, 0, k.s>>>(m.p, rows, m.nb, halves, d);
        CU(cudaGetLastError());
        return d;
    };
    float bmin = 1e30f, bmax = -1e30f;
    auto mqa = [&](Layer& l, const std::string& a) {                   // the matrices and caches of a sparse MQA mixer
        l.gdp = mat(F8, 1, nh * 256 + 512, 96);
        put(l.gdp, 0, a + "wq", 4096, H, sh.NHQ0[r] * 256, nh * 256, 0);
        put(l.gdp, nh * 256, a + "wk", 256, H, 0, 256, 0);
        put(l.gdp, nh * 256 + 256, a + "wv", 256, H, 0, 256, 0);
        l.iq = mat(F8, 1, 512, 96);
        put(l.iq, 0, a + "indexer.wq_b", 512, H, 0, 512, 0);
        l.db = mat(BF, 0, 132, 96);
        put(l.db, 0, a + "indexer.wk", 128, H, 0, 128, 0);
        put(l.db, 128, a + "indexer.weights_proj", 4, H, 0, 4, 0);
        l.wo = mat(F8, 1, H, nh * 8);
        put(l.wo, 0, a + "wo", H, 4096, 0, H, sh.NHQ0[r] * 256);
        l.qw = vec(a + "indexer.q_input_norm.weight", H), l.qb = vec(a + "indexer.q_input_norm.bias", H);
        l.kw = vec(a + "indexer.k_norm.weight", 128), l.kb = vec(a + "indexer.k_norm.bias", 128);
    };
    auto moe = [&](Layer& l, const std::string& f, bool low, int li) {   // those of an MoE FFN; low: also what the INT8 prefill needs; li: its layer, -1: the MTP layer's
        const int mi = li < 0 ? -1 : nmoe++;
        const unsigned short* pm = heat && mi >= 0 ? HEAT[mi] : nullptr;
        MCHECK(mi < HEAT_LAYERS, "MoE layer %d: moe_heat.h has %d", mi, HEAT_LAYERS);
        if (r == 0 && li >= 0) { MCHECK(li < 64, "block %d", li); for (int e = 0; e < NEXP; e++) ckid[li][e] = pm ? pm[e] : (unsigned short)e; }
        l.rd = wide(sh.RTR[r] + sh.LATR, li >= 0 ? NEXP + LAT : 0);
        if (!pm) put(l.rd, 0, f + "gate", NEXP, H, sh.RTR0[r], sh.RTR[r], 0);
        else {                                                         // the gate rows of this card's places
            const TensorInfo& t = ck.get(f + "gate.weight", "BF16", {NEXP, H});
            std::vector<char> g((size_t)sh.RTR[r] * H * 2);
            for (int i = 0; i < sh.RTR[r]; i++) memcpy(g.data() + (size_t)i * H * 2, t.data + (size_t)pm[sh.RTR0[r] + i] * H * 2, (size_t)H * 2);
            put_at(l.rd, 0, g.data(), nullptr, H, 0, sh.RTR[r], 0);
        }
        put(l.rd, sh.RTR[r], f + "routed_expert_down_proj", LAT, H, r * sh.LATR, sh.LATR, 0);
        const bool stays = li < 0;                                     // the MTP layer's: never in a whole matrix
        l.up = stays ? mat(BF, 0, H, sh.LATR / 32) : slice(0, H, sh.LATR / 32, BF, 0);
        put(l.up, 0, f + "routed_expert_up_proj", H, LAT, 0, H, r * sh.LATR);
        l.s1 = stays ? mat(F8, 1, Er, 96) : slice(0, Er, 96);
        put(l.s1, 0, f + "shared_experts.w1", 4096, H, sh.ER0[r], Er, 0);
        l.s2 = slice(stays ? -1 : 0, H, Eb);
        put(l.s2, 0, f + "shared_experts.w2", H, 4096, 0, H, sh.ER0[r]);
        l.s2c = by_col(l.s2, 1);
        const TensorInfo& bi = ck.get(f + "router_biases", "F32", {NEXP});
        std::vector<float> bv(NEXP);
        for (int i = 0; i < NEXP; i++) memcpy(&bv[i], bi.data + 4 * (pm ? pm[i] : i), 4);
        l.bias = (float*)up(bv.data(), NEXP * 4, NEXP * 4);
        for (int i = 0; i < NEXP; i++) bmin = std::min(bmin, bv[i]), bmax = std::max(bmax, bv[i]);
        l.lnw = vec(f + "routed_expert_norm.weight", LAT);
        later.push_back({li, mi, f, low});
    };
    for (const Block& b : blocks) {
        k.L.emplace_back();
        Layer& l = k.L.back();
        const std::string p = "layers." + std::to_string(b.L) + ".", a = p + "attention.", f = "layers." + std::to_string(b.F) + ".";
        l.mix = read(p + "attention_connection.reader.read_logit", p + "attention_norm.weight");
        l.wmix = write(p + "attention_connection");
        if (!b.mqa) {
            l.gdp = mat(hfmt, 1, 4 * sh.GQR + 4 * sh.GOR, 96);          // q, k x 3, v x 3, gate: GQR, 3 GQR, 3 GOR, GOR rows (3 cards: 1024, 3072, 1536, 512)
            put(l.gdp, 0, a + "wq", 3072, H, r * sh.GQR, sh.GQR, 0);
            put(l.gdp, sh.GQR, a + "wk", 9216, H, r * 3 * sh.GQR, 3 * sh.GQR, 0);
            put(l.gdp, 4 * sh.GQR, a + "wv", 4608, H, r * 3 * sh.GOR, 3 * sh.GOR, 0);
            put(l.gdp, 4 * sh.GQR + 3 * sh.GOR, a + "wo_gate", 1536, H, r * sh.GOR, sh.GOR, 0);
            l.wo = slice(1, H, sh.GOR / 32, hfmt);
            put(l.wo, 0, a + "wo", H, 1536, 0, H, r * sh.GOR);
            l.db = wide(4 * sh.GHC, 4 * sh.GHC * ng);
            put(l.db, 0, a + "w_decay", 24, H, r * sh.GHC, sh.GHC, 0);
            put(l.db, sh.GHC, a + "w_beta", 72, H, r * 3 * sh.GHC, 3 * sh.GHC, 0);
            std::vector<float> cw;
            auto conv = [&](const char* n, int R, int r0, int rows) {
                const uint16_t* t = (const uint16_t*)ck.get(a + n, "BF16", {R, 4}).data;
                for (int i = r0; i < r0 + rows; i++) for (int j = 3; j >= 0; j--) {   // tap 3 is the current token: stored first
                    uint16_t u; memcpy(&u, t + i * 4 + j, 2);
                    const uint32_t w = (uint32_t)u << 16; float v; memcpy(&v, &w, 4); cw.push_back(v);
                }
            };
            conv("q_conv1d.weight", 3072, r * sh.GQR, sh.GQR), conv("k_conv1d.weight", 9216, r * 3 * sh.GQR, 3 * sh.GQR), conv("v_conv1d.weight", 4608, r * 3 * sh.GOR, 3 * sh.GOR);
            l.cw = (float4*)up(cw.data(), cw.size() * 4, cw.size() * 4);
            auto A = ck.f32(a + "decay.A_log", 24), d = ck.f32(a + "decay.dt_bias", 24);
            for (float& v : A) v = std::exp(v);
            l.ea = (float*)up(&A[r * sh.GHC], sh.GHC * 4, 256), l.dt = (float*)up(&d[r * sh.GHC], sh.GHC * 4, 256);
            l.onw = vec(a + "o_norm.weight", 1536, r * sh.GOR, sh.GOR);
            if (k.rows > 1) l.y = k.mal<float>((u64)k.rows * sh.YS), l.ydb = k.mal<float>((u64)k.rows * DBS);
        } else {
            mqa(l, a);
        }
        if (!b.ffn) continue;
        l.ffn = read(f + "ffn_connection.reader.read_logit", f + "ffn_norm.weight");
        l.wffn = write(f + "ffn_connection");
        if (b.ffn == '-') {
            l.s1 = slice(2, sh.DFR, 96);
            put(l.s1, 0, f + "ffn.ffn.w1", 12288, H, r * sh.DFR, sh.DFR, 0);
            l.s2 = slice(2, 2 * H, sh.DFR / 64);     // two column halves, one below the other
            for (int h = 0; h < 2; h++) put(l.s2, h * H, f + "ffn.ffn.w2", H, 12288, 0, H, r * sh.DFR + h * sh.DFR / 2);
            l.s2c = by_col(l.s2, 2);
            continue;
        }
        l.sc = read(f + "shortcut_moe_reader.read_logit", f + "shortcut_moe_pre_norm.weight");
        moe(l, f, cfg.chunk && cfg.exp8, (int)k.L.size() - 1);
    }
    k.out = read("wide_residual_readout.read_logit", "norm.weight");
    k.kmin = bmin, k.kscale = 8388607.f / (bmax - bmin + 1.f);
    if (cfg.mtp) {                                                     // one *+E layer on a single residual, kept in stream 0
        Card& d = mt[r]; Layer& l = d.L[0]; Mtp& q = mx[r];
        const std::string p = "mtp_layers.0.";
        auto one = [&](const std::string& norm) { Read x; x.c[0] = 1.f, x.nw = vec(norm, H); return x; };
        bmin = 1e30f, bmax = -1e30f;
        l.mix = one(p + "attention_norm.weight"), l.sc = one(p + "shortcut_moe_pre_norm.weight"), l.ffn = one(p + "ffn_norm.weight"), d.out = one("mtp_norm.weight");
        mqa(l, p + "attention."), moe(l, p, false, -1);
        CU(cudaStreamSynchronize(k.s));
        k.drop(l.s2.p, l.s2.bytes()), l.s2.p = nullptr;                // the passes read it by column
        d.kmin = bmin, d.kscale = 8388607.f / (bmax - bmin + 1.f);
        l.wmix.wc[0] = 1.f;                                            // prefill: mtp_linear's output in place of what stream 0 holds
        q.ne = vec("mtp_norm_e.weight", H), q.nh = vec("mtp_norm_h.weight", H);
        q.lin = mat(F8, 1, H, sh.MTC / 32);
        put(q.lin, 0, "mtp_linear", H, 2 * H, 0, H, r * sh.MTC);
    }
    k.head = mat(BF, 0, sh.VR[r], 96);
    put(k.head, 0, "output", VOCAB, H, sh.VR0[r], sh.VR[r], 0);
    k.head4 = k.mal<char>((u64)sh.VR[r] / 4 * HT4);
    k_pack_head4<<<sh.VR[r] / 4, 96, 0, k.s>>>((const bf16*)k.head.p, k.head4, sh.VR[r]);
    CU(cudaGetLastError());
    if (!dirs.empty()) {
        const auto& u = dirs;
        mx[r].u = (bf16*)up(u.data(), u.size() * 2, u.size() * 2), mx[r].low = k.mal<char>((u64)(sh.VR[r] + 7) / 8 * DT8, true);
        k_pack_draft<<<sh.VR[r], DR, 0, k.s>>>((const bf16*)k.head.p, mx[r].u, mx[r].low, sh.VR[r]);
        CU(cudaGetLastError());
    }
    if (places) {                                              // by place: the main layers in their order, the MTP layer's last (load_place.cuh)
        CU(cudaStreamSynchronize(k.s));
        std::vector<XLater> v;
        for (const Later& x : later) if (x.li >= 0) v.push_back({x.li, x.f, x.low});
        for (const Later& x : later) if (x.li < 0) v.push_back({x.li, x.f, x.low});
        xtab_load(sg, ck, r, v);
        return;
    }
    // the routed experts: the MTP layer's in VRAM, then the main layers', the least routed of each layer in host memory as far as VRAM is short
    for (const Later& x : later) if (x.li < 0) load_experts(sg, ck, mt[r].L[0], x.f, r, x.low, nullptr, nullptr, NEXP, 0);
    CU(cudaStreamSynchronize(k.s));
    const u64 per = (u64)sh.ER[r] * (LAT / 2 + LAT / 32) + (u64)LAT * (sh.ER[r] / 2 + sh.ER[r] / 32);   // bytes of one expert's w1 and w2 slices (MXFP4 + scales)
    int hot = NEXP;
    if (heat) {
        size_t fr = 0, tot = 0;
        CU(qe_mem_info(&fr, &tot));
        const double keep = (cold_keep_gb(cfg) + pool_spare(r, ng)) * 1073741824.;
        u64 fixed = 0;                                                 // INT8 row scales of the prefill, a 2 MB chunk per range at most from rounding
        for (const Later& x : later) if (x.li >= 0) fixed += (x.low ? (u64)NEXP * (sh.ER[r] + LAT) : 0) + (4ull << 20);
        fixed += own_room(r);                              // the owner's whole matrices come later (load_own); experts make room for them
        auto fit = [&](double more) { return (int)std::clamp(((double)fr - keep - more - fixed) / ((double)per * nmoe), 0., (double)NEXP); };
        hot = cfg.cold >= 0 ? NEXP - std::min(cfg.cold, NEXP) : fit(0);
        if (cfg.cold < 0 && cfg.chunk) if (const int a = ahead_most(ng, NEXP - hot, ahead_want(), link.p2p)) hot = fit((double)a * per);   // the experts make room for the place (Prefill::bring), not the K/V pool
    }
    CUdevice cd; int numa = 0;
    if (cuDeviceGet(&cd, dev_of(r)) != CUDA_SUCCESS || cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd) != CUDA_SUCCESS || numa < 0) numa = 0;
    MCHECK(hot == NEXP || qe_vmm::supported_host(dev_of(r)), "card %d: experts in host memory need host-located VMM (CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)", r);
    if (hot < NEXP) {
        const double hb = (double)(NEXP - hot) * per * nmoe;
        MCHECK(pins.take(hb, 4e9), "card %d: %d of %d experts per layer would go to host memory (%.1f GB pinned; the cards together: %.1f GB before it, host RAM headroom %.1f GB "
               "at the start, MemAvailable %.1f GB now): not enough host memory", r, NEXP - hot, NEXP, hb / 1e9, pins.taken / 1e9, pins.room / 1e9, qe_hostmem::available() / 1e9);
    }
    const bool own = experts_own_memory(ng, link.peers, qe_vmm::supported(dev_of(r)), hot, NEXP);
    for (const Later& x : later) if (x.li >= 0) load_experts(sg, ck, k.L[x.li], x.f, r, x.low, heat ? HEAT[x.mi] : nullptr, own ? &xr[r] : nullptr, hot, numa);
    CU(cudaStreamSynchronize(k.s));
    ncold[r] = NEXP - hot, coldb[r] = (u64)(NEXP - hot) * per * nmoe, cold0[r] = NEXP;
    if (hot < NEXP) for (const Mat* m : {&k.L[later.front().li].ew1, &k.L[later.front().li].ew2}) {   // whole chunks of the ranges are VRAM: the first experts behind `hot` can lie in one, or across its edge
        const u64 ch = xr[r].back().chunk, e = m->bytes(), first = ((e * hot + ch - 1) / ch * ch + e - 1) / e;
        cold0[r] = std::min(NEXP, std::max(cold0[r] == NEXP ? 0 : cold0[r], (int)first));
    }
    if (heat) fprintf(stderr, "mistral5: card %d: %d of %d routed experts per layer in host RAM (%.2f GiB pinned; the least routed by moe_heat.h; M5_COLD, M5_COLD_KEEP_GB)\n", r, NEXP - hot, NEXP,
                      (double)(NEXP - hot) * per * nmoe / 1073741824.);
}

// Routed experts. The one place that knows how w1 and w2 are stored (with the expert jobs of step_launch.cuh and PfW<F4C>):
// w1 in fragment order by rows, w2 by column, 512 copies side by side.
static void load_experts(Stager& sg, const Ckpt& ck, Layer& l, const std::string& f, int r, bool exp8, const unsigned short* perm, std::vector<qe_vmm::Range>* xr, int hot, int numa) {
    const Shape& sh = *sg.c.shape;
    Card& k = sg.c;
    const int Er = sh.ER[r], Eb = Er / 32;
    l.ew1.rows = Er, l.ew1.nb = LAT / 32, l.ew2.rows = LAT, l.ew2.nb = Eb;
    for (Mat* m : {&l.ew1, &l.ew2}) {
        m->fmt = F4, m->tc = m == &l.ew2 ? 2 : 1;
        if (!xr) { m->p = k.mal<char>(m->bytes() * NEXP); continue; }
        xr->emplace_back();                                            // the first `hot` experts in VRAM (whole 2 MB chunks), the rest host memory mapped for this card
        qe_vmm::Range& g = xr->back();
        MCHECK(g.reserve(dev_of(r), m->bytes() * NEXP + (sh.swaps && m == &l.ew1 ? KEEP_VA : 0), 2u << 20, "mistral5 experts"), "card %d: cannot reserve an address range for the experts", r);
        const size_t nx = (m->bytes() * NEXP + g.chunk - 1) / g.chunk, nd = std::min(nx, (size_t)((m->bytes() * hot + g.chunk - 1) / g.chunk));
        const bool got = g.map_chunks(0, nd, k.s, nullptr, false);
        MCHECK(got || hot < NEXP, "card %d: cannot allocate the %d experts per layer in VRAM", r, hot);
        MCHECK(got, "card %d: no VRAM for %d experts per layer; set M5_COLD (experts per layer in host RAM) higher", r, hot);
        MCHECK(g.map_chunks(nd, nx, k.s, nullptr, false, numa), "card %d: no host memory (NUMA node %d) for %d experts per layer", r, numa, NEXP - hot);
        m->p = g.base, k.used += nd * g.chunk;
    }
    if (exp8) l.lo1 = k.mal<unsigned char>((u64)NEXP * Er + 4), l.lo2 = k.mal<unsigned char>((u64)NEXP * LAT);
    const int N = 64;
    for (int e0 = 0; e0 < NEXP; e0 += N) {
        auto T = [&](int e, const char* w, const char* what, long long a, long long b) { return ck.get(f + "experts." + std::to_string(perm ? perm[e0 + e] : e0 + e) + "." + w + "." + what, "U8", {a, b}).data; };
        std::vector<std::array<const char*, 4>> t(N);
        for (int e = 0; e < N; e++) t[e] = {T(e, "w1", "weight", 4096, 384), T(e, "w1", "weight_scale", 4096, 24), T(e, "w2", "weight", 768, 2048), T(e, "w2", "weight_scale", 768, 128)};
        sg.pack(F4, 1, LAT / 32, Er, N, l.ew1.p + e0 * l.ew1.bytes(), l.ew1.bytes(),
                [&](int e) { return Stager::Src{t[e][0] + (size_t)sh.ER0[r] * 384, 384, 384}; }, [&](int e) { return Stager::Src{t[e][1] + (size_t)sh.ER0[r] * 24, 24, 24}; });
        sg.pack(F4, 2, Eb, LAT, N, l.ew2.p + e0 * l.ew2.bytes(), l.ew2.bytes(),
                [&](int e) { return Stager::Src{t[e][2] + sh.ER0[r] / 2, 2048, (u64)Er / 2}; }, [&](int e) { return Stager::Src{t[e][3] + sh.ER0[r] / 32, 128, (u64)Eb}; });
    }
    if (!exp8) return;
    CU(cudaMemsetAsync(l.lo1 + (u64)NEXP * Er, 0, 4, k.s));
    k_pf_low<<<(NEXP * Er + 255) / 256, 256, 0, k.s>>>(l.ew1.p, l.ew1.bytes(), F4, Er, LAT / 32, l.lo1);
    k_pf_low<<<(NEXP * LAT + 255) / 256, 256, 0, k.s>>>(l.ew2.p, l.ew2.bytes(), F4C, LAT, Eb, l.lo2);
    CU(cudaGetLastError());
    unsigned wide = 0;
    CU(cudaMemcpyAsync(&wide, l.lo1 + (u64)NEXP * Er, 4, cudaMemcpyDeviceToHost, k.s));
    CU(cudaStreamSynchronize(k.s));
    MCHECK(!wide, "%s: %u rows of the experts' w1 have block scales more than 3 bits apart, too far for the fast mode's INT8 products: start this checkpoint in the original mode (M5_GDP=bf16)", f.c_str(), wide);
}

void Engine::Impl::load() {
    ck.reset(new SafeTensors);                             // open until load_own() has what it takes
    SafeTensors& st = *ck;
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(cfg.model)) if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    MCHECK(!files.empty(), "no .safetensors file in %s", cfg.model.c_str());
    for (auto& f : files) st.open(f);
    const TensorInfo& t = Ckpt{st}.get("tok_embeddings.weight", "BF16", {VOCAB, H});
    CU(cudaHostAlloc((void**)&emb, t.nbytes, cudaHostAllocPortable | cudaHostAllocMapped));
    par(8, [&](int i) { const size_t a = t.nbytes / 8 * i; memcpy((char*)emb + a, t.data + a, i == 7 ? t.nbytes - a : t.nbytes / 8); });
    if (cfg.mtp && cfg.mtp_basis == "weights") c[0].use(), dirs = mtp_directions(st);
    else if (cfg.mtp && cfg.mtp_basis != "full") {
        std::ifstream f(cfg.mtp_basis, std::ios::binary);
        dirs.resize((size_t)DR * H);
        f.read((char*)dirs.data(), dirs.size() * 2);
        MCHECK(f.good() && f.peek() == EOF, "%s: expected %zu bytes, %d directions in bf16", cfg.mtp_basis.c_str(), dirs.size() * 2, DR);
    }
    pins.room = (double)qe_hostmem::headroom(true), pins.taken = 0;   // once for all cards: they pin at once (load_pins.h)
#ifdef M5_XTAB                                            // the test build of the table: one map for all cards, every half in a slot but M5_XTAB_HOME of them, places shuffled by M5_XTAB_SEED (0: in order)
    {
        int nl = cfg.mtp != 0;
        for (const Block& b : blocks) nl += b.ffn == 'E';
        const int n = nl * NEXP * 2, home = std::clamp(env_int("M5_XTAB_HOME", 0), 0, n), seed = env_int("M5_XTAB_SEED", 1);
        xtab_init(nl, cfg.mtp != 0, n - home, env_int("M5_XTAB_COPY", 0), env_int("M5_XSPARE", 0), seed != 0, (unsigned)seed);
    }
#endif
    par(ng, [&](int r) { load_card(st, r); });
}
