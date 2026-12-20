// DSV4 engine: expert prediction and prefill expert plan. Lines 8125-8546 of src/dsv4/dsv4.cu before the R5 split.
// Holds: pred_on, dyn_route, spec_commit, fut_*, prefill interleave, host-expert prefetch (pfx_*), seed tier (st_*).
// A piece of engine.cu, included there inside namespace dsv4 after attention.cuh; not a standalone header.
static void dset(Card& c, int* dtab, int idx, int val);
static void draft_window(Engine* E);
static uint8_t* slot_ptr(Engine* E, int g);

// MoE (prefill: all rows on the GPU; decode: hot on the GPU, cold on the CPU lane) for xm = c.x [n] -> c.ao
static void dyn_update(Engine* E, Card& c, Layer& W, const int* ids, int n);
// expert prediction (L3 prefetch) is on for this pass shape; must match the forward's predictor condition
static bool pred_on(const Engine* E, int R) {
    return E->o.prefetch > 0 && R <= PRED_ROWS && (R == 1 || E->o.prefetch_mr);
}
// R11 early prediction of layer l (computed on layer l-1's owner at its routing): one row, same card as l-1
// [dsv4-dec1-pfmr] DSV4_EARLYMR=1 (gate): the early prediction also for verify passes of 2..PRED_ROWS rows
static const bool g_early_mr = getenv("DSV4_EARLYMR") != nullptr;
static const bool E_pfcov = getenv("DSV4_PFCOV") != nullptr;   // [dsv4-dec1-pfmr] coverage / window counters (host only)
// [dsv4-dec1-plate] DSV4_PREDLATE=1: the same-layer predictor joins the main stream only after its input read (its
// GEMV + routing on the side stream run beside the FFN boundary and the router; own buffers); its outputs feed only the
// host prefetch, so the model output is unchanged
static const bool g_plate = getenv("DSV4_PREDLATE") && atoi(getenv("DSV4_PREDLATE")) != 0;
static bool early_on(const Engine* E, int l, int R) {
    return E->o.pf_early > 0 && (R == 1 || (g_early_mr && R <= PRED_ROWS)) && pred_on(E, 1) && l > 0 && l < NL && E->L[l].card == E->L[l - 1].card;
}
// predicted cold experts of a pass, most rows first (an expert several rows share is read once and used by all)
static int pred_pick(Engine* E, Layer& W, int l, int R, CpuJob* xs, std::vector<int>& pref,
                     const volatile int* hp = nullptr, int nmax = -1);
// tier update after a layer's routing; in a DSpark verify pass it waits for the accepted length so that rejected
// draft rows never feed the scores or admissions (review r6 M1 / M2): spec_commit()
static void dyn_route(Engine* E, Card& c, Layer& W, int l, const int* ids, int R, const float* w) {
    int f[MAXR * TOPK];
    if (E->o.drop_w > 0) {   // R8 adaptive top-k: left-out choices (weight 0) are not uses (-1: skipped by dyn_update)
        for (int i = 0; i < R * TOPK; i++) f[i] = w[i] == 0.f ? -1 : ids[i];
        ids = f;
    }
    if (g_fut) {   // dsv4-fut: every row of the pass, the predictor's ids, the residency at this point
        std::lock_guard<std::mutex> lk(g_fut_mu);
        const int np = pred_on(E, R) && E->hpred ? R * TOPK : 0;
        auto& b = g_fut_buf;
        b.insert(b.end(), {1, l, R, E->pass_clock, E->dyn_clock, np});
        b.insert(b.end(), ids, ids + (size_t)R * TOPK);
        for (int i = 0; i < np; i++) b.push_back((int)E->hpred[l * PRED_STRIDE + i]);
        int32_t rs[NE / 32] = {}, pd[NE / 32] = {};
        for (int e = 0; e < NE; e++)
            if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0) rs[e >> 5] |= 1u << (e & 31);
        for (int pe : W.pend_e)
            if (pe >= 0) pd[pe >> 5] |= 1u << (pe & 31);
        b.insert(b.end(), rs, rs + NE / 32);
        b.insert(b.end(), pd, pd + NE / 32);
    }
    if (!E->use_cnt.empty()) {   // [dsv4-rel-gguf]: the learned expert profile (decode rows; saved now and then)
        auto& u = E->use_cnt[l];
        for (int i = 0; i < R * TOPK; i++)
            if (ids[i] >= 0 && ids[i] < NE) u[ids[i]] += 1.0;
        static long n0 = 0;
        if (l == 0 && ++n0 % 8192 == 0) gm_profile_save(E);
    }
    if (E->spec_defer && R > 1) E->spec_ids[l].assign(ids, ids + (size_t)R * TOPK);
    else dyn_update(E, c, W, ids, R * TOPK);
}
static void spec_commit(Engine* E, int rows) {
    for (int l = 0; l < NL; l++) {
        auto& v = E->spec_ids[l];
        if (v.empty()) continue;
        Layer& W = E->L[l];
        Card& c = E->cards[W.card];
        DCK(cudaSetDevice(c.dev));
        dyn_update(E, c, W, v.data(), std::min((int)v.size(), rows * TOPK));
        v.clear();
    }
}
// review r21 L8: the buffer goes to the current file once it holds 64 M words (256 MB), at a commit (whole records,
// a pass never splits); the file of one reset period is PREFIX_<k>.bin, appended until the next reset / destroy
static constexpr size_t FUT_FLUSH_WORDS = (size_t)64 << 20;
static bool g_fut_started = false;   // the current file has been written once (later writes append)
static void fut_write_locked() {   // g_fut_mu held
    if (g_fut_buf.empty()) return;
    char nm[512];
    snprintf(nm, sizeof nm, "%s_%d.bin", g_fut, g_fut_k);
    FILE* f = fopen(nm, g_fut_started ? "ab" : "wb");
    if (!f) {
        logf_("warning: future records: cannot open %s (%s): %zu words dropped\n", nm, strerror(errno), g_fut_buf.size());
    } else {
        const size_t w = fwrite(g_fut_buf.data(), 4, g_fut_buf.size(), f);
        if (fclose(f) != 0 || w != g_fut_buf.size())
            logf_("warning: future records: short write to %s (%zu of %zu words)\n", nm, w, g_fut_buf.size());
        else
            logf_("future records: %zu words -> %s\n", g_fut_buf.size(), nm);
        g_fut_started = true;
    }
    g_fut_buf.clear();
}
static void fut_commit(Engine* E, int R, int na, const int* rt, const int* at, int lk) {
    if (!g_fut) return;
    std::lock_guard<std::mutex> g(g_fut_mu);
    auto& b = g_fut_buf;
    b.insert(b.end(), {2, R, na, E->pass_clock, E->dyn_clock, E->pos, lk});
    b.insert(b.end(), rt, rt + R);
    b.insert(b.end(), at, at + na);
    if (b.size() >= FUT_FLUSH_WORDS) fut_write_locked();
}
static void fut_dump() {
    if (!g_fut) return;
    std::lock_guard<std::mutex> g(g_fut_mu);
    fut_write_locked();
    if (g_fut_started) g_fut_k++;
    g_fut_started = false;
}
// [dsv4-pf-ilv] staged / resident interleave: a card's processing order in which the staged experts keep their order
// (the 3-buffer copy ring hands them out in order) and resident ones run while the next staged copy is still in
// flight (before: all residents first, the links idle behind a full ring). A timing model only: the order never
// changes a sum (remote cards write per-expert rows; the owner adds in `order`), so the result is the same.
static const bool E_ilv_off = getenv("DSV4_NOILV") != nullptr;
// [dsv4-pf-mtq] the remote cards' prefill expert work enqueued by helper threads (the one host thread fed ~12 API
// calls per expert to all cards: ~25-30 ms per layer, as long as a card's expert math); DSV4_NOMTQ=1: one thread
static const bool E_mtq_off = getenv("DSV4_NOMTQ") != nullptr;
static const bool E_xqh_off = getenv("DSV4_NOXQH") != nullptr;   // [dsv4-pf8-xqh] (in moe_prefill)
static const bool E_xqh_ew = getenv("DSV4_XQH_EW") != nullptr;
static const bool E_xqh_pull = getenv("DSV4_XQH_PULL") != nullptr;   // the helpers pull the packed rows after c.ev (any n)
static const bool E_hsum_off = getenv("DSV4_NOHSUM") != nullptr;   // [dsv4-pf9-hsum] (in moe_prefill)
// the share of a helper's rows (its last experts) sent as rows after the dense sum (hides the sum's read at the tail), for
// chunks of < DSV4_HSUM_TMAXN rows (default 4096); larger chunks: dense sum only (gitlog 2nd net 1.642 / 1.664 s at tail 0,
// 1.612 / 1.629 at 0.12, 1.644 at 0.25; 10K 4.934 s at 0, 5.356 at 0.12, 5.542 at 0.25)
// [dsv4-pf15-hsred] the two helpers' dense sums combined on the helpers before the owner reads them: rows [0, n/2) on
// the second helper (S_b += S_a), rows [n/2, n) on the first (S_a += S_b), by chunks on their exchange streams, so the
// owner's inbound link carries one n x D fp32 sum instead of two (10K: 2 x 205 MB = ~16 ms per layer after the helpers
// end). Order-only: the owner adds (S_a + S_b) once instead of S_a, then S_b. DSV4_NOHSRED=1 off; DSV4_HSRED_NCH chunks
// per half (8)
static const bool E_hsred_off = getenv("DSV4_NOHSRED") != nullptr;
static const int E_hsred_nch = std::clamp(getenv("DSV4_HSRED_NCH") ? atoi(getenv("DSV4_HSRED_NCH")) : 8, 1, 64);
static const double E_hsum_tail = std::clamp(getenv("DSV4_HSUM_TAIL") ? atof(getenv("DSV4_HSUM_TAIL")) : 0.12, 0.0, 0.9);
static const int E_hsum_tmaxn = getenv("DSV4_HSUM_TMAXN") ? atoi(getenv("DSV4_HSUM_TMAXN")) : 4096;
static const bool E_lb_off = getenv("DSV4_NOLB") != nullptr;   // [dsv4-pf-lb] off: host experts balanced by bytes (R11)
static const cpu_set_t g_init_aff = [] {   // review pf M2: the allowed CPUs at load time (before the lane pins threads)
    cpu_set_t a;
    CPU_ZERO(&a);
    if (sched_getaffinity(0, sizeof a, &a) != 0) for (int k = 0; k < (int)sysconf(_SC_NPROCESSORS_ONLN); k++) CPU_SET(k, &a);
    return a;
}();
static void pf_helper_pin(const Engine* E, int i) {
    // review pf M2: a CPU of the allowed set outside the lane (CPUs 0 .. cpu_threads - 1) and not the enqueue thread's
    // (the last allowed one), counted from the top; none -> the allowed set minus the lane (or minus CPU 0).
    // With DSV4_NUMA_SHARD=1, take the dedicated helper CPUs reserved by the NUMA plan so they never collide with
    // lane workers, enq_th, srv, or DSV4_CPUPF_SMT workers.
    const cpu_set_t al = g_init_aff;   // (the caller is pinned to CPU 0: the process's mask from before any pinning)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    const NumaLanePlan& P = E->lane.numa_plan();
    if (P.active) {
        if ((int)P.pf_helper_cpus.size() > i) CPU_SET(P.pf_helper_cpus[i], &cs);
        else if (!P.pf_helper_cpus.empty()) for (int k : P.pf_helper_cpus) CPU_SET(k, &cs);
        else {
            const int w0 = P.worker_cpu.empty() ? 0 : P.worker_cpu[0];
            for (int k = 0; k < CPU_SETSIZE; k++)
                if (CPU_ISSET(k, &al) && k != w0) CPU_SET(k, &cs);
        }
        if (CPU_COUNT(&cs) == 0 || pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) logf_("warning: prefill helper thread pinning failed (it runs with the caller's mask)\n");
        }
        return;
    }
    const int t = E->o.cpu_threads;
    std::vector<int> fr;
    for (int k = CPU_SETSIZE - 1; k >= 0; k--)
        if (CPU_ISSET(k, &al) && k >= t) fr.push_back(k);
    if ((int)fr.size() > 1 + i) CPU_SET(fr[1 + i], &cs);   // fr[0]: the enqueue thread's CPU
    else if (!fr.empty()) for (int k : fr) CPU_SET(k, &cs);
    else for (int k = 1; k < CPU_SETSIZE; k++) if (CPU_ISSET(k, &al)) CPU_SET(k, &cs);
    if (CPU_COUNT(&cs) == 0 || pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) logf_("warning: prefill helper thread pinning failed (it runs with the caller's mask)\n");
    }
}
struct IlvModel {
    static constexpr double LBW = 25.0e6;   // link bytes per ms (25 GB/s measured while busy)
    static constexpr double DQ = 0.12;      // ms from an expert's start to its stage buffer free (dequant)
    static double comp(int m) { return 0.25 + 0.0008 * m; }   // ms per expert (run B samples, deq4)
    // review pf2 M1: a fused expert (fx_test: 52 us at m <= 8, 66 at 18, 99-115 at 33-64, 199-221 at 95-128) holds
    // its stage buffer until k_fx2 ends (stage free = its whole compute)
    static double comp_fx(int m) { return 0.05 + 0.0013 * m; }
    static bool fx(int m, XFmt f) { return !E_fx_off && m <= E_fx_max && fx_ok(f); }
    static double cost(int m, XFmt f) { return fx(m, f) ? comp_fx(m) : comp(m); }
    static double dq(int m, XFmt f) { return fx(m, f) ? comp_fx(m) : DQ; }
};
// rows[i] = the item's rows, fm[i] = its expert format (cost model only)
static std::vector<int> ilv_plan(const std::vector<char>& sg, const std::vector<size_t>& bytes, const std::vector<int>& rows,
                                 const std::vector<XFmt>& fm, double g0) {
    std::vector<int> S, R, out;
    for (int i = 0; i < (int)sg.size(); i++) (sg[i] ? S : R).push_back(i);
    std::vector<double> ready(S.size(), 0.0);
    double lf = 0;
    for (size_t j = 0; j < std::min<size_t>(NST, S.size()); j++) { lf += bytes[S[j]] / IlvModel::LBW; ready[j] = lf; }
    double g = g0;
    size_t js = 0, jr = 0;
    while (js < S.size() || jr < R.size()) {
        if (js < S.size() && (jr >= R.size() || ready[js] <= g)) {
            const int i = S[js];
            const double cs = std::max(g, ready[js]);
            g = cs + IlvModel::cost(rows[i], fm[i]);
            if (js + NST < S.size()) {
                lf = std::max(lf, cs + IlvModel::dq(rows[i], fm[i])) + bytes[S[js + NST]] / IlvModel::LBW;
                ready[js + NST] = lf;
            }
            js++;
            out.push_back(i);
        } else {
            const int i = R[jr++];
            g += IlvModel::cost(rows[i], fm[i]);
            out.push_back(i);
        }
    }
    return out;
}
__global__ void k_pert_scale(float* x, size_t n, float f) {   // [dsv4-pf2] DSV4_PERT
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) x[t] *= f;
}
// [dsv4-pf3-pfx] prefill: host experts copied while the owner runs the attention (the links idle ~1.1 s of 2.4 s at 2.5K).
// A predictor (the decode predictor's form: the FFN norm on h with this layer's attention pre mix, bf16 GEMM with the
// gate, top-6) counts the rows per expert; the host waits for the counts after enqueuing the attention and copies the
// predicted host experts of >= DSV4_PFX_MIN rows (default 32 since [dsv4-pf12-pfxmin]; 9 before) into slots at the top
// of each card's phase region, above what this chunk uses there, and (chunks >= DSV4_PFXB_MIN rows) in the borrowed
// prefetch arena ([dsv4-pf12-pfxb]). moe_prefill keeps the lb model's CPU set (exact) and places
// a prefetched expert on its slot's card (the card never changes a sum). DSV4_NOPFX=1 off; DSV4_PFX_MAX slots per card
// (default 64); DSV4_PFX_NMAX: chunks of more rows run without it unless the borrowed arena exists (default 6144);
// DSV4_PFXLOG=1: hits per layer
static const bool E_pfx_off = getenv("DSV4_NOPFX") != nullptr;
static const int E_pfx_max = std::clamp(getenv("DSV4_PFX_MAX") ? atoi(getenv("DSV4_PFX_MAX")) : 64, 0, 512);
// [dsv4-pf12-pfxmin]: default 32 (was 9; 2.5K sweep 9 / 16 / 24 / 32 / 48: 2nd 1.615 / 1.603 / 1.572 / 1.554 / 1.594 s)
static const int E_pfx_min = getenv("DSV4_PFX_MIN") ? atoi(getenv("DSV4_PFX_MIN")) : 32;
static const int E_pfx_nmax = getenv("DSV4_PFX_NMAX") ? atoi(getenv("DSV4_PFX_NMAX")) : 6144;
static const bool E_pfx_log = getenv("DSV4_PFXLOG") != nullptr;
__global__ void k_pfx_count(const int* ids, int m, int* cnt) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m) atomicAdd(cnt + ids[t], 1);
}
static bool pfx_on(const Engine* E, int n) {   // [dsv4-pf12-pfxb]: above PFX_NMAX only with the borrowed arena
    return !E_pfx_off && E_pfx_max > 0 && n > MAXR && (n <= E_pfx_nmax || E->cards[0].pfa) && E->o.pdist && E->asplit && E->cards.size() >= 3 &&
           !E->hostx && !E_lb_off && E->cards[0].big && !getenv("DSV4_PDCHK");
}
static uint8_t* pfx_slot(Card& k, size_t xb, int j) {   // [dsv4-pf12-pfxb]: slots past pf_np in the borrowed arena
    return j < k.pf_np ? (uint8_t*)k.phase + k.phase_bytes - (size_t)(j + 1) * xb : k.pfa + (size_t)(j - k.pf_np) * xb;
}
// phase bytes this chunk may use on card k during layer l (owner: the attention / indexer / Engram / MoE regions as laid
// out in create; another card: its distributed-prefill region for an estimated half of the routed rows; capacity is
// enforced in moe_prefill, which sends experts past it back to the owner)
static size_t pfx_bound(const Engine* E, int k, int l, int n) {
    const Layer& W = E->L[l];
    if (k == W.card) {
        const size_t att = (size_t)2 * 512 * 32768 * 4 + (size_t)512 * 8192 * 4;
        const size_t idx = idx_ws(E->o.maxctx);   // [dsv4-rel2-p1b]
        const size_t moe = (size_t)n * ((size_t)D * 2 + 2 * INTER * 4 + INTER * 4 + INTER * 2 + (size_t)D * 4);
        const size_t egb = (size_t)1024 * EG_ROWS * EG_HD * 4 + (size_t)1024 * (HC + 1) * D * 4;
        const size_t prd = (size_t)n * ((size_t)D * 6 + NE * 4 + TOPK * 8) + NE * 4 + 4096;
        return std::max({att + idx, egb, moe, prd, (size_t)n * D * 4 * 2}) + (16 << 20);
    }
    // [dsv4-pf4-asplit]: the attention split uses this card's attention region (q, o, o2) as the owner does (review pf4 L1:
    // only where it can run)
    const size_t att = pfas_may(E, l, n) ? (size_t)2 * 512 * 32768 * 4 + (size_t)512 * 8192 * 4 : 0;
    return std::max(att, (size_t)n * D * 2 + (size_t)n * TOPK / 2 * D * 4 + (size_t)n * (2 * INTER * 4 + INTER * 4 + INTER * 2)) +
           (16 << 20);
}
// on the owner's stream before the attention: counts of the predicted routing into E->h_pfcnt, then ev_pfp
static void pfx_predict(Engine* E, Card& c, const Layer& W, int n) {
    cudaStream_t st = c.st;
    float* xp = (float*)c.phase;                        // [n][D]
    bf16* xb = (bf16*)(xp + (size_t)n * D);             // [n][D]
    float* lg = (float*)(xb + (size_t)n * D);           // [n][NE]
    int* pid = (int*)(lg + (size_t)n * NE);             // [n][TOPK]
    float* pw = (float*)(pid + (size_t)n * TOPK);       // [n][TOPK]
    int* cnt = (int*)(pw + (size_t)n * TOPK);           // [NE]
    if (!E->h_pfcnt) DCK(cudaHostAlloc((void**)&E->h_pfcnt, NE * 4, cudaHostAllocPortable));
    if (!c.ev_pfp) DCK(cudaEventCreateWithFlags(&c.ev_pfp, cudaEventDisableTiming));
    if (!c.ev_stg) DCK(cudaEventCreateWithFlags(&c.ev_stg, cudaEventDisableTiming));
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.ffn_norm, n, xp);
    k_to_bf16s<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(xp, D, n, D, xb, D);
    gemm_bf16(c.blas, xb, D, W.gate_w, D, lg, NE, n, NE, D);
    k_route<<<cdiv((size_t)n * 32, 256), 256, 0, st>>>(lg, W.gate_b, n, pid, pw);
    DCK(cudaMemsetAsync(cnt, 0, NE * 4, st));
    k_pfx_count<<<cdiv((size_t)n * TOPK, 256), 256, 0, st>>>(pid, n * TOPK, cnt);
    DCK(cudaMemcpyAsync(E->h_pfcnt, cnt, NE * 4, cudaMemcpyDeviceToHost, st));
    DCK(cudaEventRecord(c.ev_pfp, st));
}
// slots each card may use for layer l (kc.pf_ns), events created; returns their sum (review pf3 L2: 0 = no predictor)
static int pfx_slots(Engine* E, int l, int n) {
    if (!E->pfx_xb) {   // slot size: the largest host expert of any layer (review pf3 M1: -1 = no host copy, skipped)
        for (int l2 = 0; l2 < NL; l2++)
            for (int e = 0; e < NE; e++)
                if (E->L[l2].hfmt[e] >= 0) E->pfx_xb = std::max(E->pfx_xb, expert_bytes((XFmt)E->L[l2].hfmt[e]));
        E->pfx_card.assign(NE, -1);
        E->pfx_j.assign(NE, -1);
    }
    if (!E->pfx_xb) return 0;
    int tot = 0;
    for (int k = 0; k < (int)E->cards.size(); k++) {
        Card& kc = E->cards[k];
        const size_t b = pfx_bound(E, k, l, n);
        kc.pf_np = kc.phase_bytes > b ? (int)std::min<size_t>(E_pfx_max, (kc.phase_bytes - b) / E->pfx_xb) : 0;
        kc.pf_ns = kc.pf_np + (kc.pfa ? (int)(kc.pfa_bytes / E->pfx_xb) : 0);
        if ((int)kc.pf_rdy.size() < kc.pf_ns) {
            DevGuard dg(kc.dev);
            while ((int)kc.pf_rdy.size() < std::max(E_pfx_max, kc.pf_ns)) {
                cudaEvent_t a, f;
                DCK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming));
                DCK(cudaEventCreateWithFlags(&f, cudaEventDisableTiming));
                kc.pf_rdy.push_back(a);
                kc.pf_fre.push_back(f);
            }
        }
        tot += kc.pf_ns;
    }
    return tot;
}
// after the attention is enqueued: wait for the counts, then copy the predicted host experts into the cards' slots
// (kc.pf_ns from pfx_slots = capacity; afterwards the slots that hold an expert)
static bool st_on(Engine* E, Layer& W);   // [d14-200-seedtier]
static void pfx_schedule(Engine* E, int l, int n) {
    (void)n;
    Layer& W = E->L[l];
    const int NC = (int)E->cards.size();
    std::fill(E->pfx_card.begin(), E->pfx_card.end(), -1);
    E->pfx_l = l;
    const size_t xb = E->pfx_xb;
    Card& c = E->cards[W.card];
    {
        DevGuard dg(c.dev);
        DCK(cudaEventSynchronize(c.ev_pfp));
    }
    const int* pc = E->h_pfcnt;
    std::vector<int> cand;
    for (int e = 0; e < NE; e++)   // (review pf3 M1: a host copy larger than the slot, e.g. a later FP4 swap copy, is skipped)
        if (pc[e] >= E_pfx_min && W.h_slot[e] < 0 && W.h_dslot[e] < 0 && (W.bor.empty() || !W.bor[e]) && W.hx[e] &&
            W.hfmt[e] >= 0 && expert_bytes((XFmt)W.hfmt[e]) <= xb)
            cand.push_back(e);
    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return pc[a] != pc[b] ? pc[a] > pc[b] : a < b; });
    // review pf3 L1: free pool slots take the prompt's most used streamed experts of the pool format (moe_prefill's
    // seeding, from the owner's stage buffer): the same number of the most predicted ones is left out
    if (E->o.dyn && !E->dyn_fp4 && !W.dpool.empty() && !st_on(E, W)) {   // [d14-200-seedtier] review L5: no W7 then
        int nfree = 0;
        for (size_t j = 0; j < W.dpool.size(); j++) nfree += W.dyn_e[j] < 0 && W.pend_e[j] == -1;
        if (nfree > 0) {
            std::vector<int> keep;
            for (int e : cand)
                if (nfree > 0 && W.hfmt[e] == pool_fmt(E, W.lid)) nfree--;
                else keep.push_back(e);
            cand.swap(keep);
        }
    }
    // the cards other than the owner first (the owner adds every expert's rows and computes its residents), round robin
    std::vector<int> used(NC, 0), seq;
    for (int k = 1; k < NC; k++) seq.push_back((W.card + k) % NC);
    seq.push_back(W.card);
    size_t ci = 0;
    for (int pass = 0; pass < 2 && ci < cand.size(); pass++)
        for (bool any = true; any && ci < cand.size();) {
            any = false;
            for (int k : seq) {
                if (ci >= cand.size()) break;
                if (pass == 0 && k == W.card) continue;   // the owner's slots only after the others are full
                Card& kc = E->cards[k];
                if (used[k] >= kc.pf_ns) continue;
                const int e = cand[ci++], j = used[k]++;
                any = true;
                E->pfx_card[e] = k;
                E->pfx_j[e] = j;
                DevGuard dg(kc.dev);
                DCK(cudaStreamWaitEvent(kc.cp, kc.pf_fre[j], 0));
                // the attention shares (P2P staging on the owner's critical path) go first: every card's copies wait for
                // them (owner only: 2nd gitlog 2.175 s; all cards: 2.135 s)
                // ([dsv4-pf12-pfxb]: starting them after the split's exchanges instead was slower, 10K 5.40 s; review pf12 L2)
                if (j == 0) DCK(cudaStreamWaitEvent(kc.cp, c.ev_stg, 0));
                if (pf_on()) pf_rec(E, k, 1, kc.cp, l, PK_CPWAIT);   // [dsv4-pf6-link]: the copy interval = the DMA only
                DCK(cudaMemcpyAsync(pfx_slot(kc, xb, j), W.hx[e], expert_bytes((XFmt)W.hfmt[e]), cudaMemcpyHostToDevice, kc.cp));
                if (pf_on()) pf_rec(E, k, 1, kc.cp, l, PK_COPY, -1, (double)expert_bytes((XFmt)W.hfmt[e]), -7, 1);   // sid -7: prefetch copy [dsv4-pf15-pfx]
                DCK(cudaEventRecord(kc.pf_rdy[j], kc.cp));
            }
        }
    for (int k = 0; k < NC; k++) E->cards[k].pf_ns = used[k];   // the slots holding experts (moe_prefill keeps them)
    DCK(cudaSetDevice(c.dev));
}
// [d14-200-seedtier] W13: the staged bytes src (stage buffer or prefetch slot, GGUF order, on card sc) of a planned
// seed into layer W's pool slot dpool[j] (any card: P2P when split). The copy runs on sc.cpd, forked from the compute
// stream s at this point, so the compute never waits for it; then the repack (DSV4_GQ8), cpd waiting for it. The
// caller forks after every read of src on s (dequant or fused kernels) and hands over the events that free src: they
// follow both those reads and the copy. moe_prefill joins every cpd into the owner's st and changes the tables after
// the helpers joined
// Review M1: the free events (frees[0 .. nf)) are recorded by seedtier::fork_copy on cpd right after the copy, before
// the repack (late only with DSV4_GQ8CHK, whose checker reads src after the pack)
// The repack (DSV4_GQ8) runs on the slot card's gq8s after the copy and nothing but the final join waits for it
// (seedtier::pack_on; spk[slot card] marks the cards to join), so the next seed copy on cpd and the stage ring do not
// queue behind it. With DSV4_GQ8CHK the checked path (gq8_in_peer: cpd waits for the pack, the checker reads after it)
static void st_copy(Engine* E, Layer& W, Card& sc, cudaStream_t s, int j, const uint8_t* src, const char* site,
                    const cudaEvent_t* frees, int nf, std::atomic<uint8_t>* spk) {
    Card& oc = E->cards[W.card];
    Card& dc = pool_card(E, oc, W.dpool[j]);
    uint8_t* dst = pool_slot_ptr(E, oc, W.lid, W.dpool[j]);
    DevGuard dg(sc.dev);
    if (!sc.ev_stf) DCK(cudaEventCreateWithFlags(&sc.ev_stf, cudaEventDisableTiming));
    if (!sc.ev_stp) DCK(cudaEventCreateWithFlags(&sc.ev_stp, cudaEventDisableTiming));
    DCK(seedtier::fork_copy(s, sc.ev_stf, sc.cpd, dst, src, expert_bytes(pool_fmt(E, W.lid)), frees, nf, g_gq8chk, [&] {
        if (!gq8_on(E)) return;
        if (g_gq8chk) {
            gq8_in_peer(E, W.lid, dc, dst, sc, sc.cpd, site, src);
            return;
        }
        DCK(seedtier::pack_on(sc.cpd, sc.ev_stp, dc.gq8s, [&](cudaStream_t ps) {
            DevGuard g(dc.dev);
            gq8_pack_expert(E->gg->fmt[W.lid], dst, true, ps);
        }));
        spk[&dc - E->cards.data()].store(1, std::memory_order_relaxed);
    }, E->vg_nopeer ? dc.dev : -1, sc.dev));   // [dsv4-vram-headroom] no peer access: a peer copy (VMM pool)
}
// [d14-200-seedtier] the layer's slots as the planner sees them: a slot may be (re)filled when it is free or holds an
// expert with a host copy that is not pinned and not in `busy` (read by this chunk); never a slot with a copy in
// flight, a borrowed / lent / spare slot (pend_e != -1)
static std::vector<seedtier::Slot> st_slots(Engine* E, Layer& W, const int* busy) {
    std::vector<seedtier::Slot> sl(W.dpool.size());
    for (size_t j = 0; j < W.dpool.size(); j++) {
        const int ve = W.dyn_e[j];
        sl[j].e = ve;
        sl[j].card = E->psplit ? gs_card(W.dpool[j]) : W.card;
        sl[j].ok = W.pend_e[j] == -1 &&
                   (ve < 0 || (W.hx[ve] && (W.pin.empty() || !W.pin[ve]) && (!busy || !busy[ve]) && (W.bor.empty() || !W.bor[ve])));
    }
    return sl;
}
static std::vector<float> st_scores(Engine* E, Layer& W) {
    std::vector<float> s(NE);
    for (int e = 0; e < NE; e++) s[e] = W.score[e] * powf(E->o.dyn_decay, (float)(E->dyn_clock - W.score_t[e]));
    return s;
}
// (a frozen tier, --dyn-window -1, stays frozen: the old free-slot seeding there, as with the flag off)
static bool st_on(Engine* E, Layer& W) {
    return g_seedtier && E->o.dyn && !E->dyn_fp4 && !W.dpool.empty() && E->o.dyn_window >= 0;
}
static int* st_hist(Engine* E, int l) {
    if (E->st_hist.size() != (size_t)NL * NE) E->st_hist.assign((size_t)NL * NE, 0);
    if (E->st_why.size() != (size_t)NL * NE) E->st_why.assign((size_t)NL * NE, 0);
    return E->st_hist.data() + (size_t)l * NE;
}
