// GLM engine: row-owner prefill (round 20), overlapped / pipelined layer forms, layer(). Lines 1963-2387 of src/glm/glm.cu before the split.
// Holds: Worker::own_ranges, Worker::own_ok, Worker::ar_own, GAg, g_st_release_sys, g_ld_acquire_sys, g_st_release_sys64, g_ld_acquire_sys64 and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace glm after exchange_ce.cuh; not a standalone header.
// ---------------------------------------------------------------- round 20: row-owner prefill ([glm-arch1-owner])
// Each prefill all-reduce block of nr rows has row owners (rows [nr g / ngpu, nr (g + 1) / ngpu) on card g, comm.cu).
// GLM_PF_OWN: the owner alone merges the block output into its rows of R, runs the next block's mHC (and the router),
// and sends xb (+ the routing) to the peers; the peers never touch R, post, comb, xf of rows they don't own.
std::vector<std::pair<int, int>> Worker::own_ranges(int T) const {
    std::vector<std::pair<int, int>> v;
    for (int r0 = 0; r0 < T; r0 += E->ar_rows) {
        const int nr = std::min(E->ar_rows, T - r0);
        const int ob = (int)((long)nr * p.rank / p.ngpu), oe = (int)((long)nr * (p.rank + 1) / p.ngpu);
        if (oe > ob) v.push_back({r0 + ob, oe - ob});
    }
    return v;
}
bool Worker::own_ok(int T) const {  // the same answer on every card (all ranks' ranges are checked)
    for (int i = 0; i < pn_n; i++) {
        const int n = pn_b[i + 1] - pn_b[i];
        for (int r0 = 0; r0 < n; r0 += E->ar_rows) {
            const int nr = std::min(E->ar_rows, n - r0);
            if (!rs_own_ok(E->comm, nr, H)) return false;
            for (int g = 0; g < p.ngpu; g++)
                if ((long)nr * (g + 1) / p.ngpu - (long)nr * g / p.ngpu <= MR) return false;
        }
    }
    for (int r0 = 0; r0 < T; r0 += mxa)  // MoE router / shared-expert chunks: the GEMM path (bf16 rows) only
        if (std::min(mxa, T - r0) <= MAXR) return false;
    for (int i = 0; i < pn_n; i++) if (pn_b[i + 1] - pn_b[i] <= MAXR) return false;
    return T > 0;
}
void Worker::ar_own(cudaStream_t s_, int T, bool ov) {
    for (int r0 = 0; r0 < T; r0 += E->ar_rows) {
        const int nr = std::min(E->ar_rows, T - r0);
        allreduce_rs_own(sum + (size_t)r0 * H, part + (size_t)r0 * H, nr, H, E->comm, p.rank, ctr, s_, ov);
    }
}
struct GAg {
    int n = 0;
    const char* src[4] = {};
    char* dst[4][4] = {};
    int rb[4] = {};
    unsigned* flag[4] = {};
};
__device__ __forceinline__ void g_st_release_sys(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned g_ld_acquire_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void g_st_release_sys64(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long g_ld_acquire_sys64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// owner rows [m rank / ngpu, m (rank + 1) / ngpu) of the arrays -> the same rows of every peer (P2P stores); the last
// block to finish fences, raises this card's flag on every peer and waits for every peer's flag (>= s: monotonic).
// Review r20-L1: a flag is one 64-bit word, the call number s and the call's tag (rows, count, arrays) written at once;
// a peer flag at exactly s must carry this card's tag, else the cards issue different allgather sequences (a host
// mismatch the count alone would hide): reported and trapped. A peer already past s is not checked (its word moved on).
// Review r20-L2: the wait is bounded by the collective watchdog (QE_COLL_TIMEOUT_MS) like the comm.cu waits.
__global__ void __launch_bounds__(512) k_ag_own(GAg a, int m, int rank, int ngpu, unsigned s, unsigned tag,
                                                unsigned* done) {
    const int ob = (int)((long)m * rank / ngpu), oe = (int)((long)m * (rank + 1) / ngpu);
    for (int j = 0; j < a.n; j++) {
        const int w = a.rb[j] / 16;
        for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
            const uint4* src = reinterpret_cast<const uint4*>(a.src[j] + (size_t)r * a.rb[j]);
            for (int i = threadIdx.x; i < w; i += blockDim.x) {
                const uint4 v = src[i];
                for (int g = 0; g < ngpu; g++)
                    if (g != rank) reinterpret_cast<uint4*>(a.dst[j][g] + (size_t)r * a.rb[j])[i] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x) return;
    __threadfence_system();
    if (atomicAdd(done, 1u) != gridDim.x - 1) return;
    *done = 0;
    __threadfence_system();
    const unsigned long long word = (unsigned long long)tag << 32 | s;
    for (int g = 0; g < ngpu; g++)
        if (g != rank) g_st_release_sys64(reinterpret_cast<unsigned long long*>(a.flag[g]) + rank, word);
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        const unsigned long long* f = reinterpret_cast<const unsigned long long*>(a.flag[rank]) + g;
        unsigned long long v = g_ld_acquire_sys64(f);
        for (unsigned ws = 0; (int)((unsigned)v - s) < 0; v = g_ld_acquire_sys64(f)) {
            __nanosleep(64);
            QE_WD_POLL(ws, kWdAllgather, g, s, (unsigned)v);
        }
        if ((unsigned)v == s && (unsigned)(v >> 32) != tag) {
            printf("[glm] owner allgather: card %d call %u tag %08x, card %d sent tag %08x (host call sequences differ)\n",
                   rank, s, tag, g, (unsigned)(v >> 32));
            __trap();
        }
    }
}
void Worker::ag_own(cudaStream_t s_, int r0, int T, int what, bool ov) {
    static const int ovb = env_int("GLM_OWN_AGB_OV", 4), fb = env_int("GLM_OWN_AGB", 32);
    for (int b0 = 0; b0 < T; b0 += E->ar_rows) {
        const int nr = std::min(E->ar_rows, T - b0);
        const size_t row = (size_t)r0 + b0;
        GAg a;
        auto add = [&](int k, int rb) {
            char* base[4] = {};
            for (int g = 0; g < p.ngpu; g++) {
                const Engine::OwnPtr& q = E->own_ptr[g];
                base[g] = k == 0 ? q.xb : k == 1 ? q.ids : k == 2 ? q.w : q.sum;
            }
            a.src[a.n] = base[p.rank] + row * rb;
            for (int g = 0; g < p.ngpu; g++) a.dst[a.n][g] = base[g] + row * rb;
            a.rb[a.n++] = rb;
        };
        if (what & 1) add(0, H * 2);
        if (what & 2) { add(1, TOPK * 4); add(2, TOPK * 4); }
        if (what & 4) add(3, H * 4);
        for (int g = 0; g < p.ngpu; g++) a.flag[g] = E->own_flag[g];
        const int nb = std::max(1, std::min(nr / p.ngpu, ov ? ovb : fb));
        // review r20-L1: the call's tag, the same on every card for the same logical call
        const unsigned tag = (unsigned)row * 2654435761u ^ (unsigned)nr * 40503u ^ (unsigned)what * 0x9E3779B9u;
        k_ag_own<<<nb, 512, 0, s_>>>(a, nr, p.rank, p.ngpu, ++ag_seq, tag, agdone);
        CUDA_CHECK(cudaGetLastError());
    }
}
void Worker::own_fin(int l, int blk, int T, bool mrg) {
    const Acts cur = *this;
    struct Swap {  // GLM_OWN_SIDE: every launch below goes to ost / cbo
        Worker& w; bool on; cudaStream_t s0; cublasHandle_t c0;
        Swap(Worker& w_, bool on_) : w(w_), on(on_), s0(w_.st), c0(w_.cb) { if (on) { w.st = w.ost; w.cb = w.cbo; } }
        ~Swap() { if (on) { w.st = s0; w.cb = c0; } }
    } sw(*this, E->own_side);
    const bool rt = blk == 1 && !L[l].dense;
    for (auto& o : own_ranges(T)) {
        view_from(*this, cur, o.first);
        const bool hm = mrg ? pmerge(l, blk, o.second) : false;
        mhc_pre(l, blk, o.second, hm);
        if (rt) {
            if (E->router_rb) router_rows(l, xf, o.second, d_ids, d_w);
            else {  // router logits in this view's part rows (free: the all-reduce read them; the MoE overwrites them)
                sgemm(L[l].router, xf, part, NE, o.second, H);
                route(part, L[l].rbias, d_ids, d_w, o.second, st);
            }
        }
    }
    static_cast<Acts&>(*this) = cur;
}

// prefill layer with the rows in halves A / B: A's attention all-reduce runs next to B's attention, and B's MoE
// all-reduce next to the next layer's A attention (all all-reduces in one order on the comm stream: same on every card)
void Worker::layer_ov(int l, int T, int n0) {
    const Acts base = *this;
    const int ha = (T / 2 + 63) / 64 * 64, hb = T - ha;
    auto V = [&](int r0) { view_from(*this, base, r0); };
    auto rec_wait = [&](cudaStream_t from, cudaStream_t to, cudaEvent_t e) {
        CUDA_CHECK(cudaEventRecord(e, from));
        CUDA_CHECK(cudaStreamWaitEvent(to, e, 0));
    };
    bool mixA = ov_mixA, mixB = false;
    auto attn = [&](int r0, int nt, bool hm) {
        V(r0);
        mhc_pre(l, 0, nt, hm);
        if (L[l].mla) mla(l, nt, n0 + r0);
        else kda(l, nt, n0 + r0);
    };
    attn(0, ha, mixA);
    rec_wait(st, cms, ev_c[0]);
    V(0); ar_on(cms, ha, true);
    CUDA_CHECK(cudaEventRecord(ev_c[1], cms));
    if (ov_pend) {  // the previous layer's half B: its MoE all-reduce ran next to A's attention above
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_c[3], 0));
        V(ha); mixB = pmerge(l, 0, hb);
        ov_pend = false;
    }
    attn(ha, hb, mixB);
    rec_wait(st, cms, ev_c[2]);
    V(ha); ar_on(cms, hb, true);
    CUDA_CHECK(cudaEventRecord(ev_c[3], cms));
    CUDA_CHECK(cudaStreamWaitEvent(st, ev_c[1], 0));
    V(0); const bool m1 = pmerge(l, 1, ha);
    CUDA_CHECK(cudaStreamWaitEvent(st, ev_c[3], 0));
    V(ha); pmerge(l, 1, hb);
    static_cast<Acts&>(*this) = base;
    mhc_pre(l, 1, T, m1);
    mlp(l, T);
    rec_wait(st, cms, ev_c[0]);
    V(0); ar_on(cms, ha, false);
    CUDA_CHECK(cudaEventRecord(ev_c[1], cms));
    V(ha); ar_on(cms, hb, true);
    CUDA_CHECK(cudaEventRecord(ev_c[3], cms));
    CUDA_CHECK(cudaStreamWaitEvent(st, ev_c[1], 0));
    V(0); ov_mixA = pmerge(l + 1, 0, ha);
    static_cast<Acts&>(*this) = base;
    ov_pend = true;
    ov_ha = ha;
    ov_T = T;
}
void Worker::ov_finish() {
    if (!ov_pend) return;
    const Acts base = *this;
    CUDA_CHECK(cudaStreamWaitEvent(st, ev_c[3], 0));
    view_from(*this, base, ov_ha);
    steer_w(E->nl - 1, 1, ov_T - ov_ha, cur_seq);  // [glm-steer] the last layer's MLP write
    glm::merge(R, post, comb, sum, ov_T - ov_ha, st, ssp);
    static_cast<Acts&>(*this) = base;
    ov_pend = false;
    ov_mixA = false;
}

void Worker::pn_split(int T) {
    // small edge parts: the exposed all-reduces per layer are the first part's (MoE) and the last part's (attention);
    // the middle in even parts of <= mxa rows (GLM_PF_EDGE=0: even parts only)
    std::vector<int> sz;
    const int e = E->pf_edge;
    std::vector<int> head, tail;
    // measured: edges help at 8K (2,361 -> 2,404 tok/s) and cost at 32K (3,285 -> 3,201: more parts, more indexer
    // exchanges): only for windows below 3 parts
    if (e > 0 && T >= 4 * e && T < 3 * E->pf_part) { head = {e}; tail = {e}; }
    else if (E->pf_head > 0 && T >= 3 * E->pf_part) head = {E->pf_head};  // a small first part: its MoE AR is exposed
    int mid = T;
    for (int x : head) mid -= x;
    for (int x : tail) mid -= x;
    if (!tail.empty()) { tail.back() += mid % 64; mid -= mid % 64; }  // only the last part may end off the 64 grid
    const int nm = std::max(head.empty() ? 2 : 1, (mid + mxa - 1) / mxa);
    sz = head;
    int done = 0;
    for (int i = 0; i < nm; i++) {
        const int nx = i + 1 == nm ? mid : std::min(mid, (int)(((long)mid * (i + 1) / nm + 63) / 64 * 64));
        sz.push_back(nx - done);
        done = nx;
    }
    for (int x : tail) sz.push_back(x);
    CHECK((int)sz.size() <= PNMAX, "pn_split: %d parts", (int)sz.size());
    pn_n = (int)sz.size();
    pn_b[0] = 0;
    for (int i = 0; i < pn_n; i++) {
        pn_b[i + 1] = pn_b[i] + sz[i];
        CHECK(sz[i] > 0 && sz[i] <= mxa && (i + 1 == pn_n || pn_b[i + 1] % 64 == 0), "pn_split %d %d", T, mxa);
    }
    CHECK(pn_b[pn_n] == T, "pn_split sum");
}
// prefill window in parts (round 10, P-1 / P-3): part i's attention all-reduce runs next to part i + 1's attention;
// the MoE runs once over the whole window (one pass over the cold experts) and its all-reduce goes out per part, each
// next to the next layer's attention of the earlier parts. Exposed per layer: the last part's attention AR and the
// first part's MoE AR (those two run with all comm blocks). All all-reduces in one order on cms on every card.
void Worker::layer_pn(int l, int T, int n0) {
    // the layer's cold experts start crossing PCIe with the attention (GLM_PF_RING_EARLY=1) or with the MoE (0)
    if (sr_early) sr_start(l);
    const Acts base = *this;
    const int n = pn_n;
    const int* b = pn_b;
    auto V = [&](int i) { view_from(*this, base, b[i]); };
    auto rows = [&](int i) { return b[i + 1] - b[i]; };
    auto ar_part = [&](int i, cudaEvent_t done, bool ov) {
        CUDA_CHECK(cudaEventRecord(ev_ps[i], st));
        CUDA_CHECK(cudaStreamWaitEvent(cms, ev_ps[i], 0));
        V(i);
        if (own) ar_own(cms, rows(i), ov);
        else ar_on(cms, rows(i), ov);
        CUDA_CHECK(cudaEventRecord(done, cms));
    };
    // round 20 (owner mode): own rows finished on st, then sent to the peers on ags; ev = the rows complete here
    auto own_send = [&](int i, int what, bool ov, cudaEvent_t ev) {
        CUDA_CHECK(cudaEventRecord(ev, st));
        CUDA_CHECK(cudaStreamWaitEvent(ags, ev, 0));
        ag_own(ags, b[i], rows(i), what, ov);
        CUDA_CHECK(cudaEventRecord(ev, ags));
    };
    auto post_attn = [&](int i) {  // merge of part i's attention output + its MLP-block mHC
        V(i);
        if (own && E->own_side) {  // ost: after this part's attention all-reduce, next to st's next attention
            CUDA_CHECK(cudaStreamWaitEvent(ost, ev_pa[i], 0));
            own_fin(l, 1, rows(i), true);
            CUDA_CHECK(cudaEventRecord(ev_om[i], ost));
            CUDA_CHECK(cudaStreamWaitEvent(ags, ev_om[i], 0));
            ag_own(ags, b[i], rows(i), L[l].dense ? 1 : 3, true);
            CUDA_CHECK(cudaEventRecord(ev_om[i], ags));
            return;
        }
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_pa[i], 0));
        if (own) {
            own_fin(l, 1, rows(i), true);
            own_send(i, L[l].dense ? 1 : 3, true, ev_om[i]);
            return;
        }
        const bool hm = pmerge(l, 1, rows(i));
        mhc_pre(l, 1, rows(i), hm);
    };
    // measured: 32K 3,387 -> 3,443; 8K / 16K -4 / -2 % (the recurrence slows 0.85 -> 1.23 s next to the GEMMs, and
    // the second scratch set lends more slots): windows >= 24K only
    const bool kov = !L[l].mla && E->pf_kov && mxa < mx && T >= 24576 && mx >= 24576;
    unsigned own_sent = 0;
    auto pre_attn = [&](int i) {
        V(i);
        bool hm = false;
        if (pn_pend) {  // the previous layer's MoE output of these rows
            if (own) {
                // GLM_OWN_LA=1: part i + 1's owner work and send are queued before part i's attention (its send runs
                // next to that attention); the order on st is the same on every card
                auto fin_send = [&](int k) {
                    if (k >= n || own_sent >> k & 1) return;
                    V(k);
                    if (E->own_side) {  // ost: after this part's MoE all-reduce; st only waits for the rows
                        CUDA_CHECK(cudaStreamWaitEvent(ost, ev_pm[k], 0));
                        own_fin(l, 0, rows(k), true);
                        CUDA_CHECK(cudaEventRecord(ev_of[k], ost));
                        CUDA_CHECK(cudaStreamWaitEvent(ags, ev_of[k], 0));
                        ag_own(ags, b[k], rows(k), 1, E->own_agov);
                        CUDA_CHECK(cudaEventRecord(ev_oa[k], ags));
                    } else {
                        CUDA_CHECK(cudaStreamWaitEvent(st, ev_pm[k], 0));
                        own_fin(l, 0, rows(k), true);
                        own_send(k, 1, E->own_agov, ev_oa[k]);
                    }
                    own_sent |= 1u << k;
                };
                fin_send(i);
                if (E->own_la) fin_send(i + 1);
                V(i);
                CUDA_CHECK(cudaStreamWaitEvent(st, ev_oa[i], 0));
                return;
            }
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_pm[i], 0));
            hm = pmerge(l, 0, rows(i));
        }
        mhc_pre(l, 0, rows(i), hm);  // (layer 0: every card computes every row from the embedding)
    };
    if (kov) {  // KDA: part i's recurrence (gst) next to part i + 1's projections / prep and part i - 1's output (st)
        auto fin = [&](int i) {
            V(i);
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_kb[i & 1], 0));
            kda_b(l, rows(i), i & 1);
            ar_part(i, ev_pa[i], i + 1 < n);
            if (i > 0) post_attn(i - 1);
        };
        for (int i = 0; i < n; i++) {
            pre_attn(i);
            kda_a(l, rows(i), i & 1);
            CUDA_CHECK(cudaEventRecord(ev_ka[i & 1], st));
            CUDA_CHECK(cudaStreamWaitEvent(krst, ev_ka[i & 1], 0));
            kda_r(l, rows(i), i & 1, krst);
            CUDA_CHECK(cudaEventRecord(ev_kb[i & 1], krst));
            if (i > 0) fin(i - 1);
        }
        fin(n - 1);
    } else {
        for (int i = 0; i < n; i++) {
            pre_attn(i);
            if (L[l].mla) mla(l, rows(i), n0 + b[i]);
            else kda(l, rows(i), n0 + b[i]);
            ar_part(i, ev_pa[i], i + 1 < n);
            if (i > 0) post_attn(i - 1);
        }
    }
    post_attn(n - 1);
    pn_pend = false;
    if (L[l].dense) {
        for (int i = 0; i < n; i++) {
            V(i);
            if (own) CUDA_CHECK(cudaStreamWaitEvent(st, ev_om[i], 0));
            mlp(l, rows(i));
            ar_part(i, ev_pm[i], i > 0);
        }
    } else {
        static_cast<Acts&>(*this) = base;
        if (own) for (int i = 0; i < n; i++) CUDA_CHECK(cudaStreamWaitEvent(st, ev_om[i], 0));
        own_routed = own;
        mlp(l, T);
        own_routed = false;
        for (int i = 0; i < n; i++) ar_part(i, ev_pm[i], i > 0);
    }
    static_cast<Acts&>(*this) = base;
    pn_pend = true;
}
void Worker::pn_finish() {
    if (!pn_pend) return;
    const Acts base = *this;
    if (own) {  // round 20: owners merge + final norm their rows, then the hidden rows (sum) go to the peers; xb = bf16(sum)
        for (int i = 0; i < pn_n; i++) {
            const int n = pn_b[i + 1] - pn_b[i];
            view_from(*this, base, pn_b[i]);
            const Acts cur = *this;
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_pm[i], 0));
            for (auto& o : own_ranges(n)) {
                view_from(*this, cur, o.first);
                steer_w(E->nl - 1, 1, o.second, cur_seq);  // [glm-steer] the last layer's MoE write (own rows)
                glm::merge(R, post, comb, sum, o.second, st, ssp);
                glm::final_norm(R, this->final_norm, xb, sum, o.second, st);
            }
            CUDA_CHECK(cudaEventRecord(ev_om[i], st));
            CUDA_CHECK(cudaStreamWaitEvent(ags, ev_om[i], 0));
            ag_own(ags, pn_b[i], n, 4, false);
            CUDA_CHECK(cudaEventRecord(ev_om[i], ags));
        }
        static_cast<Acts&>(*this) = base;
        for (int i = 0; i < pn_n; i++) CUDA_CHECK(cudaStreamWaitEvent(st, ev_om[i], 0));
        f2b(sum, xb, (size_t)pn_b[pn_n] * H, st);
        pn_pend = false;
        return;
    }
    for (int i = 0; i < pn_n; i++) {
        view_from(*this, base, pn_b[i]);
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_pm[i], 0));
        steer_w(E->nl - 1, 1, pn_b[i + 1] - pn_b[i], cur_seq);  // [glm-steer] the last layer's MoE write
        glm::merge(R, post, comb, sum, pn_b[i + 1] - pn_b[i], st, ssp);
    }
    static_cast<Acts&>(*this) = base;
    pn_pend = false;
}

void Worker::layer(int l, int T, int n0) {
    mhc_pre(l, 0, T, l > 0 && pf_lmix);  // pf_lmix: the previous layer's merge left the mixes
    if (L[l].mla) mla(l, T, n0);
    else kda(l, T, n0);
    allreduce(T);
    const bool m1 = pmerge(l, 1, T);
    mhc_pre(l, 1, T, m1);
    mlp(l, T);
    allreduce(T);
    pf_lmix = pmerge(l + 1, 0, T);
}

