// Inkling engine: slot pool fields and lazy (VMM) ring / pool backing. Lines 4622-4795 of src/inkling/ink.cu before the split.
// Holds: lz_nback, lazy_possible, lazy_forced, lz_sync, pool_map_to, pool_unmap_above, ring_map, ring_unmap, back_slot, unback_slot, pool_regrow and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after exchange_tp.inc; not a standalone header.
    // [ink-srv-pool] full-attention rows: one pool [NKV][POOL][HD] per application; slot sl holds [sbase, sbase + slim)
    // (its position sl's spos); the drafter's global layer the same interval of its own pool. Device tables of slot
    // offsets in HD-rows for the row-step kernels: rings (sl x NKV x RING), pool (sbase), drafter rings (sl x NKV x dcap)
    int POOL = 0;
    // [ink-kv-bits] the form of the pool's rows (INK_KV, kv_form.h): read once before the memory fit, the same on every rank. The
    // sliding layers' rings stay BF16 (a fixed size per slot). A packed form needs the tensor-core attention in decode and
    // prefill: with a check or an old form switched on the rows stay BF16 (one line says so)
    KvForm kf = KV_DEFAULT;
    void kv_form_init() {
        const char* v = getenv("INK_KV");   // K/V cache form: bf16, int8, k4, or the bits 16 / 8 / 4 (default: kv_form.h KV_DEFAULT, 8 bits)
        const KvForm* f = kv_form_find(v);
        std::string all;
        for (const KvForm& x : KV_FORMS) all += (all.empty() ? "" : ", ") + std::string(x.name) + " (" + std::to_string(x.bits) + ")";
        ICHECK(f, "INK_KV=%s is not known; the K / V formats are %s", v, all.c_str());
        const char* no = !f->packed() ? nullptr : tps && !tpc->pf_ok ? "the row-by-row prompt reading of this split of the cards" : !pfx || !pfat ? "INK_PFX=0 / INK_PFATT=0" : pcmp ? "INK_PATTN_CMP" : cmp_on ? "INK_ATTN_CMP" : ab ? "INK_AB" : nullptr;
        if (no && sh.rank == 0) fprintf(stderr, "[ink] WARNING: INK_KV=%s does not work with %s: the K / V cache stays BF16\n", f->name, no);
        const KvStart ks = kv_start(*f, no, o.pool_ask.c_str(), tpc ? tp_kv_heads(tpc->plan) : NKV);
        kf = ks.form;
        if (ks.rows > 0) o.pool = ks.rows;
    }
    std::vector<int> sbase, slim;
    int *SKO_R = nullptr, *SKO_G = nullptr, *SKO_DR = nullptr;
    // [dyn-slots-r4] lazy ring sets (dynamic slots; one card, the server's pool fit, INK_DYN_SLOTS / INK_SLOT_LAZY): every
    // sliding application's K / V ring buffer [slot][KV head][RING][HD] and every full application's pool [KV head][POOL][HD]
    // is a reserved VMM range (src/common/memory_vmm.h). Slot sl's ring set (its piece of every ring buffer) is mapped only while
    // the slot is backed; pool rows [0, lz_live) are mapped in every KV-head region (POOL = the reserve, a multiple of
    // lz_pg rows, so each head region is whole chunks). The load maps one ring set + every pool row (= what the fit
    // charged: lz_budget); a grow maps a ring set after giving back pool rows from the top (rows_at), a shrink the other
    // way round. Addresses never change, so graphs and the slot offset tables stay valid; the caller (C API) keeps every
    // slot interval below the rows it asks to give back. The drafter's global-layer pool and the per-slot drafter rings
    // stay allocated (small).
    bool lazy = false;
    int lz_pg = 0;                  // pool rows per chunk of one KV-head region
    size_t lz_gran = 0;             // VMM chunk (allocation granularity)
    size_t lz_piece = 0;            // one slot's piece of one ring buffer
    size_t lz_ringb = 0;            // one slot's ring set (every ring buffer)
    size_t lz_stepb = 0;            // lz_pg pool rows in every full buffer and KV head
    size_t lz_budget = 0;           // bytes mapped at load: one ring set + POOL rows (what grows trade between them)
    int lz_live = 0;                // pool rows mapped now
    long long lz_fit_rows = 0;      // the rows the fit charged (before the round-down to whole chunks): the budget's pool part
    std::vector<char> lz_back;      // per slot: its ring set mapped
    std::vector<qe_vmm::Range> lzR, lzP;   // ring buffers (K, V per sliding application), pool buffers (K, V per full one)
    long long lz_maps = 0, lz_unmaps = 0, lz_map_us = 0, lz_map_max_us = 0, lz_refused = 0, lz_pool_mb_out = 0;
    int lz_nback() const {
        int n = 0;
        for (char c : lz_back) n += c != 0;
        return lazy ? n : S;
    }
    // pool rows mapped with nb ring sets backed (all of POOL when not lazy)
    int rows_at(int nb) const { return lazy ? slotp::pool_rows_at(lz_budget, nb, lz_ringb, lz_stepb, lz_pg, POOL) : POOL; }
    // the possibility of lazy ring sets on this card (the fit asks before it charges one ring set)
    bool lazy_possible() {
        if (tps || (S <= 1 && !lazy_forced())) return false;
#ifdef _WIN32
        return false;   // (as the Qwen4 lazy blocks: device VMM under WDDM untested)
#else
        const char* d = getenv("INK_DYN_SLOTS");
        const char* f = getenv("FLASH_DYN_SLOTS");
        const char* z = getenv("INK_SLOT_LAZY");
        if ((d && *d && atoi(d) == 0) || (f && *f && atoi(f) == 0) || (z && *z && atoi(z) == 0)) return false;
        if (!qe_vmm::supported(dev)) return false;
        CUdevice cd;
        if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
        CUmemAllocationProp pr = {};
        pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pr.location.id = cd;
        size_t g = 0;
        if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
        const size_t piece = (size_t)nkvA() * RING * HD * 2;
        if (piece % g || g % kf.cb) return false;
        lz_gran = g;
        lz_pg = (int)(g / kf.cb);   // (packed forms: the scale plane, 2 to 11 % of a row, is allocated whole: its chunks would be 4 times as many rows)
        lz_piece = piece;
        int nring = 0, nfull = 0;
        for (int a = 0; a < NAPP; a++) (L[a < NL ? a : LOOP0 + (a - NL) % (LOOP1 - LOOP0)].full ? nfull : nring)++;
        lz_ringb = (size_t)nring * 2 * piece;
        lz_stepb = (size_t)nfull * 2 * nkvA() * g;
        return true;
#endif
    }
    bool lazy_forced() const {
        const char* z = getenv("INK_SLOT_LAZY");
        return z && *z && atoi(z) == 2;
    }
    void lz_sync() {   // nothing in flight reads what a map change gives back (the async snapshot copies included)
        ring_finalize();
        CU(cudaDeviceSynchronize());
    }
    // pool rows [0, rows) mapped in every head region (rows a multiple of lz_pg, <= POOL); stops at the first failure:
    // lz_live = the rows mapped in every region (a step mapped in some regions only is given back)
    void pool_map_to(int rows) {
        rows = std::min(rows, POOL) / lz_pg * lz_pg;
        const size_t cpr = (size_t)POOL / lz_pg;   // chunks per head region
        for (int r0 = lz_live; r0 < rows; r0 += lz_pg) {
            bool ok = true;
            for (auto& R : lzP)
                for (int h = 0; ok && h < nkvA(); h++) {
                    size_t add = 0;
                    const size_t c = slotp::head_chunk(h, cpr, r0, lz_pg);   // ([dyn-slots-r45fix] unit-tested)
                    ok = R.map_chunks(c, c + 1, st, &add, false);
                    dev_bytes += add;
                }
            if (!ok) {
                for (auto& R : lzP)
                    for (int h = 0; h < nkvA(); h++) {
                        const size_t c = slotp::head_chunk(h, cpr, r0, lz_pg);
                        dev_bytes -= R.release_chunks(c, c + 1);
                    }
                break;
            }
            lz_live = r0 + lz_pg;
        }
    }
    void pool_unmap_above(int rows) {   // (after lz_sync)
        rows = (rows + lz_pg - 1) / lz_pg * lz_pg;
        if (rows >= lz_live) return;
        const size_t cpr = (size_t)POOL / lz_pg;
        size_t fr = 0;
        for (auto& R : lzP)
            for (int h = 0; h < nkvA(); h++) fr += R.release_chunks(slotp::head_chunk(h, cpr, rows, lz_pg), slotp::head_chunk(h, cpr, lz_live, lz_pg));
        dev_bytes -= fr;
        lz_pool_mb_out += (long long)(fr >> 20);
        lz_live = rows;
    }
    bool ring_map(int sl) {
        const size_t pc = lz_piece / lz_gran;
        for (auto& R : lzR) {
            size_t add = 0;
            const bool ok = R.map_chunks(sl * pc, (sl + 1) * pc, st, &add, false);
            dev_bytes += add;
            if (!ok) return false;
        }
        return true;
    }
    void ring_unmap(int sl) {   // (after lz_sync)
        const size_t pc = lz_piece / lz_gran;
        for (auto& R : lzR) dev_bytes -= R.release_chunks(sl * pc, (sl + 1) * pc);
    }
    // slot sl's ring set mapped (the pool first gives back its rows above rows_at(backed + 1): the caller moved every slot
    // interval below them). false: no memory (the ring set's chunks are given back, the pool maps back what it can)
    bool back_slot(int sl) {
        ICHECK(sl >= 0 && sl < S, "back_slot %d of %d", sl, S);
        if (!lazy || lz_back[sl]) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const int nb = lz_nback();
        lz_sync();
        pool_unmap_above(rows_at(nb + 1));
        static const int fail_n = [] { const char* v = getenv("INK_TEST_SLOT_MAP_FAIL"); return v && *v ? atoi(v) : 0; }();
        static int tries = 0;
        const bool test_fail = fail_n > 0 && ++tries % fail_n == 0;   // (tests: every fail_n-th grow is refused after the pool gave back)
        if (test_fail || !ring_map(sl)) {
            ring_unmap(sl);
            pool_map_to(rows_at(nb));
            lz_refused++;
            return false;
        }
        lz_back[sl] = 1;
        const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        lz_maps++;
        lz_map_us += us;
        lz_map_max_us = std::max(lz_map_max_us, us);
        return true;
    }
    // slot sl's ring set given back to the pool (its rows mapped again up to rows_at(backed)); never the last backed one
    bool unback_slot(int sl) {
        ICHECK(sl >= 0 && sl < S, "unback_slot %d of %d", sl, S);
        if (!lazy || !lz_back[sl] || lz_nback() <= 1) return false;
        if (sl == cur)
            for (int k = 0; k < S; k++)
                if (k != sl && lz_back[k]) {
                    select(k);
                    break;
                }
        lz_sync();
        ring_unmap(sl);
        lz_back[sl] = 0;
        lz_unmaps++;
        pool_map_to(rows_at(lz_nback()));
        return true;
    }
    // the pool maps back the rows the backed ring sets leave (after a refused map under memory pressure); its rows now
    int pool_regrow() {
        if (lazy && lz_live < rows_at(lz_nback())) pool_map_to(rows_at(lz_nback()));
        return lazy ? lz_live : POOL;
    }
    void lz_need(const int* sl, int n) const {
        if (!lazy) return;
        for (int i = 0; i < n; i++) ICHECK(sl[i] >= 0 && sl[i] < S && lz_back[sl[i]], "slot %d has no ring set (not backed)", sl[i]);
    }
