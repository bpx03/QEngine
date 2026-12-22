// ---------------------------------------------------------------- Engram hashing & gathering

static void load_hash(Engine* E) {
    HashTabs& H = E->hash;
    H.tmap.assign(EG_LOOKUP, 0);
    for (int li = 0; li < EG_NL; li++) {
        const std::string n = "model.layers." + std::to_string(EG_LAYERS[li]) + ".engram_layer.lookup_table";
        DCHECK(E->stf.has(n), "engram: %s missing from checkpoint", n.c_str());
        const TensorInfo& t = E->stf.get(n);
        DCHECK(t.dtype == "I32" && t.shape.size() == 1 && t.shape[0] == EG_LOOKUP,
               "engram: %s bad shape/dtype", n.c_str());
        if (li == 0) memcpy(H.tmap.data(), t.data, (size_t)EG_LOOKUP * 4);
        else DCHECK(memcmp(H.tmap.data(), t.data, (size_t)EG_LOOKUP * 4) == 0,
                    "engram: lookup_table mismatch on layer %d", EG_LAYERS[li]);
    }
    H.pad = H.tmap[EG_PAD_ID];
    int32_t mx = 0;
    for (int i = 0; i < EG_LOOKUP; i++) {
        DCHECK(H.tmap[i] >= 0, "engram: negative lookup_table[%d]", i);
        if (H.tmap[i] > mx) mx = H.tmap[i];
    }
    DCHECK((int64_t)mx + 1 == EG_CVS, "engram: compressed vocab %lld != %lld", (long long)mx + 1, (long long)EG_CVS);
    for (int li = 0; li < EG_NL; li++) {
        int64_t run = 0;
        for (int o = 0; o < EG_NS; o++)
            for (int h = 0; h < EG_ROWS; h++) {
                H.primes[li][o][h] = EG_HEAD_VOCAB[li][o][h];
                H.offs[li][o * EG_ROWS + h] = run;
                run += EG_HEAD_VOCAB[li][o][h];
            }
        for (int k = 0; k < EG_NGRAM; k++) H.mult[li][k] = EG_MULT[li][k];
    }
}

static void eg_hash(const Engine* E, const std::vector<int>& toks, int i, int li, int64_t* out) {
    const HashTabs& H = E->hash;
    int64_t tk[EG_NGRAM];
    for (int sh = 0; sh < EG_NGRAM; sh++) {
        const int t = i - sh >= 0 ? toks[i - sh] : EG_PAD_ID;
        tk[sh] = (int64_t)H.tmap[t >= 0 && t < EG_LOOKUP ? t : EG_PAD_ID];
    }
    int64_t roll = tk[0] * H.mult[li][0];
    for (int k = 1; k < EG_NGRAM; k++) {
        roll ^= tk[k] * H.mult[li][k];
        for (int h = 0; h < EG_ROWS; h++)
            out[(k - 1) * EG_ROWS + h] = roll % H.primes[li][k - 1][h] + H.offs[li][(k - 1) * EG_ROWS + h];
    }
}

static void gather_engram_block(Engine* E, int li, int s_pos, int m) {
    const EgShared& EG = E->eg[li];
    constexpr int COLS = EG_NS * EG_ROWS;
    const int tot = m * COLS;
    int64_t small_rows[MAXR * COLS];
    std::vector<int64_t> big_rows;
    int64_t* rptr = small_rows;
    if (tot > MAXR * COLS) {
        big_rows.resize((size_t)tot);
        rptr = big_rows.data();
    }
    for (int i = 0; i < m; i++) {
        const int tok = E->toks[s_pos + i];
        EG.h_live[i] = (uint8_t)(tok < IMG_TOKEN && tok != EG_MASK_IDS[0] && tok != EG_MASK_IDS[1] && tok != EG_MASK_IDS[2]);
        eg_hash(E, E->toks, s_pos + i, li, rptr + (size_t)i * COLS);
    }
    const int ngt = std::max(1, std::min({16, E->plan.hw_threads, tot}));
    auto gather = [&, rptr](int w, int nw) {
        if (EG.is_i8) {
            const int8_t* tab = (const int8_t*)EG.tab;
            int8_t* dst = (int8_t*)EG.h_stage;
            const bool sc = EG.use_scale && EG.tscale && EG.h_sstage;
            for (int k = w; k < tot; k += nw) {
                const int64_t r = rptr[k];
                memcpy(dst + (size_t)k * EG_HD, tab + (size_t)r * EG_HD, (size_t)EG_HD);
                if (sc) EG.h_sstage[k] = EG.tscale[r];
            }
        } else {
            const bf16* tab = (const bf16*)EG.tab;
            bf16* dst = (bf16*)EG.h_stage;
            for (int k = w; k < tot; k += nw) {
                const int64_t r = rptr[k];
                memcpy(dst + (size_t)k * EG_HD, tab + (size_t)r * EG_HD, (size_t)EG_HD * 2);
            }
        }
    };
    if (ngt == 1) gather(0, 1);
    else E->eg_pool.run(ngt, gather);
}

void EgAsyncPrefetch::start(Engine* E, int s, int n) {
    if (active) wait_all();
    std::lock_guard<std::mutex> lk(mu);
    if (!th.joinable()) {
        quit = false;
        const std::vector<int> os_cpus = (E && E->cpu_lane_on) ? E->cpu_map.os_cpus : std::vector<int>{};
        th = std::thread([this, os_cpus] {
            if (!os_cpus.empty()) pin_current_thread_set(os_cpus);
            uint64_t my_job = 0;
            for (;;) {
                Engine* e_loc = nullptr;
                int s_loc = 0, n_loc = 0;
                {
                    std::unique_lock<std::mutex> ul(mu);
                    cv_go.wait(ul, [&] { return quit || job_id != my_job; });
                    if (quit) return;
                    my_job = job_id;
                    e_loc = cur_E;
                    s_loc = cur_s;
                    n_loc = cur_n;
                }
                for (int li = 0; li < EG_NL; li++) {
                    if (e_loc->eg[li].tab && e_loc->eg[li].h_stage)
                        gather_engram_block(e_loc, li, s_loc, n_loc);
                    {
                        std::lock_guard<std::mutex> ul(mu);
                        ready_l[li].store(my_job, std::memory_order_release);
                        if (li == EG_NL - 1) done_job = my_job;
                    }
                    cv_done.notify_all();
                }
            }
        });
    }
    cur_E = E;
    cur_s = s;
    cur_n = n;
    cur_job = ++job_id;
    active = true;
    cv_go.notify_one();
}

