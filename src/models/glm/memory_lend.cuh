// GLM decode step: prefill buffers lent from the slab tail, MLA pages. Lines 2084-2347 of src/glm/glm_step.cu before the split.
// Holds: Engine::coord_idle, Engine::lend_slots, Engine::upload_tables, Engine::lend, Engine::unlend, Engine::reseed, Engine::fill_slots and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm after sample.cuh; not a standalone header.
// ---------------------------------------------------------------- prefill buffers lent from the slab tail

void Engine::coord_idle() {
    if (!coord.joinable()) return;
    while (coord_done.load(std::memory_order_acquire) != (unsigned)steps_issued) _mm_pause();
}
int Engine::lend_slots(int rows) {
    int n = 0;
    for (auto& w : W) n = std::max(n, (int)((w->pf_bytes(rows) + w->sl.bytes - 1) / w->sl.bytes));
    return n;
}
void Engine::upload_tables() {
    std::vector<int> tab(slot_of);
    if (mtp) for (int e = 0; e < NE; e++) tab[(size_t)MTP_L * NE + e] = e;
    run_all([&](Worker& w) {
        CUDA_CHECK(cudaMemcpyAsync(w.slots_all, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, w.cst));
        CUDA_CHECK(cudaStreamSynchronize(w.cst));
    });
}
void Engine::lend(int rows) {
    CHECK(!lent, "lend: already lent");
    coord_idle();
    const int ns = (int)slot_owner.size();
    const int n = lend_slots(rows);
    CHECK(n <= ns, "lend %d of %d slots", n, ns);
    slot_pre = slot_of;  // residency before the lend (prefill skip rule)
    // round 18: a lend from the seeded state (GLM_DET) re-seeds the seed's own owners, so the cache after any number of
    // prefill windows / forwards is the seed again (a split prefill and a resumed one decode from the same state)
    lend_canon = det && !det_dirty && !det_pending && canon_now();
    const int hi = lend_top();  // round 26: the slots below the MLA region (GLM_MLA_POS=0: the slab's end)
    CHECK(n <= hi, "lend %d of %d slots below the MLA cache", n, hi);
    for (int s = hi - n; s < hi; s++) {
        const int k = slot_owner[s];
        if (k >= 0) slot_of[k] = -1;
        slot_owner[s] = -1;
    }
    free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return s >= hi - n && s < hi; }),
                     free_slots.end());
    upload_tables();
    lent = n;
    const int s0 = hi - n;
    run_all([&](Worker& w) { w.use_pf(w.slab + (size_t)s0 * w.sl.bytes, rows); });
    for (int g = 0; g < ngpu; g++) {  // round 20: owner mode writes into the peers' window rows (P2P)
        Worker& w = *W[g];
        own_ptr[g] = OwnPtr{(char*)w.xb, (char*)w.sum, (char*)w.d_ids, (char*)w.d_w};
        own_flag[g] = w.agf;
    }
}
void Engine::unlend() {
    if (!lent) return;
    run_all([&](Worker& w) {
        CUDA_CHECK(cudaStreamSynchronize(w.st));
        w.use_dec();
    });
    const int ns = (int)slot_owner.size(), hi = lend_top(), s0 = hi - lent;
    if (lend_canon) {  // round 18: back to the seed exactly (the prefill admits nothing outside the lent tail)
        bool same = true;
        for (int q = 0; q < ns && same; q++)
            if (q < s0 || q >= hi) same = slot_owner[q] == (slot_mla[q] ? -1 : canon_owner[q]);
        if (same) {
            std::vector<std::pair<int, int>> sk;
            for (int q = s0; q < hi; q++) {
                slot_owner[q] = canon_owner[q];
                if (canon_owner[q] >= 0) {
                    slot_of[canon_owner[q]] = q;
                    sk.push_back({q, canon_owner[q]});
                }
            }
            free_slots = canon_free;
            if (mla_pos)
                free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return slot_mla[s] != 0; }),
                                 free_slots.end());
            reseed(sk);
            lent = 0;
            slot_pre.clear();
            lend_canon = false;
            return;  // det_dirty stays false: nothing moved since the seed
        }
    }
    lend_canon = false;
    // re-seed: the highest decayed counts among the non-resident experts
    std::vector<std::pair<float, int>> v;
    for (int l = 3; l < nl; l++)
        for (int e = 0; e < NE; e++) {
            const int key = l * NE + e;
            if (slot_of[key] < 0) v.push_back({score[key], key});
        }
    const int nseed = std::min<int>(lent, (int)v.size());
    std::partial_sort(v.begin(), v.begin() + nseed, v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<std::pair<int, int>> sk(nseed);
    for (int i = 0; i < nseed; i++) {
        slot_owner[s0 + i] = v[i].second;
        slot_of[v[i].second] = s0 + i;
        sk[i] = {s0 + i, v[i].second};
    }
    for (int s = s0 + nseed; s < hi; s++) free_slots.push_back(s);
    reseed(sk);
    lent = 0;
    slot_pre.clear();
    det_dirty = true;  // round 17: the re-seed may place other experts than the lend evicted
}
// round 27 ([glm-r27-reseed]): the re-seed after a prefill runs in the background, as det_restore's copies: the copies
// and the slot-table upload go on the copy streams, and the next verify / forward / page change joins them in det_wait
// (same final state; the prefill's TTFT no longer holds 0.03-0.13 s of copies). GLM_RESEED_ASYNC=0: synchronous.
void Engine::reseed(const std::vector<std::pair<int, int>>& sk) {
    static const bool async = env_int("GLM_RESEED_ASYNC", 1) != 0;
    if (!async) { fill_slots(sk); upload_tables(); return; }
    det_wait();  // review r27 L1: det_tab is not rewritten under an earlier upload from it
    fill_slots(sk, false);
    const size_t nt = slot_of.size();
    if (!det_tab) CUDA_CHECK(cudaHostAlloc(&det_tab, nt * 4, cudaHostAllocPortable));
    memcpy(det_tab, slot_of.data(), nt * 4);
    if (mtp) for (int e = 0; e < NE; e++) det_tab[(size_t)MTP_L * NE + e] = e;
    run_all([&](Worker& w) { CUDA_CHECK(cudaMemcpyAsync(w.slots_all, det_tab, nt * 4, cudaMemcpyHostToDevice, w.cst)); });
    det_pending = true;
}
void Engine::fill_slots(const std::vector<std::pair<int, int>>& sk, bool sync) {
    if (sk.empty()) return;
    run_all([&](Worker& w) {
        for (size_t i = 0; i < sk.size(); i++) {
            const int l = sk[i].second / NE, e = sk[i].second % NE;
            const char* src = hx_layer[l] + (size_t)e * hxl.stride + hxl.off[w.p.rank];
            const SliceL& hs = hxl.lay(hx_layer[l] + (size_t)e * hxl.stride, w.p.rank);
            const int j = (int)(i % Worker::NLAND);
            CUDA_CHECK(cudaStreamWaitEvent(w.dmst, w.ev_lfree[j], 0));
            CUDA_CHECK(cudaMemcpyAsync(w.land[j], src, hs.bytes, cudaMemcpyHostToDevice, w.dmst));
            CUDA_CHECK(cudaEventRecord(w.ev_land[j], w.dmst));
            CUDA_CHECK(cudaStreamWaitEvent(w.cst, w.ev_land[j], 0));
            untile(w.land[j], w.slab + (size_t)sk[i].first * w.sl.bytes, w.sl, 64, w.cst, &hs);
            CUDA_CHECK(cudaEventRecord(w.ev_lfree[j], w.cst));
        }
        if (sync) CUDA_CHECK(cudaStreamSynchronize(w.cst));
    });
}
// round 26 ([glm-p3-mlapos]) ------------------------------------------------ MLA cache pages in the slab
int Engine::mla_page_rows(int rows) const {
    const long r = ((long)std::max(0, rows) + 64 + mla_pg - 1) / mla_pg * mla_pg;  // + 64: verify rows and MTP passes
    return (int)std::min<long>(r, ctx);
}
std::vector<char> Engine::mla_mask(int rows) const {
    std::vector<char> m(slot_owner.size(), 0);
    if (!mla_pos || rows <= 0) return m;
    const size_t kb = (size_t)rows * mla_nl * kvf.lat_b, pb = (size_t)(rows / POOL + 1) * mla_nl * kvf.key_b;
    for (auto& w : W) {
        const size_t sb = w->sl.bytes, base = w->mla_off;
        auto mark = [&](size_t a, size_t b) {  // bytes [a, b) of the slab
            for (size_t s = a / sb; s * sb < b && s < m.size(); s++) m[s] = 1;
        };
        mark(base, base + kb);
        mark(base + mla_kcb, base + mla_kcb + pb);
    }
    return m;
}
bool Engine::canon_now() const {
    if (canon_owner.size() != slot_owner.size()) return false;
    for (size_t s = 0; s < slot_owner.size(); s++)
        if (slot_owner[s] != (slot_mla[s] ? -1 : canon_owner[s])) return false;
    return true;
}
// Take or release pages so that exactly mla_page_rows(rows) rows are held. Taking evicts the experts under the new
// rows (they become cold); releasing gives the slots back: from the seeded state (GLM_DET, nothing moved since) their
// seed owners are copied in, so the cache is again "seed minus the held pages", else they join the free list. The
// caller guarantees that the released rows are not live (ck_prefill / reset: rows past pos are dead by then).
void Engine::mla_set(int rows) {
    if (!mla_pos || slot_owner.empty()) return;
    const int want = mla_page_rows(rows);
    if (want == mla_rows) return;
    CHECK(!lent, "MLA pages change while the prefill set is lent");
    const std::vector<char> nm = mla_mask(want);
    if (nm == slot_mla) { mla_rows = want; return; }  // review r26 L2: the new rows lie under slots already held
    bg_flush();  // as det_restore: queued boundary copies issued and landed before slots change hands
    coord_idle();
    det_wait();
    run_all([&](Worker& w) {
        CUDA_CHECK(cudaStreamSynchronize(w.st));
        if (w.bst) CUDA_CHECK(cudaStreamSynchronize(w.bst));
    });
    std::fill(bg_pend.begin(), bg_pend.end(), 0);
    bg_pl.clear();
    bg_qprev.clear();
    const bool canon = det && !det_dirty && !canon_owner.empty() && canon_now();
    std::vector<std::pair<int, int>> sk;
    const int ns = (int)slot_owner.size();
    for (int s = 0; s < ns; s++) {
        if (nm[s] && !slot_mla[s]) {  // take
            const int k = slot_owner[s];
            if (k >= 0) slot_of[k] = -1;
            slot_owner[s] = -1;
            st_mla_take++;
        } else if (!nm[s] && slot_mla[s]) {  // release
            st_mla_rel++;
            if (canon && canon_owner[s] >= 0) {
                slot_owner[s] = canon_owner[s];
                slot_of[canon_owner[s]] = s;
                sk.push_back({s, canon_owner[s]});
            } else if (!canon) free_slots.push_back(s);
        }
    }
    slot_mla = nm;
    mla_rows = want;
    if (canon) {
        free_slots = canon_free;
        free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return slot_mla[s] != 0; }),
                         free_slots.end());
    } else free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return slot_mla[s] != 0; }),
                            free_slots.end());
    fill_slots(sk);
    upload_tables();
}

// round 17 (GLM_DET): back to the cache state right after the seed. Only the slots whose expert changed are copied;
// the decayed counts, the free list and the victim sampler's rng return too, so every sequence starts from exactly
// the state a fresh engine has. Run in the background when a sequence ends (seq_end: server release, generate end;
// the copies run on the copy streams and the next forward / verify joins them in det_wait), else at the next start
// (reset, or spec_start on prefix reuse) when the state is still dirty. The coordinator is idle and nothing is lent.
void Engine::det_restore(bool async) {
    if (!det || canon_owner.empty() || lent || !det_dirty) return;
    bg_flush();  // review r17 L2: a queued boundary batch is issued (and synchronised below) before the slots are rewritten
    coord_idle();
    det_wait();
    run_all([&](Worker& w) {  // background / boundary admission copies into the slab have landed
        CUDA_CHECK(cudaStreamSynchronize(w.st));
        if (w.bst) CUDA_CHECK(cudaStreamSynchronize(w.bst));
    });
    const auto t0 = std::chrono::steady_clock::now();
    const int ns = (int)slot_owner.size();
    std::vector<std::pair<int, int>> sk;
    // round 26: the slots under the held MLA pages stay out (their rows are live); mla_set seeds them when released
    for (int s = 0; s < ns; s++)
        if (canon_owner[s] >= 0 && !slot_mla[s] && slot_owner[s] != canon_owner[s]) sk.push_back({s, canon_owner[s]});
    std::fill(slot_of.begin(), slot_of.end(), -1);
    slot_owner = canon_owner;
    for (int s = 0; s < ns; s++)
        if (slot_mla[s]) slot_owner[s] = -1;
        else if (slot_owner[s] >= 0) slot_of[slot_owner[s]] = s;
    free_slots = canon_free;
    free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return slot_mla[s] != 0; }),
                     free_slots.end());
    score = canon_score;
    rng = canon_rng;
    std::fill(bg_pend.begin(), bg_pend.end(), 0);
    bg_pl.clear();
    bg_qprev.clear();
    fill_slots(sk, false);
    // slot tables after the copies, in the copy stream's order (pinned source, so the upload is asynchronous too)
    const size_t nt = slot_of.size();
    if (!det_tab) CUDA_CHECK(cudaHostAlloc(&det_tab, nt * 4, cudaHostAllocPortable));
    memcpy(det_tab, slot_of.data(), nt * 4);
    if (mtp) for (int e = 0; e < NE; e++) det_tab[(size_t)MTP_L * NE + e] = e;
    run_all([&](Worker& w) { CUDA_CHECK(cudaMemcpyAsync(w.slots_all, det_tab, nt * 4, cudaMemcpyHostToDevice, w.cst)); });
    det_pending = true;
    det_dirty = false;
    if (!async) det_wait();
    st_det_n++;
    st_det_slots += sk.size();
    st_det_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}
void Engine::det_wait() {
    if (!det_pending) return;
    run_all([&](Worker& w) { CUDA_CHECK(cudaStreamSynchronize(w.cst)); });
    det_pending = false;
}
void Engine::seq_end() { det_restore(true); }

