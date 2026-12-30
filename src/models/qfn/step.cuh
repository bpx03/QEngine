// Flash-Next / Qwen4 engine: forward: trunk, LM head and sampling, logprobs, MTP, graph cache, single prefill. Lines 8855-9784 of flash.cu before the R5 split.
// Holds: body, trunk, k_remap_cand / k_mask_* / k_ban_* / k_bias_*, h4_*, head_sample*, set_sampling, set_penalty, start_ngram_stage / ngram_stop, lp_* (k_lp_lse, k_lp_exact), upload_mask / upload_drafts, head, mtpconf_*, body_mtp, mtp_core, prefill_body, run_cached, prefill.
// A piece of engine.cu, included there inside namespace flash (after step_layer.cuh); not a standalone file.
void Worker::body(int m) {
    CUDA_CHECK(cudaMemcpyAsync(toks_, tok_h_, m * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(posd_, pos_h_, 8, cudaMemcpyHostToDevice, st_));
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, ple_h_, (size_t)m * H * 2, cudaMemcpyHostToDevice, st_));  // (stages without the PLE layer: none)
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, otok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// trunk forward of m rows (tokens on the device, positions posd_[0].., commit posd_[1], n-gram rows in pler_):
// argmax per row -> otok_, trunk residual rows -> Rsave_
void Worker::trunk(int m, const int* toks) {
    ll_idx_ = 0;
    curpos_ = posd_;
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    // pipeline stage after the first: the residual rows come from the previous stage (decode: its device staging rows,
    // filled before the launch; prefill: already in the batch R, pp_in_rows)
    if (!p_.first()) {
        if (!pf_) CUDA_CHECK(cudaMemcpyAsync(R_, pp_din_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    } else {
        k_embed<<<m, 256, 0, st_>>>(embed_, toks, R_);
        KCHK("k_embed");
        nfs_li_ = LAYERS + 1; nfs(R_, (size_t)m * RW, 0, 40);  // [i73-sm120]
    }
    ledp("step_input");  // [r3-ledger] (no-op unless a ledger step body is open)
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        nfs_li_ = li;  // [i73-sm120] FLASH_NF_SITES
        if (li == PLE_LAYER) { ple(L, 0, m, nullptr); if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 3); } }
        tail_pf(L.full ? L.qkv : L.dn_in8, m);  // [qfn-tailpf] the mixer's first dense weights, from k_hcu's tail
        hc_read(L.hca, m, true);
        tpf_p_ = nullptr; tpf_b_ = 0;  // (consumed by k_hcu, or unused on the other HC paths)
        nfs(x_, (size_t)m * H, 1, 4);
        if (dfl_) dfl_tap(li, m, 0, m);  // [q35-dflash-build] the block input of a tap layer
        ledp("hc");
        if (L.full) qsa(L, li, 0, m);
        else gdn(L, li, 0, m);
        ledp(L.full ? "attention_qsa" : "attention_proj");
        nfs(part_, (size_t)m * H, 0, 5);
        next_hc_ = &L.hcm;
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 6); }
        bdump(li, 0, m, m);  // debug FLASH_BDUMP (as trunk_b: [qfn-boot-det] single vs batched check)
        tail_pf(L.router8, m);  // the router's weights
        hc_read(L.hcm, m, true);
        tpf_p_ = nullptr; tpf_b_ = 0;
        nfs(x_, (size_t)m * H, 1, 7);
        ledp("hc");
        moe(L, m);
        ledp("moe");
        nfs(part_, (size_t)m * H, 0, 9);
        next_hc_ = li + 1 < p_.l1 ? &L_[li + 1].hca : p_.last() ? &mixer_ : nullptr;
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 10); }
        steer_mark(li, nullptr);  // the layer output: steered by the next HC read (fused) or flush_y
        if (nfl_d_) { flush_y(m); nf_layer(li, m); }
        bdump(li, 1, m, m);
        if (cap_) {  // activation capture (eager): the layer output with its steering applied
            steer_flush(m);
            k_capture<<<(H + 255) / 256, 256, 0, st_>>>(R_, inj_, ypend_ ? y_ : nullptr, m, cap_skip_, cap_ + (size_t)li * H);
        }
        if (dump_) {  // debug (eager only): residual after every layer ([48][m][10240])
            flush_y(m);
            CUDA_CHECK(cudaStreamSynchronize(st_));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(dump_ + (size_t)li * m * RW, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToHost));
        }
    }
    flush_y(m);
    if (!p_.last()) {  // pipeline stage before the last: the rows go to the next stage (prefill: from the batch R)
        if (!pf_) CUDA_CHECK(cudaMemcpyAsync(pp_dout_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
        return;
    }
    if (Rsave_) CUDA_CHECK(cudaMemcpyAsync(Rsave_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    if (pf_) {  // prefill: only the last row needs the head
        float* Rt = R_;
        R_ = R_ + (size_t)(m - 1) * RW;
        hc_read(mixer_, 1, false);
        R_ = Rt;
        if (sampling_) head_sample(1, otok_);
        else head(1, otok_);
        return;
    }
    hc_read(mixer_, m, false);
    if (sampling_) head_sample(m, otok_);
    else head(m, otok_);
    ledp("head");  // [r3-ledger]
}

__global__ void k_remap_cand(float* __restrict__ pairs, int n, const int* __restrict__ map) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pairs[2 * i + 1] = __int_as_float(map[__float_as_int(pairs[2 * i + 1])]);
}

// grammar mask on a permuted vocabulary slice: logits row r (r < m), local row i = token map[i]; bit clear -> -inf
__global__ void k_mask_perm(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words) { QE_IDLE_PROBE_SITE;
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}

// [q4-grammar-batch] rows of a batched head with a mask flag: tokens outside row r of the mask pool -> -inf
__global__ void k_mask_rows(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words, const int* __restrict__ flags) { QE_IDLE_PROBE_SITE;
    if (!flags[blockIdx.y]) return;
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}
void Worker::mask_rows_apply(int m, int n, const int* map) {
    if (mrows_) k_mask_rows<<<dim3(32, m), 256, 0, st_>>>(logits_, n, map, mpool_d_, MASK_WORDS, mrows_);
}

// [tool-choice-ban] row r of a head (slot rows[r], or *cur for a single-sequence head): its banned local rows -> -inf
__global__ void k_ban_rows(float* __restrict__ logits, int n, int m, const int* __restrict__ rows, const int* __restrict__ cur,
                           const int* __restrict__ tab, int ns) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    const int s = rows ? rows[r] : *cur;
    if (s < 0 || s >= ns) return;
    const int* l = tab + (size_t)s * Worker::BAN_W;
    const int c = min(l[0], Worker::BAN_W - 1);
    for (int i = 0; i < c; i++)
        if (l[1 + i] >= 0 && l[1 + i] < n) logits[(size_t)r * n + l[1 + i]] = -INFINITY;
}

__global__ void k_ban_bind(int* __restrict__ cur, int s) { QE_IDLE_PROBE_SITE; *cur = s; }
void Worker::ban_bind(int s) { k_ban_bind<<<1, 1, 0, st_>>>(bcur_d_, s); }

void Worker::ban_apply(int m, int n, const int* rows) {
    if (!ban_any_) return;
    k_ban_rows<<<(m + 63) / 64, 64, 0, st_>>>(logits_, n, m, rows, bcur_d_, ban_d_, (int)slots_.size());
}

void Worker::ban_inv_init() {
    if (!ban_inv_.empty()) return;
    ban_inv_.assign(VOCAB, -1);
    if (!lmap_) return;
    std::vector<int> map(vslice());
    copy_lmap(map.data());
    for (int i = 0; i < (int)map.size(); i++)
        if (map[i] >= 0 && map[i] < VOCAB) ban_inv_[map[i]] = i;
}

void Worker::set_ban(int slot, const int* ids, int n) {
    CHECK(slot >= 0 && slot < (int)slots_.size(), "flash set_ban slot %d", slot);
    if (n <= 0 && !ban_any_) return;  // nothing was ever banned: no change at all
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!ban_any_) {  // the first ban: every cached graph goes (captured again, now with the ban kernel in the heads)
        drop_all_graphs(nullptr);
        ban_inv_init();
        ban_bind(cur_slot_);
        ban_any_ = true;
    }
    int row[BAN_W] = {0};
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0 && ids[i] < VOCAB && ban_inv_[ids[i]] >= 0 && row[0] < BAN_W - 1) row[1 + row[0]++] = ban_inv_[ids[i]];
    CUDA_CHECK(cudaMemcpyAsync(ban_d_ + (size_t)slot * BAN_W, row, sizeof(row), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (row is on the stack)
}

// [logit-bias] row r of a head += its slot's table (no table: the row is left as it is); grid (32, m)
__global__ void k_bias_rows(float* __restrict__ logits, int n, const int* __restrict__ rows, const int* __restrict__ cur,
                            const float* const* __restrict__ tabs, int ns, int tn) { QE_IDLE_PROBE_SITE;
    const int s = rows ? rows[blockIdx.y] : *cur;
    if (s < 0 || s >= ns) return;
    const float* t = tabs[s];
    if (!t) return;
    float* row = logits + (size_t)blockIdx.y * n;
    const int e = min(n, tn);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < e; i += gridDim.x * blockDim.x) {
        const float b = t[i];
        if (b != 0.f) row[i] += b;
    }
}
// the two-stage head's greedy rows: a biased row rescores all R = kH4MaxR candidates (close biased values: the INT4 screen's
// error can put the best one past place 16, as with masks); a row without a table keeps its first `keep`, exactly the
// candidates it has in a head without biased rows (h4_select sorts them)
__global__ void k_bias_trim(int* __restrict__ cand, int m, int R, int keep, const int* __restrict__ rows, const int* __restrict__ cur,
                            const float* const* __restrict__ tabs, int ns) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * R || i % R < keep) return;
    const int s = rows ? rows[i / R] : *cur;
    if (s < 0 || s >= ns || !tabs[s]) cand[i] = -1;
}
// the two-stage head: the exact (raw) values of the candidates the biased screen chose += the same table
__global__ void k_bias_cand(const int* __restrict__ cand, float* __restrict__ ex, int m, int R, const int* __restrict__ rows,
                            const int* __restrict__ cur, const float* const* __restrict__ tabs, int ns, int tn) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * R) return;
    const int s = rows ? rows[i / R] : *cur;
    if (s < 0 || s >= ns) return;
    const float* t = tabs[s];
    const int id = cand[i];
    if (t && id >= 0 && id < tn) ex[i] += t[id];
}
// gathered sampling candidates [g][m][kTopK][2] (every card's list sorted, descending): the banned ones of a row of a biased
// slot leave the lists when the row has any other candidate, so the sampler's last-candidate fallback can never pick one
__global__ void k_bias_floor(float* __restrict__ all, int g, int m, const int* __restrict__ rows, const int* __restrict__ cur,
                             const float* const* __restrict__ tabs, int ns) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    const int s = rows ? rows[r] : *cur;
    if (s < 0 || s >= ns || !tabs[s]) return;
    constexpr float lim = -Worker::kBiasBan / 2;
    bool other = false;  // (the list heads: one above lim is never changed below, so every thread sees the same answer)
    for (int c = 0; c < g; c++) other |= all[((size_t)c * m + r) * kTopK * 2] > lim;
    if (!other) return;
    for (int i = threadIdx.x; i < g * kTopK; i += blockDim.x) {
        float* p = all + (((size_t)(i / kTopK) * m + r) * kTopK + i % kTopK) * 2;
        if (*p <= lim) *p = -FLT_MAX;
    }
}
void Worker::bias_apply(int m, int n, const int* rows) {
    if (bias_any_) k_bias_rows<<<dim3(32, m), 256, 0, st_>>>(logits_, n, rows, bcur_d_, bptr_d_, (int)slots_.size(), vslice());
}
void Worker::bias_cand(int m, int R, const int* rows) {
    if (bias_any_)
        k_bias_cand<<<(m * R + 255) / 256, 256, 0, st_>>>(h4ws_.cand, h4ws_.ex, m, R, rows, bcur_d_, bptr_d_, (int)slots_.size(), vslice());
}
void Worker::bias_trim(int m, int R, int keep, const int* rows) {
    if (bias_any_ && keep < R)
        k_bias_trim<<<(m * R + 255) / 256, 256, 0, st_>>>(h4ws_.cand, m, R, keep, rows, bcur_d_, bptr_d_, (int)slots_.size());
}
void Worker::bias_floor(int m, const int* rows) {
    if (bias_any_) k_bias_floor<<<m, 64, 0, st_>>>(cand_all_, p_.ngpu, m, rows, bcur_d_, bptr_d_, (int)slots_.size());
}

// device memory, else mapped host memory (a card under VRAM pressure: the steps read the table over PCIe); null: neither
float* Worker::bias_tab_alloc(size_t bytes) {
    float* d = nullptr;
    if (!env_int("FLASH_TEST_BIAS_HOST", 0) && cudaMalloc(&d, bytes) == cudaSuccess) return d;
    cudaGetLastError();
    void* h = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&d, h, 0) != cudaSuccess) {
        cudaGetLastError();
        if (h) cudaFreeHost(h);
        cudaGetLastError();
        return nullptr;
    }
    fprintf(stderr, "[flash] GPU%d logit_bias: a table of %.2f MB in host memory (no free VRAM)\n", dev_, bytes / 1e6);
    return d;
}

bool Worker::set_bias(int slot, const std::shared_ptr<const BiasMap>& m) {
    CHECK(slot >= 0 && slot < (int)slots_.size(), "flash set_bias slot %d", slot);
    if (!m && !bias_any_) return true;  // nothing was ever biased: no change at all
    if (!p_.last()) return true;        // (a pipeline stage without the target head)
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!bias_any_) {  // the first bias: the cached graphs go (as the first ban)
        drop_all_graphs(nullptr);  // (first: it gives memory back)
        const size_t pb = slots_.size() * sizeof(float*);
        const float** p = (const float**)bias_tab_alloc(pb);
        if (!p) return false;
        CUDA_CHECK(cudaMemsetAsync((void*)p, 0, pb, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        bptr_d_ = p;
        btabs_.assign(slots_.size(), BiasTab{});
        ban_inv_init();
        ban_bind(cur_slot_);
        bias_any_ = true;
    }
    BiasTab& t = btabs_[slot];
    if (!m && !t.on) return true;
    const float* ptr = nullptr;
    bool ok = true;
    if (m) {  // the slot's own table, allocated at its first bias and kept; filled again only for another map
        const size_t bytes = (size_t)vslice() * 4;
        if (!t.d) t.d = bias_tab_alloc(bytes);
        ok = t.d != nullptr;
        if (ok && !(t.m && (t.m == m || *t.m == *m))) {
            std::vector<float> v(vslice(), 0.f);
            for (size_t i = 0; i < m->ids.size(); i++)
                if (const int l = ban_inv_[m->ids[i]]; l >= 0) v[l] = m->vals[i];
            CUDA_CHECK(cudaMemcpyAsync(t.d, v.data(), bytes, cudaMemcpyHostToDevice, st_));  // (stream order: after its steps)
            CUDA_CHECK(cudaStreamSynchronize(st_));
            t.m = m;
        }
        if (ok) ptr = t.d;
    }
    t.on = ptr != nullptr;
    CUDA_CHECK(cudaMemcpyAsync((void*)(bptr_d_ + slot), &ptr, sizeof(ptr), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (ptr is on the stack)
    return ok;
}

// [q35-h4samp] sampled rows on the two-stage head: allowed when no masks / bans apply and every slot that samples keeps
// top_k <= FLASH_HEAD4R_TOPK (default 20): its kept tokens are then among the exact values of the INT4 screen's top 64
// (the sampler only ever sees 64 candidates); a larger or no top_k (64) keeps the INT8 head
bool Worker::h4_sample_ok() const {
#ifdef QE_Q35
    static const int on = env_int("FLASH_HEAD4R_SAMPLE", 1);
#else
    static const int on = env_int("FLASH_HEAD4R_SAMPLE", 0);
#endif
    static const int kmax = env_int("FLASH_HEAD4R_TOPK", 20);
    if (h4r_ > 0 && !lm_.q) return true;  // [q35-head8drop] no INT8 head: every sampled row (masks / bans on the screen)
    if (!on || h4r_ <= 0 || con_ || ban_any_ || mrows_) return false;
    for (size_t i = 0; i < sson_.size(); i++)
        if (sson_[i] && (i >= stopk_.size() || stopk_[i] > kmax)) return false;
    return true;
}
void Worker::h4_cand(int m, const int* banrows) {
    const int nv = p_.voc1 - p_.voc0;
    gemv_w4(lm4_, x_, H, logits_, nv, m, st_);
    if (lpb_) lp_reduce(m, nv);  // [q4-logprobs-batch]
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);
    mask_rows_apply(m, nv, lmap_);
    ban_apply(m, nv, banrows);
    bias_apply(m, nv, banrows);
    h4_select(logits_, nv, m, kH4MaxR, h4ws_, st_);
    h4_rescore_bf16(h4host_, x_, H, m, kH4MaxR, h4ws_, st_);
    if (lpb_) lp_done(m, nv, lmap_, &h4ws_, kH4MaxR);  // (review L1: the rescored candidates' exact values)
    bias_cand(m, kH4MaxR, banrows);
    h4_topk(h4ws_, m, kH4MaxR, ~0ull, kH4MaxR, 0, cand_, st_);  // exact values sorted, ids = local rows
    KCHK("head4r sample");
}

void Worker::head_sample(int m, int* dst) {  // full lm_head, local top-64 -> gathered -> same sample on every card
    const int nv = p_.voc1 - p_.voc0;
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard, as in head()
    if (m <= kH4MaxRows && h4_sample_ok()) {
        h4_cand(m, nullptr);
        k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
        allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
        bias_floor(m, nullptr);
        sample_rows(cand_all_, p_.ngpu, m, sp_, dst, st_, vchain_ && m > 1, vchain_ ? vtok_ + 1 : nullptr);
        return;
    }
    gemv_w8(lm_, x_, H, logits_, nv, m, st_);
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);
    ban_apply(m, nv, nullptr);  // (single sequence: the bound slot)
    bias_apply(m, nv, nullptr);
    topk_local(logits_, nv, m, 0, cand_, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
    allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
    bias_floor(m, nullptr);
    sample_rows(cand_all_, p_.ngpu, m, sp_, dst, st_, vchain_ && m > 1, vchain_ ? vtok_ + 1 : nullptr);
}

// the bound slot's parameters; each slot keeps its own (batched steps sample every row with its slot's, see head_sample_b)
void Worker::set_sampling(float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    sampling_ = temperature > 0.f;
    SampleParams h{};
    h.temperature = temperature > 0.f ? temperature : 1.f;
    h.top_p = top_p > 0.f && top_p <= 1.f ? top_p : 1.f;
    h.top_k = top_k >= 1 && top_k <= kTopK ? top_k : kTopK;
    h.min_p = min_p;
    h.seed = seed;
    h.counter = 0;
    h.pen = pen_of(cur_slot_);  // penalty off until set_penalty
    if ((int)stopk_.size() <= cur_slot_) stopk_.resize(cur_slot_ + 1, kTopK);
    stopk_[cur_slot_] = h.top_k;
    CUDA_CHECK(cudaMemcpy(sp_, &h, sizeof(h), cudaMemcpyHostToDevice));
    if (spslot_) {
        CUDA_CHECK(cudaMemcpy(spslot_ + cur_slot_, &h, sizeof(h), cudaMemcpyHostToDevice));
        sson_[cur_slot_] = sampling_;
        const int on = sampling_;
        CUDA_CHECK(cudaMemcpy(sson_d_ + cur_slot_, &on, 4, cudaMemcpyHostToDevice));
    }
}

void Worker::set_penalty(float presence, float frequency, const int* seed, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const float pf[2] = {presence, frequency};
    if (presence != 0.f || frequency != 0.f) {
        n = std::max(0, std::min(n, kPenSeedMax));
        if (n > 0) CUDA_CHECK(cudaMemcpy(pseed_d_, seed, (size_t)n * 4, cudaMemcpyHostToDevice));
        pen_reset(pen_of(cur_slot_), VOCAB, pseed_d_, n, st_);
    }
    CUDA_CHECK(cudaMemcpyAsync((char*)sp_ + offsetof(SampleParams, presence), pf, 8, cudaMemcpyHostToDevice, st_));
    if (spslot_)
        CUDA_CHECK(cudaMemcpyAsync((char*)(spslot_ + cur_slot_) + offsetof(SampleParams, presence), pf, 8,
                                   cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::pen_host(const int* toks, int n, int pos) {
    CUDA_CHECK(cudaSetDevice(dev_));
    for (int i = 0; i < n; i += 16) pen_commit_host(sp_, toks + i, std::min(16, n - i), pos + i, st_);
}

void Worker::set_no_lookup(int slot, bool off) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int v = off ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(nolk_d_ + slot, &v, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::head_sample_b(int m, int* dst, const int* rs, const int* ext) {  // as head_sample, every row with its slot's parameters (greedy rows: argmax)
    const int nv = p_.voc1 - p_.voc0;
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard, as in head()
    if (m <= kH4MaxRows && h4_sample_ok()) {  // [q35-h4samp] (greedy rows of the batch: the top-1 of the exact values)
        h4_cand(m, rs ? rs : rslot_);
        k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
        allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
        bias_floor(m, rs ? rs : rslot_);
        sample_rows_slots(cand_all_, p_.ngpu, m, spslot_, rs ? rs : rslot_, sson_d_, dst, st_, ext);
        return;
    }
    gemv_w8(lm_, x_, H, logits_, nv, m, st_);
    if (lpb_) lp_reduce(m, nv), lp_done(m, nv, lmap_, nullptr, 0);  // [q4-logprobs-batch]
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);  // (a constrained batch of one)
    mask_rows_apply(m, nv, lmap_);
    ban_apply(m, nv, rs ? rs : rslot_);
    bias_apply(m, nv, rs ? rs : rslot_);
    topk_local(logits_, nv, m, 0, cand_, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
    allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
    bias_floor(m, rs ? rs : rslot_);
    sample_rows_slots(cand_all_, p_.ngpu, m, spslot_, rs ? rs : rslot_, sson_d_, dst, st_, ext);
}

// [q4-two-small-r3] the disk tier's n-gram row reader (tier_disk_ngram.h; single-threaded, so behind a lock): one per process on two
// TP cards, whose ranks stage the same rows each step (one cache in the host plan's n-gram share, each row read once: the second
// rank finds the first one's rows in the cache); one card: its own (an uncontended lock)
struct NgRows {
    std::mutex mu;
    std::shared_ptr<qe_ngram::RowReader> rr;
    std::string path;  // ([q4-two-small-r3fix] review N5: shared only by ranks reading the same n-gram table)
};
static std::mutex g_ngrows_mu;
static std::weak_ptr<NgRows> g_ngrows;

bool Worker::start_ngram_stage(const HostTables* ht, bool soft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(!ht->ngram8.empty(), "FLASH_NGRAM_PIN=0 needs a quantized n-gram table (int8, q6, q5, q4g32)");
    if (ngp_.flags) return true;  // (already staged)
    const size_t rows = (size_t)MAXM * PLE_HEADS;
    long long* req = nullptr;
    uint8_t* stage = nullptr;
    unsigned* flags = nullptr;
    void *dr = nullptr, *ds = nullptr, *df = nullptr;
    if (soft) {  // (runtime switch under host-memory pressure: a failed allocation keeps the pinned table, no abort)
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        bool ok = cudaHostAlloc((void**)&req, rows * 8, fl) == cudaSuccess && cudaHostAlloc((void**)&stage, rows * NGRAM_Q8_ROW, fl) == cudaSuccess &&
                  cudaHostAlloc((void**)&flags, 16, fl) == cudaSuccess;
        ok = ok && cudaHostGetDevicePointer(&dr, req, 0) == cudaSuccess && cudaHostGetDevicePointer(&ds, stage, 0) == cudaSuccess &&
             cudaHostGetDevicePointer(&df, flags, 0) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            for (void* q : {(void*)req, (void*)stage, (void*)flags})
                if (q) cudaFreeHost(q);
            cudaGetLastError();
            return false;
        }
        memset(flags, 0, 16);
    } else {
    CUDA_CHECK(cudaHostAlloc((void**)&req, rows * 8, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&stage, rows * NGRAM_Q8_ROW, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&flags, 16, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(flags, 0, 16);
    CUDA_CHECK(cudaHostGetDevicePointer(&dr, req, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&ds, stage, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&df, flags, 0));
    }
    ngp_.req = (long long*)dr;
    ngp_.stage = (const uint8_t*)ds;
    ngp_.flags = (unsigned*)df;
    // the GPU must never read the (pageable) file mapping in this mode: no table pointers on the device side
    for (int i = 0; i < 128; i++) { ngp_.q8[i] = nullptr; ngp_.shard[i] = nullptr; }
    // the host side: poll the request, copy the rows (page cache / disk through the file mapping), report done
    const bool slog = env_int("FLASH_NGRAM_STAGE_LOG", 0);
    const int rank = p_.rank;
    // the request flag is written by the GPU into mapped host memory: no futex to sleep on, the thread polls it.
    // While requests come it spins (a decode step asks once per step: 9 ms at c=1, 23 ms at c=8 on 3 cards; the GPU
    // waits for the rows, so a sleeping poller would sit in series with every step); after FLASH_NGRAM_SPIN_MS (50)
    // without one it only sleeps between polls, 50 us for the first second, then 1 ms: an idle server costs ~0.1 %
    // of a core per card and the first request after a pause waits at most one sleep (issue #5: the old loop
    // restarted a 4096-pause spin after every 50 us sleep, half a core per card). -1: never sleeps.
    static const int spin_ms = env_int("FLASH_NGRAM_SPIN_MS", 50);
    // [disk-tier-r4] with the disk tier on (a host short of RAM): the rows through the engine's row cache + parallel page reads
    // (tier_disk_ngram.h) instead of page faults on the mapping, one after another. FLASH_NGRAM_ROWCACHE=0: off; _MB: the cache
    // (default 512); FLASH_NGRAM_READ_THREADS: parallel reads (default 16)
    std::shared_ptr<qe_ngram::RowReader> rr;
    std::shared_ptr<NgRows> nr;
    const bool ng_share = p_.ngpu == 2 && !p_.pp() && !views();
    std::unique_lock<std::mutex> ngl(g_ngrows_mu);
    // FLASH_NGRAM_ROWCACHE=2: the row reader also without the disk tier, except on the soft path (tier_disk_ngram.h row_reader_on)
    const bool rc_on = qe_ngram::row_reader_on(env_int("FLASH_NGRAM_ROWCACHE", 1), dt_ != nullptr, soft);
    const char* rc_why = dt_ ? "disk tier" : "FLASH_NGRAM_ROWCACHE=2";
    if (rc_on && ng_share) nr = g_ngrows.lock();
    if (nr && nr->path != ht->ngram8_path) nr.reset();  // (another engine's table: not shared)
    if (nr) {
        rr = nr->rr;
        fprintf(stderr, "[flash] GPU%d n-gram rows (%s): the other card's row cache and readers (one per process)\n", dev_, rc_why);
    } else if (rc_on && !ht->ngram8_path.empty() && ht->ngram8_off.size() == ht->ngram8.size()) {
        bool dr = false;
        const int fd = dt_open(ht->ngram8_path, O_RDONLY, &dr), fdb = ::open(ht->ngram8_path.c_str(), O_RDONLY);
        struct stat fs_;
        if (fd >= 0 && fstat(fd, &fs_) == 0) {  // ([disk-tier-r45fix] review M3: the file's size bounds every page read)
            const size_t cb = (size_t)std::max(0, env_int("FLASH_NGRAM_ROWCACHE_MB", 512)) << 20;
            // (review L3: the reader owns both descriptors from here on)
            rr = std::make_shared<qe_ngram::RowReader>(fd, fdb, ht->ngram8_path, ht->ngram8_off, (long long)NGRAM_ROWS, ht->ngrb, cb,
                                                        std::clamp(env_int("FLASH_NGRAM_READ_THREADS", 16), 1, 64), (int)rows,
                                                        (uint64_t)fs_.st_size);
            if (!rr->ok()) rr.reset();
        } else {
            if (fd >= 0) ::close(fd);
            if (fdb >= 0) ::close(fdb);
        }
        if (rr) {
            nr = std::make_shared<NgRows>();
            nr->rr = rr;
            nr->path = ht->ngram8_path;
            if (ng_share) g_ngrows = nr;
            fprintf(stderr, "[flash] GPU%d n-gram rows (%s): row cache %.0f MB (%zu rows; in the host plan's n-gram share), %s page "
                    "reads, %d threads, from %s%s\n", dev_, rc_why, rr->cache().bytes() / 1048576.0, rr->cache().rows(), dr ? "O_DIRECT" : "buffered",
                    std::clamp(env_int("FLASH_NGRAM_READ_THREADS", 16), 1, 64), ht->ngram8_path.c_str(),
                    ng_share ? " (shared by both cards)" : "");
        }
    }
    ngl.unlock();
    // [disk-tier-r45fix] (review L3) the staging thread stops at ngram_stop (qe_destroy, flash_run's exit): joined, then its
    // mapped buffers and the row reader go
    ng_stop_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> stop = ng_stop_;
    ng_thr_.t = std::thread([ht, req, stage, flags, slog, rank, rr, nr, rows, stop] {
        std::vector<long long> rq(rr ? rows : 0);
        std::vector<char> bad(rr ? rows : 0);
        unsigned last = 0;
        double tsum = 0, tmax = 0;
        long long nreq = 0, nrows = 0;
        using clk = std::chrono::steady_clock;
        auto busy = clk::now();
        unsigned spins = 0;
        bool idle = false;
        while (!stop->load(std::memory_order_relaxed)) {
            const unsigned s2 = *(volatile unsigned*)&flags[0];
            if (s2 == last) {
                if (!idle) {
                    if (++spins < 1024) { __builtin_ia32_pause(); continue; }
                    spins = 0;  // (the clock every 1024 pauses)
                    if (spin_ms < 0 || clk::now() - busy < std::chrono::milliseconds(spin_ms)) continue;
                    idle = true;
                }
                std::this_thread::sleep_for(clk::now() - busy < std::chrono::seconds(1) ? std::chrono::microseconds(50)
                                                                                      : std::chrono::microseconds(1000));
                continue;
            }
            spins = 0;
            idle = false;
            __sync_synchronize();
            const double t0 = slog ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
            const int n = *(volatile int*)&flags[2];
            if (rr && n <= (int)rows) {  // [disk-tier-r4] row cache + parallel reads
                // ([disk-tier-r45fix] review M3: a row that cannot be read is the poison row, its requests fail through the NaN
                // guard; the mapping is not read after an I/O error: its page would raise SIGBUS)
                for (int i = 0; i < n; i++) rq[i] = ((volatile long long*)req)[i];
                std::lock_guard<std::mutex> g(nr->mu);  // ([q4-two-small-r3] one reader for both cards)
                const long long f0 = rr->failed;
                rr->fetch(rq.data(), n, stage, bad.data());
                static std::atomic<int> nlog{0};
                if (rr->failed > f0 && nlog++ < 5)
                    fprintf(stderr, "[flash] n-gram rows rank %d: %lld rows could not be read from %s (%s): the requests that use them fail "
                            "(the rows are tried again after 10 s)\n", rank, rr->failed - f0, ht->ngram8_path.c_str(), rr->pool().err().c_str());
            } else
            for (int i = 0; i < n; i++) {
                const long long r = ((volatile long long*)req)[i];
                memcpy(stage + (size_t)i * ht->ngrb, ht->ngram8[r / NGRAM_ROWS] + (size_t)(r % NGRAM_ROWS) * ht->ngrb,
                       ht->ngrb);  // (slots of the table's row bytes, as the row reader writes them)
            }
            __sync_synchronize();
            *(volatile unsigned*)&flags[1] = s2;
            last = s2;
            busy = std::chrono::steady_clock::now();
            if (slog) {
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
                tsum += dt; tmax = std::max(tmax, dt); nreq++; nrows += n;
                if (nreq % 25 == 0)
                    fprintf(stderr, "[flash] n-gram stage rank %d: %lld requests, %.1f rows each, service mean %.1f us max %.1f us%s\n",
                            rank, nreq, (double)nrows / nreq, tsum / nreq * 1e6, tmax * 1e6,
                            rr ? (", row cache hits " + std::to_string(rr->hits) + " misses " + std::to_string(rr->misses) + " pages " +
                                  std::to_string(rr->pages) + " failed " + std::to_string(rr->failed)).c_str() : "");
            }
        }
    });
    ng_bufs_[0] = req;
    ng_bufs_[1] = stage;
    ng_bufs_[2] = flags;
    return true;
}

// [disk-tier-r45fix] (review L3) the staging thread's stop: the work streams are drained by the caller (dt_stop), so no kernel
// waits on the thread; joined, then the mapped request / row / flag buffers and the row reader (its threads and descriptors) go
void Worker::ngram_stop() {
    if (!ng_thr_.t.joinable()) return;
    ng_stop_->store(true);
    ng_thr_.t.join();
    for (void*& q : ng_bufs_)
        if (q) { (void)cudaFreeHost(q); q = nullptr; }
    cudaGetLastError();
    ngp_.req = nullptr;
    ngp_.stage = nullptr;
    ngp_.flags = nullptr;
}

void Worker::set_constrained(int slot, bool on) {
    con_slot_.at(slot) = on;
    if (slot == cur_slot_) con_ = on;
    if (!on) set_lp(slot, false);
}
void Worker::set_lp(int slot, bool on) {
    const size_t nv = p_.voc1 - p_.voc0;
    if (on && p_.last() && !lp_host_.at(slot)) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMallocHost((void**)&lp_host_[slot], (size_t)MASK_ROWS * nv * 4));
        if (lp_map_.empty()) {
            lp_map_.resize(nv);
            copy_lmap(lp_map_.data());
        }
    }
    lp_slot_.at(slot) = on && p_.last();
    if (slot == cur_slot_) lp_h_ = lp_of(slot);
    lpst_n_.at(slot) = 0;  // ([q4-logprobs-batch] no batched rows of an earlier capture)
}
void Worker::lp_read(int slot, int row, float* out) {
    if (!p_.last() || !lp_host_.at(slot)) return;
    // (no sync: every path that returns a token synced this stream first; in pp this stream is a stage thread's)
    const int nv = p_.voc1 - p_.voc0;
    const float* l = lp_host_[slot] + (size_t)row * nv;
    for (int i = 0; i < nv; i++)
        if (lp_map_[i] >= 0 && lp_map_[i] < VOCAB) out[lp_map_[i]] = l[i];
}
// [q4-logprobs-batch] the slot stays captured, unconstrained: its batched steps reduce its rows on the device (lp_reduce)
void Worker::set_lp_batched(int slot) {
    con_slot_.at(slot) = 0;
    if (slot == cur_slot_) con_ = false;
    lpst_n_.at(slot) = 0;
}
int Worker::lp_top(int slot, int row, float* cand, double* part, float* exact) const {
    if (!p_.last() || row < 0 || row >= lpst_n_.at(slot)) return 0;
    memcpy(cand, lpst_c_[slot].data() + (size_t)row * LP_K * 2, (size_t)LP_K * 2 * 4);
    memcpy(exact, lpst_x_[slot].data() + (size_t)row * LP_K, (size_t)LP_K * 4);
    memcpy(part, lpst_s_[slot].data() + (size_t)row * LP_PARTS * 2, (size_t)LP_PARTS * 2 * 8);
    return 1;
}
static_assert(Worker::LP_K == kTopK, "lp candidates = the sampler's top-k list");
// grid (LP_PARTS, m): part p of row r of this card's raw logits slice -> {max, sum exp(x - max)} (non-finite values count
// as unreachable, as the server's log-softmax); exp in fp32, the sum in fp64
__global__ void __launch_bounds__(256) k_lp_lse(const float* __restrict__ logits, int n, double* __restrict__ out) { QE_IDLE_PROBE_SITE;
    __shared__ float smx[8];
    __shared__ double ssum[8];
    const int r = blockIdx.y, np = gridDim.x, per = (n + np - 1) / np;
    const int i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float* row = logits + (size_t)r * n;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float mx = -INFINITY;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float x = row[i];
        if (isfinite(x)) mx = fmaxf(mx, x);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smx[wid] = mx;
    __syncthreads();
    mx = smx[0];
    for (int w = 1; w < 8; w++) mx = fmaxf(mx, smx[w]);
    double s = 0.0;
    if (isfinite(mx))
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const float x = row[i];
            if (isfinite(x)) s += (double)expf(x - mx);
        }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) ssum[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; w++) t += ssum[w];
        out[((size_t)r * np + blockIdx.x) * 2] = (double)mx;
        out[((size_t)r * np + blockIdx.x) * 2 + 1] = t;
    }
}
// (review L1) per list entry of row r (local ids, before the remap): the exact BF16 value when the INT4-screen head rescored
// that token for the row (cand / ex: the head's candidates), else NaN (no screen: cand null)
__global__ void k_lp_exact(const float* __restrict__ lpc, const int* __restrict__ cand, const float* __restrict__ ex, int R,
                           float* __restrict__ lpx) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, e = threadIdx.x;
    const int id = __float_as_int(lpc[((size_t)r * kTopK + e) * 2 + 1]);
    float v = __int_as_float(0x7fc00000);
    if (cand)
        for (int j = 0; j < R; j++)
            if (cand[r * R + j] == id) { v = ex[r * R + j]; break; }
    lpx[(size_t)r * kTopK + e] = v;
}
void Worker::lp_reduce(int m, int n) {
    topk_local(logits_, n, m, 0, lpc_d_, st_);
    k_lp_lse<<<dim3(LP_PARTS, m), 256, 0, st_>>>(logits_, n, lps_d_);
    if (lpdbg_d_) CUDA_CHECK(cudaMemcpyAsync(lpdbg_d_, logits_, (size_t)m * n * 4, cudaMemcpyDeviceToDevice, st_));
    KCHK("lp reduce");
}
void Worker::lp_done(int m, int n, const int* map, const H4Ws* ws, int R) {
    k_lp_exact<<<m, kTopK, 0, st_>>>(lpc_d_, ws ? ws->cand : nullptr, ws ? ws->ex : nullptr, R, lpx_d_);
    // (FLASH_LP_CHECK: the debug rows as the host's formula sees them: the exact values at the rescored candidates)
    if (ws && lpdbg_d_) h4_scatter(*ws, m, R, lpdbg_d_, n, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(lpc_d_, m * kTopK, map);
    KCHK("lp done");
}
void Worker::upload_mask(const unsigned* host, int rows) {
    CUDA_CHECK(cudaSetDevice(dev_));
    rows = std::max(1, std::min(rows, (int)MASK_ROWS));
    CUDA_CHECK(cudaMemcpyAsync(mask_d_, host, (size_t)rows * MASK_WORDS * 4, cudaMemcpyHostToDevice, st_));
}
void Worker::upload_drafts(const int* d, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > 0) CUDA_CHECK(cudaMemcpyAsync(vtok_ + 1, d, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // the host buffers are the caller's (it rewrites them for the next step)
}

void Worker::head(int m, int* dst, bool draft) {  // lm_head (vocab slice) + distributed argmax -> dst (device)
    W8 w = lm_;
    const int* map = lmap_;
    if (draft && dlm_.q) { w = dlm_; map = dmap_; }  // balanced draft head
    else if (draft) w.n = ndraft_;  // draft vocabulary: the leading rows of the permuted head
    else if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard (FLASH_GUARD=0 off): nf_check
    const bool msk = con_ || mrows_;  // [q4-grammar-batch] (mask rows of constrained segments in a batch: as con_)
    if (!draft && h4r_ > 0 && m <= kH4MaxRows && (!lm_.q || (!msk && !ban_any_))) {  // [q35-head4r] INT4 screen + exact top-R
        const int nv = p_.voc1 - p_.voc0;  // (not nv: no INT8 head = nv 0, [q35-head8drop])
        gemv_w4(lm4_, x_, H, logits_, nv, m, st_);
        // [q35-head8drop] masks / bans on the screen (disallowed rows -inf): the allowed top 64 rescored (all of them when
        // <= 64 remain); plain greedy rows keep h4r_ (unchanged; beside biased rows: bias_trim)
        const int R = (msk || ban_any_ || bias_any_) ? kH4MaxR : h4r_;
        if (lpb_) lp_reduce(m, nv);  // [q4-logprobs-batch] (the INT4 screen values, as lp_copy; lp_done: the exact ones)
        if (con_) lp_copy(m);  // (logprobs of a constrained row: the INT4 screen values)
        if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, map, mask_d_, MASK_WORDS);
        mask_rows_apply(m, nv, map);
        ban_apply(m, nv, ban_rows_);
        bias_apply(m, nv, ban_rows_);
        h4_select(logits_, nv, m, R, h4ws_, st_);
        if (!msk && !ban_any_) bias_trim(m, R, h4r_, ban_rows_);
        h4_rescore_bf16(h4host_, x_, H, m, R, h4ws_, st_);
        // (review L1) the reported values of the rescored candidates: their exact values (the emitted greedy token's)
        if (lpb_) lp_done(m, nv, map, &h4ws_, R);
        bias_cand(m, R, ban_rows_);
        h4_scatter(h4ws_, m, R, logits_, nv, st_);  // (logits_ = the exact values at the candidates: TF / KL tools)
        h4_pick(h4ws_, m, R, R, 0, pairs_, st_);
        k_pairs_map<<<1, 64, 0, st_>>>(pairs_, map, m);
        // [q35-1rk] one rank: the all-gather would copy pairs_ to pairs_all_ unchanged; the final pick reads it directly
        if (p_.ngpu == 1) argmax_final(pairs_, 1, m, dst, st_);
        else {
        allgather_small(pairs_, 2 * m, pairs_all_, comm_, p_.rank, ctr_, st_);
        argmax_final(pairs_all_, p_.ngpu, m, dst, st_);
        }
        KCHK("head4r");
        return;
    }
    gemv_w8(w, x_, H, logits_, w.n, m, st_);
    if (lpb_ && !draft) lp_reduce(m, w.n), lp_done(m, w.n, map, nullptr, 0);  // [q4-logprobs-batch]
    if (con_ && !draft) lp_copy(m);  // (the target head only: a draft head's logits are never read)
    if (con_ && !draft) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, w.n, map, mask_d_, MASK_WORDS);
    if (!draft) mask_rows_apply(m, w.n, map);
    if (!draft) ban_apply(m, w.n, ban_rows_), bias_apply(m, w.n, ban_rows_);
    if (draft && conf_head_) {  // [qfn-mtp-conf] + p(top-1) per row -> dconf_ (same token as argmax_local / final)
        k_argmax_conf_local<<<m, 1024, 0, st_>>>(logits_, w.n, cpairs_, map, draft && dlm_.q ? dlm_real_ : w.n);
        allgather_small(cpairs_, 4 * m, cpairs_all_, comm_, p_.rank, ctr_, st_);
        k_argmax_conf_final<<<1, 32, 0, st_>>>(cpairs_all_, p_.ngpu, m, dst, dconf_);
        KCHK("draft head conf");
    } else {
    argmax_local(logits_, w.n, m, 0, pairs_, st_, map);
    if (p_.ngpu == 1) argmax_final(pairs_, 1, m, dst, st_);  // [q35-1rk]
    else {
    allgather_small(pairs_, 2 * m, pairs_all_, comm_, p_.rank, ctr_, st_);
    argmax_final(pairs_all_, p_.ngpu, m, dst, st_);
    }
    }
    if (draft) mtpconf_rec(draft && dlm_.q ? dlm_real_ : w.n, m);  // (the dump as the device decision: review qfn_fix136 L6)
}

// [qfn-mtp-conf] debug (FLASH_MTPCONF=<prefix>, eager only: FLASH_GRAPH=0): per draft-head call, every row's local
// max logit and sum of exp(l - max) over this card's draft-vocabulary slice -> <prefix>.<rank> ("H m" + m lines);
// spec_launch writes "S", spec_finish "A <emitted>". Offline: p(top-1) = 1 / sum_r S_r exp(M_r - M).
void Worker::mtpconf_rec(int n, int m) {
    static const char* pre = env_str("FLASH_MTPCONF");
    if (!pre) return;
    if (!mtpconf_f_) {
        char fn[512];
        snprintf(fn, sizeof(fn), "%s.%d", pre, p_.rank);
        mtpconf_f_ = fopen(fn, "w");
        CHECK(mtpconf_f_, "flash: FLASH_MTPCONF %s", fn);
    }
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs == cudaStreamCaptureStatusActive) return;  // (captured prefill graphs: not recorded; decode needs FLASH_GRAPH=0)
    CUDA_CHECK(cudaStreamSynchronize(st_));
    std::vector<float> h((size_t)n * m);
    CUDA_CHECK(cudaMemcpy(h.data(), logits_, h.size() * 4, cudaMemcpyDeviceToHost));
    fprintf(mtpconf_f_, "H %d\n", m);
    for (int r = 0; r < m; r++) {
        const float* l = h.data() + (size_t)r * n;
        float mx = -INFINITY;
        for (int i = 0; i < n; i++) mx = std::max(mx, l[i]);
        double se = 0;
        for (int i = 0; i < n; i++) se += std::exp((double)l[i] - mx);
        fprintf(mtpconf_f_, "%.6f %.9g\n", mx, se);
    }
}
void Worker::mtpconf_mark(const char* what, int v) {
    if (!mtpconf_f_) return;
    fprintf(mtpconf_f_, "%s %d\n", what, v);
    if (what[0] == 'A') fflush(mtpconf_f_);  // (whole steps on disk: the replay reads complete blocks)
}

void Worker::body_mtp(int m, bool chain) {
    CUDA_CHECK(cudaMemcpyAsync(toks_, tok_h_, m * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pos_h_, 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    ll_idx_ = 0;
    mtp_core(m, chain, toks_, motok_, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, motok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// MTP block over m rows at positions mposd_[0].. (tokens on the device): drafts -> out (device); the residual of
// row *last_row (device; nullptr: m - 1) becomes the next chain input (Rmin_)
void Worker::mtp_core(int m, bool chain, const int* toks, int* out, const int* last_row) {
    curpos_ = mposd_;
    const float* hsrc = chain ? Rmin_ : Rsave_;
    k_mtp_prep<<<dim3(m, HC + 1), 256, 0, st_>>>(embed_, toks, hsrc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
    KCHK("k_mtp_prep");
    gemv_w8_rows(mtp_fce_, mtp_en_, H, mtp_fe_, H, m, st_);
    for (int r0 = 0; r0 < m * HC; r0 += kMaxBatchRows)  // gemv_w8: <= 64 rows per call
        gemv_w8(mtp_fch_, mtp_hn_ + (size_t)r0 * H, H, mtp_fh_ + (size_t)r0 * H, H, std::min(kMaxBatchRows, m * HC - r0), st_);
    k_mtp_comb<<<m, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rm_);
    KCHK("k_mtp_comb");
    if (nfs_d_) {  // [i73-sm120] FLASH_NF_SITES
        nfs_li_ = -1;
        nfs(mtp_en_, (size_t)m * H, 1, 34); nfs(mtp_hn_, (size_t)m * HC * H, 1, 35);
        nfs(mtp_fe_, (size_t)m * H, 0, 31); nfs(mtp_fh_, (size_t)m * HC * H, 0, 32); nfs(Rm_, (size_t)m * RW, 0, 33);
    }
    float* Rt = R_;
    float* Rt2 = R2_;
    R_ = Rm_;
    R2_ = Rm2_;
    hc_read(mtp_.hca, m, true);
    qsa(mtp_, -1, 0, m);
    hc_write(m);
    hc_read(mtp_.hcm, m, true);
    moe(mtp_, m);
    hc_write(m);
    flush_y(m);
    float* Rcur = R_;
    // the next chain step's hidden input: this draft's MTP residual row (pre) or the trunk row it read (main: draft 1
    // copies it, the chain steps keep it)
    if (!mtp_chain_main_) k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rcur, last_row, m - 1);
    else if (!chain) k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, hsrc, last_row, m - 1);
    KCHK("k_copy_row");
    if (pf_) {  // prefill: draft of the last row only
        R_ = Rcur + (size_t)(m - 1) * RW;
        hc_read(mtp_mixer_, 1, false);
        R_ = Rt;
        R2_ = Rt2;
        head(1, out, true);
        curpos_ = posd_;
        return;
    }
    hc_read(mtp_mixer_, m, false);
    R_ = Rt;
    R2_ = Rt2;
    head(m, out, true);
    curpos_ = posd_;
}

void Worker::prefill_body(int m, bool mtp_fill, int) {
    CUDA_CHECK(cudaMemcpyAsync(posd_, pfh_pos_, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)m * H * 2, cudaMemcpyHostToDevice, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    if (mtp_fill) {
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
    }
    CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
}

// runs fn eagerly the first time a key is seen (lazy library allocations), captured into a graph afterwards
template <class F>
void Worker::run_cached(std::map<long long, cudaGraphExec_t>& cache, long long key, F fn) {
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    auto it = cache.find(key);
    // FLASH_XBYTES: the bytes of this key's work, counted when it is enqueued (eager / capture), added per replay
    const std::pair<const void*, long long> xk{&cache, key};
    unsigned long long xb0[XB_N];
    memcpy(xb0, xb_, sizeof(xb0));
    auto xb_keep = [&](bool undo) {
        std::vector<unsigned long long> d(XB_N);
        for (int k = 0; k < XB_N; k++) d[k] = xb_[k] - xb0[k];
        xb_key_[xk] = d;
        if (undo) memcpy(xb_, xb0, sizeof(xb0));
    };
    // staging skip: this batch's copy list (pfs_plan) is its own, so it runs eagerly. (Tried: a graph with the copy
    // nodes per layer set before each replay, cudaGraphExecMemcpyNodeSetParams1D: ~110 us per node, 1,536 per pass =
    // +170 ms of launch, 4096-row pass 535-545 -> 577-583 ms)
    if (pfs_skip_) { fn(); xb_keep(false); return; }
#if defined(_WIN32) && !defined(QE_Q35)
    // [e-fnhang] Flash-Next on Windows without peer access (host-staged prefill exchanges): prefill batches run eagerly.
    // The pipelined partials exchange runs on xcs_ (D2H -> k_xs_flag -> k_xs_wait -> H2D -> k_xs_local) and the
    // consumer on st_ (k_qpf_qwait) depends on it only through a flag. Eagerly the D2H is submitted first; the first
    // replay of a captured multi-chunk batch (the 2nd prompt of the same length with an unstaged tail pass) hung on
    // both cards at the first partials exchange (WDDM: a copy behind one that waits on a spin never starts).
    // Same kernels in the same order as the eager runs. FLASH_WIN_PF_EAGER=0: graphs as before. Qwen4 keeps its graphs.
    if (static const bool we = env_int("FLASH_WIN_PF_EAGER", 1) != 0;
        we && comm_.xfer == kXferHost && p_.ngpu > 1 && (&cache == &pbgraphs_ || &cache == &pmgraphs_ || &cache == &pgraphs_)) {
        fn();
        xb_keep(false);
        return;
    }
#endif
    if (cph_ && cp_peer_ && g_cp_pace.load(std::memory_order_relaxed)) { fn(); xb_keep(false); return; }  // [cp-pace] (host-paced layers)
    if (part_on_) { fn(); xb_keep(false); return; }  // [q4cp-smres] (C worker in its green partition: no graphs there)
    if (lp_on()) { fn(); xb_keep(false); return; }  // logprobs: the prompt of such a slot runs eagerly (its buffer is per slot)
    // a key whose graph is larger than the whole graph budget (inst_graph, review F2) is not captured again
    if (graphs && !gbig_keys_.empty() && gbig_keys_.count(xk)) { fn(); xb_keep(false); return; }
    // prefill-side caches (prompt-shaped keys): every call is counted and stamps its key; a key is captured only when
    // its previous use lies within the last FLASH_PFGRAPH_WINDOW prefill-side calls, and a key refused for room waits a
    // window before the next capture try. One-off prompt lengths run eagerly and never evict decode graphs.
    const int pfw = pf_window();
    const bool pfc = graphs && !dump_ && !cap_ && pfw > 0 && (&cache == &pgraphs_ || &cache == &pbgraphs_ || &cache == &pmgraphs_);
    unsigned long long pf_now = 0, pf_last = 0;
    if (pfc) {
        auto& seen = pf_seen_[&cache];
        pf_now = ++pf_calls_;
        if (auto sk = seen.find(key); sk != seen.end()) pf_last = sk->second;
        seen[key] = pf_now;
        if (seen.size() > 4096)  // bounded: entries older than the window cannot admit anything
            for (auto sk = seen.begin(); sk != seen.end();) sk = pf_now - sk->second > (unsigned long long)pfw ? seen.erase(sk) : std::next(sk);
    }
    // [q4int2-review M4] the thread-local GEMM / DeltaNet workspaces grow at a key's first (eager) run on a thread; a
    // capture on another thread would grow them inside the capture, where an out-of-memory cannot be degraded: a key
    // is captured only on the thread that ran it eagerly before (else it runs eagerly once more, here)
    const std::thread::id me = std::this_thread::get_id();
    if (!graphs || dump_ || cap_ || it == cache.end()) {
        if (graphs && !dump_ && !cap_) {  // seen once
            cache[key] = nullptr;
            if (eager_tid_.size() > 8192) eager_tid_.clear();  // (bounded: a cleared key runs eagerly once more)
            eager_tid_[xk] = me;
        }
        fn();
        xb_keep(false);
        return;
    }
    if (pfc && !it->second) {
        auto ck = pf_cool_.find(xk);
        const bool cool = ck != pf_cool_.end() && pf_now - ck->second <= (unsigned long long)pfw;
        if (!pf_last || pf_now - pf_last > (unsigned long long)pfw || cool) {
            if (!cool) pf_eager_++;
            else pf_noroom_++;
            eager_tid_[xk] = me;
            fn();
            xb_keep(false);
            return;
        }
    }
    // LRU bound (FLASH_PFGRAPH_CAP, default 4 per cache): every prompt length is its own key, so a server that sees
    // many lengths would otherwise keep instantiating graphs (device memory) until it runs out
    // (pipeline stages key their prefill batch graphs by the hop buffer parity too: twice the shapes, twice the cap)
    static const int cap0 = env_set("FLASH_PFGRAPH_CAP") ? std::max(1, env_int("FLASH_PFGRAPH_CAP", 4)) : 4;
    const int cap = p_.pp() && !env_set("FLASH_PFGRAPH_CAP") ? 2 * cap0 : cap0;
    auto& use = graph_use_[&cache];
    if (!it->second) {
        if (graph_skip()) { fn(); return; }  // after a failed retry (out of memory): no capture for a while
        if (auto et = eager_tid_.find(xk); et == eager_tid_.end() || et->second != me) {  // ([q4int2-review M4])
            eager_tid_[xk] = me;
            fn();
            xb_keep(false);
            return;
        }
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        fn();
        xb_keep(true);  // captured, not run: counted at the launch below
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        // the cap's LRU victim goes only for a graph the budget can hold (a too-big one is refused by inst_graph and
        // runs eagerly: before, a live graph was destroyed for it first; graph_headroom_review2 N2)
        int live = 0;
        for (auto& kv : cache) live += kv.second != nullptr;
        if (live >= cap && !graph_too_big(g)) {  // evict the least recently used graph (nothing of this worker is in flight: callers sync)
            CUDA_CHECK(cudaStreamSynchronize(st_));
            long long victim = 0;
            unsigned long long best = ~0ull;
            for (auto& kv : cache)
                if (kv.second && use[kv.first] < best) { best = use[kv.first]; victim = kv.first; }
            graph_forget(cache[victim]);  // (a recycled handle value must not inherit the old tick)
            CUDA_CHECK(cudaGraphExecDestroy(cache[victim]));
            cache[victim] = nullptr;
            graphs_evicted_++;
        }
        // little free memory: every cached graph of the card is dropped and the instantiate retried (kv_seq.cu)
        const char* kind = &cache == &pgraphs_ ? "prefill" : &cache == &pbgraphs_ ? "pf-batch" : &cache == &pmgraphs_ ? "pf-multi" : "cached";
        const bool ok = inst_graph(&it->second, g, kind);
        CUDA_CHECK(cudaGraphDestroy(g));
        if (!ok) {  // still no room: this key runs eagerly (the captured work never ran)
            if (gbig_last_) gbig_keys_.insert(xk);
            if (pfc && pf_noroom_last_) pf_cool_[xk] = pf_now;  // no new capture try for a window
            fn();
            return;
        }
    }
    use[key] = ++graph_tick_;
    if (auto xi = xb_key_.find(xk); xi != xb_key_.end())
        for (int k = 0; k < XB_N; k++) xb_[k] += xi->second[k];
    if (!launch_graph(it->second)) fn();  // out of memory at the launch: graphs dropped, this key eagerly
}


void Worker::prefill(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, const int* mtp_toks, int* draft) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    qe_wd_crumb(wdid_, dev_, "prefill chunk (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(m >= 1 && m <= PFM, "flash prefill m=%d", m);
    CHECK(pos + m <= max_ctx_, "flash: context %d > %d", pos + m, max_ctx_);
    bt_want_ = lend_take(m);  // [q4pf-pfm-lend] chunk rows past lend_rows_ live in lent memory
    ec_tick(pos + m, 1);
    bt_want_ = false;
    const bool mf = mtp_toks && has_mtp_;
    use(pfb_);
    pf_ = true;
    xs_now_ = false;  // [disk-tier-r5b] (chunk prefill: no exact staging)
    rd_pos_ = pos;
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    pfh_pos_[0] = pos;
    pfh_pos_[1] = prev_m_;
    memcpy(pfh_tok_, tokens, (size_t)m * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows) memcpy(pfh_ple_, ple_rows, (size_t)m * H * 2);
    if (mf) memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (mf << 2) | (sel_on_ << 1) | (prev_m_ > 0 ? 1 : 0) | ((long long)sampling_ << 3) |
                          ((long long)con_ << 50);
    pp_in_rows(pfb_.R, m);  // pipeline stage: the previous stage's rows straight into the chunk's R (no embedding)
    run_cached(pgraphs_, key, [&] { prefill_body(m, mf, 0); });
    CHECK(!p_.pp() || R_ == pfb_.R, "flash: pipeline stage %d: the prefill rows did not end in the batch R", p_.stage);
    pp_out_rows(pfb_.R, m);
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, m);  // [q35-dflash-build]
    *out = pfh_out_[0];
    if (draft) *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

