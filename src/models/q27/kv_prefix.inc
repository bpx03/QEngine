// 27B engine (Engine: scheduler, slots, archive): shared prefixes, admission, masks, reset. Lines 1618-2005 of engine.cpp before the q27 split.
// Holds: find_prefix, drop_lru_prefix, prefix_room, materialize_prefix, attach / detach, copy_rows, slot_info, archive_info, pause_for, can_admit, mask / spec io, constrain, ban, logits capture, use_slot, warmup, reset_slot, reset, lcp_of.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- shared prefix regions
int Engine::find_prefix(const int* ids, int n, long long sk) const {
    for (size_t i = 0; i < pres_.size(); i++)
        if (pres_[i].sk == sk && pres_[i].n <= n && std::equal(pres_[i].toks.begin(), pres_[i].toks.end(), ids)) return i;
    return -1;
}

bool Engine::drop_lru_prefix() {
    int v = -1;
    for (size_t i = 0; i < pres_.size(); i++)
        if (pres_[i].refs == 0 && (v < 0 || pres_[i].used < pres_[v].used)) v = i;
    if (v < 0) return false;
    if (pool_log_) printf("pool: prefix %d tokens at %zu dropped\n", pres_[v].n, pres_[v].off), fflush(stdout);
    pres_.erase(pres_.begin() + v);
    for (auto& q : seqs_)
        if (q.pre > v) q.pre--;
    return true;
}

// Offset of a free gap of n rows for a prefix region, taken from the top of the pool (so the
// conversations, packed from the bottom, never have to move it): compaction, unreferenced
// prefixes and idle conversations give way in that order. SIZE_MAX: no room.
size_t Engine::prefix_room(int n, const std::vector<int>& protect) {
    finish();  // regions may move (compaction): no step queued ahead may be in flight
    auto top_gap = [&]() -> size_t {
        std::vector<std::pair<size_t, size_t>> used;
        used_intervals(used);
        const size_t need = units(n);
        size_t cur = pool_tokens_;
        for (auto it = used.rbegin(); it != used.rend(); ++it) {
            if (cur >= it->second && cur - it->second >= need) return cur - need;
            cur = std::min(cur, it->first);
        }
        return cur >= need ? cur - need : ~(size_t)0;
    };
    size_t off = top_gap();
    if (off != ~(size_t)0) return off;
    compact();
    if ((off = top_gap()) != ~(size_t)0) return off;
    while (drop_lru_prefix())
        if ((off = top_gap()) != ~(size_t)0) return off;
    while (evict_one(-1, protect)) {
        compact();
        if ((off = top_gap()) != ~(size_t)0) return off;
    }
    return ~(size_t)0;
}

// A pool region with the KV rows of a pinned prefix (from its host copy): index in pres_, -1
// if the pool has no room.
int Engine::materialize_prefix(const KvArchive& a, const std::vector<int>& protect) {
    const int have = find_prefix(a.toks.data(), a.n, a.sk);
    if (have >= 0 && pres_[have].n == a.n) return have;
    const size_t off = prefix_room(a.n, protect);
    if (off == ~(size_t)0) return -1;
    GpuPrefix p;
    p.toks = a.toks;
    p.n = a.n;
    p.sk = a.sk;
    p.off = off;
    p.used = ++tick_;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->region_xfer(off, a.n, 0, 0, a.n, a.n, &b, kArchiveChunk, false, false);
    });
    if (pool_log_) printf("pool: prefix %d tokens materialized at %zu\n", a.n, off), fflush(stdout);
    pres_.push_back(std::move(p));
    return pres_.size() - 1;
}

void Engine::attach(int slot, int pre) {
    Seq& q = seqs_[slot];
    if (q.pre == pre) return;
    detach(slot);
    GpuPrefix& p = pres_.at(pre);
    q.pre = pre;
    q.split = p.n;
    if (q.max_t > 0) q.max_t += p.n;  // the own region keeps its rows: they are keys from split on
    p.refs++;
    p.used = ++tick_;
    pool_->run([&](int r) {
        workers_[r]->set_prefix(slot, p.off, p.n);
        workers_[r]->clear_graphs(slot);
    });
}

void Engine::detach(int slot) {
    Seq& q = seqs_[slot];
    if (q.pre < 0) return;
    pres_.at(q.pre).refs--;
    if (q.max_t > 0) q.max_t -= q.split;
    q.pre = -1;
    q.split = 0;
    pool_->run([&](int r) {
        workers_[r]->set_prefix(slot, 0, 0);
        workers_[r]->clear_graphs(slot);
    });
}

// Keys [lo, hi) of slot src into slot dst (each side's own region or shared prefix; keys the
// destination reads from its prefix are not written).
void Engine::copy_rows(int dst, int src, int lo, int hi) {
    const Seq &d = seqs_[dst], &s = seqs_[src];
    lo = std::max(lo, d.split);
    if (hi <= lo) return;
    std::vector<int> cuts = {lo, hi};
    if (s.split > lo && s.split < hi) cuts.push_back(s.split);
    std::sort(cuts.begin(), cuts.end());
    for (size_t i = 0; i + 1 < cuts.size(); i++) {
        const int a = cuts[i], b = cuts[i + 1];
        const bool from_pre = b <= s.split;
        const size_t src_off = from_pre ? pres_.at(s.pre).off : s.off;
        const int src_cap = from_pre ? pres_.at(s.pre).n : rows_of(s), src_split = from_pre ? 0 : s.split;
        pool_->run([&](int r) {
            workers_[r]->copy_keys(src_off, src_cap, src_split, d.off, rows_of(d), d.split, a, b);
        });
    }
}

void Engine::slot_info(int i, long long* out) const {
    const Seq& q = seqs_.at(i);
    const auto p = paused_.find(i);
    out[0] = q.off; out[1] = q.max_t; out[2] = p != paused_.end() ? p->second.pos : q.pos; out[3] = q.active;
    out[4] = q.used; out[5] = q.prio; out[6] = q.vwait ? 2 : q.paused;  // (2: paused / waiting under VRAM pressure)
}

int Engine::num_pinned() const {
    int c = 0;
    for (auto& a : archives_) c += a.pinned;
    return c;
}

void Engine::archive_info(double* out) const {
    out[0] = out[1] = out[2] = out[3] = 0;
    out[4] = hpool_.pinned_bytes();
    out[5] = hpool_.used_bytes();
    for (auto& a : archives_) {
        if (a.ram) out[0] += 1, out[1] += a.total;
        if (!a.path.empty()) out[2] += 1, out[3] += a.file_bytes();
    }
}

// headroom counted per sequence at admission (its growth before it has to move); QE_ADMIT_HEADROOM overrides
static size_t admit_headroom() {
    static const size_t ah = env_ll("QE_ADMIT_HEADROOM", 8192);  // 16384 admitted only 22 of 32 sequences on 2 GPUs
    return ah;
}

// headroom of a running sequence: admit_headroom(), but no more than its reply can still grow (the first set_limit after
// its start, Seq::rlim: the request's max_tokens, never a later temporary step cap) plus a margin of 1024 tokens; room_or_pause covers growth past it. With 32 slots on 2 cards the 8,192
// rows per sequence capped the seats that fill ( part B). QE_ADMIT_BY_LIMIT=0: always admit_headroom
static size_t seq_headroom(size_t ah, int pos, int end) {
    static const bool by_limit = env_int("QE_ADMIT_BY_LIMIT", 1) != 0;
    if (!by_limit || end <= 0) return ah;
    const size_t left = end > pos ? (size_t)(end - pos) : 0;
    return std::min(ah, left + 1024);
}

bool Engine::pause_for(int n, int /*prio: ignored, user decision 2026-11-12*/) {
    const size_t ah = admit_headroom();
    if (n > max_ctx_) return false;
    bool slot = false;
    size_t used = 0;
    struct V { int j; size_t u; };
    std::vector<V> vs;
    for (size_t i = 0; i < seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!q.active) slot = true;
        else if (pf_of(i)) used += units_of(q);
        else if (!q.paused) {
            const size_t u = units(std::min<size_t>((size_t)q.pos - q.split + seq_headroom(ah, q.pos, q.rlim), max_ctx_));
            used += u;
            if (q.max_t > 0 && q.pos > q.split) vs.push_back({(int)i, u});
        }
    }
    for (auto& p : pres_) used += units(p.n);
    const size_t need = units(std::min<size_t>((size_t)n + ah, max_ctx_));
    if (!slot) return false;  // every slot is taken: pausing frees no slot
    if (used + need <= pool_tokens_) return true;
    // the pool's own preemption order (room_or_pause): the most recently admitted first, every conversation alike
    std::stable_sort(vs.begin(), vs.end(), [&](const V& a, const V& b) { return qe_pool::pauses_first(seqs_[a.j].admit, seqs_[b.j].admit); });
    size_t k = 0, left = used;
    while (k < vs.size() && left + need > pool_tokens_) left -= vs[k++].u;
    if (left + need > pool_tokens_) return false;  // pausing all of them would not make it fit: pause none
    for (size_t i = 0; i < k; i++) {
        if (pool_log_)
            printf("pool: pausing slot %d for a %d-token start\n", vs[i].j, n),
                fflush(stdout);
        if (!pause_slot(vs[i].j)) return false;
    }
    return true;
}

bool Engine::can_admit(int n) {
    const size_t ah = admit_headroom();
    bool slot = false;
    size_t used = 0;
    for (size_t i = 0; i < seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!q.active) slot = true;
        else if (pf_of(i)) used += units_of(q);  // its region already holds the whole prompt
        else if (q.paused) used += units(std::min<size_t>((size_t)paused_.at(i).pos - q.split +
                                                          seq_headroom(ah, paused_.at(i).pos, q.rlim), max_ctx_));  // resumes first
        else used += units(std::min<size_t>((size_t)q.pos - q.split + seq_headroom(ah, q.pos, q.rlim), max_ctx_));
    }
    for (auto& p : pres_) used += units(p.n);
    const size_t need = used + units(std::min<size_t>((size_t)n + ah, max_ctx_));
    if (slot && n <= max_ctx_ && need > pool_tokens_) give_back(-1);  // [dyn-slots-r5] (lazy: empty slots' state back first)
    if (slot && n <= max_ctx_ && need > pool_tokens_ && pool_tokens_ < pool_tokens0_)
        pool_regrow_now(need);  // (a pool shrunk under VRAM pressure: back first, as far as the memory is free again)
    // [dyn-slots-r45fix] (review H1) lazy: idle conversations are evictable (left out of used), and so is their slot state: the
    // start evicts them and give_back returns their state, so the pool can reach the ceiling with only the active slots and
    // the new one backed (VRAM taken by others stays subtracted: admit_pool)
    size_t room = pool_tokens_;
    if (lazy_slots_ && slot && n <= max_ctx_ && need > room) {
        int na = 0;
        for (size_t i = 0; i < seqs_.size(); i++) na += seqs_[i].active || pf_of(i) || (int)i == bg_.slot;
        room = slotp::admit_pool(pool_tokens_, pool_tokens0_, ceiling_for(na + 1));
    }
    return slot && n <= max_ctx_ && need <= room;
}

unsigned* Engine::mask_buffer(int slot) {
    CHECK(slot >= 0 && slot < (int)seqs_.size(), "mask_buffer slot %d", slot);
    if (mask_host_.size() < seqs_.size()) mask_host_.resize(seqs_.size(), nullptr);
    if (!mask_host_[slot]) {
        const size_t bytes = ((size_t)cfg_.vocab + 31) / 32 * 4 * (kMaxSpecK + 1);
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&mask_host_[slot], bytes));
        memset(mask_host_[slot], 0xff, bytes);
    }
    return mask_host_[slot];
}

int* Engine::spec_io(int slot) {
    CHECK(slot >= 0 && slot < (int)seqs_.size(), "spec_io slot %d", slot);
    if (spec_io_.size() < seqs_.size()) spec_io_.resize(seqs_.size(), nullptr);
    if (!spec_io_[slot]) {
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&spec_io_[slot], 32 * 4));
        memset(spec_io_[slot], 0, 32 * 4);
    }
    return spec_io_[slot];
}

int Engine::con_kv(int slot, int cap) {
    const int* io = spec_io(slot);
    return std::max(0, std::min({io[16], cap, kMaxSpecK}));
}

void Engine::push_mask(int slot) {
    const unsigned* h = mask_buffer(slot);
    pool_->run([&](int r) { workers_[r]->upload_mask(slot, h); });
}

void Engine::constrain(int slot, bool on) {
    Seq& q = seqs_.at(slot);
    if (on && !q.constrained) finish_for(slot);  // nothing of this slot may be queued ahead
    if (!on && q.constrained) {  // back to free decoding mid-reply (forced close of <think>): the lookup histories
        if (slot == cur_) lk_slot_ = -1;  // missed the constrained steps' tokens: rebuilt at the next step
        lkb_inval(slot);
    }
    q.constrained = on;
    if (on) {
        int* io = spec_io(slot);
        io[0] = io[16] = 0;
        push_mask(slot);
    }
    pool_->run([&](int r) { workers_[r]->set_constrained(slot, on); });
}

void Engine::ban(int slot, const int* ids, int n) {
    Seq& q = seqs_.at(slot);
    std::vector<unsigned> m;
    bool any = false;
    if (n > 0) {
        m.assign(((size_t)cfg_.vocab + 31) / 32, 0xFFFFFFFFu);
        for (int i = 0; i < n; i++)
            if (ids[i] >= 0 && ids[i] < cfg_.vocab) {
                m[ids[i] >> 5] &= ~(1u << (ids[i] & 31));
                any = true;
            }
    }
    if (!any && !q.banned) return;
    finish_for(slot);  // nothing of this slot queued ahead under the old setting
    q.banned = any;
    const unsigned* h = any ? m.data() : nullptr;
    pool_->run([&](int r) { workers_[r]->set_ban(slot, h); });
}

void Engine::logits_capture(int slot, bool on) {
    pool_->run([&](int r) { workers_[r]->set_lp(slot, on); });
}

bool Engine::logits_read(int slot, int row, float* out) {
    if (row < 0 || row > kMaxSpecK) return false;
    for (auto& w : workers_) w->lp_read(slot, row, out);
    return true;
}

void Engine::use_slot(int i) {
    if (lazy_slots_ && !workers_[0]->slot_backed(i)) {  // [dyn-slots-r5] never expected: every path picks a backed slot
        fprintf(stderr, "[qengine] BUG: slot %d selected without its state: backing it now\n", i);
        if (!back_slot(i, "selected without its state")) {
            // [dyn-slots-r45fix] (review M1) degrade, never abort: the selected slot (always backed) stays selected. The callers
            // that reach this restore an earlier selection of a slot that was empty when its state went back (nothing runs
            // there); every slot that holds or runs a conversation is backed
            CHECK(cur_ >= 0, "slot %d selected without its state, no memory to back it", i);  // (only before the first select)
            fprintf(stderr, "[qengine] slot %d has no state and no memory to back it: slot %d stays selected\n", i, cur_);
            return;
        }
    }
    if (mkv_slot_ >= 0 && i != mkv_slot_) mkv_catch_up();  // [q27-mtpkv-defer] (while its slot is still bound)
    lk_slot_ = -1;  // the device lookup history is the current sequence's
    cur_ = i;
    pool_->run([&](int r) { workers_[r]->select_slot(i); });
}

double Engine::warmup(int modes) {
    const auto t0 = std::chrono::steady_clock::now();
    finish();
    pool_->run([&](int r) { workers_[r]->tune_gemm(); });  // prefill GEMM configurations
    if (!has_mtp()) return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int keep = cur_;
    for (int sl = 0; sl < 1; sl++) {  // the first slot (where the first conversation lands)
        use_slot(sl);
        for (int smp = 0; smp < 2; smp++) {
            if (!(modes & (1 << smp))) continue;
            for (auto& w : workers_) w->set_sampling(samp_, smp != 0);
            pool_->run([&](int r) {
                for (int kv = 0; kv <= kMaxSpecK; kv++)
                    for (int kd = 1; kd <= kMaxSpecK; kd++) workers_[r]->run_spec(kv, kd, false);
                if (dfl_on_ && drafter_ != 0)  // DFlash2 block steps (7 drafts; after a resync 0), with and without the IF node
                    for (int pl = 0; pl < (df_plain(*workers_[r]) ? 2 : 1); pl++)  // (no plain graphs when unused: review L4)
                        for (int kv : {kDflDrafts, 0}) workers_[r]->run_spec(kv, kDflDrafts, false, false, true, false, pl != 0);
            });
        }
        for (auto& w : workers_) w->set_sampling(samp_, false);
    }
    use_slot(keep);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::reset_slot() {
    finish_for(cur_);
    if (bg_.slot == cur_) {  // its content goes: the half-made archive with it
        archive_used_ -= bg_.a.total;
        bg_ = BgArchive{};
    }
    detach(cur_);
    Seq& q = seqs_[cur_];
    q.pos = 0;
    q.seq.clear();
    pool_->run([&](int r) { workers_[r]->reset(); });
}

void Engine::reset() {  // forget every cached prefix (slots and snapshots)
    if (bg_.slot >= 0) archive_used_ -= bg_.a.total;
    bg_ = BgArchive{};
    reset_slot();
    for (size_t i = 0; i < seqs_.size(); i++) {
        detach(i);
        seqs_[i].pos = 0;
        seqs_[i].seq.clear();
        seqs_[i].paused = false;  // (its archive goes below)
    }
    paused_.clear();
    parked_.clear();  // (their archives go below; the server fails parked requests before a reset)
    pres_.clear();
    snap_host_wait();  // [q27-snapasync]
    std::lock_guard<std::mutex> lk(snap_mu_);
    for (auto& sn : snaps_) free_bufs_.push_back(std::move(sn.bufs));
    snaps_.clear();
    snap_n_ = 0;
    archives_.clear();  // disk files stay (forgotten until the next start)
    archive_used_ = disk_used_ = prefix_used_ = 0;
}

static int lcp_of(const std::vector<int>& a, const int* ids, int n) {
    int i = 0, e = std::min((int)a.size(), n);
    while (i < e && a[i] == ids[i]) i++;
    return i;
}
// the same for tokens computed with steering key ak by a request of key k: another key matches nothing
static int lcpk(const std::vector<int>& a, long long ak, long long k, const int* ids, int n) {
    return ak == k ? lcp_of(a, ids, n) : 0;
}

