// 27B worker (Worker: one card): load scratch, KV pool, slots, regions, archive copies. Lines 18-642 of engine_worker.cpp before the q27 split.
// Holds: Scratch, qe_release_load_scratch, move_pool_bytes, Worker::Worker, plan / slot bytes, slot_carve / slot_init / add_slot / slot_map, alloc_pool, pool_release_above / pool_map_upto, regions, move_region, clear_graphs, select_slot, undo_spec, dn_flush_cur, archive layout and transfers, copy_keys.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
namespace {

std::string lp(int i) { return "model.language_model.layers." + std::to_string(i) + "."; }
int round_up(int x, int m) { return (x + m - 1) / m * m; }

// Scratch device buffer reused across tensor loads.
struct Scratch {
    void* p = nullptr;
    size_t n = 0;
    void* get(size_t bytes) {
        if (bytes > n) {
            if (p) CUDA_CHECK(cudaFree(p));
            CUDA_CHECK(cudaMalloc(&p, bytes));
            n = bytes;
        }
        return p;
    }
    void release() {
        if (p) CUDA_CHECK(cudaFree(p));
        p = nullptr;
        n = 0;
    }
    ~Scratch() { if (p) cudaFree(p); }
};
thread_local Scratch g_scratch_q, g_scratch_s;

}  // namespace

// the load's staging buffers of this thread (the largest: lm_head in bf16, 0.8 GB per card on 3 cards, 1.2 GB on 2)
// given back once the weights are loaded: before the KV pool is sized, so the pool gets the room (and smaller cards
// load); a later use allocates again
size_t qe_release_load_scratch() {
    const size_t b = g_scratch_q.n + g_scratch_s.n;
    g_scratch_q.release();
    g_scratch_s.release();
    return b;
}

// (pool_shrink, a prefix region moved down below a new ceiling: ascending pieces no longer than the gap, so a piece
// never overwrites rows still to be copied)
void Worker::move_pool_bytes(size_t dst_tok, size_t src_tok, size_t tokens) {
    CUDA_CHECK(cudaSetDevice(device));
    const size_t stb = slot_token_bytes(), gap = (src_tok - dst_tok) * stb, tot = tokens * stb;
    for (size_t o = 0; o < tot; o += gap)
        CUDA_CHECK(cudaMemcpyAsync(pool_ + dst_tok * stb + o, pool_ + src_tok * stb + o, std::min(gap, tot - o), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

Worker::Worker(const Config& cfg, const std::vector<CardPlan>& plan, int rank_, int device_,
               const Comm& comm)
    : rank(rank_), device(device_), c_(cfg), p_(plan[rank_]), ngpu_(plan.size()), comm_(comm) {
    dpath_[0] = dpath_[1] = comm.dxfer;  // (QE_DECODE_COMM=host forced, or the rule pick before the calibration)
}

size_t Worker::slot_token_bytes() const { return tok_bytes_; }

// Pool bytes per token: every local head contributes its share A/P of a head's bytes per key;
// rounded up to 256 so region bases stay aligned. A region of cap keys holds pm_cap(cap) rows
// per head, at most cap * A/P + A(P - A)/P: that excess (over all heads) is the slack every region
// takes beyond cap tokens.
void Worker::plan_bytes() {
    head_tok_bytes_ = (size_t)c_.n_full() * 2 * kv_row() + (has_mtp ? (size_t)2 * mtp_row() : 0);
    double per_tok = 0, slack = 0;
    for (int j = 0; j < ash_.nkv; j++) {
        const PosMap& m = ash_.kv_pm[j];
        per_tok += (double)head_tok_bytes_ * m.A / m.P;
        if (m.A != m.P) slack += (double)head_tok_bytes_ * m.A * (m.P - m.A) / m.P;
    }
    tok_bytes_ = ((size_t)std::ceil(per_tok) + 255) / 256 * 256;
    slack_tokens_ = slack > 0 ? (size_t)std::ceil(slack / tok_bytes_) + 1 : 0;
}

size_t Worker::kv4_stage_bytes_per_key() const {
    if (!kv4_) return 0;
    double rows = 0;
    for (int j = 0; j < ash_.nkv; j++) rows += (double)ash_.kv_pm[j].A / ash_.kv_pm[j].P;
    return (size_t)std::ceil(rows * 2 * 256 * (env_int("QE_KV4_STAGE16", 0) ? 2 : 1));
}

size_t Worker::fp8_token_bytes() const {
    const size_t h = (size_t)c_.n_full() * 2 * 256 + (has_mtp ? (size_t)2 * mtp_row() : 0);
    double per = 0;
    for (int j = 0; j < ash_.nkv; j++) per += (double)h * ash_.kv_pm[j].A / ash_.kv_pm[j].P;
    return ((size_t)std::ceil(per) + 255) / 256 * 256;
}

void Worker::kv4_stage_alloc(int cap) {
    if (!kv4_) return;
    CUDA_CHECK(cudaSetDevice(device));
    const size_t rows = head_rows(ash_, ash_.nkv, cap);
    const size_t e = env_int("QE_KV4_STAGE16", 0) ? 2 : 1;
    kv4_k_ = (uint8_t*)dalloc(rows * 256 * e, false);
    kv4_v_ = (uint8_t*)dalloc(rows * 256 * e, false);
    kv4_cap_ = cap;
}

void Worker::set_plan(const CardPlan& p) {
    p_ = p;
    for (int j = 0; j < ash_.nkv; j++) {
        ash_.kv_pm[j] = p_.kv_pm[j];
        ash_.kv_x[j] = p_.kv_x[j];
        // the pair's index in a card's buffers: 0 when the writer is the lower-ranked card
        xridx_[j] = p_.kv_peer[j] < rank ? 0 : 1;  // the peer writes into mine
        xsidx_[j] = rank < p_.kv_peer[j] ? 0 : 1;  // I write into the peer's
    }
    plan_bytes();
}

size_t Worker::slot_fixed_bytes() const {
    return (size_t)c_.n_lin() *
               (kStateSlots * dn_slot_floats_ * 4 + (size_t)kConvRing * dn_ch_ * 2 +
                (dn_defer_on() ? dn_pend_layer_floats() * 4 : 0)) + 256;
}

size_t Worker::free_bytes() const {
    CUDA_CHECK(cudaSetDevice(device));
    gemv_workspace_init();
    size_t fr, tot;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    return fr;
}

void Worker::snap_init() {  // [q27-snapasync] (before the slots and the KV pool; without it snapshot_save_async is synchronous)
    CUDA_CHECK(cudaSetDevice(device));
    if (snap_hist_ || c_.n_lin() == 0) return;
    snap_hist_ = (bf16*)dalloc((size_t)c_.n_lin() * kConvRing * dn_ch_ * 2, false);
    CUDA_CHECK(cudaStreamCreateWithFlags(&snap_st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&snap_ev0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&snap_ev_, cudaEventDisableTiming));
}

// [dyn-slots-r5] the slot's state buffers from A (pointers only, nothing written): A = dalloc for a slot allocated at load, or
// a carve of the slot's reserved VMM range (lazy)
void Worker::slot_carve(SeqSlot& sl, const std::function<void*(size_t)>& A) {
    for (auto& L : layers_) {
        if (L.full) {
            sl.kc.push_back(nullptr);
            sl.vc.push_back(nullptr);
        } else {
            sl.S.push_back((float*)A(kStateSlots * dn_slot_floats_ * 4));
            sl.hist.push_back((bf16*)A((size_t)kConvRing * dn_ch_ * 2));
        }
    }
    sl.rdelta = (int*)A(4);
    sl.dn_cur = (int*)A(4);
    sl.dn_save = (int*)A(4);
    if (dn_defer_on()) {
        sl.dn_pn = (int*)A(8);
        sl.dn_pend = (float*)A((size_t)c_.n_lin() * dn_pend_layer_floats() * 4);
    }
    {  // speculative-decoding state of this sequence
        int* sp = (int*)A(128 * 4);
        SpecState& ss = sl.spec;
        ss.tokens = (int*)A(kChunk * 4);
        ss.out = (int*)A(kChunk * 4);
        ss.mtp_tok = (int*)A(kChunk * 4);
        ss.mtp_out = (int*)A(kChunk * 4);
        ss.pos = sp;
        ss.emit = sp + 64;         // [32]: count + up to 1 + kMaxLookupK tokens
        ss.acc = sp + 32;
        ss.mtp_pos = sp + 33;
        ss.hrow = sp + 34;
        ss.drafts = sp + 40;       // [8]
        sl.pos8 = sp + 36;
        sl.sib = sp + 96;          // [32] (zeroed in slot_init)
        sl.mpos8 = sp + 37;
        ss.eos0 = c_.eos;
        ss.eos1 = c_.eos2;
        sl.sp = (SampleParams*)A(sizeof(SampleParams));
        sl.pen = (PenState*)A(pen_state_bytes(c_.vocab));
        sl.mask = (unsigned*)A(mask_words() * (kMaxSpecK + 1) * 4);
        sl.ban = (unsigned*)A(mask_words() * 4);
    }
}

// the slot's buffers to their start values, then its recurrent state reset (as a new slot)
void Worker::slot_init(int i) {
    SeqSlot& sl = slots_.at(i);
    CUDA_CHECK(cudaMemset(sl.rdelta, 0, 4));
    if (sl.dn_pn) {
        CUDA_CHECK(cudaMemset(sl.dn_pn, 0, 8));
        CUDA_CHECK(cudaMemset(sl.dn_pend, 0, (size_t)c_.n_lin() * dn_pend_layer_floats() * 4));
    }
    CUDA_CHECK(cudaMemset(sl.spec.pos, 0, 128 * 4));
    pen_reset(sl.pen, c_.vocab, nullptr, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    SampleParams d{1.f, 1.f, kTopK, 0.f, 0, 0};
    d.pen = sl.pen;
    CUDA_CHECK(cudaMemcpy(sl.sp, &d, sizeof(d), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(sl.mask, 0xff, mask_words() * (kMaxSpecK + 1) * 4));
    CUDA_CHECK(cudaMemset(sl.ban, 0xff, mask_words() * 4));
    sl.sampling = sl.constrained = sl.banned = false;
    const int prev = cur_slot_;
    select_slot(i);
    reset();
    if (prev >= 0) select_slot(prev);
}

void Worker::add_slot(bool lazy) {
    CUDA_CHECK(cudaSetDevice(device));
    SeqSlot sl;  // KV region: set_region (KV pool)
    qe_vmm::Range vr;
    if (lazy) {  // [dyn-slots-r5] the layout first (offsets from 0), then the reserve and the same carve at its base
        size_t off = 0;
        char* base = nullptr;
        auto carve = [&](size_t b) -> void* {
            off = (off + 255) / 256 * 256;
            void* p = base + off;
            off += b;
            return p;
        };
        SeqSlot probe;
        slot_carve(probe, carve);
        const size_t total = off;
        if (!vr.reserve(device, total, (size_t)2 << 20, "slot state")) lazy = false;  // (no VMM: allocated now, as before)
        else {
            base = vr.base;
            off = 0;
            slot_carve(sl, carve);
            slot_lazy_b_ = vr.total;
        }
    }
    if (!lazy) slot_carve(sl, [&](size_t b) { return dalloc(b, false); });
    if (lkb_cap_ > 0) lkb_alloc(sl);
    slots_.push_back(sl);
    slot_vr_.push_back(std::move(vr));
    slot_back_.push_back(lazy ? 0 : 1);
    if (!lazy) slot_init((int)slots_.size() - 1);
}

bool Worker::slot_map(int i) {
    if (slot_backed(i)) return true;
    CUDA_CHECK(cudaSetDevice(device));
    qe_vmm::Range& vr = slot_vr_.at(i);
    size_t added = 0;
    if (!vr.map_upto(vr.total, stream, &added, false)) {
        vr.release_above(0);
        return false;
    }
    cache_bytes += added;
    slot_back_[i] = 1;
    slot_init(i);
    return true;
}

void Worker::slot_unmap(int i) {
    if (!slot_backed(i) || slot_vr_.at(i).empty()) return;
    CUDA_CHECK(cudaSetDevice(device));
    snap_join();
    CUDA_CHECK(cudaDeviceSynchronize());
    cache_bytes -= std::min(cache_bytes, slot_vr_[i].release_above(0));
    slot_back_[i] = 0;
}

// ---------------------------------------------------------------- KV pool
// A slot's KV region is cap tokens (+ region_slack) at token offset off of the pool: per
// full-attention layer k then v (the local heads one after another, pm_cap(cap) rows of 256 each:
// [cap] rows for a whole head, the rows of the owned positions for a split one), then the MTP
// layer's k and v. The layout depends on cap, so resizing a region moves its rows (move_region).
void Worker::alloc_pool(size_t tokens) {
    CUDA_CHECK(cudaSetDevice(device));
    const size_t bytes = tokens * slot_token_bytes();
    // [dyn-slots-r3] the chunk code lives in src/common/memory_vmm.h now (shared with the Qwen4 / Flash-Next slot state blocks)
    // ([dyn-slots-r3fix] review M4.5: the error clear only on the VMM path, as before the move)
    if (env_int("QE_VRAM_ADAPT", 1) && qe_vmm::supported(device)) {
        if (pool_vr_.reserve(device, bytes, (size_t)env_int("QE_VRAM_CHUNK_MB", 64) << 20, "KV pool")) {
            pool_ = pool_vr_.base;
            if (pool_map_upto(bytes)) return;  // (pool_map_upto zeroes and counts the mapped chunks; review N-L8)
            pool_release_above(0);
            pool_vr_.free_all();
            pool_ = nullptr;
        }
        (void)cudaGetLastError();
    }
    pool_ = (char*)dalloc(bytes, false);
}

size_t Worker::free_mem() const {
    size_t f = 0, t = 0;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemGetInfo(&f, &t));
    return f;
}

size_t Worker::pool_release_above(size_t bytes) {
    if (pool_vr_.empty()) return 0;
    CUDA_CHECK(cudaSetDevice(device));
    const size_t freed = pool_vr_.release_above(bytes);
    cache_bytes -= std::min(cache_bytes, freed);
    return freed;
}

bool Worker::pool_map_upto(size_t bytes) {
    if (pool_vr_.empty()) return true;
    CUDA_CHECK(cudaSetDevice(device));
    size_t added = 0;
    const bool ok = pool_vr_.map_upto(bytes, stream, &added);  // (zeroed on this worker's stream, synchronized: review N-M1)
    cache_bytes += added;
    return ok;
}

void Worker::region_arrays(size_t off, int cap, std::vector<std::pair<char*, size_t>>& out) const {
    out.clear();  // (base of array, bytes per row) in layout order
    char* p = pool_ + off * slot_token_bytes();
    const size_t e = kv_row(), me = mtp_row();
    const size_t rows = head_rows(ash_, ash_.nkv, cap);  // all local heads
    for (int f = 0; f < 2 * c_.n_full(); f++) {
        out.emplace_back(p, e);
        p += rows * e;
    }
    if (has_mtp)
        for (int f = 0; f < 2; f++) {
            out.emplace_back(p, me);
            p += rows * me;
        }
    CHECK((size_t)(p - (pool_ + off * slot_token_bytes())) <= ((size_t)cap + slack_tokens_) * slot_token_bytes(),
          "region of %d keys exceeds its pool units", cap);
}

void Worker::set_prefix(int slot, size_t off, int n) {
    lsa_invalidate(slot, 0);
    SeqSlot& sl = slots_.at(slot);
    sl.split = n;
    sl.kc2.assign(c_.n_full(), nullptr);
    sl.vc2.assign(c_.n_full(), nullptr);
    sl.mkc2 = sl.mvc2 = nullptr;
    if (n > 0) {
        std::vector<std::pair<char*, size_t>> a;
        region_arrays(off, n, a);
        for (int f = 0; f < c_.n_full(); f++) {
            sl.kc2[f] = a[2 * f].first;
            sl.vc2[f] = a[2 * f + 1].first;
        }
        if (has_mtp) {
            sl.mkc2 = (const bf16*)a[2 * c_.n_full()].first;
            sl.mvc2 = (const bf16*)a[2 * c_.n_full() + 1].first;
        }
    }
    if (slot == cur_slot_) select_slot(slot);
}

void Worker::set_region(int slot, size_t off, int cap) {
    SeqSlot& sl = slots_.at(slot);
    std::vector<std::pair<char*, size_t>> a;
    region_arrays(off, cap, a);
    sl.max_t = cap;
    sl.off = off;
    for (int f = 0; f < c_.n_full(); f++) {
        sl.kc[f] = cap ? a[2 * f].first : nullptr;
        sl.vc[f] = cap ? a[2 * f + 1].first : nullptr;
    }
    if (has_mtp) {
        sl.mkc = cap ? (bf16*)a[2 * c_.n_full()].first : nullptr;
        sl.mvc = cap ? (bf16*)a[2 * c_.n_full() + 1].first : nullptr;
    }
    if (slot == cur_slot_) select_slot(slot);
}

// memmove on the device: chunks no longer than the distance, in the safe direction
void Worker::move_bytes(char* dst, const char* src, size_t len) {
    if (dst == src || !len) return;
    const size_t d = dst > src ? dst - src : src - dst;
    if (d >= len) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, len, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (dst < src)
        for (size_t o = 0; o < len; o += d)
            CUDA_CHECK(cudaMemcpyAsync(dst + o, src + o, std::min(d, len - o), cudaMemcpyDeviceToDevice, stream));
    else
        for (size_t end = len; end > 0;) {
            const size_t c = std::min(d, end);
            end -= c;
            CUDA_CHECK(cudaMemcpyAsync(dst + end, src + end, c, cudaMemcpyDeviceToDevice, stream));
        }
}

// Moves rows [0, rows) (keys [split, split + rows)) of every (array, kv head) of a region from
// (off0, cap0) to (off1, cap1). Every array moves the same way (all up or all down: same cap, or
// same offset, so the array bases shift monotonically), so going through them from the far end in
// that direction never overwrites rows that have not moved yet.
void Worker::move_region(size_t off0, int cap0, size_t off1, int cap1, int split, int rows) {
    CUDA_CHECK(cudaSetDevice(device));
    const size_t tb = slot_token_bytes(), sl = slack_tokens_;  // any order when the bytes do not overlap
    const bool disjoint = off1 * tb >= (off0 + cap0 + sl) * tb || (off1 + cap1 + sl) * tb <= off0 * tb;
    CHECK(disjoint || off0 == off1 || cap0 == cap1, "move_region");
    std::vector<std::pair<char*, size_t>> a0, a1;
    region_arrays(off0, cap0, a0);
    region_arrays(off1, cap1, a1);
    struct Item { char* dst; const char* src; size_t len; };
    std::vector<Item> items;
    for (size_t i = 0; i < a0.size(); i++)
        for (int j = 0; j < ash_.nkv; j++) {
            const PosMap& m = ash_.kv_pm[j];
            const size_t n = pm_rank(m, split + rows) - pm_rank(m, split);
            items.push_back({a1[i].first + head_rows(ash_, j, cap1) * a1[i].second,
                             a0[i].first + head_rows(ash_, j, cap0) * a0[i].second, n * a0[i].second});
        }
    const bool up = off1 > off0 || cap1 > cap0;
    if (up) std::reverse(items.begin(), items.end());
    for (auto& it : items) move_bytes(it.dst, it.src, it.len);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::clear_graphs(int slot) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    graphs_.erase_if([&](const auto& k) { return std::get<3>(k) == slot; });
    for (auto it = eager_seen_.begin(); it != eager_seen_.end();)
        it = std::get<3>(*it) == slot ? eager_seen_.erase(it) : std::next(it);
    spec_graphs_.erase_if([&](const auto& k) { return std::get<3>(k) == slot; });
    const std::string tag = "|" + std::to_string(slot) + ":";  // batch keys: kd|slot:kv:..|..
    batch_graphs_.erase_if([&](const std::string& k) { return k.find(tag) != std::string::npos; });
}

void Worker::select_slot(int i) {
    SeqSlot& sl = slots_.at(i);
    cur_slot_ = i;
    ash_.max_t = sl.max_t;
    ash_.split = sl.split;
    ash_.rdelta = sl.rdelta;
    size_t f = 0, l = 0;
    for (auto& L : layers_) {
        if (L.full) {
            L.fa.kc = sl.kc[f];
            L.fa.vc = sl.vc[f];  // void* (bf16 or e4m3)
            L.fa.kc2 = sl.split ? sl.kc2[f] : nullptr;
            L.fa.vc2 = sl.split ? sl.vc2[f] : nullptr;
            f++;
        } else {
            L.dn.S = sl.S[l];
            L.dn.hist = sl.hist[l];
            l++;
        }
    }
    mtp_.kc = sl.mkc;
    mtp_.vc = sl.mvc;
    mtp_.kc2 = sl.mkc2;
    mtp_.vc2 = sl.mvc2;
    dn_cur_ = sl.dn_cur;
    dn_save_ = sl.dn_save;
    dn_pn_ = sl.dn_pn;
    dn_pend_ = sl.dn_pend;
    spec_ = sl.spec;
    sib_ = sl.sib;
    tokens_ = spec_.tokens;
    pos_ = spec_.pos;
    out_tok_ = spec_.out;
    sp_ = sl.sp;
    sampling = sl.sampling;
    constrained = sl.constrained;
    banned = sl.banned;
    lp_on_ = sl.lp_on;
}

// Deferred commit: dn_stash_seg left the undo in (dn_save, dn_pn[1]): a step that stashed its rows
// committed the previous ones (S[cur] after it, nothing pending); a single-row step that wrote
// the state directly goes back to the old slot with the old pending rows.
void Worker::undo_spec() {
    snap_join();  // [q27-snapasync]
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpyAsync(dn_cur_, dn_save_, 4, cudaMemcpyDeviceToDevice, stream));
    // [q27-mtpkv-defer] the undone block step's rows leave the ring (its fill of committed rows, if any, stands)
    if (mkv_ctr_) CUDA_CHECK(cudaMemcpyAsync(mkv_ctr_, mkv_ctr_ + 2, 4, cudaMemcpyDeviceToDevice, stream));
    if (dn_pn_) CUDA_CHECK(cudaMemcpyAsync(dn_pn_, dn_pn_ + 1, 4, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::dn_flush_cur(cudaStream_t st) {
    if (!dn_pn_) return;
    DnFlush r{};
    int li = 0;
    for (auto& L : layers_)
        if (!L.full) r.S[li++] = L.dn.S;
    r.cur = dn_cur_;
    r.pn = dn_pn_;
    r.pend = dn_pend_;
    dn_flush(r, li, dsh_, dn_slot_floats_, st);
}

// Host layout of the keys [lo, hi) of every (layer, local kv head, k|v) array: the rows this card
// owns (pm_rank(hi) - pm_rank(lo) per head), after the delta-net state
template <typename F>
static void archive_layout(size_t dn_bytes, int nfull, const AttnShape& s, bool mtp, size_t esz, size_t mesz,
                           int lo, int hi, size_t chunk, F&& piece) {
    int ci = 0;
    size_t off = 0;
    auto place = [&](size_t bytes) {
        if (off + bytes > chunk) { ci++; off = 0; }
        const size_t o = off;
        off += bytes;
        return std::make_pair(ci, o);
    };
    auto p = place(dn_bytes);
    piece(-1, 0, 0, p.first, p.second, (size_t)0);  // delta-net state
    for (int f = 0; f < nfull + (mtp ? 1 : 0); f++)
        for (int j = 0; j < s.nkv; j++) {
            const size_t rows = pm_rank(s.kv_pm[j], hi) - pm_rank(s.kv_pm[j], lo);
            for (int kvv = 0; kvv < 2; kvv++) {
                p = place(rows * (f < nfull ? esz : mesz));  // (bytes per row)
                piece(f, j, kvv, p.first, p.second, rows);
            }
        }
}

int Worker::archive_chunks(int lo, int hi, size_t chunk) const {
    int last = 0;
    archive_layout(snapshot_bytes(), c_.n_full(), ash_, has_mtp, kv_row(), mtp_row(), lo, hi, chunk,
                   [&](int, int, int, int ci, size_t, size_t) { last = ci; });
    return last + 1;
}

size_t Worker::archive_bytes(int lo, int hi) const {
    size_t end = 0;
    archive_layout(snapshot_bytes(), c_.n_full(), ash_, has_mtp, kv_row(), mtp_row(), lo, hi,
                   ~(size_t)0 >> 1, [&](int f, int, int, int, size_t o, size_t rows) {
                       end = o + rows * (f < c_.n_full() ? kv_row() : mtp_row());
                   });
    return end;  // the last piece's offset + its size
}

void Worker::archive_flat(int split, int hi, std::vector<FlatPiece>& out) const {
    CHECK(split > 0 && split < hi, "archive_flat [0, %d) at %d", hi, split);
    struct P { size_t off, len; };
    auto lay = [&](int lo, int h) {
        std::vector<P> v;
        archive_layout(snapshot_bytes(), c_.n_full(), ash_, has_mtp, kv_row(), mtp_row(), lo, h, ~(size_t)0 >> 1,
                       [&](int f, int, int, int, size_t o, size_t rows) {
                           v.push_back({o, f < 0 ? snapshot_bytes() : rows * (f < c_.n_full() ? kv_row() : mtp_row())});
                       });
        return v;
    };
    const std::vector<P> pre = lay(0, split), own = lay(split, hi), all = lay(0, hi);
    CHECK(pre.size() == all.size() && own.size() == all.size() && !all.empty(), "archive_flat: layouts differ");
    out.clear();
    size_t at = 0;
    for (size_t i = 0; i < all.size(); i++) {
        CHECK(all[i].off == at, "archive_flat: piece %zu at %zu, expected %zu", i, all[i].off, at);
        if (i == 0) {  // the delta-net state (at hi): the own copy's
            out.push_back({false, own[0].off, own[0].len});
        } else {  // keys [0, split) then [split, hi): the rows of one array in key order (pm_rank is additive)
            CHECK(pre[i].len + own[i].len == all[i].len, "archive_flat: piece %zu rows", i);
            if (pre[i].len) out.push_back({true, pre[i].off, pre[i].len});
            if (own[i].len) out.push_back({false, own[i].off, own[i].len});
        }
        at += all[i].len;
    }
    CHECK(at == archive_bytes(0, hi), "archive_flat: %zu bytes of %zu", at, archive_bytes(0, hi));
}

int Worker::archive_xfer(int slot, int lo, int hi, int copy_hi, void* const* chunks, size_t chunk, bool save,
                         bool with_dn, int piece, size_t budget) {
    CHECK(slot == cur_slot_ && copy_hi <= hi, "archive_xfer");
    const SeqSlot& sl = slots_.at(slot);
    CHECK(lo == sl.split, "archive_xfer: layout from %d, slot split %d", lo, sl.split);
    return region_xfer(sl.off, sl.max_t, sl.split, lo, hi, copy_hi, chunks, chunk, save, with_dn, piece, budget);
}

int Worker::region_xfer(size_t off, int cap, int split, int lo, int hi, int copy_hi, void* const* chunks,
                        size_t chunk, bool save, bool with_dn, int piece, size_t budget) {
    snap_join();  // [q27-snapasync]
    CUDA_CHECK(cudaSetDevice(device));
    CHECK(lo >= split && lo <= copy_hi && copy_hi <= hi && copy_hi - split <= cap, "region_xfer keys [%d, %d) of [%d, %d) into cap %d from %d",
          lo, copy_hi, lo, hi, cap, split);
    // keys restored into the owner's region: LSA rebuilds from lo, or from where they differ from what it clustered
    // (lsa_set_keep: the Engine knows how far the restored tokens equal the slot's previous ones)
    if (!save) lsa_invalidate_region(off, std::max(lo, lsa_keep_));
    std::vector<std::pair<char*, size_t>> arr;
    region_arrays(off, cap, arr);
    const size_t esz = kv_row(), mesz = mtp_row();  // bytes per row
    const int nfull = c_.n_full();
    int idx = 0, next = -1;
    size_t moved = 0;
    archive_layout(snapshot_bytes(), nfull, ash_, has_mtp, esz, mesz, lo, hi, chunk,
                   [&](int f, int j, int kvv, int ci, size_t o, size_t) {
        const int me = idx++;
        if (me < piece || next >= 0) return;
        if (moved >= budget) { next = me; return; }
        char* host = (char*)chunks[ci] + o;
        if (f < 0) {
            if (!with_dn) return;
            if (save) snapshot_save(host);
            else snapshot_restore(host);
            moved += snapshot_bytes();
            return;
        }
        const size_t e = f < nfull ? esz : mesz;
        const PosMap& m = ash_.kv_pm[j];
        const size_t n = pm_rank(m, copy_hi) - pm_rank(m, lo);  // owned keys to move
        const size_t row = pm_rank(m, lo) - pm_rank(m, split);   // their first row in the region
        char* dev = arr[2 * f + kvv].first + (head_rows(ash_, j, cap) + row) * e;
        const size_t bytes = n * e;
        if (!bytes) return;
        if (save) CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, stream));
        else CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
        moved += bytes;
    });
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return next;
}

void Worker::copy_keys(size_t src_off, int src_cap, int src_split, size_t dst_off, int dst_cap, int dst_split, int lo,
                       int hi) {
    if (hi <= lo) return;
    lsa_invalidate_region(dst_off, std::max(lo, lsa_keep_));  // (copies from another slot: the same keep)
    CUDA_CHECK(cudaSetDevice(device));
    CHECK(lo >= src_split && lo >= dst_split && hi - src_split <= src_cap && hi - dst_split <= dst_cap, "copy_keys [%d, %d)",
          lo, hi);
    std::vector<std::pair<char*, size_t>> a0, a1;
    region_arrays(src_off, src_cap, a0);
    region_arrays(dst_off, dst_cap, a1);
    for (size_t i = 0; i < a0.size(); i++)
        for (int j = 0; j < ash_.nkv; j++) {
            const PosMap& m = ash_.kv_pm[j];
            const size_t n = pm_rank(m, hi) - pm_rank(m, lo);
            if (!n) continue;
            CUDA_CHECK(cudaMemcpyAsync(
                a1[i].first + (head_rows(ash_, j, dst_cap) + pm_rank(m, lo) - pm_rank(m, dst_split)) * a1[i].second,
                a0[i].first + (head_rows(ash_, j, src_cap) + pm_rank(m, lo) - pm_rank(m, src_split)) * a0[i].second,
                n * a0[i].second, cudaMemcpyDeviceToDevice, stream));
        }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

