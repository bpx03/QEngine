// gpt-oss engine: server hooks (Engine methods the C API calls). Lines 2177-2390 of src/gptoss/gptoss.cu before the split.
// Holds: set_sampling, penalties, sample_card, bind, K/V row and ring copies (copy_rows, ring_save / _load, rows_save / _load), step_rows_sampled.
// A piece of engine.cu, included there inside namespace gptoss after load_build.cuh; not a standalone header.
// ---------------------------------------------------------------- [srv-gptoss-capi] server hooks (see engine.h)
void Engine::set_sampling(float temperature, unsigned long long seed, bool cands, bool draw) {
    Impl& m = *p_;
    m.samp = temperature > 0.f;
    m.spv = SampParam{m.samp ? 1.f / temperature : 1.f, (unsigned)seed, (unsigned)(seed >> 32), cands ? 1 : 0, draw ? 1 : 0, 0, -1, 0.f};
}
// [gptoss-rel2-penalty]
static void pen_param(Impl& m, SampParam& sp, int slot, int id, float val) {
    GCHECK(slot < m.cfg.slots, "penalty row of slot %d of %d", slot, m.cfg.slots);
    GCHECK(slot < 0 || m.R[0].pen, "penalties need the sampled head's buffers");
    sp.pen = slot < 0 ? 0 : slot + 1;
    sp.pen_id = id;
    sp.pen_val = val;
}
void Engine::set_sampling_penalty(int slot, int id, float val) { pen_param(*p_, p_->spv, slot, id, val); }
void Engine::pen_reset(int slot, const int* ids, const float* vals, int n) {
    Impl& m = *p_;
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(slot >= 0 && slot < m.cfg.slots && m.R[0].pen, "pen_reset: slot %d of %d", slot, m.cfg.slots);
    for (int i = 0; i < n; i++) GCHECK(ids[i] >= 0 && ids[i] < VOCAB, "pen_reset: token id %d", ids[i]);
    m.pool.run([&](int g) {
        Rank& r = m.R[g];
        std::vector<float> row((size_t)r.vn, 0.f);
        for (int i = 0; i < n; i++)
            if (ids[i] >= r.v0 && ids[i] < r.v0 + r.vn) row[ids[i] - r.v0] = vals[i];
        CU(cudaMemcpyAsync(r.pen + (size_t)slot * r.vn, row.data(), (size_t)r.vn * 4, cudaMemcpyHostToDevice, r.st));
        CU(cudaStreamSynchronize(r.st));   // (the host row is this call's)
    });
}
SampleCard Engine::sample_card(int g, int row) const {
    const Rank& r = p_->R[g];
    return SampleCard{r.sout_host + (size_t)row * SAMP_OUT, row == 0 ? r.slog_host : nullptr, r.v0, r.vn};
}
int Engine::num_slots() const { return p_->cfg.slots; }
bool Engine::broken() const { return p_->broken.load(); }
void Engine::bind(int slot, int base, int pos, int lim) {
    Impl& m = *p_;
    GCHECK(slot >= 0 && slot < m.cfg.slots && base >= 0 && lim >= 1 && (long long)base + lim <= m.cfg.max_ctx && pos >= 0 && pos <= lim,
           "bind slot %d base %d pos %d lim %d", slot, base, pos, lim);
    m.b_slot = slot;
    m.b_base = base;
    m.pos = pos;
    m.lim = lim;
}
// the arrays that hold a full layer's rows on a card: bf16 K and V, or the 8-bit store's K, V and scales (row-major
// each, so rows move as bytes in either format)
struct FullArr {
    unsigned char* p;   // row 0 of the layer
    size_t rb;          // bytes per row
};
static std::vector<FullArr> full_arrs(const Impl& m, const Rank& r, int li) {
    const size_t kvrow = (size_t)r.kvn * HD;
    if (kvq(m.cfg.kv8)) {
        const size_t rows = (size_t)m.cfg.max_ctx + KV8_PAD;
        std::vector<FullArr> a{{(unsigned char*)r.K8 + (size_t)li * rows * kvrow, kvrow},
                               {(unsigned char*)r.V8 + (size_t)li * rows * kvrow, kvrow},
                               {(unsigned char*)(r.S8 + (size_t)li * rows * r.kvn), (size_t)r.kvn * 4}};
        if (r.K4) a.push_back({(unsigned char*)(r.K4 + (size_t)li * rows * r.kvn * 8), (size_t)r.kvn * 32});
        return a;
    }
    const size_t ls = (size_t)m.cfg.max_ctx * kvrow;
    return {{(unsigned char*)(r.Kf + li * ls), kvrow * 2}, {(unsigned char*)(r.Vf + li * ls), kvrow * 2}};
}
static size_t full_row_bytes(const Impl& m, const Rank& r) {   // one row of every full layer on this card
    size_t b = 0;
    for (const FullArr& a : full_arrs(m, r, 0)) b += a.rb;
    return b * (NL / 2);
}
// full layers' rows [src, src + n) -> [dst, dst + n) of every layer (non-overlapping), on every card
void Engine::copy_rows(int src, int dst, int n) {
    Impl& m = *p_;
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(n >= 0 && src >= 0 && dst >= 0 && src + n <= m.cfg.max_ctx && dst + n <= m.cfg.max_ctx &&
           (src + n <= dst || dst + n <= src), "copy_rows %d -> %d of %d", src, dst, n);
    if (n == 0) return;
    for (Rank& r : m.R) {
        CU(cudaSetDevice(r.dev));
        CU(cudaStreamSynchronize(r.st));
        for (int li = 0; li < NL / 2; li++)
            for (const FullArr& a : full_arrs(m, r, li))
                CU(cudaMemcpyAsync(a.p + (size_t)dst * a.rb, a.p + (size_t)src * a.rb, (size_t)n * a.rb, cudaMemcpyDeviceToDevice, r.st));
        CU(cudaStreamSynchronize(r.st));
    }
}
// [gptoss-rel3-pin] b bytes between the card and a host blob through the card's pinned staging buffer (made on first
// use: 32 MiB, else 4 MiB; host-RAM pressure: pageable copies with one log line, slower, the same bytes)
static void stage_copy(Rank& r, unsigned char* dv, unsigned char* hv, size_t b, bool save) {
    if (r.stage_off && ++r.stage_tries >= 256) r.stage_off = false, r.stage_tries = 0;   // (pressure passes: try pinning again)
    if (!r.stage && !r.stage_off) {
        for (size_t n : {(size_t)32 << 20, (size_t)4 << 20}) {
            void* p = nullptr;
            if (pin_try(&p, n, cudaHostAllocDefault, 4)) {
                r.hptr.push_back(p);
                r.stage = (unsigned char*)p;
                r.stage_n = n;
                break;
            }
        }
        if (!r.stage) {
            if (!r.stage_said) fprintf(stderr, "gptoss: WARNING card %d: no pinned host memory for the row copies (host RAM low): pageable copies (slower; pinning is tried again every 256 copies)\n", r.rank);
            r.stage_off = r.stage_said = true;
        } else if (r.stage_said) {
            fprintf(stderr, "gptoss: card %d: pinned staging for the row copies again (%zu MiB)\n", r.rank, r.stage_n >> 20);
            r.stage_said = false;
        }
    }
    if (r.stage_off) {   // (synchronous on a pageable buffer; the stream is idle here)
        if (save) CU(cudaMemcpyAsync(hv, dv, b, cudaMemcpyDeviceToHost, r.st));
        else CU(cudaMemcpyAsync(dv, hv, b, cudaMemcpyHostToDevice, r.st));
        CU(cudaStreamSynchronize(r.st));
        return;
    }
    for (size_t o = 0; o < b; o += r.stage_n) {
        const size_t k = std::min(r.stage_n, b - o);
        if (save) {
            CU(cudaMemcpyAsync(r.stage, dv + o, k, cudaMemcpyDeviceToHost, r.st));
            CU(cudaStreamSynchronize(r.st));
            memcpy(hv + o, r.stage, k);
        } else {
            memcpy(r.stage, hv + o, k);
            CU(cudaMemcpyAsync(dv + o, r.stage, k, cudaMemcpyHostToDevice, r.st));
            CU(cudaStreamSynchronize(r.st));
        }
    }
}
// the bound slot's ring set (18 sliding layers x 256 rows) as a host blob, and back (every card in parallel through its
// pinned staging buffer, as rows_save)
static void ring_copy(Impl& m, unsigned char* host, bool save) {
    std::vector<size_t> off(m.R.size(), 0);
    for (size_t g = 1; g < m.R.size(); g++) off[g] = off[g - 1] + 2 * (size_t)RING_ROWS * m.R[g - 1].kvn * HD * sizeof(bf16);
    m.pool.run([&](int g) {
        Rank& r = m.R[g];
        CU(cudaSetDevice(r.dev));
        CU(cudaStreamSynchronize(r.st));
        const size_t kvrow = (size_t)r.kvn * HD, b = (size_t)RING_ROWS * kvrow * sizeof(bf16), o = (size_t)m.b_slot * RING_ROWS * kvrow;
        for (int kv = 0; kv < 2; kv++)
            stage_copy(r, (unsigned char*)((kv ? r.Vr : r.Kr) + o), host + off[g] + kv * b, b, save);
    });
}
void Engine::ring_save(std::vector<unsigned char>& out) const {
    Impl& m = *p_;
    size_t total = 0;
    for (const Rank& r : m.R) total += 2 * (size_t)RING_ROWS * r.kvn * HD * sizeof(bf16);
    out.resize(total);
    ring_copy(m, out.data(), true);
}
void Engine::ring_load(const std::vector<unsigned char>& in, int n) {
    Impl& m = *p_;
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(n >= 0 && n <= m.lim, "ring_load at %d", n);
    size_t total = 0;
    for (const Rank& r : m.R) total += 2 * (size_t)RING_ROWS * r.kvn * HD * sizeof(bf16);
    GCHECK(in.size() == total, "ring_load: the blob is not this engine's");
    ring_copy(m, const_cast<unsigned char*>(in.data()), false);
    m.pos = n;
}
// full-layer rows [src, src + n) of every layer and card as a host blob (card, layer, K then V), and back to [dst, dst + n)
size_t Engine::row_bytes() const {
    size_t b = 0;
    for (const Rank& r : p_->R) b += full_row_bytes(*p_, r);
    return b;
}
// every card in parallel on its rank thread, through its pinned staging buffer (pageable copies ran at ~2.5 GB/s)
static void rows_copy(Impl& m, int dev_row, int n, unsigned char* host, int host_rows, bool save) {
    std::vector<size_t> off(m.R.size(), 0);
    for (size_t g = 1; g < m.R.size(); g++)
        off[g] = off[g - 1] + (size_t)host_rows * full_row_bytes(m, m.R[g - 1]);
    m.pool.run([&](int g) {
        Rank& r = m.R[g];
        CU(cudaSetDevice(r.dev));
        CU(cudaStreamSynchronize(r.st));
        unsigned char* hv = host + off[g];   // blob of a card: layer by layer, each array's host_rows rows
        for (int li = 0; li < NL / 2; li++)
            for (const FullArr& a : full_arrs(m, r, li)) {
                stage_copy(r, a.p + (size_t)dev_row * a.rb, hv, (size_t)n * a.rb, save);
                hv += (size_t)host_rows * a.rb;
            }
    });
}
void Engine::rows_save(int src, int n, std::vector<unsigned char>& out) const {
    Impl& m = *p_;
    GCHECK(n >= 0 && src >= 0 && src + n <= m.cfg.max_ctx, "rows_save %d + %d", src, n);
    // a fresh blob's pages are touched here for the first time: with 4 KiB pages that bound the copy (2.7 GB/s for
    // 4.8 GB); ask for huge pages before the first touch (THP in madvise mode)
    const size_t sz = row_bytes() * (size_t)n;
    if (out.capacity() < sz) {
        out.reserve(sz);
        const uintptr_t a = ((uintptr_t)out.data() + 4095) & ~(uintptr_t)4095, e = ((uintptr_t)out.data() + out.capacity()) & ~(uintptr_t)4095;
        if (e > a + (2u << 20)) madvise((void*)a, e - a, MADV_HUGEPAGE);
    }
    out.resize(sz);
    if (n) rows_copy(m, src, n, out.data(), n, true);
}
void Engine::rows_load(const std::vector<unsigned char>& in, int dst, int n) {
    Impl& m = *p_;
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(n >= 0 && dst >= 0 && dst + n <= m.cfg.max_ctx && in.size() >= row_bytes() * (size_t)n, "rows_load %d + %d", dst, n);
    // the blob may hold more rows than n (its own row count sets the layout)
    if (n) rows_copy(m, dst, n, const_cast<unsigned char*>(in.data()), (int)(in.size() / row_bytes()), false);
}
void Engine::step_rows_sampled(const StepRow* rows, const RowSamp* rs, int n, int* out) {
    Impl& m = *p_;
    GCHECK(n >= 1 && n <= MAXR, "1..%d rows per decode step", MAXR);
    for (int i = 0; i < n; i++) {
        const bool draw = rs[i].temperature > 0.f;
        m.srow[i] = SampParam{draw ? 1.f / rs[i].temperature : 1.f, (unsigned)rs[i].seed, (unsigned)(rs[i].seed >> 32), 0, draw ? 1 : 0, 0, -1, 0.f};
        if (rs[i].pen) pen_param(m, m.srow[i], rows[i].slot, rs[i].pen_id, rs[i].pen_val);   // [gptoss-rel2-penalty]
    }
    for (int i = 0; i < n; i++)   // (a penalty row has one owner thread per token: one row per sequence)
        for (int j = 0; j < i; j++) GCHECK(!(rs[i].pen && rs[j].pen && rows[i].slot == rows[j].slot), "two penalised rows of slot %d in one step", rows[i].slot);
    m.srows = true;
    step_rows(rows, n, out);
}

