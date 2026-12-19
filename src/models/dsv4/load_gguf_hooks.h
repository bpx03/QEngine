#pragma once
// R16 [dsv4-gguf-iq]: engine hooks of the GGUF expert mode (--gguf-experts DIR, opt-in; defaults untouched).
// Included by engine.cu after the Engine definition. Every routed expert's host copy = the GGUF bytes of Maya-S
// (format_gguf_iq.h engine layout: lossless re-pack, d split out), the decode VRAM tier = the non-FP4 dynamic pool as in
// the M23 mode (all experts have a host copy, so no static FP4 slots and no swap tier), with one region per layer
// (equal bytes per layer; the edge layers' experts are larger), the CPU lane and the prefill dequant per matrix
// format. Needs an M23-style pack for the metadata (ranks, Engram, codebooks): every expert a host format.
// Included INSIDE namespace dsv4 of engine.cu (which includes format_gguf.cuh, format_gguf_iq.h, load_gguf.h at its top).

// Pool layout: with the pool split (engine.cu psplit, the default with P2P) every card holds a region per layer
// (Card::ploff / ps0 / pnl, sized by pool_fmt per layer: engine.cu); without it, the owner card holds one region per
// own layer, laid out here (poff / s0, card-local slot ids).
struct GgState {
    GgufModel m;
    XFmt fmt[NL] = {};       // expert format per layer
    size_t poff[NL] = {};    // no split: byte offset of the layer's region in its owner card's pool
    int s0[NL] = {};         // no split: first card-local pool slot id of the layer
};

static size_t gg_xb(const Engine* E, int l) { return expert_bytes(E->gg->fmt[l]); }
// no split: slot (card-local id) of layer l in its owner card's pool
static uint8_t* gg_pool_ptr(Engine* E, int l, int slot) {
    return E->cards[E->L[l].card].dpool + E->gg->poff[l] + (size_t)(slot - E->gg->s0[l]) * gg_xb(E, l);
}

// open the directory, check every layer's three expert tensors, set every expert's host format
static void gg_setup(Engine* E, const std::string& dir) {
    // review M5: a placement file would put its resident set into static FP4 slots from the checkpoint (not Maya-S's
    // bytes): the GGUF mode has no static set
    DCHECK(E->o.placement_in.empty(), "--placement-in cannot be combined with --gguf-experts (its resident experts would run "
           "from the checkpoint's FP4, not from the GGUF)");
    E->gg = new GgState;
    std::string err;
    DCHECK(E->gg->m.open_dir(dir, &err), "--gguf-experts: %s", err.c_str());
    double tot = 0;
    std::map<int, int> nfmt;
    for (int l = 0; l < NL; l++) {
        std::string ferr;   // [d14-200-ud-types] format_gguf_xfmt.h: type per tensor, extended values for IQ1_S / IQ2_XS / Q2_K
        E->gg->fmt[l] = gg_layer_fmt(E->gg->m, l, &ferr);
        DCHECK(E->gg->fmt[l] != (XFmt)255, "--gguf-experts: %s (%s)", ferr.c_str(), dir.c_str());
        nfmt[E->gg->fmt[l]]++;
        for (int e = 0; e < NE; e++) {
            DCHECK(E->L[l].hfmt[e] >= 0, "--gguf-experts needs a pack with a host format for every expert (M23 pack); layer %d expert %d has none", l, e);
            E->L[l].hfmt[e] = (int8_t)E->gg->fmt[l];
        }
        tot += (double)NE * gg_xb(E, l);
    }
    E->pfmt = E->gg->fmt[NL / 2];
    E->m23conv = false;
    logf_("GGUF experts: %s, %zu files, %.2f GB of routed experts (host copies = the GGUF bytes)\n", dir.c_str(),
          E->gg->m.files().size(), tot / 1e9);
    for (auto& kv : nfmt) {
        const XFmt f = (XFmt)kv.first;
        logf_("  %2d layers: gate %s, up %s, down %s, %.4f MB per expert\n", kv.second, gg_type_name(gg_type_of(mat_fmt(f, 0))),
              gg_type_name(gg_type_of(mat_fmt(f, 1))), gg_type_name(gg_type_of(mat_fmt(f, 2))), expert_bytes(f) / 1e6);
    }
}

// [d14-200-i2a-wire] DSV4_GQ8=1 (opt-in, default off): the decode pool GEMV k_moe_gq8 (int8 x, format_gguf_i2a8.cuh). Its
// pool layout (R4s, format_gguf_gq8_pack.cuh) differs from the GGUF block order, so with the flag on, every pool slot of a
// GGUF layer holds its covered matrices (IQ2_S / IQ3_XXS / IQ2_XXS) in R4s and every other buffer (host copies, CPU
// lane, prefill stage buffers, prefetch slots) stays in GGUF order. The conversions (all on the stream of the copy):
//   gq8_in       after a write of GGUF-order bytes into a pool slot (host copy, stage, re-pack buffer) -> R4s
//   gq8_in_sync  the same after a synchronous cudaMemcpy (default stream, then waited for)
//   gq8_out      after a copy of a pool slot's bytes into a stage buffer -> GGUF order
//   gq8_out_host a pool slot's bytes copied to the host (D2H done) -> GGUF order (host)
// Readers of pool slots: gg_moe (moe_decode_gguf.cuh; gq8; uncovered matrices: k_moe_gq2 on GGUF order), the prefill reads of pool slots
// (gq8_deq_launch, the fused fx kernels off for those experts). The review checklist: "I2a round 3".
// [d14-defaults] stays opt-in (default off): Unsloth set ABAB 2026-12-18, decode code / narrative +4.7 / +5.2 % but
// long prompts +-0.9 %, prefill +3.5..+6.2 % (pool-slot experts lose the fused fx path) and int8-class text changes
static const bool g_gq8 = seedtier::env_switch(getenv("DSV4_GQ8"), false);
// review L4: DSV4_GQ8CHK=1 (debug, synchronous): after every repack of an admitted slot, the slot is read back,
// unpacked on the host and compared with the bytes that were copied in; a mismatch aborts naming the site
static const bool g_gq8chk = g_gq8 && getenv("DSV4_GQ8CHK") && atoi(getenv("DSV4_GQ8CHK")) != 0;
// review M1 / L1 A/B knob: DSV4_GQ8PACK_STREAM=1 runs every repack on the slot card's own lowest-priority stream
// between two events (the copy's stream waits for it), instead of on the copy's stream (default; the P2P stage -> slot
// copy W7 always takes the pack stream). Grid size: DSV4_GQ8PACK_GRID (format_gguf_gq8_pack.cuh)
static const bool g_gq8ps = getenv("DSV4_GQ8PACK_STREAM") && atoi(getenv("DSV4_GQ8PACK_STREAM")) != 0;
static bool gq8_on(const Engine* E) { return g_gq8 && E->gg; }
static Card& gq8_card(Engine* E, int dev) {
    for (auto& c : E->cards)
        if (c.dev == dev) return c;
    DCHECK(false, "gq8: no card for device %d", dev);
    return E->cards[0];
}
// pack (to_r4s) one expert in slot p on card dc after the work already on stream st (of card sc): on st itself, or on
// dc's pack stream between persistent events (st waits for the pack)
static void gq8_pack_after(Engine* E, int l, Card& dc, uint8_t* p, Card& sc, cudaStream_t st, bool to_r4s, bool own) {
    if (!own) {
        DevGuard g(dc.dev);
        gq8_pack_expert(E->gg->fmt[l], p, to_r4s, st);
        return;
    }
    // the persistent events are shared by the host threads that admit (decode) and seed (prefill): record + wait as
    // one unit
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    {
        DevGuard g(sc.dev);
        cudaEvent_t& a = sc.gq8_ea[dc.dev];
        if (!a) DCK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming));
        DCK(cudaEventRecord(a, st));
    }
    {
        DevGuard g(dc.dev);
        cudaEvent_t& b = dc.gq8_eb[sc.dev];
        if (!b) DCK(cudaEventCreateWithFlags(&b, cudaEventDisableTiming));
        DCK(cudaStreamWaitEvent(dc.gq8s, sc.gq8_ea[dc.dev], 0));
        gq8_pack_expert(E->gg->fmt[l], p, to_r4s, dc.gq8s);
        DCK(cudaEventRecord(b, dc.gq8s));
    }
    DevGuard g(sc.dev);
    DCK(cudaStreamWaitEvent(st, dc.gq8_eb[sc.dev], 0));
}
// DSV4_GQ8CHK: stream-ordered, never a device-wide sync (Gq8Chk: a sync here deadlocked the device-side flag waits)
static Gq8Chk g_gq8c;
static void gq8_check(Engine* E, int l, const uint8_t* p, const uint8_t* src, bool src_dev, const char* site,
                      cudaStream_t st, int dev) {
    g_gq8c.add(E->gg->fmt[l], p, src, src_dev, st, dev, site, l);
    Gq8Chk::Fail f;
    DCHECK(g_gq8c.poll(&f), "DSV4_GQ8CHK: site %s layer %d: the slot (unpacked) differs from the bytes copied in at byte %ld",
           f.site.c_str(), f.l, f.off);
    if (g_gq8c.done() % 256 == 1) logf_("DSV4_GQ8CHK: %ld slot checks ok, %ld skipped (no free buffer)\n", g_gq8c.done(), g_gq8c.skipped());
}
// after a write of GGUF-order bytes src (host, or device when src_dev) into the pool slot p on card dc by stream st:
// -> R4s on the same chain (current device: any)
static void gq8_in(Engine* E, int l, Card& dc, uint8_t* p, cudaStream_t st, const char* site, const uint8_t* src,
                   bool src_dev = false) {
    if (!gq8_on(E)) return;
    gq8_pack_after(E, l, dc, p, dc, st, true, g_gq8ps);
    if (g_gq8chk) gq8_check(E, l, p, src, src_dev, site, st, dc.dev);   // (st waited for the pack in both modes)
}
// the same after a synchronous cudaMemcpy (default stream, then waited for)
static void gq8_in_sync(Engine* E, int l, Card& dc, uint8_t* p, const char* site, const uint8_t* src) {
    if (!gq8_on(E)) return;
    {
        DevGuard g(dc.dev);
        gq8_pack_expert(E->gg->fmt[l], p, true, 0);
        DCK(cudaStreamSynchronize(0));
    }
    if (g_gq8chk) gq8_check(E, l, p, src, false, site, 0, dc.dev);
}
// W7: a copy on stream es of card c into a slot on card dc (P2P when the pool is split): always on dc's pack stream
// between persistent events, es waits (no peer kernel access; review L1: not behind dc's H2D copy stream)
static void gq8_in_peer(Engine* E, int l, Card& dc, uint8_t* p, Card& c, cudaStream_t es, const char* site, const uint8_t* src) {
    if (!gq8_on(E)) return;
    gq8_pack_after(E, l, dc, p, c, es, true, dc.dev != c.dev || g_gq8ps);
    if (g_gq8chk) gq8_check(E, l, p, src, true, site, es, c.dev);   // (es waited for the pack)
}
// after a copy of a pool slot's bytes into a buffer p (stage) on card c by stream st -> GGUF order
static void gq8_out(Engine* E, int l, Card& c, uint8_t* p, cudaStream_t st) {
    if (gq8_on(E)) gq8_pack_after(E, l, c, p, c, st, false, false);
}

static void gg_card_init(Engine* E, Card& c) {
    std::vector<uint8_t> hg(GG_GRID_BYTES);
    memcpy(hg.data() + GG_OFF_IQ2XXS, gg_iq2xxs_grid, 2048);
    memcpy(hg.data() + GG_OFF_IQ3XXS, gg_iq3xxs_grid, 1024);
    memcpy(hg.data() + GG_OFF_IQ2S, gg_iq2s_grid, 8192);
    memcpy(hg.data() + GG_OFF_IQ3S, gg_iq3s_grid, 2048);
    memcpy(hg.data() + GG_OFF_IQ2XS, gg_iq2xs_grid, 4096);   // [d14-200-ud-types]
    memcpy(hg.data() + GG_OFF_IQ1S, gg_iq1s_grid, 16384);    // (signed bytes -1 / 0 / 1)
    c.d_gg = (uint8_t*)dmalloc(GG_GRID_BYTES);
    DCK(cudaMemcpy(c.d_gg, hg.data(), GG_GRID_BYTES, cudaMemcpyHostToDevice));
    if (g_gq8) {   // [d14-200-i2a-wire]
        std::vector<uint32_t> t(GQ7_T_WORDS);
        gq7_tables_host(t.data());
        c.d_gq8t = (uint32_t*)dmalloc(GQ7_T_WORDS * 4);
        DCK(cudaMemcpy(c.d_gq8t, t.data(), GQ7_T_WORDS * 4, cudaMemcpyHostToDevice));
        int lo = 0, hi = 0;
        DCK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        DCK(cudaStreamCreateWithPriority(&c.gq8s, cudaStreamNonBlocking, lo));   // lowest priority
        if (g_gq8chk) g_gq8c.init();   // (pinned check buffers at start, once)
        gq8_warm();   // the gq8 kernels loaded at start (lazy loading), per card
        if (E->gm) {   // review M3: the xswap victim (no host copy) leaves through this buffer in GGUF order
            size_t mx = 0;
            for (int l = 0; l < NL; l++) mx = std::max(mx, expert_bytes(E->gg->fmt[l]));
            c.d_gq8scr = (uint8_t*)dmalloc(mx);
        }
    }
}

// no split: the card's dynamic pool, `bytes` split evenly over its layers, each layer's region in its own expert size
static void gg_pool_alloc(Engine* E, Card& c, size_t bytes) {
    const int nl = c.l1 - c.l0;
    // [kb-dsv4-load] VRAM taken by another process since the sizing: a smaller pool, never an abort (morning list 39);
    // DSV4_TEST_POOLFAIL=n: the first n tries fail (test)
    static int test_fail = getenv("DSV4_TEST_POOLFAIL") ? atoi(getenv("DSV4_TEST_POOLFAIL")) : 0;
    void* pool = nullptr;
    for (int tries = 0;; tries++) {
        const size_t pb = nl ? bytes / nl : 0;
        size_t want = 0;
        for (int l = c.l0; l < c.l1; l++) want += (size_t)(pb / gg_xb(E, l)) * gg_xb(E, l);
        if (test_fail-- <= 0 && cudaMalloc(&pool, std::max<size_t>(want, 1)) == cudaSuccess) break;
        cudaGetLastError();
        pool = nullptr;
        DCHECK(bytes > 0 && tries < 32, "card %d: no VRAM for the dynamic expert tier (taken by another process while loading)", c.dev);
        const size_t nb = bytes > ((size_t)1 << 30) ? bytes / 8 * 7 - ((size_t)256 << 20) : 0;
        logf_("WARNING card %d: the dynamic tier (%.2f GB) could not be allocated: VRAM was taken meanwhile; %.2f GB instead\n",
              c.dev, want / 1e9, nb / 1e9);
        bytes = nb;
    }
    const size_t per_b = nl ? bytes / nl : 0;
    size_t off = 0;
    int s = 0;
    for (int l = c.l0; l < c.l1; l++) {
        const int per = (int)(per_b / gg_xb(E, l));
        E->gg->poff[l] = off;
        E->gg->s0[l] = s;
        Layer& W = E->L[l];
        for (int i = 0; i < per; i++) W.dpool.push_back(s + i);
        W.dyn_e.assign(per, -1);
        W.pend_e.assign(per, -1);
        W.pend_job.assign(per, -1);
        W.pend_t.assign(per, 0);
        W.pend_ev.resize(per);
        for (auto& ev : W.pend_ev) DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        off += (size_t)per * gg_xb(E, l);
        s += per;
    }
    c.ndyn = s;
    c.dpool = (uint8_t*)pool;
    {  // (accounted as dmalloc does)
        int d = 0;
        cudaGetDevice(&d);
        if (d >= 0 && d < MAXCARDS) g_mb[d][g_mtag] += (double)std::max<size_t>(off, 1);
    }
    logf_("card %d: dynamic tier %d GGUF slots (%.2f GB; per layer %d..%d)\n", c.dev, c.ndyn, off / 1e9,
          nl ? (int)(per_b / gg_xb(E, c.l0)) : 0, nl ? (int)(per_b / gg_xb(E, c.l1 - 1)) : 0);
}

static int gg_load_threads() { return std::max(4, std::min(32, (int)std::thread::hardware_concurrency() - 2)); }
// bytes of the loader's per-thread read buffers at their largest (one matrix slice each; review L4: in the RAM plan)
static size_t gg_load_scratch(const Engine* E) {
    size_t mx = 0;
    for (int l = 0; l < NL; l++) {
        const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
        for (int m = 0; m < 3; m++) mx = std::max(mx, mat_bytes(mat_fmt(E->gg->fmt[l], m), Nm[m], Km[m]));
    }
    return mx * (size_t)gg_load_threads();
}

// host copies of layer l's experts (the load's predicate, as m23_convert_layer) from the GGUF into ar, re-packed;
// pread per matrix + POSIX_FADV_DONTNEED (no page cache left behind); the files stay read-only
static double g_ld_alloc_ms = 0, g_ld_copy_ms = 0, g_ld_copy_bg_ms = 0;   // (R24: background read time)
static long long g_ld_seed_bytes = 0;
static std::atomic<long long> g_ld_read_ns{0}, g_ld_pack_ns{0}, g_ld_bytes{0};   // [dsv4-rel-load128] load breakdown
static void gg_copy_layer(Engine* E, int l, uint8_t* ar, bool (*want)(Engine*, int, int)) {
    std::vector<std::pair<int, size_t>> todo;
    size_t off = 0;
    const size_t XB = gg_xb(E, l);
    for (int e = 0; e < NE; e++)
        if (want(E, l, e)) {
            todo.push_back({e, off});
            off += XB;
        }
    const XFmt xf = E->gg->fmt[l];
    const GgTensor* t[3];
    for (int m = 0; m < 3; m++) t[m] = E->gg->m.expert_tensor(l, m);
    std::atomic<size_t> next{0};
    std::atomic<int> nbuf{0};   // slices read through the page cache (buffered fallback)
    // R24 [dsv4-r24-odirect]: the slices are read with O_DIRECT (4 KB aligned superset into an aligned buffer, no page
    // cache copy, no cache pressure on a 128 GB box); a file that refuses O_DIRECT, or an EINVAL read, falls back to the
    // buffered fd. Same bytes. DSV4_NODIRECT=1: buffered as before
    static const bool nodirect = getenv("DSV4_NODIRECT") && atoi(getenv("DSV4_NODIRECT")) != 0;
    std::vector<int> dfd(E->gg->m.files().size(), -1);
    if (!nodirect)
        for (size_t f = 0; f < dfd.size(); f++) dfd[f] = open(E->gg->m.files()[f].path.c_str(), O_RDONLY | O_DIRECT);
    auto wk = [&] {
        std::vector<uint8_t> buf;
        uint8_t* abuf = nullptr;
        size_t abn = 0;
        while (true) {
            const size_t u = next.fetch_add(1);   // R24: (expert, matrix) units: 3x the parallelism of a 32-expert chunk
            if (u >= 3 * todo.size()) break;
            const size_t i = u / 3;
            const int e = todo[i].first;
            MatView mv[3];
            expert_views(xf, ar + todo[i].second, mv);
            const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
            for (int m = (int)(u % 3); m == (int)(u % 3); m++) {   // (one matrix: the unit's)
                size_t nb;
                const uint8_t* src = E->gg->m.expert_slice(*t[m], e, &nb);
                DCHECK(src, "--gguf-experts: no slice for layer %d expert %d matrix %d", l, e, m);
                const GgFile& F = E->gg->m.files()[t[m]->file];
                const off_t fo = (off_t)(src - F.base);
                const auto tr0 = std::chrono::steady_clock::now();
                const uint8_t* srcb = nullptr;
                const int dd = dfd[t[m]->file];
                if (dd >= 0) {   // R24: aligned superset [a0, a1) of [fo, fo + nb)
                    const off_t a0 = fo & ~(off_t)4095, a1 = (fo + (off_t)nb + 4095) & ~(off_t)4095;
                    const size_t an = (size_t)(a1 - a0);
                    if (an > abn) {
                        free(abuf);
                        abuf = (uint8_t*)aligned_alloc(4096, an);
                        abn = abuf ? an : 0;
                    }
                    size_t got = 0;
                    bool ok = abuf != nullptr;
                    while (ok && got < (size_t)(fo + (off_t)nb - a0)) {
                        const ssize_t r = pread(dd, abuf + got, an - got, a0 + (off_t)got);
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) ok = false;   // EINVAL / short at the end: the buffered path below
                        else got += (size_t)r;
                    }
                    if (ok) srcb = abuf + (fo - a0);
                }
                if (!srcb) {
                    nbuf++;
                    buf.resize(nb);   // one buffer per thread, reused (<= 5.1 MB, review L4)
                    size_t got = 0;
                    while (got < nb) {
                        const ssize_t r = pread(F.fd, buf.data() + got, nb - got, fo + (off_t)got);
                        if (r < 0 && errno == EINTR) continue;   // review L5
                        DCHECK(r > 0, "%s: %s at offset %lld", F.path.c_str(), r == 0 ? "unexpected end of file" : strerror(errno),
                               (long long)(fo + (off_t)got));
                        got += (size_t)r;
                    }
                    srcb = buf.data();
                }
                const auto tr1 = std::chrono::steady_clock::now();
                gg_repack(mat_fmt(xf, m), srcb, Nm[m], Km[m], (uint8_t*)mv[m].q);
                const auto tr2 = std::chrono::steady_clock::now();
                g_ld_read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(tr1 - tr0).count();
                g_ld_pack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(tr2 - tr1).count();
                g_ld_bytes += (long long)nb;
            }
        }
        free(abuf);
    };
    std::vector<std::thread> th;
    const int nt = gg_load_threads();
    for (int i = 0; i < nt; i++) th.emplace_back(wk);
    for (auto& x : th) x.join();
    for (int d : dfd)
        if (d >= 0) close(d);
    // review L3: drop the whole files' pages (slices are not page aligned; per-slice DONTNEED left partial pages)
    // R24: only when a slice took the buffered path (O_DIRECT leaves no page cache; a whole-file DONTNEED per call
    // costs a walk over the files' cache for each of the 128 GB plan's ~150 seed chunks)
    if (nbuf.load())
        for (auto& F : E->gg->m.files()) posix_fadvise(F.fd, 0, 0, POSIX_FADV_DONTNEED);
}
