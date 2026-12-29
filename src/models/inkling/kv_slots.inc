// Inkling engine: slots and server hooks (bind, row / ring copies). Lines 9117-9447 of src/inkling/ink.cu before the split.
// Holds: select, views_changed, bind, cp2d, pool_parts, pool_row_bytes, copy_rows, staging, rows_save, rows_save_raw, rows_load, rows_load_raw and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after step.inc; not a standalone header.
    // ---- slots
    void select(int sl) {
        ICHECK(sl >= 0 && sl < S, "slot %d of %d", sl, S);
        ICHECK(!lazy || lz_back[sl], "select: slot %d has no ring set (not backed)", sl);   // [dyn-slots-r4]
        if (sl == cur) return;
        spos[cur] = pos;
        shist[cur].swap(hist);
        cur = sl;
        pos = spos[cur];
        hist.swap(shist[cur]);
        shist[cur].clear();
        lk_map.clear();   // prompt lookup index: rebuilt from hist
        lk_done = 0;
        views_changed();
    }
    void views_changed() {   // the selected slot's views (select, bind of the selected slot)
        for (int a = 0; a < NAPP; a++) A[a] = view(a, cur);
        if (FMS) FM = FMS + (size_t)cur * H;
        if (dgraph) {   // the single-sequence drafter graph holds the old slot's cache pointers
            CU(cudaGraphExecDestroy(dgraph));
            dgraph = nullptr;
        }
        if (gstep) {   // the plain step graph holds the old slot's pointers
            CU(cudaGraphExecDestroy(gstep));
            gstep = nullptr;
        }
    }
    // ---------------------------------------------------------------- [ink-srv-pool] server hooks
    void bind(int sl, int base, int p, int lim) {
        ICHECK(sl >= 0 && sl < S && base >= 0 && lim >= 0 && (long long)base + lim <= POOL && p >= 0 && p <= lim,
               "bind slot %d base %d pos %d lim %d (pool %d)", sl, base, p, lim, POOL);
        // [dyn-slots-r45fix] (review L1) lazy: an interval in rows that are not mapped would fault on its first read
        ICHECK(!lazy || (long long)base + lim <= lz_live, "bind slot %d base %d lim %d past the mapped pool rows %d", sl, base, lim, lz_live);
        const bool moved = sbase[sl] != base;
        sbase[sl] = base;
        slim[sl] = lim;
        if (sl == cur) pos = p;
        else spos[sl] = p;
        if (moved) {
            sko_upload();
            if (sl == cur) views_changed();
        }
    }
    // [dyn-slots-r4] a strided copy over the pool parts: with lazy ring sets the head regions' unmapped tails lie between the
    // rows (a 2-D copy's extent spans them: invalid argument), so one 1-D copy per head row block
    void cp2d(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k) {
        if (!lazy) {
            CU(cudaMemcpy2DAsync(d, dp, s, sp, w, h, k, st));
            return;
        }
        for (size_t i = 0; i < h; i++) CU(cudaMemcpyAsync((char*)d + i * dp, (const char*)s + i * sp, w, k, st));
    }
    // the full layers' K / V (8 applications) + the drafter's global layer of pool rows: copy / save / load
    template <class F>
    void pool_parts(F&& f) {   // f(device base, row bytes, head pitch bytes, heads)
        // [ink-tp-srv] a TP rank: its K / V heads [kv0, kv0 + nkv) (the drafter is replicated: all heads)
        for (int a = 0; a < NAPP && nkvA(); a++)
            if (!A0[a].ring) {
                const AppState& s = A0[a];   // (K0 / V0 / Sc0: the rank's first KV head)
                f((uint8_t*)s.K0, (size_t)s.cb, s.plane(), nkvA());
                f((uint8_t*)s.V0, (size_t)s.cb, s.plane(), nkvA());
                if (s.scb) f(s.Sc0, (size_t)s.scb, (size_t)s.cap * s.scb, nkvA());   // [ink-kv-bits]
            }
        if (dr_on && dsko(1) == SKO_G) {
            f(DK[1], (size_t)HD, (size_t)dcap[1] * HD, NKV);
            f(DV[1], (size_t)HD, (size_t)dcap[1] * HD, NKV);
            f((uint8_t*)DKS[1], 4, (size_t)dcap[1] * 4, NKV);
            f((uint8_t*)DVS[1], 4, (size_t)dcap[1] * 4, NKV);
        }
    }
    size_t pool_row_bytes() {
        size_t b = 0;
        pool_parts([&](uint8_t*, size_t rb, size_t, int nh) { b += rb * nh; });
        return b;
    }
    void copy_rows(int src, int dst, int n) {
        ring_finalize();
        ICHECK(n >= 0 && src >= 0 && dst >= 0 && src + n <= POOL && dst + n <= POOL && (src + n <= dst || dst + n <= src || n == 0),
               "copy_rows %d -> %d x %d (pool %d)", src, dst, n, POOL);
        if (n == 0 || src == dst) return;
        pool_parts([&](uint8_t* b, size_t rb, size_t pitch, int nh) {
            cp2d(b + dst * rb, pitch, b + src * rb, pitch, n * rb, nh, cudaMemcpyDeviceToDevice);
        });
        CU(cudaStreamSynchronize(st));
    }
    // [ink-srv-gap] pinned staging for the host copies of the server hooks (pageable copies ran at ~1.5 GB/s: the
    // prompt-end snapshot of a 2K prompt, 176 MB, took 121 ms of its TTFT). Lazily grown up to STG_MAX; a larger copy
    // or a failed pin uses the pageable path (same bytes)
    const size_t STG_MAX = (size_t)(getenv("INK_STG_MB") ? std::max(1, atoi(getenv("INK_STG_MB"))) : 512) << 20;   // (INK_STG_MB: tests)
    uint8_t* stg = nullptr;
    size_t stg_cap = 0;
    uint8_t* staging(size_t n) {
        ring_finalize();   // (a pending snapshot holds the buffer)
        if (n == 0 || n > STG_MAX || getenv("INK_NOSTAGE")) return nullptr;
        if (stg_cap >= n) return stg;
        if (stg) cudaFreeHost(stg);
        stg = nullptr;
        stg_cap = 0;
        const size_t want = std::min(STG_MAX, std::max(n, (size_t)64 << 20));
        if (cudaHostAlloc((void**)&stg, want, 0) != cudaSuccess) {
            cudaGetLastError();   // (host memory pressure: the pageable path)
            stg = nullptr;
            return nullptr;
        }
        stg_cap = want;
        return stg;
    }
    // rows [src, src + n) of every pool part, the blob laid out part by part ([part][head][row] as before); through the
    // staging buffer in row pieces of <= STG_MAX bytes (an archive of 62K rows, 2.1 GB, ran pageable inside a TTFT)
    void rows_save(int src, int n, std::vector<unsigned char>& out) {
        out.resize(pool_row_bytes() * n);
        rows_save_raw(src, n, out.data());
    }
    void rows_save_raw(int src, int n, unsigned char* outp) {   // [ink-tp-srv] into pool_row_bytes() x n bytes at outp
        ICHECK(n >= 0 && src >= 0 && src + n <= POOL, "rows_save %d x %d", src, n);
        const size_t per = pool_row_bytes(), tot = per * n;
        (void)tot;
        const int step = per ? (int)std::max<size_t>(1, STG_MAX / per) : n;
        uint8_t* sg = n > 0 ? staging(std::min(tot, per * (size_t)step)) : nullptr;
        if (!sg) {
            size_t o = 0;
            pool_parts([&](uint8_t* b, size_t rb, size_t pitch, int nh) {
                cp2d(outp + o, n * rb, b + src * rb, pitch, n * rb, nh, cudaMemcpyDeviceToHost);
                o += n * rb * nh;
            });
            CU(cudaStreamSynchronize(st));
            return;
        }
        for (int r0 = 0; r0 < n; r0 += step) {
            const int k = std::min(step, n - r0);
            size_t o = 0, oo = 0;   // o: offset in the piece, oo: offset of this part in the blob
            std::vector<std::tuple<size_t, size_t, size_t, int>> cp;   // (piece offset, blob offset, row bytes, heads)
            pool_parts([&](uint8_t* b, size_t rb, size_t pitch, int nh) {
                cp2d(sg + o, k * rb, b + (src + r0) * rb, pitch, k * rb, nh, cudaMemcpyDeviceToHost);
                cp.emplace_back(o, oo, rb, nh);
                o += k * rb * nh;
                oo += (size_t)n * rb * nh;
            });
            CU(cudaStreamSynchronize(st));
            for (auto& [po, bo, rb, nh] : cp)
                for (int hh = 0; hh < nh; hh++)
                    memcpy(outp + bo + (size_t)hh * n * rb + (size_t)r0 * rb, sg + po + (size_t)hh * k * rb, k * rb);
        }
    }
    void rows_load(const std::vector<unsigned char>& in, int dst, int n) {   // in: a rows_save blob of >= n rows (its first n)
        const size_t per = pool_row_bytes();
        ICHECK(per == 0 || in.size() % per == 0, "rows_load: blob size");
        rows_load_raw(in.data(), per ? in.size() / per : 0, dst, n);
    }
    void rows_load_raw(const unsigned char* inp, size_t m, int dst, int n) {   // [ink-tp-srv] a blob of m rows at inp
        ICHECK(n >= 0 && dst >= 0 && dst + n <= POOL, "rows_load %d x %d", dst, n);
        const size_t per = pool_row_bytes();
        ICHECK((size_t)n <= m, "rows_load: %d rows from a blob of %zu", n, m);
        const int step = per ? (int)std::max<size_t>(1, STG_MAX / per) : n;
        uint8_t* sg = n > 0 ? staging(std::min(per * (size_t)n, per * (size_t)step)) : nullptr;
        if (!sg) {
            size_t o = 0;
            pool_parts([&](uint8_t* b, size_t rb, size_t pitch, int nh) {
                cp2d(b + dst * rb, pitch, inp + o, m * rb, n * rb, nh, cudaMemcpyHostToDevice);
                o += m * rb * nh;
            });
            CU(cudaStreamSynchronize(st));
            return;
        }
        for (int r0 = 0; r0 < n; r0 += step) {
            const int k = std::min(step, n - r0);
            size_t o = 0, oo = 0;
            pool_parts([&](uint8_t*, size_t rb, size_t, int nh) {
                for (int hh = 0; hh < nh; hh++) memcpy(sg + o + (size_t)hh * k * rb, inp + oo + (size_t)hh * m * rb + (size_t)r0 * rb, k * rb);
                o += k * rb * nh;
                oo += m * rb * nh;
            });
            o = 0;
            pool_parts([&](uint8_t* b, size_t rb, size_t pitch, int nh) {
                cp2d(b + (dst + r0) * rb, pitch, sg + o, k * rb, k * rb, nh, cudaMemcpyHostToDevice);
                o += k * rb * nh;
            });
            CU(cudaStreamSynchronize(st));
        }
    }
    // the selected slot's state at position p besides the pool rows: the sliding rings' window, the 4 conv states of
    // every application, the drafter's rings and its last feature row (f(device ptr, bytes))
    template <class F>
    void ring_ranges(int p, F&& f) {
        for (int a = 0; a < NAPP; a++) {
            const AppState& s = A[a];
            if (s.ring)
                for (int kv = 0; kv < 2; kv++)
                    for (int h = kv0A(); h < kv0A() + nkvA(); h++) {   // [ink-tp-srv] the rank's heads
                        bf16* hb = (kv ? s.V : s.K) + (size_t)h * s.cap * HD;
                        const int lo = std::max(0, p - WIN), n = p - lo, s0 = lo % s.cap, n1 = std::min(n, s.cap - s0);
                        f((uint8_t*)(hb + (size_t)s0 * HD), (size_t)n1 * HD * 2, true);
                        if (n > n1) f((uint8_t*)hb, (size_t)(n - n1) * HD * 2, true);
                    }
            f((uint8_t*)s.kst, 3 * KVD * 4, false);
            f((uint8_t*)s.vst, 3 * KVD * 4, false);
            f((uint8_t*)s.ast, 3 * H * 4, false);
            f((uint8_t*)s.mst, 3 * H * 4, false);
        }
        if (dr_on) {
            for (int i = 0; i < 3; i += 2)
                for (int kv = 0; kv < 2; kv++)
                    for (int h = 0; h < NKV; h++) {
                        uint8_t* hb = (kv ? dV(i) : dK(i)) + (size_t)h * dcap[i] * HD;
                        float* sb = (kv ? dVS(i) : dKS(i)) + (size_t)h * dcap[i];
                        const int lo = std::max(0, p - WIN), n = p - lo, s0 = lo % dcap[i], n1 = std::min(n, dcap[i] - s0);
                        f(hb + (size_t)s0 * HD, (size_t)n1 * HD, true);
                        f((uint8_t*)(sb + s0), (size_t)n1 * 4, true);
                        if (n > n1) {
                            f(hb, (size_t)(n - n1) * HD, true);
                            f((uint8_t*)sb, (size_t)(n - n1) * 4, true);
                        }
                    }
            f((uint8_t*)FM, H * 2, false);
        }
    }
    void ring_save(std::vector<unsigned char>& out) {
        size_t n = 8;
        ring_ranges(pos, [&](uint8_t*, size_t b, bool) { n += b; });
        uint8_t* sg = staging(n);
        if (sg) out.clear();
        else out.resize(n);
        uint8_t* dst = sg ? sg : out.data();
        memcpy(dst, &pos, 4);
        const int dr = dr_on;
        memcpy(dst + 4, &dr, 4);
        size_t o = 8;
        ring_ranges(pos, [&](uint8_t* d, size_t b, bool) {
            CU(cudaMemcpyAsync(dst + o, d, b, cudaMemcpyDeviceToHost, st));
            o += b;
        });
        CU(cudaStreamSynchronize(st));
        if (sg) out.assign(sg, sg + n);
    }
    // [ink-srv-gap] the same blob, the window rows copied on a side stream while the next step runs (the conv states and
    // the feature now: the step overwrites them); `out` is filled by ring_finalize (at the end of the next row step, or
    // before any call that could touch those rows or the staging buffer). A prompt-end snapshot left the TTFT window.
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_r0 = nullptr, ev_r1 = nullptr;
    std::vector<unsigned char>* rpend = nullptr;
    size_t rpend_n = 0;
    std::thread rthr;   // the host copy (pinned -> out) off the step path; joined by ring_finalize
    // [ink-srv-review-fix] M3: an exception in the copy thread would be std::terminate: the thread catches it and leaves
    // its vector here; ring_finalize drops that snapshot (only an optimisation: the next turn re-prefills)
    std::vector<unsigned char>* rfail = nullptr;
    void ring_finalize() {
        if (rthr.joinable()) rthr.join();
        if (rfail) {
            rfail->clear();
            rfail->shrink_to_fit();
            rfail = nullptr;
            fprintf(stderr, "[ink] prompt-end snapshot dropped (host copy failed)\n");
        }
        if (!rpend) return;
        std::vector<unsigned char>* o = rpend;
        rpend = nullptr;
        CU(cudaEventSynchronize(ev_r1));
        try {
            o->assign(stg, stg + rpend_n);
        } catch (const std::bad_alloc&) {
            o->clear();
            o->shrink_to_fit();
            fprintf(stderr, "[ink] prompt-end snapshot dropped (no host memory for its copy)\n");
        }
    }
    void ring_finalize_bg() {   // after the next step: the copy finishes on a host thread (its vector is not read before
        if (!rpend || rthr.joinable()) return;   // ring_finalize, which every reader of the vector calls first)
        std::vector<unsigned char>* o = rpend;
        rpend = nullptr;
        const size_t n = rpend_n;
        uint8_t* src = stg;
        cudaEvent_t ev = ev_r1;
        rthr = std::thread([this, o, n, src, ev] {
            try {
                if (cudaEventSynchronize(ev) != cudaSuccess) throw std::runtime_error("snapshot copy event");
                o->assign(src, src + n);
            } catch (...) {
                rfail = o;   // (read by ring_finalize after the join)
            }
        });
    }
    void ring_save_async(std::vector<unsigned char>& out) {
        ring_finalize();
        size_t n = 8;
        ring_ranges(pos, [&](uint8_t*, size_t b, bool) { n += b; });
        uint8_t* sg = staging(n);
        if (!sg || getenv("INK_SNAP_SYNC")) {
            ring_save(out);
            return;
        }
        if (!cst) {
            CU(cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&ev_r0, cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&ev_r1, cudaEventDisableTiming));
        }
        out.clear();
        memcpy(sg, &pos, 4);
        const int dr = dr_on;
        memcpy(sg + 4, &dr, 4);
        CU(cudaEventRecord(ev_r0, st));
        CU(cudaStreamWaitEvent(cst, ev_r0, 0));
        size_t o = 8;
        ring_ranges(pos, [&](uint8_t* d, size_t b, bool win) {
            CU(cudaMemcpyAsync(sg + o, d, b, cudaMemcpyDeviceToHost, win ? cst : st));
            o += b;
        });
        CU(cudaEventRecord(ev_r1, cst));
        CU(cudaStreamSynchronize(st));
        rpend = &out;
        rpend_n = n;
    }
    void ring_load(const std::vector<unsigned char>& in, int n) {   // the selected slot = the first n rows (pool rows in place)
        int p = -1, dr = -1;
        ICHECK(in.size() >= 8, "ring_load: empty blob");
        memcpy(&p, in.data(), 4);
        memcpy(&dr, in.data() + 4, 4);
        ICHECK(p == n && dr == (int)dr_on && n <= slim[cur], "ring_load: blob at %d (drafter %d), asked %d (drafter %d, lim %d)", p, dr, n,
               (int)dr_on, slim[cur]);
        reset();
        uint8_t* sg = staging(in.size());
        if (sg) memcpy(sg, in.data(), in.size());
        const uint8_t* srcp = sg ? sg : in.data();
        size_t o = 8;
        ring_ranges(n, [&](uint8_t* d, size_t b, bool) {
            CU(cudaMemcpyAsync(d, srcp + o, b, cudaMemcpyHostToDevice, st));
            o += b;
        });
        ICHECK(o == in.size(), "ring_load: blob size");
        pos = n;
        last_T = 1;
        CU(cudaStreamSynchronize(st));
    }
