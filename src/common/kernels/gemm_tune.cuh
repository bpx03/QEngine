//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): tuning table and the host API. Lines 4154-4724 of gemm.cu before the gemm split.
//@ Holds: TuneStore (persisted tuning table); the anonymous namespace closes here; gemm_w4 / gemm_w4a8 entry points, workspace, tuning.
//@ Piece of gemm.cu, included there inside the anonymous namespace (it closes it); not a standalone file.
// Persisted tuning table: the timed choice differs between processes
// (noise), so does the rounding of everything downstream. The first process that tunes a key writes
// it to a small text file; later processes use the stored choice without timing (bit-identical
// results across restarts) and only tune keys the file lacks. The header fingerprints everything
// the choice depends on (GEMM source hash, nvcc, archs, candidate list, CUDA driver, model, the
// environment variables that change the GEMM kernels); a device section is matched by its PCI bus
// id, name and SM count. Any mismatch or a malformed file: ignored and rewritten. Written via a
// temporary file + rename (a reader sees the old or the new file, never a half-written one).
// Only the engine enables it (gemm_tune_set_model); QE_TUNE_FILE=path overrides the location
// (default ~/.cache/qengine/gemm_tune-<model dir name>-<hash of the setup>.txt, the newest
// kTuneKeep of a model kept), QE_TUNE_FILE=off disables it.
struct TuneStore {
    std::mutex mu;
    bool on = false, loaded = false, dirty = false, warned = false, pruned = false, retune = false;
    std::string path, header, dir, prefix;  // dir, prefix: default location (tune_prune)
    std::map<std::string, TuneMap> devs;  // device line -> choices
    // [gemm-rt-key] version-2 tables of this setup (path, header): read when the version-3 file is missing, then saved as it
    std::vector<std::pair<std::string, std::string>> legacy;
};
TuneStore& tune_store() {
    static TuneStore s;
    return s;
}
const char* const kTuneEnv[] = {"QE_GEMM_H16", "QE_GEMM_SK_BLOCKS", "QE_GEMM_SK_WORKERS", "QE_I8_GLUQ",
                                "QE_I8_GRP", "QE_PREFILL_INT8", "QE_PREFILL_INT8_DIRECT", "QE_PREFILL_INT8_FUSE",
                                "QE_PREFILL_INT8_G", "QE_PREFILL_INT8_KERNEL", "QE_SK_MAXPARTS"};
std::string tune_dev_line(int dev) {
    char bus[32] = "?";
    cudaDeviceGetPCIBusId(bus, sizeof(bus), dev);
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { cudaGetLastError(); return std::string("device ") + bus; }
    char b[256];
    snprintf(b, sizeof(b), "device %s %s sm%d cc%d.%d", bus, p.name, p.multiProcessorCount, p.major, p.minor);
    return b;
}
// Parses path; false (message on stderr) unless the header matches and the file is complete.
bool tune_read(const std::string& path, const std::string& header, std::map<std::string, TuneMap>& out, bool verbose) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    std::string hdr, line, dev;
    bool ok = false, in_hdr = true;
    char buf[1024];
    std::map<std::string, TuneMap> m;
    while (fgets(buf, sizeof(buf), f)) {
        line = buf;
        if (!line.empty() && line.back() == '\n') line.pop_back();
        if (line == "end") { ok = true; break; }
        if (line.rfind("device ", 0) == 0) {
            if (in_hdr && hdr != header) {
                if (verbose) fprintf(stderr, "gemm tune: %s is for another build / model / setup, retuning\n", path.c_str());
                fclose(f);
                return false;
            }
            in_hdr = false;
            dev = line;
            m[dev];
            continue;
        }
        if (in_hdr) { hdr += line + "\n"; continue; }
        int n, k, b, g, ci, ks;
        if (sscanf(line.c_str(), "%d %d %d %d %d %d", &n, &k, &b, &g, &ci, &ks) != 6 || ci < 0 || ci > 3 ||
            ks < 1 || ks > 8)
            break;
        m[dev][std::make_tuple(n, k, b, g != 0)] = std::make_pair(ci, ks);
    }
    fclose(f);
    if (ok && in_hdr && hdr != header) ok = false;  // header only, another setup
    if (!ok) {
        if (verbose) fprintf(stderr, "gemm tune: %s is malformed or truncated, ignored\n", path.c_str());
        return false;
    }
    out = std::move(m);
    return true;
}
void tune_save(TuneStore& s);
void tune_load(TuneStore& s) {  // under s.mu
    if (s.loaded || !s.on) return;
    s.loaded = true;
    if (env_int("QE_TUNE_RETUNE", 0)) {  // tune again, overwrite the file
        fprintf(stderr, "gemm tune: QE_TUNE_RETUNE, ignoring %s\n", s.path.c_str());
        s.retune = true;
        return;
    }
    std::string from;  // [gemm-rt-key] a version-2 table this setup's table is taken from
    bool got = tune_read(s.path, s.header, s.devs, false);
    for (size_t i = 0; !got && i < s.legacy.size(); i++)
        if (tune_read(s.legacy[i].first, s.legacy[i].second, s.devs, false)) { got = true; from = s.legacy[i].first; }
    if (!got) {
        tune_read(s.path, s.header, s.devs, true);  // (only for its message: another setup / malformed; a missing file is quiet)
        return;
    }
    size_t n = 0;
    for (auto& d : s.devs) n += d.second.size();
    if (from.empty()) {
        fprintf(stderr, "gemm tune: %zu stored choices (%zu devices) from %s\n", n, s.devs.size(), s.path.c_str());
        utimensat(AT_FDCWD, s.path.c_str(), nullptr, 0);  // used now: tune_prune keeps the newest by mtime
        return;
    }
    // (same choices, no retune: written at once under the new key, the old file stays for older builds)
    fprintf(stderr, "gemm tune: %zu stored choices (%zu devices) from %s (older key with the CUDA runtime version), kept as %s\n", n,
            s.devs.size(), from.c_str(), s.path.c_str());
    s.dirty = true;
    tune_save(s);
}
constexpr int kTuneKeep = 8;
// Default location: keep the newest kTuneKeep tables of this model (by modification time, which a
// successful load also updates, so a table that is only read stays), so
// setups that are no longer used (old worktrees, env experiments) do not pile up.
void tune_prune(TuneStore& s) {
    if (s.pruned || s.prefix.empty()) return;
    s.pruned = true;
    std::vector<std::pair<time_t, std::string>> files;
    if (DIR* d = opendir(s.dir.c_str())) {
        while (dirent* e = readdir(d)) {
            const std::string nm = e->d_name, p = s.dir + "/" + nm;
            if (nm.rfind(s.prefix, 0) != 0 || p == s.path) continue;
            struct stat st;
            if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.emplace_back(st.st_mtime, p);
        }
        closedir(d);
    }
    std::sort(files.begin(), files.end(), std::greater<>());
    for (size_t i = kTuneKeep - 1; i < files.size(); i++) unlink(files[i].second.c_str());
}
void tune_save(TuneStore& s) {  // under s.mu
    if (!s.on || !s.dirty) return;
    s.dirty = false;
    std::map<std::string, TuneMap> disk;  // another process may have added keys / devices meanwhile
    if (!s.retune && tune_read(s.path, s.header, disk, false))
        for (auto& d : disk)
            for (auto& e : d.second) s.devs[d.first].emplace(e.first, e.second);  // ours win
    const size_t sl = s.path.rfind('/');
    if (sl != std::string::npos && sl > 0) {  // mkdir -p of the parent
        const std::string dir = s.path.substr(0, sl);
        for (size_t p = 1; p != std::string::npos; p = dir.find('/', p + 1)) mkdir(dir.substr(0, p).c_str(), 0755);
        mkdir(dir.c_str(), 0755);
    }
    tune_prune(s);
    char tmp[64];
    snprintf(tmp, sizeof(tmp), ".tmp.%d", (int)getpid());
    const std::string tp = s.path + tmp;
    FILE* f = fopen(tp.c_str(), "w");
    if (!f) {
        if (!s.warned) fprintf(stderr, "gemm tune: cannot write %s (%s), not persisted\n", tp.c_str(), strerror(errno));
        s.warned = true;
        return;
    }
    fputs(s.header.c_str(), f);
    for (auto& d : s.devs) {
        fprintf(f, "%s\n", d.first.c_str());
        for (auto& e : d.second)
            fprintf(f, "%d %d %d %d %d %d\n", std::get<0>(e.first), std::get<1>(e.first), std::get<2>(e.first),
                    (int)std::get<3>(e.first), e.second.first, e.second.second);
    }
    fputs("end\n", f);
    const bool ok = fflush(f) == 0 && fsync(fileno(f)) == 0;
    fclose(f);
    if (!ok || rename(tp.c_str(), s.path.c_str()) != 0) {
        if (!s.warned) fprintf(stderr, "gemm tune: cannot write %s (%s), not persisted\n", s.path.c_str(), strerror(errno));
        s.warned = true;
        unlink(tp.c_str());
    }
}
// This thread's choices for the current device (filled from the file on first use).
TuneMap& tune_map() {
    int dev = 0;
    cudaGetDevice(&dev);
    auto it = tl_tuned.find(dev);
    if (it != tl_tuned.end()) return it->second;
    TuneMap& m = tl_tuned[dev];
    TuneStore& s = tune_store();
    std::lock_guard<std::mutex> l(s.mu);
    if (s.on) {
        tune_load(s);
        auto d = s.devs.find(tune_dev_line(dev));
        if (d != s.devs.end()) m = d->second;
    }
    return m;
}
void tune_record(const TuneKey& key, std::pair<int, int> v) {
    TuneStore& s = tune_store();
    std::lock_guard<std::mutex> l(s.mu);
    if (!s.on) return;
    int dev = 0;
    cudaGetDevice(&dev);
    s.devs[tune_dev_line(dev)][key] = v;
    s.dirty = true;
    if (!tl_tune_defer) tune_save(s);
}

}  // namespace

void gemm_set_out_bf16(bool on) { tl_out16 = on; }
void gemm_set_oom_hook(int (*fn)(void*), void* ctx) { tl_set_oom_hook(fn, ctx); }
void gemm_reserve_ws(int t_max, int k_max, size_t skws_bytes) { tl_reserve_ws(t_max, k_max, skws_bytes); }
void gemm_reserve_multi(bool on) { tl_reserve_multi(on); }  // (was defined inside the anonymous namespace: libqflash.so did not load)
size_t qe_ws_alloc(void** p, size_t bytes, const char* what) { return tl_alloc(p, bytes, what); }
void qe_ws_reserve(const char* what, size_t bytes) { tl_reserve(what, bytes); }
void qe_ws_oom_throw(bool on) { g_tl_res_throw = on; }
size_t qe_ws_release_dev(int dev) {
    size_t b = qe_ws_release_more(dev);
    std::lock_guard<std::mutex> g(g_tl_res_mu);
    for (auto it = g_tl_res.begin(); it != g_tl_res.end();) {
        if (it->first.first != dev) { ++it; continue; }
        cudaFree(it->second.first);
        b += it->second.second;
        it = g_tl_res.erase(it);
    }
    (void)cudaGetLastError();
    return b;
}
size_t qe_ws_release_more(int dev) {
    std::lock_guard<std::mutex> g(g_tl_res_mu);
    size_t b = 0;
    for (auto it = g_tl_res_more.begin(); it != g_tl_res_more.end();) {
        if (it->first.first != dev) { ++it; continue; }
        for (auto& [p, n] : it->second) { cudaFree(p); b += n; }
        it = g_tl_res_more.erase(it);
    }
    (void)cudaGetLastError();
    return b;
}

void gemm_tune_set_model(const std::string& model) {
    TuneStore& s = tune_store();
    std::lock_guard<std::mutex> l(s.mu);
    const char* f = env_str("QE_TUNE_FILE");
    if (f && (!strcmp(f, "off") || !strcmp(f, "0") || !*f)) return;
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    // setup: everything the choice depends on (it names the file, so tests / servers with another env or MTP head keep
    // their own tables instead of overwriting one another). [gemm-src-key] The GEMM code is identified by a hash of its
    // sources (CMake: QE_GEMM_SRC_HASH = sha256 of gemm.cu, gemv.cuh, q8_layout.h), not by the build's path and time,
    // so builds / worktrees with the same GEMM code share one table and keep the same choices (a rebuild no longer
    // redraws the near-ties); changed GEMM code gets a new hash, a new file and a fresh tune. Without the define (a
    // build outside CMake): the old per-build key. [gemm-rt-key] Version 3: no CUDA runtime line (gemm_tune_key.h).
    qe_tune::KeyParts kp;
#ifdef QE_GEMM_SRC_HASH
    kp.src = "gemm src " QE_GEMM_SRC_HASH;
#else
    kp.src = "build " __FILE__ " " __DATE__ " " __TIME__;
#endif
#ifdef __CUDACC_VER_MAJOR__
    kp.nvcc = "nvcc " + std::to_string(__CUDACC_VER_MAJOR__) + "." + std::to_string(__CUDACC_VER_MINOR__) + "." +
              std::to_string(__CUDACC_VER_BUILD__);
#endif
#ifdef QE_CUDA_ARCHS
    kp.archs = "archs " QE_CUDA_ARCHS;
#endif
    kp.cands = "cands 32x1:0.80 64x1:0.93 128x1:1.0 128x2:0.96 ks1,2,4 bucket64 tuner median-rr warmup1 ab3% reps" +
               std::to_string(std::max(1, env_int("QE_GEMM_TUNE_REPS", 7)));
    kp.rt = rt;
    kp.drv = drv;
    kp.model = model;
    kp.env = "env";
    for (const char* e : kTuneEnv) kp.env += std::string(" ") + e + "=" + (env_str(e) ? env_str(e) : "-");
    const std::string setup = qe_tune::setup(kp, false);
    s.header = qe_tune::header(setup, false);
    // the version-2 tables this one is taken from when it does not exist yet: this setup with the runtime this process
    // reports, under this build's GEMM source hash or an earlier one with the same kernels (qe_tune::compat_src)
    std::vector<std::string> lsetups;
    for (const std::string& src : qe_tune::compat_src(kp.src)) {
        qe_tune::KeyParts lp = kp;
        lp.src = src;
        lsetups.push_back(qe_tune::setup(lp, true));
    }
    s.legacy.clear();
    if (f) {
        s.path = f;
        // (an explicit file of the old version is read and rewritten in place)
        for (const std::string& ls : lsetups) s.legacy.emplace_back(f, qe_tune::header(ls, true));
    } else {
#ifdef _WIN32
        constexpr const char* kSep = "/\\";
#else
        constexpr const char* kSep = "/";
#endif
        const char* xdg = env_str("XDG_CACHE_HOME");
        const char* home = env_str("HOME");
        if (xdg && *xdg) s.dir = std::string(xdg) + "/qengine";
        else if (home && *home) s.dir = std::string(home) + "/.cache/qengine";
#ifdef _WIN32  // manual start without HOME (the launcher sets HOME to its data folder)
        else if (const char* la = env_str("LOCALAPPDATA"); la && *la) s.dir = std::string(la) + "/qengine";
        else if (const char* up = env_str("USERPROFILE"); up && *up) s.dir = std::string(up) + "/.cache/qengine";
#endif
        else return;
        s.prefix = qe_tune::file_prefix(model, kSep);
        s.path = s.dir + "/" + s.prefix + qe_tune::file_hash(setup) + ".txt";
        for (const std::string& ls : lsetups)
            s.legacy.emplace_back(s.dir + "/" + s.prefix + qe_tune::file_hash(ls) + ".txt", qe_tune::header(ls, true));
    }
    s.on = true;
    s.loaded = false;
}

void gemm_tune_default(bool on) { g_tune_default.store(on, std::memory_order_relaxed); }

void gemm_tune_defer(bool on) {
    tl_tune_defer = on;
    if (on) return;
    TuneStore& s = tune_store();
    std::lock_guard<std::mutex> l(s.mu);
    tune_save(s);
}
void gemm_set_sk_maxparts(int n) { g_sk_maxparts_rt = n; }

void gemm_w4(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    CHECK(w.n % 16 == 0 && w.k % 128 == 0, "gemm_w4 %d %d", w.n, w.k);
    if (tl_out16 && !w.glu && !(w.bits == 4 && i8_use(w) && g_i8_kernel >= 2)) {  // path without a bf16 epilogue
        const size_t need = (size_t)t * w.n;
        if (need > tl_o16_buf.n) {
            if (tl_o16_buf.p) tl_retire(tl_o16_buf.p);
            tl_alloc((void**)&tl_o16_buf.p, need * sizeof(float), "tl_o16_buf");
            tl_o16_buf.n = need;
        }
        tl_out16 = false;
        gemm_w4(w, x, ldx, tl_o16_buf.p, w.n, t, st);
        tl_out16 = true;
        f32_to_bf16_kernel<<<(need + 255) / 256, 256, 0, st>>>(tl_o16_buf.p, w.n, t, reinterpret_cast<bf16*>(c), ldc);
        return;
    }
    // choose token tile, warp layout and split-K count by the cost model
    struct Cand { int tb, wt; double eff; };
    static const Cand cands[] = {{32, 1, 0.80}, {64, 1, 0.93}, {128, 1, 1.0}, {128, 2, 0.96}};
    const int nk = w.k / BK;
    int bi = 3, bks = 1;
    double best = 1e30;
    for (int ci = 0; ci < 4; ci++) {
        const Cand& cd = cands[ci];
        if (cd.tb < 128 && t > 4 * cd.tb) continue;
        const int rows = block_rows<1>() / cd.wt;
        for (int ks = 1; ks <= std::min(8, nk / 4); ks++) {
            if (t >= 1024 && ks > 1) break;  // big chunks: plenty of blocks already
            const double cst = gemm_cost(w.n, w.k, t, cd.tb, rows, ks, cd.eff);
            if (cst < best) { best = cst; bi = ci; bks = ks; }
        }
    }
    if (w.bits == 8 && i8_use(w)) { bi = t <= 64 ? 0 : 1; bks = 1; }  // Q8 W8A8 default tile (TB <= 64)
    if (const char* f = env_str("QE_GEMM_FORCE")) {  // "ci,ks" (experiments)
        int fc = 0, fk = 1;
        if (sscanf(f, "%d,%d", &fc, &fk) >= 1) { bi = fc; bks = std::max(1, fk); }
    } else if (gemm_tune_on()) {
        // measured choice per (shape, power-of-two token bucket): the cost model above is only
        // the fallback (it misjudges small token tiles with the fp16-accumulate kernel by up to
        // ~25%); candidates are timed once, outside graph capture
        int bucket = 64;
        while (bucket < t) bucket *= 2;
        // (Q8 matrices: negative n, so a Q8 layer and an INT4 matrix of the same shape - the MTP layer's RTN weights -
        // keep their own choices)
        const auto key = std::make_tuple(w.bits == 8 ? -w.n : w.n, w.k, bucket, w.glu);
        TuneMap& tuned = tune_map();
        auto it = tuned.find(key);
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cs);
        if (it == tuned.end() && cs == cudaStreamCaptureStatusNone) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            float bt = 1e30f;
            int tb_i = bi, tb_k = bks;
            // every timed run consumes the pending prequantized input (tl_prequant): hand it to
            // each run again, else the later runs - the final one included - quantize x itself,
            // whose bf16 rows the producer may not have written (int8-only all-reduce tail):
            // the first forward of each new shape then ran on stale activations. The stream-K
            // counters it zeroed are used up after the first run (gemm_i8_cfg memsets them).
            const PreQuant pq0 = tl_prequant;
            bool ran = false;
            auto restore_pq = [&] {
                tl_prequant = pq0;
                if (ran) tl_prequant.zeroed = false;
                ran = true;
            };
            // candidates: tile ci x split-K ks. Timing: one untimed run of each (clocks / caches),
            // then rounds of one timed run per candidate in rotating order (drifting clocks hit all
            // alike), median per candidate (QE_GEMM_TUNE_REPS rounds, default 7; 2-run minimum
            // before the tuning-table fix); a runner-up within 3% gets a second A/B of the two
            std::vector<std::pair<int, int>> cl;
            for (int ci = 0; ci < 4; ci++) {
                // (wider than the model; the Q8 W8A8 candidates are all <= 64 tokens wide: all timed)
                if (!(w.bits == 8 && i8_use(w)) && cands[ci].tb < 128 && t > 16 * cands[ci].tb) continue;
                for (int ks : {1, 2, 4}) {
                    if (ks > 1 && (ks > nk / 4 || t >= 1024 || i8_use(w))) continue;
                    cl.emplace_back(ci, ks);
                }
            }
            static const int reps = std::max(1, env_int("QE_GEMM_TUNE_REPS", 7));
            auto time1 = [&](const std::pair<int, int>& cd) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                restore_pq();
                gemm_run(cd.first, w, x, ldx, c, ldc, t, cd.second, st);
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return ms;
            };
            auto median = [](std::vector<float> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            auto measure = [&](const std::vector<int>& idx, int rounds, std::vector<float>& med) {
                std::vector<std::vector<float>> ts(idx.size());
                for (int r = 0; r < rounds; r++)
                    for (size_t j = 0; j < idx.size(); j++) {
                        const size_t q = (j + r) % idx.size();
                        ts[q].push_back(time1(cl[idx[q]]));
                    }
                med.resize(idx.size());
                for (size_t j = 0; j < idx.size(); j++) med[j] = median(ts[j]);
            };
            for (auto& cd : cl) time1(cd);  // warm-up
            std::vector<int> all(cl.size());
            for (size_t j = 0; j < cl.size(); j++) all[j] = j;
            std::vector<float> med;
            measure(all, reps, med);
            int b1 = 0, b2 = -1;
            for (size_t j = 1; j < cl.size(); j++)
                if (med[j] < med[b1]) b1 = j;
            for (size_t j = 0; j < cl.size(); j++)
                if ((int)j != b1 && (b2 < 0 || med[j] < med[b2])) b2 = j;
            const bool dbg2 = env_int("QE_GEMM_DEBUG", 0) >= 2;
            if (dbg2) {
                int dev = 0;
                cudaGetDevice(&dev);
                fprintf(stderr, "gemm tune dev %d n=%d k=%d t=%d:", dev, w.n, w.k, t);
                for (size_t j = 0; j < cl.size(); j++) fprintf(stderr, " %d/%d %.1f", cl[j].first, cl[j].second, med[j] * 1e3);
                fprintf(stderr, "\n");
            }
            if (b2 >= 0 && med[b2] < med[b1] * 1.03f) {  // close: A/B of the two
                std::vector<float> m2;
                measure({b1, b2}, 2 * reps, m2);
                if (dbg2) fprintf(stderr, "gemm tune   A/B %d/%d %.1f vs %d/%d %.1f\n", cl[b1].first, cl[b1].second,
                                  m2[0] * 1e3, cl[b2].first, cl[b2].second, m2[1] * 1e3);
                if (m2[1] < m2[0]) std::swap(b1, b2), med[b1] = m2[1];
                else med[b1] = m2[0];
            }
            tb_i = cl[b1].first;
            tb_k = cl[b1].second;
            bt = med[b1];
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            restore_pq();  // for the run below
            it = tuned.emplace(key, std::make_pair(tb_i, tb_k)).first;
            tune_record(key, it->second);
            if (env_str("QE_GEMM_DEBUG"))
                fprintf(stderr, "gemm tune n=%d k=%d t<=%d -> cand %d ks %d (%.1f us)\n", w.n, w.k,
                        bucket, tb_i, tb_k, bt * 1e3);
        }
        if (it != tuned.end()) { bi = it->second.first; bks = it->second.second; }
    }
    if (env_str("QE_GEMM_DEBUG"))
        fprintf(stderr, "gemm n=%d k=%d t=%d -> tb=%d wt=%d ks=%d (%.0f us est)\n", w.n, w.k, t,
                cands[bi].tb, cands[bi].wt, bks, best * 1e6);
    gemm_run(bi, w, x, ldx, c, ldc, t, bks, st);
}

// experiments: explicit W4A8 configuration (group G, candidate ci as in gemm_run, kernel
// variant var: 0 = gemm_i8_kernel, 1 = gemm_i8t_kernel)
void gemm_w4_i8(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st,
                int G, int ci, int var) {
    CHECK(w.n % 16 == 0 && w.k % 128 == 0, "gemm_w4_i8 %d %d", w.n, w.k);
    if (w.bits == 8) gemm_q8_dispatch(ci, G, w, x, ldx, c, ldc, t, st);
    else gemm_i8_dispatch(var, ci, G, w, x, ldx, c, ldc, t, st);
}

int gemm_i8_variant() { return g_i8_kernel; }

// INT8 checkpoint (all layer matrices Q8): the producers' W4A8 prequantization (AR tail, dn_out, the GLU epilogue of
// gemm_i8v_kernel) writes INT4-kernel formats, so it is off and every Q8 W8A8 GEMM quantizes its own input
bool g_q8_model = false;
void gemm_q8_model(bool on) { g_q8_model = on; }

// The int8 group the W4A8 GEMM uses for an input with k columns that feeds the MLP gate_up
// (glu_next) or a mixer projection, 0 when that class does not run W4A8 / fusion is off.
int gemm_i8_prequant_group(int k, bool glu_next) {
    if (g_q8_model) return 0;
    if (!g_i8_fuse || k % 128 != 0 || (k / 4) % 32 != 0) return 0;
    const int cls = glu_next ? I8_GU : I8_IN;
    if (!(g_i8_mask & cls)) return 0;
    return g_i8_group[cls];
}
// registers rows quantized elsewhere (layouts of x_to_i8_kernel) as the input of the next W4A8
// GEMM with this x, t, k, G; its stream-K counter is zeroed by the caller (gemm_i8_sk_ctr)
void gemm_i8_prequant_ext(const bf16* x, int t, int k, int G, int8_t* xq, float* xsc) {
    tl_prequant = PreQuant{x, t, k, G, xq, xsc, true, true};
}
// the producer of an out_proj input (class OUT, k = 2048: dn_out) quantizes it: own buffers,
// allocated once at the largest size (never re-allocated in the middle of a prefill)
thread_local TlBuf<int8_t> tl_po_xq_buf;
thread_local TlBuf<float> tl_po_xs_buf;
bool gemm_i8_prequant_out(const bf16* x, int t, int k, int row0, int8_t** xq, float** xsc, int* G) {
    if (g_q8_model) return false;
    if (!g_i8_fuse || g_i8_kernel < 1 || k != 2048 || !(g_i8_mask & I8_OUT) || !env_int("QE_DNO_I8", 0)) return false;
    const bool v2 = g_i8_kernel >= 2;
    const int g = g_i8_group[I8_OUT];
    if (g != 32 && g != 64 && g != 128) return false;
    const size_t need = (size_t)kChunk * k, needs = (size_t)(kChunk + 32) * i8v_rec_floats(k, 32, false);
    if (!tl_po_xq_buf.p) {
        tl_alloc((void**)&tl_po_xq_buf.p, need, "tl_po_xq_buf");
        tl_po_xq_buf.n = need;
        tl_alloc((void**)&tl_po_xs_buf.p, needs * 4, "tl_po_xs_buf");
        tl_po_xs_buf.n = needs;
    }
    CHECK(row0 >= 0 && row0 + t <= kChunk, "prequant out rows %d + %d", row0, t);
    int8_t* q = tl_po_xq_buf.p + (size_t)row0 * k;
    float* sc = tl_po_xs_buf.p + (v2 ? (size_t)(row0 + 15) / 16 * 16 * i8v_rec_floats(k, g, false)
                                     : (size_t)row0 * i8_rec_floats(k, g));
    tl_prequant = PreQuant{x, t, k, g, q, sc, false, true};
    *xq = q;
    *xsc = sc;
    *G = g;
    return true;
}
int* gemm_i8_sk_ctr() {
    if (!tl_sk_ctr_buf.p) {
        tl_alloc((void**)&tl_sk_ctr_buf.p, kSkCtrs * sizeof(int), "tl_sk_ctr_buf");
        tl_sk_ctr_buf.n = kSkCtrs;
    }
    return tl_sk_ctr_buf.p;
}
// QE_I8_CTR_FUSE=0: the stream-K counter of a prequantized GEMM is zeroed by a memset again
bool gemm_i8_prequant(const bf16* x, int t, int k, int row0, bool glu_next, int8_t** xq, float** xsc, int* G,
                      int** ctr) {
    if (g_q8_model) return false;
    if (!g_i8_fuse || k % 128 != 0 || (k / 4) % 32 != 0) return false;
    const int cls = glu_next ? I8_GU : I8_IN;
    if (!(g_i8_mask & cls)) return false;
    const int g = g_i8_group[cls];
    // gemm_i8v_kernel records come in 16-token tiles: each micro-batch starts on a tile boundary
    const bool vf = g_i8_kernel >= 2;
    const size_t need = (size_t)kChunk * k,
                 needs = vf ? (size_t)(kChunk + 32) * i8v_rec_floats(k, g, false) : (size_t)kChunk * i8_rec_floats(k, g);
    if (need > tl_pq_xq_buf.n) {
        if (tl_pq_xq_buf.p) tl_retire(tl_pq_xq_buf.p);
        tl_alloc((void**)&tl_pq_xq_buf.p, need, "tl_pq_xq_buf");
        tl_pq_xq_buf.n = need;
    }
    if (needs > tl_pq_xs_buf.n) {
        if (tl_pq_xs_buf.p) tl_retire(tl_pq_xs_buf.p);
        tl_alloc((void**)&tl_pq_xs_buf.p, needs * 4, "tl_pq_xs_buf");
        tl_pq_xs_buf.n = needs;
    }
    CHECK(row0 >= 0 && row0 + t <= kChunk, "prequant rows %d + %d", row0, t);
    // the two micro-batches of a chunk keep their own rows of the buffers (row0 = chunk row)
    int8_t* q = tl_pq_xq_buf.p + (size_t)row0 * k;
    float* sc = tl_pq_xs_buf.p + (vf ? (size_t)(row0 + 15) / 16 * 16 * i8v_rec_floats(k, g, false) : (size_t)row0 * i8_rec_floats(k, g));
    const bool zero = ctr && env_int("QE_I8_CTR_FUSE", 1) != 0;
    if (zero) {
        if (!tl_sk_ctr_buf.p) {
            tl_alloc((void**)&tl_sk_ctr_buf.p, kSkCtrs * sizeof(int), "tl_sk_ctr_buf");
            tl_sk_ctr_buf.n = kSkCtrs;
        }
        *ctr = tl_sk_ctr_buf.p;
    } else if (ctr) {
        *ctr = nullptr;
    }
    tl_prequant = PreQuant{x, t, k, g, q, sc, zero};
    *xq = q;
    *xsc = sc;
    *G = g;
    return true;
}

void gemm_w16(const W16& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st,
              int ksplit, size_t cstride) {
    CHECK(w.n % 16 == 0 && w.k % BK == 0 && w.k / BK >= ksplit, "gemm_w16 %d %d", w.n, w.k);
    dim3 grid((w.n + block_rows<2>() - 1) / block_rows<2>(), (t + BT - 1) / BT, ksplit);
    gemm_kernel<false, 2><<<grid, kThreads, 0, st>>>(w.w, nullptr, w.n, w.k, x, ldx, t, c, ldc,
                                                     cstride, false);
}
