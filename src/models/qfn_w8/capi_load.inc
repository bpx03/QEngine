// Flash-Next / Qwen4 C API: create / destroy. Lines 4421-6226 of flash_capi.cpp before the R5 split.
// Holds: qe_create (mode pick, plans, workers, budgets, calibration), qe_destroy, qe_max_context, qe_vocab.
// Piece of capi.cpp, included inside extern "C" after capi_pp.inc.
static void* qe_create_body(const char* model_dir, const char* devices, int max_t, const char* split_s) {
    // [qfn2-pf-p1] measurement: the routing trace from the C API (FLASH_RTRACE=<file> FLASH_RTRACE_CAPI=1, written at qe_destroy)
    if (env_str("FLASH_RTRACE") && env_int("FLASH_RTRACE_CAPI", 0)) rtrace_owner() = 1;
    qe_log::install();  // no blocking log write inside a step (issue #32; QE_LOG_ASYNC=0: off)
    (void)kv4_mode();  // the KV format (FLASH_KV_BITS) before any plan sizes the pool
    flash_pp::Par par = flash_pp::Par::AUTO;
    bool pptp = false;
    std::string par_note;  // why the mode differs from the request (refusals)
    flash_pp::Par par_req = flash_pp::Par::AUTO;  // [q4-two-small-r1fix] (review L2) what FLASH_PAR asked for
    bool d3_default = false;  // [q4-two-small-r1fix] (review L2) the 2-card D3 default was taken (its line comes after the card check)
    {  // FLASH_PAR (exchange_pp_plan.h): auto (default: TP or mode B picked from the link probes below), tp, pp (mode B: prefill and
       // decode layer-pipelined over the cards) or pp_prefill (per-request hybrid: long prompts prefill layer-pipelined,
       // decode TP; refused below FLASH_PP_A_MIN_GB per card)
        std::string err;
        if (!flash_pp::parse_par(env_str("FLASH_PAR"), &par, &err, true)) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        par_req = par;
        g_cp_peer = cp_peer_ok(split(devices && *devices ? devices : "0,1,2", ','));  // [q4int2-review H1]
#ifdef _WIN32
        static const int cp_host_def = 1;
#else
        static const int cp_host_def = 0;
#endif
        g_cp_host = !g_cp_peer && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && env_int("FLASH_CP_HOST", cp_host_def) != 0;
        g_cp_ok = g_cp_peer || g_cp_host;
        if (g_cp_host)
            fprintf(stderr, "[qflash] 2 cards without peer access: D3 exchanges through pinned host memory (FLASH_CP_HOST=0: plain TP2)\n");
#ifdef QE_Q35
        // [q4cp-tp] Qwen4-35B-A3B on 2 cards: D3 is the default (user 12-04): TP2 decode, prompts with >= FLASH_CP_MIN_TOKENS
        // (6144) uncached tokens prefill context-parallel in two C workers and hand over into the TP2 slot; shorter prompts
        // and anything D3 cannot take run TP2. Off: FLASH_PAR=tp or FLASH_PP_CP=0 (plain TP2)
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && !g_cp_ok)
            fprintf(stderr, "[qflash] 2 cards without peer access (or QE_P2P=0): plain TP2 (D3 needs P2P)\n");
        // [q35-ctx-1m] long contexts on 2 cards: plain TP2 when the context (after the clamp to the model's positions;
        // review L4: the memory fit comes later) is above FLASH_CP_AUTO_CTX (786,432; D3's C workers take ~4.5 GB per card of
        // the KV pool: 24 GB cards 1.63M -> 0.89M tokens, which cannot hold one 1M conversation). FLASH_PAR=pp_prefill forces D3
        const bool ndev2 = split(devices && *devices ? devices : "0,1,2", ',').size() == 2;
        const long long cp_auto = env_ll("FLASH_CP_AUTO_CTX", 786432), ctx_c = std::min<long long>(max_t, MODEL_CTX);
        const bool mode_a = env_int("FLASH_PP_CP", 1) == 0;
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && ndev2 && g_cp_ok && !mode_a && ctx_c > cp_auto) {
            par = flash_pp::Par::TP;
            par_note = "2-card default above a " + std::to_string(cp_auto) + "-token context: plain TP2";
            fprintf(stderr, "[qflash] 2 cards, context %lld > %lld (FLASH_CP_AUTO_CTX): plain TP2 (D3 would cost the KV pool "
                    "~4.5 GB per card; FLASH_PAR=pp_prefill forces D3)\n", ctx_c, cp_auto);
        }
        // [q35-int6] INT6 experts (A-INT6, 12.4 GB per card on 2 cards): the C worker's hold (4.5 GB) + its band do not fit
        // next to them (measured: 5.7 GB free after the TP load, 8.8 GB needed), so D3 would end off after the load with its
        // hold's VRAM idle; plain TP2 from the start gives that VRAM to the KV pool. FLASH_PAR=pp_prefill forces D3
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && ndev2 && g_cp_ok && model_dir) {
            SafeTensors pst;
            // ([q35-int6-rev L6] layer 0's experts file holds the tag: only its header; other layouts: every file as the
            // main listing below)
            const std::string e0 = std::string(model_dir) + "/experts-00.safetensors";
            if (access(e0.c_str(), R_OK) == 0) pst.open(e0);
            else if (DIR* d = opendir(model_dir)) {
                for (dirent* de; (de = readdir(d));) {
                    const std::string n = de->d_name;
                    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors" && n.rfind("mtp", 0) != 0) pst.open_scanned(std::string(model_dir) + "/" + n, "qflash: ");
                }
                closedir(d);
            }
            if (ckpt_int6(pst)) {
                par = flash_pp::Par::TP;
                par_note = "2-card default with INT6 experts: plain TP2";
                fprintf(stderr, "[qflash] 2 cards with INT6 experts: plain TP2 (D3's context-parallel workers do not fit next "
                        "to the INT6 experts; their VRAM goes to the KV pool; FLASH_PAR=pp_prefill forces D3)\n");
            }
        }
        // [det-2card] D3 switched off, or a switch keeps the C workers' prefill trunk off: plain TP2
        const char* trunk_off = Worker::pf1r_env_off();
        if (flash_pp::d3_off_tp2(par, ndev2 ? 2 : 0, kv_ram_mode(), g_cp_ok, !mode_a, trunk_off)) {
            par = flash_pp::Par::TP;
            par_note = std::string("D3 off (") + (mode_a ? "FLASH_PP_CP=0" : trunk_off) + "): plain TP2";
            if (mode_a) fprintf(stderr, "[qflash] 2 cards: plain TP2: FLASH_PP_CP=0 turns the context-parallel prefill (D3) off\n");
            else
                fprintf(stderr, "[qflash] 2 cards: plain TP2: %s disables the one-rank prefill trunk that the context-parallel prefill "
                        "(D3) runs\n", trunk_off);
        }
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && g_cp_ok) {
            par = flash_pp::Par::PP_PREFILL;
            par_note = "2-card default: D3 (FLASH_PAR=tp: plain TP2)";
            d3_default = true;  // ([q4-two-small-r1fix] review L2: announced after the card-size check below, not before it)
        }
#endif
        // more than 3 cards: TP (TP4) only when FLASH_PAR=tp asks for it; a fallback that would land there refuses the
        // start instead (review pp M1: TP4 is opt-in and unverified)
        const int ndev = (int)split(devices && *devices ? devices : "0,1,2", ',').size();
        auto refuse4 = [&](const char* what) {
            fprintf(stderr, "qflash: %s; on %d cards the parallel mode is pp (pipeline stages): not started\n", what, ndev);
        };
        // PP x TP (FLASH_PAR=pptp, opt-in): mode B whose stages are TP groups; from here on it runs mode B's paths
        if (par == flash_pp::Par::PPTP) { pptp = true; par = flash_pp::Par::PP; }
        if (par == flash_pp::Par::AUTO && kv_ram_mode() && ndev > kMaxTp) {  // (auto is pp on 5+ cards; checked here, before
            // anything is built: a late refusal tears down a half-built engine)
            fprintf(stderr, "qflash: FLASH_KV=ram is not supported by the pipeline stages, and on %d cards the parallel mode is "
                    "pp (pipeline stages): not started (use FLASH_KV=vram)\n", ndev);
            return nullptr;
        }
        if (par == flash_pp::Par::PP && kv_ram_mode() && ndev > 3) {
            refuse4(pptp ? "FLASH_PAR=pptp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages)"
                         : "FLASH_PAR=pp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages)");
            return nullptr;
        }
        if (par == flash_pp::Par::PP && kv_ram_mode()) {
            fprintf(stderr, "qflash: FLASH_PAR=pp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages): tp used\n");
            par = flash_pp::Par::TP;
            pptp = false;  // (review M1: the TP fallback must not keep the PP x TP set-up)
            par_note = "pp refused: FLASH_KV=ram";
        }
        if (par == flash_pp::Par::PP_PREFILL && !env_int("FLASH_PP_A_FORCE", 0)) {
            // the stages share the cards with the TP ranks: on cards below FLASH_PP_A_MIN_GB (58) their memory comes out of
            // the TP ranks' resident experts and every stage moves the rest of its layers' experts per pass (3 x 3090:
            // 90K prefill 18-37 s vs TP 13 s, decode step ~15.6 vs ~11 ms)
#ifdef QE_Q35
            // [q4pp] Qwen4-35B-A3B: a stage's layers (8.3 GB of experts, half of them the TP rank's own) fit next to TP2 on
            // 24 GB cards (the other half resident: FLASH_PP_VIEW_RES)
            const double min_gb = env_double("FLASH_PP_A_MIN_GB", 20.0);
#else
            const double min_gb = env_double("FLASH_PP_A_MIN_GB", 58.0);
#endif
            // [q4-i59] D3 (2 cards, Qwen4): the card-size check is the fast path of the D3 fit check after the load, in its
            // terms: D3 needs the TP rank with every expert resident (~12 GB and up per card) + the C worker's hold + its band
            // (4.5 + ~4.1 GB at 262K), so a card below 20 GB never passes that check either (no contradiction); the line
            // says what D3 would need
#ifdef QE_Q35
            const bool d3 = ndev == 2 && pp_cp_on();
#else
            const bool d3 = false;
#endif
            int xi = -1;
            for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) {
                xi++;
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, std::stoi(x)) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                // [q4-two-small-r1] FLASH_TEST_VRAM_GB (test only) reaches this check too: an emulated small card takes the
                // path of a real one (no D3 hold during the load). ((review N4) Flash-Next's 58 GB pp_prefill check reads it
                // too: test-only, the same emulation)
                pr.totalGlobalMem = (size_t)vram_total_for_mode((double)pr.totalGlobalMem, xi);
                if (pr.totalGlobalMem / 1e9 < min_gb && d3) {
                    // (review L7a: the context as qe_create resolves it, max_t <= 0 = the native one)
                    const long long cc = cp_ctx_of(std::min<long long>(max_t > 0 ? max_t : NATIVE_CTX, MODEL_CTX));
                    fprintf(stderr, "[qflash] D3 off: GPU%s has %.1f GB, below the %.0f GB per card D3 needs (FLASH_PP_A_MIN_GB): next to "
                            "the TP rank with every expert resident, each card's context-parallel worker needs %.2f GB + a %.2f GB band "
                            "(in the KV pool when the pool can lend it, else its own). "
                            "Plain TP2 (FLASH_PP_A_FORCE=1 skips this check; the fit check after the load still applies)\n",
                            x.c_str(), pr.totalGlobalMem / 1e9, min_gb, cp_hold_bytes() / 1e9, cp_band_bytes(cc, ndev) / 1e9);
                    par = flash_pp::Par::TP;
                    par_note = "D3 off: cards below FLASH_PP_A_MIN_GB";
                    break;
                }
                if (pr.totalGlobalMem / 1e9 < min_gb) {
                    if (ndev > 3) {
                        refuse4("FLASH_PAR=pp_prefill needs more memory per card (FLASH_PP_A_MIN_GB)");
                        return nullptr;
                    }
                    fprintf(stderr, "qflash: FLASH_PAR=pp_prefill needs >= %.0f GB per card (GPU%s has %.1f GB; on smaller cards it is "
                            "slower than tp in prefill and decode): tp used (FLASH_PP_A_FORCE=1 overrides)\n", min_gb, x.c_str(),
                            pr.totalGlobalMem / 1e9);
                    par = flash_pp::Par::TP;
                    break;
                }
            }
        }
        if (d3_default && par == flash_pp::Par::PP_PREFILL)  // ([q4-two-small-r1fix] review L2: only when the cards keep it)
            fprintf(stderr, "[qflash] 2 cards: TP2 decode + context-parallel prefill of long prompts (D3; FLASH_PAR=tp: plain TP2)\n");
        if (par == flash_pp::Par::PP_PREFILL && kv_ram_mode() && ndev > 3) {
            refuse4("FLASH_PAR=pp_prefill needs the KV in VRAM (FLASH_KV=ram is not supported by the stages)");
            return nullptr;
        }
        if (par == flash_pp::Par::PP_PREFILL && kv_ram_mode()) {
            fprintf(stderr, "qflash: FLASH_PAR=pp_prefill needs the KV in VRAM (FLASH_KV=ram is not supported by the stages): tp used\n");
            par = flash_pp::Par::TP;
        }
    }
    if (!model_dir) return nullptr;  // checked before the engine is allocated: nothing to release yet
    FE* e = new FE();
    const std::string model = model_dir;
    for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) e->devs.push_back(std::stoi(x));
    e->ng = e->devs.size();
    std::vector<std::vector<int>> groups;  // PP x TP: the stages' cards
    if (pptp) {
        std::string err;
        groups = pptp_groups(e->devs, &err);
        for (auto& g : groups)
            for (int d : g)
                if (std::find(e->devs.begin(), e->devs.end(), d) == e->devs.end()) err = "FLASH_PP_MAP names GPU" + std::to_string(d) + ", not in the devices";
        if (groups.empty() || !err.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); delete e; return nullptr; }
    }
    const bool forced = par != flash_pp::Par::AUTO;
    const bool user_par = par_req != flash_pp::Par::AUTO;  // ([q4-two-small-r1fix] review L2) FLASH_PAR itself, not a 2-card default
    const bool box = box_report_wanted(e->devs, pptp);  // (remote diagnosis: 4+ cards, PP x TP, FLASH_BOX_REPORT=1)
    // TP runs on 2 to 4 cards (4 under auto: only with verified peer access, pick_par #12); mode A's TP decode on 2 or 3
    if (!forced && e->ng > kMaxTp) par = flash_pp::Par::PP;
    const int tp_max = par == flash_pp::Par::PP_PREFILL ? 3 : kMaxTp;
#ifdef QE_Q35
    const int tp_min = par == flash_pp::Par::TP || !forced ? 1 : 2;  // [qwen4-35b] the model fits one card: a 1-rank TP plan
#else
    const int tp_min = 2;
#endif
    if ((par == flash_pp::Par::PP && (e->ng < 2 || e->ng > 16)) || (par != flash_pp::Par::PP && (e->ng < tp_min || e->ng > tp_max))) {
        fprintf(stderr, "qflash: %s GPUs required (%d given)\n", par == flash_pp::Par::PP ? "2 to 16" : tp_max == 3 ? (tp_min == 1 ? "1 to 3" : "2 or 3") : (tp_min == 1 ? "1 to 4" : "2 to 4"), e->ng);
        delete e;
        return nullptr;
    }
    qe_diag::install_fatal_handler();  // a native backtrace on SIGSEGV & co. (issue #3), then Python's faulthandler
    {  // the first CUDA call: a clear message when CUDA cannot be used (an old process on the GPUs, a driver error)
        int nd = 0;
        const cudaError_t ce = cudaGetDeviceCount(&nd);
        if (ce != cudaSuccess) { qe_diag::explain_start_failure("cudaGetDeviceCount", ce); delete e; return nullptr; }
    }
    {  // one QEngine process per GPU (gpu_guard.h)
        const std::string busy = qe_gpu_guard::acquire(e->devs);
        if (!busy.empty()) { fprintf(stderr, "qflash: %s\n", busy.c_str()); delete e; return nullptr; }
    }
    // FLASH_KV=ram requires TP (pipeline stages do not stream host-RAM KV). On 4 cards without peer access under
    // FLASH_PAR=auto, qfn_w8 automatically selects TP4 with host-staged collectives (FLASH_AR_HOST_FAST) instead of
    // aborting, so ESXi / consumer / IOMMU / QE_P2P=0 rigs work out of the box.
    const bool kv_ram_tp4_auto = !forced && e->ng == kMaxTp && kv_ram_mode() && !driver_peer_all(e->devs);
    if (kv_ram_tp4_auto) {
        fprintf(stderr, "[qflash] %d cards with FLASH_KV=ram and no peer access: selecting TP%d with host-staged collectives "
                "(FLASH_AR_HOST_FAST)\n", e->ng, e->ng);
    }
    if (box) fputs(box_report(e->devs).c_str(), stderr);
    fputs(cuda_code_summary(e->devs).c_str(), stderr);
    {  // LAZY module loading (CUDA started by another library first, e.g. torch for --vision): load our kernels now
        double ps = 0;
        const int np = preload_kernels(e->devs, &ps);
        if (np >= 0 && np < 200)  // (a stripped library: only the exported kernels were found)
            fprintf(stderr, "[qflash] warning: CUDA module loading is LAZY and only %d engine kernels could be listed (a stripped "
                    "library?): the others load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n", np);
        if (np >= 0)
            fprintf(stderr, "[qflash] CUDA module loading is LAZY (CUDA was started before the engine, e.g. by the vision "
                    "encoder): %d engine kernels loaded on every card now (%.1f s), not at their first launch while serving "
                    "(FLASH_PRELOAD=0: off)\n", np, ps);
        else if (np == -2)
            fprintf(stderr, "[qflash] warning: CUDA module loading is LAZY and the engine's kernels could not be listed "
                    "(no symbol table): they load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n");
    }
    // Flash-Next: above the native 262,144 only as the YaRN opt-in with the KV pool in host RAM (FLASH_KV=ram): up to
    // 262,144 x the YaRN factor (FLASH_YARN, else context / 262,144), at most 4M
    if (MODEL_CTX > NATIVE_CTX && env_set("FLASH_YARN") && yarn_factor() > 0)  // [q35-ctx-1m] review L2
        fprintf(stderr, "qflash: FLASH_YARN=%g: YaRN on top of the native 1,048,576 positions (original context 1,048,576); "
                "none is needed up to 1M\n", yarn_factor());
    if (MODEL_CTX > NATIVE_CTX && max_t > MODEL_CTX) {  // [q35-ctx-1m] Qwen4: native up to 1M, KV in VRAM; no YaRN above it
        fprintf(stderr, "qflash: context %d > %d (the model's positions): context %d used\n", max_t, MODEL_CTX, MODEL_CTX);
        max_t = MODEL_CTX;
    }
    if (max_t > MODEL_CTX) {  // (Flash-Next only: the Qwen4 build is clamped just above)
        if (!kv_ram_mode()) {
            // (issue #89: with the room it saw: the smallest card's free VRAM and the fit's per-card estimate, tp_fixed_need)
            int dm = e->devs[0];
            const double fr = wait_free_vram(e->devs, 0.0, &dm);  // (need 0: no wait)
            const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            fprintf(stderr, "qflash: context %d > %d (YaRN) needs FLASH_KV=ram (the KV pool in host RAM): context %d used. "
                    "Smallest card GPU%d: %.1f GB free; with the KV in VRAM on %d card%s with %d sequence slots the %d-token "
                    "context needs about %.1f GB per card (dense weights, slot state, KV, buffers; experts can stay in host RAM); "
                    "the context fit (FLASH_CTX_FIT, on by default) lowers it further when that does not fit\n",
                    max_t, NATIVE_CTX, NATIVE_CTX, dm, fr / 1e9, n, n > 1 ? "s" : "", S, NATIVE_CTX,
                    flash_pp::tp_fixed_need(n, S, NATIVE_CTX) / 1e9);
            max_t = NATIVE_CTX;
        } else {
            max_t = std::min(max_t, 4 * 1024 * 1024);
            if (!env_set("FLASH_YARN")) set_yarn_factor((double)max_t / NATIVE_CTX);
            if (yarn_factor() > 0) max_t = std::min<long long>(max_t, (long long)(yarn_factor() * NATIVE_CTX));
            else fprintf(stderr, "qflash: context %d with FLASH_YARN off: positions above %d are outside the trained range\n", max_t, NATIVE_CTX);
        }
    }
    e->ctx = max_t > 0 ? max_t : NATIVE_CTX;
    e->kmax = env_int("FLASH_MTP_K", 3);
    // [small-vram] one card below 18 GiB (8 / 12 / 16 GB, flash_pp::small_vram_pick): the slot
    // count first (the most of 4 / 2 / 1 whose part without experts fits at min(context, 32K); KV in host RAM: without the
    // KV term), the context after it (the fit below plans that part with the calibrated tp_fixed_real). FLASH_MAX_SEQS
    // set: that slot count. FLASH_SMALL_VRAM=0: off (the 24 GB rules). (review L2) per engine: reset first
    g_small_card() = false;
    g_small_dfl() = false;
    g_slots_pick() = 0;
    g_small_short().store(0);  // ([q4-two-small-r2fix] review N5: no shortfall or abort left from an engine made before)
    g_small_abort().store(false);
    Worker::dt_meets_reset();  // ([q4-two-small-r3fix] review L3)
    std::vector<double> small_wts;  // [q4-two-small-r1fix] (review M2) the mixed pair's expert-group weights (empty: default)
    {
#ifdef QE_Q35
        const bool q4 = true;
#else
        const bool q4 = false;
#endif
        test_vram_log("[qflash] ", stderr);  // ([q4-two-small-r2fix] review L6: every card's size, ignored entries named)
        // ([q4-two-small-r1] two cards: the smaller card decides; its size, free memory and index. [q4-two-small-r1fix]
        // (review L6) the reduction is flash_pp::smaller_card)
        std::vector<double> tots;
        for (int i = 0; i < e->ng; i++) {
            cudaDeviceProp pr{};
            const bool okp = cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess;
            (void)cudaGetLastError();
            tots.push_back(vram_total_for_mode(okp ? (double)pr.totalGlobalMem : 0.0, i));
        }
        const int ism = flash_pp::smaller_card(tots);
        const double tot = tots[ism];
        const int dsm = e->devs[ism];
        e->small_retry = 0;
        double fr = 0;
        // (two cards: plain TP2, or auto, which the pick keeps on TP2 in small mode: PP2 has no Qwen4 decode path)
        const bool plain_tp = flash_pp::small_plain_tp(par, pptp);
        if (q4 && e->ng <= 2 && (e->ng == 1 || plain_tp) && flash_pp::small_card(e->ng, tot)) {
            int dm = e->devs[0];
            fr = wait_free_vram(e->devs, flash_pp::small_fixed(1, std::min<long long>(e->ctx, 32768), e->ng), &dm);
        }
        const flash_pp::SmallPick sp = flash_pp::small_vram_pick(q4, env_int("FLASH_SMALL_VRAM", 1) != 0, e->ng, kv_ram_mode(), tot, fr,
                                                                 e->ctx, env_set("FLASH_MAX_SEQS") ? env_int("FLASH_MAX_SEQS", 16) : 0,
                                                                 plain_tp);
        if (sp.on) {
            e->small = true;
            g_small_card() = true;
            g_small_dfl() = sp.dflash;
            g_slots_pick() = sp.slots;
            const int S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            // ([q4-two-small-r1fix] review L5: every card with its own size and free memory; the fit plans against the
            // smallest free value, which may be the bigger card's)
            std::string who;
            std::vector<double> frs;
            {
                int cur = 0;
                CUDA_CHECK(cudaGetDevice(&cur));
                for (int i = 0; i < e->ng; i++) {
                    size_t f = 0, t = 0;
                    CUDA_CHECK(cudaSetDevice(e->devs[i]));
                    CUDA_CHECK(cudaMemGetInfo(&f, &t));
                    frs.push_back((double)f);
                    char b[96];
                    snprintf(b, sizeof b, "%sGPU%d %.1f GiB (%.1f GiB free)", i ? ", " : "", e->devs[i], tots[i] / 1073741824.0, f / 1073741824.0);
                    who += b;
                }
                CUDA_CHECK(cudaSetDevice(cur));
            }
            if (e->ng == 2) {
                const int fi = frs[1] < frs[0] ? 1 : 0;
                char b[160];
                snprintf(b, sizeof b, "; the fit plans each card against GPU%d's free memory (the smaller)", e->devs[fi]);
                who = "two cards in TP2: " + who + b;
            }
            fprintf(stderr, "[qflash] small-VRAM mode: %s: routed experts in pinned host RAM, the hot "
                    "ones cached on the card (slower decode than a 24 GB card); %d sequence slot%s%s, %s, %s, expert cache decay %g / "
                    "%d copies per launch (FLASH_SMALL_VRAM=0: off)\n", who.c_str(), S,
                    S > 1 ? "s" : "", env_set("FLASH_MAX_SEQS") ? " (FLASH_MAX_SEQS)" : "",
                    kv_ram_mode() ? "KV in host RAM (FLASH_KV=ram), the context and the pool's VRAM keys fitted next" : "the context fitted next",
                    // ([q4-small-drafter] issue #121: on a 16 GB-class card the line names where FLASH_DFLASH=1 pays)
                    !env_int("FLASH_DFLASH", dfl_default()) ? (env_set("FLASH_DFLASH") ? "MTP drafts (FLASH_DFLASH=0)"
                                                               : flash_pp::small_dfl_code_hint(e->ng, fr)
                                                                   ? "MTP drafts (DFlash2 off: faster on prose here; FLASH_DFLASH=1 is faster on English code and math)"
                                                                   : "MTP drafts (DFlash2 off)")
                    : sp.dflash ? (env_set("FLASH_DFLASH") ? "DFlash2 drafter (FLASH_DFLASH=1)" : "DFlash2 drafter (FLASH_DFLASH=0: MTP)")
                    : "DFlash2 drafter on (FLASH_DFLASH=1)",
                    env_double("FLASH_EC_DECAY", 0.99), env_int("FLASH_EC_COPIES", 64));
            // [q4-two-small-r1fix] (review M2) a mixed pair without a user split: the expert groups by each card's room after
            // the part without experts (flash_pp::small_split; FLASH_SMALL_SPLIT=0: even)
            e->small_tots = tots;
            e->small_auto_split = e->ng == 2 && !(split_s && *split_s) && env_int("FLASH_SMALL_SPLIT", 1) != 0;
            if (e->small_auto_split) {
                const double fixed = flash_pp::small_need(S, std::min<long long>(e->ctx, 32768), 0, e->ng);
                small_wts = flash_pp::small_split(tots, frs, fixed);
                if (!small_wts.empty())
                    fprintf(stderr, "[qflash] small-VRAM mode, mixed pair: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d (room after the "
                            "%.1f GB part without experts: %.1f / %.1f GB; FLASH_SMALL_SPLIT=0: even, --split sets it)\n",
                            small_wts[0] * 100, e->devs[0], small_wts[1] * 100, e->devs[1], fixed / 1e9,
                            std::max(0.0, frs[0] - fixed) / 1e9, std::max(0.0, frs[1] - fixed) / 1e9);
            }
        } else if (env_set("FLASH_SMALL_VRAM") || test_vram_any()) {  // (review L4) the flags have no effect here: say why
            fprintf(stderr, "[qflash] small-VRAM mode off: %s; FLASH_SMALL_VRAM / FLASH_TEST_VRAM_GB have no effect\n", sp.why);
        }
        // [scale-wide] Qwen4 on 1 or 2 cards of >= 22 GiB (TP decode): 32 sequence slots on 2 cards (the routed experts stay
        // resident), 24 on 1 card ([scale-c1-24]: more state there costs expert groups; 32 with fp16 slot state, [scale-c1f16]). Above 16 decoding sequences one launch of up to
        // brows_max rows ([scale-m64]: 64, one draft per sequence; qe_step_batch). FLASH_MAX_SEQS sets the count.
        // [qfn-hiconc-def] Flash-Next on 3 cards: 32 slots too (TP or the auto pick; not pp / pptp / pp_prefill: not measured)
        const bool wide_tp = par != flash_pp::Par::PP && !pptp && (q4 || par != flash_pp::Par::PP_PREFILL);
        if (const int ws = sp.on ? 0 : flash_pp::wide_slots(q4, e->ng, tot / 1073741824.0, wide_tp, env_set("FLASH_MAX_SEQS"), env_set("QE_REPLICA_ID"), e->ctx, state16_env()); ws > 0) {
            g_slots_pick() = ws;
            fprintf(stderr, "[qflash] %d sequence slots (%d card%s; above 16 decoding sequences one batched launch of up to %d rows, "
                    "FLASH_BATCH_ROWS; FLASH_MAX_SEQS sets the count)\n", ws, e->ng, e->ng > 1 ? "s" : "", brows_max(ws));
        }
    }
    // QE_STEER / QE_STEER_DIR (steer.h): checked first, a refused vector stops the start
    try {
        e->steer = steer_load_env(H, LAYERS, model, &e->steer_def);
    } catch (std::exception& ex) {
        fprintf(stderr, "qflash: %s\n", ex.what());
        delete e;
        return nullptr;
    }
    if (e->steer.size() > 4096) { fprintf(stderr, "qflash: steering: more than 4096 vectors\n"); delete e; return nullptr; }
    static_assert(LAYERS <= 64, "steer_key: 6 bits per layer index");
    qe_set_steering_ex(e, -2, 1.f, -1, -1, -1);
    // expert groups per card: the split (one weight per GPU), else the default for the GPU count (3: 176,160,176)
    std::vector<double> wts = default_group_weights(e->ng);  // (one weight per GPU: 4 cards equal)
    if (!small_wts.empty()) wts = small_wts;  // [q4-two-small-r1fix] (review M2) a mixed pair in small mode
    bool user_split = false;
    if (split_s && *split_s) {
        std::vector<double> v;
        for (auto& x : split(split_s, ',')) v.push_back(std::stod(x));
        if ((int)v.size() == e->ng) { wts = v; user_split = true; }
        else fprintf(stderr, "qflash: split %s has %zu weights for %d GPUs: default split used\n", split_s, v.size(), e->ng);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    try {
        // the MTP block is opened as before the checkpoint loader (upstream opens both MTP files unconditionally):
        // FLASH_MTP_K=0 only turns the draft off while &e->mst still reaches every Worker::load and the pipeline
        // builders, so an unopened MTP would leave empty tensors for the loader threads. The override is
        // FLASH_-named: QE_MTP_FILE belongs to the QEngine 27B engine
        e->checkpoint.open(model, true, env_str("FLASH_MTP_FILE") ? env_str("FLASH_MTP_FILE") : "");
        if (!e->checkpoint.has_manifest) open_mtp_ft(e->mst, model);
    } catch (const std::exception& ex) {
        fprintf(stderr, "qflash: %s\n", ex.what());
        delete e;
        return nullptr;
    }
    if (const std::string bad = ckpt_dims_mismatch(e->st); !bad.empty()) {
        fprintf(stderr, "qflash: %s\n", bad.c_str());
        delete e;
        return nullptr;
    }
    ckpt_format_init(e->st, e->checkpoint.format);  // the group size (INT4 / INT6 / INT8 checkpoint) before anything is sized
    flash_pp::ckpt_nf4() = flash_pp::ckpt_nf4_of(e->st) || (ckpt_int6(e->st) && e->st.has("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"));  // [q35-nf4 L3] plan bytes (NF4 / kf tag on any layer, INT6)
    flash_pp::ckpt_grp_bytes() = (double)g_grp_bytes;  // one source (engine.h GRP_BYTES4 / GRP_BYTES6 / GRP_BYTES8)
#ifdef QE_Q35
    disk_tier_config() = DiskTierCfg{};  // [disk-tier-r3] (this engine's: no plan yet)
    disk_tier_config().model_dir = model;
#endif
    const SafeTensors& ngram_tensors = e->checkpoint.ngram_tensors();
    // the INT8 n-gram table (ngram_int8.safetensors, tools/convert_ngram_int8.py) is pinned instead of the BF16 one when
    // the model directory has it (51.8 instead of 102.4 GB of host memory; KL vs BF16 below the run-to-run noise,
    //); FLASH_NGRAM=bf16 keeps the BF16 table, FLASH_NGRAM=int8 requires the INT8 one, and
    // FLASH_NGRAM=q6 a 6-bit copy (tools/convert_ngram_lowbit.py; format_ngram.h)
    const char* ngv = env_str("FLASH_NGRAM");
    // (unset: the INT8 table when present, else a low-bit copy when that is the only one, else BF16)
    const int ngf = e->checkpoint.format == WeightFormat::Int8 ? NG_Q8 : ngram_fmt_env(ngv, [&](int f) {
        return ngram_tensors.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(f, 0));
    });
    CHECK(ngf >= 0, "FLASH_NGRAM=%s: use bf16, int8, q6, q5 or q4g32", ngv ? ngv : "");
    CHECK(ngram_tensors.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(ngf, 0)), "%s",
          ngram_missing_msg(ngv, ngf).c_str());
    const bool ng8 = ngf != NG_BF16;  // (a quantized table: byte rows)
    std::optional<checkpoint_detail::NgramSpan> ngram_span;
    if (e->checkpoint.has_manifest) ngram_span = checkpoint_detail::ngram_span(ngram_tensors, ng8);
    e->ht.ngfmt = ngf;
    e->ht.ngrb = ngram_row_bytes(ngf);
    {
        const TensorInfo& emb = e->st.get("model.language_model.embed_tokens.weight");
        if (emb.dtype != "BF16" || emb.shape != std::vector<long long>{VOCAB, H} || emb.nbytes != (size_t)VOCAB * H * 2) {
            fprintf(stderr, "qflash: model.language_model.embed_tokens.weight: expected BF16 [%d,%d], got %s\n",
                    VOCAB, H, (emb.dtype + " " + std::to_string(emb.nbytes) + " B").c_str());
            delete e;
            return nullptr;
        }
        e->ht.embed = (const bf16*)pin_host(emb.data, emb.nbytes);
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = ngram_tensors.get(pe + ngram_tensor(ngf, i));
            const std::string se = ngram_shape_err(ngf, t.dtype, t.shape, NGRAM_ROWS);
            CHECK(se.empty(), "%s: %s", (pe + ngram_tensor(ngf, i)).c_str(), se.c_str());
            if (ng8) e->ht.ngram8.push_back((const uint8_t*)t.data);
            else e->ht.ngram.push_back((const bf16*)t.data);
        }
        if (ng8) e->ht.ngram8_file(ngram_tensors);  // [disk-tier-r4] (the mapping's file and offsets, for the disk tier's row reads)
        memcpy(e->ht.mult, e->st.get(pe + "layer_multipliers").data, 24);
        memcpy(e->ht.vsz, e->st.get(pe + "ngram_heads_vocab_sizes").data, 8 * PLE_HEADS);
        memcpy(e->ht.voff, e->st.get(pe + "ngram_heads_offsets").data, 8 * PLE_HEADS);
    }
    fprintf(stderr, "[qflash %.0fs] tensors mapped, embed pinned\n", secs());
    {  // host-RAM plan (memory_budget.h): host-backed experts (estimate), then the n-gram table, then the archive + prefixes
        namespace hb = qe_hostbudget;
        hb::In& in = e->hb_in;
        in.tag = "[qflash] ";
        in.qfn = true;
        in.total = (double)qe_hostmem::total();
        in.avail = (double)qe_hostmem::available(true);
        {
            const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
            in.cg_limit = cg.limit;
            in.cg_anon = cg.anon;
        }
        in.margin_now = (double)qe_hostmem::margin();
        if (env_double("QE_HOST_RESERVE_GB", -1.0) >= 0) in.reserve = env_double("QE_HOST_RESERVE_GB", -1.0) * 1e9;
        in.base = std::max(0.0, env_double("QE_HOST_BASE_GB", 6.0)) * 1e9;
        in.fixed = (double)e->st.get("model.language_model.embed_tokens.weight").nbytes;
#ifdef QE_Q35
        // [q35-rev-m4] the two-stage head's pinned bf16 rows (one copy of the vocabulary rows per engine, ~1 GB)
        if (env_int("FLASH_HEAD4R", 16) > 0) in.fixed += (double)VOCAB * H * 2;
        // [q35-dfl-rev L3] the DFlash2 drafter's pinned codebooks and per-slot ring stores (every TP rank)
        // [q35-dfl-rev2 L5] only when it can load: the layout has no pipeline stages (dfl_load refuses those); given
        // back after the load when the drafter did not load (no file, soft failure, rank disagreement)
        if (env_int("FLASH_DFLASH", dfl_default()) && !pptp && par != flash_pp::Par::PP) {  // ([small-vram] off on a small card)
            e->hb_dfl = Worker::dfl_host_bytes(env_int("FLASH_DFLASH_STORE", 1) ? std::clamp(max_seqs_env(), 1, kMaxSlots) : 0,
                                               (int)e->devs.size());
            in.fixed += e->hb_dfl;
        }
#endif
        std::vector<int> ud;
        for (int d : e->devs) if (std::find(ud.begin(), ud.end(), d) == ud.end()) ud.push_back(d);
        std::vector<double> fr;
        int cur = 0;
        CUDA_CHECK(cudaGetDevice(&cur));
        for (int d : ud) {
            size_t f = 0, t = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &t));
            fr.push_back((double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));  // (the current device as before)
        in.cards = (int)ud.size();
        in.experts = hb::qfn_expert_host_est(in.cards, fr, (double)GRP_BYTES);  // [q35-int6-rev L1] the checkpoint's group size
#ifdef _WIN32
        {  // [win-pin-cap] WDDM: what the cards may map of host memory, together about the adapters' non-local budget (DXGI);
           // every portable buffer is mapped into each card, so per card 90 % of the smallest budget / cards
           // (QE_WIN_PIN_CAP_GB: per card, 0 = no cap)
            double bmin = 0;
            for (int d : ud) {
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) { cudaGetLastError(); continue; }
                const double b = qe_win_gpu_sysmem_budget(pr.luid);
                if (b > 0 && (bmin == 0 || b < bmin)) bmin = b;
            }
            const double user = env_set("QE_WIN_PIN_CAP_GB") ? std::max(0.0, env_double("QE_WIN_PIN_CAP_GB", 0.0)) * 1e9 : -1;
            in.pin_cap = user >= 0 ? user : 0.9 * bmin / std::max(1, in.cards);
            fprintf(stderr, "[qflash] WDDM: host memory the cards may map: %.1f GB per card (%s; non-local budget %.1f GB, %d cards)\n",
                    in.pin_cap / 1e9, user >= 0 ? "QE_WIN_PIN_CAP_GB" : "90 % of the budget / cards", bmin / 1e9, in.cards);
        }
#endif
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = ngram_tensors.get(pe + ngram_tensor(ngf, i));
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        in.ngram = (double)(hi - lo);
        in.ngram_user = env_set("FLASH_NGRAM_PIN") ? (env_int("FLASH_NGRAM_PIN", 1) ? 1 : 0) : -1;
        in.ngram_can_map = ng8 || env_int("FLASH_NGRAM_HMM", 0);  // (staged rows need a quantized table; BF16 only through HMM)
        in.arch_def = 48e9;
        in.pref_def = 8e9;
        if (env_set("FLASH_KV_ARCHIVE_GB")) in.arch_user = std::max(0.0, env_double("FLASH_KV_ARCHIVE_GB", 48.0)) * 1e9;
        if (env_set("FLASH_PREFIX_GB")) in.pref_user = std::max(0.0, env_double("FLASH_PREFIX_GB", 8.0)) * 1e9;
        in.arch_env = "FLASH_KV_ARCHIVE_GB";
        in.pref_env = "FLASH_PREFIX_GB";
        // [qwen4-replica] QE_REPLICA_SHARE=N (set by the router for each of its N workers): this engine plans 1/N of the
        // machine (the reserve and the shared n-gram table counted once) and 1/N of the DEFAULT archive / prefix budgets
        // (review M14: N full plans over-committed); a user's FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB is per replica (issue #72)
        if (const int share = env_int("QE_REPLICA_SHARE", 1); share > 1) {
            const double tot = hb::eff_total(in), res = in.reserve >= 0 ? in.reserve : hb::default_reserve(tot);
            const double shared = env_int("FLASH_NGRAM_FD", -1) >= 0 ? in.ngram : 0.0;
            in.reserve = res;
            in.total = res + shared + std::max(0.0, tot - res - shared) / share;
            in.avail = shared + std::max(0.0, hb::eff_avail(in) - shared) / share;  // (the cgroup's room folded in first)
            in.cg_limit = 0;
            in.arch_def /= share;
            in.pref_def /= share;
            fprintf(stderr, "[qflash] replica r%d of %d: host RAM plan over %.1f GB of %.1f GB (reserve%s once), default archive / "
                    "prefix budgets / %d (FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB: per replica)\n", env_int("QE_REPLICA_ID", 0), share,
                    in.total / 1e9, tot / 1e9, shared > 0 ? " and the shared n-gram table" : "", share);
        }
        set_kv_ram_plan(-1);  // (a second engine in the process starts from the request again, review L6)
        if (kv_ram_mode()) {  // the KV pool in host RAM, pinned at start (club-3090 #1966: it was not in the plan)
            const double w = (double)e->ctx, seats = (double)std::clamp(max_seqs_env(), 1, kMaxSlots);
            in.kv_tok = kv_ram_tok_bytes();
            in.kv_want = std::max(w, (double)kv_ram_tokens()) * kv_ram_tok_bytes();
            in.kv_seats = seats * w * kv_ram_tok_bytes();
            in.kv_one = w * kv_ram_tok_bytes();
        }
        double waited = 0;
        static std::vector<int> hb_devs;  // (busy(): a previous server alive on our cards, review N-L2)
        hb_devs = e->devs;
        e->hb = hb::plan_wait(in, [] { return (double)qe_hostmem::available(true); }, env_double("QE_RAM_WAIT_S", 20.0), &waited,
                              [] { return qe_gpu_others::big_holder(hb_devs.data(), (int)hb_devs.size()); });
        if (waited > 0)
            fprintf(stderr, "[qflash] host RAM plan: MemAvailable was short at start; waited %.0f s for it (QE_RAM_WAIT_S), now "
                    "%.1f GB\n", waited, in.avail / 1e9);
        e->ng_pinned = e->hb.ngram_pinned;
        if (in.kv_want > 0) set_kv_ram_plan((long long)(e->hb.kv / kv_ram_tok_bytes() + 0.5));
        for (auto& w : e->hb.warn) fprintf(stderr, "[qflash] host RAM plan: warning: %s\n", w.c_str());
        {
            const double arch_pin = env_int("FLASH_ARCHIVE_PINNED", 1) ? (e->hb.archive + e->hb.prefix) : 0.0;
            const double total_pin_est = in.fixed + in.experts + (e->hb.ngram_pinned ? in.ngram : 0.0) + e->hb.kv + arch_pin;
            check_memlock_limit((size_t)total_pin_est, "total pinned host tables (embed + experts + ngram + KV + archive)");
        }
#ifdef QE_Q35
        {  // [disk-tier-r0] expert tiers: the RAM tier the host can pin for the cold experts (tier_disk.h), before the load
            qe_disktier::In& t = e->dt_in;
            t.total = in.total;
            t.avail = in.avail;
            t.cg_limit = in.cg_limit;
            t.cg_anon = in.cg_anon;
            // [disk-tier-r01fix] (review L2) the reserve memory_budget.h used (the whole host's, also after the replica step)
            // and the base sized from the real host's total, not a replica's share
            if (env_set("QE_HOST_RESERVE_GB") || env_int("QE_REPLICA_SHARE", 1) > 1) t.reserve = in.reserve;
            if (env_set("QE_HOST_BASE_GB")) t.base = in.base;
            else if (env_int("QE_REPLICA_SHARE", 1) > 1) t.base = qe_disktier::scaled_base((double)qe_hostmem::total());
            t.pin_cap = in.pin_cap;
            t.fixed = in.fixed;
            t.pinned_other = e->hb.kv;  // (review M3: the FLASH_KV=ram pool pinned at start)
            t.ngram = in.ngram;
            t.ngram_pinned = e->hb.ngram_pinned;
            // [disk-tier-r45fix] (review M2) the disk tier's n-gram row cache (table not pinned), before the RAM tier is sized
            if (env_int("FLASH_NGRAM_ROWCACHE", 1) != 0)
                t.ngram_rowcache = qe_disktier::ngram_rowcache_bytes((size_t)std::max(0, env_int("FLASH_NGRAM_ROWCACHE_MB", 512)) << 20, e->ht.ngrb);
            t.unit = (double)NGRP * (double)GRP_BYTES;
            // (review L1) the MTP block's experts stay on the device and push as many trunk experts to the host
            const bool mtp_e = e->mst.has("mtp.layers.0.mlp.experts.gate_up_proj.weight_packed");
            t.cold = std::min(40.0 * NE * t.unit, in.experts + (mtp_e ? (double)NE * t.unit : 0.0));
            // the floor (review M1): tier_disk.h floor_experts, rows = every slot's verify rows (MTP k = 2: 3 rows)
            t.floor = (double)qe_disktier::floor_experts(NE, TOPK, 3LL * std::clamp(max_seqs_env(), 1, kMaxSlots)) * t.unit;
            if (env_set("FLASH_DISK_RAM_GB")) t.ram_cap = std::max(0.0, env_double("FLASH_DISK_RAM_GB", 0.0)) * 1e9;
            const qe_disktier::Out o = qe_disktier::plan(t);
            fprintf(stderr, "[qflash] expert tiers (plan before the load): ~%lld routed experts host-backed (estimate, 40 trunk layers%s); "
                    "%s -> %lld in RAM, %lld on disk\n", o.n_cold, mtp_e ? " + the MTP block's VRAM" : "", qe_disktier::probe(t, o).c_str(),
                    o.n_ram, o.n_disk);
            qe_disktier::In tu = t;  // ([disk-tier-r3] the engine sizes its RAM tier from this plan, the cold experts unbounded:
            tu.cold = 1e15;          // the real count is known only after the expert budget)
            disk_tier_config().plan_tier = qe_disktier::plan(tu).tier;
            disk_tier_config().plan_floor = t.floor;
        }
#endif
    }
    // n-gram table pinned + mapped (device-side gather in the speculative step; host gathers of prompt rows read the
    // pinned copy too: the file pages may be evicted): copied in the background while the workers load the weights.
    // Not pinned (host-RAM plan or FLASH_NGRAM_PIN=0): read from the file mapping, rows staged by a host thread
    std::vector<const char*> ng_host(128);
    // NUMA (several nodes): the n-gram table interleaved over the GPUs' nodes, cold experts on each GPU's node
    std::vector<int> ng_nodes;
    if (numa_nodes() > 1) {
        std::string nl;
        for (int d : e->devs) {
            const int nd = gpu_numa_node(d);
            nl += (nl.empty() ? "" : ", ") + std::string("GPU") + std::to_string(d) + " node " + std::to_string(nd);
            if (nd >= 0 && std::find(ng_nodes.begin(), ng_nodes.end(), nd) == ng_nodes.end()) ng_nodes.push_back(nd);
        }
        if (ng_nodes.empty()) ng_nodes = {-1};  // no GPU's node known: numa_place interleaves over all nodes
        fprintf(stderr, "[qflash] NUMA: %s; cold experts on each GPU's node, n-gram table %s\n", nl.c_str(),
                ng_nodes[0] < 0 ? "interleaved over all nodes (GPU nodes unknown)"
                : ng_nodes.size() > 1 ? "interleaved over the GPUs' nodes" : "on the GPUs' node");
    }
    double ng_secs = 0;
    size_t ng_bytes = 0;
    std::promise<void> ng_prom;
    std::shared_future<void> ng_done = ng_prom.get_future().share();
    auto ng_th = std::async(std::launch::async, [&] {
        try {
        const double a = secs();
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        auto tens = [&](int i) -> const TensorInfo& {
            const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
            return ngram_tensors.get(pe + ngram_tensor(ngf, i));
        };
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = tens(i);
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        size_t foff = 0;
        std::string fpath;
        if (ngram_span) { foff = ngram_span->offset; fpath = ngram_span->file; }
        else fpath = ngram_tensors.file_of((const void*)lo, &foff);  // (manifest-less route: the released loader's scan)
        // FLASH_NGRAM_PIN=0: the table stays in the file mapping (pageable, read from the page cache / disk on demand):
        // the GPU gathers read it through HMM (pageable memory access, open kernel modules), no host RAM is pinned
        // (the plan decided on the machine's size; at pinning time the host must really have the room, next to the larger of
        // the margin and the experts still to pin: else the mapped mode, instead of the OOM killer or the pins' guard stopping
        // a load that can run)
        bool pinned = e->ng_pinned;
        // [qwen4-replica] FLASH_NGRAM_FD=<fd> (set by the replica router): the pinned table is the router's memfd, one copy
        // for every replica process; it needs no new host RAM here
        int ng_fd = (ng8 && !fpath.empty()) ? env_int("FLASH_NGRAM_FD", -1) : -1;
        if (ng_fd >= 0 && !pinned) {  // (the host plan chose the page cache: the replicas read the same file pages anyway)
            fprintf(stderr, "[qflash] FLASH_NGRAM_FD: the host RAM plan keeps the n-gram table in the page cache; not shared\n");
            ng_fd = -1;
        }
        const bool shm_have = ng_fd >= 0;
        // (FLASH_KV=ram: + the pool's floor, one window; it is pinned after the table, and shrinks before the table goes)
        const size_t ng_next = std::max<size_t>(qe_hostmem::margin(), (size_t)e->hb_in.experts) + (size_t)std::max(0.0, e->hb_in.kv_one);
        if (pinned && !shm_have && qe_hostmem::available(true) < (hi - lo) + ng_next + ((size_t)2 << 30) && e->hb_in.ngram_can_map) {
            fprintf(stderr, "[qflash] host RAM: MemAvailable %.1f GB at pinning time is short for the %.1f GB n-gram table "
                    "(+ %.1f GB for the experts or the margin, and a KV pool in RAM of one window): read from the page cache instead\n", qe_hostmem::available() / 1e9,
                    (hi - lo) / 1e9, ng_next / 1e9);
            pinned = false;
            e->ng_pinned = false;
        }
        if (!pinned) {
            // (the staged rows need no HMM: only FLASH_NGRAM_HMM=1, where the GPU reads the mapping itself)
            int pma = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, e->devs[0]));
            CHECK(pma || !env_int("FLASH_NGRAM_HMM", 0),
                  "FLASH_NGRAM_HMM=1 needs GPU access to pageable host memory (HMM, NVIDIA open kernel modules)");
            // row reads are random: no read-around on faults (with part of the file cached the kernel keeps
            // read-around on and each 162-byte row miss reads 128 KB: 48 GB read in a 4-minute run)
            if (env_int("FLASH_NGRAM_RANDOM", 1))
                madvise((void*)(lo & ~(uintptr_t)4095), hi - (lo & ~(uintptr_t)4095), MADV_RANDOM);
        }
        if (!pinned) ng_fd = -1;
        char* pin = (pinned && ng_fd >= 0) ? pin_host_memfd(ng_fd, fpath, foff, hi - lo) : nullptr;
        const bool ng_shared = pin != nullptr;
        if (!pin)
            pin = !pinned ? (char*)lo
                  : fpath.empty() ? pin_host((const void*)lo, hi - lo, 32, true, ng_nodes)
                                  : pin_host_file(fpath, foff, hi - lo, (const void*)lo, 32, ng_nodes);
        e->ng_map.assign(128, nullptr);
        for (int i = 0; i < 128; i++) e->ng_map[i] = (const char*)tens(i).data;  // (the file mapping: stage 5's page-cache path)
        if (pinned && ng8 && !ng_shared) {  // (a shared table is never given back: the other replicas read it)
            e->ng_pin = pin;
            e->ng_pin_bytes = hi - lo;
        }
        for (int i = 0; i < 128; i++) {
            const char* h = pin + ((uintptr_t)tens(i).data - lo);
            void* dp = (void*)h;
            if (pinned) CUDA_CHECK(cudaHostGetDevicePointer(&dp, (void*)h, 0));
            if (ng8) e->ngd.q8[i] = (const uint8_t*)dp;
            else e->ngd.shard[i] = (const bf16*)dp;
            ng_host[i] = h;
        }
        e->ngd.is8 = ng8;
        e->ngd.fmt = ngf;
        ng_bytes = hi - lo;
        ng_secs = secs() - a;
        ng_prom.set_value();
        } catch (...) { ng_prom.set_exception(std::current_exception()); throw; }
    });
    struct StartGuard {
        FE* e; std::shared_future<void> ng_done; bool ok = false;
        ~StartGuard() {
            if (ok) return;
            e->quit.store(true);
            e->bump_go();  // wakes the sleeping rank workers (they see quit before they take a job)
            for (auto& t : e->pool) if (t.joinable()) t.join();
            if (e->mon.joinable()) e->mon.join();
            ng_done.wait();
            for (Worker* w : e->W) if (w) w->ngram_stop();
            if (e->pph)
                for (Worker* w : e->pph->S) if (w) w->ngram_stop();
            delete e;
        }
    } ng_guard{e, ng_done};
    // (4 cards: for TP4 asked for, and for auto where the driver reports peer access: the pick reads the data check. Without
    // that, forced mode B on 4 and mode B on more cards: the stages make their own 1-card comms; PP x TP: the groups theirs)
    const bool comm_built = flash_pp::comm_wanted(e->ng, kv_ram_tp4_auto ? flash_pp::Par::TP : par, pptp,
                                                  e->ng == 4 && !forced && driver_peer_all(e->devs));
    // (FLASH_TEST_TP4_WINDOW=err|stall, test only: the same on fewer cards, with a CUDA error or a stall in the window)
    const char* t4w = env_str("FLASH_TEST_TP4_WINDOW");
    // the new data check on 4 cards must not stop a box that runs in pp: a CUDA error here restarts in pp, and so does a stall,
    // after the engine's job timeout (FLASH_RUN_TIMEOUT_S; 0 turns that off). KV in RAM has no pp to go to.
    const bool p4window = comm_built && !forced && !kv_ram_mode() && (e->ng == 4 || t4w);
    std::shared_ptr<std::atomic<bool>> p4done = std::make_shared<std::atomic<bool>>(false);
    if (p4window) {
        qe_set_load_oom_fallback(restart_in_pp, true);
        const double tmo = env_double("FLASH_RUN_TIMEOUT_S", 120.0);
        if (tmo > 0)
            std::thread([p4done, tmo, t4w] {
                const double lim = t4w && !strcmp(t4w, "stall") ? 5.0 : tmo;
                for (double t = 0; t < lim && !p4done->load(); t += 0.25) std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (p4done->load()) return;
                fprintf(stderr, "[qflash] FLASH_PAR=auto: the peer access check did not finish in %.0f s\n", lim);
                restart_in_pp();
            }).detach();
    }
    if (comm_built) {
        e->comm = comm_create(e->ng, ARU_MAX * H, H);
        if (!comm_enable_p2p(e->comm, e->devs.data())) rollback_partial_p2p(e->devs);
        e->comm.dcal_want = true;  // decode collectives: timed on real decode steps at the end of qe_create (decode_calibrate)
        e->comm.pp_stages = par == flash_pp::Par::PP;  // (log text; auto picks below and says so there)
        if (p4window && t4w && !strcmp(t4w, "err")) CUDA_CHECK(cudaErrorUnknown);
        if (p4window && t4w && !strcmp(t4w, "stall")) for (;;) sleep(1);
        comm_select_path(e->comm, e->devs.data(), "FLASH_COMM", true);  // probe + prefill transfer path (before the workers)
    }
    if (p4window) {
        p4done->store(true);
        qe_set_load_oom_fallback(nullptr);
    }
    {  // the host -> card link (expert staging): sizes the prefill batches on slow links (engine.h probe_host_link)
        const double g = probe_host_link(e->devs);
        set_host_link_gbps(g);
        fprintf(stderr, "[flash] host -> card link: %.1f GB/s (slowest card%s)\n", g, env_int("FLASH_TEST_LINK_HOST", 0) ? ", emulated" : "");
    }
    // per-card calibration (heterogeneous cards: the pipeline split and the pick; FLASH_TEST_SLOW_CARD slows a card first)
    std::string cal_line;
    if (env_int("FLASH_CARD_CAL", 1)) {
        cal_line = pp_calibrate(e->devs);
        fprintf(stderr, "[qflash] cards: %s\n", cal_line.c_str());
    }
    {  // FLASH_PAR=auto: TP or mode B for this run (exchange_pp_plan.h pick_par: probes + per-request cost model at c = 4 and 8)
        flash_pp::PickIn in;
        in.cards = pp_cards();
        in.n = e->ng;
        // (without peer access every TP exchange goes through pinned host memory, whatever comm.xfer says: QE_P2P=0
        // or no P2P leaves xfer at its P2P default)
        in.tp_path = e->ng <= kMaxTp ? (e->comm.p2p ? e->comm.xfer : 2) : 0;
        bool p2p = e->ng <= kMaxTp && e->comm.p2p;
        for (int a = 0; a < e->ng && p2p; a++)
            for (int b = 0; b < e->ng; b++) {
                int ok = 0;
                if (a != b && (cudaDeviceCanAccessPeer(&ok, e->devs[a], e->devs[b]) != cudaSuccess || !ok)) p2p = false;
            }
        (void)cudaGetLastError();
        // (no card-wide comm in this run, forced mode B on 4+ cards: what the driver says, not "no"; #12)
        if (!comm_built && !pptp) p2p = driver_peer_all(e->devs);
        in.p2p = p2p;
        in.h2d = host_link_gbps() > 0 ? host_link_gbps() * 1e9 : 24.8e9;
        double vram = 1e30;
        for (int i = 0; i < e->ng; i++) {  // ([q4-two-small-r1fix] review N1: FLASH_TEST_VRAM_GB as in the small-mode rule)
            cudaDeviceProp pr;
            if (cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess) vram = std::min(vram, vram_total_for_mode((double)pr.totalGlobalMem, i));
        }
        (void)cudaGetLastError();
        in.vram = vram < 1e30 ? vram : 24e9;
        in.tp_x_ms_tok = env_double("FLASH_PAR_TP_XMS", -1.0);
        in.tp_x_ms_step = env_double("FLASH_PAR_TP_XSTEP", -1.0);
        in.P = env_ll("FLASH_PAR_AUTO_P", 8192);
        in.D = env_int("FLASH_PAR_AUTO_D", 512);
        in.margin = env_double("FLASH_PAR_MARGIN", 0.10);
        in.rounds = std::max(1, env_int("FLASH_PPB_ROUNDS", 4));
        in.persist = env_int("FLASH_PPB_PERSIST", 1) != 0;
        {  // the mix's concurrencies: 1, 4, 8 capped at the sequences this server runs at once (FLASH_PAR_AUTO_C=a,b,..)
            std::vector<int> cs;
            if (const char* v = env_str("FLASH_PAR_AUTO_C"))
                for (const char* q = v; *q;) { const int c = atoi(q); if (c > 0) cs.push_back(c); while (*q && *q != ',') q++; if (*q) q++; }
            if (cs.empty()) cs = {1, 4, 8};
            const int ms = std::clamp(max_seqs_env(), 1, kMaxSlots);  // (the slots: Worker::num_slots, created later, at most kMaxSlots)
            for (int& c : cs) c = std::min(c, ms);
            std::sort(cs.begin(), cs.end());
            cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
            in.cs = cs;
        }
        if (!forced && e->ng == kMaxTp) {
            in.verified = !comm_built || e->comm.p2p_verified;  // (no comm: no peer access, pick_par says that first)
            if (!kv_ram_mode() && comm_built) {  // (the requested context: the fit below would shrink it, mode B keeps it)
                const double need = flash_pp::tp_fixed_need(e->ng, std::clamp(max_seqs_env(), 1, kMaxSlots), e->ctx);
                int dm = 0;
                in.tp_fits = need <= wait_free_vram(e->devs, need, &dm);
            }
        }
        const flash_pp::PickOut po = flash_pp::pick_par(in);
        // ([q4-d3off-kvgrow] FLASH_PAR_FALLBACK=d3off: the first start ended with D3 off and its VRAM idle, restart_self)
        const char* fb = env_str("FLASH_PAR_FALLBACK");
        const bool fb_d3 = fb && !strcmp(fb, "d3off");
        std::string why = fb_d3 ? "D3 ended off at the first start with its VRAM idle: restarted in plain TP2, the KV pool takes that memory"
                          : fb && !strcmp(fb, "stages") ? "the prefill stages of FLASH_PAR=pp_prefill did not fit next to the TP ranks: restarted in tp"
                          : fb && *fb ? "auto: tp could not start on these cards, restarted in pp"
                          : forced && user_par && !pptp && par != par_req ? std::string("FLASH_PAR=") + flash_pp::par_name(par_req) + " not possible here"
                          : forced && user_par ? std::string("forced by FLASH_PAR=") + (pptp ? "pptp" : flash_pp::par_name(par))
                          // ([q4-two-small-r1fix] review L2: a mode the 2-card defaults set (D3 off by the card size, INT6, long
                          // context) is not the user's FLASH_PAR; the reason follows from par_note)
                          : forced ? std::string("auto")
                          : "auto: " + po.why;
        if (!forced) {
            par = po.par;
            // (more than 3 cards: no fallback to TP without peer access, review pp M1. KV in RAM refused the start above unless
            // the driver reported peer access; steering vectors are dropped below, as with FLASH_PAR=pp)
            if (par == flash_pp::Par::PP && kv_ram_mode()) {
                par = flash_pp::Par::TP;
                why = (e->ng > 3 && !(in.p2p && in.verified))
                          ? "auto: FLASH_KV=ram on 4 cards without P2P -> TP4 host-staged collectives"
                          : "auto: FLASH_KV=ram needs TP";
            }
            if (par == flash_pp::Par::PP && !e->steer.empty() && e->ng <= 3) { par = flash_pp::Par::TP; why = "auto: steering vectors need TP"; }
            if (flash_pp::small_par_override(par, e->small) != par) { par = flash_pp::Par::TP; why = "auto: two small cards run TP2 in small-VRAM mode"; }  // [q4-two-small-r1]
            if (par == flash_pp::Par::TP && e->ng > kMaxTp) {
                fprintf(stderr, "qflash: TP runs on 2 to 4 GPUs (%d given)\n", e->ng);
                return nullptr;  // (the start guard stops the threads and releases the engine)
            }
            // (test only: the same on fewer cards, with one of the test hooks of these stops)
            const bool t_arm = !kv_ram_mode() && par == flash_pp::Par::TP && (env_int("FLASH_TEST_TP_LOAD_OOM", 0) || env_int("FLASH_TEST_TP_RAM_STOP", 0) || env_int("FLASH_TEST_TP_CTX_STOP", 0));
            if (flash_pp::restart_armed(e->ng, forced, kv_ram_mode(), par) || t_arm) qe_set_load_oom_fallback(restart_in_pp);
            // (FLASH_TEST_PICK_PP=1, test only: the next lines on fewer cards; the pick lands on pp after the comm was built)
            const bool t_pp = env_int("FLASH_TEST_PICK_PP", 0) != 0;
            if (t_pp) par = flash_pp::Par::PP;
            // (mode B on 4 cards after all: as on a box that never opened them. The stages have their own comms, so this one's
            // peer buffers leave the VRAM, and peer access closes: the stages open their neighbours and check them)
            if (par == flash_pp::Par::PP && (e->ng > 3 || t_pp) && comm_built) {
                comm_free_p2p(e->comm, e->devs.data());
                for (int a : e->devs) {
                    (void)cudaSetDevice(a);
                    for (int b : e->devs)
                        if (a != b) (void)cudaDeviceDisablePeerAccess(b);
                }
                (void)cudaGetLastError();
                (void)cudaSetDevice(e->devs[0]);
                fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
            }
        }
        if (!par_note.empty()) why += "; " + par_note;
        if (po.uneven && !forced && !cal_line.empty())  // (review pp M2: a pick decided by the calibration shows its numbers)
            fprintf(stderr, "[qflash] the cards count as uneven for the mode pick: %s\n", cal_line.c_str());
        char est[640] = "";
        if (!po.tp_req.empty()) {
            int k = snprintf(est, sizeof est, "; model per request (%lldK-token prompt, %d-token reply): prefill TP %.2f s / B %.2f s", in.P / 1024,
                             in.D, po.tp_pf_s, po.pp_pf_s);
            for (size_t i = 0; i < in.cs.size() && k > 0 && k < (int)sizeof est; i++)
                k += snprintf(est + k, sizeof est - k, ", c=%d TP %.2f s (%.0f tok/s) / B %.2f s (%.0f tok/s)", in.cs[i], po.tp_req[i], po.tp_agg[i],
                              po.pp_req[i], po.pp_agg[i]);
        }
        static const char* const kPath[3] = {"P2P", "copy engine", "host-staged"};
        // (what is known here. The prefill path: comm.xfer. Decode's: timed at the end of qe_create, printed there as well)
        std::string paths;
        const bool stages = par == flash_pp::Par::PP;
        if (pptp) paths = "TP exchanges per group";
        else if (!comm_built) paths = "TP exchanges not probed in this mode, decode collectives none across cards";
        else {
            paths = std::string(stages ? "TP prefill exchanges (not used in this mode) would be " : "TP prefill exchanges ") + kPath[std::clamp(in.tp_path, 0, 2)] + ", decode collectives ";
            paths += stages ? "none across cards" : !e->comm.p2p ? "pinned host memory" : e->comm.dcal ? "timed at the end of the start-up"
                     : e->comm.dxfer == kXferHost ? "pinned host memory" : "P2P SM stores";
        }
        char xm[80] = "";  // (the TP exchange model's inputs: from the probed path, so none without a probe)
        // (decode timed at the end of the start-up: no model figure here, the measured line comes then; issue #22)
        const bool dtimed = !pptp && comm_built && !stages && e->comm.p2p && e->comm.dcal;
        if ((comm_built || pptp) && !dtimed) snprintf(xm, sizeof xm, " (model: +%.3f ms/token, +%.1f ms/step)", po.x_ms_tok, po.x_ms_step);
        fprintf(stderr, "[qflash] parallel mode: %s (%s); probe: %d cards, peer access %s, %s%s, "
                "host link %.1f GB/s%s\n", flash_pp::par_name(par), why.c_str(), e->ng,
                pptp ? "per group" : !in.p2p ? "no" : !comm_built ? "yes (driver; the stage hops check their pairs)" : !in.verified ? "yes (not verified)" : "yes",  // (PP x TP: no card-wide probe, the stage lines below say)
                paths.c_str(), xm, in.h2d / 1e9, est);
        if (par == flash_pp::Par::PP && !forced && comm_built)  // (auto: the [comm] lines above were printed before this pick)
            fprintf(stderr, "[comm] the prefill transfers above are the TP path: the pipeline stages have no per-layer exchanges\n");
        for (char& ch : why) if (ch == '"' || ch == '\\' || (unsigned char)ch < 0x20) ch = '\'';  // (JSON below: review server F9)
        char js[1400];
        snprintf(js, sizeof js, "{\"mode\": \"%s\", \"forced\": %s, \"why\": \"%s\", \"cards\": %d, \"peer_access\": %s, \"tp_exchange_path\": \"%s\", "
                 "\"host_link_gbps\": %.1f, \"model\": {\"prompt\": %lld, \"reply\": %d, \"tp_prefill_s\": %.3f, \"pp_prefill_s\": %.3f}}",
                 flash_pp::par_name(par), forced ? "true" : "false", why.c_str(), e->ng, in.p2p ? "true" : "false",
                 !comm_built && !pptp ? "not probed" : kPath[std::clamp(in.tp_path, 0, 2)],
                 in.h2d / 1e9, in.P, in.D, po.tp_pf_s, po.pp_pf_s);
        e->par_json = js;
        if (!cal_line.empty()) {  // (the per-card speeds; the split is added when the stages exist)
            std::string q = cal_line;
            for (char& ch : q) if (ch == '"') ch = '\'';
            e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"cards\": \"" + q + "\", \"uneven\": " +
                          (po.uneven ? "true" : "false") + "}";
        }
        if (par == flash_pp::Par::PP && !e->steer.empty()) {
            fprintf(stderr, "qflash: FLASH_PAR=pp: steering vectors are not supported by the pipeline stages: not loaded (requests "
                    "asking for steering are refused)\n");
            for (auto& x : e->steer) steer_drop(x.file, "FLASH_PAR=pp: steering vectors are not supported by the pipeline stages");
            e->steer.clear();
            e->steer_def = -1;
            e->steer_json = steer_info_json(e->steer, e->steer_def);
            qe_set_steering_ex(e, -1, 1.f, -1, -1, -1);
        }
        // (variables, not setenv: the n-gram thread is running, issue #11)
        if (par == flash_pp::Par::PP && env_set("QE_P2P") && !env_int("QE_P2P", 1))
            pp_set_no_p2p();  // (QE_P2P=0: the stages' hop through pinned host memory too)
        if (par == flash_pp::Par::PP)  // (the micro-batch planner's host link)
            pp_set_h2d_probe(in.h2d / 1e9);
        if (par == flash_pp::Par::PP && !env_int("FLASH_PP_LOOKUP", 0) && env_int("FLASH_LOOKUP", 1) && !g_lookup_off.load()) {
            g_lookup_off.store(true);  // (device lookup drafts: not on the stages)
            fprintf(stderr, "[qflash] FLASH_PAR=pp: lookup drafts off (not supported by the pipeline stages)\n");
        }
    }
    if (!user_split && small_wts.empty() && e->ng >= 2 && e->ng <= kMaxTp && par != flash_pp::Par::PP && pcie_bal_on()) {
        const auto bw_conc = probe_host_links_concurrent(e->devs);
        wts = pcie_balanced_weights(e->devs, bw_conc, e->ctx, e->checkpoint.format);
    }
    if (e->ng <= kMaxTp && par != flash_pp::Par::PP) e->plans = make_plan(e->ng, wts);
    std::vector<int> draft_ids;
    if (FILE* f = fopen((model + "/token_rank.bin").c_str(), "rb")) {
        draft_ids.resize(65536);
        draft_ids.resize(fread(draft_ids.data(), 4, 65536, f));
        fclose(f);
    }
    std::vector<std::vector<int>> cold;
    const std::string cf = env_str("FLASH_COLD") ? env_str("FLASH_COLD") : model + "/cold_experts.json";
    if (FILE* f = fopen(cf.c_str(), "r")) {
        std::string js;
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, n);
        fclose(f);
        Json j = Json::parse(js);
        for (auto& l : j["layers"].arr) {
            std::vector<int> v;
            for (auto& x : l.arr) v.push_back((int)x.i());
            cold.push_back(v);
        }
    }
    std::vector<float> prior;  // expert-cache seed: per-token routing probabilities [48][512] (tools/flash_expert_prior.py)
    {
        const std::string pf = env_str("FLASH_EC_PRIOR") ? env_str("FLASH_EC_PRIOR") : model + "/expert_prior.bin";
        if (FILE* f = fopen(pf.c_str(), "rb")) {
            prior.resize((size_t)LAYERS * NE);
            // [q35-rev-l3] the file must hold exactly LAYERS x NE floats (another model's prior: refused, with a note)
            if (fread(prior.data(), 4, prior.size(), f) != prior.size() || fgetc(f) != EOF) {
                fprintf(stderr, "[flash] %s: not %d x %d floats (another model's file?): no expert prior\n", pf.c_str(), LAYERS, NE);
                prior.clear();
            }
            fclose(f);
        }
    }
    {  // the archive's and pinned prefixes' host registrations after load: charged to the expert budget (issue #3)
        const double agb = e->arch_gb(), pgb = e->pref_gb();  // (host-RAM plan; the defaults: 48 + 8)
        double plan = agb > 0 && env_int("FLASH_ARCHIVE_PINNED", 1) ? (agb + std::max(0.0, pgb)) * 1e9 : 0.0;
        // at most what the host can pin now (MemAvailable above the host margin)
        plan = std::min(plan, std::max(0.0, (double)qe_hostmem::available(true) - (double)qe_hostmem::margin()));
        flash::set_host_reg_plan(plan);
#ifdef _WIN32
        if (plan > 0 && archive_early()) {  // [win-arch-early] the archive pinned before the load (sized by the plan before
                                            // the load; what the plan after it does not keep is given back there)
            const double t0 = secs();
            const size_t got = e->hpool.preload((size_t)plan, (size_t)std::max(16, env_int("FLASH_ARCHIVE_SLAB_MB", 128)) << 20);
            fprintf(stderr, "[qflash] archive pool (early, FLASH_ARCHIVE_EARLY): %.1f of %.1f GB pinned before the load (%.1f s)\n",
                    got / 1e9, plan / 1e9, secs() - t0);
        }
#endif
    }
    // the context the cards hold (TP, KV in VRAM): the fixed part per card (dense weights, recurrent state of the slots,
    // the KV pool for the context, buffers; experts can all be host-backed) grows with the context, so a card that is
    // too small for the requested one gets the largest that fits instead of a load abort; below the smallest: a clear
    // refusal (flash_pp::tp_fixed_need). FLASH_CTX_FIT=0: off (the request as given)
    // (mode A too: its TP ranks hold the same fixed part; mode B's stages are planned by exchange_pp_plan.h)
    bool ctx_fit = env_int("FLASH_CTX_FIT", 1) != 0;
#ifdef QE_Q35
    // [q4-i59] FLASH_CTX_FIT=0 keeps the request only when its part without experts fits (tp_fixed_real, Qwen4-calibrated):
    // else that load would end in an out-of-memory exit, so the fit runs anyway (less VRAM degrades, never crashes).
    // (QFN: its fit tp_fixed_need is that estimate already, so FLASH_CTX_FIT=0 stays a plain off-switch there)
    if (!ctx_fit && par != flash_pp::Par::PP && !kv_ram_mode()) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        const double real = flash_pp::tp_fixed_real(n, S, e->ctx);
        int dm = e->devs[0];
        const double fr = wait_free_vram(e->devs, real, &dm);
        if (real > fr) {
            fprintf(stderr, "[qflash] FLASH_CTX_FIT=0 ignored: the whole %d-token context needs about %.1f GB per card even with every "
                    "expert group in host RAM (KV, slot state, dense weights), GPU%d has %.1f GB free: the context is fitted instead "
                    "(next line)\n", e->ctx, real / 1e9, dm, fr / 1e9);
            ctx_fit = true;
        }
    }
#endif
    // ([small-fix] KV in host RAM on a small card: fitted too; the device K / V arrays of one context are its VRAM part as
    // in VRAM mode, plus the pool's indexer keys past it, flash_pp::small_need; the pool is capped to what fits, below)
    // ([q4-two-small-r1fix] review L1: two small cards too; the pool's VRAM keys are charged whole per card, an upper bound,
    // small_need. Before, two small cards with KV in RAM skipped the fit and loaded the requested context with every slot)
    const bool small_kvr = e->small && kv_ram_mode();
    flash::slot_lazy_flag().store(false);  // ([dyn-slots-r3fix] review L2: set only by the fit below; pp / pptp / KV in RAM: never)
    if (small_kvr) {
        const long long asked = std::max<long long>(e->ctx, kv_ram_tokens()), plan = kv_ram_plan();
        e->small_pool = plan >= 0 ? std::max<long long>(e->ctx, std::min(asked, plan)) : asked;
    }
    if (par != flash_pp::Par::PP && (!kv_ram_mode() || small_kvr) && ctx_fit) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        // [dyn-slots-r3] lazy slot memory: slots 2..S get their state block only on first use, from resident expert chunks, and
        // the fit charges one slot's block. Only where that buys context (the fit with every block falls short of what one block
        // allows: small cards): elsewhere every block is allocated at load as before, since lent blocks are expert-cache slots
        // that adapt, and the same bytes as static resident groups decode slower (12 GB, 16 slots: 2nd / 3rd request 163 / 155
        // vs 179 / 175 tok/s). FLASH_SLOT_LAZY=0: never, 2: always (where VMM allows)
        // ([dyn-slots-r3fix] review L2: the pipeline modes never go lazy, pptp included: it runs as pp from the parse on, and the
        // workers check their stage count too)
        const bool lazy_ok = flash::slot_lazy_planned(e->devs, par == flash_pp::Par::PP || pptp, S);
#ifdef _WIN32
        // ([dyn-slots-r3fix] Windows: lazy needs host-NUMA VMM chunks, a Linux driver feature: every block at load, as 2.0)
        if (S > 1 && env_int("FLASH_SLOT_LAZY", 1) != 0 && (e->small || env_int("FLASH_SLOT_LAZY", 1) == 2))
            fprintf(stderr, "[qflash] dynamic slots: lazy slot memory is off on Windows (it needs host-NUMA VMM memory, Linux only): every "
                            "slot's state block is allocated at load\n");
#endif
        // ([dyn-slots-r3fix] review M1: the start-up wait is against the full plan, every slot's block; both fits below use that
        // one free value)
        int Sf = S;
        // ([small-vram] one small card: the calibrated part without experts, tp_fixed_real)
        // ((review M2) + the platform margin, flash_pp::small_os_margin; FLASH_TEST_SMALL_UNDER_GB, test only: plans that much
        // less, to exercise the load-time retry)
        const double under = e->small ? std::max(0.0, env_double("FLASH_TEST_SMALL_UNDER_GB", 0.0)) * 1e9 : 0.0;
        if (under > 0) fprintf(stderr, "[qflash] FLASH_TEST_SMALL_UNDER_GB: the small-VRAM fit plans %.1f GB less (test only)\n", under / 1e9);
        // [q4-two-small-r2fix] (review M2) the load's margin (Worker::load_margin: FLASH_EC_MARGIN_MB of each rank, the host
        // registration of the archive plan, the graph room) above the one the calibration holds: planned here, so the load finds
        // its margin at the expert budget and a normal start never stops there for a retry (the largest over the ranks)
        e->small_extra = 0;
        if (e->small) {
            double mmax = 0;
            for (int r = 0; r < n; r++) mmax = std::max(mmax, flash::load_margin_total_mb(r));
            e->small_extra = flash_pp::small_margin_extra(mmax);
            if (e->small_extra > 0)
                fprintf(stderr, "[qflash] small-VRAM mode: the load keeps %.0f MB free per card (FLASH_EC_MARGIN_MB, the GPU mappings of "
                        "the host memory registered after load, graph room), %.0f MB more than the fit's calibrated margin: planned "
                        "before the load\n", mmax, e->small_extra / 1048576.0);
        }
        auto need = [&](long long c) {
            return e->small ? flash_pp::small_need(Sf, c, small_kvr ? flash_pp::small_kv_pool(S, c, e->small_pool) : 0, n) - under + e->small_extra
                            : flash_pp::tp_fixed_need(n, Sf, c, state16_env());
        };
        int dmin = e->devs[0];
        // (FLASH_TEST_TP_CTX_STOP=1, test only: the refusal below with the auto fallback armed)
        const double fmin = env_int("FLASH_TEST_TP_CTX_STOP", 0) && qe_load_oom_fallback_armed() ? 1e6 : wait_free_vram(e->devs, need(e->ctx), &dmin);
        const long long cmin = std::min<long long>(8192, e->ctx);
        // ((review M2) the planned margin never refuses a start that loads without it: at most what the lowest plan leaves; the
        // load's budget check then keeps what it can, as before)
        if (e->small_extra > 0) {
            const double x0 = e->small_extra;
            e->small_extra = 0;
            Sf = lazy_ok && S > 1 ? 1 : S;  // (the lowest plan: lazy slots charge one block; re-checked below when they are not picked)
            const double room = fmin - need(cmin);
            Sf = S;
            e->small_extra = std::clamp(room, 0.0, x0);
            if (e->small_extra < x0)
                fprintf(stderr, "[qflash] small-VRAM mode: only %.0f of the %.0f MB of extra margin fit even at %lld tokens: planned that much\n",
                        e->small_extra / 1048576.0, x0 / 1048576.0, cmin);
        }
        // (steps of 1/8: a small shortfall costs a little context, not half, L8)
        auto fit = [&](int sl) {
            Sf = sl;
            return flash_pp::ctx_fit(e->ctx, fmin, need);
        };
        long long c_full = fit(S);
        const long long c_lazy = lazy_ok && S > 1 ? fit(1) : c_full;
        // (small mode only: on a 16 GB card in normal mode it also bought context, 196,608 -> 262,144, but the blocks' bytes then
        // went to context instead of lent cache slots: #86 live cache slots 11,327 -> 8,690, decode -2.4 %, agent p90 0.86 -> 1.0 s;
        // small mode reaches 262,144 with every block on 12 / 16 GB, so only the 8 GB class changes there)
        const bool lazy = flash_pp::slot_lazy_pick(lazy_ok, S, c_full, c_lazy, e->small, env_int("FLASH_SLOT_LAZY", 1));  // (2: always, where it can)
        Sf = lazy ? 1 : S;
        flash::slot_lazy_flag().store(lazy);
        long long c = lazy ? c_lazy : c_full;
        if (!lazy && e->small_extra > 0 && need(c) > fmin) {  // ((review M2) every block at load: the extra margin only as far as it fits)
            e->small_extra = std::max(0.0, e->small_extra - (need(cmin) - fmin));
            c = c_full = fit(S);
            fprintf(stderr, "[qflash] small-VRAM mode: every slot's block at load: %.0f MB of extra margin planned\n", e->small_extra / 1048576.0);
        }
        if (lazy)
            fprintf(stderr, "[qflash] dynamic slots: lazy slot memory: context %lld instead of %lld (the fit charges 1 of %d slots' state; the "
                            "others are backed on first use; FLASH_SLOT_LAZY=0: all at load)\n", c_lazy, c_full, S);
        if (need(c) > fmin) {
            char adv[128] = "";  // ((review L7) the slot advice only when there is more than one slot)
            if (S > 1 && !lazy)  // ([dyn-slots-r3] lazy: the fit charges one slot already)
                snprintf(adv, sizeof adv, ", fewer slots (FLASH_MAX_SEQS=1 needs about %.1f GB)",
                         (e->small ? flash_pp::small_fixed(1, cmin, n) : 1.58e9 + 5.46e9 / n + flash_pp::tp_ctx_tok_bytes() * (double)cmin / n + 0.9e9) / 1e9);
            fprintf(stderr, "qflash: not enough GPU memory: GPU%d has %.1f GB free; %s on %d card%s with %d sequence slots needs "
                    "about %.1f GB per card even at a %lld-token context (dense weights, slot state, KV, buffers; the experts can all stay "
                    "in host memory). Use more cards%s, or cards with more memory\n",
                    dmin, fmin / 1e9, "the model", n, n > 1 ? "s" : "", S, need(c) / 1e9, cmin,
                    adv);
            fflush(stderr);
            qe_load_oom_fallback();  // (FLASH_PAR=auto on 4 cards picked tp: restart in pp)
            return nullptr;  // (the start guard waits for the n-gram thread and releases the engine)
        }
        if (c < e->ctx) {
            // [q4-i59] issue #59: the levers in the order to try them: fewer slots first (same speed, more context), then
            // FLASH_CTX_FIT=0 (the whole request; the expert groups that no longer fit are read from host RAM: slower decode).
            // [q4-i59 M1] the second lever from what that load really needs (tp_fixed_real: the fit's tp_fixed_need is
            // QFN's and already counts every expert as host-backed): the expert bytes that would be read from host RAM, or,
            // when even the part without experts does not fit, no such advice (that load would fail)
            std::string lev;
            char t[400];
            if (S > 1 && !lazy) {  // ([dyn-slots-r3] lazy: fewer slots buy no context)
                auto need1 = [&](long long x) {
                    return e->small ? flash_pp::small_need(1, x, small_kvr ? flash_pp::small_kv_pool(1, x, e->small_pool) : 0, n) - under +
                                          e->small_extra
                                    : flash_pp::tp_fixed_need(n, 1, x);
                };
                long long c1 = e->ctx;
                while (c1 > cmin && need1(c1) > fmin) c1 = std::max<long long>(cmin, (c1 - std::max<long long>(c1 / 8, 8192)) / 8192 * 8192);
                if (c1 >= e->ctx) snprintf(t, sizeof t, "1) FLASH_MAX_SEQS=1 (one conversation at a time) fits the whole %lld; ", (long long)e->ctx);
                else snprintf(t, sizeof t, "1) fewer slots: FLASH_MAX_SEQS=1 (one conversation at a time) fits %lld; ", c1);
                lev = t;
            }
            const double real = flash_pp::tp_fixed_real(n, S, e->ctx), ex = flash_pp::tp_routed_expert_bytes(n);
            if (real < fmin) {
                const double host = std::clamp(ex - (fmin - real), 0.0, ex);
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 serves the whole %lld with about %.1f of the %.1f GB of expert groups per card "
                         "read from host RAM instead (estimate; slower decode, more host RAM)", S > 1 ? "2) " : "", (long long)e->ctx,
                         host / 1e9, ex / 1e9);
            } else {
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 does not help here: the whole %lld needs about %.1f GB per card even with every "
                         "expert group in host RAM (KV, slot state, dense weights), more than the %.1f GB free: that load would run out "
                         "of memory", S > 1 ? "(" : "", (long long)e->ctx, real / 1e9, fmin / 1e9);
                if (S > 1) strncat(t, ")", sizeof t - strlen(t) - 1);
            }
            lev += t;
            fprintf(stderr, "[qflash] context %lld -> %lld tokens to fit the cards' memory (GPU%d %.1f GB free; the fit plans about %.1f GB "
                    "per card at %lld with %d slots, %.1f GB at %lld). For more context: %s; --max-ctx sets a context directly\n",
                    (long long)e->ctx, c, dmin, fmin / 1e9, need(e->ctx) / 1e9, (long long)e->ctx, S, need(c) / 1e9, c, lev.c_str());
            e->ctx = (int)c;
        }
        if (small_kvr) {  // [small-fix] the pool: what the VRAM left at this context holds of its keys, at most the pool asked for
            const double left = std::max(0.0, fmin - need(e->ctx));
            const long long p0 = flash_pp::small_kv_pool(S, e->ctx, e->small_pool);
            // ([q4-two-small-r2] each card holds 1 / n of the pool's keys, flash_pp::small_need)
            const long long p = flash_pp::small_kv_pool_cap(e->small_pool, p0, left, n);
            if (p < e->small_pool) {
                fprintf(stderr, "[qflash] small-VRAM mode, KV in host RAM: pool %lld -> %lld tokens (all conversations together; its "
                        "indexer keys stay in VRAM, %.0f B per token: %.2f GB%s)\n", e->small_pool, p, flash_pp::kv_ram_idx_tok(),
                        p * flash_pp::kv_ram_idx_tok() / n / 1e9, n > 1 ? " per card" : "");
                e->small_pool = p;
                set_kv_ram_plan(p);
            }
        }
    }
#ifdef QE_Q35
    // [small-fix] (was a re-exec of the process, Linux only) a load-time out of memory in small mode: the load thread's
    // allocations throw (Worker::set_load_oom_throw, below) and the worker loads again one fit step lower in this process;
    // an out-of-memory CUDA_CHECK on that thread throws the same way (this fallback); on any other thread it is the clean
    // exit 3 of a refused start (no abort)
    // ([q4-two-small-r1fix] review H1: two cards too; the ranks agree on the retry in the load threads, SmallTpGate)
    if (e->small && !qe_load_oom_fallback_armed())
        qe_set_load_oom_fallback([] {
            // ((review L6) an out-of-memory CUDA_CHECK does not say whether it was a device or a pinned-host allocation: under
            // 1 GiB of the card free it is the card's (a lower fit helps); with more free, host memory (reloading would not))
            size_t f = 0, t = 0;
            const bool dev = cudaMemGetInfo(&f, &t) != cudaSuccess || f < ((size_t)1 << 30);
            (void)cudaGetLastError();
            if (Worker::load_oom_throw_on() && dev) throw QeDevOom();
            if (!dev) fprintf(stderr, "[qflash] out of pinned host memory at load (%.1f GB of the card free): the start is refused\n", f / 1e9);
            qe_load_oom_exit(dev ? "out of device memory at load" : "out of pinned host memory at load");
        });
#endif
    e->W.resize(e->ng);
    e->layout = 1;
    // FLASH_PAR=pp_prefill: the stages' memory (dense part, KV for the context, staging ring, batch buffers; the last
    // stage also the MTP experts and lm_head) is kept free while the TP ranks take their expert budget
    std::vector<int> pp_bounds_v;
    std::vector<void*> pp_holds;
    D3PreGate d3g;  // [q4-d3off-kvgrow]
    const bool cp_mode = par == flash_pp::Par::PP_PREFILL && e->ng == 2 && pp_cp_on();  // [q4cp-tp]
    {  // [q4cp-prio] D3: the TP ranks' main streams (decode graphs) at the highest priority, the C workers' at the default
       // (lowest): free SMs go to decode blocks first while a C prefill fills the rest (scheduling only, exact).
       // FLASH_CP_PRIO=0: all main streams at the default priority (off-switch)
        static const int on = env_int("FLASH_CP_PRIO", 1);  // (default on: user 12-04, the ~5 % TTFT cost accepted)
        int lo = 0, hi = 0;
        if (cp_mode && on && cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess) Worker::set_tp_stream_prio(hi);
        else (void)cudaGetLastError();
    }
    if (cp_mode) {  // the C workers: their band (K / V, batch rows, ring) in the TP KV arrays, their own part held
        for (int r = 0; r < e->ng; r++) {
            if (r == 0) e->cp_ctx = cp_ctx_of(e->ctx);
            Worker::set_pp_lend(e->devs[r], (size_t)cp_band_bytes(e->cp_ctx, e->ng));
            const double want = cp_hold_bytes();
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[qflash] CP hybrid: GPU%d keeps %.2f GB for its context-parallel worker while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, h ? "" : " (failed: no room)");
            pp_holds.push_back(h);
        }
        pp_bounds_v = {0, LAYERS, LAYERS};
        gemm_reserve_multi(true);
        // [q4-d3off-kvgrow] (one rank per card: the gate is a barrier of the load threads; a failed hold decides it at once)
        if (env_int("FLASH_CP_FIT", 1) && e->devs.size() == 2 && e->devs[0] != e->devs[1]) {
            d3g.n = e->ng;
            d3g.devs = e->devs;
            d3g.holds = &pp_holds;
            for (int r = 0; r < e->ng; r++)
                if (!pp_holds[r]) { d3g.off = true; d3g.unfit.push_back(e->devs[r]); }
            Worker::set_d3_gate(d3_pregate, &d3g);
        }
    } else
    if (par == flash_pp::Par::PP_PREFILL) {
        std::string err;
        pp_bounds_v = pp_bounds(e->ng, 65536, false, &err);
        if (pp_bounds_v.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        const flash_pp::ModelBytes mb;
        const double xmb = env_double("FLASH_PF_STAGE_XMB", 2048) * 1048576.0;
        for (int r = 0; r < e->ng; r++) {
            const bool last = r == e->ng - 1;
            // [q4pp-res] resident copies of the other ranks' groups instead of the staging ring (FLASH_PP_VIEW_RES)
            const bool res = env_int("FLASH_PP_VIEW_RES", 1) != 0;
            const flash_pp::StageMem m = flash_pp::stage_mem(mb, flash_pp::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 8704, 0, res ? 0.0 : 1.04e9);
            double want = env_set("FLASH_PP_STAGE_MB") ? env_double("FLASH_PP_STAGE_MB", 0) * 1048576.0
                                : m.fixed + (double)e->ctx * m.kv_tok + (last ? mb.mtp_experts : 0.0) +
                                  (res ? flash_pp::view_res_bytes(mb, pp_bounds_v[r], pp_bounds_v[r + 1], e->ng) + 0.5e9
                                       : std::max(0.0, xmb - 1.04e9) + 0.75e9);
            // [q4pp-lend] the stage's big buffers in the TP rank's band (FLASH_PP_LEND, default on): only the rest kept here
            if (res && env_int("FLASH_PP_LEND", 1)) {
                Worker::set_pp_lend(e->devs[r], Worker::stage_arena_bytes(pp_bounds_v[r], pp_bounds_v[r + 1], last, true, e->ctx, e->ng));
                const flash_pp::StageMem m0 = flash_pp::stage_mem(mb, flash_pp::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 0, 0, 0.0);
                if (!env_set("FLASH_PP_STAGE_MB")) want = m0.fixed - mb.ctx_overhead + (last ? mb.mtp_experts : 0.0) + 0.6e9;
            }
            if (!env_set("FLASH_PP_STAGE_MB")) want += (double)Worker::stage_det_bytes();  // [det-2card]
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[qflash] PP hybrid: GPU%d keeps %.2f GB for its prefill stage (layers %d-%d) while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, pp_bounds_v[r], pp_bounds_v[r + 1] - 1, h ? "" : " (failed: no room)");
            pp_holds.push_back(h);
        }
        gemm_reserve_multi(true);  // a TP rank and a stage per card, each with its own serving thread
    }
    if (par == flash_pp::Par::PP) {  // mode B: one stage worker per card (whole layers), the planner's split
        std::string err;
        const int nst = pptp ? (int)groups.size() : e->ng;
        e->ppb_bounds = pptp ? pptp_bounds(groups, env_ll("FLASH_PPB_SPLIT_CTX", 32768), &err)
                             : pp_bounds(e->ng, env_ll("FLASH_PPB_SPLIT_CTX", 32768), true, &err);
        if (e->ppb_bounds.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        ng_done.wait();  // (the stages size their expert budgets at load: after the host registrations)
        std::vector<int> tps;
        if (pptp) {  // PP x TP: every rank of every stage (the server's workers W, ng = all of them)
            for (auto& g : groups) tps.push_back((int)g.size());
            e->W = pp_make_groups(groups, e->ppb_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd, e->checkpoint.format);
            e->ng = (int)e->W.size();
            e->devs.clear();
            for (Worker* w : e->W) e->devs.push_back(w->device());
        } else {
            e->W = pp_make_stages(e->devs, e->ppb_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd, e->checkpoint.format);
        }
        e->plans = make_stage_plans(e->ppb_bounds, tps);
        int maxb = 0;
        for (Worker* w : e->W) maxb = std::max(maxb, w->pf_batch());
        e->ppb = new PpEngine(e->W, std::max(maxb, MAXP));
        for (Worker* w : e->W) w->set_arch16();  // [park-lossless]
        qe_drv::async_steps().fetch_add(1);  // (stage threads step on their own: drv_gate.h)
        e->ppb->on_touch = [e] { e->ppb_settle(); };
        unsigned long long hsh = 1469598103934665603ull;
        for (int b : e->ppb_bounds) hsh = (hsh ^ (unsigned)b) * 1099511628211ull;
        for (int t : tps) hsh = (hsh ^ (unsigned)(1000 + t)) * 1099511628211ull;  // (PP x TP: another layout per group sizes)
        e->layout = 2 + (int)(hsh % 1000000007ull);
        std::string ls;
        for (int s2 = 0; s2 < nst; s2++) {
            std::string cards;
            for (Worker* w : e->W)
                if (w->plan().stage == s2) cards += (cards.empty() ? "GPU" : "+GPU") + std::to_string(w->device());
            ls += (s2 ? ", " : "") + cards + " " + std::to_string(e->ppb_bounds[s2]) + "-" + std::to_string(e->ppb_bounds[s2 + 1] - 1);
        }
        fprintf(stderr, "[qflash %.0fs] pipeline (%s): %d stages, layers %s\n", secs(), pptp ? "PP x TP, FLASH_PAR=pptp" : "mode B", nst, ls.c_str());
        e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"layers\": \"" + ls + "\"" +
                      (pptp ? ", \"pptp\": \"" + flash_pp::stage_map_str(groups) + "\"" : std::string()) + "}";
    } else {
        set_card_ranks(e->devs);  // (a card listed twice: SM partitions)
        // load-time page cache (QE_LOAD_DROP=0 off; also off with FLASH_WEIGHTS_COLD=0, which keeps the files' cache): a
        // layer file's pages go once every rank has loaded that layer's expert groups (Worker::load_deferred_groups),
        // instead of the whole files filling the page cache next to the pins until the page-out after the load
        // (the n-gram table's tensors, under layer 1's prefix, keep their pages: the table is pinned from the file in
        // parallel, or read from the mapping while serving in disk mode; the page-out after the load decides for it)
        const bool drop_on = env_int("QE_LOAD_DROP", 1) != 0 && env_int("FLASH_WEIGHTS_COLD", 1) != 0;
        g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});
        // one thread per card; ranks sharing a card (a TP4 test on 3 cards: devices 0,1,2,2) load one after the other,
        // each sizing its expert cache to its share of what is free then
        std::vector<std::thread> th;
        std::vector<int> udev;
        std::vector<std::exception_ptr> errors(e->ng);
        for (int r = 0; r < e->ng; r++) if (std::find(udev.begin(), udev.end(), e->devs[r]) == udev.end()) udev.push_back(e->devs[r]);
        struct LoaderJoiner { std::vector<std::thread>* th; bool ok = false;
            ~LoaderJoiner() { if (ok) return; for (auto& t : *th) if (t.joinable()) t.join(); } } lj{&th};
        flash_pp::RankGate tpg;  // ([q4-two-small-r2fix] review L7: exchange_pp_plan.h, unit-tested)
        tpg.n = e->ng;
        const bool tp_gate = e->small && e->ng == 2 && (int)udev.size() == e->ng;
        const bool oom_throw = e->small && (e->ng == 1 || tp_gate);
        for (int d : udev)
            th.emplace_back([&, d] {
                std::vector<int> mine;
                for (int r = 0; r < e->ng; r++) if (e->devs[r] == d) mine.push_back(r);
                for (size_t j = 0; j < mine.size(); j++) {
                    const int r = mine[j];
                    struct SmallThrow {
                        bool on;
                        explicit SmallThrow(bool o) : on(o) { if (on) Worker::set_load_oom_throw(true); }
                        ~SmallThrow() { if (on) Worker::set_load_oom_throw(false); }
                    };
                    for (;;) {
                        CUDA_CHECK(cudaSetDevice(d));
                        bool oom = false, aborted = false;
                        try {
                            e->W[r] = new Worker(e->plans[r], e->devs[r], e->comm, e->ctx, e->checkpoint.format);
                            SmallThrow guard(oom_throw);
                            e->W[r]->set_cold(cold);
                            e->W[r]->set_expert_prior(prior);
                            e->W[r]->set_draft_vocab(draft_ids);
                            if (mine.size() > 1) { e->W[r]->set_card_share(1.0 / (double)(mine.size() - j)); e->W[r]->set_card_workers((int)mine.size()); }
                            const double a = secs();
                            e->W[r]->load(e->st, e->ht, &e->mst);
                            const double b = secs();
                            // the expert budget (alloc_state) reads the free device memory: after the host registrations
                            ng_done.wait();
                            const double c = secs();
                            e->W[r]->alloc_state();
                            fprintf(stderr, "[qflash %.0fs] GPU%d: weights %.1f s, wait for the n-gram table %.1f s, state + expert groups %.1f s\n",
                                    secs(), e->devs[r], b - a, c - b, secs() - c);
                        } catch (const QeLoadAbort&) {  // ([q4-two-small-r2fix] review L1: the other rank ran out, this one stopped early)
                            if (!oom_throw) { if (!errors[r]) errors[r] = std::current_exception(); break; }
                            oom = aborted = true;
                        } catch (const QeDevOom&) {
                            if (!oom_throw) { if (!errors[r]) errors[r] = std::current_exception(); break; }
                            oom = true;
                            if (tp_gate) g_small_abort().store(true);  // ((review L1) the other rank stops at its next check point)
                        } catch (const std::bad_alloc&) {  // ((review L6) host heap: a lower VRAM fit does not help)
                            if (!oom_throw) { if (!errors[r]) errors[r] = std::current_exception(); break; }
                            fprintf(stderr, "[qflash] out of host memory at load: the start is refused\n");
                            qe_load_oom_exit("out of host memory at load");
                        } catch (...) {
                            if (!errors[r]) errors[r] = std::current_exception();
                            break;
                        }
                        if (!tp_gate) {
                            if (!oom) break;
                            small_load_retry(e, r, drop_on);  // (returns only when a lower step is left)
                            continue;
                        }
                        // (two cards: the rank that ran out gives its memory back before it waits for the other)
                        const size_t fr = oom ? small_release(e, r) : 0;
                        if (aborted) fprintf(stderr, "[qflash] GPU%d: load stopped early: the other card ran out of device memory\n", d);
                        else if (oom) fprintf(stderr, "[qflash] GPU%d: out of device memory at load: its rank waits for the other card's load\n", d);
                        if (!tpg.sync(oom, fr, [](bool, size_t) {})) break;  // (no rank ran out: loaded)
                        const size_t fr2 = oom ? 0 : small_release(e, r);
                        // (one step, or exit 3; this round has no out-of-memory flag, so the gate's byte count resets after it)
                        tpg.sync(false, fr2, [&](bool, size_t all) { small_step(e, drop_on, all); });
                    }
                }
            });
        for (auto& t : th) t.join();
        lj.ok = true;
        for (const auto& error : errors)
            if (error) {
                try { std::rethrow_exception(error); }
                catch (const std::exception& ex) { fprintf(stderr, "qflash: weight load failed: %s\n", ex.what()); }
                catch (...) { fprintf(stderr, "qflash: weight load failed: unknown error\n"); }
                fflush(stderr);
                return nullptr;
            }
        Worker::set_d3_gate(nullptr, nullptr);  // (the C workers' own alloc_state: no gate)
        // [q35-dflash-build] / [q35-dfl-rev H1] the drafter and its D3 tap buffer on every rank or on none; QE_Q35: big
        // prefill batches on every rank or on none
        Worker::dfl_agree(e->W.data(), e->ng);
        if (g_load_drop.on())
            fprintf(stderr, "[qflash %.0fs] model files: page cache of each layer dropped once loaded (%.1f GB of file ranges; QE_LOAD_DROP=0 keeps it)\n",
                    secs(), g_load_drop.dropped() / 1e9);
        g_load_drop.begin(0, false);  // (workers made later, e.g. pipeline stages, keep the plain load)
    }
    fprintf(stderr, "[qflash %.0fs] weights loaded\n", secs());
    if (box) fputs(layout_report(e->W).c_str(), stderr);
    if (!e->steer.empty()) {  // activation steering vectors (validated before the load)
        const int nv = e->steer.size();
        std::vector<int> lo(nv), hi(nv);
        std::vector<float> w;
        for (int v = 0; v < nv; v++) {
            lo[v] = e->steer[v].flo; hi[v] = e->steer[v].fhi;
            w.insert(w.end(), e->steer[v].w.begin(), e->steer[v].w.end());
            fprintf(stderr, "%s\n", e->steer[v].log_line().c_str());
        }
        for (int r = 0; r < e->ng; r++) e->W[r]->set_steer(nv, lo.data(), hi.data(), w.data());
        e->steer_json = steer_info_json(e->steer, e->steer_def);
        if (const char* dc = env_str("FLASH_DISK_CACHE"); dc && *dc)  // (before the weights go: the disk cache's identity of a vector)
            for (auto& x : e->steer) e->steer_hash.push_back(kvd::hash_bytes(x.w.data(), x.w.size() * sizeof(float)));
        for (auto& x : e->steer) x.w.clear();
        fprintf(stderr, "steering: %d vector(s), default %s\n", nv, e->steer_def >= 0 ? e->steer[e->steer_def].name.c_str() : "off");
    } else {
        e->steer_json = steer_info_json(e->steer, e->steer_def);  // no vector: still lists the dropped ones
    }
    try {
        ng_th.get();
    } catch (const std::exception& ex) {
        fprintf(stderr, "qflash: n-gram table preparation failed: %s\n", ex.what());
        fflush(stderr);
        return nullptr;
    } catch (...) {
        fprintf(stderr, "qflash: n-gram table preparation failed: unknown error\n");
        fflush(stderr);
        return nullptr;
    }
    for (int i = 0; i < 128; i++) {
        if (ng8) e->ht.ngram8[i] = (const uint8_t*)ng_host[i];
        else e->ht.ngram[i] = (const bf16*)ng_host[i];
    }
    memcpy(e->ngd.mult, e->ht.mult, sizeof(e->ngd.mult));
    memcpy(e->ngd.vsz, e->ht.vsz, sizeof(e->ngd.vsz));
    memcpy(e->ngd.voff, e->ht.voff, sizeof(e->ngd.voff));
    fprintf(stderr, "[qflash %.0fs] n-gram table %s %s (%.1f GB, %.1f s, overlapped with the weight load)\n", secs(),
            ngf == NG_Q8 ? "INT8" : ngf == NG_BF16 ? "BF16" : ngram_fmt_name(ngf), !e->ng_pinned ? "mapped, not pinned (page cache)" : "pinned",
            ng_bytes / 1e9, ng_secs);
    for (int r = 0; r < e->ng; r++) {
        for (int g = 0; g < e->ng && !e->ppb; g++) {
            e->W[r]->set_peer(g, e->W[g]->xrecv(), e->W[g]->xflags());
            e->W[r]->set_qpeer(g, e->W[g]->xqrecv(), e->W[g]->xqflags());
            e->W[r]->set_ipeer(g, e->W[g]->xirecv(), e->W[g]->xiflags());
            e->W[r]->set_agpeer(g, e->W[g]);
        }
        e->W[r]->set_ngram(e->ngd);
        if (!e->ng_pinned && !(env_int("FLASH_NGRAM_HMM", 0)))
            e->W[r]->start_ngram_stage(&e->ht);  // rows staged by a host thread (FLASH_NGRAM_HMM=1: the GPU reads the mapping)
        fprintf(stderr, "[qflash] GPU%d: %.2f GB weights+state, %.2f GB cold experts in host memory, %.2f GiB free\n", e->devs[r],
                e->W[r]->weight_gb(), e->W[r]->host_gb(), e->W[r]->free_bytes() / 1073741824.0);
    }
    if (env_set("FLASH_TEST_VRAM_HOG_MB"))
        for (int r = 0; r < e->ng; r++) e->W[r]->test_hog(env_ll("FLASH_TEST_VRAM_HOG_MB", 0));
    for (int r = 1; r < e->ng && !e->ppb; r++)  // (mode B: the pipeline's stage threads run the jobs)
        e->pool.emplace_back([e, r] {
            flash::tl_serving = true;
            unsigned seen = 0;
            // test hook (FLASH_TEST_RUN_STALL=S): the last rank stalls in its first job S seconds after start-up, as a
            // worker stuck in the driver would (checks the run() monitor)
            static const double stall = env_double("FLASH_TEST_RUN_STALL", -1.0);
            const auto t_ready = std::chrono::steady_clock::now();
            // the spin before a worker sleeps (see go_sleepers); -1: never sleeps (the old busy wait)
            static const int spin_us = env_int("FLASH_TP_SPIN_US", 5000);
            while (true) {
                unsigned g = e->go.load(std::memory_order_acquire);
                if (g == seen) {
                    const auto t0 = std::chrono::steady_clock::now();
                    while ((g = e->go.load(std::memory_order_acquire)) == seen &&
                           (spin_us < 0 || std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(spin_us)))
                        std::this_thread::yield();
                    while (g == seen) {  // idle: sleep until bump_go() (qe_destroy bumps it too)
                        e->go_sleepers.fetch_add(1, std::memory_order_seq_cst);
                        e->go.wait(seen, std::memory_order_seq_cst);
                        e->go_sleepers.fetch_sub(1, std::memory_order_seq_cst);
                        g = e->go.load(std::memory_order_acquire);
                    }
                }
                if (e->quit.load()) return;
                seen = g;
                if (stall >= 0 && r == e->ng - 1 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ready).count() >= stall) {
                    fprintf(stderr, "[test] rank %d stalls in job '%s' (FLASH_TEST_RUN_STALL)\n", r, e->run_tag.load());
                    while (!e->quit.load()) std::this_thread::sleep_for(std::chrono::seconds(1));
                    return;
                }
                e->job(r);
                e->rank_gen[r].store(g);
                e->done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    e->start_monitor();
    e->ple.resize((size_t)MAXM * H);
    e->outs.resize(MAXM);
    for (int r = 0; r < e->ng; r++) e->W[r]->reset();
    {  // host-RAM archive of the conversations (0: off, only the live sequence is reused)
        {  // host-RAM plan with the real host-backed experts (the plan before the load used an estimate): the archive and
            // prefixes never grow past it; then the one start-up line
            namespace hb = qe_hostbudget;
            double xb = 0;
            for (Worker* w : e->W) xb += w->host_gb() * 1e9;
            if (e->hb_dfl > 0 && !e->W[0]->dfl_on()) {  // [q35-dfl-rev2 L5] the drafter did not load: its pinned bytes back
                e->hb_in.fixed -= e->hb_dfl;
                e->hb_dfl = 0;
            }
            hb::In in = e->hb_in;
            in.experts = xb;
            in.ngram_user = e->ng_pinned ? 1 : 0;  // (decided before the load)
            if (in.kv_want > 0) {  // the pool as the cards pinned it (fixed now)
                const double kb = (double)e->W[0]->kv_pool_positions() * kv_ram_tok_bytes();
                in.kv_want = in.kv_seats = in.kv_one = kb;
            }
            hb::Out o = hb::plan(in);
            e->hb.kv = o.kv;  // (the start-up line and /api/stats: the real experts, table and pool; review L1)
            e->hb.pinned = o.pinned;
            if (!e->ng_pinned && e->hb.ngram_pinned) {  // (the table went to the page cache when it was read: the line and /api/stats say so)
                e->hb.ngram_pinned = false;
                e->hb.ngram_cache = o.ngram_cache;
                e->hb.reduced = true;
                e->hb.why.push_back("n-gram table not pinned: MemAvailable short when it was read; read from the page cache instead");
            }
            // the smaller archive of the two plans (the one before the load also sized the GPU mappings of the host
            // registrations), with its reasons
            if (o.archive + o.prefix < e->hb.archive + e->hb.prefix) {
                auto is_cut = [](const std::string& w) { return !w.rfind("archive", 0) || !w.rfind("pinned prefixes", 0); };
                e->hb.why.erase(std::remove_if(e->hb.why.begin(), e->hb.why.end(), is_cut), e->hb.why.end());
                for (auto& w : o.why) if (is_cut(w)) e->hb.why.push_back(w);
                e->hb.archive = o.archive;
                e->hb.prefix = o.prefix;
                e->hb.reduced = true;
            }
            // warnings with the real expert bytes (the estimate before the load ignores the context, the slots, KV in RAM,
            // the pipeline modes): a pinned table that no longer fits says so
            for (std::string w : o.warn) {
                if (in.ngram_user != e->hb_in.ngram_user && !w.rfind("FLASH_NGRAM_PIN=1: ", 0))
                    w = "with the real host-backed experts (" + std::to_string((int)(xb / 1e9 + 0.5)) + " GB, estimate " +
                        std::to_string((int)(e->hb_in.experts / 1e9 + 0.5)) + " GB): " + w.substr(19);
                if (std::find(e->hb.warn.begin(), e->hb.warn.end(), w) != e->hb.warn.end()) continue;
                fprintf(stderr, "[qflash] host RAM plan: warning: %s\n", w.c_str());
                e->hb.warn.push_back(w);
            }
            hb::In shown = e->hb_in;  // (the line shows the real expert bytes; the estimate goes to the JSON)
            shown.experts = xb;
            std::string ln = hb::line(shown, e->hb);
            const std::string est = "(estimate)";
            const size_t at = ln.find(est);
            if (at != std::string::npos) {
                char b[64];
                snprintf(b, sizeof b, "(estimate %.1f GB)", e->hb_in.experts / 1e9);
                ln.replace(at, est.size(), b);
            }
            fprintf(stderr, "%s\n", ln.c_str());
            e->hb_json = hb::json(e->hb_in, e->hb, xb);
#ifdef QE_Q35
            {  // [disk-tier-r0] the expert tiers with the real counts (groups / NGRP: experts on one card; TP: expert equivalents,
               // each term rounded on its own: review N6); [disk-tier-r3] with the disk tier: RAM = the tier's experts now
                long long gv = 0, gh = 0, gd = 0;
                bool dt = false;
                for (Worker* w : e->W) { w->expert_tiers(gv, gh, &gd); dt = dt || w->dt_on(); }
                if (gv + gh + gd > 0) {
                    qe_disktier::In t = e->dt_in;
                    t.cold = (double)(gh + gd) * (double)GRP_BYTES;
                    t.ngram_pinned = e->ng_pinned;
                    const qe_disktier::Out o = qe_disktier::plan(t);
                    const long long nv = std::llround((double)gv / NGRP), nh = std::llround((double)gh / NGRP);
                    const long long nt = std::llround((double)(gv + gh + gd) / NGRP), nd = std::max(0LL, nt - nv - nh);
                    fprintf(stderr, "[qflash] experts: %lld routed: %lld in VRAM, %lld in host RAM (pinned, %.1f GB), %lld on disk%s; %s%s\n", nt, nv, nh,
                            gh * (double)GRP_BYTES / 1e9, nd, dt ? " (disk tier: expert group file, O_DIRECT reads)" : "", qe_disktier::probe(t, o).c_str(),
                            !dt && o.needed ? qe_hostbudget::fmt(": %.0f of them would belong on disk (FLASH_DISK_TIER=0 or no disk tier: pinned)",
                                                                 (double)o.n_disk).c_str() : "");
                }
            }
#endif
        }
        const double gb = e->arch_gb();  // (host-RAM plan; default: a third of what the host has left, at least 48 where that fits; FLASH_KV_ARCHIVE_GB wins)
        e->budget = gb > 0 ? (size_t)(gb * 1e9) : 0;
        e->ckpt_every = std::max(0, env_int("FLASH_CKPT", e->ckpt_every));  // 0 (or below): no periodic checkpoints
        e->ckpt_min = env_int("FLASH_CKPT_MIN", e->ckpt_min);
        e->end_cut = env_int("FLASH_END_CUT", e->end_cut);
        e->reserve = env_int("FLASH_SLOT_RESERVE", e->reserve);
        e->sl.assign(e->W[0]->num_slots(), Slot{});
        e->np = e->W[0]->periods();
        for (Worker* w : e->W) e->np = std::min(e->np, w->periods());
        e->period = e->W[0]->period();
        for (Worker* w : e->W) e->period = std::min(e->period, w->period());  // (PP x TP: stages of different ranks)
        {  // the window one conversation is served (qe_max_context, the start checks) fits the pool it lives in: never more
           // positions than np periods hold (club-3090 #1966). The normal case (pool >= window) is unchanged
            const long long pool = (long long)e->np * e->period;
            if (pool < e->ctx) {
                fprintf(stderr, "[qflash] context: requested %d tokens, KV pool %lld tokens: serving a %lld-token context per "
                        "conversation (longer requests are refused; FLASH_KV_RAM_TOKENS / more GPU memory give a larger pool)\n",
                        e->ctx, pool, pool);
                e->ctx = (int)pool;
            }
        }
        if (env_set("FLASH_CKPT_KEEP")) e->ckpt_keep = std::max(1, env_int("FLASH_CKPT_KEEP", e->ckpt_keep));
        e->ckpt_tail = std::max(0, std::min(8, env_int("FLASH_CKPT_TAIL", e->ckpt_tail)));
        e->ckpt_mark = env_int("FLASH_CKPT_MARK", e->ckpt_mark);
        e->tail_skip = std::max(0, env_int("FLASH_CKPT_TAIL_SKIP", e->tail_skip));
        e->tail_snap = env_int("FLASH_CKPT_TAIL_SNAP", 0) != 0;
        if (e->ckpt_tail) {
            const bool on = e->tail_snap || e->tail_cheap();
            e->tail_state = on;
            if (on)
                fprintf(stderr, "[qflash] checkpoints at the last %d message starts: on (token %d, not within %d rows of the prompt end%s)\n",
                        e->ckpt_tail, e->ckpt_mark, e->tail_skip, e->tail_snap ? "; FLASH_CKPT_TAIL_SNAP=1" : "");
            else
                fprintf(stderr, "[qflash] checkpoints at the last %d message starts: off on this machine (> 10 GB of host-backed experts per card: "
                        "each prefill stop restages them); FLASH_CKPT_TAIL_SNAP=1 turns them on\n", e->ckpt_tail);
        }
        e->log = env_int("FLASH_SLOT_LOG", 0);
        e->batch_api = env_int("FLASH_BATCH", 1);
        e->max_pf = e->batch_api ? std::max(1, std::min(Worker::PFSEG_MAX, env_int("FLASH_MAX_PREFILLS", 8))) : 1;
        const bool pin = env_int("FLASH_ARCHIVE_PINNED", 1);
        // pinned system prefixes: their own host budget next to the archive's (0: off)
        const double pgb = e->pref_gb();  // (host-RAM plan; default 8, FLASH_PREFIX_GB wins)
        e->pin_budget = e->budget && pgb > 0 ? (size_t)(pgb * 1e9) : 0;
        // the whole budget pinned ahead from the start (issue #25 data: pinned right after the load, before the traffic,
        // a registration takes 0.2-0.3 s/GB; pinned while serving under memory pressure, 6-16 s per GB). The pinner still
        // waits for idle gaps and for host headroom (HostPool::start); FLASH_ARCHIVE_HEADROOM_GB=n: only n GB ahead of use
        const double head = env_double("FLASH_ARCHIVE_HEADROOM_GB", (e->budget + e->pin_budget) / 1e9);
        // [q35-pinstall] slabs of FLASH_ARCHIVE_SLAB_MB (default 128, was 1024): an engine job that arrives while a
        // background registration runs waits for it (drv_gate.h); a 1 GB slab took 1.9 s under host memory pressure and
        // held a live-slot copy that long. Archive pieces are per layer (tens of MB), so 128 MB slabs carve them
#ifdef _WIN32
        // [win-arch-early] slabs pinned before the load: what the plan after the load does not keep goes back now, and
        // no background pinning follows (its registrations are what failed; a short early pool stays short)
        const bool early = archive_early() && e->hpool.pinned() > 0;
        if (early) {
            const size_t want = e->budget && pin ? e->budget + e->pin_budget : 0, have = e->hpool.pinned();
            if (have > want) e->hpool.release(have - want);
            fprintf(stderr, "[qflash] archive pool (early): %.1f GB pinned before the load, %.1f GB kept (the plan after the load)\n",
                    have / 1e9, e->hpool.pinned() / 1e9);
        }
        if (e->budget && pin && !early)
#else
        if (e->budget && pin)
#endif
            e->hpool.start(e->budget + e->pin_budget, (size_t)std::max(16, env_int("FLASH_ARCHIVE_SLAB_MB", 128)) << 20, (size_t)(head * 1e9));
        if (ckpt_fp16_env()) {
            const bool s16 = state16_env(), rows = e->W[0]->dfl_on();
            if (!e->budget || e->ppb || (!s16 && !rows))
                fprintf(stderr, "[qflash] FLASH_CKPT_FP16=1 is ignored: %s\n", !e->budget ? "the host archive is off" : e->ppb ?
                        "pipeline mode (FLASH_PAR=pp) archives every state in its slots' own format, without drafter rows" : "this model keeps its slot state in fp32 and has no block drafter (FLASH_STATE16)");
            else
                fprintf(stderr, "[qflash] FLASH_CKPT_FP16=1: prompt checkpoints are archived %s%s%s: smaller, a reply that starts from a cached prompt "
                        "can differ from an uncached one; end states and parked replies stay exact\n", s16 ? "with fp16 state" : "", s16 && rows ? " and " : "",
                        rows ? "without the drafter's context" : "");
        }
        fprintf(stderr, "[qflash] %zu sequence slots over a pool of %d periods; archive: %.1f GB host budget%s, checkpoints every %d tokens, "
                "pinned system prefixes %.1f GB\n", e->sl.size(), e->np, e->budget / 1e9, pin ? " (pinning in the background)" : " (pageable)",
                e->ckpt_every, e->pin_budget / 1e9);
        if (e->batch_api && e->sl.size() > 1)  // [dyn-slots-r1]
            fprintf(stderr, "[qflash] dynamic slots: max %zu, %d claimed at start%s\n", e->sl.size(), e->claimed_n(),
                    env_int("FLASH_DYN_SLOTS", 1) == 0 ? " (FLASH_DYN_SLOTS=0: a new conversation takes a fresh slot first, as 2.0)"
                    : !e->W[0]->ss_lending() ? " (no state-block lending here: every slot stays claimed, as 2.0)"
                    : "; a new conversation grows into a lent slot only while the expert cache is not short, every resident one is "
                      "busy or the idle ones are warm, else it reuses an idle one's slot");
    }
    bool d3_off = false;  // [q4-i59] D3 ended off after the TP load: its memory becomes expert-cache slots below
    bool d3_oom = false;  // D3 ended off because a C worker's load ran out of memory (the only case for the restart below)
    if (par == flash_pp::Par::PP_PREFILL) {
        int nohold = -1;
        for (size_t r = 0; r < pp_holds.size(); r++) {
            if (pp_holds[r]) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaFree(pp_holds[r])); }
            else if (nohold < 0) nohold = e->devs[r];
        }
        // [q4-hogfix] D3 is part of the fit: after the TP load each card must have the C worker's hold free, plus its band
        // when the TP rank's KV pool could not lend it (a pool shrunk to the context by VRAM other processes hold: the C
        // worker then allocates its K / V and batch rows itself and its load ran out of memory, 1.7.1 gate). Else plain
        // TP2, like a hold that failed. FLASH_CP_FIT=0: no check (the load's own fallback still applies)
        int nofit = -1;
        const bool pre_off = cp_mode && d3g.off;  // [q4-d3off-kvgrow] decided before the KV pools were sized
        if (pre_off) {
            std::string ds;
            for (int d : d3g.unfit) ds += (ds.empty() ? "GPU" : ", GPU") + std::to_string(d);
            fprintf(stderr, "[qflash] D3 off: %s could not keep its context-parallel worker (%.2f GB + its %.2f GB band: the band does "
                    "not fit the KV pool sized from the VRAM left, or the %.2f GB could not be kept free at start). Decided before "
                    "the KV pools were sized: their memory went to the KV pool and the expert cache. Plain TP2 (FLASH_CP_FIT=0 "
                    "tries anyway)\n", ds.c_str(), cp_hold_bytes() / 1e9, cp_band_bytes(e->cp_ctx, e->ng) / 1e9, cp_hold_bytes() / 1e9);
            nohold = -1;
        }
        if (!pre_off && nohold < 0 && cp_mode && env_int("FLASH_CP_FIT", 1)) {
            for (int r = 0; r < e->ng && nofit < 0; r++) {
                size_t fr = 0, tot = 0;
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                const bool band = e->W[r]->lend_line_frac() < 1.0;
                const double bb = cp_band_bytes(e->cp_ctx, e->ng), need = cp_hold_bytes() + (band ? 0.0 : bb);
                if ((double)fr < need) {
                    nofit = e->devs[r];
                    char why[160];
                    if (band) snprintf(why, sizeof why, "%.2f GB; its band is in the KV pool", cp_hold_bytes() / 1e9);
                    else snprintf(why, sizeof why, "%.2f GB + its %.2f GB band: the KV pool is too small to lend it", cp_hold_bytes() / 1e9, bb / 1e9);
                    fprintf(stderr, "[qflash] D3 off: GPU%d has %.2f GB free after the TP rank's load, its context-parallel worker needs "
                            "%.2f GB (%s). Plain TP2 (FLASH_CP_FIT=0 tries anyway)\n", nofit, fr / 1e9, need / 1e9, why);
                } else {
                    fprintf(stderr, "[qflash] CP hybrid: GPU%d fit: %.2f GB free after the TP rank's load, %.2f GB needed (band %s)\n",
                            e->devs[r], fr / 1e9, need / 1e9, band ? "in the KV pool" : "own");
                }
            }
        }
        // (review M1: the restart below is only for a C-worker load that ran out of memory: pp_hybrid_init's only false
        // return on the D3 layout. The pre-pool gate (pre_off) already sized the pool with the hold, and nohold / nofit
        // never loaded the C workers: a plain TP2 restart would get the same pool)
        bool cw_oom = false;
        if (pre_off || nohold >= 0 || nofit >= 0 || (cw_oom = !pp_hybrid_init(e, model, pp_bounds_v, cold, prior, draft_ids))) {
            // the stage would not fit next to the TP rank (its load would abort): degrade to tp, never abort
            if (nohold >= 0 && cp_mode)
                fprintf(stderr, "[qflash] D3 off: GPU%d could not keep the context-parallel worker's %.2f GB free while the TP rank "
                        "loaded. Plain TP2\n", nohold, cp_hold_bytes() / 1e9);
            else if (nohold >= 0)
                fprintf(stderr, "[qflash] PP hybrid: no room for the prefill stage on GPU%d (its memory could not be kept free while "
                        "the TP rank loaded): the pipeline is off, every prompt prefills in tp\n", nohold);
            // [q4-i59] issue #59: the TP ranks took their expert budget with the C-worker memory held; that memory (and
            // whatever a failed C-worker load freed) is free now: it becomes expert-cache slots instead of idle VRAM, after
            // the DFlash2 D3 tap buffers are freed too (below; review L7b). D3 only (review L5: QFN's mode-A fallback unchanged)
            d3_off = cp_mode;
            d3_oom = cp_mode && cw_oom;
            const std::string k = "\"mode\": \"pp_prefill\"";
            if (const size_t at = e->par_json.find(k); at != std::string::npos)
                e->par_json.replace(at, k.size(), "\"mode\": \"tp\", \"pp_prefill\": \"off: no room for the stages\"");
        }
    }
    // [q35-dfl-rev2 L4] the DFlash2 D3 tap buffers only while D3 captures into them (none: no C workers on this layout, D3
    // off, or no capture): else their VRAM goes back
    for (Worker* w : e->W) w->dfl_d3_unused();
    if (d3_off) {
        for (Worker* w : e->W) w->ec_add_free("D3 off");
        // [q4-d3off-kvgrow] what the expert cache could not take (every expert resident, 2 x 24 GB: all of it, ~4.5 GB per
        // card) would sit idle: the KV pool was sized at load with the C workers' hold taken (alloc_state, [q35-kvauto]) and
        // cannot grow in place now (its K / V arrays carry the big-batch alias tails and the band at their ends, the scale
        // and indexer arrays are plain allocations, the slots and period counts are set). So the process starts again in
        // plain TP2 (FLASH_PAR=tp, as restart_in_pp), whose load sizes the pool with that memory: the pool of a clean
        // FLASH_PAR=tp start. Only when every card would keep >= FLASH_D3_OFF_RESTART_GB (default 1) idle and the pool is
        // VRAM-sized ([q35-kvauto]) or cold groups still read from host memory (the TP load makes more of them resident);
        // FLASH_D3_OFF_RESTART_GB=0: off (the memory stays as above). Only after a C-worker load OOM (review M1: d3_oom)
        const double rgb = env_double("FLASH_D3_OFF_RESTART_GB", 1.0);
        double idle = 1e30;
        bool gain = false;
        // (review L5: ec_uncached reads the expert-cache tables without a lock. Safe here: they are owned by the worker's
        // serving thread, which has not started yet; the only writer so far is ec_add_free just above, on this thread)
        bool vram_pool = false;
        for (Worker* w : e->W) {
            idle = std::min(idle, (double)w->idle_bytes());
            vram_pool = vram_pool || w->kv_auto();
            gain = gain || w->kv_auto() || w->ec_uncached() > 0;
        }
        if (d3_oom && rgb > 0 && gain && idle >= rgb * 1e9) {
            char m[320];
            snprintf(m, sizeof m, "D3 off (a context-parallel worker's load ran out of memory) with %.2f GB per card idle: restarting "
                     "in plain TP2 (FLASH_PAR=tp), whose load gives that memory to %s (FLASH_D3_OFF_RESTART_GB=0 keeps this start)",
                     idle / 1e9, vram_pool ? "the KV pool" : "resident expert groups");
            qe_set_load_oom_fallback(nullptr);
            restart_self("tp", "d3off", m);
        }
    }
    // [q4-vram-cw] the pipeline / context-parallel workers on a TP rank's card are this process's memory there (vram_tick)
    if (e->pph)
        for (Worker* s : e->pph->S)
            for (Worker* w : e->W)
                if (w->device() == s->device()) { w->card_peer_add(s); s->card_peer_add(w); }
    {  // issue #6: after the load nothing reads the model files' mappings except the n-gram table in disk mode (host-
        // backed expert groups, the embedding and MTP are pinned copies), yet their page cache is the newest, so the
        // kernel would evict the table's pages first (disk mode: FLASH_NGRAM_PIN=0 or the host-RAM plan). Page the
        // files out, except a file whose mapping the engine still reads (the table in disk mode / FLASH_NGRAM_HMM=1,
        // decided by address). FLASH_WEIGHTS_COLD=0 keeps the page cache.
        if (env_int("FLASH_WEIGHTS_COLD", 1)) {
            auto in_use = [e](const void* base, size_t n) {
                const char *b = (const char*)base, *x = b + n;
                for (const uint8_t* q : e->ht.ngram8) if ((const char*)q >= b && (const char*)q < x) return true;
                for (const bf16* q : e->ht.ngram) if ((const char*)q >= b && (const char*)q < x) return true;
                return false;
            };
            const double t0 = secs();
            const long long c0 = meminfo_cached();
            PageOut o = e->st.page_out(in_use);
            const PageOut om = e->mst.page_out(in_use);
            o.dropped += om.dropped;
            o.requested += om.requested;
            o.measured = o.measured && om.measured;
            if (e->checkpoint.has_manifest && e->checkpoint.ngram.mapped_bytes() > 0) {
                const PageOut on = e->checkpoint.ngram.page_out(in_use);
                o.dropped += on.dropped;
                o.requested += on.requested;
                o.measured = o.measured && on.measured;
            }
            if (o.measured)
                fprintf(stderr, "[qflash %.0fs] model files: %.1f GB of page cache paged out in %.1f s (FLASH_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.dropped / 1e9, secs() - t0);
            else  // (files of another user: the kernel reports their cache state only to the owner)
                fprintf(stderr, "[qflash %.0fs] model files: page-out of %.1f GB requested in %.1f s, host page cache %.1f GB smaller "
                        "(FLASH_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.requested / 1e9, secs() - t0, (c0 - meminfo_cached()) / 1e9);
        }
    }
    if (e->comm.dcal && (e->ppb || !e->comm.p2p)) {  // mode B: the stages have their own 1-card comms (review L4)
        if (e->ppb) fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
        else fprintf(stderr, "[comm] decode collectives: no calibration (no peer access), pinned host memory\n");
        comm_free_decode_host(e->comm);
        e->comm.dcal = false;
    }
    if (!e->ppb) Worker::fast_ar_init(e->W.data(), e->ng);
    if (e->comm.dcal)  // (expert split, context and slots in the cache key: they change the decode step)
        decode_calibrate(e, model_dir, std::string("split ") + (split_s ? split_s : "") + " ctx " + std::to_string(e->ctx) +
                                           " slots " + std::to_string(e->sl.size()) +
                                           (e->checkpoint.format == flash::WeightFormat::Int8 ? " w8" : "") +
                                           (e->W[0]->kv_int8() ? " kv8i" : "") +
                                           conf_key(e->W[0]));  // (qfn_confk review R4, rel136_fixes L4: the verify widths differ)
    qe_set_load_oom_fallback(nullptr);  // (the load is over: from here a stop stays a stop)
    if (!e->ppb) {  // #19: the decode path, known now, next to the mode line's other paths
        auto nm = [&](int x) { return !e->comm.p2p || x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
        const int d0 = e->dc_path[0] >= 0 ? e->dc_path[0] : e->comm.dxfer, d1 = e->dc_path[1] >= 0 ? e->dc_path[1] : d0;
        fprintf(stderr, "[qflash] parallel mode %s, decode collectives: single sequence %s, batched %s\n", e->pph ? "pp_prefill" : "tp", nm(d0), nm(d1));
        if (e->par_json.size() > 1)
            e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"decode_collectives\": {\"single\": \"" + nm(d0) + "\", \"batched\": \"" + nm(d1) + "\"}}";
    }
    e->dk_init(model);
    if (!e->ppb && flash_ng::RowsAhead::enabled() && env_int("FLASH_PFB", 1) != 0) {  // (pinned rows for base batches now)
        ra_make(e);
        e->ra->reserve(e->W[0]->pf_batch_base());
    }
    qe_memp::Monitor::get().start();  // (runtime host-memory pressure: sampled from now on, memory_pressure.h)
    // Start CPU cold-expert lane AFTER startup weight/table loading so parallel NVMe I/O uses 100% of host CPUs.
    // Dedicated TP worker threads (ranks 1..ng-1) and CPU lane workers apply portable core placement; rank 0 runs
    // on the caller/Python thread and stays unpinned alongside OS/HTTP/CUDA/background threads (generalizations.md §2).
    Worker::cpu_lane_init(e->W.data(), e->ng);
    if (!e->ppb && e->W[0]->cpu_lane_on()) {
        e->job = [&](int r) { if (r > 0) e->W[r]->pin_gpu_thread(); };
        e->run("cpu_pin");
    }
    // (issue #90: the seats and the KV placement too, as /v1/models max_num_seqs / kv_cache (qe_num_slots, qe_kv_in_ram); with
    // dynamic slots the seat count is the most that run at once. Scripts match the "ready, context N" prefix: keep it first)
    fprintf(stderr, "[qflash %.0fs] ready, context %d, max seats %d, kv %s\n", secs(), e->ctx,
            e->batch_api ? (int)e->sl.size() : 1, e->W[0]->kv_stream() ? "ram" : "vram");
    e->n_dgrow = e->n_dreuse = e->n_dqueue = e->n_dfree = 0;  // [dyn-slots-r1] (the decode calibration's starts are not counted)
    for (Worker* w : e->W) w->ss_claim_n_ = 0, w->ss_claim_us_ = 0, w->ss_claim_max_us_ = 0, w->ss_claim_drop_ = 0;  // ([dyn-slots-r1fix] review L2: nor its claims)
    e->a_peak = e->claimed_n();
    e->dyn_serving = true;
    for (Worker* w : e->W) w->set_serving();  // (the whole load done: the VRAM-pressure check and serving-time reclaims start)
    if (e->pph)
        for (Worker* w : e->pph->S) w->set_serving();
    ng_guard.ok = true;  // the engine is live: the guard stands down
    return e;
}
void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split_s) {
    try {
        return qe_create_body(model_dir, devices, max_t, split_s);
    } catch (const std::exception& ex) {
        fprintf(stderr, "qflash: engine start failed: %s\n", ex.what());
        fflush(stderr);
        return nullptr;
    } catch (...) {
        fprintf(stderr, "qflash: engine start failed: unknown error\n");
        fflush(stderr);
        return nullptr;
    }
}

void qe_destroy(void* p) {
    FE* e = (FE*)p;
    if (!e) return;
    if (e->bin) e->bdrop();  // [qfn-bdec4-ahead] (a batched step launched ahead: waited for, kept nothing)
    for (Worker* w : e->W) if (w) { w->epf_report(); w->epf_free(); w->cpu_lane_stop(); w->fast_ar_stop(); }  // [qfn2-pf-p1]
    if (env_str("FLASH_RTRACE") && env_int("FLASH_RTRACE_CAPI", 0))  // [qfn2-pf-p1]
        for (Worker* w : e->W) if (w) w->rtrace_dump(env_str("FLASH_RTRACE"));
    e->hpool.stop();  // [q35-exit-race] the archive pool's pinning thread ends before anything is torn down
    if (e->dk_load) {  // (its blobs and fd belong to the read thread until it ends)
        e->dk_load->th.join();
        e->dk_load.reset();
    }
    e->dk.reset();  // the queued files are written first
    e->ng_unpin_stop = true;
    if (e->ng_unpin_th.joinable()) e->ng_unpin_th.join();
    e->drain();
    e->pp_drop();
    for (auto& x : e->pfs) e->ppb_quiesce(x.slot, true);
    if (e->ra) e->ra->stop();
    e->quit.store(true);
    e->bump_go();  // wakes the sleeping rank workers (they see quit before they take a job)
    for (auto& t : e->pool) t.join();
    if (e->mon.joinable()) e->mon.join();
    if (e->ppb) qe_drv::async_steps().fetch_sub(1);  // (review N2: a later TP engine in this process is gated again)
    for (Worker* w : e->W) if (w) w->dt_stop();  // [disk-tier-r23fix] (review M6) its threads, pinned slabs and descriptors
    for (Worker* w : e->W) if (w) w->ngram_stop();
    if (e->pph)
        for (Worker* w : e->pph->S) if (w) w->ngram_stop();
    for (Worker* w : e->W) if (w) w->free_head_host();  // [q35-rev-m4] the two-stage head's pinned rows (~1 GB)
    // GPU memory is released at process exit
}

int qe_max_context(void* p) { return ((FE*)p)->ctx; }
int qe_vocab(void*) { return VOCAB; }
