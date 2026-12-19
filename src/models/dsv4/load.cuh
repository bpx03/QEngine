// DSV4 engine: create(). Lines 3283-5740 of src/dsv4/dsv4.cu before the R5 split.
// Holds: create() head (options, pack meta, peer setup); its body continues in load_cards.cuh, load_layers.cuh, load_slots.cuh, load_host.cuh.
// A piece of engine.cu, included there inside namespace dsv4 after load_util.cuh; not a standalone header.
// DSV4_NC (engine_plan.h card_count): the CUDA device of every rank, checked before anything is loaded; empty = DSV4_NC is
// unset (the first three cards, checked where they always were). Throws with the reason when the box cannot run it.
static std::vector<int> pick_cards(const Options& o) {
    const char* v = getenv("DSV4_NC");   // cards: 3 (default) or 4 (opt-in)
    if (!v || !*v) return {};
    int nvis = 0;
    if (cudaGetDeviceCount(&nvis) != cudaSuccess) nvis = 0;
    cudaGetLastError();
    // test hook DSV4_TEST_DEVS=0,0,1,2: rank k on device DEVS[k], a device may repeat (4 ranks on 3 cards: correctness
    // only, never speed); it needs fixed pools (DSV4_TEST_POOL_SLOTS): ranks of one card cannot share its free VRAM
    std::vector<int> dev;
    const char* td = getenv("DSV4_TEST_DEVS");   // test: the device of each rank, repeats allowed
    if (td && *td && !getenv("DSV4_TEST_POOL_SLOTS")) throw CardsRefused("DSV4_TEST_DEVS needs DSV4_TEST_POOL_SLOTS");
    if (td && *td)
        for (const char* p = td; *p;) {
            char* e = nullptr;
            const long d = strtol(p, &e, 10);
            if (e == p || d < 0 || d >= nvis) throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": not a list of visible devices");
            dev.push_back((int)d);
            p = *e == ',' ? e + 1 : e;
            if (*e && *e != ',') throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": not a list of visible devices");
        }
    std::string err;
    const int nc = card_count(v, dev.empty() ? nvis : (int)dev.size(), err);
    if (!nc) throw CardsRefused(err);
    if (dev.empty())
        for (int k = 0; k < nc; k++) dev.push_back(k);
    if ((int)dev.size() != nc) throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": DSV4_NC entries needed");
    if (td && *td) {
        std::fill(g_xg_ranks, g_xg_ranks + MAXCARDS, 0);
        if (getenv("DSV4_NOASTAGE")) throw CardsRefused("DSV4_TEST_DEVS does not work with DSV4_NOASTAGE");
        for (int d : dev) {
            if (d >= MAXCARDS) throw CardsRefused("DSV4_TEST_DEVS: device numbers below 8 only");
            g_xgate |= ++g_xg_ranks[d] > 1;
        }
    }
    if (nc == 3) return dev;
    const std::string w = "DSV4_NC=" + std::to_string(nc);
    if (o.gguf_model.empty()) throw CardsRefused(w + " runs a GGUF model set only (--gguf DIR)");
    if (!o.asplit) throw CardsRefused(w + " needs the attention split (no --asplit 0)");
    if (nc == 6 && getenv("DSV4_NOP2P"))
        throw CardsRefused(w + " exchanges card to card only: unset DSV4_NOP2P (the host-memory exchange is for up to four cards)");
    return dev;
}
// dsv4_run --check-devices: what pick_cards()/create() will find on this box, without loading anything: the visible
// card count against DSV4_NC, every rank (name, PCI address) and every directed peer link. DSV4_NC=6 needs the whole
// mesh; up to four cards can still exchange through pinned host memory. False = the start would be refused.
bool check_devices() {
    int nvis = 0;
    const cudaError_t e = cudaGetDeviceCount(&nvis);
    if (e != cudaSuccess) {
        logf_("check-devices: cudaGetDeviceCount: %s\n", cudaGetErrorString(e));
        return false;
    }
    std::string err;
    const int nc = card_count(getenv("DSV4_NC"), nvis, err);
    if (!nc) {
        logf_("check-devices: %s\n", err.c_str());
        return false;
    }
    const bool nop2p = getenv("DSV4_NOP2P") != nullptr;
    if (nc == 6 && nop2p) {
        logf_("check-devices: DSV4_NC=6 with DSV4_NOP2P: six ranks exchange card to card only\n");
        return false;
    }
    int missing = 0;
    for (int k = 0; k < nc; k++) {
        cudaDeviceProp p{};
        char bus[64] = "?";
        if (cudaGetDeviceProperties(&p, k) != cudaSuccess) snprintf(bus, sizeof bus, "unknown card %d", k);
        else if (cudaDeviceGetPCIBusId(bus, sizeof bus, k) != cudaSuccess) bus[0] = '?';
        logf_("rank %d: %s, sm_%d%d, PCI %s\n", k, p.name, p.major, p.minor, bus);
        for (int j = 0; j < nc; j++) {
            if (j == k) continue;
            int ok = 0;
            if (nop2p || cudaDeviceCanAccessPeer(&ok, k, j) != cudaSuccess || !ok) {
                missing++;
                logf_("  peer %d -> %d: no direct access\n", k, j);
            }
        }
    }
    const int want = nc * (nc - 1);
    logf_("check-devices: %d GPUs visible, DSV4_NC runs %d ranks: %d of %d directed peer links%s\n", nvis, nc,
          want - missing, want, nop2p ? " (DSV4_NOP2P: none)" : "");
    cudaGetLastError();
    if (missing && nc == 6) {
        logf_("check-devices: DSV4_NC=6 needs every link (no host-memory exchange at six ranks): refused\n");
        return false;
    }
    if (missing) logf_("check-devices: the missing links cost the host-memory exchange (slower)\n");
    return true;
}
// More than 3 cards: the exchange between every ordered pair proven before the model loads, so a board that corrupts or
// drops traffic (IOMMU, ACS, a bad riser) is refused instead of answering wrongly. Three rounds, all cards at once in each
// step: every card copies 4 MB to each other one (staged by the driver without peer access). With `peer` it also stores its
// pattern into all others (k_xpush_n, decode's 16-byte stores) and reads the others' memory with a kernel (as the prefill
// sums do). With `host` the same stores go to pinned host memory, from where every other card pulls them (k_xpull_n). Then
// every card copies from each other one. The bytes are compared on the host. "" = fine, else the reason. A step that does not finish within 20 s is a reason too.
static std::string xcheck_cards(const std::vector<int>& dev, bool peer, bool host) {
    constexpr int W = 1 << 14, WT = 3 * W;          // words per pair, payload u32
    const size_t wb = (size_t)W * 16, cb = (size_t)4 << 20;
    const int nc = (int)dev.size();
    const std::string hint = peer ? ". Peer access between the cards does not work reliably on this machine (check IOMMU / ACS and the "
                                    "driver); DSV4_NOP2P=1 exchanges through host memory instead"
                                  : ". The exchange between the cards through host memory does not work reliably on this machine";
    const std::string hhint = peer ? ". The exchange through pinned host memory does not work reliably on this machine; unset DSV4_XRING" : hint;
    std::string cur = hint;   // the advice for the step that runs
    uint4* hb = nullptr;   // [sender][W], pinned
    std::vector<uint32_t*> src(nc, nullptr);
    std::vector<uint8_t*> rx(nc, nullptr);            // [sender][wb + cb]
    std::vector<cudaEvent_t> ev(nc, nullptr);
    std::string bad;
    auto nm = [&](int k) { return "card " + std::to_string(dev[k]); };
    auto pat = [](int round, int k, size_t i) { return (uint32_t)((i + 1) * 2654435761u) ^ (uint32_t)(k * 0x11111111u + round * 0x01010101u); };
    auto ok = [&](cudaError_t e, const std::string& what) {
        if (e != cudaSuccess && bad.empty()) bad = what + ": " + cudaGetErrorString(e) + cur;
        return bad.empty();
    };
    auto finish = [&](const char* what) {   // every card idle, or the reason
        for (int k = 0; k < nc && bad.empty(); k++) ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaEventRecord(ev[k]), nm(k));
        const auto t0 = clk::now();
        for (int k = 0; k < nc && bad.empty(); k++)
            for (cudaError_t e; (e = cudaEventQuery(ev[k])) != cudaSuccess;) {
                if (e != cudaErrorNotReady) { ok(e, std::string("exchange test (") + what + ") on " + nm(k)); break; }
                if (ms_since(t0) > 20000) {
                    bad = std::string("exchange test (") + what + ") on " + nm(k) + " did not finish within 20 s" + cur;
                    break;
                }
                usleep(100);
            }
        return bad.empty();
    };
    std::vector<uint32_t> h(cb / 4), g(std::max(wb, cb) / 4);
    // n u32 at p (card j) against want(i); stored words get a few tries, 5 ms apart: a posted store may
    // land a little after its card is idle, and decode waits for its tag. A copy gets one: the engine trusts its event
    auto same = [&](int j, const void* p, size_t n, auto want, const std::string& what, int tries = 1) {
        size_t wrong = 0;
        if (!bad.empty() || !ok(cudaSetDevice(dev[j]), nm(j))) return false;
        for (int t = 0; t < tries; t++) {
            if (!ok(cudaMemcpy(g.data(), p, n * 4, cudaMemcpyDeviceToHost), what)) return false;
            wrong = 0;
            for (size_t i = 0; i < n; i++) wrong += g[i] != want(i);
            if (!wrong) return true;
            if (t + 1 < tries) usleep(5000);
        }
        bad = what + ": " + std::to_string(wrong) + " of " + std::to_string(n) + " values of the exchange test are wrong" + cur;
        return false;
    };
    auto pairs = [&](auto fn) {
        for (int j = 0; j < nc; j++)
            for (int k = 0; k < nc && bad.empty(); k++)
                if (j != k) fn(j, k, rx[j] + (size_t)k * (wb + cb), nm(k) + " -> " + nm(j));
    };
    for (int k = 0; k < nc && bad.empty(); k++) {
        ok(cudaSetDevice(dev[k]), nm(k));
        ok(cudaMalloc(&src[k], std::max<size_t>((size_t)WT * 4, cb)), nm(k) + " test buffer");
        ok(cudaMalloc(&rx[k], (wb + cb) * nc), nm(k) + " test buffer");
        ok(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming), nm(k) + " test event");
    }
    if (host && bad.empty()) ok(cudaHostAlloc((void**)&hb, wb * nc, cudaHostAllocPortable | cudaHostAllocMapped), "pinned test buffer");
    auto seg = [&](void* p) {   // one row of WT u32 at p
        XSeg s{};
        s.p[0] = (uint32_t*)p;
        s.ld[0] = s.w[0] = WT;
        s.rmask[0] = -1;
        s.nr[0] = 1;
        s.nseg = 1;
        s.wpr = W;
        s.tot = WT;
        return s;
    };
    for (int round = 0; round < 3 && bad.empty(); round++) {
        const unsigned tag = 0x5a000001u + round;
        for (int k = 0; k < nc && bad.empty(); k++) {
            for (size_t i = 0; i < h.size(); i++) h[i] = pat(round, k, i);
            ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaMemcpy(src[k], h.data(), cb, cudaMemcpyHostToDevice), nm(k) + " test pattern");
        }
        for (int k = 0; k < nc && bad.empty(); k++) {   // the senders write
            if (!ok(cudaSetDevice(dev[k]), nm(k))) break;
            XDst d{}, dh{};
            for (int j = 0; j < nc; j++)
                if (j != k) d.p[d.n++] = (uint4*)(rx[j] + (size_t)k * (wb + cb));
            if (peer) k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, d, tag);
            if (host) {
                dh.p[dh.n++] = hb + (size_t)k * W;
                k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, dh, tag);
            }
            ok(cudaGetLastError(), "exchange test on " + nm(k));
            for (int j = 0; j < nc && bad.empty(); j++)
                if (j != k) ok(cudaMemcpyAsync(rx[j] + (size_t)k * (wb + cb) + wb, src[k], cb, cudaMemcpyDefault, 0), nm(k) + " -> " + nm(j));
        }
        if (!finish("writes")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            if (peer) same(j, p, (size_t)W * 4, [&](size_t i) { return i % 4 == 3 ? tag : pat(round, k, i / 4 * 3 + i % 4); }, pr + ", stored words", 20);
            same(j, p + wb, cb / 4, [&](size_t i) { return pat(round, k, i); }, pr + ", copied by the sender");
        });
        cur = hhint;
        for (int k = 0; k < nc && host && bad.empty(); k++) {   // the words in host memory: seen by the CPU first (a card polling
            size_t wrong = 0;                                    // for a word that never came would trap after 20 s) ..
            for (int t = 0; t < 20; t++) {
                const volatile uint32_t* q = (const volatile uint32_t*)(hb + (size_t)k * W);
                wrong = 0;
                for (size_t i = 0; i < (size_t)W * 4; i++) wrong += q[i] != (i % 4 == 3 ? tag : pat(round, k, i / 4 * 3 + i % 4));
                if (!wrong) break;
                usleep(5000);
            }
            if (wrong) bad = nm(k) + " -> host memory: " + std::to_string(wrong) + " values of the exchange test are wrong" + hhint;
        }
        for (int j = 0; j < nc && host && bad.empty(); j++) {   // .. then pulled by every other card
            if (!ok(cudaSetDevice(dev[j]), nm(j))) break;
            XSrcs x{};
            for (int k = 0; k < nc; k++)
                if (k != j) {
                    x.m[x.n].g = seg(rx[j] + (size_t)k * (wb + cb));
                    x.m[x.n].src = hb + (size_t)k * W;
                    x.m[x.n].b0 = x.n * (W / 128);
                    x.n++;
                }
            k_xpull_n<<<x.n * (W / 128), 128>>>(x, 1, tag);
            ok(cudaGetLastError(), "exchange test on " + nm(j));
        }
        if (!finish("host memory")) break;
        if (host)
            pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
                same(j, p, WT, [&](size_t i) { return pat(round, k, i); }, pr + ", through host memory");
            });
        cur = hint;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {   // the receivers read: a kernel (inverted: other bytes
            if (!ok(cudaSetDevice(dev[j]), nm(j))) return;              // than the copy before and after it)
            // (without peer access: this card's own copy, only to change the bytes for the next step)
            k_xread_inv<<<cdiv(cb / 4, 256), 256>>>((uint32_t*)(p + wb), peer ? src[k] : (uint32_t*)(p + wb), cb / 4);
            ok(cudaGetLastError(), pr + ", read by a kernel");
        });
        if (!finish("kernel reads")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            same(j, p + wb, cb / 4, [&](size_t i) { return ~pat(round, k, i); }, pr + ", read by a kernel");
        });
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            if (ok(cudaSetDevice(dev[j]), nm(j))) ok(cudaMemcpyAsync(p + wb, src[k], cb, cudaMemcpyDefault, 0), pr + ", copied by the receiver");
        });
        if (!finish("copies by the receiver")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            same(j, p + wb, cb / 4, [&](size_t i) { return pat(round, k, i); }, pr + ", copied by the receiver");
        });
    }
    // last, the reader first, as in decode: one card polls, then the others store. (A 16-byte store that reached a reader in two
    // parts would show here; the rounds above have proven that the words arrive, so the poller does not wait for ever. One
    // card at a time: no card polls on one stream while it owes words on another, which decode never does either.)
    for (int j = 0; j < nc && host && bad.empty() && !g_xgate; j++) {   // (not with two ranks on one card, DSV4_TEST_DEVS)
        cur = hhint;
        const unsigned tag = 0x5a000010u + j;
        for (int k = 0; k < nc && bad.empty(); k++) {
            for (size_t i = 0; i < h.size(); i++) h[i] = pat(9 + j, k, i);
            ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaMemcpy(src[k], h.data(), cb, cudaMemcpyHostToDevice), nm(k) + " test pattern");
        }
        if (!bad.empty() || !ok(cudaSetDevice(dev[j]), nm(j))) break;
        XSrcs x{};
        for (int k = 0; k < nc; k++)
            if (k != j) {
                x.m[x.n].g = seg(rx[j] + (size_t)k * (wb + cb));
                x.m[x.n].src = hb + (size_t)k * W;
                x.m[x.n].b0 = x.n * (W / 128);
                x.n++;
            }
        k_xpull_n<<<x.n * (W / 128), 128>>>(x, 1, tag);
        ok(cudaGetLastError(), "exchange test on " + nm(j));
        usleep(1000);   // (the reader polls before the first word is stored)
        for (int k = 0; k < nc && bad.empty(); k++) {
            if (k == j || !ok(cudaSetDevice(dev[k]), nm(k))) continue;
            XDst dh{};
            dh.p[dh.n++] = hb + (size_t)k * W;
            k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, dh, tag);
            ok(cudaGetLastError(), "exchange test on " + nm(k));
        }
        if (!finish("polling host memory")) break;
        for (int k = 0; k < nc && bad.empty(); k++)
            if (k != j) same(j, rx[j] + (size_t)k * (wb + cb), WT, [&](size_t i) { return pat(9 + j, k, i); }, nm(k) + " -> " + nm(j) + ", polled in host memory");
    }
    if (!bad.empty()) return bad;   // nothing is freed: a card may still be busy and a free would wait for it; the callers exit
    for (int k = 0; k < nc; k++) {
        if (cudaSetDevice(dev[k]) != cudaSuccess) continue;
        if (ev[k]) cudaEventDestroy(ev[k]);
        if (src[k]) cudaFree(src[k]);
        if (rx[k]) cudaFree(rx[k]);
    }
    if (hb) cudaFreeHost(hb);
    cudaGetLastError();
    return bad;
}
Engine* create(const Options& opt) {
    auto t0 = clk::now();
    const std::vector<int> devs = pick_cards(opt);
    std::string ldtl_s;   // R24 [dsv4-r24-load]: elapsed seconds at the load steps (one log line)
    auto ldtl = [&](const char* what) {
        char b[96];
        snprintf(b, sizeof b, "%s%s %.1f", ldtl_s.empty() ? "" : ", ", what, ms_since(t0) / 1e3);
        ldtl_s += b;
    };
    Engine* E = new Engine();
    E->o = opt;
    E->ds_plain = true;   // R19: the first sequence starts with plain measuring steps too (reset() sets it for the next ones)
    const Options& o = E->o;
    // checkpoint, or (release prep [dsv4-rel-gguf]) the GGUF model: its tensors under the checkpoint's names, the
    // derived data in the cache dir (o.packed points there)
    if (!o.gguf_model.empty()) {
        gm_prepare(E);
        // [dsv4-rel-q8]: qr travels as fp32 (bf16 qr is exact only for FP8-rounded values, which Q8_0 weights do not see)
        E_qrb_off = true;
    }
    else {
        if (E->o.ckpt.empty() && getenv("DSV4_CKPT")) E->o.ckpt = getenv("DSV4_CKPT");   // (no private default path)
        DCHECK(!o.ckpt.empty(), "no model: --gguf <Maya-S dir> (or a checkpoint: --ckpt <dir> / DSV4_CKPT)");
    }
    if (o.gguf_model.empty())
        for (int i = 1; i <= 48; i++) {
            char nm[64];
            snprintf(nm, sizeof nm, "/model-%05d-of-00048.safetensors", i);
            E->stf.open(o.ckpt + nm);
        }
    SafeTensors& st = E->stf;
    ldtl("gguf/ckpt open");   // R24 [dsv4-r24-load] load timeline
    // pack meta
    Json pk = Json::parse(rd_file(o.packed + "/pack.json"));
    const int hot_conv = (int)pk["hot"].i();
    Json cbj = Json::parse(rd_file(o.packed + "/codebooks.json"));
    const char* cbn[5] = {"cb3g128", "cb2g128", "eg2", "eg3", "eg4"};
    const int cbk[5] = {8, 4, 4, 8, 16};
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < cbk[i]; j++) E->cb[i][j] = (float)cbj[cbn[i]][j].f();
    // usage ranks (pack.json carries the converter's ranking: rank[l][e])
    for (int l = 0; l < NL; l++) {
        E->L[l].rank.resize(NE);
        E->L[l].hfmt.resize(NE);
        for (int e = 0; e < NE; e++) {
            E->L[l].rank[e] = (int)pk["rank"][l][e].i();
            E->L[l].hfmt[e] = (int8_t)pk["fmt"][l][e].i();
        }
        E->L[l].ratio = ratio_of(l);
        E->L[l].lid = l;
    }
    {   // packs with FP4 host copies (B / C): the dynamic tier reassigns FP4 slots (no cb3 pool)
        bool fp4h = false;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) fp4h |= E->L[l].hfmt[e] == XF_FP4;
        if (fp4h && E->o.dyn) {
            E->dyn_fp4 = true;
            logf_("pack has FP4 host experts: dynamic tier over the FP4 slots\n");
        }
        // R16: a Maya-budget pack (every host expert M23): the pool holds M23 copies; no other codebook format beside it
        int nm23 = 0, ncb = 0;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) {
                nm23 += E->L[l].hfmt[e] == XF_M23;
                ncb += E->L[l].hfmt[e] == XF_CB3 || E->L[l].hfmt[e] == XF_CB2;
            }
        if (nm23) {
            DCHECK(!ncb && !fp4h, "an M23 pack takes no cb3 / cb2 / FP4 host experts beside it (%d / %d)", ncb, (int)fp4h);
            E->pfmt = XF_M23;
            E->m23conv = pk.has("convert") && pk["convert"].str == "m23";
            for (int i = 0; i + 1 < 8; i++) DCHECK(E->cb[0][i] < E->cb[0][i + 1], "cb3 codebook not ascending");   // review r16 L7
            for (int i = 0; i + 1 < 4; i++) DCHECK(E->cb[1][i] < E->cb[1][i + 1], "cb2 codebook not ascending");
            logf_("pack: %d experts in M23 (Maya byte budget: w1 / w3 cb2g128 + w2 cb3g128, %.3f MB each)%s\n", nm23,
                  expert_bytes(XF_M23) / 1e6, E->m23conv ? ", converted from the checkpoint at load" : "");
            if (E->o.band_cb3) { logf_("warning: --band-cb3 with an M23 pack: band off\n"); E->o.band_cb3 = 0; }
            if (E->o.dspark) logf_("warning: DSpark with an M23 pack is not measured (drafter stays FP4 / cb3)\n");
        }
        if (!E->o.gguf_dir.empty()) {   // R16 [dsv4-gguf-iq]: M23 pack metadata, expert bytes from the GGUF
            DCHECK(nm23 && E->o.dyn, "--gguf-experts needs an M23 pack (every expert a host format) and the dynamic tier");
            gg_setup(E, E->o.gguf_dir);
        }
    }
    ldtl("pack meta");   // R24 [dsv4-r24-load] load timeline
    // ---- layer split by memory (estimate): per-layer non-expert bytes + hot experts of the converter's set
    int ndev = 0;
    DCK(cudaGetDeviceCount(&ndev));
    DCHECK(ndev >= 3 || !devs.empty(), "need 3 GPUs, have %d", ndev);
    const int NC = devs.empty() ? 3 : (int)devs.size();
    E->cards.resize(NC);
    const size_t XB = expert_bytes(XF_FP4);
    std::vector<double> lb(NL), lb0(NL);   // lb0: non-expert part only
    for (int l = 0; l < NL; l++) {
        double b = 175e6 + kv_bytes(o, true) + (is_kv_src(l) ? 22e6 : 0) + (is_idx_src(l) ? 6e6 : 0);
        if (is_engram(l)) b += 157e6 + 4 * D * 4;
        lb0[l] = b;
        int nh = 0;
        for (int e = 0; e < NE; e++) nh += E->L[l].rank[e] < hot_conv;
        b += (double)nh * XB;
        lb[l] = b;
    }
    for (int k = 0; k < NC; k++) {
        const int dev = devs.empty() ? k : devs[k];
        DCK(cudaSetDevice(dev));
        DCK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));   // lowest latency for the per-layer routing wait
        DCK(cudaFree(0));
        E->cards[k].dev = dev;
    }
    {   // [dsv4-vram-headroom] a card where another process already holds VRAM (a desktop: compositor, browser, ...)
        // sees that use grow after the load, and the step path still allocates lazily there (cuBLAS workspace, kernel
        // modules on first use): with only the reserve left, a desktop's growth made the first long prefill abort in
        // cuBLAS. Such a card may keep DSV4_DISPLAY_RESERVE_GB more (opt-in, default 0). Foreign use = the card's used bytes minus
        // the smallest used bytes over the cards (each holds just our new context here); >= 256 MB counts
        const char* dr = getenv("DSV4_DISPLAY_RESERVE_GB");   // extra GB left free on a card other processes use (0 = off)
        const double xg = dr && *dr ? std::max(0.0, atof(dr)) : 0.0;   // opt-in: the VRAM guard handles a shortage (measured: 0.5 GB costs card 1 40 slots, code -7.6 %)
        size_t used[MAXCARDS] = {}, umin = SIZE_MAX;
        for (int k = 0; k < NC; k++) {
            size_t fr = 0, to = 0;
            DCK(cudaSetDevice(E->cards[k].dev));
            DCK(cudaMemGetInfo(&fr, &to));
            used[k] = to - fr;
            umin = std::min(umin, used[k]);
        }
        for (int k = 0; k < NC; k++) {
            const size_t fo = used[k] - umin;
            E->cards[k].keep_extra = fo >= ((size_t)256 << 20) ? (size_t)(xg * 1e9) : 0;
            if (E->cards[k].keep_extra)
                logf_("card %d: %.2f GB held by other processes (a desktop?): %.2f GB more VRAM left free for their growth "
                      "(DSV4_DISPLAY_RESERVE_GB)\n", E->cards[k].dev, fo / 1e9, E->cards[k].keep_extra / 1e9);
        }
    }
    bool p2p_fail = false;
    // release prep: DSV4_NOP2P=1 = a stock driver (no peer access enabled at all; the driver stages cross-card copies)
    const bool nop2p = getenv("DSV4_NOP2P") != nullptr;
    if (nop2p) logf_("DSV4_NOP2P: peer access not enabled (stock-driver behaviour)\n");
    auto can_peer = [&](int k, int j) {
        int ok = 0;
        const int dk = E->cards[k].dev, dj = E->cards[j].dev;
        return !nop2p && (dk == dj || (cudaDeviceCanAccessPeer(&ok, dk, dj) == cudaSuccess && ok));
    };
    for (int k = 0; k < NC; k++) {   // review L15: direct peer copies (hand-offs, compressed-row broadcasts)
        DCK(cudaSetDevice(E->cards[k].dev));
        for (int j = 0; j < NC; j++) {
            if (E->cards[j].dev != E->cards[k].dev && can_peer(k, j)) {
                cudaError_t e = cudaDeviceEnablePeerAccess(E->cards[j].dev, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    logf_("peer %d -> %d: %s\n", k, j, cudaGetErrorString(e));
                    p2p_fail = true;   // review r8 L6: the splits need it (a store would fault)
                }
                cudaGetLastError();
            }
        }
    }
    const char* xr = getenv("DSV4_XRING");   // 4 cards with peer access: the decode rings in card (vram, default) or host memory
    if (xr && *xr && NC <= 3) logf_("warning: DSV4_XRING ignored (it acts with DSV4_NC=4)\n");
    if (NC == 3 && getenv("DSV4_TEST_XCHECK")) {   // test: the start-up test of 4 cards on three real ones
        bool peer = !p2p_fail;
        for (int k = 0; k < NC; k++)
            for (int j = 0; j < NC; j++) peer = peer && (j == k || can_peer(k, j));
        const std::string why = xcheck_cards(devs, peer, true);
        logf_("DSV4_TEST_XCHECK: 3 cards (%s): %s\n", peer ? "peer access and host memory" : "host memory", why.empty() ? "exchange test passed" : why.c_str());
        if (!why.empty()) throw CardsRefused(why);
    }
    if (NC > 3) {
        g_fatal_E = E;
        dsv4_on_fatal = cards_fatal;
        const auto tx = clk::now();
        logf_("%d cards (DSV4_NC): testing the exchange between all pairs\n", NC);
        bool peer = !p2p_fail;
        for (int k = 0; k < NC; k++)
            for (int j = 0; j < NC; j++) peer = peer && (j == k || can_peer(k, j));
        if (xr && *xr && peer) {
            if (strcmp(xr, "host") && strcmp(xr, "vram")) logf_("warning: DSV4_XRING=%s ignored (host or vram)\n", xr);
            else E->xring_host = !strcmp(xr, "host");
        } else if (xr && *xr) logf_("warning: DSV4_XRING ignored: without peer access the decode rings are in host memory\n");
        const bool host = !peer || E->xring_host;
        const std::string why = xcheck_cards(devs, peer, host);
        if (!why.empty()) throw CardsRefused("DSV4_NC=" + std::to_string(NC) + " refused: " + why);
        logf_("%d cards (DSV4_NC): exchange test passed between all %d pairs (%s, %.0f ms)\n", NC, NC * (NC - 1) / 2,
              peer ? (host ? "peer access and host memory" : "peer access") : "host memory", ms_since(tx));
        if (E->xring_host && !getenv("DSV4_NOLLGATE")) {
            const int one = 1;   // one poller per block on host words, as without P2P
            for (auto& c : E->cards) {
                DevGuard dg(c.dev);
                DCK(cudaMemcpyToSymbol(c_llgate, &one, sizeof one));
            }
        }
        if (E->xring_host) logf_("decode exchange rings in pinned host memory (DSV4_XRING=host)\n");
    }
    if (o.asplit) {   // R8: the attention split needs direct stores between every pair of cards
        bool all = true;
        for (int k = 0; k < NC; k++)
            for (int j = 0; j < NC; j++) {
                if (j != k && !can_peer(k, j)) all = false;
            }
        E->asplit = all && !p2p_fail;
        // (GGUF pool mode only: its splits exchange through LL12 receive words and staged copies alone)
        if (NC == 6 && !E->asplit)   // six ranks run card to card only: no host-memory fallback, refuse before the load
            throw CardsRefused("DSV4_NC=6 needs CUDA peer access between every pair of the six cards (" +
                               std::to_string(NC * (NC - 1)) + " directed links): refused, no host-memory fallback");
        E->hostx = !E->asplit && NC >= 3 && !o.gguf_dir.empty() && !getenv("DSV4_NOHOSTX");
        if (E->hostx) E->asplit = true;
        if (E->hostx && !getenv("DSV4_NOLLGATE")) {   // [dsv4-rel-pollbo]: one poller per block on host words
            const int one = 1;
            for (int k = 0; k < NC; k++) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaMemcpyToSymbol(c_llgate, &one, sizeof one));
            }
        }
        if (NC > 3) {
            if (!E->asplit) throw CardsRefused("DSV4_NC=" + std::to_string(NC) + " without peer access needs the exchange through host memory (DSV4_NOHOSTX turns it off)");
            logf_(E->hostx ? "%d cards (DSV4_NC), no P2P between every pair of cards: attention split over the cards through host memory\n"
                           : "%d cards (DSV4_NC): attention split over the cards (P2P)\n", NC);
            if (!E->hostx) logf_("%d cards: the helpers' partial sums are added one after another (their pairwise combine is for 3 cards)\n", NC);
        } else
        logf_(all && !p2p_fail ? "attention split over the 3 cards (P2P)\n"
              : E->hostx ? "no P2P between every pair of cards: attention split over the 3 cards through host memory\n"
                         : "warning: no P2P between every pair of cards: attention split off\n");
    }
    E->xring_shared = NC > 3 && x_in_host(E);
    // R9 expert split: needs the P2P stores of the attention split; the cb3 tiers (dynamic cb3 pool, static band) stay
    // on the owner card, so it is off with them
    E->xsplit = o.xsplit && E->asplit && !o.band_cb3 && (E->dyn_fp4 || !o.dyn);
    if (o.xsplit && !E->xsplit) logf_("expert split off (needs P2P, FP4 dynamic tier or --dyn 0, no --band-cb3)\n");
    if (E->xsplit) logf_("hot experts of every layer split over the %d cards%s\n", NC, NC > 3 && E->hostx ? " (host memory)" : " (P2P)");
    // R16: the non-FP4 pool (M23 / GGUF packs: every expert has a host copy) spread over the cards, each card running its
    // own pool experts of every layer on a copy of x / ids / w (the R9 X4 / X5 exchanges); results added in routing order
    E->psplit = !E->xsplit && E->asplit && o.dyn && !E->dyn_fp4 && E->pfmt != XF_CB3 && !o.band_cb3 && !getenv("DSV4_NOPSPLIT");
    if (NC == 6 && !E->psplit)
        throw CardsRefused("DSV4_NC=6 runs the GGUF routed experts in the split pool only (--xsplit 0, --dyn 1, no --band-cb3, no DSV4_NOPSPLIT)");
    if (E->psplit) logf_("pool experts of every layer split over the %d cards%s\n", NC, NC > 3 && E->hostx ? " (host memory)" : " (P2P)");
    E->borrow = o.borrow && E->xsplit && E->dyn_fp4;
    // R19 [dsv4-r19-pool]: the split M23 / GGUF pool lends its tail to long prefills (every expert has a host copy)
    E->gborrow = o.borrow && !E->borrow && E->psplit && !getenv("DSV4_NOGBORROW");
    if (E->gborrow) logf_("workspace borrowing from the split pool's tail (prefill only)\n");
    g_pfxa_bytes = 0;
    // review pf12 M1: only where the prefetch can run (pfx_on's static conditions); E_pfx_max = DSV4_PFX_MAX > 0
    const bool pfx_can = !getenv("DSV4_NOPFX") && !(getenv("DSV4_PFX_MAX") && atoi(getenv("DSV4_PFX_MAX")) <= 0) &&
                         o.pdist && E->asplit && E->cards.size() >= 3 && !E->hostx && !getenv("DSV4_NOLB") &&
                         !getenv("DSV4_PDCHK");
    if (E->gborrow && E->gg && E_pfxb_n > 0 && pfx_can) {   // [dsv4-pf12-pfxb]
        size_t mx = 0;
        for (int l = 0; l < NL; l++) mx = std::max(mx, expert_bytes(E->gg->fmt[l]));
        g_pfxa_bytes = (size_t)E_pfxb_n * mx;
        logf_("prefill prefetch arena planned: %d slots (%.2f GB per card) in the borrowed tail for chunks of >= %d rows\n",
              E_pfxb_n, g_pfxa_bytes / 1e9, E_pfxb_min);
    }
    // [dsv4-rel-hostx]: through host memory the head split needs the Q8_0 head (whole-row copies, no remote stores)
    E->hsplit = o.hsplit && E->asplit && (!E->hostx || !o.gguf_model.empty());
    if (o.borrow && !E->borrow && !E->gborrow) logf_("workspace borrowing off (needs the expert split and the FP4 dynamic tier)\n");   // r9 L5
    if (o.hsplit && !E->hsplit) logf_("output head split off (needs P2P between every pair)\n");
    ldtl("peer setup");   // R24 [dsv4-r24-load] load timeline
    g_mtag = 1;
#include "load_cards.cuh"   // per card: streams, cuBLAS, rope tables, caches, workspaces; context reservation
#include "load_layers.cuh"   // layer split over the cards, layer weights
#include "load_slots.cuh"   // expert slots and pools on each card, hot set, dynamic tier
#include "load_host.cuh"   // host tiers (Engram tables, pinned host experts), lanes, graphs, the end of the load
}

