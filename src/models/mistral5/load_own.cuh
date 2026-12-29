// Whole matrices for the prefill: with them the owner of a token computes the token's feed-forward and the output projection of a GDP mixer alone, and what the cards had to add up or hand out for
// these stays at home (Prefill::coll, s3_own). Piece of engine.cu.
// Bytes that a token brings into the other cards, over all blocks: 923 KB without them; the shared experts and latent up at the owner save 350 (859 MB of matrices, of which a card has its share anyway),
// the GDP's wo 105 (152 MB), the dense FFNs 50 (311 MB), and the experts' sums, which only the owner needs now, travel as int16 (42).
// Loaded behind everything else that does not depend on the pool, layer by layer from the checkpoint; the steps go on with this card's slices, which lie inside the whole matrices
constexpr int OWN_FFN = 1, OWN_WO = 2, OWN_DENSE = 4;
constexpr u64 f8_bytes(int rows, int nb) { return (u64)rows / 16 * tc_tile(F8, nb); }

constexpr int OWN_ALL = OWN_FFN | OWN_WO | OWN_DENSE;
constexpr int OWN_COLD = 0;                              // what of it is taken by itself where experts make room for it in host RAM (2 cards)

static int own_set() {                                   // what is asked for; -1: own_plan() decides
    const char* t = getenv("M5_OWN_FFN");                // prompts: the owner of a token computes its feed-forward and the GDP output projection alone, with whole matrices on every card (0.8 GiB on three): 0 no, 1 without the four dense FFNs (0.6), 2 all, 3 the output projection only (0.1); unset: as much of it as the K/V pool can spare
    if (!t || !*t) return -1;
    const int x = atoi(t);
    return x <= 0 ? 0 : x == 1 ? OWN_FFN | OWN_WO : x == 3 ? OWN_WO : OWN_ALL;
}
static u64 own_wo(int ng) { return tiles_of(I8, H, GHEADS * GV / ng / 32); }   // bytes of a card's piece of a GDP mixer's wo (PfWS)
// VRAM that they add to a card, less the slices that go (Card::sl)
u64 Engine::Impl::own_bytes(int r, int what) const {
    const int er = sh.ER[r];
    u64 n = 0;
    for (const Block& b : make_blocks()) {
        u64 x = 0;
        if (what & OWN_WO && !b.mqa) x += (ng - 1) * own_wo(ng);
        if (what & OWN_FFN && b.ffn == 'E') x += f8_bytes(XROWS - er, 96) + f8_bytes(H, 128) - f8_bytes(H, er / 32) + (u64)(ng - 1) * H * sh.LATR * 2;
        if (what & OWN_DENSE && b.ffn == '-') x += f8_bytes(DROWS - sh.DFR, 96) + f8_bytes(H, 384) - f8_bytes(2 * H, sh.DFR / 64);
        n += x + (x && !pack_on(dev_of(r)) ? 2u << 20 : 0);   // (a cudaMalloc each: the driver's rounding)
    }
    return n;
}
// the fast mode's prefill alone can use them: its owner has the whole reads of its tokens
// own_can(): prefill.cuh, beside the bits of M5_PF_X
// bytes that the experts leave for them on a card before they are loaded (load_card), where they give way to everything else
u64 Engine::Impl::own_room(int r) const { const int w = own_set(); return own_can() ? own_bytes(r, w < 0 ? OWN_COLD : w) : 0; }
// What is loaded, the same on every card. later(what): bytes of a card's prompt buffers still to come, whose sizes depend on it
int Engine::Impl::own_plan(const std::function<u64(int)>& later) {
    const int set = own_set();
    if (!own_can() || !set) return 0;
    if (set > 0) return set;
    if (heat_room) return OWN_COLD;
    int nl = cfg.mtp ? 1 : 0;
    for (const Block& b : blocks) nl += b.mqa;
    const u64 kb = c[0].kvb(), ib = c[0].ixb(), pr = kv_pr(cfg.kv_split, ng);
    const double tok = (double)ng * pr * nl * kb / sh.KVPG;   // host bytes of a position with K/V rows there
    OwnRoom q;
    q.ng = ng;
    const double page = cfg.kv_ram ? (double)pr * nl * ib : (double)kv_page_bytes(pr * nl, (int)kb, (int)ib, sh.state_page());   // of the pool, as in pool_init
    q.page = page + (cfg.kv_ram ? (double)pr * nl * 4 : 0.), q.ctx = cfg.ctx, q.p2p = link.p2p;
    if (const char* v = getenv("M5_VISION_ROOM")) if (sscanf(v, "%d:%lf", &q.vis, &q.image) != 2 || q.vis >= ng) q.vis = -1;
    for (const Card& k : c) {
        size_t f = 0, t = 0;
        k.use();
        CU(cudaMemGetInfo(&f, &t));
        q.free[k.r] = (double)f - pool_spare(k.r, ng) * 1073741824. - (cfg.kv_ram ? (double)nl * cfg.kv_cache * (kb + 8) : 0.);
        if (ng == 4 && k.r == q.vis && t < 20ull << 30) q.vis = -1;   // (four small cards: pool_spare keeps the encoder's room free)
    }
    q.state = (int)std::ceil(sh.state_page() / page);   // pages of a state, as in pool_init
    q.fixed = q.state > 1 ? 2 * q.state : POOL_FIXED, q.state *= sh.SPG;
#ifndef _WIN32
    if (uneven_can(ng) && cfg.kv_ram && cfg.kv_uneven && kv_uneven_can(cfg.kv_form)) {   // (as pool_uneven)
        q.uneven = cfg.kv_uneven < 0 && cfg.pool < 0;
        if (cfg.kv_uneven == 1) q.map = kv_map(cfg.kv_blocks, ng), q.given = !q.map.even;
        if (q.uneven || q.given) q.q = kv_room(nl, (cfg.pool ? std::min(cfg.seqs, KV_KEEP_SEQS) : cfg.seqs) * sh.SPG + 1, true);
    }
#endif
    auto pool = [&](int what, double slack) {
        double x[MAXCARDS];
        for (int r = 0; r < ng; r++) x[r] = (double)own_bytes(r, what) * (what != 0) + (double)later(what) + slack;
        return own_pool(q, x);
    };
    if (cfg.pool >= 0) q.whole = true, q.ask = cfg.pool ? (long long)cfg.pool * sh.KVPG : (long long)cfg.seqs * seat_pages(sh, cfg.ctx, q.state / sh.SPG) * sh.KVPG;   // pages are given, or every conversation has its whole context
    else if (cfg.kv_ram) {
        q.ask = cfg.ram_tokens > 0 ? cfg.ram_tokens : cfg.ram_gib > 0 ? (long long)(cfg.ram_gib * 1073741824. / tok) : 0;
        long long most = 0;                                // host RAM is asked for the largest pool that any form can have: less of it for the matrices can mean an uneven split, and that a larger pool
        for (int x : {0, OWN_WO, OWN_FFN | OWN_WO, OWN_ALL}) for (double slack : {0., OWN_SLACK}) most = std::max(most, pool(x, slack).n);
        q.host = std::max<long long>(1, (long long)(host_plan(ng, (double)most * tok, std::min((double)cfg.ctx, 65536.) * tok, (double)cfg.seqs * cfg.ctx * tok, tok).kv / tok));
    }
    const OwnPool was = pool(0, 0);
    int w = 0;
    for (int x : {OWN_ALL, OWN_FFN | OWN_WO, OWN_WO}) if (!w && own_worth(q, was, pool(x, 0)) && own_worth(q, was, pool(x, OWN_SLACK))) w = x;
    const int y = w ? w : OWN_WO;
    fprintf(stderr, "mistral5: prompts: the owner of a token computes %s: %.2f GiB more a card, pool about %lld instead of %lld positions%s (M5_OWN_FFN)\n", !w ? "nothing more alone, no room" : w == OWN_WO ? "the output projections of the GDP mixers alone"
            : w == OWN_ALL ? "its feed-forward and the output projections of the GDP mixers alone" : "its feed-forward but the four dense ones, and the output projections of the GDP mixers alone", own_bytes(ng - 1, y) / 1073741824., pool(y, 0).n, was.n,
            was.even && !pool(OWN_ALL, 0).even ? "; with all of it the cards could not hold equal shares" : "");
    return w;
}
void Engine::Impl::load_own(int what, bool keep) {       // keep: the slices that only the form without them reads stay too (test, Prefill::flex)
    own = what;
    if (!what) return;
    par(ng, [&](int r) {
        Card& k = c[r];
        k.use();
        const int kind[3] = {OWN_FFN, OWN_WO, OWN_DENSE};
        for (int i = 0; i < 3; i++) if (what & kind[i] && !keep) k.drop_slices(i);   // all of them lie in the whole matrices
        Stager sg(k);
        const Ckpt ck{*this->ck};
        for (size_t i = 0; i < blocks.size(); i++) {
            const Block& b = blocks[i];
            Layer& l = k.L[i];
            const std::string a = "layers." + std::to_string(b.L) + ".attention.", f = "layers." + std::to_string(b.F) + ".";
            const bool wo = what & OWN_WO && !b.mqa, moe = what & OWN_FFN && b.ffn == 'E', dense = what & OWN_DENSE && b.ffn == '-';
            const int W = moe ? 4096 : 12288;
            auto mat = [&](int rows, int nb) { Mat m; m.rows = rows, m.nb = nb, m.fmt = F8, m.tc = 1, m.p = k.mal<char>(m.bytes()); return m; };
            auto pieces = [&](Mat& own, const std::string& name, int C, int cols) {   // every card's columns of a matrix, in card order; own: this card's, which is one of them from now on
                char* const p = k.mal<char>(ng * own.bytes());
                MCHECK(own.rows == H, "%s: %d rows", name.c_str(), own.rows);
                for (int g = 0; g < ng; g++) { Mat m = own; m.p = p + g * own.bytes(), put_tensor(sg, ck, m, 0, name, H, C, 0, H, g * cols); }
                own.p = p + r * own.bytes();
                return p;
            };
            if (wo) { MCHECK(l.wo.bytes() == own_wo(ng), "wo: %llu bytes", l.wo.bytes()); l.fwo = pieces(l.wo, a + "wo", 1536, sh.GOR); }
            if (moe || dense) {
                const std::string s = f + (moe ? "shared_experts." : "ffn.ffn.");
                l.fs1 = mat(W, 96), l.fs2 = mat(H, W / 32);
                put_tensor(sg, ck, l.fs1, 0, s + "w1", W, H, 0, W, 0);
                put_tensor(sg, ck, l.fs2, 0, s + "w2", H, W, 0, H, 0);
                l.s1.p = l.fs1.p + row_at(F8, 1, 96, moe ? sh.ER0[r] : r * sh.DFR);
                if (!keep) l.s2.p = nullptr;
            }
            if (moe) l.fup = pieces(l.up, f + "routed_expert_up_proj", LAT, sh.LATR);
        }
    });
}
