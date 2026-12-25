// The drafter: loader, context rows, blocks. Kernels: kernels/drafter.cuh; products and attention are the target's. Included by engine.cu.
// Several cards: a block is a gathered step (step.cuh): each card has the attention of its own K/V heads and its rows of qkv, o, glu and down only. The
// small kernel projections and the feature projection lie on every card. The selection runs on card 0.
#pragma once
#include "drafter_dir.h"

namespace gl {

void Engine::Impl::load_drafter(Card& c, Packer& pk) {
    const std::string file = (cfg.drafter.empty() ? beside_model(cfg.model) : cfg.drafter) + "/model.safetensors";
    std::string why = "not there";
    if (cfg.drafter == "off" || (cfg.drafter.empty() && !std::filesystem::exists(file)) || !SafeTensors::usable(file, &why)) {   // (a named one that is missing: open() stops the start)
        if (!c.rank) fprintf(stderr, "[glimmer] no drafter (%s): one token per step\n", cfg.drafter == "off" ? "off" : (file + ": " + why).c_str());
        return;
    }
    SafeTensors st;
    st.open(file);
    Drafter& d = c.d;
    const int r = c.rank, cut[3][NG_MAX + 1] = {{0, 4, 8, 8, 8}, {0, 2, 5, 8, 8}, {0, 2, 4, 6, 8}};   // K/V heads by card; card 0 also selects
    if (ng > 1) d.kv0 = cut[ng - 2][r], d.nkv = cut[ng - 2][r + 1] - d.kv0;
    const int o0 = ng > 1 ? shares.o[r] * 16 : 0, on = ng > 1 ? shares.o[r + 1] * 16 - o0 : HID, g0 = ng > 1 ? shares.glu[r] * 16 : 0, gn = ng > 1 ? shares.glu[r + 1] * 16 - g0 : FFN;
    const int w0 = ng > 1 ? shares.down[r] * 16 : 0, wn = ng > 1 ? shares.down[r + 1] * 16 - w0 : HID;
    // the feature projection by taps: columns i * HID .. of its rows, so that every tap can have an INT8 scale of its own
    const Mod fc = int4_module(st, "fc", HID, TAPS * HID);
    for (int i = 0; i < TAPS; i++) {
        std::vector<char> q((size_t)HID * HID / 2), s((size_t)HID * (HID / GRP) * 2), o(s.size());
        const size_t qr = HID / 2, sr = HID / GRP * 2;
        for (size_t r = 0; r < HID; r++) memcpy(&q[r * qr], fc.q + r * qr * TAPS + i * qr, qr), memcpy(&s[r * sr], fc.s + r * sr * TAPS + i * sr, sr), memcpy(&o[r * sr], fc.o + r * sr * TAPS + i * sr, sr);
        d.fc[i] = pk.matrix({{q.data(), s.data(), o.data(), HID}}, HID, false);
    }
    d.hidden_norm = norm_weight(st, "hidden_norm.weight", HID, 0.f), d.norm = norm_weight(st, "norm.weight", HID, 0.f);
    auto conv = [&](const std::string& n) {
        const TensorInfo& t = st.get(n);
        if (t.nbytes != (size_t)4 * HID * 2) throw std::runtime_error(n + ": unexpected size");
        bf16* p = dev_alloc<bf16>(4 * HID);
        GL_CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
        return p;
    };
    for (int l = 0; l < D_LAYERS; l++) {
        const std::string b = "layers." + std::to_string(l) + ".", a = b + "self_attn.", f = b + "mlp.";
        DraftLayer& y = d.layers[l];
        const TensorInfo &ka = st.get(b + "attention_conv.kernel_projection.weight"), &km = st.get(b + "mlp_conv.kernel_projection.weight");
        for (int four : {0, 1}) if (four == now.kp4 || cfg.arms) {   // on 8 bits: as two matrices
            y.akp[four] = four ? pk.int4(ka) : pk.int8(ka), y.mkp[four] = four ? pk.int4(km) : pk.int8(km);
            if (y.akp[four].N != (four ? 1 : 2) * D_KP || y.akp[four].K != HID) throw std::runtime_error("drafter: unexpected kernel projection");
        }
        const int hq = HEADS / D_KV * HD;                    // q rows of a K/V head
        y.qkv = pk.matrix({some(int4_module(st, a + "q_proj", 4096, HID), d.kv0 * hq, d.nkv * hq, HID), some(int4_module(st, a + "k_proj", 1024, HID), d.kv0 * HD, d.nkv * HD, HID),
                           some(int4_module(st, a + "v_proj", 1024, HID), d.kv0 * HD, d.nkv * HD, HID)}, HID, false);
        y.o = pk.matrix({some(int4_module(st, a + "o_proj", HID, 4096), o0, on, 4096)}, 4096, false);
        y.glu = pk.matrix({some(int4_module(st, f + "gate_proj", FFN, HID), g0, gn, HID), some(int4_module(st, f + "up_proj", FFN, HID), g0, gn, HID)}, HID, true);
        y.down = pk.matrix({some(int4_module(st, f + "down_proj", HID, FFN), w0, wn, FFN)}, FFN, false);
        y.in = norm_weight(st, b + "input_layernorm.weight", HID, 0.f), y.post = norm_weight(st, b + "post_attention_layernorm.weight", HID, 0.f);
        y.qn = norm_weight(st, a + "q_norm.weight", HD, 0.f), y.kn = norm_weight(st, a + "k_norm.weight", HD, 0.f);
        y.aconv = conv(b + "attention_conv.base_kernel"), y.mconv = conv(b + "mlp_conv.base_kernel");
    }
    const size_t R = D_ROWS;
    d.h = dev_alloc<float>(R * HID), d.x = dev_alloc<bf16>(R * HID), d.dyn = dev_alloc<bf16>(R * D_KP), d.y = dev_alloc<bf16>(R * HID);
    d.q8 = {dev_alloc<int8_t>(R * HID), dev_alloc<float>(R * HID / GRP + CHUNK_PAD), dev_alloc<float>(R), (int)R};
    if (ng > 1) d.feat = dev_alloc<bf16>((size_t)cfg.max_rows * HID);
    if (!r) {
        const std::string s = "candidate_selector.";
        d.selh = pk.int8(st.get(s + "hidden_projection.weight"));
        d.books = {host_copy<bf16>(st.get(s + "predecessor_codebook")), host_copy<bf16>(st.get(s + "successor_codebook"))};
        d.hp = dev_alloc<bf16>(R * D_RANK), d.out = pin_alloc<Choices>(cfg.slots + blocks);
    }
    uint64_t mark = 0, at = 0;
    for (const char* t : MARK_TENSORS) { const TensorInfo& i = st.get(t); mark = mark_add(mark, at, i.data, i.nbytes); }
    load_screen(c, pk, mark);
    d.on = true;
}

// The head of the drafts (kernels/drafter_head.cuh): the basis (drafter_basis.h), and this card's slice of the head in it, computed here with the product kernel
void Engine::Impl::load_screen(Card& c, Packer& pk, uint64_t mark) {
    constexpr int ROWS = 32;                                 // of the basis at once: one block per tile, no other buffers
    Drafter& d = c.d;
    const size_t R = D_ROWS;
    if (!c.rank) d.top = dev_alloc<float>(R * D_LISTS * CANDS), d.cand = dev_alloc<int>(R * D_LISTS * CANDS);
    const DraftBasis* b = draft_basis();
    const bool made = !memcmp(b->magic, "GLBASIS1", 8) && b->rank == SCREEN_RANK && b->width == HID && b->drafter == mark;
    const char* e = getenv("GLIMMER_SCREEN");
    const bool on = made && !(e && !strcmp(e, "0"));
    if (!c.rank && on) fprintf(stderr, "[glimmer] head of the drafts: behind a screen, the best %d tokens of %s\n", now.pick, ng > 1 ? "each card's slice" : "a place");
    if (!c.rank && !on) fprintf(stderr, "[glimmer] head of the drafts: the whole one (%s)\n", made ? "GLIMMER_SCREEN=0" : "no basis for this drafter");
    if (!on) return;
    const int h0 = ng > 1 ? shares.head[c.rank] : 0, hn = ng > 1 ? shares.head[c.rank + 1] - h0 : VOCAB, G = HID / GRP;
    d.screened = true;
    d.low = dev_alloc<bf16>(R * SCREEN_RANK), d.low8 = {dev_alloc<int8_t>(R * SCREEN_RANK), dev_alloc<float>(R * SCREEN_RANK / GRP), dev_alloc<float>(R), (int)R};
    d.list = dev_alloc<int>(R * PICK_MOST), d.count = dev_alloc<int>(R), d.gmx = dev_alloc<float>(R * S_NG);
    if (!hn) return;                                         // no row of the head (GLIMMER_SHARES): its lists hold nothing
    d.basis = pk.matrix({{b->codes(), b->scales(), b->offsets(), SCREEN_RANK}}, HID, false);
    std::vector<float> P((size_t)SCREEN_RANK * HID);
    for (size_t i = 0; i < P.size(); i++) {
        uint16_t s, o;
        memcpy(&s, b->scales() + i / GRP * 2, 2), memcpy(&o, b->offsets() + i / GRP * 2, 2);
        P[i] = (((uint8_t)b->codes()[i / 2] >> 4 * (i & 1) & 15) + h2f(o)) * h2f(s);
    }
    Int4Rows w(hn, SCREEN_RANK);
    // its rows as INT8 rows
    const Int8Rows x{dev_alloc<int8_t>((size_t)ROWS * HID), dev_alloc<float>((size_t)ROWS * G), dev_alloc<float>(ROWS), ROWS};
    float* y = dev_alloc<float>((size_t)ROWS * hn);
    std::vector<int8_t> q((size_t)ROWS * HID);
    std::vector<float> xs((size_t)ROWS * G), am(ROWS), v((size_t)GRP * hn);
    for (int g = 0; g < SCREEN_RANK / GRP; g++) {
        for (int r0 = 0; r0 < GRP; r0 += ROWS) {
            for (int r = 0; r < ROWS; r++) {
                const float* p = &P[(size_t)(g * GRP + r0 + r) * HID];
                float m = 0.f;
                for (int k = 0; k < HID; k++) m = std::max(m, fabsf(p[k]));
                const float inv = 1.f / h2f(f2h_rn(m / 127.f));
                am[r] = m;
                for (int i = 0; i < G; i++) {
                    int sum = 0;
                    for (int k = i * GRP; k < (i + 1) * GRP; k++) { const int a = std::clamp((int)lrintf(p[k] * inv), -127, 127); q[(size_t)r * HID + x_pos(k)] = (int8_t)a, sum += a; }
                    xs[(size_t)i * ROWS + r] = (float)sum;
                }
            }
            GL_CK(cudaMemcpy(x.q, q.data(), q.size(), cudaMemcpyHostToDevice)), GL_CK(cudaMemcpy(x.xs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice)), GL_CK(cudaMemcpy(x.amax, am.data(), ROWS * 4, cudaMemcpyHostToDevice));
            run_tiles<E_RAW>(c, rows_of(c.head, h0, hn), act_of(x, ROWS), y, hn, nullptr);
            GL_CK(cudaStreamSynchronize(c.s));
            GL_CK(cudaMemcpy(&v[(size_t)r0 * hn], y, (size_t)ROWS * hn * 4, cudaMemcpyDeviceToHost));
        }
        constexpr int AT_ONCE = 64, TH = 8;
        std::vector<std::thread> team;
        for (int th = 0; th < TH; th++) team.emplace_back([&, th] {
            std::vector<float> t((size_t)AT_ONCE * GRP);
            for (int a = th * AT_ONCE; a < hn; a += TH * AT_ONCE) {
                for (int i = 0; i < GRP; i++) for (int k = 0; k < AT_ONCE; k++) t[(size_t)k * GRP + i] = v[(size_t)i * hn + a + k];
                for (int k = 0; k < AT_ONCE; k++) w.put(a + k, g, &t[(size_t)k * GRP]);
            }
        });
        for (std::thread& t : team) t.join();
    }
    d.screen = pk.matrix({{(const char*)w.q.data(), (const char*)w.s.data(), (const char*)w.o.data(), hn}}, SCREEN_RANK, false);
    for (void* p : {(void*)x.q, (void*)x.xs, (void*)x.amax, (void*)y}) dev_free(p);
}
int Engine::Impl::draft_head(Card& c, int T, int B) {
    const Drafter& d = c.d;
    const Act x = act_of(d.q8, T);
    const int h0 = ng > 1 ? shares.head[c.rank] : 0, hn = d.screen.N, places = T / B * (B - 1), mine = lists_of(ng), lists = c.rank ? mine : mine * ng;
    float* const z = c.logits;
    if (!d.screened) {                                       // the whole head
        head_rows(c, d.q8, T, 0);
        if (order && !c.rank) note(c.s, "drafter's best tokens", {{z, (size_t)T * VOCAB * 4, false}, {d.top, (size_t)places * D_PART * CANDS * 4, true}});
        if (!c.rank) k_top16<<<places * D_PART, 512, 0, c.s>>>(z, B, d.top, d.cand);
        return D_PART;
    }
    if (hn) {
        product(c, d.basis, x, E_BF, d.low, SCREEN_RANK, nullptr);
        k_low8<<<T, SCREEN_RANK / 4, 0, c.s>>>(d.low, d.low8);
        product(c, d.screen, act_of(d.low8, T), E_RAW, z + h0, VOCAB, nullptr);
    }
    maybe_late(c);
    if (now.dpick > 0) {                                     // all SMs read the scores; the list comes from the maxima
        const int parts = std::min(now.dpick, 8);
        if (order) note(c.s, "largest scores of every 64 tokens", {rect(z + h0, (size_t)hn * 4, (size_t)VOCAB * 4, T, false), {d.gmx, (size_t)places * S_NG * 4, true}});
        k_pick_max<256><<<places * parts, 256, 0, c.s>>>(z, h0, hn, B, parts, d.gmx);
        if (order) note(c.s, "the screen's best tokens", {rect(z + h0, (size_t)hn * 4, (size_t)VOCAB * 4, T, false), {d.gmx, (size_t)places * S_NG * 4, false}, {d.list, (size_t)places * PICK_MOST * 4, true}, {d.count, (size_t)places * 4, true}});
        k_pick_list<2, 2, true><<<places, S_TH, 0, c.s>>>(z, d.gmx, h0, hn, B, now.pick, d.list, d.count);
    } else {
    if (order) note(c.s, "the screen's best tokens", {rect(z + h0, (size_t)hn * 4, (size_t)VOCAB * 4, T, false), {d.list, (size_t)places * PICK_MOST * 4, true}, {d.count, (size_t)places * 4, true}});
    k_pick<<<places, S_TH, 0, c.s>>>(z, h0, hn, B, now.pick, d.list, d.count);
    }
    maybe_late(c);
    if (order) note(c.s, "their logits", {{d.list, (size_t)places * PICK_MOST * 4, false}, {d.count, (size_t)places * 4, false}, {d.top, c.rank ? 0 : (size_t)places * lists * CANDS * 4, true}});
    if (now.dexact >= 8) k_exact_late<8><<<places * mine, N_TH, 0, c.s>>>(c.head, x, B, mine, lists, d.list, d.count, d.top, d.cand, head_words, c.rank);
    else if (now.dexact > 0) k_exact_late<4><<<places * mine, N_TH, 0, c.s>>>(c.head, x, B, mine, lists, d.list, d.count, d.top, d.cand, head_words, c.rank);
    else k_exact<<<places * mine, N_TH, 0, c.s>>>(c.head, x, B, mine, lists, d.list, d.count, d.top, d.cand, head_words, c.rank);
    if (lists > mine) {
        maybe_late(c);
        if (order) note(c.s, "the other cards' best tokens", {{d.top, (size_t)places * lists * CANDS * 4, true}});
        k_exact_in<<<places, (lists - mine) * CANDS, 0, c.s>>>(mine, lists, d.top, d.cand, head_words);
    }
    return lists;
}

struct Engine::Impl::Context { std::vector<int> sel; std::vector<AttRun> runs; std::vector<int> slot; };   // new context: rows of the last step; by conversation

void Engine::Impl::draft_attend(Card& c, int l, const bf16* raw, bool store, const StepTables& D, const int* off, const AttTok* tok, bool dec) {
    const Drafter& d = c.d;
    const int nk = d.nkv, per = HEADS / D_KV, q0 = store ? 0 : nk * per;
    AttP a = c.att;
    for (int i = 0; i < nk; i++) a.at.q[i] = (uint8_t)(i * per), a.at.g[i] = 0, a.at.k[i] = (uint8_t)(q0 + i), a.at.v[i] = (uint8_t)(q0 + nk + i);
    a.x = raw, a.ldx = (q0 + 2 * nk) * HD, a.d = {store ? 0 : nk * per, nk, per}, a.kv0 = 0, a.nkv = nk, a.off = off, a.seg = D.seg[0], a.split = D.split[0], a.tok = tok, a.rope = c.rope, a.layer = l;
    a.qcap = c.qtiles / nk, a.qscale = A_LOG, a.gate = false, a.qn = d.layers[l].qn, a.kn = d.layers[l].kn;
    if (!dec) a.y = c.ao + d.kv0 * per * HD;
    maybe_late(c);
    attention_launch(c, false, dec, a, KV_I8);                 // its rings are INT8 whatever the model's are
}

// The memory of this card's rings that these rows write, and with `read` the window they see (for the check of the order)
std::vector<Order::Use> Engine::Impl::draft_uses(const Card& c, const std::vector<AttRun>& runs, const std::vector<int>& slot, bool read) const {
    std::vector<Order::Use> u;
    for (size_t i = 0; i < runs.size(); i++) {
        const Slot& s = c.slots[slot[i]];
        const int a = runs[i].pos, b = a + runs[i].n;
        for (int t = (read ? std::max(0, a - WINDOW + 1) : a) / KT; t <= (b - 1) / KT; t++)
            for (uint32_t p : s.dring) u.push_back({c.att.pool + p * PAGE_B + (size_t)(t % RING_TILES) * T8_B, T8_B, t >= a / KT});
    }
    return u;
}

// The features of new context rows, on every card: rows [r, r + n) of the selection from this card's taps. Behind a gathered step every card computes
// its columns, behind a chunk by ranges the rows it has the taps of (ranges: `rows_here`)
void Engine::Impl::features(Card& c, const int* sel, int r, int n, bool gathered) {
    const Drafter& d = c.d;
    bf16* y = c.ffn;                                         // the five products, [tap][D_CTX rows]
    const int o0 = gathered ? shares.o[c.rank] * 16 : 0, on = gathered ? shares.o[c.rank + 1] * 16 - o0 : HID, g = std::min(n, 2 * c.sms);
    for (int i = 0; i < TAPS; i++) {
        k_ctx_in<<<g, N_TH, 0, c.s>>>(c.tap, sel + r, n, i, c.x);
        product(c, rows_of(d.fc[i], o0, on), act_of(c.x, n), E_BF, y + (size_t)i * D_CTX * HID + o0, HID, nullptr);
    }
    if (ng == 1) { k_ctx_norm<TAPS><<<g, N_TH, 0, c.s>>>(y, D_CTX, n, d.hidden_norm, c.x); return; }
    maybe_late(c);
    if (gathered) note(c.s, "features", {{d.feat + (size_t)r * HID, (size_t)n * HID * 2, true}, {c.tap, (size_t)step_rows * TAPS * HID * 2, false}});
    const Link lk = gathered ? link(c, X_CTX, ctx_uses, shares.o) : Link{};
    if (gathered) k_ctx_sum<true><<<g, N_TH, 0, c.s>>>(y, D_CTX, n, d.feat + (size_t)r * HID, lk);
    else k_ctx_sum<false><<<g, N_TH, 0, c.s>>>(y, D_CTX, n, d.feat + (size_t)r * HID, lk);
}

void Engine::Impl::context_rows(const Context& x) {
    const int C = (int)x.sel.size(), bound = C <= 256 ? 256 : cfg.max_rows;
    if (!C) return;
    const bool by_rows = !last_ranges.empty(), gathered = ng > 1 && !by_rows;
    if (gathered && C > X_ROWS) throw std::runtime_error("draft: too many context rows behind a gathered step");
    auto tables_in = [&](Card& c) {
        char* th = next_tables(c);
        const StepTables H = tables(th, bound, 0);
        std::vector<AttRun> v = x.runs;
        for (size_t i = 0; i < v.size(); i++) v[i].win = (uint64_t)c.slots[x.slot[i]].drt;
        const auto t = att_tokens(v, {0, c.d.nkv, HEADS / D_KV}, [](int, int, int) { return 0u; });
        memcpy(H.tok, t.data(), t.size() * sizeof(AttTok)), memcpy(H.sel, x.sel.data(), C * sizeof(int));
        memset(H.off0, 0, (c.sms + OFF_X) * sizeof(int)), H.off0[c.sms + 2] = D_CTX;
        memset(H.off[0], 0, (c.sms + OFF_X) * sizeof(int)), H.off[0][c.sms + 2] = C % D_CTX;   // the last piece
        upload(c, th, c.tables, H.plain);
    };
    // K and V of every layer from the features (one card: they lie in c.x already)
    auto store = [&](Card& c, int r, int n) {
        const StepTables D = tables(c.tables, bound, 0);
        const Drafter& d = c.d;
        if (order) { auto u = draft_uses(c, x.runs, x.slot, false); if (ng > 1) u.push_back({d.feat + (size_t)r * HID, (size_t)n * HID * 2, false}); note(c.s, "drafter's context", u); }
        if (ng > 1) k_ctx_norm<1><<<std::min(n, 2 * c.sms), N_TH, 0, c.s>>>(d.feat + (size_t)r * HID, n, n, d.hidden_norm, c.x);
        k_rope<<<std::min(n, 8 * c.sms), 32, 0, c.s>>>(D.tok + r, c.inv, c.rope, n);
        for (int l = 0; l < D_LAYERS; l++) {
            product(c, rows_of(d.layers[l].qkv, d.nkv * (HEADS / D_KV) * HD, 2 * d.nkv * HD), act_of(c.x, n), E_BF, c.raw, 2 * d.nkv * HD, nullptr);
            draft_attend(c, l, c.raw, true, D, n == D_CTX ? D.off0 : D.off[0], D.tok + r, true);
        }
    };
    if (!by_rows) {
        if (gathered) ctx_uses++;
        each([&](Card& c) {
            tables_in(c);
            const StepTables D = tables(c.tables, bound, 0);
            auto rows = [&] { for (int r = 0; r < C; r += D_CTX) features(c, D.sel, r, std::min(D_CTX, C - r), gathered), store(c, r, std::min(D_CTX, C - r)); };
            // behind a step: about 30 short launches, as a graph. Not without P2P: a graph for each instance of the words in turn, and that is slower than the launches
            if (C <= GRAPH_ROWS && (p2p || !gathered)) replay(c, -(1 << 24) - (gathered ? ctx_uses % X_INST[0][X_CTX] : 0) * 128 - C, rows); else rows();
            if (gathered && !p2p) {                          // this card's words of the use before the last one: every card has read them
                const int i = (ctx_uses + 2) % X_INST[1][X_CTX];
                if (ctx_rows[i]) k_clear<<<16, 256, 0, c.s>>>(own_words(c, ctx_uses, CONTEXT), 0, nullptr, ctx_rows[i]);
            }
        });
        if (gathered) ctx_rows[ctx_uses % X_INST[1][X_CTX]] = C;
        return;
    }
    // behind a chunk by ranges: launched by one thread; the waits are for events only
    std::vector<cudaEvent_t> came;
    std::vector<cudaEvent_t> start;
    for (int r = 0; r < ng; r++) { on(cards[r]); start.push_back(mark(cards[r], cards[r].s)); }
    for (int r = 0; r < ng; r++) { for (cudaEvent_t e : start) wait(cards[r], cards[r].xs, e); wait(cards[r], cards[r].s, mark(cards[r], cards[r].xs)); on(cards[r]); tables_in(cards[r]); }   // the features of the chunk before are read and sent
    for (const Range& g : last_ranges) {
        Card& c = cards[g.card];
        on(c);
        const StepTables D = tables(c.tables, bound, 0);
        for (int i = 0; i < C;) {                            // pieces of the selection that lie in this range
            if (x.sel[i] < g.t0 || x.sel[i] >= g.t0 + g.n) { i++; continue; }
            int n = 1;
            while (i + n < C && n < D_CTX && x.sel[i + n] >= g.t0 && x.sel[i + n] < g.t0 + g.n) n++;
            bf16* p = c.d.feat + (size_t)i * HID;
            const size_t bytes = (size_t)n * HID * 2;
            features(c, D.sel, i, n, false);
            note(c.s, "features", {{p, bytes, true}, rect(c.tap, (size_t)step_rows * TAPS * HID * 2, 0, 1, false)});
            const cudaEvent_t ready = mark(c, c.s);
            for (int r = 0; r < ng; r++) if (r != g.card) came.push_back(send(c, p, cards[r], cards[r].d.feat + (size_t)i * HID, bytes, ready));
            i += n;
        }
    }
    for (int r = 0; r < ng; r++) {
        Card& c = cards[r];
        for (cudaEvent_t e : came) wait(c, c.s, e);
        on(c);
        note(c.s, "context rows", {{c.d.feat, (size_t)C * HID * 2, false}});
        for (int i = 0; i < C; i += D_CTX) store(c, i, std::min(D_CTX, C - i));
    }
    on(c), submit_all();
}

// New context rows and, if a block has a token, the table of its drafts (d.out). Runs behind the step whose tap rows it reads
void Engine::Impl::draft(const std::vector<Block>& bl, int first, int B) {
    if (!c.d.on || bl.empty()) return;
    Context x;
    std::vector<int> ids, slot;
    std::vector<AttRun> br;
    for (const Block& b : bl) {
        const Slot& s = c.slots.at(b.slot);
        if (s.dring.empty() || b.n < 0 || (!b.rows && (b.row < 0 || b.row + b.n > step_rows))) throw std::runtime_error("draft: rows outside the last step, or a slot without pages");
        const int n = std::min(b.n, WINDOW);                 // older ones are outside every later window
        if (n) x.runs.push_back({0, 0, b.pos - n, n}), x.slot.push_back(b.slot);
        for (int i = b.n - n; i < b.n; i++) x.sel.push_back(b.rows ? b.rows[i] : b.row + i);
        if (b.token < 0) continue;
        br.push_back({0, 0, b.pos, B, true}), slot.push_back(b.slot);
        ids.push_back(b.token);
        for (int i = 1; i < B; i++) ids.push_back(MASK_TOKEN);
    }
    const int N = (int)br.size();
    if (N > blocks || N * B > D_ROWS) throw std::runtime_error("draft: too many blocks");
    context_rows(x);
    if (!N) return;
    for (int i = 0; i < N; i++) c.d.out[first + i].places = B - 1;   // the rest of it is the card's to write
    each([&](Card& k) { draft_blocks(k, br, slot, ids, first, B); });
    GL_CK(cudaGetLastError());
}

void Engine::Impl::draft_blocks(Card& c, std::vector<AttRun> br, const std::vector<int>& slot, const std::vector<int>& ids, int first, int B) {
    Drafter& d = c.d;
    const int N = (int)br.size(), T = N * B, R = c.R;
    const bool cards = ng > 1;
    const AttDims dims{d.nkv * (HEADS / D_KV), d.nkv, HEADS / D_KV};
    for (int i = 0; i < N; i++) br[i].win = (uint64_t)c.slots[slot[i]].drt;
    // their tables have a place and a layout of their own: the pass is a graph
    char* th = next_tables(c);
    const int bound = pass_table(N);
    const StepTables H = tables(th, bound, segs_of(64, most_sms)), D = tables(c.block_tables, bound, segs_of(64, most_sms));
    const AttPlan p = att_plan(br, dims, c.sms, false, !cards, MAX_PARTS);
    if (p.seg.size() > (size_t)H.segs || p.split.size() > (size_t)2 * bound) throw std::runtime_error("draft: plan larger than its table");
    memcpy(H.off[0], p.off.data(), p.off.size() * sizeof(int)), memcpy(H.seg[0], p.seg.data(), p.seg.size() * sizeof(AttSeg)), memcpy(H.split[0], p.split.data(), p.split.size() * sizeof(AttSplit));
    const auto bt = att_tokens(br, dims, [](int, int, int) { return 0u; });
    memcpy(H.tok, bt.data(), bt.size() * sizeof(AttTok)), memcpy(H.ids, ids.data(), T * sizeof(int));
    *H.before = d.rows_before, d.rows_before = T;            // k_clear below reads it
    upload(c, th, c.block_tables, H.plain);
    const int g = std::min(T, 2 * c.sms), oc = cards ? shares.o[c.rank] * 16 : 0, gc = cards ? shares.glu[c.rank] * 16 : 0, dc = cards ? shares.down[c.rank] * 16 : 0;
    int heads[NG_MAX + 1] = {};                              // the attention's output by card, in units of 16 columns
    for (int r = 0; r < ng; r++) heads[r + 1] = heads[r] + this->cards[r].d.nkv * (HEADS / D_KV) * HD / 16;
    if (order) note(c.s, "drafter's block", draft_uses(c, br, slot, true));
    replay(c, -((first * 16 + N) * 32 + B), [&] {
        EmbedTable e = c.emb;
        e.norm = !cfg.raw_embedding;
        const Int8Rows& q = d.q8;
        auto act8 = [&](const int8_t* p, const float* s, const float* am) { return Act{p, s, R, nullptr, am, T}; };
        auto rows = [&](int kind, int l, const int* at) { maybe_late(c); k_gather_rows<<<g, N_TH, 0, c.s>>>(d.y, T, link(c, kind, l, at, true)); };   // whole rows of a product: the convolutions also read the row before
        k_embed<<<g, N_TH, 0, c.s>>>(e, D.ids, T, c.final_norm, d.h, q);
        k_rope<<<T, 32, 0, c.s>>>(D.tok, c.inv, c.rope, T);
        const bf16 *y = nullptr, *base = nullptr;            // output of the sublayer before, its output convolution
        for (int l = 0; l < D_LAYERS; l++) {
            const DraftLayer& L = d.layers[l];
            const Mat &akp = L.akp[now.kp4], &mkp = L.mkp[now.kp4];
            k_sub_in<<<g, N_TH, 0, c.s>>>(y, d.dyn, base, d.h, T, B, L.in, d.x, q);
            product(c, akp, act_of(q, T), akp.N == D_KP ? E_BF : E_SUM, d.dyn, D_KP, nullptr);
            k_conv_in<<<g, N_TH, 0, c.s>>>(d.x, d.dyn, L.aconv, T, B, q, nullptr);
            product(c, L.qkv, act_of(q, T), E_BF, c.raw, L.qkv.N, nullptr);
            draft_attend(c, l, c.raw, false, D, D.off[0], D.tok, !cards);
            maybe_late(c);
            if (cards) k_quant_rows<<<T, 256, 0, c.s>>>(c.ao, 4096, link(c, X_ATT, l, heads, true), c.ao8, c.ao_s, R, c.amax_o);
            product(c, L.o, act8(c.ao8, c.ao_s, c.amax_o), E_BF, d.y + oc, HID, nullptr);
            if (cards) rows(X_O, l, shares.o);
            k_sub_in<<<g, N_TH, 0, c.s>>>(d.y, d.dyn, L.aconv + 2 * HID, d.h, T, B, L.post, d.x, q);
            product(c, mkp, act_of(q, T), mkp.N == D_KP ? E_BF : E_SUM, d.dyn, D_KP, nullptr);
            k_conv_in<<<g, N_TH, 0, c.s>>>(d.x, d.dyn, L.mconv, T, B, q, c.amax_f);
            product(c, L.glu, act_of(q, T), E_GLU, c.ffn + gc, FFN, c.amax_f);
            maybe_late(c);
            if (cards) k_quant8<<<T, 416, 0, c.s>>>(c.ffn, FFN, link(c, X_FFN, l, shares.glu, true), link(c, X_TOP, l, nullptr, true), c.ffn8, c.ffn_s, R, c.amax_f, T, Warm{});
            else if (T <= rows_cols) k_quant_cols<1><<<T * (FFN / 512), 32, 0, c.s>>>(c.ffn, FFN, c.ffn8, c.ffn_s, R, c.amax_f, T);   // as in block (GLIMMER_ROWS)
            else k_quant<true><<<T, 416, 0, c.s>>>(c.ffn, FFN, c.ffn8, c.ffn_s, R, c.amax_f, nullptr);
            product(c, L.down, act8(c.ffn8, c.ffn_s, c.amax_f), E_BF, d.y + dc, HID, nullptr);
            if (cards) rows(X_DOWN, l, shares.down);
            if (cards && !p2p && !l) k_clear<<<16, 256, 0, c.s>>>(own_words(c, -1, DRAFTER), T, D.before, 0);
            y = d.y, base = L.mconv + 2 * HID;
        }
        k_sub_in<<<g, N_TH, 0, c.s>>>(y, d.dyn, base, d.h, T, B, d.norm, d.x, q);
        const int lists = draft_head(c, T, B);
        if (c.rank) return;
        product(c, d.selh, act_of(q, T), E_SUM, d.hp, D_RANK, nullptr);
        if (order) note(c.s, "choices", {{d.top, (size_t)N * (B - 1) * lists * CANDS * 4, false}});
        k_choices<<<N * (B - 1), D_RANK, 0, c.s>>>(d.books, B, lists, d.top, d.cand, d.hp, D.ids, d.out + first);
    });
    GL_CK(cudaGetLastError());
}

void Engine::tune(const Tune& t) {
    Impl& e = *p;
    sync();
    auto set = [](int& to, int v, int was) { to = v < 0 ? was : v; };
    set(e.now.kp4, t.kp4, e.was.kp4), set(e.now.screen, t.screen, e.was.screen), set(e.now.pick, t.pick, e.was.pick), set(e.now.segs, t.segs, e.was.segs), set(e.now.shared, t.shared, e.was.shared), set(e.now.chunk, t.chunk, e.was.chunk), set(e.now.ranges, t.ranges, e.was.ranges), set(e.now.one, t.one, e.was.one), set(e.now.from, t.from, e.was.from), set(e.now.waves, t.waves, e.was.waves), set(e.now.pace, t.pace, e.was.pace), set(e.now.ahead, t.ahead, e.was.ahead), set(e.now.far, t.far, e.was.far), set(e.now.hold, t.hold, e.was.hold), set(e.now.shape, t.shape, e.was.shape), set(e.now.apart, t.apart, e.was.apart), set(e.now.gates, t.gates, e.was.gates), set(e.now.help, t.help, e.was.help), set(e.now.near, t.near, e.was.near), set(e.now.wo, t.wo, e.was.wo), set(e.now.wd, t.wd, e.was.wd), set(e.now.space, t.space, e.was.space);
    set(e.now.dpick, t.dpick, e.was.dpick), set(e.now.dexact, t.dexact, e.was.dexact), set(e.now.zero, std::min(t.zero, WZ_TOK), e.was.zero);
    if (kv_set.window != KV_I8) e.now.zero = 0;               // (as at the start, engine.cu: k_winzero reads INT8 tiles only)
    if (e.now.one > 0 && !e.streams) throw std::runtime_error("tune: one launch: not on these cards");
    if ((e.now.kp4 != e.was.kp4 && !e.cfg.arms) || (e.now.screen && !e.was.screen) || e.now.kp4 > 1) throw std::runtime_error("tune: not loaded");
    e.now.pick = std::clamp(e.now.pick, CANDS, PICK_MOST), e.now.ranges = std::max(e.now.ranges, GRAPH_ROWS + 1);   // trees of drafts are no chunks
    for (int r = 0; r < e.ng; r++) e.cards[r].clock_rows = 0, e.cards[r].took = 0., e.cards[r].pace = 1.;   // times of another kernel
    att_set.segs = std::clamp(e.now.segs, 8, 48), att_set.shared = e.now.shared != 0;
    for (int r = 0; r < e.ng; r++) {
        Card& k = e.cards[r];
        e.on(k);
        k.d.screened = e.now.screen != 0;
        // the drafter's passes (draft_blocks), not its context rows
        for (auto g = k.graphs.lower_bound(-(1 << 24) + 1); g != k.graphs.end() && g->first < 0; g = k.graphs.erase(g)) GL_CK(cudaGraphExecDestroy(g->second));
    }
    e.on(e.c);
}

}  // namespace gl
