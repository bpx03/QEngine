// GLM engine: activation and sequence buffers. Lines 648-864 of src/glm/glm.cu before the split.
// Holds: Worker::pf_arows, Worker::alloc_acts, Worker::pf_bytes, Worker::use_pf, Worker::save_bank, Worker::load_bank, Worker::bind and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace glm after load_worker.cuh; not a standalone header.
int Worker::pf_arows(int rows) const {
    if (!E->pf_pn || !E->pf_w8 || p.ngpu < 2 || rows < 4096) return rows;
    const int n = std::max(2, (rows + E->pf_part - 1) / E->pf_part);
    return ((rows + n - 1) / n + 63) / 64 * 64;
}
void Worker::alloc_acts(int rows, int arows) {
    CUDA_CHECK(cudaSetDevice(dev));
    g_mem = &mem;
    g_tag = rows > 2 * MR ? "activations (prefill chunk)" : "activations (decode rows)";
    const bool pf = rows > 2 * MR;  // decode set: up to 2 sequences x MR rows
    mx = rows;
    if (arows <= 0) arows = rows;
    mxa = arows;
    const int wrows = rows;  // per-row buffers of the whole window
    rows = arows;            // attention / dense-MLP scratch: one part
    const int nh = p.nh();
    R = dalloc<float>((size_t)wrows * RW);
    mix = dalloc<float>((size_t)wrows * MIXS);
    post = dalloc<float>((size_t)wrows * 4);
    // round 16 (review r15 H1 / L1): pdef is a Worker field, not part of Acts, so only the decode set allocates it (a
    // prefill set would leave it in the lent slab tail after unlend() and change the prefill bump layout)
    if (!pf && !g_bump.on) pdef = dalloc<float>((size_t)MR * 4);
    comb = dalloc<float>((size_t)wrows * 16);
    xf = dalloc<float>((size_t)wrows * H);
    xb = dalloc<bf16>((size_t)wrows * H);
    part = dalloc<float>((size_t)wrows * H);
    sum = dalloc<float>((size_t)wrows * H);
    // k_wait_add reads / writes part and sum as float4 (row views at r0 * H keep the 16-byte alignment); review r13 L6
    CHECK(((uintptr_t)part | (uintptr_t)sum) % 16 == 0, "part / sum: float4 alignment");
    ssp = dalloc<float>((size_t)wrows * (H / 256));
    mixp = dalloc<float>((size_t)wrows * std::max(H / 256, merge_mix_pf_parts()) * (NMIX + 1));  // decode boundary / prefill merge_mix_pf partials
    // scratch: the largest per-op need (KDA: proj + gf + gate + q, k, v, g, o; MLA: proj + qq + qlat + ctx + ov; experts)
    const size_t kda = (size_t)(3 * nh * KD + 2 * KD + nh + 64) + 7 * nh * KD + nh;
    const size_t mlaf = (size_t)MLA_IN + IH + (nh * DN + IH * ID) + 2 * nh * KVLR + nh * DV;
    const size_t mlp = (size_t)2 * std::max(p.d1 - p.d0, std::max(p.ne(), p.ns())) + H;
    // round 10: two KDA scratch sets in the parts path (the recurrence of part i next to part i + 1's projections)
    const size_t kdan = pf && E->pf_kov && arows < wrows && wrows >= 24576 ? 2 * kda : kda;
    big_n = (size_t)rows * std::max(std::max(kdan, mlaf), mlp) + (size_t)rows * (E->ctx / POOL + 64);
    if (pf && E->pf_w8 && arows < wrows) big_n = std::max(big_n, (size_t)wrows * 2 * TOPK + 64);  // MoE W4A8: row lists
    else if (pf) big_n = std::max(big_n, (size_t)wrows * (2 * p.ne() + H + 2 * TOPK) + 64);  // MoE GEMM path
    big = dalloc<float>(big_n);
    bigb_n = (size_t)rows * std::max(QLR + nh * DV, (p.d1 - p.d0) + H);
    if (pf) bigb_n = std::max(bigb_n, (size_t)3 * std::max(p.ne(), p.ns()) * H);
    bigb = dalloc<bf16>(bigb_n + (pf ? (size_t)6 * p.ne() * H : 0));  // + 2 dequantized experts (GEMM path)
    logits = dalloc<float>((size_t)std::min(wrows, 256) * (p.v1 - p.v0));
    d_ids = dalloc<int>((size_t)wrows * TOPK);
    d_w = dalloc<float>((size_t)wrows * TOPK);
    d_tok = dalloc<int>(wrows);
    d_sel = dalloc<int>((size_t)rows * MAXSEL);
    d_nsel = dalloc<int>(rows);
    if (pf) {   // MLA prefill on tensor cores: union key lists, masks, scores of a query block; INT8 GEMM dequant
        ucap = env_int("GLM_MLA_UCAP", 8192);
        uw = E->ctx / 32 + 64;  // r12: per query block bitmap / prefix stride (words); every block of a part at once
        ublk_n = E->pf_ubatch ? (rows + UQB - 1) / UQB : 1;
        ubits = dalloc<unsigned>((size_t)ublk_n * uw);
        upre = dalloc<int>((size_t)ublk_n * uw);
        ukeys = dalloc<int>((size_t)E->ctx + 64);
        d_u = dalloc<int>(ublk_n);
        if (!h_ublk_pin) CUDA_CHECK(cudaMallocHost(&h_ublk_pin, 8192 * 4));  // review r16 M1: once per worker, never lost
        h_ublk = h_ublk_pin;
        CHECK(ublk_n <= 8192, "MLA union batch: %d blocks", ublk_n);
        ukb = dalloc<bf16>((size_t)(E->ctx + 64) * KVLR);
        umask = dalloc<unsigned char>((size_t)UQB * ucap + 64);
        uS = dalloc<float>((size_t)UQB * nh * ucap);
        uP = dalloc<bf16>((size_t)UQB * nh * ucap);
        uqb = dalloc<bf16>((size_t)UQB * nh * KVLR);
        psel = dalloc<int>((size_t)2 * rows * TOPB);
        // [dead-flags-glm] review H1: the GLM_PF_D16 / GLM_PF_W16T buffers stay reserved (unused, same sizes and order),
        // so the prefill set size, and with it the slots lent per window and the prefill lane's cold set, stay as before
        (void)dalloc<__half>((size_t)2048 * 6144);  // was h16x
        m8x = dalloc<int8_t>((size_t)wrows * H);
        m8s = dalloc<float>((size_t)wrows * (H / 128));
        m8h = dalloc<int8_t>((size_t)wrows * p.ne());
        m8hs = dalloc<float>((size_t)wrows * (p.ne() / 64));
        sr_n = E->pf_w8 && arows < wrows ? std::min(256, E->pf_ring) : 0;
        if (sr_n && E->pf_gub > 1) {  // round 10: h of every (row, expert) pair of a group (grouped gate/up)
            m8hg = dalloc<int8_t>((size_t)wrows * TOPK * p.ne());
            m8hgs = dalloc<float>((size_t)wrows * TOPK * (p.ne() / 64));
        }
        sring = sr_n ? dalloc<char>((size_t)sr_n * sl.bytes) : nullptr;
        if (!(E->pf_w8 && arows < wrows)) m16h = dalloc<__half>((size_t)wrows * TOPK * p.ne());  // h of every (row, expert) pair (batched gate/up)
        d_gujobs = dalloc<GuJob>(NE);
        if (!(E->pf_w8 && arows < wrows)) (void)dalloc<__half>((size_t)wrows * H);  // was m16x (reserved, see above)
        (void)dalloc<__half>((size_t)2048 * 8192);  // was h16y (reserved, see above)
        pnsel = dalloc<int>((size_t)2 * rows);
        deq_n = (size_t)8192 * H;
        deq = dalloc<bf16>(deq_n);
    }
    if (!pf) g_tag = "decode scratch (expert GEMV, jobs)";
    qx = dalloc<int8_t>((size_t)2 * MAXR * 2 * H);
    qxs = dalloc<float>((size_t)2 * MAXR * (2 * H / 128));
    max_jobs = 2 * JR * TOPK;  // GEMV path: the step's hot + admitted lists (<= 32 each), generic rows <= JR
    d_jobs = dalloc<XJob>(pf ? max_jobs : std::max(max_jobs, 4 * MXE));  // decode: [group][hot | admitted]
    gu = dalloc<float>((size_t)max_jobs * KSPL * JR * 2 * p.ne());
    xhb = dalloc<float>((size_t)max_jobs * JR * p.ne());
    xyp = dalloc<float>((size_t)max_jobs * 2 * JR * H);
    d_njt = dalloc<int>(4);
}

size_t Worker::pf_bytes(int rows) {
    const Acts keep = *this;
    g_bump = Bump{true, nullptr, 0};
    alloc_acts(rows, pf_arows(rows));
    const size_t b = g_bump.off;
    g_bump = Bump{};
    static_cast<Acts&>(*this) = keep;
    clear_pf_fields();
    return b + 4096;
}
void Worker::use_pf(char* base, int rows) {
    CUDA_CHECK(cudaSetDevice(dev));
    g_bump = Bump{true, base, 0};
    alloc_acts(rows, pf_arows(rows));
    g_bump = Bump{};
    CUDA_CHECK(cudaDeviceSynchronize());
}
void Worker::save_bank(SeqBank& b) {
    b.ls.resize(L.size());
    for (size_t l = 0; l < L.size(); l++) {
        Layer& Y = L[l];
        b.ls[l] = LState{Y.S, Y.snap, Y.conv_rows, Y.conv_hist, Y.kc, Y.ki, Y.gsc, Y.pk};
    }
    b.d_pos = d_pos; b.d_acc = d_acc; b.d_mpos = d_mpos; b.hfin = hfin; b.mx_ = mx_; b.mh = mh; b.mhn = mhn;
    b.d_kS = d_kS; b.d_ksnap = d_ksnap; b.d_khist = d_khist; b.d_krows = d_krows;
    for (int i = 0; i < MR; i++) { b.gstep[i] = gstep[i]; b.gstep_s[i] = gstep_s[i]; b.gmtp[i] = gmtp[i]; }
    for (int i = 0; i < MR; i++) { b.gstep_v[i] = gstep_v[i]; b.gstep_vs[i] = gstep_vs[i]; }  // [glm-steer]
    b.gcommit = gcommit;
}
void Worker::load_bank(const SeqBank& b) {
    for (size_t l = 0; l < L.size(); l++) {
        Layer& Y = L[l];
        const LState& x = b.ls[l];
        Y.S = x.S; Y.snap = x.snap; Y.conv_rows = x.conv_rows; Y.conv_hist = x.conv_hist;
        Y.kc = x.kc; Y.ki = x.ki; Y.gsc = x.gsc; Y.pk = x.pk;
    }
    d_pos = b.d_pos; d_acc = b.d_acc; d_mpos = b.d_mpos; hfin = b.hfin; mx_ = b.mx_; mh = b.mh; mhn = b.mhn;
    d_kS = b.d_kS; d_ksnap = b.d_ksnap; d_khist = b.d_khist; d_krows = b.d_krows;
    for (int i = 0; i < MR; i++) { gstep[i] = b.gstep[i]; gstep_s[i] = b.gstep_s[i]; gmtp[i] = b.gmtp[i]; }
    for (int i = 0; i < MR; i++) { gstep_v[i] = b.gstep_v[i]; gstep_vs[i] = b.gstep_vs[i]; }  // [glm-steer]
    gcommit = b.gcommit;
}
void Worker::bind(int s) {
    if (s == cur_seq) return;
    save_bank(banks[cur_seq]);
    load_bank(banks[s]);
    cur_seq = s;
}
void Worker::alloc_seq() {
    CUDA_CHECK(cudaSetDevice(dev));
    if (banks.empty()) { banks.resize(1); save_bank(banks[0]); }
    SeqBank b;
    const int nh = p.nh(), HK = nh * KD;
    g_mem = &mem;
    g_tag = "second sequence (KDA, MLA caches)";
    b.ls.resize(L.size());
    std::vector<float*> a, bb, c_, d;
    for (size_t l = 0; l < L.size(); l++) {
        Layer& Y = L[l];
        LState& x = b.ls[l];
        if (Y.S) {
            x.S = dalloc<float>((size_t)nh * KD * KD);
            x.snap = dalloc<float>((size_t)MR * nh * KD * KD);
            x.conv_rows = dalloc<float>((size_t)MR * 3 * HK);
            x.conv_hist = dalloc<float>((size_t)3 * 3 * HK);
            CUDA_CHECK(cudaMemset(x.S, 0, (size_t)nh * KD * KD * 4));
            CUDA_CHECK(cudaMemset(x.conv_hist, 0, (size_t)9 * HK * 4));
            a.push_back(x.S); bb.push_back(x.snap); c_.push_back(x.conv_hist); d.push_back(x.conv_rows);
        }
        if (Y.kc) {  // (GLM_SEQS=2 keeps GLM_MLA_POS off: one ctx-sized array per layer and sequence)
            const size_t C = E->ctx;
            x.kc = (bf16*)dalloc<char>(C * E->kvf.lat_b);
            x.pk = (float*)dalloc<char>((C / POOL + 1) * E->kvf.key_b);
            x.ki = dalloc<float>((size_t)E->kring * ID);
            x.gsc = dalloc<float>((size_t)E->kring * ID);
        }
    }
    auto up = [&](std::vector<float*>& v) {
        float** p_ = dalloc<float*>(v.size() + 1);
        CUDA_CHECK(cudaMemcpy(p_, v.data(), v.size() * sizeof(float*), cudaMemcpyHostToDevice));
        return p_;
    };
    b.d_kS = up(a); b.d_ksnap = up(bb); b.d_khist = up(c_); b.d_krows = up(d);
    b.d_pos = dalloc<int>(1);
    CUDA_CHECK(cudaMemset(b.d_pos, 0, 4));
    b.d_acc = dalloc<int>(2);
    CUDA_CHECK(cudaMemset(b.d_acc, 0, 8));
    b.hfin = dalloc<float>((size_t)MR * H);
    if (E->mtp) {
        b.mx_ = dalloc<float>((size_t)MR * H);
        b.mh = dalloc<float>((size_t)MR * H);
        b.mhn = dalloc<float>((size_t)MR * H);
        b.d_mpos = dalloc<int>(1);
    }
    banks.push_back(b);
}
// review r16 L2: Worker-only prefill fields set by a prefill alloc_acts (slab tail or dry-run addresses) back to "none"
void Worker::clear_pf_fields() {
    sring = nullptr;
    sr_n = 0;
}
void Worker::use_dec() {
    static_cast<Acts&>(*this) = dec_acts;
    clear_pf_fields();
}
void Worker::view(int r0) { view_from(*this, dec_acts, r0); }
void Worker::view_from(Acts& a, const Acts& b, int r0) {
    a.R = b.R + (size_t)r0 * RW; a.mix = b.mix + (size_t)r0 * MIXS;
    a.mixp = b.mixp ? b.mixp + (size_t)r0 * std::max(H / 256, merge_mix_pf_parts()) * (NMIX + 1) : nullptr; a.post = b.post + (size_t)r0 * 4;
    a.comb = b.comb + (size_t)r0 * 16; a.xf = b.xf + (size_t)r0 * H; a.xb = b.xb + (size_t)r0 * H;
    a.part = b.part + (size_t)r0 * H; a.sum = b.sum + (size_t)r0 * H; a.ssp = b.ssp + (size_t)r0 * (H / 256);
    a.d_ids = b.d_ids + (size_t)r0 * TOPK; a.d_w = b.d_w + (size_t)r0 * TOPK;
}
