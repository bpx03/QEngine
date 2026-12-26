// Flash-Next / Qwen4 engine: loaders (host -> device): weights, expert groups, KV RAM mode, full buffers. Lines 1425-2771 of flash.cu before the R5 split.
// Holds: load_w4 / load_w8 / load_w8i / load_w16, Worker::load, prefetch_experts, view_groups, k_nf4_order, load_sh8 (the format branches kf_levels / nf4_layer_format: format.cuh), load_groups, kv_ram_mode / kv4_mode / kv_ram_tokens, alloc_full, bt_row_bytes / bt_buf.
// A piece of engine.cu, included there inside namespace flash (after load.cuh); not a standalone file.
// ---------------------------------------------------------------- loaders (host -> device)
namespace {
// rows of compressed-tensors INT4 matrices (weight_packed int32 [N][K/8], weight_scale 16-bit [N][K/128]), K columns
// [c0, c1) (multiple of 128), stacked; GLU: rows are [gate i][up i] halves to interleave per 16-row tile
W4 load_w4(const SafeTensors& st, const std::vector<RowSel>& rows, int c0, int c1, bool glu, Worker* w,
           void* (Worker::*alloc)(size_t), cudaStream_t s) {
    const TensorInfo& t0 = T(st, rows[0].name + ".weight_packed");
    const int K = (int)t0.shape[1] * 8;
    if (c1 < 0) { c0 = 0; c1 = K; }
    const int kl = c1 - c0;
    int n = 0;
    for (auto& r : rows) n += r.r1 - r.r0;
    CHECK(n % 16 == 0 && kl % 128 == 0 && c0 % 128 == 0, "w4 %s n=%d k=%d", rows[0].name.c_str(), n, kl);
    std::vector<int32_t> hq((size_t)n * kl / 8);
    std::vector<uint16_t> hs((size_t)n * kl / 128);
    int off = 0;
    for (auto& r : rows) {
        const TensorInfo& q = T(st, r.name + ".weight_packed");
        const TensorInfo& sc = T(st, r.name + ".weight_scale");
        CHECK((int)q.shape[1] * 8 == K, "K mismatch %s", r.name.c_str());
        for (int i = r.r0; i < r.r1; i++, off++) {
            memcpy(&hq[(size_t)off * kl / 8], q.data + ((size_t)i * (K / 8) + c0 / 8) * 4, kl / 2);
            memcpy(&hs[(size_t)off * kl / 128], sc.data + ((size_t)i * (K / 128) + c0 / 128) * 2, kl / 128 * 2);
        }
    }
    int32_t* dq0 = (int32_t*)g_s1.get(hq.size() * 4);
    bf16* ds0 = (bf16*)g_s2.get(hs.size() * 2);
    // H2D on the stream of the repack below (qfn_prefill_r4): a plain cudaMemcpy from pageable memory runs on the legacy
    // stream and may return before its DMA lands, and st_ is non-blocking (not ordered after the legacy stream): the
    // repack could read the reused scratch while it still held the previous tensor (weights loaded wrong at random)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) {
        CUDA_CHECK(cudaMemcpy(dq0, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds0, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    } else {
    CUDA_CHECK(cudaMemcpyAsync(dq0, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ds0, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice, s));
    }
    W4 out;
    out.n = n;
    out.k = kl;
    out.glu = glu;
    uint4* dq = (uint4*)(w->*alloc)(w4_qbytes(n, kl));
    bf16* ds = (bf16*)(w->*alloc)(w4_sbytes(n, kl));
    if (glu) {
        int32_t* gq = (int32_t*)g_s3.get(hq.size() * 4 + hs.size() * 2);
        bf16* gs = (bf16*)((char*)gq + hq.size() * 4);
        glu_interleave_rows(dq0, ds0, n, kl, gq, gs, s);
        repack_w4(gq, gs, n, kl, dq, ds, s);
    } else {
        repack_w4(dq0, ds0, n, kl, dq, ds, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    out.q = dq;
    out.s = ds;
    return out;
}
// bf16 rows -> W8 (INT8 g128 RTN on the GPU); rows/cols beyond the sources are zero (padding)
struct Bf16Block {
    const bf16* src;   // row-major, ld elements
    int ld, rows, cols;
    int dr, dc;        // destination row / col offset
};
W8 load_w8(int n, int k, const std::vector<Bf16Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<bf16> h((size_t)n * k, __float2bfloat16(0.f));
    for (auto& b : blocks)
        for (int i = 0; i < b.rows; i++) memcpy(&h[(size_t)(b.dr + i) * k + b.dc], b.src + (size_t)i * b.ld, b.cols * 2);
    bf16* d = (bf16*)g_s1.get(h.size() * 2);
    // H2D ordered with the conversion kernel on s (see load_w4: a plain cudaMemcpy raced the kernel on the non-blocking st_)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
    W8 out;
    out.n = n;
    out.k = k;
    out.q = (uint4*)(w->*alloc)(w8_qbytes(n, k));
    out.s = (bf16*)(w->*alloc)((size_t)n * (k / 128) * 2);
    quantize_w8(d, n, k, const_cast<uint4*>(out.q), const_cast<bf16*>(out.s), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
// pre-quantized INT8 rows (row-major int8 + bf16 group-128 scales, as the converter writes them from quantize_w8) -> W8
struct I8Block {
    const int8_t* q;   // row-major, ld elements
    const bf16* s;     // [rows][ld / 128]
    int ld, rows, cols;
    int dr, dc;        // destination row / col offset (dc % 128 == 0, source column offset already in q / s)
};
W8 load_w8i(int n, int k, const std::vector<I8Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<int8_t> hq((size_t)n * k, 0);
    std::vector<bf16> hs((size_t)n * (k / 128), __float2bfloat16(0.f));
    for (auto& b : blocks) {
        CHECK(b.ld % 128 == 0 && b.cols % 128 == 0 && b.dc % 128 == 0, "load_w8i: block not aligned to 128");
        for (int i = 0; i < b.rows; i++) {
            memcpy(&hq[(size_t)(b.dr + i) * k + b.dc], b.q + (size_t)i * b.ld, b.cols);
            memcpy(&hs[(size_t)(b.dr + i) * (k / 128) + b.dc / 128], b.s + (size_t)i * (b.ld / 128), b.cols / 128 * 2);
        }
    }
    int8_t* dq = (int8_t*)g_s1.get(hq.size());
    bf16* ds = (bf16*)g_s2.get(hs.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice, s));
    W8 out;
    out.n = n;
    out.k = k;
    out.q = (uint4*)(w->*alloc)(w8_qbytes(n, k));
    out.s = (bf16*)(w->*alloc)((size_t)n * (k / 128) * 2);
    tile_w8(dq, ds, n, k, const_cast<uint4*>(out.q), const_cast<bf16*>(out.s), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
struct Int8Block { std::string base; int r0, rows, c0, cols, dr, dc; };
W8 load_w8_packed(const SafeTensors& tensors, int n, int k, const std::vector<Int8Block>& blocks,
                  Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t stream) {
    if (n <= 0 || k <= 0 || k % 128) throw std::runtime_error("packed W8: invalid destination shape");
    const int padded = (n + 15) / 16 * 16;
    struct Source { const TensorInfo *q, *s; int k; };
    std::vector<Source> sources;
    for (const auto& b : blocks) {
        const auto& q = tensors.get(b.base + ".weight_packed");
        if (q.shape.size() != 2) throw std::runtime_error(b.base + ": expected rank-2 packed projection");
        std::vector<long long> logical = {q.shape[0], q.shape[1] * 4};
        checkpoint_detail::validate_int8_tensor(tensors, b.base, logical);
        if (b.r0 < 0 || b.rows <= 0 || b.r0 + b.rows > logical[0] || b.c0 < 0 || b.cols <= 0
            || b.c0 % 128 || b.cols % 128 || b.dc % 128 || b.c0 + b.cols > logical[1]
            || b.dr < 0 || b.dc < 0 || b.dr + b.rows > n || b.dc + b.cols > k)
            throw std::runtime_error(b.base + ": packed W8 slice outside source/destination or not g128 aligned");
        sources.push_back({&q, &tensors.get(b.base + ".weight_scale"), (int)logical[1]});
    }
    W8 out;
    out.n = padded; out.k = k;
    out.q = (uint4*)(w->*alloc)(w8_qbytes(padded, k));
    out.s = (bf16*)(w->*alloc)((size_t)padded * (k / 128) * 2);
    constexpr int BR = 256;
    const size_t qb = (size_t)BR * k, sb = (size_t)BR * (k / 128) * 2, slot_bytes = qb + sb;
    char* host = g_hs.get(2 * slot_bytes);
    char* device = (char*)g_s1.get(2 * slot_bytes);
    cudaEvent_t ev[2];
    for (auto& x : ev) CUDA_CHECK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};
    for (int tile = 0, bi = 0; tile < padded; tile += BR, bi ^= 1) {
        const int rows = std::min(BR, padded - tile);
        if (rec[bi]) CUDA_CHECK(cudaEventSynchronize(ev[bi]));
        char* hb = host + (size_t)bi * slot_bytes;
        char* db = device + (size_t)bi * slot_bytes;
        const size_t qn = (size_t)rows * k, sn = (size_t)rows * (k / 128) * 2;
        memset(hb, 128, qn);
        auto* scales = (bf16*)(hb + qb);
        std::fill(scales, scales + (size_t)rows * (k / 128), __float2bfloat16(1.f));
        for (size_t si = 0; si < blocks.size(); ++si) {
            const auto& b = blocks[si]; const auto& src = sources[si];
            for (int row = std::max(tile, b.dr); row < std::min(tile + rows, b.dr + b.rows); ++row) {
                const size_t sr = (size_t)(b.r0 + row - b.dr);
                memcpy(hb + (size_t)(row - tile) * k + b.dc, src.q->data + sr * src.k + b.c0, b.cols);
                memcpy(scales + (size_t)(row - tile) * (k / 128) + b.dc / 128,
                       src.s->data + (sr * (src.k / 128) + b.c0 / 128) * 2, (size_t)(b.cols / 128) * 2);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(db, hb, qn, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(db + qb, hb + qb, sn, cudaMemcpyHostToDevice, stream));
        repack_w8((const int32_t*)db, (const bf16*)(db + qb), rows, k,
                  const_cast<uint4*>(out.q) + (size_t)tile * k / 16,
                  const_cast<bf16*>(out.s) + (size_t)tile * (k / 128), stream);
        CUDA_CHECK(cudaEventRecord(ev[bi], stream));
        rec[bi] = true;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (auto& x : ev) CUDA_CHECK(cudaEventDestroy(x));
    return out;
}
W16 load_w16(int n, int k, const std::vector<Bf16Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<bf16> h((size_t)n * k, __float2bfloat16(0.f));
    for (auto& b : blocks)
        for (int i = 0; i < b.rows; i++) memcpy(&h[(size_t)(b.dr + i) * k + b.dc], b.src + (size_t)i * b.ld, b.cols * 2);
    bf16* d = (bf16*)g_s1.get(h.size() * 2);
    // H2D ordered with the conversion kernel on s (see load_w4: a plain cudaMemcpy raced the kernel on the non-blocking st_)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
    W16 out;
    out.n = n;
    out.k = k;
    out.w = (uint4*)(w->*alloc)(w16_bytes(n, k));
    repack_w16(d, n, k, const_cast<uint4*>(out.w), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
const bf16* B(const SafeTensors& st, const std::string& n) { return (const bf16*)T(st, n).data; }
}  // namespace

void Worker::load(const SafeTensors& st, const HostTables& ht, const SafeTensors* mst) {
    // dynamic expert budget (default with the expert cache): device-resident groups = what fits after everything else
    ec_defer_ = !(env_int("FLASH_EC", 1) == 0) && !(env_int("FLASH_EC_BUDGET", 1) == 0);
    CUDA_CHECK(cudaSetDevice(dev_));
    auto A = &Worker::dalloc;
    embed_ = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&embed_, (void*)ht.embed, 0));
    auto bf_dev = [&](const bf16* src, size_t n) {
        bf16* d = (bf16*)dalloc(n * 2);
        CUDA_CHECK(cudaMemcpy(d, src, n * 2, cudaMemcpyHostToDevice));
        return d;
    };
    auto f32_dev = [&](std::vector<float> v) {
        float* d = (float*)dalloc(v.size() * 4);
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto hc_from = [&](const SafeTensors& st, const std::string& pre, bool inject) {
        HcW w;
        w.inject = inject;
        std::vector<Bf16Block> db = {{B(st, pre + "input_mix_weight_down.weight"), RW, LOWRANK, RW, 0, 0}};
        if (inject) db.push_back({B(st, pre + "block_inject_weight.weight"), RW, HC, RW, LOWRANK, 0});
        static const bool fused = env_int("FLASH_HCF", 1);
#ifdef QE_Q35
        // [q35-hcf0] the unfused HC read (k_hc_norm + gemv + k_hc_mid + k_hc_mix) has no buffers in this build (hn_ / z_
        // are never allocated): refused at load with a clear message instead of an illegal address at the first prefill
        if (!fused) throw std::runtime_error("flash: FLASH_HCF=0 (unfused hyper-connection weights) is not supported by the "
                                             "this build; unset FLASH_HCF");
#endif
        w.norm = bf_dev(B(st, pre + "hc_norm.weight"), RW);
        if (fused) {
            const bf16* nw = B(st, pre + "hc_norm.weight");
            std::vector<bf16> dh((size_t)HCD_ROWS * RW, __float2bfloat16(0.f));
            const bf16* dsrc = B(st, pre + "input_mix_weight_down.weight");
            const bf16* isrc = inject ? B(st, pre + "block_inject_weight.weight") : nullptr;
            for (int j = 0; j < LOWRANK + (inject ? HC : 0); j++) {
                const bf16* row = j < LOWRANK ? dsrc + (size_t)j * RW : isrc + (size_t)(j - LOWRANK) * RW;
                for (int k = 0; k < RW; k++)
                    dh[(size_t)j * RW + k] = __float2bfloat16(__bfloat162float(row[k]) * (1.f + __bfloat162float(nw[k])));
            }
            w.fd = load_w8(HCD_ROWS, RW, {{dh.data(), RW, HCD_ROWS, RW, 0, 0}}, this, A, st_);
            // up: rows permuted (tile T, row dd * 4 + i <-> U row i * 2560 + 4T + dd), INT8 g64, fragment order
            const bf16* us = B(st, pre + "input_mix_weight_up.weight");
            constexpr int KS = LOWRANK / 16, NG = LOWRANK / 64, TILES = RW / 16;
            std::vector<uint8_t> qb((size_t)TILES * (KS / 2) * 32 * 16);
            std::vector<__half> sb((size_t)TILES * NG * 16);
            for (int T = 0; T < TILES; T++)
                for (int rr = 0; rr < 16; rr++) {
                    const int dd = rr / 4, i = rr % 4;
                    const bf16* row = us + ((size_t)i * H + 4 * T + dd) * LOWRANK;
                    for (int gi = 0; gi < NG; gi++) {
                        float mx = 0.f;
                        for (int k = 0; k < 64; k++) mx = std::max(mx, fabsf(__bfloat162float(row[gi * 64 + k])));
                        const __half sh = __float2half(mx / 127.f);
                        const float sc = __half2float(sh), inv = sc > 0.f ? 1.f / sc : 0.f;
                        sb[((size_t)T * NG + gi) * 16 + rr] = sh;
                        for (int k = gi * 64; k < gi * 64 + 64; k++) {
                            const int qi = std::max(-127, std::min(127, (int)lrintf(__bfloat162float(row[k]) * inv)));
                            const int ks = k >> 4, col = k & 15;
                            const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
                            const int ln = (rr & 7) * 4 + tq;
                            const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
                            qb[(((size_t)T * (KS / 2) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8 + ai] = (uint8_t)(int8_t)qi;
                        }
                    }
                }
            w.uq = (uint4*)dalloc(qb.size());
            w.us = (__half*)dalloc(sb.size() * 2);
            CUDA_CHECK(cudaMemcpy(w.uq, qb.data(), qb.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w.us, sb.data(), sb.size() * 2, cudaMemcpyHostToDevice));
            return w;
        }
        static const int hc16 = env_int("FLASH_HC16", 0);  // bit 0: down bf16, bit 1: up bf16
        if (hc16 & 1) w.down16 = load_w16(HCD_ROWS, RW, db, this, A, st_);
        else w.down = load_w8(HCD_ROWS, RW, db, this, A, st_);
        if (hc16 & 2) w.up16 = load_w16(RW, HCU_K, {{B(st, pre + "input_mix_weight_up.weight"), LOWRANK, RW, LOWRANK, 0, 0}}, this, A, st_);
        else w.up = load_w8(RW, HCU_K, {{B(st, pre + "input_mix_weight_up.weight"), LOWRANK, RW, LOWRANK, 0, 0}}, this, A, st_);
        return w;
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, ql = p_.q1 - p_.q0;
    // one decoder layer (trunk layer li, or the MTP block with li = -1) from tensors under `pre`
    auto load_layer = [&](const SafeTensors& st, Layer& L, const std::string& pre, int li) {
        L.full = st.has(pre + "self_attn.q_proj.weight") || st.has(pre + "self_attn.q_proj.weight_packed");  // (packed: [q35-i4a-qsa] / W8)
        const bool linear = st.has(pre + "linear_attn.in_proj_qkv.weight") || st.has(pre + "linear_attn.in_proj_qkv.weight_packed");
        if (L.full == linear) throw std::runtime_error(pre + ": expected exactly one QSA/DeltaNet projection family");
        L.hca = hc_from(st, pre + "attn_hyper_connection.", true);
        L.hcm = hc_from(st, pre + "mlp_hyper_connection.", true);
        if (!L.full) {
            const std::string d = pre + "linear_attn.";
            // a checkpoint may carry the GDN projections in BF16 (then INT8 g128 at load, like QSA) or packed INT4
            // a checkpoint may carry the GDN projections as INT8 g128 (int8 ".weight" + bf16 ".weight_scale", the values
            // quantize_w8 computes: loaded as they are), as BF16 (INT8 g128 at load, the same values) or packed INT4
            const bool in8 = st.has(d + "in_proj_qkv.weight"), out8 = st.has(d + "out_proj.weight");
            const long long NQKV = 2LL * LNK * DK + LNV * DV, NZ = (long long)LNV * DV;
            auto chk = [&](const std::string& nm, long long r, long long c) {  // BF16 [r, c] or I8 [r, c] + BF16 scales [r, c/128]
                const TensorInfo& t = T(st, nm + ".weight");
                if (t.dtype == "I8") {
                    CHECK(t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c) && st.has(nm + ".weight_scale"),
                          "flash: %s: expected I8 [%lld, %lld] + weight_scale", nm.c_str(), r, c);
                    const TensorInfo& ts = T(st, nm + ".weight_scale");
                    CHECK(ts.dtype == "BF16" && ts.shape == std::vector<long long>({r, c / 128}) && ts.nbytes == (size_t)(r * (c / 128) * 2),
                          "flash: %s.weight_scale: expected BF16 [%lld, %lld]", nm.c_str(), r, c / 128);
                    return true;
                }
                CHECK(t.dtype == "BF16" && t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c * 2),
                      "flash: %s: expected BF16 or I8 [%lld, %lld]", nm.c_str(), r, c);
                if (st.has(nm + ".weight_scale")) fprintf(stderr, "[flash] warning: %s.weight_scale ignored (BF16 weight)\n", nm.c_str());
                return false;
            };
            bool in_i8 = false, out_i8 = false;
            if (in8 || st.has(d + "in_proj_z.weight")) {
                CHECK(in8 && st.has(d + "in_proj_z.weight"), "flash: %s carries only one of in_proj_qkv / in_proj_z unpacked", d.c_str());
                in_i8 = chk(d + "in_proj_qkv", NQKV, H);
                CHECK(chk(d + "in_proj_z", NZ, H) == in_i8, "flash: %s in_proj_qkv / in_proj_z: mixed BF16 / INT8", d.c_str());
            }
            if (out8) out_i8 = chk(d + "out_proj", H, NZ);
            if (format_ == WeightFormat::Int8) {
                L.dn_in8 = load_w8_packed(st, 2 * kl * DK + 2 * vl * DV, H, {
                    {d + "in_proj_qkv", p_.k0 * DK, kl * DK, 0, H, 0, 0},
                    {d + "in_proj_qkv", LNK * DK + p_.k0 * DK, kl * DK, 0, H, kl * DK, 0},
                    {d + "in_proj_qkv", 2 * LNK * DK + p_.v0 * DV, vl * DV, 0, H, 2 * kl * DK, 0},
                    {d + "in_proj_z", p_.v0 * DV, vl * DV, 0, H, 2 * kl * DK + vl * DV, 0}}, this, A, st_);
            } else if (in8 && in_i8) {
                const int8_t* qkv = (const int8_t*)T(st, d + "in_proj_qkv.weight").data;
                const int8_t* z = (const int8_t*)T(st, d + "in_proj_z.weight").data;
                const bf16* sq = B(st, d + "in_proj_qkv.weight_scale");
                const bf16* sz = B(st, d + "in_proj_z.weight_scale");
                const int G = H / 128;
                L.dn_in8 = load_w8i(2 * kl * DK + 2 * vl * DV, H,
                                    {{qkv + (size_t)p_.k0 * DK * H, sq + (size_t)p_.k0 * DK * G, H, kl * DK, H, 0, 0},
                                     {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, sq + (size_t)(LNK * DK + p_.k0 * DK) * G, H, kl * DK, H, kl * DK, 0},
                                     {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, sq + (size_t)(2 * LNK * DK + p_.v0 * DV) * G, H, vl * DV, H, 2 * kl * DK, 0},
                                     {z + (size_t)p_.v0 * DV * H, sz + (size_t)p_.v0 * DV * G, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}},
                                    this, A, st_);
            } else if (in8) {
                const bf16* qkv = B(st, d + "in_proj_qkv.weight");
                const bf16* z = B(st, d + "in_proj_z.weight");
                L.dn_in8 = load_w8(2 * kl * DK + 2 * vl * DV, H,
                                   {{qkv + (size_t)p_.k0 * DK * H, H, kl * DK, H, 0, 0},
                                    {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, H, kl * DK, H, kl * DK, 0},
                                    {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, H, vl * DV, H, 2 * kl * DK, 0},
                                    {z + (size_t)p_.v0 * DV * H, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}},
                                   this, A, st_);
            } else {
            CHECK(st.has(d + "in_proj_qkv.weight_packed"), "flash: %s: no in_proj_qkv weights (neither INT4 packed nor INT8 / BF16): "
                  "a checkpoint for another QEngine version?", d.c_str());
            L.dn_in = load_w4(st, {{d + "in_proj_qkv", p_.k0 * DK, p_.k1 * DK},
                                   {d + "in_proj_qkv", LNK * DK + p_.k0 * DK, LNK * DK + p_.k1 * DK},
                                   {d + "in_proj_qkv", 2 * LNK * DK + p_.v0 * DV, 2 * LNK * DK + p_.v1 * DV},
                                   {d + "in_proj_z", p_.v0 * DV, p_.v1 * DV}},
                              0, -1, false, this, A, st_);
            }
            static_assert(DV % 128 == 0, "out_proj column slices must start on a 128 group");
            if (format_ == WeightFormat::Int8)
                L.dn_out8 = load_w8_packed(st, H, vl * DV, {{d + "out_proj", 0, H, p_.v0 * DV, vl * DV, 0, 0}}, this, A, st_);
            else if (out8 && out_i8)  // columns v0*DV .. v1*DV of [H, LNV*DV]: the scale columns start at v0*DV/128
                L.dn_out8 = load_w8i(H, vl * DV, {{(const int8_t*)T(st, d + "out_proj.weight").data + (size_t)p_.v0 * DV,
                                                   B(st, d + "out_proj.weight_scale") + (size_t)p_.v0 * DV / 128, LNV * DV, H, vl * DV, 0, 0}},
                                     this, A, st_);
            else if (out8)
                L.dn_out8 = load_w8(H, vl * DV, {{B(st, d + "out_proj.weight") + (size_t)p_.v0 * DV, LNV * DV, H, vl * DV, 0, 0}},
                                    this, A, st_);
            else
            L.dn_out = load_w4(st, {{d + "out_proj", 0, H}}, p_.v0 * DV, p_.v1 * DV, false, this, A, st_);
            L.dn_ab = load_w16(dn_ab_ld(vl), H, {{B(st, d + "in_proj_b.weight") + (size_t)p_.v0 * H, H, vl, H, 0, 0},
                                       {B(st, d + "in_proj_a.weight") + (size_t)p_.v0 * H, H, vl, H, vl, 0}},
                               this, A, st_);
            const int ch = 2 * kl * DK + vl * DV;
            std::vector<bf16> cw((size_t)ch * 4);
            const bf16* c = B(st, d + "conv1d.weight");
            int o = 0;
            for (int i = p_.k0 * DK; i < p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = LNK * DK + p_.k0 * DK; i < LNK * DK + p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = 2 * LNK * DK + p_.v0 * DV; i < 2 * LNK * DK + p_.v1 * DV; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            L.conv_w = bf_dev(cw.data(), cw.size());
            std::vector<float> Av(vl), dt(vl);
            const bf16* al = B(st, d + "A_log");
            const bf16* db = B(st, d + "dt_bias");
            for (int i = 0; i < vl; i++) {
                Av[i] = -expf(__bfloat162float(al[p_.v0 + i]));
                dt[i] = __bfloat162float(db[p_.v0 + i]);
            }
            L.A = f32_dev(Av);
            L.dtb = f32_dev(dt);
            L.dn_norm = bf_dev(B(st, d + "norm.weight"), DV);
        } else {
            const std::string a = pre + "self_attn.";
            // [q35-i4a-qsa] INT4 checkpoint: no BF16 q/k/v/o. BF16 wins when both are present: the MTP block's
            // mtp-int4.safetensors also carries packed q/o next to mtp.safetensors' BF16 ones (QFN and Qwen4 alike), and
            // taking the packed ones moved the MTP drafts (QFN det md5 27dcfe53 -> e4cf80e1, Qwen4 29a8d575 -> d6deb7ed)
            const bool q4 = format_ != WeightFormat::Int8 && !st.has(a + "q_proj.weight") && st.has(a + "q_proj.weight_packed");
            const bf16* q = (format_ == WeightFormat::Int8 || q4) ? nullptr : B(st, a + "q_proj.weight");
            // rows [q of nqp heads][gate of the local heads][k 2][v 2]: variant B (default) q only of the local heads
            // (exchanged between the cards), FLASH_QSA_A=1 q of all 24 heads on every card
            const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
            if (format_ == WeightFormat::Int8) {
                std::vector<Int8Block> blocks;
                for (int h = 0; h < nqp; h++) blocks.push_back({a + "q_proj", (qh0 + h) * 2 * HD, HD, 0, H, h * HD, 0});
                for (int h = p_.q0; h < p_.q1; h++) blocks.push_back({a + "q_proj", h * 2 * HD + HD, HD, 0, H, nqp * HD + (h - p_.q0) * HD, 0});
                blocks.push_back({a + "k_proj", 0, NKV * HD, 0, H, (nqp + ql) * HD, 0});
                blocks.push_back({a + "v_proj", 0, NKV * HD, 0, H, (nqp + ql + NKV) * HD, 0});
                L.qkv = load_w8_packed(st, (nqp + ql + 2 * NKV) * HD, H, blocks, this, A, st_);
                if (qx_on_) {
                    std::vector<Int8Block> peers;
                    int j = 0;
                    for (int g = 0; g < p_.ngpu; g++)
                        if (g != p_.rank)
                            for (int h = g * QPC(p_); h < (g + 1) * QPC(p_); h++, j++)
                                peers.push_back({a + "q_proj", h * 2 * HD, HD, 0, H, j * HD, 0});
                    L.qx = load_w8_packed(st, j * HD, H, peers, this, A, st_);
                    if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * j * HD * 4);
                }
                L.o = load_w8_packed(st, H, ql * HD, {{a + "o_proj", 0, H, p_.q0 * HD, ql * HD, 0, 0}}, this, A, st_);
            } else if (q4) {  // [q35-i4a-qsa] INT4 g128 checkpoint (opt-in): the same rows, packed
                CHECK(st.has(a + "k_proj.weight_packed") && st.has(a + "v_proj.weight_packed") && st.has(a + "o_proj.weight_packed"),
                      "flash: %s: q_proj packed INT4 but k / v / o_proj not", a.c_str());
                std::vector<RowSel> qr;
                for (int h = 0; h < nqp; h++) qr.push_back({a + "q_proj", (qh0 + h) * 2 * HD, (qh0 + h) * 2 * HD + HD});
                for (int h = p_.q0; h < p_.q1; h++) qr.push_back({a + "q_proj", h * 2 * HD + HD, h * 2 * HD + 2 * HD});
                qr.push_back({a + "k_proj", 0, NKV * HD});
                qr.push_back({a + "v_proj", 0, NKV * HD});
                L.qkv4 = load_w4(st, qr, 0, -1, false, this, A, st_);
                L.qkv.n = L.qkv4.n; L.qkv.k = H;
                if (qx_on_) {
                    std::vector<RowSel> xr;
                    for (int g = 0; g < p_.ngpu; g++)
                        if (g != p_.rank)
                            for (int h = g * QPC(p_); h < (g + 1) * QPC(p_); h++) xr.push_back({a + "q_proj", h * 2 * HD, h * 2 * HD + HD});
                    L.qx4 = load_w4(st, xr, 0, -1, false, this, A, st_);
                    L.qx.n = L.qx4.n; L.qx.k = H;
                    if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * L.qx4.n * 4);
                }
                L.o4 = load_w4(st, {{a + "o_proj", 0, H}}, p_.q0 * HD, p_.q1 * HD, false, this, A, st_);
                L.o.n = H; L.o.k = ql * HD;
            } else {
            std::vector<Bf16Block> qb;
            for (int h = 0; h < nqp; h++) qb.push_back({q + (size_t)(qh0 + h) * 2 * HD * H, H, HD, H, h * HD, 0});
            for (int h = p_.q0; h < p_.q1; h++) qb.push_back({q + ((size_t)h * 2 * HD + HD) * H, H, HD, H, nqp * HD + (h - p_.q0) * HD, 0});
            qb.push_back({B(st, a + "k_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD, 0});
            qb.push_back({B(st, a + "v_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD + NKV * HD, 0});
            L.qkv = load_w8(nqp * HD + ql * HD + 2 * NKV * HD, H, qb, this, A, st_);
            if (qx_on_) {
                std::vector<Bf16Block> xb;
                int j = 0;
                for (int g = 0; g < p_.ngpu; g++)
                    if (g != p_.rank)
                        for (int h = g * QPC(p_); h < (g + 1) * QPC(p_); h++, j++)
                            xb.push_back({q + (size_t)h * 2 * HD * H, H, HD, H, j * HD, 0});
                L.qx = load_w8(j * HD, H, xb, this, A, st_);
                if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * j * HD * 4);
            }
            L.o = load_w8(H, ql * HD, {{B(st, a + "o_proj.weight") + p_.q0 * HD, NQ * HD, H, ql * HD, 0, 0}}, this, A, st_);
            }
            L.idx = load_w16((IDX_NH + 1) * IDX_HD, H, {{B(st, a + "indexer.index_qk_proj.weight"), H, (IDX_NH + 1) * IDX_HD, H, 0, 0}}, this, A, st_);
            L.q_norm = bf_dev(B(st, a + "q_norm.weight"), HD);
            L.k_norm = bf_dev(B(st, a + "k_norm.weight"), HD);
            L.iq_norm = bf_dev(B(st, a + "indexer.q_layernorm.weight"), IDX_HD);
            L.ik_norm = bf_dev(B(st, a + "indexer.k_layernorm.weight"), IDX_HD);
        }
        // MoE
        static const bool r8 = env_int("FLASH_ROUTER8", 1);
        if (r8)
            L.router8 = load_w8(RROWS, H, {{B(st, pre + "mlp.gate.weight"), H, NE, H, 0, 0},
                                         {B(st, pre + "mlp.shared_expert_gate.weight"), H, 1, H, NE, 0}},
                                this, A, st_);
        else
            L.router = load_w16(RROWS, H, {{B(st, pre + "mlp.gate.weight"), H, NE, H, 0, 0},
                                         {B(st, pre + "mlp.shared_expert_gate.weight"), H, 1, H, NE, 0}},
                                this, A, st_);
        if (views() && li >= 0) {
            // mode A shared expert views: no trunk expert weights of its own (the MTP block keeps its own groups: the
            // expert-cache table covers the trunk layers only)
            view_groups(L, li, st, pre);
        } else if (li >= 0 && ec_defer_) {
            // trunk expert groups are loaded last (Worker::load_deferred_groups, from alloc_state): the groups that fit
            // the memory left after every other allocation stay on the device, the rest is host-backed
            ec_defer_l_.push_back({&st, pre, li});
        } else {
            std::vector<char> isc((NE + 1) * NGRP, 0);
            if (li >= 0 && li < (int)cold_.size())
                for (int e : cold_[li]) for (int g = 0; g < NGRP; g++) isc[e * NGRP + g] = 1;
            load_groups(st, L, pre, isc);
        }
        if (li == PLE_LAYER) {
            const std::string pl = pre + "ple.";
            if (format_ == WeightFormat::Int8) {
                L.ple_key8 = load_w8_packed(st, RW, H, {{pl + "key_proj", 0, RW, 0, H, 0, 0}}, this, A, st_);
                L.ple_val8 = load_w8_packed(st, H, H, {{pl + "value_proj", 0, H, 0, H, 0, 0}}, this, A, st_);
            } else
#ifdef QE_Q35
            if (st.has(pl + "key_proj.weight")) {  // [q35-nf4] BF16 key / value (A-NF4): INT8 g128 at load (quantize_w8)
                for (auto [n, r] : {std::pair<const char*, int>{"key_proj.weight", RW}, {"value_proj.weight", H}}) {  // [q35-nf4 L7]
                    const TensorInfo& t = st.get(pl + n);
                    CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == H,
                          "flash: %s%s: BF16 [%d x %d] expected", pl.c_str(), n, r, H);
                }
                L.ple_key8 = load_w8(RW, H, {{B(st, pl + "key_proj.weight"), H, RW, H, 0, 0}}, this, A, st_);
                L.ple_val8 = load_w8(H, H, {{B(st, pl + "value_proj.weight"), H, H, H, 0, 0}}, this, A, st_);
            } else
#endif
            {
            L.ple_key = load_w4(st, {{pl + "key_proj", 0, RW}}, 0, -1, false, this, A, st_);
            L.ple_val = load_w4(st, {{pl + "value_proj", 0, H}}, 0, -1, false, this, A, st_);
            }
            L.ple_nk = bf_dev(B(st, pl + "norm_key.weight"), RW);
            L.ple_nq = bf_dev(B(st, pl + "norm_query.weight"), RW);
            L.ple_nc = bf_dev(B(st, pl + "norm_conv.weight"), RW);
            L.ple_conv = bf_dev(B(st, pl + "conv1d.weight"), (size_t)RW * 4);
        }
    };
    L_.resize(LAYERS);
    for (int li = 0; li < LAYERS; li++) {
        if (!layer_here(li)) { L_[li].here = false; continue; }  // pipeline stage: another stage's layer
        small_abort_point();  // ([q4-two-small-r2fix] review L1)
        load_layer(st, L_[li], P + "layers." + std::to_string(li) + ".", li);
    }
    if (p_.last()) mixer_ = hc_from(st, P + "hyper_connection_mixer.", false);
    {  // [q35-i4a-pf8] prefill: dense INT4 matrices (GDN in / out, QSA) expanded to INT8 per use, W8A8 row GEMMs
#ifdef QE_Q35
        static const bool on = env_int("FLASH_W4PF8", 1);
#else
        static const bool on = env_int("FLASH_W4PF8", 0);  // [q4int2-review M5] QFN (INT4-GDN checkpoint): gemm_w4 as before
#endif
        size_t mx = 0;
        for (auto& L : L_)
            for (const W4* w : {&L.dn_in, &L.dn_out, &L.qkv4, &L.o4, &L.qx4})
                if (w->q && !w->glu && w->bits == 4) mx = std::max(mx, w8_qbytes(w->n, w->k));
        if (on && mx) {
            w48_ = (uint4*)dalloc(mx);
            if (p_.rank == 0) fprintf(stderr, "[flash] dense INT4: prefill expands each matrix to INT8 (%.1f MB scratch; FLASH_W4PF8=0: INT4 GEMM)\n", mx / 1e6);
        }
    }
    if (mst && p_.last()) {  // MTP block: one QSA layer + MoE + hyper-connections, its own head mixer; embed / lm_head shared
        const SafeTensors& ms = *mst;
        load_layer(ms, mtp_, "mtp.layers.0.", -1);
        mtp_mixer_ = hc_from(ms, "mtp.hyper_connection_mixer.", false);
        if (format_ == WeightFormat::Int8) {
            // mtp.fc_embedding may be [H, 2H] or [H, H]; packing columns [0, H) takes the token-embedding half in both cases
            mtp_fce_ = load_w8_packed(ms, H, H, {{"mtp.fc_embedding", 0, H, 0, H, 0, 0}}, this, A, st_);
            mtp_fch_ = load_w8_packed(ms, H, H, {{"mtp.fc_hidden", 0, H, 0, H, 0, 0}}, this, A, st_);
        } else {
            mtp_fce_ = load_w8(H, H, {{B(ms, "mtp.fc_embedding.weight"), H, H, H, 0, 0}}, this, A, st_);
            mtp_fch_ = load_w8(H, H, {{B(ms, "mtp.fc_hidden.weight"), H, H, H, 0, 0}}, this, A, st_);
        }
        mtp_pre_e_ = bf_dev(B(ms, "mtp.pre_fc_norm_embedding.weight"), H);
        mtp_pre_h_ = bf_dev(B(ms, "mtp.pre_fc_norm_hidden.weight"), RW);
        has_mtp_ = true;
    }
    if (p_.last()) {  // (pipeline: the head lives on the last stage only)
        const bf16* lm = B(st, "lm_head.weight");
        const int nv = p_.voc1 - p_.voc0;
        // rows permuted: the draft vocabulary of this slice first (its first ndraft_ rows are the draft head), map_ =
        // local row -> token id
        std::vector<int> rows;
        std::vector<char> in(nv, 0);
        for (int t : draft_ids_)
            if (t >= p_.voc0 && t < p_.voc1 && !in[t - p_.voc0]) { in[t - p_.voc0] = 1; rows.push_back(t); }
        ndraft_ = ((int)rows.size() + 15) / 16 * 16;
        for (int t = p_.voc0; t < p_.voc1; t++) if (!in[t - p_.voc0]) rows.push_back(t);
        std::vector<Bf16Block> bl;
        for (int i = 0; i < nv; i++) bl.push_back({lm + (size_t)rows[i] * H, H, 1, H, i, 0});
        lmap_ = (int*)dalloc((size_t)nv * 4);
        CUDA_CHECK(cudaMemcpy(lmap_, rows.data(), (size_t)nv * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
        h4r_ = std::max(0, std::min(env_int("FLASH_HEAD4R", 16), kH4MaxR));  // [q35-head4r]
#else
        h4r_ = std::max(0, std::min(env_int("FLASH_HEAD4R", 0), kH4MaxR));
#endif
        if (h4r_ > 0 && nv % 16 == 0) {
            const size_t hb = (size_t)nv * H * 2;
            // [q35-rev-m4] within the host's headroom (else the INT8 head), freed by qe_destroy (free_head_host)
            if ((size_t)std::max<long long>(0, (long long)qe_hostmem::headroom(true)) < hb ||
                cudaHostAlloc((void**)&h4host_, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                h4host_ = nullptr;
                h4r_ = 0;
                fprintf(stderr, "[flash] verify head: no pinned memory for the bf16 rescore rows: INT8 head\n");
            } else {
                for (int i = 0; i < nv; i++) memcpy(h4host_ + (size_t)i * H, lm + (size_t)rows[i] * H, (size_t)H * 2);
                int32_t* tq = nullptr;
                bf16* ts = nullptr;
                {  // [q4-i59 M2] a D3 C worker's load: out of memory here falls back to plain TP2 like dalloc (nothing kept)
                    cudaError_t r = cudaMalloc(&tq, w4_qbytes(nv, H));
                    if (r == cudaSuccess) {
                        r = cudaMalloc(&ts, w4_sbytes(nv, H));
                        if (r != cudaSuccess) { cudaFree(tq); tq = nullptr; }
                    }
                    if (r == cudaErrorMemoryAllocation && g_load_oom_throw) {
                        (void)cudaGetLastError();
                        throw QeDevOom();
                    }
                    CUDA_CHECK(r);
                }
                quantize_w4_rtn(h4host_, nv, H, tq, ts, st_);  // (reads the mapped pinned rows over the bus, once)
                lm4_.n = nv;
                lm4_.k = H;
                try {
                    lm4_.q = (const uint4*)dalloc(w4_qbytes(nv, H));
                    lm4_.s = (const bf16*)dalloc(w4_sbytes(nv, H));
                } catch (const std::bad_alloc&) {  // [q4-i59 M2] (the temporaries back first)
                    (void)cudaStreamSynchronize(st_);
                    cudaFree(tq);
                    cudaFree(ts);
                    throw;
                }
                repack_w4(tq, ts, nv, H, (uint4*)lm4_.q, (bf16*)lm4_.s, st_);
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(tq));
                CUDA_CHECK(cudaFree(ts));
                h4ws_ = h4_ws(dalloc(h4_ws_bytes(kH4MaxRows)), kH4MaxRows);
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] verify head: INT4 screen (%.2f GB) + exact bf16 rescore of the top %d from %.2f GB "
                            "pinned host rows (FLASH_HEAD4R=0: INT8 head)\n",
                            (w4_qbytes(nv, H) + w4_sbytes(nv, H)) / 1e9, h4r_, hb / 1e9);
            }
        }
        // [q35-head8drop] the INT8 head (0.51 GB) only when something reads it: no two-stage head, FLASH_HEAD_INT8=1, or
        // drafts from its leading rows (no balanced draft head: FLASH_DRAFT_BAL=0 or no token_rank.bin)
#ifdef QE_Q35
        static const bool keep8 = env_int("FLASH_HEAD_INT8", 0) != 0;
#else
        static const bool keep8 = true;
#endif
        static const bool bal0 = env_int("FLASH_DRAFT_BAL", 1);
        if (keep8 || h4r_ <= 0 || !h4host_ || !bal0 || draft_ids_.empty()) lm_ = load_w8(nv, H, bl, this, A, st_);
        else if (p_.rank == 0)
            fprintf(stderr, "[flash] verify head: no INT8 head (%.2f GB free for experts / KV): every head row takes the two-stage "
                    "head (FLASH_HEAD_INT8=1 keeps it)\n", (double)nv * H / 1e9);
        if (ndraft_ == 0) ndraft_ = nv;
        // balanced draft head (FLASH_DRAFT_BAL, default on): the draft vocabulary's frequent tokens sit mostly in the
        // first vocabulary slice (GPU0 had 52.9K of 65.5K rows, the others ~6K): every card instead holds every
        // ngpu-th draft token by rank, its own copy of those rows (all cards then read the same bytes)
        static const bool bal = env_int("FLASH_DRAFT_BAL", 1);
        if (bal && !draft_ids_.empty()) {
            std::vector<int> mine;
            for (size_t i = p_.rank; i < draft_ids_.size(); i += p_.ngpu) mine.push_back(draft_ids_[i]);
            const int nd = ((int)mine.size() + 15) / 16 * 16;
            dlm_real_ = (int)mine.size();  // (rows before the padding)
            while ((int)mine.size() < nd) mine.push_back(mine.back());  // padding rows repeat a token (ties: same id)
            std::vector<Bf16Block> db;
            for (int i = 0; i < nd; i++) db.push_back({lm + (size_t)mine[i] * H, H, 1, H, i, 0});
            dlm_ = load_w8(nd, H, db, this, A, st_);
            dmap_ = (int*)dalloc((size_t)nd * 4);
            CUDA_CHECK(cudaMemcpy(dmap_, mine.data(), (size_t)nd * 4, cudaMemcpyHostToDevice));
        }
    }
    // [q35-dflash-build] FLASH_DFLASH=1: the DFlash2 block drafter, loaded before the expert budget (start-up fit).
    // [q35-dfl-path] lookup: FLASH_DFLASH_MODEL, else <model dir>/dflash2/model.safetensors (Docker mounts only the model
    // dir), else the sibling <models>/Qwen4-35B-A3B-DFlash2/model.safetensors, else none (MTP drafts)
#ifdef QE_Q35
    // ([small-vram] one small card: off, FLASH_DFLASH=1 keeps it. Its 6-row verify blocks touch more experts than MTP's
    // 3 rows and every miss crosses PCIe: MTP only, c=1 code / narrative A-KF 12 GB 157.3 / 121.9 -> 153.2 / 136.0 tok/s,
    // 8 GB 92.5 / 70.3 -> 93.2 / 78.5, B 8 GB 95.4 / 81.0 -> 102.3 / 83.8)
    // ([q4-two-small-r1] two small cards: MTP below 9.4 GiB free (2 x 8 GB), DFlash2 from it (2 x 12 GB; [q4-two-small-r1fix] flash_pp::small_dfl); [q4-small-drafter] one small card: the same rule with a 16 GiB free line, MTP on 8 / 12 / 16 GB: dfl_default)
    const int dfl_def = dfl_default();  // user decision 2026-12-05: DFlash2 is the Qwen4 drafter (MTP: FLASH_DFLASH=0 / fallback)
#else
    const int dfl_def = 0;
#endif
    // ([q35-dfl-ctx] not in a D3 context-parallel worker (views of a TP rank's groups): it only prefills; its block-input
    // rows go to the TP ranks' drafters, cp_tap_set)
    if (env_int("FLASH_DFLASH", dfl_def) && p_.last() && mst && !views() && !dfl_skip_) {
        std::string f = env_str("FLASH_DFLASH_MODEL") ? env_str("FLASH_DFLASH_MODEL") : "";
        std::string md;  // <model dir>
        const bool env_set = !f.empty();
        if (!env_set) {
            size_t off = 0;
            md = st.file_of(st.get("lm_head.weight").data, &off);  // <model dir>/<file>
            const size_t s1 = md.rfind('/');
            md = s1 == std::string::npos ? std::string(".") : md.substr(0, s1);
            const size_t s2 = md.rfind('/');
            const std::string par = s2 == std::string::npos ? std::string(".") : md.substr(0, s2);
            for (const std::string& c : {md + "/dflash2/model.safetensors", par + "/Qwen4-35B-A3B-DFlash2/model.safetensors"})
                if (access(c.c_str(), R_OK) == 0) { f = c; break; }
        }
        if (FILE* t = f.empty() ? nullptr : fopen(f.c_str(), "rb")) {
            fclose(t);
            dfl_want_ = true;  // [q35-dfl-rev2 L1]
            dfl_file_ = f;
            if (p_.rank == 0) fprintf(stderr, "[flash] DFlash2 drafter: %s\n", f.c_str());
            // [q35-dfl-rev M2] a truncated / foreign file: a log line, MTP (dfl_load catches its own errors)
            try {
                SafeTensors dst;
                dst.open(f);
                dfl_load(dst);
            } catch (const std::exception& e) {
                fprintf(stderr, "[flash] WARNING: GPU%d: DFlash2 drafter %s not usable (%s): MTP drafts only\n", dev_, f.c_str(), e.what());
            }
        } else if (p_.rank == 0) {
            if (env_set)
                fprintf(stderr, "[flash] WARNING: DFlash2 drafter %s (FLASH_DFLASH_MODEL) not found: MTP drafts only "
                        "(slower single-conversation decode)\n", f.c_str());
            else
                fprintf(stderr, "[flash] WARNING: DFlash2 drafter not found (%s/dflash2/model.safetensors, sibling "
                        "Qwen4-35B-A3B-DFlash2): MTP drafts only (slower single-conversation decode); download "
                        "RadixArk/Qwen4-35B-A3B-Dflash2 into %s/dflash2 or set FLASH_DFLASH_MODEL\n",
                        md.c_str(), md.c_str());
        }
    }
    // every load-time copy and conversion done before the scratch goes and inference starts (plain cudaMemcpy from
    // pageable memory may return before its DMA lands; the work streams are non-blocking)
    if (!(env_int("FLASH_LOAD_RACE", 0))) CUDA_CHECK(cudaDeviceSynchronize());
    g_s1.release();
    g_s2.release();
    g_s3.release();
    g_hs.release();
}

// one layer's local expert groups; isc[e * NGRP + g]: host-backed (cold) group
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
// the mapped expert tensors of a layer: read ahead (async) or faulted in (sync, sequential reads at the disk rate;
// the per-group row gather alone reads the file in strided 4 KB pieces, ~1.4 GB/s when it is not cached)
static void prefetch_experts(const SafeTensors& st, const std::string& pre, bool sync) {
    for (const char* n : {"mlp.experts.gate_up_proj.weight_packed", "mlp.experts.gate_up_proj.weight_scale",
                          "mlp.experts.down_proj.weight_packed", "mlp.experts.down_proj.weight_scale",
                          "mlp.experts.gate_up_proj.weight_hi", "mlp.experts.down_proj.weight_hi"}) {  // ([q35-int6-rev L2] INT6 high bits)
        if (!st.has(pre + n)) continue;
        const TensorInfo& t = st.get(pre + n);
        const uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)4095, e = (uintptr_t)t.data + t.nbytes;
        madvise((void*)a, e - a, sync ? MADV_POPULATE_READ : MADV_WILLNEED);
    }
}

// Shared expert views (mode A stage on the card of TP rank vown_, engine.h set_views): the stage's layer li (-1: the MTP
// block) uses the TP rank's resident groups in place (its groups array, ndev and gmap indices), and every other group
// as a cold group of the stage: the TP ranks' cold groups from their pinned host copies (in each rank's cold order:
// contiguous sources, few large ring copies), then the other ranks' resident groups (in their order) from peer VRAM when
// this card has peer access to theirs, else from one pinned host copy per (rank, layer) shared by every stage.
static void set_grp_bytes_dev();
void Worker::view_groups(Layer& L, int li, const SafeTensors& st, const std::string& pre) {
    const int LI = li < 0 ? LAYERS : li, nt = (int)vtp_.size(), own = vown_;
    CHECK(own >= 0 && own < nt && vtp_[own]->device() == dev_, "flash: shared expert views: TP rank %d is not on GPU%d", own, dev_);
    std::vector<std::vector<int>> gm(nt, std::vector<int>((NE + 1) * NGRP, -1));
    for (int r = 0; r < nt; r++) {
        const Layer* T = vtp_[r]->layer_ptr(LI);
        CHECK(T->gmap, "flash: shared expert views: TP rank %d has no expert map of layer %d", r, LI);
        CUDA_CHECK(cudaMemcpy(gm[r].data(), T->gmap, gm[r].size() * 4, cudaMemcpyDeviceToHost));
    }
    const Layer& O = *vtp_[own]->layer_ptr(LI);
    L.groups = O.groups;
    L.ndev = O.ndev;
    set_grp_bytes_dev();
#ifdef QE_Q35
    L.wf = O.wf;  // [q35-nf4] (the INT8 shared-expert records: below)
    L.shr = O.shr;
#else
    (void)st; (void)pre;
#endif
#ifdef QE_Q35
    // [q35-nf4 M1 / L1] INT8 shared expert: every shared group is local by its record (below), with no slot and no cold
    // entry: the other ranks' shared groups are not staged, cached or touched
    auto shrec = [&](int k) { return O.shr && k >= NE * NGRP; };
#else
    auto shrec = [](int) { return false; };
#endif
    std::vector<int> g((NE + 1) * NGRP, -1);
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (shrec(k)) g[k] = 0;
        else if (gm[own][k] >= 0 && gm[own][k] < O.ndev) g[k] = gm[own][k];
    L.csrc.clear();
    L.csrc_h.clear();
    L.cdev.clear();
    L.cexp.clear();
    L.hgroups = L.hgroups_h = nullptr;
    // peer access to the TP ranks' cards (kernels read peer groups zero-copy, the ring copies them peer-to-peer)
    static const bool peer_ok = env_int("FLASH_PP_VIEW_PEER", 1) != 0;
    static std::mutex hmu;
    static std::map<const char*, char*> hcopy;  // a TP rank's resident groups of a layer -> their shared host copy
    std::vector<int> order = {own};
    for (int r = 0; r < nt; r++) if (r != own) order.push_back(r);
    int nc = 0;
    for (int r : order) {
        const Layer& T = *vtp_[r]->layer_ptr(LI);
        std::vector<std::pair<int, int>> cold, res;  // (rank's local index, group)
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            const int x = gm[r][k];
            if (x < 0 || shrec(k)) continue;
            if (x >= T.ndev) cold.push_back({x, k});
            else if (r != own) res.push_back({x, k});
        }
        std::sort(cold.begin(), cold.end());
        std::sort(res.begin(), res.end());
        for (auto& [x, k] : cold) {
            const int j = x - T.ndev;
            g[k] = O.ndev + nc++;
            L.csrc.push_back(T.csrc.empty() ? T.hgroups + (size_t)j * GRP_BYTES : T.csrc[j]);
            L.csrc_h.push_back(T.csrc_h.empty() ? T.hgroups_h + (size_t)j * GRP_BYTES : T.csrc_h[j]);
            L.cdev.push_back(0);
            L.cexp.push_back(k / NGRP);
        }
        if (res.empty()) continue;
        const int rd = vtp_[r]->device();
        int can = 0;
        bool peer = peer_ok && cudaDeviceCanAccessPeer(&can, dev_, rd) == cudaSuccess && can;
        if (peer) {
            const cudaError_t e = cudaDeviceEnablePeerAccess(rd, 0);
            peer = e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
            (void)cudaGetLastError();
        }
        const char* hbase = nullptr;
        if (!peer) {
            std::lock_guard<std::mutex> lk(hmu);
            char*& h = hcopy[T.groups];
            if (!h) {
                const size_t b = (size_t)T.ndev * GRP_BYTES;
                // (no peer access: these copies are new pinned host memory, ~2/3 of the TP experts on 3 cards; never past
                // the host's margin: the archive and the page cache need the rest)
                if (qe_hostmem::headroom(true) < b + ((size_t)4 << 30)) {  // (a clear stop, no abort)
                    fprintf(stderr, "qflash: mode A shared expert views without peer access need a pinned host copy of the other "
                            "cards' resident experts (%.1f GB more for GPU%d's layer %d), MemAvailable %.1f GB, margin %.1f GB: not "
                            "enough host memory. Use FLASH_PAR=tp, or enable P2P\n", b / 1e9, rd, LI, qe_hostmem::available() / 1e9,
                            qe_hostmem::margin() / 1e9);
                    fflush(stderr);
                    qe_log::drain();
                    _exit(3);
                }
                h = pin_host(nullptr, b, 4, false, {gpu_numa_node(rd)});
                // [win] [d3-nop2p-fix] a device-to-host copy of another card's memory runs on that card: without peer
                // access the copy from the C worker's card fails with invalid argument (WDDM, and Linux without P2P)
                {
                    int cur = 0;
                    CUDA_CHECK(cudaGetDevice(&cur));
                    CUDA_CHECK(cudaSetDevice(rd));
                    CUDA_CHECK(cudaMemcpy(h, T.groups, b, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaSetDevice(cur));
                }
                host_bytes_ += b;
            }
            hbase = h;
        }
        // [cp-host] the kernels read a host copy through its device address: the host address only where the driver maps
        // registered memory there (Linux); under WDDM / WSL2 they differ (cudaDevAttrCanUseHostPointerForRegisteredMem 0)
        const char* hdev = nullptr;
        if (!peer) {
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, (void*)hbase, 0));
            hdev = (const char*)d;
        }
        for (auto& [x, k] : res) {
            g[k] = O.ndev + nc++;
            const char* a = peer ? T.groups + (size_t)x * GRP_BYTES : hbase + (size_t)x * GRP_BYTES;
            L.csrc.push_back(peer ? a : hdev + (size_t)x * GRP_BYTES);
            L.csrc_h.push_back(a);
            L.cdev.push_back(peer);
            L.cexp.push_back(k / NGRP);
        }
    }
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        CHECK(g[k] >= 0, "flash: shared expert views: group %d of layer %d is on no TP rank", k, LI);
    L.ncold = nc;
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
    if (O.shr) {  // [q35-nf4] INT8 shared-expert records: the same-card TP rank's own, else a copy of this stage's
        const char* ptr[NGRP] = {};
        for (int gi = 0; gi < NGRP; gi++) {
            ptr[gi] = O.sh8[gi];
            if (!ptr[gi]) ptr[gi] = L.sh8[gi] = load_sh8(st, pre, gi);
        }
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
#endif
}

// the group size on this worker's card (device code reads c_grp_bytes)
static void set_grp_bytes_dev() { CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(size_t))); }
#ifdef QE_Q35
// [q35-nf4] INT4-order expert words (repack_w4: nibble j = fragment slot j / j + 4) -> the NF4 order of the WF 1 kernels
// (byte j = slot j | slot j + 4 << 4: one byte per fragment register; gemv_h16.cuh xh_dequant_nf4, kernels/prefill_quant.cuh
// q_dequant_nf4)
__global__ void k_nf4_order(uint32_t* __restrict__ w, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t v = w[i];
        uint32_t o = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) o |= (((v >> (4 * j)) & 15u) | (((v >> (4 * j + 16)) & 15u) << 4)) << (8 * j);
        w[i] = o;
    }
}
// [q35-nf4] one INT8 shared-expert record (engine.h SH8_*) of group g from the layer's BF16 tensors: gate rows / up rows
// [128 g, 128 g + 128) GLU-interleaved per 16-row tile (8 gate, then the 8 matching up rows), down columns [128 g, +128);
// quantize_w8 (RTN g128, bf16 scale absmax / 127) into the W8 layout
char* Worker::load_sh8(const SafeTensors& st, const std::string& pre, int g) {
    const std::string sp = pre + "mlp.shared_expert.";
    const bf16* gp = B(st, sp + "gate_proj.weight");
    const bf16* up = B(st, sp + "up_proj.weight");
    const bf16* dp = B(st, sp + "down_proj.weight");
    std::vector<bf16> hg((size_t)2 * GRP * H), hd((size_t)H * GRP);
    for (int t = 0; t < 2 * GRP / 16; t++)
        for (int i = 0; i < 8; i++) {
            memcpy(&hg[(size_t)(16 * t + i) * H], gp + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
            memcpy(&hg[(size_t)(16 * t + 8 + i) * H], up + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
        }
    for (int r = 0; r < H; r++) memcpy(&hd[(size_t)r * GRP], dp + (size_t)r * INTER + g * GRP, (size_t)GRP * 2);
    char* rec = (char*)dalloc(SH8_BYTES);
    bf16* d = (bf16*)g_s1.get(hg.size() * 2 + hd.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d + hg.size(), hd.data(), hd.size() * 2, cudaMemcpyHostToDevice, st_));
    quantize_w8(d, 2 * GRP, H, (uint4*)rec, (bf16*)(rec + SH8_GQ), st_);
    quantize_w8(d + hg.size(), H, GRP, (uint4*)(rec + SH8_GQ + SH8_GS), (bf16*)(rec + SH8_GQ + SH8_GS + SH8_DQ), st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    return rec;
}
#endif
void Worker::load_groups(const SafeTensors& st, Layer& L, const std::string& pre, const std::vector<char>& isc) {
    const bool int8 = format_ == WeightFormat::Int8;
    prefetch_experts(st, pre, true);
    set_grp_bytes_dev();
#ifdef QE_Q35
    bool sh8 = false;  // [q35-nf4] the shared expert as INT8 records (its group slots stay unused)
    L.wf = nf4_layer_format(st, pre, sh8);
    L.shr = sh8;
    // [q35-int6] INT6 groups in this process: an INT4 layer (the MTP block) or INT4 shared expert is stored as INT6 codes
    // c = w + 32 (lossless codes; prefill products are the INT4 kernel's exactly, decode's fp16 MMA partial sums are 4x
    // smaller, so they match the INT4 kernel's except where those partials fall into the fp16 subnormal range)
    const bool i6 = g_grp_bytes == GRP_BYTES6;
    CHECK(!i6 || L.wf == 0 || L.wf == 4, "flash: %s: NF4 / kf experts in an INT6 checkpoint", pre.c_str());
    if (i6) L.wf = 4;
#else
    constexpr bool sh8 = false;
    constexpr bool i6 = false;
#endif
    // local expert groups: gate rows [128g, 128g + 128) + up rows [640 + 128g, ...) GLU-interleaved, down
    // columns [128g, 128g + 128); the shared expert (512) from its own tensors (same layout, 1 expert)
    // cold experts (routing statistics, --cold): their groups in pinned host memory, read over PCIe
    // [q35-nf4 M1] an INT8 shared expert: its local groups get no slot (no INT4 bytes, not cold, not in the VMM chunks);
    // their gmap entry 0 only marks them local, the job builders take the record (engine.h grp_job)
    // ([disk-tier-r45fix] tier_disk_groups.h, unit-tested: the cold list leaves the INT8 shared-expert records out, also with nl = 0)
    qe_cold::Lists cl = qe_cold::build(NE, NGRP, sh8, [&](int k) { return p_.gcard[k] == p_.rank; },
                                       [&](int k) { return isc[k] != 0 && !(int8 && k / NGRP == NE); });
    std::vector<int>& gm = cl.gm;
    const int nl = cl.nl, nh = cl.nh;
    L.cexp = cl.cexp;
    L.ncold = nh;
    L.cgk = cl.cgk;  // [disk-tier-r3]
    const bool dt = dt_ && &L != &mtp_;  // [disk-tier-r2 / r3] cold groups live in the group file (+ the RAM tier), not pinned here
    bool dt_write = dt && dt_wb_;  // the first start: this load writes them
    {  // the resident groups in VMM chunks (VRAM pressure while serving: vram_reclaim); hotness: the router prior
        const int li = &L == &mtp_ ? LAYERS : (int)(&L - L_.data());
        std::vector<double> hot;
        for (int k = 0; k < (NE + 1) * NGRP; k++)
            if (gm[k] >= 0 && gm[k] < nl && !(sh8 && k >= NE * NGRP)) {
                const int e = k / NGRP;
                hot.push_back(e == NE ? 1e30 : li < LAYERS && (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)li * NE + e] : 1.0);
            }
        L.groups = nl ? vmm_groups((size_t)nl * GRP_BYTES, hot) : nullptr;
        // [small-vram] nl = 0 (one small card, INT8 shared-expert records: no routed group of this layer resident) is no
        // allocation: cudaMalloc(0) gives a null pointer, which dalloc took for out of memory (A-KF on an 8 GB card: exit 3
        // at load with 2 GB free). No kernel reads L.groups without a resident group (gm < ndev = 0)
        if (!L.groups && nl) L.groups = (char*)dalloc((size_t)nl * GRP_BYTES);
    }
    L.ndev = nl;
    if (nh && !dt) {
        char* hp;
        hp = pin_host(nullptr, (size_t)nh * GRP_BYTES, 4, false, {gpu_numa_node(dev_)});  // the card's NUMA node
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&L.hgroups, hp, 0));
        L.hgroups_h = hp;
        host_bytes_ += (size_t)nh * GRP_BYTES;
    }
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
    if (sh8) {  // [q35-nf4] this card's shared-expert groups as INT8 records; their pointers after the map
        // (load_sh8 stages in g_s1: sized here for the group staging below too, so it is allocated once per layer)
        const size_t SG8 = ((size_t)2 * GRP * (H / 8) * 4 + (size_t)2 * GRP * (H / 128) * 2 + (size_t)H * (GRP / 8) * 4 + (size_t)H * 2 +
                            (i6 ? (size_t)2 * GRP * (H / 16) * 4 + (size_t)H * (GRP / 16) * 4 : 0) + 255) / 256 * 256;
        g_s1.get(2 * 64 * SG8);
        const char* ptr[NGRP] = {};
        for (int g = 0; g < NGRP; g++)
            if (gm[NE * NGRP + g] >= 0) ptr[g] = L.sh8[g] = load_sh8(st, pre, g);
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
#endif
    const std::string ep = pre + "mlp.experts.", sp = pre + "mlp.shared_expert.";
    const TensorInfo* q[2][4] = {{&T(st, ep + "gate_up_proj.weight_packed"), &T(st, ep + "gate_up_proj.weight_scale"),
                                  &T(st, ep + "down_proj.weight_packed"), &T(st, ep + "down_proj.weight_scale")},
                                 {sh8 ? nullptr : &T(st, sp + (int8 ? "gate_proj.weight_packed" : "gate_up_proj.weight_packed")),
                                  sh8 ? nullptr : &T(st, sp + (int8 ? "gate_proj.weight_scale" : "gate_up_proj.weight_scale")),
                                  sh8 ? nullptr : &T(st, sp + "down_proj.weight_packed"), sh8 ? nullptr : &T(st, sp + "down_proj.weight_scale")}};
    const TensorInfo* upq = int8 ? &T(st, sp + "up_proj.weight_packed") : nullptr;
    const TensorInfo* ups = int8 ? &T(st, sp + "up_proj.weight_scale") : nullptr;
    if (int8) {
        checkpoint_detail::validate_int8_tensor(st, ep + "gate_up_proj", {NE, 2 * INTER, H});
        checkpoint_detail::validate_int8_tensor(st, ep + "down_proj", {NE, H, INTER});
        checkpoint_detail::validate_int8_tensor(st, sp + "gate_proj", {INTER, H});
        checkpoint_detail::validate_int8_tensor(st, sp + "up_proj", {INTER, H});
        checkpoint_detail::validate_int8_tensor(st, sp + "down_proj", {H, INTER});
    }
    // staging of CH groups per batch, one record per group: gate_up rows [256][320] int32 + [256][20] f16, down
    // [2560][16] int32 + [2560][1] f16. Two pinned host + device buffers: the gather of batch j + 1 (FLASH_LOAD_THREADS
    // threads, the small row copies out of the mapped file are the cost) overlaps the copy and repack of batch j
    constexpr int CH = 64;
    const int pack = int8 ? 4 : 8;
    const size_t gqw = (size_t)2 * GRP * (H / pack), gsw = (size_t)2 * GRP * (H / 128);
    const size_t dqw = (size_t)H * (GRP / pack), dsw = (size_t)H;
    // [q35-int6] + the high bits (2-bit fields, 16 per int32 in column order; gate_up rows already GLU-interleaved)
    const size_t ghw = i6 ? (size_t)2 * GRP * (H / 16) : 0, dhw = i6 ? (size_t)H * (GRP / 16) : 0;
    const size_t SG = (gqw * 4 + gsw * 2 + dqw * 4 + dsw * 2 + ghw * 4 + dhw * 4 + 255) / 256 * 256;
    // ([q35-int6-rev L7] 2 x CH x SG device: 52 MB INT4, 77 MB INT6, freed at the end of each layer; in the deferred load it
    // sits in the still unallocated staging-ring room (pfs_resv_) or the load margin, >= 256 MB by default)
#ifdef QE_Q35
    const TensorInfo* qh[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [routed / shared][gate_up / down] weight_hi
    if (i6)
        for (int sh = 0; sh < 2; sh++) {
            if (sh && sh8) continue;
            const std::string b = sh ? sp : ep;
            if (st.has(b + "gate_up_proj.weight_hi")) {
                qh[sh][0] = &T(st, b + "gate_up_proj.weight_hi");
                qh[sh][1] = &T(st, b + "down_proj.weight_hi");
                CHECK(!sh || (qh[1][0]->nbytes == (size_t)2 * INTER * (H / 16) * 4 && qh[1][1]->nbytes == (size_t)H * (INTER / 16) * 4),
                      "flash: %s: INT6 shared expert high bits: I32 [2 x %d x %d] / [%d x %d] expected", b.c_str(), INTER, H / 16, H, INTER / 16);
            }
        }
#endif
    static const int nth = env_set("FLASH_LOAD_THREADS") ? std::max(1, env_int("FLASH_LOAD_THREADS", 8)) : 8;
    std::vector<int> ks;
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP) && !(dt && !dt_write && gm[k] >= nl))  // ([disk-tier-r2] a reused file: no
            ks.push_back(k);  // ([q35-nf4] INT8 shared expert: records above)                    // cold gather / repack)
    // [disk-tier-r23fix] (review M2) the first layer loaded with a reused group file: up to 3 of its cold groups (none: resident
    // ones) are re-derived first (gather + repack as below) and compared with the file; a stale file is rewritten by this load
    // (nothing was skipped before this layer)
    std::vector<int> probe;
    if (dt && !dt_write && dt_probe_due()) {
        const std::vector<int>& from = !L.cgk.empty() ? L.cgk : ks;
        if (!from.empty())
            for (size_t q : {(size_t)0, from.size() / 2, from.size() - 1})
                if (probe.empty() || probe.back() != from[q]) probe.push_back(from[q]);
    }
    if (ks.empty() && probe.empty()) { g_s1.release(); return; }
    const int dt_li = (int)(&L - L_.data());
    char* cold = int8 && nh && !dt ? (char*)g_s3.get((size_t)CH * GRP_BYTES) : nullptr;
    char* hbuf = g_hs.get(2 * CH * SG);
    char* dbuf = (char*)g_s1.get(2 * CH * SG);
    char* tmp = int8 ? nullptr : (char*)g_s2.get(gqw * 4 + gsw * 2);
    cudaEvent_t ev[2];
    for (auto& x : ev) CUDA_CHECK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};
    auto gather = [&](int k, char* o) {  // one group's rows into its staging record
        int32_t* hgq = (int32_t*)o;
        uint16_t* hgs = (uint16_t*)(hgq + gqw);
        int32_t* hdq = (int32_t*)(hgs + gsw);
        uint16_t* hds = (uint16_t*)(hdq + dqw);
        const int e = k / NGRP, g = k % NGRP, sh = e == NE, ee = sh ? 0 : e;
        const char* gq = q[sh][0]->data + (size_t)ee * 2 * INTER * (H / pack) * 4;
        const char* gs = q[sh][1]->data + (size_t)ee * 2 * INTER * (H / 128) * 2;
        for (int half = 0; half < 2; half++) {  // gate rows, then up rows
            const bool separate = int8 && sh && half;
            const char* gsrc = separate ? upq->data : gq;
            const char* ssrc = separate ? ups->data : gs;
            const int row0 = (int8 && sh ? 0 : half * INTER) + g * GRP;
            for (int i = 0; i < GRP; i++) {
                const int row = row0 + i;
                const int dest = int8 ? (i / 8) * 16 + half * 8 + i % 8 : half * GRP + i;
                memcpy(&hgq[(size_t)dest * (H / pack)], gsrc + (size_t)row * (H / pack) * 4, (size_t)(H / pack) * 4);
                memcpy(&hgs[(size_t)dest * (H / 128)], ssrc + (size_t)row * (H / 128) * 2, (size_t)(H / 128) * 2);
            }
        }
        const char* dq = q[sh][2]->data + (size_t)ee * H * (INTER / pack) * 4;
        const char* ds = q[sh][3]->data + (size_t)ee * H * (INTER / 128) * 2;
        for (int row = 0; row < H; row++) {
            memcpy(&hdq[(size_t)row * (GRP / pack)], dq + ((size_t)row * (INTER / pack) + g * (GRP / pack)) * 4, (size_t)(GRP / pack) * 4);
            hds[row] = *(const uint16_t*)(ds + ((size_t)row * (INTER / 128) + g) * 2);
        }
#ifdef QE_Q35
        if (!i6) return;
        // [q35-int6] high bits: gate_up rows in the GLU-interleaved order of glu_interleave_rows (16-row tile t: gate rows
        // 8t.., then up rows 8t..), down columns [128 g, +128); an INT4 source (no weight_hi): codes w + 32 = u + 24, its
        // low nibbles rewritten in place
        uint32_t* hgh = (uint32_t*)(hds + dsw);
        uint32_t* hdh = hgh + ghw;
        if (qh[sh][0]) {
            const char* gh = qh[sh][0]->data + (size_t)ee * 2 * INTER * (H / 16) * 4;
            for (int dr = 0; dr < 2 * GRP; dr++) {
                const int t = dr / 16, j = dr % 16;
                const int row = (j < 8 ? 0 : INTER) + g * GRP + 8 * t + (j & 7);
                memcpy(&hgh[(size_t)dr * (H / 16)], gh + (size_t)row * (H / 16) * 4, H / 4);
            }
            const char* dh = qh[sh][1]->data + (size_t)ee * H * (INTER / 16) * 4;
            for (int row = 0; row < H; row++)
                memcpy(&hdh[(size_t)row * (GRP / 16)], dh + ((size_t)row * (INTER / 16) + g * (GRP / 16)) * 4, GRP / 4);
        } else {
            auto cvt = [](uint32_t* lo, uint32_t* hi, size_t nw) {  // nw low words (8 nibbles) -> nw / 2 high words
                for (size_t w = 0; w < nw; w++) {
                    uint32_t l = 0, h = 0;
                    for (int j = 0; j < 8; j++) {
                        const uint32_t c = ((lo[w] >> (4 * j)) & 15u) + 24u;
                        l |= (c & 15u) << (4 * j);
                        h |= (c >> 4) << (2 * (8 * (w & 1) + j));
                    }
                    lo[w] = l;
                    if (w & 1) hi[w / 2] |= h;
                    else hi[w / 2] = h;
                }
            };
            for (int dr = 0; dr < 2 * GRP; dr++) {  // (the low rows are in source order: GLU-interleave the high rows here)
                const int t = dr / 16, j = dr % 16;
                const int sr = (j < 8 ? 0 : GRP) + 8 * t + (j & 7);
                cvt((uint32_t*)&hgq[(size_t)sr * (H / 8)], &hgh[(size_t)dr * (H / 16)], H / 8);
            }
            for (int row = 0; row < H; row++) cvt((uint32_t*)&hdq[(size_t)row * (GRP / 8)], &hdh[(size_t)row * (GRP / 16)], GRP / 8);
        }
#endif
    };
    size_t bi = 0;
    // the groups kv in batches of CH; pdst ([disk-tier-r23fix] probe): cold groups go to pdst + b x GRP_BYTES, nothing is written
    auto batches = [&](const std::vector<int>& kv, char* pdst) {
    for (size_t j0 = 0; j0 < kv.size(); j0 += CH, bi ^= 1) {
        const int n = (int)std::min<size_t>(CH, kv.size() - j0);
        double ta = now_s();
        if (rec[bi]) CUDA_CHECK(cudaEventSynchronize(ev[bi]));  // the copy out of this host buffer is done
        g_tw += now_s() - ta, ta = now_s();
        char* hb = hbuf + bi * CH * SG;
        char* db = dbuf + bi * CH * SG;
        {
            std::vector<std::thread> th;
            const int t_n = std::min(nth, n);
            for (int t = 0; t < t_n; t++)
                th.emplace_back([&, t] {
                    for (int b = t; b < n; b += t_n) gather(kv[j0 + b], hb + (size_t)b * SG);
                });
            for (auto& x : th) x.join();
        }
        g_tg += now_s() - ta, ta = now_s();
        CUDA_CHECK(cudaMemcpyAsync(db, hb, (size_t)n * SG, cudaMemcpyHostToDevice, st_));
        std::vector<std::pair<int, char*>> dt_kb;  // [disk-tier-r2] this batch's groups for the file
        std::vector<char> dt_cold;
        for (int b = 0; b < n; b++) {
            const int k = kv[j0 + b];
            const int local = gm[k];
            const bool host_group = local >= L.ndev;
            char* dst = !host_group ? L.groups + (size_t)local * GRP_BYTES
                        : pdst      ? pdst + (size_t)b * GRP_BYTES     // (the probe: a few cold groups of a reused file)
                        : dt_write  ? dt_wbd_ + (size_t)b * GRP_BYTES  // (the write bounce: CH <= 64 groups)
                        : int8      ? cold + (size_t)b * GRP_BYTES
                                    : L.hgroups + (size_t)(local - L.ndev) * GRP_BYTES;
            if (dt_write && !pdst) { dt_kb.push_back({k, dst}); dt_cold.push_back(host_group); }
            int32_t* dgq = (int32_t*)(db + (size_t)b * SG);
            uint16_t* dgs = (uint16_t*)(dgq + gqw);
            int32_t* ddq = (int32_t*)(dgs + gsw);
            uint16_t* dds = (uint16_t*)(ddq + dqw);
            if (int8) {
                repack_w8(dgq, (const bf16*)dgs, 2 * GRP, H, (uint4*)dst, (bf16*)(dst + ExpertLayout<8>::gs), st_);
                repack_w8(ddq, (const bf16*)dds, H, GRP, (uint4*)(dst + ExpertLayout<8>::dq), (bf16*)(dst + ExpertLayout<8>::ds), st_);
                if (host_group && !pdst && !dt_write)
                    CUDA_CHECK(cudaMemcpyAsync(L.hgroups_h + (size_t)(local - L.ndev) * GRP_BYTES, dst, GRP_BYTES, cudaMemcpyDeviceToHost, st_));
            } else {
                glu_interleave_rows(dgq, (const bf16*)dgs, 2 * GRP, H, (int32_t*)tmp, (bf16*)(tmp + gqw * 4), st_);
                repack_w4((const int32_t*)tmp, (const bf16*)(tmp + gqw * 4), 2 * GRP, H, (uint4*)dst, (bf16*)(dst + GG_Q), st_);
                repack_w4(ddq, (const bf16*)dds, H, GRP, (uint4*)(dst + GG_Q + GG_S), (bf16*)(dst + GG_Q + GG_S + GD_Q), st_);
            }
#ifdef QE_Q35
            if (L.wf == 1) {  // [q35-nf4] the codes in the NF4 kernels' order
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            } else if (L.wf == 5) {  // [q35-kf] the kf word layout
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            }
            if (i6) {  // [q35-int6] the high-bit planes behind the INT4 group bytes
                const uint32_t* dgh = (const uint32_t*)(dds + dsw);
                k_i6_hi<<<(unsigned)((2 * GRP * H / 32 + 255) / 256), 256, 0, st_>>>(dgh, 2 * GRP, H, (uint2*)(dst + I6_GH_OFF));
                k_i6_hi<<<(unsigned)((H * GRP / 32 + 255) / 256), 256, 0, st_>>>(dgh + ghw, H, GRP, (uint2*)(dst + GRP_BYTES4 + GG_H));
            }
#endif
        }
        CUDA_CHECK(cudaEventRecord(ev[bi], st_));
        rec[bi] = true;
        if (dt_write && !pdst) dt_write_batch(dt_li, dt_kb, dt_cold);  // (syncs the stream: the bounce is reused by the next batch)
        g_tl += now_s() - ta;
    }
    };
    if (!probe.empty()) {
        char *ph = nullptr, *pd = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&ph, probe.size() * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&pd, ph, 0));
        batches(probe, pd);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        std::vector<const char*> src;
        for (size_t b = 0; b < probe.size(); b++)
            src.push_back(gm[probe[b]] < L.ndev ? L.groups + (size_t)gm[probe[b]] * GRP_BYTES : pd + b * GRP_BYTES);
        const bool same = dt_probe(dt_li, probe, src);
        CUDA_CHECK(cudaFreeHost(ph));
        if (!same) {  // a new file from this layer on: every group of the layer through the write path
            dt_rewrite();
            dt_write = true;
            ks.clear();
            for (int k = 0; k < (NE + 1) * NGRP; k++)
                if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP)) ks.push_back(k);
        }
    }
    batches(ks, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (auto& x : ev) CUDA_CHECK(cudaEventDestroy(x));
    g_s1.release();
    if (int8) {
        g_s3.release();
        fprintf(stderr, "[flash] GPU%d %s native W8 experts: %d device + %d host groups, stride %zu; BF16 scales preserved\n", dev_, pre.c_str(), nl, nh, (size_t)GRP_BYTES);
    }
    g_s2.release();
}

// Process-level CLI overrides for flash_w8_run (zero setenv(); < 0 means read env var)
static std::atomic<int> g_cli_kv_ram{-1};
static std::atomic<long long> g_cli_kv_ram_tokens{-1};
static std::atomic<int> g_cli_kv_fmt{-2};  // -2 = unset, -1 = auto, 0 = fp8, 1 = int8
static std::atomic<int> g_cli_ngram_pin{-1};
static std::atomic<int> g_cli_pf_warm{-1};
static std::atomic<int> g_cli_pf_warm_cap{-1};
static std::atomic<int> g_cli_pf_warm_min_hit{-1};
static std::atomic<int> g_cli_pf_warm_sync{-1};
static std::atomic<int> g_cli_ec_pf{-1};
static std::atomic<int> g_cli_ec_mult{-1};
static std::atomic<int> g_cli_ec_copies{-1};
static std::atomic<int> g_cli_ec_copies_b{-1};
static std::atomic<int> g_cli_mtp_conf{-1};
static std::atomic<int> g_cli_mtp_kmin{-1};
static std::atomic<int> g_cli_mtp_kmax{-1};
static std::atomic<float> g_cli_mtp_tau{-1.f};
static std::atomic<int> g_cli_check_pool{-1};
static std::atomic<int> g_cli_pcie_bal{-1};
static std::atomic<int> g_cli_kv_dec_blocks{-1};
static std::atomic<double> g_cli_kv_idle_s{-1.0};
static std::atomic<int> g_cli_idx_tc_dec{-1};
static std::atomic<int> g_cli_mtp_win{-1};
static std::atomic<int> g_cli_idx_lend{-1};
static std::atomic<int> g_cli_disk_pause{-1};
static std::atomic<int> g_cli_kv_pf_expand{-1};
static std::atomic<int> g_cli_kv_ec_restore{-1};
static std::atomic<int> g_cli_cpu_lane{-2};  // -2 = unset, -1 = auto, 0 = off, 1 = on
static std::atomic<int> g_cli_cpu_threads{-1};
static std::atomic<int> g_cli_cpu_pct{-1};
static std::atomic<int> g_cli_cpu_pct_b{-1};
static std::atomic<int> g_cli_cpu_min_cold{-1};
static std::atomic<int> g_cli_cpu_max_single{-1};
static std::atomic<int> g_cli_cpu_pin{-1};
static std::atomic<int> g_cli_os_cpus{-2};   // -2 = unset, -1 = auto, >=0 = explicit
static std::atomic<int> g_cli_cpu_isa{-1};   // -1 = unset, 0 = auto, 1 = avx2, 2 = scalar
static std::atomic<int> g_cli_ar_host_fast{-1};
static std::atomic<int> g_cli_ec_adapt{-1};
static std::atomic<int> g_cli_cpu_pcie_aware{-1};
static std::atomic<int> g_cli_kv_pf_mid_blocks{-1};
static std::atomic<int> g_cli_idx_lend_sub{-1};
static std::atomic<int> g_cli_cpu_m1_first{-1};
static std::atomic<int> g_cli_cpu_btouch{-1};

void set_cli_kv_ram(int v) { g_cli_kv_ram.store(v, std::memory_order_relaxed); }
void set_cli_kv_ram_tokens(long long t) { g_cli_kv_ram_tokens.store(t, std::memory_order_relaxed); }
void set_cli_kv_fmt(int v) { g_cli_kv_fmt.store(v, std::memory_order_relaxed); }
void set_cli_ngram_pin(int v) { g_cli_ngram_pin.store(v, std::memory_order_relaxed); }
void set_cli_pf_warm(int v) { g_cli_pf_warm.store(v, std::memory_order_relaxed); }
void set_cli_pf_warm_cap(int v) { g_cli_pf_warm_cap.store(v, std::memory_order_relaxed); }
void set_cli_pf_warm_min_hit(int v) { g_cli_pf_warm_min_hit.store(v, std::memory_order_relaxed); }
void set_cli_pf_warm_sync(int v) { g_cli_pf_warm_sync.store(v, std::memory_order_relaxed); }
void set_cli_ec_pf(int v) { g_cli_ec_pf.store(v, std::memory_order_relaxed); }
void set_cli_ec_mult(int v) { g_cli_ec_mult.store(v, std::memory_order_relaxed); }
void set_cli_ec_copies(int v) { g_cli_ec_copies.store(v, std::memory_order_relaxed); }
void set_cli_ec_copies_b(int v) { g_cli_ec_copies_b.store(v, std::memory_order_relaxed); }
void set_cli_mtp_conf(int v) { g_cli_mtp_conf.store(v, std::memory_order_relaxed); }
void set_cli_mtp_kmin(int v) { g_cli_mtp_kmin.store(v, std::memory_order_relaxed); }
void set_cli_mtp_kmax(int v) { g_cli_mtp_kmax.store(v, std::memory_order_relaxed); }
void set_cli_mtp_tau(float v) { g_cli_mtp_tau.store(v, std::memory_order_relaxed); }
void set_cli_check_pool(int v) { g_cli_check_pool.store(v, std::memory_order_relaxed); }
void set_cli_pcie_bal(int v) { g_cli_pcie_bal.store(v, std::memory_order_relaxed); }
void set_cli_kv_dec_blocks(int v) { g_cli_kv_dec_blocks.store(v, std::memory_order_relaxed); }
void set_cli_kv_idle_s(double v) { g_cli_kv_idle_s.store(v, std::memory_order_relaxed); }
void set_cli_idx_tc_dec(int v) { g_cli_idx_tc_dec.store(v, std::memory_order_relaxed); }
void set_cli_mtp_win(int v) { g_cli_mtp_win.store(v, std::memory_order_relaxed); }
void set_cli_idx_lend(int v) { g_cli_idx_lend.store(v, std::memory_order_relaxed); }
void set_cli_disk_pause(int v) { g_cli_disk_pause.store(v, std::memory_order_relaxed); }
void set_cli_kv_pf_expand(int v) { g_cli_kv_pf_expand.store(v, std::memory_order_relaxed); }
void set_cli_kv_ec_restore(int v) { g_cli_kv_ec_restore.store(v, std::memory_order_relaxed); }
void set_cli_cpu_lane(int v) { g_cli_cpu_lane.store(v, std::memory_order_relaxed); }
void set_cli_cpu_threads(int v) { g_cli_cpu_threads.store(v, std::memory_order_relaxed); }
void set_cli_cpu_pct(int v) { g_cli_cpu_pct.store(v, std::memory_order_relaxed); }
void set_cli_cpu_pct_b(int v) { g_cli_cpu_pct_b.store(v, std::memory_order_relaxed); }
void set_cli_cpu_min_cold(int v) { g_cli_cpu_min_cold.store(v, std::memory_order_relaxed); }
void set_cli_cpu_max_single(int v) { g_cli_cpu_max_single.store(v, std::memory_order_relaxed); }
void set_cli_cpu_pin(int v) { g_cli_cpu_pin.store(v, std::memory_order_relaxed); }
void set_cli_os_cpus(int v) { g_cli_os_cpus.store(v, std::memory_order_relaxed); }
void set_cli_cpu_isa(int v) { g_cli_cpu_isa.store(v, std::memory_order_relaxed); }
void set_cli_ar_host_fast(int v) { g_cli_ar_host_fast.store(v, std::memory_order_relaxed); }
void set_cli_ec_adapt(int v) { g_cli_ec_adapt.store(v, std::memory_order_relaxed); }
void set_cli_cpu_pcie_aware(int v) { g_cli_cpu_pcie_aware.store(v, std::memory_order_relaxed); }
void set_cli_kv_pf_mid_blocks(int v) { g_cli_kv_pf_mid_blocks.store(v, std::memory_order_relaxed); }
void set_cli_idx_lend_sub(int v) { g_cli_idx_lend_sub.store(v, std::memory_order_relaxed); }
void set_cli_cpu_m1_first(int v) { g_cli_cpu_m1_first.store(v, std::memory_order_relaxed); }
void set_cli_cpu_btouch(int v) { g_cli_cpu_btouch.store(v, std::memory_order_relaxed); }

bool ngram_pin_on() {
    const int c = g_cli_ngram_pin.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_NGRAM_PIN", 1) != 0);
}
bool pf_warm_on() {
    const int c = g_cli_pf_warm.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_PF_WARM", 1) != 0);
}
int pf_warm_cap() {
    const int c = g_cli_pf_warm_cap.load(std::memory_order_relaxed);
    return std::max(0, c >= 0 ? c : env_int("FLASH_PF_WARM_CAP", 256));
}
int pf_warm_min_hit() {
    const int c = g_cli_pf_warm_min_hit.load(std::memory_order_relaxed);
    return std::max(1, c >= 0 ? c : env_int("FLASH_PF_WARM_MIN_HIT", 2));
}
bool pf_warm_sync() {
    const int c = g_cli_pf_warm_sync.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_PF_WARM_SYNC", 1) != 0);
}
bool ec_pf_on(bool def) {
    const int c = g_cli_ec_pf.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_EC_PF", def ? 1 : 0) != 0);
}
bool ec_mult_on(bool def) {
    const int c = g_cli_ec_mult.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_EC_MULT", def ? 1 : 0) != 0);
}
int cli_ec_copies() { return g_cli_ec_copies.load(std::memory_order_relaxed); }
int cli_ec_copies_b() { return g_cli_ec_copies_b.load(std::memory_order_relaxed); }
int cli_mtp_conf() { return g_cli_mtp_conf.load(std::memory_order_relaxed); }
int cli_mtp_kmin() { return g_cli_mtp_kmin.load(std::memory_order_relaxed); }
int cli_mtp_kmax() { return g_cli_mtp_kmax.load(std::memory_order_relaxed); }
float cli_mtp_tau() { return g_cli_mtp_tau.load(std::memory_order_relaxed); }
bool check_pool_on() {
    const int c = g_cli_check_pool.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_CHECK_POOL", 0) != 0);
}
bool pcie_bal_on() {
    const int c = g_cli_pcie_bal.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_PCIE_BAL", 1) != 0);
}
int kv_cache_dec_blocks(int kvs_P) {
    const int c = g_cli_kv_dec_blocks.load(std::memory_order_relaxed);
    if (c > 0) return std::min(kvs_P, c);
    if (env_set("FLASH_KV_CACHE_DEC_BLOCKS")) return std::min(kvs_P, std::max(64, env_int("FLASH_KV_CACHE_DEC_BLOCKS", 2048)));
    // If user explicitly capped FLASH_KV_CACHE_BLOCKS, respect their cap; otherwise use 2048 for decode (16384 for big prefill)
    if (env_set("FLASH_KV_CACHE_BLOCKS")) return kvs_P;
    return std::min(kvs_P, 2048);
}
double kv_cache_idle_s() {
    const double c = g_cli_kv_idle_s.load(std::memory_order_relaxed);
    return std::max(0.0, c >= 0.0 ? c : env_double("FLASH_KV_CACHE_IDLE_S", 30.0));
}
bool idx_tc_dec_on() {
    const int c = g_cli_idx_tc_dec.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_IDX_TC_DEC", 1) != 0);
}
int mtp_win_tokens() {
    const int c = g_cli_mtp_win.load(std::memory_order_relaxed);
    return std::max(0, c >= 0 ? c : env_int("FLASH_MTP_WIN", 0));
}
bool idx_lend_on() {
    const int c = g_cli_idx_lend.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_IDX_LEND", 1) != 0);
}
bool disk_pause_busy_on() {
    const int c = g_cli_disk_pause.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_DISK_PAUSE_BUSY", 1) != 0);
}
int kv_pf_expand_toks() {
    const int c = g_cli_kv_pf_expand.load(std::memory_order_relaxed);
    if (c >= 0) return c;
    // Below this turn-new-token threshold, streaming-KV prefill expands only to FLASH_KV_PF_MID_BLOCKS (default 4096)
    // instead of all 16,384 blocks (preserving warm EC slots without starving continuation prefill); >= threshold uses full kvs_P_.
    return std::max(0, env_int("FLASH_KV_PF_EXPAND_TOKS", 8192));
}
bool kv_ec_restore_on() {
    const int c = g_cli_kv_ec_restore.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_KV_EC_RESTORE", 1) != 0);
}
int cpu_lane_mode() {
    const int c = g_cli_cpu_lane.load(std::memory_order_relaxed);
    if (c != -2) return c;  // -1=auto, 0=off, 1=on
    if (const char* v = env_str("FLASH_CPU_LANE")) {
        if (!strcmp(v, "auto")) return -1;
        if (!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "false")) return 0;
        if (!strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "true")) return 1;
        fprintf(stderr, "[flash] FLASH_CPU_LANE=%s: expected auto, 0 or 1 (using auto)\n", v);
    }
    return -1;
}
int cpu_threads_opt() {
    const int c = g_cli_cpu_threads.load(std::memory_order_relaxed);
    if (c >= 0) return c;
    return std::max(0, env_int("FLASH_CPU_THREADS", 0));
}
int cpu_pct_opt() {
    const int c = g_cli_cpu_pct.load(std::memory_order_relaxed);
    if (c >= 0) return std::clamp(c, 0, 100);
    return std::clamp(env_int("FLASH_CPU_PCT", 50), 0, 100);
}
int cpu_pct_b_opt() {
    const int c = g_cli_cpu_pct_b.load(std::memory_order_relaxed);
    if (c >= 0) return std::clamp(c, 0, 100);
    return std::clamp(env_int("FLASH_CPU_PCT_B", 50), 0, 100);
}
int cpu_min_cold_opt() {
    const int c = g_cli_cpu_min_cold.load(std::memory_order_relaxed);
    if (c >= 0) return std::max(1, c);
    return std::max(1, env_int("FLASH_CPU_MIN_COLD", 2));
}
int cpu_max_single_opt() {
    const int c = g_cli_cpu_max_single.load(std::memory_order_relaxed);
    if (c >= 0) return c;
    return std::max(0, env_int("FLASH_CPU_MAX_SINGLE", 2));
}
bool cpu_pin_on() {
    const int c = g_cli_cpu_pin.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_CPU_PIN", 1) != 0);
}
int os_cpus_opt() {
    const int c = g_cli_os_cpus.load(std::memory_order_relaxed);
    if (c != -2) return c;
    if (const char* v = env_str("FLASH_OS_CPUS"); v && *v) return std::max(0, atoi(v));
    if (const char* v2 = env_str("FLASH_OS_CORES"); v2 && *v2) return std::max(0, atoi(v2));
    return -1;
}
int cpu_isa_opt() {
    const int c = g_cli_cpu_isa.load(std::memory_order_relaxed);
    if (c >= 0) return c;
    if (const char* v = env_str("FLASH_CPU_ISA")) {
        if (!strcmp(v, "scalar")) return 2;
        if (!strcmp(v, "avx2")) return 1;
        if (!strcmp(v, "auto")) return 0;
        fprintf(stderr, "[flash] FLASH_CPU_ISA=%s: expected auto, avx2 or scalar (using auto)\n", v);
    }
    return 0;
}
bool ar_host_fast_on() {
    const int c = g_cli_ar_host_fast.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_AR_HOST_FAST", 1) != 0);
}
int cli_ec_adapt() {
    return g_cli_ec_adapt.load(std::memory_order_relaxed);
}
bool cpu_pcie_aware_on() {
    const int c = g_cli_cpu_pcie_aware.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_CPU_PCIE_AWARE", 1) != 0);
}
int kv_pf_mid_blocks() {
    const int c = g_cli_kv_pf_mid_blocks.load(std::memory_order_relaxed);
    if (c >= 0) return std::max(64, c);
    return std::max(64, env_int("FLASH_KV_PF_MID_BLOCKS", 4096));
}
bool idx_lend_sub_on() {
    const int c = g_cli_idx_lend_sub.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_IDX_LEND_SUB", 1) != 0);
}
bool cpu_m1_first_on() {
    const int c = g_cli_cpu_m1_first.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_CPU_M1_FIRST", 1) != 0);
}
bool cpu_btouch_on() {
    const int c = g_cli_cpu_btouch.load(std::memory_order_relaxed);
    return c >= 0 ? (c != 0) : (env_int("FLASH_CPU_BTOUCH", 0) != 0);
}

void Worker::cpu_lane_init(Worker* const* W, int ng) {
    if (!W || ng <= 0 || ng > kCpuLaneMaxRanks) return;
    for (int r = 0; r < ng; r++) {
        if (!W[r] || W[r]->format_ != WeightFormat::Int8 || W[r]->p_.pp() || W[r]->dt_ || W[r]->dn_fx_) return;
    }
    const int mode = cpu_lane_mode();
    if (mode == 0) {
        fprintf(stderr, "[flash] CPU cold-expert lane: OFF (FLASH_CPU_LANE=0)\n");
        return;
    }
    long long total_grp = 0, static_vram = 0, cold_grp = 0, ec_live = 0;
    for (int r = 0; r < ng; r++) {
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = W[r]->L_[li];
            if (!L.here) continue;
            static_vram += L.ndev;
            cold_grp += L.ncold;
            total_grp += (long long)L.ndev + L.ncold;
        }
        for (const auto& sl : W[r]->ec_slots_) ec_live += sl.live ? 1 : 0;
    }
    if (cold_grp == 0) {
        fprintf(stderr, "[flash] CPU cold-expert lane: OFF (100.0%% experts resident in VRAM)\n");
        return;
    }
    const double vram_pct = total_grp > 0 ? 100.0 * (double)std::min(total_grp, static_vram + ec_live) / (double)total_grp : 100.0;
    const bool avx2 = qfn_cpu_has_avx2();
    const int isa = cpu_isa_opt();
    const QfnCpuTopology topo = qfn_cpu_discover_topology(ng, cpu_threads_opt(), os_cpus_opt());
    if (mode < 0) {
        if (!avx2 && isa != 2) {
            fprintf(stderr, "[flash] CPU cold-expert lane: OFF (auto: CPU lacks AVX2+FMA+F16C; FLASH_CPU_ISA=scalar FLASH_CPU_LANE=1 to force)\n");
            return;
        }
        if ((int)topo.lane_cores.size() < 2) {
            fprintf(stderr, "[flash] CPU cold-expert lane: OFF (auto: only %zu lane core available)\n", topo.lane_cores.size());
            return;
        }
        const double auto_vram_pct = env_double("FLASH_CPU_AUTO_VRAM_PCT", 60.0);
        if (vram_pct >= auto_vram_pct) {
            fprintf(stderr, "[flash] CPU cold-expert lane: OFF (auto: %.1f%% VRAM residency >= %.0f%% threshold; FLASH_CPU_LANE=1 to force)\n",
                    vram_pct, auto_vram_pct);
            return;
        }
    }
    // Allocate one mapped pinned mailbox shared by all ng TP ranks
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    CUDA_CHECK(cudaSetDevice(W[0]->dev_));
    void* mb_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&mb_raw, sizeof(QfnCpuMailbox), cudaHostAllocMapped | cudaHostAllocPortable));
    void* mb_dev_raw = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mb_dev_raw, mb_raw, 0));
    // Verify identity mapping on all peer cards (required for direct mapped pointer access from every rank)
    bool mapped_ok = (mb_dev_raw == mb_raw);
    for (int r = 1; r < ng && mapped_ok; r++) {
        CUDA_CHECK(cudaSetDevice(W[r]->dev_));
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, mb_raw, 0) != cudaSuccess || dp != mb_raw) {
            (void)cudaGetLastError();
            mapped_ok = false;
        }
    }
    CUDA_CHECK(cudaSetDevice(prev_dev));
    if (!mapped_ok) {
        (void)cudaFreeHost(mb_raw);
        fprintf(stderr, "[flash] CPU cold-expert lane: OFF (mapped host mailbox not identity-mapped across all GPUs)\n");
        return;
    }
    QfnCpuConfig cfg;
    cfg.ngpu = ng;
    cfg.threads = cpu_threads_opt();
    cfg.os_cpus = os_cpus_opt();
    cfg.pct_single = cpu_pct_opt();
    cfg.pct_batch = cpu_pct_b_opt();
    cfg.min_cold = cpu_min_cold_opt();
    cfg.max_single = cpu_max_single_opt();
    cfg.spin_us = env_set("FLASH_CPU_SPIN_US") ? std::max(0, env_int("FLASH_CPU_SPIN_US", 3000)) : -1;
    cfg.isa_mode = isa;
    cfg.fp32_math = env_int("FLASH_CPU_FP32", 0) != 0;
    cfg.cpu_verify = env_int("FLASH_CPU_VERIFY", 0) != 0;
    cfg.log_stats = env_int("FLASH_CPU_STATS", 0) != 0;
    cfg.pin_threads = cpu_pin_on();
    cfg.bar_touch = cpu_btouch_on();

    fprintf(stderr, "[flash] CPU cold-expert lane: VRAM residency %.1f%% (static %lld + EC %lld of %lld groups; cold %lld)\n",
            vram_pct, static_vram, ec_live, total_grp, cold_grp);

    auto free_mb = [](void* p) {
        if (p) (void)cudaFreeHost(p);
    };
    auto lane = std::make_shared<QfnCpuLane>(static_cast<QfnCpuMailbox*>(mb_raw),
                                             static_cast<QfnCpuMailbox*>(mb_dev_raw), free_mb, cfg);
    // PCIe-aware per-rank single-sequence offload policy: when FLASH_PCIE_BAL already balanced GPU expert split,
    // default to uniform CPU offload unless FLASH_CPU_PCIE_AWARE / --cpu-pcie-aware is explicitly set (prevents double-stacking skew).
    const bool pcie_aware_explicit = g_cli_cpu_pcie_aware.load(std::memory_order_relaxed) >= 0 || env_set("FLASH_CPU_PCIE_AWARE");
    const bool pcie_aware_on = pcie_aware_explicit ? cpu_pcie_aware_on() : !pcie_bal_on();
    const bool user_overrode = (g_cli_cpu_pct.load(std::memory_order_relaxed) >= 0 || env_set("FLASH_CPU_PCT") ||
                                g_cli_cpu_min_cold.load(std::memory_order_relaxed) >= 0 || env_set("FLASH_CPU_MIN_COLD") ||
                                g_cli_cpu_max_single.load(std::memory_order_relaxed) >= 0 || env_set("FLASH_CPU_MAX_SINGLE"));
    const std::vector<double> bw_c = pcie_bw_conc();
    bool asym_cpu = false;
    double bw_max = 0.0, bw_min = 1e30;
    if (pcie_aware_on && !user_overrode && (int)bw_c.size() == ng) {
        for (double b : bw_c) {
            if (b > 0.0) { bw_max = std::max(bw_max, b); bw_min = std::min(bw_min, b); }
        }
        const double thresh = std::max(1.05, env_double("FLASH_PCIE_BAL_THRESH", 1.20));
        asym_cpu = (bw_min > 0.0 && bw_max / bw_min >= thresh);
    }
    std::string pstr;
    char pbuf[64];
    for (int r = 0; r < ng; r++) {
        W[r]->cpu_lane_ = lane;
        if (asym_cpu && bw_c[r] < 0.80 * bw_max) {
            W[r]->cpu_pct_single_ = 100;
            W[r]->cpu_min_cold_ = 1;
            W[r]->cpu_max_single_ = std::max(3, cfg.max_single);
        } else {
            W[r]->cpu_pct_single_ = cfg.pct_single;
            W[r]->cpu_min_cold_ = cfg.min_cold;
            W[r]->cpu_max_single_ = cfg.max_single;
        }
        if (asym_cpu) {
            snprintf(pbuf, sizeof pbuf, "%sR%d(%.1fG:%d%%/mc%d/mx%d)", r ? " " : "",
                     r, bw_c[r], W[r]->cpu_pct_single_, W[r]->cpu_min_cold_, W[r]->cpu_max_single_);
            pstr += pbuf;
        }
    }
    if (asym_cpu) {
        fprintf(stderr, "[flash] CPU cold-expert lane: PCIe-aware per-rank policy %s (FLASH_CPU_PCIE_AWARE=0: uniform)\n",
                pstr.c_str());
    }
}

void Worker::cpu_lane_stop() {
    cpu_lane_.reset();
}

void Worker::fast_ar_init(Worker* const* W, int ng) {
    if (!W || ng < 2 || ng > kFastArMaxRanks) return;
    if (!ar_host_fast_on()) {
        fprintf(stderr, "[flash] Fast host-RAM single-flag allreduce: OFF (FLASH_AR_HOST_FAST=0)\n");
        return;
    }
    bool need_host_ar = false;
    for (int r = 0; r < ng; r++) {
        if (!W[r] || W[r]->p_.pp() || !W[r]->arf_seq_d_) return;
        if (!W[r]->comm_.p2p || W[r]->dhs_ || W[r]->comm_.dxfer == kXferHost) need_host_ar = true;
    }
    if (!need_host_ar) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    CUDA_CHECK(cudaSetDevice(W[0]->dev_));
    void* raw = nullptr;
    if (cudaHostAlloc(&raw, sizeof(HostFastAr), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !raw) {
        (void)cudaGetLastError();
        (void)cudaSetDevice(prev_dev);
        fprintf(stderr, "[flash] Fast host-RAM single-flag allreduce: OFF (pinned alloc failed)\n");
        return;
    }
    std::memset(raw, 0, sizeof(HostFastAr));
    HostFastAr* devs[kFastArMaxRanks] = {};
    bool ok = true;
    for (int r = 0; r < ng && ok; r++) {
        CUDA_CHECK(cudaSetDevice(W[r]->dev_));
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, raw, 0) != cudaSuccess || !dp) {
            (void)cudaGetLastError();
            ok = false;
        } else {
            devs[r] = static_cast<HostFastAr*>(dp);
        }
    }
    CUDA_CHECK(cudaSetDevice(prev_dev));
    if (!ok) {
        (void)cudaFreeHost(raw);
        fprintf(stderr, "[flash] Fast host-RAM single-flag allreduce: OFF (host device pointer unavailable)\n");
        return;
    }
    std::shared_ptr<HostFastAr> owner(static_cast<HostFastAr*>(raw), [](HostFastAr* p) {
        if (p) (void)cudaFreeHost(p);
    });
    for (int r = 0; r < ng; r++) {
        W[r]->fast_ar_owner_ = owner;
        W[r]->fast_ar_d_ = devs[r];
    }
    fprintf(stderr, "[flash] Fast host-RAM single-flag allreduce: ON (NGPU=%d, %.2f MB pinned, FLASH_AR_HOST_FAST=0: legacy LL16)\n",
            ng, (double)sizeof(HostFastAr) / 1048576.0);
}

void Worker::fast_ar_stop() {
    fast_ar_d_ = nullptr;
    fast_ar_owner_.reset();
}

// FLASH_KV=ram (KV of the QSA layers in pinned host RAM, VRAM block cache) | vram (the pool in VRAM, as before);
// FLASH_KV_STREAM=0/1 is the older spelling
bool kv_ram_mode() {
    const int c = g_cli_kv_ram.load(std::memory_order_relaxed);
    if (c >= 0) return c != 0;
    if (const char* v = env_str("FLASH_KV")) {
        if (!strcmp(v, "ram")) return true;
        if (!strcmp(v, "vram")) return false;
        fprintf(stderr, "[flash] FLASH_KV=%s: expected ram or vram (default used)\n", v);
    }
    if (env_set("FLASH_KV_STREAM")) return env_int("FLASH_KV_STREAM", kKvRamDefault) != 0;
    return kKvRamDefault;
}
// FLASH_KV_FMT=int8|fp8|auto (resolved once): symmetric per-(row, head) INT8 KV cache (same 1,040 B/tok/QSA-layer as
// FP8 E4M3, zero FP8/FP4 anywhere). Default ("auto"): INT8 for W8A16 (WeightFormat::Int8) checkpoints, FP8 otherwise.
int kv_fmt_env() {
    const int c = g_cli_kv_fmt.load(std::memory_order_relaxed);
    if (c >= -1) return c;
    static const int v = [] {
        const char* s = env_str("FLASH_KV_FMT");
        if (!s || !*s || !strcmp(s, "auto")) return -1;
        if (!strcmp(s, "int8") || !strcmp(s, "i8")) return 1;
        if (!strcmp(s, "fp8") || !strcmp(s, "e4m3")) return 0;
        fprintf(stderr, "[flash] FLASH_KV_FMT=%s: expected int8, fp8, or auto (auto used)\n", s);
        return -1;
    }();
    return v;
}
// FLASH_KV_BITS=4: the 4-bit K / V cache ([qfn-kv4-real], opt-in; 8 or unset: FP8 or INT8; Qwen4 too, [q4-kv4]). Only the default
// attention kernels read it (k_qsa_attn_tc2 dense prefill, k_qsa_dec decode / verify / prefill rows, k_qsa_pfsel; the
// Qwen4-only prefill-row kernels k_qsa_rowt / k_qsa_rowp are FP8-only, so Qwen4 prefill rows take k_qsa_dec: 110K prompt
// 11.2 vs 11.5 s with FP8): an environment that
// picks another kernel keeps the 8-bit cache, with a log line (never a start refusal). Resolved once per process, before
// any plan sizes the pool (qe_create / flash_run main call it first).
bool kv4_mode() {
    static const bool on = [] {
        const int b = env_int("FLASH_KV_BITS", 8);
        if (b == 8) return false;
        if (b != 4) {
            fprintf(stderr, "[flash] FLASH_KV_BITS=%d: expected 4 or 8; the KV cache stays 8-bit\n", b);
            return false;
        }
        const char* why = nullptr;
        if (kv_fmt_env() == 1) why = "FLASH_KV_FMT=int8";
        else if (env_int("FLASH_QSA_A", 0)) why = "FLASH_QSA_A (no 4-bit reader in k_qsa_attn)";
        else if (env_set("FLASH_ATTN_TC") && env_int("FLASH_ATTN_TC", 2) != 2) why = "FLASH_ATTN_TC other than 2 (no 4-bit reader in the old kernels)";
        else if (!env_int("FLASH_ATTN_DEC", 1)) why = "FLASH_ATTN_DEC=0 (no 4-bit reader in the old decode kernels)";
        else if (env_str("FLASH_DEC_NOPF")) why = "FLASH_DEC_NOPF (no 4-bit reader in the old prefill-row kernels)";
        else if (env_int("FLASH_KV4_EMU", 0)) why = "FLASH_KV4_EMU (the emulation writes the FP8 cache)";
        if (why) {
            fprintf(stderr, "[flash] FLASH_KV_BITS=4 with %s: the KV cache stays 8-bit\n", why);
            return false;
        }
        fprintf(stderr, "[flash] FLASH_KV_BITS=4: 4-bit K / V cache (Hadamard-rotated q / K / V, groups of 32 with fp16 scales; "
                "576 instead of 1,040 B per layer and token)\n");
        return true;
    }();
    static const bool set = (flash_pp::kv_layer_bytes() = on ? 576.0 : 1040.0, true);
    (void)set;
    return on;
}
// size of the RAM pool, all conversations together: FLASH_KV_RAM_TOKENS (10000000, 10M, 1.5M, 500k; default
// kKvRamDefaultTokens). Host RAM per token: KV_LAYERS x 1,040 B (fp8 K / V + scales; 4-bit 576 B): Flash-Next 13 layers =
// 13,520 B, Qwen4 11 = 11,440 B for the whole machine (2 or 3 cards alike: each card holds its share of the positions).
constexpr long long kKvRamDefaultTokens = 1000000;
static long long g_kv_ram_plan = -1;
void set_kv_ram_plan(long long tokens) { g_kv_ram_plan = tokens; }
long long kv_ram_plan() { return g_kv_ram_plan; }
long long kv_ram_tokens() {
    const long long cli = g_cli_kv_ram_tokens.load(std::memory_order_relaxed);
    if (cli >= 0) return cli;
    // empty = unset (src/common/env.h); a value that does not parse (no number, junk after the k/M/G suffix): warning + default
    auto num = [](const char* v, double* x) {
        char* e = nullptr;
        *x = strtod(v, &e);
        if (!e || e == v) return false;
        if (*e == 'k' || *e == 'K') *x *= 1e3, ++e;
        else if (*e == 'm' || *e == 'M') *x *= 1e6, ++e;
        else if (*e == 'g' || *e == 'G') *x *= 1e9, ++e;
        return qe_env_detail::tail_ok(e);
    };
    const char* name = env_set("FLASH_KV_RAM_TOKENS") ? "FLASH_KV_RAM_TOKENS" : "FLASH_KV_STREAM_CTX";
    const char* v = env_str(name);
    if (!v) return kKvRamDefaultTokens;
    double x = 0;
    if (!num(v, &x)) {
        qe_env_detail::warn(name, v, "a token count (10000000, 10M, 1.5M, 500k)");
        return kKvRamDefaultTokens;
    }
    return std::max(0LL, (long long)x);
}

void Worker::alloc_full(Layer& L) {
    if (kvs_) {  // KV streaming: device K / V = block cache (P blocks) + expert-cache tail, host rows of the whole pool
        L.kc = (uint8_t*)dalloc((size_t)kvs_dev_rows_ * NKV * kv_hb());
        L.vc = (uint8_t*)dalloc((size_t)kvs_dev_rows_ * NKV * kv_hb());
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
        L.ks = (float*)dalloc((size_t)kvs_P_ * IDX_R * NKV * 4 * kv_sf());
        L.vs = (float*)dalloc((size_t)kvs_P_ * IDX_R * NKV * 4 * kv_sf());
        L.ikb = (bf16*)dalloc((size_t)(rows_ / IDX_R) * IDX_HD * 2);
        lend_own_.push_back({(uintptr_t)L.ikb, 0});
        L.ik_tail = (float*)dalloc(IDX_TAIL * IDX_HD * 4);
        KvPool& k = L.kvp;
        static const bool fast_pin = env_int("FLASH_KV_FAST_PIN", 1) != 0;
        auto hal = [&](size_t row) {
            const size_t n = (size_t)rows_ * row;
            if (kvh_lazy_) {  // address space only; pinned slab by slab (kv_host_ensure)
                void* h = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                CHECK(h != MAP_FAILED, "flash: KV in RAM: cannot reserve %.1f GB of address space", n / 1e9);
                qfn_numa_place(h, n, {gpu_numa_node(dev_)});
                kvh_arr_.push_back({(char*)h, row});
                return h;
            }
            if (fast_pin && n >= ((size_t)4 << 20)) {
                // Parallel posix_memalign + NUMA placement + memset + single cudaHostRegister: ~5x faster than serialized cudaHostAlloc
                char* h = pin_host(nullptr, n, 8, false, {gpu_numa_node(dev_)});
                void* d = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
                kvh_pin_ptrs_.push_back({d, h});
                kvs_host_ += n;
                return d;
            }
            void* h = nullptr;
            // (charged while it is touched: pins of other load threads starting next to it see it, review M4)
            qe_hostmem::PinCharge charge(n);
            CUDA_CHECK(cudaHostAlloc(&h, n, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(h, 0, n);
            charge.touched(n);
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
            kvs_host_ += n;
            return d;
        };
        k.m.hk = (uint8_t*)hal((size_t)NKV * kv_hb());
        k.m.hv = (uint8_t*)hal((size_t)NKV * kv_hb());
        k.m.hks = (float*)hal((size_t)NKV * 4 * kv_sf());
        k.m.hvs = (float*)hal((size_t)NKV * 4 * kv_sf());
        k.pt = (int*)dalloc((size_t)(rows_ / IDX_R) * 4);
        CUDA_CHECK(cudaMemset(k.pt, 0xff, (size_t)(rows_ / IDX_R) * 4));
        k.m.pt = k.pt;
        k.P = kvs_P_;
        k.st = (unsigned long long*)dalloc((size_t)kvs_P_ * 8);
        {
            std::vector<unsigned long long> v((size_t)kvs_P_, 0xffffffffull);
            CUDA_CHECK(cudaMemcpy(k.st, v.data(), v.size() * 8, cudaMemcpyHostToDevice));
        }
        k.ctl = (unsigned*)dalloc(8 * 4);
        CUDA_CHECK(cudaMemset(k.ctl, 0, 8 * 4));
        k.kc = L.kc; k.vc = L.vc; k.ks = L.ks; k.vs = L.vs;
        k.k4 = kv4_;
        return;
    }
    if (!arena_.empty() && cpdyn_) {  // [q4cp-tp] K / V: address space only, mapped per prompt (cp_take)
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), g = arena_g_, res = (asz + g - 1) / g * g;
        for (int k = 0; k < 2; k++) {
            CUdeviceptr va = 0;
            CHECK(cuMemAddressReserve(&va, res, g, 0, 0) == CUDA_SUCCESS, "flash: context-parallel K / V: address reserve failed");
            cp_kvva_.push_back((unsigned long long)va);
            cp_kvmap_.push_back(0);
            (k ? L.vc : L.kc) = (uint8_t*)(uintptr_t)va;
        }
        cp_kvres_ = res;
    } else if (!arena_.empty()) {  // [q4pp-lend] stage: K / V in the TP rank's band
        const size_t asz = (size_t)rows_ * NKV * kv_hb();
        L.kc = (uint8_t*)arena_map(asz, false);
        L.vc = (uint8_t*)arena_map(asz, false);
    } else if (lend_arr_) {  // [q4pp-lend] TP rank: own head, the stage's band, the big-batch alias tail
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + al_gran_ - 1) / al_gran_ * al_gran_;
        L.kc = (uint8_t*)vmm_map3(lend_off_, lend_arr_ / al_gran_, al_arr_ / al_gran_);
        L.vc = L.kc ? (uint8_t*)vmm_map3(lend_off_, lend_arr_ / al_gran_, al_arr_ / al_gran_) : nullptr;
        CHECK(L.kc && L.vc && lend_off_ + lend_arr_ + al_arr_ == vasz, "flash: GPU%d: KV arrays with the stage band (CUDA VMM) failed", dev_);
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    }
    if (!arena_.empty() || lend_arr_) {
    } else if (al_arr_) {  // the last al_arr_ bytes of K and V are also big-batch buffer rows (al_*)
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + al_gran_ - 1) / al_gran_ * al_gran_;
        L.kc = (uint8_t*)vmm_map(vasz - al_arr_, al_arr_ / al_gran_, true);
        L.vc = L.kc ? (uint8_t*)vmm_map(vasz - al_arr_, al_arr_ / al_gran_, true) : nullptr;
        CHECK(L.kc && L.vc, "flash: GPU%d: KV arrays with the big-batch alias (CUDA VMM) failed; FLASH_PFB_ALIAS=0 turns it off", dev_);
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    } else {
        L.kc = (uint8_t*)dalloc((size_t)rows_ * NKV * kv_hb());
        L.vc = (uint8_t*)dalloc((size_t)rows_ * NKV * kv_hb());
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    }
    L.ks = (float*)dalloc((size_t)rows_ * NKV * 4 * kv_sf());
    L.vs = (float*)dalloc((size_t)rows_ * NKV * 4 * kv_sf());
    L.ikb = (bf16*)dalloc((size_t)(rows_ / IDX_R) * IDX_HD * 2);
    L.ik_tail = (float*)dalloc(IDX_TAIL * IDX_HD * 4);
}

// row sizes of the big-batch buffers (alloc_rows: R, hu, x, xh, part, y, rlog, pler; pfact_), see bt_buf
std::vector<size_t> Worker::bt_row_bytes() {
    return {(size_t)RW * 4, (size_t)HC * HCD_ROWS * 4, (size_t)H * 2, (size_t)H * 2, (size_t)H * 4, (size_t)H * 4,
            (size_t)4 * RROWS * 4, (size_t)H * 2, (size_t)(TOPK + 1) * NGRP * GRP * 2};
}
// a batch-sized buffer of n rows of rb bytes: rows past pfbn_base_ are expert-cache slots between big batches
// (bt_regs_, own memory up to pfbn_mid_), rows past pfbn_mid_ share the KV arrays' tails (al_*)
void* Worker::bt_buf(int n, size_t rb) {
    if (!arena_.empty()) return arena_map((size_t)n * rb, true);  // [q4pp-lend] stage: in the TP rank's band (zeroed at a take)
    if (al_arr_ && n > pfbn_mid_) {
        const size_t g = al_gran_, head = ((size_t)pfbn_mid_ * rb + g - 1) / g * g, tot = (size_t)n * rb;
        char* p = vmm_map(head, tot > head ? (tot - head + g - 1) / g : 0, false);
        CHECK(p, "flash: GPU%d: big-batch buffer on the KV tails (CUDA VMM) failed; FLASH_PFB_ALIAS=0 turns it off", dev_);
        lend_own_.push_back({(uintptr_t)p, (size_t)bt_own_ * rb});
        if (head > (size_t)bt_own_ * rb) bt_regs_.push_back({p + (size_t)bt_own_ * rb, head - (size_t)bt_own_ * rb});
        return p;
    }
    if (bt_gran_ && dpf_back_ && n > dpf_back_) {  // [disk-tier-r5bfix] the disk tier's big batch: rows past dpf_back_ backed later
        char* p = bt_lazy_alloc(0, dpf_back_, n, rb, (size_t)bt_own_ * rb, dpf_back_ > bt_own_);
        lend_own_.push_back({(uintptr_t)p, std::min((size_t)dpf_back_, (size_t)bt_own_) * rb});
        return p;
    }
    char* p = (char*)dalloc((size_t)n * rb);
    if (n > bt_own_) bt_regs_.push_back({p + (size_t)bt_own_ * rb, (size_t)(n - bt_own_) * rb});
    lend_own_.push_back({(uintptr_t)p, std::min((size_t)n, (size_t)bt_own_) * rb});
    return p;
}

