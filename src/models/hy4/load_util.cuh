// ---------------------------------------------------------------- linear & kv_b absorption helpers

template <typename WT>
static void lin32(RankState& c, const WT* W, int N, int K, const float* x, int ldx, int n, float* y, int ldy,
                  cudaStream_t sx = nullptr, bool force_fp32 = false) {
    const cudaStream_t s = sx ? sx : c.st;
    if (n <= MAXR) {
        if constexpr (!std::is_same_v<WT, float>) {
            if ((K & 7) == 0 && (ldx & 3) == 0) {
                if (N <= 4096 && K >= 1024) {
                    switch (n) {
                        case 1: k_gemv_bf16k<1, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 2: k_gemv_bf16k<2, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 3: k_gemv_bf16k<3, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 4: k_gemv_bf16k<4, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 5: k_gemv_bf16k<5, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 6: k_gemv_bf16k<6, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 7: k_gemv_bf16k<7, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        default: k_gemv_bf16k<8, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    }
                    return;
                }
                switch (n) {
                    case 1: k_gemv_bf16<1><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 2: k_gemv_bf16<2><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 3: k_gemv_bf16<3><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 4: k_gemv_bf16<4><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 5: k_gemv_bf16<5><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 6: k_gemv_bf16<6><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 7: k_gemv_bf16<7><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    default: k_gemv_bf16<8><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                }
                return;
            }
        }
        if (N <= 4096 && K >= 1024) {
            switch (n) {
                case 1: k_gemv_f32k<1, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 2: k_gemv_f32k<2, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 3: k_gemv_f32k<3, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 4: k_gemv_f32k<4, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 5: k_gemv_f32k<5, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 6: k_gemv_f32k<6, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 7: k_gemv_f32k<7, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                default: k_gemv_f32k<8, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            }
            return;
        }
        switch (n) {
            case 1: k_gemv_f32<1><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 2: k_gemv_f32<2><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 3: k_gemv_f32<3><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 4: k_gemv_f32<4><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 5: k_gemv_f32<5><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 6: k_gemv_f32<6><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 7: k_gemv_f32<7><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            default: k_gemv_f32<8><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
        }
        return;
    }
    DCHECK(!sx || sx == c.st, "lin32: side stream is decode-only");
    if constexpr (!std::is_same_v<WT, float>) {
        static const bool lin32_fp32 = getenv("HY4_LIN32_FP32") != nullptr;
        if (!lin32_fp32 && !force_fp32) {
            const int nb = (int)std::min<size_t>((size_t)n, std::max<size_t>(1, c.deq_elems / (size_t)K));
            for (int r0 = 0; r0 < n; r0 += nb) {
                const int m = std::min(nb, n - r0);
                k_to_bf16s<<<cdiv((size_t)m * K, 256), 256, 0, s>>>(x + (size_t)r0 * ldx, ldx, m, K, c.deq, K);
                gemm_bf16(c.blas, c.deq, K, W, K, y + (size_t)r0 * ldy, ldy, m, N, K);
            }
            return;
        }
        const size_t cap = c.deq_elems / 2;
        DCHECK(cap >= (size_t)K, "lin32 bf16 widen scratch too small for K=%d", K);
        int nb = (int)std::min<size_t>((size_t)N, cap / (size_t)K);
        if (nb >= 32) nb = nb / 32 * 32;
        for (int n0 = 0; n0 < N; n0 += nb) {
            const int Nb = std::min(nb, N - n0);
            k_bf16_f32<<<cdiv((size_t)Nb * K, 256), 256, 0, s>>>(W + (size_t)n0 * K, (size_t)Nb * K, (float*)c.deq);
            sgemm(c.blas, x, ldx, (const float*)c.deq, K, y + n0, ldy, n, Nb, K);
        }
        return;
    }
    sgemm(c.blas, x, ldx, (const float*)W, K, y, ldy, n, N, K);
}

static void lin32(RankState& c, const LinW& W, int N, int K, const float* x, int ldx, int n, float* y, int ldy,
                  cudaStream_t sx = nullptr, bool force_fp32 = false) {
    if (!W.is_w8()) {
        lin32(c, W.bf, N, K, x, ldx, n, y, ldy, sx, force_fp32);
        return;
    }
    const cudaStream_t s = sx ? sx : c.st;
    if (n <= MAXR) {
        bf16* xb = (sx && sx != c.st) ? c.w8_x2 : c.w8_x1;
        DCHECK((size_t)n * (size_t)K <= c.w8_x_elems, "lin32 w8 decode scratch overflow (%d x %d > %zu)",
               n, K, c.w8_x_elems);
        k_to_bf16s<<<cdiv((size_t)n * (size_t)K, 256), 256, 0, s>>>(x, ldx, n, K, xb, K);
        xq8_linear_gemv(W.q, W.s, N, K, xb, K, y, ldy, n, s);
        return;
    }
    DCHECK(!sx || sx == c.st, "lin32 w8: side stream is decode-only");
    const int nb = (int)std::min<size_t>((size_t)n, std::max<size_t>(1, c.deq_elems / (size_t)K));
    for (int r0 = 0; r0 < n; r0 += nb) {
        const int m = std::min(nb, n - r0);
        k_to_bf16s<<<cdiv((size_t)m * (size_t)K, 256), 256, 0, s>>>(x + (size_t)r0 * ldx, ldx, m, K, c.deq, K);
        xq8_linear_gemm(c.dev, W.q, W.s, N, K, c.deq, K, y + (size_t)r0 * ldy, ldy, m, s);
    }
}

static void absorb_kv_b_slice(RankState& c, const bf16* wq_b, const bf16* wkv_b, int anh,
                              LinW& out_qabs, const bf16*& out_wv, bool qabs_w8) {
    const int QKH = NOPE + RD, KVH = NOPE + VD;
    const size_t qn = (size_t)anh * KVW * QLR;
    const size_t vn = (size_t)anh * VD * HD;
    bf16* qa = (bf16*)dmalloc(qn * 2);
    bf16* va = (bf16*)dmalloc(vn * 2);
    float* tq = (float*)dmalloc((size_t)HD * QLR * 4);
    cudaStream_t bs = nullptr;
    DCHECK(cublasGetStream(c.blas, &bs) == CUBLAS_STATUS_SUCCESS, "absorb_kv_b: cublasGetStream");
    const float one = 1.f, zero = 0.f;
    for (int h = 0; h < anh; h++) {
        const bf16* knope = wkv_b + (size_t)h * KVH * HD;
        const bf16* vh = knope + (size_t)NOPE * HD;
        const bf16* qnope = wq_b + (size_t)h * QKH * QLR;
        const bf16* qrope = qnope + (size_t)NOPE * QLR;
        DCHECK(cublasGemmEx(c.blas, CUBLAS_OP_N, CUBLAS_OP_T, QLR, HD, NOPE, &one, qnope, CUDA_R_16BF, QLR, knope,
                            CUDA_R_16BF, HD, &zero, tq, CUDA_R_32F, QLR, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
                   CUBLAS_STATUS_SUCCESS,
               "absorb_kv_b head %d", h);
        k_f2bf2<<<256, 256, 0, bs>>>(tq, QLR, qa + (size_t)h * KVW * QLR, QLR, HD, QLR);
        DCK(cudaMemcpyAsync(qa + ((size_t)h * KVW + HD) * QLR, qrope, (size_t)RD * QLR * 2,
                            cudaMemcpyDeviceToDevice, bs));
        DCK(cudaMemcpyAsync(va + (size_t)h * VD * HD, vh, (size_t)VD * HD * 2, cudaMemcpyDeviceToDevice, bs));
    }
    DCK(cudaStreamSynchronize(bs));
    dfree(tq, (size_t)HD * QLR * 4);
    if (qabs_w8) {
        out_qabs = quant_bf16_to_linw(qa, anh * KVW, QLR, bs);
        dfree(qa, qn * 2);
    } else {
        out_qabs = LinW{qa, nullptr, nullptr, anh * KVW, QLR};
    }
    out_wv = va;
}

// Per-thread XAlloc callbacks for concurrent N-GPU xload_slice_slabs
static thread_local std::vector<void*> tl_xg_dbuf, tl_xg_hbuf;
static thread_local int tl_xg_touch_threads = 4;
static std::atomic<size_t> g_xg_charged{0};

static void* xg_dev_groups(int, const std::vector<double>&) { return nullptr; }
static void* xg_host_groups(int n) {
    return host_alloc_mapped((size_t)n * GRP_BYTES, nullptr, tl_xg_touch_threads, /*portable=*/false);
}
static void* xg_dev_buf(size_t b, bool zero) {
    void* p = nullptr;
    DCK(cudaMalloc(&p, b));
    if (zero) DCK(cudaMemset(p, 0, b));
    tl_xg_dbuf.push_back(p);
    return p;
}
static void* xg_host_buf(size_t b) {
    void* p = nullptr;
    DCK(cudaHostAlloc(&p, b, cudaHostAllocPortable));
    tl_xg_hbuf.push_back(p);
    return p;
}
static void xg_charge(size_t b) { g_xg_charged.fetch_add(b, std::memory_order_relaxed); }
static void xg_release() {
    for (void* p : tl_xg_dbuf) cudaFree(p);
    for (void* p : tl_xg_hbuf) cudaFreeHost(p);
    tl_xg_dbuf.clear();
    tl_xg_hbuf.clear();
}

// ---------------------------------------------------------------- [hy4-v2] routing dump & non-uniform pool planner

static void dump_route_counts(Engine* E, bool reset_after) {
    if (!E || E->route_dump_path.empty() || E->route_toks == 0) return;
    FILE* f = fopen(E->route_dump_path.c_str(), "ab");
    if (!f) {
        logf_("WARNING hy4-tp: could not open HY4_ROUTE_DUMP=%s (%s)\n", E->route_dump_path.c_str(), strerror(errno));
        return;
    }
    const size_t n_u64 = (size_t)(NL - 1) * NE;
    const size_t nw = fwrite(&E->route_cnt[1][0], sizeof(uint64_t), n_u64, f);
    fclose(f);
    if (nw == n_u64) {
        logf_("hy4-tp: dumped routing counts (%llu tokens) -> %s\n",
              (unsigned long long)E->route_toks, E->route_dump_path.c_str());
    }
    if (reset_after) {
        memset(E->route_cnt, 0, sizeof(E->route_cnt));
        E->route_toks = 0;
    }
}

static bool load_expert_prior(const std::string& path, float out[NL - 1][NE]) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t expect = (size_t)(NL - 1) * NE;
    const size_t nr = fread(&out[0][0], sizeof(float), expect, f);
    fclose(f);
    if (nr != expect) return false;
    // Sanitize and normalize each layer so sum_e prior[l][e] == TOPK (16.0)
    for (int li = 0; li < NL - 1; li++) {
        double sum = 0.0;
        for (int e = 0; e < NE; e++) {
            float v = out[li][e];
            if (!std::isfinite(v) || v < 0.f) v = 0.f;
            out[li][e] = v;
            sum += v;
        }
        if (sum > 0.0) {
            const float scale = (float)((double)TOPK / sum);
            for (int e = 0; e < NE; e++) out[li][e] *= scale;
        } else {
            const float u = (float)TOPK / (float)NE;
            for (int e = 0; e < NE; e++) out[li][e] = u;
        }
    }
    return true;
}

static inline bool slot_usable_for_cache(const Engine* E, int gslot) {
    if (gslot < 0 || gslot >= E->active_pool_slots) return false;
    if (E->pf_use_pfs && gslot >= E->base_slots_total && gslot < E->pfs_end_slot) return false;
    if (E->pf_ws_borrowed && E->pf_ws_slot1 > E->pf_ws_slot0 &&
        gslot >= E->pf_ws_slot0 && gslot < E->pf_ws_slot1) return false;
    return true;
}

struct WsBump {
    char* p = nullptr;
    size_t off = 0;
    template <typename T>
    void take(T*& dst, size_t bytes) {
        off = (off + 255) & ~(size_t)255;
        if (p) dst = reinterpret_cast<T*>(p + off);
        off += bytes;
    }
};

// Carve row-sized activations & phase scratch from a single contiguous 256B-aligned slab.
// When `base == nullptr`, returns the exact byte size needed without modifying pointers.
// Decode (`prefill == false`, `rows == MAXR`) uses permanent `c.dec_ws_slab` (~10 MiB, fixed addresses for CUDA Graphs).
// Prefill (`prefill == true`, `rows == C`) borrows `[pf_ws_slot0 .. pf_ws_slot1)` of `c.dpool` (or uses `c.pf_ws_perm`).
static size_t bind_ws_slab(const Engine* E, RankState& c, char* base, int rows, bool prefill) {
    WsBump b{base, 0};

    const size_t R = (size_t)rows;
    const int anh_max = std::max(c.rp.dsa_nh, c.rp.swa_nh);
    b.take(c.h, R * HC * D * 4);
    b.take(c.x, R * D * 4);
    b.take(c.ao, R * D * 4);
    b.take(c.qr, R * QLR * 4);
    b.take(c.mix, R * NMIX * 4);
    b.take(c.ss, R * 4);
    b.take(c.apre, R * HC * 4);
    b.take(c.apost, R * HC * 4);
    b.take(c.acomb, R * HC * HC * 4);
    b.take(c.fpre, R * HC * 4);
    b.take(c.fpost, R * HC * 4);
    b.take(c.fcomb, R * HC * HC * 4);
    b.take(c.hpre, R * HC * 4);
    b.take(c.pre, R * HC * 4);
    b.take(c.ones, R * 4);
    b.take(c.sel, R * ITOPK * 4);
    b.take(c.d_emb, R * D * 2);
    b.take(c.d_rope3, R * 3 * 4);
    if (E->kv_in_ram) {
        b.take(c.kv_cur, R * KVW * 2);
    } else if (base) {
        c.kv_cur = nullptr;
    }

    size_t phase_b = 0;
    if (prefill) {
        const int sq = std::min(ATT_SQ, rows);
        const size_t att_b = (size_t)sq * anh_max * (KVW + HD + VD) * 4;
        const size_t dns_b = (size_t)sq * 3 * c.rp.d_inter * 4;
        const size_t eg_b = (size_t)EG_SUB * (EG_DIM + (HC + 1) * D) * 4;
        const size_t idx_b = (size_t)2048 * IDIM * 4 + 3 * (size_t)(2048 + ICR) * IDIM * 4 +
                             (size_t)std::max(1, E->o.maxctx / ICR) * 4 + (size_t)IH * IDIM * 16 + 65536;
        const size_t moe_loop_b = R * (ELAT * 4 + ELAT * 4 + 2 * c.rp.e_inter * 4 +
                                       c.rp.e_inter * 4 + c.rp.e_inter * 2 + ELAT * 2) + 4096;
        const size_t moe_grp_b = R * (ELAT * 4 + ELAT * 2 +
                                      std::max((size_t)ELAT * 4 + 3 * (size_t)c.rp.sh_inter * 4,
                                               (size_t)TOPK * (size_t)c.rp.e_inter * 2)) + 8192;
        const size_t moe_up_b = R * (ELAT + D) * 4 + 4096;
        phase_b = std::max({att_b, dns_b, eg_b, idx_b, moe_loop_b, moe_grp_b, moe_up_b});
    } else {
        const size_t att_b = (size_t)MAXR * anh_max * (KVW + HD + VD) * 4;
        const size_t dns_b = (size_t)MAXR * 3 * c.rp.d_inter * 4;
        const size_t eg_b = (size_t)MAXR * (EG_DIM + (HC + 1) * D) * 4;
        const size_t idx_row_b = (size_t)IH * IDIM * 6 + (size_t)IH * 4 + (size_t)IGTOPK * 4 +
                                 (size_t)std::max(1, (E->o.maxctx + ICR - 1) / ICR) * 4 + 4096;
        const size_t idx_b = std::max<size_t>(
            (size_t)MAXR * IDIM * 4 + 3 * (size_t)(MAXR + ICR) * IDIM * 4 + 4096,
            (size_t)MAXR * idx_row_b + 65536);
        phase_b = std::max({att_b, dns_b, eg_b, idx_b});
    }
    b.take(c.phase, phase_b);
    if (base) c.phase_bytes = phase_b;

    if (prefill) {
        const size_t deq_el = (size_t)16 * 1024 * 1024;  // 32 MiB BF16 activation/widen scratch
        b.take(c.deq, deq_el * 2);
        if (base) c.deq_elems = deq_el;
        b.take(c.xb, R * ELAT * 2);
        b.take(c.kvs, (size_t)(WIN + rows) * KVW * 2);
        b.take(c.rows, R * TOPK * 4);
        b.take(c.rwt, R * TOPK * 4);
        if (E->idx_shard) {
            const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
            b.take(c.ik_buf, ik_rows * IDIM * 2);
        } else if (base) {
            c.ik_buf = nullptr;
        }
        for (int i = 0; i < NST; i++) b.take(c.stage[i], c.rp.sl_bytes);
        b.take(c.d_pf_jobs, (size_t)c.pf_jobs_cap * sizeof(PfMoeJob));
    } else if (base) {
        c.deq = nullptr;
        c.deq_elems = 0;
        c.xb = nullptr;
        c.kvs = nullptr;
        c.rows = nullptr;
        c.rwt = nullptr;
        c.ik_buf = nullptr;
        for (int i = 0; i < NST; i++) c.stage[i] = nullptr;
        c.d_pf_jobs = nullptr;
    }

    return (b.off + 255) & ~(size_t)255;
}

// Partition `max_slots` global c.dpool slots across 41 MoE layers into 4 disjoint regions:
//   - [0 .. base_slots_total):          permanent per-layer slots (static prior-pinned + permanent base_dyn)
//   - [base_slots_total .. pfs_end):    2 * pfs_cap tail slots (prefill staging ring; borrowed by decode LFU)
//   - [pf_ws_slot0 .. pf_ws_slot1):     pf_ws_slots (borrowed prefill workspace slab; borrowed by decode LFU)
//   - [pf_ws_slot1 .. max_slots):       VMM-shrinkable x_ik loan tail (borrowed by decode LFU when ctx is small)
static void plan_dpool_layout(Engine* E, int max_slots, int min_slots_at_1m, int pf_ws_slots,
                              bool has_prior, const float prior[NL - 1][NE], float static_frac, bool want_pfs) {
    constexpr int NLM = NL - 1;
    max_slots = std::max(0, max_slots);
    min_slots_at_1m = std::clamp(min_slots_at_1m, 0, max_slots);
    pf_ws_slots = std::clamp(pf_ws_slots, 0, min_slots_at_1m);

    E->total_pool_slots = max_slots;
    E->max_pool_slots = max_slots;
    E->active_pool_slots = max_slots;
    E->min_pool_slots_1m = min_slots_at_1m;
    E->nslots_per_layer = max_slots / NLM;
    E->static_slots_total = 0;
    E->base_slots_total = 0;
    E->pfs_end_slot = 0;
    E->pf_ws_slot0 = 0;
    E->pf_ws_slot1 = 0;
    E->pf_ws_slots = 0;
    E->pfs_cap = 0;

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        D_.n_static = 0;
        D_.base_slots = 0;
        D_.borrow_slots = 0;
        D_.nslots = 0;
        D_.ncold = NE;
        D_.slot_ids.clear();
        D_.h_dslot.assign(NE, -1);
        D_.h_cold_idx.assign(NE, 0);
        std::iota(D_.h_cold_idx.begin(), D_.h_cold_idx.end(), 0);
        D_.cold_e.resize(NE);
        std::iota(D_.cold_e.begin(), D_.cold_e.end(), 0);
        D_.dyn_e.clear();
        D_.pend_e.clear();
        D_.score.assign(NE, 0.f);
        D_.score_fast.assign(NE, 0.f);
        D_.score_slow.assign(NE, 0.f);
        D_.score_t.assign(NE, 0);
        D_.miss_t.assign(NE, -1000000);
        D_.pend_ops.clear();
    }
    if (E->total_pool_slots <= 0) return;

    if (E->all_vram) {
        E->static_slots_total = NLM * NE;
        E->base_slots_total = NLM * NE;
        E->pfs_end_slot = E->base_slots_total;
        E->pf_ws_slot0 = E->base_slots_total;
        E->pf_ws_slot1 = E->base_slots_total;
        E->pfs_cap = 0;
        for (int l = 1; l < NL; l++) {
            DynLayer& D_ = E->dyn[l];
            D_.n_static = NE;
            D_.base_slots = NE;
            D_.borrow_slots = 0;
            D_.nslots = NE;
            D_.ncold = 0;
            D_.slot_ids.resize(NE);
            D_.dyn_e.resize(NE);
            D_.pend_e.assign(NE, -1);
            D_.h_cold_idx.assign(NE, -1);
            D_.cold_e.clear();
            const int base = (l - 1) * NE;
            for (int e = 0; e < NE; e++) {
                D_.slot_ids[e] = base + e;
                D_.h_dslot[e] = base + e;
                D_.dyn_e[e] = e;
            }
        }
        return;
    }

    // Build global sorted order of (li, e) by prior probability descending
    struct PairP {
        float p;
        int li;
        int e;
    };
    std::vector<PairP> ranked;
    if (has_prior && static_frac > 0.f) {
        ranked.reserve((size_t)NLM * NE);
        for (int li = 0; li < NLM; li++)
            for (int e = 0; e < NE; e++) ranked.push_back({prior[li][e], li, e});
        std::sort(ranked.begin(), ranked.end(), [](const PairP& a, const PairP& b) {
            if (a.p != b.p) return a.p > b.p;
            return a.li != b.li ? a.li < b.li : a.e < b.e;
        });
    }

    auto calc_static_counts = [&](int base_budget, int out_nstat[NLM], std::vector<uint8_t>& out_mask) {
        for (int li = 0; li < NLM; li++) out_nstat[li] = 0;
        out_mask.assign((size_t)NLM * NE, 0);
        if (!has_prior || static_frac <= 0.f || base_budget <= 0) return;
        const int n_stat_tot = std::min((int)ranked.size(), (int)std::round((double)base_budget * (double)static_frac));
        for (int i = 0; i < n_stat_tot; i++) {
            const auto& pp = ranked[i];
            out_mask[(size_t)pp.li * NE + pp.e] = 1;
            out_nstat[pp.li]++;
        }
    };

    // Reserve [min_slots_at_1m - pf_ws_slots .. min_slots_at_1m) for borrowed prefill workspace slab,
    // then 2-pass exact sizing of pfs_cap inside the remaining guaranteed-mapped slots.
    const int base_and_pfs = min_slots_at_1m - pf_ws_slots;
    int n_stat[NLM] = {};
    std::vector<uint8_t> stat_mask;
    const int pfs_max = want_pfs ? std::min(NE, base_and_pfs / 4) : 0;
    if (pfs_max >= 32) {
        calc_static_counts(base_and_pfs - 2 * pfs_max, n_stat, stat_mask);
        int max_ncold = 0;
        for (int li = 0; li < NLM; li++) max_ncold = std::max(max_ncold, NE - n_stat[li]);
        E->pfs_cap = std::min(pfs_max, max_ncold);
    } else {
        E->pfs_cap = 0;
    }
    E->base_slots_total = base_and_pfs - 2 * E->pfs_cap;
    E->pfs_end_slot = E->base_slots_total + 2 * E->pfs_cap;
    E->pf_ws_slot0 = E->pfs_end_slot;
    E->pf_ws_slot1 = E->pf_ws_slot0 + pf_ws_slots;
    E->pf_ws_slots = pf_ws_slots;
    DCHECK(E->pf_ws_slot1 == min_slots_at_1m, "plan_dpool_layout: pf_ws_slot1 %d != min_slots_at_1m %d",
           E->pf_ws_slot1, min_slots_at_1m);
    calc_static_counts(E->base_slots_total, n_stat, stat_mask);

    // Distribute remaining permanent dynamic slots (base_slots_total - sum(n_stat)) across non-full layers
    int stat_sum = 0;
    for (int li = 0; li < NLM; li++) stat_sum += n_stat[li];
    int dyn_rem = E->base_slots_total - stat_sum;
    int n_bdyn[NLM] = {};
    if (dyn_rem > 0) {
        double cold_mass[NLM] = {};
        double mass_sum = 0.0;
        for (int li = 0; li < NLM; li++) {
            if (n_stat[li] >= NE) continue;
            double m = 0.0;
            if (has_prior) {
                for (int e = 0; e < NE; e++)
                    if (!stat_mask[(size_t)li * NE + e]) m += prior[li][e];
            } else {
                m = (double)(NE - n_stat[li]);
            }
            cold_mass[li] = std::max(m, 1e-4);
            mass_sum += cold_mass[li];
        }
        int assigned = 0;
        for (int li = 0; li < NLM; li++) {
            if (n_stat[li] >= NE || mass_sum <= 0.0) continue;
            const int cap = NE - n_stat[li];
            n_bdyn[li] = std::min(cap, (int)std::floor((double)dyn_rem * cold_mass[li] / mass_sum));
            assigned += n_bdyn[li];
        }
        // Assign leftover slots round-robin to layers with highest remaining capacity
        for (int pass = 0; assigned < dyn_rem && pass < NE; pass++) {
            bool prog = false;
            for (int li = 0; li < NLM && assigned < dyn_rem; li++) {
                if (n_stat[li] + n_bdyn[li] < NE) {
                    n_bdyn[li]++;
                    assigned++;
                    prog = true;
                }
            }
            if (!prog) break;
        }
    }

    // Assign permanent global slot IDs in two strictly contiguous tiers so static prior-pinned slots
    // occupy [0 .. static_slots_total) (never evicted or unmapped) and permanent dynamic slots occupy
    // [static_slots_total .. base_slots_total) (evictable under CUDA vision VRAM lending):
    int gcur = 0;
    for (int li = 0; li < NLM; li++) {
        DynLayer& D_ = E->dyn[li + 1];
        D_.n_static = n_stat[li];
        D_.base_slots = n_stat[li] + n_bdyn[li];
        D_.slot_ids.reserve(D_.base_slots + 64);
        D_.dyn_e.reserve(D_.base_slots + 64);
        D_.h_dslot.assign(NE, -1);
        D_.h_cold_idx.assign(NE, -1);
        D_.cold_e.clear();

        // Pass 1: static slots [0 .. static_slots_total) in ascending expert order
        for (int e = 0; e < NE; e++) {
            if (stat_mask[(size_t)li * NE + e]) {
                const int gs = gcur++;
                D_.slot_ids.push_back(gs);
                D_.dyn_e.push_back(e);
                D_.h_dslot[e] = gs;
            } else {
                D_.h_cold_idx[e] = (int)D_.cold_e.size();
                D_.cold_e.push_back(e);
            }
        }
        D_.ncold = (int)D_.cold_e.size();
        // Seed initial LFU scores softly from prior so decode eviction respects routing skew
        if (has_prior) {
            for (int e = 0; e < NE; e++) {
                D_.score[e] = prior[li][e];
                D_.score_fast[e] = prior[li][e];
                D_.score_slow[e] = prior[li][e];
            }
        }
    }
    E->static_slots_total = gcur;
    // Pass 2: permanent dynamic slots [static_slots_total .. base_slots_total)
    for (int li = 0; li < NLM; li++) {
        DynLayer& D_ = E->dyn[li + 1];
        for (int k = 0; k < n_bdyn[li]; k++) {
            D_.slot_ids.push_back(gcur++);
            D_.dyn_e.push_back(-1);
        }
    }
    DCHECK(gcur == E->base_slots_total, "plan_dpool_layout: gcur %d != base_slots_total %d", gcur, E->base_slots_total);

    // Lend tail slots [base_slots_total .. max_slots - 1] (pfs_ring, then pf_ws, then x_ik loan) to non-full layers!
    int bcur = E->base_slots_total;
    for (int pass = 0; bcur < E->max_pool_slots && pass < NE; pass++) {
        bool prog = false;
        for (int li = 0; li < NLM && bcur < E->max_pool_slots; li++) {
            DynLayer& D_ = E->dyn[li + 1];
            if ((int)D_.slot_ids.size() < NE) {
                D_.slot_ids.push_back(bcur++);
                D_.dyn_e.push_back(-1);
                D_.borrow_slots++;
                prog = true;
            }
        }
        if (!prog) break;
    }

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        D_.nslots = (int)D_.slot_ids.size();
        D_.pend_e.assign(D_.nslots, -1);
    }
}

static void setup_hybrid_pool_and_ws(Engine* E, std::vector<size_t> avail_b, bool has_prior,
                                     const float prior_tbl[NL - 1][NE], float static_frac, bool want_pfs) {
    const int ngpu = E->plan.ngpu;
    bool want_borrow = (E->o.borrow != 0) && (E->o.dyn != 0);
    if (const char* bs = getenv("HY4_BORROW"); bs && *bs) want_borrow = (atoi(bs) != 0) && (E->o.dyn != 0);

    int req_ws_slots = 0;
    for (int r = 0; r < ngpu; r++) {
        const size_t slb = E->R[r].rp.sl_bytes;
        req_ws_slots = std::max(req_ws_slots, (int)((E->R[r].pf_ws_bytes + slb - 1) / slb));
    }

    const size_t delta_xik_max = E->xik_vmm_on ? (E->x_ik_cap_bytes - E->x_ik_base_bytes) : 0;
    const size_t delta_kvw_max = E->kv_vmm_on ? (E->kvw_cap_bytes - E->kvw_base_bytes) : 0;
    int n_dsa_total = 0;
    for (int l = 0; l < NL; l++) if (is_dsa(l)) n_dsa_total++;
    std::vector<size_t> vmm_loan_b(ngpu, 0);
    // Enable VMM dpool whenever CUDA VMM is supported and dynamic pool is on (supports 1:1 x_ik/kvw handover
    // AND dynamic per-image VRAM lending for on-demand CUDA vision at any context length).
    bool can_dpool_vmm = (E->o.dyn != 0) && (E->vmm_gran > 0);
    for (int r = 0; r < ngpu; r++) {
        vmm_loan_b[r] = (size_t)E->R[r].owned_dsa_n * delta_xik_max + (size_t)n_dsa_total * delta_kvw_max;
        if (can_dpool_vmm && vmm_dn(avail_b[r], E->vmm_gran) < vmm_loan_b[r] + E->vmm_gran)
            can_dpool_vmm = false;
    }

    auto alloc_perm_pf_ws = [&]() {
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            tl_mtag = MT_WS;
            c.pf_ws_perm = (char*)dmalloc(c.pf_ws_bytes);
        });
        for (int r = 0; r < ngpu; r++)
            avail_b[r] = avail_b[r] > E->R[r].pf_ws_bytes ? (avail_b[r] - E->R[r].pf_ws_bytes) : 0;
    };

    if (can_dpool_vmm) {
        const size_t G = E->vmm_gran;
        auto compute_vmm_slots = [&](std::vector<size_t>& total_b, std::vector<size_t>& fixed_b,
                                     int& out_max, int& out_min1m) {
            out_max = (NL - 1) * NE;
            for (int r = 0; r < ngpu; r++) {
                const size_t av = vmm_dn(avail_b[r], G);
                const int sr = (int)std::min<size_t>((size_t)(NL - 1) * NE, av / E->R[r].rp.sl_bytes);
                out_max = std::min(out_max, sr);
            }
            out_min1m = out_max;
            total_b.assign(ngpu, 0);
            fixed_b.assign(ngpu, 0);
            for (int r = 0; r < ngpu; r++) {
                total_b[r] = vmm_up((size_t)out_max * E->R[r].rp.sl_bytes, G);
                fixed_b[r] = (total_b[r] > vmm_loan_b[r]) ? (total_b[r] - vmm_loan_b[r]) : 0;
                const int s1m = (int)std::min<size_t>((size_t)(NL - 1) * NE, fixed_b[r] / E->R[r].rp.sl_bytes);
                out_min1m = std::min(out_min1m, s1m);
            }
        };

        std::vector<size_t> total_b, fixed_b;
        int max_slots = 0, min_slots_1m = 0;
        compute_vmm_slots(total_b, fixed_b, max_slots, min_slots_1m);

        int pf_ws_slots = 0;
        if (want_borrow && min_slots_1m >= req_ws_slots + 256) {
            pf_ws_slots = req_ws_slots;
        } else {
            alloc_perm_pf_ws();
            // Re-check VMM fit after permanent prefill workspace took its share
            bool still_vmm = true;
            for (int r = 0; r < ngpu; r++)
                if (vmm_dn(avail_b[r], G) < vmm_loan_b[r] + G) still_vmm = false;
            if (!still_vmm) {
                can_dpool_vmm = false;
            } else {
                compute_vmm_slots(total_b, fixed_b, max_slots, min_slots_1m);
            }
        }

        if (can_dpool_vmm && max_slots > 0) {
            plan_dpool_layout(E, max_slots, min_slots_1m, pf_ws_slots, has_prior, prior_tbl, static_frac, want_pfs);
            E->dpool_vmm_on = true;
            E->pool.run([&](int rank) {
                RankState& c = E->R[rank];
                const size_t tb = total_b[rank];
                const size_t fb = fixed_b[rank];
                const size_t stat_b = std::min(tb, vmm_up((size_t)E->static_slots_total * c.rp.sl_bytes, G));
                // Keep at least max(vmm_loan_b, 2 GiB) mapped in G-sized (2 MiB) tail chunks (above static_slots_total)
                // so x_ik/kvw VMM growth AND on-demand CUDA vision lending shrink smoothly in 2 MiB increments.
                const size_t want_fine = std::max(vmm_loan_b[rank], (size_t)2ULL << 30);
                const size_t fine_start = std::max(stat_b, (tb > want_fine) ? vmm_dn(tb - want_fine, G) : stat_b);
                DCHECK(vr_reserve(c.dpool_vmm, tb, c.dev, MT_POOL, G),
                       "hy4-tp: dpool VMM reserve(%zu B, rank %d) failed", tb, rank);
                // Map lower prefix [0 .. fine_start) in coarse 64 MiB chunks for minimal driver overhead
                const size_t coarse = std::max(G, vmm_dn((size_t)64 << 20, G));
                size_t pos = 0;
                while (pos < fine_start) {
                    const size_t ch = std::min(coarse, fine_start - pos);
                    vr_grow(c.dpool_vmm, ch, nullptr);
                    pos += ch;
                }
                // Map shrinkable tail [fine_start .. tb) in G-sized (2 MiB) chunks
                while (pos < tb) {
                    const size_t ch = std::min(G, tb - pos);
                    vr_grow(c.dpool_vmm, ch, nullptr);
                    pos += ch;
                }
                c.dpool = (uint8_t*)(uintptr_t)c.dpool_vmm.va;
                c.dpool_bytes = tb;
                c.dpool_fixed_bytes = fb;
                c.dpool_lend_floor_bytes = stat_b;
                c.vram_lent_bytes = 0;
            });
            return;
        }
    }

    // Fallback without VMM dpool tail (e.g. VMM unsupported or --dyn 0):
    // Keep x_ik/kvw unmapped bytes free in headroom so lazy VMM (if on) can still grow to maxctx without OOM.
    if (delta_xik_max > 0 || delta_kvw_max > 0) {
        for (int r = 0; r < ngpu; r++)
            avail_b[r] = avail_b[r] > vmm_loan_b[r] ? (avail_b[r] - vmm_loan_b[r]) : 0;
    }
    int min_slots = E->o.dyn ? ((NL - 1) * NE) : 0;
    for (int r = 0; r < ngpu; r++) {
        const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail_b[r] / E->R[r].rp.sl_bytes) : 0;
        min_slots = std::min(min_slots, sr);
    }
    int pf_ws_slots = 0;
    if (want_borrow && min_slots >= req_ws_slots + 256) {
        pf_ws_slots = req_ws_slots;
    } else if (!E->R[0].pf_ws_perm) {
        alloc_perm_pf_ws();
        min_slots = E->o.dyn ? ((NL - 1) * NE) : 0;
        for (int r = 0; r < ngpu; r++) {
            const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail_b[r] / E->R[r].rp.sl_bytes) : 0;
            min_slots = std::min(min_slots, sr);
        }
    }
    plan_dpool_layout(E, min_slots, min_slots, pf_ws_slots, has_prior, prior_tbl, static_frac, want_pfs);
    if (E->max_pool_slots > 0) {
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            tl_mtag = MT_POOL;
            c.dpool_bytes = (size_t)E->max_pool_slots * c.rp.sl_bytes;
            c.dpool = (uint8_t*)dmalloc(c.dpool_bytes);
        });
    }
}

