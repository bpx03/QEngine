// ---------------------------------------------------------------- Hy4-native sequence state & C-API hooks

struct Hy4SeqHdr {
    uint32_t magic = 0x48593454u;  // "HY4T"
    uint32_t version = 1;
    int32_t pos = 0;
    int32_t snap_pos = -1;
    int32_t swa_keep = 0;
    int32_t has_dfly_h = 0;
    int32_t has_ver_sel = 0;
    int32_t rope_delta = 0;
};

void set_prefill_abort(Engine* E, const int* flag) { E->pf_abort = flag; }
void snap_mark(Engine* E, int P) {
    if (P <= 0) {
        E->snap_mark_pos = -1;
        E->snap_saved_pos = -1;
    } else {
        E->snap_mark_pos = P;
    }
}
int snap_pos(Engine* E) { return E->snap_saved_pos; }
int engine_pos(Engine* E) { return E->pos; }
const std::vector<int>& engine_tokens(Engine* E) { return E->toks; }

int snap_restore(Engine* E) {
    const int P = E->snap_saved_pos;
    if (P <= 0 || P > E->pos || E->h_swa_snap.empty()) return -1;
    E->eg_async.wait_all();
    dyn_apply_all(E, true);
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                DCK(cudaMemcpyAsync(W.kvw, E->h_swa_snap.data() + (size_t)swa_idx * ARING * KVW,
                                    (size_t)ARING * KVW * 2, cudaMemcpyHostToDevice, c.st));
                swa_idx++;
            } else if (E->plan.idx_owner[l] == rank && W.x_tail && W.x_tail_snap) {
                DCK(cudaMemcpyAsync(W.x_tail, W.x_tail_snap, (size_t)XTAIL_RING * IDIM * 2,
                                    cudaMemcpyDeviceToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->pos = P;
    E->toks.resize((size_t)P);
    while (!E->cps.empty() && E->cps.back().pos > P) E->cps.pop_back();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return P;
}

int cp_step(const Engine* E) { return E ? E->cp_step : 0; }
int cp_count(const Engine* E) { return E ? (int)E->cps.size() : 0; }

int cp_restore(Engine* E, int target_pos) {
    if (!E || target_pos < WIN || target_pos > E->pos) return -1;
    int idx = -1;
    for (int i = 0; i < (int)E->cps.size(); i++) {
        if (E->cps[i].pos == target_pos) { idx = i; break; }
    }
    if (idx < 0) return -1;
    const Engine::PrefixCp& cp = E->cps[idx];
    if (cp.swa.size() != CP_SWA_ELEMS || cp.x_tail.size() != CP_TAIL_ELEMS) return -1;

    E->eg_async.wait_all();
    dyn_apply_all(E, true);
    const int r0 = (target_pos - WIN) & (ARING - 1);
    const int n1 = std::min(WIN, ARING - r0);
    const int n2 = WIN - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0, dsa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                const bf16* sp = cp.swa.data() + (size_t)swa_idx * WIN * KVW;
                if (n1 > 0) {
                    DCK(cudaMemcpyAsync(W.kvw + (size_t)r0 * KVW, sp,
                                        (size_t)n1 * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                if (n2 > 0) {
                    DCK(cudaMemcpyAsync(W.kvw, sp + (size_t)n1 * KVW,
                                        (size_t)n2 * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                swa_idx++;
            } else {
                if (E->plan.idx_owner[l] == rank && W.x_tail) {
                    DCK(cudaMemcpyAsync(W.x_tail, cp.x_tail.data() + (size_t)dsa_idx * XTAIL_RING * IDIM,
                                        (size_t)XTAIL_RING * IDIM * 2, cudaMemcpyHostToDevice, c.st));
                }
                dsa_idx++;
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->pos = target_pos;
    E->toks.resize((size_t)target_pos);
    E->rope_delta = cp.rope_delta;
    if (E->snap_saved_pos > target_pos) E->snap_saved_pos = -1;
    E->cps.resize((size_t)(idx + 1));
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return target_pos;
}

int trim(Engine* E, int L) {
    if (L <= 0 || L > E->pos) return 0;
    if (L == E->pos) return 1;
    if (L == E->snap_saved_pos) return snap_restore(E) == L ? 1 : 0;
    // Exact zero-copy rollback requires both SWA ring (512 slack) and DSA 16-slot x_tail ring (12 slack) intact
    const int delta = E->pos - L;
    if (delta > XTAIL_RING - ICR || delta >= ARING - WIN) return 0;
    E->pos = L;
    E->toks.resize((size_t)L);
    if (E->snap_saved_pos > L) E->snap_saved_pos = -1;
    while (!E->cps.empty() && E->cps.back().pos > L) E->cps.pop_back();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return 1;
}

size_t seq_bytes(Engine* E, bool /*park*/) {
    if (!E || E->pos <= 0) return 0;
    const int pos = E->pos;
    const int ng = pos / ICR;
    const int swa_keep = std::min(pos, WIN);
    const bool has_snap = (E->snap_saved_pos > 0 && E->snap_saved_pos <= pos && !E->h_swa_snap.empty());
    size_t b = sizeof(Hy4SeqHdr);
    b += (size_t)pos * 4;                                          // toks
    b += (size_t)N_DSA_LAYERS * (size_t)pos * KVW * 2;             // DSA KV
    b += (size_t)N_DSA_LAYERS * (size_t)ng * IDIM * 2;             // DSA x_ik
    b += (size_t)N_DSA_LAYERS * (size_t)XTAIL_RING * IDIM * 2;     // DSA x_tail
    b += (size_t)N_SWA_LAYERS * (size_t)swa_keep * KVW * 2;        // SWA active window
    if (E->dfly_on && E->dfly_have_h) b += (size_t)D * 4;          // DFly2 target_h
    if (E->dfly_on && pos > ITOPK) b += (size_t)DFLY_NL * ITOPK * 4;  // DFly2 x_ver_sel
    if (has_snap) {
        b += (size_t)N_SWA_LAYERS * ARING * KVW * 2;
        b += (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM * 2;
    }
    int n_cp = 0;
    for (const auto& cp : E->cps) {
        if (cp.pos >= WIN && cp.pos <= pos && cp.swa.size() == CP_SWA_ELEMS && cp.x_tail.size() == CP_TAIL_ELEMS)
            n_cp++;
    }
    if (n_cp > 0) b += 4 + (size_t)n_cp * CP_RECORD_BYTES;
    return b;
}

size_t seq_save(Engine* E, std::vector<uint8_t>& out) {
    out.clear();
    if (!E || E->pos <= 0) return 0;
    E->eg_async.wait_all();
    dyn_apply_all(E, true);

    const int pos = E->pos;
    const int ng = pos / ICR;
    const int swa_keep = std::min(pos, WIN);
    const bool has_dfly_h = E->dfly_on && E->dfly_have_h;
    const bool has_ver_sel = E->dfly_on && pos > ITOPK;
    const bool has_snap = (E->snap_saved_pos > 0 && E->snap_saved_pos <= pos && !E->h_swa_snap.empty());
    int n_cp = 0;
    for (const auto& cp : E->cps) {
        if (cp.pos >= WIN && cp.pos <= pos && cp.swa.size() == CP_SWA_ELEMS && cp.x_tail.size() == CP_TAIL_ELEMS)
            n_cp++;
    }

    Hy4SeqHdr hdr{};
    hdr.version = n_cp > 0 ? 2u : 1u;
    hdr.pos = pos;
    hdr.snap_pos = has_snap ? E->snap_saved_pos : -1;
    hdr.swa_keep = swa_keep;
    hdr.has_dfly_h = has_dfly_h ? 1 : 0;
    hdr.has_ver_sel = has_ver_sel ? 1 : 0;
    hdr.rope_delta = E->rope_delta;

    const size_t total = seq_bytes(E, false);
    out.resize(total);
    uint8_t* p = out.data();
    auto put = [&](const void* src, size_t n) {
        if (n > 0) memcpy(p, src, n);
        p += n;
    };
    put(&hdr, sizeof(hdr));
    put(E->toks.data(), (size_t)pos * 4);

    // 1. 12 DSA layers: kvw + x_ik + x_tail
    for (int l = 0; l < NL; l++) {
        if (!is_dsa(l)) continue;
        const size_t kv_b = (size_t)pos * KVW * 2;
        if (E->kv_in_ram) {
            put(E->h_kvw[l], kv_b);
        } else {
            DCK(cudaSetDevice(E->R[0].dev));
            DCK(cudaMemcpy(p, E->R[0].L[l].kvw, kv_b, cudaMemcpyDeviceToHost));
            p += kv_b;
        }
        const int own = E->plan.idx_owner[l];
        DCK(cudaSetDevice(E->R[own].dev));
        const size_t ik_b = (size_t)ng * IDIM * 2;
        if (ik_b > 0) {
            DCK(cudaMemcpy(p, E->R[own].L[l].x_ik, ik_b, cudaMemcpyDeviceToHost));
            p += ik_b;
        }
        const size_t tl_b = (size_t)XTAIL_RING * IDIM * 2;
        DCK(cudaMemcpy(p, E->R[own].L[l].x_tail, tl_b, cudaMemcpyDeviceToHost));
        p += tl_b;
    }

    // 2. 30 SWA layers: chronological last `swa_keep` rows [pos - swa_keep .. pos)
    DCK(cudaSetDevice(E->R[0].dev));
    const int r0 = (pos - swa_keep) & (ARING - 1);
    const int n1 = std::min(swa_keep, ARING - r0);
    const int n2 = swa_keep - n1;
    for (int l = 0; l < NL; l++) {
        if (is_dsa(l)) continue;
        const bf16* ring = E->R[0].L[l].kvw;
        if (n1 > 0) {
            const size_t b1 = (size_t)n1 * KVW * 2;
            DCK(cudaMemcpy(p, ring + (size_t)r0 * KVW, b1, cudaMemcpyDeviceToHost));
            p += b1;
        }
        if (n2 > 0) {
            const size_t b2 = (size_t)n2 * KVW * 2;
            DCK(cudaMemcpy(p, ring, b2, cudaMemcpyDeviceToHost));
            p += b2;
        }
    }

    // 3. DFly2 target_h + x_ver_sel (if active)
    if (has_dfly_h) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaMemcpy(p, E->R[0].dfly.target_h, (size_t)D * 4, cudaMemcpyDeviceToHost));
        p += (size_t)D * 4;
    }
    if (has_ver_sel) {
        DCK(cudaSetDevice(E->R[0].dev));
        const size_t sb = (size_t)ITOPK * 4;
        for (int i = 0; i < DFLY_NL; i++) {
            const int tl = DFLY_TARGETS[i];
            DCK(cudaMemcpy(p, E->R[0].L[tl].x_ver_sel + (size_t)E->dfly_src_row * ITOPK, sb, cudaMemcpyDeviceToHost));
            p += sb;
        }
    }

    // 4. Optional prompt-end snapshot
    if (has_snap) {
        put(E->h_swa_snap.data(), (size_t)N_SWA_LAYERS * ARING * KVW * 2);
        const size_t tl_b = (size_t)XTAIL_RING * IDIM * 2;
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            const int own = E->plan.idx_owner[l];
            DCK(cudaSetDevice(E->R[own].dev));
            DCK(cudaMemcpy(p, E->R[own].L[l].x_tail_snap, tl_b, cudaMemcpyDeviceToHost));
            p += tl_b;
        }
    }
    // 5. Optional periodic partial-prefix checkpoints (v2 payload)
    if (n_cp > 0) {
        int32_t cnt = n_cp;
        put(&cnt, 4);
        for (const auto& cp : E->cps) {
            if (cp.pos < WIN || cp.pos > pos || cp.swa.size() != CP_SWA_ELEMS || cp.x_tail.size() != CP_TAIL_ELEMS)
                continue;
            int32_t cpos = cp.pos;
            int32_t crd = cp.rope_delta;
            put(&cpos, 4);
            put(&crd, 4);
            put(cp.swa.data(), CP_SWA_ELEMS * 2);
            put(cp.x_tail.data(), CP_TAIL_ELEMS * 2);
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
    DCHECK((size_t)(p - out.data()) == total, "seq_save size mismatch %zu != %zu", (size_t)(p - out.data()), total);
    return total;
}

int seq_load(Engine* E, const std::vector<uint8_t>& in) {
    if (!E || in.size() < sizeof(Hy4SeqHdr)) return -1;
    Hy4SeqHdr hdr{};
    memcpy(&hdr, in.data(), sizeof(hdr));
    if (hdr.magic != 0x48593454u || (hdr.version != 1 && hdr.version != 2)) return -1;
    if (hdr.pos <= 0 || hdr.pos > E->o.maxctx) return -1;
    const int pos = hdr.pos;
    const int ng = pos / ICR;
    const int swa_keep = hdr.swa_keep;
    if (swa_keep < 0 || swa_keep > WIN || swa_keep > pos) return -1;
    const bool has_snap = (hdr.snap_pos > 0 && hdr.snap_pos <= pos);

    size_t expect = sizeof(Hy4SeqHdr) + (size_t)pos * 4 +
                    (size_t)N_DSA_LAYERS * ((size_t)pos * KVW * 2 + (size_t)ng * IDIM * 2 + (size_t)XTAIL_RING * IDIM * 2) +
                    (size_t)N_SWA_LAYERS * (size_t)swa_keep * KVW * 2 +
                    (hdr.has_dfly_h ? (size_t)D * 4 : 0) +
                    (hdr.has_ver_sel ? (size_t)DFLY_NL * ITOPK * 4 : 0) +
                    (has_snap ? ((size_t)N_SWA_LAYERS * ARING * KVW * 2 + (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM * 2) : 0);
    int32_t n_cp = 0;
    if (hdr.version == 1) {
        if (in.size() != expect) return -1;
    } else {
        if (in.size() < expect + 4) return -1;
        memcpy(&n_cp, in.data() + expect, 4);
        if (n_cp < 0 || n_cp > 1024) return -1;
        if (in.size() != expect + 4 + (size_t)n_cp * CP_RECORD_BYTES) return -1;
    }

    reset(E);
    ensure_x_ik_capacity(E, pos);
    const uint8_t* p = in.data() + sizeof(hdr);
    E->toks.resize((size_t)pos);
    memcpy(E->toks.data(), p, (size_t)pos * 4);
    p += (size_t)pos * 4;
    E->pos = pos;
    E->rope_delta = hdr.rope_delta;

    // Pre-compute byte offsets inside blob so all N ranks can restore concurrently
    const uint8_t* dsa_kvw_ptr[NL] = {};
    const uint8_t* dsa_ik_ptr[NL] = {};
    const uint8_t* dsa_tail_ptr[NL] = {};
    for (int l = 0; l < NL; l++) {
        if (!is_dsa(l)) continue;
        dsa_kvw_ptr[l] = p; p += (size_t)pos * KVW * 2;
        dsa_ik_ptr[l] = p; p += (size_t)ng * IDIM * 2;
        dsa_tail_ptr[l] = p; p += (size_t)XTAIL_RING * IDIM * 2;
    }
    const uint8_t* swa_ptr[NL] = {};
    for (int l = 0; l < NL; l++) {
        if (is_dsa(l)) continue;
        swa_ptr[l] = p; p += (size_t)swa_keep * KVW * 2;
    }
    const uint8_t* dfly_h_ptr = hdr.has_dfly_h ? p : nullptr;
    if (hdr.has_dfly_h) p += (size_t)D * 4;
    const uint8_t* ver_sel_ptr[DFLY_NL] = {};
    if (hdr.has_ver_sel) {
        for (int i = 0; i < DFLY_NL; i++) { ver_sel_ptr[i] = p; p += (size_t)ITOPK * 4; }
    }
    const uint8_t* snap_swa_ptr = has_snap ? p : nullptr;
    if (has_snap) {
        E->h_swa_snap.resize((size_t)N_SWA_LAYERS * ARING * KVW);
        memcpy(E->h_swa_snap.data(), snap_swa_ptr, (size_t)N_SWA_LAYERS * ARING * KVW * 2);
        p += (size_t)N_SWA_LAYERS * ARING * KVW * 2;
    }
    const uint8_t* snap_tail_ptr[NL] = {};
    if (has_snap) {
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            snap_tail_ptr[l] = p; p += (size_t)XTAIL_RING * IDIM * 2;
        }
    }
    if (hdr.version == 2 && n_cp > 0) {
        p += 4;  // n_cp already validated
        E->cps.clear();
        E->cps.reserve((size_t)n_cp);
        int prev_cp = 0;
        for (int i = 0; i < n_cp; i++) {
            int32_t cpos = 0, crd = 0;
            memcpy(&cpos, p, 4); p += 4;
            memcpy(&crd, p, 4); p += 4;
            if (cpos < WIN || cpos > pos || cpos <= prev_cp) {
                E->cps.clear();
                break;
            }
            Engine::PrefixCp cp;
            cp.pos = cpos;
            cp.rope_delta = crd;
            cp.swa.resize(CP_SWA_ELEMS);
            cp.x_tail.resize(CP_TAIL_ELEMS);
            memcpy(cp.swa.data(), p, CP_SWA_ELEMS * 2); p += CP_SWA_ELEMS * 2;
            memcpy(cp.x_tail.data(), p, CP_TAIL_ELEMS * 2); p += CP_TAIL_ELEMS * 2;
            prev_cp = cpos;
            E->cps.push_back(std::move(cp));
        }
    }

    // Restore shared host-RAM DSA KV and indexer x_ik mirror once on CPU
    if (E->kv_in_ram) {
        const size_t kv_b = (size_t)pos * KVW * 2;
        for (int l = 0; l < NL; l++)
            if (is_dsa(l)) memcpy(E->h_kvw[l], dsa_kvw_ptr[l], kv_b);
    }
    if (E->idx_shard && ng > 0) {
        const size_t ik_b = (size_t)ng * IDIM * 2;
        for (int l = 0; l < NL; l++)
            if (is_dsa(l) && E->h_x_ik[l]) memcpy(E->h_x_ik[l], dsa_ik_ptr[l], ik_b);
    }

    // Restore per-rank GPU state concurrently across all N GPUs
    const int r0 = (pos - swa_keep) & (ARING - 1);
    const int n1 = std::min(swa_keep, ARING - r0);
    const int n2 = swa_keep - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (is_dsa(l)) {
                if (!E->kv_in_ram) {
                    DCK(cudaMemcpyAsync(W.kvw, dsa_kvw_ptr[l], (size_t)pos * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                if (E->plan.idx_owner[l] == rank) {
                    if (ng > 0)
                        DCK(cudaMemcpyAsync(W.x_ik, dsa_ik_ptr[l], (size_t)ng * IDIM * 2, cudaMemcpyHostToDevice, c.st));
                    DCK(cudaMemcpyAsync(W.x_tail, dsa_tail_ptr[l], (size_t)XTAIL_RING * IDIM * 2,
                                        cudaMemcpyHostToDevice, c.st));
                    if (has_snap && W.x_tail_snap) {
                        DCK(cudaMemcpyAsync(W.x_tail_snap, snap_tail_ptr[l], (size_t)XTAIL_RING * IDIM * 2,
                                            cudaMemcpyHostToDevice, c.st));
                    }
                }
            } else {
                const uint8_t* sp = swa_ptr[l];
                if (n1 > 0) {
                    const size_t b1 = (size_t)n1 * KVW * 2;
                    DCK(cudaMemcpyAsync(W.kvw + (size_t)r0 * KVW, sp, b1, cudaMemcpyHostToDevice, c.st));
                    sp += b1;
                }
                if (n2 > 0) {
                    const size_t b2 = (size_t)n2 * KVW * 2;
                    DCK(cudaMemcpyAsync(W.kvw, sp, b2, cudaMemcpyHostToDevice, c.st));
                }
            }
        }
        if (E->dfly_on && dfly_h_ptr) {
            DCK(cudaMemcpyAsync(c.dfly.target_h, dfly_h_ptr, (size_t)D * 4, cudaMemcpyHostToDevice, c.st));
        }
        if (E->dfly_on && hdr.has_ver_sel) {
            for (int i = 0; i < DFLY_NL; i++) {
                const int tl = DFLY_TARGETS[i];
                DCK(cudaMemcpyAsync(c.L[tl].x_ver_sel, ver_sel_ptr[i], (size_t)ITOPK * 4, cudaMemcpyHostToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });

    E->snap_saved_pos = has_snap ? hdr.snap_pos : -1;
    E->dfly_have_h = (E->dfly_on && dfly_h_ptr != nullptr);
    E->dfly_src_row = 0;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return pos;
}

int seq_park(Engine* E, std::vector<uint8_t>& out) {
    if (seq_save(E, out) == 0) return 0;
    reset(E);
    const int id = ++E->next_park_id;
    E->parked_ids.insert(id);
    return id;
}

int seq_unpark(Engine* E, const std::vector<uint8_t>& in, int id) {
    if (id <= 0 || !E->parked_ids.erase(id)) return -1;
    return seq_load(E, in);
}

void seq_res_free(Engine* E, int id) {
    if (E && id > 0) E->parked_ids.erase(id);
}
size_t seq_res_host(Engine*, int) { return 0; }  // blob bytes already accounted by hy4_capi archive
bool seq_res_alive(Engine* E, int id) { return E && id > 0 && E->parked_ids.count(id) > 0; }
void seq_res_floor(Engine* E, double gib) { E->kv_floor_gib = gib; }
void seq_res_info(Engine*, int* nvram, double* vram_mb, double* host_mb, long cnt[5]) {
    if (nvram) *nvram = 0;
    if (vram_mb) *vram_mb = 0.0;
    if (host_mb) *host_mb = 0.0;
    if (cnt) memset(cnt, 0, 5 * sizeof(long));
}
void seq_res_hostinfo(Engine*, double* pinned_mb, double* cache_mb, long cnt[3]) {
    if (pinned_mb) *pinned_mb = 0.0;
    if (cache_mb) *cache_mb = 0.0;
    if (cnt) memset(cnt, 0, 3 * sizeof(long));
}
void seq_res_trim(Engine*) {}
int ctx_idle(Engine*) { return 0; }
void set_lz_seed(Engine*, bool) {}
bool lz_held_above(Engine*, bool) { return false; }
int engine_max_ctx(Engine* E) { return E->o.maxctx; }
bool engine_kv_in_ram(const Engine* E) { return E->kv_in_ram; }
long long engine_kv_pool_tokens(const Engine* E) { return std::max<long long>(E->o.maxctx, E->o.kv_ram_tokens); }

// Runtime option setters (kept ABI-compatible with hy4_main.cpp / hy4_capi.cpp)
std::string lane_prof(Engine*, bool) { return ""; }
void set_fuse(Engine*, int) {}
void set_lookup(Engine* E, int n) {
    if (!E) return;
    E->lk_min = std::max(0, n);
    E->lk_hold = 0;
    E->lk_pre_ready = false;
}
void set_dspark(Engine* E, int n, float tau) {
    if (n >= 0) E->o.dspark_n = n;
    if (tau >= 0.f) E->o.dspark_tau = tau;
}
void set_dump_step(Engine*, int) {}
void set_prefetch(Engine* E, int n) { E->o.prefetch = n; }
void set_prefetch_mr(Engine* E, int on) { E->o.prefetch_mr = on; }
void set_pf_early(Engine* E, int n) { E->o.pf_early = n; }
void set_nv_cap(Engine* E, float cap) { E->o.nv_cap = cap; }
void set_car(Engine* E, float margin) { if (E->o.car_margin != margin) { E->o.car_margin = margin; drop_dec_graphs(E); } }
void set_drop(Engine* E, float w) { if (E->o.drop_w != w) { E->o.drop_w = w; drop_dec_graphs(E); } }
void set_gg_fp32(Engine*, int) {}
void set_dyn_window(Engine* E, int w) { E->o.dyn_window = w; }
void set_small_prefill(Engine* E, int n) { E->o.small_prefill = n; }
void set_pprof(Engine*, int) {}
double instr_ms(Engine*) { return 0.0; }
void set_f32k(Engine*, int) {}
void set_q1(Engine*, int) {}
void set_runahead(Engine*, int) {}
void set_qrb(Engine*, int) {}

