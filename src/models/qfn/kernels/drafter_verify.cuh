// Flash-Next / Qwen4 kernels: device-side speculative step (verify, acceptance, confidence). Lines 7192-7369 of flash_kernels.cuh before the R4 split.
// Holds: n-gram rows (k_ngram*), k_accept, k_draft0, k_setpos, k_argmax_conf_*, k_conf*, k_next*, k_pairs_map, k_copy_row.
// A piece of kernels.cuh, included there inside namespace flash after kernels/moe.cuh; not a standalone header.
// ------------------------------------------------------------------ device-side speculative step
// n-gram embedding rows of the verify rows (hash as HF Qwen4ExpTextNGramEmbedding, table in mapped host memory)
// ngram_dec (one quantized row, 16 threads x 10 values): format_ngram.h
// a staged row (FLASH_NGRAM_PIN=0 / disk mode): slots of the table's row bytes (ngram_row_bytes(fmt)), back to back
__device__ __forceinline__ void ngram_gather_q8(const NgramDev& ng, const uint8_t* q, int sub, bf16* __restrict__ dst) {
    ngram_dec(q, ng.fmt, sub, dst);
}
__device__ __forceinline__ void ngram_gather(const NgramDev& ng, long long row, int sub, bf16* __restrict__ dst) {
    if (ng.is8) {  // quantized table: byte rows of ngram_row_bytes(fmt)
        ngram_dec(ng.q8[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * ngram_row_bytes(ng.fmt), ng.fmt, sub, dst);
        return;
    }
    const bf16* src = ng.shard[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * PLE_DIM;
#pragma unroll
    for (int e = 0; e < PLE_DIM / 16; e++) dst[sub * (PLE_DIM / 16) + e] = src[sub * (PLE_DIM / 16) + e];
}
__global__ void k_ngram(const int* __restrict__ vtok, const int* __restrict__ hist2, NgramDev ng, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int j = blockIdx.x, tid = threadIdx.x;
    const long long t0 = vtok[j];
    const long long t1 = j >= 1 ? vtok[j - 1] : hist2[1];
    const long long t2r = j >= 2 ? vtok[j - 2] : (j == 1 ? hist2[1] : hist2[0]);
    const long long s1 = t1, s2 = t1 == EOS ? (long long)EOS : t2r;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(t0, ng.mult[0]) ^ mul(s1, ng.mult[1]);
    const long long tri = big ^ mul(s2, ng.mult[2]);
    const int hd = tid >> 4, sub = tid & 15;
    const long long mixed = hd < PLE_HEADS / 2 ? big : tri;
    long long r = mixed % ng.vsz[hd];
    if (r < 0) r += ng.vsz[hd];
    const long long row = r + ng.voff[hd];
    if (ng.phase == 1) { if (sub == 0) ng.req[j * PLE_HEADS + hd] = row; return; }
    if (ng.phase == 2) { ngram_gather_q8(ng, ng.stage + (size_t)(j * PLE_HEADS + hd) * ngram_row_bytes(ng.fmt), sub, out + (size_t)j * H + hd * PLE_DIM); return; }
    ngram_gather(ng, row, sub, out + (size_t)j * H + hd * PLE_DIM);
}
// staged n-gram rows: after the row-id pass, announce n rows to the host thread and wait until it has copied them
__global__ void k_ngram_handoff(NgramDev ng, int n) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    __threadfence_system();
    const unsigned s = ng.flags[0] + 1;
    ng.flags[2] = n;
    __threadfence_system();
    qe_st_release_sys(ng.flags, s);
    for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(ng.flags + 1) - s) < 0;) { qe_wsleep(64); QE_WD_POLL(ws_, kWdQsaX, 1, s, qe_ld_acquire_sys(ng.flags + 1)); }
}
__global__ void k_accept(const int* __restrict__ vtok, const int* __restrict__ otok, int k, int* __restrict__ posd,
                         int* __restrict__ mposd, int* __restrict__ acc, int* __restrict__ hist2, int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    int a = 0;
    while (a < k && vtok[a + 1] == otok[a] && otok[a] != EOS && otok[a] != EOS + 2) a++;
    em[0] = a + 1;
    for (int i = 0; i <= a; i++) em[1 + i] = otok[i];
    *mposd = posd[0];
    int h0 = hist2[0], h1 = hist2[1];
    for (int i = 0; i <= a; i++) { h0 = h1; h1 = vtok[i]; }
    hist2[0] = h0;
    hist2[1] = h1;
    posd[0] += a + 1;
    posd[1] = a + 1;
    *acc = a;
}
__global__ void k_draft0(const int* __restrict__ motok, const int* __restrict__ acc, int* __restrict__ dr) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) dr[0] = motok[*acc];
}
__global__ void k_setpos(int* __restrict__ mposd, const int* __restrict__ posd, int off) { QE_IDLE_PROBE_SITE; *mposd = posd[0] + off; }
// [qfn-mtp-conf] draft head with confidence: per row this card's (max logit, its token, sum of exp(l - max)) over its
// draft-vocabulary slice (out [m][4]); same max / first-index rule as argmax_local_kernel
// vs: the rows that count in the sum (the balanced draft head pads its slice to a multiple of 16 by repeating its last
// token: those copies must not add to the sum, qfn_redund review L6; they never win the argmax, ties take the first)
__global__ void __launch_bounds__(1024) k_argmax_conf_local(const float* __restrict__ logits, int v, float* __restrict__ out,
                                                          const int* __restrict__ map, int vs) { QE_IDLE_PROBE_SITE;
    __shared__ float bv[32], bs[32];
    __shared__ int bi[32];
    __shared__ float gmax;
    const int mi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const float* row = logits + (size_t)mi * v;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < v; i += blockDim.x)
        if (row[i] > best) { best = row[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < nw; w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        gmax = best;
        bi[0] = idx;
    }
    __syncthreads();
    const float mx = gmax;
    float se = 0.f;
    for (int i = threadIdx.x; i < vs; i += blockDim.x) se += __expf(row[i] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
    if (lane == 0) bs[warp] = se;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < nw; w++) t += bs[w];
        out[mi * 4] = mx;
        out[mi * 4 + 1] = __int_as_float(map ? map[bi[0]] : bi[0]);
        out[mi * 4 + 2] = t;
        out[mi * 4 + 3] = 0.f;
    }
}
// rows' token (argmax_final_kernel's rule over the cards) and p(top-1) = 1 / sum_r S_r exp(M_r - M)
__global__ void k_argmax_conf_final(const float* __restrict__ all, int ngpu, int m, int* __restrict__ tokens, float* __restrict__ conf) { QE_IDLE_PROBE_SITE;
    const int mi = threadIdx.x;
    if (mi >= m) return;
    float best = -FLT_MAX;
    int idx = INT_MAX;
    for (int g = 0; g < ngpu; g++) {
        const float v = all[(g * m + mi) * 4];
        const int i = __float_as_int(all[(g * m + mi) * 4 + 1]);
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    float s = 0.f;
    for (int g = 0; g < ngpu; g++) s += all[(g * m + mi) * 4 + 2] * __expf(all[(g * m + mi) * 4] - best);
    tokens[mi] = idx == INT_MAX ? 0 : idx;
    conf[mi] = s > 0.f ? 1.f / s : 0.f;
}
// chain state after the first draft (row *acc of the verify rows' draft head): prod = p1, drafts = 1, go = prod >= tau
// (a later draft only lowers the product: below tau already, no chain pass is computed)
__global__ void k_conf0(const float* __restrict__ conf, const int* __restrict__ acc, float* __restrict__ prod,
                        int* __restrict__ go, int* __restrict__ em, float tau, int kmin, int kmax) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x) return;
    const float p = conf[*acc];
    *prod = p;
    *go = kmax > 1 && (kmin > 1 || p >= tau);
    em[MAXM + 1] = 1;
}
__global__ void k_conf_cond(cudaGraphConditionalHandle h, const int* __restrict__ go) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) cudaGraphSetConditional(h, *go ? 1u : 0u);
}
// after chain pass j (draft j + 1 in dr[j], its p in conf[0]): kept while the running product stays >= tau
__global__ void k_conf_upd(const float* __restrict__ conf, float* __restrict__ prod, int* __restrict__ go,
                           int* __restrict__ em, float tau, int j, int kmin, int kmax) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x) return;
    const float p = *prod * conf[0];
    *prod = p;
    if (j + 1 <= kmin || p >= tau) {  // (the first kmin drafts are always kept)
        em[MAXM + 1] = j + 1;
        *go = j + 1 < kmax && (j + 1 < kmin || p >= tau);
    } else {
        *go = 0;
    }
}
// next verify rows = [last emitted, the em[MAXM + 1] drafts the chain kept]
__global__ void k_next_conf(int* __restrict__ vtok, const int* __restrict__ otok, const int* __restrict__ acc,
                            const int* __restrict__ dr, const int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    vtok[0] = otok[*acc];
    const int k = em[MAXM + 1];
    for (int i = 0; i < k; i++) vtok[1 + i] = dr[i];
}
__global__ void k_set_last_tok(int* __restrict__ toks, int n, const int* __restrict__ src) { QE_IDLE_PROBE_SITE; toks[n - 1] = *src; }
// [q35-head4r] pairs [m][2] (value, local row) -> (value, token id) through the head's row map
__global__ void k_pairs_map(float* __restrict__ pairs, const int* __restrict__ map, int m) { QE_IDLE_PROBE_SITE;
    const int r = threadIdx.x;
    if (r < m) pairs[r * 2 + 1] = __int_as_float(map[__float_as_int(pairs[r * 2 + 1])]);
}
__global__ void k_copy_row(float* __restrict__ dst, const float* __restrict__ src, const int* __restrict__ rowp, int defrow) { QE_IDLE_PROBE_SITE;
    const int row = rowp ? *rowp : defrow;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < RW) dst[i] = src[(size_t)row * RW + i];
}
__global__ void k_next(int* __restrict__ vtok, const int* __restrict__ otok, const int* __restrict__ acc,
                       const int* __restrict__ dr, int k, int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    vtok[0] = otok[*acc];
    for (int i = 0; i < k; i++) vtok[1 + i] = dr[i];
}

