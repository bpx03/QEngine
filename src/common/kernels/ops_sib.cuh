// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): sibling rows of a block step. Lines 2495-2556 of ops.cu before the shared-kernels split.
// Holds: sib_kernels_ok, sib_check, sib_fix, kv4_row_test.
// Piece of ops.cu, included there at file scope in the old order; not a standalone file.
// ---- [q27-sib] sibling leaf rows of a single-sequence block step
// tree steps run only where every kernel on their path has the tree form (review M1): the fp8 decode attention attn_dec8d
// (QE_ATTN_DEC8 / QE_ATTN_DEC8D defaults, not QE_ATTN_CC) and the padded dn_core4 single-sequence kernels (CPT 2 / 4)
bool attention_dec8d_fused();
bool sib_kernels_ok(const DeltaShape& s) {
    static const bool cc = env_int("QE_ATTN_CC", 0) != 0;
    static const int scpt = env_int("QE_DN_SINGLE_CPT", -1);
    const int sc = g_dn_single_cpt >= 0 ? g_dn_single_cpt : scpt;
    const int cpt = sc >= 0 ? sc : (s.nv > 16 && s.nv < 32) ? 5 : 3;
    return !cc && attention_dec8_enabled() && attention_dec8d_fused() && (cpt == 3 || cpt == 5) && !g_dn_core2_forced() &&
           DnCore4<4, 20>::smem(8, dn_pcap(s)) <= 48 * 1024;
}
__global__ void sib_check_kernel(int* __restrict__ sib, const int* __restrict__ tokens, const int* __restrict__ pos) { QE_IDLE_PROBE_SITE;
    bool ok = sib[2] != 0 && sib[3] == *pos;
    for (int i = 0; i < 8 && ok; i++) ok = sib[4 + i] == tokens[i];
    sib[0] = ok ? 1 : 0;
    sib[1] = -1;
}
void sib_check(int* sib, const int* tokens, const int* pos, cudaStream_t st) {
    sib_check_kernel<<<1, 1, 0, st>>>(sib, tokens, pos);
}

// one block per job: 0 the final-norm row, 1 the drafter tap row, 2.. each DeltaNet layer (conv out / q k / gates rows,
// the conv input ring slot), then each full-attention layer (K / V rows of every kv head)
__global__ void __launch_bounds__(256) sib_fix_kernel(const SibFix f) { QE_IDLE_PROBE_SITE;
    const int j = f.sib[1];
    if (j < 0) return;
    const int src = 5 + j, dst = j + 1, t = threadIdx.x, b = blockIdx.x, p0 = *f.pos;
    if (b == 0) {
        for (int i = t; i < f.H; i += blockDim.x) f.xn[(size_t)dst * f.H + i] = f.xn[(size_t)src * f.H + i];
    } else if (b == 1) {
        for (int i = t; i < f.tapw; i += blockDim.x) f.tap[(size_t)dst * f.tapw + i] = f.tap[(size_t)src * f.tapw + i];
    } else if (b < 2 + f.nl) {
        const int l = b - 2;
        for (int i = t; i < f.ch; i += blockDim.x) f.cv[l][(size_t)dst * f.ch + i] = f.cv[l][(size_t)src * f.ch + i];
        for (int i = t; i < f.qkw; i += blockDim.x) f.qk[l][(size_t)dst * f.qkw + i] = f.qk[l][(size_t)src * f.qkw + i];
        for (int i = t; i < f.gbw; i += blockDim.x) f.gb[l][(size_t)dst * f.gbw + i] = f.gb[l][(size_t)src * f.gbw + i];
        const size_t hs = (size_t)((p0 + 8 + j) % kConvRing) * f.ch, hd = (size_t)((p0 + 1 + j) % kConvRing) * f.ch;
        for (int i = t; i < f.ch; i += blockDim.x) f.hist[l][hd + i] = f.hist[l][hs + i];
    } else {
        const int l = b - 2 - f.nl;
        for (int h = 0; h < f.nkv; h++) {
            const size_t rs = (f.hrow[h] + (size_t)(p0 + src - f.split)) * 256, rd = (f.hrow[h] + (size_t)(p0 + dst - f.split)) * 256;
            for (int i = t; i < 256; i += blockDim.x) {
                f.kc[l][rd + i] = f.kc[l][rs + i];
                f.vc[l][rd + i] = f.vc[l][rs + i];
            }
        }
    }
}
void sib_fix(const SibFix& f, cudaStream_t st) {
    sib_fix_kernel<<<2 + f.nl + f.nf, 256, 0, st>>>(f);
}

// kv4_27b L7 unit test: one 256-dim row through kv4_store (K or V layout) -> kKv4Row bytes
__global__ void kv4_row_test_kernel(const float* __restrict__ x, int krow, uint8_t* __restrict__ out) { QE_IDLE_PROBE_SITE;
    kv4_store(x[threadIdx.x], threadIdx.x, out, krow != 0);
}
void kv4_row_test(const float* x, int krow, uint8_t* out) {
    kv4_row_test_kernel<<<1, 256>>>(x, krow, out);
    CUDA_CHECK(cudaDeviceSynchronize());
}
