// GLM engine: KDA layer (prefill halves, decode). Lines 989-1078 of src/glm/glm.cu before the split.
// Holds: KdaBufs, kda_bufs, Worker::kda_set, Worker::kda_a, Worker::kda_r, Worker::kda_b, Worker::kda.
// A piece of engine.cu, included there inside namespace glm after step_ops.cuh; not a standalone header.
// prefill KDA in two halves (round 10): kda_a = projections, gates, conv / prep of a part into scratch set z;
// the recurrence runs on gst; kda_b = output norm / gate and o_proj of the part
struct KdaBufs { float *proj, *gf, *gate, *q, *k, *v, *g, *o, *beta; };
static KdaBufs kda_bufs(float* base, int T, int ldp, int HK) {
    KdaBufs b;
    b.proj = base; b.gf = b.proj + (size_t)T * ldp; b.gate = b.gf + (size_t)T * HK; b.q = b.gate + (size_t)T * HK;
    b.k = b.q + (size_t)T * HK; b.v = b.k + (size_t)T * HK; b.g = b.v + (size_t)T * HK; b.o = b.g + (size_t)T * HK;
    b.beta = b.o + (size_t)T * HK;
    return b;
}
float* Worker::kda_set(int z) {
    const int nh = p.nh();
    const size_t kda = (size_t)(3 * nh * KD + 2 * KD + nh + 64) + 7 * nh * KD + nh;
    return big + (size_t)z * mxa * kda;
}
void Worker::kda_a(int l, int T, int z) {
    Layer& Y = L[l];
    const int nh = p.nh(), HK = nh * KD, ldp = Y.kw_in.N;
    KdaBufs b = kda_bufs(kda_set(z), T, ldp, HK);
    lin(Y.kw_in, xf, xb, b.proj, T);
    const float one = 1.f, zero = 0.f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, HK, T, KD, &one, Y.kf_b, HK, b.proj + 3 * HK, ldp, &zero, b.gf, HK));
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, HK, T, KD, &one, Y.kg_b, HK, b.proj + 3 * HK + KD, ldp, &zero,
                             b.gate, HK));
    kda_prep(b.proj, ldp, nh, Y.kconv, Y.conv_hist, b.gf, Y.kA, Y.kdt, b.q, b.k, b.v, b.g, b.beta, T, st, nullptr, 0, nullptr);
}
void Worker::kda_r(int l, int T, int z, cudaStream_t s_) {
    Layer& Y = L[l];
    const int nh = p.nh(), HK = nh * KD;
    KdaBufs b = kda_bufs(kda_set(z), T, Y.kw_in.N, HK);
    kda_rec(b.q, b.k, b.v, b.g, b.beta, Y.S, b.o, T, nh, s_, nullptr);
}
void Worker::kda_b(int l, int T, int z) {
    Layer& Y = L[l];
    const int nh = p.nh(), HK = nh * KD;
    KdaBufs b = kda_bufs(kda_set(z), T, Y.kw_in.N, HK);
    bf16* ob = bigb;
    kda_out(b.o, b.gate, Y.ko_norm, ob, T, nh, st);
    lin(Y.ko, nullptr, ob, part, T);
}
void Worker::kda(int l, int T, int n0, bool verify, int r0) {
    (void)n0;
    Layer& Y = L[l];
    const int nh = p.nh(), HK = nh * KD;
    const int ldp = Y.kw_in.N;
    float* proj = big;
    float* gf = proj + (size_t)T * ldp;
    float* gate = gf + (size_t)T * HK;
    float* q = gate + (size_t)T * HK;
    float* k = q + (size_t)T * HK;
    float* v = k + (size_t)T * HK;
    float* g = v + (size_t)T * HK;
    float* o = g + (size_t)T * HK;
    float* beta = o + (size_t)T * HK;
    lin(Y.kw_in, xf, xb, proj, T);
    stamp(3);
    const bool fz = verify && T <= MR && E->fuse_kda;  // decode: gate GEMVs inside prep / out
    const float one = 1.f, zero = 0.f;
    if (fz) kda_gates(Y.kf_b, Y.kg_b, proj, ldp, HK, T, gf, gate, st);
    else {  // transposed [128][HK] weights: Y[T][HK] = X[T][128] W
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, HK, T, KD, &one, Y.kf_b, HK, proj + 3 * HK, ldp, &zero, gf, HK));
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, HK, T, KD, &one, Y.kg_b, HK, proj + 3 * HK + KD, ldp, &zero,
                                 gate, HK));
    }
    stamp(4);
    const size_t nst = (size_t)nh * KD * KD, C = (size_t)3 * nh * KD;
    // verify rows r0..: conv inputs of rows < r0 from conv_rows, state from the snapshot of row r0 - 1
    if (fz && E->fuse_kda > 1)
        kda_prep_f(proj, ldp, nh, Y.kconv, Y.conv_hist, Y.kf_b, Y.kA, Y.kdt, q, k, v, g, beta, T, st, Y.conv_rows + r0 * C, r0,
                   Y.conv_rows);
    else
        kda_prep(proj, ldp, nh, Y.kconv, Y.conv_hist, gf, Y.kA, Y.kdt, q, k, v, g, beta, T, st,
                 verify ? Y.conv_rows + r0 * C : nullptr, r0, verify ? Y.conv_rows : nullptr);
    stamp(5);
    kda_rec(q, k, v, g, beta, r0 ? Y.snap + (r0 - 1) * nst : Y.S, o, T, nh, st, verify ? Y.snap + r0 * nst : nullptr,
            verify && !r0 && E->kda_ptr ? d_acc + 1 : nullptr);
    stamp(6);
    bf16* ob = bigb;
    if (fz && E->fuse_kda > 1) kda_out_f(o, proj, ldp, Y.kg_b, Y.ko_norm, ob, T, nh, st);
    else kda_out(o, gate, Y.ko_norm, ob, T, nh, st);
    stamp(7);
    lin(Y.ko, nullptr, ob, part, T);
    stamp(8);
}

