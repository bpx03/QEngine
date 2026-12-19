// GLM decode step: draft chain on the device (round 19), step / commit. Lines 985-1128 of src/glm/glm_step.cu before the split.
// Holds: k_chain_put, k_chain_pick, Worker::chain_pick, cond_handle, cond_if, Worker::chain_body, Worker::mtp, Worker::commit_body, Worker::step and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm after step_layer.cuh; not a standalone header.
// ---- round 19 [glm-mtp-dev]: the draft chain on the device ------------------------------------------------------------
// this card's (max logit, token, normaliser) of row `row` into its slot of a zeroed 3 x ngpu vector (the all-reduce sum
// is then an exact gather: x + 0 = x)
__global__ void k_chain_put(const int* am, const float* mse, int row, const int* dmap, int v0, int rank, int ngpu, float* part) {
    const int i = threadIdx.x;
    if (i >= 3 * ngpu) return;
    float v = 0.f;
    if (i / 3 == rank) {
        const int f = i % 3, ix = am[row * 2 + 1];
        v = f == 0 ? __int_as_float(am[row * 2]) : f == 1 ? (float)(dmap ? dmap[ix] : ix + v0) : mse[row];
    }
    part[i] = v;
}
// the host's pick of mtp_pass / spec_draft on the gathered values: best card (first of the largest), draft token, MTP
// confidence, the gate (product of confidences >= tau) and the next pass's condition
__global__ void k_chain_pick(const float* g, int ngpu, int j, int k, float tau, int* res, double* q,
                             cudaGraphConditionalHandle next, int has_next) {
    int best = 0;
    for (int r = 1; r < ngpu; r++)
        if (g[r * 3] > g[best * 3]) best = r;
    const double M = g[best * 3];
    double Z = 0;
    // (review r19 L4: no contraction, the host's separate rounding of each product and sum)
    for (int r = 0; r < ngpu; r++) Z = __dadd_rn(Z, __dmul_rn((double)g[r * 3 + 2], exp(__dadd_rn((double)g[r * 3], -M))));
    const float conf = (float)__ddiv_rn(1.0, fmax(Z, 1.0));
    res[j] = (int)g[best * 3 + 1];
    res[MR + j] = __float_as_int(conf);
    int kc;
    if (j == 0) {
        *q = conf;
        kc = tau > 0 && *q < tau ? 0 : 1;
    } else {
        *q = __dmul_rn(*q, (double)conf);
        kc = res[2 * MR];
        if (!(tau > 0 && *q < tau)) kc = j + 1;
    }
    res[2 * MR] = kc;
    if (has_next) cudaGraphSetConditional(next, kc == j + 1 && j + 1 < k ? 1u : 0u);
}

void Worker::chain_pick(int row, int j, int k, void* next) {
    const int* dm = lm_d.N ? d_dmap : nullptr;
    k_chain_put<<<1, 32, 0, st>>>(d_am, d_mse, row, dm, lm_d.N ? 0 : p.v0, p.rank, p.ngpu, part);
    if (E->ar_ll12) ar_ll12(part, sum, 3 * p.ngpu, par, p.rank, p.ngpu, ar_seq, ar_idx++, st);
    else ar_ll(part, sum, 3 * p.ngpu, par, p.rank, p.ngpu, ar_seq, ar_idx++, st);
    cudaGraphConditionalHandle h = next ? *(cudaGraphConditionalHandle*)next : 0;
    k_chain_pick<<<1, 1, 0, st>>>(sum, p.ngpu, j, k, E->conf_tau, d_chres, (double*)(d_chres + 2 * MR + 2), h, next != nullptr);
    if (E->chain_chk)  // the exchanged values of this pass, for the host comparison
        CUDA_CHECK(cudaMemcpyAsync(E->h_chres + (size_t)(E->ngpu + p.rank) * 64 + j * 3 * E->ngpu, sum,
                                   (size_t)3 * p.ngpu * 4, cudaMemcpyDeviceToHost, st));
}

// an IF node at the current point of the capture on `st`, its body captured (on chs) by f; the handle is created in
// the graph being captured and set by the kernel just before
static cudaGraphConditionalHandle cond_handle(cudaStream_t s) {
    cudaStreamCaptureStatus cs;
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    cudaGraphConditionalHandle h;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
    return h;
}
static void cond_if(cudaStream_t s, cudaStream_t body_st, cudaGraphConditionalHandle h, const std::function<void()>& f) {
    cudaStreamCaptureStatus cs;
    cudaGraph_t g;
    const cudaGraphNode_t* deps;
    const cudaGraphEdgeData* ed;
    size_t nd;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &cs, nullptr, &g, &deps, &ed, &nd));
    cudaGraphNodeParams np = {};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h;
    np.conditional.type = cudaGraphCondTypeIf;
    np.conditional.size = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, ed, nd, &np));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t body = np.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(body_st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    f();
    CUDA_CHECK(cudaStreamEndCapture(body_st, &body));
}

// catch-up pass over a rows (+ the fused commit) and chain passes 2..k, all on the device
void Worker::chain_body(int a, int k) {
    if (E->commit_in_mtp) commit_body();
    k_seq_inc2<<<1, 1, 0, st>>>(d_mseq);
    ar_seq = d_mseq;
    ar_idx = 200;
    CUDA_CHECK(cudaMemcpyAsync(d_mtok, E->h_mtok, (size_t)a * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_chpos, E->h_mpos, (size_t)k * 4, cudaMemcpyHostToDevice, st));
    const int mm = mtp_core(a, d_chpos);
    std::function<void(int, int)> pass = [&](int j, int row) {  // pick of pass j (its results in row), then pass j + 1
        if (j + 1 >= k) { chain_pick(row, j, k, nullptr); return; }
        cudaGraphConditionalHandle h = cond_handle(st);
        chain_pick(row, j, k, &h);
        cudaStream_t cur = st;
        cudaStream_t body = chs[j];  // (each nesting level captures on a stream of its own)
        cond_if(cur, body, h, [&] {
            st = body;
            CUBLAS_CHECK_(cublasSetStream(cb, st));
            CUBLAS_CHECK_(cublasSetWorkspace(cb, cbws, 32 << 20));  // review r19 M1: SetStream drops the workspace
            const float* src = E->chain_raw ? mx_ : mhn;
            const int srow = j == 0 ? a - 1 : 0;  // (as spec_draft: chain from the last row's output)
            CUDA_CHECK(cudaMemcpyAsync(mh, src + (size_t)srow * H, (size_t)H * 4, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_mtok, d_chres + j, 4, cudaMemcpyDeviceToDevice, st));
            mtp_core(1, d_chpos + j + 1);
            pass(j + 1, 0);
            st = cur;
            CUBLAS_CHECK_(cublasSetStream(cb, st));
            CUBLAS_CHECK_(cublasSetWorkspace(cb, cbws, 32 << 20));  // review r19 M1: SetStream drops the workspace
        });
    };
    pass(0, mm - 1);
    CUDA_CHECK(cudaMemcpyAsync(E->h_chres + (size_t)p.rank * 64, d_chres, (size_t)(2 * MR + 1) * 4, cudaMemcpyDeviceToHost, st));
    ar_idx = -1;
    ar_seq = nullptr;
}

void Worker::mtp(int m, bool bg) {
    if (E->commit_in_mtp) run_graph(gcmtp[m - 1], st, [&] { commit_body(); mtp_body(m); }, E->use_graph);
    else run_graph(gmtp[m - 1], st, [&] { mtp_body(m); }, E->use_graph);
    if (bg) E->bg_enqueue(*this);
    CUDA_CHECK(cudaStreamSynchronize(st));
}

void Worker::commit_body() {
    CUDA_CHECK(cudaMemcpyAsync(d_acc, E->h_acc, 4, cudaMemcpyHostToDevice, st));
    if (nkda) kda_commit(d_kS, d_ksnap, d_khist, d_krows, nkda, p.nh() * KD * KD, 3 * p.nh() * KD, d_acc, st, E->kda_ptr);
    k_pos_add<<<1, 1, 0, st>>>(d_pos, d_acc);
}

void Worker::step(int m) {
    stv = E->steer_on();  // [glm-steer] the steered variants carry the steering kernels; the plain ones stay as they were
    if (E->samp_T > 0) run_graph((stv ? gstep_vs : gstep_s)[m - 1], st, [&] { step_body(m, true); }, E->use_graph);
    else run_graph((stv ? gstep_v : gstep)[m - 1], st, [&] { step_body(m); }, E->use_graph);
    stv = false;
    CUDA_CHECK(cudaStreamSynchronize(st));
}
void Worker::commit() {
    run_graph(gcommit, st, [&] { commit_body(); }, E->use_graph);
    CUDA_CHECK(cudaStreamSynchronize(st));
}

