// 27B worker (Worker: one card): graphs and run. Lines 1927-2054 of engine_worker.cpp before the q27 split.
// Holds: instantiate, drop_graphs, reserve_graphs, dn_dump, run / run_ / run_g_.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// Instantiate a captured graph; when the GPU is out of memory, drop every cached graph (they
// are rebuilt on demand) and retry instead of failing the request; then the pool's unused tail (VRAM taken by others), then
// the graph reserve a piece at a time: what a graph takes from it comes back through the driver when graphs are dropped.
// False: still no memory (the caller runs the step without a graph where it can).
// (an OOM clear stays per rank: a graph's content is a function of its key, the exchange set included, so a rank that
// re-captures builds the same graph; review rounds 3 R1 / 4 S5)
bool Worker::instantiate(cudaGraphExec_t* ge, cudaGraph_t g) {
    QeWdSlow slow;  // (the peers wait for this rank's launch: a slow rank, not a dead one)
    cudaError_t err = cudaGraphInstantiate(ge, g, 0);
    if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        drop_graphs();
        fprintf(stderr, "GPU%d: out of memory instantiating a CUDA graph; graph caches cleared\n", device);
        err = cudaGraphInstantiate(ge, g, 0);
        if (err == cudaErrorMemoryAllocation && g_pool_emergency) {  // then the pool's unused tail (VRAM taken by others)
            cudaGetLastError();
            if (g_pool_emergency(this, (size_t)256 << 20)) err = cudaGraphInstantiate(ge, g, 0);
        }
        while (err == cudaErrorMemoryAllocation && !graph_reserve_.empty()) {
            cudaGetLastError();
            cudaFree(graph_reserve_.back());
            graph_reserve_.pop_back();
            err = cudaGraphInstantiate(ge, g, 0);
            if (err == cudaSuccess || graph_reserve_.empty())
                fprintf(stderr, "GPU%d: graph reserve used, %zu MB left\n", device, graph_reserve_.size() * kGraphReservePiece >> 20);
        }
        if (err == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
    }
    CUDA_CHECK(err);
    return true;
}

// the cached graphs go. A step queued ahead may be running one: synchronized first (destroying an exec in flight is undefined),
// unless a capture is open on the stream (it cannot be synchronized then). Only under memory pressure
void Worker::drop_graphs() {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) cudaStreamSynchronize(stream);
    cudaGetLastError();
    graphs_.clear();
    spec_graphs_.clear();
    batch_graphs_.clear();
}

// a little VRAM kept for graphs: with nothing else left a graph can still be built (the conditional lookup chain and the batched
// step cannot run without one). Off with QE_GRAPH_RESERVE_MB=0
void Worker::reserve_graphs(size_t bytes) {
    for (size_t n = 0; n < bytes; n += kGraphReservePiece) {
        void* p = nullptr;
        if (cudaMalloc(&p, kGraphReservePiece) != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "GPU%d: graph reserve %zu of %zu MB (no more VRAM free)\n", device, n >> 20, bytes >> 20);
            return;
        }
        graph_reserve_.push_back(p);
    }
}

// debug (QE_DN_DUMP=1): delta-net state slots of the current slot before /
// after a small plain pass, as checksums
void Worker::dn_dump(const char* tag, int m) {
    snap_join();  // [q27-snapasync]
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int cur = 0, pn[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(&cur, dn_cur_, 4, cudaMemcpyDeviceToHost));
    if (dn_pn_) CUDA_CHECK(cudaMemcpy(pn, dn_pn_, 8, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> h(dn_slot_floats_);
    unsigned long long cs[2] = {0, 0};
    for (auto& L : layers_) {
        if (L.full) continue;
        for (int k = 0; k < 2; k++) {
            CUDA_CHECK(cudaMemcpy(h.data(), L.dn.S + (size_t)k * dn_slot_floats_, dn_slot_floats_ * 4, cudaMemcpyDeviceToHost));
            for (uint32_t x : h) cs[k] = cs[k] * 1000003ull + x;
        }
    }
    int pos = 0;
    CUDA_CHECK(cudaMemcpy(&pos, pos_, 4, cudaMemcpyDeviceToHost));
    fprintf(stderr, "dn_dump r%d %s slot %d m %d pos %d cur %d pn %d/%d S0 %016llx S1 %016llx\n", rank, tag, cur_slot_,
            m, pos, cur, pn[0], pn[1], cs[0], cs[1]);
}

void Worker::run(int m, bool logits) {
    static const bool dump = env_int("QE_DN_DUMP", 0);
    if (dump && rank == 0) dn_dump("before", m);
    run_(m, logits);
    if (dump && rank == 0) dn_dump("after", m);
}

void Worker::run_(int m, bool logits) {
    // [q27-snapasync] a one-row step stores the state into S[cur ^ 1] only: it may run beside a snapshot copy of this slot
    const bool sg = snap_grace_begin(m == 1);
    run_g_(m, logits);
    snap_grace_end(sg);
}

void Worker::run_g_(int m, bool logits) {
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    if (debug_hidden) return forward(m, logits);
    // in_pf_ in the key (review round 3 R1): a prefill tail and a k = 0 decode step of the same row count capture
    // different exchange sets, so a graph's content is a function of its key alone
    auto key = std::make_tuple(m | (in_pf_ ? 1 << 30 : 0), logits, mode(), cur_slot_);
    cudaGraphExec_t ge = graphs_.get(key);
    if (!ge && graph_cool_ > 0) {  // (after a graph found no memory: no capture for a while)
        graph_cool_--;
        return forward(m, logits);
    }
    if (!ge) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        forward(m, logits);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        static const bool test_oom = env_int("QE_TEST_GRAPH_OOM", 0);  // test: this path on rank 0 as if no graph could be built
        const bool ok = !(test_oom && rank == 0) && instantiate(&ge, g);
        CUDA_CHECK(cudaGraphDestroy(g));
        if (!ok) {  // no memory for a graph, even with everything else dropped: this step without one (same kernels, slower)
            static std::atomic<int> nlog{0};
            if (nlog++ == 0) fprintf(stderr, "GPU%d: no VRAM for a CUDA graph: steps run without one for now\n", device);
            graph_cool_ = kGraphCoolSteps;
            forward(m, logits);
            return;
        }
        graphs_.put(key, ge);
    }
    CUDA_CHECK(cudaGraphLaunch(ge, stream));
}

