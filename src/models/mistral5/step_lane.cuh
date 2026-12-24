// The lane of a step (moe_placer.cuh, M5_LANE_STEP), the host's call into a step that stands: the card's own activations for the processor. Piece of engine.cu, behind step_launch.cuh.
// A use whose w1 sums have a tanh input from 0.6 on cannot be finished by a processor bit for bit (the card's tanhf leaves its polynomial there). No kernel of its own can help: beside a
// launch whose blocks all wait, a new kernel finds no SM (tried 12-23 with the card's one-row jobs on the placer's stream: right in a block with attention, a trap after 4 s in a block
// with a GDP mixer row 41). So the one block that is sure to be on the card answers: while the sum of the ten of a layer waits for the second ready word, its first
// thread computes act2 of the floats the host asks for (kernels/moe.cuh, moe_tab.cuh XTN).
// The word that says "answered" is ONE for all layers, and a request's number is the step's tag and a count from 1 in its layer: two layers of one step ask with the same number. So the
// host clears that word in front of every request; without that the second layer's wait ended at once on the first one's answer and took its activations (found 12-23 as one text of four
// that changed from run to run on the server, more often with few homes kept: row 57).
#ifdef M5_XTAB_ON
void Engine::Impl::lane_act(int layer, unsigned tag, const float* s, float* a, int n, cudaStream_t st) {
    MCHECK(xtin && xtout && n >= 0, "lane_act: not set up");
    if (layer != xtlayer || tag != xttag) xtlayer = layer, xttag = tag, xtreq = 0;   // the requests of one wait are numbered from 1
    volatile unsigned* done = (volatile unsigned*)(xtout + XTN);
    for (int at = 0; at < n; at += XTN) {
        const int m = std::min(n - at, (int)XTN);
        MCHECK(xtreq < 255, "lane_act: more than 255 requests in one layer of a step");
        const unsigned w[2] = {tag << 8 | ++xtreq, (unsigned)m};
        *done = 0u;                                       // (nobody else writes it now: the sums of the layers before have passed their waits)
        CU(cudaMemcpyAsync(xtin, s + at, (size_t)m * 4, cudaMemcpyHostToDevice, st));   // (pageable: copied when the call returns; the request's words behind the values on the same stream)
        CU(cudaMemcpyAsync(xw + XW * layer + 11, &w[1], 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(xw + XW * layer + 10, &w[0], 4, cudaMemcpyHostToDevice, st));
        const double t0 = now_s();
        while (*done != w[0]) {
            _mm_pause();
            MCHECK(now_s() - t0 < 2. || *done == w[0], "the lane of a step: layer %d did not answer a request for %d activations (its sum of the ten does not stand at the wait)", layer, m);
        }
        memcpy(a + at, xtout, (size_t)m * 4);
    }
}
#else
void Engine::Impl::lane_act(int, unsigned, const float*, float*, int, cudaStream_t) {}
#endif
