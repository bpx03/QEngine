// Captured graphs of steps and passes. Piece of engine_base.cuh.
// Captured graphs. An entry appears when its graph is made: an empty one would be launched by the next step of that shape, and that ends the process. The cards capture side by side, so one can fail
// alone: a graph counts when every card has it, and the next step makes the missing ones
static int graph_fault = -1;                               // test only (--fault graph): the next graph of this card cannot be made
static bool made(const std::vector<Card>& v, const std::array<int, 3>& key) { for (const Card& k : v) if (!k.graph.count(key)) return false; return true; }
template <class F> static void make_graph(Card& k, const std::array<int, 3>& key, const F& launches) {
    if (k.graph.count(key)) return;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t x = nullptr;
    k.use();
    CU(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
    try { launches(); } catch (...) { if (cudaStreamEndCapture(k.s, &g) == cudaSuccess && g) cudaGraphDestroy(g); throw; }
    CU(cudaStreamEndCapture(k.s, &g));
    cudaError_t e = cudaGraphInstantiate(&x, g, 0);
    if (graph_fault == k.r) { graph_fault = -1; if (!e) cudaGraphExecDestroy(x); e = cudaErrorMemoryAllocation; }
    cudaGraphDestroy(g);
    MCHECK(e == cudaSuccess, "card %d: cannot make the graph of a step: %s", k.r, cudaGetErrorString(e));
    k.graph.emplace(key, x);
}
