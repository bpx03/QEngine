// Rows from card to card through pinned host memory, in pieces: the copy engine of the source fills one while that of the target empties the one before (as the host-staged copies of the other engines,
// QE_HOST_CE). A piece of two TUs, inside namespace m5: engine.cu (Prefill::staged) and exchange_comm.cu, which times it at the start against P2P. One code, so what is measured is what runs: raise
// LINKS_FORM (exchange_rule.h) with every change here. CU(): the error check of the TU that includes it.
constexpr unsigned long long HPIECE = 2u << 20;
constexpr int HSLOTS = 4;
struct Hop { cudaStream_t s = nullptr; char* buf = nullptr; cudaEvent_t go = nullptr, in[HSLOTS] = {}, out[HSLOTS] = {}; unsigned long long n = 0; };   // from one card to one stream of another
// src, dst: make the card of the source, of the target current; card: that of the source, near which the pieces lie
template <class Src, class Dst> void hop_open(Hop& h, int card, Src src, Dst dst) {
    h.buf = (char*)link_alloc(HPIECE * HSLOTS, card);
    auto ev = [](cudaEvent_t& v) { CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming)); };
    dst(), ev(h.go);
    for (cudaEvent_t& v : h.out) ev(v);
    src();
    for (cudaEvent_t& v : h.in) ev(v);
    CU(cudaStreamCreate(&h.s));
}
inline void hop_close(Hop& h) {                              // idle
    if (h.s) cudaStreamDestroy(h.s);
    if (h.go) cudaEventDestroy(h.go);
    for (cudaEvent_t v : h.in) if (v) cudaEventDestroy(v);
    for (cudaEvent_t v : h.out) if (v) cudaEventDestroy(v);
    if (h.buf) link_free(h.buf);
    h = Hop{};
}
// n rows of `width` bytes, `pitch` apart, side by side to d. They are read after everything that is on `s` now, and s goes on behind the last piece: the order of events that the callers rely on is that of
// one copy on s. out(to, from, width, pitch, rows): a piece into host memory, on h.s; in(to, from, bytes): out of it, on s
template <class Src, class Dst, class Out, class In>
void hop_copy(Hop& h, cudaStream_t s, char* d, const char* p, unsigned long long width, unsigned long long pitch, unsigned long long n, Src src, Dst dst, Out out, In in) {
    typedef unsigned long long u;
    dst();
    CU(cudaEventRecord(h.go, s));
    bool first = true;
    auto piece = [&](const char* q, u w, u m) {
        const int i = (int)(h.n % HSLOTS);
        char* b = h.buf + i * HPIECE;
        src();
        if (first) { CU(cudaStreamWaitEvent(h.s, h.go, 0)); first = false; }
        if (h.n >= HSLOTS) CU(cudaStreamWaitEvent(h.s, h.out[i], 0));
        out(b, q, w, m > 1 ? pitch : w, m);
        CU(cudaEventRecord(h.in[i], h.s));
        dst();
        CU(cudaStreamWaitEvent(s, h.in[i], 0));
        in(d, b, w * m);
        CU(cudaEventRecord(h.out[i], s));
        d += w * m, h.n++;
    };
    if (n == 1) { for (u a = 0; a < width; a += HPIECE) piece(p + a, width - a < HPIECE ? width - a : HPIECE, 1); return; }
    const u per = HPIECE / width;
    for (u a = 0; a < n; a += per) piece(p + a * pitch, width, n - a < per ? n - a : per);
}
