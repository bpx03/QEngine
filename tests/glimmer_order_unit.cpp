// The checker of launch orders (src/models/glimmer/exchange_order.h). No GPU:
//   g++ -std=c++20 -O1 -o /tmp/go tests/glimmer_order_unit.cpp && /tmp/go
#include "../src/models/glimmer/exchange_order.h"

using namespace gl;
static int failed = 0;
static void res(const char* what, bool ok) { printf("%-90s %s\n", what, ok ? "OK" : "FAILED"), failed += !ok; }

int main() {
    static char m[1 << 22];                                  // the checker never touches it
    const int a = 0, b = 0, c = 0;
    const void *A = &a, *B = &b, *C = &c, *e = &m[0], *f = &m[1];
    auto rows = [&](size_t at, size_t bytes, size_t stride, int n, bool w) { return Order::Use{m + at, bytes, w, stride, n}; };
    printf("(lines that begin with ORDER belong to the cases that must be found)\n");
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.launch(A, "r", {{m, 100, false}}); res("one stream is in order", !o.bad()); }
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.launch(B, "r", {{m + 99, 100, false}}); res("a read on another stream without a wait is found", o.bad() == 1); }
    { Order o; o.launch(A, "r", {{m, 100, false}}), o.launch(B, "w", {{m, 100, true}}); res("a write over what another stream still reads is found", o.bad() == 1); }
    { Order o; o.launch(A, "r", {{m, 100, false}}), o.launch(B, "r", {{m, 100, false}}); res("two reads need no order", !o.bad()); }
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.record(e, A), o.wait(B, e), o.launch(B, "r", {{m, 100, false}}); res("with an event between them they are in order", !o.bad()); }
    { Order o; o.record(e, A), o.launch(A, "w", {{m, 100, true}}), o.wait(B, e), o.launch(B, "r", {{m, 100, false}}); res("an event recorded too early is found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.record(e, A), o.wait(B, e), o.record(f, B), o.wait(C, f), o.launch(C, "w", {{m, 9, true}}); res("the order goes on from stream to stream", !o.bad()); }
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.record(e, A), o.wait(B, e), o.launch(A, "w", {{m, 100, true}}), o.launch(B, "r", {{m, 100, false}}); res("a second write behind the event is found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "w", {rows(64, 64, 256, 50, true)}); res("columns next to each other do not meet", !o.bad()); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "w", {rows(63, 64, 256, 50, true)}); res("columns that share a byte are found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "r", {rows(230, 40, 256, 50, false)}); res("columns that reach into the next row are found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "r", {{m + 256 * 7 + 64, 192, false}}); res("a gap between two rows is free", !o.bad()); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "r", {rows(100, 10, 512, 3, false)}); res("another stride, in the gaps: free", !o.bad()); }
    { Order o; o.launch(A, "w", {rows(0, 64, 256, 50, true)}), o.launch(B, "r", {rows(100, 200, 512, 3, false)}); res("another stride, into the rows: found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {{m + (1 << 20) - 50, 100, true}}), o.launch(B, "r", {{m + (1 << 20) + 10, 10, false}}); res("across the checker's own 1 MB cells: found", o.bad() == 1); }
    { Order o; o.launch(A, "w", {{m, 100, true}}), o.joined(A), o.launch(B, "r", {{m, 100, false}}), o.launch(C, "r", {{m, 100, false}}); res("the host has waited: in order, also for streams seen for the first time", !o.bad()); }
    printf(failed ? "%d cases FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
