// CPU-only unit test of the MTP draft-count law (src/models/qfn/drafter_mtp_k.h): what a step actually drafts when a
// request asks for k and FLASH_MTP_K caps it. The law is the one the C API applies at qe_start
// (src/models/qfn/capi_prefill.inc: e->k = flash::mtp_k_eff(k, min(e->kmax, MAXP - 1))); FLASH_MTP_K is a CAP, not
// the count, so a server whose model profile asks 3 drafts a step runs 3 at FLASH_MTP_K=5 -- the case that motivated
// the header.
//   g++ -std=c++20 -O2 -Isrc tests/mtp_k_unit.cpp -o /tmp/mtp_k_unit && /tmp/mtp_k_unit [--table]
#include "models/qfn/drafter_mtp_k.h"

#include <cstdio>
#include <cstring>

static int fails = 0, checks = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        checks++;                                                                         \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static void table() {
    // the server's profile asks its own k; FLASH_MTP_K is read at engine create
    const int profiles[] = {0, 1, 2, 3, 5, 8};   // the k a request asks for
    const int caps[] = {1, 2, 3, 5, 8, 16};      // FLASH_MTP_K (16 = MAXP - 1)
    printf("request \\ cap |");
    for (int c : caps) printf("%4d", c);
    printf("\n-------------+");
    for (size_t i = 0; i < sizeof caps / sizeof caps[0]; i++) printf("----");
    printf("\n");
    for (int r : profiles) {
        printf("%13d|", r);
        for (int c : caps) printf("%4d", flash::mtp_k_eff(r, c));
        printf("\n");
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--table")) table();

    // the shipped defaults: the Flash-Next profile asks 3, FLASH_MTP_K defaults to 3
    EXPECT(flash::mtp_k_eff(3, 3) == 3);
    // the case that motivated the header: FLASH_MTP_K above the request does nothing
    EXPECT(flash::mtp_k_eff(3, 5) == 3);
    EXPECT(flash::mtp_k_eff(3, 8) == 3);
    // the cap binding: it lowers the request
    EXPECT(flash::mtp_k_eff(5, 3) == 3);
    EXPECT(flash::mtp_k_eff(8, 5) == 5);
    // a request below the cap passes through
    EXPECT(flash::mtp_k_eff(2, 5) == 2);
    EXPECT(flash::mtp_k_eff(1, 16) == 1);
    // MTP off (the request itself): 0 drafts either way
    EXPECT(flash::mtp_k_eff(0, 5) == 0);
    EXPECT(flash::mtp_k_eff(0, 0) == 0);
    // neither input is a request when negative: nothing is drafted
    EXPECT(flash::mtp_k_eff(-1, 5) == 0);
    EXPECT(flash::mtp_k_eff(5, -1) == 0);
    EXPECT(flash::mtp_k_eff(-3, -3) == 0);
    // the verify-width clamp the caller applies (MAXP - 1 = 16) is a cap like any other
    EXPECT(flash::mtp_k_eff(20, 16) == 16);
    EXPECT(flash::mtp_k_eff(16, 16) == 16);
    // equal inputs are the identity (the property the default boot relies on)
    for (int k = 0; k <= 16; k++) EXPECT(flash::mtp_k_eff(k, k) == k);

    if (fails) { fprintf(stderr, "mtp_k_unit: %d failure(s)\n", fails); return 1; }
    printf("mtp_k_unit: ok (%d of %d checks)\n", checks, checks);
    return 0;
}
