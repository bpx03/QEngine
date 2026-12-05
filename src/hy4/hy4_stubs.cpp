// Hy4's definitions for the two common.h primitives that kernels/gemv.cu needs and that
// only kernels/watchdog.cu otherwise provides.
//
// Why this file exists. Hy4 is a standalone build.sh engine, like dsv4 and gptoss, and neither
// of those links kernels/watchdog.cu -- dsv4 supplies qe_fatal_cuda itself (src/dsv4/dsv4_sample.cu,
// inherited by src/hy4/hy4_sample.cu) and gptoss supplies qe_set_exit_hook itself
// (src/gptoss/capi_srv.cpp). Hy4 is the first standalone engine that links the GEMV kernels,
// because the Q8 repack it needs (glu_interleave_rows, repack_q8) lives in gemv.cu. gemv.cu's
// CHECK macro reaches for qe_fatal_check and qe_wd_register, which exist only in watchdog.cu.
//
// Linking watchdog.cu instead was the alternative, and it is the wrong one today: watchdog is
// opt-in. Its device symbols arrive through qe_wd_register and its poller through
// qe_wd_init(rank, device), and src/hy4 calls neither -- so a linked watchdog would report a
// fatal error with no registered devices, which reads as working and is not. Adopting it means
// wiring qe_wd_init into the Hy4 engine, which is its own change, not a build fix.
//
// Deliberately not weak symbols either: __attribute__((weak)) appears nowhere in src/, so this
// keeps the fork's existing convention instead of introducing a mechanism the codebase has
// never used.
//
// The signatures are declared here rather than pulled from kernels/watchdog.cuh so this builds
// as a plain $CXX translation unit with no CUDA headers. That is safe only because the linker
// matches on the mangled name, and these declarations reproduce it exactly: qe_fatal_check() is
// _Z14qe_fatal_checkv and qe_wd_register(void(*)(QeWdDev const&)) is
// _Z14qe_wd_registerPFvRK7QeWdDevE, the two names gemv.o asks for. Both are confirmed against the
// built objects in the nm step under the first build below; a drift there is a link error naming
// the symbol, not a silent mismatch.
//
// If Hy4 ever calls qe_wd_init() and registers its devices -- that is, if it adopts the real
// watchdog -- this file must be deleted rather than kept alongside it, or the two definitions
// collide in one link.
#include <cstdio>
#include <cstdlib>

struct QeWdDev;  // incomplete on purpose: only used by reference in the callback's signature

// A fatal engine check with no CUDA error behind it. watchdog.cu's version records a reason and
// ends the process through the server's exit hook; with no watchdog linked there is no hook and
// no device state to report, so this mirrors src/hy4/hy4_sample.cu's qe_fatal_cuda: say where it
// came from, then exit in a way the server's caller notices.
[[noreturn]] void qe_fatal_check() {
    fprintf(stderr, "qhy4: engine check failed (no watchdog linked: the standalone hy4 build does "
                    "not use kernels/watchdog.cu)\n");
    fflush(stderr);
    abort();
}

// Each translation unit with device waits registers its symbols here so a collective timeout can
// name the stuck GPU. With no watchdog there is no poller and nothing reads what is registered,
// so accepting and ignoring the registration is the honest behaviour -- it keeps the promise the
// declaration makes without pretending to a report nobody will print. Registering after the fact
// would also be wrong, so this does not store the pointer.
void qe_wd_register(void (*)(const QeWdDev&)) {}
