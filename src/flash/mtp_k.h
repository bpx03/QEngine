#pragma once
// [qfn-mtp-k] the draft count a single-sequence MTP step runs.
//
// A request asks for k (the server's --mtp-k, whose default comes from the model profile; the library caller's own
// argument otherwise). FLASH_MTP_K caps it, and a verify step holds at most MAXP - 1 rows. So FLASH_MTP_K is a CAP,
// not the count: with the server's Flash-Next profile asking 3, FLASH_MTP_K=5 still runs 3 drafts a step and
// FLASH_MTP_K=2 runs 2. The CLI's --k is its own channel — flash_run passes it straight to the step and never reads
// FLASH_MTP_K — so "a fixed number of drafts per step" (docs/advanced.md, FLASH_MTP_CONF=0) describes the CLI, and
// on the C API the count is the request's k under this cap.
//
// A header of its own, as archive_order.h and comm_rule.h are, so tests/mtp_k_unit.cpp can read the law with no CUDA.
namespace flash {
constexpr int mtp_k_eff(int requested, int cap) {
    const int m = cap < 0 ? 0 : cap;              // a cap below zero drafts nothing (it is not a request)
    const int r = requested < 0 ? 0 : requested;  // nor is a negative request
    return r < m ? r : m;
}
}  // namespace flash
