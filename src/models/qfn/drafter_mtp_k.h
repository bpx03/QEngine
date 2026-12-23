#pragma once
// The MTP draft count of a request (single and batched steps start from it).
//
// A request asks for k (the server's --mtp-k, whose default comes from the model profile; the library caller's own
// argument otherwise). FLASH_MTP_K caps it, and a verify step holds at most MAXP rows: MAXP - 1 drafts. So FLASH_MTP_K
// is a CAP, not the count: with the server's Flash-Next profile asking 3, FLASH_MTP_K=5 still gives 3 and
// FLASH_MTP_K=2 gives 2. With FLASH_MTP_CONF=1 (Flash-Next's default) a count of at least FLASH_MTP_CONF_KMIN is only
// the first step's: the draft head's confidence picks the next ones.
// The CLI's --k is its own channel: flash_run passes it straight to the step and never reads FLASH_MTP_K.
//
// A host-only header of its own, as exchange_pp_plan.h is, so tests/mtp_k_unit.cpp can read the law with no CUDA.
namespace flash {
constexpr int mtp_k_eff(int requested, int cap) {
    const int m = cap < 0 ? 0 : cap;              // a cap below zero drafts nothing (it is not a request)
    const int r = requested < 0 ? 0 : requested;  // nor is a negative request
    return r < m ? r : m;
}
}  // namespace flash
