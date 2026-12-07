#pragma once
// [win] no glibc backtrace: empty
#include "qe_win_compat.h"
static inline int backtrace(void**, int) { return 0; }
static inline void backtrace_symbols_fd(void* const*, int, int) {}
