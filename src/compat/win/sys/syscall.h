#pragma once
// [win] no Linux syscalls: syscall() fails with ENOSYS (callers fall back: cachestat -> mincore, gettid, mbind)
#include "../qe_win_compat.h"
#define __NR_cachestat 451
#define SYS_gettid 186
#define __NR_mbind 237
#define SYS_mbind __NR_mbind
#define __NR_memfd_create 319
static inline long syscall(long, ...) { errno = ENOSYS; return -1; }
