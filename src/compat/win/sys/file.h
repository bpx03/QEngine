#pragma once
// [win] flock() over LockFileEx (qe_posix_win.cpp)
#include "../qe_win_compat.h"
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
#ifdef __cplusplus
extern "C" {
#endif
int flock(int fd, int op);
#ifdef __cplusplus
}
#endif
