#pragma once
// [win] waitpid(): no child processes are spawned on Windows (posix_spawnp fails), so it always fails
#include "../qe_win_compat.h"
#define WNOHANG 1
#define WIFEXITED(s) (((s) & 0x7f) == 0)
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
static inline pid_t waitpid(pid_t, int*, int) { errno = ECHILD; return -1; }
