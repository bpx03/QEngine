#pragma once
// [win] POSIX <unistd.h> subset for the Windows build (see qe_win_compat.h)
#include "qe_win_compat.h"
#include <io.h>
#include <process.h>
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif
#ifdef __cplusplus
extern "C" {
#endif
long readlink(const char* path, char* buf, size_t n);
int getpagesize(void);
#ifdef __cplusplus
}
#endif
