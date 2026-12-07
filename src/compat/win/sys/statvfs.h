#pragma once
// [win] statvfs() over GetDiskFreeSpaceEx (qe_posix_win.cpp)
#include "../qe_win_compat.h"
struct statvfs { unsigned long f_bsize, f_frsize; unsigned long long f_blocks, f_bfree, f_bavail, f_files, f_ffree, f_favail; unsigned long f_fsid, f_flag, f_namemax; };
#ifdef __cplusplus
extern "C" {
#endif
int statvfs(const char* path, struct statvfs* st);
#ifdef __cplusplus
}
#endif
