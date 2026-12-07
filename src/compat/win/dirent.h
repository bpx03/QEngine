#pragma once
// [win] opendir / readdir / closedir over FindFirstFile (qe_posix_win.cpp)
#include "qe_win_compat.h"
#define DT_UNKNOWN 0
#define DT_DIR 4
#define DT_REG 8
#define DT_LNK 10
struct dirent { unsigned char d_type; char d_name[260]; };
typedef struct QeDir DIR;
#ifdef __cplusplus
extern "C" {
#endif
DIR* opendir(const char* path);
struct dirent* readdir(DIR* d);
int closedir(DIR* d);
#ifdef __cplusplus
}
#endif
