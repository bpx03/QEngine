#pragma once
// [win] dlopen / dlsym / dlerror / dladdr over LoadLibrary / GetProcAddress (qe_posix_win.cpp)
#include "qe_win_compat.h"
#define RTLD_LAZY 1
#define RTLD_NOW 2
#define RTLD_LOCAL 0
#define RTLD_GLOBAL 0x100
#define RTLD_NOLOAD 4
#define RTLD_DEFAULT ((void*)0)
typedef struct { const char* dli_fname; void* dli_fbase; const char* dli_sname; void* dli_saddr; } Dl_info;
#ifdef __cplusplus
extern "C" {
#endif
void* dlopen(const char* name, int flags);
void* dlsym(void* h, const char* sym);
int dlclose(void* h);
char* dlerror(void);
int dladdr(const void* addr, Dl_info* info);
#ifdef __cplusplus
}
#endif
