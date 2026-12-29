#pragma once
// [win] Force-included first in every host and CUDA translation unit of the Windows build (CMakeLists.txt, if(WIN32):
// /FI for cl, -Xcompiler=/FI for nvcc's host pass). Together with the POSIX header shims in this directory
// (unistd.h, sys/mman.h, dlfcn.h, ...) it gives the Qwen4 engine sources the small part of POSIX they use, mapped to
// Win32 (implementation: qe_posix_win.cpp). Nothing here is seen by the Linux build.
#ifdef _WIN32
#ifndef QE_WIN_COMPAT_H
#define QE_WIN_COMPAT_H

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_DEPRECATE
#define _CRT_NONSTDC_NO_DEPRECATE
#endif
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

// 64-bit off_t (MSVC: long, 32 bits): the model files are up to 21 GB
#ifndef _OFF_T_DEFINED
#define _OFF_T_DEFINED
typedef long _off_t;
typedef long long off_t;
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <malloc.h>
#include <errno.h>
#include <io.h>
#include <fcntl.h>
#include <direct.h>
#include <process.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>

#ifdef __cplusplus
#include <atomic>
#include <type_traits>
#include <fstream>  // (before the open() macro below: basic_filebuf::open and the streams keep their names)
#include <filesystem>  // (before the rename() macro below: std::filesystem::rename has more overloads; Mistral 5 uses it)
#endif

typedef long long ssize_t;
typedef int pid_t;
typedef unsigned int uid_t;
typedef unsigned int gid_t;
typedef int mode_t_qe;

// ---- GCC syntax and builtins
#ifndef __attribute__
#define __attribute__(x)
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#if !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define __builtin_ia32_pause() _mm_pause()
#define __builtin_ctz(x) ((int)_tzcnt_u32(x))
#define __builtin_popcount(x) ((int)__popcnt(x))
#else  // (the device pass parses host functions too)
#define __builtin_ia32_pause() ((void)0)
#endif
#define __builtin_expect(x, y) (x)
#ifdef __cplusplus
#define __sync_synchronize() std::atomic_thread_fence(std::memory_order_seq_cst)
#ifndef __ATOMIC_RELAXED
#define __ATOMIC_RELAXED 0
#define __ATOMIC_CONSUME 1
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#define __ATOMIC_ACQ_REL 4
#define __ATOMIC_SEQ_CST 5
#endif
template <class T> inline std::remove_cv_t<T> qe_atomic_load_n(T* p, int) {
    return std::atomic_ref<std::remove_cv_t<T>>(*const_cast<std::remove_cv_t<T>*>(p)).load();
}
template <class T, class U> inline std::remove_cv_t<T> qe_atomic_add_fetch(T* p, U v, int) {
    using V = std::remove_cv_t<T>;
    return std::atomic_ref<V>(*const_cast<V*>(p)).fetch_add((V)v) + (V)v;
}
#define __atomic_load_n(p, o) qe_atomic_load_n(p, o)
#define __atomic_add_fetch(p, v, o) qe_atomic_add_fetch(p, v, o)
#endif

// ---- files: binary mode always (the CRT default is text mode); O_DIRECT has no CRT flag (ignored)
#undef O_RDONLY
#undef O_WRONLY
#undef O_RDWR
#define O_RDONLY (_O_RDONLY | _O_BINARY)
#define O_WRONLY (_O_WRONLY | _O_BINARY)
#define O_RDWR (_O_RDWR | _O_BINARY)
#define O_DIRECT 0
#define O_CLOEXEC _O_NOINHERIT
#define O_NOFOLLOW 0
#define O_NONBLOCK 0
#define O_DSYNC 0
#define O_DIRECTORY 0  // (open() of a directory fails on Windows: the 27B's fsync of the checkpoint folder is skipped)
#ifndef F_OK
#define F_OK 0
#define W_OK 2
#define R_OK 4
#define X_OK 0
#endif
// struct stat / stat() / fstat() with 64-bit sizes (after <sys/stat.h>: its inline stat() keeps its own name)
#define stat _stat64
#define fstat _fstat64
#define lstat _stat64
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#define S_ISLNK(m) 0
#endif
#define mkdir(p, m) _mkdir(p)

// ---- signals: the UCRT has signal() for SIGINT/ILL/FPE/SEGV/TERM/ABRT only; the engine's sigaction() crash handlers
// (native backtraces) are not installed on Windows: a no-op that reports success
#include <signal.h>
#undef NSIG  // (a name of the Mistral 5 engine; no engine uses the CRT's)
#define SIGKILL 9
#define SIGBUS 7
#define SIGPIPE 13
#define SIGXFSZ 25
#define SIGUSR1 10
#define SIGUSR2 12
#define SA_SIGINFO 4
#define SA_ONSTACK 0x08000000
#define SA_RESTART 0x10000000
#define SA_RESETHAND 0x80000000
typedef struct { unsigned long long bits; } sigset_t;
typedef struct { int si_signo, si_code; void* si_addr; } siginfo_t;
struct sigaction {
    void (*sa_handler)(int);
    void (*sa_sigaction)(int, siginfo_t*, void*);
    sigset_t sa_mask;
    int sa_flags;
};
static inline int sigemptyset(sigset_t* s) { s->bits = 0; return 0; }
static inline int sigaddset(sigset_t* s, int n) { s->bits |= 1ull << n; return 0; }
static inline int sigaction(int, const struct sigaction*, struct sigaction* old) {
    if (old) memset(old, 0, sizeof *old);
    return 0;
}
// pthread_sigmask: only the fatal handler (gpu_diag.h, never installed here) calls it: a no-op
#define SIG_BLOCK 0
#define SIG_UNBLOCK 1
#define SIG_SETMASK 2
static inline int pthread_sigmask(int, const sigset_t*, sigset_t* old) {
    if (old) old->bits = 0;
    return 0;
}

// fcntl: only the memfd seals of the replica n-gram table use it (no memfd on Windows: that path is never taken)
#define F_GET_SEALS 1034
#define F_ADD_SEALS 1033
#define F_SEAL_SEAL 1
#define F_SEAL_SHRINK 2
#define F_SEAL_GROW 4
#define F_SEAL_WRITE 8
static inline int fcntl(int, int, ...) { errno = ENOSYS; return -1; }

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef PIPE_BUF
#define PIPE_BUF 4096
#endif
#define AT_FDCWD (-100)
#define AT_EMPTY_PATH 0x1000
#ifndef CLOCK_MONOTONIC
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
#define CLOCK_BOOTTIME 7
typedef int clockid_t;
#endif
#ifdef __cplusplus
extern "C" {
#endif
ssize_t getline(char** line, size_t* cap, FILE* f);
int mkstemp(char* tmpl);
int fchmod(int fd, int mode);
unsigned int geteuid(void);
int faccessat(int dirfd, const char* path, int mode, int flags);
int utimensat(int dirfd, const char* path, const struct timespec* times, int flags);
int pipe2(int fds[2], int flags);
int clock_gettime(clockid_t id, struct timespec* ts);
int kill(pid_t pid, int sig);
int pause(void);
unsigned long long qe_win_meminfo_kb(const char* key);  // /proc/meminfo keys from GlobalMemoryStatusEx / GetPerformanceInfo
ssize_t pread(int fd, void* buf, size_t n, off_t off);
ssize_t pwrite(int fd, const void* buf, size_t n, off_t off);
int posix_memalign(void** p, size_t align, size_t n);
void qe_free(void* p);  // free() of the Windows build: also gives back posix_memalign blocks
int posix_fadvise(int fd, off_t off, off_t len, int advice);
int posix_fallocate(int fd, off_t off, off_t len);
int ftruncate_qe(int fd, off_t len);
int fsync(int fd);
int fdatasync(int fd);
char* realpath(const char* path, char* resolved);
int setenv(const char* name, const char* value, int overwrite);
int unsetenv(const char* name);
long sysconf(int name);
unsigned int sleep(unsigned int s);
int usleep(unsigned long long us);
int nanosleep(const struct timespec* req, struct timespec* rem);
int gettid_qe(void);
int malloc_trim(size_t pad);
int qe_rename(const char* from, const char* to);  // POSIX rename: replaces an existing target, also one held open
int qe_unlink(const char* path);  // POSIX unlink: the name goes at once (a handle without delete sharing: deferred)
// open() / fopen() with FILE_SHARE_DELETE (CreateFileA + _open_osfhandle): an open reader no longer blocks the rename
// or unlink of its file (ws3_review #1); flags / modes it does not know go to the CRT as before
int qe_open(const char* path, int flags, ...);
FILE* qe_fopen(const char* path, const char* mode);
int qe_win_is_link_file(const char* path);  // a reparse point (symlink, WSL link): the safetensors scan skips it
// [win-pin-cap] DXGI non-local (system memory) budget of the adapter with this LUID (cudaDeviceProp::luid), bytes; 0 unknown
double qe_win_gpu_sysmem_budget(const char luid[8]);
// [win-reg-diag] one line: the process's working set and its min / max quota, commit (private bytes), the system's
// commit and available memory, GetLastError (for a failed host registration)
void qe_win_mem_diag(char* buf, size_t n);
// [glimmer-commit] commit that is left, bytes: the system's (RAM + pagefile, GlobalMemoryStatusEx), with what a system-managed pagefile can still
// grow by (qe_win_commit.h; *grows, may be null), and, when the process runs in a job with a per-process commit limit, that limit less the
// process's private bytes. WDDM charges every byte of card memory to it. Not read: a limit for all processes of a job together
// (JOB_OBJECT_LIMIT_JOB_MEMORY, Windows containers): there nothing is cut, and a start that is too large fails
unsigned long long qe_win_commit_free(unsigned long long* grows);
// [vram-others] free memory of the card with this PCI bus id ("0000:81:00.0", cudaDeviceGetPCIBusId) as NVML sees it: what all programs left, the desktop's
// too. Under WDDM cudaMemGetInfo counts against this process's budget and misses them. -1: no NVML (nvml.dll of the driver), or it failed
long long qe_win_vram_free(const char* pci_bus_id);
#ifdef __cplusplus
}
#endif
#define ftruncate ftruncate_qe
#define gettid gettid_qe
// (function-like, after <stdio.h> / <io.h> / <filesystem>: their declarations stay)
#define rename(a, b) qe_rename(a, b)
#define unlink(p) qe_unlink(p)
// (variadic: open(path, flags) and open(path, flags, mode); a member named open() (SafeTensors) is renamed consistently
// in every translation unit, the standard streams were declared above)
#define open(...) qe_open(__VA_ARGS__)
#define fopen(...) qe_fopen(__VA_ARGS__)
#ifdef __cplusplus
namespace std { using ::qe_fopen; }
#endif
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#define _SC_PAGESIZE 30
#define _SC_PAGE_SIZE _SC_PAGESIZE
#define _SC_NPROCESSORS_ONLN 84
#define _SC_PHYS_PAGES 85
#define _SC_CLK_TCK 2
// every free() goes through qe_free (posix_memalign blocks are not CRT heap blocks); variadic: a member named free()
// (host_slabs, the archive pool) is renamed consistently in every translation unit
#define free(...) qe_free(__VA_ARGS__)
#ifdef __cplusplus
namespace std { using ::qe_free; }
#endif

#endif  // QE_WIN_COMPAT_H
#endif  // _WIN32
