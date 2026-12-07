// [win] Win32 implementation of the POSIX subset declared in qe_win_compat.h and the header shims of this directory.
// Only built on Windows (CMakeLists.txt, if(WIN32)).
#ifdef _WIN32
#include "qe_win_compat.h"
#undef free
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <io.h>
#include <sys/utime.h>
#include <map>
#include <mutex>
#include <string>
#include <chrono>
#include <thread>
#include <unordered_set>
#include <vector>

#include "sys/mman.h"
#include "dlfcn.h"
#include "poll.h"
#include "sys/file.h"
#include "dirent.h"
#include "sys/statvfs.h"
#include "unistd.h"

static HANDLE os_handle(int fd) { return (HANDLE)_get_osfhandle(fd); }

extern "C" {

// ---- aligned host memory: posix_memalign blocks come from _aligned_malloc, so free() must know them
static std::mutex& al_mu() { static std::mutex m; return m; }
static std::unordered_set<void*>& al_set() { static std::unordered_set<void*> s; return s; }

int posix_memalign(void** p, size_t align, size_t n) {
    if (!p || align < sizeof(void*) || (align & (align - 1))) return EINVAL;
    void* q = _aligned_malloc(n ? n : 1, align);
    if (!q) return ENOMEM;
    { std::lock_guard<std::mutex> l(al_mu()); al_set().insert(q); }
    *p = q;
    return 0;
}
void qe_free(void* p) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> l(al_mu());
        auto it = al_set().find(p);
        if (it != al_set().end()) {
            al_set().erase(it);
            _aligned_free(p);
            return;
        }
    }
    (free)(p);
}
int malloc_trim(size_t) { _heapmin(); return 0; }

// ---- positioned I/O on CRT fds
ssize_t pread(int fd, void* buf, size_t n, off_t off) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov{};
    ov.Offset = (DWORD)((unsigned long long)off & 0xffffffffull);
    ov.OffsetHigh = (DWORD)((unsigned long long)off >> 32);
    DWORD got = 0;
    const DWORD want = (DWORD)(n > (1u << 30) ? (1u << 30) : n);
    if (!ReadFile(h, buf, want, &got, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return (ssize_t)got;
}
ssize_t pwrite(int fd, const void* buf, size_t n, off_t off) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov{};
    ov.Offset = (DWORD)((unsigned long long)off & 0xffffffffull);
    ov.OffsetHigh = (DWORD)((unsigned long long)off >> 32);
    DWORD put = 0;
    const DWORD want = (DWORD)(n > (1u << 30) ? (1u << 30) : n);
    if (!WriteFile(h, buf, want, &put, &ov)) { errno = EIO; return -1; }
    return (ssize_t)put;
}
int posix_fadvise(int, off_t, off_t, int) { return 0; }  // no per-range page-cache control on Windows
int posix_fallocate(int fd, off_t off, off_t len) {
    const long long want = (long long)off + (long long)len;
    if (_filelengthi64(fd) >= want) return 0;
    return _chsize_s(fd, want) == 0 ? 0 : errno;
}
int ftruncate_qe(int fd, off_t len) { return _chsize_s(fd, len) == 0 ? 0 : -1; }
int fsync(int fd) { return FlushFileBuffers(os_handle(fd)) ? 0 : -1; }
int fdatasync(int fd) { return fsync(fd); }

char* realpath(const char* path, char* resolved) {
    char* r = _fullpath(resolved, path, resolved ? _MAX_PATH : 0);
    if (r && GetFileAttributesA(r) == INVALID_FILE_ATTRIBUTES) {
        if (!resolved) (free)(r);
        errno = ENOENT;
        return nullptr;
    }
    return r;
}
int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}
int unsetenv(const char* name) { return _putenv_s(name, "") == 0 ? 0 : -1; }
long sysconf(int name) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    switch (name) {
        case _SC_PAGESIZE: return (long)si.dwPageSize;
        case _SC_NPROCESSORS_ONLN: return (long)si.dwNumberOfProcessors;
        case _SC_PHYS_PAGES: {
            MEMORYSTATUSEX ms{sizeof ms};
            GlobalMemoryStatusEx(&ms);
            return (long)(ms.ullTotalPhys / si.dwPageSize);
        }
        case _SC_CLK_TCK: return 100;
    }
    errno = EINVAL;
    return -1;
}
int getpagesize(void) { return (int)sysconf(_SC_PAGESIZE); }
unsigned int sleep(unsigned int s) { Sleep(s * 1000u); return 0; }
int usleep(unsigned long long us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); return 0; }
int gettid_qe(void) { return (int)GetCurrentThreadId(); }
long readlink(const char*, char*, size_t) { errno = ENOSYS; return -1; }

ssize_t getline(char** line, size_t* cap, FILE* f) {
    if (!line || !cap || !f) { errno = EINVAL; return -1; }
    size_t n = 0;
    int c;
    while ((c = fgetc(f)) != EOF) {
        if (!*line || n + 2 > *cap) {
            const size_t nc = *cap ? *cap * 2 : 256;
            char* q = (char*)realloc(*line, nc);
            if (!q) { errno = ENOMEM; return -1; }
            *line = q;
            *cap = nc;
        }
        (*line)[n++] = (char)c;
        if (c == '\n') break;
    }
    if (n == 0) return -1;
    (*line)[n] = 0;
    return (ssize_t)n;
}
int mkstemp(char* tmpl) {
    if (_mktemp_s(tmpl, strlen(tmpl) + 1) != 0) return -1;
    return _open(tmpl, _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
}
int fchmod(int, int) { return 0; }
unsigned int geteuid(void) { return 0; }
int faccessat(int, const char*, int, int) { return 0; }
int utimensat(int, const char* path, const struct timespec*, int) { return path ? _utime(path, nullptr) : -1; }
int pipe2(int fds[2], int flags) { return _pipe(fds, 65536, _O_BINARY | ((flags & O_CLOEXEC) ? _O_NOINHERIT : 0)); }
int clock_gettime(clockid_t id, struct timespec* ts) {
    if (id == CLOCK_REALTIME) return timespec_get(ts, TIME_UTC) ? 0 : -1;
    static LARGE_INTEGER fq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    ts->tv_sec = (time_t)(c.QuadPart / fq.QuadPart);
    ts->tv_nsec = (long)((c.QuadPart % fq.QuadPart) * 1000000000LL / fq.QuadPart);
    return 0;
}
int kill(pid_t, int) { errno = ENOSYS; return -1; }
int pause(void) { Sleep(INFINITE); return -1; }
unsigned long long qe_win_meminfo_kb(const char* key) {
    MEMORYSTATUSEX ms{sizeof ms};
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    const std::string k = key;
    if (k == "MemTotal") return ms.ullTotalPhys >> 10;
    if (k == "MemAvailable" || k == "MemFree") return ms.ullAvailPhys >> 10;
    if (k == "Cached") {
        PERFORMANCE_INFORMATION pi{sizeof pi};
        if (!GetPerformanceInfo(&pi, sizeof pi)) return 0;
        return ((unsigned long long)pi.SystemCache * pi.PageSize) >> 10;
    }
    if (k == "SwapTotal") return ms.ullTotalPageFile > ms.ullTotalPhys ? (ms.ullTotalPageFile - ms.ullTotalPhys) >> 10 : 0;
    if (k == "SwapFree") return ms.ullAvailPageFile > ms.ullAvailPhys ? (ms.ullAvailPageFile - ms.ullAvailPhys) >> 10 : 0;
    return 0;
}

// ---- mmap: file views (MapViewOfFile) and anonymous memory (VirtualAlloc); munmap must know which one it was
struct MapRec { bool view; };
static std::mutex& map_mu() { static std::mutex m; return m; }
static std::map<char*, MapRec>& maps() { static std::map<char*, MapRec> m; return m; }

void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (len == 0) { errno = EINVAL; return MAP_FAILED; }
    if (flags & MAP_ANONYMOUS) {
        // (MAP_NORESERVE: reserve address space only would need a commit before every first touch; commit now, the
        // pages are only backed when touched)
        void* p = VirtualAlloc(addr, len, MEM_RESERVE | MEM_COMMIT, (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY);
        if (!p) { errno = ENOMEM; return MAP_FAILED; }
        std::lock_guard<std::mutex> l(map_mu());
        maps()[(char*)p] = {false};
        return p;
    }
    HANDLE fh = os_handle(fd);
    if (fh == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    const bool wr = prot & PROT_WRITE, priv = flags & MAP_PRIVATE;
    const unsigned long long end = (unsigned long long)off + len;
    // a read-only file opened by the CRT cannot back a PAGE_READWRITE mapping: copy-on-write for private writes
    const DWORD pp = wr ? (priv ? PAGE_WRITECOPY : PAGE_READWRITE) : PAGE_READONLY;
    HANDLE m = CreateFileMappingA(fh, nullptr, pp, (DWORD)(end >> 32), (DWORD)(end & 0xffffffffull), nullptr);
    if (!m) { errno = EACCES; return MAP_FAILED; }
    const DWORD acc = wr ? (priv ? FILE_MAP_COPY : FILE_MAP_WRITE) : FILE_MAP_READ;
    void* p = MapViewOfFileEx(m, acc, (DWORD)((unsigned long long)off >> 32), (DWORD)((unsigned long long)off & 0xffffffffull), len, addr);
    CloseHandle(m);  // the view keeps the mapping alive
    if (!p) { errno = ENOMEM; return MAP_FAILED; }
    std::lock_guard<std::mutex> l(map_mu());
    maps()[(char*)p] = {true};
    return p;
}
int munmap(void* addr, size_t) {
    bool view = true;
    {
        std::lock_guard<std::mutex> l(map_mu());
        auto it = maps().find((char*)addr);
        if (it == maps().end()) { errno = EINVAL; return -1; }
        view = it->second.view;
        maps().erase(it);
    }
    if (view) return UnmapViewOfFile(addr) ? 0 : -1;
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}
int madvise(void* addr, size_t len, int advice) {
    if (advice == MADV_WILLNEED || advice == MADV_POPULATE_READ) {
        WIN32_MEMORY_RANGE_ENTRY r{addr, len};
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
        if (advice == MADV_POPULATE_READ) {  // touch every page (synchronous, as the Linux flag)
            volatile const char* c = (const char*)addr;
            for (size_t o = 0; o < len; o += 4096) (void)c[o];
        }
        return 0;
    }
    if (advice == MADV_DONTNEED || advice == MADV_PAGEOUT) {
        // drop the pages from this process's working set (file views: clean pages, no data lost)
        VirtualUnlock(addr, len);
        return 0;
    }
    return 0;  // MADV_RANDOM / HUGEPAGE / ...: hints without an equivalent
}
int mincore(void* addr, size_t len, unsigned char* vec) {
    // which pages are resident: QueryWorkingSetEx per page (the engine uses it to copy cached file pages by memcpy)
    const size_t pg = 4096, n = (len + pg - 1) / pg;
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> w(n < 4096 ? n : 4096);
    for (size_t i0 = 0; i0 < n; i0 += w.size()) {
        const size_t k = (n - i0) < w.size() ? (n - i0) : w.size();
        for (size_t i = 0; i < k; i++) w[i].VirtualAddress = (char*)addr + (i0 + i) * pg;
        if (!QueryWorkingSetEx(GetCurrentProcess(), w.data(), (DWORD)(k * sizeof w[0]))) {
            memset(vec + i0, 0, n - i0);
            return 0;
        }
        for (size_t i = 0; i < k; i++) vec[i0 + i] = w[i].VirtualAttributes.Valid ? 1 : 0;
    }
    return 0;
}
int msync(void* addr, size_t len, int) { return FlushViewOfFile(addr, len) ? 0 : -1; }
int mlock(const void* addr, size_t len) { return VirtualLock((void*)addr, len) ? 0 : -1; }
int munlock(const void* addr, size_t len) { return VirtualUnlock((void*)addr, len) ? 0 : -1; }

// ---- dlopen
static thread_local std::string g_dlerr;
void* dlopen(const char* name, int) {
    if (!name) return GetModuleHandleA(nullptr);
    std::string n = name;
    // the Linux names the engine asks for, mapped to their Windows DLLs
    if (n.rfind("libnvidia-ml.so", 0) == 0) n = "nvml.dll";
    else if (n.rfind("libcuda.so", 0) == 0) n = "nvcuda.dll";
    HMODULE h = LoadLibraryExA(n.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h && n == "nvml.dll") {  // NVML ships with the driver in System32 (older drivers: NVSMI folder)
        h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    }
    if (!h) g_dlerr = "cannot load " + n + " (error " + std::to_string(GetLastError()) + ")";
    return h;
}
void* dlsym(void* h, const char* sym) {
    void* p = (void*)GetProcAddress(h ? (HMODULE)h : GetModuleHandleA(nullptr), sym);
    if (!p) g_dlerr = std::string("symbol not found: ") + sym;
    return p;
}
int dlclose(void* h) { return h && FreeLibrary((HMODULE)h) ? 0 : -1; }
char* dlerror(void) {
    static thread_local std::string last;
    if (g_dlerr.empty()) return nullptr;
    last = g_dlerr;
    g_dlerr.clear();
    return (char*)last.c_str();
}
int dladdr(const void* addr, Dl_info* info) {
    HMODULE m = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)addr, &m)) return 0;
    static thread_local char path[MAX_PATH];
    GetModuleFileNameA(m, path, MAX_PATH);
    info->dli_fname = path;
    info->dli_fbase = m;
    info->dli_sname = nullptr;
    info->dli_saddr = nullptr;
    return 1;
}

// ---- poll: wait for the timeout (the engine's poll() users are its own pipes / timers)
int poll(struct pollfd* fds, nfds_t n, int timeout_ms) {
    for (nfds_t i = 0; i < n; i++) fds[i].revents = 0;
    if (timeout_ms > 0) Sleep((DWORD)timeout_ms);
    return 0;
}

// ---- flock over LockFileEx (whole file)
// flock() is idempotent for the holder on Linux (locking again what this fd holds succeeds); LockFileEx is not (the
// same handle gets ERROR_LOCK_VIOLATION): the handles this process holds are remembered
static std::mutex& fl_mu() { static std::mutex m; return m; }
static std::unordered_set<void*>& fl_held() { static std::unordered_set<void*> s; return s; }
int flock(int fd, int op) {
    HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    std::lock_guard<std::mutex> l(fl_mu());
    OVERLAPPED ov{};
    if (op & LOCK_UN) {
        if (!fl_held().erase(h)) return 0;
        return UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov) ? 0 : -1;
    }
    if (fl_held().count(h)) return 0;
    DWORD fl = (op & LOCK_EX) ? LOCKFILE_EXCLUSIVE_LOCK : 0;
    if (op & LOCK_NB) fl |= LOCKFILE_FAIL_IMMEDIATELY;
    if (LockFileEx(h, fl, 0, MAXDWORD, MAXDWORD, &ov)) {
        fl_held().insert(h);
        return 0;
    }
    errno = EWOULDBLOCK;
    return -1;
}

// ---- directories
}  // extern "C"
struct QeDir {
    HANDLE h = INVALID_HANDLE_VALUE;
    WIN32_FIND_DATAA fd{};
    bool first = true;
    dirent ent{};
};
extern "C" {
DIR* opendir(const char* path) {
    std::string pat = std::string(path) + "\\*";
    QeDir* d = new QeDir;
    d->h = FindFirstFileA(pat.c_str(), &d->fd);
    if (d->h == INVALID_HANDLE_VALUE) { delete d; errno = ENOENT; return nullptr; }
    return d;
}
struct dirent* readdir(DIR* d) {
    if (!d->first && !FindNextFileA(d->h, &d->fd)) return nullptr;
    d->first = false;
    strncpy(d->ent.d_name, d->fd.cFileName, sizeof d->ent.d_name - 1);
    d->ent.d_type = (d->fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? DT_DIR : DT_REG;
    return &d->ent;
}
int closedir(DIR* d) {
    if (d->h != INVALID_HANDLE_VALUE) FindClose(d->h);
    delete d;
    return 0;
}

int statvfs(const char* path, struct statvfs* st) {
    ULARGE_INTEGER avail, total, freeb;
    if (!GetDiskFreeSpaceExA(path, &avail, &total, &freeb)) { errno = ENOENT; return -1; }
    memset(st, 0, sizeof *st);
    st->f_bsize = st->f_frsize = 4096;
    st->f_blocks = total.QuadPart / 4096;
    st->f_bfree = freeb.QuadPart / 4096;
    st->f_bavail = avail.QuadPart / 4096;
    st->f_namemax = 255;
    return 0;
}

}  // extern "C"
#endif  // _WIN32
