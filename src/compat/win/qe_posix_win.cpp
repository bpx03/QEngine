// [win] Win32 implementation of the POSIX subset declared in qe_win_compat.h and the header shims of this directory.
// Only built on Windows (CMakeLists.txt, if(WIN32)).
#ifdef _WIN32
#include "qe_win_compat.h"
#undef free
#undef open
#undef fopen
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")  // [win-pin-cap] qe_win_gpu_sysmem_budget
#pragma comment(lib, "advapi32.lib")  // [glimmer-commit] RegGetValueA
#include "qe_win_commit.h"
#include <io.h>
#include <stdarg.h>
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

// ---- open / fopen with FILE_SHARE_DELETE (ws3_review #1). The CRT's _open / fopen share read + write only: while any
// such handle is open the name can be neither replaced (rename) nor removed (unlink). The engine's files are opened here
// with read + write + delete sharing (CreateFileA + _open_osfhandle), so a reader no longer blocks a writer's
// tmp -> final rename (the disk checkpoints, kv_disk, the comm cache). Flags this does not know: the CRT as before.
int qe_open(const char* path, int flags, ...) {
    int pmode = 0;
    if (flags & _O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        pmode = va_arg(ap, int);
        va_end(ap);
    }
    const int known = _O_RDONLY | _O_WRONLY | _O_RDWR | _O_APPEND | _O_CREAT | _O_TRUNC | _O_EXCL | _O_BINARY | _O_TEXT |
                      _O_NOINHERIT | _O_SEQUENTIAL | _O_RANDOM;
    if ((flags & ~known) || (flags & 3) == 3) return _open(path, flags, pmode);
    const int acc = flags & 3;
    const DWORD access = acc == _O_RDONLY ? GENERIC_READ : acc == _O_WRONLY ? GENERIC_WRITE : GENERIC_READ | GENERIC_WRITE;
    DWORD disp = OPEN_EXISTING;
    if (flags & _O_CREAT)
        disp = (flags & _O_EXCL) ? CREATE_NEW : (flags & _O_TRUNC) ? CREATE_ALWAYS : OPEN_ALWAYS;
    else if (flags & _O_TRUNC)
        disp = TRUNCATE_EXISTING;
    DWORD attr = FILE_ATTRIBUTE_NORMAL;
    if ((flags & _O_CREAT) && !(pmode & _S_IWRITE)) attr = FILE_ATTRIBUTE_READONLY;  // (as _open)
    if (flags & _O_SEQUENTIAL) attr |= FILE_FLAG_SEQUENTIAL_SCAN;
    if (flags & _O_RANDOM) attr |= FILE_FLAG_RANDOM_ACCESS;
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, (flags & _O_NOINHERIT) ? FALSE : TRUE};
    HANDLE h = CreateFileA(path, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa, disp, attr, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        // (a directory: _open fails with EACCES too; CREATE_NEW on an existing name: EEXIST)
        errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND || e == ERROR_INVALID_NAME || e == ERROR_BAD_PATHNAME ||
                        e == ERROR_INVALID_DRIVE ? ENOENT
              : e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS ? EEXIST
              : e == ERROR_TOO_MANY_OPEN_FILES ? EMFILE
              : e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION ? EACCES : EINVAL;
        return -1;
    }
    // text mode unless binary was asked for (the CRT's default _fmode), as _open
    const int crt = (flags & _O_APPEND) | (flags & _O_NOINHERIT) | ((flags & _O_BINARY) ? 0 : _O_TEXT) |
                    (acc == _O_RDONLY ? _O_RDONLY : 0);
    const int fd = _open_osfhandle((intptr_t)h, crt);
    if (fd < 0) {
        CloseHandle(h);
        errno = EMFILE;
        return -1;
    }
    return fd;
}
FILE* qe_fopen(const char* path, const char* mode) {
    if (!path || !mode) { errno = EINVAL; return nullptr; }
    int flags = 0;
    bool plus = false, bin = false, excl = false;
    const char m0 = mode[0];
    for (const char* c = mode + 1; *c; c++) {
        if (*c == '+') plus = true;
        else if (*c == 'b') bin = true;
        else if (*c == 'x') excl = true;
        else if (*c != 't') return (fopen)(path, mode);  // (ccs=, N, S, R, T, D, c, n: the CRT as before)
    }
    if (m0 == 'r') flags = plus ? _O_RDWR : _O_RDONLY;
    else if (m0 == 'w') flags = (plus ? _O_RDWR : _O_WRONLY) | _O_CREAT | _O_TRUNC | (excl ? _O_EXCL : 0);
    else if (m0 == 'a') flags = (plus ? _O_RDWR : _O_WRONLY) | _O_CREAT | _O_APPEND;
    else return (fopen)(path, mode);
    if (excl && m0 != 'w') return (fopen)(path, mode);
    if (bin) flags |= _O_BINARY;
    const int fd = qe_open(path, flags, _S_IREAD | _S_IWRITE);
    if (fd < 0) return nullptr;
    // (_fdopen: the CRT's mode letters without 'x')
    char m[8];
    size_t k = 0;
    m[k++] = m0;
    if (plus) m[k++] = '+';
    m[k++] = bin ? 'b' : 't';
    m[k] = 0;
    FILE* f = _fdopen(fd, m);
    if (!f) _close(fd);
    return f;
}

// ---- rename / unlink with POSIX semantics. The CRT's rename fails when the target exists (POSIX replaces it
// atomically: the disk checkpoints' and kv_disk's .tmp -> final), and its unlink fails while another handle has the file
// open (POSIX removes the name at once). (ws3_review #1 / #2 / #7) First the POSIX forms of the NTFS calls (Windows 10
// 1709+): rename = SetFileInformationByHandle(FileRenameInfoEx, REPLACE_IF_EXISTS | POSIX_SEMANTICS), which replaces a
// target other handles hold open; unlink = FileDispositionInfoEx(DELETE | POSIX_SEMANTICS), the name goes at once and
// the open handles keep the data. Both need the other handles to share delete (qe_open above). Where they fail (FAT /
// exFAT, older Windows, a handle without delete sharing): the old ways, MoveFileEx with short retries, and an unlink of a
// file still open elsewhere remembered (full path + file ID) and deleted later, at an unlink / rename or at exit.
// (own names and values: the SDK declares FileRenameInfoEx / FILE_RENAME_FLAG_* only for new _WIN32_WINNT targets)
static const FILE_INFO_BY_HANDLE_CLASS kFileDispositionInfoEx = (FILE_INFO_BY_HANDLE_CLASS)21;
static const FILE_INFO_BY_HANDLE_CLASS kFileRenameInfoEx = (FILE_INFO_BY_HANDLE_CLASS)22;
static const DWORD kRenameReplace = 0x1, kRenamePosix = 0x2;  // FILE_RENAME_FLAG_REPLACE_IF_EXISTS / _POSIX_SEMANTICS
static const DWORD kDispDelete = 0x1, kDispPosix = 0x2;       // FILE_DISPOSITION_FLAG_DELETE / _POSIX_SEMANTICS
struct QeRenameInfo {  // = FILE_RENAME_INFO with its Flags union member
    DWORD Flags;
    HANDLE RootDirectory;
    DWORD FileNameLength;
    WCHAR FileName[1];
};
static const DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

static bool rename_posix(const char* from, const char* to) {
    const int wn = MultiByteToWideChar(CP_ACP, 0, to, -1, nullptr, 0);
    if (wn <= 0) return false;
    std::vector<WCHAR> wto(wn);
    MultiByteToWideChar(CP_ACP, 0, to, -1, wto.data(), wn);
    const DWORD fn = GetFullPathNameW(wto.data(), 0, nullptr, nullptr);  // (the target as a full path: RootDirectory null)
    if (fn == 0) return false;
    std::vector<WCHAR> full(fn);
    const DWORD len = GetFullPathNameW(wto.data(), fn, full.data(), nullptr);
    if (len == 0 || len >= fn) return false;
    HANDLE h = CreateFileA(from, DELETE | SYNCHRONIZE, kShareAll, nullptr, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    std::vector<char> buf(sizeof(QeRenameInfo) + (size_t)len * sizeof(WCHAR));
    QeRenameInfo* ri = (QeRenameInfo*)buf.data();
    ri->Flags = kRenameReplace | kRenamePosix;
    ri->RootDirectory = nullptr;
    ri->FileNameLength = len * sizeof(WCHAR);
    memcpy(ri->FileName, full.data(), (size_t)len * sizeof(WCHAR));
    const bool ok = SetFileInformationByHandle(h, kFileRenameInfoEx, ri, (DWORD)buf.size()) != 0;
    const DWORD e = GetLastError();
    CloseHandle(h);
    SetLastError(e);
    return ok;
}
static bool unlink_posix(const char* path) {
    HANDLE h = CreateFileA(path, DELETE, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD fl = kDispDelete | kDispPosix;
    const bool ok = SetFileInformationByHandle(h, kFileDispositionInfoEx, &fl, sizeof fl) != 0;
    const DWORD e = GetLastError();
    CloseHandle(h);
    SetLastError(e);
    return ok;
}

// a remembered (deferred) unlink: the full path and the file's identity at the time, so a later file under the same name
// is never deleted for it (ws3_review #2)
struct DelRec {
    std::string full;
    DWORD vol = 0, hi = 0, lo = 0;
};
static std::string full_path(const char* p) {
    const DWORD n = GetFullPathNameA(p, 0, nullptr, nullptr);
    if (n == 0) return p;
    std::string s(n, '\0');
    const DWORD k = GetFullPathNameA(p, n, &s[0], nullptr);
    if (k == 0 || k >= n) return p;
    s.resize(k);
    return s;
}
static bool file_id(HANDLE h, DelRec& r) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return false;
    r.vol = fi.dwVolumeSerialNumber;
    r.hi = fi.nFileIndexHigh;
    r.lo = fi.nFileIndexLow;
    return true;
}
static bool file_id_of(const char* path, DelRec& r) {  // (attribute access: never a sharing violation)
    HANDLE h = CreateFileA(path, FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = file_id(h, r);
    CloseHandle(h);
    return ok;
}
static bool same_file(const DelRec& a, const DelRec& b) { return a.vol == b.vol && a.hi == b.hi && a.lo == b.lo; }
static std::mutex& del_mu() { static std::mutex m; return m; }
static std::vector<DelRec>& del_list() { static std::vector<DelRec> v; return v; }
static void del_retry_locked() {
    auto& v = del_list();
    for (size_t i = 0; i < v.size();) {
        HANDLE h = CreateFileA(v[i].full.c_str(), DELETE | FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING,
                               FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD e = GetLastError();
            if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) v.erase(v.begin() + i);  // gone
            else i++;                                                                             // still held
            continue;
        }
        DelRec now;
        bool drop = !file_id(h, now) || !same_file(now, v[i]);  // another file under that name now: not ours to delete
        if (!drop) {
            FILE_DISPOSITION_INFO d{TRUE};
            drop = SetFileInformationByHandle(h, FileDispositionInfo, &d, sizeof d) != 0;
        }
        CloseHandle(h);
        if (drop) v.erase(v.begin() + i);
        else i++;
    }
}
// the remembered entry of this name that is still the same file (-1: none)
static int del_find_locked(const char* path) {
    auto& v = del_list();
    if (v.empty()) return -1;
    const std::string f = full_path(path);
    DelRec now;
    const bool have = file_id_of(path, now);
    for (size_t i = 0; i < v.size(); i++)
        if (!_stricmp(v[i].full.c_str(), f.c_str()) && have && same_file(now, v[i])) return (int)i;
    return -1;
}
static void del_at_exit() { std::lock_guard<std::mutex> l(del_mu()); del_retry_locked(); }
static void set_errno_from(DWORD e) {
    errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT
          : e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION ? EACCES
          : e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS ? EEXIST : EIO;
}
int qe_unlink(const char* path) {
    std::lock_guard<std::mutex> l(del_mu());
    del_retry_locked();
    if (del_find_locked(path) >= 0) { errno = ENOENT; return -1; }  // (already unlinked, deletion pending)
    if (unlink_posix(path) || DeleteFileA(path)) return 0;
    const DWORD e = GetLastError();
    if (e == ERROR_SHARING_VIOLATION || e == ERROR_ACCESS_DENIED) {
        const DWORD a = GetFileAttributesA(path);
        DelRec r;
        if (a != INVALID_FILE_ATTRIBUTES && !(a & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY)) && file_id_of(path, r)) {
            static bool reg = (atexit(del_at_exit), true);
            (void)reg;
            r.full = full_path(path);
            del_list().push_back(r);  // still open somewhere without delete sharing: deleted once it is closed
            return 0;
        }
    }
    set_errno_from(e);
    return -1;
}
int qe_rename(const char* from, const char* to) {
    {
        std::lock_guard<std::mutex> l(del_mu());
        del_retry_locked();
        // (ws3_review #7) a name already unlinked (deletion pending) is gone for POSIX: ENOENT, the file does not come back
        if (del_find_locked(from) >= 0) { errno = ENOENT; return -1; }
    }
    if (rename_posix(from, to)) return 0;
    // the old way: a target still held open by a reader without delete sharing, a few short retries (MoveFileEx cannot
    // replace an open file)
    for (int i = 0;; i++) {
        if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return 0;
        const DWORD e = GetLastError();
        if ((e != ERROR_SHARING_VIOLATION && e != ERROR_ACCESS_DENIED) || i >= 20) {
            set_errno_from(e);
            return -1;
        }
        Sleep(10);
    }
}

int qe_win_is_link_file(const char* path) {
    const DWORD a = GetFileAttributesA(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT) ? 1 : 0;
}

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
int nanosleep(const struct timespec* req, struct timespec* rem) {
    if (rem) { rem->tv_sec = 0; rem->tv_nsec = 0; }
    if (!req || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L || req->tv_sec < 0) { errno = EINVAL; return -1; }
    std::this_thread::sleep_for(std::chrono::seconds(req->tv_sec) + std::chrono::nanoseconds(req->tv_nsec));
    return 0;
}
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

double qe_win_gpu_sysmem_budget(const char luid[8]) {
    IDXGIFactory4* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f)) || !f) return 0;
    LUID want;
    memcpy(&want, luid, sizeof want);
    double b = 0;
    IDXGIAdapter1* a1 = nullptr;
    for (UINT i = 0; b == 0 && f->EnumAdapters1(i, &a1) != DXGI_ERROR_NOT_FOUND; i++) {
        DXGI_ADAPTER_DESC1 d;
        IDXGIAdapter3* a3 = nullptr;
        if (SUCCEEDED(a1->GetDesc1(&d)) && d.AdapterLuid.LowPart == want.LowPart && d.AdapterLuid.HighPart == want.HighPart &&
            SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO n{};
            if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &n))) b = (double)n.Budget;
            a3->Release();
        }
        a1->Release();
    }
    f->Release();
    return b;
}

long long qe_win_vram_free(const char* pci_bus_id) {
    struct Mem { unsigned long long total, free, used; };   // nvmlMemory_t
    static int (*by_bus)(const char*, void**) = nullptr;
    static int (*mem)(void*, Mem*) = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        void* h = dlopen("libnvidia-ml.so.1", 0);           // nvml.dll (System32, or the NVSMI folder of older drivers)
        if (!h) return;
        int (*init)() = (int (*)())dlsym(h, "nvmlInit_v2");
        by_bus = (int (*)(const char*, void**))dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
        mem = (int (*)(void*, Mem*))dlsym(h, "nvmlDeviceGetMemoryInfo");
        if (!init || !by_bus || !mem || init() != 0) by_bus = nullptr, mem = nullptr;
    });
    void* d = nullptr;
    Mem m = {};
    if (!pci_bus_id || !by_bus || !mem || by_bus(pci_bus_id, &d) != 0 || mem(d, &m) != 0) return -1;
    return (long long)m.free;
}

// What the pagefile can still grow by, bytes: of the one that can grow most, if there are several (the careful side); 0: none, sizes set by hand, or not to be told
struct QePageFiles {
    double ram, page, most;
    const char* set;   // PagingFiles of the registry
};
static BOOL CALLBACK qe_page_file(LPVOID ctx, PENUM_PAGE_FILE_INFORMATION i, LPCSTR name) {
    QePageFiles* f = (QePageFiles*)ctx;
    const char* c = strchr(name, ':');   // "C:\pagefile.sys", maybe behind "\??\"
    if (!c || c == name || !strstr(c, "pagefile")) return TRUE;
    const char root[4] = {c[-1], ':', '\\', 0};
    ULARGE_INTEGER avail, total;
    if (qe_pagefile_managed(f->set, root[0]) && GetDiskFreeSpaceExA(root, &avail, &total, nullptr))
        f->most = std::max(f->most, qe_pagefile_growth(f->ram, i->TotalSize * f->page, (double)total.QuadPart, (double)avail.QuadPart));
    return TRUE;
}
static double qe_page_files_growth(double ram) {
    static char set[4096];   // (read once: a change of it is for the next start)
    static std::once_flag once;
    std::call_once(once, [] {
        DWORD n = sizeof set - 2;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management", "PagingFiles",
                         RRF_RT_REG_MULTI_SZ, nullptr, set, &n) != ERROR_SUCCESS)
            memset(set, 0, sizeof set);
    });
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    QePageFiles f = {ram, (double)si.dwPageSize, 0., set};
    if (set[0]) EnumPageFilesA(qe_page_file, &f);
    return f.most;
}

unsigned long long qe_win_commit_free(unsigned long long* grows) {
    if (grows) *grows = 0;
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return ~0ull;
    const double growth = qe_page_files_growth((double)ms.ullTotalPhys);
    double job = -1.;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = {};
    BOOL in_job = FALSE;
    if (IsProcessInJob(GetCurrentProcess(), nullptr, &in_job) && in_job &&
        QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr) &&
        (li.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY)) {
        PROCESS_MEMORY_COUNTERS_EX pm = {};
        pm.cb = sizeof pm;
        GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm, sizeof pm);
        job = std::max(0., (double)li.ProcessMemoryLimit - (double)pm.PrivateUsage);
    }
    if (grows) *grows = (unsigned long long)growth;
    return (unsigned long long)qe_commit_left((double)ms.ullAvailPageFile, growth, job);
}

void qe_win_mem_diag(char* buf, size_t n) {
    const DWORD le = GetLastError();
    PROCESS_MEMORY_COUNTERS_EX pm = {};
    pm.cb = sizeof pm;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm, sizeof pm);
    SIZE_T wmin = 0, wmax = 0;
    DWORD fl = 0;
    GetProcessWorkingSetSizeEx(GetCurrentProcess(), &wmin, &wmax, &fl);
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    PERFORMANCE_INFORMATION pi = {};
    pi.cb = sizeof pi;
    GetPerformanceInfo(&pi, sizeof pi);
    const double G = 1e9, pg = (double)pi.PageSize;
    snprintf(buf, n,
             "working set %.1f GB (peak %.1f), min / max quota %.1f / %.1f GB (flags 0x%lx), private commit %.1f GB; system "
             "commit %.1f of %.1f GB, available %.1f GB, kernel nonpaged %.2f GB; GetLastError %lu",
             pm.WorkingSetSize / G, pm.PeakWorkingSetSize / G, wmin / G, wmax / G, (unsigned long)fl, pm.PrivateUsage / G,
             pi.CommitTotal * pg / G, pi.CommitLimit * pg / G, ms.ullAvailPhys / G, pi.KernelNonpaged * pg / G,
             (unsigned long)le);
}

}  // extern "C"

// ---- an uncaught C++ exception: libstdc++ prints "terminate called after throwing ... what(): ..." before the abort;
// the MSVC runtime fails fast (0xC0000409) and prints nothing. Print the message the same way.
#include <exception>
#include <typeinfo>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <atomic>
namespace {
std::atomic<bool> qe_win_said{false};
void qe_win_say_exception(const char* none = "terminate called without an active exception") {
    if (qe_win_said.exchange(true)) return;
    if (std::exception_ptr e = std::current_exception()) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            fprintf(stderr, "terminate called after throwing an instance of '%s'\n  what():  %s\n", typeid(x).name(), x.what());
        } catch (...) {
            fprintf(stderr, "terminate called after throwing a non-std exception\n");
        }
    } else {
        fprintf(stderr, "%s\n", none);
    }
    fflush(stderr);
}
[[noreturn]] void qe_win_terminate() {
    qe_win_say_exception();
    abort();
}
// set_terminate is per thread in the MSVC runtime (an exception escaping a worker thread still aborts silently); the
// SIGABRT handler is per process and runs on the aborting thread, inside std::terminate, where the exception is current
void qe_win_sigabrt(int) { qe_win_say_exception("abort() called"); }
const bool qe_win_terminate_set = (std::set_terminate(qe_win_terminate), std::signal(SIGABRT, qe_win_sigabrt), true);
}  // namespace
#endif  // _WIN32
