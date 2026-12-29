#pragma once
// [glimmer-commit] Commit (RAM + pagefile) that Windows can still give, as plain numbers: qe_win_commit_free (qe_posix_win.cpp) fills them in. The launcher has the same
// rule (packaging/windows/payload/launcher/qengine.ps1: Test-PagefileManaged, Get-PagefileGrowthGB); both must pass tests/win_commit_cases.txt. No Windows header, so
// the test runs anywhere.
// A system-managed pagefile (the default) is a soft limit: Windows makes it larger while the commit rises, up to 3 x RAM or 4 GB, whichever is more, and an eighth of its
// volume (Microsoft: "How to determine the appropriate page file size for 64-bit versions of Windows"). A pagefile with sizes set by hand counts as it is now.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

constexpr double QE_GIB = 1073741824.;
constexpr double QE_DISK_KEEP = 10 * QE_GIB;                  // of the disk's free space, not counted on: the careful side (Windows itself would go nearly to the end)

// PagingFiles of the registry, entries behind one another, an empty one at the end: "?:\pagefile.sys" (Windows chooses the drive), "C:\pagefile.sys 0 0" (managed),
// "C:\pagefile.sys 4096 8192" (MB, by hand). Is the pagefile of this drive managed by the system?
inline bool qe_pagefile_managed(const char* list, char drive) {
    for (const char* e = list; e && *e; e += strlen(e) + 1) {
        if (*e != '?' && toupper((unsigned char)*e) != toupper((unsigned char)drive)) continue;
        unsigned long least = 0, most = 0;
        if (const char* s = strchr(e, ' ')) (void)sscanf(s, "%lu %lu", &least, &most);
        return !least && !most;
    }
    return false;
}
// Bytes by which a managed pagefile of `size` can still grow
inline double qe_pagefile_growth(double ram, double size, double disk_total, double disk_free) {
    const double most = std::min(std::max(3 * ram, 4 * QE_GIB), disk_total / 8);
    return std::max(0., std::min(most - size, disk_free - QE_DISK_KEEP));
}
// avail: what the system gives without growing; job: what a job's limit leaves this process, below 0: no such limit
inline double qe_commit_left(double avail, double growth, double job) { return job < 0 ? avail + growth : std::min(avail + growth, job); }
