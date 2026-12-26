#pragma once
// [disk-tier-r2] the expert group file: every routed expert's final group bytes (after the
// engine's device repack), written once by the engine at the first disk-tier start and the home of the cold experts after it.
//
// Layout (little endian):
//   [0, 4096)            header (GrpHeader, zero padded), its own checksum last
//   [sum_off, data_off)  one 64-bit checksum per group (grp_sum of its bytes), zero padded to 4096; sums_sum in the header
//                        is grp_sum of this table ([disk-tier-r23fix] review M2: a torn / overwritten table is seen at start)
//   [data_off, end)      [layer][expert 0..NE (the shared expert last, unused when it is INT8 records)][group 0..NGRP) of
//                        grp_bytes each (a multiple of 4096: every record is O_DIRECT aligned)
// The file is written under a unique temp name (<name>.<pid>.<n>.tmp, O_EXCL) while holding an exclusive lock on <name>.lock
// and renamed after the data, the checksums and the header are on disk (fsync), so a crash leaves no half file under the
// final name and two processes never write into one file (review M1). A start takes the file only when its size, header
// checksum, layout, fingerprint and checksum table match this checkpoint and build; anything else is rewritten.
// fingerprint ([disk-tier-r23fix] review M2): the expert files' names, sizes, mtimes AND a content sample (FNV of 1 MB at the
// start, the middle and the end of each file: a re-quantized checkpoint copied with preserved mtimes differs there), the group
// size, the layer formats, the engine's group layout version (kGrpLayout: bump when the repack's output changes; the engine
// also re-derives a few groups at every start that reuses a file and compares them, so a forgotten bump is caught).
// No CUDA dependency: tests/disk_tier_ram_unit.cpp builds it with a plain C++ compiler.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>

namespace qe_disktier {

constexpr uint32_t kGrpMagic = 0x50524751u;  // 'QGRP'
constexpr uint32_t kGrpVersion = 2;  // ([disk-tier-r23fix] 2: sums_sum, content fingerprint)
constexpr uint32_t kGrpLayout = 1;           // the engine's group byte layout (repack_w4 / k_kf_order / k_nf4_order / INT6 planes)
constexpr uint64_t kGrpAlign = 4096;
constexpr int kGrpMaxLayers = 64;

struct GrpHeader {
    uint32_t magic = kGrpMagic, version = kGrpVersion, layout = kGrpLayout;
    uint32_t layers = 0, experts = 0, groups = 0;  // layers, experts per layer (NE + 1), groups per expert (NGRP)
    uint64_t grp_bytes = 0;
    uint64_t sum_off = 0, data_off = 0, file_bytes = 0;
    uint64_t fingerprint = 0;
    uint32_t wf[kGrpMaxLayers] = {};  // the layers' group formats (Layer::wf)
    uint64_t sums_sum = 0;            // grp_sum of the checksum table (its padded bytes): set by seal_header
    uint64_t hdr_sum = 0;             // grp_sum of the bytes before this field
};
static_assert(sizeof(GrpHeader) <= kGrpAlign, "the header fits its 4 KB page");

inline uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// 64-bit checksum of n bytes (n a multiple of 8 for the fast path): four multiply-xorshift lanes over 64-bit words, folded
inline uint64_t grp_sum(const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    const uint64_t k = 0xFF51AFD7ED558CCDull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int l = 0; l < 4; l++) {
            uint64_t w;
            memcpy(&w, b + i + 8 * l, 8);
            h[l] = (h[l] ^ w) * k;
            h[l] ^= h[l] >> 29;
        }
    uint64_t t = 0;
    for (; i < n; i++) t = (t << 8 | b[i]) * 0x100000001B3ull;
    uint64_t r = h[0] ^ (h[1] * 3) ^ (h[2] * 5) ^ (h[3] * 7) ^ t ^ (uint64_t)n;
    r ^= r >> 33;
    r *= k;
    r ^= r >> 33;
    return r;
}

// FNV-1a over a byte string (the fingerprint's inputs)
inline uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001B3ull;
    return h;
}
struct FileId {
    std::string name;
    uint64_t size = 0;
    int64_t mtime = 0;
    uint64_t content = 0;  // content_sample of the file (0: not sampled)
};
// FNV of up to `chunk` bytes at the start, the middle and the end of a file (a re-quantized checkpoint of the same shapes has the
// same names and sizes, maybe the same mtimes: its bytes differ everywhere). 0 when it cannot be read
inline uint64_t content_sample(const std::string& path, uint64_t size, uint64_t chunk = 1 << 20) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::vector<char> b((size_t)std::min<uint64_t>(chunk, size));
    uint64_t h = 0xCBF29CE484222325ull;
    const uint64_t offs[3] = {0, size > chunk ? (size - chunk) / 2 : 0, size > chunk ? size - chunk : 0};
    for (uint64_t o : offs) {
        f.clear();
        f.seekg((std::streamoff)o);
        f.read(b.data(), (std::streamsize)b.size());
        if (f.gcount() != (std::streamsize)b.size()) return 0;
        h = fnv(h, b.data(), b.size());
        h = fnv(h, &o, 8);
    }
    return h ? h : 1;
}
// the checkpoint files the fingerprint covers: experts*.safetensors (every *.safetensors when there are none), symlinks followed
// (a Hugging Face snapshot links into blobs/), each with its content sample
inline std::vector<FileId> expert_files(const std::string& model, bool sample = true) {
    std::vector<FileId> all, ex;
    if (DIR* d = opendir(model.c_str())) {
        for (dirent* de; (de = readdir(d));) {
            const std::string n = de->d_name;
            if (n.size() <= 12 || n.substr(n.size() - 12) != ".safetensors") continue;
            struct stat s;
            if (::stat((model + "/" + n).c_str(), &s) != 0) continue;
            FileId f{n, (uint64_t)s.st_size, (int64_t)s.st_mtime, 0};
            (n.rfind("experts", 0) == 0 ? ex : all).push_back(f);
        }
        closedir(d);
    }
    std::vector<FileId>& v = ex.empty() ? all : ex;
    if (sample)
        for (FileId& f : v) f.content = content_sample(model + "/" + f.name, f.size);
    return v;
}
inline uint64_t fingerprint(std::vector<FileId> files, uint64_t grp_bytes, int layers, int experts, int groups, const std::vector<int>& wf) {
    std::sort(files.begin(), files.end(), [](const FileId& a, const FileId& b) { return a.name < b.name; });
    uint64_t h = 0xCBF29CE484222325ull;
    for (const FileId& f : files) {
        h = fnv(h, f.name.data(), f.name.size());
        h = fnv(h, &f.size, 8);
        h = fnv(h, &f.mtime, 8);
        h = fnv(h, &f.content, 8);
    }
    const uint64_t v[5] = {grp_bytes, (uint64_t)layers, (uint64_t)experts, (uint64_t)groups, kGrpLayout};
    h = fnv(h, v, sizeof v);
    for (int x : wf) h = fnv(h, &x, sizeof x);
    return h;
}

inline GrpHeader make_header(int layers, int experts, int groups, uint64_t grp_bytes, uint64_t fp, const std::vector<int>& wf) {
    GrpHeader g;
    g.layers = (uint32_t)layers;
    g.experts = (uint32_t)experts;
    g.groups = (uint32_t)groups;
    g.grp_bytes = grp_bytes;
    g.fingerprint = fp;
    const uint64_t ng = (uint64_t)layers * experts * groups;
    g.sum_off = kGrpAlign;
    g.data_off = round_up(g.sum_off + ng * 8, kGrpAlign);
    g.file_bytes = g.data_off + ng * grp_bytes;
    for (int i = 0; i < layers && i < kGrpMaxLayers; i++) g.wf[i] = (uint32_t)(i < (int)wf.size() ? wf[i] : 0);
    g.hdr_sum = grp_sum(&g, offsetof(GrpHeader, hdr_sum));
    return g;
}
// the checksum table's bytes on disk (zero padded to 4096)
inline uint64_t sums_bytes(const GrpHeader& g) { return g.data_off - g.sum_off; }
// the header as written: the table's checksum in, the header's own checksum again. tb: the padded table (sums_bytes)
inline void seal_header(GrpHeader& g, const void* tb) {
    g.sums_sum = grp_sum(tb, sums_bytes(g));
    g.hdr_sum = grp_sum(&g, offsetof(GrpHeader, hdr_sum));
}

// the group's index in the file and its byte offset
inline uint64_t grp_index(const GrpHeader& g, int layer, int expert, int group) {
    return ((uint64_t)layer * g.experts + (uint64_t)expert) * g.groups + (uint64_t)group;
}
inline uint64_t grp_offset(const GrpHeader& g, int layer, int expert, int group) {
    return g.data_off + grp_index(g, layer, expert, group) * g.grp_bytes;
}

// why a file on disk cannot be used ("" = usable): its header against the one this start would write, and its size
inline std::string header_mismatch(const GrpHeader& have, const GrpHeader& want, uint64_t size_on_disk) {
    if (have.magic != kGrpMagic) return "not a group file";
    if (have.hdr_sum != grp_sum(&have, offsetof(GrpHeader, hdr_sum))) return "header checksum";
    if (have.version != kGrpVersion) return "file version";
    if (have.layout != want.layout) return "group layout version";
    if (have.layers != want.layers || have.experts != want.experts || have.groups != want.groups || have.grp_bytes != want.grp_bytes)
        return "model shape / group size";
    if (memcmp(have.wf, want.wf, sizeof have.wf) != 0) return "layer formats";
    if (have.fingerprint != want.fingerprint) return "checkpoint fingerprint (expert files changed)";
    if (have.sum_off != want.sum_off || have.data_off != want.data_off || have.file_bytes != want.file_bytes) return "offsets";
    if (size_on_disk != have.file_bytes) return "file size";
    return "";
}
// the checksum table read from the file (padded) against the header's sums_sum ("" = usable)
inline std::string sums_mismatch(const GrpHeader& have, const void* tb) {
    return grp_sum(tb, sums_bytes(have)) == have.sums_sum ? "" : "checksum table damaged";
}
// the group file's name in a directory: experts.qgrp in the model's own directory (one model there), experts-<fp>.qgrp in a
// shared FLASH_DISK_DIR (two models there never take each other's file: review M1)
inline std::string file_name(uint64_t fp, bool shared_dir) {
    if (!shared_dir) return "experts.qgrp";
    char b[40];
    snprintf(b, sizeof b, "experts-%016llx.qgrp", (unsigned long long)fp);
    return b;
}

}  // namespace qe_disktier
