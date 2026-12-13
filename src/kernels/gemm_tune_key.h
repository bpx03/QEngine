// [gemm-rt-key] Key of the persisted GEMM tuning table (gemm.cu TuneStore): the setup text that heads the file and names it.
// Pure host code (no CUDA), unit-tested in tests/gemm_tune_key_unit.cpp.
//
// Version 3 (2.2.1+): no CUDA runtime version in the key. The runtime number a process reports depends on which
// libcudart.so.13 loads first (the 27B server with --vision 1 loads the vision stack's 13.0 before the engine's 13.1, a plain
// start reports 13.1), while the GEMM kernels are the same machine code either way (nvcc version + archs are in the key), so
// those starts kept two tables and tuned twice. The driver version stays in the key.
// Version 2 (2.2.0): the same lines plus "cuda runtime <rt> driver <drv>". A version-3 table that does not exist yet is
// seeded from this process's version-2 table (same everything, runtime as reported now), so existing setups do not retune.
#pragma once
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace qe_tune {

struct KeyParts {
    std::string src;    // first line without '\n': "gemm src <hash>" (CMake) or the per-build fallback
    std::string nvcc;   // "nvcc 13.1.115" or empty
    std::string archs;  // "archs 86" or empty
    std::string cands;  // "cands ..." line without '\n'
    int rt = 0, drv = 0;
    std::string model;  // the engine's model fingerprint
    std::string env;    // "env A=x B=- ..." line without '\n'
};

constexpr int kVersion = 3;

// the setup text (header without its first line). legacy: version 2's text (with the runtime line)
inline std::string setup(const KeyParts& k, bool legacy) {
    std::string s = k.src + "\n";
    if (!k.nvcc.empty()) s += k.nvcc + "\n";
    if (!k.archs.empty()) s += k.archs + "\n";
    s += k.cands + "\n";
    if (legacy) s += "cuda runtime " + std::to_string(k.rt) + " driver " + std::to_string(k.drv) + "\n";
    else s += "cuda driver " + std::to_string(k.drv) + "\n";
    s += "model " + k.model + "\n";
    s += k.env + "\n";
    return s;
}

inline std::string header(const std::string& setup_text, bool legacy) {
    return std::string("qengine-gemm-tune ") + (legacy ? "2" : std::to_string(kVersion)) + "\n" + setup_text;
}

// the file name in the cache folder: gemm_tune-<model dir name>-<FNV-1a of the setup text, 32 bits>.txt
inline std::string file_prefix(const std::string& model, const char* seps) {
    std::string m = model.substr(0, model.find('|'));
    while (m.size() > 1 && std::string(seps).find(m.back()) != std::string::npos) m.pop_back();
    std::string base = m.substr(m.find_last_of(seps) + 1);
    for (char& c : base)
        if (!isalnum((unsigned char)c) && c != '-' && c != '_' && c != '.') c = '_';
    return "gemm_tune-" + (base.empty() ? std::string("model") : base) + "-";
}
inline std::string file_hash(const std::string& setup_text) {
    unsigned long long h = 1469598103934665603ull;  // FNV-1a
    for (unsigned char c : setup_text) h = (h ^ c) * 1099511628211ull;
    char hx[16];
    snprintf(hx, sizeof(hx), "%08llx", (h ^ (h >> 32)) & 0xffffffffull);
    return hx;
}

// GEMM source hashes whose kernels equal the current ones: their version-2 tables are taken over. Only 2.2.0's
// (7b6458efcdd73b0e); the source hash of this build changed by the key code alone. Rule: empty this list when a GEMM kernel
// or the candidate list changes (the tables would hold choices of other kernels).
inline std::vector<std::string> compat_src(const std::string& src_line) {
    std::vector<std::string> v{src_line};
    if (src_line.rfind("gemm src ", 0) == 0) v.push_back("gemm src 7b6458efcdd73b0e");
    return v;
}

}  // namespace qe_tune
