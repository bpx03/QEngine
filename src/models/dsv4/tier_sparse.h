#pragma once
// [d14-200-s1t7-wire] dsv4_200 section 5: the S1 / T7 sparse expert reads, file side (no CUDA; the CPU tests include it).
//
// Format (written by the quant tools into the GGUF set next to the row-major experts, which stay):
//   blk.{l}.ffn_down_t_exps.weight  IQ type, ne [5120, 2304, 384]: w2 transposed, neuron-major; per (expert, neuron)
//                                   20 standard GGUF blocks of 256 outputs, d first in each block
//   blk.{l}.ffn_s1t7_exps.weight    F32 [2306, 384]: per expert t3, t2 (fitted after T7), the 2,304 norms of the
//                                   dequantized w2T neurons
//   blk.{l}.ffn_s1_exps.weight      F32 [1, 384]: t2 for S1 alone
// Rules (the CPU lane, tier_lane_isa.cpp): T7 keeps w3 row i when |silu(min(g_i, CLAMP))| >= t3; S1 keeps neuron i when
// |h_i| x norm_i >= t2, h = q_fp8(w x silu(min(g, CLAMP)) x clamp(u)) (routing weight included, after FP8 rounding).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>

#include "engine.h"
#include "format_gguf_iq.h"
#include "load_gguf.h"

namespace dsv4 {

// DSV4_SPARSE value: 0 (unset, "", "0") = off, 1 = s1, 2 = s1t7, -1 = not a valid value
inline int sp_mode_parse(const char* v) {
    if (!v || !*v || !strcmp(v, "0")) return 0;
    if (!strcmp(v, "s1")) return 1;
    if (!strcmp(v, "s1t7")) return 2;
    return -1;
}
inline const char* sp_mode_name(int m) { return m == 1 ? "s1" : m == 2 ? "s1t7" : "0"; }

struct SpMeta {
    XFmt f2t[NL] = {};                 // w2T matrix format per layer
    const GgTensor* w2t[NL] = {};      // ffn_down_t_exps per layer
    std::vector<float> t3, t2;         // [NL * NE] thresholds of the mode (t3 = -1: no T7)
    std::vector<float> norm;           // [NL * NE * INTER] w2T neuron norms
};

// the format's tensors for mode (1 s1 / 2 s1t7) in m, all layers; thresholds and norms copied out. t0: every threshold
// 0 (the dense column form; a test / gate arm). false + why (one line) on the first missing or malformed tensor
inline bool sp_meta_load(const GgufModel& m, int mode, bool t0, SpMeta* o, std::string* why) {
    auto fail = [&](const std::string& s) {
        *why = s;
        return false;
    };
    o->t3.assign((size_t)NL * NE, -1.f);
    o->t2.assign((size_t)NL * NE, 0.f);
    o->norm.assign((size_t)NL * NE * INTER, 0.f);
    for (int l = 0; l < NL; l++) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const GgTensor* t = m.find(b + "ffn_down_t_exps.weight");
        if (!t) return fail(b + "ffn_down_t_exps.weight missing");
        const XFmt f = gg_mat_fmt(t->type);
        // merge review H1: the column-form kernels cover the four R16 i-quants only (k_cf_down_i8 aborts on the others)
        if (f == (XFmt)255 || !is_iq4(f))
            return fail(b + "ffn_down_t_exps.weight: type " + gg_type_name(t->type) + " (IQ2_XXS / IQ3_XXS / IQ2_S / IQ3_S expected)");
        if (!t->sized || !t->data || t->ne.size() != 3 || t->ne[0] != (uint64_t)D || t->ne[1] != (uint64_t)INTER || t->ne[2] != (uint64_t)NE)
            return fail(b + "ffn_down_t_exps.weight: dims (ne [5120, 2304, 384] expected)");
        if (t->nbytes != (uint64_t)NE * mat_bytes(f, INTER, D)) return fail(b + "ffn_down_t_exps.weight: byte count");
        o->w2t[l] = t;
        o->f2t[l] = f;
        const GgTensor* a = m.find(b + "ffn_s1t7_exps.weight");
        if (!a) return fail(b + "ffn_s1t7_exps.weight missing");
        if (a->type != GG_F32 || !a->sized || !a->data || a->ne.size() != 2 || a->ne[0] != (uint64_t)INTER + 2 || a->ne[1] != (uint64_t)NE)
            return fail(b + "ffn_s1t7_exps.weight: F32 [2306, 384] expected");
        const GgTensor* c = nullptr;
        if (mode == 1) {
            c = m.find(b + "ffn_s1_exps.weight");
            if (!c) return fail(b + "ffn_s1_exps.weight missing");
            if (c->type != GG_F32 || !c->sized || !c->data || c->ne.size() != 2 || c->ne[0] != 1 || c->ne[1] != (uint64_t)NE)
                return fail(b + "ffn_s1_exps.weight: F32 [1, 384] expected");
        }
        for (int e = 0; e < NE; e++) {
            float v[INTER + 2];
            memcpy(v, a->data + (size_t)e * (INTER + 2) * 4, sizeof v);
            float t2 = v[1];
            if (mode == 1) memcpy(&t2, c->data + (size_t)e * 4, 4);
            const size_t k = (size_t)l * NE + e;
            if (!std::isfinite(v[0]) || !std::isfinite(t2) || v[0] < 0.f || t2 < 0.f)
                return fail(b + "expert " + std::to_string(e) + ": threshold not finite or negative");
            for (int i = 0; i < INTER; i++) {
                if (!std::isfinite(v[2 + i]) || v[2 + i] < 0.f)
                    return fail(b + "expert " + std::to_string(e) + ": norm " + std::to_string(i) + " not finite or negative");
                o->norm[k * INTER + i] = v[2 + i];
            }
            o->t3[k] = mode == 2 ? (t0 ? 0.f : v[0]) : -1.f;
            o->t2[k] = t0 ? 0.f : t2;
        }
    }
    return true;
}

// one expert's w2T in the engine layout (codes, then the fp16 d per block: gg_repack of [INTER][D]) -> dst
// (mat_bytes(f2t, INTER, D) bytes); pread of the slice (buf: the caller's scratch), the mapping on a read error
inline void sp_w2t_read(const GgufModel& m, const SpMeta& s, int l, int e, uint8_t* dst, std::vector<uint8_t>& buf) {
    size_t nb = 0;
    const uint8_t* src = m.expert_slice(*s.w2t[l], e, &nb);
    const GgFile& F = m.files()[s.w2t[l]->file];
    const off_t fo = (off_t)(src - F.base);
    buf.resize(nb);
    size_t got = 0;
    while (got < nb) {
        const ssize_t r = pread(F.fd, buf.data() + got, nb - got, fo + (off_t)got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += (size_t)r;
    }
    gg_repack(s.f2t[l], got == nb ? buf.data() : src, INTER, D, dst);
}

// review L6 of the kernel review: the file's norms vs the norms of the w2T bytes (engine layout at p), every 8th neuron
// of expert e of layer l; returns the largest relative difference
inline double sp_norm_check(const SpMeta& s, int l, int e, const uint8_t* p) {
    const XFmt f = s.f2t[l];
    const int nb = D / 256, cb = gg_cbytes(f);
    const uint16_t* ds = (const uint16_t*)(p + (size_t)INTER * nb * cb);
    double mx = 0;
    float y[256];
    for (int i = 0; i < INTER; i += 8) {
        double q = 0;
        for (int t = 0; t < nb; t++) {
            gg_deq_block(f, p + ((size_t)i * nb + t) * cb, gg_h2f(ds[(size_t)i * nb + t]), y);
            for (int c = 0; c < 256; c++) q += (double)y[c] * y[c];
        }
        const double a = std::sqrt(q), b = s.norm[((size_t)l * NE + e) * INTER + i];
        mx = std::max(mx, std::fabs(a - b) / std::max(b, 1e-30));
    }
    return mx;
}

// R8 review M4 (merge review M1): the memory guard gives the w2T arena back before any expert host copy. ent: the
// arena's entries in arena order (cold first, sp_setup; offsets and sizes 4 KB aligned); the covered entries are the
// prefix [0, live). Entries leave from the back of the prefix (resident in VRAM, then the least used: the lane meets them
// least) until `need` bytes are given back: the pointer becomes nullptr (lane_job takes the dense path for that expert)
// and the pages go back to the kernel (MADV_DONTNEED on the private anonymous arena). Call only while the lane is idle
// (between passes). Returns the bytes given back; live shrinks.
struct SpEntry {
    int le;          // l * NE + e
    size_t off, b;   // arena offset and bytes
};
// the arena layout of sp_setup: entry i (expert le_i, xb_i bytes) at the running sum of the earlier entries' sizes,
// each rounded up to 4 KB; returns the entries in arena order, *tot = the arena bytes
inline std::vector<SpEntry> sp_layout(const std::vector<std::pair<int, size_t>>& exb, size_t* tot) {
    std::vector<SpEntry> v;
    size_t o = 0;
    for (const auto& [le, xb] : exb) {
        const size_t b = (xb + 4095) & ~(size_t)4095;
        v.push_back({le, o, b});
        o += b;
    }
    *tot = o;
    return v;
}
inline size_t sp_shed(const std::vector<SpEntry>& ent, int& live, std::vector<const uint8_t*>& w2t, uint8_t* arena,
                      size_t need) {
    size_t got = 0;
    while (live > 0 && got < need) {
        const SpEntry& x = ent[--live];
        w2t[x.le] = nullptr;
        madvise(arena + x.off, x.b, MADV_DONTNEED);
        got += x.b;
    }
    return got;
}

}  // namespace dsv4
