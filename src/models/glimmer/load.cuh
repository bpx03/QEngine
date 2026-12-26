// Checkpoint -> card. The INT4 rows go through a staging buffer and are repacked on the card (kernels/load_pack.cuh). Included by engine.cu.
#pragma once
#include <fstream>
#include <iterator>
#include "../../common/load_safetensors.h"

namespace gl {

struct Mod { const char *q, *s, *o; int n; };                 // rows of an INT4 module: codes, fp16 scales, fp16 offsets

class Packer {                                               // host rows -> tiles on the card, a slab at a time
public:
    explicit Packer(cudaStream_t s) : s_(s), pin_(pin_alloc<char>(STAGE)), stage_(dev_alloc<char>(STAGE)) {}
    ~Packer() { pin_free(pin_), dev_free(stage_); }
    size_t total = 0;                                        // bytes put on the card
    Mat matrix(const std::vector<Mod>& ms, int K, bool two) {   // modules under each other; two: a pair interleaved by 8 rows (E_GLU, E_SUM)
        int N = 0;
        for (const Mod& m : ms) N += m.n;
        const size_t C = K / 64, G = K / GRP;
        uint8_t* w = dev_alloc<uint8_t>((size_t)N * K / 2);
        uint16_t* sc = dev_alloc<uint16_t>((size_t)N * G * 2);
        float* gr = dev_alloc<float>(N);
        total += (size_t)N * K / 2 + (size_t)N * G * 4 + N * 4;
        const size_t row = K / 2 + G * 4;
        const int step = (int)(STAGE / row) / 32 * 32;        // rows of a slab
        for (int r0 = 0; r0 < N; r0 += step) {
            const int nr = std::min(step, N - r0);
            PackSrc p{};
            p.glu = two;
            size_t at = 0;
            int left = nr, skip = r0, k = 0;
            for (size_t i = 0; i < ms.size(); i++) {          // rows of module i in this slab
                int a, n;
                if (two) a = r0 / 2, n = nr / 2;
                else {
                    if (skip >= ms[i].n) { skip -= ms[i].n; continue; }
                    a = skip, n = std::min(left, ms[i].n - skip), skip = 0, left -= n;
                    if (!n) continue;
                }
                const size_t qb = (size_t)n * K / 2, sb = (size_t)n * G * 2;
                memcpy(pin_ + at, ms[i].q + (size_t)a * K / 2, qb), p.q[k] = (uint8_t*)stage_ + at, at += qb;
                memcpy(pin_ + at, ms[i].s + (size_t)a * G * 2, sb), p.s[k] = (__half*)(stage_ + at), at += sb;
                memcpy(pin_ + at, ms[i].o + (size_t)a * G * 2, sb), p.o[k] = (__half*)(stage_ + at), at += sb;
                p.n[k++] = n;
            }
            GL_CK(cudaMemcpyAsync(stage_, pin_, at, cudaMemcpyHostToDevice, s_));
            k_pack<<<nr / 16, 256, 0, s_>>>(p, K, w + (size_t)r0 / 16 * C * 512, sc + (size_t)r0 / 16 * G * 32, gr + r0);
            GL_CK(cudaStreamSynchronize(s_));                // the staging buffer is used again
        }
        return Mat{(const uint4*)w, (const uint2*)sc, gr, N, K};
    }
    Mat int4(const TensorInfo& t) {                          // a bf16 matrix rounded to INT4 (format.h)
        const int n = (int)t.shape.at(0), K = (int)t.shape.at(1);
        Int4Rows r(n, K);
        const uint16_t* w = (const uint16_t*)t.data;
        for (int i = 0; i < n; i++) for (int g = 0; g < K / GRP; g++) {
            float v[GRP];
            for (int k = 0; k < GRP; k++) v[k] = bits_f((uint32_t)w[(size_t)i * K + g * GRP + k] << 16);
            r.put(i, g, v);
        }
        return matrix({{(const char*)r.q.data(), (const char*)r.s.data(), (const char*)r.o.data(), n}}, K, false);
    }
    // a bf16 matrix as INT8 (one scale per row and 256 columns) in two matrices of 4 bits: 16 (high - 8) + low
    Mat int8(const TensorInfo& t) {
        const int n = (int)t.shape.at(0), K = (int)t.shape.at(1), G = K / GRP;
        std::vector<uint8_t> q[2] = {std::vector<uint8_t>((size_t)n * K / 2), std::vector<uint8_t>((size_t)n * K / 2)};
        std::vector<uint16_t> s[2] = {std::vector<uint16_t>((size_t)n * G), std::vector<uint16_t>((size_t)n * G)}, o[2] = {std::vector<uint16_t>((size_t)n * G, f2h(-8.f)), std::vector<uint16_t>((size_t)n * G, 0)};
        const uint16_t* w = (const uint16_t*)t.data;
        for (int r = 0; r < n; r++)
            for (int g = 0; g < G; g++) {
                float v[GRP], m = 0.f;
                for (int i = 0; i < GRP; i++) v[i] = bits_f((uint32_t)w[(size_t)r * K + g * GRP + i] << 16), m = std::max(m, fabsf(v[i]));
                const float e = std::max(m / 127.f, 0x1p-14f), sc = h2f(f2h(bits_f((f_bits(e) + 0x1fffu) & ~0x1fffu)));   // up to fp16's 11 bits
                s[0][(size_t)r * G + g] = f2h(sc * 16.f), s[1][(size_t)r * G + g] = f2h(sc);
                for (int i = 0; i < GRP; i++) {
                    const int c = std::clamp((int)lrintf(v[i] / sc), -127, 127) + 128;
                    const size_t k = (size_t)r * K + g * GRP + i;
                    q[0][k / 2] |= (c >> 4) << (4 * (k & 1)), q[1][k / 2] |= (c & 15) << (4 * (k & 1));
                }
            }
        return matrix({{(char*)q[0].data(), (char*)s[0].data(), (char*)o[0].data(), n}, {(char*)q[1].data(), (char*)s[1].data(), (char*)o[1].data(), n}}, K, true);
    }
private:
    static constexpr size_t STAGE = 96u << 20;
    cudaStream_t s_;
    char *pin_, *stage_;
};

static Mod int4_module(const SafeTensors& st, const std::string& n, int rows, int k) {
    auto at = [&](const std::string& t, long long cols) {
        const TensorInfo& i = st.get(t);
        if (i.shape.size() != 2 || i.shape[0] != rows || i.shape[1] != cols) throw std::runtime_error(t + ": unexpected shape");
        return i.data;
    };
    return {at(n + ".weight_packed", k / 2), at(n + ".weight_scale", k / GRP), at(n + ".weight_offset", k / GRP), rows};
}
static Mod half(const Mod& m, int i) {                       // the rows of one K/V head (columns: HID)
    const size_t r = (size_t)i * m.n / 2;
    return {m.q + r * HID / 2, m.s + r * (HID / GRP) * 2, m.o + r * (HID / GRP) * 2, m.n / 2};
}
static Mod some(const Mod& m, int r0, int n, int K) { return {m.q + (size_t)r0 * K / 2, m.s + (size_t)r0 * (K / GRP) * 2, m.o + (size_t)r0 * (K / GRP) * 2, n}; }   // rows [r0, r0 + n)
// a matrix of N rows of which only those from r0 on that `m` holds are on the card: rows_of finds them at their numbers
static Mat rows_from(const Mat& m, int r0, int N) { return {m.w - (size_t)(r0 / 16) * (m.K / 64) * 32, m.sc - (size_t)(r0 / 16) * (m.K / GRP) * 8, m.grid - r0, N, m.K}; }
static float* norm_weight(const SafeTensors& st, const std::string& n, int size, float add) {   // bf16 vector as fp32, + add; one of HID values in the order f32_at
    const TensorInfo& t = st.get(n);
    if (t.nbytes != (size_t)size * 2) throw std::runtime_error(n + ": unexpected size");
    std::vector<float> v(size);
    for (int i = 0; i < size; i++) v[size == HID ? f32_at(i) : i] = bits_f((uint32_t)((const uint16_t*)t.data)[i] << 16) + add;
    float* d = dev_alloc<float>(size);
    GL_CK(cudaMemcpy(d, v.data(), (size_t)size * 4, cudaMemcpyHostToDevice));
    return d;
}
template <class T> static T* host_copy(const TensorInfo& t) { char* p = pin_alloc<char>(t.nbytes); memcpy(p, t.data, t.nbytes); return reinterpret_cast<T*>(p); }

// The constants the kernels are built with against the checkpoint's config.json: another model of the same shapes would run, and be wrong
static void check_config(const std::string& file) {
    std::ifstream f(file);
    const std::string text((std::istreambuf_iterator<char>(f)), {});
    if (text.empty()) throw std::runtime_error(file + ": missing");
    const Json j = Json::parse(text), &t = j.has("text_config") ? j["text_config"] : j;
    auto want = [&](const Json& o, const char* k, double v) { if (fabs(o[k].num - v) > 1e-9 * fabs(v)) throw std::runtime_error(file + ": " + k + " is " + std::to_string(o[k].num) + ", this engine is built for " + std::to_string(v)); };
    want(t, "hidden_size", HID), want(t, "intermediate_size", FFN), want(t, "num_hidden_layers", LAYERS), want(t, "num_attention_heads", HEADS), want(t, "num_key_value_heads", KV_HEADS), want(t, "vocab_size", VOCAB);
    want(t, "head_dim", HD), want(t, "sliding_window", WINDOW), want(t, "rms_norm_eps", 1e-5), want(t, "post_norm_eps", 1e-8), want(t, "final_logit_softcapping", SOFTCAP);
    want(t, "output_multiplier", 0.19611613513818404), want(t, "qk_scale_factor", 3.87), want(t["rope_parameters"], "rope_theta", ROPE_THETA);
    for (int l = 0; l < LAYERS; l++) if ((t["layer_types"][l].str == "full_attention") != is_global(l)) throw std::runtime_error(file + ": layer " + std::to_string(l) + " is of the other attention type");
}

// OpenUncensored abliteration_edit.safetensors: V.layers.<l>.{attn,mlp}.{V,s} -> per-layer unit FP32 vectors in f32_at order
struct AblationSpec {
    std::vector<float> att[LAYERS], ffn[LAYERS];
    float att_s[LAYERS] = {}, ffn_s[LAYERS] = {};
    int att_active = 0, ffn_active = 0;
};
static AblationSpec load_ablation_spec(const std::string& path) {
    std::string why;
    if (!SafeTensors::usable(path, &why)) throw std::runtime_error("ablation " + path + ": " + why);
    SafeTensors ab;
    ab.open(path);
    static constexpr const char kPre[] = "V.layers.";
    constexpr size_t kPreLen = sizeof(kPre) - 1;
    for (const auto& [name, _] : ab.tensors()) {
        if (name.compare(0, kPreLen, kPre) != 0) continue;
        const size_t d1 = name.find('.', kPreLen), d2 = d1 == std::string::npos ? d1 : name.find('.', d1 + 1);
        if (d1 == std::string::npos || d1 == kPreLen || d2 == std::string::npos || d2 == d1 + 1 || d2 + 1 >= name.size())
            throw std::runtime_error("ablation " + path + ": unexpected tensor name '" + name + "'");
        if (d1 - kPreLen > 1 && name[kPreLen] == '0')
            throw std::runtime_error("ablation " + path + ": non-canonical layer index in '" + name + "'");
        long l = 0;
        for (size_t i = kPreLen; i < d1; i++) {
            if (name[i] < '0' || name[i] > '9') throw std::runtime_error("ablation " + path + ": bad layer index in '" + name + "'");
            l = l * 10 + (name[i] - '0');
            if (l >= LAYERS) throw std::runtime_error("ablation " + path + ": layer out of range in '" + name + "'");
        }
        const std::string sub = name.substr(d1 + 1, d2 - d1 - 1), fld = name.substr(d2 + 1);
        if ((sub != "attn" && sub != "mlp") || (fld != "V" && fld != "s"))
            throw std::runtime_error("ablation " + path + ": unexpected tensor name '" + name + "'");
    }
    AblationSpec out;
    auto read_sub = [&](int l, const char* kind, std::vector<float>& dst, float& sc) -> bool {
        const std::string pre = "V.layers." + std::to_string(l) + "." + kind;
        const bool hv = ab.has(pre + ".V"), hs = ab.has(pre + ".s");
        if (!hv && !hs) return false;
        if (hv != hs) throw std::runtime_error("ablation " + path + ": " + pre + " missing matching " + (hv ? ".s" : ".V"));
        const TensorInfo& ts = ab.get(pre + ".s");
        const bool s_ok = ts.dtype == "F32" && (ts.shape.empty() || (ts.shape.size() == 1 && ts.shape[0] == 1)) && ts.nbytes == 4;
        if (!s_ok) throw std::runtime_error("ablation " + path + ": " + pre + ".s must be scalar F32");
        float sv = 0.f;
        memcpy(&sv, ts.data, 4);
        if (!std::isfinite(sv)) throw std::runtime_error("ablation " + path + ": " + pre + ".s is not finite");
        const TensorInfo& tv = ab.get(pre + ".V");
        const bool v_ok = tv.dtype == "F32" && ((tv.shape.size() == 1 && tv.shape[0] == HID) || (tv.shape.size() == 2 && tv.shape[0] == HID && tv.shape[1] == 1)) && tv.nbytes == (size_t)HID * 4;
        if (!v_ok) throw std::runtime_error("ablation " + path + ": " + pre + ".V must be F32 [" + std::to_string(HID) + "] or [" + std::to_string(HID) + ", 1]");
        std::vector<float> raw(HID);
        memcpy(raw.data(), tv.data, (size_t)HID * 4);
        double n2 = 0.0;
        for (int i = 0; i < HID; i++) {
            if (!std::isfinite(raw[i])) throw std::runtime_error("ablation " + path + ": " + pre + ".V has non-finite value");
            n2 += (double)raw[i] * (double)raw[i];
        }
        if (sv == 0.f) return false;
        const double nrm = std::sqrt(n2);
        if (!(nrm > 0.0) || !std::isfinite(nrm)) throw std::runtime_error("ablation " + path + ": " + pre + ".V has zero norm");
        dst.resize(HID);
        for (int i = 0; i < HID; i++) dst[f32_at(i)] = (float)((double)raw[i] / nrm);
        sc = sv;
        return true;
    };
    for (int l = 0; l < LAYERS; l++) {
        if (read_sub(l, "attn", out.att[l], out.att_s[l])) out.att_active++;
        if (read_sub(l, "mlp", out.ffn[l], out.ffn_s[l])) out.ffn_active++;
    }
    if (!out.att_active && !out.ffn_active)
        throw std::runtime_error("ablation " + path + ": no active V.layers.<l>.{attn,mlp} entries");
    return out;
}

void Engine::Impl::load(Card& c) {
    check_config(cfg.model + "/config.json");
    std::unique_ptr<AblationSpec> abl;
    if (!cfg.ablate.empty()) abl = std::make_unique<AblationSpec>(load_ablation_spec(cfg.ablate));
    SafeTensors st;
    for (int i = 1; i <= 3; i++) st.open(cfg.model + "/model-0000" + std::to_string(i) + "-of-00004.safetensors");
    const std::string P = "model.language_model.";
    Packer pk(c.s);
    auto mod = [&](const std::string& n, int rows, int k) { return int4_module(st, n, rows, k); };
    for (int l = 0; l < LAYERS; l++) {
        const std::string b = P + "layers." + std::to_string(l) + ".", a = b + "self_attn.", f = b + "mlp.";
        Layer y;
        const Mod q = mod(a + "q_proj", 4096, HID), k = mod(a + "k_proj", 256, HID), v = mod(a + "v_proj", 256, HID), g = mod(a + "gate_proj", 4096, HID);
        const Mod o = mod(a + "o_proj", HID, 4096), fg = mod(f + "gate_proj", FFN, HID), fu = mod(f + "up_proj", FFN, HID), dn = mod(f + "down_proj", HID, FFN);
        if (c.whole) {
            y.qkvg = pk.matrix({half(g, 0), half(q, 0), half(k, 0), half(v, 0), half(k, 1), half(v, 1), half(q, 1), half(g, 1)}, HID, false);   // the order of RAW (config.h)
            y.o = pk.matrix({o}, 4096, false), y.glu = pk.matrix({fg, fu}, HID, true), y.down = pk.matrix({dn}, FFN, false);
        } else {                                             // its K/V head and its shares
            if (c.nkv && !c.kv0) y.qkvg = rows_from(pk.matrix({half(g, 0), half(q, 0), half(k, 0), half(v, 0)}, HID, false), 0, RAW);
            else if (c.nkv) y.qkvg = rows_from(pk.matrix({half(k, 1), half(v, 1), half(q, 1), half(g, 1)}, HID, false), RAW_H, RAW);
            const int r = c.rank, o0 = shares.o[r] * 16, on = shares.o[r + 1] * 16 - o0, g0 = shares.glu[r] * 16, gn = shares.glu[r + 1] * 16 - g0, d0 = shares.down[r] * 16, n = shares.down[r + 1] * 16 - d0;
            y.o = rows_from(pk.matrix({some(o, o0, on, 4096)}, 4096, false), o0, HID);
            y.glu = rows_from(pk.matrix({some(fg, g0, gn, HID), some(fu, g0, gn, HID)}, HID, true), 2 * g0, 2 * FFN);
            y.down = rows_from(pk.matrix({some(dn, d0, n, FFN)}, FFN, false), d0, HID);
        }
        y.in = norm_weight(st, b + "input_layernorm.weight", HID, 1.f), y.post_att = norm_weight(st, b + "post_attention_layernorm.weight", HID, 1.f);
        y.pre_ffn = norm_weight(st, b + "pre_feedforward_layernorm.weight", HID, 1.f), y.post_ffn = norm_weight(st, b + "post_feedforward_layernorm.weight", HID, 1.f);
        if (abl) {
            if (!abl->att[l].empty()) {
                float* d = dev_alloc<float>(HID);
                GL_CK(cudaMemcpy(d, abl->att[l].data(), (size_t)HID * 4, cudaMemcpyHostToDevice));
                y.abl_att = d, y.abl_att_s = abl->att_s[l];
            }
            if (!abl->ffn[l].empty()) {
                float* d = dev_alloc<float>(HID);
                GL_CK(cudaMemcpy(d, abl->ffn[l].data(), (size_t)HID * 4, cudaMemcpyHostToDevice));
                y.abl_ffn = d, y.abl_ffn_s = abl->ffn_s[l];
            }
        }
        c.layers.push_back(y);
    }
    if (abl && !c.rank)
        fprintf(stderr, "[glimmer] ablation: %d attn, %d mlp layers active (%.2f MB)\n",
                abl->att_active, abl->ffn_active, (double)(abl->att_active + abl->ffn_active) * HID * 4 / 1e6);
    const Mod head = mod("lm_head", VOCAB, HID);
    const int h0 = ng > 1 ? shares.head[c.rank] : 0, hn = ng > 1 ? shares.head[c.rank + 1] - h0 : VOCAB;
    c.head = rows_from(pk.matrix({some(head, h0, hn, HID)}, HID, false), h0, VOCAB);   // its slice of the vocabulary
    c.final_norm = norm_weight(st, P + "norm.weight", HID, 0.f);
    // the embedding stays in host memory: a step reads 3.4 KB per row of it
    int4_module(st, P + "embed_tokens", VOCAB, HID);
    if (!c.rank) c.emb = {host_copy<uint8_t>(st.get(P + "embed_tokens.weight_packed")), host_copy<__half>(st.get(P + "embed_tokens.weight_scale")), host_copy<__half>(st.get(P + "embed_tokens.weight_offset")), nullptr, true};
    if (!c.rank) slabs = pin_alloc<const void* const*>(1), *slabs = nullptr, c.emb.slabs = slabs;
    const size_t target = pk.total;
    load_drafter(c, pk);
    fprintf(stderr, "[glimmer] weights on card %d: %.2f GB, drafter %.2f GB\n", c.dev, target / 1e9, (pk.total - target) / 1e9);
}

}  // namespace gl
