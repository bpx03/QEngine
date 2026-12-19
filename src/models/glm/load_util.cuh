// GLM engine: checkpoint access and upload helpers. Lines 48-210 of src/glm/glm.cu before the split.
// Holds: T_, host_f32, glm_data_file, draft_vocab_path, mem_add, Bump, dalloc, up_f32, cp_rows, up_cols, to8, h2f_, load4, up_rows_f32 and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace glm; not a standalone header.
// ---------------------------------------------------------------- checkpoint access

static SafeTensors* g_st = nullptr;
static const std::string P = "model.language_model.";

static const TensorInfo& T_(const std::string& n) { return g_st->get(n); }
static std::vector<float> host_f32(const std::string& n) {
    const TensorInfo& t = T_(n);
    size_t cnt = 1;
    for (auto d : t.shape) cnt *= d;
    std::vector<float> v(cnt);
    if (t.dtype == "F32") memcpy(v.data(), t.data, cnt * 4);
    else {
        CHECK(t.dtype == "BF16", "%s dtype %s", n.c_str(), t.dtype.c_str());
        const uint16_t* s = (const uint16_t*)t.data;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&v[i], &u, 4);
        }
    }
    return v;
}
// VRAM accounting by kind (per worker thread)
static thread_local std::map<std::string, double>* g_mem = nullptr;
static thread_local const char* g_tag = "other";
// round 21 (review r21b M1): data files next to the library at run time (<root>/build/libqglm.so -> <root>/tools/glm), so a
// build dir that was moved after configuring (dev deploy: dev.new -> dev) still finds them; GLM_SRC_DIR as fallback
std::string glm_data_file(const char* name) {
    Dl_info di;
    if (dladdr((void*)&glm_data_file, &di) && di.dli_fname) {
        std::string p = di.dli_fname;
        for (int up = 0; up < 2 && p.rfind('/') != std::string::npos; up++) p = p.substr(0, p.rfind('/'));
        const std::string f = p + "/tools/glm/" + name;
        if (access(f.c_str(), R_OK) == 0) return f;
    }
    return std::string(GLM_SRC_DIR) + "/tools/glm/" + name;
}
// round 21 [glm-r21-dvbal]: the MTP draft vocabulary (GLM_DRAFT_VOCAB = list of int32 token ids, "0" = full head); default
// the 49K list next to the library when it exists (a missing list is logged once at load)
static std::string draft_vocab_path() {
    if (const char* dv = env_str("GLM_DRAFT_VOCAB")) return dv;
    const std::string d = glm_data_file("draft_vocab_49k.i32");
    return access(d.c_str(), R_OK) == 0 ? d : std::string("0");
}
static void mem_add(double b) { if (g_mem) (*g_mem)[g_tag] += b; }
// bump allocator (prefill sets inside the lent slab tail): base == nullptr -> dry run (size only)
struct Bump {
    bool on = false;
    char* base = nullptr;
    size_t off = 0;
};
static thread_local Bump g_bump;
template <class T>
static T* dalloc(size_t n) {
    void* p = nullptr;
    if (g_bump.on) {
        const size_t o = (g_bump.off + 255) & ~(size_t)255;
        g_bump.off = o + n * sizeof(T) + 16;
        if (!g_bump.base) return (T*)(uintptr_t)(o + 256);  // dry run: never dereferenced
        CUDA_CHECK(cudaMemset(g_bump.base + o, 0, n * sizeof(T)));
        return (T*)(g_bump.base + o);
    }
    mem_add((double)(n * sizeof(T) + 16));
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T) + 16));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return (T*)p;
}
static float* up_f32(const std::vector<float>& v) {
    float* d = dalloc<float>(v.size());
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}
static float* up_f32(const std::string& n) { return up_f32(host_f32(n)); }
// rows [r0, r1) of a BF16 [rows][cols] tensor into dst (row stride cols)
static void cp_rows(bf16* dst, const std::string& n, int r0, int r1) {
    const TensorInfo& t = T_(n);
    CHECK(t.dtype == "BF16" && t.shape.size() >= 2, "%s", n.c_str());
    const size_t cols = t.nbytes / 2 / t.shape[0];
    CUDA_CHECK(cudaMemcpy(dst, t.data + (size_t)r0 * cols * 2, (size_t)(r1 - r0) * cols * 2, cudaMemcpyHostToDevice));
}
// cols [c0, c1) of a BF16 [rows][cols] tensor -> dst [rows][c1 - c0]
static bf16* up_cols(const std::string& n, int c0, int c1) {
    const TensorInfo& t = T_(n);
    CHECK(t.dtype == "BF16" && t.shape.size() == 2, "%s", n.c_str());
    const size_t rows = t.shape[0], cols = t.shape[1];
    bf16* d = dalloc<bf16>(rows * (c1 - c0));
    CUDA_CHECK(cudaMemcpy2D(d, (size_t)(c1 - c0) * 2, t.data + (size_t)c0 * 2, cols * 2, (size_t)(c1 - c0) * 2, rows,
                            cudaMemcpyHostToDevice));
    return d;
}
static W8 to8(bf16* t, int N, int K, bool q4 = false) {
    W8 w;
    w.N = N; w.K = K;
    w.q = dalloc<int8_t>((size_t)N * K);
    w.s = dalloc<float>((size_t)N * (K / 128));
    if (q4) quant4f(t, N, K, w.q, w.s, 0);
    else quant8(t, N, K, w.q, w.s, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(t));
    mem_add(-(double)((size_t)N * K * 2 + 16));
    return w;
}
static float h2f_(uint16_t h) {  // IEEE fp16 -> fp32 (no F16C in this translation unit)
    const uint32_t sg = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = sg;
        else { float f = std::ldexp((float)m, -24); memcpy(&u, &f, 4); u |= sg; }
    } else if (e == 31) u = sg | 0x7F800000u | (m << 13);
    else u = sg | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// round 9: INT4 weight from GPTQ codes (<name>.qcodes int8 [N][K], <name>.qscales fp16 [N][K/128]): parts = (tensor
// base name, row range); columns [c0, c1) of every part (128-aligned); rows padded with zeros to N
static W8 load4(const std::vector<std::tuple<std::string, int, int>>& parts, int N, int c0, int c1) {
    const int K = c1 - c0;
    CHECK(c0 % 128 == 0 && K % 128 == 0, "load4: columns %d..%d", c0, c1);
    std::vector<uint8_t> q((size_t)N * K / 2, 0x00);
    std::vector<float> sc((size_t)N * (K / 128), 0.f);
    int row = 0;
    for (auto& [nm, r0, r1] : parts) {
        const TensorInfo& tq = T_(nm + "qcodes");
        const TensorInfo& ts = T_(nm + "qscales");
        CHECK(tq.dtype == "I8" && ts.dtype == "F16", "load4 %s: %s / %s", nm.c_str(), tq.dtype.c_str(), ts.dtype.c_str());
        const size_t KF = tq.shape[1];
        const int8_t* qs = (const int8_t*)tq.data;
        const uint16_t* ss = (const uint16_t*)ts.data;
        for (int r = r0; r < r1; r++, row++) {
            for (int k = 0; k < K; k += 2) {
                const int a = qs[(size_t)r * KF + c0 + k], b = qs[(size_t)r * KF + c0 + k + 1];
                q[(size_t)row * (K / 2) + k / 2] = (uint8_t)((a & 15) | ((b & 15) << 4));
            }
            for (int g = 0; g < K / 128; g++) sc[(size_t)row * (K / 128) + g] = h2f_(ss[(size_t)r * (KF / 128) + c0 / 128 + g]);
        }
    }
    CHECK(row <= N, "load4: %d rows > %d", row, N);
    W8 w;
    w.N = N; w.K = K;
    w.q4 = dalloc<uint8_t>(q.size());
    CUDA_CHECK(cudaMemcpy(w.q4, q.data(), q.size(), cudaMemcpyHostToDevice));
    w.s = up_f32(sc);
    return w;
}
static float* up_rows_f32(const std::string& n, int r0, int r1) {
    std::vector<float> v = host_f32(n);
    const size_t cols = v.size() / T_(n).shape[0];
    return up_f32(std::vector<float>(v.begin() + (size_t)r0 * cols, v.begin() + (size_t)r1 * cols));
}

// ---------------------------------------------------------------- worker

__global__ void k_gather_rows8(const int8_t* q, const float* sc, const int* rows, int K, int8_t* oq, float* os) {
    const int r = blockIdx.x, src = rows[r];
    for (int i = threadIdx.x; i < K / 16; i += blockDim.x)
        reinterpret_cast<int4*>(oq + (size_t)r * K)[i] = reinterpret_cast<const int4*>(q + (size_t)src * K)[i];
    for (int i = threadIdx.x; i < K / 128; i += blockDim.x) os[(size_t)r * (K / 128) + i] = sc[(size_t)src * (K / 128) + i];
}
static void gather_rows8(const int8_t* q, const float* sc, const int* rows, int n, int K, int8_t* oq, float* os) {
    k_gather_rows8<<<n, 128>>>(q, sc, rows, K, oq, os);
    CUDA_CHECK(cudaGetLastError());
}
