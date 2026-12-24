// The directions of the cheap draft head from the weights alone: where the output of the MTP layer can lie. Piece of engine.cu, used by load() when no file is given.
// S = D (sum over the matrices X that write into the layer's residual of X X^T / |X|^2) D, D the weight of mtp_norm; its DR main directions by subspace iteration from random vectors.
// Directions from the drafter's own outputs (a file, m5_draft.py basis) are about 1 % faster:, M4c.
template <int = 0> __global__ void k_basis_mul(const bf16* x, int rows, int cols, bool tr, const float* b, float* y, float f) {   // y += f X b, or f X^T b; b, y: [.][DR]. A block per row of y, a thread per column
    const int r = blockIdx.x, t = threadIdx.x, n = tr ? rows : cols;
    float s = 0.f;
    for (int k = 0; k < n; k++) s += lo(x[tr ? (size_t)k * cols + r : (size_t)r * cols + k]) * b[(size_t)k * DR + t];
    y[(size_t)r * DR + t] += f * s;
}
// columns of v [H][DR] orthonormal, in their order (Cholesky of the Gram matrix)
static void basis_ortho(std::vector<float>& v) {
    std::vector<double> G((size_t)DR * DR, 0.), L((size_t)DR * DR, 0.);
    par(16, [&](int p) { for (int i = p; i < DR; i += 16) for (int k = 0; k < H; k++) { const double a = v[(size_t)k * DR + i]; for (int j = 0; j <= i; j++) G[(size_t)i * DR + j] += a * v[(size_t)k * DR + j]; } });
    for (int i = 0; i < DR; i++) for (int j = 0; j <= i; j++) {
        double s = G[(size_t)i * DR + j];
        for (int k = 0; k < j; k++) s -= L[(size_t)i * DR + k] * L[(size_t)j * DR + k];
        MCHECK(i != j || s > 0, "draft head: no %d independent directions", DR);
        L[(size_t)i * DR + j] = i == j ? std::sqrt(s) : s / L[(size_t)j * DR + j];
    }
    par(16, [&](int p) {
        for (int k = p; k < H; k += 16) {                // row k of V L^-T
            float* q = &v[(size_t)k * DR];
            for (int i = 0; i < DR; i++) { double s = q[i]; for (int j = 0; j < i; j++) s -= L[(size_t)i * DR + j] * q[j]; q[i] = (float)(s / L[(size_t)i * DR + i]); }
        }
    });
}
static std::vector<bf16> mtp_directions(const SafeTensors& st) {   // [DR][H]
    const Ckpt ck{st};
    const std::string p = "mtp_layers.0.";
    const struct { std::string name; int cols; } X[4] = {{"mtp_linear.weight", 2 * H}, {p + "attention.wo.weight", 4096}, {p + "shared_experts.w2.weight", 4096}, {p + "routed_expert_up_proj.weight", LAT}};
    const auto d = ck.f32("mtp_norm.weight", H);
    const size_t vb = (size_t)H * DR * 4, tb = (size_t)2 * H * DR * 4;
    struct Tmp { std::vector<void*> p; void* get(size_t n) { void* q = nullptr; CU(cudaMalloc(&q, n)); p.push_back(q); return q; } ~Tmp() { for (void* q : p) cudaFree(q); } } tmp;
    bf16* x[4]; float f[4];
    float *V = (float*)tmp.get(vb), *Y = (float*)tmp.get(vb), *T = (float*)tmp.get(tb);
    for (int i = 0; i < 4; i++) {
        const TensorInfo& t = ck.get(X[i].name, "BF16", {H, X[i].cols});
        x[i] = (bf16*)tmp.get(t.nbytes);
        CU(cudaMemcpy(x[i], t.data, t.nbytes, cudaMemcpyHostToDevice));
        const bf16* w = (const bf16*)t.data;
        double s = 0;
        for (size_t k = 0; k < (size_t)H * X[i].cols; k += 7) { const uint32_t u = (uint32_t)w[k] << 16; float v; memcpy(&v, &u, 4); s += (double)v * v * 7; }
        f[i] = (float)(1 / s);
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    std::vector<float> v((size_t)H * DR);
    for (float& z : v) z = g(rng);
    auto scale = [&] { for (int k = 0; k < H; k++) for (int j = 0; j < DR; j++) v[(size_t)k * DR + j] *= d[k]; };
    for (int it = 0; it < 6; it++) {                     // more change nothing in the drafts
        basis_ortho(v), scale();
        CU(cudaMemcpy(V, v.data(), vb, cudaMemcpyHostToDevice));
        CU(cudaMemset(Y, 0, vb));
        for (int i = 0; i < 4; i++) {
            CU(cudaMemset(T, 0, tb));
            k_basis_mul<><<<X[i].cols, DR>>>(x[i], H, X[i].cols, true, V, T, 1.f);
            k_basis_mul<><<<H, DR>>>(x[i], H, X[i].cols, false, T, Y, f[i]);
            CU(cudaGetLastError());
        }
        CU(cudaMemcpy(v.data(), Y, vb, cudaMemcpyDeviceToHost));
        scale();
    }
    basis_ortho(v);
    std::vector<bf16> u((size_t)DR * H);
    for (int k = 0; k < H; k++) for (int j = 0; j < DR; j++) { uint32_t w; memcpy(&w, &v[(size_t)k * DR + j], 4); u[(size_t)j * H + k] = (bf16)((w + 0x8000u) >> 16); }
    return u;
}
