// GLM decode step: sampling. Lines 2005-2083 of src/glm/glm_step.cu before the split.
// Holds: Engine::set_sampling, truncate_dist, Engine::row_dist, Engine::full_dist, Engine::sample_from.
// A piece of step.cu, included there inside namespace glm after step_release.cuh; not a standalone header.
// ---------------------------------------------------------------- sampling

void Engine::set_sampling(float T, float top_p, int top_k, float min_p, unsigned long long seed) {
    samp_T = T > 0 ? T : 0.f;
    samp_top_p = top_p > 0 && top_p < 1 ? top_p : 1.f;
    samp_top_k = top_k > 0 ? top_k : 0;
    samp_min_p = min_p > 0 ? min_p : 0.f;
    if (h_invT) *h_invT = samp_T > 0 ? 1.f / samp_T : 1.f;
    srng.seed(seed ? seed : std::random_device{}());
}
// candidates sorted by logit desc (cl, ci), global max M and partition Z at 1/T -> truncated, renormalised p
static void truncate_dist(const std::vector<std::pair<float, int>>& c, double M, double Z, float invT, int top_k,
                          float top_p, float min_p, std::vector<int>& tok, std::vector<double>& p) {
    tok.clear(); p.clear();
    size_t n = c.size();
    if (top_k > 0) n = std::min(n, (size_t)top_k);
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        const double q = std::exp(((double)c[i].first - M) * invT) / Z;
        tok.push_back(c[i].second); p.push_back(q); s += q;
    }
    for (auto& q : p) q /= s;
    if (top_p < 1) {
        double cum = 0;
        size_t k = 0;
        while (k < p.size()) { cum += p[k++]; if (cum >= top_p) break; }
        tok.resize(k); p.resize(k);
    }
    if (min_p > 0 && !p.empty()) {
        const double th = min_p * p[0];
        size_t k = 1;
        while (k < p.size() && p[k] >= th) k++;
        tok.resize(k); p.resize(k);
    }
    s = 0;
    for (auto q : p) s += q;
    for (auto& q : p) q /= s;
}
void Engine::row_dist(int j, std::vector<int>& tok, std::vector<double>& p) {
    const float invT = 1.f / samp_T;
    double M = -1e300;
    for (int r = 0; r < ngpu; r++) M = std::max(M, (double)h_tk[r * MR + j].mx);
    double Z = 0;
    std::vector<std::pair<float, int>> c;
    for (int r = 0; r < ngpu; r++) {
        const TopK& t = h_tk[r * MR + j];
        Z += (double)t.se * std::exp(((double)t.mx - M) * invT);
        for (int k = 0; k < TKC; k++) c.push_back({t.v[k], t.i[k] + W[r]->p.v0});
    }
    std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    truncate_dist(c, M, Z, invT, samp_top_k, samp_top_p, samp_min_p, tok, p);
}
void Engine::full_dist(const float* lg, std::vector<int>& tok, std::vector<double>& p) {
    const float invT = 1.f / samp_T;
    double M = -1e300;
    for (int i = 0; i < VOCAB; i++) M = std::max(M, (double)lg[i]);
    double Z = 0;
    for (int i = 0; i < VOCAB; i++) Z += std::exp(((double)lg[i] - M) * invT);
    std::vector<std::pair<float, int>> c(VOCAB);
    for (int i = 0; i < VOCAB; i++) c[i] = {lg[i], i};
    const int k = std::min(VOCAB, std::max(TKC, samp_top_k));
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    c.resize(k);
    truncate_dist(c, M, Z, invT, samp_top_k, samp_top_p, samp_min_p, tok, p);
}
int Engine::sample_from(const std::vector<int>& tok, const std::vector<double>& p, int exclude) {
    double s = 0;
    for (size_t i = 0; i < tok.size(); i++) if (tok[i] != exclude) s += p[i];
    if (s <= 0) return exclude >= 0 ? exclude : (tok.empty() ? 0 : tok[0]);
    std::uniform_real_distribution<double> U(0.0, s);
    double u = U(srng);
    for (size_t i = 0; i < tok.size(); i++) {
        if (tok[i] == exclude) continue;
        if ((u -= p[i]) <= 0) return tok[i];
    }
    for (size_t i = tok.size(); i-- > 0;) if (tok[i] != exclude) return tok[i];
    return exclude;
}

