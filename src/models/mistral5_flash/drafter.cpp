#include <chrono>
// Speculative decoding with the MTP drafter: one call per step (verify forward, acceptance, rollback, drafter catch-up
// and the next drafts), greedy or exact speculative sampling, draft length gated by the drafter's confidence.
#include "engine.h"
#include "tier_lane.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace m5 {
namespace {

__attribute__((noinline, target("avx2,fma,f16c")))
int argmax_f_avx2(const float* x, int n) {  // first index of the maximum (AVX2)
    __m256 bv = _mm256_set1_ps(-INFINITY);
    __m256i bi = _mm256_setzero_si256(), ix = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i eight = _mm256_set1_epi32(8);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 gt = _mm256_cmp_ps(v, bv, _CMP_GT_OQ);
        bv = _mm256_blendv_ps(bv, v, gt);
        bi = _mm256_blendv_epi8(bi, ix, _mm256_castps_si256(gt));
        ix = _mm256_add_epi32(ix, eight);
    }
    alignas(32) float vs[8];
    alignas(32) int is[8];
    _mm256_store_ps(vs, bv);
    _mm256_store_si256((__m256i*)is, bi);
    int b = is[0];
    float m = vs[0];
    for (int k = 1; k < 8; k++)
        if (vs[k] > m || (vs[k] == m && is[k] < b)) { m = vs[k]; b = is[k]; }
    for (; i < n; i++) if (x[i] > m) { m = x[i]; b = i; }
    return b;
}
int argmax_f_scalar(const float* x, int n) {
    int b = 0;
    float m = -INFINITY;
    for (int i = 0; i < n; i++) if (x[i] > m) { m = x[i]; b = i; }
    return b;
}
int argmax_f(const float* x, int n) {
    return cpu_use_avx2() ? argmax_f_avx2(x, n) : argmax_f_scalar(x, n);
}

__attribute__((noinline, target("avx2,fma,f16c")))
void cands_avx2(const float* x, int n, float thr, std::vector<int>& out) {  // indices with x >= thr, ascending (AVX2)
    out.clear();
    const __m256 t = _mm256_set1_ps(thr);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), t, _CMP_GE_OQ));
        while (m) { out.push_back(i + __builtin_ctz(m)); m &= m - 1; }
    }
    for (; i < n; i++) if (x[i] >= thr) out.push_back(i);
}
void cands_scalar(const float* x, int n, float thr, std::vector<int>& out) {
    out.clear();
    for (int i = 0; i < n; i++) if (x[i] >= thr) out.push_back(i);
}
void cands(const float* x, int n, float thr, std::vector<int>& out) {
    if (cpu_use_avx2()) cands_avx2(x, n, thr, out);
    else cands_scalar(x, n, thr, out);
}
struct Dist {
    std::vector<int> id;
    std::vector<double> p;
    double prob(int t) const {
        for (size_t i = 0; i < id.size(); i++) if (id[i] == t) return p[i];
        return 0.0;
    }
};
// processed sampling distribution (temperature, min_p, top_p) of logits x, the same as the Python server's
void dist(const float* x, float temp, float top_p, float min_p, Dist& d) {
    const int g = argmax_f(x, VOCAB);
    const float m = x[g];
    const float thr = min_p > 0.f ? m + temp * logf(min_p) : -INFINITY;
    cands(x, VOCAB, thr, d.id);
    d.p.resize(d.id.size());
    for (size_t i = 0; i < d.id.size(); i++) d.p[i] = std::exp(((double)x[d.id[i]] - (double)m) / temp);
    if (top_p < 1.f && d.id.size() > 1) {
        std::vector<int> o(d.id.size());
        std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return d.p[a] > d.p[b]; });
        double tot = 0;
        for (double v : d.p) tot += v;
        const double tgt = top_p * tot;
        double c = 0;
        size_t keep = o.size();
        for (size_t i = 0; i < o.size(); i++) {
            c += d.p[o[i]];
            if (c >= tgt) { keep = i + 1; break; }
        }
        std::vector<int> id2(keep);
        std::vector<double> p2(keep);
        for (size_t i = 0; i < keep; i++) { id2[i] = d.id[o[i]]; p2[i] = d.p[o[i]]; }
        d.id.swap(id2);
        d.p.swap(p2);
    }
    double s = 0;
    for (double v : d.p) s += v;
    for (double& v : d.p) v /= s;
}
// probability of the argmax under the plain softmax (terms below max - 20 ignored: < 2e-9 each)
float top1_prob(const float* x, int g, std::vector<int>& tmp) {
    const float m = x[g];
    cands(x, VOCAB, m - 20.f, tmp);
    double s = 0;
    for (int i : tmp) s += std::exp((double)x[i] - (double)m);
    return (float)(1.0 / s);
}

// Build sampling distribution from exact GPU-gathered candidates (100% bit-identical to full VOCAB scan!)
void dist_from_cands(const std::vector<LogitCand>& vc, float m, float temp, float top_p, Dist& d) {
    d.id.resize(vc.size());
    d.p.resize(vc.size());
    for (size_t i = 0; i < vc.size(); i++) {
        d.id[i] = vc[i].id;
        d.p[i] = std::exp(((double)vc[i].val - (double)m) / temp);
    }
    if (top_p < 1.f && d.id.size() > 1) {
        std::vector<int> o(d.id.size());
        std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return d.p[a] > d.p[b]; });
        double tot = 0;
        for (double v : d.p) tot += v;
        const double tgt = top_p * tot;
        double c = 0;
        size_t keep = o.size();
        for (size_t i = 0; i < o.size(); i++) {
            c += d.p[o[i]];
            if (c >= tgt) { keep = i + 1; break; }
        }
        std::vector<int> id2(keep);
        std::vector<double> p2(keep);
        for (size_t i = 0; i < keep; i++) { id2[i] = d.id[o[i]]; p2[i] = d.p[o[i]]; }
        d.id.swap(id2);
        d.p.swap(p2);
    }
    double s = 0;
    for (double v : d.p) s += v;
    for (double& v : d.p) v /= s;
}
// Fast exact GPU-candidate dist for verify row t (falls back seamlessly to on-demand full D2H if min_p==0 or >LCAND overflow)
void dist_row(Engine* e, int t, float temp, float top_p, float min_p, Dist& d, std::vector<LogitCand>& cbuf) {
    const float margin = min_p > 0.f ? (-temp * logf(min_p)) : 1e9f;
    float m = 0.f;
    double z = 1.0;
    if (row_cands(e, t, margin, cbuf, m, z)) { dist_from_cands(cbuf, m, temp, top_p, d); return; }
    dist(fetch_row_logits(e, t), temp, top_p, min_p, d);
}
// Fast exact GPU-candidate dist for MTP drafter (also computes exact T=1.0 softmax probability of chosen token for calibrated DF_OPT!)
void dist_mtp(Engine* e, float temp, float top_p, float min_p, Dist& d, std::vector<LogitCand>& cbuf, float& max_v, double& z_t1, bool& have_t1) {
    const float margin = min_p > 0.f ? (-temp * logf(min_p)) : 1e9f;
    if (mtp_cands(e, margin, cbuf, max_v, z_t1)) {
        have_t1 = true;
        dist_from_cands(cbuf, max_v, temp, top_p, d);
        return;
    }
    have_t1 = false;
    dist(fetch_mtp_logits(e), temp, top_p, min_p, d);
}
static float env_f(const char* k, float d) { const char* v = getenv(k); return v && *v ? (float)atof(v) : d; }
static int env_i(const char* k, int d) { const char* v = getenv(k); return v && *v ? atoi(v) : d; }

struct SpecState {
    SpecCfg c;
    std::mt19937_64 rng;
    int tok = -1, pos = 0, nd = 0, kmax_eff = 0;
    int d[VMAX - 1] = {};
    Dist q[VMAX - 1], pt;
    std::vector<int> tmp;
    std::vector<LogitCand> cbuf;
    std::vector<double> qdense;
    long long steps = 0, drafted = 0, accepted = 0;
    double t[6] = {};  // seconds: verify forward, host accept/sample, accept(), drafter passes, drafter host, spec_begin
    double u() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
    int pick(const std::vector<int>& id, const std::vector<double>& p, double total) {
        const double r = u() * total;
        double c = 0;
        for (size_t i = 0; i < id.size(); i++) {
            c += p[i];
            if (r < c) return id[i];
        }
        return id.back();
    }
};
SpecState S;

// drafter catch-up over ct (n rows) at slots pos0.. (hidden rows hrow0.. of the last main forward), then chained drafts.
// Supports both flat tau cutoff (tau > 0) and GLM-style Marginal-Cost Speculative Pruning (DF_OPT: tau < 0 or M5_DF_OPT=1):
//   - Pre-launch pruning skips drafter pass j>=1 if even p_j=1.0 cannot beat current expected tok/ms!
//   - Post-draft pruning keeps draft j only if (exp_tok + cum_j) / (cost + t_row) > exp_tok / cost!
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void draft(Engine* e, const int* ct, int n, int pos0, int hrow0) {
    S.nd = 0;
    const bool df_opt = (S.c.tau < 0.f) || (env_i("M5_DF_OPT", 0) != 0);
    const double t_fixed = (double)env_f("M5_DF_FIXED_MS", 7.0f);
    const double t_row = (double)env_f("M5_DF_ROW_MS", 5.2f);
    const double t_draft = (double)env_f("M5_DF_DRAFT_MS", 1.0f);
    double cum = 1.0;
    double exp_tok = 1.0;                      // guaranteed 1 token from main verify row 0
    double cost_cur = t_fixed + t_row + t_draft;  // catch-up pass j=0 always runs
    for (int j = 0; j < S.kmax_eff; j++) {
        // Pre-launch pruning for chained drafts j >= 1: don't even run the drafter if p_j=1.0 can't improve tok/ms!
        if (df_opt && j > 0) {
            const double max_rate = (exp_tok + cum) / (cost_cur + t_draft + t_row);
            const double cur_rate = exp_tok / cost_cur;
            if (max_rate <= cur_rate) break;
            cost_cur += t_draft;
        }
        const double t0 = now_s();
        if (j == 0) mtp_pass(e, ct, n, pos0, hrow0);
        else mtp_pass(e, &S.d[j - 1], 1, pos0 + n - 1 + j, -1);
        const double t1 = now_s();
        S.t[3] += t1 - t0;
        struct Tm { double t1; ~Tm() { S.t[4] += now_s() - t1; } } tm{t1};
        float cf;
        if (S.c.temperature <= 0.f) {  // from the GPU's logit stats (no host scan of the VOCAB logits)
            S.d[j] = mtp_argmax(e);
            cf = (S.c.tau > 0.f || df_opt) ? mtp_top1(e) : 1.f;
        } else {
            float max_v = 0.f;
            double z_t1 = 1.0;
            bool have_t1 = false;
            dist_mtp(e, S.c.temperature, S.c.top_p, S.c.min_p, S.q[j], S.cbuf, max_v, z_t1, have_t1);
            S.d[j] = S.pick(S.q[j].id, S.q[j].p, 1.0);
            const double p_temp = S.q[j].prob(S.d[j]);
            double p_cal = p_temp;
            if (df_opt && have_t1 && z_t1 > 0.0) {
                // Calibrate with exact T=1.0 softmax probability (prevents temp<1 sharpening from over-drafting!)
                for (const auto& c : S.cbuf) {
                    if (c.id == S.d[j]) {
                        const double p_t1 = std::exp((double)c.val - (double)max_v) / z_t1;
                        p_cal = std::min(p_temp, p_t1);
                        break;
                    }
                }
            }
            cf = (float)p_cal;
        }
        cum *= cf;
        if (df_opt) {
            const double next_rate = (exp_tok + cum) / (cost_cur + t_row);
            const double cur_rate = exp_tok / cost_cur;
            if (next_rate <= cur_rate) break;
            exp_tok += cum;
            cost_cur += t_row;
            S.nd = j + 1;
        } else {
            if (S.c.tau > 0.f && cum < S.c.tau) break;
            S.nd = j + 1;
        }
    }
}

}  // namespace

int spec_begin(Engine* e, const SpecCfg& c) {
    S.c = c;
    S.c.kmax = std::max(0, std::min(VMAX - 1, c.kmax));
    // GPU top-K candidates make full VOCAB D2H unnecessary even for T > 0 (exact fallback via fetch_*_logits if needed)
    set_copy_logits(e, false);
    S.rng.seed(c.seed ? c.seed : std::random_device{}());
    S.steps = S.drafted = S.accepted = 0;
    for (double& v : S.t) v = 0;
    const double tb = now_s();
    if (S.qdense.size() != (size_t)VOCAB) S.qdense.assign(VOCAB, 0.0);
    if (S.c.temperature <= 0.f) S.tok = last_argmax(e);
    else {
        dist_row(e, 0, S.c.temperature, S.c.top_p, S.c.min_p, S.pt, S.cbuf);
        S.tok = S.pick(S.pt.id, S.pt.p, 1.0);
    }
    S.pos = position(e);
    S.kmax_eff = (has_mtp(e) && S.pos + 2 * S.c.kmax + 2 < max_ctx(e)) ? S.c.kmax : 0;
    S.nd = 0;
    if (S.kmax_eff > 0) draft(e, &S.tok, 1, S.pos - 1, last_rows(e) - 1);
    S.t[5] += now_s() - tb;
    return S.tok;
}

int spec_step(Engine* e, int* out) {
    const int nd = S.nd;
    int rows[VMAX];
    rows[0] = S.tok;
    for (int j = 0; j < nd; j++) rows[j + 1] = S.d[j];
    const double t0 = now_s();
    if (forward_rows(e, rows, nd + 1, nullptr) < 0) return 0;
    const double t1 = now_s();
    int a = 0, nxt = -1;
    if (S.c.temperature <= 0.f) {
        while (a < nd && row_argmax(e, a) == S.d[a]) a++;
        nxt = row_argmax(e, a);
    } else {
        while (a < nd) {
            dist_row(e, a, S.c.temperature, S.c.top_p, S.c.min_p, S.pt, S.cbuf);
            const double pd = S.pt.prob(S.d[a]), qd = S.q[a].prob(S.d[a]);
            if (qd > 0 && S.u() < std::min(1.0, pd / qd)) { a++; continue; }
            // rejected: the next token from norm(max(0, p - q)) over p's candidates
            const Dist& Q = S.q[a];
            for (size_t i = 0; i < Q.id.size(); i++) S.qdense[Q.id[i]] = Q.p[i];
            std::vector<double> r(S.pt.id.size());
            double sr = 0;
            for (size_t i = 0; i < r.size(); i++) { r[i] = std::max(0.0, S.pt.p[i] - S.qdense[S.pt.id[i]]); sr += r[i]; }
            for (int id : Q.id) S.qdense[id] = 0.0;
            nxt = sr > 0 ? S.pick(S.pt.id, r, sr) : S.pick(S.pt.id, S.pt.p, 1.0);
            break;
        }
        if (nxt < 0) {
            dist_row(e, nd, S.c.temperature, S.c.top_p, S.c.min_p, S.pt, S.cbuf);
            nxt = S.pick(S.pt.id, S.pt.p, 1.0);
        }
    }
    const double t2 = now_s();
    accept(e, a);
    S.t[0] += t1 - t0;
    S.t[1] += t2 - t1;
    S.t[2] += now_s() - t2;
    int n = 0;
    int ct[VMAX];
    for (int j = 0; j < a; j++) { out[n++] = S.d[j]; ct[j] = S.d[j]; }
    out[n++] = nxt;
    ct[a] = nxt;
    S.steps++;
    S.drafted += nd;
    S.accepted += a;
    const int p0 = S.pos;
    S.pos += a + 1;
    S.tok = nxt;
    S.kmax_eff = (has_mtp(e) && S.pos + 2 * S.c.kmax + 2 < max_ctx(e)) ? S.c.kmax : 0;
    S.nd = 0;
    if (S.kmax_eff > 0) draft(e, ct, a + 1, p0, 0);
    return n;
}

void spec_times(Engine*, double* t) {
    for (int i = 0; i < 6; i++) t[i] = S.t[i];
}
void spec_stats(Engine*, long long* steps, long long* drafted, long long* accepted) {
    *steps = S.steps;
    *drafted = S.drafted;
    *accepted = S.accepted;
}

}  // namespace m5
