// The attention of the drafter's pass of Muse Glimmer 1.5 with nine to twelve conversations in it (GLIMMER_DRAFT_PACK), on the CPU: the kernel's own source (kernels/attention.cuh, tests/cuda_host)
// with the plan the engine makes. Blocks of 5 to 7 rows have 20 to 28 query rows a K/V head: the last row tile is not full, which no other launch of this engine has. No GPU:
//   F="-std=c++20 -O2 -w -no-pie -mf16c -mfma -ffp-contract=off"; g++ $F -Itests/cuda_host -o /tmp/gdh tests/glimmer_draft_host.cpp && /tmp/gdh
// 1. Every row of a packed pass is what the same block gives alone, and near the softmax in double precision, whatever the query buffer held before (zeros, random bytes, NaN scales).
// 2. Nothing is written for rows that are not there.
#include <cuda_runtime.h>
#include "../src/models/glimmer/kernels/attention.cuh"
#include "../src/models/glimmer/drafter_tree.h"

using namespace gl;
constexpr int NK = 2, PER = 4, SM = 12, QCAP = 64, MAXT = 64, LDX = (NK * PER + 2 * NK) * HD;   // two of the eight K/V heads (as a card of three has); a block of the last stage keeps 4 row tiles
static int bad = 0;
#define CHECK(ok, ...) do { if (!(ok)) { if (++bad < 40) printf(__VA_ARGS__); } } while (0)

static void fill_row(int conv, int pos, bool block, float (&o)[NK * PER + 2 * NK][HD]) {   // q [NK * PER], k [NK], v [NK] of a token; the block's own rows differ from the text's
    std::mt19937 r(pos * 7919u + conv * 104729u + block * 13u);
    auto u = [&] { return (int)(r() >> 8) * (1.f / (1 << 23)) - 1.f; };
    for (int p = 0; p < NK * PER + 2 * NK; p++) for (int d = 0; d < HD; d++) o[p][d] = __uint_as_float((uint32_t)__float2bfloat16_rn((u() + u()) + (p < NK * PER + NK ? 0.5f * sinf(d * (1.f + (pos >> 5) % 5)) : 0.f)).x << 16);
}
struct Conv { std::vector<uint32_t> ring; int pos; };
struct World {
    std::vector<uint16_t> x, y; std::vector<char> pool, q8, part, fold; std::vector<float> qs, amax, ys; std::vector<int8_t> yq;
    std::vector<Conv> conv;
    AttP a{};
    explicit World(const std::vector<int>& at) {
        x.resize((size_t)1024 * LDX), y.resize((size_t)MAXT * NK * PER * HD), pool.resize(at.size() * NK * PAGE_B), q8.resize((size_t)NK * QCAP * 2048), part.resize((size_t)MAX_PARTS * PART_B), fold.resize(fold_bytes(SM));
        qs.resize((size_t)NK * QCAP * 16), amax.resize(1024), ys.resize((size_t)(NK * PER / 2) * MAXT), yq.resize((size_t)MAXT * NK * PER * HD);
        for (size_t i = 0; i < at.size(); i++) conv.push_back({{(uint32_t)(2 * i), (uint32_t)(2 * i + 1)}, at[i]});
        a.x = (const bf16*)x.data(), a.ldx = LDX, a.kv0 = 0, a.nkv = NK, a.layer = 0, a.pool = pool.data(), a.q8 = q8.data(), a.qs = qs.data(), a.qcap = QCAP, a.part = part.data(), a.fold = fold.data();
        a.y = (bf16*)y.data(), a.ldy = NK * PER * HD, a.amax = amax.data(), a.yq = yq.data(), a.ys = ys.data(), a.lds = MAXT, a.qscale = A_LOG, a.gate = false;
        for (int i = 0; i < NK; i++) a.at.q[i] = (uint8_t)(i * PER), a.at.k[i] = (uint8_t)(NK * PER + i), a.at.v[i] = (uint8_t)(NK * PER + NK + i);
        for (size_t i = 0; i < conv.size(); i++) for (int p = std::max(0, conv[i].pos - WINDOW - 64); p < conv[i].pos; p += 256) {   // the context rows: K and V only
            std::vector<AttRun> r{{(uint64_t)conv[i].ring.data(), 0, p, std::min(256, conv[i].pos - p)}};
            launch(r, {(int)i}, false, true);
        }
    }
    AttPlan launch(const std::vector<AttRun>& runs, const std::vector<int>& who, bool dec, bool store) {
        AttP b = a;
        b.d = {store ? 0 : NK * PER, NK, PER};
        const AttPlan p = att_plan(runs, {NK * PER, NK, PER}, SM, false, dec, MAX_PARTS);
        std::vector<int> off = p.off;
        if (store) std::fill(off.begin(), off.begin() + SM + 2, 0);
        const auto tok = att_tokens(runs, b.d, [](int, int, int) { return 0u; });
        std::vector<float4> rope;
        float f[NK * PER + 2 * NK][HD];
        for (size_t t = 0, r = 0, in = 0; t < tok.size(); t++) {
            fill_row(who[r], tok[t].pos, !store, f);
            for (int q = 0; q < NK * PER + 2 * NK; q++) for (int d = 0; d < HD; d++) x[t * LDX + q * HD + d] = __float2bfloat16_rn(f[q][d]).x;
            for (int i = 0; i < 32; i++) { const float u = tok[t].pos * powf(500000.f, -4.f * i / HD), v = tok[t].pos * powf(500000.f, -(4.f * i + 2) / HD); rope.push_back({cosf(u), sinf(u), cosf(v), sinf(v)}); }
            if (++in == (size_t)runs[r].n) in = 0, r++;
        }
        b.off = off.data(), b.seg = p.seg.data(), b.split = p.split.data(), b.tok = tok.data(), b.rope = rope.data(), b.twice = nullptr;
        onhost::Report rep;
        static unsigned seed = 1;
        const bool ok = onhost::launch(SM, A_TH<false>, [&] { if (dec) k_attention<false, true>(b); else k_attention<false, false>(b); }, rep, false, seed++);
        CHECK(ok, "the launch did not end: %s\n", rep.fault.c_str());
        return p;
    }
    // what the query buffer holds from launches before. 0: zeros, 1: random codes and scales, 2: scales that are no numbers
    void soil(int kind) {
        std::mt19937 r(kind);
        for (char& c : q8) c = kind ? (char)r() : 0;
        for (float& s : qs) s = kind == 2 ? NAN : kind ? ldexpf(1.f, (int)(r() % 40) - 20) : 0.f;
    }
    struct Out { std::vector<uint16_t> y; std::vector<int8_t> q; std::vector<float> am, s; };
    Out pass(const std::vector<int>& who, int B, bool dec) {
        std::vector<AttRun> runs;
        for (int i : who) runs.push_back({(uint64_t)conv[i].ring.data(), 0, conv[i].pos, B, true});
        const int T = B * (int)who.size();
        std::fill(y.begin(), y.end(), 0x7fc0), std::fill(yq.begin(), yq.end(), (int8_t)-128), std::fill(ys.begin(), ys.end(), 1e9f), std::fill(amax.begin(), amax.end(), -7.f);
        const AttPlan p = launch(runs, who, dec, false);
        CHECK((int)p.split.size() <= (dec ? 4 * SM : 1 << 30), "more row tiles than the last stage keeps\n");
        for (size_t i = (size_t)T * NK * PER * HD; i < yq.size(); i++) if (yq[i] != -128 || y[i] != 0x7fc0) { CHECK(false, "a row behind the pass was written\n"); break; }
        for (int t = T; t < 1024; t++) if (amax[t] != -7.f) { CHECK(false, "a maximum behind the pass was written\n"); break; }
        Out o{{y.begin(), y.begin() + (size_t)T * NK * PER * HD}, {yq.begin(), yq.begin() + (size_t)T * NK * PER * HD}, {amax.begin(), amax.begin() + T}, {}};
        for (int t = 0; t < T; t++) for (int h = 0; h < NK * PER / 2; h++) o.s.push_back(ys[(size_t)h * MAXT + t]);
        return o;
    }
    // row (block row i, K/V head kv, query head h) in double precision
    std::vector<double> exact(int c, int B, int i, int kv, int h) const {
        auto turned = [&](const float (&v)[HD], int pos) {
            double n = 0; for (float e : v) n += (double)e * e;
            const double s = 1 / sqrt(n / HD + 1e-5);
            std::vector<double> o(HD);
            for (int d = 0; d < 64; d++) { const double w = pos * pow(500000., -2. * d / HD), cs = cos(w), sn = sin(w); o[d] = s * (v[d] * cs - v[d + 64] * sn), o[d + 64] = s * (v[d + 64] * cs + v[d] * sn); }
            return o;
        };
        float f[NK * PER + 2 * NK][HD];
        const int pos = conv[c].pos;
        fill_row(c, pos + i, true, f);
        const std::vector<double> q = turned(f[kv * PER + h], pos + i);
        std::vector<double> s, out(HD, 0.), all;
        std::vector<std::vector<float>> v;
        double m = -1e300, sum = 0;
        for (int k = std::max(0, pos + i - WINDOW + 1); k < pos + B; k++) {
            fill_row(c, k, k >= pos, f);
            const std::vector<double> key = turned(f[NK * PER + kv], k);
            double e = 0; for (int d = 0; d < HD; d++) e += q[d] * key[d];
            s.push_back(e / sqrt((double)HD)), m = std::max(m, s.back()), v.emplace_back(f[NK * PER + NK + kv], f[NK * PER + NK + kv] + HD);
        }
        for (double& e : s) e = exp(e - m), sum += e;
        for (size_t k = 0; k < s.size(); k++) for (int d = 0; d < HD; d++) out[d] += s[k] / sum * v[k][d];
        return out;
    }
};
static double off_by(const std::vector<double>& e, const uint16_t* y) {
    double d = 0, n = 0;
    for (int i = 0; i < HD; i++) { const double g = __uint_as_float((uint32_t)y[i] << 16) - e[i]; d += g * g, n += e[i] * e[i]; }
    return sqrt(d / n);
}

int main() {
    const std::vector<int> at{1, 60, 700, 2041, 2047, 2048, 2300, 61, 125, 1500, 2111, 4093};   // short texts, blocks across a tile's edge, the window's and the ring's
    World w(at);
    double full = 0, part = 0;
    long rows = 0, other[3] = {}, values = 0;
    for (int N : {8, 9, 10, 12}) {                            // 8, 7, 6, 5 rows a block
        const int B = block_rows(N, 1);
        std::vector<int> who;
        for (int i = 0; i < N; i++) who.push_back((i * 5 + N) % 12);
        std::vector<World::Out> alone;
        w.soil(0);
        for (int c : who) alone.push_back(w.pass({c}, B, false));
        for (int soil = 0; soil < 3; soil++) for (bool dec : {false, true}) {
            w.soil(soil);
            const World::Out o = w.pass(who, B, dec);
            for (int i = 0; i < N; i++) for (int r = 0; r < B; r++) {
                const int t = i * B + r;
                CHECK(o.am[t] > 0 && std::isfinite(o.am[t]) && fabsf(o.am[t] - alone[i].am[r]) <= 0.02f * alone[i].am[r], "%d blocks, row %d of block %d: largest value %g, alone %g\n", N, r, i, o.am[t], alone[i].am[r]);
                for (int h = 0; h < NK * PER; h++) {
                    const size_t p = ((size_t)t * NK * PER + h) * HD, q = ((size_t)r * NK * PER + h) * HD;
                    if (dec) {                               // the INT8 row and its sums
                        const float s = a8_scale(o.am[t]);
                        double d = 0, n = 0;
                        for (int k = 0; k < HD; k++) { const double e = __uint_as_float((uint32_t)alone[i].y[q + k] << 16); const double g = o.q[(size_t)t * NK * PER * HD + x_pos(h * HD + k)] * s - e; d += g * g, n += e * e; }
                        CHECK(sqrt(d / n) < 0.05, "%d blocks, row %d of block %d, head %d: the INT8 row is off by %.3f\n", N, r, i, h, sqrt(d / n));
                        int sum = 0;
                        for (int k = 0; k < 2 * HD; k++) sum += o.q[(size_t)t * NK * PER * HD + x_pos(h / 2 * 2 * HD + k)];
                        CHECK(o.s[(size_t)t * (NK * PER / 2) + h / 2] == (float)sum, "%d blocks, row %d of block %d, heads %d: sum %g, %d\n", N, r, i, h / 2 * 2, o.s[(size_t)t * (NK * PER / 2) + h / 2], sum);
                        continue;
                    }
                    for (int k = 0; k < HD; k++) other[soil] += o.y[p + k] != alone[i].y[q + k];
                    values += soil == 0 ? HD : 0;
                    if (soil < 2 && r % 2 == 0 && h % 5 == (i + r) % 5) {
                        const double e = off_by(w.exact(who[i], B, r, h / PER, h % PER), &o.y[p]);
                        (N == 8 ? full : part) = std::max(N == 8 ? full : part, e), rows++;
                    }
                }
            }
        }
    }
    printf("%ld rows against double precision: off by at most %.4f with full row tiles (8 blocks of 8), %.4f with others\n", rows, full, part);
    printf("values with other bits than alone, of %ld: %ld behind zeros in the query buffer, %ld behind random bytes, %ld behind scales that are no numbers\n", values, other[0], other[1], other[2]);
    CHECK(part < 1.5 * full && full < 0.05, "the rows of blocks that are not full tiles are worse\n");
    printf("%s\n", bad ? "FAILED" : "all right");
    return bad != 0;
}
