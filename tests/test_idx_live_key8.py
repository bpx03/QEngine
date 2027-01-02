#!/usr/bin/env python3
"""k_idx_score_l (kernels/attention_indexer_live.cuh) gives the scores of k_idx_score bit for bit, with bf16 keys and with INT8 keys (FLASH_IDX_BITS=8). CPU only: both
kernels are taken out of the source as they are and run thread by thread (a block twice: its only meeting point is the staging of the queries). Needs g++ with FMA.
usage: python3 tests/test_idx_live_key8.py"""
import os
import re
import subprocess
import sys
import tempfile

Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "models", "qfn")
rd = lambda f: open(os.path.join(Q, f)).read()


def body(src, at):  # from `at` to the end of the function that begins there
    i = src.index(at)
    j = k = src.index("{", src.index(")", i))
    n = 0
    while True:
        n += {"{": 1, "}": -1}.get(src[k], 0)
        k += 1
        if n == 0 and k > j:
            return src[i:k]


live, old = rd("kernels/attention_indexer_live.cuh"), rd("kernels/attention_indexer.cuh")
code = "\n".join([body(rd("kernels/kv_stream.cuh"), "__device__ __forceinline__ int owned_upto"), body(rd("kernels/attention_qsa.cuh"), "__device__ __forceinline__ float idx_key_scale"),
                  body(old, "template <int K8 = 0>\n__global__ void k_idx_score("), body(live, "template <int R, int JB, int K8 = 0>\n__global__")])
code = re.sub(r"__shared__\s+(__align__\(16\)\s+)?", "alignas(16) static ", code)
main = r'''
#include "models/qfn/attention_key8.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using std::max; using std::min;
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __syncthreads()
#define QE_IDLE_PROBE_SITE
struct dim { int x = 0, y = 0; };
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
struct bf16 { unsigned short v; };
static dim threadIdx, blockIdx, blockDim{256, 1}, gridDim;
template <class T> T __ldg(const T* p) { return *p; }
static float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static float __bfloat162float(bf16 b) { return __uint_as_float((unsigned)b.v << 16); }
static float host_rsqrtf(float x) { return 1.f / sqrtf(x); }
#define rsqrtf host_rsqrtf  // (glibc 2.43 declares one of its own)
constexpr int IDX_NH = 4, IDX_HD = 128, IDX_R = 4, IDX_TOPB = 512, IDX_K8S = qe_idx8::RECORD / 2;
struct Plan { int rank = 0, ngpu = 2, period = 1024, own0 = 0, own = 512; };
CODE
static std::mt19937 rng(3);
template <class F> static void launch(int gx, int gy, F f) {
    gridDim = {gx, gy};
    for (blockIdx.y = 0; blockIdx.y < gy; blockIdx.y++)
        for (blockIdx.x = 0; blockIdx.x < gx; blockIdx.x++)
            for (int pass = 0; pass < 2; pass++)
                for (threadIdx.x = 0; threadIdx.x < 256; threadIdx.x++) f();
}
static long long same = 0, bad = 0, missing = 0;
template <int R, int JB, int K8> static void one(bool batched) {
    const int KS = K8 ? IDX_K8S : IDX_HD;
    for (int rank = 0; rank < 2; rank++)
        for (int pos : {1500, 2046, 2047, 5000, 9001, 40003}) {
            Plan p;
            p.rank = rank, p.own0 = 512 * rank;
            const int nseg = batched ? 3 : (int)(rng() % 3) + 1, m = batched ? nseg * R : nseg * R - (int)(rng() % R), lbmax = 41000 / 2 / IDX_R + 200, base = 512;
            std::vector<int> rpos(m), rbase(m, base), srow;
            if (batched) for (int s = 0; s <= nseg; s++) srow.push_back(s * R);
            for (int t = 0; t < m; t++) rpos[t] = batched ? pos + 700 * (t / R) + t % R : pos + t;
            if (batched) for (int t = 0; t < m; t++) rbase[t] = base * (1 + t / R);
            const size_t keys = lbmax + base * 4 / IDX_R + 8;
            std::vector<bf16> ikb(keys * KS);
            std::normal_distribution<float> nd;
            for (size_t k = 0; k < keys; k++) {
                float v[128], mx = 0;
                for (float& x : v) x = nd(rng), mx = max(mx, fabsf(x));
                if (K8) {
                    char* r = (char*)&ikb[k * KS];
                    const float sc = qe_idx8::scale_of(mx);
                    for (int d = 0; d < 128; d++) r[d] = (char)(signed char)qe_idx8::quant(v[d], sc);
                    if (k % 97 == 0) r[k % 128] = -127;
                    const uint4 z{0, 0, 0, 0};
                    memcpy(r + 128, &z, 16), memcpy(r + 128, &sc, 4);
                } else
                    for (int d = 0; d < 128; d++) { unsigned u; memcpy(&u, &v[d], 4); ikb[k * KS + d].v = u >> 16; }
            }
            std::vector<float> iq((size_t)m * IDX_NH * IDX_HD), a((size_t)m * lbmax, -7.f), b = a;
            for (float& x : iq) x = nd(rng);
            launch((lbmax + 255) / 256, m, [&] { k_idx_score<K8>(ikb.data(), iq.data(), &pos, p, lbmax, a.data(), rpos.data(), rbase.data()); });
            launch(82 / nseg, batched ? nseg : (m + R - 1) / R, [&] {
                k_idx_score_l<R, JB, K8>(ikb.data(), iq.data(), &pos, p, lbmax, m, b.data(), &base, batched ? rpos.data() : nullptr, batched ? rbase.data() : nullptr, batched ? srow.data() : nullptr); });
            for (size_t i = 0; i < a.size(); i++) {
                same += a[i] != -7.f && !memcmp(&a[i], &b[i], 4);
                bad += memcmp(&a[i], &b[i], 4) != 0;
            }
        }
}
template <int K8> static void all() {
    same = bad = 0;
    one<1, 1, K8>(false), one<2, 1, K8>(false), one<3, 1, K8>(false), one<4, 1, K8>(false), one<3, 2, K8>(false), one<4, 2, K8>(false);
    one<1, 1, K8>(true), one<2, 1, K8>(true), one<3, 1, K8>(true), one<4, 1, K8>(true);
    printf("%s keys: %lld scores equal, %lld differ\n", K8 ? "INT8" : "bf16", same, bad);
    missing += bad + (same < 100000);
}
int main() {
    all<0>(), all<1>();
    printf("%s\n", missing ? "FAIL" : "PASS");
    return missing != 0;
}
'''.replace("CODE", code)
with tempfile.TemporaryDirectory() as d:
    open(d + "/t.cpp", "w").write(main)
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-mfma", "-ffp-contract=fast", "-w", "-I", os.path.join(Q, "..", ".."), d + "/t.cpp", "-o", d + "/t"], check=True)
    sys.exit(subprocess.run([d + "/t"]).returncode)
