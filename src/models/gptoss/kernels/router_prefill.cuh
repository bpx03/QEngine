// gpt-oss kernels: prefill routing on the device (round 4): sorted row lists and GEMM units. Lines 3597-3686 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_route_plan, k_route_fill.
// A piece of kernels.cuh, included there inside namespace gptoss after moe_prefill_gemm.cuh; not a standalone header.
// ---- prefill routing on the device (round 4): the sorted row lists and the units of k_mx_gemm3 built from the
// router's top-4 ids by two kernels on every card, identical to the host bucketing (stable by (row, k) inside an
// expert), so that no host thread waits inside the layer loop. Route record of a lane (ints):
//   [nc[4]: units per class][12 pad][prow 4T][pw 4T (float)][pexp 4T][pinv 4T][units: class c at 3 * ub[c]]
// k_route_plan: one block; histogram of the 4T ids, then thread e (< 128) owns expert e: offset, 64-token units
// (the last one when it has more than 32 rows), remainder unit of <= 32 rows in class 1 (17..32), 2 (9..16), 3 (1..8).
// Every card routes for itself (same normed rows, same router weights, same kernels); `sig` accumulates a signature
// of the ids and of the weights' bits over the pass, compared between the cards on the host at the end of the chunk.
__global__ void __launch_bounds__(1024) k_route_plan(const int* ids, const float* rw, int n4, int* nc, int* off, int* units, int ub1, int ub2, int ub3,
                                                     unsigned* sig, int plan = 4, int ub4 = 0) {
    // plan 4: 64-row units in class 0, a remainder of <= 32 rows in class 1 / 2 / 3 (a remainder above 32 is a class-0
    // unit). plan 5 (round 14): 128-row units in class 4, a remainder of <= 64 rows in class 0 (33..64) / 1 / 2 / 3 (a
    // remainder above 64 is a class-4 unit). cl = -1: no remainder unit.
    __shared__ int hist[128], u0[128], cl[128];
    __shared__ unsigned hs;
    const int t = threadIdx.x;
    const int US = plan == 5 ? 128 : 64, big = plan == 5 ? 4 : 0;
    if (t < 128) hist[t] = 0;
    if (t == 0) hs = 0;
    __syncthreads();
    unsigned h = 0;
    for (int i = t; i < n4; i += 1024) {
        atomicAdd(&hist[ids[i] & 127], 1);
        h += ((unsigned)ids[i] + 1u) * ((unsigned)i * 2654435761u + 40503u) + (unsigned)__float_as_int(rw[i]) * ((unsigned)i * 40503u + 2246822519u);
    }
    atomicAdd(&hs, h);
    __syncthreads();
    if (t == 0) *sig = (*sig) * 31u + hs;
    if (t < 128) {
        const int n = hist[t], rem = n & (US - 1);
        u0[t] = n / US + (rem > US / 2);
        cl[t] = rem == 0 || rem > US / 2 ? -1 : rem > 32 ? 0 : rem > 16 ? 1 : rem > 8 ? 2 : 3;
    }
    __syncthreads();
    if (t < 128) {
        int o = 0, p0 = 0, pc[4] = {0, 0, 0, 0};
        for (int j = 0; j < t; j++) {
            o += hist[j];
            p0 += u0[j];
            if (cl[j] >= 0) pc[cl[j]]++;
        }
        const int n = hist[t], c = cl[t];
        const int ubs[5] = {0, ub1, ub2, ub3, ub4};
        off[t] = o;
        for (int i = 0; i < u0[t]; i++) {
            int* u = units + 3 * (ubs[big] + p0 + i);
            u[0] = t;
            u[1] = o + US * i;
            u[2] = min(US, n - US * i);
        }
        if (c >= 0) {
            const int rem = n & (US - 1);
            int* u = units + 3 * (ubs[c] + pc[c]);
            u[0] = t;
            u[1] = o + n - rem;
            u[2] = rem;
        }
        if (t == 127) {
            off[128] = o + n;
            if (c >= 0) pc[c]++;
            for (int k = 0; k < 5; k++) nc[k] = k == big ? p0 + u0[t] : k < 4 ? pc[k] : 0;
        }
    }
}
// k_route_fill: block = expert. The 4T (row, k) entries are cut into 256 segments (one per thread); count the
// expert's entries per segment, prefix over the segments, then place them in entry order.
__global__ void __launch_bounds__(256) k_route_fill(const int* ids, const float* rw, int n4, const int* off, int* prow, float* pw,
                                                    int* pexp, int* pinv) {
    __shared__ int cs[256];
    const int e = blockIdx.x, t = threadIdx.x;
    const int o0 = off[e];
    if (off[e + 1] == o0) return;
    const int seg = (n4 + 255) / 256, a = t * seg, b = min(n4, a + seg);
    int c = 0;
    for (int i = a; i < b; i++) c += ids[i] == e;
    cs[t] = c;
    __syncthreads();
    if (!c) return;
    int o = o0;
    for (int j = 0; j < t; j++) o += cs[j];
    for (int i = a; i < b; i++)
        if (ids[i] == e) {
            prow[o] = i >> 2;
            pw[o] = rw[i];
            pexp[o] = e;
            pinv[i] = o;
            o++;
        }
}

