// Inkling engine: G15 lossless 12-bit encoder (host; exact inverse = k_dec12). Lines 167-288 of src/inkling/ink.cu before the split.
// Holds: Enc12, encode12, exp12_encode_screen.
// A piece of engine.cu, included there inside namespace ink after load_tensors.cuh; not a standalone header.
// ---------------------------------------------------------------- G15 encoder (host; exact inverse = k_dec12)
// Port of tools/inkling_exp12/exp12_fmt.py encode() (branch inkling-exp12): a group = 2 rows (one warp of
// k_gemv12); per element a sign | mantissa byte and a 4-bit exponent index (exponent = row base + idx, idx 15 =
// escape; the best 15-wide window per row, first on ties); 16 B meta per group (bases, escape count, 6 escape
// entries lane | row << 5 | exp << 6); a group with > 6 escaping lane-rows or two exponents in one lane-row is a
// fallback group (its raw rows in the side store, slot in meta bytes 4..7).
struct Enc12 {
    std::vector<uint8_t> sm, meta;
    std::vector<uint32_t> idx;
    std::vector<uint16_t> fb;
    int G = 0, nfb = 0;
};
static void encode12(const uint16_t* A, int rows, int K, Enc12* o) {
    ICHECK(rows % 2 == 0 && K % 256 == 0, "encode12 shape");
    const int NC = K / 256, WD = 2 * NC, NF = WD / 4, TL = WD % 4, G = rows / 2;
    o->G = G;
    o->sm.assign((size_t)G * NC * 32 * 16, 0);
    o->idx.assign((size_t)G * 32 * WD, 0);
    o->meta.assign((size_t)G * 16, 0);
    std::vector<uint8_t> isfb(G, 0);
    auto work = [&](int g0, int g1) {
        for (int g = g0; g < g1; g++) {
            int base[2];
            for (int r = 0; r < 2; r++) {
                const uint16_t* row = A + (size_t)(2 * g + r) * K;
                int hist[256] = {0};
                for (int c = 0; c < K; c++) hist[(row[c] >> 7) & 0xff]++;
                int best = -1, bb = 0, win = 0;
                for (int e = 0; e < 15; e++) win += hist[e];
                for (int b = 0; b + 14 <= 255; b++) {
                    if (b > 0) win += hist[b + 14] - hist[b - 1];
                    if (win > best) {
                        best = win;
                        bb = b;
                    }
                }
                base[r] = bb;
            }
            int emin[64], emax[64];   // escapes per lane-row, key = r * 32 + lane
            for (int k = 0; k < 64; k++) emin[k] = 999, emax[k] = -1;
            uint8_t* sm = o->sm.data() + (size_t)g * NC * 32 * 16;
            uint32_t* ix = o->idx.data() + (size_t)g * 32 * WD;
            for (int r = 0; r < 2; r++) {
                const uint16_t* row = A + (size_t)(2 * g + r) * K;
                for (int c = 0; c < NC; c++)
                    for (int lane = 0; lane < 32; lane++) {
                        uint32_t word = 0;
                        for (int j = 0; j < 8; j++) {
                            const uint16_t v = row[(c * 32 + lane) * 8 + j];
                            const int e = (v >> 7) & 0xff, d = e - base[r];
                            const uint32_t id = (d < 0 || d > 14) ? 15u : (uint32_t)d;
                            if (id == 15) {
                                const int k = r * 32 + lane;
                                emin[k] = std::min(emin[k], e);
                                emax[k] = std::max(emax[k], e);
                            }
                            word |= id << ((j / 2) * 4 + (j % 2) * 16);
                            const int b = (r * NC + c) * 8 + j;   // the lane's byte stream, 16 B units unit-major
                            sm[((size_t)(b / 16) * 32 + lane) * 16 + b % 16] = (uint8_t)(((v >> 8) & 0x80) | (v & 0x7f));
                        }
                        const int wq = r * NC + c;
                        if (wq < NF * 4) ix[((wq / 4) * 32 + lane) * 4 + wq % 4] = word;
                        else ix[NF * 128 + lane * TL + (wq - NF * 4)] = word;
                    }
            }
            uint8_t* m = o->meta.data() + (size_t)g * 16;
            m[0] = (uint8_t)base[0];
            m[1] = (uint8_t)base[1];
            int n = 0;
            bool conflict = false;
            for (int k = 0; k < 64; k++)
                if (emax[k] >= 0) {
                    n++;
                    conflict |= emin[k] != emax[k];
                }
            if (conflict || n > 6) {
                isfb[g] = 1;
                m[2] = 255;
            } else {
                m[2] = (uint8_t)n;
                int s = 0;
                for (int k = 0; k < 64; k++)
                    if (emax[k] >= 0) {
                        const uint16_t ent = (uint16_t)((k & 31) | ((k >> 5) << 5) | (emin[k] << 6));
                        memcpy(m + 4 + 2 * s, &ent, 2);
                        s++;
                    }
            }
        }
    };
    const int nth = (int)std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int i = 0; i < nth; i++) th.emplace_back(work, (int)((long long)G * i / nth), (int)((long long)G * (i + 1) / nth));
    for (auto& x : th) x.join();
    o->nfb = 0;
    o->fb.clear();
    for (int g = 0; g < G; g++)
        if (isfb[g]) {
            const uint32_t slot = o->nfb++;
            memcpy(o->meta.data() + (size_t)g * 16 + 4, &slot, 4);
            o->fb.insert(o->fb.end(), A + (size_t)2 * g * K, A + (size_t)(2 * g + 2) * K);
        }
}

// [ink-head2] host encoder of the head screen plane (branch inkling-exp12, exp12_host.h)
inline void exp12_encode_screen(const uint16_t* A, size_t rows, int K, uint8_t* plane, uint8_t* eb) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t* a = A + r * K;
        int emax = 0;
        for (int i = 0; i < K; i++) emax = std::max<int>(emax, (a[i] >> 7) & 0xff);
        if (emax < 15) throw std::runtime_error("screen: row top exponent < 15");
        const int b = emax - 14;
        eb[r] = (uint8_t)b;
        for (int i = 0; i < K; i++) {
            const int v = ((a[i] & 0x7fff) + 8) >> 4;
            int q = (v >> 3) - b, m = v & 7;
            if (q < 0) q = m = 0;
            plane[r * K + i] = (uint8_t)(((a[i] >> 8) & 0x80) | (q << 3) | m);
        }
    }
}

