// Device vs host decode of quantized n-gram rows (src/models/qfn/format_ngram.h); run by tests/ngram_fmt_test.py, which also
// checks the host decode against its own numpy decoder.
// Build: nvcc -std=c++20 -O2 -arch=sm_86 -I src tests/ngram_fmt_unit.cu -o ngu       (Flash-Next rows, 160 values)
//        nvcc -std=c++20 -O2 -arch=sm_86 -DQE_Q35 -I src tests/ngram_fmt_unit.cu -o ngu_q35   (Qwen4-35B, 128 values)
//   ngu FMT FILE N SEED OUT   N random rows of a table file (128 shards stored back to back after the safetensors header,
//                             as tools/convert_ngram_int8.py / convert_ngram_lowbit.py write them)
//   ngu FMT - N SEED OUT      N rows of random bytes (scales: random finite fp16 in [2^-14, 1))
// OUT: the N rows' bytes, then N x NGRAM_DIM bf16 of the host decode (ngram_row_dec). Exit 1 if the device decode (ngram_dec,
// 16 threads per row) differs from the host decode in any bit.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "models/qfn/format_ngram.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 2; } } while (0)

__global__ void k_dec(const uint8_t* rows, int rb, int fmt, bf16* out) {
    ngram_dec(rows + (size_t)blockIdx.x * rb, fmt, threadIdx.x, out + (size_t)blockIdx.x * NGRAM_DIM);
}

int main(int argc, char** argv) {
    if (argc != 6) { fprintf(stderr, "usage: ngu FMT FILE|- N SEED OUT\n"); return 2; }
    const int fmt = ngram_fmt_env(argv[1], [](int) { return false; });
    if (fmt <= NG_BF16) { fprintf(stderr, "FMT: int8, q6, q5 or q4g32\n"); return 2; }
    const int rb = ngram_row_bytes(fmt), n = atoi(argv[3]);
    std::mt19937_64 rng(strtoull(argv[4], nullptr, 10));
    std::vector<uint8_t> rows((size_t)n * rb);
    if (std::string(argv[2]) == "-") {
        for (auto& b : rows) b = (uint8_t)rng();
        std::uniform_real_distribution<float> u(6.2e-5f, 1.f);
        for (int r = 0; r < n; r++) {
            uint8_t* q = rows.data() + (size_t)r * rb;
            const int ns = fmt == NG_Q4G32 ? NGRAM_DIM / 32 : 1, at = fmt == NG_Q4G32 ? NGRAM_NIB : rb - 2;
            for (int g = 0; g < ns; g++) {
                __half_raw h = __half_raw(__float2half(u(rng)));
                q[at + 2 * g] = h.x & 255;
                q[at + 2 * g + 1] = h.x >> 8;
            }
        }
    } else {
        FILE* f = fopen(argv[2], "rb");
        if (!f) { perror(argv[2]); return 2; }
        unsigned long long hl = 0;
        if (fread(&hl, 8, 1, f) != 1) return 2;
        std::string hdr(hl, '\0');  // rows per shard from shard 0's shape ("shape":[ROWS,RB]); its row bytes must match
        if (fread(hdr.data(), 1, hl, f) != hl) return 2;
        const size_t s0 = hdr.find(".shard_0\""), sp = s0 == std::string::npos ? s0 : hdr.find("\"shape\"", s0),
                     lb = sp == std::string::npos ? sp : hdr.find('[', sp);
        long long rps = 0, rbf = 0;
        if (lb == std::string::npos || sscanf(hdr.c_str() + lb + 1, " %lld , %lld", &rps, &rbf) != 2 || rbf != rb) {
            fprintf(stderr, "%s: shard 0 is not [rows][%d] (a table of another model or format?)\n", argv[2], rb);
            return 2;
        }
        const long long total = 128LL * rps;
        for (int r = 0; r < n; r++) {
            const long long id = (long long)(rng() % (unsigned long long)total);
            if (fseeko(f, (off_t)(8 + hl + id * rb), SEEK_SET) || fread(rows.data() + (size_t)r * rb, rb, 1, f) != 1) { perror("read"); return 2; }
        }
        fclose(f);
    }
    std::vector<bf16> host((size_t)n * NGRAM_DIM), dev((size_t)n * NGRAM_DIM);
    for (int r = 0; r < n; r++) ngram_row_dec(rows.data() + (size_t)r * rb, fmt, host.data() + (size_t)r * NGRAM_DIM);
    uint8_t* drows = nullptr;
    bf16* dout = nullptr;
    CK(cudaMalloc(&drows, rows.size()));
    CK(cudaMalloc(&dout, dev.size() * 2));
    CK(cudaMemcpy(drows, rows.data(), rows.size(), cudaMemcpyHostToDevice));
    k_dec<<<n, 16>>>(drows, rb, fmt, dout);
    CK(cudaGetLastError());
    CK(cudaMemcpy(dev.data(), dout, dev.size() * 2, cudaMemcpyDeviceToHost));
    long bad = 0;
    for (size_t i = 0; i < host.size(); i++) {
        unsigned short a, b;
        memcpy(&a, &host[i], 2);
        memcpy(&b, &dev[i], 2);
        if (a != b && bad++ < 5) fprintf(stderr, "row %zu value %zu: host %04x device %04x\n", i / NGRAM_DIM, i % NGRAM_DIM, a, b);
    }
    FILE* o = fopen(argv[5], "wb");
    if (!o || fwrite(rows.data(), 1, rows.size(), o) != rows.size() || fwrite(host.data(), 2, host.size(), o) != host.size()) return 2;
    fclose(o);
    printf("%s %s: %d rows of %d values, device == host: %s\n", ngram_fmt_name(fmt), argv[2], n, NGRAM_DIM, bad ? "NO" : "yes");
    return bad ? 1 : 0;
}
