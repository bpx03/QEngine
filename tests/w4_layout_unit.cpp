// CPU unit test of the 27B W4 layout check (src/models/q27/format_w4.h, issue #35): synthetic safetensors files with the INT4 /
// INT8 layouts the loader reads (accepted, K and bits right) and the NVFP4 / MXFP4 / F8-scale / per-tensor / short
// classes (refused, the reason names the tensor, its dtype and its shape). ctest
#include "models/q27/format_w4.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                       \
    do {                                                                \
        if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } \
    } while (0)

struct T { std::string name, dtype; std::vector<long long> shape; size_t bytes; };

static size_t esz(const std::string& d) { return d == "I32" || d == "F32" ? 4 : d == "BF16" || d == "F16" ? 2 : 1; }

static std::string make_file(const std::vector<T>& ts) {
    char path[] = "qe_w4_layout_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); exit(2); }
    std::string h = "{";
    size_t off = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        std::string sh;
        for (size_t j = 0; j < ts[i].shape.size(); j++) sh += (j ? "," : "") + std::to_string(ts[i].shape[j]);
        h += std::string(i ? "," : "") + "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + sh +
             "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].bytes) + "]}";
        off += ts[i].bytes;
    }
    h += "}";
    while ((h.size() + 8) % 8) h += ' ';
    uint64_t n = h.size();
    std::vector<char> data(off, 1);
    if (write(fd, &n, 8) != 8 || write(fd, h.data(), n) != (ssize_t)n || write(fd, data.data(), off) != (ssize_t)off) {
        perror("write");
        exit(2);
    }
    close(fd);
    return path;
}

static T t(const std::string& n, const std::string& d, std::vector<long long> s, long long bytes = -1) {
    size_t b = esz(d);
    for (long long v : s) b *= v;
    return {n, d, s, bytes >= 0 ? (size_t)bytes : b};
}

// check one layer `L` (weight_packed / weight_scale), rows = rows the loader asks for
static std::string run(const T& q, const T& s, long long rows, int* K, int* bits) {
    const std::string path = make_file({q, s});
    std::string e;
    {
        SafeTensors st;
        st.open(path);
        e = w4_layout_error("L", st.get("L.weight_packed"), st.get("L.weight_scale"), rows, K, bits);
    }
    unlink(path.c_str());
    return e;
}

static bool has(const std::string& e, const char* s) { return e.find(s) != std::string::npos; }

int main() {
    const long long N = 64, Kc = 512;  // small stand-ins of [17408, 5120]
    int K = 0, b = 0;
    // INT4: I32 [N, K/8], BF16 [N, K/128]
    std::string e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "BF16", {N, Kc / 128}), N, &K, &b);
    EXPECT(e.empty() && K == Kc && b == 4);
    // INT8 (Q8): I32 [N, K/4]
    K = b = 0;
    e = run(t("L.weight_packed", "I32", {N, Kc / 4}), t("L.weight_scale", "BF16", {N, Kc / 128}), N, &K, &b);
    EXPECT(e.empty() && K == Kc && b == 8);
    // NVFP4 (issue #35, voves): U8 [N, K/2], F8_E4M3 [N, K/16]
    K = b = 0;
    e = run(t("L.weight_packed", "U8", {N, Kc / 2}), t("L.weight_scale", "F8_E4M3", {N, Kc / 16}), N, &K, &b);
    EXPECT(has(e, "L.weight_packed is U8 [64, 256]") && K == 0 && b == 0);
    printf("nvfp4: %s\n", e.c_str());
    // MXFP4-like: U8 [N, K/2], U8 [N, K/32] (the old width arithmetic gave bits 4 here, reading 4x past the rows)
    e = run(t("L.weight_packed", "U8", {N, Kc / 2}), t("L.weight_scale", "U8", {N, Kc / 32}), N, &K, &b);
    EXPECT(has(e, "L.weight_packed is U8 [64, 256]"));
    // I32 packed but F8 scale
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "F8_E4M3", {N, Kc / 16}), N, &K, &b);
    EXPECT(has(e, "L.weight_scale is F8_E4M3 [64, 32]"));
    // per-tensor scale (ModelOpt): F32 []
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "F32", {}), N, &K, &b);
    EXPECT(has(e, "L.weight_scale is F32 []"));
    // per-row bf16 scale [N, 1]: K 128, packed width fits neither layout
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "BF16", {N, 1}), N, &K, &b);
    EXPECT(has(e, "neither INT4 nor INT8"));
    // row counts differ / fewer rows than the layer needs
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "BF16", {N / 2, Kc / 128}), N, &K, &b);
    EXPECT(has(e, "different row counts"));
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}), t("L.weight_scale", "BF16", {N, Kc / 128}), 2 * N, &K, &b);
    EXPECT(has(e, "the layer needs 128"));
    // header says I32 [N, K/8] but the data range is short (a truncated / mislabelled tensor)
    e = run(t("L.weight_packed", "I32", {N, Kc / 8}, N * Kc / 8), t("L.weight_scale", "BF16", {N, Kc / 128}), N, &K, &b);
    EXPECT(has(e, "bytes"));
    // rank 1 packed
    e = run(t("L.weight_packed", "I32", {N * Kc / 8}), t("L.weight_scale", "BF16", {N, Kc / 128}), N, &K, &b);
    EXPECT(has(e, "L.weight_packed is I32 [4096]"));
    if (fails) { fprintf(stderr, "%d failures\n", fails); return 1; }
    printf("w4_layout_unit: ok\n");
    return 0;
}
