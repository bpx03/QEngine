// [gemm-rt-key] key of the GEMM tuning table (src/common/kernels/gemm_tune_key.h): version 3 drops the CUDA runtime line;
// version 2 (2.2.0) is reproduced exactly, so a 2.2.0 table is found and taken over without a retune.
#include "common/kernels/gemm_tune_key.h"
#include <cstdio>
#include <string>

static int fails = 0;
#define EXPECT(c)                                                     \
    do {                                                              \
        if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } \
    } while (0)

static qe_tune::KeyParts parts(int rt, const char* mtp) {
    qe_tune::KeyParts k;
    k.src = "gemm src 0123456789abcdef";  // (another build's GEMM source hash)
    k.nvcc = "nvcc 13.1.115";
    k.archs = "archs 86";
    k.cands = "cands 32x1:0.80 64x1:0.93 128x1:1.0 128x2:0.96 ks1,2,4 bucket64 tuner median-rr warmup1 ab3% reps7";
    k.rt = rt;
    k.drv = 13040;
    k.model = std::string("/models/Qwen3.8-27B-INT4|model.safetensors:18603387656:1790973395|") + mtp;
    k.env = "env QE_GEMM_H16=- QE_GEMM_SK_BLOCKS=- QE_GEMM_SK_WORKERS=- QE_I8_GLUQ=- QE_I8_GRP=- QE_PREFILL_INT8=- "
            "QE_PREFILL_INT8_DIRECT=- QE_PREFILL_INT8_FUSE=- QE_PREFILL_INT8_G=- QE_PREFILL_INT8_KERNEL=- QE_SK_MAXPARTS=-";
    return k;
}

int main() {
    const char* ft = "model_mtp_ft.safetensors:849400392:1791036534";
    const char* plain = "model_mtp.safetensors:849400392:1790973241";
    // 1. version 3: a start that reports CUDA runtime 13000 (--vision 1) and one that reports 13010 share one table
    {
        const std::string a = qe_tune::setup(parts(13000, ft), false), b = qe_tune::setup(parts(13010, ft), false);
        EXPECT(a == b);
        EXPECT(qe_tune::file_hash(a) == qe_tune::file_hash(b));
        EXPECT(a.find("runtime") == std::string::npos);
        EXPECT(a.find("cuda driver 13040\n") != std::string::npos);
        EXPECT(qe_tune::header(a, false).rfind("qengine-gemm-tune 3\n", 0) == 0);
    }
    // 2. what still separates tables: driver, model (MTP head), GEMM source, env
    {
        const std::string base = qe_tune::setup(parts(13010, ft), false);
        qe_tune::KeyParts d = parts(13010, ft);
        d.drv = 13050;
        EXPECT(qe_tune::setup(d, false) != base);
        EXPECT(qe_tune::setup(parts(13010, plain), false) != base);
        qe_tune::KeyParts s = parts(13010, ft);
        s.src = "gemm src fedcba9876543210";
        EXPECT(qe_tune::setup(s, false) != base);
        qe_tune::KeyParts e = parts(13010, ft);
        e.env += "x";
        EXPECT(qe_tune::setup(e, false) != base);
        // version 2 and 3 never share a file name or a header
        EXPECT(qe_tune::file_hash(qe_tune::setup(parts(13010, ft), true)) != qe_tune::file_hash(base));
    }
    // 3. version 2 reproduced byte for byte: the two 2.2.0 tables on the dev box (gemm src 7b6458efcdd73b0e; model dir
    // written as /models here: with the dev box path the names are the real ...-fc66417d / ...-a0b1f903)
    {
        const std::vector<std::string> srcs = qe_tune::compat_src("gemm src 0123456789abcdef");
        EXPECT(srcs.size() == 2 && srcs[0] == "gemm src 0123456789abcdef" && srcs[1] == "gemm src 7b6458efcdd73b0e");
        EXPECT(qe_tune::compat_src("build x").size() == 1);  // (a build outside CMake: its own key only)
        qe_tune::KeyParts k = parts(13010, ft);
        k.src = srcs[1];
        const std::string s1 = qe_tune::setup(k, true);
        const std::string want1 =
            "gemm src 7b6458efcdd73b0e\nnvcc 13.1.115\narchs 86\n"
            "cands 32x1:0.80 64x1:0.93 128x1:1.0 128x2:0.96 ks1,2,4 bucket64 tuner median-rr warmup1 ab3% reps7\n"
            "cuda runtime 13010 driver 13040\n"
            "model /models/Qwen3.8-27B-INT4|model.safetensors:18603387656:1790973395|model_mtp_ft.safetensors:849400392:1791036534\n"
            "env QE_GEMM_H16=- QE_GEMM_SK_BLOCKS=- QE_GEMM_SK_WORKERS=- QE_I8_GLUQ=- QE_I8_GRP=- QE_PREFILL_INT8=- "
            "QE_PREFILL_INT8_DIRECT=- QE_PREFILL_INT8_FUSE=- QE_PREFILL_INT8_G=- QE_PREFILL_INT8_KERNEL=- QE_SK_MAXPARTS=-\n";
        EXPECT(s1 == want1);
        EXPECT(qe_tune::header(s1, true) == "qengine-gemm-tune 2\n" + want1);
        EXPECT(qe_tune::file_prefix(k.model, "/") + qe_tune::file_hash(s1) == "gemm_tune-Qwen3.8-27B-INT4-07da17b4");
        qe_tune::KeyParts k2 = parts(13000, plain);
        k2.src = srcs[1];
        EXPECT(qe_tune::file_prefix(k2.model, "/") + qe_tune::file_hash(qe_tune::setup(k2, true)) ==
               "gemm_tune-Qwen3.8-27B-INT4-cf77db6d");
    }
    // 4. file name prefix: model dir name, trailing separators dropped, odd characters replaced; Windows separators
    {
        EXPECT(qe_tune::file_prefix("/a/b/My Model/|x", "/") == "gemm_tune-My_Model-");
        EXPECT(qe_tune::file_prefix("C:\\m\\Qwen\\", "/\\") == "gemm_tune-Qwen-");
        EXPECT(qe_tune::file_prefix("/", "/") == "gemm_tune-model-");
    }
    if (fails) { fprintf(stderr, "%d failed\n", fails); return 1; }
    printf("gemm_tune_key_unit: all passed\n");
    return 0;
}
