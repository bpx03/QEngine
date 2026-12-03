#pragma once
// Qwen3.8-Flash-Next n-gram (PLE) table formats (FLASH_NGRAM): the BF16 rows of the checkpoint, or a quantized copy in
// the model directory with byte rows (ngram_<name>.safetensors, tensors ...ple_embedding.ngram_<name>.shard_<i>,
// U8 [2500012][row bytes]). Value i = 0..159 of a row, x = q * scale:
//   q8     162 B (tools/convert_ngram_int8.py): 160 int8, fp16 scale
//   q6     122 B (tools/convert_ngram_lowbit.py): 80 B low nibbles (value i: byte i/2, the low nibble for even i), 40 B
//          high 2-bit plane (value i: byte i/4, bits 2*(i%4)), fp16 scale; q = u - 32
//   q5     102 B: 80 B low nibbles, 20 B high-bit plane (value i: byte i/8, bit i%8), fp16 scale; q = u - 16
//   q4g32   90 B: 80 B nibbles, 5 fp16 scales (value i: scale i/32); q = u - 8
// The host decode (ngram_row_dec: prompt rows) and the device decode (ngram_dec: the gather of the speculative step)
// are bit-identical: float(q) * scale, rounded to bf16 (tests/ngram_fmt_test.py).
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include "../common.h"

constexpr int NGRAM_DIM = 160;  // values per row (PLE_DIM)
enum NgramFmt : int { NG_BF16 = 0, NG_Q8 = 1, NG_Q6 = 2, NG_Q5 = 3, NG_Q4G32 = 4 };
constexpr int ngram_row_bytes(int f) {
    return f == NG_Q8 ? NGRAM_DIM + 2 : f == NG_Q6 ? 122 : f == NG_Q5 ? 102 : f == NG_Q4G32 ? 90 : NGRAM_DIM * 2;
}
inline const char* ngram_fmt_name(int f) {
    return f == NG_Q8 ? "q8" : f == NG_Q6 ? "q6" : f == NG_Q5 ? "q5" : f == NG_Q4G32 ? "q4g32" : "bf16";
}
// file a converter writes for a format (ngram_int8.safetensors holds the q8 tensors)
inline const char* ngram_fmt_file(int f) {
    return f == NG_Q8 ? "ngram_int8.safetensors (tools/convert_ngram_int8.py)"
         : f == NG_Q6 ? "ngram_q6.safetensors (tools/convert_ngram_lowbit.py --format q6)"
         : f == NG_Q5 ? "ngram_q5.safetensors (tools/convert_ngram_lowbit.py --format q5)"
         : f == NG_Q4G32 ? "ngram_q4g32.safetensors (tools/convert_ngram_lowbit.py --format q4g32)"
         : "BF16 n-gram shard (model-00016-of-00017.safetensors of the AutoRound download)";
}
// FLASH_NGRAM (bf16 | int8 | q8 | q6 | q5 | q4g32) -> NgramFmt, -1 unknown. Unset: the first table the model directory
// has (has(fmt) true) of int8, q6, q5, q4g32, else bf16; so INT8 stays the default when present, and a directory that
// holds only a low-bit copy uses it
template <class Has>
inline int ngram_fmt_env(const char* v, Has&& has) {
    if (!v || !*v) {
        for (int f : {NG_Q8, NG_Q6, NG_Q5, NG_Q4G32})
            if (has(f)) return f;
        return NG_BF16;
    }
    if (!strcmp(v, "bf16")) return NG_BF16;
    if (!strcmp(v, "int8") || !strcmp(v, "q8")) return NG_Q8;
    if (!strcmp(v, "q6")) return NG_Q6;
    if (!strcmp(v, "q5")) return NG_Q5;
    if (!strcmp(v, "q4g32")) return NG_Q4G32;
    return -1;
}
// tensor name of shard i, after "model.language_model.layers.1.ple.ple_embedding."
inline std::string ngram_tensor(int fmt, int i) {
    return fmt == NG_BF16 ? "ngram_embedding.shard_" + std::to_string(i) + ".weight"
                          : std::string("ngram_") + ngram_fmt_name(fmt) + ".shard_" + std::to_string(i);
}

__host__ __device__ __forceinline__ float ngram_h2f(const uint8_t* p) {
    __half_raw hr;
    hr.x = (unsigned short)(p[0] | (p[1] << 8));
    return __half2float(__half(hr));
}

// one quantized row -> out[160] (host: prompt rows)
inline void ngram_row_dec(const uint8_t* q, int fmt, bf16* out) {
    switch (fmt) {
    case NG_Q8: {
        const float sc = ngram_h2f(q + NGRAM_DIM);
        for (int i = 0; i < NGRAM_DIM; i++) out[i] = __float2bfloat16((float)(int8_t)q[i] * sc);
        break;
    }
    case NG_Q6: {
        const float sc = ngram_h2f(q + 120);
        for (int i = 0; i < NGRAM_DIM; i++) {
            const int u = ((q[i >> 1] >> ((i & 1) * 4)) & 15) | (((q[80 + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4);
            out[i] = __float2bfloat16((float)(u - 32) * sc);
        }
        break;
    }
    case NG_Q5: {
        const float sc = ngram_h2f(q + 100);
        for (int i = 0; i < NGRAM_DIM; i++) {
            const int u = ((q[i >> 1] >> ((i & 1) * 4)) & 15) | (((q[80 + (i >> 3)] >> (i & 7)) & 1) << 4);
            out[i] = __float2bfloat16((float)(u - 16) * sc);
        }
        break;
    }
    default: {  // NG_Q4G32
        for (int g = 0; g < 5; g++) {
            const float sc = ngram_h2f(q + 80 + 2 * g);
            for (int i = 32 * g; i < 32 * g + 32; i++) out[i] = __float2bfloat16((float)(((q[i >> 1] >> ((i & 1) * 4)) & 15) - 8) * sc);
        }
        break;
    }
    }
}

#ifdef __CUDACC__
// values sub*10 .. sub*10 + 9 of one quantized row (device: 16 threads per row); each byte is read once (the row sits in
// mapped host memory)
__device__ __forceinline__ void ngram_dec(const uint8_t* q, int fmt, int sub, bf16* __restrict__ dst) {
    const int i0 = sub * 10;
    if (fmt == NG_Q8) {
        const float sc = ngram_h2f(q + NGRAM_DIM);
#pragma unroll
        for (int e = 0; e < 10; e++) dst[i0 + e] = __float2bfloat16((float)(int8_t)q[i0 + e] * sc);
        return;
    }
    uint8_t nb[5];  // the nibbles of values i0 .. i0 + 9 (i0 even: bytes 5 sub .. 5 sub + 4, the low nibble first)
#pragma unroll
    for (int e = 0; e < 5; e++) nb[e] = q[5 * sub + e];
    if (fmt == NG_Q4G32) {
        const int g0 = i0 >> 5, g1 = (i0 + 9) >> 5, split = g1 != g0 ? 32 * g1 - i0 : 10;
        const float s0 = ngram_h2f(q + 80 + 2 * g0), s1 = g1 != g0 ? ngram_h2f(q + 80 + 2 * g1) : s0;
#pragma unroll
        for (int e = 0; e < 10; e++)
            dst[i0 + e] = __float2bfloat16((float)(((nb[e >> 1] >> ((e & 1) * 4)) & 15) - 8) * (e < split ? s0 : s1));
        return;
    }
    if (fmt == NG_Q5) {  // high bits i0 .. i0 + 9 of the plane: bytes 80 + i0/8 .. + 2 (the third may be the scale's)
        const float sc = ngram_h2f(q + 100);
        const int b0 = i0 >> 3;
        const unsigned hb = (unsigned)(q[80 + b0] | (q[81 + b0] << 8) | (q[82 + b0] << 16)) >> (i0 & 7);
#pragma unroll
        for (int e = 0; e < 10; e++) {
            const int u = ((nb[e >> 1] >> ((e & 1) * 4)) & 15) | (((hb >> e) & 1) << 4);
            dst[i0 + e] = __float2bfloat16((float)(u - 16) * sc);
        }
        return;
    }
    // NG_Q6: plane bits 2 i0 .. 2 i0 + 19: bytes 80 + i0/4 .. + 3 (the last may be the scale's)
    const float sc = ngram_h2f(q + 120);
    const int b0 = (2 * i0) >> 3;
    const unsigned hb = (unsigned)(q[80 + b0] | (q[81 + b0] << 8) | (q[82 + b0] << 16) | ((unsigned)q[83 + b0] << 24)) >> ((2 * i0) & 7);
#pragma unroll
    for (int e = 0; e < 10; e++) {
        const int u = ((nb[e >> 1] >> ((e & 1) * 4)) & 15) | (((hb >> (2 * e)) & 3) << 4);
        dst[i0 + e] = __float2bfloat16((float)(u - 32) * sc);
    }
}
#endif
