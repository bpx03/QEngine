// [gh35-w4-dtype] The tensor layout the 27B loader (Worker::load_w4, engine_worker.cpp) reads, checked before any copy.
// compressed-tensors pack-quantized, group 128: weight_packed I32 [N, K/8] (INT4) or [N, K/4] (INT8 Q8),
// weight_scale BF16 [N, K/128]. Issue #35: an NVFP4 pack (weight_packed U8, weight_scale F8_E4M3 per 16) carries the
// same names; without a dtype check its byte widths were taken as int32 / bf16 widths and the copies could read past
// the mapped tensors. Header only: tests/w4_layout_unit.cpp checks it on synthetic files (no GPU).
#pragma once

#include <string>

#include "../../common/load_safetensors.h"

inline std::string w4_desc(const TensorInfo& t) {
    std::string r = t.dtype + " [";
    for (size_t i = 0; i < t.shape.size(); i++) r += (i ? ", " : "") + std::to_string(t.shape[i]);
    return r + "]";
}

// "" when <name>.weight_packed (q) / .weight_scale (s) hold the layout above with at least `rows` rows; then *K = the
// source columns and *bits = 4 or 8. Otherwise the reason, naming the tensor, the dtype and the shape found.
inline std::string w4_layout_error(const std::string& name, const TensorInfo& q, const TensorInfo& s, long long rows,
                                   int* K, int* bits) {
    static const char* kWant = "; the 27B loader reads weight_packed I32 [N, K/8] (INT4) or [N, K/4] (INT8) and "
                               "weight_scale BF16 [N, K/128] (compressed-tensors pack-quantized, group 128)";
    if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0)
        return name + ".weight_packed is " + w4_desc(q) + kWant;
    if (s.dtype != "BF16" || s.shape.size() != 2 || s.shape[0] <= 0 || s.shape[1] <= 0)
        return name + ".weight_scale is " + w4_desc(s) + " (weight_packed " + w4_desc(q) + ")" + kWant;
    if (q.shape[0] != s.shape[0])
        return name + ": weight_packed " + w4_desc(q) + " and weight_scale " + w4_desc(s) + " have different row counts" + kWant;
    if (q.shape[0] < rows)
        return name + ": weight_packed " + w4_desc(q) + " has " + std::to_string(q.shape[0]) + " rows, the layer needs " +
               std::to_string(rows);
    const long long k = s.shape[1] * 128;
    const int b = q.shape[1] * 32 == k * 4 ? 4 : q.shape[1] * 32 == k * 8 ? 8 : 0;
    if (!b || k > (1LL << 30))
        return name + ": weight_packed " + w4_desc(q) + " for weight_scale " + w4_desc(s) + " (K " + std::to_string(k) +
               ") is neither INT4 nor INT8" + kWant;
    if (q.nbytes != (size_t)(q.shape[0] * q.shape[1] * 4) || s.nbytes != (size_t)(s.shape[0] * s.shape[1] * 2))
        return name + ": weight_packed " + w4_desc(q) + " holds " + std::to_string(q.nbytes) + " bytes, weight_scale " +
               w4_desc(s) + " " + std::to_string(s.nbytes) + " (the shapes need " + std::to_string(q.shape[0] * q.shape[1] * 4) +
               " / " + std::to_string(s.shape[0] * s.shape[1] * 2) + ")";
    *K = (int)k;
    *bits = b;
    return "";
}
