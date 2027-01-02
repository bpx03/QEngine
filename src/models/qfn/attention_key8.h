// FLASH_IDX_BITS=8: a pooled indexer key (128 values) as INT8 with one fp32 scale per key:
// value = q * scale, scale = max |value| / 127 (1 for an all-zero key), q = round-to-nearest(value / scale).
// The keys are layer-normed vectors, so the largest value of a key sets a tight range for all of them; the rounding
// error is at most scale / 2 per value. A key record is 144 bytes: 128 INT8, the scale, 12 zero bytes, so the records
// stay 16-byte aligned for the kernels' vector loads (the bf16 record is 256 bytes).
// tests/idx_key8_unit.cpp checks the rounding, the range and the score identity the kernels rely on.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define QE_IDX8_FN __host__ __device__ __forceinline__
#else
#define QE_IDX8_FN inline
#endif
namespace qe_idx8 {
constexpr int VALUES = 128, RECORD = 144;  // values per key, bytes per INT8 key record
constexpr int SCALE_OFF = VALUES;          // the scale's byte offset in a record (the 12 bytes behind it are zero)
// a zero, negative or non-finite largest value: scale 1 (no scale is ever 0, NaN or inf)
QE_IDX8_FN float scale_of(float max_abs) { return max_abs > 0.f && max_abs < INFINITY ? max_abs * (1.f / 127.f) : 1.f; }
// round to nearest into [-127, 127]; NaN -> 0 (the same on the host and on the device)
QE_IDX8_FN int quant(float x, float scale) {
    const float v = x / scale;
    if (!(v == v)) return 0;
    return (int)rintf(v > 127.f ? 127.f : v < -127.f ? -127.f : v);
}
}  // namespace qe_idx8
