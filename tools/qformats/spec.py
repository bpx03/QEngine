"""Reference decoders of the QEngine checkpoint formats (docs/formats.md): numpy only, written from the format rules,
not from the writers, so a test can hold a writer's output against them. This module is the normative code of the
spec; `qengine-convert verify` (verify.py) checks a checkpoint directory against it.

Every decoder returns float32 weights in nn.Linear orientation ([..., N, K]: N output rows, K input columns).

  unpack(words, bits)                 I32 [..., W] -> uint8 [..., W * 32 / bits]: field j of word c = column (32 / bits) c + j
  int4_g128(packed, scale, sdt)       INT4 g128: w = (u - 8) x s                       (27B, Flash-Next, Qwen4 A / B, MTP)
  int8_g128_27b(packed, scale, sdt)   27B INT8: I32 [N, K/4], w = (u - 128) x s
  int8_g128_gdn(q, scale, sdt)        Flash GDN INT8: I8 [N, K], w = q x s
  lut4_g128(packed, scale, tag)       NF4 / kf: w = fp16(tag[c] x s), tag = fp16(8 x level), s = group scale / 8 (decode
                                      numerics; lut4_g128_exact: the unrounded product)
  lut4_g128_prefill(packed, scale, levels)   the prefill kernels' numerics: round(127 x level) x 8 / 127 x s
  int6_g128(packed, hi, scale)        INT6: c = lo | hi << 4, w = (c - 32) x s
  ngram_rows(rows, D)                 n-gram INT8 rows: D x int8 then an fp16 row scale, x = q x scale
  quantize_w8(w_bf16)                 the engine's at-load INT8 g128 rule for BF16 tensors (see its note)
"""
import numpy as np

from .st import bf16_to_f32, f32_to_bf16, to_f32

FORMAT_VERSION = 1
GROUP = 128

# NF4 levels (QLoRA's table, ascending); the engine holds fp16(8 x level) and checks the tag bytes against it
NF4 = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
       -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
       0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)
# kf magnitudes / absmax ([q35-kf]); levels = -m[7..0], +m[0..7] after rounding 8 x m to fp16
KF_MAG = (0.046, 0.1396, 0.2374, 0.3423, 0.458, 0.5914, 0.7577, 1.0)
# the engine's NF4 tag table (src/common/qtypes.h NF4_TAG; nf4_layer_format checks the checkpoint tag against it), fp16 bits
NF4_TAG_BITS = (0xc800, 0xc592, 0xc433, 0xc252, 0xc08d, 0xbdea, 0xb9d4, 0x0000,
                0x3918, 0x3d26, 0x3fe0, 0x4168, 0x430d, 0x4480, 0x45c9, 0x4800)
# the n-gram row width per family (D int8 values + 2 bytes fp16 scale)
NGRAM_D = {"qwen38-flash-next": 160, "qwen4-35b": 128}


def unpack(words, bits):
    """I32 [..., W] -> uint8 [..., W * 32 / bits]; field j of word c = column (32 / bits) c + j, LSB first"""
    per = 32 // bits
    w = np.ascontiguousarray(words).view(np.uint32)
    sh = np.arange(per, dtype=np.uint32) * np.uint32(bits)
    u = (w[..., None] >> sh) & np.uint32((1 << bits) - 1)
    return u.reshape(*w.shape[:-1], w.shape[-1] * per).astype(np.uint8)


def pack(u, bits):
    """uint8 [..., K] fields (< 2^bits) -> I32 [..., K * bits / 32] (the inverse of unpack)"""
    per = 32 // bits
    v = np.ascontiguousarray(u).reshape(*u.shape[:-1], u.shape[-1] // per, per).astype(np.uint32)
    w = np.zeros(v.shape[:-1], dtype=np.uint32)
    for j in range(per):
        w |= v[..., j] << np.uint32(bits * j)
    return w.view(np.int32)


def _group_scale(scale, sdt):
    s = to_f32(np.asarray(scale), sdt)
    return np.repeat(s, GROUP, axis=-1)


def int4_g128(packed, scale, sdt):
    """INT4 g128: I32 [..., N, K/8] (u = q + 8) + scale [..., N, K/128] in sdt (BF16 / F16) -> fp32 [..., N, K]"""
    u = unpack(packed, 4).astype(np.float32) - np.float32(8)
    return u * _group_scale(scale, sdt)


def int8_g128_27b(packed, scale, sdt="BF16"):
    """27B INT8 g128: I32 [N, K/4] (bytes LSB first, u = q + 128) + scale [N, K/128] -> fp32 [N, K]"""
    u = unpack(packed, 8).astype(np.float32) - np.float32(128)
    return u * _group_scale(scale, sdt)


def int8_g128_gdn(q, scale, sdt="BF16"):
    """Flash GDN INT8 g128: I8 [N, K] (levels -127..127) + scale [N, K/128] -> fp32 [N, K]"""
    return np.asarray(q).astype(np.float32) * _group_scale(scale, sdt)


def nf4_tag():
    """the NF4 tag tensor's fp16 bits: fp16(8 x NF4 level), ascending"""
    return (8.0 * np.array(NF4, dtype=np.float64)).astype(np.float16).view(np.uint16)


def kf_levels():
    """the 16 kf levels as the engine holds them (fp16(8 x m) / 8), ascending, float64"""
    m = (8 * np.array(KF_MAG, dtype=np.float64)).astype(np.float16).astype(np.float64) / 8
    return np.concatenate([-m[::-1], m])


def kf_tag():
    """the kf tag tensor's fp16 bits: fp16(8 x kf level), ascending"""
    return (8.0 * kf_levels()).astype(np.float16).view(np.uint16)


def lut4_g128(packed, scale, tag_bits):
    """NF4 / kf g128 in the engine's decode numerics: code c (0..15, no bias) indexes the tag table:
    w = fp16(fp16 tag[c] (= 8 x level) x fp16 scale (= group scale / 8)): the decode kernels multiply in fp16, so the
    product is rounded to fp16 once (lut4_g128_exact gives the unrounded value)"""
    return lut4_g128_exact(packed, scale, tag_bits).astype(np.float16).astype(np.float32)


def lut4_g128_exact(packed, scale, tag_bits):
    """NF4 / kf g128 as the exact real value tag[c] x scale (fp32, no fp16 rounding of the product)"""
    c = unpack(packed, 4)
    lev = np.asarray(tag_bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    return lev[c] * _group_scale(scale, "F16")


def lut4_g128_prefill(packed, scale, levels):
    """NF4 / kf g128 in the prefill kernels' numerics (src/models/qfn/kernels/prefill_quant.cuh): the s8 level round(127 x level) times
    8 / 127 times the fp16 scale"""
    c = unpack(packed, 4)
    s8 = np.rint(127.0 * np.asarray(levels, dtype=np.float64)).astype(np.float32)
    return (s8[c] * np.float32(8.0 / 127.0)) * _group_scale(scale, "F16")


def int6_g128(packed, hi, scale):
    """INT6 g128: low nibbles I32 [..., N, K/8] + high 2 bits I32 [..., N, K/16] + F16 scale [..., N, K/128];
    c = lo | hi << 4 (0..63), w = (c - 32) x s"""
    c = unpack(packed, 4).astype(np.int32) | (unpack(hi, 2).astype(np.int32) << 4)
    return (c - 32).astype(np.float32) * _group_scale(scale, "F16")


def ngram_rows(rows, D):
    """n-gram INT8 rows U8 [R, D + 2]: D x int8 then the row's fp16 scale (little endian) -> fp32 [R, D]"""
    r = np.ascontiguousarray(rows)
    q = r[:, :D].view(np.int8).astype(np.float32)
    s = r[:, D:D + 2].copy().view(np.float16).astype(np.float32)
    return q * s


def quantize_w8(w_bits):
    """the engine's at-load INT8 g128 rule for a BF16 tensor (src/common/kernels/gemv.cu quantize_w8_kernel), from bf16 bits
    [N, K] -> (int8 [N, K], bf16 scale bits [N, K/128]):
      scale = bf16_rn(absmax / 127); q = clamp(rint(v x (1 / scale)), -127, 127); q = 0 when scale = 0.
    This reference divides correctly rounded; the engine is built with --use_fast_math, so its absmax / 127 and its
    1 / scale are the GPU's approximate division and reciprocal. Measured, not proven: on the Flash-Next D2
    checkpoint's GDN tensors (2,076,180,480 values made by the engine kernel) this reference matched every scale and
    all but 14,173 codes (each off by one at an exact .5 tie). A writer that must equal the engine bit for bit uses
    the engine's own kernel (build/qe_w8q)."""
    N, K = w_bits.shape
    v = bf16_to_f32(np.asarray(w_bits)).reshape(N, K // GROUP, GROUP)
    mx = np.abs(v).max(-1)
    sb = f32_to_bf16((mx / np.float32(127)).astype(np.float32))
    sc = bf16_to_f32(sb)
    with np.errstate(divide="ignore"):
        inv = np.where(sc > 0, np.float32(1) / np.where(sc > 0, sc, np.float32(1)), np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(v * inv[..., None]), -127, 127).astype(np.int8)
    return q.reshape(N, K), sb


# one worked group per format (docs/formats.md "Test vectors"): codes 0..15 (INT4 / NF4 / kf) and 0..63 (INT6) in
# column order, the scale, and the packed words a writer must produce
def test_vectors():
    c16 = np.arange(GROUP, dtype=np.uint8) % 16
    c64 = (np.arange(GROUP, dtype=np.uint8) * 5) % 64
    return {
        "int4": {"codes": c16, "scale_bf16": 0x3c00, "words": pack(c16[None], 4)[0]},  # bf16 0x3c00 = 2^-7
        "int6": {"codes": c64, "scale_f16": 0x2000, "lo": pack((c64 & 15)[None], 4)[0], "hi": pack((c64 >> 4)[None], 2)[0]},
    }
