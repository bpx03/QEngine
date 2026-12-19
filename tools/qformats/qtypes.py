"""Python twin of src/common/qtypes.h (the shared weight-format table, [r5-qtypes]): the same entries in the same
order, for the converter, the DSV4 GGUF tools and the tests. tests/test_qtypes.py checks that this table equals the
C++ one (the unit binary's `dump`), that the DSV4 GGUF tables in tools/dsv4/ agree with it, and every host dequant of
the C++ table bitwise against the converter decoders (tools/qformats/spec.py, convert_ngram_*.py) and llama.cpp's
(tier-1 refs). C++ keeps the GGUF decoders in src/common/qtypes_gguf.h (deq_gguf; R5.3), the rest in qtypes.h (deq).

  TABLE                      list of dicts: id, name, kind, ggml, block, block_bytes, code_bits, scale_group,
                             scale_bytes, deq (the C++ table has a host dequant reference)
  by_name(n), by_ggml(t)     one entry
  bytes(name, n)             bytes of n weights; row_bytes(name, D) bytes of one n-gram row
  deq(name, blk, scale, n)   numpy fp32 decode of one block with the converter's numerics (G128 / ROW / PLAIN / Q8_0);
                             GGUF i-quants: None (their reference is llama.cpp, the tier-1 refs)
"""
import numpy as np

GG_NONE = 0xFFFFFFFF
K_PLAIN, K_G128, K_ROW, K_GGUF = 0, 1, 2, 3
# name, kind, ggml, block, block_bytes, code_bits, scale_group, scale_bytes, deq   (order = the C++ Id enum)
_ROWS = [
    ("F32", K_PLAIN, 0, 1, 4, 32, 0, 0, True), ("F16", K_PLAIN, 1, 1, 2, 16, 0, 0, True),
    ("BF16", K_PLAIN, 30, 1, 2, 16, 0, 0, True),
    ("INT4_G128", K_G128, GG_NONE, 128, 66, 4, 128, 2, True), ("NF4_G128", K_G128, GG_NONE, 128, 66, 4, 128, 2, True),
    ("KF_G128", K_G128, GG_NONE, 128, 66, 4, 128, 2, True), ("INT6_G128", K_G128, GG_NONE, 128, 98, 6, 128, 2, True),
    ("INT8_G128", K_G128, GG_NONE, 128, 130, 8, 128, 2, True),
    ("NG_Q8", K_ROW, GG_NONE, 0, 0, 8, 0, 2, True), ("NG_Q6", K_ROW, GG_NONE, 0, 0, 6, 0, 2, True),
    ("NG_Q5", K_ROW, GG_NONE, 0, 0, 5, 0, 2, True), ("NG_Q4G32", K_ROW, GG_NONE, 0, 0, 4, 32, 2, True),
    ("Q4_0", K_GGUF, 2, 32, 18, 0, 0, 0, False), ("Q4_1", K_GGUF, 3, 32, 20, 0, 0, 0, False),
    ("Q5_0", K_GGUF, 6, 32, 22, 0, 0, 0, False), ("Q5_1", K_GGUF, 7, 32, 24, 0, 0, 0, False),
    ("Q8_0", K_GGUF, 8, 32, 34, 0, 0, 0, True), ("Q2_K", K_GGUF, 10, 256, 84, 0, 0, 0, True),
    ("Q3_K", K_GGUF, 11, 256, 110, 0, 0, 0, False), ("Q4_K", K_GGUF, 12, 256, 144, 0, 0, 0, False),
    ("Q5_K", K_GGUF, 13, 256, 176, 0, 0, 0, False), ("Q6_K", K_GGUF, 14, 256, 210, 0, 0, 0, False),
    ("Q8_K", K_GGUF, 15, 0, 0, 0, 0, 0, False),
    ("IQ2_XXS", K_GGUF, 16, 256, 66, 0, 0, 0, True), ("IQ2_XS", K_GGUF, 17, 256, 74, 0, 0, 0, True),
    ("IQ3_XXS", K_GGUF, 18, 256, 98, 0, 0, 0, True), ("IQ1_S", K_GGUF, 19, 256, 50, 0, 0, 0, True),
    ("IQ4_NL", K_GGUF, 20, 32, 18, 0, 0, 0, False), ("IQ3_S", K_GGUF, 21, 256, 110, 0, 0, 0, True),
    ("IQ2_S", K_GGUF, 22, 256, 82, 0, 0, 0, True), ("IQ4_XS", K_GGUF, 23, 256, 136, 0, 0, 0, False),
    ("I8", K_GGUF, 24, 0, 0, 0, 0, 0, False), ("I16", K_GGUF, 25, 0, 0, 0, 0, 0, False),
    ("I32", K_GGUF, 26, 0, 0, 0, 0, 0, False), ("I64", K_GGUF, 27, 0, 0, 0, 0, 0, False),
    ("F64", K_GGUF, 28, 0, 0, 0, 0, 0, False), ("IQ1_M", K_GGUF, 29, 256, 56, 0, 0, 0, False),
    ("MXFP4", K_GGUF, 39, 0, 0, 0, 0, 0, False),
]
FIELDS = ("name", "kind", "ggml", "block", "block_bytes", "code_bits", "scale_group", "scale_bytes", "deq")
TABLE = [dict(zip(("id",) + FIELDS, (i,) + r)) for i, r in enumerate(_ROWS)]
_BY_NAME = {e["name"]: e for e in TABLE}


def by_name(n):
    return _BY_NAME[n]


def by_ggml(t):
    for e in TABLE:
        if e["ggml"] == t:
            return e
    return None


def code_bytes(name, n):
    return n * by_name(name)["code_bits"] // 8


def scale_bytes(name, n):
    e = by_name(name)
    return e["scale_bytes"] * (n // e["scale_group"] if e["scale_group"] else (1 if n else 0))


def bytes(name, n):  # noqa: A001 (same name as the C++ function)
    e = by_name(name)
    if e["kind"] == K_GGUF:
        return n // e["block"] * e["block_bytes"] if e["block"] else 0
    return code_bytes(name, n) + scale_bytes(name, n)


def row_bytes(name, D):
    return bytes(name, D)


def deq(name, blk, scale, n):
    """fp32 [n] of one block (see the module doc); None when this twin has no decoder for the entry"""
    from . import spec
    b = np.frombuffer(np.ascontiguousarray(blk, dtype=np.uint8).tobytes(), dtype=np.uint8)
    if name in ("INT4_G128", "NF4_G128", "KF_G128", "INT6_G128", "INT8_G128"):
        s = np.array([scale], dtype=np.float32)
        lo = b[:n // 2].copy().view(np.int32)[None]
        if name == "INT4_G128":
            return (spec.unpack(lo, 4).astype(np.float32) - np.float32(8))[0] * s[0]
        if name in ("NF4_G128", "KF_G128"):
            tag = spec.NF4_TAG_BITS if name == "NF4_G128" else spec.kf_tag()
            lev = np.asarray(tag, dtype=np.uint16).view(np.float16).astype(np.float32)
            return (lev[spec.unpack(lo, 4)[0]] * s[0]).astype(np.float16).astype(np.float32)
        if name == "INT6_G128":
            hi = b[n // 2:n // 2 + n // 4].copy().view(np.int32)[None]
            c = spec.unpack(lo, 4).astype(np.int32) | (spec.unpack(hi, 2).astype(np.int32) << 4)
            return (c - 32).astype(np.float32)[0] * s[0]
        return b[:n].view(np.int8).astype(np.float32) * s[0]
    if name == "NG_Q8":
        return spec.ngram_rows(b[None, :n + 2], n)[0]
    if name in ("NG_Q6", "NG_Q5", "NG_Q4G32"):
        nib = b[:n // 2]
        lo = np.stack([nib & 15, nib >> 4], -1).reshape(-1).astype(np.int32)
        if name == "NG_Q4G32":
            s = b[n // 2:n // 2 + n // 16].copy().view(np.float16).astype(np.float32)
            return (lo - 8).astype(np.float32) * np.repeat(s, 32)
        hb = 2 if name == "NG_Q6" else 1
        plane = b[n // 2:n // 2 + n * hb // 8]
        per = 8 // hb
        hi = ((plane[:, None] >> (np.arange(per, dtype=np.uint8) * hb)) & ((1 << hb) - 1)).reshape(-1).astype(np.int32)
        s = b[n // 2 + n * hb // 8:n // 2 + n * hb // 8 + 2].copy().view(np.float16).astype(np.float32)[0]
        return ((lo | (hi << 4)) - (32 if hb == 2 else 16)).astype(np.float32) * s
    if name == "F32":
        return b[:4 * n].view(np.float32).copy()
    if name == "F16":
        return b[:2 * n].view(np.float16).astype(np.float32)
    if name == "BF16":
        return (b[:2 * n].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if name == "Q8_0":
        d = b[:2].copy().view(np.float16).astype(np.float32)[0]
        return b[2:34].view(np.int8).astype(np.float32) * d
    return None
