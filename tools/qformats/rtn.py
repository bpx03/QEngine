"""Fast-mode writers (qengine-convert --mode fast): round-to-nearest from 16-bit weights into the QEngine formats of
docs/formats.md, with the per-group clip search the official recipes use for their RTN classes. numpy only, CPU.

Every writer takes fp32 weights in nn.Linear orientation [..., N, K] (K a multiple of 128) and returns the stored
arrays; the spec decoders (spec.py) read them back. The scale search tries clip ratios CLIPS per group of 128 and keeps
the one with the smallest squared error (ratio 1 = plain absmax RTN).

  int4(w, sdt)        INT4 g128: packed I32 [..., N, K/8] (u = q + 8), scale [..., N, K/128] in sdt ("F16" / "BF16");
                      the rule of tools/convert_flash_next.py rtn_int4 (scale = sdt(absmax / 7 x c), q = rint(w / s)
                      clamped to -8..7)
  lut4(w, levels)     NF4 / kf g128: codes 0..15 into the ascending level table (nearest level), F16 scale = group scale
                      / 8 (the engine's tag holds 8 x level); scale = fp16(absmax x c / 8) x 8
  int6(w)             INT6 g128: low nibbles I32 [..., N, K/8], high 2 bits I32 [..., N, K/16], F16 scale;
                      scale = fp16(absmax / 31 x c), c = rint(w / s) + 32 clamped to 0..63
  ngram_rows(x)       n-gram INT8 rows: U8 [R, D + 2] = D x int8 then the row's fp16 scale (tools/convert_ngram_int8.py)

Every writer refuses a NaN / Inf input and checks that its stored scales are finite (ValueError; review M2). The clip
search of lut4 measures the error in the engine's decode numerics (fp16(tag x scale), review N2); kf's zero midpoint
sends an exact 0 to +m0 (review N1). Byte identity with a torch-made RTN tensor holds except near-ties of the clip
search: numpy's pairwise float32 sum and torch's reduction order can rank two candidates differently (measured on the
A-KF MTP INT4 copy: 11 of 6,594,560 groups; review N8). Requantized units are checked by decoding, not by bytes.
"""
import numpy as np

from . import spec
from .st import bf16_to_f32, f32_to_bf16

CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
G = spec.GROUP


def _round_scale(s, sdt):
    """fp32 scale candidates -> (stored raw values, the fp32 value the engine multiplies by)"""
    if sdt == "F16":
        h = s.astype(np.float16)
        return h, h.astype(np.float32)
    if sdt == "BF16":
        b = f32_to_bf16(s)
        return b, bf16_to_f32(b)
    raise ValueError(sdt)


def _finite(w, what):
    if not np.isfinite(w).all():
        raise ValueError(f"{what}: NaN / Inf in the input (refused: it would store a NaN / Inf scale)")


def _groups(w):
    w = np.ascontiguousarray(w, dtype=np.float32)
    _finite(w, "rtn")
    if w.shape[-1] % G:
        raise ValueError(f"K = {w.shape[-1]} is not a multiple of {G}")
    return w.reshape(*w.shape[:-1], w.shape[-1] // G, G)


def _search(g, cands, quant):
    """g [..., G] fp32 groups; cands: list of (stored, fp32 scale [..., 1]); quant(x, s) -> (codes, dequantized).
    Returns (codes, stored scale) of the candidate with the smallest squared error per group (first wins on ties)"""
    best_e = best_i = None
    for i, (_, s) in enumerate(cands):
        _, deq = quant(g, s)
        e = np.square(deq - g).sum(-1, keepdims=True, dtype=np.float32)
        if best_e is None:
            best_e, best_i = e, np.zeros(e.shape, np.int8)
        else:
            m = e < best_e
            best_e = np.where(m, e, best_e)
            best_i = np.where(m, np.int8(i), best_i)
    st_ = np.stack([c[0] for c in cands])          # [C, ..., 1]
    sv = np.stack([c[1] for c in cands])
    pick = best_i[None]
    stored = np.take_along_axis(st_, pick.astype(np.int64), 0)[0]
    s = np.take_along_axis(sv, pick.astype(np.int64), 0)[0]
    codes, _ = quant(g, s)
    return codes, stored[..., 0]


def int4(w, sdt="F16", search=True):
    """INT4 g128 RTN with the clip search -> (packed I32 [..., N, K/8], scale [..., N, K/128] raw in sdt)"""
    g = _groups(w)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), np.float32(1e-12))
    cands = []
    for c in (CLIPS if search else (1.0,)):
        st_, sv = _round_scale((amax / np.float32(7.0)) * np.float32(c), sdt)
        cands.append((st_, np.maximum(sv, np.float32(1e-30))))

    def quant(x, s):
        q = np.clip(np.rint(x / s), -8, 7)
        return q, q * s
    q, stored = _search(g, cands, quant)
    _finite(stored if sdt == "F16" else bf16_to_f32(stored), "int4 scales")
    u = (q + 8).astype(np.uint8).reshape(*w.shape)
    return spec.pack(u, 4), stored


def lut4(w, levels, search=True):
    """NF4 / kf g128 RTN -> (packed I32 [..., N, K/8] codes 0..15, F16 scale [..., N, K/128] = group scale / 8).
    levels: the 16 ascending levels (spec.NF4 or spec.kf_levels()), max level 1"""
    lev = np.asarray(levels, dtype=np.float32)
    mid = (lev[1:] + lev[:-1]) / np.float32(2)
    tag = (np.float32(8) * lev).astype(np.float16).astype(np.float32)   # the engine's table, fp16(8 x level)
    g = _groups(w)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), np.float32(1e-12))
    cands = []
    for c in (CLIPS if search else (1.0,)):
        h = ((amax * np.float32(c)) / np.float32(8)).astype(np.float16)   # stored: fp16(group scale / 8)
        s = h.astype(np.float32) * np.float32(8)
        s = np.where(s > 0, s, np.float32(1))
        cands.append((h, s))

    def quant(x, s):
        v = x / s
        i = np.searchsorted(mid, v, side="left")                         # nearest level (torch.bucketize rule)
        i = np.where((v == 0) & (mid[np.minimum(i, len(mid) - 1)] == 0), i + 1, i)  # kf: 0 -> +m0 (N1)
        return i, (tag[i] * (s / np.float32(8))).astype(np.float16).astype(np.float32)  # decode numerics (N2)
    idx, stored = _search(g, cands, quant)
    _finite(stored.astype(np.float32), "NF4 / kf scales")
    return spec.pack(idx.astype(np.uint8).reshape(*w.shape), 4), stored


def int6(w, search=True):
    """INT6 g128 RTN -> (low nibbles I32 [..., N, K/8], high bits I32 [..., N, K/16], F16 scale [..., N, K/128])"""
    g = _groups(w)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), np.float32(1e-12))
    cands = []
    for c in (CLIPS if search else (1.0,)):
        h = ((amax / np.float32(31.0)) * np.float32(c)).astype(np.float16)
        s = h.astype(np.float32)
        cands.append((h, np.where(s > 0, s, np.float32(1))))

    def quant(x, s):
        q = np.clip(np.rint(x / s), -32, 31)
        return q, q * s
    q, stored = _search(g, cands, quant)
    _finite(stored.astype(np.float32), "INT6 scales")
    c = (q + 32).astype(np.uint8).reshape(*w.shape)
    return spec.pack(c & 15, 4), spec.pack(c >> 4, 2), stored


def ngram_rows(x):
    """fp32 rows [R, D] -> U8 [R, D + 2]: per-row symmetric INT8, scale = fp16(absmax / 127) (convert_ngram_int8.py)"""
    x = np.asarray(x, dtype=np.float32)
    _finite(x, "n-gram rows")
    s = (np.abs(x).max(1) / np.float32(127.0)).astype(np.float16)
    _finite(s.astype(np.float32), "n-gram row scales")
    sf = s.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.rint(x / sf[:, None]), -127, 127).astype(np.int8)
    o = np.empty((x.shape[0], x.shape[1] + 2), np.uint8)
    o[:, :x.shape[1]] = q.view(np.uint8)
    o[:, x.shape[1]:] = s.view(np.uint8).reshape(-1, 2)
    return o


def rel_err(w, deq):
    """relative Frobenius error of a dequantized weight"""
    w = np.asarray(w, dtype=np.float64)
    return float(np.linalg.norm(np.asarray(deq, dtype=np.float64) - w) / max(np.linalg.norm(w), 1e-30))


__all__ = ["CLIPS", "int4", "lut4", "int6", "ngram_rows", "rel_err"]
