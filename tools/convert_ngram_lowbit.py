#!/usr/bin/env python3
"""Low-bit copies of the n-gram (PLE) embedding table of Qwen3.8-Flash-Next or Qwen4-35B-A3B, built from the model's
ngram_int8.safetensors (the row width and count come from that table).

  python3 tools/convert_ngram_lowbit.py --format q6|q5|q4g32 [--model DIR] [--src FILE] [--out FILE]
                                        [--workers N] [--shards LIST] [--no-clip] [--verify N] [--verify-only]

Source: the INT8 table (tools/convert_ngram_int8.py; 128 shards of [2500012][162]: 160 int8 then the fp16 row scale),
dequantized in fp32. Its own error vs BF16 is 0.66 % per row, small next to the low-bit error.
Output: same 128 shards, tensors model.language_model.layers.1.ple.ple_embedding.ngram_<format>.shard_<i>,
U8 [2500012][row bytes]. Row layouts (value i = 0..159; the gather's 16 threads read 10 values each):
  q6     122 B: 80 B low nibbles (value i in byte i/2, the low nibble for even i), 40 B high 2-bit plane
                (value i in byte i/4 at bits 2*(i%4)), fp16 scale.  u = q + 32, q in [-31, 31].
  q5     102 B: 80 B low nibbles, 20 B high-bit plane (value i in byte i/8 at bit i%8), fp16 scale.  u = q + 16,
                q in [-15, 15].
  q4g32   90 B: 80 B nibbles, then 5 fp16 scales (value i uses scale i/32).  u = q + 8, q in [-7, 7].
  x = (u - off) * scale.
Scales: fp16(absmax * c / qmax) per row (q5, q6) or per 32 values (q4g32), with c the one of 19 values in
[0.55, 1] that gives the smallest squared error (clip search; --no-clip: c = 1).
Qwen4-35B-A3B: the INT8 table is [1250028][130] (128 values, the gather's 16 threads read 8 each); the same layouts
scaled to 128 values: q6 98 B, q5 82 B, q4g32 72 B (sizes from the INT8 table).
Row error vs the INT8 rows on 160K sampled Flash-Next rows (2026-11-29): q6 2.7 %, q5 5.5 %, q4g32 + clip 9.1 % mean
relative (L2) error.

The table is written to <out>.partial and renamed to <out> only after every shard is written, synced and (with
--verify) checked, so a killed run never leaves a file the engine would load (it reads every *.safetensors in the
model directory).
--shards 0,1 converts only those shards into <out>.partial (tests; never renamed, a later --shards run adds to it).
--verify N: after the conversion, re-reads N random rows per shard (of --shards, or all), checks that the stored bytes
equal a fresh quantization of the source rows, decodes them with a separate bit-stream decoder and prints the relative
error; a mismatch stops before the rename. --verify-only N checks an existing <out> (with the settings it was made with).
Reads and writes go through pread / pwrite with posix_fadvise(DONTNEED), so the page cache doesn't grow by tens of GB
on a box whose RAM is mostly in use. Run it niced: nice -n 19 ionice -c 3 python3 ...
"""
import argparse, json, os, struct, time
from multiprocessing import Pool
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--format", required=True, choices=["q6", "q5", "q4g32"])
ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
ap.add_argument("--src", default=None, help="INT8 table (default: <model>/ngram_int8.safetensors)")
ap.add_argument("--out", default=None, help="default: <model>/ngram_<format>.safetensors")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--shards", default=None)
ap.add_argument("--no-clip", action="store_true")
ap.add_argument("--verify", type=int, default=0, help="after the conversion: check N random rows per shard")
ap.add_argument("--verify-only", type=int, default=0, metavar="N", help="only check N rows per shard of an existing --out")
a = ap.parse_args()

NSH = 128
PRE = "model.language_model.layers.1.ple.ple_embedding."
SRC = a.src or os.path.join(a.model, "ngram_int8.safetensors")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


SH, SBASE = header(SRC)
# rows and values per row from the INT8 table: Flash-Next [2500012][162] (160 values), Qwen4-35B [1250028][130] (128)
ROWS, SRB = SH[PRE + "ngram_q8.shard_0"]["shape"]
DIM = SRB - 2
NIB = DIM // 2  # nibble plane bytes
assert DIM % 32 == 0 and (DIM // 16) % 2 == 0, f"{SRC}: {DIM} values per row (the gather needs a multiple of 32)"
FMT = {  # bits, group, row bytes (Flash-Next 122 / 102 / 90, Qwen4-35B 98 / 82 / 72)
    "q6": (6, DIM, NIB + DIM // 4 + 2),
    "q5": (5, DIM, NIB + DIM // 8 + 2),
    "q4g32": (4, 32, NIB + DIM // 32 * 2),
}
BITS, G, RB = FMT[a.format]
QMAX, OFF, NG = (1 << (BITS - 1)) - 1, 1 << (BITS - 1), DIM // G
CLIP = [1.0] if a.no_clip else list(np.linspace(0.55, 1.0, 19))
OUT = a.out or os.path.join(a.model, f"ngram_{a.format}.safetensors")
PART = OUT + ".partial"  # (not *.safetensors: the engine never picks it up)
if a.verify_only:  # the settings the file was made with (its header), not this call's
    _oh = header(OUT)[0].get("__metadata__", {})
    if _oh.get("ngram_format") != a.format:
        raise SystemExit(f"{OUT}: made as {_oh.get('ngram_format')!r}, not {a.format!r}")
    if (_oh.get("clip_search") == "off") != a.no_clip:
        print(f"note: {OUT} was made with clip search {_oh.get('clip_search')!r}: verifying with that setting", flush=True)
        a.no_clip = _oh.get("clip_search") == "off"
SHARDS = [int(s) for s in a.shards.split(",")] if a.shards else list(range(NSH))
CH = 50000  # rows per chunk: ~200 MB of temporaries per worker
LAYOUT = {
    "q6": f"per row: {NIB} B low nibbles (value i: byte i/2, low nibble for even i), {DIM // 4} B high 2-bit plane (value "
          "i: byte i/4, bits 2*(i%4)), fp16 scale; x = (u - 32) * scale",
    "q5": f"per row: {NIB} B low nibbles (value i: byte i/2, low nibble for even i), {DIM // 8} B high-bit plane (value i: "
          "byte i/8, bit i%8), fp16 scale; x = (u - 16) * scale",
    "q4g32": f"per row: {NIB} B nibbles (value i: byte i/2, low nibble for even i), {DIM // 32} fp16 scales (value i: "
             "scale i/32); x = (u - 8) * scale",
}[a.format]


def src_offset(i):
    t = SH[PRE + f"ngram_q8.shard_{i}"]
    assert t["dtype"] == "U8" and t["shape"] == [ROWS, SRB], t
    return SBASE + t["data_offsets"][0]


def out_layout():
    hdr = {"__metadata__": {"format": "pt", "source": os.path.basename(os.path.realpath(SRC)),
                            "ngram_format": a.format, "bits": str(BITS), "group": str(G),
                            "clip_search": "off" if a.no_clip else "19 values in [0.55, 1]", "layout": LAYOUT}}
    off = 0
    for i in range(NSH):
        hdr[PRE + f"ngram_{a.format}.shard_{i}"] = {"dtype": "U8", "shape": [ROWS, RB], "data_offsets": [off, off + ROWS * RB]}
        off += ROWS * RB
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return hb, 8 + len(hb), off


HB, OBASE, TOTAL = out_layout()


def read_src(fd, i, r0, n):
    off = src_offset(i) + r0 * SRB
    b = os.pread(fd, n * SRB, off)
    assert len(b) == n * SRB
    os.posix_fadvise(fd, off, n * SRB, os.POSIX_FADV_DONTNEED)
    d = np.frombuffer(b, np.uint8).reshape(n, SRB)
    return d[:, :DIM].view(np.int8).astype(np.float32) * d[:, DIM:].copy().view(np.float16).astype(np.float32)


def quant(x):  # float32 [n][DIM] -> uint8 [n][RB]
    n = x.shape[0]
    xr = x.reshape(n, NG, G)
    am = np.abs(xr).max(2, keepdims=True)
    am[am == 0] = 1.0
    bq = bs = berr = None
    for c in CLIP:
        s16 = np.maximum((am * c / QMAX).astype(np.float16), np.float16(2 ** -24))
        s = s16.astype(np.float32)
        q = np.clip(np.rint(xr / s), -QMAX, QMAX)
        err = ((q * s - xr) ** 2).sum(2, keepdims=True)
        if bq is None:
            bq, bs, berr = q, s16, err
        else:
            m = err < berr
            bq = np.where(m, q, bq); bs = np.where(m, s16, bs); berr = np.where(m, err, berr)
    u = (bq.reshape(n, DIM) + OFF).astype(np.uint8)
    o = np.empty((n, RB), np.uint8)
    lo = u & 15
    o[:, :NIB] = lo[:, 0::2] | (lo[:, 1::2] << 4)
    if BITS == 5:
        o[:, NIB:NIB + DIM // 8] = np.packbits((u >> 4) & 1, axis=1, bitorder="little")
    elif BITS == 6:
        h = (u >> 4) & 3
        o[:, NIB:NIB + DIM // 4] = h[:, 0::4] | (h[:, 1::4] << 2) | (h[:, 2::4] << 4) | (h[:, 3::4] << 6)
    o[:, RB - 2 * NG:] = np.ascontiguousarray(bs.reshape(n, NG)).view(np.uint8)
    return o


def decode(d):  # independent of quant(): reads the row as a little-endian bit stream
    n = d.shape[0]
    bits = np.unpackbits(d, axis=1, bitorder="little").astype(np.int32)  # [n][RB*8]
    w = 1 << np.arange(4)
    u = (bits[:, :4 * DIM].reshape(n, DIM, 4) * w).sum(2)  # nibble of value i = bits 4i..4i+3
    if BITS == 5:
        u += bits[:, 4 * DIM:5 * DIM] << 4  # high bit of value i = plane bit i
    elif BITS == 6:
        u += (bits[:, 4 * DIM:6 * DIM].reshape(n, DIM, 2) * np.array([1, 2])).sum(2) << 4  # 2 bits of value i = plane bits 2i, 2i+1
    s = d[:, RB - 2 * NG:].copy().view(np.float16).astype(np.float32)  # [n][NG]
    return (u - OFF).astype(np.float32) * np.repeat(s, G, axis=1)


def shard(i):
    fs = os.open(SRC, os.O_RDONLY)
    fo = os.open(PART, os.O_WRONLY)
    base = OBASE + i * ROWS * RB
    for r0 in range(0, ROWS, CH):
        n = min(CH, ROWS - r0)
        o = quant(read_src(fs, i, r0, n))
        assert os.pwrite(fo, o.tobytes(), base + r0 * RB) == n * RB
    os.fdatasync(fo)
    os.posix_fadvise(fo, base, ROWS * RB, os.POSIX_FADV_DONTNEED)
    os.close(fs); os.close(fo)
    return i


def verify(i, path):
    fs = os.open(SRC, os.O_RDONLY)
    fo = os.open(path, os.O_RDONLY)
    idx = np.sort(np.random.default_rng(1000 + i).choice(ROWS, NVER, replace=False))
    x = np.concatenate([read_src(fs, i, int(r), 1) for r in idx])
    d = np.stack([np.frombuffer(os.pread(fo, RB, OBASE + (i * ROWS + int(r)) * RB), np.uint8) for r in idx])
    os.close(fs); os.close(fo)
    same = bool((d == quant(x)).all())
    y = decode(d)
    keep = np.linalg.norm(x, axis=1) > 0
    e = np.linalg.norm(y - x, axis=1)[keep] / np.linalg.norm(x, axis=1)[keep]
    return i, same, e


def run_verify(path):
    from functools import partial
    with Pool(a.workers) as p:
        r = p.map(partial(verify, path=path), SHARDS)
    bad = [i for i, ok, _ in r if not ok]
    e = np.concatenate([x for _, _, x in r])
    print(f"verify {len(SHARDS)} shards x {NVER} rows of {path}: bytes match a fresh quantization: "
          f"{'yes' if not bad else 'NO, shards ' + str(bad)}; relative row error vs the INT8 rows "
          f"mean {100 * e.mean():.2f} %, p99 {100 * np.percentile(e, 99):.2f} %, max {100 * e.max():.2f} %", flush=True)
    return not bad


NVER = a.verify_only or a.verify

if __name__ == "__main__":
    print(f"{a.format}: {SRC} -> {OUT}, {RB} B/row, {TOTAL / 1e9:.2f} GB, shards {len(SHARDS)}, "
          f"clip {'off' if a.no_clip else 'search'}", flush=True)
    if a.verify_only:
        raise SystemExit(0 if run_verify(OUT) else 1)
    if os.path.realpath(OUT) == os.path.realpath(SRC):
        raise SystemExit("refusing to overwrite the source")
    if not (a.shards and os.path.exists(PART) and os.path.getsize(PART) == OBASE + TOTAL):
        with open(PART, "wb") as f:  # (a fresh file; --shards runs add to an existing one of the right size)
            f.write(struct.pack("<Q", len(HB)))
            f.write(HB)
            f.truncate(OBASE + TOTAL)
    t0 = time.time()
    with Pool(a.workers) as p:
        for k, i in enumerate(p.imap_unordered(shard, SHARDS)):
            el = time.time() - t0
            if k % 8 == 7 or k + 1 == len(SHARDS):
                print(f"  {k + 1}/{len(SHARDS)} shards, {el:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if a.verify and not run_verify(PART):
        raise SystemExit(f"verify failed: {PART} kept, not renamed")
    if a.shards:
        print(f"--shards: {PART} holds only shards {a.shards}; not renamed (the engine does not load it)", flush=True)
    else:
        fd = os.open(PART, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        os.replace(PART, OUT)
        dfd = os.open(os.path.dirname(os.path.abspath(OUT)), os.O_RDONLY)
        os.fsync(dfd)
        os.close(dfd)
        print(f"wrote {OUT}", flush=True)
