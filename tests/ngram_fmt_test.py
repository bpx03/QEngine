#!/usr/bin/env python3
"""Decode check of the quantized n-gram table formats (src/models/qfn/format_ngram.h).

  python3 tests/ngram_fmt_test.py BIN [--dim 160|128] [--model DIR] [--rows N]

BIN is tests/ngram_fmt_unit.cu built with nvcc (it needs one GPU: CUDA_VISIBLE_DEVICES); --dim 128 with the
-DQE_Q35 build (Qwen4-35B rows), 160 (default) with the plain one (Flash-Next). For each format: random-byte
rows, plus real rows of <model>/ngram_<int8|q6|q5|q4g32>.safetensors when present. The binary checks device == host
decode bit for bit; this script decodes the same bytes with numpy (a bit-stream reading of the layout, written apart
from the C++) and checks the host decode against it bit for bit (float32 product, rounded to bf16 to nearest even).
"""
import argparse, os, subprocess, sys, tempfile
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("bin")
ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
ap.add_argument("--rows", type=int, default=20000)
ap.add_argument("--dim", type=int, default=160, choices=[160, 128])
a = ap.parse_args()
DIM = a.dim
NIB = DIM // 2
FMT = {"int8": (DIM + 2, "ngram_int8"), "q6": (NIB + DIM // 4 + 2, "ngram_q6"), "q5": (NIB + DIM // 8 + 2, "ngram_q5"),
       "q4g32": (NIB + DIM // 16, "ngram_q4g32")}


def ref(fmt, d):  # d uint8 [n][rb] -> bf16 bits [n][DIM]
    n = d.shape[0]
    if fmt == "int8":
        q = d[:, :DIM].view(np.int8).astype(np.float32)
        s = np.repeat(d[:, DIM:].copy().view(np.float16).astype(np.float32), DIM, 1)
    else:
        bits = np.unpackbits(d, axis=1, bitorder="little").astype(np.int64)
        u = (bits[:, :4 * DIM].reshape(n, DIM, 4) << np.arange(4)).sum(2)
        rb = d.shape[1]
        if fmt == "q5":
            u += bits[:, 4 * DIM:5 * DIM] << 4
            q, s = u - 16, d[:, rb - 2:rb]
        elif fmt == "q6":
            u += (bits[:, 4 * DIM:6 * DIM].reshape(n, DIM, 2) << np.arange(2)).sum(2) << 4
            q, s = u - 32, d[:, rb - 2:rb]
        else:
            q, s = u - 8, d[:, NIB:rb]
        g = s.shape[1] // 2
        s = np.repeat(s.copy().view(np.float16).astype(np.float32), DIM // g, 1)
        q = q.astype(np.float32)
    f = (q * s).astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((f + 0x7FFF + ((f >> 16) & 1)) >> 16).astype(np.uint16)


fails = 0
with tempfile.TemporaryDirectory() as td:
    for fmt, (rb, stem) in FMT.items():
        path = os.path.join(a.model, stem + ".safetensors")
        for src in ["-"] + ([path] if os.path.exists(path) else []):
            out = os.path.join(td, "o.bin")
            r = subprocess.run([a.bin, fmt, src, str(a.rows), "7", out], capture_output=True, text=True)
            print((r.stdout + r.stderr).strip())
            if r.returncode:
                fails += 1
                continue
            raw = np.fromfile(out, np.uint8)
            d = raw[:a.rows * rb].reshape(a.rows, rb)
            host = raw[a.rows * rb:].view(np.uint16).reshape(a.rows, DIM)
            nb = int((ref(fmt, d) != host).sum())
            print(f"  numpy decode == host decode: {'yes' if nb == 0 else f'NO ({nb} values differ)'}")
            fails += nb != 0
print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
