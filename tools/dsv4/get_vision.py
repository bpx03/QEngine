#!/usr/bin/env python3
"""The image weights of DeepSeek-V4.1-Flash, for --vision 1: fetches only their bytes out of the model's 48 files (0.97 GB of 300) into one file.
  python3 tools/dsv4/get_vision.py DIR          writes DIR/vision.safetensors
The server looks for it in vision/ inside the model's directory (the one with the .gguf files) and beside it; another place: DSV4_VISION_DIR=DIR. The file holds the image
encoder, the vectors that mark an image's start, lines and end, and the router's bias for positions of an image (bias_vl), which GGUF files do not have."""
import http.client
import json
import os
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + "/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"
TENSORS, BYTES = 309, 970599936   # what the file has to hold


def get(name, a=None, b=None):
    q = urllib.request.Request(URL + name, headers={} if a is None else {"Range": f"bytes={a}-{b - 1}"})
    for left in range(4, -1, -1):
        try:
            with urllib.request.urlopen(q, timeout=60) as r:
                d = r.read() if a is None else r.read(b - a + 1)
            if a is not None and len(d) != b - a:
                raise OSError(f"{name}: {len(d)} bytes instead of {b - a} (does the server give parts of a file?)")
            return d
        except (OSError, http.client.HTTPException):   # (IncompleteRead: cut in the middle)
            if not left:
                raise


def wanted(k):
    return k.startswith(("vision.", "aligner.", "image_")) or (k.startswith("layers.") or k.startswith("mtp.")) and k.endswith("gate.bias_vl")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = os.path.join(sys.argv[1], "vision.safetensors")
    os.makedirs(sys.argv[1], exist_ok=True)
    files = {}
    for k, f in json.loads(get("model.safetensors.index.json"))["weight_map"].items():
        if wanted(k):
            files.setdefault(f, []).append(k)

    def part(f):
        n = struct.unpack("<Q", get(f, 0, 8))[0]
        head = json.loads(get(f, 8, 8 + n))
        got = [(k, head[k]["dtype"], head[k]["shape"], get(f, 8 + n + head[k]["data_offsets"][0], 8 + n + head[k]["data_offsets"][1])) for k in files[f]]
        print(f"{f}: {len(got)} tensors", flush=True)
        return got
    with ThreadPoolExecutor(6) as pool:
        t = sorted((x for r in pool.map(part, files) for x in r), key=lambda x: x[0])
    head, at = {}, 0
    for k, dtype, shape, b in t:
        head[k] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(b)]}
        at += len(b)
    if (len(t), at) != (TENSORS, BYTES):
        sys.exit(f"{len(t)} tensors with {at} bytes, expected {TENSORS} with {BYTES}: the model's repository has changed, nothing written")
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(out + ".part", "wb") as o:
        o.write(struct.pack("<Q", len(h)) + h)
        for *_, b in t:
            o.write(b)
    os.replace(out + ".part", out)
    print(f"{out}: {len(t)} tensors, {at / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
