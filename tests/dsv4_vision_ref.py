#!/usr/bin/env python3
"""DeepSeek's image encoder (server/features/vision_deepseek.py) against the vendor's own code, number by number: sizes, patches, rows.
  python3 tests/dsv4_vision_ref.py MODEL_DIR VENDOR_DIR [DEVICE] [IMAGE..]     VENDOR_DIR: vision.py and image_processor.py of the model's repository (inference/)
The vendor's tower runs in fp32 (the reference) and in bf16 (as published); ours must not be farther from fp32 than the vendor's bf16 by more than a third."""
import argparse
import io
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features import vision_deepseek as vd  # noqa: E402
model, vendor, dev, *files = sys.argv[1:] + ([] if len(sys.argv) > 3 else ["cuda:0"])
sys.path.insert(0, vendor)
import image_processor as ip  # noqa: E402
import vision as vv  # noqa: E402

A = argparse.Namespace(vision_patch_size=14, vision_dim=1024, vision_n_heads=16, vision_inter_dim=2816, vision_n_layers=32, vision_rope_theta=1e4, vision_downsample_ratio=3,
                       vision_max_n_token=1024, vision_min_pixels=544 * 544, vision_max_wh_ratio=None, dim=5120)
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok    " if ok else "FAILED", what, flush=True)


r = np.random.default_rng(1)
sizes = [(int(a), int(b)) for a, b in np.exp(r.uniform(0, 9.5, (20000, 2)))] + [(1, 1), (1, 9000), (9000, 1), (544, 544), (1920, 1080), (4032, 3024), (14, 14)]
wrong = [s for s in sizes if ip.plan_image_grid(*s, A)[2:] != vd.size_of(*s) or ip.num_image_tokens(*ip.plan_image_grid(*s, A)[:2]) != vd.rows_of(*vd.size_of(*s))]
check(not wrong, f"sizes and positions of {len(sizes)} images as the vendor's {wrong[:3]}")

with torch.device("meta"):
    vit, al = vv.ViT(A), vv.Aligner(A)
with safe_open(vd.files(model), "pt") as st:
    W = {k: st.get_tensor(k) for k in st.keys()}


def tower(dt):
    a = vit.to_empty(device=dev), al.to_empty(device=dev)
    for m, p in zip(a, ("vision.", "aligner.")):
        m.to(dt)
        m.load_state_dict({k[len(p):]: t for k, t in W.items() if k.startswith(p)}, strict=True)
        if dt == torch.bfloat16:   # (norm weights are fp32 parameters there)
            [setattr(x, "weight", torch.nn.Parameter(x.weight.float())) for x in m.modules() if isinstance(x, vv.RMSNorm)]
    return a


def picture(w, h):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    for i in range(60):
        x, y = r.integers(0, w), r.integers(0, h)
        d.rectangle([x, y, x + w // 9, y + h // 11], fill=tuple(int(c) for c in r.integers(0, 255, 3)))
        d.text((int(r.integers(0, w)), int(r.integers(0, h))), f"line {i}", fill="black")
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


pics = {os.path.basename(f): open(f, "rb").read() for f in files} | {"1920 x 1080": picture(1920, 1080), "300 x 200": picture(300, 200), "500 x 3000": picture(500, 3000)}
enc = vd.DeepseekVision(model, dev)
for name, data in pics.items():
    p, vh, vw, lh, lw = ip.load_image({"data": data}, A)
    mine, grid = enc.preprocess(Image.open(io.BytesIO(data)))
    check(grid == (1, vh, vw) and torch.equal(torch.from_numpy(mine).to(torch.bfloat16), p.flatten(1)), f"{name}: the same {vh} x {vw} patches")
    out = {}
    for dt in (torch.float32, torch.bfloat16):
        with torch.no_grad(), torch.device(dev):   # (the vendor's tables lie on the default device)
            a, b = tower(dt)
            vv.get_vision_cos_sin.cache_clear()
            out[dt] = b(a(p.to(dev, dt), vh, vw), vh, vw).float().cpu()
    t = time.time()
    e = enc.encode(mine, grid).float().cpu()
    t = time.time() - t
    far = lambda x: ((x - out[torch.float32]).norm() / out[torch.float32].norm()).item()   # noqa: E731
    cos = torch.cosine_similarity(e, out[torch.float32]).min().item()
    check(e.shape == (lh * lw, 5120) and far(e) <= far(out[torch.bfloat16]) * 1.33, f"{name}: distance to fp32 {far(e):.4f}, the vendor's bf16 {far(out[torch.bfloat16]):.4f}; worst row cosine {cos:.5f}; {1000 * t:.0f} ms")
    rows = enc.embed(data)[1]
    ty = ip.image_token_types(lh, lw)
    check(len(rows) == len(ty) and all(torch.equal(rows[ty == k], W[n].expand(int((ty == k).sum()), -1)) for k, n in ((ip.IMAGE_START, "image_start"), (ip.IMAGE_NEW_LINE, "image_newline"), (ip.IMAGE_END, "image_end"))), f"{name}: {len(rows)} positions, delimiters where the vendor has them")
print("FAILED" if bad else "all ok")
sys.exit(bad != 0)
