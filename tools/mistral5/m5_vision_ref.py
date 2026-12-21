#!/usr/bin/env python3
"""CPU fp32 reference of the Mistral 5 Nano vision encoder (the target for the GPU encoder). Written from the vendor's
published definition (params.json "vision_encoder", tensor names and shapes).

  m5_vision_ref.py make  OUTDIR                 the three synthetic test images (PNG) into OUTDIR/images
  m5_vision_ref.py run   OUTDIR [IMAGE ...]     embeddings of each image (default: OUTDIR/images/*.png)
  m5_vision_ref.py check OUTDIR IMAGE           the run of one image again, compared with what is stored

Per image NAME, in OUTDIR (all little endian .npy, float32 unless noted):
  NAME.pixels.npy  [3, H, W]   the preprocessed image (resized, normalised): the encoder's input
  NAME.l0.npy      [n, 2048]   the residual after block 0 (n = patches, row-major over the patch grid)
  NAME.enc.npy     [n, 2048]   the encoder output after block 29 (before the projector norm)
  NAME.emb.npy     [rows, 3072] the image rows fed to the text model, row-major over the merged grid
  NAME.json        sizes, the token ids of the image in the prompt, norms

Math (all fp32): patch conv 14x14 stride 14 without bias; RMSNorm (eps 1e-5); 30 blocks: x += wo(attn(rope(wq h),
rope(wk h), wv h)) with h = RMSNorm(x), full attention inside one image, 16 heads of 128; x += w2(silu(w1 h) * w3 h).
2D RoPE: pair k (elements 2k, 2k+1) of a head turns by row * f[2k'] for k < 32 (k' = k) and col * f[2k'+1] for k >= 32
(k' = k - 32), f[i] = theta^(-2i/128). Then RMSNorm (pre_mm_projector_norm), 2x2 merge: the input of merged cell
(i, j) is element d * 4 + a * 2 + b = x[2i + a, 2j + b, d], Linear 8192 -> 2048; adapter w_in 2048 -> 3072, GELU
(tanh), w_out 3072 -> 3072.
"""
import argparse
import glob
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PATCH, MERGE, MAX_SIDE = 14, 2, 1540
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
IMG, IMG_BREAK, IMG_END = 10, 12, 13
EPS = 1e-5


def grid_of(w, h, max_side=MAX_SIDE, cell=PATCH * MERGE):
    """(width, height) in image rows: the long side scaled down to max_side, then each side rounded up to cells of 28"""
    r = max(w / max_side, h / max_side)
    if r > 1:
        w, h = max(round(w / r), 1), max(round(h / r), 1)
    return (w - 1) // cell + 1, (h - 1) // cell + 1


def image_tokens(gw, gh):
    """[IMG] x gw and [IMG_BREAK] per row, the last [IMG_BREAK] is [IMG_END]"""
    t = ([IMG] * gw + [IMG_BREAK]) * gh
    t[-1] = IMG_END
    return t


def preprocess(img):
    """PIL image -> float32 [3, H, W]: transparency onto white, bicubic resize (OpenCV) to the cell grid, CLIP mean/std"""
    import cv2
    from PIL import Image
    if img.mode != "RGB":
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "WHITE")
        bg.paste(rgba, (0, 0), rgba)
        img = bg.convert("RGB")
    gw, gh = grid_of(*img.size)
    a = cv2.resize(np.asarray(img, dtype=np.float32), (gw * PATCH * MERGE, gh * PATCH * MERGE),
                   interpolation=cv2.INTER_CUBIC)
    a = (a / np.float32(255.0) - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1)), (gw, gh)


def load_weights(model_dir):
    """the vision tensors as fp32 torch tensors (names as in the checkpoint)"""
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))["weight_map"]
    pre = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
    names = [k for k in idx if k.startswith(pre)]
    w = {}
    for f in sorted({idx[k] for k in names}):
        with safe_open(os.path.join(model_dir, f), "pt") as st:
            for k in names:
                if idx[k] == f:
                    w[k] = st.get_tensor(k).float()
    return w


def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g


def rope_angles(rows, cols, hd, theta):
    f = theta ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)  # hd / 2 frequencies
    return torch.cat([rows[:, None].double() * f[0::2], cols[:, None].double() * f[1::2]], -1)  # [n, hd / 2]


def rope(x, cos, sin):
    """x [n, heads, hd]: pairs (2k, 2k+1) turned by angle k"""
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


@torch.no_grad()
def encode(w, pixels, cfg, keep=None):
    """pixels [3, H, W] -> image rows [rows, dim]; keep: dict for the intermediates (l0, enc)"""
    D, heads, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
    hd = D // heads
    x = F.conv2d(torch.from_numpy(pixels)[None], w["vision_encoder.patch_conv.weight"], stride=PATCH)[0]  # [D, gh, gw]
    gh, gw = x.shape[1:]
    x = x.reshape(D, -1).t().contiguous()  # [n, D] row-major over the grid
    n = x.shape[0]
    x = rms(x, w["vision_encoder.ln_pre.weight"])
    k = torch.arange(n)
    ang = rope_angles(k // gw, k % gw, hd, cfg["rope_theta"])
    cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    for i in range(L):
        p = f"vision_encoder.transformer.layers.{i}."
        h = rms(x, w[p + "attention_norm.weight"])
        q = rope((h @ w[p + "attention.wq.weight"].t()).view(n, heads, hd), cos, sin)
        kk = rope((h @ w[p + "attention.wk.weight"].t()).view(n, heads, hd), cos, sin)
        v = (h @ w[p + "attention.wv.weight"].t()).view(n, heads, hd)
        s = torch.einsum("qhd,khd->hqk", q, kk) / hd ** 0.5
        a = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v).reshape(n, D)
        del s, q, kk, v
        x = x + a @ w[p + "attention.wo.weight"].t()
        h = rms(x, w[p + "ffn_norm.weight"])
        x = x + (F.silu(h @ w[p + "feed_forward.w1.weight"].t()) * (h @ w[p + "feed_forward.w3.weight"].t())) \
            @ w[p + "feed_forward.w2.weight"].t()
        if keep is not None and i == 0:
            keep["l0"] = x.clone()
    if keep is not None:
        keep["enc"] = x.clone()
    x = rms(x, w["pre_mm_projector_norm.weight"])
    m = MERGE
    x = x.view(gh // m, m, gw // m, m, D).permute(0, 2, 4, 1, 3).reshape(-1, D * m * m)  # [cells, d * 4 + a * 2 + b]
    x = x @ w["patch_merger.merging_layer.weight"].t()
    x = F.gelu(x @ w["vision_language_adapter.w_in.weight"].t(), approximate="tanh")
    return x @ w["vision_language_adapter.w_out.weight"].t()


# ---------------------------------------------------------------- test images

def make_images(outdir):
    """three small deterministic images: square, odd sizes with text (rounding up), wide RGBA (scaled down, alpha)"""
    from PIL import Image, ImageDraw
    d = os.path.join(outdir, "images")
    os.makedirs(d, exist_ok=True)
    yy, xx = np.mgrid[0:224, 0:224]
    a = np.stack([xx * 255 // 223, yy * 255 // 223, (xx + yy) * 255 // 446], -1).astype(np.uint8)
    im = Image.fromarray(a, "RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle((40, 40, 110, 120), fill=(220, 30, 30))
    dr.ellipse((120, 100, 200, 190), fill=(20, 60, 200))
    im.save(os.path.join(d, "square_224.png"))
    im = Image.new("RGB", (400, 260), (250, 250, 240))
    dr = ImageDraw.Draw(im)
    for j, line in enumerate(("QEngine vision test", "Mistral 5 Nano", "42 + 17 = 59")):
        dr.text((20, 30 + 70 * j), line, fill=(10, 10, 10), font_size=36)
    im.save(os.path.join(d, "text_400x260.png"))
    yy, xx = np.mgrid[0:300, 0:1800]
    a = np.stack([(xx // 60 % 2) * 200 + 30, (yy // 50 % 2) * 180 + 40, np.full_like(xx, 120),
                  np.where(xx < 900, 255, 96)], -1).astype(np.uint8)
    Image.fromarray(a, "RGBA").save(os.path.join(d, "wide_1800x300_rgba.png"))
    return sorted(glob.glob(os.path.join(d, "*.png")))


# ---------------------------------------------------------------- main

def params(model_dir):
    return json.load(open(os.path.join(model_dir, "params.json")))["vision_encoder"]


def run_one(w, cfg, path):
    from PIL import Image
    t0 = time.time()
    with Image.open(path) as im:
        im.load()
        size = im.size
        pixels, (gw, gh) = preprocess(im)
    keep = {}
    emb = encode(w, pixels, cfg, keep)
    meta = {"image": os.path.basename(path), "size": list(size), "resized": [pixels.shape[2], pixels.shape[1]],
            "grid_rows": [gw, gh], "patches": int(keep["enc"].shape[0]), "rows": int(emb.shape[0]),
            "tokens": image_tokens(gw, gh), "emb_rms": float(emb.pow(2).mean().sqrt()),
            "enc_rms": float(keep["enc"].pow(2).mean().sqrt()), "seconds": round(time.time() - t0, 2)}
    return pixels, keep, emb, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("make", "run", "check"))
    ap.add_argument("outdir")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--model", default="models/Mistral-5-Nano")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.outdir, exist_ok=True)
    if a.cmd == "make":
        for p in make_images(a.outdir):
            print(p)
        return 0
    cfg = params(a.model)
    imgs = a.images or sorted(glob.glob(os.path.join(a.outdir, "images", "*.png")))
    if not imgs:
        print("no images (m5_vision_ref.py make OUTDIR first)", file=sys.stderr)
        return 2
    t0 = time.time()
    w = load_weights(a.model)
    print(f"weights: {len(w)} tensors, {sum(t.numel() for t in w.values()) / 1e9:.3f} B parameters, {time.time() - t0:.1f} s",
          flush=True)
    worst = 0.0
    for path in imgs:
        pixels, keep, emb, meta = run_one(w, cfg, path)
        name = os.path.splitext(os.path.basename(path))[0]
        base = os.path.join(a.outdir, name)
        if a.cmd == "check":
            ref = torch.from_numpy(np.load(base + ".emb.npy"))
            err = float((emb - ref).abs().max() / ref.abs().max())
            worst = max(worst, err)
            print(f"{name}: max |diff| / max |ref| = {err:.2e}")
            continue
        np.save(base + ".pixels.npy", pixels)
        np.save(base + ".l0.npy", keep["l0"].numpy())
        np.save(base + ".enc.npy", keep["enc"].numpy())
        np.save(base + ".emb.npy", emb.numpy())
        json.dump(meta, open(base + ".json", "w"))
        print(f"{name}: {meta['size'][0]}x{meta['size'][1]} -> {meta['resized'][0]}x{meta['resized'][1]}, grid "
              f"{meta['grid_rows'][0]}x{meta['grid_rows'][1]} rows ({meta['rows']} rows, {len(meta['tokens'])} prompt "
              f"tokens, {meta['patches']} patches), emb rms {meta['emb_rms']:.4f}, {meta['seconds']} s", flush=True)
    return 1 if a.cmd == "check" and worst > 1e-5 else 0


if __name__ == "__main__":
    sys.exit(main())
