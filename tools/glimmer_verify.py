#!/usr/bin/env python3
"""Compare glimmer_run --dump-dir outputs against PyTorch reference ref_golden.npz."""
import argparse
import os
import numpy as np
from tokenizers import Tokenizer


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def kl_div(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)
    r = r - r.max()
    t = t - t.max()
    pr = np.exp(r)
    pr /= pr.sum()
    pt = np.exp(t)
    pt /= pt.sum()
    mask = pr > 1e-12
    return float(np.sum(pr[mask] * np.log(pr[mask] / np.maximum(pt[mask], 1e-30))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/mnt/infer/QEngine-glimmer/build_glimmer/ref_golden.npz")
    ap.add_argument("--dump-dir", default="/mnt/infer/QEngine-glimmer/build_glimmer/gpu_dump")
    ap.add_argument("--model", default="/mnt/infer/models/muse-glimmer-1.5-30b-int4")
    args = ap.parse_args()

    ref = np.load(args.ref)
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))

    keys = [
        "embd_norm",
        "layer_0_post_attn", "layer_0_out",
        "layer_1_post_attn", "layer_1_out",
        "layer_3_post_attn", "layer_3_out",
        "layer_25_post_attn", "layer_25_out",
        "layer_51_post_attn", "layer_51_out",
        "final_norm",
        "logits_last",
    ]

    print(f"{'Tensor':<22} {'CosSim':>10} {'MaxAbsErr':>11} {'RMSE':>11}")
    print("-" * 58)
    all_ok = True
    for k in keys:
        p = os.path.join(args.dump_dir, f"{k}.f32")
        if not os.path.exists(p):
            print(f"{k:<22} MISSING")
            all_ok = False
            continue
        r = ref[k].astype(np.float32)
        g = np.fromfile(p, dtype=np.float32).reshape(r.shape)
        cs = cos_sim(r, g)
        diff = np.abs(r - g)
        mx = float(diff.max())
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        flag = "" if cs > 0.999 else "  <-- CHECK"
        if cs <= 0.995:
            all_ok = False
        print(f"{k:<22} {cs:10.6f} {mx:11.5f} {rmse:11.5f}{flag}")

    r_log = ref["logits_last"].astype(np.float32)
    g_log = np.fromfile(os.path.join(args.dump_dir, "logits_last.f32"), dtype=np.float32)
    kl = kl_div(r_log, g_log)
    r_top = np.argsort(-r_log)[:10]
    g_top = np.argsort(-g_log)[:10]
    print(f"\nKL(ref || gpu) = {kl:.6e}")
    print(f"Top-1 match: {r_top[0] == g_top[0]} (ref={int(r_top[0])} {tok.decode([int(r_top[0])])!r} vs gpu={int(g_top[0])} {tok.decode([int(g_top[0])])!r})")
    print("GPU Top-5:")
    for tid in g_top[:5]:
        print(f"  id={int(tid):6d}  gpu={float(g_log[tid]):8.4f}  ref={float(r_log[tid]):8.4f}  text={tok.decode([int(tid)])!r}")
    if not all_ok or r_top[0] != g_top[0]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
