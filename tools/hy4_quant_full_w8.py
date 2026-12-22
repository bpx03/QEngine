#!/usr/bin/env python3
"""Build Hy4-Flash-FullW8A16-EngramINT8 from Hy4-Flash-W8A16-EngramINT8.

Reuses all 86 already-quantized shards (4 INT8 Engram shards + 82 W8A16 routed-expert shards = 215.58 GB)
via hardlinks (--link-unchanged, default when on the same filesystem) or copy, and quantizes only the
large non-routed BF16 linear weights across the remaining 62 shards using the exact Hy4/QFN L_2.4
BF16-grid symmetric group-128 INT8 recipe (pack-quantized I32 + BF16 weight_scale + I64 weight_shape).

Quantized non-routed matrices (all shapes have N % 16 == 0 and K % 128 == 0):
  - Attention: q_a_proj, kv_a_proj_with_mqa, linear_gate, o_proj (42 layers)
  - Dense L0 MLP: gate_proj, up_proj, down_proj
  - MoE shared & latent projs: shared_experts.{gate,up,down}_proj, routed_expert_{down,up}_proj (41 layers)
  - Engram linear projs: engram_layer.{key_projs.0..3, value_proj} (4 layers)
  - DFly2 drafter: dfly_layers.{0..4}.self_attn.{q_a_proj,kv_a_proj_with_mqa,linear_gate,o_proj},
                   dfly_layers.{0..4}.mlp.{gate,up,down}_proj,
                   dfly_layers.hidden_correction.{gate,up,down}_proj

Kept in BF16/FP32 (sensitive / small / pre-absorption):
  - q_b_proj, kv_b_proj (kept BF16 so MLA absorb_kv_b runs without double-quantization; post-absorption
    a_wq_abs can optionally be quantized at load time in src/models/hy4/load.cuh)
  - embed_tokens, lm_head, norms, biases, routers (mlp.gate), hyper-connections (hc_*),
    compressed_indexer.*, learnable_sink_param, vit.* (SigLIP2 vision encoder)
"""
import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_grad_enabled(False)

QUANT_PATTERNS = [
    re.compile(r"^model\.layers\.\d+\.self_attn\.(q_a_proj|kv_a_proj_with_mqa|linear_gate|o_proj)\.weight$"),
    re.compile(r"^model\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.routed_expert_(down_proj|up_proj)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.engram_layer\.(key_projs\.\d+|value_proj)\.weight$"),
    re.compile(r"^model\.dfly_layers\.\d+\.self_attn\.(q_a_proj|kv_a_proj_with_mqa|linear_gate|o_proj)\.weight$"),
    re.compile(r"^model\.dfly_layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"),
    re.compile(r"^model\.dfly_layers\.hidden_correction\.(gate_proj|up_proj|down_proj)\.weight$"),
]


def should_quantize(name: str) -> bool:
    return any(p.fullmatch(name) for p in QUANT_PATTERNS)


def quant_l24_group128(w: torch.Tensor, search: int, norm: float, maxshrink: float, dev: str, name: str):
    """Exact BF16-grid symmetric group-128 INT8 with Lp clip-ratio search."""
    assert w.ndim == 2, f"{name}: expected 2D, got {tuple(w.shape)}"
    n, k = w.shape
    assert n % 16 == 0 and k % 128 == 0, f"{name}: shape {(n, k)} not compatible with N%16==0, K%128==0"
    wf = w.to(device=dev, dtype=torch.float32).reshape(n, k // 128, 128)
    if not bool(torch.isfinite(wf).all()):
        raise ValueError(f"{name}: NaN/Inf detected")
    amax = wf.abs().amax(dim=-1, keepdim=True)
    use_l2 = (norm == 2.0)

    def eval_ratio(ratio: float):
        s = (amax * (ratio / 127.0)).to(torch.bfloat16).float()
        s = torch.where(s > 0, s, torch.where(amax > 0, torch.full_like(s, 2.0 ** -133), torch.ones_like(s)))
        q = torch.round(wf / s).clamp_(-127.0, 127.0)
        diff = q * s - wf
        err = (diff * diff).sum(dim=-1, keepdim=True) if use_l2 else diff.abs().pow(norm).sum(dim=-1, keepdim=True)
        return q, s, err

    best_q, best_s, best_err = eval_ratio(1.0)
    if search > 0:
        for i in range(1, search + 1):
            ratio = 1.0 - maxshrink * (i / float(search))
            q, s, err = eval_ratio(ratio)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
            best_q = torch.where(better, q, best_q)

    # Metrics
    recon = best_q * best_s
    rel_l2 = float((recon - wf).norm().item() / max(wf.norm().item(), 1e-12))

    # Pack signed [-127, 127] -> offset-binary uint8 (+128) -> 4 bytes per little-endian int32
    u8 = (best_q.to(torch.int16) + 128).to(torch.uint8).reshape(n, k // 4, 4).to(torch.int32)
    packed = (u8[..., 0] | (u8[..., 1] << 8) | (u8[..., 2] << 16) | (u8[..., 3] << 24)).contiguous().cpu()
    scales = best_s.squeeze(-1).to(torch.bfloat16).contiguous().cpu()
    shape_t = torch.tensor([n, k], dtype=torch.int64)
    return packed, scales, shape_t, rel_l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source Hy4-Flash-W8A16-EngramINT8 directory")
    ap.add_argument("--out", required=True, help="Output Hy4-Flash-FullW8A16-EngramINT8 directory")
    ap.add_argument("--search", type=int, default=100, help="Clip-ratio search grid steps (default 100)")
    ap.add_argument("--norm", type=float, default=2.4, help="Lp norm exponent (default 2.4)")
    ap.add_argument("--maxshrink", type=float, default=0.20, help="Max clip shrink (default 0.20)")
    ap.add_argument("--dev", default="cuda:0", help="Torch device (default cuda:0)")
    ap.add_argument("--copy-unchanged", action="store_true", help="Copy instead of hardlinking untouched shards")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    idx_path = os.path.join(args.src, "model.safetensors.index.json")
    idx = json.load(open(idx_path))
    wmap = idx["weight_map"]

    # Group keys by shard
    by_shard = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)

    # Copy non-safetensor metadata/config/tokenizer files
    for fname in sorted(os.listdir(args.src)):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json" or fname == "README.md":
            continue
        sp = os.path.join(args.src, fname)
        dp = os.path.join(args.out, fname)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    new_wmap = {}
    total_bytes = 0
    n_linked = 0
    n_rewritten = 0
    n_q_mats = 0
    bf16_bytes_in = 0
    w8_bytes_out = 0
    rel_errs = []

    dev = args.dev if (args.dev.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    print(f"Quantizing non-routed BF16 matrices on {dev} (search={args.search}, norm={args.norm}, maxshrink={args.maxshrink})")

    for sh in sorted(by_shard.keys()):
        keys = by_shard[sh]
        qkeys = [k for k in keys if should_quantize(k)]
        sp = os.path.join(args.src, sh)
        dp = os.path.join(args.out, sh)

        if not qkeys:
            if os.path.exists(dp):
                os.unlink(dp)
            if args.copy_unchanged:
                shutil.copy2(sp, dp)
            else:
                os.link(sp, dp)
            for k in keys:
                new_wmap[k] = sh
            total_bytes += os.path.getsize(dp)
            n_linked += 1
            continue

        out_tensors = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if k in qkeys:
                    base = k[:-len(".weight")]
                    bf16_bytes_in += t.numel() * t.element_size()
                    packed, scales, shape_t, rel = quant_l24_group128(
                        t, args.search, args.norm, args.maxshrink, dev, k
                    )
                    out_tensors[base + ".weight_packed"] = packed
                    out_tensors[base + ".weight_scale"] = scales
                    out_tensors[base + ".weight_shape"] = shape_t
                    new_wmap[base + ".weight_packed"] = sh
                    new_wmap[base + ".weight_scale"] = sh
                    new_wmap[base + ".weight_shape"] = sh
                    w8_bytes_out += packed.numel() * 4 + scales.numel() * 2 + shape_t.numel() * 8
                    n_q_mats += 1
                    rel_errs.append((rel, k))
                else:
                    out_tensors[k] = t
                    new_wmap[k] = sh

        tmp = dp + ".part"
        save_file(out_tensors, tmp)
        os.replace(tmp, dp)
        total_bytes += os.path.getsize(dp)
        n_rewritten += 1
        if n_rewritten % 10 == 0 or sh.endswith("00148-of-00148.safetensors"):
            print(f"  [{time.time()-t0:5.1f}s] {sh}: rewritten {n_rewritten} shards, {n_q_mats} matrices quantized", flush=True)

    out_idx = {
        "metadata": {
            "total_size": total_bytes,
            "format": "hy4-full-w8a16-engram-int8",
            "quant_recipe": f"sym-int8-g128-bf16scale-L{args.norm}-search{args.search}-maxshrink{args.maxshrink}",
            "non_routed_quantized_matrices": n_q_mats,
        },
        "weight_map": new_wmap,
    }
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump(out_idx, f, indent=2, sort_keys=True)

    rel_errs.sort(reverse=True)
    mean_rel = sum(r for r, _ in rel_errs) / max(1, len(rel_errs))
    print(f"\nDONE in {time.time()-t0:.1f}s:")
    print(f"  Shards: {n_linked} untouched ({'copied' if args.copy_unchanged else 'hardlinked'}), {n_rewritten} rewritten")
    print(f"  Quantized non-routed matrices: {n_q_mats} ({bf16_bytes_in/1e9:.2f} GB BF16 -> {w8_bytes_out/1e9:.2f} GB W8, saved {(bf16_bytes_in-w8_bytes_out)/1e9:.2f} GB)")
    print(f"  Relative L2 quant error: mean={mean_rel*100:.3f}%, max={rel_errs[0][0]*100:.3f}% ({rel_errs[0][1]})")
    print("  Top-5 highest relative L2 error matrices:")
    for r, k in rel_errs[:5]:
        print(f"    {r*100:.3f}%  {k}")


if __name__ == "__main__":
    main()
