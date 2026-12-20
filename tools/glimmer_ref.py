#!/usr/bin/env python3
"""PyTorch reference forward pass for Meta Muse Glimmer 1.5 (30B INT4 fractional_q4).

Streams layer weights one at a time from model.safetensors.index.json so it runs cleanly
in ~2-4 GB RAM on CPU (even while GPUs are busy) or on GPU if --device cuda:0 is passed.

Dumps golden activations (embd_norm, selected layer outputs, final_norm, logits, top-10,
and greedy tokens) to an .npz file for exact CUDA kernel verification.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer


class ShardReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        self.wmap = idx["weight_map"]
        self.handles = {}

    def get(self, name: str, device: str = "cpu") -> torch.Tensor:
        fname = self.wmap[name]
        if fname not in self.handles:
            self.handles[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="pt", device="cpu"
            )
        t = self.handles[fname].get_tensor(name)
        return t.to(device) if device != "cpu" else t

    def dequant_fq4(self, prefix: str, device: str = "cpu", rows: torch.Tensor | None = None) -> torch.Tensor:
        """Exact fractional_q4 g256 dequantization per packed_quant_config.json."""
        qp = self.get(prefix + ".weight_packed", "cpu")
        sc = self.get(prefix + ".weight_scale", "cpu")
        of = self.get(prefix + ".weight_offset", "cpu")
        if rows is not None:
            qp = qp[rows]
            sc = sc[rows]
            of = of[rows]
        if device != "cpu":
            qp = qp.to(device)
            sc = sc.to(device)
            of = of.to(device)
        N, half_k = qp.shape
        K = half_k * 2
        q_even = (qp & 0x0F).to(torch.float32)
        q_odd = (qp >> 4).to(torch.float32)
        q = torch.stack([q_even, q_odd], dim=-1).reshape(N, K // 256, 256)
        w = (q + of.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)
        return w.reshape(N, K).to(torch.bfloat16)


def rmsnorm(x: torch.Tensor, w: torch.Tensor | None, eps: float, plus_one: bool = True) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r
    if w is not None:
        scale = (1.0 + w.float()) if plus_one else w.float()
        y = y * scale
    return y.to(x.dtype)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Apply HF half-split (rotate_half) RoPE to x [T, H, D]."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, D/2]
    cos = torch.cos(angles).unsqueeze(1)  # [T, 1, D/2]
    sin = torch.sin(angles).unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


def linear_fq4(x_bf16: torch.Tensor, w_bf16: torch.Tensor, int8_act: bool = False) -> torch.Tensor:
    if int8_act:
        xf = x_bf16.float()
        amax = xf.abs().amax(dim=-1, keepdim=True)
        sc = torch.clamp(amax / 127.0, min=2.0 ** -24).to(torch.float16).float()
        xq = torch.round(xf / sc).clamp(-127.0, 127.0) * sc
        x_in = xq.to(torch.bfloat16)
    else:
        x_in = x_bf16
    return F.linear(x_in.float(), w_bf16.float()).to(torch.float32)


@torch.no_grad()
def forward_once(
    reader: ShardReader,
    cfg: dict,
    input_ids: list[int],
    device: str = "cpu",
    int8_act: bool = False,
    dump_layers: set[int] | None = None,
) -> dict:
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    L = tc["num_hidden_layers"]
    nq = tc["num_attention_heads"]
    nkv = tc["num_key_value_heads"]
    D = tc["head_dim"]
    swa_win = tc["sliding_window"]
    rms_eps = tc["rms_norm_eps"]
    post_eps = tc["post_norm_eps"]
    qk_scale = tc["qk_scale_factor"]
    out_mult = tc["output_multiplier"]
    softcap = tc["final_logit_softcapping"]
    layer_types = tc["layer_types"]
    layer_theta = tc["layer_rope_theta"]
    dump_layers = dump_layers or set()

    T = len(input_ids)
    tok_t = torch.tensor(input_ids, dtype=torch.long)
    pos = torch.arange(T, device=device, dtype=torch.long)

    # 1. Embed + scaleless RMSNorm
    emb = reader.dequant_fq4("model.language_model.embed_tokens", device=device, rows=tok_t)
    resid = rmsnorm(emb.float(), None, rms_eps, plus_one=False).float()

    dumps = {"embd_norm": resid.cpu().numpy()}

    t0 = time.monotonic()
    for i in range(L):
        pfx = f"model.language_model.layers.{i}."
        in_ln = reader.get(pfx + "input_layernorm.weight", device)
        post_attn_ln = reader.get(pfx + "post_attention_layernorm.weight", device)
        pre_ffn_ln = reader.get(pfx + "pre_feedforward_layernorm.weight", device)
        post_ffn_ln = reader.get(pfx + "post_feedforward_layernorm.weight", device)

        # Pre-attention norm
        xn = rmsnorm(resid, in_ln, rms_eps, plus_one=True).to(torch.bfloat16)

        # Q, K, V, Gate
        wq = reader.dequant_fq4(pfx + "self_attn.q_proj", device)
        wk = reader.dequant_fq4(pfx + "self_attn.k_proj", device)
        wv = reader.dequant_fq4(pfx + "self_attn.v_proj", device)
        wg = reader.dequant_fq4(pfx + "self_attn.gate_proj", device)

        q = linear_fq4(xn, wq, int8_act).view(T, nq, D)
        k = linear_fq4(xn, wk, int8_act).view(T, nkv, D)
        v = linear_fq4(xn, wv, int8_act).view(T, nkv, D)
        gate = linear_fq4(xn, wg, int8_act)  # [T, nq * D]
        del wq, wk, wv, wg

        # Weightless FP32 QK-norm + qk_scale_factor on Q
        q = rmsnorm(q, None, rms_eps, plus_one=False) * qk_scale
        k = rmsnorm(k, None, rms_eps, plus_one=False)

        # RoPE on sliding layers, NoPE on global layers
        is_swa = layer_types[i] == "sliding_attention"
        theta = float(layer_theta[i])
        if is_swa and theta > 0:
            q = apply_rope_neox(q, pos, theta)
            k = apply_rope_neox(k, pos, theta)

        # GQA SDPA (exact FP32)
        rep = nq // nkv
        k_exp = k.unsqueeze(2).expand(T, nkv, rep, D).reshape(T, nq, D)
        v_exp = v.unsqueeze(2).expand(T, nkv, rep, D).reshape(T, nq, D)

        # [nq, T, D]
        qt = q.transpose(0, 1)
        kt = k_exp.transpose(0, 1)
        vt = v_exp.transpose(0, 1)
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (1.0 / math.sqrt(D))

        # Causal + optional SWA mask
        qi = torch.arange(T, device=device).unsqueeze(1)
        ki = torch.arange(T, device=device).unsqueeze(0)
        mask = ki > qi
        if is_swa:
            mask = mask | (qi - ki >= swa_win)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, vt).transpose(0, 1).reshape(T, nq * D)

        # Sigmoid output gate
        attn_gated = (attn_out * torch.sigmoid(gate)).to(torch.bfloat16)

        wo = reader.dequant_fq4(pfx + "self_attn.o_proj", device)
        o_out = linear_fq4(attn_gated, wo, int8_act)
        del wo

        # Post-attention sandwich norm + residual
        o_norm = rmsnorm(o_out, post_attn_ln, post_eps, plus_one=True)
        resid = resid + o_norm

        if i in dump_layers:
            dumps[f"layer_{i}_post_attn"] = resid.cpu().numpy()

        # Pre-FFN norm + SwiGLU MLP
        xn_ffn = rmsnorm(resid, pre_ffn_ln, rms_eps, plus_one=True).to(torch.bfloat16)
        w_gate = reader.dequant_fq4(pfx + "mlp.gate_proj", device)
        w_up = reader.dequant_fq4(pfx + "mlp.up_proj", device)
        g_out = linear_fq4(xn_ffn, w_gate, int8_act)
        u_out = linear_fq4(xn_ffn, w_up, int8_act)
        del w_gate, w_up

        mlp_act = (F.silu(g_out) * u_out).to(torch.bfloat16)
        w_down = reader.dequant_fq4(pfx + "mlp.down_proj", device)
        d_out = linear_fq4(mlp_act, w_down, int8_act)
        del w_down

        # Post-FFN sandwich norm + residual
        d_norm = rmsnorm(d_out, post_ffn_ln, post_eps, plus_one=True)
        resid = resid + d_norm

        if i in dump_layers:
            dumps[f"layer_{i}_out"] = resid.cpu().numpy()

        if (i + 1) % 13 == 0 or i == 0:
            dt = time.monotonic() - t0
            print(
                f"  layer {i:2d}/{L} ({'SWA' if is_swa else 'GLB'}) "
                f"resid rms={resid.pow(2).mean().sqrt().item():.4f} "
                f"max={resid.abs().max().item():.4f} elapsed={dt:.1f}s",
                flush=True,
            )

    # Final norm
    final_ln = reader.get("model.language_model.norm.weight", device)
    x_final = rmsnorm(resid, final_ln, rms_eps, plus_one=True).to(torch.bfloat16)
    dumps["final_norm"] = x_final.float().cpu().numpy()

    # LM head (last token only for fast dump, or all tokens if T <= 16)
    w_head = reader.dequant_fq4("lm_head", device)
    logits = linear_fq4(x_final[-1:], w_head, int8_act) * out_mult
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    del w_head

    logits_np = logits[0].cpu().numpy()
    dumps["logits_last"] = logits_np
    topv, topi = torch.topk(logits[0], 10)
    dumps["top10_ids"] = topi.cpu().numpy()
    dumps["top10_vals"] = topv.cpu().numpy()
    dumps["input_ids"] = np.array(input_ids, dtype=np.int32)
    return dumps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/infer/models/muse-glimmer-1.5-30b-int4")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ids", default="", help="Comma-separated token IDs instead of --prompt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--int8-act", action="store_true")
    ap.add_argument("--out", default="/mnt/infer/QEngine-glimmer/build_glimmer/ref_golden.npz")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    if args.ids:
        input_ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        bos = cfg["text_config"]["bos_token_id"]
        input_ids = [bos] + tok.encode(args.prompt, add_special_tokens=False).ids

    print(f"Prompt: {args.prompt!r} -> {len(input_ids)} tokens: {input_ids}", flush=True)
    reader = ShardReader(args.model)
    dumps = forward_once(
        reader,
        cfg,
        input_ids,
        device=args.device,
        int8_act=args.int8_act,
        dump_layers={0, 1, 3, 25, 51},
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **dumps)
    print(f"\nSaved golden reference to {args.out}")
    print("Top-10 next token predictions:")
    for tid, val in zip(dumps["top10_ids"], dumps["top10_vals"]):
        piece = tok.decode([int(tid)])
        print(f"  id={int(tid):6d}  logit={float(val):8.4f}  text={piece!r}")


if __name__ == "__main__":
    main()
