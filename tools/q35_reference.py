#!/usr/bin/env python3
"""BF16 reference of Qwen4-35B-A3B (CPU fp32, or a GPU for the calibration forward) and the KL / NLL of an engine run
against it: the reference of `qengine-convert report` and the calibration forward of `qengine-convert --mode quality`.

The HF qwen4_exp modules (transformers' qwen4_moe is a pure subclass of them; run with .venv-ref, requirements-ref.txt),
fp32 compute on the BF16 weights of --src, full sequences without cache, every layer loaded once for all cases (hidden states of all
cases stay in RAM). Writes per case the reference log-softmax rows (fp16) to --out/<case>.npy.

  .venv-ref/bin/python tools/q35_reference.py ref --cases a.json --out DIR      # cases: [{"id", "token_ids"}]
      [--src BF16 DIR] [--lora PEFT DIR [--lora-precision fp32|bf16]] [--threads N]: another BF16 checkpoint of the
      same layout, and a LoRA adapter applied to it with the converter's merge arithmetic (tools/qformats:
      lora.plan_adapter + srcview.View, checked against PEFT's own merge in tests/test_qformats.py): fp32 (default)
      = W + scale B A summed in fp64 and kept in fp32, as the adapter computes unmerged; bf16 = the merged weight
      rounded to bf16 once, as the converter writes it. For the BF16 + LoRA reference of qengine-convert report
  .venv-ref/bin/python tools/q35_reference.py calib --cases CALIB.json --out XDIR [--src] [--lora] [--device cuda:N]
      the calibration forward of qengine-convert --mode quality: MoE / PLE input rows per layer (see calib())
  .venv-ref/bin/python tools/q35_reference.py kl --cases a.json --ref DIR --tf ENGINE.f32 [--json OUT]
      ENGINE.f32: flash_run_q35 FLASH_TF output with FLASH_TF_ROW0=1 (every row, fp32 log-softmax, case after case)
Prints per case and macro (case mean): KL(ref || engine), top-1 agreement, NLL of the reference and of the engine on
the next tokens (scored by tools/qformats/report.kl_score in row chunks; a case with "score_from" is scored from that
row; --json writes the per-case values, NaN / Inf included, and the exit code is 1 when any value is not finite).
"""
import argparse, glob, json, os, struct, sys, time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SRC = ""  # no default checkpoint: pass --src (the BF16 Qwen4-35B-A3B directory)
P = "model.language_model."
V = 248320
DT = torch.float32


def _hf():
    """the HF qwen4_exp modules and text config class, imported on first use (review N3 of R6: `kl` needs numpy and
    torch only, not transformers)"""
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    return modeling_qwen4_exp, Qwen4ExpTextConfig


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


class Src:
    """name -> tensor over every *.safetensors of a checkpoint directory (safetensors' own reader)"""

    def __init__(self, d):
        self.where = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            if os.path.basename(f).startswith("qengine_"):  # (converter assets are not checkpoint files)
                continue
            for k in header(f):
                self.where[k] = f
        self.h = {}

    def _f(self, k):
        f = self.where[k]
        if f not in self.h:
            self.h[f] = safe_open(f, "pt", device="cpu")
        return self.h[f]

    def get(self, k):
        return self._f(k).get_tensor(k)

    def has(self, k):
        return k in self.where

    def rows(self, k, idx):
        sl = self._f(k).get_slice(k)
        return torch.stack([sl[i:i + 1][0] for i in idx])


def src_dir(a):
    s = a.src or SRC
    if not s or not os.path.isfile(os.path.join(s, "config.json")):
        raise SystemExit(f"--src {s!r}: the BF16 Qwen4-35B-A3B checkpoint directory (config.json + *.safetensors)")
    return s


class NGram(torch.nn.Module):
    def __init__(self, S, pre, rows):
        super().__init__()
        self.S, self.pre, self.rows = S, pre, rows
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        out = [self.S.rows(f"{self.pre}shard_{r // self.rows}.weight", [r % self.rows])[0] for r in flat]
        return torch.stack(out).to(DT).reshape(*ids.shape, -1).to(ids.device)


def load_layer(cfg, S, L, ngram_rows):
    M = _hf()[0]
    orig_emb = torch.nn.Embedding
    torch.nn.Embedding = lambda n, d, *a, **k: orig_emb(1, d)
    try:
        layer = M.Qwen4ExpTextDecoderLayer(cfg, L)
    finally:
        torch.nn.Embedding = orig_emb
    pre = f"{P}layers.{L}."
    sd = {}
    for name, p in layer.named_parameters():
        if "ngram_embedding" in name:
            continue
        sd[name] = S.get(pre + name).float().reshape(p.shape)
    for name, _ in layer.named_buffers():
        if S.has(pre + name):
            sd[name] = S.get(pre + name)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = NGram(S, pre + "ple.ple_embedding.ngram_embedding.", ngram_rows)
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "ngram_embedding" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    return layer.to(DT).eval()


class LoraSrc:
    """Src's API (where, get, has, rows) over a BF16 source with a LoRA adapter applied to the touched tensors:
    precision fp32 = fp32(W + scale B A) (fp64 sum, no bf16 rounding: the adapter as it runs unmerged); bf16 =
    bf16(W + scale B A) rounded once (the converter's merged weight)"""

    def __init__(self, src, lora_dir, precision="fp32"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from qformats import lora as QL, srcview  # noqa: E402
        v0 = srcview.View(src)
        plan, info, refusals = QL.plan_adapter(os.path.abspath(lora_dir), v0)
        v0.close()
        if refusals:
            raise SystemExit("the adapter is refused: " + "; ".join(refusals[:4]))
        self.V = srcview.View({"dir": src, "lora": plan})
        self.S = Src(src)
        self.where = self.S.where
        self.touched = set(plan["merges"])
        self.precision = precision
        bad = srcview.name_problems(self.V, self.touched, self.where)
        if bad:
            raise SystemExit("the reference reads the source by its own tensor names; " + "; ".join(bad[:4]))
        print(f"LoRA {lora_dir}: {len(self.touched)} tensors, applied in {precision}", file=sys.stderr, flush=True)

    def get(self, k):
        if k not in self.touched:
            return self.S.get(k)
        if self.precision == "fp32":
            return torch.from_numpy(self.V.merged_f32(k))
        a = self.V.get(k)  # raw bf16 bits
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)

    def has(self, k):
        return self.S.has(k)

    def rows(self, k, idx):
        if k not in self.touched:
            return self.S.rows(k, idx)
        return self.get(k)[list(idx)]


def ref(a):
    M, Qwen4ExpTextConfig = _hf()
    torch.set_num_threads(a.threads or os.cpu_count())
    cases = json.load(open(a.cases))
    src = src_dir(a)
    cfgj = json.load(open(os.path.join(src, "config.json")))
    cfg = Qwen4ExpTextConfig(**cfgj["text_config"])
    cfg._attn_implementation = "eager"
    S = LoraSrc(src, a.lora, a.lora_precision) if a.lora else Src(src)
    h0 = header(S.where[f"{P}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"])
    ngram_rows = h0[f"{P}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["shape"][0]
    os.makedirs(a.out, exist_ok=True)
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg)
    st = []
    for c in cases:
        ids = c["token_ids"]
        T = len(ids)
        emb = S.rows(P + "embed_tokens.weight", ids).to(DT).unsqueeze(0)
        pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
        st.append({"ids": torch.tensor([ids]), "pe": rot(emb, pos),
                   "mask": torch.full((T, T), torch.finfo(DT).min, dtype=DT).triu(1).view(1, 1, T, T),
                   "h": emb.repeat(1, 1, cfg.hc_count)})
    for L in range(cfg.num_hidden_layers):
        t0 = time.time()
        layer = load_layer(cfg, S, L, ngram_rows)
        t1 = time.time()
        with torch.no_grad():
            for s in st:
                s["h"] = layer(s["h"], position_embeddings=s["pe"], attention_mask=s["mask"], conv_mask=None,
                               past_key_values=None, ple_input_ids=s["ids"])
        del layer
        print(f"layer {L:2d} load {t1 - t0:5.1f}s run {time.time() - t1:6.1f}s", file=sys.stderr, flush=True)
    mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({n: S.get(P + "hyper_connection_mixer." + n).float() for n, _ in mixer.named_parameters()})
    mixer = mixer.to(DT)
    lm = S.get("lm_head.weight").to(DT)
    with torch.no_grad():
        for c, s in zip(cases, st):
            x = mixer(s["h"])[0]
            T = x.shape[0]
            rows = np.empty((T, lm.shape[0]), np.float16)  # (review M6: the logits in row chunks, not T x V fp32)
            for r0 in range(0, T, 256):
                lp = torch.log_softmax((x[r0:r0 + 256] @ lm.t()).float(), -1)
                rows[r0:r0 + 256] = lp.to(torch.float16).numpy()
            tmp = os.path.join(a.out, c["id"] + ".part.npy")
            np.save(tmp, rows)
            os.replace(tmp, os.path.join(a.out, c["id"] + ".npy"))
            print(c["id"], "top1 of last row", int(lp[-1].argmax()), flush=True)


def calib(a):
    """the calibration forward of qengine-convert --mode quality (R5): every case through the BF16 trunk of --src (+ a
    LoRA merged as the converter writes it: bf16, rounded once), layer by layer; the input rows of every layer's MoE
    block (router, routed experts, shared expert) and of the PLE key / value projections are written as bf16 rows
    (case after case) to --out/moe_LXX.bf16 / ple_LXX.bf16. Each layer's input is the BF16 trunk's (not the quantized
    model's): the official recipe. --device cuda:N runs the layers on a GPU (fp32, TF32 off); the hidden states of all
    cases stay in host RAM as bf16 between layers (as the official dump). Resumes after the last finished layer when
    --out/trunk.pt holds the same key: --key from qengine-convert (the content key: cases, every source unit's sha256,
    the adapter's weights and config, device, code), else one derived here from the cases and the paths. A layer whose
    output is not finite stops the run with the case's id (review L1)."""
    import hashlib
    M, Qwen4ExpTextConfig = _hf()
    torch.set_num_threads(a.threads or os.cpu_count())
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    cases = json.load(open(a.cases))
    src = src_dir(a)
    cfgj = json.load(open(os.path.join(src, "config.json")))
    cfg = Qwen4ExpTextConfig(**cfgj["text_config"])
    cfg._attn_implementation = "eager"
    S = LoraSrc(src, a.lora, "bf16") if a.lora else Src(src)
    k0 = f"{P}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    ngram_rows = header(S.where[k0])[k0]["shape"][0]
    H = cfg.hidden_size
    nl = min(cfg.num_hidden_layers, a.layers or cfg.num_hidden_layers)
    os.makedirs(a.out, exist_ok=True)
    key = a.key or hashlib.sha256(json.dumps([[c["token_ids"] for c in cases], os.path.realpath(src),
                                              os.path.realpath(a.lora) if a.lora else None]).encode()).hexdigest()
    dp = os.path.join(a.out, "calib.done")
    if os.path.exists(dp):
        d = json.load(open(dp))
        if d.get("key") == key and d.get("layers", 0) >= nl:
            print(f"calib: done before ({d['layers']} layers, same cases and source)", file=sys.stderr, flush=True)
            return
        os.remove(dp)
    with open(os.path.join(a.out, "seqs.json"), "w") as f:
        json.dump([{"id": c["id"], "src": c.get("src", ""), "T": len(c["token_ids"])} for c in cases], f)
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg).to(dev)
    spath = os.path.join(a.out, "trunk.pt")
    L0, hs = 0, None
    if os.path.exists(spath):
        ck = torch.load(spath, weights_only=True)  # (review N4)
        if ck.get("key") == key:
            L0, hs = ck["L"], ck["h"]
            print(f"resume at layer {L0}", file=sys.stderr, flush=True)
    if hs is None:
        hs = [S.rows(P + "embed_tokens.weight", c["token_ids"]).float().unsqueeze(0).repeat(1, 1, cfg.hc_count)
              .to(torch.bfloat16) for c in cases]
    for L in range(L0, nl):
        t0 = time.time()
        layer = load_layer(cfg, S, L, ngram_rows).to(dev)
        cap = {"moe": [], "ple": []}
        hk = [layer.mlp.register_forward_pre_hook(lambda m, i: cap["moe"].append(i[0].reshape(-1, H).to(torch.bfloat16).cpu()))]
        if layer.ple is not None:
            hk.append(layer.ple.key_proj.register_forward_pre_hook(
                lambda m, i: cap["ple"].append(i[0].reshape(-1, i[0].shape[-1]).to(torch.bfloat16).cpu())))
        with torch.no_grad():
            for i, c in enumerate(cases):
                T = len(c["token_ids"])
                ids = torch.tensor([c["token_ids"]], device=dev)
                pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 1, -1)
                h = hs[i].to(dev).float()
                pe = rot(h[..., :H], pos)
                mask = torch.full((T, T), torch.finfo(DT).min, dtype=DT, device=dev).triu(1).view(1, 1, T, T)
                y = layer(h, position_embeddings=pe, attention_mask=mask, conv_mask=None, past_key_values=None,
                          ple_input_ids=ids)
                if not bool(torch.isfinite(y).all()):
                    raise SystemExit(f"calib: layer {L} of the source produces non-finite activations on case "
                                     f"{c['id']} (a diverged fine-tune or a bf16 overflow)")
                hs[i] = y.to(torch.bfloat16).cpu()
        for x in hk:
            x.remove()
        for nm in ("moe", "ple"):
            if cap[nm]:
                t = torch.cat(cap[nm]).contiguous()
                fn = os.path.join(a.out, f"{nm}_L{L:02d}.bf16")
                t.view(torch.int16).numpy().tofile(fn + ".tmp")
                os.replace(fn + ".tmp", fn)
        del layer, cap
        if (L + 1) % 4 == 0 and L + 1 < nl:
            torch.save({"L": L + 1, "h": hs, "key": key}, spath + ".tmp")
            os.replace(spath + ".tmp", spath)
        print(f"[calib] layer {L:2d} {time.time() - t0:6.1f}s", file=sys.stderr, flush=True)
    with open(os.path.join(a.out, "calib.done"), "w") as f:
        json.dump({"key": key, "layers": nl, "cases": len(cases), "rows": sum(len(c["token_ids"]) for c in cases)}, f)
    if os.path.exists(spath):
        os.remove(spath)


def kl(a):
    from qformats import report as R  # noqa: E402
    cases = json.load(open(a.cases))
    rows = R.kl_score(cases, a.ref, a.tf)
    probs = R.check_rows(rows, [c["id"] for c in cases], "kl")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f)
    g = lambda x: "-" if x is None else f"{x:.6g}"  # noqa: E731  (review L2: 6 significant digits, nan / inf shown)
    print("| case | tokens | rows | KL | top-1 | NLL BF16 | NLL engine |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        r = rows[c["id"]]
        print(f"| {c['id']} | {r['tokens']} | {r['rows']} | {g(r['kl'])} | {g(r['top1'])} | {g(r['nll_ref'])} | "
              f"{g(r['nll_engine'])} |")
    m = R.macro(rows, [c["id"] for c in cases])
    print(f"| **macro** | {m['tokens']} | {m['rows']} | **{g(m['kl'])}** | {g(m['top1'])} | | |")
    for p in probs:
        print("PROBLEM:", p)
    return 1 if probs else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "kl", "calib"])
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--tf", default="")
    ap.add_argument("--src", default="", help="ref / calib: the BF16 checkpoint directory")
    ap.add_argument("--lora", default="", help="ref: a PEFT LoRA adapter applied to --src")
    ap.add_argument("--lora-precision", default="fp32", choices=["fp32", "bf16"],
                    help="ref: fp32 = W + scale B A kept in fp32 (the adapter unmerged); bf16 = merged, rounded once")
    ap.add_argument("--threads", type=int, default=0, help="ref: CPU threads (default all)")
    ap.add_argument("--json", default="", help="kl: write the per-case values to this file")
    ap.add_argument("--device", default="cpu", help="calib: cpu or cuda:N")
    ap.add_argument("--layers", type=int, default=0, help="calib: the first N layers only (default all)")
    ap.add_argument("--key", default="", help="calib: the resume key (qengine-convert passes its content key)")
    a = ap.parse_args()
    if a.mode == "ref":
        ref(a)
        return 0
    if a.mode == "calib":
        calib(a)
        return 0
    return kl(a)


if __name__ == "__main__":
    sys.exit(main())
