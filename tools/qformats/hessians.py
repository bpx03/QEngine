"""Shipped layer-mean Hessians (qengine-convert --mode quality --hessians FILE).

A Hessian file holds, per layer, the GPTQ input statistics of the classes quality mode calibrates, measured once on
the official BF16 base with the public calibration set (qformats/calib.py), so a fine-tune's changed units can get
GPTQ codes without a calibration forward of the fine-tune:

  model.language_model.layers.L.moe_gate_up    F32 [H, H]  sum_t (sum_k w_tk^2) x_t x_t^T / T   (routed experts gate_up)
  model.language_model.layers.L.moe_down       F32 [I, I]  sum over routed (t, e) of w_te^2 h_te h_te^T / T, h = the
                                                           base expert's silu(gate) * up                (routed down)
  model.language_model.layers.L.shared_gate_up F32 [H, H]  sum_t g_t^2 x_t x_t^T / T, g = sigmoid(shared_expert_gate x)
  model.language_model.layers.L.shared_down    F32 [Is, Is] the same weights over the shared expert's h       (optional)
  model.language_model.layers.L.ple_kv         F32 [P, P]  sum_t x_t x_t^T / T of the PLE input (key / value proj)

x = the layer's MoE input rows of the BF16 trunk (the official recipe's Hessian inputs), T = the calibration rows.
Routed experts share one Hessian per layer and projection (the layer-mean form: measured on the base at KL 0.0755 vs
0.0751 for per-expert Hessians); the shared expert and PLE Hessians are the full mode's own (one per layer
anyway), normalized by T. GPTQ is invariant to a common scale of H (relative damping, H-diagonal-weighted scale
search), so the normalization changes no code beyond float rounding.

Metadata (strings): format "qengine-hessians", version, family, form "layer-mean", source (the BF16 base id and the
sha256 of its index: what the manifest calls source), layers, rows, cases, calibration (JSON: the calibration record
id), classes, target, base, tool (no date: the same inputs and tool version give the same bytes). A file is checked
against the base manifest before anything is written: family, the BF16 source by its index sha256 (the id is a label:
a manifest built locally names the source directory, the published one the HF repo), dims, the classes the plan
needs, finite values; its sha256 is part of the checkpoint id and the GPTQ store key.
"""
import json
import os
import re
import time

import numpy as np

from .st import FormatError, Source, read_header, save_file

FORMAT, VERSION = "qengine-hessians", "1"
P = "model.language_model."
KINDS = ("moe_gate_up", "moe_down", "shared_gate_up", "shared_down", "ple_kv")
CLASS_KINDS = {"routed experts": ("moe_gate_up", "moe_down"), "shared expert": ("shared_gate_up", "shared_down"),
               "PLE key / value proj": ("ple_kv",)}
_NAME = re.compile(r"^model\.language_model\.layers\.(\d+)\.(" + "|".join(KINDS) + r")$")
FILE = "qengine_hessians.safetensors"


def name(L, kind):
    return f"{P}layers.{L}.{kind}"


def kind_of(unit):
    """the Hessian kind a GPTQ job unit uses (quality.gptq_units' entries)"""
    b, cls = unit["bname"], unit["class"]
    if cls == "routed experts":
        return "moe_gate_up" if b.endswith("gate_up_proj") else "moe_down"
    if cls == "shared expert":
        return "shared_gate_up" if b.endswith("gate_up_proj") else "shared_down"
    if cls == "PLE key / value proj":
        return "ple_kv"
    raise ValueError(f"{b}: class {cls!r} has no shipped Hessian")


def load_info(path):
    """(info dict, list of refusals) of a Hessian file: its metadata and {layer: {kind: shape}}; nothing is read
    beyond the header"""
    bad = []
    try:
        h, meta, _ = read_header(path)
    except (OSError, FormatError) as ex:
        return None, [f"--hessians {path}: {ex}"]
    meta = meta or {}
    if meta.get("format") != FORMAT:
        return None, [f"--hessians {path}: not a qengine Hessian file (metadata format {meta.get('format')!r}, "
                      f"expected {FORMAT!r}: the release asset {FILE} of the official checkpoint)"]
    if meta.get("version") != VERSION:
        return None, [f"--hessians {path}: version {meta.get('version')!r}, this tool reads {VERSION!r}"]
    layers = {}
    for k, v in h.items():
        m = _NAME.match(k)
        if not m:
            bad.append(f"--hessians {path}: unknown tensor {k}")
            continue
        sh = v["shape"]
        if v["dtype"] != "F32" or len(sh) != 2 or sh[0] != sh[1] or not sh[0]:
            bad.append(f"--hessians {path}: {k} is {v['dtype']} {sh}, not a square F32 matrix")
            continue
        layers.setdefault(int(m.group(1)), {})[m.group(2)] = sh[0]
    try:
        src = json.loads(meta.get("source") or "{}")
        calib = json.loads(meta.get("calibration") or "{}")
    except ValueError:
        return None, [f"--hessians {path}: metadata source / calibration are not JSON"]
    info = {"family": meta.get("family"), "form": meta.get("form"), "source": src, "calibration": calib,
            "rows": int(meta.get("rows") or 0), "cases": int(meta.get("cases") or 0), "layers": layers,
            "made": meta.get("made"), "tool": meta.get("tool")}
    return info, bad


def check(info, man, fam, jobs, widths):
    """(refusals, notes) of a Hessian file (load_info) against the base manifest, the family and the plan's GPTQ jobs
    ({layer: [unit]}): family, the BF16 source (by its index sha256 when both carry one, else by id), every needed
    (layer, kind) present with its width (widths: {kind: K}; a kind not in it or None is not width-checked)"""
    out, notes = [], []
    if info["family"] != fam:
        out.append(f"the Hessian file is for {info['family']!r}, the source is {fam!r}")
    ms = man.get("source") or {}
    hs = info["source"] or {}
    hx, mx = hs.get("index_sha256"), ms.get("index_sha256")
    if hx and mx:  # (review M1 of R6) the bytes decide; the ids are labels (a local manifest names the directory)
        if hx != mx:
            out.append(f"the Hessian file was measured on another BF16 checkpoint than the one your base manifest was "
                       f"built from (index sha256 {hx[:12]} '{hs.get('id')}' vs {mx[:12]} '{ms.get('id')}'): if "
                       "your manifest is right, use the Hessian file published in the same qengine-assets/ folder "
                       "as the official manifest (or --calib); if the Hessians are right, build the manifest from the "
                       "BF16 checkpoint they name (qengine-convert manifest --src)")
        elif hs.get("id") != ms.get("id"):
            notes.append(f"the Hessian file names its BF16 source {hs.get('id')!r}, the manifest {ms.get('id')!r}: the "
                         "same checkpoint (index sha256 equal)")
    elif hs.get("id") != ms.get("id"):
        out.append(f"the Hessian file was measured on {hs.get('id')!r}, the base manifest was built from "
                   f"{ms.get('id')!r} and one of them has no index sha256 to compare: use the Hessian file published "
                   "with the official manifest, or build the manifest with --source-id the file's id")
    if info["form"] != "layer-mean":
        out.append(f"Hessian form {info['form']!r}: this tool reads layer-mean")
    miss = {}
    for L, us in sorted(jobs.items()):
        for u in us:
            k = kind_of(u)
            got = info["layers"].get(L, {}).get(k)
            if got is None:
                miss.setdefault(u["class"], []).append(L)
                continue
            w = widths.get(k)
            if w and got != w:
                out.append(f"--hessians: layer {L} {k} is [{got}, {got}], the model needs [{w}, {w}]")
    for cls, Ls in miss.items():
        Ls = sorted(set(Ls))
        out.append(f"--hessians: no Hessian for {cls} in layer(s) {', '.join(map(str, Ls[:6]))}"
                   f"{' ...' if len(Ls) > 6 else ''} (the file holds {', '.join(sorted({k for v in info['layers'].values() for k in v}))}): "
                   "use the file published for this target, or --calib for a calibration forward")
    return out, notes


def nonfinite(path, jobs):
    """refusals for NaN / Inf in the matrices the plan's GPTQ jobs read (one read of each, before anything is written:
    review L2 of R6)"""
    need = sorted({(L, kind_of(u)) for L, us in jobs.items() for u in us})
    if not need:
        return []
    S = Source(path)
    try:
        bad = [name(L, k) for L, k in need if name(L, k) in S and not np.isfinite(S.get(name(L, k))).all()]
    finally:
        S.close()
    return [f"--hessians {path}: non-finite values in {', '.join(bad[:4])}{' ...' if len(bad) > 4 else ''}"] if bad else []


class Shipped:
    """the Hessians of one file for the GPTQ step: H(L, kind) -> torch float64 [K, K] on the device"""

    def __init__(self, path):
        self.S = Source(path)

    def get(self, L, kind, dev):
        import torch
        a = self.S.get(name(L, kind))
        if not np.isfinite(a).all():
            raise ValueError(f"{name(L, kind)}: non-finite values in the Hessian file")
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(dev)

    def close(self):
        self.S.close()


# ---------------------------------------------------------------- making a file (the release-asset generator)
def compute_layer(x, view_f32, has, pre, E, topk, xp=None, batch=16):
    """one layer's Hessians {kind: torch float64} from its MoE input rows x [T, H] (fp32, on the device) and the base
    weights (view_f32(name, e=None) -> torch fp32 on x's device; has(name)); xp: the PLE input rows [T, P] or None"""
    import torch
    from . import gptq as G
    T = x.shape[0]
    out = {}
    route = G.route_of(x, view_f32(pre + "gate.weight"), min(topk, E))
    out["moe_gate_up"], out["moe_down"] = G.layer_mean_hessians(
        x, route, lambda es: torch.stack([view_f32(pre + "experts.gate_up_proj", e) for e in es]), E, batch=batch)
    if has(pre + "shared_expert_gate.weight"):
        gw = view_f32(pre + "shared_expert_gate.weight")
        Wg, Wu = view_f32(pre + "shared_expert.gate_proj.weight"), view_f32(pre + "shared_expert.up_proj.weight")
        Hm, Hsd = G.shared_hessians(x, Wg, Wu, gw)
        out["shared_gate_up"], out["shared_down"] = Hm / T, Hsd / T
    if xp is not None:
        out["ple_kv"] = G.hess(xp) / xp.shape[0]
    return out


def compute_job(path, log=print):
    """the torch step of the generator (`qengine_convert.py _hessians --job FILE`): per layer a part file
    <out_dir>/hess_LXX.safetensors (resumable by its key), then the Hessian file"""
    import torch
    from .quality import _rows, _finite_rows
    from .srcview import View, unit_f32
    job = json.load(open(path))
    dev = torch.device(job["device"])
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    if job.get("threads"):
        torch.set_num_threads(job["threads"])
    V = View({"dir": job["src"], "lora": None})
    os.makedirs(job["parts"], exist_ok=True)

    def f32(nm, e=None):
        return torch.from_numpy(np.ascontiguousarray(unit_f32(V, nm, e))).to(dev)
    for L in range(job["layers"]):
        op = os.path.join(job["parts"], f"hess_L{L:02d}.safetensors")
        if os.path.exists(op) and (read_header(op)[1] or {}).get("key") == job["key"]:
            log(f"[hessians] layer {L}: done before (same key)")
            continue
        t0 = time.time()
        xh = _rows(os.path.join(job["x"], f"moe_L{L:02d}.bf16"), job["hidden"]).float()
        _finite_rows(xh, "MoE input", L)
        xp = None
        pp = os.path.join(job["x"], f"ple_L{L:02d}.bf16")
        if os.path.exists(pp):
            xp = _rows(pp, job["ple_dim"]).float()
            _finite_rows(xp, "PLE input", L)
            xp = xp.to(dev)
        hs = compute_layer(xh.to(dev), f32, lambda n: n in V, f"{P}layers.{L}.mlp.", job["experts"], job["topk"], xp=xp)
        out = {name(L, k): v.float().cpu().numpy() for k, v in hs.items()}
        save_file(out, op + ".tmp", metadata={"key": job["key"], "rows": str(int(xh.shape[0]))})
        os.replace(op + ".tmp", op)
        log(f"[hessians] layer {L}: {', '.join(sorted(hs))} from {int(xh.shape[0])} rows, {time.time() - t0:.1f} s")
    V.close()
    return 0


def assemble(parts_dir, layers, out, meta, kinds=KINDS):
    """the Hessian file from the per-layer parts: only `kinds` (a target's calibrated classes), metadata `meta`"""
    t = {}
    rows = None
    for L in range(layers):
        S = Source(os.path.join(parts_dir, f"hess_L{L:02d}.safetensors"))
        r = int((read_header(os.path.join(parts_dir, f"hess_L{L:02d}.safetensors"))[1] or {}).get("rows") or 0)
        rows = r if rows is None else rows
        if r != rows:
            raise ValueError(f"layer {L}: {r} rows, layer 0 had {rows}")
        for k in kinds:
            if name(L, k) in S:
                t[name(L, k)] = np.ascontiguousarray(S.get(name(L, k)), dtype=np.float32)
        S.close()
    m = {"format": FORMAT, "version": VERSION, "form": "layer-mean", "rows": str(rows), "layers": str(layers),
         "classes": ",".join(k for k in KINDS if any(n.endswith("." + k) for n in t))}
    # (review L4 of R6) no build date unless the caller passes "made": the same inputs give the same bytes
    m.update({k: (v if isinstance(v, str) else json.dumps(v, sort_keys=True)) for k, v in meta.items()})
    save_file(t, out + ".tmp", metadata=m)
    os.replace(out + ".tmp", out)
    return out


__all__ = ["FORMAT", "VERSION", "KINDS", "CLASS_KINDS", "FILE", "name", "kind_of", "load_info", "check", "nonfinite",
           "Shipped",
           "compute_layer", "compute_job", "assemble"]
