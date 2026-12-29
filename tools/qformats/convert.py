"""qengine-convert core: targets, family adapters, the plan step (read and check everything, print source -> method ->
target per tensor class, refuse before a byte is written), the conversion and the machine-written description
(qengine_convert.json + the config.json fields generated from it). numpy only; the Flash exact backend
(tools/convert_flash_next.py) runs as its own process (it needs torch).

Modes:
* exact (W4A16 sources, the integer grid kept word for word):
  q27:int4 / q27:int8: GPTQ v1 / AutoRound / compressed-tensors 27B exports (families.import_27b, the code behind
  tools/import_checkpoint.py; same files byte for byte);
  qfn:d2 / qfn:int4: Intel-style AutoRound Flash-Next exports (tools/convert_flash_next.py with the target's recipe);
  qwen4:w4a16: AutoRound / GPTQ / compressed-tensors W4A16 Qwen4-35B-A3B exports, quantized MTP layer included (pull
  request #76). An FP8 n-gram table is converted first by tools/convert_ngram_fp8.py (per-row INT8).
* fast (BF16 sources) with delta reuse (delta.py): Qwen4 targets qwen4:a-kf / a / a-int6 / b against the official
  checkpoint (--base) and its manifest; unchanged units keep the official bytes, changed quantized units are RTN'd
  in the base's own format (rtn.py), changed passthrough units take the fine-tune's bytes.
* LoRA (--lora DIR, fast mode): a PEFT LoRA adapter merged into the BF16 source (lora.py / srcview.py), then the
  same fast mode with delta reuse: only the units the adapter touches are quantized again.
* quality (BF16 sources, Qwen4 targets): the fast mode's delta reuse, but the changed units of the calibrated classes
  (routed experts; shared expert / PLE k, v where the target stores them quantized) get GPTQ codes (gptq.py) from a
  calibration forward of the fine-tune itself on a calibration set (calib.py: public data; or the user's own case
  file) instead of RTN (quality.py runs the forward and the GPTQ step in a torch Python, CPU or one GPU).
BF16 sources of the 27B / Flash-Next are refused by name (INPUT_PATHS).

Every output is written into <out>.partial and renamed to <out> at the end, qengine_convert.json last inside it.
"""
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from . import delta, lora, spec, srcview
from .families import OUT_FILES, QwenFlashNext, Qwen38_27B, Qwen4_35B, import_27b, plan_27b
from .sources import (NGRAM_SHARED, CtAsGptq, Refused, ct_group, flash_source, load_qconfig, method_of, packed_in_files,
                      read_gptq_v1)
from .st import FormatError, Source, read_header, tensor_files
from .targets import convert_scales

TOOL_VERSION = "r6.1"
VOCAB_Q4 = 248320
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTIAL_MARK = ".qengine_convert_partial"

# target -> (family, what the official checkpoint of that name is); modes implemented in this version
TARGETS = {
    "q27:int4": {"family": "qwen38-27b", "bits": 4, "modes": ("exact",),
                 "desc": "27B INT4 g128 single file (the RedHat INT4 layout)"},
    "q27:int8": {"family": "qwen38-27b", "bits": 8, "modes": ("exact",),
                 "desc": "27B INT8 g128 single file (the QEngine INT8 layout)"},
    "qfn:d2": {"family": "qwen38-flash-next", "modes": ("exact",), "int8": ("in_proj_qkv", "in_proj_z", "out_proj"),
               "desc": "Flash-Next D2: routed experts INT4 (source grid), GDN INT8 g128, shared expert + PLE k/v INT4"},
    "qfn:int4": {"family": "qwen38-flash-next", "modes": ("exact",), "int8": (),
                 "desc": "Flash-Next 1.3.4 layout: routed experts INT4 (source grid), GDN / shared expert / PLE k/v INT4"},
    "qwen4:w4a16": {"family": "qwen4-35b", "modes": ("exact",), "int8": (), "keep16": ("ple.key_proj", "ple.value_proj"),
                    "desc": "Qwen4 from a W4A16 export: routed experts + GDN INT4 (source grid), QSA q/k/v/o BF16 "
                            "(dequantized, INT8 at load), shared expert RTN INT4, PLE k/v BF16 (INT8 at load)"},
    "qwen4:a-kf": {"family": "qwen4-35b", "modes": ("fast", "quality"), "recipe": "qwen4", "experts": "kf", "official": "bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine",
                   "desc": "Qwen4 A-KF: kf experts, BF16 dense (INT8 at load)"},
    "qwen4:a": {"family": "qwen4-35b", "modes": ("fast", "quality"), "recipe": "qwen4-int4", "experts": "int4", "official": "bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine",
                "desc": "Qwen4 A: INT4 experts, INT4 shared expert / PLE k/v, BF16 dense (INT8 at load)"},
    "qwen4:a-int6": {"family": "qwen4-35b", "modes": ("fast", "quality"), "recipe": "qwen4", "experts": "int6", "official": "bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine",
                     "desc": "Qwen4 A-INT6: INT6 experts, BF16 dense"},
    "qwen4:a-nf4": {"family": "qwen4-35b", "modes": ("fast", "quality"), "recipe": "qwen4", "experts": "nf4", "official": "your own A-NF4 build (no official release: build the base yourself)",
                    "desc": "Qwen4 A-NF4: NF4 experts, BF16 dense"},
    "qwen4:b": {"family": "qwen4-35b", "modes": ("fast", "quality"), "recipe": "qwen4-int4", "experts": "int4", "official": "bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine",
                "desc": "Qwen4 B: INT4 experts, INT4 dense trunk"},
}
DEFAULT_TARGET = {"qwen38-27b": "q27:int4", "qwen38-flash-next": "qfn:d2", "qwen4-35b": "qwen4:a-kf"}
DEFAULT_TARGET_W4A16 = {"qwen4-35b": "qwen4:w4a16"}  # a W4A16 source's default where the BF16 default is fast-only

BF16_PENDING = ("a 16-bit (BF16) source of this family needs the fast / quality modes, which this version implements for "
                "Qwen4-35B-A3B only (fast mode with delta reuse); exact mode keeps a quantized source's grid and quantizes "
                "nothing itself")
# (family, source kind) -> None (implemented) or the refusal text of the pending path
INPUT_PATHS = {
    ("qwen38-27b", "w4a16"): None,
    ("qwen38-flash-next", "w4a16"): None,
    ("qwen4-35b", "w4a16"): None,
    ("qwen38-27b", "bf16"): BF16_PENDING,
    ("qwen38-flash-next", "bf16"): BF16_PENDING,
    ("qwen4-35b", "bf16"): None,
}
FAMILY_OF_TYPE = (("qwen4_moe", Qwen4_35B), ("qwen4_exp", QwenFlashNext), ("qwen3_5", Qwen38_27B))
# options only --mode quality reads (opts key, flag): refused in the other modes, never ignored (review M2 of R6)
QUALITY_OPTS = (("calib", "--calib"), ("hessians", "--hessians"), ("device", "--device"), ("work", "--work"),
                ("keep_work", "--keep-work"), ("threads", "--threads"), ("ref_python", "--ref-python"))
# exceptions a plan step turns into a refusal naming the file / tensor (review L9)
PLAN_ERRORS = (Refused, FormatError, KeyError, OSError, ValueError, AssertionError, IndexError, TypeError)


class Failed(Exception):
    """a conversion that passed its plan but failed while writing (backend error, failed exactness check)"""


class Plan:
    """what a conversion will do: per tensor class (source, method, target, count), the refusals, the backend call"""

    def __init__(self, src, target, mode):
        self.src, self.target, self.mode = src, target, mode
        self.family = None
        self.classes = []   # dicts: class, count, source, method, target, note, lossless
        self.refusals = []  # texts naming the tensor, the reason and the nearest route
        self.notes = []
        self.source = {}
        self.borrowed = {}  # what comes from another checkpoint (review M7)
        self.backend = None  # ("27b" | "flash" | "delta", data)
        self.adapter = None  # the merged LoRA adapter (record)

    def add(self, cls, count, source, method, target, note="", lossless=False):
        self.classes.append({"class": cls, "count": count, "source": source, "method": method, "target": target,
                             "note": note, "lossless": bool(lossless)})

    def refuse(self, msg):
        self.refusals.append(msg)

    def lines(self):
        out = [f"qengine-convert plan: {self.src} -> {self.target} (mode {self.mode}, family {self.family or '?'})"]
        if self.source:
            out.append("source: " + ", ".join(f"{k} {v}" for k, v in self.source.items() if v not in (None, "")))
        if self.classes:
            w = max(len(c["class"]) for c in self.classes)
            out.append(f"  {'tensor class'.ljust(w)} | count | source -> method -> target")
            for c in self.classes:
                out.append(f"  {c['class'].ljust(w)} | {c['count']:>5} | {c['source']} -> {c['method']} -> {c['target']}"
                           + (f"   ({c['note']})" if c["note"] else ""))
        for k, v in self.borrowed.items():
            out.append(f"from another checkpoint: {k}: {v}")
        for n in self.notes:
            out.append(f"note: {n}")
        for r in self.refusals:
            out.append(f"REFUSED: {r}")
        out.append("plan: " + ("refused, nothing written" if self.refusals else "ok"))
        return out


def _json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def family_of(src):
    """(family object, config) by the source config.json model_type; Refused for anything else"""
    p = os.path.join(src, "config.json")
    if not os.path.exists(p):
        raise Refused(f"{src}: no config.json")
    cfg = _json(p)
    t = cfg.get("text_config") or cfg
    mt = str(cfg.get("model_type") or t.get("model_type") or "")
    for pre, cls in FAMILY_OF_TYPE:
        if mt.startswith(pre):
            return cls(), cfg
    raise Refused(f"config.json model_type {mt!r}: no family adapter (supported: Qwen3.8-27B qwen3_5, Qwen3.8-Flash-Next "
                  "qwen4_exp, Qwen4-35B-A3B qwen4_moe); other architectures, pruned or merged models are not converted")


def source_kind(src):
    """'w4a16' (a quantization_config with a reader), 'bf16' (none); Refused for formats without a reader"""
    qc = load_qconfig(src)
    kind, _ = method_of(qc)  # raises Refused by name for AWQ / FP8 / NVFP4 / ...
    return ("bf16" if kind is None else "w4a16"), qc, kind


def _source_revision(src):
    """the commit `hf download --local-dir` recorded (first line of .cache/huggingface/download/*.metadata), if any"""
    d = os.path.join(src, ".cache", "huggingface", "download")
    try:
        for f in sorted(os.listdir(d)):
            if f.endswith(".metadata"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    return fh.read().split("\n")[0].strip() or None
    except OSError:
        pass
    return None


def _sha_file(p):
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _dangling(d):
    """*.safetensors links of d that point nowhere (review H2)"""
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    return [f for f in names if f.endswith(".safetensors") and os.path.islink(os.path.join(d, f))
            and not os.path.exists(os.path.join(d, f))]


# ---------------------------------------------------------------- MTP classification (pr76_review M2: up front)
def classify_mtp(names, dtype, fam):
    """every mtp.* tensor of a Flash-family source -> (classes {class: count}, refusals), by name, before any write.
    Quantized: per-expert routed experts (repacked into mtp-int4.safetensors) and q/k/v/o (dequantized to BF16), as
    tools/convert_flash_next.py plan_mtp (PR #76) takes them; a quantized shared expert, fused experts, fc_* or anything
    else is refused. The engine reads every non-quantized MTP tensor as BF16 without a dtype check (review H1): F16 /
    F32 are refused"""
    pre = "mtp.layers.0."
    cls, ref = {}, []
    qart = (".qweight", ".qzeros", ".scales", ".g_idx")

    def put(c):
        cls[c] = cls.get(c, 0) + 1

    mtp = [n for n in names if n.startswith("mtp.")]
    if not mtp:
        ref.append("the source has no mtp.* tensors: the engine opens mtp.safetensors and mtp-int4.safetensors; reusing "
                   "the base checkpoint's MTP files needs a BF16 source and --base (fast mode)")
    for n in mtp:
        q = n.endswith(qart)
        base = n.rsplit(".", 1)[0]
        rest = base[len(pre):] if base.startswith(pre) else None
        if not q:
            if dtype(n) in ("F16", "F32"):
                ref.append(f"{n}: {dtype(n)} in the MTP layer: the engine reads MTP tensors as BF16 without a dtype check "
                           "(cast the MTP layer to BF16 first)")
            elif dtype(n) != "BF16":
                ref.append(f"{n}: {dtype(n)} in the MTP layer: no reader (the MTP layer must be BF16)")
            elif n.startswith(pre + "mlp.experts."):
                put("mtp routed experts (BF16)")
            elif n.startswith(pre + "mlp.shared_expert."):
                put("mtp shared expert (BF16)")
            else:
                put("mtp other (BF16)")
            continue
        if not n.endswith(".qweight"):
            continue  # consumed with its .qweight
        if rest is not None and rest.startswith("mlp.experts.") and rest.split(".")[2].isdigit():
            c = "mtp routed experts (W4A16 per expert)"
        elif rest is not None and rest in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            c = "mtp attention q / k / v / o (W4A16)"
        elif base.startswith("mtp.fc"):
            ref.append(f"{base}: quantized MTP fc: no known export ships it; the engine reads fc_* as BF16 only")
            continue
        elif rest is not None and rest.startswith("mlp.shared_expert."):
            ref.append(f"{base}: quantized MTP shared expert: refused by name (no exact target; the engine's shared "
                       "expert is INT4 RTN from 16 bits or BF16)")
            continue
        elif rest is not None and rest.startswith("mlp.experts.") and not rest.split(".")[2].isdigit():
            ref.append(f"{base}: fused quantized MTP experts: no reader (per-expert W4A16 MTP experts only)")
            continue
        else:
            ref.append(f"{base}: quantized MTP tensor the plan cannot place")
            continue
        put(c)
    return cls, ref


# ---------------------------------------------------------------- 27B
def plan_q27(P, src, target, defaulted=False, kv_from=None, mtp_packed=True):
    t = TARGETS[target]
    try:
        p = plan_27b(src, mtp_packed=mtp_packed)
    except Refused as ex:
        P.refuse(str(ex))
        return None
    if p["bits"] != t["bits"]:
        if defaulted:  # no --target: the source's width decides (review N4)
            target = f"q27:int{p['bits']}"
            P.target = target
        else:
            P.refuse(f"the source's layer projections are {p['bits']}-bit; target {target} keeps the grid "
                     f"({t['bits']}-bit): use --target q27:int{p['bits']}")
    P.source.update({"format": p["kind"], "packing": p["kdetail"], "quant_method": p["qc"].get("quant_method")})
    n = len(p["qls"])
    if p["scale_rel"]:
        P.add("layer projections (attention, GDN, MLP)", n, f"{p['kind']} {p['bits']}-bit sym g128",
              "repack-grid, scales->bf16", "I32 packed + BF16 scales",
              f"codes kept; scales rounded to BF16, at most {p['scale_rel']:.3g} relative")
    else:
        P.add("layer projections (attention, GDN, MLP)", n, f"{p['kind']} {p['bits']}-bit sym g128", "repack-exact",
              "I32 packed + BF16 scales", "codes and scales as stored (scales already BF16)", lossless=True)
    if p["deq"]:
        P.add("quantized modules the engine reads in 16 bits", len(p["deq"]), f"{p['kind']}", "dequant-bf16", "BF16",
              "rounded once to bf16, listed in qengine_import.json")
    if p["mtp_keep"]:  # [import-mtp-packed] the engine's packed MTP path reads them as stored (no second rounding)
        mrel = max(convert_scales(m, q.scales, q.scale_dtype, "BF16")[1] for m, q in p["mtp_keep"].items())
        P.add("MTP projections (quantized in the source)", len(p["mtp_keep"]), f"{p['kind']} 4-bit sym g128",
              "repack-grid, scales->bf16" if mrel else "repack-exact", "model_mtp.safetensors I32 packed + BF16 scales",
              f"codes kept; scales rounded to BF16, at most {mrel:.3g} relative" if mrel else
              "codes and scales as stored (scales already BF16)", lossless=not mrel)
    conv = [n_ for n_, s in p["plain"].items() if p["S"].dtype(s) in ("F16", "F32")
            and not (p["S"].dtype(s) == "F32" and s.endswith((".A_log", ".dt_bias", ".k_scale", ".v_scale")))]
    P.add("other tensors", len(p["plain"]) - len(conv), "BF16 / F32 (A_log, dt_bias, kv scales)", "passthrough",
          "as stored", lossless=True)
    if conv:
        P.add("other tensors in F16 / F32", len(conv), "F16 / F32", "cast-bf16", "BF16", "rounded once to bf16")
    has_mtp = (any(k.startswith("mtp.") for k in list(p["plain"]) + list(p["deq"]) + list(p["mtp_keep"]))
               or p["mtp_src"] is not None)
    P.add("MTP layer", 1, "16-bit", "passthrough" if has_mtp else "borrowed", "model_mtp.safetensors",
          "in the source" if has_mtp else "none in the source: the reference head when the trunk dims match",
          lossless=has_mtp)
    if not has_mtp:
        P.borrowed["mtp_head"] = f"model_mtp.safetensors of {kv_from} (the source has no MTP layer), when its dims match" \
            if kv_from else "none: the source has no MTP layer and no --kv-from reference"
    # FP8 KV scales of the full-attention layers: the source's, or copied from --kv-from (review M7)
    have = {f for f in p["plain"] if f.endswith((".k_scale", ".v_scale"))}
    full = p["fam"].full_layers(p["t"])
    want = [f"{p['fam'].LM}layers.{i}.self_attn.{s}" for i in full for s in ("k_scale", "v_scale")]
    miss = [w for w in want if w not in have]
    if miss and kv_from and os.path.exists(os.path.join(kv_from, "model.safetensors")):
        K = Source(kv_from)
        got = sum(1 for w in miss if w in K)
        K.close()
        if got:
            P.add("FP8 KV scales (k_scale / v_scale)", got, f"--kv-from {os.path.basename(os.path.normpath(kv_from))}",
                  "borrowed", "F32 scalars", "calibrated on another checkpoint's activations")
            P.borrowed["kv_scales"] = {"from": os.path.basename(os.path.normpath(kv_from)), "count": got}
    if kv_from:
        P.borrowed["tokenizer"] = (f"tokenizer files of {os.path.basename(os.path.normpath(kv_from))} when the source's "
                                   "are the same or missing (else the source's)")
        P.borrowed["extras"] = (f"model_mtp_ft.safetensors / token_rank.bin of the reference checkpoint when they fit by "
                                "shape (qengine_import.json lists the choice)")
    for nn in p["notes"][:5]:
        P.notes.append(nn)
    p["S"].close()
    if p["mtp_src"] is not None:
        p["mtp_src"].close()
    return p


# ---------------------------------------------------------------- Flash-Next (exact: Intel-style AutoRound)
def _flash_tables(src):
    """(name -> dtype, name -> shape) over every *.safetensors of src (the Flash backend's view)"""
    files = tensor_files(src)
    dt, sh = {}, {}
    for f in files:
        h, _, _ = read_header(os.path.join(src, f))
        for k, v in h.items():
            dt[k], sh[k] = v["dtype"], tuple(v["shape"])
    return files, dt, sh


QART = (".qweight", ".qzeros", ".scales", ".g_idx")
GDN3 = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")


def plan_flash(P, src, target, fam, qc, opts):
    t = TARGETS[target]
    files, dt, sh = _flash_tables(src)
    cfg = _json(os.path.join(src, "config.json"))
    tc = cfg.get("text_config") or cfg
    dims = (tc.get("num_experts"), tc.get("hidden_size"), tc.get("moe_intermediate_size"), tc.get("num_hidden_layers"))
    if dims != (fam.NE, fam.H, fam.I, fam.LAYERS):
        P.refuse(f"config dims experts / hidden / expert width / layers {list(dims)} differ from the {fam.name} engine's "
                 f"{[fam.NE, fam.H, fam.I, fam.LAYERS]} (pruned or resized models are not converted)")
        return
    if tc.get("vocab_size") != VOCAB_Q4:
        P.refuse(f"vocab_size {tc.get('vocab_size')}: the engine and its drafters fix the vocabulary at 248,320")
    kind, _ = method_of(qc)
    S = flash_source(Source(src, files=files), qc)
    if kind == "ct_pack":  # (issue #208) compressed-tensors: the same words under the GPTQ names, every rule below holds
        S.check_config(qc)
        dt, sh = {k: S.dtype(k) for k in S.where}, {k: S.shape(k) for k in S.where}
    grid_src = f"{kind} 4-bit sym g128, fp16 scales"
    pre = fam.P + "layers."
    SI = tc.get("shared_expert_intermediate_size", fam.I)
    # (review H1) every tensor that is neither a quantization artefact nor the n-gram table is read by the engine as
    # BF16 without a dtype check: F16 / F32 / anything else is refused by name
    i64_ok = (".ple_embedding.layer_multipliers", ".ple_embedding.ngram_heads_offsets",
              ".ple_embedding.ngram_heads_vocab_sizes")
    ng = sorted({k for k in dt if "ngram_embedding.shard_" in k})
    ngd = sorted({dt[k] for k in ng})
    ng_scale = [k for k in dt if k.endswith("ngram_embedding.weight_scale")]  # the FP8 table's global scale
    wrong = [k for k in dt if not k.startswith("mtp.") and not k.endswith(QART) and "ngram_embedding.shard_" not in k
             and dt[k] != "BF16" and not (dt[k] == "I64" and k.endswith(i64_ok))
             and not (ngd == ["F8_E4M3"] and k in ng_scale)]
    for k in wrong[:6]:
        P.refuse(f"{k}: {dt[k]}: the Flash engine reads this tensor as BF16 without a dtype check (cast the source's "
                 "non-quantized tensors to BF16 first)")
    if len(wrong) > 6:
        P.refuse(f"... {len(wrong) - 6} more non-BF16 tensors")
    # routed experts: every matrix read by the checked reader (sym g128, static groups, 4-bit, fp16 scales, shapes)
    bad, n = [], 0
    for L in range(fam.LAYERS):
        for e in range(fam.NE):
            for nm, (N, K) in (("gate_proj", (fam.I, fam.H)), ("up_proj", (fam.I, fam.H)), ("down_proj", (fam.H, fam.I))):
                b = f"{pre}{L}.mlp.experts.{e}.{nm}"
                try:
                    ql = fam.expert(S, L, e, nm)
                    if (ql.N, ql.K) != (N, K):
                        raise Refused(f"{b}: [{ql.N}, {ql.K}], [{N}, {K}] expected")
                    if ql.scale_dtype != "F16":
                        raise Refused(f"{b}.scales: {ql.scale_dtype}; the expert repack keeps fp16 scales as they are")
                    n += 1
                except Refused as ex:
                    bad.append(str(ex))
                if len(bad) >= 8:
                    break
            if len(bad) >= 8:
                break
        if len(bad) >= 8:
            break
    for b in bad:
        P.refuse(b)
    nv = 4 if opts.get("verify") is None else opts["verify"]
    P.add("routed experts", n, grid_src, "repack-exact",
          "I32 [E, N, K/8] + F16 [E, N, K/128]",
          f"words and scales as stored; {nv} sampled experts per layer checked bit for bit (a mismatch fails the run)",
          lossless=True)
    # shared expert: BF16 only (a quantized one is refused by name); names and shapes checked here (review L1)
    shq = [k for k in dt if ".mlp.shared_expert." in k and k.startswith(pre) and k.endswith(".qweight")]
    if shq:
        P.refuse(f"{shq[0].rsplit('.', 1)[0]}: quantized shared expert ({len(shq)} matrices): refused by name (no exact "
                 "target: the Flash shared expert is INT4 with fp16 scales from 16 bits)")
    else:
        for L in range(fam.LAYERS):
            for nm, shp in (("gate_proj", (SI, fam.H)), ("up_proj", (SI, fam.H)), ("down_proj", (fam.H, SI))):
                k = f"{pre}{L}.mlp.shared_expert.{nm}.weight"
                if sh.get(k) != shp:
                    P.refuse(f"{k}: {list(sh[k]) if k in sh else 'missing'}, BF16 {list(shp)} expected")
                    break
    dense = opts.get("dense_gptq")
    if dense:
        have = [L for L in range(fam.LAYERS) if os.path.exists(os.path.join(dense, f"dense_L{L:02d}.safetensors"))]
        if len(have) != fam.LAYERS:
            P.refuse(f"--dense-gptq {dense}: dense_LXX.safetensors for {len(have)} of {fam.LAYERS} layers (all or none)")
    sh_m = "gptq-int4 (--dense-gptq)" if dense else "rtn-int4 (clip search)"
    P.add("shared expert", fam.LAYERS * 3, "BF16", sh_m, "I32 + F16 scales, gate_up stacked")
    ple = [k for k in dt if k.startswith(pre) and k.endswith((".ple.key_proj.weight", ".ple.value_proj.weight"))]
    for k in (f"{pre}1.ple.key_proj.weight", f"{pre}1.ple.value_proj.weight"):
        if k not in dt:
            P.refuse(f"{k}: missing (the engine reads PLE key / value on layer 1)")
    if t.get("keep16") and not dense:  # (Qwen4: the engine runs BF16 PLE k / v as INT8 g128 next to any expert format)
        P.add("PLE key / value proj", len(ple), "BF16", "passthrough", "BF16 (INT8 at load in the engine)", lossless=True)
    else:
        P.add("PLE key / value proj", len(ple), "BF16", sh_m, "I32 + BF16 scales")
    # GDN projections (review M2 / M3 / N3): only the three GDN bases may arrive as .qweight; each is read now and
    # labelled by what will happen to it
    int8 = t.get("int8", ())
    gq = sorted(k[:-len(".qweight")] for k in dt if k.startswith(pre) and k.endswith(".qweight")
                and k.split(".", 4)[-1][:-len(".qweight")] in GDN3)
    gb = [k for k in dt if k.startswith(pre) and k.endswith(".weight") and k.split(".", 4)[-1][:-len(".weight")] in GDN3]
    grid, deq = 0, 0
    for b in gq:
        try:
            read_gptq_v1(S, b, None)
            grid += 1
        except Refused:
            try:
                read_gptq_v1(S, b, None, dequant_only=True)
                deq += 1
            except Refused as ex:
                P.refuse(str(ex))
    if int8:
        w8 = opts.get("qe_w8q")
        if not (w8 and os.path.isfile(w8)):
            P.refuse(f"target {target} stores GDN in_proj_qkv / in_proj_z / out_proj as INT8 g128 computed by the engine's "
                     f"own kernel: build it first (cmake --build build --target qe_w8q; needs a GPU) or set QE_W8Q "
                     f"(looked for {w8}); --target qfn:int4 needs no GPU")
        if gb:
            P.add("GDN in_proj_qkv / in_proj_z / out_proj", len(gb), "BF16", "int8-g128 (engine quantize_w8, build/qe_w8q)",
                  "I8 [N, K] + BF16 [N, K/128]", "the values the engine computes at load from BF16")
        if gq:
            P.add("GDN in_proj_qkv / in_proj_z / out_proj (W4A16)", len(gq), "W4A16", "dequant+int8-g128",
                  "I8 [N, K] + BF16 [N, K/128]", "a second rounding of the source's INT4 values")
    else:
        if gb:
            P.add("GDN in_proj_qkv / in_proj_z / out_proj", len(gb), "BF16", "rtn-int4 (clip search)", "I32 + BF16 scales")
        if grid:
            P.add("GDN in_proj_qkv / in_proj_z / out_proj (W4A16 sym g128)", grid, "W4A16", "repack-grid, scales->bf16",
                  "I32 + BF16 scales", "codes kept, fp16 scales rounded to bf16")
        if deq:
            P.add("GDN in_proj_qkv / in_proj_z / out_proj (W4A16, not sym g128)", deq, "W4A16", "dequant+rtn-int4",
                  "I32 + BF16 scales", "a second rounding (prefer --target qfn:d2)")
    qsa_q = [k for k in dt if k.startswith(pre) and k.endswith(".qweight") and ".self_attn." in k
             and k.split(".", 4)[-1][:-len(".qweight")] in fam.GPTQ_DENSE]
    if qsa_q:
        P.add("QSA attention q / k / v / o (W4A16)", len(qsa_q), "W4A16", "dequant-bf16",
              "BF16 (INT8 at load in the engine)", "rounded once to bf16")
    nq = sum(1 for k in dt if k.startswith(pre) and k.endswith(("_proj.weight", ".mlp.gate.weight"))
             and (".self_attn." in k and ".indexer." not in k or k.endswith(".mlp.gate.weight")))
    P.add("QSA attention q / k / v / o, router", nq, "BF16", "passthrough", "BF16 (INT8 at load in the engine)",
          lossless=True)
    if target == "qfn:d2" and not dense:
        P.notes.append("the official D2 checkpoint's shared expert and PLE k / v come from calibrated GPTQ files "
                       "(--dense-gptq); without them they are RTN INT4 (the 1.3.4 recipe for these classes)")
    # MTP layer (every tensor classified now, not inside a worker; names and shapes too: review L1)
    # (PR #76: quantized per-expert MTP experts and q/k/v/o are imported; the backend's plan_mtp checks their shapes,
    # groups and scale dtype before its first write)
    mcls, mref = classify_mtp(list(dt), lambda k: dt[k], fam)
    for r in mref:
        P.refuse(r)
    if mcls:
        mp = "mtp.layers.0.mlp."
        fused = mp + "experts.gate_up_proj" in dt
        mq = mcls.pop("mtp routed experts (W4A16 per expert)", 0)
        aq = mcls.pop("mtp attention q / k / v / o (W4A16)", 0)
        if fused:
            if sh.get(mp + "experts.gate_up_proj") != (fam.NE, 2 * fam.I, fam.H) or \
                    sh.get(mp + "experts.down_proj") != (fam.NE, fam.H, fam.I):
                P.refuse(f"{mp}experts.gate_up_proj / down_proj: fused MTP experts [{fam.NE}, {2 * fam.I}, {fam.H}] / "
                         f"[{fam.NE}, {fam.H}, {fam.I}] expected")
        else:
            sfx = ".qweight" if mq else ".weight"
            both = [f"{mp}experts.{e}.{nm}" for e in range(fam.NE) for nm in ("gate_proj", "up_proj", "down_proj")
                    if f"{mp}experts.{e}.{nm}.weight" in dt and f"{mp}experts.{e}.{nm}.qweight" in dt]
            if mq and mcls.get("mtp routed experts (BF16)"):
                P.refuse(f"MTP routed experts: mixed, {mq} quantized and {mcls['mtp routed experts (BF16)']} BF16 matrices"
                         + (f" ({both[0]} has both)" if both else "") + ": all quantized or all BF16")
            miss = [f"{mp}experts.{e}.{nm}{sfx}" for e in range(fam.NE) for nm in ("gate_proj", "up_proj", "down_proj")
                    if f"{mp}experts.{e}.{nm}{sfx}" not in dt]
            if miss:
                P.refuse(f"MTP routed experts: {len(miss)} of {3 * fam.NE} matrices missing, e.g. {miss[0]}")
        for nm in ("gate_proj", "up_proj", "down_proj"):
            if f"{mp}shared_expert.{nm}.weight" not in dt:
                P.refuse(f"{mp}shared_expert.{nm}.weight missing (the MTP INT4 copy quantizes it)")
        P.add("MTP layer", sum(mcls.values()), "BF16", "passthrough", "mtp.safetensors (BF16)",
              ", ".join(f"{k} {v}" for k, v in mcls.items()), lossless=True)
        if aq:
            P.add("MTP attention q / k / v / o (W4A16)", aq, "W4A16", "dequant-bf16", "mtp.safetensors (BF16, INT8 at "
                  "load in the engine)", "rounded once to bf16")
        mg = {ct_group(S, k[:-len(".qweight")]) or 128 for k in dt if k.startswith(mp + "experts.") and k.endswith(".qweight")}
        if mq and len(mg) > 1:
            P.refuse(f"{mp}experts: group sizes {sorted(mg)}: one group size for all MTP experts expected")
        elif mq and mg <= {32, 64}:  # (compressed-tensors only: tools/convert_flash_next.py MTP_REGRID)
            g = mg.pop()
            P.add("MTP routed experts (W4A16)", mq, f"{kind} 4-bit sym g{g}", "dequant+rtn-int4", "mtp-int4.safetensors",
                  f"LOSSY: groups of {g} rounded again to groups of 128 (MTP drafts only, never the text)")
            P.notes.append(f"the source's MTP experts are INT4 in groups of {g}; the engine reads groups of 128, so they are "
                           "dequantized and rounded a second time. Only the MTP drafter reads them (small cards, or "
                           "FLASH_DFLASH=0): the text stays the same, its drafts may be accepted less often; DFlash2 is "
                           "not affected")
        elif mq and mg != {128}:
            P.refuse(f"{mp}experts.0.gate_proj: group size {mg.pop()}: MTP experts are read in groups of 128, 64 or 32")
        elif mq:
            P.add("MTP routed experts (W4A16)", mq, grid_src, "repack-exact",
                  "mtp-int4.safetensors", "words and scales as stored", lossless=True)
        P.add("MTP INT4 copy", 1, "BF16", "rtn-int4 (clip search)", "mtp-int4.safetensors",
              ("shared expert" if mq else "routed / shared experts") + ", attention, fc (drafts only; the engine runs "
              "the BF16 attention / fc from mtp.safetensors)")
    # n-gram table: BF16 shards are linked; an FP8 table (128 shards [rows, dim] + a global scale) is converted to
    # per-row INT8 by tools/convert_ngram_fp8.py before the backend runs (flash_steps)
    if not ng:
        P.refuse("no n-gram table (ple.ple_embedding.ngram_embedding.shard_*) in the source")
    elif ngd == ["F8_E4M3"]:
        shp = sorted({tuple(sh[k]) for k in ng})
        if len(ng) != 128 or shp != [(fam.NGRAM_ROWS, fam.PLE_DIM)]:
            P.refuse(f"FP8 n-gram table: {len(ng)} shards of {[list(x) for x in shp]}; the {fam.name} engine needs 128 "
                     f"shards [{fam.NGRAM_ROWS}, {fam.PLE_DIM}]")
        elif len(ng_scale) != 1 or dt[ng_scale[0]] not in ("F32", "BF16") or tuple(sh[ng_scale[0]]) not in ((1,), ()):
            P.refuse("FP8 n-gram table: one global scale ngram_embedding.weight_scale (F32 / BF16, one value) expected, "
                     f"found {[(k, dt[k], list(sh[k])) for k in ng_scale]}")
        else:
            P.add("n-gram table", len(ng), "FP8 E4M3 shards + a global scale",
                  "per-row int8 (tools/convert_ngram_fp8.py)", f"ngram_int8.safetensors U8 [rows, {fam.PLE_DIM + 2}]",
                  "FP8 x scale -> per-row symmetric INT8 + fp16 row scale")
    elif ngd != ["BF16"]:
        P.refuse(f"n-gram table in {'/'.join(ngd)}: no reader (BF16 shards are linked, FP8 E4M3 ones converted)")
    else:
        if isinstance(S, CtAsGptq):
            for k in packed_in_files(S, {S.where[k] for k in ng})[:1]:
                P.refuse(NGRAM_SHARED.format(k=k))
        P.add("n-gram table", len(ng), "BF16 shards", "linked (no copy)", "the source shard files", lossless=True)
    # anything quantized the plan has not placed (review M2: exactly the GDN bases, the routed / MTP experts)
    placed_q = set(gq) | {k[:-len(".qweight")] for k in qsa_q}
    left = [k for k in dt if k.endswith(".qweight") and not k.startswith("mtp.") and ".mlp.experts." not in k
            and ".mlp.shared_expert." not in k and k[:-len(".qweight")] not in placed_q]
    for k in left[:4]:
        P.refuse(f"{k.rsplit('.', 1)[0]}: quantized tensor the plan cannot place (only GDN in_proj_qkv / in_proj_z / "
                 "out_proj and QSA q / k / v / o may arrive as W4A16 besides the experts)")
    other_q = [k for k in dt if k.endswith((".weight_packed", ".weight_scale")) and not k.startswith("mtp.")
               and k not in ng_scale]
    for k in other_q[:2]:
        P.refuse(f"{k}: a compressed-tensors / QEngine-packed tensor in an AutoRound source: no exact route")
    foreign = [k for k in dt if dt[k] in ("F8_E4M3", "F8_E5M2") and "ngram" not in k]
    for k in foreign[:4]:
        P.refuse(f"{k}: {dt[k]}: FP8 weights have no reader in the Flash exact path")
    off = os.path.expanduser("~/.cache/qengine/hf/Qwen3.8-Flash-Next/tokenizer.json")
    if fam.name == "qwen38-flash-next" and os.path.exists(off):
        P.borrowed["tokenizer"] = ("tokenizer.json of the official Flash-Next repo (~/.cache/qengine/hf); the source's "
                                   "is kept as tokenizer.autoround.json")
    S.close()


# ---------------------------------------------------------------- Qwen4 BF16: fast mode with delta reuse
FAST_METHOD = {"kf": "rtn-kf (clip search)", "nf4": "rtn-nf4 (clip search)", "int6": "rtn-int6 (clip search)",
               "int4": "rtn-int4 (clip search)"}


QCLASSES = ("routed experts", "shared expert", "PLE key / value proj", "GDN in_proj_qkv / in_proj_z / out_proj",
            "QSA attention q / k / v / o", "MTP layer", "n-gram table")
# text_config keys the server reads that a fine-tune may change (review L11): carried into the output with a note
CARRY_KEYS = ("max_position_embeddings", "eos_token_id")


def _template_of(cfg_path):
    """the chat template held in a tokenizer_config.json: (template or None, refusal or None). A list of named
    templates gives the one named 'default'; without one it is refused, naming the templates found (review N4)"""
    try:
        ct = _json(cfg_path).get("chat_template")
    except (OSError, ValueError, AttributeError):
        return None, None
    if isinstance(ct, list):
        names = [t.get("name") for t in ct if isinstance(t, dict)]
        ct = next((t.get("template") for t in ct if isinstance(t, dict) and t.get("name") == "default"), None)
        if ct is None:
            return None, (f"{cfg_path}: chat_template holds the named templates {names} but none named 'default': write "
                          "the one to serve as chat_template.jinja next to it")
    return (ct if isinstance(ct, str) and ct else None), None


def _vocab_key(p):
    """what fixes the token ids of a tokenizer.json: the model's vocabulary and the added tokens (id, content)"""
    t = _json(p)
    m = t.get("model") or {}
    return json.dumps([m.get("type"), m.get("vocab"), sorted((a.get("id"), a.get("content")) for a in
                                                             t.get("added_tokens") or [])], sort_keys=True)


TOK_BEHAVIOUR = ("model", "normalizer", "pre_tokenizer")  # (review L6 of R4) what maps text to token ids


def _tok_diff(pa, pb):
    """the top-level tokenizer.json parts that differ, as (parts that change how text is tokenised, other parts);
    the added tokens compared by (id, content) only (their flags normalised), a missing key equal to null"""
    a, b = _json(pa), _json(pb)
    beh, other = [], []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if k == "added_tokens":
            x, y = [sorted((t.get("id"), t.get("content")) for t in (v or [])) for v in (x, y)]
        if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True):
            (beh if k in TOK_BEHAVIOUR else other).append(k)
    return beh, other


def plan_side(base, src, lora=None):
    """(review M4 of R2) where each side file of a fast conversion comes from: the tokenizer files as one group from one
    origin (the first of the LoRA adapter's directory, src, src/tokenizer-compat that holds tokenizer.json; else the
    base's group), the chat template from that origin (its chat_template.jinja, else the chat_template key of its
    tokenizer_config.json); an adapter directory with only a template (chat_template.jinja or tokenizer_config.json
    chat_template) gives the template (review M3); the generation / processor configs from the source, else the base;
    the draft vocabulary / expert prior / cold list from the base. An adapter tokenizer.json with another vocabulary or
    other added tokens than the source's is refused.
    Returns ({file: (origin label, path, or (None, tokenizer_config.json path) for a template written out)},
    refusals, notes)"""
    got, ref, notes = {}, [], []
    origins = [(src, "source"), (os.path.join(src, "tokenizer-compat"), "source tokenizer-compat"), (base, "base")]
    if lora:
        if os.path.isfile(os.path.join(lora, "tokenizer.json")):
            srct = next((os.path.join(d, "tokenizer.json") for d, _ in origins
                         if os.path.isfile(os.path.join(d, "tokenizer.json"))), None)
            try:
                same = srct is None or _vocab_key(os.path.join(lora, "tokenizer.json")) == _vocab_key(srct)
            except (OSError, ValueError, AttributeError, TypeError) as ex:
                ref.append(f"--lora {lora}: tokenizer.json unreadable ({ex})")
                same = True
            if not same:
                ref.append(f"--lora {lora}: tokenizer.json has another vocabulary or other added tokens than "
                           f"{srct} (the engine and its drafters fix the vocabulary at 248,320 tokens of the base): "
                           "refused")
            elif srct:
                try:
                    beh, other = _tok_diff(os.path.join(lora, "tokenizer.json"), srct)
                except (OSError, ValueError, AttributeError, TypeError) as ex:
                    beh, other = [], []
                    ref.append(f"--lora {lora}: tokenizer.json unreadable ({ex})")
                if beh:  # (review L6 of R4) same vocabulary, but text is split differently
                    ref.append(f"--lora {lora}: tokenizer.json has the source's vocabulary but another "
                               f"{' / '.join(beh)} than {srct}: it tokenises text differently from what the model "
                               "and its drafters were trained on: refused")
                elif other:
                    notes.append(f"the adapter's tokenizer.json differs from the source's in {', '.join(other)} "
                                 "(vocabulary, merges, normalizer and pre-tokenizer are equal)")
            origins.insert(0, (lora, "adapter"))
            notes.append(f"tokenizer files and chat template from the adapter's directory ({os.path.basename(lora)}): "
                         "the adapter was saved with its own tokenizer (same vocabulary as the source)")
    for d, tag in origins:
        if os.path.isfile(os.path.join(d, "tokenizer.json")):
            for fn in delta.TOKENIZER:
                if os.path.isfile(os.path.join(d, fn)):
                    got[fn] = (tag, os.path.join(d, fn))
            if "chat_template.jinja" not in got and "tokenizer_config.json" in got:
                ct, r = _template_of(got["tokenizer_config.json"][1])
                if r:
                    ref.append(r)
                if ct:
                    got["chat_template.jinja"] = (f"{tag} tokenizer_config.json chat_template", None,
                                                  got["tokenizer_config.json"][1])
            if "chat_template.jinja" not in got and tag != "base" and os.path.isfile(os.path.join(base, "chat_template.jinja")):
                got["chat_template.jinja"] = ("base (the source's tokenizer group has no chat template)",
                                              os.path.join(base, "chat_template.jinja"))
            break
    if lora and got.get("tokenizer.json", ("",))[0] != "adapter":
        # (review M3) an adapter saved with its template only: the template is the adapter's
        if os.path.isfile(os.path.join(lora, "chat_template.jinja")):
            got["chat_template.jinja"] = ("adapter", os.path.join(lora, "chat_template.jinja"))
        elif os.path.isfile(os.path.join(lora, "tokenizer_config.json")):
            ct, r = _template_of(os.path.join(lora, "tokenizer_config.json"))
            if r:
                ref.append(r)
            if ct:
                got["chat_template.jinja"] = ("adapter tokenizer_config.json chat_template", None,
                                              os.path.join(lora, "tokenizer_config.json"))
        if got.get("chat_template.jinja", ("",))[0].startswith("adapter"):
            notes.append("chat template from the adapter's directory (it was trained with its own template); the "
                         "tokenizer files from " + got.get("tokenizer.json", ("none",))[0])
    for fn in delta.SIDE_SRC:
        for d, tag in ((src, "source"), (base, "base")):
            if os.path.isfile(os.path.join(d, fn)):
                got[fn] = (tag, os.path.join(d, fn))
                break
    for fn in delta.SIDE_BASE:
        if os.path.isfile(os.path.join(base, fn)):
            got[fn] = ("base", os.path.join(base, fn))
    return got, ref, notes


def plan_quality(P, src, opts, target=None):
    """the quality mode's own inputs: the calibration case file, the torch Python, the device, the work directory"""
    from . import gptq as G, quality
    if os.name == "nt" or not sys.platform.startswith("linux"):  # (review N1: first, before any path check)
        P.refuse("quality mode needs Linux (process groups, flock, the GPU lock): run it under WSL or on a Linux box")
        return None
    c = opts.get("calib")
    hf = opts.get("hessians")
    if c and hf:
        P.refuse("--calib and --hessians: give one (--calib runs a calibration forward of the source, --hessians uses "
                 "the base's shipped layer-mean Hessians instead)")
        return None
    if not c and not hf:
        P.refuse("quality mode needs --calib FILE: a calibration case file ([{id, token_ids}]); the public set: "
                 "qengine-convert calib fetch --out RAW, then calib build --raw RAW --tokenizer <source>/tokenizer.json "
                 "--out FILE (or your own domain's text as token ids); or --hessians FILE: the layer-mean Hessians "
                 "published with the official checkpoint (no calibration forward)")
        return None
    hinfo = None
    if hf:  # (R6) shipped layer-mean Hessians: the file is checked here and against the manifest in plan_fast
        from . import hessians as HS
        hf = os.path.abspath(hf)
        hinfo, hbad = HS.load_info(hf)
        for r in hbad:
            P.refuse(r)
        if hbad:
            return None
        if (opts.get("gptq_hessian") or "full") != "full":
            P.refuse("--gptq-hessian with --hessians: the shipped file is layer-mean already")
            return None
        n, tokens, crec = hinfo["cases"], hinfo["rows"], None
    else:
        c = os.path.abspath(c)
        try:
            n, tokens, crec = quality.calib_info(c, vocab=VOCAB_Q4)
        except (OSError, ValueError, TypeError) as ex:
            P.refuse(str(ex))
            return None
    py = quality.ref_python(opts)
    if not os.path.isfile(py):
        P.refuse(f"quality mode runs the calibration forward and GPTQ in a Python with torch + transformers (the "
                 f"Qwen4 modules): {py} is missing (--ref-python)")
        return None
    dev = opts.get("device") or "cpu"
    if not (dev == "cpu" or (dev.startswith("cuda:") and dev[5:].isdigit())):
        P.refuse(f"--device {dev!r}: cpu or cuda:N (N = the GPU's PCI-order index)")
        return None
    hm = opts.get("gptq_hessian") or "full"
    if hm not in ("full", "layer-mean"):
        P.refuse(f"--gptq-hessian {hm!r}: full or layer-mean")
        return None
    if hf:
        hm = "shipped"
    rname = (TARGETS.get(target) or {}).get("recipe") or "qwen4"
    rcp = G.RECIPES[rname]
    if rcp.floor and rcp.fallback != "rtn":
        P.refuse(f"recipe {rname}: its starved-expert fallback ({rcp.fallback} codes) is not available in the converter")
        return None
    if hf and rcp.floor:
        P.refuse(f"recipe {rname} skips GPTQ for experts with fewer than {rcp.floor} routed rows: shipped Hessians carry "
                 "no per-expert row counts (use --calib)")
        return None
    work = os.path.abspath(opts.get("work") or ((opts.get("out") or src).rstrip("/\\") + ".work"))
    wp = quality.work_problem(work)
    if wp:  # (review M5)
        P.refuse(wp)
        return None
    from .calib import sha_file
    if hf:
        hsha = sha_file(hf)
        cal = hinfo["calibration"] or {}
        # (the calibration set's exclusions at the top, as a --calib record has them: the report's overlap part
        # reads them there)
        rid = {"file": os.path.basename(hf), "sha256": hsha, "cases": n, "tokens": tokens,
               "set": "shipped layer-mean Hessians of the base, measured on: " + str(cal.get("set") or cal.get("file")),
               "exclude": cal.get("exclude"), "hessians_of": cal}
        from .calib import overlap_note
        ov = overlap_note({"exclude": cal.get("exclude")})
        if ov:
            P.notes.append("warning: the shipped Hessians' calibration set: " + ov)
            rid["eval_overlap"] = ov
        return {"calib": None, "calib_cases": n, "calib_tokens": tokens, "calib_record": rid, "device": dev,
                "work": work, "hessian": hm, "recipe": rname, "hessians": hf, "hessians_info": hinfo,
                "hessians_record": {"file": os.path.basename(hf), "sha256": hsha, "source": hinfo["source"],
                                    "rows": tokens, "made": hinfo.get("made"), "calibration": cal}}
    rid = {"file": os.path.basename(c), "sha256": sha_file(c), "cases": n, "tokens": tokens}
    if crec:
        rid.update({"set": crec.get("what"), "files": [f"{x['repo']}@{x['revision'][:8]}/{x['file']}" for x in
                                                        crec.get("files") or []],
                    "tokens_per_pool": crec.get("tokens_per_pool"), "exclude": crec.get("exclude"),
                    "dropped_12gram": crec.get("dropped_12gram"), "stale": crec.get("stale")})
    else:
        P.notes.append(f"calibration file {os.path.basename(c)} has no record beside it (not made by qengine-convert "
                       "calib build): the record lists its sha256 only")
    from .calib import overlap_note
    ov = overlap_note(crec)
    if ov:  # (review M4)
        P.notes.append("warning: " + ov)
        rid["eval_overlap"] = ov
    return {"calib": c, "calib_cases": n, "calib_tokens": tokens, "calib_record": rid, "device": dev, "work": work,
            "hessian": hm, "recipe": rname}


def plan_fast(P, src, target, fam, cfg, opts, quality=False):
    base = opts.get("base")
    T = TARGETS[target]
    q = None
    if quality:
        q = plan_quality(P, src, opts, target)
        if q is None:
            return
    if not base:
        P.refuse(f"{'quality' if quality else 'fast'} mode needs --base DIR: the official {target} checkpoint ({T.get('official')}) whose layout, "
                 "calibrated codes (reused for unchanged tensors), MTP / n-gram / side files the output takes")
        return
    base = os.path.abspath(base)
    mp = opts.get("manifest") or delta.default_manifest(base)
    if not os.path.isfile(mp):
        P.refuse(f"no base manifest at {mp}: download the official checkpoint with its {delta.ASSET_DIR}/ folder (the "
                 "release assets), give --manifest, or build it once from the BF16 checkpoint the base was made from: "
                 f"qengine-convert manifest --base {base} --src <BF16 base> --target {target} --out {mp}")
        return
    man = delta.load_manifest(mp)
    if man.get("target") != target or man.get("family") != fam.name:
        P.refuse(f"manifest {mp} describes {man.get('target')} ({man.get('family')}), not {target}")
        return
    tc = cfg.get("text_config") or cfg
    dims = (tc.get("num_experts"), tc.get("hidden_size"), tc.get("moe_intermediate_size"), tc.get("num_hidden_layers"))
    if dims != (fam.NE, fam.H, fam.I, fam.LAYERS):
        P.refuse(f"config dims experts / hidden / expert width / layers {list(dims)} differ from the {fam.name} engine's "
                 f"{[fam.NE, fam.H, fam.I, fam.LAYERS]} (pruned or resized models are not converted)")
        return
    if tc.get("vocab_size") != VOCAB_Q4:
        P.refuse(f"vocab_size {tc.get('vocab_size')}: the engine and its drafters fix the vocabulary at 248,320")
        return
    bcfg = _json(os.path.join(base, "config.json"))
    bt = bcfg.get("text_config") or bcfg
    carry = {k: tc[k] for k in CARRY_KEYS if k in tc and tc.get(k) != bt.get(k)}
    for k, v in carry.items():
        P.notes.append(f"text_config {k} {v!r} (the base has {bt.get(k)!r}): carried into the output config"
                       + (" (the server's context limit)" if k == "max_position_embeddings" else ""))
    diff = [k for k in sorted(set(tc) | set(bt)) if k not in ("dtype", "torch_dtype", "transformers_version",
                                                               "architectures", "_name_or_path") + CARRY_KEYS
            and tc.get(k) != bt.get(k)]
    if diff:
        P.notes.append(f"text_config differs from the base's in {', '.join(diff[:6])}{' ...' if len(diff) > 6 else ''}: "
                       "the output keeps the base's values (the engine reads only the checked dims)")
    force = set(opts.get("requant") or ())
    unknown = sorted(force - set(QCLASSES))
    if unknown:  # (review N3)
        P.refuse(f"--requant {', '.join(unknown)}: not a class name (one of {', '.join(QCLASSES)})")
        return
    if opts.get("no_delta"):
        force |= set(QCLASSES)
    view = {"dir": src, "lora": None}
    if opts.get("lora"):
        try:
            V = srcview.View(src)
        except FormatError as ex:
            P.refuse(str(ex))
            return
        lp, linfo, lref = lora.plan_adapter(os.path.abspath(opts["lora"]), V)
        V.close()
        for r in lref:
            P.refuse(r)
        if lref:
            return
        view["lora"] = lp
        ld = os.path.abspath(opts["lora"])
        P.adapter = dict(linfo, dir=os.path.basename(ld), id=opts.get("lora_id") or None,
                         revision=_source_revision(ld), weights_sha256=_sha_file(lp["file"]))
        P.adapter["base_model_name_or_path"] = linfo.get("base_model_name_or_path")
        kinds = {}
        for m in lp["merges"].values():
            kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
        P.add("LoRA merge (PEFT)", len(lp["merges"]),
              f"LoRA r {linfo['r']} alpha {linfo['lora_alpha']}{' rsLoRA' if linfo['use_rslora'] else ''}"
              + (f", ranks {linfo['ranks']}" if len(linfo["ranks"]) > 1 else ""),
              "merged into the BF16 tensors (fp64 accumulation, one bf16 rounding)",
              "the touched tensors (then the rows below)", ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
        sid = (man.get("source") or {}).get("id")
        if not lora.same_base_id(linfo.get("base_model_name_or_path"), sid):  # (review L9)
            P.notes.append(f"the adapter was trained on {linfo.get('base_model_name_or_path')!r}, the base manifest was "
                           f"built from {sid!r}: check that they are the same model (the shapes fit; the source is "
                           "checked against the manifest)")
    side, sref, snotes = plan_side(base, src, os.path.abspath(opts["lora"]) if opts.get("lora") else None)
    for r in sref:
        P.refuse(r)
    if sref:
        return
    P.notes.extend(snotes)
    # (review M1) every base file the output copies is hashed against the manifest with the tensor files
    copies = sorted({fn for fn, o in side.items() if o[1] and os.path.dirname(os.path.abspath(o[1])) == base}
                    | {"config.json"})
    D, hashes = delta.plan_delta(view, base, man, workers=opts.get("hash_workers") or 16, force_classes=force,
                            log=opts.get("log"), trust_base=bool(opts.get("trust_base")), copies=copies, gptq=quality)
    for r in D.refusals:
        P.refuse(r)
    P.notes.extend(D.view_notes)
    P.notes.extend(D.notes)
    if D.refusals:
        return
    if D.base_unchecked:
        P.notes.append(f"not hashed against the manifest (it has no sha256 for them: built before this version; "
                       f"rebuild it to check them): {', '.join(D.base_unchecked)}")
    if opts.get("no_delta"):  # (review L10)
        P.notes.append("--no-delta: every unit the source holds is quantized again; units the source lacks (borrowed "
                       "MTP / vision) keep the base's bytes")
    fmt = {}
    for f in man["files"].values():
        for r in f["tensors"].values():
            if r["kind"] == "q":
                fmt.setdefault(r["class"], set()).add(r.get("fmt", "int4"))
    off = {}
    for f in man["files"].values():
        for r in f["tensors"].values():
            off[r["class"]] = r.get("official")
    for cls, c in sorted(D.counts.items()):
        total = sum(v for k, v in c.items() if k != "format tag")
        parts = ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
        if c.get("requantized-gptq"):
            m = " / ".join(f"gptq-{x}" for x in sorted(fmt.get(cls, {"int4"})))
            m += (f" (act-order, static g128 scales; {q['hessian']} Hessians from the calibration forward of the source "
                  f"on {q['calib_tokens']} tokens)" if q["hessian"] != "shipped" else
                  f" (act-order, static g128 scales; the base's shipped layer-mean Hessians, {q['calib_tokens']} rows)")
            method = f"{m} for changed units; reused-official for the rest" if c.get("reused-official") else m
        elif c.get("requantized-rtn"):
            m = " / ".join(FAST_METHOD[x] for x in sorted(fmt.get(cls, {"int4"})))
            if cls == "n-gram table":
                m = "int8-rows (per-row absmax)"
            method = f"{m} for changed units; reused-official for the rest" if c.get("reused-official") else m
        elif c.get("passthrough-source"):
            method = "passthrough (changed units from the source)"
        else:
            method = "reused-official"
        lossless = not fmt.get(cls) and cls != "n-gram table"
        P.add(cls, total, "BF16", method, f"base layout ({off.get(cls) or 'official'})", parts, lossless=lossless)
        if c.get("requantized-rtn") and "calibrated" in str(off.get(cls) or ""):  # (review M6)
            P.notes.append(f"{cls}: {c['requantized-rtn']} changed units are requantized with RTN and lose the official "
                           "GPTQ calibration (the other units keep it); the record's edit_survival shows how much of the "
                           "change the new codes carry; --mode quality gives them GPTQ codes (--hessians: the "
                           "base's shipped layer-mean Hessians; --calib: a calibration forward of the fine-tune)")
    from_base = {fn: o[0] for fn, o in side.items() if o[0].startswith("base")}
    if from_base:
        P.borrowed["side_files"] = from_base
    tsrc = sorted({o[0] for fn, o in side.items() if fn in delta.TOKENIZER})
    if tsrc and not any(t.startswith("base") for t in tsrc):
        P.notes.append(f"tokenizer files: one group from {' / '.join(tsrc)}")
    dfl = delta.dflash_of(base)
    P.borrowed["drafter"] = (f"DFlash2 of the base ({dfl[0]}), copied into dflash2/: trained on the base trunk, drafts "
                             "verify exactly (a stale drafter costs speed, never output)" if dfl else
                             "no DFlash2 drafter next to the base: the engine drafts with MTP")
    bc = {cls: c["borrowed-base"] for cls, c in D.counts.items() if c.get("borrowed-base")}
    if bc:
        P.borrowed["missing_in_source"] = {cls: f"{n} units from the base" for cls, n in bc.items()}
    P.borrowed["base"] = {"id": man["base"]["id"], "manifest": os.path.basename(mp),
                          "manifest_sha256": _sha_file(mp), "check": D.base_check,
                          "unchecked": D.base_unchecked or None}
    # (review L4) disk: the output is at most the base's size (reflinks make unchanged files free)
    need = sum(f["size"] for f in man["files"].values())
    try:
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(opts.get("out") or src))).free
        if free < need:
            P.notes.append(f"free disk {free / 1e9:.1f} GB is below the output's {need / 1e9:.1f} GB: works only where "
                           "unchanged files are reflinked (btrfs / XFS)")
    except OSError:
        pass
    if q is not None:
        from . import gptq as G
        from .quality import forward_key, gptq_units
        jobs = gptq_units(man, D, delta.unit_state)
        tc_ = cfg.get("text_config") or cfg
        rcp = G.RECIPES[q["recipe"]]
        topk = tc_.get("num_experts_per_tok") or 8
        if rcp.topk and rcp.topk != topk:
            P.refuse(f"recipe {rcp.name} was made with top-{rcp.topk} routing, the source's config has top-{topk}")
            return
        info = man.get("src_info") or {}
        ple = {int(m.group(1)): v[1][1] for k, v in info.items()
               for m in [re.search(r"\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m}
        q.update({"hidden": fam.H, "ple_dim": next(iter(ple.values()), None) or tc_.get("ple_embed_dim") or fam.H,
                  "ple_layers": sorted(ple), "experts": fam.NE, "topk": topk,
                  "forward_key": forward_key(q["calib_record"]["sha256"], hashes, P.adapter, q["device"],
                                             TOOL_VERSION)})
        if q["hessian"] == "shipped":  # (R6) the file against the manifest and the units the plan calibrates
            from . import hessians as HS
            sdw = next((v[1][1] for k, v in info.items() if k.endswith(".mlp.shared_expert.down_proj.weight")),
                       tc_.get("shared_expert_intermediate_size"))
            hbad, hnotes = HS.check(q["hessians_info"], man, fam.name, jobs, {
                "moe_gate_up": fam.H, "moe_down": fam.I, "shared_gate_up": fam.H, "shared_down": sdw,
                "ple_kv": q["ple_dim"]})
            P.notes.extend(hnotes)
            if not hbad:  # (review L2 of R6) the matrices GPTQ will read are finite, before anything is written
                hbad = HS.nonfinite(q["hessians"], jobs)
            for r in hbad:
                P.refuse(r)
            if hbad:
                return
            if jobs:
                P.notes.append(f"quality: shipped layer-mean Hessians {os.path.basename(q['hessians'])} (the base's, "
                               f"{q['calib_tokens']} calibration rows; no forward of the fine-tune), then GPTQ of "
                               f"{sum(len(v) for v in jobs.values())} units in {len(jobs)} layers on {q['device']}")
            jobs_for_disk = {}
        else:
            jobs_for_disk = jobs
        if jobs_for_disk:
            nl = max(jobs) + 1
            need, have = _quality_disk(q, jobs, man, fam, tc_, nl)
            P.notes.append(f"quality: calibration forward of layers 0-{nl - 1} on {q['device']} ({q['calib_tokens']} "
                           f"tokens, ~{need / 1e9:.1f} GB of rows, trunk state and codes in {q['work']}"
                           + (f", {have / 1e9:.1f} GB of it there already" if have else "") + "), then GPTQ of "
                           f"{sum(len(v) for v in jobs.values())} units in {len(jobs)} layers")
            try:
                d = q["work"]
                while not os.path.exists(d):  # (review L8: the work directory's own filesystem)
                    d = os.path.dirname(d)
                free = shutil.disk_usage(d).free
                if free < need - have:
                    P.refuse(f"quality: the work directory needs ~{(need - have) / 1e9:.1f} GB more, {free / 1e9:.1f} GB "
                             f"free on the filesystem of {d} (--work DIR elsewhere, or a smaller calibration set)")
            except OSError:
                pass
        elif not jobs:
            P.notes.append("quality: no changed unit in a calibrated class (routed experts / shared expert / PLE k, v): "
                           "nothing to calibrate, the output equals fast mode's")
        cmeth = {"full": "per-expert routing-weighted Hessians", "layer-mean": "layer-mean Hessians (experiment)",
                 "shipped": "layer-mean Hessians"}
        P.notes.append(f"quality: GPTQ recipe {rcp.name} ({rcp.source}: act-order, static g128 scales, "
                       f"{cmeth[q['hessian']]}); Hessians from "
                       + ("the base's shipped file" if q["hessian"] == "shipped" else "the source's own BF16 forward"))
    P.backend = ("delta", {"base": base, "manifest": man, "D": D, "view": view, "side": side, "carry": carry,
                           "dflash": dfl, "quality": q})


def _quality_disk(q, jobs, man, fam, tc, nl):
    """(bytes the work directory needs, bytes of it already there) (review L8): the MoE rows of layers 0..nl-1, the PLE
    rows, the trunk state (every case's hidden states x hc_count in bf16, written beside its .tmp copy) and the store
    files (codes + scales of the GPTQ units)"""
    from .quality import ROWS_DIR
    T = q["calib_tokens"]
    rows = {f"moe_L{L:02d}.bf16": T * fam.H * 2 for L in range(nl)}
    rows.update({f"ple_L{L:02d}.bf16": T * q["ple_dim"] * 2 for L in q.get("ple_layers") or () if L < nl})
    need = sum(rows.values()) + 2 * T * fam.H * (tc.get("hc_count") or 1) * 2
    info = man.get("src_info") or {}
    for us in jobs.values():
        for u in us:
            n = 0
            for nm, e in u["units"]:
                shp = (info.get(nm) or (None, [0, 0]))[1]
                n += int(np.prod(shp[1:] if e is not None else shp))
            need += n * (6 if u["fmt"] == "int6" else 4) // 8 + n // 128 * 2
    have = 0
    for fn, b in rows.items():
        p = os.path.join(q["work"], ROWS_DIR, fn)
        if os.path.isfile(p) and os.path.getsize(p) == b:
            have += b
    return need, have


# ---------------------------------------------------------------- plan / convert
def _platform_refusal(P):
    """the Flash exact backend: Linux (fork workers, symlinks) and torch (review M1)"""
    if not os.path.isfile(os.path.join(TOOLS, "convert_flash_next.py")):  # (review L10 of R6: the Docker image)
        P.refuse("the Flash-family exact backend (tools/convert_flash_next.py) is not in this installation (the Docker "
                 "image ships the CPU modes only): run it from a source checkout on Linux")
    elif os.name == "nt":
        P.refuse("the Flash-family exact backend (tools/convert_flash_next.py) needs Linux (fork workers, symlinks to "
                 "the n-gram shards): run it under WSL or on a Linux box")
    elif importlib.util.find_spec("torch") is None:
        P.refuse("the Flash-family exact backend (tools/convert_flash_next.py) needs torch (pip install torch)")


def _tokenizer_mismatch(src, tok_json):
    """(why the source's tokenizer (tiktoken.model / vocab.json and merges.txt, added_tokens_decoder / added_tokens.json) is not
    the one of tok_json, or None when every part of the source that can be compared is equal; what was compared)"""
    tj, same = _json(tok_json), ["vocabulary"]
    vocab, added = tj["model"]["vocab"], {a["content"]: a["id"] for a in tj.get("added_tokens") or []}
    own = None
    tik = os.path.join(src, "tiktoken.model")
    if os.path.isfile(tik):  # base64 token + rank per line; tokenizer.json spells bytes as GPT-2's printable characters
        kept = [*range(33, 127), *range(161, 173), *range(174, 256)]
        rest = [b for b in range(256) if b not in kept]
        ch = {**{b: chr(b) for b in kept}, **{b: chr(256 + n) for n, b in enumerate(rest)}}
        with open(tik, "rb") as f:
            own = {"".join(ch[b] for b in base64.b64decode(t)): int(r) for t, r in (x.split() for x in f if x.strip())}
    elif os.path.isfile(os.path.join(src, "vocab.json")):
        own = _json(os.path.join(src, "vocab.json"))
    if own is None:
        return "the source has no tiktoken.model or vocab.json to compare with it", same
    if own != vocab:
        return "its vocabulary differs from the source's", same
    mt = os.path.join(src, "merges.txt")
    if not os.path.isfile(tik) and os.path.isfile(mt):  # (the same tokens joined in another order: other ids for the same text; the ranks of a tiktoken.model are its order)
        with open(mt, encoding="utf-8") as f:
            lines = [x.rstrip("\r\n") for x in f]
        m = [x for i, x in enumerate(lines) if x and not (i == 0 and x.startswith("#version"))]
        if m != [x if isinstance(x, str) else " ".join(x) for x in tj["model"].get("merges") or []]:
            return "its merges differ from the source's", same
        same.append("merges")
    cfg = os.path.join(src, "tokenizer_config.json")
    dec = _json(cfg).get("added_tokens_decoder") if os.path.isfile(cfg) else None
    extra = os.path.join(src, "added_tokens.json")  # (the older form: not always all of them)
    if dec is not None:
        if {d["content"]: int(i) for i, d in dec.items()} != added:
            return "its added tokens differ from the source's", same
        same.append("added tokens")
    elif os.path.isfile(extra):
        if any(added.get(c) != i for c, i in _json(extra).items()):
            return "its added tokens differ from the source's", same
        same.append("added tokens")
    return None, same


def plan_flash_tokenizer(P, src, opts):
    """the side files an exact Flash conversion takes from --base: a source with its tokenizer in another form only
    (tiktoken.model and a Python class) has no tokenizer.json, and the server does not start without one"""
    if any(os.path.isfile(os.path.join(d, "tokenizer.json")) for d in (src, os.path.join(src, "tokenizer-compat"))):
        return {}
    if not any(os.path.isfile(os.path.join(src, f)) for f in ("tiktoken.model", "vocab.json", "tokenizer_config.json")):
        return {}  # (bare weights: nothing to check a tokenizer against)
    base = opts.get("base")
    if not base or not os.path.isfile(os.path.join(base, "tokenizer.json")):
        P.refuse(f"the source has no tokenizer.json (the server reads no other form): pass --base DIR, a checkpoint of "
                 f"the same model that has one" + (f" ({base} has none)" if base else ""))
        return {}
    why, same = _tokenizer_mismatch(src, os.path.join(base, "tokenizer.json"))
    if why:
        P.refuse(f"{os.path.join(base, 'tokenizer.json')}: {why}: refused")
        return {}
    got, ref, _ = plan_side(base, src)
    for r in ref:
        P.refuse(r)
    side = {fn: o for fn, o in got.items() if fn in delta.TOKENIZER}
    if os.path.isfile(os.path.join(src, "chat_template.jinja")):
        side.pop("chat_template.jinja", None)  # (the backend copies the source's)
    elif "chat_template.jinja" not in side:
        P.refuse(f"no chat template: neither the source nor {base} has one")
    P.notes.append("the source has no tokenizer.json: " + ", ".join(sorted(side)) + " come from --base (compared with the "
                   f"source's and equal: {', '.join(same)}" + ("" if "added tokens" in same else "; NOT compared, the source does not list them: the "
                                                               "added tokens") + ")")
    return side


def make_plan(src, target=None, mode="auto", opts=None):
    opts = dict(opts or {})
    src = os.path.abspath(src)  # (review H2: the backend links n-gram shards by this path)
    for k in ("dense_gptq", "base", "manifest", "lora"):
        if opts.get(k):
            opts[k] = os.path.abspath(opts[k])
    P = Plan(src, target or "?", mode)
    try:
        fam, cfg = family_of(src)
        P.family = fam.name
        kind, qc, reader = source_kind(src)
    except PLAN_ERRORS as ex:
        P.refuse(str(ex))
        return P
    dl = _dangling(src)
    if dl:
        P.refuse(f"{src}: {len(dl)} *.safetensors links point nowhere, e.g. {dl[0]} -> "
                 f"{os.readlink(os.path.join(src, dl[0]))}")
        return P
    defaulted = target is None
    target = target or (DEFAULT_TARGET_W4A16.get(fam.name) if kind == "w4a16" else None) or DEFAULT_TARGET[fam.name]
    P.target = target
    if target not in TARGETS:
        P.refuse(f"target {target!r}: one of {', '.join(TARGETS)}")
        return P
    T = TARGETS[target]
    if T["family"] != fam.name:
        P.refuse(f"target {target} is a {T['family']} checkpoint, the source is {fam.name}")
        return P
    if mode == "auto":
        mode = "exact" if kind == "w4a16" else "fast"
        P.mode = mode
    P.source = {"dir": os.path.basename(src), "id": opts.get("source_id") or None,
                "revision": _source_revision(src), "kind": kind, "quant_method": qc.get("quant_method")}
    pending = INPUT_PATHS.get((fam.name, kind))
    if pending:
        P.refuse(pending)
        return P
    if kind == "w4a16" and mode != "exact":
        P.refuse(f"a W4A16 source converts in mode exact (its grid is kept); --mode {mode} is for BF16 sources")
        return P
    if kind == "bf16" and mode == "exact":
        P.refuse("a BF16 source has no grid to keep: --mode fast (RTN for changed tensors, official codes for the rest)")
        return P
    if mode not in T["modes"]:
        P.refuse(f"mode {mode} for target {target}: implemented: {', '.join(T['modes']) or 'none'}")
        return P
    if mode != "quality":  # (review M2 of R6) quality-mode inputs are never dropped silently
        qo = [f for k, f in QUALITY_OPTS if opts.get(k)]
        if qo:
            why = " (changed units would get RTN, not GPTQ)" if mode == "fast" else ""
            P.refuse(f"{' / '.join(qo)}: quality-mode input{'s' if len(qo) > 1 else ''}, this conversion runs in mode "
                     f"{mode}{why}: " + ("add --mode quality, or leave " if mode == "fast" else "leave ")
                     + f"{'them' if len(qo) > 1 else 'it'} out")
            return P
    if opts.get("lora") and mode not in ("fast", "quality"):
        P.refuse(f"--lora merges into a BF16 source in mode fast or quality (this source converts in mode {mode})")
        return P
    try:
        if fam.name == "qwen38-27b":
            plan_q27(P, src, target, defaulted, kv_from=opts.get("kv_from"), mtp_packed=not opts.get("mtp_dequant"))
            if not P.refusals:
                P.backend = ("27b", {})
        elif kind == "bf16":
            plan_fast(P, src, target, fam, cfg, opts, quality=mode == "quality")
        else:
            _platform_refusal(P)
            plan_flash(P, src, target, fam, qc, opts)
            side = {} if P.refusals else plan_flash_tokenizer(P, src, opts)
            if not P.refusals:
                P.backend = ("flash", {"side": side})
    except PLAN_ERRORS as ex:
        P.refuse(f"{type(ex).__name__}: {ex}")
    if P.refusals:
        P.backend = None
    return P


def flash_argv(src, out, target, opts):
    """the tools/convert_flash_next.py command line of a Flash target (the backend; byte-identical by construction)"""
    T = TARGETS[target]
    a = [sys.executable, os.path.join(TOOLS, "convert_flash_next.py"), "--src", os.path.abspath(src),
         "--dst", os.path.abspath(out), "--mtp-int4",
         "--workers", str(opts.get("workers") or 8),
         "--verify", str(4 if opts.get("verify") is None else opts["verify"])]
    if T.get("int8"):
        a += ["--int8", ",".join(T["int8"])]
    if T.get("keep16") and not opts.get("dense_gptq"):
        a += ["--keep-bf16", ",".join(T["keep16"])]
    if opts.get("dense_gptq"):
        a += ["--dense-gptq", os.path.abspath(opts["dense_gptq"])]
    if opts.get("checkpoint_id"):
        a += ["--checkpoint-id", opts["checkpoint_id"]]
    if opts.get("layers"):
        a += ["--layers", opts["layers"]]
    return a


def flash_steps(P, part, opts):
    """the Flash backend's commands, in order: [(argv, extra env)]. An FP8 n-gram table (plan row 'n-gram table' from
    FP8) is converted into <part>/ngram_int8.safetensors first; the converter then indexes it (QE_NGRAM_EXTERNAL=1)"""
    steps, env = [], {}
    if any(c["class"] == "n-gram table" and c["source"].startswith("FP8") for c in P.classes):
        steps.append(([sys.executable, os.path.join(TOOLS, "convert_ngram_fp8.py"), "--model", os.path.abspath(P.src),
                       "--out", os.path.join(os.path.abspath(part), "ngram_int8.safetensors"),
                       "--workers", str(opts.get("workers") or 8)], {}))
        env["QE_NGRAM_EXTERNAL"] = "1"
    if opts.get("qe_w8q"):
        env["QE_W8Q"] = opts["qe_w8q"]
    steps.append((flash_argv(P.src, part, P.target, opts), env))
    return steps


def checkpoint_id(P, opts):
    """a new identity (never the base's: steering sidecars of another checkpoint must not apply silently); the tool
    version and a short hash of the recipe (classes, methods, recipe options) tell recipes of one source apart (N6)"""
    if opts.get("checkpoint_id"):
        return opts["checkpoint_id"]
    sid = P.source.get("id") or P.source.get("dir") or os.path.basename(os.path.normpath(P.src))
    if P.adapter:
        sid += "+lora:" + (P.adapter.get("id") or P.adapter.get("dir") or "adapter")
    recipe = {"classes": [(c["class"], c["method"], c["count"]) for c in P.classes], "target": P.target,
              "adapter": (P.adapter or {}).get("weights_sha256"),
              "adapter_config": (P.adapter or {}).get("config_sha256"),  # (review L5: alpha, rsLoRA, patterns)
              "mode": P.mode, "dense_gptq": bool(opts.get("dense_gptq")), "base": (P.borrowed.get("base") or {}).get("id"),
              "requant": sorted(opts.get("requant") or ()), "no_delta": bool(opts.get("no_delta"))}
    q = (P.backend[1].get("quality") if P.backend and P.backend[0] == "delta" else None) or None
    if q:  # (quality: the calibration set, the Hessian form and the GPTQ recipe preset are part of the recipe)
        recipe["quality"] = {"calib_sha256": q["calib_record"]["sha256"], "hessian": q["hessian"],
                             "recipe": q.get("recipe")}
    if P.backend and P.backend[0] == "delta":  # (review L7 of R4) the tokenizer group and template the output carries
        tok = {}
        for fn, o in sorted(P.backend[1]["side"].items()):
            if fn in delta.TOKENIZER:
                tok[fn] = _sha_file(o[1]) if o[1] else "template of " + str(_sha_file(o[2]))
        recipe["tokenizer"] = tok
    h = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:8]
    return f"{sid}+qengine-convert-{TOOL_VERSION}:{P.target}#{h}"


def record(P, opts, backend_rec=None, seconds=None):
    """qengine_convert.json: the machine-written description (the source of truth for config.json and the card)"""
    idx = os.path.join(P.src, "model.safetensors.index.json")
    src = dict(P.source)
    src["index_sha256"] = _sha_file(idx)
    lossy = [c["class"] for c in P.classes if not c.get("lossless")]
    rec = {
        "format_version": spec.FORMAT_VERSION,
        "tool": f"qengine-convert {TOOL_VERSION} (tools/qengine_convert.py, tools/qformats)",
        "target": P.target, "target_desc": TARGETS[P.target]["desc"], "mode": P.mode, "family": P.family,
        "source": src, "base": (P.borrowed.get("base") or None), "adapter": P.adapter,
        "checkpoint_id": checkpoint_id(P, opts),
        "classes": P.classes, "lossy_classes": lossy, "notes": P.notes,
        "borrowed": {k: v for k, v in P.borrowed.items() if k != "base"},
        "drafter": None,
        "backend": {"27b": "families.import_27b (tools/import_checkpoint.py)",
                    "flash": "tools/convert_flash_next.py",
                    "delta": "qformats.delta (fast mode, delta reuse)"}[P.backend[0]],
    }
    if backend_rec:
        rec["backend_record"] = backend_rec
    if seconds is not None:
        rec["seconds"] = round(seconds, 1)
    return rec


SERVER_KEYS = ("dense_gptq_int4_trunk", "dense_rtn_int4_trunk")  # read by server/model_profile.py (Qwen4 B name)


def generated_config(cfg, rec):
    """config.json fields generated from the record (never copied from another checkpoint). A backend's own
    `quant_method: qengine` description of its files is kept and the record's classes added beside it (review L7);
    the keys the server reads from qengine_quant survive"""
    cfg = json.loads(json.dumps(cfg))
    cfg["qengine_checkpoint"] = rec["checkpoint_id"]
    cfg.pop("qengine_quant_calibrated", None)
    if rec["family"] == "qwen38-27b":
        # the compressed-tensors form the server reads (server/assets.py weight_bits): kept as the import writes it
        return cfg
    classes = {}
    for i, c in enumerate(rec["classes"]):
        if c["method"] == "passthrough" or not c["count"]:
            continue
        classes[f"class_{i}"] = {"class": c["class"], "source": c["source"], "method": c["method"],
                                 "layout": c["target"]}
    old = cfg.get("quantization_config") or {}
    keep_groups = rec.get("backend") == "tools/convert_flash_next.py" and old.get("quant_method") == "qengine"
    qc = {"quant_method": "qengine", "format_version": rec["format_version"],
          "note": "descriptive only: these files are for QEngine, which reads the formats from the tensors "
                  "(docs/formats.md); generated by qengine-convert from qengine_convert.json",
          "config_groups": dict(old.get("config_groups") or {}) if keep_groups else {},
          "qengine_convert": classes}
    if keep_groups and old.get("ignore"):
        qc["ignore"] = old["ignore"]
    cfg["quantization_config"] = qc
    oq = cfg.get("qengine_quant") or {}
    nq = {k: oq[k] for k in SERVER_KEYS if k in oq}
    if keep_groups:
        nq.update(oq)
    nq["classes"] = {c["class"]: c["method"] for c in rec["classes"]}
    cfg["qengine_quant"] = nq
    return cfg


def _prepare_partial(out):
    """<out>.partial, empty; a stale one of an earlier killed run (it carries our marker) is removed"""
    part = out + ".partial"
    if os.path.lexists(part):
        if not os.path.exists(os.path.join(part, PARTIAL_MARK)) and not _ours(part):
            raise Refused(f"{part} exists and is not a qengine-convert partial output: move it away")
        shutil.rmtree(part)
    os.makedirs(part)
    open(os.path.join(part, PARTIAL_MARK), "w").close()
    return part


def _ours(part):
    """(review N6) a marker-less partial dir of ours: a run stopped between removing the marker and the rename"""
    try:
        return os.path.isdir(part) and not os.path.islink(part) and \
            str(_json(os.path.join(part, "qengine_convert.json")).get("tool", "")).startswith("qengine-convert")
    except (OSError, ValueError, AttributeError):
        return False


def _finish(part, out, force_files=None):
    """rename the finished partial dir to out (an empty out is replaced; with force_files, out keeps its other files:
    the listed ones are removed first and the new files moved in, the record last)"""
    os.remove(os.path.join(part, PARTIAL_MARK))
    if os.path.isdir(out) and os.listdir(out):
        for f in force_files or ():
            for p in (os.path.join(out, f), os.path.join(out, f + ".part")):
                if os.path.lexists(p):
                    os.remove(p)
        names = sorted(os.listdir(part), key=lambda f: f == "qengine_convert.json")
        for f in names:
            os.replace(os.path.join(part, f), os.path.join(out, f))
        os.rmdir(part)
        return
    if os.path.isdir(out):
        os.rmdir(out)
    os.replace(part, out)


def _report_checks(part, nverify, log):
    """review M4: the Flash backend's sampled bit-exactness checks, enforced; per-class error stats for the record"""
    rp = os.path.join(part, "convert_report.json")
    rep = _json(rp)
    layers = rep.get("layers") or {}
    bad = [L for L, s in layers.items() if s.get("experts_bitexact") is False]
    if bad:
        raise Failed(f"routed experts of layer(s) {', '.join(sorted(bad, key=int)[:8])}: the sampled repack check "
                     "found a matrix that is not bit-exact (convert_report.json)")
    checked = sum(int(s.get("experts_verified") or 0) for s in layers.values())
    if nverify and layers and checked == 0 and not any(str(s.get("experts", "")).startswith("linked") for s in layers.values()):
        raise Failed("the Flash backend checked no expert matrix bit for bit (convert_report.json)")
    stats = {}
    for s in layers.values():
        for k, v in s.items():
            if isinstance(v, dict) and "rel_err" in v:
                cls = ("shared expert" if k.startswith("shared_expert") else "PLE key / value proj" if "ple." in k
                       else "GDN in_proj_qkv / in_proj_z / out_proj")
                a = stats.setdefault(cls, [])
                a.append(v["rel_err"])
    out = {"experts_matrices_checked_bitexact": checked, "layers": len(layers)}
    out["rel_err_mean"] = {k: round(sum(v) / len(v), 6) for k, v in stats.items()}
    out["rel_err_max"] = {k: round(max(v), 6) for k, v in stats.items()}
    log(f"backend checks: {checked} expert matrices bit-exact over {len(layers)} layers")
    return out


def _copy_side(side, part):
    """the side files plan_side picked (review M4 of R2); a chat template from a tokenizer_config.json is written out as
    chat_template.jinja (the server reads that file), as bytes: no newline translation on Windows (review L8).
    Returns {file: origin}"""
    got = {}
    for fn, o in side.items():
        tag, p = o[0], o[1]
        if p is None:
            ct, _ = _template_of(o[2])
            with open(os.path.join(part, fn), "wb") as f:
                f.write(ct.encode("utf-8"))
        else:
            shutil.copyfile(p, os.path.join(part, fn))
        got[fn] = tag
    return got


def _write_index(part, man):
    wm = {}
    for fn in sorted(man["files"], key=lambda f: (f.startswith("mtp"), f)):
        for k in man["files"][fn]["tensors"]:
            wm.setdefault(k, fn)
    with open(os.path.join(part, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"generated_by": "qengine-convert"}, "weight_map": dict(sorted(wm.items()))}, f, indent=1)


def convert(P, out, opts=None, log=print):
    """run a plan that has no refusals; returns the record. Writes into <out>.partial, renames at the end"""
    opts = dict(opts or {})
    if P.refusals:
        raise Refused("; ".join(P.refusals))
    out = os.path.abspath(out)
    t0 = time.time()
    kind, data = P.backend
    force = bool(opts.get("force") and kind == "27b")
    if os.path.isdir(out) and os.listdir(out) and not force:
        raise Refused(f"{out} is not empty: pick a new --out (--force: a 27B import replaces its own files there)")
    if os.path.exists(out) and not os.path.isdir(out):
        raise Refused(f"{out} is a file")
    part = _prepare_partial(out)
    extra = {}
    try:
        if kind == "27b":
            kv = opts.get("kv_from")
            brec = import_exact_27b(P.src, part, kv_from=kv, extras_from=opts.get("extras_from") or kv,
                                    tokenizer_from=opts.get("tokenizer_from", "auto"),
                                    verify=8 if opts.get("verify") is None else opts["verify"],
                                    source_id=opts.get("source_id"), dflash=opts.get("dflash"),
                                    copy_extras=not opts.get("no_extras"), force=True,
                                    mtp_packed=not opts.get("mtp_dequant"))
            bname = "qengine_import.json"
            extra["scale_rel_max"] = brec.get("scale_rel_max")
            P.borrowed["kv_scales"] = brec.get("kv_scales")
            P.borrowed["tokenizer"] = {f: os.path.basename(os.path.normpath(d)) for f, d in
                                       (brec.get("tokenizer_files") or {}).items()}
            P.borrowed["extras"] = brec.get("extras")
            P.borrowed["verified_bitexact"] = len(brec.get("verified") or [])
        elif kind == "flash":
            for argv, xenv in flash_steps(P, part, opts):
                log("backend: " + " ".join(f"{k}={v}" for k, v in xenv.items() if k != "QE_W8Q") +
                    (" " if xenv.keys() - {"QE_W8Q"} else "") + " ".join(argv))
                r = subprocess.run(argv, env=dict(os.environ, **xenv))
                if r.returncode != 0:
                    raise Failed(f"the Flash backend ({os.path.basename(argv[1])}) failed with exit code {r.returncode}")
            if data["side"]:
                P.borrowed["side_files"] = _copy_side(data["side"], part)
            bname = "convert_report.json"
            nv = 4 if opts.get("verify") is None else opts["verify"]
            extra["backend_checks"] = _report_checks(part, nv, log)
        else:
            base, man, D = data["base"], data["manifest"], data["D"]
            gstore = None
            if data.get("quality"):
                from . import quality
                try:
                    gstore, extra["quality"] = quality.run_steps(P, data, opts, log)
                except (OSError, RuntimeError, ValueError, KeyError) as ex:
                    raise Failed(f"quality mode: {ex} (the work directory {data['quality']['work']} keeps what was "
                                 "done; the next run resumes from it)") from None
            res, qstat, bad, surv = delta.write_delta(base, data["view"], part, man, D,
                                                      workers=opts.get("workers") or 8,
                                                      rebuild=bool(opts.get("rebuild")), log=log, gptq_store=gstore)
            if bad:
                raise Failed(f"{len(bad)} requantized units failed the read-back check (decoded with the spec "
                             f"decoders against the source, per unit and per group, bytes read back), e.g. "
                             f"{'; '.join(bad[:3])}")
            extra["requantized_check"] = qstat
            if surv:  # (review M6)
                ss = delta.survival_summary(surv)
                extra["edit_survival"] = ss
                for cls, c in ss["classes"].items():
                    log(f"edit survival, {cls}: {c['units']} units, proj mean {c['proj_mean']} (min {c['proj_min']}), "
                        f"|dW| / |W| {c['delta_rel_mean']}, RTN error / |dW| {c['noise_over_delta_mean']}")
                    if c["proj_mean"] < delta.WARN_PROJ or c["noise_over_delta_mean"] > delta.WARN_NOISE_OVER_DELTA:
                        w_ = (f"warning: {cls}: the requantized codes carry {c['proj_mean']:.2f} of the adapter's change "
                              f"on average, with an RTN error {c['noise_over_delta_mean']:.1f} x the change: the edit "
                              "may be rounded away in these units (check the quality report)")
                        P.notes.append(w_)
                        log(w_)
            P.borrowed["side_files"] = _copy_side(data["side"], part)
            if data.get("dflash"):
                how = delta.clone_tree(data["dflash"][1], os.path.join(part, "dflash2"))
                P.borrowed["drafter"] = {"dflash2": f"the base's ({data['dflash'][0]}), {how} into dflash2/",
                                         "sha256": delta.sha_file(os.path.join(part, "dflash2", "model.safetensors"))}
            _write_index(part, man)
            bname = None
            extra["files"] = res
            with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
                bcfg = json.load(f)
            bt = bcfg.get("text_config") if isinstance(bcfg.get("text_config"), dict) else bcfg
            for k, v in (data.get("carry") or {}).items():
                bt[k] = v
            if data.get("carry"):
                extra["config_carried_from_source"] = data["carry"]
            with open(os.path.join(part, "config.json"), "w", encoding="utf-8") as f:
                json.dump(bcfg, f, indent=1)
        rec = record(P, opts, backend_rec=bname, seconds=time.time() - t0)
        rec.update(extra)
        cp = os.path.join(part, "config.json")
        cfg = generated_config(_json(cp), rec)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2 if kind == "27b" else 1)  # each backend's own layout
        with open(os.path.join(part, "qengine_convert.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
    except (Refused, Failed) as ex:  # (a refusal while writing is a failure: the plan had passed; review N2)
        raise Failed(f"{ex}; the partial output stays in {part} for inspection (removed by the next run)") from None
    except Exception as ex:  # (review L4: writer errors, ENOSPC, a broken worker pool)
        raise Failed(f"{type(ex).__name__}: {ex}; the partial output stays in {part} for inspection (removed by the "
                     "next run)") from None
    _finish(part, out, OUT_FILES if force else None)
    q = data.get("quality") if kind == "delta" else None
    if q and not opts.get("keep_work") and os.path.isdir(q["work"]):  # (the rows: ~1.2 GB per layer; review M5: only
        from .quality import clean_work                                # the files this tool listed in its marker)
        left = clean_work(q["work"])
        if left:
            log(f"quality: {q['work']} kept: it holds files this run did not write ({', '.join(left[:3])})")
    return rec


def import_exact_27b(src, out, **kw):
    """the 27B exact import (tools/import_checkpoint.py and qengine-convert --target q27:*): one code path"""
    return import_27b(src, out, **kw)


def build_manifest(base, src, target, out_path, source_id=None, base_id=None, workers=16, log=print):
    """qengine-convert manifest: the base manifest of an official checkpoint (delta.build_manifest)"""
    if target not in TARGETS or "fast" not in TARGETS[target]["modes"]:
        raise Refused(f"target {target!r}: manifests are made for the fast-mode targets "
                      f"({', '.join(k for k, v in TARGETS.items() if 'fast' in v['modes'])})")
    want = TARGETS[target].get("experts")
    if want:  # the base must be a checkpoint of that target (its routed-expert format)
        for fn in delta.official_files(base):
            h, _, _ = read_header(os.path.join(base, fn))
            if fn.startswith("mtp"):  # (the MTP INT4 copy is INT4 in every Flash checkpoint)
                continue
            got = set(delta.file_tags(h).values()) or ({"int4"} if any(k.endswith(".mlp.experts.gate_up_proj.weight_packed")
                                                                       for k in h) else set())
            if got and got != {want}:
                raise Refused(f"{base}/{fn}: {'/'.join(sorted(got))} routed experts, target {target} has {want} experts")
    return delta.build_manifest(base, src, target, TARGETS[target]["family"], out_path, base_id=base_id,
                                source_id=source_id, workers=workers, log=log)


__all__ = ["TARGETS", "INPUT_PATHS", "Plan", "make_plan", "convert", "classify_mtp", "record", "Failed",
           "generated_config", "flash_argv", "flash_steps", "import_exact_27b", "family_of", "build_manifest"]
