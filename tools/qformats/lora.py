"""PEFT LoRA adapters merged into a BF16 source (qengine-convert --lora).

Read: adapter_config.json + adapter_model.safetensors (safetensors only: a pickled adapter_model.bin is refused, never
loaded). Merged: `W' = bf16(W + scale x B @ A)`, accumulated in fp64 and rounded once to bf16 (review N1: the r-term
fp64 sum, the scale product and `+ W` each round in fp64, 2^-53, far below the one bf16 rounding, 2^-8), for
* plain modules (nn.Linear `<module>.lora_A.weight` [r, in] / `.lora_B.weight` [out, r]), embeddings
  (`lora_embedding_A` [r, num] / `lora_embedding_B` [dim, r], delta transposed);
* fused experts targeted with `target_parameters` (PEFT ParamWrapper on a 3-D [E, out, in] parameter):
  `lora_A` [r x E, in], `lora_B` [out, r x E]; expert e takes A rows e r .. (e + 1) r and B columns j E + e
  (B is rank-major, PEFT's get_delta_weight reshapes it (out, r, E)). Nested wrappers (two parameters of one module)
  carry `.base_layer.` in the name; each pair is placed on the parameter whose [out, in] its shapes fit;
* per-expert nn.Linear experts (`mlp.experts.<e>.{gate,up,down}_proj`, older transformers; review L2): placed on
  expert e of the fused tensor (gate rows 0 .. I and up rows I .. 2I of gate_up_proj, down_proj whole).
Scale: lora_alpha / r, rsLoRA lora_alpha / sqrt(r); rank_pattern / alpha_pattern per module (PEFT's own rule: the
first pattern p for which `(.*\\.)?(p)$` matches the module name, for a parameter `<module>.<param>`).
Refused by name before anything is written: other peft_type (LoHa, LoKr, IA3, ...), DoRA (use_dora or
lora_magnitude_vector tensors), initialisations that change the base (PiSSA / OLoRA / CorDA / LoRA-GA / LoftQ: the
adapter is only right on its residual base; review H1), fan_in_fan_out (Conv1D models; review L1), a LoRA on the n-gram
table, lora_bias, the LoRA variants (QaLoRA, aLoRA, ... and any other non-empty `*_config`), modules_to_save /
trainable tokens / layer_replication (not merged by this version), tensors outside the config's targets, excluded by
exclude_modules or outside layers_to_transform, a layers_pattern other than `layers`, ranks that differ from the
config, shapes that do not fit the base tensor, non-finite adapter values, non-BF16 base tensors.
The merge itself runs in srcview.View, per unit, on demand, in row blocks.
"""
import hashlib
import json
import math
import os
import re

import numpy as np

from .sources import Refused
from .st import Source, to_f32

PREFIX = "base_model.model."
WEIGHTS = "adapter_model.safetensors"
PICKLES = ("adapter_model.bin", "adapter_model.pt", "adapter_model.pth")
REFUSE_TRUE = {"use_dora": "DoRA (use_dora: weight-decomposed LoRA)", "lora_bias": "lora_bias (trained bias terms)",
               "use_qalora": "QaLoRA", "use_bdlora": "BD-LoRA", "fan_in_fan_out":
               "fan_in_fan_out (a Conv1D model such as GPT-2; PEFT stores it false for nn.Linear, so a true value is "
               "another architecture or a hand-edited config)"}
REFUSE_SET = {"alora_invocation_tokens": "aLoRA (activated LoRA)", "velora_config": "VeLoRA", "kasa_config": "KaSA",
              "layer_replication": "layer_replication", "modules_to_save": "modules_to_save (full module copies)",
              "trainable_token_indices": "trainable_token_indices", "arrow_config": "Arrow routing",
              "megatron_config": "Megatron layers"}
# initialisations that leave the base weights as they are (review H1); every other value is refused
INIT_OK = (True, False, "gaussian", "eva", "orthogonal")
INIT_RESIDUAL = ("pissa", "olora", "corda", "lora_ga", "loftq")
# `*_config` keys that may be non-empty without changing the merge (EVA: an initialisation that keeps the base)
CONFIG_OK = ("eva_config",)
# `use_*` flags the merge applies (rsLoRA: the scale alpha / sqrt(r)); any other true one is refused (review L8 of R4)
USE_OK = ("use_rslora",)
CONVERT_HINT = ("convert it to a plain LoRA with PEFT first: load the trained adapter and call "
                "model.save_pretrained(dir, path_initial_model_for_weight_conversion=<the adapter as initialised, "
                "saved before training>); the converted adapter applies to the original base")
_PE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)$")


def pattern_key(keys, name):
    """PEFT's get_pattern_key: the first pattern p with re.match(rf'(.*\\.)?({p})$', name)"""
    for k in keys:
        if re.match(rf"(.*\.)?({k})$", name):
            return k
    return None


def _matches(spec, module):
    """PEFT's module matching: a string is a full regex match, a list matches the name or a dotted suffix"""
    if isinstance(spec, str):
        return re.fullmatch(spec, module) is not None
    return any(module == t or module.endswith("." + t) for t in (spec or []))


def _covered(cfg, module, param=None):
    """is the module (or <module>.<param>) one of the config's targets (PEFT's matching rules)"""
    if param is not None:
        key = f"{module}.{param}"
        return any(key == t or key.endswith("." + t) for t in (cfg.get("target_parameters") or []))
    tm = cfg.get("target_modules")
    if tm == "all-linear":
        return True
    return _matches(tm, module)


def _layer_of(name):
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _is_int(x):
    return type(x) is int  # (review N3: JSON true is not a rank)


def _is_num(x):
    return type(x) in (int, float) and math.isfinite(x)


def adapter_files(d):
    """(config dict, weights path); Refused for a missing / pickled / unreadable adapter"""
    cp = os.path.join(d, "adapter_config.json")
    if not os.path.isfile(cp):
        raise Refused(f"--lora {d}: no adapter_config.json (a PEFT adapter directory is expected)")
    wp = os.path.join(d, WEIGHTS)
    if not os.path.isfile(wp):
        pk = [f for f in PICKLES if os.path.exists(os.path.join(d, f))]
        if pk:
            raise Refused(f"--lora {d}: {pk[0]} is a pickle file: not loaded (it can run code); convert the adapter to "
                          f"{WEIGHTS} first")
        raise Refused(f"--lora {d}: no {WEIGHTS}")
    try:
        with open(cp, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as ex:
        raise Refused(f"--lora {d}: adapter_config.json unreadable ({ex})") from None
    if not isinstance(cfg, dict):
        raise Refused(f"--lora {d}: adapter_config.json is not a JSON object")
    return cfg, wp


def config_refusals(d, cfg):
    """refusals from the adapter config alone (type, variants, initialisation, ranks / alphas, unapplied fields)"""
    ref = []
    for k, what in REFUSE_TRUE.items():
        if cfg.get(k):
            ref.append(f"--lora {d}: {what}: refused (only plain LoRA, rsLoRA and per-module rank / alpha are merged)")
    for k, what in REFUSE_SET.items():
        if cfg.get(k) not in (None, [], {}, ""):
            ref.append(f"--lora {d}: {what} ({k}): not merged by this version, refused")
    # (review L8 of R4) any other true `use_*` flag is a variant this version does not know
    for k, v in sorted(cfg.items()):
        if k.startswith("use_") and k not in USE_OK and k not in REFUSE_TRUE and v:
            ref.append(f"--lora {d}: {k} is set: a LoRA variant this version does not know, refused")
    # (review H1) an initialisation that subtracts B0 A0 from the base: the adapter needs that residual base
    init = cfg.get("init_lora_weights", True)
    il = init.lower() if isinstance(init, str) else None
    if il is not None and il.startswith(INIT_RESIDUAL):
        ref.append(f"--lora {d}: init_lora_weights {init!r}: this initialisation changes the base weights (the adapter "
                   f"is only right on top of its residual base, not on the original BF16); {CONVERT_HINT}")
    elif not (init in INIT_OK or il in INIT_OK):
        ref.append(f"--lora {d}: init_lora_weights {init!r}: not an initialisation this version knows to keep the base "
                   f"(known: true, false, gaussian, eva, orthogonal); if it changes the base, {CONVERT_HINT}")
    for k in ("loftq_config", "corda_config", "lora_ga_config"):
        if cfg.get(k) not in (None, [], {}, ""):
            ref.append(f"--lora {d}: {k} is set: a residual-base initialisation (LoftQ / CorDA / LoRA-GA); "
                       f"{CONVERT_HINT}")
    for k, v in sorted(cfg.items()):
        if k.endswith("_config") and k not in REFUSE_SET and k not in CONFIG_OK and \
                k not in ("loftq_config", "corda_config", "lora_ga_config") and v not in (None, [], {}, ""):
            ref.append(f"--lora {d}: {k} is set: a LoRA variant this version does not know, refused")
    # (review L2) fields the merge applies only in their plain form
    lp = cfg.get("layers_pattern")
    if lp not in (None, "", [], "layers", ["layers"]):
        ref.append(f"--lora {d}: layers_pattern {lp!r}: only the 'layers' container is understood (refused rather than "
                   "matching layers_to_transform against other names)")
    # (review N3) rank and alpha validated before any shape check uses them
    r0, a0 = cfg.get("r"), cfg.get("lora_alpha")
    if not (_is_int(r0) and r0 > 0):
        ref.append(f"--lora {d}: r {r0!r}: a positive integer rank expected")
    if not _is_num(a0):
        ref.append(f"--lora {d}: lora_alpha {a0!r}: a number expected")
    for pk, want in (("rank_pattern", "rank"), ("alpha_pattern", "alpha")):
        p = cfg.get(pk)
        if p in (None, {}):
            continue
        if not isinstance(p, dict):
            ref.append(f"--lora {d}: {pk} is not an object")
            continue
        for k, v in p.items():
            if not ((_is_int(v) and v > 0) if want == "rank" else _is_num(v)):
                ref.append(f"--lora {d}: {pk}[{k!r}] {v!r}: a {'positive integer rank' if want == 'rank' else 'number'} "
                           "expected")
    ltt = cfg.get("layers_to_transform")
    if ltt is not None and not (_is_int(ltt) or (isinstance(ltt, list) and all(_is_int(x) for x in ltt))):
        ref.append(f"--lora {d}: layers_to_transform {ltt!r}: an integer or a list of integers expected")
    elif ltt not in (None, []) and isinstance(cfg.get("target_modules"), str):
        ref.append(f"--lora {d}: layers_to_transform with a regex target_modules: PEFT refuses this combination, so the "
                   "config was not written by PEFT; refused")
    return ref


def _finite(A, n):
    """every value of adapter tensor n finite (read in row chunks)"""
    a = np.frombuffer(A.raw(n), dtype={"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[A.dtype(n)])
    for o in range(0, a.size, 1 << 24):
        if not np.isfinite(to_f32(a[o:o + (1 << 24)], A.dtype(n))).all():
            return False
    return True


def plan_adapter(d, V):
    """check the adapter in d against the source view V (official names) -> (plan dict for View, info, refusals).
    plan = {"file", "merges": {tensor: {"kind": linear | embedding | fused | experts, "parts": [part, ...]}}};
    part = {A, B, r, alpha, scale, key, mode, E?, e?, rows?}"""
    try:
        cfg, wp = adapter_files(d)
    except Refused as ex:
        return None, None, [str(ex)]
    pt = str(cfg.get("peft_type") or "")
    if pt.upper() != "LORA":
        return None, None, [f"--lora {d}: peft_type {pt!r}: only LoRA adapters are merged (LoHa / LoKr / IA3 / prefix "
                            "tuning and the other PEFT types are refused)"]
    ref = config_refusals(d, cfg)
    if ref:
        return None, None, ref
    try:
        A = Source(wp)
    except (OSError, ValueError) as ex:
        return None, None, [f"--lora {d}: {WEIGHTS}: {ex}"]
    r0, a0 = cfg["r"], cfg["lora_alpha"]
    rs = bool(cfg.get("use_rslora"))
    rp, ap = dict(cfg.get("rank_pattern") or {}), dict(cfg.get("alpha_pattern") or {})
    ltt = cfg.get("layers_to_transform")
    if isinstance(ltt, int):
        ltt = [ltt]
    exm = cfg.get("exclude_modules")
    pairs = {}  # adapter module path (with .base_layer) -> {"A", "B", "emb"}
    for k in sorted(A.where):
        n = k[len(PREFIX):] if k.startswith(PREFIX) else k
        m = re.match(r"^(.*)\.(lora_A|lora_B)\.weight$", n) or re.match(r"^(.*)\.(lora_embedding_A|lora_embedding_B)$", n)
        if not m:
            if "lora_magnitude_vector" in n:
                ref.append(f"{k}: a DoRA magnitude vector: DoRA adapters are refused")
            else:
                ref.append(f"{k}: not a LoRA A / B tensor (refused: the merge would drop it)")
            continue
        mod, which = m.group(1), m.group(2)
        p = pairs.setdefault(mod, {})
        p["emb" if "embedding" in which else "lin"] = True
        p["A" if which.endswith("A") else "B"] = k
        if A.dtype(k) not in ("F32", "BF16", "F16"):
            ref.append(f"{k}: {A.dtype(k)}: LoRA tensors in F32 / BF16 / F16 are read")
        elif not _finite(A, k):
            ref.append(f"{k}: NaN / Inf in the adapter (a diverged training): refused")

    def rank_alpha(key):
        pr, pa = pattern_key(rp, key), pattern_key(ap, key)
        return (rp[pr] if pr is not None else r0), (ap[pa] if pa is not None else a0)

    merges, info = {}, {"modules": 0, "fused_params": 0, "embeddings": 0, "expert_modules": 0, "ranks": set()}
    for mod, p in sorted(pairs.items()):
        if "A" not in p or "B" not in p:
            ref.append(f"{mod}: only {'lora_A' if 'A' in p else 'lora_B'} in the adapter (A and B are needed)")
            continue
        if "ngram_embedding" in mod or ".ple_embedding." in mod:
            ref.append(f"{mod}: a LoRA on the n-gram table (PLE embedding): refused by name (the table is stored as "
                       "INT8 rows the engine indexes; merge it into the BF16 shards with your trainer instead)")
            continue
        canon = mod.replace(".base_layer", "")
        tgt = canon
        if tgt not in V and tgt + ".weight" not in V and tgt.startswith("model.") and not tgt.startswith(
                ("model.language_model.", "model.visual.")):
            tgt = "model.language_model." + tgt[len("model."):]  # (a text-only adapter on the multimodal names)
        ash, bsh = A.shape(p["A"]), A.shape(p["B"])
        if len(ash) != 2 or len(bsh) != 2:
            ref.append(f"{mod}: lora_A {list(ash)} / lora_B {list(bsh)}: 2-D tensors expected")
            continue
        L = _layer_of(canon)
        if ltt is not None and L is not None and L not in ltt:
            ref.append(f"{mod}: layer {L} is outside the config's layers_to_transform {ltt}")
            continue
        if exm and _matches(exm, canon):
            ref.append(f"{mod}: excluded by the config's exclude_modules {exm!r} yet in the adapter (refused: the adapter "
                       "and its config disagree)")
            continue
        pe = _PE.match(tgt)
        if tgt + ".weight" in V and len(V.shape(tgt + ".weight")) == 2:
            name = tgt + ".weight"
            # (review L2) a 2-D parameter targeted with target_parameters (ParamWrapper, one "expert") merges as Linear
            by_param = not _covered(cfg, canon) and _covered(cfg, canon, "weight")
            if not (_covered(cfg, canon) or by_param):
                ref.append(f"{mod}: not one of the config's target_modules (refused: the adapter and its config "
                           "disagree)")
                continue
            r, al = rank_alpha(canon + ".weight" if by_param else canon)
            out_, in_ = V.shape(name)
            if p.get("emb"):
                kind = "embedding"
                ok = ash == (r, out_) and bsh == (in_, r)
                want = f"lora_embedding_A [{r}, {out_}] / lora_embedding_B [{in_}, {r}]"
            else:
                kind = "linear"
                ok = ash == (r, in_) and bsh == (out_, r)
                want = f"lora_A [{r}, {in_}] / lora_B [{out_}, {r}]"
            part = {"mode": kind, "A": p["A"], "B": p["B"], "r": int(r), "alpha": al, "key": canon}
        elif pe and not p.get("emb") and (pe.group(1) + (".down_proj" if pe.group(3) == "down_proj" else ".gate_up_proj")) in V:
            # (review L2) a per-expert nn.Linear LoRA placed on expert e of the fused tensor
            kind = "experts"
            name = pe.group(1) + (".down_proj" if pe.group(3) == "down_proj" else ".gate_up_proj")
            if len(V.shape(name)) != 3:
                ref.append(f"{mod}: {name} is not a stacked [E, out, in] tensor")
                continue
            if not _covered(cfg, canon):
                ref.append(f"{mod}: not one of the config's target_modules (refused: the adapter and its config "
                           "disagree)")
                continue
            E, out2, in_ = V.shape(name)
            e = int(pe.group(2))
            if e >= E:
                ref.append(f"{mod}: expert {e}, the base has {E}")
                continue
            rows = [0, out2] if pe.group(3) == "down_proj" else ([0, out2 // 2] if pe.group(3) == "gate_proj"
                                                                 else [out2 // 2, out2])
            r, al = rank_alpha(canon)
            ok = ash == (r, in_) and bsh == (rows[1] - rows[0], r)
            want = f"lora_A [{r}, {in_}] / lora_B [{rows[1] - rows[0]}, {r}]"
            part = {"mode": "expert", "A": p["A"], "B": p["B"], "r": int(r), "alpha": al, "key": canon, "e": e,
                    "rows": rows}
        else:
            # a fused-expert parameter (target_parameters): the 3-D tensors of the module whose [out, in] fit
            cands = [n for n in V.where if n.rsplit(".", 1)[0] == tgt and len(V.shape(n)) == 3]
            fits = []
            for n in cands:
                E, out_, in_ = V.shape(n)
                if ash[1] == in_ and bsh[0] == out_ and ash[0] == bsh[1] and ash[0] % E == 0:
                    fits.append(n)
            if not cands:
                ref.append(f"{mod}: no tensor of the base checkpoint has this name (another architecture, or names the "
                           "family adapter does not map)")
                continue
            if len(fits) != 1:
                ref.append(f"{mod}: lora_A {list(ash)} / lora_B {list(bsh)} fit {len(fits)} of the module's parameters "
                           f"{[c.rsplit('.', 1)[1] + str(list(V.shape(c))) for c in cands]} (one expected; an [E, in, "
                           "out] expert layout is not merged)")
                continue
            name = fits[0]
            par = name.rsplit(".", 1)[1]
            if not _covered(cfg, canon, par):
                ref.append(f"{mod} ({par}): not one of the config's target_parameters (refused: the adapter and its "
                           "config disagree)")
                continue
            key = f"{canon}.{par}"
            E = V.shape(name)[0]
            r, al = rank_alpha(key)
            kind = "fused"
            ok, want = ash[0] == r * E, f"lora_A with rank {r} x {E} experts = {r * E} rows"
            part = {"mode": "fused", "A": p["A"], "B": p["B"], "r": int(r), "E": int(E), "alpha": al, "key": key}
        if not ok:
            ref.append(f"{mod}: lora_A {list(ash)} / lora_B {list(bsh)} do not fit {name} {list(V.shape(name))} "
                       f"at rank {r} ({want} expected; a rank other than the config's, or another model)")
            continue
        if V.dtype(name) != "BF16":
            ref.append(f"{name}: {V.dtype(name)} in the source: the merge needs the BF16 base tensor")
            continue
        part["scale"] = float(al) / (math.sqrt(r) if rs else r)
        ent = merges.get(name)
        if ent is not None and not (kind == "experts" and ent["kind"] == "experts"):
            ref.append(f"{name}: two adapter pairs target it ({ent['parts'][0]['A']} and {p['A']})")
            continue
        if ent is not None and any(q["e"] == part["e"] and q["rows"] == part["rows"] for q in ent["parts"]):
            ref.append(f"{name}: two adapter pairs target expert {part['e']} rows {part['rows']}")
            continue
        merges.setdefault(name, {"kind": kind, "parts": []})["parts"].append(part)
        info["ranks"].add(int(r))
        info[{"fused": "fused_params", "embedding": "embeddings", "experts": "expert_modules"}.get(kind, "modules")] += 1
    A.close()
    if not merges and not ref:
        ref.append(f"--lora {d}: the adapter holds no LoRA tensors")
    info["ranks"] = sorted(info["ranks"])
    with open(os.path.join(d, "adapter_config.json"), "rb") as f:
        csha = hashlib.sha256(f.read()).hexdigest()
    info.update({"r": r0, "lora_alpha": a0, "use_rslora": rs, "rank_pattern": rp, "alpha_pattern": ap,
                 "init_lora_weights": cfg.get("init_lora_weights", True), "tensors": len(merges),
                 "base_model_name_or_path": cfg.get("base_model_name_or_path"),
                 "peft_version": cfg.get("peft_version"), "config_sha256": csha})
    return {"file": wp, "merges": merges}, info, ref


def same_base_id(a, b):
    """(review L9) do two model ids name the same model (the repo name, case and a local path's directory ignored)"""
    if not a or not b:
        return True
    norm = lambda s: os.path.basename(str(s).rstrip("/").split("@", 1)[0]).lower()  # noqa: E731
    return norm(a) == norm(b)


__all__ = ["plan_adapter", "adapter_files", "pattern_key", "config_refusals", "same_base_id", "INIT_OK"]
