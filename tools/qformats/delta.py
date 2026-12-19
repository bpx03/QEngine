"""Base manifests and delta reuse (qengine-convert fast mode).

A base manifest (`qengine_manifest.json`) describes one official checkpoint against the BF16 checkpoint it was built
from: for every tensor of every output file, the source tensors ("units") it was made from with their sha256, the kind
of step (passthrough, quantized, split, n-gram rows, format tag) and the official method. A unit is a whole source
tensor or, for stacked routed experts, one expert's slice, so a fine-tune that changed a few experts reuses the
official codes of all the others.

Converting a BF16 fine-tune with --base (the official checkpoint) and its manifest:
* the base is checked first: its config's checkpoint id against the manifest's, the size, header and sha256 of every
  file the output takes bytes from (`--trust-base` skips the sha256);
* a unit whose bytes hash equal to the manifest's keeps the official bytes (reused-official);
* a changed unit of a passthrough tensor takes the fine-tune's bytes (passthrough, lossless);
* a changed unit of a quantized tensor is quantized again with the fast writer of the base's own format (rtn.py:
  INT4 / kf / NF4 / INT6 / n-gram INT8 rows); after writing, every such unit is read back from the output file,
  decoded with the spec decoders and held against the fine-tune's values (finite, relative error within a bound per
  format); the errors go into the record;
* a changed unit with a NaN / Inf is refused at plan time (by name);
* a unit the fine-tune does not ship (MTP layer, vision tower) keeps the official bytes and is listed as borrowed; a
  unit only partly present is refused by name.
Every output file keeps the official file's header byte for byte (same names, dtypes, shapes, order and metadata), so
the speed is the official speed by construction; converting the base BF16 itself reproduces the official files byte
for byte (the R2 self-test). Outputs are written to <file>.part and renamed.

The source is read through srcview.View (official names: text-only prefix, per-expert experts fused, a LoRA merged
per unit).
"""
import concurrent.futures as cf
import hashlib
import json
import multiprocessing
import os
import shutil
import struct
import sys
import time

import numpy as np

from . import rtn, spec
from .sources import Refused
from .srcview import View, nonfinite, spec_dir, unit_bytes, unit_f32
from .st import ASSET_DIR, NP, FormatError, Source, read_header, tensor_files

MANIFEST_VERSION = 1
QSUF = (".weight_packed", ".weight_scale", ".weight_hi")
TAGS = {"kf_levels": "kf", "nf4_levels": "nf4"}
# side files of an official Flash-family checkpoint: copied from the base (borrowed) or taken from the fine-tune.
# TOKENIZER files are one group taken from one origin (review M4); SIDE_SRC files are taken one by one
SIDE_BASE = ("token_rank.bin", "expert_prior.bin", "cold_experts.json")
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
             "special_tokens_map.json", "added_tokens.json")
SIDE_SRC = ("generation_config.json", "preprocessor_config.json", "processor_config.json",
            "video_preprocessor_config.json")
# relative Frobenius error bounds of a requantized unit, per format (review M3); RTN on BF16 weights lands at
# INT4 / kf / NF4 ~0.09-0.12, INT6 ~0.02, n-gram rows ~0.01
BOUND = {"int4": 0.2, "kf": 0.2, "nf4": 0.2, "int6": 0.05, "ngram": 0.05}
DFLASH_SIBLING = "Qwen4-35B-A3B-DFlash2"


def sha_bytes(b):
    h = hashlib.sha256()
    mv = memoryview(b)
    for o in range(0, len(mv), 1 << 26):
        h.update(mv[o:o + (1 << 26)])
    return h.hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def header_bytes(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return struct.pack("<Q", n) + f.read(n)


def _json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def dflash_of(base):
    """the DFlash2 drafter the engine would pick for a model in `base` (src/models/qfn/load_weights.cuh: <dir>/dflash2/
    model.safetensors, else the sibling Qwen4-35B-A3B-DFlash2/model.safetensors) -> (where, directory) or None"""
    d = os.path.join(base, "dflash2")
    if os.path.isfile(os.path.join(d, "model.safetensors")):
        return "dflash2/", d
    s = os.path.join(os.path.dirname(os.path.abspath(base)), DFLASH_SIBLING)
    if os.path.isfile(os.path.join(s, "model.safetensors")):
        return f"../{DFLASH_SIBLING} (sibling)", s
    return None


# ---------------------------------------------------------------- rules: output tensor -> source units
def _cls(name):
    """the tensor class of an output name (record / plan rows)"""
    if name.startswith("mtp."):
        return "MTP layer"
    if name.startswith("model.visual."):
        return "vision tower"
    if ".ngram_q8." in name or ".ngram_embedding." in name:
        return "n-gram table"
    if ".mlp.experts." in name:
        return "routed experts"
    if ".mlp.shared_expert." in name:
        return "shared expert"
    if ".ple.key_proj." in name or ".ple.value_proj." in name:
        return "PLE key / value proj"
    if ".linear_attn.in_proj_qkv." in name or ".linear_attn.in_proj_z." in name or ".linear_attn.out_proj." in name:
        return "GDN in_proj_qkv / in_proj_z / out_proj"
    if ".self_attn." in name and "_proj." in name and ".indexer." not in name:
        return "QSA attention q / k / v / o"
    return "other tensors (norms, gates, router, hyper-connections, embeddings, head)"


def rule_for(name, dtype, shape, S, tags, store):
    """the source units of one output tensor of a Flash-family checkpoint (S: the BF16 source view) ->
    {"kind", "units": [[[src, e or None], ...], ...] (one inner list per unit), ...}; None = no rule; a string = the
    reason the rule cannot be made. tags: {layer prefix: 'kf' / 'nf4'} over the whole trunk store; store: {name:
    dtype} of the store the tensor is in (its siblings: scale, high bits; review L1 / L2)"""
    if name in S:
        if S.dtype(name) == dtype and S.shape(name) == tuple(shape):
            return {"kind": "pass", "units": [[[name, None]]]}
        return None
    tail = name.rsplit(".", 1)[-1]
    if tail in TAGS:
        return {"kind": "tag", "fmt": TAGS[tail], "units": []}
    if ".ngram_q8.shard_" in name:
        s = name.replace(".ngram_q8.shard_", ".ngram_embedding.shard_") + ".weight"
        return {"kind": "ngram", "units": [[[s, None]]]} if s in S else None
    if name.startswith("mtp.layers.0.mlp.experts.") and name.endswith("_proj.weight"):  # per-expert BF16 from fused
        parts = name.split(".")
        e, nm = int(parts[5]), parts[6]
        pre = "mtp.layers.0.mlp.experts."
        if nm in ("gate_proj", "up_proj") and pre + "gate_up_proj" in S:
            n = shape[0]
            r0 = 0 if nm == "gate_proj" else n
            return {"kind": "split", "units": [[[pre + "gate_up_proj", e]]], "rows": [r0, r0 + n]}
        if nm == "down_proj" and pre + "down_proj" in S:
            return {"kind": "split", "units": [[[pre + "down_proj", e]]], "rows": None}
        return None
    suf = next((s for s in QSUF if name.endswith(s)), None)
    if suf is None:
        return None
    b = name[:-len(suf)]
    if b + ".weight_packed" not in store or b + ".weight_scale" not in store:
        return f"{b}: weight_packed / weight_scale not both in the same store (a quantized tensor needs its sibling)"
    sdt = store[b + ".weight_scale"]
    hi = b + ".weight_hi" in store
    if b.endswith(".mlp.experts.gate_up_proj") or b.endswith(".mlp.experts.down_proj"):
        lay = b.rsplit(".mlp.", 1)[0]
        fmt = "int6" if hi else tags.get(lay, "int4")
        if hi and lay in tags:
            return f"{b}: INT6 high bits and an {tags[lay]} tag on one layer"
        if b not in S:
            return None
        E = shape[0]
        return {"kind": "q", "fmt": fmt, "sdt": sdt, "stacked": True, "units": [[[b, e]] for e in range(E)]}
    if b.endswith(".mlp.shared_expert.gate_up_proj"):
        pe = b.rsplit(".", 1)[0] + "."
        us = [[pe + "gate_proj.weight", None], [pe + "up_proj.weight", None]]
    else:
        us = [[b + ".weight", None]]
    if not all(u[0] in S for u in us):
        return None
    return {"kind": "q", "fmt": "int6" if hi else "int4", "sdt": sdt, "stacked": False, "units": [us]}


def file_tags(h):
    """layer prefix -> expert format of a header (tag tensors / weight_hi)"""
    out = {}
    for k in h:
        tail = k.rsplit(".", 1)[-1]
        if tail in TAGS:
            out[k.rsplit(".mlp.", 1)[0]] = TAGS[tail]
        elif k.endswith(".mlp.experts.gate_up_proj.weight_hi"):
            out[k.rsplit(".mlp.", 1)[0]] = "int6"
    return out


def official_files(base):
    """the tensor files of an official Flash-family checkpoint (links resolved by the reader); converter assets
    (qengine_*.safetensors, e.g. a Hessian file placed in the root by hand) are not checkpoint files"""
    return tensor_files(base)


MANIFEST_FILE = "qengine_manifest.json"


def default_manifest(base):
    """the base manifest of an official checkpoint: BASE/qengine-assets/qengine_manifest.json (the published layout),
    else BASE/qengine_manifest.json (a manifest built locally next to the checkpoint)"""
    for p in (os.path.join(base, ASSET_DIR, MANIFEST_FILE), os.path.join(base, MANIFEST_FILE)):
        if os.path.isfile(p):
            return p
    return os.path.join(base, ASSET_DIR, MANIFEST_FILE)


# ---------------------------------------------------------------- unit hashing
def unit_key(item):
    return item[0] if item[1] is None else f"{item[0]}#{item[1]}"


def _pmap(fn, jobs, workers):
    with cf.ThreadPoolExecutor(max(1, workers)) as ex:
        yield from ex.map(fn, jobs)


def hash_units(S, items, workers=16, log=None, merged=True):
    """sha256 of every distinct (tensor, expert) item: {key: hex}. Stacked tensors are hashed per expert slice.
    merged False: a View's source bytes without its adapter"""
    jobs = sorted(set((it[0], it[1]) for it in items), key=lambda j: (j[0], -1 if j[1] is None else j[1]))
    out = {}
    t0 = time.time()
    for i, (k, h) in enumerate(_pmap(lambda j: (unit_key(j), sha_bytes(unit_bytes(S, j[0], j[1], merged))), jobs,
                                     workers)):
        out[k] = h
        if log and i % 5000 == 4999:
            log(f"  hashed {i + 1} of {len(jobs)} units ({time.time() - t0:.0f} s)")
    return out


# ---------------------------------------------------------------- manifest
OFFICIAL_METHOD = {  # per target: how the official checkpoint made each class (written into the manifest)
    "qwen4:a-kf": {"routed experts": "gptq-kf (calibrated)", "MTP layer": "BF16 split per expert + rtn-int4 copy",
                   "n-gram table": "int8 rows (convert_ngram_int8)"},
    "qwen4:a": {"routed experts": "gptq-int4 (calibrated)", "shared expert": "gptq-int4 (calibrated)",
                "PLE key / value proj": "gptq-int4 (calibrated)", "MTP layer": "BF16 split per expert + rtn-int4 copy",
                "n-gram table": "int8 rows (convert_ngram_int8)"},
    "qwen4:a-int6": {"routed experts": "gptq-int6 (calibrated)", "MTP layer": "BF16 split per expert + rtn-int4 copy",
                     "n-gram table": "int8 rows (convert_ngram_int8)"},
    "qwen4:a-nf4": {"routed experts": "gptq-nf4 (calibrated)", "MTP layer": "BF16 split per expert + rtn-int4 copy",
                    "n-gram table": "int8 rows (convert_ngram_int8)"},
    "qwen4:b": {"routed experts": "gptq-int4 (calibrated)", "shared expert": "gptq-int4 (calibrated)",
                "PLE key / value proj": "gptq-int4 (calibrated)", "GDN in_proj_qkv / in_proj_z / out_proj":
                "gptq-int4 (calibrated)", "QSA attention q / k / v / o": "gptq-int4 (calibrated)",
                "MTP layer": "BF16 split per expert + rtn-int4 copy", "n-gram table": "int8 rows (convert_ngram_int8)"},
}


def _split_bytes(S, r, us):
    """the source bytes of a split (per-expert BF16 from a fused tensor) unit"""
    u = us[0]
    a = np.frombuffer(unit_bytes(S, u[0], u[1]), dtype=np.uint16).reshape(S.shape(u[0])[1:])
    if r.get("rows"):
        a = a[r["rows"][0]:r["rows"][1]]
    return memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B")


def build_manifest(base, src, target, family, out_path, base_id=None, source_id=None, workers=16, log=print):
    """write the manifest of the official checkpoint `base` built from the BF16 checkpoint `src`. Every passthrough
    and split tensor is checked byte for byte against the source; a tensor no rule places is refused by name"""
    base, src = os.path.abspath(base), os.path.abspath(src)
    S = View(src)
    files, items, bad = {}, [], []
    heads = {fn: read_header(os.path.join(base, fn)) for fn in official_files(base)}
    stores = {"mtp": {}, "trunk": {}}  # (the engine's two stores: the MTP pair, every other file)
    tags = {}
    for fn, (h, _, _) in heads.items():
        st_ = stores["mtp" if fn.startswith("mtp") else "trunk"]
        st_.update({k: v["dtype"] for k, v in h.items()})
        if not fn.startswith("mtp"):
            for k, f in file_tags(h).items():
                if f in ("kf", "nf4"):
                    tags[k] = f
    for fn, (h, meta, hb) in heads.items():
        p = os.path.join(base, fn)
        store = stores["mtp" if fn.startswith("mtp") else "trunk"]
        tens = {}
        for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            r = rule_for(k, v["dtype"], v["shape"], S, tags, store)
            if r is None or isinstance(r, str):
                bad.append(f"{fn}: {k} ({v['dtype']} {v['shape']}): {r or 'no source tensor / rule'}")
                continue
            r["class"] = _cls(k)
            r["official"] = OFFICIAL_METHOD.get(target, {}).get(r["class"], {"pass": "passthrough", "split": "BF16 split",
                                                                             "tag": "format tag"}.get(r["kind"], "official"))
            tens[k] = r
            for us in r["units"]:
                items.extend(tuple(u) for u in us)
        files[fn] = {"size": os.path.getsize(p), "header_sha256": hashlib.sha256(header_bytes(p)).hexdigest(),
                     "tensors": tens}
    if bad:
        S.close()
        raise Refused(f"{len(bad)} tensors of {base} have no rule against {src}, e.g. " + "; ".join(bad[:4]))
    log(f"manifest: {len(files)} files, {sum(len(f['tensors']) for f in files.values())} tensors, "
        f"{len(set(items))} source units; hashing the source")
    hashes = hash_units(S, set(items), workers, log)
    # passthrough / split tensors must be the source bytes (review L3); whole-file sha256 of the official files
    log("manifest: checking passthrough tensors and hashing the official files")
    for fn, f in files.items():
        O = Source(os.path.join(base, fn))  # (one file at a time: the two MTP files share names)
        for k, r in f["tensors"].items():
            if r["kind"] == "pass" and sha_bytes(O.raw(k)) != hashes[r["units"][0][0][0]]:
                bad.append(f"{fn}: {k}: differs from the source tensor of the same name (not a passthrough)")
            if r["kind"] == "split" and bytes(_split_bytes(S, r, r["units"][0])) != bytes(O.raw(k)):
                bad.append(f"{fn}: {k}: differs from its slice of {r['units'][0][0][0]} (rows {r.get('rows')})")
            if r["kind"] == "tag" and not np.array_equal(O.get(k).view(np.uint16),
                                                         spec.kf_tag() if r["fmt"] == "kf" else spec.nf4_tag()):
                bad.append(f"{fn}: {k}: tag table differs from the spec")
        O.close()
    if bad:
        S.close()
        raise Refused("; ".join(bad[:6]))
    for fn, hx in zip(files, _pmap(lambda fn: sha_file(os.path.join(base, fn)), list(files), min(workers, 8))):
        files[fn]["sha256"] = hx
    side = {}
    for fn in SIDE_BASE + TOKENIZER + SIDE_SRC + ("config.json",):  # (review M1: every file a conversion may copy)
        p = os.path.join(base, fn)
        if os.path.isfile(p):
            side[fn] = {"sha256": sha_file(p), "size": os.path.getsize(p)}
    dfl = dflash_of(base)
    src_info = {}
    for it in set(items):
        src_info[it[0]] = [S.dtype(it[0]), list(S.shape(it[0]))]
    cfg = _json(os.path.join(base, "config.json"))
    man = {
        "manifest_version": MANIFEST_VERSION, "format_version": spec.FORMAT_VERSION,
        "tool": "qengine-convert manifest (tools/qformats/delta.py)", "target": target, "family": family,
        # (review L3 of R6) a published manifest names the official repo (assets pass it), never a local directory
        "base": {"id": base_id or cfg.get("qengine_checkpoint") or os.path.basename(base),
                 "dir_name": base_id.split("/")[-1].split("@")[0] if base_id else os.path.basename(base),
                 "config_id": cfg.get("qengine_checkpoint")},
        "source": {"id": source_id or os.path.basename(src),
                   "index_sha256": sha_file(os.path.join(src, "model.safetensors.index.json"))
                   if os.path.exists(os.path.join(src, "model.safetensors.index.json")) else None},
        "src_info": dict(sorted(src_info.items())), "units": dict(sorted(hashes.items())), "files": files,
        "side_files": side,
        "dflash2": ({"where": dfl[0], "sha256": sha_file(os.path.join(dfl[1], "model.safetensors")),
                     "size": os.path.getsize(os.path.join(dfl[1], "model.safetensors"))} if dfl else None),
    }
    S.close()
    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, separators=(",", ":"))
    os.replace(tmp, out_path)
    log(f"manifest: {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    return man


# (review N2 of R4) Windows device names incl. CONIN$ / CONOUT$ / CLOCK$ and the superscript-digit COM / LPT ports
WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", "clock$"} | \
    {f"{p}{i}" for p in ("com", "lpt") for i in list(range(1, 10)) + ["\u00b9", "\u00b2", "\u00b3"]}
WIN_BAD_CHARS = set('<>"|?*') | {chr(i) for i in range(32)}


def _safe_name(fn):
    """a plain file name in one directory on every OS: no separators, no drive, no Windows device name, none of the
    characters Windows refuses (review N5 of R3, N2 of R4)"""
    return isinstance(fn, str) and fn not in ("", ".", "..") and fn == os.path.basename(fn) and "/" not in fn \
        and "\\" not in fn and ":" not in fn and not (set(fn) & WIN_BAD_CHARS) \
        and fn.split(".", 1)[0].strip().lower() not in WIN_DEVICES and not fn.endswith((" ", "."))


def load_manifest(p):
    try:
        m = _json(p)
    except (OSError, ValueError) as ex:
        raise Refused(f"manifest {p}: unreadable ({ex})") from None
    if not isinstance(m, dict) or m.get("manifest_version") != MANIFEST_VERSION or not isinstance(m.get("files"), dict) \
            or not isinstance(m.get("units"), dict):
        raise Refused(f"manifest {p}: not a qengine-convert manifest of version {MANIFEST_VERSION}")
    if m.get("format_version") != spec.FORMAT_VERSION:  # (review N4)
        raise Refused(f"manifest {p}: format_version {m.get('format_version')}, this tool writes {spec.FORMAT_VERSION}")
    # (review M6) file names are used as paths under --base and the output: plain *.safetensors names only
    bad = [fn for fn in m["files"] if not (_safe_name(fn) and fn.endswith(".safetensors"))]
    bad += [fn for fn in (m.get("side_files") or {}) if not _safe_name(fn)]
    if bad:
        raise Refused(f"manifest {p}: file names that are not plain names in one directory: {bad[:3]}")
    low = {}
    for fn in list(m["files"]) + list(m.get("side_files") or {}):  # (review N2 of R4: case-insensitive file systems)
        low.setdefault(fn.lower(), set()).add(fn)
    clash = sorted(sorted(v) for v in low.values() if len(v) > 1)
    if clash:
        raise Refused(f"manifest {p}: file names that differ only in case (one file on Windows / macOS): {clash[:3]}")
    return m


def accepted_sha(f):
    """the whole-file sha256 values a manifest entry accepts: `sha256` (the file the manifest was built from) plus
    `sha256_accepted` (the same file in other published revisions of the checkpoint repo: same size and header, other
    bytes; added by accept_revision). An empty list = the manifest has no hash for it"""
    out = [f["sha256"]] if f.get("sha256") else []
    return out + [h for h in f.get("sha256_accepted") or [] if isinstance(h, str) and h not in out]


def accept_revision(man_path, base, out_path, label=None, workers=8, log=print):
    """(maintainers) add another published revision of the official checkpoint to a manifest: `base` is that revision
    downloaded whole. Every tensor file of the manifest must be there with the manifest's size and header (the tensor
    names, dtypes, shapes and order are the same, so the units, the index and the delta plan stay valid); a file whose
    bytes differ gets its sha256 added to `sha256_accepted`, as does a side file of the manifest the revision changed.
    A reused-official unit takes the base's bytes, so a conversion against either revision carries that revision's
    official bytes. Returns {file: added sha256}"""
    man = load_manifest(man_path)
    base = os.path.abspath(base)
    bad = []
    for fn, f in man["files"].items():
        p = os.path.join(base, fn)
        if not os.path.isfile(p):
            bad.append(f"{fn} missing")
        elif os.path.getsize(p) != f["size"] or hashlib.sha256(header_bytes(p)).hexdigest() != f["header_sha256"]:
            bad.append(f"{fn}: size / header differ from the manifest's (another layout: build a new manifest)")
    if bad:
        raise Refused(f"--base {base}: not a revision of the manifest's checkpoint: " + "; ".join(bad[:4]))
    side = man.get("side_files") or {}
    jobs = [("files", fn, os.path.join(base, fn)) for fn in man["files"]]
    jobs += [("side_files", fn, os.path.join(base, fn)) for fn in side if os.path.isfile(os.path.join(base, fn))]
    added = {}
    for (where, fn, _), got in zip(jobs, _pmap(lambda j: sha_file(j[2]), jobs, workers)):
        f = man[where][fn]
        if got not in accepted_sha(f):
            f["sha256_accepted"] = list(f.get("sha256_accepted") or []) + [got]
            added[fn] = got
    if added:
        man.setdefault("revisions", []).append({"label": label or "", "files": sorted(added)})
    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, separators=(",", ":"))
    os.replace(tmp, out_path)
    if log:
        log(f"manifest: {len(added)} files of {base} added as another accepted revision"
            + (f" ({', '.join(sorted(added))})" if added else "") + f" -> {out_path}")
    return added


# ---------------------------------------------------------------- delta plan
class DeltaPlan:
    """per unit: reuse / requantize / passthrough / borrowed; the checks of the fine-tune against the manifest"""

    def __init__(self):
        self.status = {}    # unit key -> "same" / "changed" / "missing"
        self.refusals, self.notes = [], []
        self.counts = {}    # class -> {reused-official, requantized-rtn, passthrough-source, borrowed-base, tag}
        self.force = set()  # classes requantized even when unchanged (--requant / --no-delta)
        self.gptq = False   # (--mode quality) changed units of the calibrated classes get GPTQ codes (quality.py)
        self.base_check = None
        self.base_unchecked = []
        self.view_notes = []
        self.outside = []   # (--lora) changed units outside the adapter's tensors (review M2)


ALLOW_MISSING = ("mtp.", "model.visual.")


def check_base(base, man, workers=8, trust=False, log=None, copies=()):
    """the official files the output takes bytes from against the manifest (review M1 of R2 and R3): present, size,
    header and, unless trust, the whole-file sha256 of every tensor file, of every base file the output copies
    (`copies`: file names in the base directory: config.json, the tokenizer group, side files) and of the DFlash2
    drafter. A copied file the manifest has no hash for is listed as unchecked (an older manifest; rebuild it to check
    it). Returns (refusals, summary, unchecked)"""
    ref, unchecked = [], []
    for fn, f in man["files"].items():
        p = os.path.join(base, fn)
        if not os.path.isfile(p):
            ref.append(f"--base {base}: {fn} missing (the official checkpoint of the manifest)")
        elif os.path.getsize(p) != f["size"] or hashlib.sha256(header_bytes(p)).hexdigest() != f["header_sha256"]:
            ref.append(f"--base {base}: {fn} differs from the manifest's file (size / header): another checkpoint or "
                       "version")
    cp = os.path.join(base, "config.json")
    try:
        cid = _json(cp).get("qengine_checkpoint") if os.path.isfile(cp) else None
    except (OSError, ValueError, AttributeError):
        cid = None
        ref.append(f"--base {base}: config.json unreadable")
    mid = man.get("base") or {}
    want = mid.get("config_id", mid.get("id"))
    if cid is not None and cid != want:
        ref.append(f"--base {base}: config.json qengine_checkpoint {cid!r}, the manifest was built for "
                   f"{want!r} (another release of the checkpoint)")
    elif cid is None and mid.get("config_id"):  # (review L7)
        ref.append(f"--base {base}: config.json has no qengine_checkpoint, the manifest was built for "
                   f"{mid['config_id']!r} (another checkpoint, or an edited config)")
    side = man.get("side_files") or {}
    jobs = [(fn, os.path.join(base, fn), accepted_sha(f)) for fn, f in man["files"].items()]
    for fn in sorted(set(copies)):
        p = os.path.join(base, fn)
        if not os.path.isfile(p):
            continue
        if fn in side:
            jobs.append((fn, p, accepted_sha(side[fn])))
        else:
            unchecked.append(fn)
    dfl, md = dflash_of(base), man.get("dflash2")
    if dfl and md:
        jobs.append((dfl[0] + "model.safetensors" if dfl[0] == "dflash2/" else os.path.join(dfl[1], "model.safetensors"),
                     os.path.join(dfl[1], "model.safetensors"), accepted_sha(md)))
    elif dfl:
        unchecked.append(f"DFlash2 drafter {dfl[0]}")
    if ref:
        return ref, None, unchecked
    if trust:
        return ref, "not hashed (--trust-base): size + header checked", unchecked
    t0 = time.time()
    nb = sum(os.path.getsize(j[1]) for j in jobs)
    if log:
        log(f"base check: sha256 of {len(jobs)} files ({nb / 1e9:.1f} GB; --trust-base skips it)")
    for (fn, _, want), got in zip(jobs, _pmap(lambda j: sha_file(j[1]), jobs, workers)):
        if not want:
            ref.append(f"--base {base}: {fn}: the manifest has no sha256 for it (rebuild the manifest)")
        elif got not in want:
            ref.append(f"--base {base}: {fn}: sha256 differs from the manifest's (damaged, edited or partial file, or "
                       "another release); --trust-base skips this check")
    return ref, f"sha256 of {len(jobs)} files ({nb / 1e9:.1f} GB) equal to the manifest's ({time.time() - t0:.0f} s)", \
        unchecked


def plan_delta(src, base, man, workers=16, force_classes=(), log=None, trust_base=False, copies=(), gptq=False):
    """check a BF16 fine-tune (a srcview spec) against the manifest (names, dtypes, shapes), hash its units, refuse
    non-finite changed units, count what happens. With a LoRA in the spec the source's own bytes are hashed (no
    merge in the plan: review M5): every unit outside the adapter's tensors must equal the manifest's (review M2), and a
    unit of a touched tensor is changed unless the adapter's factors for it are zero"""
    D = DeltaPlan()
    D.force = set(force_classes)
    D.gptq = bool(gptq)
    D.refusals, D.base_check, D.base_unchecked = check_base(base, man, min(workers, 8), trust_base, log, copies)
    if D.refusals:
        return D, None
    try:
        S = View(src)
    except FormatError as ex:
        D.refusals.append(str(ex))
        return D, None
    D.view_notes = list(S.notes)
    info = man["src_info"]
    extra = [k for k in S.where if k not in info]
    for k in extra[:6]:
        hint = ("an expert of a per-expert layout with experts missing or of other shapes" if ".mlp.experts." in k
                else "an unmerged adapter tensor (use --lora DIR for a PEFT adapter)" if "lora_" in k
                else "other architecture or added modules")
        D.refusals.append(f"{k} ({S.dtype(k)} {list(S.shape(k))}): a tensor the base checkpoint has no place for ({hint})")
    if len(extra) > 6:
        D.refusals.append(f"... {len(extra) - 6} more tensors without a place")
    missing = []
    for k, (dt, shp) in info.items():
        if k not in S:
            missing.append(k)
            continue
        if S.dtype(k) != dt or list(S.shape(k)) != shp:
            D.refusals.append(f"{k}: {S.dtype(k)} {list(S.shape(k))} in the source, the base was built from {dt} {shp} "
                              f"({'cast the source to ' + dt + ' first' if list(S.shape(k)) == shp else 'other dims'})")
    bad_missing = [k for k in missing if not k.startswith(ALLOW_MISSING)]
    for k in bad_missing[:6]:
        D.refusals.append(f"{k}: missing in the source (only the MTP layer and the vision tower may be absent: they are "
                          "then taken from the base)")
    # (review L7) a unit made of several source tensors must be there whole or not at all
    half = set()
    for f in man["files"].values():
        for r in f["tensors"].values():
            for us in r["units"]:
                have = [u[0] in S for u in us]
                if any(have) and not all(have):
                    half.add(" + ".join(f"{u[0]} ({'present' if h else 'missing'})" for u, h in zip(us, have)))
    for h in sorted(half)[:6]:
        D.refusals.append(f"{h}: only part of one unit is in the source (ship all of it, or none of it to take the "
                          "base's)")
    for pre, what in (("mtp.", "the MTP layer"), ("model.visual.", "the vision tower")):
        miss = [k for k in missing if k.startswith(pre)]
        if miss:
            n_all = sum(1 for k in info if k.startswith(pre))
            D.notes.append(f"the source has no {what}" + ("" if len(miss) == n_all else
                                                          f" ({len(miss)} of its {n_all} tensors)") +
                           ": the base checkpoint's is used")
    if D.refusals:
        S.close()
        return D, None
    items = set()
    for f in man["files"].values():
        for r in f["tensors"].values():
            for us in r["units"]:
                for u in us:
                    if u[0] in S:
                        items.add((u[0], u[1]))
    hashes = hash_units(S, items, workers, log, merged=False)
    changed = []
    for key, hx in man["units"].items():
        name = key.split("#", 1)[0]
        if name not in S:
            D.status[key] = "missing"
            continue
        e = int(key.split("#", 1)[1]) if "#" in key else None
        same = hashes.get(key) == hx
        if S.touched(name):
            D.status[key] = "changed" if not same or not S.delta_zero(name, e) else "same"
        else:
            D.status[key] = "same" if same else "changed"
        if not same and S.lora:  # (review M8 of R4: inside the adapter's tensors too, the source's own bytes)
            D.outside.append(key)
        if D.status[key] == "changed":
            changed.append((name, e))
    if D.outside:  # (review M2) a LoRA run whose source is not the BF16 the base was built from
        D.refusals.append(f"--lora: {len(D.outside)} units of the source differ from the BF16 the base was built from "
                          f"(checked before the merge, inside and outside the adapter's tensors; e.g. "
                          f"{', '.join(D.outside[:3])}): the source is not the manifest's "
                          f"({(man.get('source') or {}).get('id')}); give that BF16 as --src (merging a LoRA into "
                          "another fine-tune is not supported)")
    # (review M2 of R2) a changed unit with NaN / Inf in the source is refused by name; the adapter's factors were
    # checked by lora.plan_adapter, and the merged values are checked again when written
    bad = [unit_key(j) for j, nf in zip(changed, _pmap(lambda j: nonfinite(S, j[0], j[1], merged=False), changed,
                                                      workers)) if nf]
    for k in bad[:6]:
        D.refusals.append(f"{k}: NaN / Inf in the source (a diverged tensor or expert): refused")
    if len(bad) > 6:
        D.refusals.append(f"... {len(bad) - 6} more units with NaN / Inf")
    S.close()
    # per class counts of distinct units (a packed / scale pair of one expert is one unit)
    seen = set()
    for fn, f in man["files"].items():
        for k, r in f["tensors"].items():
            c = D.counts.setdefault(r["class"], {})
            if r["kind"] == "tag":
                c["format tag"] = c.get("format tag", 0) + 1
                continue
            for us in r["units"]:
                key = (r["class"], r["kind"], tuple(unit_key(u) for u in us), str(r.get("rows")))
                if key in seen:
                    continue
                seen.add(key)
                st_ = unit_state(D, r, us)
                c[st_] = c.get(st_, 0) + 1
    return D, hashes


def unit_state(D, r, us):
    """what happens to one unit of an output tensor"""
    ss = [D.status.get(unit_key(u), "missing") for u in us]
    if "missing" in ss:
        return "borrowed-base"  # (only whole units can be missing: a half-present one is refused at plan time)
    changed = any(s == "changed" for s in ss)
    if r["kind"] in ("pass", "split"):
        return "passthrough-source" if changed else "reused-official"
    if changed or r["class"] in D.force:
        if D.gptq:
            from .quality import calibrated
            if calibrated(r):
                return "requantized-gptq"
        return "requantized-rtn"
    return "reused-official"


# ---------------------------------------------------------------- writing
def _f32(S, us, rows=None, merged=True):
    """the fp32 values of one unit (members concatenated along rows); merged False: without a View's adapter"""
    a = [unit_f32(S, u[0], u[1], merged) for u in us]
    w = np.concatenate(a, 0) if len(a) > 1 else a[0]
    return w if rows is None else w[rows[0]:rows[1]]


def _fmt_sdt(r, h, key0):
    return r.get("fmt", "int4"), r.get("sdt") or h.get(key0 + ".weight_scale", {}).get("dtype", "F16")


def _requant(w, r, out_dtype):
    """the fast writer of one unit of a quantized tensor (its fp32 values) -> {suffix: array}"""
    fmt = r.get("fmt", "int4")
    if fmt == "int4":
        pk, sc = rtn.int4(w, out_dtype)
        return {".weight_packed": pk, ".weight_scale": sc}
    if fmt in ("kf", "nf4"):
        pk, sc = rtn.lut4(w, spec.kf_levels() if fmt == "kf" else spec.NF4)
        return {".weight_packed": pk, ".weight_scale": sc}
    if fmt == "int6":
        lo, hi, sc = rtn.int6(w)
        return {".weight_packed": lo, ".weight_hi": hi, ".weight_scale": sc}
    raise ValueError(fmt)


def _clone(src, dst):
    """reflink when the filesystem can (btrfs / XFS), else a copy"""
    try:
        import fcntl
        with open(src, "rb") as a, open(dst, "wb") as b:
            fcntl.ioctl(b.fileno(), 0x40049409, a.fileno())  # FICLONE
        return "reflink"
    except (OSError, ImportError):
        shutil.copyfile(src, dst)
        return "copy"


def clone_tree(src, dst):
    """a directory (the DFlash2 drafter) cloned file by file"""
    os.makedirs(dst, exist_ok=True)
    how = set()
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if os.path.isfile(p):
            how.add(_clone(p, os.path.join(dst, f)))
    return "/".join(sorted(how)) or "empty"


# (review L4) local bounds: per group of 128 (n-gram: per row) relative error, for groups above a norm floor (1 % of
# the unit's median group norm; smaller groups carry no weight), and max |decoded| / max |source| per group. A group
# decoded to zeros has error 1.0, a wrong scale a large max ratio; RTN keeps 4-bit groups near 0.1 and the max ratio
# below 8 / 7 (INT4 code -8), INT6 / INT8 rows near 0.02 / 0.01
GROUP_BOUND = {"int4": 0.9, "kf": 0.9, "nf4": 0.9, "int6": 0.5, "ngram": 0.5}
MAXR_BOUND = {"int4": 1.2, "kf": 1.2, "nf4": 1.2, "int6": 1.1, "ngram": 1.1}
# (R5) GPTQ units: GPTQ moves weights along directions the calibration rows barely use, so per-group weight errors
# above 1 are normal (the official A-KF has groups at 1.73) and unit errors run up to ~0.2; they are bounded by their
# output error tr(dW H dW^T) / tr(W H W^T) on the calibration Hessian instead (A-KF recipe: mean 0.004, max 0.016),
# computed by the GPTQ step from the stored arrays decoded with the spec decoders, which must also be below the fast
# mode's RTN error of the same unit on the same Hessian (review M1); plus a loose unit bound, a loose group bound (an
# all-zero source group must still decode to zeros) and the recipe's max ratio (a wrong scale)
GPTQ_BOUND = {"int4": 0.35, "kf": 0.35, "nf4": 0.35, "int6": 0.1}
GPTQ_GROUP_BOUND = 3.0
GPTQ_OUT_BOUND = 0.1
WARN_NOISE_OVER_DELTA = 4.0   # (review M6) RTN error many times the adapter's change: the plan / record warn
WARN_PROJ = 0.5               # (review M6) less than half of the adapter's change carried by the requantized codes


def decode_parts(parts, fmt, sdt):
    """decode one unit's writer output (the arrays that go into the file) with the spec decoders"""
    if fmt == "int4":
        return spec.int4_g128(parts[".weight_packed"], parts[".weight_scale"], sdt)
    if fmt in ("kf", "nf4"):
        return spec.lut4_g128(parts[".weight_packed"], parts[".weight_scale"], spec.kf_tag() if fmt == "kf" else
                              spec.nf4_tag())
    if fmt == "int6":
        return spec.int6_g128(parts[".weight_packed"], parts[".weight_hi"], parts[".weight_scale"])
    raise ValueError(fmt)


def _unit_arr(O, name, i, stacked):
    """unit i of a stored tensor as an array (one slice of the memory map, not the whole stacked tensor)"""
    dt, shp = O.dtype(name), O.shape(name)
    raw = O.raw(name)
    if stacked:
        step = len(raw) // shp[0]
        return np.frombuffer(raw[i * step:(i + 1) * step], dtype=NP[dt]).reshape(shp[1:])
    return np.frombuffer(raw, dtype=NP[dt]).reshape(shp)


def _decode_official(B, base, i, stacked, fmt, sdt):
    """the official unit i of a quantized base tensor, decoded"""
    parts = {suf: _unit_arr(B, base + suf, i, stacked) for suf in QSUF if base + suf in B}
    return decode_parts(parts, fmt, sdt)


_decode_parts = decode_parts


def local_check(w, deq, fmt):
    """(worst group relative error above the floor, worst group max ratio) of one unit (review L4)"""
    w = np.asarray(w, np.float32)
    deq = np.asarray(deq, np.float32)
    if fmt == "ngram":
        wg, dg = w.reshape(w.shape[0], 1, -1), deq.reshape(deq.shape[0], 1, -1)
    else:
        wg, dg = rtn._groups(w), rtn._groups(deq)
    nw = np.sqrt(np.square(wg, dtype=np.float64).sum(-1))
    ne = np.sqrt(np.square(dg.astype(np.float64) - wg, dtype=np.float64).sum(-1))
    floor = 0.01 * float(np.median(nw)) if nw.size else 0.0
    big = nw > max(floor, 1e-30)
    gerr = float((ne[big] / nw[big]).max()) if big.any() else 0.0
    zero = nw <= 1e-30
    if (zero & (ne > 0)).any():  # (an all-zero group must decode to zeros)
        gerr = max(gerr, float("inf"))
    mw, md = np.abs(wg).max(-1), np.abs(dg).max(-1)
    maxr = float((md[big] / mw[big]).max()) if big.any() else 0.0
    return gerr, maxr


class _Checks:
    """per class: read-back error stats of requantized units; per tensor: edit survival of LoRA-touched units"""

    def __init__(self):
        self.cls, self.surv = {}, {}

    def unit(self, r, k, name, w, deq, fmt, qerr=None, maxr_bound=None):
        """qerr: a GPTQ unit's (output error, RTN output error, RTN fallback, ...) from the GPTQ step: GPTQ bounds
        (output error, below RTN, loose unit / group bounds, the recipe's max ratio maxr_bound) instead of the RTN
        bounds; an RTN fallback unit (starved expert) takes the RTN bounds"""
        g = qerr is not None and not qerr[2]
        c = self.cls.setdefault(r["class"], {"units": 0, "sum": 0.0, "max": 0.0, "group_max": 0.0, "maxr_max": 0.0,
                                             "bad": [], "fmt": fmt, "gptq": qerr is not None, "out_err_max": 0.0,
                                             "rtn_err_sum": 0.0, "out_err_sum": 0.0, "fallback": 0,
                                             "maxr_bound": maxr_bound})
        if not np.isfinite(deq).all():
            c["bad"].append(f"{k} unit {name}: decodes to NaN / Inf")
            return
        e = rtn.rel_err(w, deq)
        ge, mr = local_check(w, deq, fmt)
        c["units"] += 1
        c["sum"] += e
        c["max"] = max(c["max"], e)
        c["group_max"] = max(c["group_max"], ge)
        c["maxr_max"] = max(c["maxr_max"], mr)
        if qerr is not None:
            oe, re_ = float(qerr[0]), float(qerr[1])
            c["out_err_max"] = max(c["out_err_max"], oe)
            c["out_err_sum"] += oe
            c["rtn_err_sum"] += re_
            c["fallback"] += int(bool(qerr[2]))
            if not np.isfinite(oe) or oe > GPTQ_OUT_BOUND:
                c["bad"].append(f"{k} unit {name}: GPTQ output error {oe:.4f} above {GPTQ_OUT_BOUND}")
            elif g and not (oe < re_ or oe == re_ == 0.0):
                c["bad"].append(f"{k} unit {name}: GPTQ output error {oe:.6f} not below the unit's RTN error {re_:.6f} "
                                "on the same Hessian (codes or scales that do not belong to it)")
        if g:
            if e > GPTQ_BOUND[fmt]:
                c["bad"].append(f"{k} unit {name}: relative error {e:.4f} above the GPTQ {fmt} bound {GPTQ_BOUND[fmt]}")
        elif e > BOUND[fmt]:
            c["bad"].append(f"{k} unit {name}: relative error {e:.4f} above the {fmt} bound {BOUND[fmt]}")
        gb = GPTQ_GROUP_BOUND if g else GROUP_BOUND[fmt]
        if ge > gb:  # (review M1: GPTQ units too; inf = an all-zero source group that does not decode to zeros)
            c["bad"].append(f"{k} unit {name}: a group (row) with relative error {ge:.4f} above the {fmt} group bound "
                            f"{gb} (a destroyed or mis-scaled group)")
        mb = maxr_bound if g and maxr_bound else MAXR_BOUND[fmt]
        if mr > mb:
            c["bad"].append(f"{k} unit {name}: a group decodes to {mr:.3f} x its source's largest value (bound "
                            f"{mb:.3f}: a wrong scale)")

    def survival(self, r, tname, e, w, w0, deq, deq_off):
        """(review M6) how much of the adapter's change (dw = merged - source, both as stored bf16) the new codes carry
        over the official ones: proj = <deq - deq_off, dw> / |dw|^2 (1 = all of it), cos, |dw| / |w0|, and the RTN error
        over |dw|"""
        dw = np.asarray(w, np.float64) - np.asarray(w0, np.float64)
        n2 = float(np.square(dw).sum())
        if n2 == 0.0:
            return
        ch = np.asarray(deq, np.float64) - np.asarray(deq_off, np.float64)
        dot = float((ch * dw).sum())
        nch = float(np.sqrt(np.square(ch).sum()))
        t = self.surv.setdefault(tname, {"class": r["class"], "units": [], "proj": [], "cos": [], "delta_rel": [],
                                         "noise_over_delta": []})
        t["units"].append(e)
        t["proj"].append(dot / n2)
        t["cos"].append(dot / max(nch * np.sqrt(n2), 1e-300))
        t["delta_rel"].append(float(np.sqrt(n2) / max(np.sqrt(np.square(np.asarray(w0, np.float64)).sum()), 1e-300)))
        t["noise_over_delta"].append(float(np.linalg.norm(np.asarray(deq, np.float64) - np.asarray(w, np.float64))
                                           / np.sqrt(n2)))

    def result(self):
        for c in self.cls.values():
            c["errs_sum"] = c.pop("sum")
        return {"classes": self.cls, "survival": self.surv}


def _sha_seg(f, off, n):
    h = hashlib.sha256()
    f.seek(off)
    left = n
    while left:
        b = f.read(min(left, 1 << 24))
        if not b:
            break
        h.update(b)
        left -= len(b)
    return h.hexdigest()


class _Out:
    """the output file being written: every requantized / merged segment's offset, length and sha256, read back from
    the renamed file at the end (the decode checks ran on the same bytes before they were written)"""

    def __init__(self, f):
        self.f, self.segs = f, []

    def write(self, b, label=None):
        if label is not None:
            self.segs.append((self.f.tell(), len(b), sha_bytes(b), label))
        self.f.write(b)

    def stream(self, label):
        """a segment written in pieces: returns (write piece, close) """
        off, h, n = self.f.tell(), hashlib.sha256(), [0]

        def put(b):
            h.update(b)
            n[0] += len(b)
            self.f.write(b)

        def done():
            self.segs.append((off, n[0], h.hexdigest(), label))
            return n[0]
        return put, done


def write_file(job):
    """one output file (runs in a worker): (fn, base, src spec, out_dir, manifest entry, status, force, rebuild) ->
    (fn, stats). rebuild: write every tensor (passthrough units from the fine-tune's bytes) instead of cloning a file
    whose units are all reused. Each touched unit is computed once (review M5): it is written, decoded from the very
    arrays that are written and checked against the source values (global, per-group and max bounds: review M3 of R2 /
    L4), and its edit survival is measured against the official codes (review M6); the written segments are read back
    from the renamed file and compared by sha256"""
    fn, base, src, out, f, status, force, rebuild, gstore = job
    D = DeltaPlan()
    D.status, D.force, D.gptq = status, set(force), bool(gstore)
    bp, op = os.path.join(base, fn), os.path.join(out, fn)
    states = {k: ([unit_state(D, r, us) for us in r["units"]] if r["kind"] != "tag" else [])
              for k, r in f["tensors"].items()}
    stats = {}
    for ss in states.values():
        for s_ in ss:
            stats[s_] = stats.get(s_, 0) + 1
    if not rebuild and all(s_ in ("reused-official", "borrowed-base") for ss in states.values() for s_ in ss):
        return fn, {"file": _clone(bp, op) + " of the official file", "units": stats}
    B, S = Source(bp), View(src)
    GS = None
    if gstore:
        from .quality import Store
        GS = Store(gstore)
        from . import gptq as _G
        grec = _G.RECIPES[gstore["recipe"]]
    h, _, hbase = read_header(bp)
    hd = {k: {"dtype": v["dtype"]} for k, v in h.items()}
    cache = {}
    chk = _Checks()
    tmp = op + ".part"
    try:
        with open(tmp, "wb") as fo:
            w = _Out(fo)
            w.write(header_bytes(bp))
            pos = 0
            for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                o0, o1 = v["data_offsets"]
                if o0 > pos:  # a gap in the official file: kept as it is
                    w.write(bytes(memoryview(B._map(fn))[hbase + pos:hbase + o0]))
                r, raw = f["tensors"][k], B.raw(k)
                ss = states[k]
                if r["kind"] == "tag":
                    w.write(raw)
                    pos = o1
                    continue
                step = len(raw) // len(ss)
                for i, (us, s_) in enumerate(zip(r["units"], ss)):
                    seg = raw[i * step:(i + 1) * step]
                    uname = unit_key(us[0]) if len(us) == 1 else " + ".join(unit_key(u) for u in us)
                    if s_ == "borrowed-base" or (s_ == "reused-official" and not (rebuild and r["kind"] in ("pass", "split"))):
                        w.write(seg)
                    elif s_ in ("reused-official", "passthrough-source"):
                        _write_pass(w, S, r, us, step, k)
                    elif r["kind"] == "ngram":  # (review L9: row chunks, length checked; L4 per-row bound)
                        x = _f32(S, us)
                        put, done = w.stream(f"{k} unit {uname}")
                        sq = se = 0.0
                        for r0 in range(0, x.shape[0], 1 << 16):
                            xs = x[r0:r0 + (1 << 16)]
                            q = rtn.ngram_rows(xs)
                            dq = spec.ngram_rows(q, xs.shape[1])
                            sq += float(np.square(xs, dtype=np.float64).sum())
                            se += float(np.square(dq.astype(np.float64) - xs).sum())
                            ge, mr = local_check(xs, dq, "ngram")
                            c = chk.cls.setdefault(r["class"], {"units": 0, "sum": 0.0, "max": 0.0, "group_max": 0.0,
                                                                "maxr_max": 0.0, "bad": [], "fmt": "ngram"})
                            c["group_max"], c["maxr_max"] = max(c["group_max"], ge), max(c["maxr_max"], mr)
                            if not np.isfinite(dq).all() or ge > GROUP_BOUND["ngram"] or mr > MAXR_BOUND["ngram"]:
                                c["bad"].append(f"{k} unit {uname} rows {r0}..: decode error {ge:.4f} / max ratio "
                                                f"{mr:.3f} (bounds {GROUP_BOUND['ngram']} / {MAXR_BOUND['ngram']})")
                            put(memoryview(q).cast("B"))
                        if done() != step:
                            raise ValueError(f"{k}: the n-gram writer gave a unit of another size than the official {step}")
                        c = chk.cls[r["class"]]
                        e = float(np.sqrt(se / max(sq, 1e-300)))
                        c["units"] += 1
                        c["sum"] += e
                        c["max"] = max(c["max"], e)
                        if e > BOUND["ngram"]:
                            c["bad"].append(f"{k} unit {uname}: relative error {e:.4f} above the ngram bound")
                    else:  # requantized-rtn / -gptq: the pair (packed / scale / high bits) of one writer call
                        suf = next(s for s in QSUF if k.endswith(s))
                        bname = k[:-len(suf)]
                        key = (bname, i)
                        if key not in cache:
                            fmt, sdt = _fmt_sdt(r, hd, bname)
                            wv = _f32(S, us)  # (the one merge of this unit)
                            qe = mb = None
                            if s_ == "requantized-gptq":
                                parts = GS.parts(bname, i if r.get("stacked") else None)
                                qe = [float(v) for v in parts.pop(".qerr").reshape(-1)]
                                mb = grec.max_ratio(fmt)
                            else:
                                parts = _requant(wv, r, sdt)
                            deq = decode_parts(parts, fmt, sdt)
                            chk.unit(r, bname, uname, wv, deq, fmt, qe, mb)
                            names = [u[0] for u in us]
                            if any(S.touched(n) for n in names) and bname + ".weight_packed" in B:
                                w0 = _f32(S, us, merged=False)
                                dq_off = _decode_official(B, bname, i, r.get("stacked"), fmt, sdt)
                                chk.survival(r, bname, us[0][1], wv, w0, deq, dq_off)
                            cache[key] = {sf: np.ascontiguousarray(a) for sf, a in parts.items()}
                        part = cache[key].pop(suf)
                        if not cache[key]:
                            del cache[key]
                        bb = memoryview(part.reshape(-1)).cast("B")
                        if len(bb) != step:
                            raise ValueError(f"{k}: the writer gave {len(bb)} bytes, the official unit has {step}")
                        w.write(bb, label=f"{k} unit {uname}")
                pos = o1
            if pos < os.path.getsize(bp) - hbase:
                w.write(bytes(memoryview(B._map(fn))[hbase + pos:]))
            segs = w.segs
        os.replace(tmp, op)
        with open(op, "rb") as fr:  # read back what was written, segment by segment
            for off, n, sh, label in segs:
                if _sha_seg(fr, off, n) != sh:
                    chk.cls.setdefault("read-back", {"units": 0, "sum": 0.0, "max": 0.0, "group_max": 0.0,
                                                     "maxr_max": 0.0, "bad": [], "fmt": "int4"})["bad"].append(
                        f"{label}: the bytes read back from {fn} differ from the bytes written")
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    finally:
        B.close()
        S.close()
        if GS is not None:
            GS.close()
    return fn, {"file": "written", "units": stats, "requant_check": chk.result(), "readback_segments": len(segs)}


def _write_pass(w, S, r, us, step, k):
    """the fine-tune's bytes of a passthrough / split unit; a LoRA-merged tensor streamed in row blocks (review M5),
    finite and of the official unit's size (review L6)"""
    if r["kind"] == "pass" and isinstance(S, View) and S.touched(us[0][0]):
        put, done = w.stream(f"{k} (merged)")
        for b in S.blocks(us[0][0], None):
            u = np.frombuffer(b, dtype=np.uint16)
            if ((u & 0x7F80) == 0x7F80).any():
                raise ValueError(f"{k}: the LoRA merge gives NaN / Inf (bf16 overflow)")
            put(b)
        n = done()
    else:
        bb = S.raw(us[0][0]) if r["kind"] == "pass" else _split_bytes(S, r, us)
        n = len(bb)
        if n == step:
            w.write(bb, label=f"{k} (merged)" if r["kind"] == "split" and isinstance(S, View) and S.touched(us[0][0])
                    else None)
    if n != step:
        raise ValueError(f"{k}: the source unit has {n} bytes, the official unit has {step} (manifest / source mismatch)")


def write_delta(base, src, out, man, D, workers=8, rebuild=False, log=print, gptq_store=None):
    """write every tensor file of the manifest into out (the caller's partial directory). Returns ({file: stats},
    {class: requantized-unit error stats}, [units above their bounds, not finite or not read back equal],
    {tensor: edit survival of LoRA-touched units})"""
    jobs = [(fn, base, src, out, f, D.status, sorted(D.force), rebuild, gptq_store)
            for fn, f in sorted(man["files"].items(), key=lambda kv: -kv[1]["size"])]
    ctx = multiprocessing.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    res, agg, bad, surv = {}, {}, [], {}
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, workers), mp_context=ctx) as ex:
        for fn, st_ in ex.map(write_file, jobs):
            q = st_.pop("requant_check", None) or {}
            for cls, c in (q.get("classes") or {}).items():
                bad.extend(c["bad"])
                if cls == "read-back":
                    continue
                g = c.get("gptq")
                a = agg.setdefault(cls, {"format": c["fmt"], "units": 0, "sum": 0.0, "rel_err_max": 0.0,
                                         "bound": (GPTQ_BOUND if g else BOUND)[c["fmt"]], "group_rel_err_max": 0.0,
                                         "group_bound": GPTQ_GROUP_BOUND if g else GROUP_BOUND[c["fmt"]],
                                         "group_max_ratio": 0.0,
                                         "max_ratio_bound": round(c.get("maxr_bound") or MAXR_BOUND[c["fmt"]], 4)})
                if g:
                    a["gptq_out_err_max"] = round(max(a.get("gptq_out_err_max", 0.0), c["out_err_max"]), 6)
                    a["gptq_out_err_bound"] = GPTQ_OUT_BOUND
                    a["_oe"] = a.get("_oe", 0.0) + c["out_err_sum"]
                    a["_re"] = a.get("_re", 0.0) + c["rtn_err_sum"]
                    a["rtn_fallback_units"] = a.get("rtn_fallback_units", 0) + c["fallback"]
                a["units"] += c["units"]
                a["sum"] += c["errs_sum"]
                a["rel_err_max"] = max(a["rel_err_max"], c["max"])
                a["group_rel_err_max"] = max(a["group_rel_err_max"], c["group_max"])
                a["group_max_ratio"] = max(a["group_max_ratio"], c["maxr_max"])
            surv.update(q.get("survival") or {})
            res[fn] = st_
            log(f"  {fn}: {st_['file']} {st_['units']} ({time.time() - t0:.0f} s)")
    for a in agg.values():
        s = a.pop("sum")
        a["rel_err_mean"] = round(s / a["units"], 6) if a["units"] else None
        if "_oe" in a:  # (review M1: the stored codes' output error next to the fast mode's RTN on the same Hessians)
            a["gptq_out_err_mean"] = round(a.pop("_oe") / max(a["units"], 1), 6)
            a["rtn_out_err_mean"] = round(a.pop("_re") / max(a["units"], 1), 6)
        for k in ("rel_err_max", "group_rel_err_max", "group_max_ratio"):
            a[k] = round(a[k], 6)
    return res, agg, bad, surv


def survival_summary(surv):
    """(review M6) per class and per touched tensor: how much of the adapter's change the requantized units carry"""
    by_cls, per_t = {}, {}
    for t, v in sorted(surv.items()):
        n = len(v["proj"])
        per_t[t] = {"units": n, "proj_mean": round(float(np.mean(v["proj"])), 4),
                    "proj_min": round(float(np.min(v["proj"])), 4), "cos_mean": round(float(np.mean(v["cos"])), 4),
                    "delta_rel_mean": round(float(np.mean(v["delta_rel"])), 5),
                    "noise_over_delta_mean": round(float(np.mean(v["noise_over_delta"])), 3),
                    "proj_per_unit": [round(float(x), 3) for x in v["proj"]],
                    "unit_index": v["units"]}
        c = by_cls.setdefault(v["class"], {"units": 0, "proj": [], "cos": [], "delta_rel": [], "nod": []})
        c["units"] += n
        c["proj"] += v["proj"]
        c["cos"] += v["cos"]
        c["delta_rel"] += v["delta_rel"]
        c["nod"] += v["noise_over_delta"]
    out = {}
    for cls, c in by_cls.items():
        out[cls] = {"units": c["units"], "proj_mean": round(float(np.mean(c["proj"])), 4),
                    "proj_min": round(float(np.min(c["proj"])), 4), "proj_p05": round(float(np.percentile(c["proj"], 5)), 4),
                    "cos_mean": round(float(np.mean(c["cos"])), 4),
                    "delta_rel_mean": round(float(np.mean(c["delta_rel"])), 5),
                    "noise_over_delta_mean": round(float(np.mean(c["nod"])), 3)}
    return {"what": "per requantized LoRA-touched unit: proj = <decoded new - decoded official, dW> / |dW|^2 (the share "
                    "of the adapter's change dW = merged - source the new codes carry; 1 = all of it), cos of the same "
                    "two, |dW| / |W| and |RTN error| / |dW|", "classes": out, "tensors": per_t}


__all__ = ["build_manifest", "load_manifest", "default_manifest", "MANIFEST_FILE", "plan_delta", "write_delta", "rule_for", "OFFICIAL_METHOD",
           "MANIFEST_VERSION", "SIDE_BASE", "SIDE_SRC", "TOKENIZER", "BOUND", "GROUP_BOUND", "MAXR_BOUND", "sha_file",
           "check_base", "dflash_of", "clone_tree", "local_check", "survival_summary"]
