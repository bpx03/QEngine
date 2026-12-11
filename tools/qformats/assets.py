"""qengine-convert assets: the per-release converter assets of the official Qwen4 checkpoints.

  qengine-convert assets --src BF16 --calib CALIB.json --base qwen4:a-kf=DIR [--base qwen4:a=DIR ...] --out DIR
                         [--device cuda:N] [--work DIR] [--ref-python PY] [--source-id ID] [--base-id TARGET=ID]
                         [--made YYYY-MM-DD]

For every --base (the official checkpoint of a target) it writes <out>/<target>/ (qwen4:a-kf -> qwen4-a-kf/) in the
layout of the checkpoint repo the files are published in:
  model.safetensors.index.json                the index rebuilt from the checkpoint's files (qformats/index.py: the
                                              official indexes are stale; it replaces the repo's index; the engine
                                              does not need it, the server reads only model.visual.* from it)
  qengine-assets/qengine_manifest.json        the base manifest (fast / quality mode delta reuse)
  qengine-assets/qengine_hessians.safetensors the layer-mean Hessians of the classes this target calibrates (quality
                                              --hessians): routed experts for every target; shared expert and PLE
                                              k / v where the target stores them INT4 (A / B), measured with one
                                              calibration forward of the BF16 base
  qengine-assets/SHA256SUMS                   sha256 of the three files, paths from the checkpoint root
                                              (sha256sum -c qengine-assets/SHA256SUMS there)
The assets live in the qengine-assets/ subfolder because the engine maps every top-level *.safetensors of a model
directory and the converter tools list them as checkpoint files: in the subfolder nothing serves or converts them by
accident. <out>/assets.json records what was made (sizes, sha256, the calibration record). Nothing is uploaded. The
calibration forward and the Hessian step run in the torch Python (GPU lock for cuda) in <work>, which is marked as
ours (a failed run resumes there: the forward after its last finished layer, the Hessians per finished layer) and
removed after success. Without --made the files carry no date, so the same inputs and tool version give the same
bytes.
"""
import hashlib
import json
import os
import time

from . import hessians as HS
from .st import read_header


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def kinds_of(man):
    """the Hessian kinds a target's manifest calibrates (quality.calibrated rules)"""
    from .quality import calibrated
    ks = set()
    for f in man["files"].values():
        for k, r in f["tensors"].items():
            if k.endswith(".weight_packed") and calibrated(r):
                b = k[:-len(".weight_packed")]
                ks.add(HS.kind_of({"bname": b, "class": r["class"]}))
    return [k for k in HS.KINDS if k in ks]


# exclusion entries of the calibration record shown under their own name in the published files; any other entry is
# an evaluation file of ours that only its sha256 identifies (review L3 of R6: no private file names in the assets)
PUBLIC_EXCLUDES = ("all-cases.json", "the report's chat probes (built in)")


def public_exclude(ex):
    return [dict(e, file=e.get("file") if e.get("file") in PUBLIC_EXCLUDES else "an evaluation case file (sha256 only)")
            for e in ex or []]


def folder_of(target):
    """the output folder of a target: qwen4:a-kf -> qwen4-a-kf"""
    return target.replace(":", "-")


def check_bases(bases, base_ids=None):
    """refusals of the --base list (review N5 of R6): known Qwen4 targets, one --base per target and per directory,
    a published id for each (the target's official repo, or --base-id TARGET=ID)"""
    from .convert import TARGETS
    out, seen, dirs = [], set(), set()
    for t, d in bases:
        T = TARGETS.get(t)
        if not T or T["family"] != "qwen4-35b":
            out.append(f"--base {t}={d}: a Qwen4 target (qwen4:a-kf, qwen4:a, qwen4:a-int6, qwen4:b)")
            continue
        if t in seen:
            out.append(f"--base {t}: given twice (one output folder per target)")
        rd = os.path.realpath(d)
        if rd in dirs:
            out.append(f"--base {t}={d}: the same directory as another --base")
        seen.add(t)
        dirs.add(rd)
        bid = (base_ids or {}).get(t) or T.get("official") or ""
        if "/" not in bid:
            out.append(f"--base {t}: no published repo for this target: give --base-id {t}=ORG/NAME")
    return out


def run(src, calib, bases, out, device="cuda:0", work=None, py=None, lock=None, swap=None, threads=None,
        source_id=None, base_ids=None, made=None, log=print):
    """bases: [(target, dir)]; base_ids: {target: published id} (default: the target's official repo); returns the
    assets record"""
    from . import convert as C, delta, report as R
    from .quality import ROOT, ROWS_DIR, TOOLS, _torch_env, calib_info, claim_work, clean_work, ref_python
    from .calib import sha_file
    from .st import ASSET_DIR
    bad = check_bases(bases, base_ids)
    if bad:
        raise ValueError("; ".join(bad))
    src, out = os.path.abspath(src), os.path.abspath(out)
    work = os.path.abspath(work or out + ".work")
    fam = C.family_of(src)[0]
    # (review L4 of R6) a marked work directory resumes; the marker lists every path the run may write
    wfiles = ([f"{ROWS_DIR}/{n}" for n in ("seqs.json", "trunk.pt", "trunk.pt.tmp", "calib.done")]
              + [f"{ROWS_DIR}/{k}_L{L:02d}.bf16{t}" for L in range(fam.LAYERS) for k in ("moe", "ple") for t in ("", ".tmp")]
              + [f"hess_parts/hess_L{L:02d}.safetensors{t}" for L in range(fam.LAYERS) for t in ("", ".tmp")]
              + ["hessians_job.json", "forward.log", "hessians.log"])
    claim_work(work, wfiles)
    os.makedirs(out, exist_ok=True)
    py = py or ref_python({})
    t0 = time.time()
    n, tokens, crec = calib_info(calib, vocab=C.VOCAB_Q4)
    cal = {"file": os.path.basename(calib), "sha256": sha_file(calib), "cases": n, "tokens": tokens}
    if crec:
        cal.update({"set": crec.get("what"), "files": [f"{x['repo']}@{x['revision'][:8]}/{x['file']}"
                                                       for x in crec.get("files") or []],
                    "exclude": public_exclude(crec.get("exclude")), "tokens_per_pool": crec.get("tokens_per_pool")})
    rec = {"tool": f"qengine-convert assets ({C.TOOL_VERSION})", "made": made or time.strftime("%Y-%m-%d"),
           "layout": f"<checkpoint>/model.safetensors.index.json, <checkpoint>/{ASSET_DIR}/",
           "calibration": cal, "checkpoints": {}}
    # 1. manifests (and the kinds each target calibrates)
    mans = {}
    for target, bd in bases:
        bd = os.path.abspath(bd)
        name = folder_of(target)
        od = os.path.join(out, name)
        ad = os.path.join(od, ASSET_DIR)
        os.makedirs(ad, exist_ok=True)
        mp = os.path.join(ad, delta.MANIFEST_FILE)
        bid = (base_ids or {}).get(target) or C.TARGETS[target]["official"]
        log(f"assets: manifest of {os.path.basename(bd)} ({target}, published as {bid})")
        C.build_manifest(bd, src, target, mp, source_id=source_id, base_id=bid, log=log)
        mans[name] = (target, bd, od, delta.load_manifest(mp))
    srcs = {(m["source"]["id"], m["source"].get("index_sha256")) for _, _, _, m in mans.values()}
    if len(srcs) != 1:
        raise ValueError(f"the bases were built from different sources: {sorted(srcs)}")
    man0 = next(iter(mans.values()))[3]
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config") or cfg
    info = man0.get("src_info") or {}
    ple = sorted(int(k.split(".layers.")[1].split(".")[0]) for k in info if k.endswith(".ple.key_proj.weight"))
    ple_dim = next((info[k][1][1] for k in info if k.endswith(".ple.key_proj.weight")), None) or fam.H
    # 2. the calibration forward of the base BF16 (every layer), 3. the Hessians per layer
    xdir, hdir = os.path.join(work, ROWS_DIR), os.path.join(work, "hess_parts")
    key = hashlib.sha256(json.dumps({"calib": cal["sha256"], "source": sorted(srcs)[0], "device": device,
                                     "tool": C.TOOL_VERSION}, sort_keys=True).encode()).hexdigest()
    env = _torch_env(py, device)
    cdev = "cuda:0" if device.startswith("cuda") else "cpu"
    fwd = [py, "-I", os.path.join(TOOLS, "q35_reference.py"), "calib", "--cases", os.path.abspath(calib), "--out", xdir,
           "--src", src, "--device", cdev, "--layers", str(fam.LAYERS), "--key", key]
    job = {"src": src, "x": xdir, "parts": hdir, "device": cdev, "key": key, "layers": fam.LAYERS, "hidden": fam.H,
           "ple_dim": ple_dim, "experts": fam.NE, "topk": tc.get("num_experts_per_tok") or 8, "threads": threads}
    jp = os.path.join(work, "hessians_job.json")
    with open(jp, "w") as f:
        json.dump(job, f)
    gl = R.GpuLock(lock or os.path.join(ROOT, ".gpu.lock"), swap, "wait") if device.startswith("cuda") else None
    with R._Signals():
        if gl:
            gl.__enter__()
        try:
            t1 = time.time()
            log(f"assets: calibration forward of {os.path.basename(src)} ({n} sequences, {tokens} tokens, {device})")
            rc = R._run(fwd + (["--threads", str(threads)] if threads else []), os.path.join(work, "forward.log"),
                        env=env, timeout=None)
            if rc != 0:
                raise RuntimeError(f"the calibration forward failed (exit {rc}): see {work}/forward.log")
            rec["forward_seconds"] = round(time.time() - t1, 1)
            t1 = time.time()
            log("assets: layer-mean Hessians")
            rc = R._run([py, "-I", os.path.join(TOOLS, "qengine_convert.py"), "_hessians", "--job", jp],
                        os.path.join(work, "hessians.log"), env=env, timeout=None)
            if rc != 0:
                raise RuntimeError(f"the Hessian step failed (exit {rc}): see {work}/hessians.log")
            rec["hessians_seconds"] = round(time.time() - t1, 1)
        finally:
            if gl:
                gl.__exit__(None, None, None)
    with open(os.path.join(xdir, "calib.done"), encoding="utf-8") as f:
        rows = json.load(f).get("rows")
    # 4. per checkpoint: the Hessian file with its target's kinds, the rebuilt index, SHA256SUMS
    from . import index as IX
    for name, (target, bd, od, man) in sorted(mans.items()):
        ks = kinds_of(man)
        ad = os.path.join(od, ASSET_DIR)
        hp = os.path.join(ad, HS.FILE)
        meta = {"family": fam.name, "source": man["source"], "calibration": cal, "cases": str(n), "target": target,
                "base": man["base"]["id"], "tool": rec["tool"]}
        if made:
            meta["made"] = made
        HS.assemble(hdir, fam.LAYERS, hp, meta, kinds=ks)
        wm, ist = IX.rebuild(bd)
        IX.write(os.path.join(od, IX.NAME), wm)
        files = {}
        for fn in (f"{ASSET_DIR}/{delta.MANIFEST_FILE}", f"{ASSET_DIR}/{HS.FILE}", IX.NAME):
            p = os.path.join(od, fn)
            files[fn] = {"bytes": os.path.getsize(p), "sha256": _sha(p)}
        with open(os.path.join(ad, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(f"{v['sha256']}  {fn}\n" for fn, v in files.items()))
        meta = read_header(hp)[1] or {}
        rec["checkpoints"][name] = {"target": target, "base_id": man["base"]["id"], "checkpoint_dir": bd,
                                    "hessian_kinds": ks,
                                    "hessian_rows": int(meta.get("rows") or 0), "index": ist, "files": files}
        log(f"assets: {name}: " + ", ".join(f"{fn} {v['bytes'] / 1e6:.1f} MB" for fn, v in files.items()))
    rec["calibration_rows"] = rows
    rec["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "assets.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    left = clean_work(work)
    if left:
        log(f"assets: {work} kept (not ours: {', '.join(left[:4])})")
    return rec


__all__ = ["run", "kinds_of", "check_bases", "folder_of", "public_exclude", "PUBLIC_EXCLUDES"]
