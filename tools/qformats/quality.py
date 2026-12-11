"""qengine-convert --mode quality: GPTQ for the changed units, from a calibration
forward of the fine-tune itself.

Steps (convert() runs them between the plan and the writer; each resumes from the work directory):
1. calibration forward: tools/q35_reference.py calib (the HF reference modules, fp32; --device cpu or cuda:N) runs the
   public calibration set (qformats/calib.py, or the user's own case file) through the fine-tune's BF16 trunk (with a
   LoRA merged as the converter writes it) and stores every layer's MoE input rows (and the PLE input rows) as bf16,
   up to the last layer that has a changed calibrated unit, in <work>/calib_rows;
2. GPTQ: `qengine_convert.py _gptq --job FILE` (this module's run_job, in the same Python as the forward: torch,
   optionally a GPU) quantizes every changed unit of the calibrated classes (routed experts; shared expert and PLE
   key / value where the target stores them quantized) with qformats.gptq and the target's recipe preset
   (convert.TARGETS "recipe") into the stored arrays of the base's own format, one store file per layer:
   <work>/gptq_store/LXX.safetensors, names `<tensor>#<expert><suffix>`, plus per unit `.qerr` = (output error
   tr(dW H dW^T) / tr(W H W^T) of the stored arrays decoded with the spec decoders, the same for the fast mode's RTN
   of the unit, RTN fallback flag, dead input columns, routed rows);
3. the delta writer (delta.write_file) takes those arrays for the units marked `requantized-gptq`, decodes them with
   the spec decoders and holds them against the source (bounds, read-back, edit survival) and against the unit's RTN
   (a GPTQ unit must beat it on its own Hessian).
Units of other classes that changed (MTP INT4 copy, n-gram table, Qwen4 B's GDN / QSA INT4) are RTN'd as in fast mode;
unchanged units keep the official bytes (delta reuse).

Resume is content-keyed (review H1): the forward's key covers the calibration file's sha256, the sha256 of every
source unit (the plan's hashes), the adapter's weights and config sha256, the device and the code (TOOL_VERSION and
the sha256 of the forward's files); each GPTQ store file's key covers the forward key, the recipe, the Hessian form,
the units and the GPTQ code, and the writer refuses a store file whose key is not the current job's.

The work directory is the tool's own (review M5): a new or empty directory gets a marker (.qengine_quality_work) that
lists every file the run may write; a non-empty directory without the marker is refused, and the cleanup after success
removes only the listed files (then the directories it made, when empty). GPU steps take the GPU lock
(report.GpuLock). The rows (~1.2 GB per layer for 300K tokens) stay until the conversion succeeds; --keep-work keeps
them after.
"""
import hashlib
import json
import os
import re
import time

import numpy as np

from . import gptq as G
from .st import Source, read_header, save_file

GPTQ_CLASSES = ("routed experts", "shared expert", "PLE key / value proj")
QSUF = (".weight_packed", ".weight_scale", ".weight_hi")
_LAYER = re.compile(r"\.layers\.(\d+)\.")
STORE_VERSION = 3  # (3: content keys, recipe presets, .qerr = output error of the stored arrays + RTN's)
QERR = ("out_err", "rtn_err", "fallback", "dead_cols", "routed_rows")
MARKER = ".qengine_quality_work"
ROWS_DIR, STORE_DIR = "calib_rows", "gptq_store"
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TOOLS)
FORWARD_CODE = ("q35_reference.py", "qformats/srcview.py", "qformats/lora.py", "qformats/st.py")
GPTQ_CODE = ("qformats/gptq.py", "qformats/quality.py", "qformats/srcview.py", "qformats/lora.py", "qformats/spec.py",
             "qformats/st.py", "qformats/delta.py", "qformats/hessians.py")
FEW_ROWS = 64  # (review L4) a changed expert with fewer routed rows is counted in the record


def calibrated(r):
    """a manifest rule whose changed units quality mode quantizes with GPTQ"""
    return r.get("kind") == "q" and r.get("class") in GPTQ_CLASSES and r.get("fmt", "int4") in G.FORMATS \
        and not r.get("class", "").startswith("MTP")


def gptq_units(man, D, state_of):
    """{layer: [unit job]} of every unit whose state (state_of(D, r, us)) is requantized-gptq; one job per (tensor,
    unit) with the packed tensor's base name"""
    jobs = {}
    for f in man["files"].values():
        for k, r in f["tensors"].items():
            if not k.endswith(".weight_packed") or not calibrated(r):
                continue
            b = k[:-len(".weight_packed")]
            m = _LAYER.search(b)
            if not m:
                continue
            for i, us in enumerate(r["units"]):
                if state_of(D, r, us) == "requantized-gptq":
                    jobs.setdefault(int(m.group(1)), []).append(
                        {"bname": b, "i": i if r.get("stacked") else None, "fmt": r.get("fmt", "int4"),
                         "sdt": r.get("sdt") or "F16", "class": r["class"], "units": us})
    return jobs


def store_name(bname, i, suf):
    return f"{bname}#{i}{suf}" if i is not None else f"{bname}{suf}"


def _sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def code_sha(files):
    """the identity of the code a step runs: sha256 over the listed files under tools/ (review H1 / L7)"""
    from .calib import sha_file
    return _sha_json([(f, sha_file(os.path.join(TOOLS, f)) if os.path.isfile(os.path.join(TOOLS, f)) else None)
                      for f in files])


def forward_key(calib_sha, source_hashes, adapter, device, tool_version):
    """the calibration forward's content key: the case file, every source unit's sha256, the adapter's weights and
    config, the device and the forward's code"""
    return _sha_json({"cases": calib_sha, "source_units": _sha_json(sorted((source_hashes or {}).items())),
                      "adapter": [(adapter or {}).get("weights_sha256"), (adapter or {}).get("config_sha256")],
                      "device": device, "tool": tool_version, "code": code_sha(FORWARD_CODE)})


class Store:
    """the GPTQ arrays of a work directory, by (tensor base name, unit index). spec: {"dir", "keys": {layer: key},
    "recipe"}; a store file whose key is not the current job's is refused (review H1)"""

    def __init__(self, spec):
        self.d, self.keys, self.recipe = spec["dir"], {int(k): v for k, v in spec["keys"].items()}, spec["recipe"]
        self.S = {}

    def parts(self, bname, i):
        L = int(_LAYER.search(bname).group(1))
        if L not in self.S:
            p = os.path.join(self.d, f"L{L:02d}.safetensors")
            if L not in self.keys:
                raise ValueError(f"{store_name(bname, i, '')}: layer {L} is not in the GPTQ job")
            got = (read_header(p)[1] or {}).get("key") if os.path.isfile(p) else None
            if got != self.keys[L]:
                raise ValueError(f"{p}: GPTQ store of another job (key {str(got)[:12]}, this job {self.keys[L][:12]}): "
                                 "stale codes are never used")
            self.S[L] = Source(p)
        S = self.S[L]
        out = {}
        for suf in QSUF + (".qerr",):
            n = store_name(bname, i, suf)
            if n in S:
                out[suf] = S.get(n)
        if ".weight_packed" not in out or ".qerr" not in out:
            raise ValueError(f"{store_name(bname, i, '')}: no GPTQ codes in {self.d} (the GPTQ step did not run for it)")
        return out

    def close(self):
        for S in self.S.values():
            S.close()
        self.S = {}


# ---------------------------------------------------------------- the work directory (review M5)
def work_problem(work):
    """None when work can be used (missing, empty, or marked as a qengine-convert quality work directory), else why"""
    if not os.path.exists(work):
        return None
    if not os.path.isdir(work):
        return f"--work {work} is a file"
    if os.path.isfile(os.path.join(work, MARKER)) or not os.listdir(work):
        return None
    return (f"--work {work} is not empty and not a qengine-convert work directory (no {MARKER}): pick a new or empty "
            "directory (the run deletes what it writes there)")


def _marker(work):
    with open(os.path.join(work, MARKER), encoding="utf-8") as f:
        return json.load(f)


def claim_work(work, files=()):
    """mark work as ours (new or empty, or already marked) and add `files` (relative paths) to its list"""
    p = work_problem(work)
    if p:
        raise ValueError(p)
    created = not os.path.exists(work)
    os.makedirs(work, exist_ok=True)
    mp = os.path.join(work, MARKER)
    m = _marker(work) if os.path.isfile(mp) else {"what": "qengine-convert --mode quality work directory", "files": [],
                                                  "created": created}
    have = set(m["files"])
    m["files"] += [f for f in files if f not in have]
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=0)
    os.replace(mp + ".tmp", mp)


def clean_work(work):
    """remove the files the marker lists (only those), the run's directories when empty, the marker, the directory
    when empty; returns the paths left behind"""
    if not os.path.isfile(os.path.join(work, MARKER)):
        return [work]
    files = _marker(work)["files"]
    for f in files:
        p = os.path.join(work, f)
        if os.path.isfile(p) or os.path.islink(p):
            os.remove(p)
    for d in sorted({os.path.dirname(f) for f in files if os.path.dirname(f)}, key=len, reverse=True):
        try:
            os.rmdir(os.path.join(work, d))
        except OSError:
            pass
    created = _marker(work).get("created", True)
    os.remove(os.path.join(work, MARKER))
    if not created:  # (a directory the user made stays, emptied of our files)
        return []
    try:
        os.rmdir(work)
    except OSError:
        return sorted(os.listdir(work))
    return []


def work_files(nl, ple_layers):
    """every path (relative to the work directory) the forward, the GPTQ step and run_steps may write"""
    fs = [f"{ROWS_DIR}/{n}" for n in ("seqs.json", "trunk.pt", "trunk.pt.tmp", "calib.done")]
    for L in range(nl):
        fs += [f"{ROWS_DIR}/moe_L{L:02d}.bf16", f"{ROWS_DIR}/moe_L{L:02d}.bf16.tmp"]
        if L in ple_layers:
            fs += [f"{ROWS_DIR}/ple_L{L:02d}.bf16", f"{ROWS_DIR}/ple_L{L:02d}.bf16.tmp"]
        fs += [f"{STORE_DIR}/L{L:02d}.safetensors", f"{STORE_DIR}/L{L:02d}.safetensors.tmp",
               f"{STORE_DIR}/L{L:02d}.safetensors.json"]
    return fs + ["gptq_job.json", "gptq_job.stats.json", "forward.log", "gptq.log"]


# ---------------------------------------------------------------- the GPTQ step (runs in the torch Python)
def _rows(path, k):
    import torch
    a = np.fromfile(path, dtype=np.int16)
    if a.size % k:
        raise ValueError(f"{path}: {a.size} values, not rows of {k}")
    return torch.from_numpy(a).view(torch.bfloat16).reshape(-1, k)


def store_key(job, L):
    """the content key of one layer's store file (review H1 / L7)"""
    j = {k: job.get(k) for k in ("x_key", "hessian", "device", "code", "view")}
    j["recipe"] = G.RECIPES[job["recipe"]].ident()
    j["units"] = sorted((u["bname"], -1 if u["i"] is None else u["i"], u["fmt"], u["sdt"]) for u in job["layers"][str(L)])
    j["store_version"] = STORE_VERSION
    return _sha_json(j)


def _finite_rows(x, what, L):
    import torch
    if not bool(torch.isfinite(x).all()):  # (review L1)
        bad = int((~torch.isfinite(x)).any(-1).nonzero()[0, 0])
        raise ValueError(f"layer {L} of the source produces non-finite {what} activations (row {bad} of the "
                         "calibration rows): a diverged fine-tune or a bf16 overflow")


def run_job(path, log=print):
    """the GPTQ step of a job file (written by convert): per layer one store file with the stored arrays of its
    requantized-gptq units and their errors; a layer whose store file carries the same key is skipped"""
    import torch
    from .delta import decode_parts
    from .srcview import View, unit_f32
    job = json.load(open(path))
    rec = G.RECIPES[job["recipe"]]
    dev = torch.device(job["device"])
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    if dev.type == "cuda" and rec.host_threads:  # (the recipe's host thread count: part of bit identity on a GPU)
        torch.set_num_threads(rec.host_threads)
    elif job.get("threads"):
        torch.set_num_threads(job["threads"])
    os.makedirs(job["out"], exist_ok=True)
    V = View(job["view"])
    H = job["hidden"]
    host = torch.device("cpu")
    shipped = None
    if job["hessian"] == "shipped":  # (R6: --hessians FILE: the base's layer-mean Hessians, no calibration rows)
        from .hessians import Shipped
        shipped = Shipped(job["hfile"])

    def f32(name, e=None, d=dev):
        return torch.from_numpy(np.ascontiguousarray(unit_f32(V, name, e))).to(d)
    stats = {}
    for Ls in sorted(job["layers"], key=int):
        L, units = int(Ls), job["layers"][Ls]
        op = os.path.join(job["out"], f"L{L:02d}.safetensors")
        key = store_key(job, L)
        if os.path.exists(op) and (read_header(op)[1] or {}).get("key") == key and os.path.exists(op + ".json"):
            stats[Ls] = json.load(open(op + ".json"))
            log(f"[gptq] layer {L}: done before (same key)")
            continue
        t0 = time.time()
        if shipped is None:
            xh = _rows(os.path.join(job["x"], f"moe_L{L:02d}.bf16"), H).float()
            _finite_rows(xh, "MoE input", L)
            x = xh.to(dev)
            out, st = {}, {"rows": int(x.shape[0]), "classes": {}}
        else:
            xh = x = None
            out, st = {}, {"rows": None, "hessians": "shipped", "classes": {}}

        def put(us_, Q, S, Hs, W, cnt=None, fb=None, dead=None):
            """units us_ (one per leading index of Q, S, W [n, N, K], Hs [n, K, K]): stored arrays, their output
            error after the spec decode, the fast mode's RTN error on the same Hessian"""
            u0 = us_[0]
            fmt, sdt = u0["fmt"], u0["sdt"]
            parts = G.stored(Q, S, fmt, sdt)
            deq = torch.from_numpy(np.ascontiguousarray(decode_parts(parts, fmt, sdt))).to(W.device)
            err = G.out_err(W, deq, Hs)
            Qr, Sr = G.rtn(W, fmt, sdt)
            pr = G.stored(Qr, Sr, fmt, sdt)
            rerr = G.out_err(W, torch.from_numpy(np.ascontiguousarray(decode_parts(pr, fmt, sdt))).to(W.device), Hs)
            for j, u in enumerate(us_):
                for suf, a in parts.items():
                    v = np.ascontiguousarray(a[j])
                    out[store_name(u["bname"], u["i"], suf)] = (v, "BF16") if suf == ".weight_scale" and sdt == "BF16" \
                        else v
                f_ = bool(fb[j]) if fb is not None else False
                n_ = -1 if cnt is None else int(cnt[j])
                d_ = 0 if dead is None else int(dead[j])
                out[store_name(u["bname"], u["i"], ".qerr")] = np.array([err[j], rerr[j], float(f_), d_, n_], np.float32)
                c = st["classes"].setdefault(u["class"], {"units": 0, "out_err_sum": 0.0, "out_err_max": 0.0,
                                                          "rtn_err_sum": 0.0, "not_below_rtn": 0, "fallback_rtn": 0,
                                                          "dead_cols": 0})
                c["units"] += 1
                c["out_err_sum"] += err[j]
                c["out_err_max"] = max(c["out_err_max"], err[j])
                c["rtn_err_sum"] += rerr[j]
                c["fallback_rtn"] += int(f_)
                c["dead_cols"] += d_
                if not f_ and not (err[j] < rerr[j] or err[j] == rerr[j] == 0.0):
                    c["not_below_rtn"] += 1
        ex = [u for u in units if u["class"] == "routed experts"]
        if ex and shipped is not None:  # one Hessian per layer and projection for every changed expert
            pre = ex[0]["bname"].rsplit(".mlp.experts.", 1)[0] + ".mlp."
            by = {}
            for u in ex:
                by.setdefault(u["i"], {})[u["bname"].rsplit(".", 1)[1]] = u
            es_all = sorted(by)
            hl = {"gate_up_proj": shipped.get(L, "moe_gate_up", dev), "down_proj": shipped.get(L, "moe_down", dev)}
            for b0 in range(0, len(es_all), rec.batch):
                es = es_all[b0:b0 + rec.batch]
                for nm, dmp in (("gate_up_proj", rec.damp["gate_up"]), ("down_proj", rec.damp["down"])):
                    sel = [e for e in es if nm in by[e]]
                    if not sel:
                        continue
                    W = torch.stack([f32(pre + "experts." + nm, e) for e in sel])
                    Hs = hl[nm].unsqueeze(0).expand(len(sel), -1, -1).contiguous()
                    u0 = by[sel[0]][nm]
                    gs = {}
                    Q, S = G.gptq(W, Hs, u0["fmt"], dmp, u0["sdt"], recipe=rec, stats=gs)
                    put([by[e][nm] for e in sel], Q, S, Hs, W, dead=gs["dead"])
            del hl
            ex = []
        if ex:
            pre = ex[0]["bname"].rsplit(".mlp.experts.", 1)[0] + ".mlp."
            Wr = f32(pre + "gate.weight")
            route, Hl, mw2, xs = G.layer_prep(x, Wr, L, nsamp=rec.nsamp, topk=job.get("topk") or G.TOPK,
                                              route_cpu=rec.route_cpu)
            by = {}
            for u in ex:
                by.setdefault(u["i"], {})[u["bname"].rsplit(".", 1)[1]] = u
            es_all = sorted(by)
            ti = route[1]
            cnt_all = {e: int((ti == e).any(-1).sum()) for e in es_all}
            cs = sorted(cnt_all.values())
            st["routed_rows"] = {"changed_experts": len(cs), "min": cs[0], "p10": cs[len(cs) // 10],
                                 "under_" + str(FEW_ROWS): sum(c < FEW_ROWS for c in cs),
                                 "under_floor": sum(c < rec.floor for c in cs), "floor": rec.floor}
            lm = None
            if job["hessian"] == "layer-mean":
                lm = G.layer_mean_hessians(x, route, lambda es: torch.stack([f32(pre + "experts.gate_up_proj", e)
                                                                             for e in es]), job["experts"])
            for b0 in range(0, len(es_all), rec.batch):
                es = es_all[b0:b0 + rec.batch]
                Wgu = torch.stack([f32(pre + "experts.gate_up_proj", e) for e in es])
                if lm is None:
                    Hg, Hd, _ = G.expert_hessians(x, route, Wgu, es, Hl, mw2, xs, prior=rec.prior,
                                                  prior_dn=rec.prior_dn, prior_dn_rows=rec.prior_dn_rows)
                else:
                    Hg = lm[0].unsqueeze(0).expand(len(es), -1, -1).contiguous()
                    Hd = lm[1].unsqueeze(0).expand(len(es), -1, -1).contiguous()
                for nm, W, Hs, dmp in (("gate_up_proj", Wgu, Hg, rec.damp["gate_up"]),
                                       ("down_proj", None, Hd, rec.damp["down"])):
                    sel = [j for j, e in enumerate(es) if nm in by[e]]
                    if not sel:
                        continue
                    if W is None:
                        W = torch.stack([f32(pre + "experts.down_proj", e) for e in es])
                    u0 = by[es[sel[0]]][nm]
                    full = len(sel) == len(es)  # (the whole batch: the official grouping, bit for bit)
                    Wq, Hq = (W, Hs) if full else (W[sel], Hs[sel])
                    gs = {}
                    Q, S = G.gptq(Wq, Hq, u0["fmt"], dmp, u0["sdt"], recipe=rec, stats=gs)
                    cnt = [cnt_all[es[j]] for j in sel]
                    fb = [c < rec.floor for c in cnt]
                    for k, low in enumerate(fb):  # (starved experts: the fast mode's RTN, as q35_gptq --floor)
                        if low:
                            Qr, Sr = G.rtn(Wq[k:k + 1].to(host), u0["fmt"], u0["sdt"])
                            Q[k], S[k] = Qr[0].to(Q.device), Sr[0].to(S.device)
                    put([by[es[j]][nm] for j in sel], Q, S, Hq, Wq, cnt=cnt, fb=fb, dead=gs["dead"])
            del route, Hl, xs
        sh = [u for u in units if u["class"] == "shared expert"]
        pl = [u for u in units if u["class"] == "PLE key / value proj"]
        dd = host if rec.dense_cpu else dev  # (q35_gptq / qfn_gptq: shared expert and PLE on the host)
        if sh:
            xd = xh if rec.dense_cpu else x
            pre = sh[0]["bname"].rsplit(".mlp.shared_expert.", 1)[0] + ".mlp."
            Wg, Wu = f32(pre + "shared_expert.gate_proj.weight", d=dd), f32(pre + "shared_expert.up_proj.weight", d=dd)
            if shipped is None:
                Hm, Hsd = G.shared_hessians(xd, Wg, Wu, f32(pre + "shared_expert_gate.weight", d=dd))
            else:
                Hm = shipped.get(L, "shared_gate_up", dd)
                Hsd = shipped.get(L, "shared_down", dd) if any(not u["bname"].endswith("gate_up_proj") for u in sh) \
                    else None
            for u in sh:
                if u["bname"].endswith("gate_up_proj"):
                    W, Hs = torch.cat([Wg, Wu]).unsqueeze(0), Hm.unsqueeze(0)
                else:
                    W, Hs = f32(u["units"][0][0], d=dd).unsqueeze(0), Hsd.unsqueeze(0)
                gs = {}
                Q, S = G.gptq(W, Hs, u["fmt"], rec.damp["shared"], u["sdt"], recipe=rec, stats=gs)
                put([u], Q, S, Hs, W, dead=gs["dead"])
            del Hm, Hsd
        if pl:
            if shipped is None:
                xp = _rows(os.path.join(job["x"], f"ple_L{L:02d}.bf16"), job["ple_dim"]).float()
                _finite_rows(xp, "PLE input", L)
                xp = xp.to(dd)
                Hp = G.hess(xp).unsqueeze(0)
            else:
                xp, Hp = None, shipped.get(L, "ple_kv", dd).unsqueeze(0)
            for u in pl:
                W = f32(u["units"][0][0], d=dd).unsqueeze(0)
                gs = {}
                Q, S = G.gptq(W, Hp, u["fmt"], rec.damp["ple"], u["sdt"], recipe=rec, stats=gs)
                put([u], Q, S, Hp, W, dead=gs["dead"])
            del xp, Hp
        del x, xh
        for c in st["classes"].values():
            c["out_err_mean"] = c.pop("out_err_sum") / max(c["units"], 1)
            c["rtn_err_mean"] = c.pop("rtn_err_sum") / max(c["units"], 1)
        st["seconds"] = round(time.time() - t0, 1)
        save_file(out, op + ".tmp", metadata={"key": key, "recipe": rec.name})
        with open(op + ".json", "w") as f:
            json.dump(st, f)
        os.replace(op + ".tmp", op)
        stats[Ls] = st
        log(f"[gptq] layer {L}: {sum(c['units'] for c in st['classes'].values())} units, {st['seconds']} s")
    V.close()
    if shipped is not None:
        shipped.close()
    return stats


def summary(stats):
    """per class over the layers: units, mean / max relative output error tr(dW H dW^T) / tr(W H W^T) of the stored
    codes, the fast mode's RTN mean on the same Hessians, units not below RTN, RTN fallbacks, dead columns; routed
    rows of the changed experts (min, p10, under 64)"""
    agg, rr = {}, {"min": None, "p10_min": None, "under_" + str(FEW_ROWS): 0, "under_floor": 0}
    for st in stats.values():
        for cls, c in st["classes"].items():
            a = agg.setdefault(cls, {"units": 0, "sum": 0.0, "rsum": 0.0, "out_err_max": 0.0, "not_below_rtn": 0,
                                     "fallback_rtn": 0, "dead_cols": 0})
            a["units"] += c["units"]
            a["sum"] += c["out_err_mean"] * c["units"]
            a["rsum"] += c.get("rtn_err_mean", 0.0) * c["units"]
            a["out_err_max"] = max(a["out_err_max"], c["out_err_max"])
            for k in ("not_below_rtn", "fallback_rtn", "dead_cols"):
                a[k] += c.get(k, 0)
        r = st.get("routed_rows")
        if r:
            rr["min"] = r["min"] if rr["min"] is None else min(rr["min"], r["min"])
            rr["p10_min"] = r["p10"] if rr["p10_min"] is None else min(rr["p10_min"], r["p10"])
            rr["under_" + str(FEW_ROWS)] += r["under_" + str(FEW_ROWS)]
            rr["under_floor"] += r["under_floor"]
    for a in agg.values():
        a["out_err_mean"] = round(a.pop("sum") / max(a["units"], 1), 6)
        a["rtn_err_mean"] = round(a.pop("rsum") / max(a["units"], 1), 6)
        a["out_err_max"] = round(a["out_err_max"], 6)
    if rr["min"] is not None:
        agg["routed rows of changed experts"] = rr
    return agg


def gptq_main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="qengine-convert _gptq")
    ap.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    st = run_job(a.job, log=lambda *x: print(*x, flush=True))
    with open(os.path.splitext(a.job)[0] + ".stats.json", "w") as f:
        json.dump(st, f)
    return 0


__all__ = ["GPTQ_CLASSES", "calibrated", "gptq_units", "Store", "run_job", "summary", "gptq_main", "store_name",
           "store_key", "forward_key", "claim_work", "clean_work", "work_problem", "work_files"]


# ---------------------------------------------------------------- the steps, driven from convert()
def _forward(cmd, logp, env):
    """the calibration forward as a child process group (tests replace FORWARD with a stand-in)"""
    from . import report as R
    return R._run(cmd, logp, env=env, timeout=None)


FORWARD = _forward


def ref_python(opts):
    """the Python with torch + transformers (qwen4 modules) that runs the forward and GPTQ"""
    return opts.get("ref_python") or os.path.join(ROOT, ".venv-ref", "bin", "python")


def _torch_env(py, device):
    """the child environment: the torch build's own lib dir (its CUDA linalg library) and the NVIDIA wheels next to it
    (site-packages/nvidia/*/lib: cuDNN, cuBLAS, ...) first, ahead of an inherited LD_LIBRARY_PATH that may name another
    cuDNN (a mismatch aborts the forward's GPU convolutions: found by the R6 review-fix gate); the GPU by PCI order"""
    import subprocess
    env = dict(os.environ)
    r = subprocess.run([py, "-I", "-c", "import glob, os, torch; d = os.path.dirname(torch.__file__); "
                        "print(os.pathsep.join([os.path.join(d, 'lib')] + sorted(glob.glob(os.path.join("
                        "os.path.dirname(d), 'nvidia', '*', 'lib')))))"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"{py}: no torch ({(r.stderr or '').strip()[-300:]})")
    lib = r.stdout.strip().splitlines()[-1]
    env["LD_LIBRARY_PATH"] = lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if device.startswith("cuda"):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1] if ":" in device else "0"
    return env


MAX_CASE_TOKENS = 8192  # (review L6) the forward's eager attention holds a T x T fp32 mask per case


def calib_info(path, vocab=None, maxlen=MAX_CASE_TOKENS):
    """(cases, tokens, record or None) of a calibration case file; ValueError when it is not one: every case needs an
    id and 1..maxlen integer token ids in [0, vocab) (review L6)"""
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    if not isinstance(cases, list) or not cases or not all(isinstance(c, dict) and isinstance(c.get("token_ids"), list)
                                                           and c.get("id") for c in cases):
        raise ValueError(f"{path}: not a calibration case file ([{{id, token_ids}}], e.g. qengine-convert calib build)")
    for c in cases:
        t = c["token_ids"]
        if not 1 <= len(t) <= maxlen:
            raise ValueError(f"{path}: case {c['id']!r} has {len(t)} tokens (1 to {maxlen} per case: split long "
                             "documents)")
        if not all(type(i) is int for i in t) or (vocab and not all(0 <= i < vocab for i in t)) or min(t) < 0:
            raise ValueError(f"{path}: case {c['id']!r} has token ids that are not integers in [0, "
                             f"{vocab or 'vocab'}) (another tokenizer?)")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError(f"{path}: case ids are not unique")
    from .calib import record_path, sha_file
    rp = record_path(path)
    rec = None
    if os.path.isfile(rp):
        with open(rp, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("cases_sha256") != sha_file(path):
            rec = dict(rec, stale="the record's cases_sha256 is not this file's: the record describes another build")
    return len(cases), sum(len(c["token_ids"]) for c in cases), rec


def _last_error(logp):
    """': <the child's last error line>' (a traceback's final line or a SystemExit text), or ''"""
    try:
        with open(logp, encoding="utf-8", errors="replace") as f:
            lines = [x.strip() for x in f.read().splitlines()[-40:] if x.strip()]
    except OSError:
        return ""
    for x in reversed(lines):
        if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", x) or x.startswith("calib:"):
            return ": " + x[:400]
    return ""


def run_steps(P, data, opts, log=print):
    """the calibration forward and the GPTQ step for the plan's requantized-gptq units -> (store spec or None,
    record)"""
    from . import delta, report as R
    man, D = data["manifest"], data["D"]
    jobs = gptq_units(man, D, delta.unit_state)
    q = data["quality"]
    rcp = G.RECIPES[q["recipe"]]
    rec = {"calibration": q["calib_record"], "device": q["device"], "hessian": q["hessian"],
           "recipe": dict(rcp.ident(), act_order=True, group=G.G,
                          hessian_inputs="BF16 trunk of the source (not the quantized model)" if q["hessian"] != "shipped"
                          else "the base's BF16 trunk, measured once (shipped layer-mean Hessians)")}
    if q["hessian"] == "shipped":
        rec["hessians"] = q.get("hessians_record")
    if not jobs:
        rec["note"] = "no calibrated unit to quantize (nothing changed in those classes)"
        return None, rec
    work = q["work"]
    nl = max(jobs) + 1
    claim_work(work, work_files(nl, q.get("ple_layers") or ()))
    py = ref_python(opts)
    dev = q["device"]
    env = _torch_env(py, dev)
    cdev = "cuda:0" if dev.startswith("cuda") else "cpu"
    xdir, gdir = os.path.join(work, ROWS_DIR), os.path.join(work, STORE_DIR)
    fkey = q["forward_key"]
    shipped = q["hessian"] == "shipped"
    fwd = None if shipped else [py, "-I", os.path.join(TOOLS, "q35_reference.py"), "calib", "--cases", q["calib"],
                                "--out", xdir, "--src", P.src, "--device", cdev, "--layers", str(nl), "--key", fkey]
    if opts.get("lora") and fwd:
        fwd += ["--lora", opts["lora"]]
    if opts.get("threads") and fwd:
        fwd += ["--threads", str(opts["threads"])]
    job = {"view": data["view"], "x": None if shipped else xdir, "out": gdir, "device": cdev, "hessian": q["hessian"],
           "hfile": q.get("hessians"),
           "hidden": q["hidden"], "ple_dim": q["ple_dim"], "experts": q["experts"], "topk": q["topk"],
           "threads": opts.get("threads"), "recipe": rcp.name, "x_key": fkey, "code": code_sha(GPTQ_CODE),
           "layers": {str(L): u for L, u in sorted(jobs.items())}}
    keys = {L: store_key(job, L) for L in jobs}
    jp = os.path.join(work, "gptq_job.json")
    lock = R.GpuLock(opts.get("gpu_lock") or os.path.join(ROOT, ".gpu.lock"), opts.get("llama_swap"), "wait") \
        if dev.startswith("cuda") else None
    with R._Signals():
        if lock:
            lock.__enter__()
        t0 = time.time()  # (after the lock: the record's seconds are work, not waiting)
        try:
            if shipped:
                log(f"quality: shipped layer-mean Hessians {os.path.basename(q['hessians'])} (no calibration forward)")
                done = {"rows": q["calib_tokens"]}
            else:
                log(f"quality: calibration forward ({q['calib_cases']} sequences, {q['calib_tokens']} tokens, layers "
                    f"0-{nl - 1}, {dev}) -> {xdir}")
                rc = FORWARD(fwd, os.path.join(work, "forward.log"), env)
                if rc != 0:
                    raise RuntimeError(f"the calibration forward failed (exit {rc})"
                                       f"{_last_error(os.path.join(work, 'forward.log'))}: see "
                                       f"{os.path.join(work, 'forward.log')}")
                with open(os.path.join(xdir, "calib.done")) as f:
                    done = json.load(f)
                if done.get("key") != fkey or done.get("layers", 0) < nl:
                    raise RuntimeError(f"{os.path.join(xdir, 'calib.done')}: rows of another forward (key / layers "
                                       "differ)")
                rec["forward_seconds"] = round(time.time() - t0, 1)
            with open(jp, "w") as f:
                json.dump(job, f)
            t1 = time.time()
            log(f"quality: GPTQ of {sum(len(v) for v in jobs.values())} units in {len(jobs)} layers ({dev}, recipe "
                f"{rcp.name}) -> {gdir}")
            rc = R._run([py, "-I", os.path.join(TOOLS, "qengine_convert.py"), "_gptq", "--job", jp],
                        os.path.join(work, "gptq.log"), env=env, timeout=None)
            if rc != 0:
                raise RuntimeError(f"the GPTQ step failed (exit {rc}){_last_error(os.path.join(work, 'gptq.log'))}: "
                                   f"see {os.path.join(work, 'gptq.log')}")
            rec["gptq_seconds"] = round(time.time() - t1, 1)
        finally:
            if lock:
                lock.__exit__(None, None, None)
    with open(os.path.splitext(jp)[0] + ".stats.json") as f:
        rec["gptq"] = summary(json.load(f))
    rec["units"] = sum(len(v) for v in jobs.values())
    rec["calibration_rows"] = done.get("rows")
    rec["work"] = os.path.basename(os.path.normpath(work))
    return {"dir": gdir, "keys": {str(k): v for k, v in keys.items()}, "recipe": rcp.name}, rec
