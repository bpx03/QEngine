"""`qengine-convert verify DIR`: format conformance of a QEngine checkpoint directory against docs/formats.md, with the
reference decoders of spec.py. CPU, numpy; reads headers of every file and the values of sampled tensors (--full:
every quantized tensor whole: every layer, every expert, every row, every n-gram shard, the MTP INT4 copy).

What is checked (each finding names the file / tensor and the rule):
* family from config.json (27B: qwen3_5; Flash-Next: qwen4_exp; Qwen4-35B-A3B: qwen4_moe) and its dimensions;
* the file set the engine opens (27B: model.safetensors [+ model_mtp.safetensors]; Flash family: every *.safetensors
  not starting with "mtp" is one tensor store, mtp.safetensors + mtp-int4.safetensors the MTP store; converter
  assets qengine_*.safetensors are not checkpoint files: left out, a warning when one sits in the root), readable
  headers, no dangling links; a name in two files of one store must carry the same dtype, shape and bytes;
* model.safetensors.index.json (Flash family): every tensor of the trunk store is listed, every entry names a file
  that holds it;
* every quantized tensor: INT4 / INT8 / NF4 / kf / INT6 container dtypes and shapes against the config, the scale
  dtype of its class, the tag tables bit for bit, weight_shape where present; sampled values decode finite with the
  reference decoders (INT8 levels within -127..127);
* layer rules of the Flash family (the engine's nf4_layer_format): one expert format per layer and per checkpoint,
  a BF16 shared expert only next to NF4 / kf / INT6 experts, kf experts need the BF16 shared expert; NF4 / kf / INT6
  experts, a BF16 shared expert and BF16 PLE key / value are Qwen4-35B-A3B only (errors in a Flash-Next checkpoint);
  GDN projections and PLE key / value have the config's shapes, in_proj_qkv and in_proj_z share one form (both INT4,
  both INT8 or both BF16), PLE key / value exist on layer 1; every tensor that is not a quantized container is BF16;
* the 27B: every layer projection the engine runs quantized is present, one width (INT4 or INT8) per checkpoint;
* side files: the n-gram INT8 table (128 shards U8 [rows, D + 2]), token_rank.bin (distinct ids < vocabulary),
  expert_prior.bin (exactly layers x experts float32), cold_experts.json, qengine_convert.json format_version.
"""
import json
import math
import os

import numpy as np

from . import spec
from .families import Qwen38_27B, Qwen4_35B, QwenFlashNext
from .sources import Refused
from .st import ASSET_DIR, ESIZE, NP, FormatError, Source, is_asset, read_header, tensor_files

P = "model.language_model."


class Report:
    def __init__(self, log=print):
        self.errors, self.warnings, self.notes, self.checks, self.log = [], [], [], 0, log

    def ok(self, what):
        self.checks += 1

    def err(self, msg):
        self.checks += 1
        self.errors.append(msg)
        self.log(f"ERROR {msg}")

    def warn(self, msg):
        self.warnings.append(msg)
        self.log(f"warn  {msg}")

    def note(self, msg):
        self.notes.append(msg)
        self.log(f"      {msg}")

    def check(self, cond, msg):
        if cond:
            self.ok(msg)
        else:
            self.err(msg)
        return cond


def family_of(cfg):
    """(family object, text config) from config.json, or (None, reason)"""
    t = cfg.get("text_config") or cfg
    mt = str(cfg.get("model_type") or t.get("model_type") or "")
    if mt.startswith("qwen4_moe"):
        return Qwen4_35B(), t
    if mt.startswith("qwen4_exp"):
        return QwenFlashNext(), t
    if mt.startswith("qwen3_5"):
        return Qwen38_27B(), t
    return None, f"model_type {mt!r} is not a family QEngine checkpoints are defined for (qwen3_5, qwen4_exp, qwen4_moe)"


class Store:
    """the engine's view of a set of files: name -> (file, header entry); duplicate names must be byte-identical"""

    def __init__(self, d, files, R, label):
        self.d, self.files, self.where, self.info, self.base = d, [], {}, {}, {}
        self.src = {}
        for fn in files:
            p = os.path.join(d, fn)
            if os.path.islink(p) and not os.path.exists(p):
                R.err(f"{fn}: dangling link to {os.readlink(p)}")
                continue
            try:
                h, _, base = read_header(p)
            except (FormatError, OSError) as ex:
                R.err(f"{fn}: unreadable safetensors header ({ex})")
                continue
            self.files.append(fn)
            self.base[fn] = base
            for k, v in h.items():
                if k in self.where:
                    a = self.info[k]
                    same = a["dtype"] == v["dtype"] and a["shape"] == v["shape"] and \
                        _same_bytes(self._raw(self.where[k], a), self._raw(fn, v))
                    R.check(same, f"{label}: {k} is in {self.where[k]} and {fn} with different "
                                  f"{'bytes' if a['dtype'] == v['dtype'] and a['shape'] == v['shape'] else 'dtype / shape'} "
                                  "(the engine refuses a duplicate that differs)")
                    continue
                self.where[k], self.info[k] = fn, v
        R.ok(label)

    def _src(self, fn):
        if fn not in self.src:
            self.src[fn] = Source(os.path.join(self.d, fn))
        return self.src[fn]

    def _raw(self, fn, v):
        S = self._src(fn)
        o0, o1 = v["data_offsets"]
        return memoryview(S._map(fn))[S.base[fn] + o0:S.base[fn] + o1]

    def __contains__(self, k):
        return k in self.where

    def dtype(self, k):
        return self.info[k]["dtype"]

    def shape(self, k):
        return tuple(self.info[k]["shape"])

    def get(self, k):
        return self._src(self.where[k]).get(k)

    def head(self, k, n):
        """the first n entries along axis 0, read from the mapped file (no copy of the whole tensor)"""
        return self.rows(k, 0, n)

    def rows(self, k, a, b):
        """entries a..b along axis 0, read from the mapped file"""
        fn, v = self.where[k], self.info[k]
        shp = v["shape"]
        if not shp:
            a, b = 0, 1
        else:
            a, b = min(a, shp[0]), min(b, shp[0])
        row = (math.prod(shp[1:]) if shp else 1) * ESIZE[v["dtype"]]
        S = self._src(fn)
        o0 = v["data_offsets"][0]
        m = memoryview(S._map(fn))[S.base[fn] + o0 + a * row:S.base[fn] + o0 + b * row]
        return np.frombuffer(m, dtype=NP[v["dtype"]]).reshape([b - a] + list(shp[1:])).copy()

    def chunks(self, k, full, n_sample, step=8):
        """(full) every entry along axis 0 in chunks of `step`, else the first n_sample"""
        n = self.shape(k)[0] if self.shape(k) else 1
        if not full:
            yield 0, min(n_sample, n)
            return
        for a in range(0, n, step):
            yield a, min(a + step, n)

    def close(self):
        for S in self.src.values():
            S.close()


def _same_bytes(a, b, chunk=1 << 24):
    """two memoryviews compared in chunks (a duplicated 405 MB n-gram shard is not copied whole: review L10)"""
    if len(a) != len(b):
        return False
    return all(bytes(a[o:o + chunk]) == bytes(b[o:o + chunk]) for o in range(0, len(a), chunk))


def _finite(R, name, a):
    a = np.asarray(a)
    return R.check(np.isfinite(a).all(), f"{name}: decoded values not finite")


# ---------------------------------------------------------------- per-class checks
def check_int4(R, T, base, N, K, sdt, stacked=None, sample=False, full=False):
    """INT4 g128 module (2-D, or stacked [E, N, K]): container shapes / dtypes, a decoded sample (full: every expert and
    row)"""
    pk, sc = base + ".weight_packed", base + ".weight_scale"
    lead = (stacked,) if stacked else ()
    if not R.check(pk in T and sc in T, f"{base}: weight_packed / weight_scale missing"):
        return False
    ok = R.check(T.dtype(pk) == "I32" and T.shape(pk) == lead + (N, K // 8),
                 f"{pk}: {T.dtype(pk)} {list(T.shape(pk))}, I32 {list(lead + (N, K // 8))} expected")
    ok &= R.check(T.dtype(sc) == sdt and T.shape(sc) == lead + (N, K // spec.GROUP),
                  f"{sc}: {T.dtype(sc)} {list(T.shape(sc))}, {sdt} {list(lead + (N, K // spec.GROUP))} expected")
    if ok and full:
        good = True
        for a, b in T.chunks(pk, True, 0, 8 if stacked else 4096):
            p, s = T.rows(pk, a, b), T.rows(sc, a, b)
            good &= bool(np.isfinite(spec.int4_g128(p, s, sdt)).all())
        R.check(good, f"{base}: decoded values not finite (full decode)")
    elif ok and sample:
        p, s = (T.head(pk, 2), T.head(sc, 2)) if stacked else (T.head(pk, 64), T.head(sc, 64))
        _finite(R, base, spec.int4_g128(p[..., :64, :], s[..., :64, :], sdt))
        _finite(R, sc, spec._group_scale(s, sdt))
    return ok


def check_lut4(R, T, base, N, K, E, tag_bits, sample=False, full=False):
    pk, sc = base + ".weight_packed", base + ".weight_scale"
    ok = R.check(T.dtype(pk) == "I32" and T.shape(pk) == (E, N, K // 8) and T.dtype(sc) == "F16"
                 and T.shape(sc) == (E, N, K // spec.GROUP),
                 f"{base}: NF4 / kf container I32 [{E}, {N}, {K // 8}] + F16 [{E}, {N}, {K // spec.GROUP}] expected, got "
                 f"{T.dtype(pk)} {list(T.shape(pk))} + {T.dtype(sc)} {list(T.shape(sc))}")
    if ok and full:
        R.check(all(bool(np.isfinite(spec.lut4_g128(T.rows(pk, a, b), T.rows(sc, a, b), tag_bits)).all())
                    for a, b in T.chunks(pk, True, 0)), f"{base}: decoded values not finite (full decode)")
    elif ok and sample:
        _finite(R, base, spec.lut4_g128(T.head(pk, 2)[:, :64], T.head(sc, 2)[:, :64], tag_bits))
    return ok


def check_int6(R, T, base, N, K, E, sample=False, full=False):
    pk, hi, sc = base + ".weight_packed", base + ".weight_hi", base + ".weight_scale"
    ok = R.check(T.dtype(pk) == "I32" and T.shape(pk) == (E, N, K // 8) and hi in T and T.dtype(hi) == "I32"
                 and T.shape(hi) == (E, N, K // 16) and T.dtype(sc) == "F16" and T.shape(sc) == (E, N, K // spec.GROUP),
                 f"{base}: INT6 container I32 [{E}, {N}, {K // 8}] + I32 weight_hi [{E}, {N}, {K // 16}] + F16 scale "
                 f"[{E}, {N}, {K // spec.GROUP}] expected")
    if ok and full:
        R.check(all(bool(np.isfinite(spec.int6_g128(T.rows(pk, a, b), T.rows(hi, a, b), T.rows(sc, a, b))).all())
                    for a, b in T.chunks(pk, True, 0)), f"{base}: decoded values not finite (full decode)")
    elif ok and sample:
        _finite(R, base, spec.int6_g128(T.head(pk, 2)[:, :64], T.head(hi, 2)[:, :64], T.head(sc, 2)[:, :64]))
    return ok


def check_int8_gdn(R, T, base, N, K, sample=False, full=False):
    w, sc = base + ".weight", base + ".weight_scale"
    ok = R.check(T.dtype(w) == "I8" and T.shape(w) == (N, K) and sc in T and T.dtype(sc) == "BF16"
                 and T.shape(sc) == (N, K // spec.GROUP),
                 f"{base}: INT8 g128 I8 [{N}, {K}] + BF16 scale [{N}, {K // spec.GROUP}] expected")
    if ok and (sample or full):
        q = T.head(w, N if full else 256)
        R.check(int(q.min()) >= -127, f"{w}: level -128 (the INT8 levels are -127..127)")
        _finite(R, base, spec.int8_g128_gdn(q, T.head(sc, N if full else 256), "BF16"))
    return ok


def _bf16(R, T, n, shape):
    return R.check(n in T and T.dtype(n) == "BF16" and T.shape(n) == shape,
                   f"{n}: BF16 {list(shape)} expected" + (f", got {T.dtype(n)} {list(T.shape(n))}" if n in T else " (missing)"))


# ---------------------------------------------------------------- families
def verify_27b(R, d, fam, t, samples, full):
    if not R.check(os.path.exists(os.path.join(d, "model.safetensors")), "model.safetensors missing (the 27B engine reads "
                                                                          "one file)"):
        return
    T = Store(d, ["model.safetensors"], R, "model.safetensors")
    H, I_ = t["hidden_size"], t["intermediate_size"]
    nq, nkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    lk, lv = t["linear_num_key_heads"] * t["linear_key_head_dim"], t["linear_num_value_heads"] * t["linear_value_head_dim"]
    dims = {"self_attn.q_proj": (2 * nq * hd, H), "self_attn.k_proj": (nkv * hd, H), "self_attn.v_proj": (nkv * hd, H),
            "self_attn.o_proj": (H, nq * hd), "linear_attn.in_proj_qkv": (2 * lk + lv, H), "linear_attn.in_proj_z": (lv, H),
            "linear_attn.out_proj": (H, lv), "mlp.gate_proj": (I_, H), "mlp.up_proj": (I_, H), "mlp.down_proj": (H, I_)}
    mods = fam.modules(t)
    bits, n = set(), 0
    step = 1 if full else max(1, len(mods) // max(1, samples))
    for i, m in enumerate(mods):
        N, K = dims[".".join(m.split(".")[-2:])]
        pk, sc, ws = m + ".weight_packed", m + ".weight_scale", m + ".weight_shape"
        if not R.check(pk in T and sc in T, f"{m}: weight_packed / weight_scale missing (the 27B engine runs it quantized)"):
            continue
        b = T.shape(pk)[-1] * 32 // K if len(T.shape(pk)) == 2 else 0
        bits.add(b)
        ok = R.check(T.dtype(pk) == "I32" and T.shape(pk) == (N, K * b // 32) and b in (4, 8),
                     f"{pk}: {T.dtype(pk)} {list(T.shape(pk))}: I32 [{N}, {K}/8] (INT4) or [{N}, {K}/4] (INT8) expected")
        ok &= R.check(T.dtype(sc) == "BF16" and T.shape(sc) == (N, K // spec.GROUP),
                      f"{sc}: {T.dtype(sc)} {list(T.shape(sc))}, BF16 [{N}, {K // spec.GROUP}] expected")
        if ws in T:
            R.check(T.dtype(ws) == "I64" and [int(x) for x in T.get(ws)] == [N, K], f"{ws}: [{N}, {K}] expected")
        if ok and i % step == 0:
            n += 1
            p, s = (T.get(pk), T.get(sc)) if full else (T.head(pk, 64), T.head(sc, 64))
            _finite(R, m, spec.int4_g128(p, s, "BF16") if b == 4 else spec.int8_g128_27b(p, s, "BF16"))
    R.check(len(bits) <= 1, f"layer projections in {sorted(bits)} bits: the 27B engine reads one width per checkpoint")
    R.note(f"27B: {len(mods)} quantized layer projections, {'/'.join(f'INT{b}' for b in sorted(bits))}, {n} decoded")
    for n_ in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        R.check(n_ in T, f"{n_} missing")
    if os.path.exists(os.path.join(d, "model_mtp.safetensors")):
        M = Store(d, ["model_mtp.safetensors"], R, "model_mtp.safetensors")
        R.check(any(k.startswith("mtp.") for k in M.where), "model_mtp.safetensors holds no mtp.* tensor")
        # [import-mtp-packed] a packed MTP projection: what load_lin's packed path reads (4-bit, BF16 group-128
        # scales, no zero points / g_idx), and each engine group (q / k / v, gate / up) all packed or all BF16
        packed = sorted(k[:-len(".weight_packed")] for k in M.where if k.endswith(".weight_packed"))
        for m in packed:
            pk, sc = m + ".weight_packed", m + ".weight_scale"
            if not R.check(sc in M, f"{m}: weight_scale missing next to weight_packed"):
                continue
            ok = R.check(M.dtype(pk) == "I32" and len(M.shape(pk)) == 2 and M.dtype(sc) == "BF16"
                         and len(M.shape(sc)) == 2 and M.shape(sc)[0] == M.shape(pk)[0]
                         and M.shape(pk)[1] == M.shape(sc)[1] * spec.GROUP // 8,
                         f"{m}: {M.dtype(pk)} {list(M.shape(pk))} + {M.dtype(sc)} {list(M.shape(sc))}: the packed MTP path "
                         f"reads 4-bit I32 [N, K/8] + BF16 [N, K/{spec.GROUP}]")
            R.check(m + ".weight_zero_point" not in M and m + ".weight_g_idx" not in M,
                    f"{m}: zero points / g_idx: the packed MTP path reads symmetric, in-order groups only")
            R.check(m + ".weight" not in M, f"{m}: both BF16 and packed (the engine would take the BF16 one)")
            if ok:
                _finite(R, m, spec.int4_g128(M.get(pk) if full else M.head(pk, 64),
                                             M.get(sc) if full else M.head(sc, 64), "BF16"))
        for grp in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj")):
            got = {g: "mtp.layers.0." + g in packed for g in grp}
            R.check(len(set(got.values())) == 1, f"MTP {' / '.join(grp)}: packed {[g for g in grp if got[g]]}, BF16 the "
                    "rest: the engine loads them as one matrix (all packed or all BF16)")
        if packed:
            R.note(f"27B MTP: {len(packed)} projections packed (4-bit, codes as stored)")
        M.close()
    else:
        R.warn("model_mtp.safetensors missing: the engine drafts without MTP")
    tr = os.path.join(d, "token_rank.bin")
    if os.path.exists(tr):
        check_token_rank(R, tr, t["vocab_size"], min(98304, t["vocab_size"]))
    T.close()


def verify_flash(R, d, fam, t, samples, full):
    try:
        E, H, I_, L = t["num_experts"], t["hidden_size"], t["moe_intermediate_size"], t["num_hidden_layers"]
    except KeyError as ex:
        R.err(f"config.json: {ex.args[0]} missing in the text config")
        return
    SI = t.get("shared_expert_intermediate_size", I_)
    # Qwen4-only formats (the engine's QE_Q35 build): NF4 / kf / INT6 experts, BF16 shared expert, BF16 PLE k / v.
    # A Flash-Next (qwen4_exp) build reads every expert word as INT4 and needs the INT4 shared expert / PLE (review H3)
    q4 = isinstance(fam, Qwen4_35B)
    # GDN / PLE shapes from the config (review M5), not from the tensors themselves
    lk = t.get("linear_num_key_heads", 0) * t.get("linear_key_head_dim", 0)
    lv = t.get("linear_num_value_heads", 0) * t.get("linear_value_head_dim", 0)
    gdn_dims = {"in_proj_qkv": (2 * lk + lv, H), "in_proj_z": (lv, H), "out_proj": (H, lv)}
    RW = t.get("hc_count", 4) * t.get("ple_embed_dim", H)
    ple_dims = {"key_proj": (RW, H), "value_proj": (H, t.get("ple_embed_dim", H))}
    R.check((E, H, I_, L) == (fam.NE, fam.H, fam.I, fam.LAYERS),
            f"config dims experts {E} / hidden {H} / expert width {I_} / layers {L} differ from the {fam.name} engine's "
            f"{fam.NE} / {fam.H} / {fam.I} / {fam.LAYERS}")
    files = tensor_files(d)
    # (review H1 of R6) converter assets belong in qengine-assets/: in the root the engine maps them with the checkpoint
    stray = sorted(f for f in os.listdir(d) if f.endswith(".safetensors") and is_asset(f))
    if stray:
        R.warn(f"{', '.join(stray)} in the checkpoint root: not a checkpoint file (left out of this check), but the "
               f"engine maps every top-level *.safetensors: move it to {ASSET_DIR}/")
    trunk = [f for f in files if not f.startswith("mtp")]
    for need in ["base.safetensors"] + [f"layer-{i:02d}.safetensors" for i in range(L)]:
        if need not in files:
            R.warn(f"{need} missing (the engine scans every *.safetensors; the tensors may live in other files)")
    T = Store(d, trunk, R, "trunk store")
    # index
    ix = os.path.join(d, "model.safetensors.index.json")
    if R.check(os.path.exists(ix), "model.safetensors.index.json missing (server/vision.py resolves tensors through it)"):
        try:
            with open(ix, encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
        except (OSError, ValueError, KeyError) as ex:
            R.err(f"model.safetensors.index.json: unreadable ({ex})")
            wm = {}
        # the engine scans the files; the server resolves only model.visual.* through the index (server/vision.py):
        # a wrong visual entry is an error, any other gap a warning (writers list every tensor)
        miss = [k for k in T.where if k not in wm]
        wrong = []
        for k, f in wm.items():
            if f.startswith("mtp"):
                continue
            if not os.path.exists(os.path.join(d, f)):
                wrong.append((k, f"{k} -> {f} (no such file)"))
            elif k not in T.where:
                wrong.append((k, f"{k} -> {f} (no file holds it)"))
            elif T.where[k] != f:
                try:
                    if k not in read_header(os.path.join(d, f))[0]:
                        wrong.append((k, f"{k} -> {f} (not in that file)"))
                except FormatError:
                    wrong.append((k, f"{k} -> {f} (unreadable)"))
        vis = [w for k, w in wrong if k.startswith("model.visual.")] + [k for k in miss if k.startswith("model.visual.")]
        R.check(not vis, f"index: {len(vis)} model.visual.* entries wrong or missing (the server loads the vision "
                         f"tower through them), e.g. {vis[:3]}")
        if miss:
            R.warn(f"index: {len(miss)} trunk tensors not listed (the engine scans the files; writers list every "
                   f"tensor), e.g. {miss[:2]}")
        if wrong:
            R.warn(f"index: {len(wrong)} entries point nowhere, e.g. {[w for _, w in wrong[:2]]}")
    # per layer
    fmts, ndec = {}, 0
    step = 1 if full else max(1, L // max(1, samples))
    lt = t.get("layer_types") or []
    for li in range(L):
        pre = f"{P}layers.{li}."
        ep, sp = pre + "mlp.experts.", pre + "mlp.shared_expert."
        smp = li % step == 0
        ndec += smp
        tag_n, tag_k = ep + "nf4_levels", ep + "kf_levels"
        i6 = (ep + "gate_up_proj.weight_hi") in T or (ep + "down_proj.weight_hi") in T
        R.check(not (tag_n in T and tag_k in T), f"{ep}: both nf4_levels and kf_levels tags")
        R.check(not (i6 and (tag_n in T or tag_k in T)), f"{ep}: NF4 / kf tag and INT6 high bits")
        if not q4 and (i6 or tag_n in T or tag_k in T):
            R.err(f"{ep}: {'INT6 high bits' if i6 else 'an NF4 / kf tag'} in a Flash-Next checkpoint: NF4 / kf / INT6 "
                  "experts are Qwen4-35B-A3B only (the Flash-Next engine would read the codes as INT4)")
        if i6:
            wf = "int6"
            for nm, N, K in (("gate_up_proj", 2 * I_, H), ("down_proj", H, I_)):
                check_int6(R, T, ep + nm, N, K, E, smp, full)
        elif tag_n in T or tag_k in T:
            tn = tag_n if tag_n in T else tag_k
            want = spec.nf4_tag() if tn == tag_n else spec.kf_tag()
            wf = "nf4" if tn == tag_n else "kf"
            R.check(T.dtype(tn) == "F16" and T.shape(tn) == (16,) and np.array_equal(T.get(tn).view(np.uint16), want),
                    f"{tn}: the level table differs from the engine's (F16 [16] = fp16(8 x level), ascending)")
            for nm, N, K in (("gate_up_proj", 2 * I_, H), ("down_proj", H, I_)):
                check_lut4(R, T, ep + nm, N, K, E, want, smp, full)
        else:
            wf = "int4"
            for nm, N, K in (("gate_up_proj", 2 * I_, H), ("down_proj", H, I_)):
                check_int4(R, T, ep + nm, N, K, "F16", stacked=E, sample=smp, full=full)
        fmts[li] = wf
        sh8 = (sp + "gate_up_proj.weight_packed") not in T and (sp + "gate_proj.weight") in T
        if sh8 and not q4:
            R.err(f"{sp}: a BF16 shared expert in a Flash-Next checkpoint: Qwen4-35B-A3B only (Flash-Next reads "
                  "gate_up_proj.weight_packed)")
        if sh8:
            for nm, shp in (("gate_proj", (SI, H)), ("up_proj", (SI, H)), ("down_proj", (H, SI))):
                _bf16(R, T, sp + nm + ".weight", shp)
        else:
            if R.check((sp + "gate_up_proj.weight_packed") in T, f"{sp}: no shared expert (gate_up_proj.weight_packed or "
                                                                   "gate_proj.weight)"):
                check_int4(R, T, sp + "gate_up_proj", 2 * SI, H, "F16", sample=smp, full=full)
                check_int4(R, T, sp + "down_proj", H, SI, "F16", sample=smp, full=full)
        R.check(not (wf == "int4" and sh8), f"{pre}: a BF16 shared expert (INT8 at load) needs NF4 / kf / INT6 experts")
        R.check(not (wf == "kf" and not sh8), f"{pre}: kf experts need the BF16 shared expert")
        _bf16(R, T, pre + "mlp.gate.weight", (E, H))
        # dense classes: GDN projections (BF16 / INT4 / INT8), PLE k / v (BF16 / INT4)
        if li < len(lt) and lt[li] == "linear_attention":
            form = {}
            for c in ("in_proj_qkv", "in_proj_z", "out_proj"):
                b = pre + "linear_attn." + c
                N, K = gdn_dims[c]
                if b + ".weight_packed" in T:
                    form[c] = "packed"
                    check_int4(R, T, b, N, K, "BF16", sample=smp, full=full)
                elif b + ".weight" in T and T.dtype(b + ".weight") == "I8":
                    form[c] = "i8"
                    check_int8_gdn(R, T, b, N, K, sample=smp, full=full)
                else:
                    form[c] = "bf16"
                    _bf16(R, T, b + ".weight", (N, K))
            # the engine's pairing rule (flash.cu load_layer): in_proj_qkv and in_proj_z both packed, or both unpacked
            # of one kind (BF16 or INT8)
            R.check(form["in_proj_qkv"] == form["in_proj_z"],
                    f"{pre}linear_attn: in_proj_qkv {form['in_proj_qkv']} / in_proj_z {form['in_proj_z']}: the engine "
                    "needs both packed INT4, both INT8 or both BF16")
        for c in ("key_proj", "value_proj"):
            b = pre + "ple." + c
            N, K = ple_dims[c]
            if b + ".weight_packed" in T:
                check_int4(R, T, b, N, K, "BF16", sample=smp, full=full)
            elif li == 1:  # the PLE layer (flash.h PLE_LAYER)
                if R.check(q4 or b + ".weight" not in T, f"{b}: BF16 PLE {c} in a Flash-Next checkpoint: Qwen4-35B-A3B "
                                                          "only (Flash-Next reads weight_packed)"):
                    _bf16(R, T, b + ".weight", (N, K))
    kinds = sorted(set(fmts.values()))
    if "int6" in kinds:
        R.check(fmts.get(0) == "int6" and set(kinds) <= {"int6", "int4"},
                "INT6 layers need an INT6 checkpoint (layer 0 INT6) and no NF4 / kf layers (one expert format per checkpoint)")
    R.note(f"{fam.name}: {L} layers, routed experts {', '.join(f'{k} x {list(fmts.values()).count(k)}' for k in kinds)}; "
           f"{ndec} layers decoded")
    # MTP store
    mfiles = [f for f in ("mtp.safetensors", "mtp-int4.safetensors") if f in files]
    if len(mfiles) < 2:
        R.err(f"{', '.join(sorted({'mtp.safetensors', 'mtp-int4.safetensors'} - set(mfiles)))} missing (the engine opens "
              "both MTP files)")
    if mfiles:
        M = Store(d, mfiles, R, "MTP store (mtp.safetensors + mtp-int4.safetensors)")
        mp = "mtp.layers.0.mlp.experts."
        wrong = [k for k in M.where if M.dtype(k) != "BF16" and not _typed_ok(k, M.dtype(k))]
        R.check(not wrong, f"MTP store: {len(wrong)} tensors not BF16 where the engine reads BF16, e.g. "
                           f"{[(k, M.dtype(k)) for k in wrong[:3]]}")
        if mp + "gate_up_proj.weight_packed" in M:
            check_int4(R, M, mp + "gate_up_proj", 2 * I_, H, "F16", stacked=E, sample=True, full=full)
            check_int4(R, M, mp + "down_proj", H, I_, "F16", stacked=E, sample=True, full=full)
        # (full) the other INT4 tensors of the MTP INT4 copy (shared expert, attention, fc)
        if full:
            for k in sorted(M.where):
                if k.endswith(".weight_packed") and not k.startswith(mp):
                    b = k[:-len(".weight_packed")]
                    if b + ".weight_scale" in M and len(M.shape(k)) == 2:
                        N_, W_ = M.shape(k)
                        check_int4(R, M, b, N_, W_ * 8, M.dtype(b + ".weight_scale"), full=True)
        M.close()
    # n-gram table
    ngq = [k for k in T.where if ".ngram_q8.shard_" in k]
    ngb = [k for k in T.where if ".ngram_embedding.shard_" in k]
    D = spec.NGRAM_D.get(fam.name)
    if ngq:
        bad = [k for k in ngq if T.dtype(k) != "U8" or T.shape(k) != (fam.NGRAM_ROWS, D + 2)]
        R.check(len(ngq) == 128 and not bad, f"n-gram INT8 table: {len(ngq)} shards, {len(bad)} not U8 "
                                             f"[{fam.NGRAM_ROWS}, {D + 2}] (128 shards expected)")
        if not bad and full:  # every shard, every row
            R.check(all(bool(np.isfinite(spec.ngram_rows(T.rows(k, a, b), D)).all())
                        for k in sorted(ngq) for a, b in T.chunks(k, True, 0, 1 << 18)),
                    "n-gram INT8 table: decoded rows not finite (full decode)")
        elif not bad:
            k0 = sorted(ngq)[0]
            _finite(R, k0, spec.ngram_rows(T.head(k0, 4096), D))
        R.note(f"n-gram: INT8 table, {len(ngq)} shards" + (f" (BF16 shards also present: {len(ngb)})" if ngb else ""))
    elif ngb:
        bad = [k for k in ngb if T.dtype(k) != "BF16" or T.shape(k) != (fam.NGRAM_ROWS, D)]
        R.check(len(ngb) == 128 and not bad, f"n-gram BF16 table: {len(ngb)} shards, {len(bad)} not BF16 "
                                             f"[{fam.NGRAM_ROWS}, {D}]")
        R.note(f"n-gram: BF16 table, {len(ngb)} shards")
    else:
        R.err("no n-gram table (ngram_q8.shard_* or ngram_embedding.shard_*)")
    for n_ in (P + "embed_tokens.weight", "lm_head.weight"):
        R.check(n_ in T, f"{n_} missing")
    # (review H1) the engine reads every tensor that is not a quantized container as BF16 without a dtype check
    wrong = [k for k in T.where if T.dtype(k) != "BF16" and not _typed_ok(k, T.dtype(k))]
    R.check(not wrong, f"{len(wrong)} tensors not BF16 where the engine reads BF16, e.g. "
                       f"{[(k, T.dtype(k)) for k in wrong[:3]]}")
    tr = os.path.join(d, "token_rank.bin")
    if os.path.isfile(os.path.join(d, "tokenizer_config.json")) and not os.path.isfile(os.path.join(d, "tokenizer.json")):
        R.warn("tokenizer.json missing: the server does not start on this directory")
    if os.path.exists(tr):
        check_token_rank(R, tr, t["vocab_size"], min(65536, t["vocab_size"]))
    else:
        R.warn("token_rank.bin missing: the engine drafts with the full lm_head")
    ep_ = os.path.join(d, "expert_prior.bin")
    if os.path.exists(ep_):
        R.check(os.path.getsize(ep_) == L * E * 4, f"expert_prior.bin: {os.path.getsize(ep_)} bytes, {L} x {E} float32 "
                                                   f"= {L * E * 4} expected")
    cj = os.path.join(d, "cold_experts.json")
    if os.path.exists(cj):
        try:
            with open(cj, encoding="utf-8") as f:
                c = json.load(f)
            R.check(isinstance(c.get("layers"), list), "cold_experts.json: no layers list")
        except (OSError, ValueError) as ex:
            R.err(f"cold_experts.json: unreadable ({ex})")
    T.close()


def _typed_ok(k, dt):
    """a tensor whose dtype the engine reads as stored (containers, tags, the n-gram INT8 table, PLE index constants)"""
    if k.endswith(".weight_packed") or k.endswith(".weight_hi") or k.endswith(".weight_shape"):
        return dt in ("I32", "I64")
    if k.endswith(".weight_scale"):
        return dt in ("BF16", "F16")
    if k.endswith((".nf4_levels", ".kf_levels")):
        return dt == "F16"
    if ".ngram_q8.shard_" in k:
        return dt == "U8"
    if k.endswith(".weight") and dt == "I8":  # Flash GDN INT8
        return ".linear_attn." in k
    return dt == "I64" and ".ple_embedding." in k


def check_token_rank(R, path, vocab, need):
    n = os.path.getsize(path)
    if not R.check(n % 4 == 0, f"token_rank.bin: {n} bytes, not int32 ids"):
        return
    ids = np.fromfile(path, dtype=np.int32)
    R.check(ids.size >= need and ids.min() >= 0 and ids.max() < vocab and np.unique(ids[:need]).size == min(need, ids.size),
            f"token_rank.bin: {ids.size} ids; at least {need} distinct ids < {vocab} expected")


def verify(d, samples=4, full=False, log=print):
    """check directory d; returns the Report (errors empty = conforms)"""
    R = Report(log)
    cp = os.path.join(d, "config.json")
    if not R.check(os.path.exists(cp), f"{d}: no config.json"):
        return R
    try:
        with open(cp, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as ex:
        R.err(f"config.json: unreadable ({ex})")
        return R
    if not isinstance(cfg, dict):
        R.err("config.json: not a JSON object")
        return R
    fam, t = family_of(cfg)
    if fam is None:
        R.err(t)
        return R
    R.note(f"family {fam.name} ({d})")
    if os.path.exists(os.path.join(d, ".qengine_convert_partial")):
        R.err("this is an unfinished qengine-convert output (.qengine_convert_partial marker): rerun the conversion")
    if isinstance(fam, Qwen38_27B):
        try:
            fam.check_config(cfg)
        except Refused as ex:
            R.err(str(ex))
            return R
        try:
            verify_27b(R, d, fam, t, samples, full)
        except (KeyError, ValueError) as ex:
            R.err(f"config.json / tensors: {type(ex).__name__}: {ex}")
    else:
        try:
            verify_flash(R, d, fam, t, samples, full)
        except (KeyError, ValueError) as ex:
            R.err(f"config.json / tensors: {type(ex).__name__}: {ex}")
    qc = os.path.join(d, "qengine_convert.json")
    if os.path.exists(qc):
        try:
            with open(qc, encoding="utf-8") as f:
                v = json.load(f).get("format_version")
            R.check(v == spec.FORMAT_VERSION, f"qengine_convert.json format_version {v}, this verifier reads "
                                              f"{spec.FORMAT_VERSION}")
        except (OSError, ValueError) as ex:
            R.err(f"qengine_convert.json unreadable ({ex})")
    log(f"verify: {R.checks} checks, {len(R.errors)} errors, {len(R.warnings)} warnings: "
        + ("conforms" if not R.errors else "does NOT conform"))
    return R


__all__ = ["verify", "Report", "family_of"]
