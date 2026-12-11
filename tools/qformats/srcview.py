"""A read view over a BF16 source checkpoint in the official tensor names (qengine-convert fast mode).

`View(spec)` wraps st.Source and presents the names the base manifests use:
* a text-only save (`model.layers.*`, `model.embed_tokens.*`, `model.norm.*` without any `model.language_model.*`)
  is read under `model.language_model.*` (review L8: the data is the same, only the prefix differs);
* per-expert BF16 experts (`<layer>.mlp.experts.<e>.{gate,up,down}_proj.weight`, every expert of a layer present)
  are read as the fused tensors `<layer>.mlp.experts.gate_up_proj` [E, 2I, H] (gate rows then up rows) and
  `.down_proj` [E, H, I]: expert e of the fused tensor is byte for byte gate_e || up_e, so its sha256 equals the
  manifest's unit hash (review L8);
* a LoRA adapter merged into the touched tensors (lora.py plans it): every unit of a touched tensor is
  W + scale x B @ A accumulated in fp64 (exact products of the fp32 / bf16 factors; the r-term sum, the scale product and
  `+ W` each round in fp64, 2^-53) and rounded once to bf16 (round to nearest even), per unit on demand, in row blocks
  (review M4 / M5: no adapter tensor is cached; A / B rows and columns are read from the memory map per block, so a
  vocabulary-sized embedding or head LoRA needs one block of fp64, not the whole matrix). The result does not depend
  on the BLAS, the block size or the thread count; PEFT's own merge (fp32 arithmetic, then bf16) can differ from it by
  one bf16 step where its fp32 sum falls on the other side of a rounding boundary.

The same API subset as st.Source (`in`, `where`, `dtype`, `shape`, `raw`, `get`, `close`) plus `unit(name, e)`: the
bytes of one unit (the whole tensor for e None, else expert e of a stacked tensor). `spec` is a directory path or a
dict {"dir", "lora": lora plan or None} that worker processes rebuild the view from.
"""
import re

import numpy as np

from .st import NP, Source, bf16_to_f32, f32_to_bf16, to_f32

LM = "model.language_model."
_PE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def spec_dir(spec):
    return spec if isinstance(spec, str) else spec["dir"]


class View:
    def __init__(self, spec):
        self.spec = spec
        self.S = Source(spec_dir(spec))
        self.lora = None if isinstance(spec, str) else spec.get("lora")
        # (review L3) the adapter is opened here, once, before any worker thread reads it; nothing is cached
        self.A = Source(self.lora["file"]) if self.lora else None
        self.notes = []
        names = list(self.S.where)
        # text-only prefix
        alias = any(k.startswith("model.layers.") for k in names) and not any(k.startswith(LM) for k in names)
        self.alias = alias
        self.map = {}  # official name -> ("raw", source name) | ("fused", [[names of expert e], ...])
        for k in names:
            o = LM + k[len("model."):] if alias and k.startswith("model.") and not k.startswith("model.visual.") else k
            self.map[o] = ("raw", k)
        if alias:
            self.notes.append("the source is a text-only save (model.layers.* names): read as model.language_model.*")
        # per-expert experts -> fused
        groups = {}
        for o in list(self.map):
            m = _PE.match(o)
            if m:
                groups.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = o
        for pre, g in sorted(groups.items()):
            E = 1 + max(e for e, _ in g)
            full = all((e, nm) in g for e in range(E) for nm in ("gate_proj", "up_proj", "down_proj"))
            fu, fd = pre + ".gate_up_proj", pre + ".down_proj"
            if not full or fu in self.map or fd in self.map:
                continue  # (left as they are: the plan names them)
            src = lambda o: self.map[o][1]  # noqa: E731
            gs = [self.S.shape(src(g[(e, "gate_proj")])) for e in range(E)]
            us = [self.S.shape(src(g[(e, "up_proj")])) for e in range(E)]
            ds = [self.S.shape(src(g[(e, "down_proj")])) for e in range(E)]
            dts = {self.S.dtype(src(o)) for o in g.values()}
            if len(set(gs + us)) != 1 or len(set(ds)) != 1 or len(dts) != 1:
                continue
            dt = dts.pop()
            pairs = [[src(g[(e, "gate_proj")]), src(g[(e, "up_proj")])] for e in range(E)]
            downs = [[src(g[(e, "down_proj")])] for e in range(E)]
            for o in g.values():
                del self.map[o]
            self.map[fu] = ("fused", pairs, (E, 2 * gs[0][0], gs[0][1]), dt)
            self.map[fd] = ("fused", downs, (E,) + ds[0], dt)
            self.notes.append(f"{pre}: per-expert tensors read as the fused gate_up_proj / down_proj ({E} experts)")
        self.where = self.map  # (iteration / membership like Source.where)

    # ------------------------------------------------------------ Source API
    def __contains__(self, k):
        return k in self.map

    def dtype(self, k):
        m = self.map[k]
        return self.S.dtype(m[1]) if m[0] == "raw" else m[3]

    def shape(self, k):
        m = self.map[k]
        return self.S.shape(m[1]) if m[0] == "raw" else tuple(m[2])

    def _base_unit(self, k, e):
        m = self.map[k]
        if m[0] == "raw":
            raw = self.S.raw(m[1])
            if e is None:
                return raw
            step = len(raw) // self.S.shape(m[1])[0]
            return raw[e * step:(e + 1) * step]
        if e is None:
            return memoryview(b"".join(bytes(self.S.raw(n)) for us in m[1] for n in us))
        us = m[1][e]
        return self.S.raw(us[0]) if len(us) == 1 else memoryview(b"".join(bytes(self.S.raw(n)) for n in us))

    def base_unit(self, k, e=None):
        """the source's own bytes of one unit (no adapter merged)"""
        return self._base_unit(k, e)

    def touched(self, k):
        """True when the adapter merges into tensor k"""
        return bool(self.lora) and k in self.lora["merges"]

    def unit(self, k, e=None):
        """bytes of one unit: the whole tensor (e None) or expert e of a stacked tensor"""
        if self.touched(k):
            return memoryview(b"".join(bytes(b) for b in self.blocks(k, e)))
        return self._base_unit(k, e)

    def raw(self, k):
        return self.unit(k, None)

    def get(self, k):
        return np.frombuffer(self.raw(k), dtype=NP[self.dtype(k)]).reshape(self.shape(k)).copy()

    def close(self):
        self.S.close()
        if self.A is not None:
            self.A.close()

    # ------------------------------------------------------------ LoRA merge
    def _fac(self, n):
        """adapter tensor n as a raw array over the memory map (no copy)"""
        dt = self.A.dtype(n)
        return np.frombuffer(self.A.raw(n), dtype=NP[dt]).reshape(self.A.shape(n)), dt

    def _f64(self, a, dt):
        return to_f32(np.ascontiguousarray(a), dt).astype(np.float64)

    def _part_acc(self, p, e, r0, r1):
        """sum over the rank of the outer products of part p restricted to unit rows r0..r1 (fp64, fixed order) -> the
        rows it covers (o0, o1) relative to the unit and the [o1 - o0, cols] accumulator, or None when it covers none"""
        A, adt = self._fac(p["A"])
        B, bdt = self._fac(p["B"])
        m = p["mode"]
        if m == "linear":
            o0, o1, Bf, Af = r0, r1, self._f64(B[r0:r1], bdt), self._f64(A, adt)
        elif m == "embedding":  # delta = (B @ A).T: row i = sum_j A[j, i] B[:, j]
            o0, o1, Bf, Af = r0, r1, self._f64(A[:, r0:r1].T, adt), self._f64(B.T, bdt)
        elif m == "fused":      # PEFT ParamWrapper: A rows e*r..(e+1)*r, B columns j*E + e (rank-major)
            r, E = p["r"], p["E"]
            o0, o1, Bf, Af = r0, r1, self._f64(B[r0:r1, e::E], bdt), self._f64(A[e * r:(e + 1) * r], adt)
        else:                   # a per-expert Linear placed on rows p["rows"] of expert p["e"]
            if p["e"] != e:
                return None
            o0, o1 = max(r0, p["rows"][0]), min(r1, p["rows"][1])
            if o0 >= o1:
                return None
            q0 = p["rows"][0]
            Bf, Af = self._f64(B[o0 - q0:o1 - q0], bdt), self._f64(A, adt)
        acc = np.zeros((o1 - o0, Af.shape[1]), np.float64)
        for j in range(Af.shape[0]):
            acc += np.multiply.outer(Bf[:, j], Af[j])
        return o0, o1, acc

    def delta_block(self, k, e, r0, r1):
        """fp64 scale x B @ A of rows r0..r1 of one unit of a touched tensor ([out, in], or [num, dim] for an
        embedding); parts in plan order, each scaled, summed into zeros"""
        cols = self.shape(k)[-1]
        d = np.zeros((r1 - r0, cols), np.float64)
        for p in self.lora["merges"][k]["parts"]:
            got = self._part_acc(p, e, r0, r1)
            if got is not None:
                o0, o1, acc = got
                d[o0 - r0:o1 - r0] += acc * float(p["scale"])
        return d

    def delta(self, k, e=None):
        """fp64 delta of a whole unit (tests and small units)"""
        rows = self.shape(k)[-2] if len(self.shape(k)) >= 2 else 1
        return self.delta_block(k, e, 0, rows)

    def delta_zero(self, k, e=None):
        """True when no part changes this unit (its A slice or B slice all zero, or no part on it): W + 0 rounds to W"""
        if not self.touched(k):
            return True
        for p in self.lora["merges"][k]["parts"]:
            A, _ = self._fac(p["A"])
            B, _ = self._fac(p["B"])
            m = p["mode"]
            if m == "expert" and p["e"] != e:
                continue
            if m == "fused":
                r, E = p["r"], p["E"]
                a, b = A[e * r:(e + 1) * r], B[:, e::E]
            else:
                a, b = A, B
            # (raw bits: +0 and -0 are both zero; F32 / F16 / BF16 zero is all bits zero except the sign)
            mask = {1: 0x7F, 2: 0x7FFF, 4: 0x7FFFFFFF}[a.dtype.itemsize]
            za = not (a.view(np.dtype(f"u{a.dtype.itemsize}")) & mask).any()
            zb = not (b.view(np.dtype(f"u{b.dtype.itemsize}")) & mask).any()
            if not (za or zb):
                return False
        return True

    def block_rows(self, k):
        cols = self.shape(k)[-1]
        return max(1, (1 << 22) // max(1, cols))  # ~32 MB of fp64 per block

    def raw_name(self, k):
        """the source's own name of tensor k when it is stored as one tensor of that shape (None: assembled from
        per-expert tensors)"""
        m = self.map.get(k)
        return m[1] if m and m[0] == "raw" else None

    def merged_f32(self, k, rows=None):
        """a touched tensor as fp32 W + delta (the delta summed in fp64, one rounding to fp32; no bf16 rounding of the
        merged weight): the adapter as it computes unmerged, for the CPU reference (review M4 of R4)"""
        shp = self.shape(k)
        out = np.empty(shp, np.float32)
        n_rows = shp[-2] if len(shp) >= 2 else 1
        cols = shp[-1]
        step = rows or self.block_rows(k)
        for e in (range(shp[0]) if len(shp) == 3 else [None]):
            base = np.frombuffer(self._base_unit(k, e), dtype=np.uint16).reshape(n_rows, cols)
            dst = out[e] if e is not None else out.reshape(n_rows, cols)
            for r0 in range(0, n_rows, step):
                r1 = min(n_rows, r0 + step)
                dst[r0:r1] = (bf16_to_f32(base[r0:r1]).astype(np.float64) + self.delta_block(k, e, r0, r1)).astype(
                    np.float32)
        return out

    def blocks(self, k, e=None, rows=None):
        """bf16 bytes of one unit of a touched tensor, row block after row block (W + delta in fp64, rounded once).
        e None on a stacked tensor: every expert in turn"""
        shp = self.shape(k)
        if e is None and len(shp) == 3:
            for i in range(shp[0]):
                yield from self.blocks(k, i, rows)
            return
        n_rows = shp[-2] if len(shp) >= 2 else 1
        cols = shp[-1]
        base = np.frombuffer(self._base_unit(k, e), dtype=np.uint16).reshape(n_rows, cols)
        step = rows or self.block_rows(k)
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            w = bf16_to_f32(base[r0:r1]).astype(np.float64) + self.delta_block(k, e, r0, r1)
            yield memoryview(np.ascontiguousarray(f64_to_bf16(w)).reshape(-1)).cast("B")


def name_problems(view, touched, where):
    """(review M9 of R4) for a reader that opens the source by its own tensor names (tools/q35_reference.py): every
    tensor the adapter touches must be one tensor of the same name there (per-expert or text-only sources are read
    under other names: listed as problems)"""
    bad = []
    for k in sorted(touched):
        rn = view.raw_name(k)
        if rn != k or k not in where:
            bad.append(f"{k}: stored in the source as {rn or 'per-expert tensors'} (only the official layout is read)")
    return bad


def f64_to_bf16(x):
    """float64 -> raw bf16 bits, one correct round to nearest even: round to odd into fp32 (no information lost for
    the 16-bit step that follows), then fp32 -> bf16 round to nearest even"""
    x = np.asarray(x, dtype=np.float64)
    t = x.astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        over = np.abs(t.astype(np.float64)) > np.abs(x)
        t = np.where(over & np.isfinite(t), np.nextafter(t, np.float32(0)), t).astype(np.float32)
        inexact = (t.astype(np.float64) != x) & np.isfinite(t)
    u = t.view(np.uint32) | inexact.astype(np.uint32)
    return f32_to_bf16(u.view(np.float32))


def unit_bytes(S, n, e, merged=True):
    """the bytes of one unit of S (a View or an st.Source); merged False: a View's source bytes without the adapter"""
    if isinstance(S, View):
        return S.unit(n, e) if merged else S.base_unit(n, e)
    raw = S.raw(n)
    if e is None:
        return raw
    step = len(raw) // S.shape(n)[0]
    return raw[e * step:(e + 1) * step]


def unit_f32(S, n, e, merged=True):
    """one unit as fp32 values in its own shape (BF16 / F16 / F32)"""
    d = S.dtype(n)
    shp = S.shape(n)[1:] if e is not None else S.shape(n)
    a = np.frombuffer(unit_bytes(S, n, e, merged), dtype=NP[d]).reshape(shp)
    return bf16_to_f32(a) if d == "BF16" else np.asarray(a, dtype=np.float32)


def nonfinite(S, n, e, merged=True):
    """True when one unit holds a NaN / Inf (BF16: exponent bits all ones)"""
    d = S.dtype(n)
    b = unit_bytes(S, n, e, merged)
    if d == "BF16":
        u = np.frombuffer(b, dtype=np.uint16)
        return bool(((u & 0x7F80) == 0x7F80).any())
    if d in ("F16", "F32", "F64"):
        return not bool(np.isfinite(np.frombuffer(b, dtype=NP[d])).all())
    return False


__all__ = ["View", "unit_bytes", "unit_f32", "nonfinite", "spec_dir", "f64_to_bf16", "name_problems"]
