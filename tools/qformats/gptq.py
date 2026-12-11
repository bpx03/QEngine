"""The GPTQ core of qengine-convert --mode quality. torch, CPU or one GPU.

One implementation of the recipe the calibrated QEngine checkpoints were made with (it replaces the private copies in
tools/q35_fmt4.py / q35_gptq.py (Qwen4), tools/qfn_quant/qfn_gptq.py (Flash-Next) and tools/q27b_quant.py (27B);
idea: Frantar et al. 2022, GPTQ; our own code):

* act-order: the columns of a matrix are quantized in descending order of the Hessian diagonal, with lazy block
  updates of 128 columns through the upper Cholesky factor of H^-1;
* static group scales: before any update, each group of 128 columns (along K) gets the scale candidate (absmax / ref x
  clip, clip from CLIPS) with the least H-diagonal-weighted squared error, rounded to the storage dtype; the groups
  stay contiguous, so the codes are ordinary g128 codes in the official layout (docs/formats.md);
* every weight goes to the nearest level of the format's grid (INT4 -8..7, INT6 -32..31, the NF4 / kf tables), or
  round half to even + clamp (the INT4 recipes of A / B, Flash-Next, 27B);
* damp: a fraction of the mean diagonal added to the diagonal (Qwen4: routed gate_up 0.1, routed down 1.0, shared
  expert / PLE 0.1);
* Hessians (fp64 sums of fp32 products of the calibration rows):
    routed expert e, gate_up: sum over the tokens routed to e of w_te^2 x x^T (w = the normalised top-8 routing weight)
                              + 16 x mean(w^2) x the layer mean of x x^T (a prior: rarely routed experts stay
                              well-posed);
    routed expert e, down:    the same with the expert's intermediate h = silu(gate x) * up x, prior = the expert's own
                              h h^T on a 4,096-row sample of the layer's rows (seed = the layer index);
    shared expert:            rows weighted by sigmoid(shared_expert_gate x) (the factor its output enters with);
    PLE key / value:          the plain x x^T of the PLE input rows.
* the layer-mean variant (`layer_mean_hessians`, the "shipped Hessians" experiment of plan 2.6): every expert of a
  layer uses the layer's routing-weighted mean x x^T (gate_up) and mean h h^T (down) instead of its own.

Recipe presets (RECIPES) hold every knob in which the official builds differ; each is held bit for bit against the
private tool it replaces (tests/test_qformats.py, CPU): QWEN4 = q35_fmt4 (A-KF / A-NF4 / A-INT6), QWEN4_INT4 =
q35_gptq (A / B INT4), QFN = qfn_gptq (Flash-Next), Q27 = q27b_quant.gptq4 (27B). Run on the same device with the same
calibration rows in the same order, the core reproduces the official codes bit for bit (checked: A-KF and A, 40 of
40 layers on the official rows); different devices or BLAS builds change fp32 summation orders and
with them a few near-tie codes. `rtn()` is the fast mode's RTN in torch (the starved-expert floor and the error a
GPTQ unit must beat). `stored()` turns codes into the stored arrays of docs/formats.md (the spec decoders read them back).
"""
import numpy as np

from . import spec
from .st import f32_to_bf16

G = spec.GROUP
# scale candidates as clip ratios of absmax / ref: absmax / 7 x 1 .. 0.72 and absmax / 8 x 1 / .94 / .88 for INT4
# (the A-KF recipe's candidate set, used for every grid)
CLIPS = [1.0 - 0.04 * i for i in range(8)] + [7 / 8 * c for c in (1.0, 0.94, 0.88)]
# absmax / 7 x 1 .. 0.72 and absmax / 8 x 1 / .94 / .88 as their own fp32 products (qfn_gptq / q35_gptq: a different
# fp32 product than 7 / 8 x c, so another fp16 scale on some groups)
CANDS_78 = [(7.0, 1.0 - 0.04 * i) for i in range(8)] + [(8.0, c) for c in (1.0, 0.94, 0.88)]
RTN_CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)  # the fast mode's RTN clip search (rtn.py, convert_flash_next.rtn_int4)


class Recipe:
    """everything in which the private GPTQ copies differ; one preset per official build (see RECIPES):
    cands      scale candidates as (divisor, clip): s = (sign x absmax) / divisor x clip, rounded to the storage dtype;
               divisor None = the grid's ref (absmax onto the largest level)
    signed     also try the negative scale of every candidate (the -8 code on the absmax side: 27B)
    rounding   "nearest": nearest level, a midpoint to the lower level (any grid); "rint": round half to even and clamp
               (uniform grids)
    damp       per class (gate_up / down / shared / ple; "dense" for a family without experts): the fraction of the
               mean H diagonal added to the diagonal
    damp_first the damping is in the H diagonal the scale search weighs with (27B)
    retries    Cholesky failures retried with 10x, 100x, 1000x more damping; retry_mean "fixed" = of the first damped
               diagonal, "current" = of the already raised one (27B gptq4)
    block_mm   the lazy block update as one matrix product per matrix, (errors [N, B]) @ U (27B gptq4's operand order)
               instead of a batched U^T @ errors
    chol_cpu   the Cholesky factorisations run on the host (qfn_gptq / q35_gptq: their torch had no CUDA linalg)
    prior / prior_dn / prior_dn_rows / nsamp
               routed-expert Hessian priors: gate_up + prior x mean(w^2) x the layer mean x x^T; down + prior_dn x
               mean(w^2) x the expert's h h^T over prior_dn_rows "sample" (a seeded nsamp-row sample of the layer) or
               "own" (its own routed rows, unweighted; eye x 1e-6 when it has none: qfn_gptq)
    topk       router top-k the recipe was made with (the model's)
    batch      experts per GPTQ call (the batched kernels' grouping: part of bit identity on a GPU)
    floor      routed rows below which an expert is not GPTQ'd: fallback "rtn" (the converter's RTN of the unit) or
               "source" (the source checkpoint's own codes: qfn_gptq keeps AutoRound; not available in the converter)
    route_cpu  the router softmax / top-k and mean(w^2) on the host (q35_gptq)
    dense_cpu  shared expert / PLE Hessians and GPTQ on the host (q35_gptq / qfn_gptq gptq_dense)
    host_threads  the host thread count of a GPU run (the MKL Cholesky and host matmuls depend on it: the official A
               reproduces at 8 threads, not at 16 / 32); None = the caller's"""

    KNOBS = ("cands", "signed", "rounding", "damp", "damp_first", "retries", "retry_mean", "block_mm", "chol_cpu",
             "prior", "prior_dn", "prior_dn_rows", "nsamp", "topk", "batch", "floor", "fallback", "route_cpu",
             "dense_cpu", "host_threads")

    def __init__(self, name, cands, source="", signed=False, rounding="nearest", damp=None, damp_first=False,
                 retries=0, retry_mean="fixed", block_mm=False, chol_cpu=False, prior=16.0, prior_dn=16.0,
                 prior_dn_rows="sample", nsamp=4096, topk=8, batch=16, floor=0, fallback="rtn", route_cpu=False,
                 dense_cpu=False, host_threads=None):
        self.name, self.source, self.cands, self.signed, self.rounding = name, source, list(cands), signed, rounding
        self.damp = dict(damp or {})
        self.damp_first, self.retries, self.retry_mean, self.block_mm = damp_first, retries, retry_mean, block_mm
        self.chol_cpu, self.prior, self.prior_dn, self.prior_dn_rows = chol_cpu, prior, prior_dn, prior_dn_rows
        self.nsamp, self.topk, self.batch, self.floor, self.fallback = nsamp, topk, batch, floor, fallback
        self.route_cpu, self.dense_cpu, self.host_threads = route_cpu, dense_cpu, host_threads

    def ident(self):
        """every knob, JSON-ready (the record and the GPTQ store key)"""
        d = {k: getattr(self, k) for k in self.KNOBS}
        d["cands"] = [[c[0], c[1]] for c in self.cands]
        return dict(d, name=self.name, source=self.source)

    def max_ratio(self, fmt):
        """the largest |decoded| / absmax of the source group any code of this recipe can give (largest level x the
        largest scale candidate / absmax), with 1 % for the scale's storage rounding: a GPTQ group above it decodes
        with a wrong scale"""
        lev, ref = grid(fmt)
        top = float(lev.abs().max())
        return 1.01 * top * max(c / (ref if d is None else d) for d, c in self.cands)


QWEN4_DAMP = {"gate_up": 0.1, "down": 1.0, "shared": 0.1, "ple": 0.1}
# Qwen4 A-KF / A-NF4 / A-INT6 (tools/q35_fmt4.py gptq_cmd: --damp 0.1 --damp-dn 1.0, batch 16, all on one device)
QWEN4 = Recipe("qwen4", [(None, c) for c in CLIPS], source="the official A-KF / A-NF4 / A-INT6 build recipe",
               damp=QWEN4_DAMP)
# Qwen4 A / B INT4 (tools/q35_gptq.py --threads 8 gptq --damp 0.1 --damp-dn 1.0 --device cuda --batch 8, floor 0:
# qfn_gptq.gptq with its host Cholesky; routing on the host, shared expert / PLE on the host)
QWEN4_INT4 = Recipe("qwen4-int4", CANDS_78, source="the official A / B INT4 build recipe", rounding="rint",
                    damp=QWEN4_DAMP, chol_cpu=True, batch=8, route_cpu=True, dense_cpu=True, host_threads=8)
# Flash-Next (tools/qfn_quant/qfn_gptq.py experts / dense defaults: damp 0.01, top-10, batch 32, down prior from the
# expert's own rows, floor 512 keeping the source's AutoRound codes; host Cholesky, dense on the host)
QFN = Recipe("qfn", CANDS_78, source="the official Flash-Next D2 build recipe", rounding="rint",
             damp={"gate_up": 0.01, "down": 0.01, "shared": 0.01, "ple": 0.01, "dense": 0.01}, chol_cpu=True,
             prior_dn_rows="own", topk=10, batch=32, floor=512, fallback="source", dense_cpu=True)
# 27B (tools/q27b_quant.py gptq4): absmax / (8 f), f 1 .. 0.70, both signs, damping inside the scale search, Cholesky
# retries on the raised diagonal, (errors) @ U block update
Q27 = Recipe("27b", [(8.0 * f, 1.0) for f in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79, 0.76, 0.73, 0.70)],
             source="the official 27B INT4 build recipe", signed=True, rounding="rint", damp={"dense": 0.01},
             damp_first=True, retries=3, retry_mean="current", block_mm=True, topk=0, batch=1)
RECIPES = {r.name: r for r in (QWEN4, QWEN4_INT4, QFN, Q27)}
# (module defaults = the A-KF recipe's)
DAMP = QWEN4_DAMP
PRIOR, PRIOR_DN, NSAMP, TOPK, BATCH = 16.0, 16.0, 4096, 8, 16
FORMATS = ("int4", "int6", "kf", "nf4")
FP16_MIN_NORMAL = 2.0 ** -14


def _torch():
    import torch
    return torch


def grid(fmt):
    """(ascending levels fp32 tensor, ref = |largest level| the absmax maps to)"""
    torch = _torch()
    if fmt == "int4":
        return torch.arange(-8, 8, dtype=torch.float32), 7.0
    if fmt == "int6":
        return torch.arange(-32, 32, dtype=torch.float32), 31.0
    if fmt == "nf4":
        return torch.tensor(spec.NF4), 1.0
    if fmt == "kf":  # the fp16 values the kernel table holds (8 x level), in level units
        return torch.tensor(spec.kf_levels(), dtype=torch.float32), 1.0
    raise ValueError(f"no GPTQ grid for format {fmt!r} (one of {', '.join(FORMATS)})")


def _round_scale(s, sdt):
    torch = _torch()
    if sdt == "F16":
        return s.to(torch.float16).float()
    if sdt == "BF16":
        return s.to(torch.bfloat16).float()
    raise ValueError(sdt)


def scale_dtype(fmt, sdt):
    """the dtype the scale search rounds to: kf / NF4 store fp16(s / 8), exact for an fp16 s, so they round to F16"""
    return "F16" if fmt in ("kf", "nf4", "int6") else sdt


def nearest(x, lev):
    """x [...] in grid units, lev ascending 1-D -> level index (long); a value on a midpoint goes to the lower level"""
    torch = _torch()
    return torch.bucketize(x, (lev[1:] + lev[:-1]) / 2)


def _codes(v, lev, recipe):
    """level index of values v (in scale units)"""
    torch = _torch()
    if recipe.rounding == "rint":
        lo, hi = float(lev[0]), float(lev[-1])
        return (torch.clamp(torch.round(v), lo, hi) - lo).long()
    return nearest(v, lev)


def static_scales(W, lev, ref, sdt, colw, recipe=QWEN4, lut=False):
    """W [M, K] fp32, colw [K] the H diagonal -> scales [M, K/128] fp32 (sdt-exact): per group the candidate with the
    least colw-weighted squared error (the first candidate wins a tie). lut (kf / NF4: stored as fp16(s / 8)): a
    candidate whose s / 8 is fp16-subnormal is taken as fp16(s / 8) x 8, so the stored scale is exact (review L3;
    normal groups keep the official rounding)"""
    torch = _torch()
    M, K = W.shape
    lev = lev.to(W.device)
    x = W.reshape(M, K // G, G)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    zero = amax <= 1e-12
    hw = colw.to(W.device).reshape(1, K // G, G)
    best_e = best_s = None
    for sgn in ((1.0, -1.0) if recipe.signed else (1.0,)):
        for div, c in recipe.cands:
            a = amax if sgn == 1.0 else sgn * amax
            s = _round_scale(a / (ref if div is None else div) * c, sdt)
            if lut:
                s8 = (s / 8).to(torch.float16).float()
                s = torch.where(s8.abs() < FP16_MIN_NORMAL, s8 * 8, s)
            if not recipe.signed:
                s = torch.where(s > 0, s, torch.ones_like(s))
            q = lev[_codes(x / s, lev, recipe)]
            er = (((q * s - x) ** 2) * hw).sum(-1, keepdim=True)
            if best_e is None:
                best_e, best_s = er, s
            else:
                m = er < best_e
                best_e = torch.where(m, er, best_e)
                best_s = torch.where(m, s, best_s)
    if lut:  # (kf has no 0 level: an all-zero group stores scale 0 and decodes to zeros, as rtn.lut4; review L2)
        best_s = torch.where(zero, torch.zeros_like(best_s), best_s)
    return best_s.squeeze(-1)


def gptq(W, Hs, fmt, damp, sdt="F16", block=128, recipe=QWEN4, stats=None):
    """W [E, N, K] fp32 (not modified), Hs [E, K, K] (fp64; fp32 as the 27B recipe keeps it) one Hessian per matrix
    -> (codes uint8 [E, N, K] = index into the ascending grid, scales fp32 [E, N, K/128], exact in the storage dtype;
    negative under the signed recipe). stats (a dict): + "dead" = dead columns per matrix, "retries" = Cholesky
    retries taken"""
    torch = _torch()
    lev, ref = grid(fmt)
    sdt = scale_dtype(fmt, sdt)
    if recipe.rounding == "rint" and fmt not in ("int4", "int6"):
        raise ValueError(f"recipe {recipe.name} rounds onto a uniform grid, not {fmt}")
    E, N, K = W.shape
    if K % G:
        raise ValueError(f"K = {K} is not a multiple of {G}")
    Hs = Hs.clone()
    W = W.clone()
    diag = torch.diagonal(Hs, dim1=1, dim2=2)
    dead = diag <= 0
    if stats is not None:
        stats["dead"] = dead.sum(1).tolist()
        stats["retries"] = 0
    if dead.any():  # a column no calibration row touched: weight 0, H 1 on its diagonal
        Hs[dead.unsqueeze(-1) & torch.eye(K, dtype=torch.bool, device=W.device).unsqueeze(0)] = 1.0
        W.masked_fill_(dead.unsqueeze(1), 0.0)
        diag = torch.diagonal(Hs, dim1=1, dim2=2)
    if recipe.damp_first:  # (27B: the damped diagonal weighs the scale search; no second damping below)
        Hs = Hs + (damp * diag.mean(1))[:, None, None] * torch.eye(K, dtype=Hs.dtype, device=Hs.device)
        diag = torch.diagonal(Hs, dim1=1, dim2=2)
    S = torch.empty(E, N, K // G, device=W.device)
    lev = lev.to(W.device)
    for e in range(E):
        S[e] = static_scales(W[e], lev, ref, sdt, diag[e].float(), recipe, lut=fmt in ("kf", "nf4"))
    LV = lev.expand(E, -1).contiguous()                                        # [E, L]
    MID = (LV[:, 1:] + LV[:, :-1]) / 2
    perm = torch.argsort(diag, dim=1, descending=True)                          # act-order
    inv = torch.argsort(perm, dim=1)
    Wp = torch.gather(W.transpose(1, 2), 1, perm.unsqueeze(2).expand(E, K, N)).contiguous()   # [E, K, N]
    Sp = torch.gather(S.transpose(1, 2), 1, (perm // G).unsqueeze(2).expand(E, K, N)).contiguous()
    # (a scale-0 group, kf / NF4 all-zero: codes from w / 1, decoded as 0; every other group divides by its own scale)
    Sd = torch.where(Sp == 0, torch.ones_like(Sp), Sp) if bool((Sp == 0).any()) else Sp
    Hp = torch.gather(torch.gather(Hs, 1, perm.unsqueeze(2).expand(E, K, K)), 2, perm.unsqueeze(1).expand(E, K, K))
    md = torch.diagonal(Hp, dim1=1, dim2=2).mean(1)
    eye = torch.eye(K, dtype=Hp.dtype, device=Hp.device)
    if not recipe.damp_first:
        Hp = Hp + (damp * md)[:, None, None] * eye
    for attempt in range(recipe.retries + 1):
        try:
            Hc = Hp.cpu() if recipe.chol_cpu else Hp
            Lc = torch.linalg.cholesky(Hc)
            U = torch.linalg.cholesky(torch.cholesky_inverse(Lc), upper=True).float().to(W.device)
            break
        except RuntimeError:  # (torch.linalg.LinAlgError is a RuntimeError)
            if attempt == recipe.retries:
                raise
            if recipe.retry_mean == "current":  # (27B gptq4: the mean of the already raised diagonal)
                md = torch.diagonal(Hp, dim1=1, dim2=2).mean(1)
            Hp = Hp + (damp * 10 ** (attempt + 1) * md)[:, None, None] * eye
            if stats is not None:
                stats["retries"] = attempt + 1
    del Hp, Hc, Lc
    Q = torch.empty(E, K, N, dtype=torch.uint8, device=W.device)
    for i1 in range(0, K, block):
        i2 = min(K, i1 + block)
        W1 = Wp[:, i1:i2].clone()
        Err = torch.empty_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            s, sd = Sp[:, i1 + i], Sd[:, i1 + i]
            ii = torch.searchsorted(MID, (w / sd).contiguous()) if recipe.rounding == "nearest" else \
                _codes(w / sd, lev, recipe)
            q = torch.gather(LV, 1, ii)
            Q[:, i1 + i] = ii.to(torch.uint8)
            err = (w - q * s) / U1[:, i, i].unsqueeze(1)
            W1[:, i:] -= U1[:, i, i:].unsqueeze(2) * err.unsqueeze(1)
            Err[:, i] = err
        if i2 < K:
            if recipe.block_mm:  # (27B gptq4: W[:, b1:] -= E1 @ U[b0:b1, b1:] with E1 [N, B] row-major, per matrix)
                for e in range(E):
                    Wp[e, i2:] -= (Err[e].t().contiguous() @ U[e, i1:i2, i2:]).t()
            else:
                Wp[:, i2:] -= torch.bmm(U[:, i1:i2, i2:].transpose(1, 2), Err)
    Q = torch.gather(Q, 1, inv.unsqueeze(2).expand(E, K, N)).transpose(1, 2).contiguous()
    return Q, S


def rtn(W, fmt, sdt="F16"):
    """the converter's fast-mode RTN in torch (rtn.py's rules: absmax / ref x c, c from RTN_CLIPS by the plain squared
    error; INT4 is tools/convert_flash_next.py rtn_int4 bit for bit; kf / NF4 scale fp16(absmax x c / 8) x 8, nearest
    level, kf's 0 to +m0) -> (codes uint8 [E, N, K] into the ascending grid, scales fp32 [E, N, K/128]). Used for the
    starved-expert floor (Recipe.floor) and as the RTN error every GPTQ unit must beat (review M1)"""
    torch = _torch()
    lev, ref = grid(fmt)
    lev = lev.to(W.device)
    shp = W.shape
    g = W.float().reshape(*shp[:-1], shp[-1] // G, G)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    mid = (lev[1:] + lev[:-1]) / 2
    best_e = best_s = None
    for c in RTN_CLIPS:
        if fmt == "int4":
            s = _round_scale(amax / 7.0 * c, sdt).clamp_min(1e-30)
        elif fmt == "int6":
            s = (amax / 31.0 * c).to(torch.float16).float()
            s = torch.where(s > 0, s, torch.ones_like(s))
        else:
            s = ((amax * c) / 8).to(torch.float16).float() * 8
            s = torch.where(s > 0, s, torch.ones_like(s))
        q = _rtn_codes(g / s, lev, mid, fmt)
        e = ((lev[q] * s - g) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s = e, s
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_s = torch.where(m, s, best_s)
    Q = _rtn_codes(g / best_s, lev, mid, fmt).to(torch.uint8).reshape(shp)
    if fmt == "int4":  # (the stored value: fp16(1e-30) = 0, as rtn_int4's scale tensor)
        best_s = _round_scale(best_s, sdt)
    if fmt in ("kf", "nf4"):  # (rtn.lut4 stores fp16(0 / 8) = 0 for an all-zero group: it decodes to zeros)
        best_s = torch.where(amax <= 1e-12, torch.zeros_like(best_s), best_s)
    return Q, best_s.squeeze(-1)


def _rtn_codes(v, lev, mid, fmt):
    torch = _torch()
    if fmt in ("int4", "int6"):
        lo, hi = float(lev[0]), float(lev[-1])
        return (torch.clamp(torch.round(v), lo, hi) - lo).long()
    i = torch.bucketize(v, mid)
    if fmt == "kf":  # (rtn.lut4: an exact 0 on kf's zero midpoint goes to +m0)
        z = (v == 0) & (mid[torch.clamp(i, max=len(mid) - 1)] == 0)
        i = torch.where(z, i + 1, i)
    return i


def dequant(Q, S, fmt):
    """codes + fp32 scales -> fp32 weights (fp32 product, for error measures; the stored form decodes with spec.py)"""
    lev, _ = grid(fmt)
    lev = lev.to(Q.device)
    return lev[Q.long()] * S.repeat_interleave(G, dim=-1)


def out_err(W, Wq, Hs):
    """relative output error tr(dW H dW^T) / tr(W H W^T) per matrix (W, Wq [E, N, K], Hs [E, K, K])"""
    torch = _torch()
    H = Hs.float()
    d = (Wq - W).float()
    num = (torch.bmm(d, H) * d).sum((1, 2))
    den = (torch.bmm(W.float(), H) * W.float()).sum((1, 2))
    # (review L2: an all-zero unit with an exact decode is error 0, not 0 / 0)
    return [n / dd if dd else (0.0 if n == 0.0 else float("inf")) for n, dd in zip(num.tolist(), den.tolist())]


# ---------------------------------------------------------------- Hessians
def hess(x, w=None, chunk=16384):
    """sum_t w_t^2 x_t x_t^T in float64 (fp32 products in row chunks), on x's device"""
    torch = _torch()
    K = x.shape[1]
    Hs = torch.zeros(K, K, dtype=torch.float64, device=x.device)
    for i in range(0, x.shape[0], chunk):
        xc = x[i:i + chunk].float()
        if w is not None:
            xc = xc * w[i:i + chunk, None]
        Hs += (xc.t() @ xc).double()
    return Hs


def route_of(x, Wr, topk=TOPK):
    """softmax router, top-k, weights normalised over the k picks -> (weights [T, k], expert ids [T, k])"""
    torch = _torch()
    prob = torch.softmax(x @ Wr.t(), dim=-1)
    tv, ti = torch.topk(prob, topk, dim=-1)
    return tv / tv.sum(-1, keepdim=True), ti


def layer_prep(x, Wr, L, nsamp=NSAMP, topk=TOPK, route_cpu=False):
    """per layer: (routing, layer mean x x^T, mean squared routing weight, the 4,096-row sample) of the MoE rows x.
    route_cpu: the router and mean(w^2) on the host (q35_gptq), the routing then moved to x's device"""
    torch = _torch()
    T = x.shape[0]
    if route_cpu and x.device.type != "cpu":
        tv, ti = route_of(x.cpu(), Wr.cpu(), min(topk, Wr.shape[0]))
        mw2 = float((tv ** 2).mean())
        route = (tv.to(x.device), ti.to(x.device))
    else:
        route = route_of(x, Wr, min(topk, Wr.shape[0]))
        mw2 = float((route[0] ** 2).mean())
    Hl = hess(x) / T
    g = torch.Generator().manual_seed(L)
    xs = x[torch.randperm(T, generator=g)[:nsamp].to(x.device)]
    return route, Hl, mw2, xs


def expert_hessians(x, route, Wgu, es, Hl, mw2, xs, prior=PRIOR, prior_dn=PRIOR_DN, prior_dn_rows="sample"):
    """Hessians of experts es (Wgu [len(es), 2I, H] fp32 on x's device): (gate_up [n, H, H], down [n, I, I], routed
    row counts). prior_dn_rows "sample": the down prior is the expert's h h^T on the layer sample xs (q35_gptq / A-KF);
    "own": on its own routed rows, unweighted, eye x 1e-6 when it has none (qfn_gptq)"""
    torch = _torch()
    tv, ti = route
    Hg, Hd, cnt = [], [], []
    for j, e in enumerate(es):
        sel = (ti == e)
        tok = sel.any(-1).nonzero().squeeze(-1)
        we = (tv * sel).sum(-1)[tok]
        xe = x[tok]
        cnt.append(int(tok.numel()))
        Hg.append(hess(xe, we) + prior * mw2 * Hl)
        gg, u = (xe @ Wgu[j].t()).chunk(2, dim=-1)
        he = torch.nn.functional.silu(gg) * u
        if prior_dn_rows == "own":
            hd = hess(he, we)
            n = int(tok.numel())
            Hd.append(hd + prior_dn * mw2 * hess(he) / n if n > 0 else
                      hd + torch.eye(he.shape[1], dtype=torch.float64, device=x.device) * 1e-6)
            continue
        gs, us = (xs @ Wgu[j].t()).chunk(2, dim=-1)
        hs = torch.nn.functional.silu(gs) * us
        Hd.append(hess(he, we) + prior_dn * mw2 * hess(hs) / xs.shape[0])
    return torch.stack(Hg), torch.stack(Hd), cnt


def layer_mean_hessians(x, route, gu_of, E, batch=BATCH):
    """the layer-mean variant: (gate_up H = sum_t sum_k w_tk^2 x_t x_t^T / T, down H = sum over routed (t, e) of
    w^2 h h^T / T), both per layer: what a shipped asset would hold. gu_of(es) -> Wgu [len(es), 2I, H] on x's device"""
    torch = _torch()
    tv, ti = route
    T = x.shape[0]
    Hg = hess(x, torch.sqrt((tv ** 2).sum(-1))) / T
    Hd = None
    for e0 in range(0, E, batch):
        es = list(range(e0, min(E, e0 + batch)))
        Wgu = gu_of(es)
        for j, e in enumerate(es):
            sel = (ti == e)
            tok = sel.any(-1).nonzero().squeeze(-1)
            if not tok.numel():
                continue
            we = (tv * sel).sum(-1)[tok]
            gg, u = (x[tok] @ Wgu[j].t()).chunk(2, dim=-1)
            h = hess(torch.nn.functional.silu(gg) * u, we)
            Hd = h if Hd is None else Hd + h
    return Hg, Hd / T


def shared_hessians(x, Wg, Wu, gate_w):
    """shared expert: (gate_up H, down H) weighted by sigmoid(shared_expert_gate x)"""
    torch = _torch()
    gw = torch.sigmoid(x @ gate_w.t()).squeeze(1)
    Hm = hess(x, gw)
    Hsd = hess(torch.nn.functional.silu(x @ Wg.t()) * (x @ Wu.t()), gw)
    return Hm, Hsd


# ---------------------------------------------------------------- stored form
def stored(Q, S, fmt, sdt="F16"):
    """codes uint8 [..., N, K] + fp32 scales [..., N, K/128] (torch or numpy) -> the stored arrays {suffix: numpy}
    of docs/formats.md: INT4 u = code (= q + 8) packed, scale in sdt; kf / NF4 codes packed, F16 scale = s / 8
    (exact: s is fp16 and far above 2^-11); INT6 c = code split into low nibbles + high 2 bits, F16 scale"""
    Q = np.ascontiguousarray(Q.cpu().numpy() if hasattr(Q, "cpu") else Q).astype(np.uint8)
    S = np.ascontiguousarray(S.cpu().numpy() if hasattr(S, "cpu") else S).astype(np.float32)
    if not np.isfinite(S).all():
        raise ValueError("GPTQ gave a non-finite scale")
    if fmt == "int4":
        if sdt == "F16":
            sc = S.astype(np.float16)
            if not np.array_equal(sc.astype(np.float32), S):
                raise ValueError("INT4 scale not exact in fp16")
        elif sdt == "BF16":
            sc = f32_to_bf16(S)
        else:
            raise ValueError(sdt)
        return {".weight_packed": spec.pack(Q, 4), ".weight_scale": sc}
    if fmt in ("kf", "nf4"):
        sc = (S / np.float32(8)).astype(np.float16)
        if not np.array_equal(sc.astype(np.float32) * np.float32(8), S):
            raise ValueError(f"{fmt} scale / 8 not exact in fp16")
        return {".weight_packed": spec.pack(Q, 4), ".weight_scale": sc}
    if fmt == "int6":
        sc = S.astype(np.float16)
        if not np.array_equal(sc.astype(np.float32), S):
            raise ValueError("INT6 scale not exact in fp16")
        return {".weight_packed": spec.pack(Q & 15, 4), ".weight_hi": spec.pack(Q >> 4, 2), ".weight_scale": sc}
    raise ValueError(fmt)


__all__ = ["CLIPS", "CANDS_78", "DAMP", "FORMATS", "Recipe", "QWEN4", "QWEN4_INT4", "QFN", "Q27", "RECIPES", "grid",
           "static_scales", "gptq", "rtn", "dequant", "out_err", "hess", "route_of", "layer_prep", "expert_hessians",
           "layer_mean_hessians", "shared_hessians", "stored"]
