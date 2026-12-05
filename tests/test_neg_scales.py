"""27B W4 / Q8 kernels with negative group scales (issue #35: AutoRound folds the sign into the scale, about half of
its scales are negative; compressed-tensors and our own checkpoints have none).

Every decode / prefill path the test hooks reach runs three times on the same codes: scales all positive, the same
scales with a random sign per group (the AutoRound case), and all negated. Checks:
  1. mixed signs: error vs the fp64 reference ((u - z) * s, x in bf16) within 1.5x of the all-positive error
     (+ a small absolute floor) on every path;
  2. all negated: y(-s) == -y(s) bit for bit on every non-GLU path (the paths only multiply by the scale; a sign
     dropped by an abs / max / log / unsigned format anywhere would break it);
  3. GLU paths: act = bf16(silu(gate) * up) against the fp64 reference of the same row layout.
Paths: gemv_w4 (bf16 x, m 1..32), gemv_w4 GLU, gemv_w4h (XH, NT 1..4, GLU), the wide gemv_w4hx, skinny, gemm_w4 (the
default prefill), gemm_w4_i8 (W4A8, G 32 / 64 / 128, candidates 0..3, kernel variants 1 / 2 / 22 / 26 / 100), its GLU
epilogue, the Q8 GEMV (bf16 / XH) and GEMM (W8A8, G 32 / 64). Not reached by the hooks: the early GEMV (same scale
arithmetic as gemv_w4h) and the Flash-Next expert kernels (fp16 scales; Intel's AutoRound experts run there already). Needs a GPU and build/libqengine.so (QE_LIB overrides).
Usage: python3 tests/test_neg_scales.py [--quick]; QE_PREFILL_INT8=0 python3 tests/test_neg_scales.py runs gemm_w4 on the
fp16-accumulate prefill kernels instead of W4A8."""
import argparse
import sys

import torch

import qe

torch.manual_seed(0)
DEV = "cuda"
FAIL = []


def unpack4(wp, n, k):
    sh = torch.arange(0, 32, 4, device=wp.device, dtype=torch.int32)
    return ((wp.unsqueeze(-1) >> sh) & 15).reshape(n, k).to(torch.int32)


def make_codes(n, k, bits):
    if bits == 4:
        wp = torch.randint(-2**31, 2**31 - 1, (n, k // 8), dtype=torch.int32, device=DEV)
        u = unpack4(wp, n, k) - 8
    else:
        u = torch.randint(-127, 128, (n, k), dtype=torch.int32, device=DEV)
        wp = (u + 128).to(torch.uint8).view(torch.int32).reshape(n, k // 4)
    return wp, u


def scale_sets(n, k):
    mag = (torch.rand(n, k // 128, device=DEV) * 0.01 + 0.002)
    sign = torch.where(torch.rand(n, k // 128, device=DEV) < 0.5, -1.0, 1.0)
    return {"pos": mag.bfloat16(), "mixed": (mag * sign).bfloat16(), "neg": (-mag).bfloat16()}


def repack(wp, sc, n, k, bits):
    if bits == 4:
        dq = torch.empty(n * k // 2, dtype=torch.uint8, device=DEV)
        fn = "qe_repack_w4"
    else:
        dq = torch.empty(n * k, dtype=torch.uint8, device=DEV)
        fn = "qe_repack_q8"
    ds = torch.empty(n * (k // 128), dtype=torch.bfloat16, device=DEV)
    qe.call(fn, wp, sc, n, k, dq, ds)
    return dq, ds


def ref_y(x, u, sc):
    w = u.double() * sc.double().repeat_interleave(128, dim=1)
    return x.double() @ w.T


def glu_ref(y):
    """non-GLU outputs of the GLU row layout (each 16-row tile: 8 gate rows then their 8 up rows) -> act [m, n/2]"""
    m, n = y.shape
    t = y.reshape(m, n // 16, 2, 8)
    g, up = t[:, :, 0], t[:, :, 1]
    return (g / (1 + torch.exp(-g)) * up).reshape(m, n // 2)


def err(y, r):
    return ((y.double() - r).abs().max() / r.abs().max().clamp_min(1e-30)).item()


def check(name, outs, refs, glu):
    """outs / refs: {set: tensor}; rules 1-3 of the module doc. The floor of rule 1 is one bf16 step (2^-8) for the
    GLU paths (bf16 act output: their error is the output rounding) and 1e-3 otherwise; a dropped or flipped sign
    gives errors of order 1"""
    e = {s: err(outs[s], refs[s]) for s in outs}
    floor = 2.0 ** -8 if glu else 1e-3
    ok = e["mixed"] <= 1.5 * max(e["pos"], floor) and e["neg"] <= 1.5 * max(e["pos"], floor)
    exact = None
    if not glu:
        exact = torch.equal(outs["neg"].float(), -outs["pos"].float())
        ok = ok and exact
    if not ok:
        FAIL.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name:52s} err pos {e['pos']:.2e} mixed {e['mixed']:.2e} neg {e['neg']:.2e}"
          + ("" if glu else f"  y(-s) == -y(s): {exact}"), flush=True)


ONLY = None


def run(name, bits, n, k, ms, launch, glu=False, out_bf16=False):
    """launch(dq, ds, x, y, m) -> False when the path declines this shape"""
    if ONLY and ONLY not in name:
        return
    wp, u = make_codes(n, k, bits)
    S = scale_sets(n, k)
    packs = {s: repack(wp, S[s], n, k, bits) for s in S}
    for m in ms:
        x = (torch.randn(m, k, device=DEV) * torch.exp(torch.randn(1, k, device=DEV) * 0.5)).bfloat16()
        outs, refs, declined = {}, {}, False
        for s, (dq, ds) in packs.items():
            ow = n // 2 if glu else n
            y = torch.zeros(m, ow, device=DEV, dtype=torch.bfloat16 if (glu or out_bf16) else torch.float32)
            if launch(dq, ds, x, y, m) is False:
                declined = True
                break
            torch.cuda.synchronize()
            outs[s] = y.float()
            r = ref_y(x, u, S[s])
            refs[s] = glu_ref(r) if glu else r
        if declined:
            print(f"--   {name} m={m}: path declines the shape")
            continue
        check(f"{name} m={m}", outs, refs, glu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="run only the paths whose name contains this text (e.g. GLU)")
    a = ap.parse_args()
    global ONLY
    ONLY = a.only or None
    qe.call("qe_gemv_workspace_init")
    n, k = 2048, 5120
    dec = [1, 2, 3, 4, 8, 16] if a.quick else [1, 2, 3, 4, 5, 8, 9, 12, 16, 24, 32]
    pre = [64, 512] if a.quick else [17, 64, 200, 512, 1024]

    def xh_buf(m):
        return torch.empty(max(m, 32) * k, dtype=torch.float16, device=DEV)

    # ---- INT4 decode
    run("gemv_w4 (bf16 x)", 4, n, k, dec, lambda q, s, x, y, m: qe.call("qe_gemv_w4", q, s, n, k, x, y, m))
    run("gemv_w4 GLU", 4, n, k, [1, 4, 8], lambda q, s, x, y, m: qe.call("qe_gemv_w4g", q, s, n, k, x, y, m, 1), glu=True)
    run("gemv_w4h (XH)", 4, n, k, dec, lambda q, s, x, y, m: qe.call("qe_gemv_w4h", q, s, n, k, x, y, m, 0, xh_buf(m), None))
    run("gemv_w4h GLU", 4, n, k, [1, 2, 4, 8], lambda q, s, x, y, m:
        qe.call("qe_gemv_w4h", q, s, n, k, x, y, m, 1, xh_buf(m), None), glu=True)

    def wide(q, s, x, y, m):
        xh = xh_buf(m)
        qe.call("qe_xh_pack", x, k, m, xh, k)
        return bool(qe._LIB.qe_gemv_w4hxx(qe._p(q), qe._p(s), n, k, qe._p(xh), qe._p(y), m, 0, k))
    run("gemv_w4hx (wide)", 4, n, k, [2, 4, 8, 16], wide)

    def skinny(q, s, x, y, m):
        return bool(qe._LIB.qe_skinny_w4(qe._p(q), qe._p(s), n, k, qe._p(x), qe._p(y), m, 0))
    run("skinny_w4", 4, n, k, [9, 16, 24, 32], skinny)
    # ---- INT4 prefill
    run("gemm_w4 (default prefill)", 4, n, k, pre, lambda q, s, x, y, m: qe.call("qe_gemm_w4", q, s, n, k, x, y, m))
    for G in (32, 64, 128):
        for ci in range(4):
            run(f"gemm_w4_i8 G{G} ci{ci}", 4, n, k, [512] if a.quick else [64, 512],
                lambda q, s, x, y, m, G=G, ci=ci: qe.call("qe_gemm_w4_i8", q, s, n, k, x, y, m, G, ci, 0))
    for var in (1, 2, 22, 26, 100):  # kernel variants of gemm_i8_dispatch (i8t, warp-specialized, continuous stream, ..)
        run(f"gemm_w4_i8 G64 ci1 var{var}", 4, n, k, [512],
            lambda q, s, x, y, m, var=var: qe.call("qe_gemm_w4_i8", q, s, n, k, x, y, m, 64, 1, var))
    for var in (0, 100):
        run(f"gemm_w4_i8 GLU G64 ci1 var{var}", 4, n, k, [512],
            lambda q, s, x, y, m, var=var: qe.call("qe_gemm_w4_i8_glu", q, s, n, k, x, y, m, 64, 1, var), glu=True)
    # ---- Q8 (INT8 checkpoints)
    for h16 in (0, 1):
        run(f"gemv_q8 h16={h16}", 8, n, k, [1, 4, 8, 16], lambda q, s, x, y, m, h16=h16:
            qe.call("qe_gemv_q8", q, s, n, k, x, y, m, 0, h16, xh_buf(m), None))
    run("gemm_q8 (default)", 8, n, k, pre, lambda q, s, x, y, m: qe.call("qe_gemm_q8", q, s, n, k, x, y, m, 0, 0, 0))
    for G in (32, 64):
        run(f"gemm_q8 W8A8 G{G} ci1", 8, n, k, [512], lambda q, s, x, y, m, G=G:
            qe.call("qe_gemm_q8", q, s, n, k, x, y, m, 0, G, 1))
    print(f"{len(FAIL)} failed" + (": " + ", ".join(FAIL) if FAIL else ""))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
