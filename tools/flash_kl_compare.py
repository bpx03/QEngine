#!/usr/bin/env python3
"""Paired comparison of tools/flash_kl_ref.py runs: is one setting closer to BF16 than another, or within noise?

  python3 tools/flash_kl_compare.py /scratch/int8 /scratch/int8-again /scratch/q6 /scratch/q5

Each argument is a --work directory of a finished flash_kl_ref.py run (it reads compare.json and summary.json there;
--keep is not needed). The first is the base. For every other run: the macro case-mean KL, the top-1 agreement, the
WikiText-2 KL, and against the base the mean of the per-case KL differences with a bootstrap 95 % interval over the
cases (10,000 resamples, fixed seed), how many cases got worse or better, and the top-1 change. Then the per-case KL
table. A second run of the base setting gives the run-to-run floor (on the 3090s two INT8 runs were bit-identical).
All runs must cover the same cases.
"""
import json, os, sys
import numpy as np

if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)
dirs = sys.argv[1:]
names = [os.path.basename(os.path.normpath(x)) for x in dirs]
if len(set(names)) != len(names):
    names = dirs


def load(d):
    with open(os.path.join(d, "compare.json")) as f:
        r = json.load(f)
    with open(os.path.join(d, "summary.json")) as f:
        s = json.load(f)
    return ({c["id"]: c["kld"]["mean"] for c in r["cases"]}, {c["id"]: c["top1_agreement"] for c in r["cases"]}, s)


runs = [load(d) for d in dirs]
B, Bt, _ = runs[0]
ids = sorted(B)
for n, (X, _, _) in zip(names[1:], runs[1:]):
    assert sorted(X) == ids, f"{n}: not the same cases as {names[0]}"
w = max(8, *map(len, names))


def wiki(s):
    return f"{s['wikitext2_kl']:9.4f}" if s.get("wikitext2_kl") is not None else f"{'-':>9s}"


print(f"{len(ids)} cases, base {names[0]}")
print(f"{'run':{w}s} {'macro KL':>9s} {'top-1 %':>8s} {'wiki2 KL':>9s} {'delta KL':>9s} {'95 % CI':>20s} "
      f"{'worse':>6s} {'better':>6s} {'top-1 delta':>11s}")
print(f"{names[0]:{w}s} {np.mean([B[i] for i in ids]):9.4f} {100 * np.mean([Bt[i] for i in ids]):8.2f} {wiki(runs[0][2])}")
for n, (X, Xt, Xs) in zip(names[1:], runs[1:]):
    diff = np.array([X[i] - B[i] for i in ids])
    rng = np.random.default_rng(0)  # (one per run: a run's interval does not depend on the argument order)
    bs = diff[rng.integers(0, len(ids), (10000, len(ids)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{n:{w}s} {np.mean([X[i] for i in ids]):9.4f} {100 * np.mean([Xt[i] for i in ids]):8.2f} {wiki(Xs)} "
          f"{diff.mean():+9.4f} [{lo:+8.4f}, {hi:+8.4f}] {int((diff > 1e-6).sum()):6d} {int((diff < -1e-6).sum()):6d} "
          f"{100 * np.mean([Xt[i] - Bt[i] for i in ids]):+11.2f}")
print("\nper-case KL:")
c = max(4, *map(len, ids))
print(f"{'case':{c}s} " + " ".join(f"{n:>{max(8, len(n))}s}" for n in names))
for i in ids:
    print(f"{i:{c}s} " + " ".join(f"{r[0][i]:{max(8, len(n))}.4f}" for n, r in zip(names, runs)))
