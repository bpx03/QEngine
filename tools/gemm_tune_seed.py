#!/usr/bin/env python3
"""[gemm-src-key] Seed a GEMM tuning table with the choices of an older one.

    gemm_tune_seed.py [--force] OLD NEW

OLD, NEW: tables in ~/.cache/qengine (gemm_tune-<model>-<hash>.txt). NEW must exist (the engine writes it after its
first tuned key). NEW keeps its header (the current build's key); every choice of OLD is copied in, OLD wins on a key
both hold; device sections are matched by their full line. The two headers must be equal on every line except the
build-key lines (qengine-gemm-tune, built, build, gemm src, nvcc, archs): model, env, cands, cuda driver. ([gemm-rt-key]
version 2 tables carry "cuda runtime R driver D", version 3 "cuda driver D": compared as "cuda driver D".)
--force seeds anyway (the differing lines are printed). NEW is written through a temporary file + rename (the
engine's own way).

Run it with no engine using the table: a running engine keeps its own choices, puts them back on its next save, and
does not see the seeded ones until restart.

Use it only when the GEMM kernels did not change between the build that wrote OLD and the current one (e.g. a v1 table,
keyed per build, from the last release): then the new build keeps the old build's tile choices instead of redrawing the
near-ties, and greedy texts / MTP acceptance stay comparable across releases. With changed kernels let the engine tune.
"""
import os
import sys


def parse(path):
    hdr, devs, dev, ended = [], {}, None, False
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "end":
                ended = True
                break
            if line.startswith("device "):
                dev = line
                devs.setdefault(dev, {})
                continue
            if dev is None:
                hdr.append(line)
                continue
            p = line.split()
            if len(p) != 6:
                sys.exit(f"{path}: bad line {line!r}")
            devs[dev][tuple(int(x) for x in p[:4])] = (int(p[4]), int(p[5]))
    if not ended:
        sys.exit(f"{path}: no 'end' line (truncated)")
    return hdr, devs


KEY_LINES = ("qengine-gemm-tune", "built ", "build ", "gemm src ", "nvcc ", "archs ")  # expected to differ


def setup_lines(hdr):
    out = []
    for h in hdr:
        if h.startswith(KEY_LINES):
            continue
        p = h.split()
        if len(p) == 5 and p[:2] == ["cuda", "runtime"] and p[3] == "driver":  # (version 2: runtime not in the key since 3)
            h = "cuda driver " + p[4]
        out.append(h)
    return out


def main():
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    if len(args) != 2:
        sys.exit(__doc__)
    old, new = args
    for p in (old, new):
        if not os.path.isfile(p):
            sys.exit(f"{p}: no such file" + (" (NEW is written by the engine after its first tuned key: start it "
                                              "once, stop it, then seed)" if p == new else ""))
    ho, do = parse(old)
    hn, dn = parse(new)
    so, sn = setup_lines(ho), setup_lines(hn)
    if not any(h.startswith("model ") for h in sn):
        sys.exit(f"{new}: no model line in the header")
    if so != sn:
        print("setup lines differ (OLD was tuned for another model / env / candidates / CUDA):", file=sys.stderr)
        for h in so:
            if h not in sn:
                print(f"  OLD  {h}", file=sys.stderr)
        for h in sn:
            if h not in so:
                print(f"  NEW  {h}", file=sys.stderr)
        if not force:
            sys.exit("not seeded; pass --force to seed anyway")
        print("--force: seeding anyway", file=sys.stderr)
    changed = added = 0
    for dev, m in do.items():
        t = dn.setdefault(dev, {})
        for k, v in m.items():
            if k not in t:
                added += 1
            elif t[k] != v:
                changed += 1
            t[k] = v
    out = "\n".join(hn) + "\n"
    for dev in sorted(dn):
        out += dev + "\n"
        for k in sorted(dn[dev]):
            out += "%d %d %d %d %d %d\n" % (*k, *dn[dev][k])
    out += "end\n"
    tmp = new + ".seed.tmp"
    with open(tmp, "w") as f:
        f.write(out)
    os.replace(tmp, new)
    print(f"{new}: {added} choices added, {changed} changed from {old}; "
          f"{sum(len(m) for m in dn.values())} choices ({len(dn)} devices)")


if __name__ == "__main__":
    main()
