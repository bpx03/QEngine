#!/usr/bin/env python3
"""Automated portable-binary ISA audit for all Qwen3.8-Flash-Next W8A16 compiled objects (per generalizations.md §1 & §6.1).
Verifies that every compiled qfn_w8 object in the build tree contains 0 unauthorized AVX/AVX2/FMA/F16C/AVX-512
instructions outside explicitly target-attributed *_avx2 / *_avx512 functions."""
import argparse
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUILD = os.path.normpath(os.path.join(HERE, "..", "build"))

FN_RE = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:")
INS_RE = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*([a-z0-9]+)\b(.*)$")
SIMD_REG_RE = re.compile(r"%[yz]mm\d+")


def audit_object(obj):
    out = subprocess.check_output(["objdump", "-d", "-C", obj], text=True)
    cur_fn = ""
    cur_allowed = False
    avx_fns = set()
    bad = []
    for line in out.splitlines():
        m = FN_RE.match(line)
        if m:
            cur_fn = m.group(1)
            cur_allowed = ("_avx2" in cur_fn) or ("_avx512" in cur_fn)
            if cur_allowed:
                avx_fns.add(cur_fn)
            continue
        im = INS_RE.match(line)
        if not im:
            continue
        mnem, ops = im.group(1), im.group(2)
        is_vex = mnem.startswith("v") or bool(SIMD_REG_RE.search(ops))
        if is_vex and not cur_allowed:
            bad.append((cur_fn, line.strip()))
    return bad, avx_fns


def discover_objects(build_dir):
    pats = [
        os.path.join(build_dir, "CMakeFiles", "qfn_w8_obj.dir", "src", "models", "qfn_w8", "*.o"),
        os.path.join(build_dir, "CMakeFiles", "qflash_w8.dir", "src", "models", "qfn_w8", "*.o"),
        os.path.join(build_dir, "CMakeFiles", "flash_w8_run.dir", "src", "models", "qfn_w8", "*.o"),
    ]
    objs = []
    for p in pats:
        objs.extend(sorted(glob.glob(p)))
    return sorted(set(objs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default=DEFAULT_BUILD, help="CMake build directory containing qfn_w8_obj/qflash_w8 objects")
    ap.add_argument("objects", nargs="*", help="Explicit .o paths to audit (optional; overrides --build-dir discovery)")
    args = ap.parse_args()

    objs = args.objects if args.objects else discover_objects(args.build_dir)
    if not objs:
        print(f"FAIL: no qfn_w8 object files found in {args.build_dir}; build qfn_w8_obj/qflash_w8 first", file=sys.stderr)
        sys.exit(1)

    if not args.objects:
        basenames = {os.path.basename(o) for o in objs}
        for req in ("tier_lane.cpp.o", "exchange_pp.cpp.o", "engine.cu.o"):
            if req not in basenames:
                print(f"FAIL: required object {req} missing in {args.build_dir} (found: {sorted(basenames)})", file=sys.stderr)
                sys.exit(1)

    total_bad = 0
    total_avx_fns = 0
    for obj in objs:
        if not os.path.isfile(obj):
            print(f"FAIL: object not found: {obj}", file=sys.stderr)
            sys.exit(1)
        bad, avx_fns = audit_object(obj)
        total_avx_fns += len(avx_fns)
        if bad:
            total_bad += len(bad)
            print(f"FAIL: found {len(bad)} unauthorized AVX/VEX/EVEX instruction(s) outside *_avx2/*_avx512 in {obj}:", file=sys.stderr)
            for fn, ln in bad[:20]:
                print(f"  [{fn}] {ln}", file=sys.stderr)

    if total_bad:
        sys.exit(1)
    if total_avx_fns == 0:
        print(f"FAIL: expected target-attributed *_avx2 functions across audited objects ({objs}), found none", file=sys.stderr)
        sys.exit(1)

    print(
        f"test_qfn_w8_isa: OK (0 unauthorized AVX/VEX/EVEX instructions across {len(objs)} qfn_w8 object(s); "
        f"{total_avx_fns} target-attributed AVX2 function(s) verified)"
    )


if __name__ == "__main__":
    main()
