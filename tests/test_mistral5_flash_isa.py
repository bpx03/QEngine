#!/usr/bin/env python3
"""Automated x86-64 ISA & dynamic-link portability audit for Mistral 5 Flash binaries/objects.

Verifies via `objdump -d -C` that ZERO AVX / AVX2 / FMA / F16C / AVX-512 instructions appear
in any baseline host function outside explicitly target-attributed `*_avx2` / `*_avx512`
functions (zero SIGILL on pre-AVX2 CPUs), and when auditing a build directory verifies
`libqm5flash.so` has no `libcuda.so` DT_NEEDED stub dependency.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys

SIMD_RE = re.compile(
    r"(%ymm\d+|%zmm\d+|%k[0-7]\b|"
    r"\t(?:v(?:mov|add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|pmadd|padd|psub|"
    r"pmov|punpck|pshuf|palignr|perm|cvt|broadcast|insert|extract|xor|and|or|"
    r"max|min|cmp|gather|scatter|zero(?:upper|all)|dpbusd|dpwssd)\w*))"
)
ALLOWED_FN_RE = re.compile(r"_(avx2|avx512)(?:[^A-Za-z0-9_]|$)")
FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:$")


def audit_object(path):
    res = subprocess.run(["objdump", "-d", "-C", path], capture_output=True, text=True, check=True)
    cur_fn = None
    allowed_hits = 0
    violations = []
    for line in res.stdout.splitlines():
        m = FUNC_HDR_RE.match(line)
        if m:
            cur_fn = m.group(1)
            continue
        if cur_fn is None:
            continue
        if SIMD_RE.search(line):
            if ALLOWED_FN_RE.search(cur_fn):
                allowed_hits += 1
            else:
                violations.append((cur_fn, line.strip()))
    return allowed_hits, violations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="", help="Mistral 5 Flash build directory containing .o / .so files")
    ap.add_argument("--obj", action="append", default=[], help="Explicit .o or ELF binary path(s) to audit")
    args = ap.parse_args()

    if platform.machine().lower() not in ("x86_64", "amd64"):
        print(f"test_mistral5_flash_isa: skipped on non-x86_64 host ({platform.machine()})")
        return 0
    if not shutil.which("objdump"):
        print("test_mistral5_flash_isa: skipped (objdump not found)")
        return 0

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    bdir = args.build_dir or os.path.join(repo, "build_mistral5_flash")
    objs = list(args.obj)
    if not objs:
        for fn in ("m5f_lane.o", "m5f_drafter.o", "m5f_capi.o", "m5f_main.o", "m5f_safetensors.o"):
            p = os.path.join(bdir, fn)
            if os.path.isfile(p):
                objs.append(p)
    if not objs:
        print(f"test_mistral5_flash_isa: FAIL: no Mistral 5 Flash host objects found in {bdir}", file=sys.stderr)
        return 1

    total_allowed = 0
    total_bad = 0
    for obj in objs:
        allowed, bad = audit_object(obj)
        total_allowed += allowed
        total_bad += len(bad)
        print(f"test_mistral5_flash_isa: {obj}: {allowed} target-attributed SIMD insns, {len(bad)} unauthorized baseline insns")
        for fn, insn in bad[:20]:
            print(f"  VIOLATION in <{fn}>: {insn}", file=sys.stderr)

    so = os.path.join(bdir, "libqm5flash.so")
    if not args.obj and os.path.isfile(so) and shutil.which("readelf"):
        rd = subprocess.run(["readelf", "-d", so], capture_output=True, text=True, check=True).stdout
        if "libcuda.so" in rd:
            print(f"test_mistral5_flash_isa: FAIL: {so} has DT_NEEDED libcuda.so (must use dynamic CUDA VMM)", file=sys.stderr)
            return 1
        print(f"test_mistral5_flash_isa: {so}: 0 libcuda.so DT_NEEDED (dynamic VMM OK)")

    if total_allowed == 0:
        print("test_mistral5_flash_isa: FAIL: expected >0 SIMD instructions inside *_avx2 target functions", file=sys.stderr)
        return 1
    if total_bad > 0:
        print(f"test_mistral5_flash_isa: FAIL: {total_bad} unauthorized SIMD instructions outside *_avx2/*_avx512", file=sys.stderr)
        return 1
    print("test_mistral5_flash_isa: PASS (0 unauthorized AVX/VEX/EVEX instructions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
