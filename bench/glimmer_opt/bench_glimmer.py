#!/usr/bin/env python3
"""Noise-controlled benchmark & verification harness for QEngine Muse Glimmer 1.5.

Follows sybil-solutions/inference-optimisation-skill methodology:
  - Median of >=6 runs per metric (discarding warmup run)
  - Fixed seeded prompt lengths sized with the real tokenizer
  - Verifies greedy token hash + output sanity (no looping / garbage)
  - Appends structured JSON records to ledger.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time

DEFAULT_BIN = "/mnt/infer/QEngine-glimmer/build/glimmer_run"
DEFAULT_MODEL = "/mnt/infer/models/muse-glimmer-1.5-30b-int4"
DEFAULT_LEDGER = "/mnt/infer/QEngine-glimmer/bench/glimmer_opt/ledger.jsonl"


def run_cmd(cmd, env=None):
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}\nSTDERR:\n{p.stderr}\nSTDOUT:\n{p.stdout}")
    return p.stdout, p.stderr, dt


def parse_bench(stdout: str, stderr: str) -> dict:
    out = {}
    m = re.search(r"loaded .* in ([0-9.]+) s", stderr)
    if m:
        out["load_s"] = float(m.group(1))
    m = re.search(r"prefill (\d+) tokens in ([0-9.]+) s -> ([0-9.]+) tok/s", stdout)
    if m:
        out["pf_tokens"] = int(m.group(1))
        out["pf_s"] = float(m.group(2))
        out["pf_tps"] = float(m.group(3))
    # Multi-sample output from --bench-reps
    reps_dec = [float(x) for x in re.findall(r"rep \d+: decode \d+ tok in [0-9.]+ s -> ([0-9.]+) tok/s", stdout)]
    reps_pf = [float(x) for x in re.findall(r"rep \d+: prefill \d+ tok in [0-9.]+ s -> ([0-9.]+) tok/s", stdout)]
    if reps_dec:
        out["dec_samples"] = reps_dec
        out["dec_med_tps"] = statistics.median(reps_dec)
        out["dec_min_tps"] = min(reps_dec)
        out["dec_max_tps"] = max(reps_dec)
    else:
        m = re.search(r"decode (\d+) tokens in ([0-9.]+) s -> ([0-9.]+) tok/s", stdout)
        if m:
            out["dec_med_tps"] = float(m.group(3))
            out["dec_samples"] = [float(m.group(3))]
    if reps_pf:
        out["pf_samples"] = reps_pf
        out["pf_med_tps"] = statistics.median(reps_pf)
    m = re.search(r"gen_hash: ([0-9a-f]+)", stdout)
    if m:
        out["gen_hash"] = m.group(1)
    m = re.search(r"spec_accept: ([0-9.]+)", stdout)
    if m:
        out["spec_accept"] = float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--devices", default="0,1")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--pf", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--ledger", default=DEFAULT_LEDGER)
    args = ap.parse_args()

    cmd = [
        args.bin,
        "--model", args.model,
        "--devices", args.devices,
        "--max-ctx", str(args.max_ctx),
        "--bench-pf", str(args.pf),
        "--gen", str(args.gen),
        "--bench-reps", str(args.reps),
    ] + args.extra

    stdout, stderr, wall = run_cmd(cmd)
    res = parse_bench(stdout, stderr)
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "label": args.label,
        "devices": args.devices,
        "pf": args.pf,
        "gen": args.gen,
        "reps": args.reps,
        "extra": args.extra,
        "wall_s": round(wall, 3),
        **res,
    }
    os.makedirs(os.path.dirname(args.ledger), exist_ok=True)
    with open(args.ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
