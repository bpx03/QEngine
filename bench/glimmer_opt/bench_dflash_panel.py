#!/usr/bin/env python3
"""Diverse real-prompt DFlash-2 speculative decoding panel + block-size sweep.

Tests 4 realistic non-repetitive chat-formatted prompts (reasoning, Python code,
CUDA/systems, technical prose) with Muse Glimmer 1.5's real tokenizer and chat
template. Verifies exact greedy equivalence vs no-spec baseline and sweeps
draft block sizes B in {5, 8, 12, 16}.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

MODEL_DIR = "/mnt/infer/models/muse-glimmer-1.5-30b-int4"
DRAFT_DIR = "/mnt/infer/models/muse-glimmer-1.5-30b-int4-assistant"
BIN = "/mnt/infer/QEngine-glimmer/build/glimmer_run"

PROMPTS = [
    ("reasoning", "A train leaves Chicago at 9:00 AM going 60 mph toward New York (790 miles away). Another train leaves New York at 10:30 AM going 80 mph toward Chicago. At what exact time do they meet, and how far from Chicago? Show your steps clearly."),
    ("python_code", "Write a clean, production-grade Python implementation of a thread-safe LRU cache with per-entry TTL expiration, O(1) get/put using an OrderedDict or doubly linked list, and a comprehensive pytest suite covering eviction, TTL expiry, and concurrent updates."),
    ("cuda_systems", "Explain how FlashAttention-2 tiles Q, K, V in SRAM to achieve O(N) memory complexity, and write a clean CUDA C++ kernel skeleton showing warp-level online softmax rescaling for head_dim=128."),
    ("prose_tech", "Write a detailed technical essay on the architecture of the Apollo Guidance Computer, including its core rope memory, priority-scheduled executive, DSKY interface, and how it recovered from the 1202 alarm during Apollo 11."),
]

def format_prompt(tok: Tokenizer, user_text: str) -> list[int]:
    # Real Muse Glimmer 1.5 chat_template.jinja via Jinja2!
    from jinja2 import Environment
    cfg = json.loads(Path(f"{MODEL_DIR}/tokenizer_config.json").read_text())
    tmpl = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", Path(f"{MODEL_DIR}/chat_template.jinja").read_text())
    env = Environment()
    rendered = env.from_string(tmpl).render(
        messages=[{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        reasoning_effort="medium",
        bos_token=cfg.get("bos_token", "<|begin_of_text|>"),
        eos_token=cfg.get("eos_token", "<|eot|>"),
    )
    return tok.encode(rendered, add_special_tokens=False).ids

def run_prompt(ids: list[int], gen: int, draft: str | None, block: int, devices: str):
    cmd = [
        BIN, "--model", MODEL_DIR, "--devices", devices,
        "--ids", ",".join(map(str, ids)),
        "--gen", str(gen),
    ]
    if draft:
        cmd += ["--draft", draft, "--draft-block", str(block)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = p.stdout
    m_dec = re.search(r"decode:\s+(\d+)\s+tok in\s+([0-9.]+)\s+s\s+\(([0-9.]+)\s+tok/s\)", out)
    m_spec = re.search(r"spec:\s+steps=(\d+)\s+mean_emit=([0-9.]+)\s+mean_acc=([0-9.]+)", out)
    m_gen = re.search(r"^gen:(.*)$", out, re.MULTILINE)
    toks = [int(x) for x in m_gen.group(1).strip().split()] if m_gen else []
    return {
        "n_tok": int(m_dec.group(1)) if m_dec else 0,
        "dec_s": float(m_dec.group(2)) if m_dec else 0.0,
        "tps": float(m_dec.group(3)) if m_dec else 0.0,
        "steps": int(m_spec.group(1)) if m_spec else 0,
        "mean_emit": float(m_spec.group(2)) if m_spec else 1.0,
        "mean_acc": float(m_spec.group(3)) if m_spec else 0.0,
        "toks": toks,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--devices", default="0,1")
    ap.add_argument("--blocks", default="5,8,12,16")
    args = ap.parse_args()

    tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
    blocks = [int(x) for x in args.blocks.split(",")]

    # First run no-spec baseline for exact token equivalence check
    base = {}
    print(f"=== Running No-Spec Baseline (gen={args.gen}) ===")
    for name, text in PROMPTS:
        ids = format_prompt(tok, text)
        r = run_prompt(ids, args.gen, None, 0, args.devices)
        base[name] = (ids, r)
        print(f"  {name:14s}: {r['tps']:6.1f} tok/s ({r['n_tok']} tok in {r['dec_s']:.3f}s)")
        if name == "reasoning":
            preview = tok.decode(r["toks"][:80]).replace("\n", "\\n")
            print(f"    preview: {preview[:160]}...")

    for B in blocks:
        print(f"\n=== DFlash-2 Block Size B={B} (k={B-1} drafts) ===")
        tot_tok = 0
        tot_s = 0.0
        tot_steps = 0
        tot_acc = 0.0
        for name, _ in PROMPTS:
            ids, br = base[name]
            r = run_prompt(ids, args.gen, DRAFT_DIR, B, args.devices)
            # Check exact greedy equivalence!
            n_cmp = min(len(br["toks"]), len(r["toks"]))
            first_diff = -1
            for i in range(n_cmp):
                if br["toks"][i] != r["toks"][i]:
                    first_diff = i
                    break
            match_str = "EXACT" if first_diff == -1 else f"DIFF@{first_diff}"
            ms_step = (r["dec_s"] * 1000.0 / r["steps"]) if r["steps"] else 0.0
            print(f"  {name:14s}: {r['tps']:6.1f} tok/s | emit={r['mean_emit']:4.2f} acc={r['mean_acc']:4.2f} | {ms_step:5.2f} ms/step | {match_str}")
            tot_tok += r["n_tok"]
            tot_s += r["dec_s"]
            tot_steps += r["steps"]
            tot_acc += r["mean_acc"] * r["steps"]
        mean_tps = tot_tok / tot_s if tot_s > 0 else 0.0
        mean_emit = (tot_steps + tot_acc) / tot_steps if tot_steps else 0.0
        ms_step = (tot_s * 1000.0 / tot_steps) if tot_steps else 0.0
        print(f"  >>> AGGREGATE B={B:2d}: {mean_tps:6.1f} tok/s | mean_emit={mean_emit:.2f} (acc={mean_emit-1:.2f}) | {ms_step:.2f} ms/step")

if __name__ == "__main__":
    main()
