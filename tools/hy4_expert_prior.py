#!/usr/bin/env python3
"""Build Hy4-Flash per-layer routing prior (expert_prior.bin) from HY4_ROUTE_DUMP counts.

Input: binary file written by Hy4 engine when HY4_ROUTE_DUMP=<path> is set.
Format: appended records of [41][512] uint64 routing hit counts (layers 1..41, experts 0..511).
Output: MODEL_DIR/expert_prior.bin ([41][512] float32 per-token routing probability).

Also prints routing skew statistics showing expected decode hit rate for flat vs
prior-weighted non-uniform VRAM allocation at 4x 24 GB (~239..275 slots/layer).
"""
import sys
import numpy as np

NL_MOE = 41
NE = 512
TOPK = 16


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <route_dump.bin> <out_expert_prior.bin>", file=sys.stderr)
        sys.exit(2)
    in_path, out_path = sys.argv[1], sys.argv[2]
    raw = np.fromfile(in_path, dtype=np.uint64)
    rec = NL_MOE * NE
    if raw.size == 0 or raw.size % rec != 0:
        raise SystemExit(f"bad route dump size {raw.size} (expected multiple of {rec})")
    recs = raw.reshape(-1, NL_MOE, NE).astype(np.float64)  # [NREC, 41, 512]
    # Balance domains: normalize each dumped conversation record to probability distribution
    # (weighted by sqrt(tokens) so one 90K repetitive prompt does not drown out diverse short/code prompts).
    rec_toks = recs.sum(axis=(1, 2)) / float(NL_MOE * TOPK)
    weights = np.sqrt(np.maximum(rec_toks, 1.0))
    probs = np.zeros((NL_MOE, NE), dtype=np.float64)
    w_sum = 0.0
    for i in range(recs.shape[0]):
        lt = recs[i].sum(axis=1, keepdims=True) / float(TOPK)
        probs += weights[i] * (recs[i] / np.maximum(lt, 1.0))
        w_sum += weights[i]
    probs /= max(w_sum, 1.0)
    probs.astype(np.float32).tofile(out_path)

    counts = recs.sum(axis=0)
    tot_toks = float(rec_toks.sum())
    never = int((counts == 0).sum())
    print(f"Wrote {out_path}: {recs.shape[0]} records (~{tot_toks:.0f} total tokens, sqrt-balanced) across {NL_MOE} MoE layers (never routed: {never}/{counts.size})")

    # Compare expected static hit rate: flat K slots/layer vs greedy global top-(41*K)
    for k_avg in (239, 265, 285):
        total_slots = NL_MOE * k_avg
        flat_hits = 0.0
        for l in range(NL_MOE):
            s = np.sort(probs[l])[::-1]
            flat_hits += s[:k_avg].sum()
        flat_rate = flat_hits / (NL_MOE * TOPK) * 100.0

        flat_p = probs.reshape(-1)
        idx = np.argpartition(flat_p, -total_slots)[-total_slots:]
        nonunif_rate = flat_p[idx].sum() / (NL_MOE * TOPK) * 100.0
        per_layer = np.bincount(idx // NE, minlength=NL_MOE)
        print(
            f"  budget {k_avg:3d}/512 avg ({k_avg/NE*100:4.1f}%): "
            f"flat static hit={flat_rate:5.2f}% -> non-uniform prior hit={nonunif_rate:5.2f}% "
            f"(+{nonunif_rate - flat_rate:.2f} pp, per-layer slots min={per_layer.min()} max={per_layer.max()})"
        )


if __name__ == "__main__":
    main()
