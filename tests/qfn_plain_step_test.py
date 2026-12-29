#!/usr/bin/env python3
"""Flash-Next / Qwen4: every way of a single step without drafts forgets the undo of the batched step before it (rb_pos) and counts the reply's budget down (remain). CPU, source text only.
Before 2.7.3 the plain step (--mtp-k 0) did neither: a stop string right after going from several conversations to one could cut to a wrong state."""
import os
import sys

src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src/models/qfn/capi_step.inc")).read().split("\n")
at = [i for i, x in enumerate(src) if "count_step(false, 0, 1)" in x]
bad = [f"line {i + 1}: {w} is not set" for i in at for w in ("q.rb_pos = -1", "q.remain = std::max(0, q.remain - 1)") if not any(w in x for x in src[max(0, i - 8):i])]
print("\n".join(bad) or f"qfn_plain_step_test: {len(at)} of {len(at)} plain steps are complete")
sys.exit(bool(bad) or len(at) < 2)
