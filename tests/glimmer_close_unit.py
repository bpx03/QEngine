"""A forced close of the thinking (server/features/think_budget.py, ThinkControl) over an engine whose steps bring up to so many
tokens, as far as the limit that the server sets allows: at how many thinking tokens does it come? No GPU, no library.

Glimmer steps bring up to 64 tokens (copied drafts), the other engines at most 32. With the window of 32 for all of them the close came
up to 31 tokens late, in 31 of 64 budgets, and where it came depended on the drafts (review of 07440606b..004271364, M2).

    python3 tests/glimmer_close_unit.py
"""
import os
import re
import sys
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
from features import think_budget as tb  # noqa: E402


class Tok:
    def token_to_id(self, t):
        return {"<think>": 1, "</think>": 2}[t]

    def encode(self, s, add_special_tokens=False):
        return NS(ids=[3] * 10 + [2] * ("</think>" in s) + [4])

    def decode(self, ids, skip_special_tokens=False):
        return "ab. "


class Eng:
    def __init__(self, most):
        self.limit, self.forced, self.held = 1 << 30, None, []
        if most:
            self.step_most = most  # what the library reports (qe_step_tokens)

    def set_limit(self, slot, n):
        self.limit = max(1, n)
        self.held.append(self.limit)

    def has(self, f):
        return True

    def force(self, slot, ids):
        self.forced = list(ids)
        return True


def close_at(budget, step, reported, first=1):
    """(thinking tokens at the close, the first limit the server held)"""
    e = Eng(reported)
    ti = tb.ThinkIds(Tok())
    assert ti.ok
    job = NS(ids=[1], gen=NS(im_start=0, engine=e), max_new=100000, n=0, slot=0, det=NS(tok=ti.tok, ids=[]), p={}, lp=None)
    tc = tb.ThinkControl(job, budget, ti, True)
    tc.cyc = None
    k = first
    while e.forced is None:
        t = [50] * min(k, e.limit)
        job.n += len(t)
        job.det.ids += t
        e.limit = max(1, e.limit - len(t))
        tc.track(t)
        tc.after(t)
        k = step
    return tc.n, e.held[0] if e.held else None


bad = 0
for step, reported in ((1, 0), (16, 0), (32, 0), (1, 64), (16, 64), (64, 64)):
    r = [(b, *close_at(b, step, reported)) for b in range(1000, 1064)]
    late = [n - b for b, n, _ in r]
    window = max(h or 0 for _, _, h in r)
    ok = not any(late) and window <= (reported or 32)
    bad += not ok
    print(f"steps of up to {step:2d} tokens, the engine reports {reported or 'nothing'}: close at the budget in {late.count(0)} of {len(late)}, "
          f"at most {max(late)} tokens late; limit held from {window} tokens before it on  {'OK' if ok else 'FAILED'}")
# the engine reports what its steps can bring
cap = open(os.path.join(ROOT, "src/models/glimmer/capi.cpp")).read()
rows = int(re.search(r"GRAPH_ROWS = (\d+)", open(os.path.join(ROOT, "src/models/glimmer/engine.h")).read()).group(1))
ok = "API int qe_step_tokens(void*) { return GRAPH_ROWS; }" in cap and rows == 64
bad += not ok
print(f"the library reports its {rows} rows  {'OK' if ok else 'FAILED'}")
print(f"{bad} failed" if bad else "all passed")
sys.exit(bad != 0)
