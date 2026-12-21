#!/usr/bin/env python3
"""Forced close of the reasoning against the Mistral 5 server's run-ahead (host only, no cards, a few ms).

The worker of the Mistral 5 library steps a slot while its queue holds fewer than AHEAD tokens; a step adds up to STEP_MAX
(src/models/mistral5/capi_srv.h), so up to AHEAD + STEP_MAX - 1 tokens wait beyond those the server took
(qe_ahead_tokens). The server asks for lockstep when ThinkControl.near() holds (server/features/think_budget.py) and holds
the engine's limit at the due point once it has seen a count within APPROACH tokens of it. If one take jumps over that
window the close comes late and the reply differs from the same request alone (tests/mistral5_multi_test.py: 32
conversations, one of them, from the second round on). This walks the worst schedule (every take finds a full queue)
from every start phase with the real near() and checks that the server always sees a count inside the window before the
due point.

  python3 tests/mistral5_ahead_unit.py
"""
import os
import re
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'server'))
from features import think_budget as tb  # noqa: E402

src = open(os.path.join(ROOT, 'src/models/mistral5/capi_srv.h')).read()
AHEAD = int(re.search(r'constexpr int AHEAD = (\d+);', src).group(1))
m = re.search(r'constexpr int STEP_MAX = (\d+);', src + open(os.path.join(ROOT, 'src/models/mistral5/engine.h')).read())   # (engine.h since review L2)
STEP = int(m.group(1)) if m else 8                     # (before the fix: MTPR = 8, kernels/drafter.cuh)
capi = open(os.path.join(ROOT, 'src/models/mistral5/capi.cpp')).read()
REPORTS = 'qe_ahead_tokens' in capi and 'return AHEAD + STEP_MAX - 1;' in capi
Q = AHEAD + STEP - 1                                   # tokens queued beyond the taken ones at most


def state(budget, ahead):
    """A ThinkControl with a thinking budget, nothing else: near() as the scheduler calls it."""
    s = tb.ThinkControl.__new__(tb.ThinkControl)
    s.fz, s.open, s.can_force, s.failed, s.cyc, s.tail, s.budget, s.n = None, True, True, None, None, 0, budget, 0
    eng = types.SimpleNamespace(ahead=ahead) if ahead else types.SimpleNamespace()
    s.job = types.SimpleNamespace(gen=types.SimpleNamespace(engine=eng), max_new=10 ** 6, n=0)
    return s


def walk(start, due, ahead):
    """Worst schedule from n = start: False when the server never sees a count in [due - APPROACH, due) before the due
    point passes (the close comes late)."""
    s = state(due, ahead)
    n = e = start                                      # tokens the server took; tokens the engine has made
    lock = False
    while n < due:
        if not lock:
            e = n + Q                                  # the worker filled the queue before the scheduler's check
        elif e == n:
            e = n + STEP                               # lockstep: one round, only with an empty queue
        s.n = n
        lock = lock or s.near()                        # qe_set_no_ahead: the worker stops after the step in flight
        n = e                                          # the take: everything queued
        if due - tb.APPROACH <= n < due:
            return True                                # capped (set_limit) with nothing queued past the due point
    return False


def main():
    due = 1000
    ahead = Q if REPORTS else 0                        # what the library reports through qe_ahead_tokens (0: nothing)
    late = [st for st in range(0, Q + STEP) if not walk(st, due, ahead)]
    ok = not late
    print(f"AHEAD {AHEAD}, step {STEP}: up to {Q} tokens queued; qe_ahead_tokens {'reports ' + str(Q) if REPORTS else 'missing'}; "
          f"forced close in time from {Q + STEP - len(late)} of {Q + STEP} start phases" + ("" if ok else f" (late from {late[:6]})"))
    print("ahead: ok" if ok else "ahead: FAILED")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
