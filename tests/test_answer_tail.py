"""[q4-think-tail] answer_tail auto rule: max(512, max_tokens/8), at most max_tokens/2 and 2048, at least 64;
QE_THINK_TAIL (TAIL >= 0) overrides. Before the change 1536 / 2048 kept 192 / 256 tokens (fails on the old rule)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import think_budget  # noqa: E402


def main():
    old = think_budget.TAIL
    think_budget.TAIL = -1
    try:
        want = {6: 64, 100: 64, 128: 64, 300: 150, 1000: 500, 1024: 512, 1536: 512, 2048: 512, 4096: 512,
                8192: 1024, 16384: 2048, 32768: 2048, 262144: 2048}
        got = {n: think_budget.answer_tail(n) for n in want}
        assert got == want, got
        for n in range(128, 40000, 97):  # small caps keep at least half of the reply for thinking
            assert think_budget.answer_tail(n) <= n // 2, n
        think_budget.TAIL = 300
        assert think_budget.answer_tail(2048) == 300
        think_budget.TAIL = 0
        assert think_budget.answer_tail(2048) == 0
    finally:
        think_budget.TAIL = old
    print("ok")


if __name__ == "__main__":
    main()
