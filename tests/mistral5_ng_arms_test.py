#!/usr/bin/env python3
"""Mistral 5: everything that depends on the number of cards names its numbers of cards (src/models/mistral5/kv_split.h, ng_pick).

CPU, source text only. A bare #else behind #if M5_NG meant "2 cards" when there were two builds; four cards would have taken it without a word. Refused:
  - a bare #else in a chain of arms on M5_NG; a chain of two and more arms that leaves one of 1, 2, 3, 4 cards out, or gives one of them two arms
  - "NG == 3 ? a : b" and its like: ng_pick(one, two, three, four) asks for all four values
  - any other comparison of NG with a number in the code, and an arm for "not N cards" (#if M5_NG != 3), but for the places in ALLOWED: each of them was looked at for four cards and for one
A single #if without further arms is fine: something that only this number of cards has.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS = (1, 2, 3, 4)
SUFFIX = {".cuh", ".cu", ".h", ".cpp"}
# file, text of the line: comparisons that are right for 1, 2, 3 and 4 cards. One that is not found any more has to go
ALLOWED = [
    ("kv_split.h", "NG == 1 ? one : NG == 2 ? two : NG == 3 ? three : four"),          # ng_pick itself
    ("kv_split.h", "static_assert(NG >= 1 && NG <= 4"),
    ("kv_plan.h", "if constexpr (NG == 1) { h[0]"),                    # a chain with an arm for each
    ("kv_plan.h", "else if constexpr (NG == 2) { for"),
    ("kv_plan.h", "else if constexpr (NG == 3) { for"),
    ("kv_plan.h", "static_assert(NG <= 4"),
    ("step_uneven.cuh", "NG != 3 ? ng_pick("),                         # the uneven split is there on 3 cards only, and says so
    ("kernels/router.cuh", "TOG = HALF || NG == 4"),                   # an exchange form that 2 and 3 cards keep as it was
    ("load_own.cuh", "if (NG == 4 && k.r == q.vis && t < 20ull << 30)"),   # what pool_spare (state.cuh) has already taken off four small cards
    ("state.cuh", "if (NG == 4 && cudaMemGetInfo"),                    # the limit of what peers can map was met on four cards only (#191); there capi.cpp has the way on
]


def holds(cond, ng):
    """The condition of an arm for a number of cards; None: not one on M5_NG alone."""
    c = re.sub(r"//.*|/\*.*?\*/", "", cond).strip()
    if not re.fullmatch(r"[\sM5_NG0-9=!<>&|()]*", c):
        return None
    c = c.replace("&&", " and ").replace("||", " or ").replace("M5_NG", str(ng))
    return bool(eval(c, {"__builtins__": {}}))   # digits, comparisons, and / or only: checked above


USED = set()


def problems(text, name="text"):
    out, stack = [], []
    for no, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if m:
            word, rest = m[1], m[2]
            if word in ("if", "ifdef", "ifndef"):
                # inside an arm of another chain: only the numbers of cards that get there
                reach = [g for g in CARDS if all(s["arms"] is None or holds(s["arms"][-1], g) for s in stack)]
                stack.append({"at": no, "arms": [rest] if word == "if" and "M5_NG" in rest else None, "reach": reach})
                if word == "if" and re.search(r"M5_NG\s*!=", rest):
                    out.append(f"{name}:{no}: an arm for \"not so many cards\": name the numbers it is for")
            elif not stack:
                out.append(f"{name}:{no}: #{word} without #if")
            elif word == "elif":
                if stack[-1]["arms"] is not None:
                    stack[-1]["arms"].append(rest)
            elif word == "else":
                if stack[-1]["arms"] is not None:
                    out.append(f"{name}:{no}: bare #else behind #if M5_NG (line {stack[-1]['at']}): name the numbers of cards")
            else:
                c = stack.pop()
                if c["arms"] and len(c["arms"]) > 1:
                    for ng in c["reach"]:
                        n = [holds(a, ng) for a in c["arms"]]
                        if None in n:
                            out.append(f"{name}:{c['at']}: an arm that is not a condition on M5_NG alone")
                            break
                        if sum(n) != 1:
                            out.append(f"{name}:{c['at']}: {sum(n)} arms for {ng} cards")
            continue
        code = re.sub(r"//.*", "", line)
        ok = [a for a in ALLOWED if name.endswith("/" + a[0]) and a[1] in line]
        USED.update(ok)
        if ok:
            continue
        if re.search(r"\bNG\s*[=!]=\s*\d\s*\?", code) and "ng_pick" not in code:
            out.append(f"{name}:{no}: a choice by the number of cards with two values: use ng_pick(one, two, three, four)")
        elif re.search(r"(?<!% )\b(?:M5_)?NG\s*(?:[=!]=|[<>]=?)\s*\d", code):
            out.append(f"{name}:{no}: NG compared with a number: right for one and for four cards? Then into ALLOWED of this test")
    return out


def selftest():
    bad = {
        "else": "#if M5_NG == 3\na\n#else\nb\n#endif\n",
        "missing": "#if M5_NG == 3\na\n#elif M5_NG == 2\nb\n#endif\n",
        "no one": "#if M5_NG == 3\na\n#elif M5_NG == 2 || M5_NG == 4\nb\n#endif\n",
        "twice": "#if M5_NG == 3\na\n#elif M5_NG == 2 || M5_NG == 3\nb\n#elif M5_NG == 4 || M5_NG == 1\n#endif\n",
        "ternary": "constexpr int X = NG == 3 ? 1 : 2;\n",
        "macro": "constexpr int X = M5_NG == 3 ? 1 : 2;\n",
        "and": "if (NG == 3 && x) y();\n",
        "not": "#if M5_NG != 3\na\n#endif\n",
    }
    good = {
        "all": "#if M5_NG == 3\na\n#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 4\nb\n#endif\n",
        "one": "#if M5_NG == 4\na\n#endif\n",
        "other": "#ifdef M5_PROF\na\n#else\nb\n#endif\n",
        "pick": "constexpr int X = ng_pick(0, 1, 2, 3);   // NG == 3 ? 2 : 1 before\n",
        "nested": "#if M5_NG == 4\n#ifdef X\na\n#else\nb\n#endif\n#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3\nc\n#endif\n",
        "inner": "#if M5_NG == 4 || M5_NG == 1\na\n#elif M5_NG == 2 || M5_NG == 3\n#if M5_NG == 3\nb\n#elif M5_NG == 2\nc\n#endif\n#endif\n",
    }
    fails = [f"selftest: {k} not refused" for k, v in bad.items() if not problems(v)]
    return fails + [f"selftest: {k} refused: {problems(v)}" for k, v in good.items() if problems(v)]


def main():
    files = [f for f in sorted((ROOT / "src/models/mistral5").rglob("*")) if f.suffix in SUFFIX]
    out = selftest()
    for f in files:
        out += problems(f.read_text(), str(f.relative_to(ROOT)))
    out += [f"ALLOWED: not there any more: {a}" for a in ALLOWED if a not in USED]
    for p in out:
        print(p)
    print(f"mistral5_ng_arms_test: {len(files)} files, {len(out)} problems")
    return 1 if out or not files else 0


if __name__ == "__main__":
    sys.exit(main())
