"""CPU test of the thinking loop guard (server/think_budget.py CycleGuard + ThinkControl, QE_THINK_LOOP_GUARD) on the
mock engine with the grammar tier (tests/mock_engine.c -DMOCK_GRAMMAR): the rule on its own (what fires, what never
does), then the server: a short token cycle inside the thinking gets the forced close and the reply answers
(non-streamed, streamed, tool call after it), legitimate repeats inside the thinking and any repeat in the answer stay
untouched, a run the user's message holds is not a loop, the off-switch, the log line and the /api/stats counter.
No GPU.

  python tests/test_think_cycle_guard.py      # Flash-Next model directory (tokenizer / template)
  QE_MOCK_MODEL=models/Qwen3.8-27B-INT4 python tests/test_think_cycle_guard.py   # 27B
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

MODEL = os.environ.get("QE_MOCK_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
TMP = tempfile.mkdtemp(prefix="qe_cycle_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"
os.environ["QE_THINK_LOOP_GUARD"] = "1"   # [loop-guards-def] on by default for Qwen4 only: this tests the guard itself

import app  # noqa: E402
import think_budget  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TOOLS_OAI = [{"type": "function", "function": {"name": "Bash", "description": "Run a shell command",
              "parameters": {"type": "object", "required": ["command"],
                             "properties": {"command": {"type": "string"}}}}}]
HEAD = "".join(f"Step {i}: check case {i * 7 % 13} against rule {i % 5}.\n" for i in range(1, 8))
W = "天气"  # one token (a neutral word: any letter token repeated is the same case)
LOOP = "The file is the final version," + W * 40 + "\n"
QUOTED = "the key is sk-" + "x" * 32 + " and the hash " + "f" * 40 + ", sequence " + "AT" * 11
LEGIT = ("Code: f(g(h(x)))))) and a == b, then 1111111111 and ======== / -------- rules, printf(\"%s%s%s%s%s\"), "
         "a grid X X X X X X, 哈哈 and 看看 are fine, 哈哈哈哈 too.\n")
ANSWER = "The answer is 42."
TOOL = "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call><|im_end|>"
R_LOOP = HEAD + LOOP + "More thinking.\n</think>\n\n" + ANSWER + "<|im_end|>"
R_LOOP_TOOL = HEAD + LOOP + "\n</think>\n\n" + TOOL
R_LEGIT = HEAD + LEGIT + "\n</think>\n\n" + ANSWER + "<|im_end|>"
R_ANS_LOOP = HEAD + "\n</think>\n\nAnswer: " + W * 12 + " done.<|im_end|>"
R_QUOTED = HEAD + "The user wrote: " + QUOTED + ".\n</think>\n\n" + ANSWER + "<|im_end|>"


def sse(text):
    out = []
    for block in text.split("\n\n"):
        data = [l[6:] for l in block.splitlines() if l.startswith("data: ")]
        if data and data[0] != "[DONE]":
            out.append(json.loads(data[0]))
    return out


def rule_units(tok):
    """CycleGuard alone, over the tokenized text (fed token by token as the server does)."""
    def fires(s, prompt=""):
        g = think_budget.CycleGuard(tok, {}, tok.encode(prompt, add_special_tokens=False).ids)
        for t in tok.encode(s, add_special_tokens=False).ids:
            g.feed(t)
            if g.hit is not None:
                return len(g.hit), g.reps
        return None
    yes = [W * 8, "The file is the final version," + W * 8, " the" * 8, " foo bar" * 4, " alpha beta gamma" * 4,
           "Wait" * 8, "`drozer`, " * 12, "2+" * 20]
    no = [W * 7, " the" * 7, "))))))))))))", "== == == == ==", "1111111111111111", "----------------",
          "%s%s%s%s%s%s", " X X X X X X X X", "哈哈 看看 哈哈哈哈", "\n\n\n\n\n\n\n\n", "    " * 8, " 1 2 1 2 1 2 1 2",
          "Step 1, step 2, step 3, step 4.", " a, b, a, b, a, b",
          # emphasis / lyrics / a word the user asked to repeat: one token, under 8 copies
          "Chorus: la la la la, oh yeah", "I am very very very very tired", "He says: no no no no!",
          "Print hello hello hello hello"]
    # data the request holds, copied into the thinking: a run the prompt holds is not a loop
    quoted = ["hash " + "f" * 40, "key sk-" + "x" * 32, "DNA " + "AT" * 11, "user typed " + "ㅋ" * 10, "m" * 20,
              "z" * 24, "abc" * 6, "Print hello hello hello hello"]
    for s in yes:
        assert fires(s), s
    for s in no:
        assert not fires(s), (s, fires(s))
    for s in quoted:
        assert not fires(s, "Please look at this: " + s + " thanks"), (s, fires(s, s))
    # ... but a run longer than the prompt's fires, and the prompt's other text exempts nothing
    assert fires("AT" * 40, "DNA " + "AT" * 11) and fires(W * 40, "Repeat " + W * 2)
    p, k = fires(W * 12)
    assert p == 1 and k == think_budget.CYCLE_REPS1, (p, k)
    assert fires(" foo bar" * 6) == (2, think_budget.CYCLE_REPS)
    print(f"  rule: {len(yes)} loops caught, {len(no)} legitimate repeats untouched, {len(quoted)} quoted runs exempt")


def main():
    so = os.path.join(TMP, "mockg.so")
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-DMOCK_GRAMMAR", "-o", so,
                           os.path.join(HERE, "mock_engine.c")])
    log = os.path.join(TMP, "log.txt")
    script = os.path.join(TMP, "script.txt")
    args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0",
                           "--stats-file", os.path.join(TMP, "stats.json")])
    tok = args.profile.tokenizer()[0]
    rule_units(tok)
    order = [R_LOOP,       # 1 loop in the thinking: forced close, answer
             R_LOOP,       # 2 the same, streamed
             R_LOOP_TOOL,  # 3 streamed tool call after the forced close
             R_LEGIT,      # 4 legitimate repeats in the thinking: untouched
             R_ANS_LOOP,   # 5 a repeat in the answer: not the guard's
             R_QUOTED,     # 5b runs the user's message holds, quoted in the thinking: untouched
             R_LOOP]       # 6 off-switch
    with open(script, "w") as f:
        for r in order:
            f.write(",".join(map(str, tok.encode(r, add_special_tokens=False).ids)) + "\n")
    os.environ["QE_MOCK_SCRIPT"], os.environ["QE_MOCK_LOG"] = script, log
    gen = app.Generator(args)
    assert gen.can_force, "mock with the grammar tier must enforce"
    c = TestClient(app.build_app(gen, args))
    name = args.served_name
    msgs = [{"role": "user", "content": "Solve it."}]

    def run(fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = fn()
        return r, [l for l in buf.getvalue().splitlines() if "loop guard" in l]

    # 1. non-streamed: the thinking is closed right after the 8th copy (+ the rest of the mock step), then the answer
    r, lines = run(lambda: c.post("/v1/chat/completions", json={"model": name, "messages": msgs}).json())
    m = r["choices"][0]["message"]
    assert m["content"] == ANSWER and r["choices"][0]["finish_reason"] == "stop", r
    rc = m["reasoning_content"]
    assert rc.endswith(think_budget.LOOP_WRAP) and "More thinking" not in rc, rc[-200:]
    k = rc.count(W)
    R1 = think_budget.CYCLE_REPS1
    assert R1 <= k <= R1 + 2, k  # (the mock emits 3 tokens per free step: the step's rest after the 8th copy)
    assert len(lines) == 1 and f"request {r['id']}," in lines[0] and "1-token cycle" in lines[0], lines
    assert f"repeated {R1} times" in lines[0] and lines[0].isascii(), (k, lines)
    rt = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
    print(f"  loop in thinking: closed after {k} copies, {rt} reasoning tokens, answer ok; log: {lines[0]}")

    # 2. streamed: reasoning then content, the usage counts the forced tokens as reasoning
    t = c.post("/v1/chat/completions", json={"model": name, "messages": msgs, "stream": True,
                                             "stream_options": {"include_usage": True}}).text
    ev = sse(t)
    rc = "".join(ch["delta"].get("reasoning_content") or "" for e in ev for ch in e.get("choices", []))
    tx = "".join(ch["delta"].get("content") or "" for e in ev for ch in e.get("choices", []))
    assert tx == ANSWER and rc.rstrip().endswith(think_budget.LOOP_WRAP) and "</think>" not in rc + tx, (rc[-120:], tx)
    us = [e["usage"] for e in ev if e.get("usage")]
    assert us and us[-1]["completion_tokens_details"]["reasoning_tokens"] == rt, (us, rt)
    print("  streamed: reasoning -> content split ok, usage the same as non-streamed")

    # 3. streamed tool call after the forced close
    t = c.post("/v1/chat/completions", json={"model": name, "stream": True, "tools": TOOLS_OAI, "messages": msgs}).text
    ev = sse(t)
    calls = [d for e in ev for ch in e["choices"] for d in [ch["delta"]] if "tool_calls" in d]
    assert len(calls) == 1 and json.loads(calls[0]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls -la"}
    assert [ch["finish_reason"] for e in ev for ch in e["choices"] if ch["finish_reason"]] == ["tool_calls"]
    print("  streamed tool call after the forced close ok")

    # 4. legitimate repeats inside the thinking: no close
    r, lines = run(lambda: c.post("/v1/chat/completions", json={"model": name, "messages": msgs}).json())
    m = r["choices"][0]["message"]
    assert m["content"] == ANSWER and m["reasoning_content"] == (HEAD + LEGIT).strip() and not lines, (m, lines)
    # 5. a repeat in the answer: not touched
    r, lines = run(lambda: c.post("/v1/chat/completions", json={"model": name, "messages": msgs}).json())
    m = r["choices"][0]["message"]
    assert m["content"].count(W) == 12 and not lines, (m, lines)
    # 5b. the user's message holds the runs the thinking quotes
    qm = [{"role": "user", "content": "Check these: " + QUOTED}]
    r, lines = run(lambda: c.post("/v1/chat/completions", json={"model": name, "messages": qm}).json())
    m = r["choices"][0]["message"]
    assert m["content"] == ANSWER and QUOTED in m["reasoning_content"] and not lines, (m, lines)
    print("  legitimate repeats in the thinking, quoted runs of the request and a repeat in the answer: untouched")

    # 6. off-switch (QE_THINK_LOOP_GUARD=0 sets this at import)
    think_budget.CYCLE_GUARD = False
    r, lines = run(lambda: c.post("/v1/chat/completions", json={"model": name, "messages": msgs}).json())
    think_budget.CYCLE_GUARD = True
    m = r["choices"][0]["message"]
    assert m["reasoning_content"].count(W) == 40 and "More thinking" in m["reasoning_content"] and not lines, m
    st = gen.metrics.snapshot()["thinking"]
    assert st["forced_loop"] == 3 and st["forced_failed"] == 0 and st["empty_replies"] == 0, st
    print("  off-switch: thinking untouched; /api/stats forced_loop", st["forced_loop"])
    print("OK")


if __name__ == "__main__":
    main()
