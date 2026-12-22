"""CPU-only: a reply cut inside a tool call is never an executable call ([tc-truncated]). The real HTTP routes (OpenAI and
Anthropic, streamed and not) on the mock engine (tests/mock_engine.c):
  part 1: Qwen replies through the whole server: max_tokens, a stop string, the repetition guard, a generated <|im_start|>,
          no KV room
  part 2: every tool-call format (its marked reply text and end state in place of the engine run)
A Write whose content was cut must not reach the client as a call: an agent would overwrite the file with half of it.

  python tests/test_toolcall_truncated.py          # stops with exit code 1 and lists every failed check
  QE_MOCK_MODEL=/path/27B python tests/...         # another Qwen model directory
"""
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
TMP = tempfile.mkdtemp(prefix="qe_trunc_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"

import app  # noqa: E402
import formats  # noqa: E402
from content_markers import mark  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SCHEMA = {"type": "object", "required": ["file_path", "content"],
          "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}
T_OAI = [{"type": "function", "function": {"name": "Write", "description": "Write a file", "parameters": SCHEMA}}]
T_ANT = [{"name": "Write", "description": "Write a file", "input_schema": SCHEMA}]
ONE = {"file_path": "/a.txt", "content": "line1\nline2"}
ROUTES = ("openai", "openai-stream", "anthropic", "anthropic-stream")
bad, n_checks = [], 0


def check(name, ok, got):
    global n_checks
    n_checks += 1
    if not ok:
        bad.append(name)
        print(f"FAIL {name}: {got}")


def sse(text):
    out = []
    for block in text.split("\n\n"):
        d = [x[6:] for x in block.splitlines() if x.startswith("data: ")]
        if d and d[0] != "[DONE]":
            out.append(json.loads(d[0]))
    return out


def ask(c, route, **kw):
    """One request: (calls [(name, arguments text or dict)], finish / stop reason, text). Streams: the pieces joined, as a
    client joins them."""
    stream = route.endswith("stream")
    body = {"model": "x", "stream": stream, "temperature": 0, "messages": [{"role": "user", "content": "write it"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    if route.startswith("openai"):
        r = c.post("/v1/chat/completions", json={**body, "tools": T_OAI, **kw})
        assert r.status_code == 200, r.text
        if not stream:
            ch = r.json()["choices"][0]
            m = ch["message"]
            return ([(x["function"]["name"], x["function"]["arguments"]) for x in m.get("tool_calls") or []],
                    ch["finish_reason"], m["content"] or "")
        calls, fin, text = {}, [], ""
        for e in sse(r.text):
            for ch in e["choices"]:
                text += ch["delta"].get("content") or ""
                for x in ch["delta"].get("tool_calls") or []:
                    a = calls.setdefault(x["index"], ["", ""])
                    a[0] += x["function"].get("name") or ""
                    a[1] += x["function"].get("arguments") or ""
                fin += [ch["finish_reason"]] if ch["finish_reason"] else []
        assert len(fin) == 1, fin
        return [tuple(x) for x in calls.values()], fin[0], text
    if "stop" in kw:
        kw["stop_sequences"] = kw.pop("stop")
    kw.setdefault("max_tokens", 4000)
    r = c.post("/v1/messages", json={**body, "tools": T_ANT, **kw})
    assert r.status_code == 200, r.text
    if not stream:
        m = r.json()
        return ([(b["name"], json.dumps(b["input"])) for b in m["content"] if b["type"] == "tool_use"], m["stop_reason"],
                "".join(b["text"] for b in m["content"] if b["type"] == "text"))
    calls, fin, text = {}, [], ""
    for e in sse(r.text):
        if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
            calls[e["index"]] = [e["content_block"]["name"], ""]
        elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            calls[e["index"]][1] += e["delta"]["partial_json"]
        elif e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta":
            text += e["delta"]["text"]
        elif e["type"] == "message_delta":
            fin.append(e["delta"]["stop_reason"])
    assert len(fin) == 1, fin
    return [tuple(x) for x in calls.values()], fin[0], text


def reason(route, kind):
    return {"calls": ("tool_calls", "tool_use"), "cut": ("length", "max_tokens"),
            "stop": ("stop", "end_turn")}[kind][route.startswith("anthropic")]


def expect(name, c, route, calls, kind, has="", **kw):
    """calls: the arguments of the Write calls the client may run; has: what the reply's text holds."""
    got = ask(c, route, **kw)
    check(f"{name} [{route}]", [(n, json.loads(a)) for n, a in got[0]] == [("Write", a) for a in calls]
          and got[1] == reason(route, kind) and has in got[2], got)


# ---------------------------------------------------------------- part 1: Qwen, the whole server
def qcall(content, path="/a.txt", end="\n</parameter>\n</function>\n</tool_call>"):
    return (f"<tool_call>\n<function=Write>\n<parameter=file_path>\n{path}\n</parameter>\n<parameter=content>\n{content}" + end)


END = "<|im_end|>"
FULL = qcall("line1\nline2")
LOOP = qcall("x = 1\n" * 900, end="")
THINKING = {"chat_template_kwargs": {"enable_thinking": True}}
BROKEN = qcall("line1\nline2", end="\n</parameter>\n</function\n</tool_call>")
NONE = {"none": True}
EOT = "<|endoftext|>"
QUOTED = qcall("doc:\n</parameter>\n</function>\n</tool_call>\nmore of the doc", end="")
SECOND = FULL + "\n" + qcall("half of b", "/b.txt", end="")
OPEN = FULL.replace("<function=Write>", "<function=Write")
# (name, reply, the text max_tokens keeps (None: no limit), calls, reason kind, the reply's text, request keys)
QWEN = [
    ("whole call", FULL + END, None, [ONE], "calls", "", {}),
    ("cut in the value", FULL + END, FULL[:FULL.index("line2") + 3], [], "cut", "<parameter=content>", {}),
    ("cut in the closing tag", FULL + END, FULL[:FULL.index("</tool_call>") - 3], [], "cut", "", {}),
    ("cut after the header", FULL + END, "<tool_call>\n<function=Write>\n", [], "cut", "", {}),
    ("cut before the tool's end tag", FULL + END, FULL[:-len("</tool_call>")], [], "cut", "", {}),
    ("cut right after a whole call", FULL + "\nbye" + END, FULL, [ONE], "cut", "", {}),
    ("cut in the second call", SECOND + END, SECOND, [ONE], "cut", "", {}),
    ("cut after a call with a broken closer", BROKEN + "\nbye" + END, BROKEN, [ONE], "cut", "", {}),
    # a file that quotes the closing token (review M1)
    ("cut after a quoted </tool_call>", qcall("doc: end a call with </tool_call> and go on") + END,
     qcall("doc: end a call with </tool_call> and", end=""), [], "cut", "", {}),
    ("cut after a quoted call", qcall("doc:\n<tool_call>\n<function=f>\n</function>\n</tool_call>\nmore text of it") + END,
     qcall("doc:\n<tool_call>\n<function=f>\n</function>\n</tool_call>\nmore", end=""), [], "cut", "", {}),
    ("repetition guard after a quoted </tool_call>", qcall("doc: </tool_call>\n" + "x = 1\n" * 900, end="") + END,
     None, [], "cut", "", {}),
    ("the model forgot </parameter>", qcall("line1\nline2", end="\n</function>\n</tool_call>") + END, None, [ONE], "calls", "", {}),
    ("the model forgot every closer", qcall("line1\nline2", end="") + END, None, [ONE], "calls", "", {}),
    ("stop string in the value", FULL + END, None, [], "stop", "", {"stop": ["line2"]}),
    ("stop string after a whole call", FULL + "\nObservation: x" + END, None, [ONE], "calls", "", {"stop": ["Observation:"]}),
    ("the stop string is the closer", FULL + END, None, [ONE], "calls", "", {"stop": ["</tool_call>"]}),
    ("the stop string is both closers", FULL + END, None, [ONE], "calls", "", {"stop": ["</function>\n</tool_call>"]}),
    ("the stop string is </function>", FULL + END, None, [ONE], "calls", "", {"stop": ["</function>"]}),
    ("the stop string closes every tag", FULL + END, None, [ONE], "calls", "", {"stop": ["\n</parameter>\n</function>"]}),
    ("the stop string is </parameter>", FULL + END, None, [], "stop", "", {"stop": ["</parameter>"]}),
    ("the stop string is the closer, the inner one broken", BROKEN + END, None, [ONE], "calls", "", {"stop": ["</tool_call>"]}),
    ("tool_choice none (no masks: ends at the call)", FULL + END, None, [], "stop", "", NONE),
    ("stop string in the second call", SECOND + END, None, [ONE], "calls", "", {"stop": ["half"]}),
    ("repetition guard in the value", LOOP + END, None, [], "cut", "", {}),
    ("<|im_start|> in the value", qcall("line1", end="") + "<|im_start|>user\nhi" + END, None, [], "cut", "", {}),
    # the value quotes closing tags without their opening ones: the counts balance (second review F1)
    ("cut after quoted closers", QUOTED + END, QUOTED, [], "cut", "", {}),
    ("repetition guard after quoted closers", QUOTED + "\n" + "x = 1\n" * 900 + END, None, [], "cut", "", {}),
    ("stop string after quoted closers", QUOTED + END, None, [], "stop", "", {"stop": ["of the doc"]}),
    ("cut after quoted closers in the second call", FULL + "\n" + QUOTED + END, FULL + "\n" + QUOTED, [ONE], "cut", "", {}),
    ("repetition guard in closing tokens after a whole call", FULL + "\n" + "</tool_call>\n" * 900 + END, None, [ONE], "calls", "", {}),
    # (the price: the text cannot tell prose after a call from a value that quotes the closers, so the call is text)
    ("cut in prose after a whole call", FULL + "\nI wrote it" + END, FULL + "\nI wrote", [], "cut", "<tool_call>", {}),
    ("stop string after prose after a whole call", FULL + "\nNow I wait.\nObservation: x" + END, None, [], "stop", "<tool_call>",
     {"stop": ["Observation:"]}),
    ("the model ended it: prose after a whole call", FULL + "\nI wrote it" + END, None, [ONE], "calls", "", {}),
    ("the model ended it: quoted closers as before", QUOTED + END, None, [{**ONE, "content": "doc:"}], "calls", "", {}),
    # (here in a step with other tokens: the model's own end, second review F2)
    ("<|endoftext|> after a whole call", FULL + EOT, None, [ONE], "calls", "", {}),
    ("<|endoftext|> in a text", "some plain words" + EOT, None, [], "stop", "some plain words", {}),
    ("<|endoftext|> in the model's step after a call inside <think>", "plan " + FULL + EOT, None, [ONE], "calls", "", THINKING),
    ("a call inside the open <think>", "plan " + FULL + END, None, [ONE], "calls", "", THINKING),
    ("text cut, no call", "some plain words here" + END, "some plain", [], "cut", "some plain", {}),
    # [tc-open-repair] the opening function tag without its '>' (issue #160)
    ("the opening tag without its '>'", OPEN + END, None, [ONE], "calls", "", {}),
    ("the opening tag without its '>', no line break", FULL.replace("=Write>\n", "=Write") + END, None, [ONE], "calls", "", {}),
    ("the opening tag without its '>', a stray closer behind it", FULL.replace("=Write>", "=Write\n</parameter>") + END, None, [ONE], "calls", "", {}),
    ("the opening tag without its '>', text in front", "I write it." + OPEN + END, None, [ONE], "calls", "I write it.", {}),
    ("the opening tag without its '>' in the second call", FULL + "\n" + OPEN + END, None, [ONE, ONE], "calls", "", {}),
    ("the opening tag without its '>', cut in the value", OPEN + END, OPEN[:OPEN.index("line2") + 3], [], "cut", "<parameter=content>", {}),
    ("the opening tag without its '>', another tool", OPEN.replace("=Write", "=Wrote") + END, None, [], "stop", "<function=Wrote\n", {}),
    ("a half-written opening tag at the end", "<tool_call>\n<function=Write" + END, None, [], "stop", "<tool_call>\n<function=Write", {}),
    ("the same tags as plain text", OPEN.split("\n", 1)[1].rsplit("\n", 1)[0] + END, None, [], "stop", "<function=Write\n<parameter=file_path>", {}),
]


# every step one token (--mtp-k 0): <|endoftext|> may be the engine's end of a sequence without KV room. (.., pool size:
# None = far from full, else tokens beyond the prompt)
QWEN_K0 = [
    ("whole call", FULL + END, None, [ONE], "calls", "", {}, None),
    ("text", "some plain words" + EOT, None, [], "stop", "some plain words", {}, None),
    ("whole call", FULL + EOT, None, [ONE], "calls", "", {}, None),
    ("in the value", qcall("line1", end="") + EOT, None, [], "cut", "", {}, None),
    ("call inside <think>", "plan " + FULL + EOT, None, [], "stop", "", THINKING, None),
    ("text, pool full", "some plain words" + EOT, None, [], "cut", "some plain words", {}, 60),
    ("whole call, pool full", FULL + EOT, None, [ONE], "cut", "", {}, 60),
    ("in the value, pool full", qcall("line1", end="") + EOT, None, [], "cut", "", {}, 60),
    ("text ended by the model, pool full", "some plain words" + END, None, [], "stop", "some plain words", {}, 60),
]


def none_of(route):
    return {"tool_choice": {"type": "none"} if route.startswith("anthropic") else "none"}


def build_mock():
    so = os.path.join(TMP, "mock.so")
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "mock_engine.c")])
    with open(os.path.join(TMP, "qe_build.txt"), "w") as f:
        f.write("abcdef0123\n")
    return so


args = app.parse_args(["--model", MODEL, "--engine-lib", build_mock(), "--metrics-port", "0",
                       "--stats-file", os.path.join(TMP, "stats.json")])
tok = args.profile.tokenizer()[0]
enc = lambda x: tok.encode(x, add_special_tokens=False).ids  # noqa: E731
script = os.path.join(TMP, "script.txt")
with open(script, "w") as f:
    for q in QWEN:
        for _ in ROUTES:
            f.write(",".join(map(str, enc(q[1]))) + "\n")
os.environ["QE_MOCK_SCRIPT"], os.environ["QE_MOCK_LOG"] = script, os.path.join(TMP, "log.txt")
gen = app.Generator(args)
client = TestClient(app.build_app(gen, args))
for name, _, kept, calls, kind, has, kw in QWEN:
    for route in ROUTES:
        expect("qwen: " + name, client, route, calls, kind, has,
               **dict(none_of(route) if kw is NONE else kw, **({"max_tokens": len(enc(kept))} if kept else {})))

with open(script, "w") as f:
    for q in QWEN_K0:
        for _ in ROUTES:
            f.write(",".join(map(str, enc(q[1]))) + "\n")
args0 = app.parse_args(["--model", MODEL, "--engine-lib", args.engine_lib, "--metrics-port", "0", "--mtp-k", "0",
                        "--stats-file", os.path.join(TMP, "stats0.json")])
gen0 = app.Generator(args0)
client0 = TestClient(app.build_app(gen0, args0))
pool_now = gen0.engine.pool_now
for name, _, _, calls, kind, has, kw, pool in QWEN_K0:
    for route in ROUTES:
        gen0.engine.pool_now = pool_now if pool is None else lambda: 1024 + pool
        expect("qwen, one token a step: " + name, client0, route, calls, kind, has, **kw)
gen0.engine.pool_now = pool_now

# ---------------------------------------------------------------- part 2: every format behind the routes
D = "｜DSML｜"
JS = json.dumps(ONE)
TC, TE = mark("<tool_call>"), mark("</tool_call>")
MSG, CH, CALL = mark("<|message|>"), mark("<|channel|>"), mark("<|call|>")
IM, IC, IE = mark("<|message_model|>"), mark("<|content_invoke_tool_json|>"), mark("<|end_message|>")


def ds(body, end=True):
    return (f'\n\n<{D} calls>\n<{D} invoke name="Write">\n<{D} parameter name="file_path" string="true">/a.txt</{D} parameter>\n'
            f'<{D} parameter name="content" string="true">' + body + (f"</{D} parameter>\n</{D} invoke>" if end else ""))


def qm(text):
    return text.replace("<tool_call>", TC).replace("</tool_call>", TE)


GLM = TC + "Write<arg_key>file_path</arg_key><arg_value>/a.txt</arg_value><arg_key>content</arg_key><arg_value>"
HM = CH + "commentary to=functions.Write" + MSG
INK = IM + "Write" + IC
IJ = json.dumps({"name": "Write", "args": ONE})
# format -> (a whole call, a call cut in its value, a call cut where its arguments begin, between two calls, the value
# left open by a model that ended the reply itself: is it still a call (None: the format has no such repair))
FORMATS = {
    "qwen": (qm(FULL), qm(FULL[:FULL.index("line2") + 3]), qm("<tool_call>\n<function=Write>\n"), "\n", True),
    "glm": (GLM + "line1\nline2</arg_value>" + TE, GLM + "line1\nli", TC + "Write", "", True),
    "dsml": (ds("line1\nline2") + f"\n</{D} calls>", ds("line1\nli", False), f'\n\n<{D} calls>\n<{D} invoke name="Write">\n', None, False),
    "harmony": (HM + JS, HM + JS[:-6], HM, CALL + mark("<|start|>") + "assistant", False),
    "inkling": (INK + IJ + IE, INK + IJ[:-6], INK, "", False),
}


def serve(text, finish, ended):
    """gen.run of the routes: the marked reply text in two pieces, then the stats of a finished job."""
    def run(ids, params, on_text, cancelled, affinity=0):
        k = len(text) // 2
        on_text(text[:k])
        on_text(text[k:])
        return {"prompt_tokens": len(ids), "cached_tokens": 0, "cache_src": None, "completion_tokens": 9, "finish": finish,
                "ended": ended, "cut": not ended, "slot": 0, "prefill_s": 0.1, "decode_s": 0.1, "queue_s": 0.0}
    gen.run = run


for fmt, (whole, cut, head, sep, lenient) in FORMATS.items():
    formats.select(fmt)
    # (DSV4: the calls of a reply share one block)
    two = whole + sep + cut if sep is not None else whole.replace(f"\n</{D} calls>", "\n") + cut.split(" calls>\n", 1)[1]
    for route in ROUTES:
        serve(whole, "stop", True)
        expect(f"{fmt}: whole call", client, route, [ONE], "calls")
        serve(cut, "length", False)
        expect(f"{fmt}: cut in the value", client, route, [], "cut", "Write")
        serve(head, "length", False)
        expect(f"{fmt}: cut where the arguments begin", client, route, [], "cut")
        serve(two, "length", False)
        expect(f"{fmt}: cut in the second call", client, route, [ONE], "cut")
        serve(cut, "stop", False)  # the repetition guard: finish stop, not the model's own end
        expect(f"{fmt}: guard stop in the value", client, route, [], "cut")
        if lenient:
            serve(cut, "stop", True)
            expect(f"{fmt}: the model left its value open", client, route, [{**ONE, "content": "line1\nlin" if fmt == "qwen" else "line1\nli"}], "calls")

for fmt, text in (("glm", GLM + "doc: close with " + TE + " and go"),
                  ("glm", GLM + "doc: </arg_value>" + TE + " and go"),
                  ("dsml", ds(f"quote </{D} parameter>\n</{D} invoke> and go", False)),
                  ("dsml", ds(f"quote </{D} parameter>\n</{D} invoke>\n</{D} calls> and go", False)),
                  ("dsml", ds(f"quote </{D} invoke> and go", False))):
    formats.select(fmt)
    for route in ROUTES:
        serve(text, "length", False)
        expect(f"{fmt}: cut after a quoted closing tag", client, route, [], "cut")
        serve(text, "stop", False)
        expect(f"{fmt}: guard stop after a quoted closing tag", client, route, [], "cut")

# the end rules themselves (Job.reply_cut, end_source, formats' whole_at_stop)
from core.job import Job  # noqa: E402
for eos, fin, want in [(True, "stop", False), (False, "stop", True), (False, "length", True), (True, "length", True)]:
    j = Job.__new__(Job)
    j.eos_end, j.cut, j.finish = eos, False, fin
    check(f"reply_cut eos {eos} finish {fin}", j.reply_cut() is want, j.reply_cut())


class Gram:
    def __init__(self, acc):
        self.m, self.acc = None, acc

    def accepting(self):
        return self.acc


for fmt, t, alone, g, n, want in [
        ("qwen", 7, True, None, 9000, "model"), ("qwen", 5, False, None, 9000, "model"), ("qwen", 5, True, None, 100, "either"),
        ("qwen", 5, True, None, 9000, "engine"), ("qwen", 5, True, Gram(True), 9000, "model"),
        ("qwen", 5, True, Gram(False), 9000, "engine"), ("glm", 5, True, None, 9000, "model"),
        ("harmony", 5, True, None, 9000, "model"), ("dsml", 5, True, None, 9000, "model"), ("inkling", 5, True, None, 9000, "model")]:
    formats.select(fmt)
    j = Job.__new__(Job)
    j.gen = types.SimpleNamespace(im_end=7, jobs_ref=([], []), engine=types.SimpleNamespace(slots=[10000], pool_now=lambda: 20000))
    j.grammar, j.slot, j.ids, j.n = g, 0, [0] * 10, n
    check(f"end_source {fmt} token {t} alone {alone} grammar {g and g.acc} at {n}", j.end_source(t, alone) == want,
          j.end_source(t, alone))
formats.select("qwen")
for pool, other, want in [(200000, 140000, "engine"), (200000, 60000, "either"), (61000, 0, "engine"), (0, 140000, "either")]:
    j, o = Job.__new__(Job), types.SimpleNamespace(ids=[0] * other, n=0)  # a shared pool, one smaller than at start, none known
    j.gen = types.SimpleNamespace(im_end=7, jobs_ref=([], []), engine=types.SimpleNamespace(slots=[200000], pool_now=lambda: pool))
    j.gen.jobs_ref = ([j, o] if other else [j], [])
    j.grammar, j.slot, j.ids, j.n = None, 0, [0] * 59000, 1000
    check(f"end_source: pool {pool}, another reply of {other}", j.end_source(5, True) == want, j.end_source(5, True))


class Fed:  # what feed sees of a logprobs step that is fed one token at a time
    step_n, seen = 0, ()

    def feed(self, p):
        self.seen += (max(len(p), self.step_n),)


for toks, want in [([1, 2, 3], (3, 3, 3)), ([1], (1,))]:
    f = Fed()
    app.Generator.feed_lp(f, toks)
    check(f"feed_lp: {len(toks)} tokens", f.seen == want and f.step_n == 0, f.seen)
formats.select("glm")
for text, stop, want in [(GLM + "x", "</arg_value></tool_call>", True), (GLM + "x</arg_value>", "</tool_call>", True),
                         (GLM + "x", "</arg_value>", False), (GLM + "x", "</tool_call>", False)]:
    check(f"glm: stop {stop}", formats.active().whole_at_stop(text, stop) is want, text)

print(f"{n_checks - len(bad)} of {n_checks} checks pass")
sys.stdout.flush()
os._exit(1 if bad else 0)
