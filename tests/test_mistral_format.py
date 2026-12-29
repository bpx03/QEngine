"""CPU test of the Mistral 5 chat format: tokenizer, prompt rendering, reply parser, constraints, and the HTTP routes on the
mock engine. No GPU. Vectors: tests/data/mistral5/*.json (tests/gen_mistral_vectors.py wrote them with the vendor's library).

  python3 tests/test_mistral_format.py [group ...]     groups: parser mended tokenize render reuse breaks detok track masks profile http
QE_MISTRAL5_MODEL: a directory with tekken.json + params.json (default models/Mistral-5-Nano); without it only
`parser` runs (it needs no tokenizer)."""
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
TMP = tempfile.mkdtemp(prefix="qe_mistral_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"
MODEL = os.environ.get("QE_MISTRAL5_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Mistral-5-Nano"))
GROUPS = sys.argv[1:] or ["parser", "mended", "tokenize", "render", "reuse", "breaks", "detok", "track", "masks", "profile", "http"]
sys.argv = sys.argv[:1]

import formats  # noqa: E402
from content_markers import SENT, mark, unmark  # noqa: E402
from formats.mistral import MistralParser, MistralThinkIds, ThinkFirst, content_spans  # noqa: E402

import formats.mistral  # noqa: E402

formats.select("mistral")
formats.diag = formats.mistral.diag = lambda *a: None  # (a log line per broken call, thousands here)
F = formats.active()
tally = {}


def check(group, name, ok, got=None):
    t = tally.setdefault(group, [0, 0])
    t[1] += 1
    t[0] += bool(ok)
    if not ok and t[1] - t[0] <= 8:
        print(f"FAIL {group} {name}: {str(got)[:700]}", flush=True)


def load(name):
    with open(os.path.join(HERE, "data", "mistral5", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def lazy(fn):
    box = []

    def get():
        if not box:
            box.append(fn())
        return box[0]
    return get


@lazy
def prof():
    from model_profile import Profile
    return Profile(MODEL)


@lazy
def tokenizer():
    tok, text, _ = prof().tokenizer()
    return tok, text


@lazy
def markers():
    from content_markers import Markers
    m = Markers(*tokenizer())
    m.out.update(F.marks(tokenizer()[0]))
    return m


def deltas(steps, cut):
    """What a client gets for a marked reply that arrives in `steps` (as core/routes_openai.py puts it together)"""
    p, out = MistralParser(), []

    def add(kind, t):
        if out and out[-1][0] == kind:
            out[-1][1] += t
        else:
            out.append([kind, t])
    for s in steps:
        for kind, t in p.feed(s):
            add(kind, t)
    for kind, t in p.feed("", final=True):
        add(kind, t)
    calls, rest = formats.tool_calls_or_text(p, None, None, False, False, cut)
    if rest:
        add("content", rest)
    if calls:
        out.append(["tool_calls", calls])
    return out


def marked(pieces):
    return [mark(x["c"]) if isinstance(x, dict) else x for x in pieces]


# ---------------------------------------------------------------- groups

def parser():
    for v in load("parse"):
        want, text = v["deltas"], "".join(marked(v["pieces"]))
        check("parser: vectors", v["name"], deltas([text], v["cut"]) == want, deltas([text], v["cut"]))
        cuts = range(1, len(text)) if len(text) < 500 else range(1, len(text), 37)
        for i in cuts:
            got = deltas([text[:i], text[i:]], v["cut"])
            check("parser: cut in two at every character", f"{v['name']} @{i}", got == want, got)
        for n in (1, 2, 3, 7):
            got = deltas([text[i:i + n] for i in range(0, len(text), n)], v["cut"])
            check("parser: steps of 1, 2, 3, 7 characters", f"{v['name']} /{n}", got == want, got)
        spans = content_spans(text)[0]
        ans = "".join(unmark(text[a:b]) for a, b in spans)
        job = types.SimpleNamespace(text_mk=text)
        if not v["cut"]:  # (the job does not say that the reply was cut)
            check("parser: answer_call", v["name"], F.answer_call(job)[1] == any(k == "tool_calls" for k, _ in want), F.answer_call(job))
        check("parser: stop spans hold content only", v["name"], all(t in "".join(x for k, x in want if k == "content") for t in [ans]), ans)
    # tool_choice none: no call leaves, its text does
    p = MistralParser()
    p.feed("".join(marked([{"c": "[TOOL_CALLS]"}, "f", {"c": "[ARGS]"}, "{}"])))
    got = formats.tool_calls_or_text(p, None, {"mode": "none"}, True)
    check("parser: vectors", "tool_choice none", got == ([], "[TOOL_CALLS]f[ARGS]{}"), got)


def tokenize():
    tok, plain = tokenizer()[0], markers().plain_tok()
    for v in load("tokenize"):
        got = plain.encode(v["text"], add_special_tokens=False).ids
        check("tokenize: ids equal the vendor's", v["text"][:20], got == v["ids"], got)
        check("tokenize: decode gives the text back", v["text"][:20], tok.decode(got, skip_special_tokens=False) == v["text"])
    for i in (0, 1, 2, 3, 4, 34, 35, 999):
        check("tokenize: control tokens", i, tok.encode(tok.id_to_token(i), add_special_tokens=False).ids == [i])


def prompt_ids(q):
    """The prompt of an OpenAI request as Generator.prompt makes it, the tools in the request's order"""
    from core.generator import Generator
    from core.routes_openai import openai_messages
    g, mk = gen_stub(), markers()
    kw = {"reasoning_effort": q.get("reasoning_effort")}
    if q.get("response_format"):
        from features.grammar import schema_of
        F.schema_kw(kw, schema_of(q), q)
    msgs = F.prepare(openai_messages(q["messages"]))
    text = F.render(g, mk.protect_messages(msgs), mk.protect(q.get("tools")), kw, None, False)
    return list(Generator.encode(g, text))


@lazy
def gen_stub():
    import collections
    import threading
    return types.SimpleNamespace(tok=tokenizer()[0], marks=markers(), tmpl=F.template(prof()), seg_mark=prof().defaults["seg_mark"],
                                 seg_lock=threading.Lock(), seg_cache=collections.OrderedDict(), seg_bytes=0, gen_turns={})


def render():
    tok = tokenizer()[0]
    for v in load("render"):
        got = prompt_ids(v["request"])
        check("render: ids equal the vendor's", v["name"], got == v["ids"], tok.decode(got, skip_special_tokens=False))


def reuse():
    """A follow-up turn only appends: the prompt, the reply and the next prompt share their tokens"""
    tok = tokenizer()[0]
    for v in load("render"):
        m = v["request"]["messages"]
        if m[-1]["role"] not in ("user", "tool"):
            continue
        first = prompt_ids(v["request"])
        reply = {"role": "assistant", "reasoning_content": " Hm.\n", "content": "\nOk.  "}
        nxt = prompt_ids(dict(v["request"], messages=m + [reply, {"role": "user", "content": "Go on"}]))
        made = first + tok.encode("[THINK] Hm.\n[/THINK]\nOk.  </s>", add_special_tokens=False).ids
        check("reuse: text turn appends", v["name"], nxt[:len(made)] == made)
        reply = {"role": "assistant", "content": "", "reasoning_content": "Run.",
                 "tool_calls": [{"id": "n1", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]}
        nxt = prompt_ids(dict(v["request"], messages=m + [reply, {"role": "tool", "tool_call_id": "n1", "content": "a"}]))
        made = first + tok.encode('[THINK]Run.[/THINK][TOOL_CALLS]Bash[ARGS]{"command": "ls"}</s>', add_special_tokens=False).ids
        check("reuse: tool turn appends", v["name"], nxt[:len(made)] == made)
        check("reuse: the shared part ends at the settings", v["name"], first[F.system_end(tok, first)] == tok.token_to_id("[MODEL_SETTINGS]"))


def breaks():
    """The known places where a follow-up turn changes earlier tokens: the first token that differs lies in / after ..."""
    tok = tokenizer()[0]
    rows = {v["name"]: v["request"] for v in load("render")}
    base = rows["tool-turn"]
    m = base["messages"]
    a = dict(m[2])
    plain = {k: v for k, v in a.items() if k != "reasoning_content"}
    args = [dict(a["tool_calls"][0], function={"name": "get_weather", "arguments": '{"days":3,"city":"Łódź"}'}), a["tool_calls"][1]]
    user = {"role": "user", "content": "x"}
    for name, one, two, where in (
            ("another effort", base, dict(base, reasoning_effort="low"), "[MODEL_SETTINGS]"),
            ("a JSON schema", base, dict(base, response_format={"type": "json_object"}), "[MODEL_SETTINGS]"),
            ("another tool set", base, dict(base, tools=base["tools"][:1]), "[AVAILABLE_TOOLS]"),
            ("reasoning not sent back", base, dict(base, messages=m[:2] + [plain] + m[3:]), "[/INST]"),
            ("text trimmed by the client", base, dict(base, messages=m[:2] + [dict(a, content="Let me look")] + m[3:]), "[/THINK]"),
            ("argument keys in another order", base, dict(base, messages=m[:2] + [dict(a, tool_calls=args)] + m[3:]), "[ARGS]"),
            ("a second user message without a reply between", {"messages": [user]}, {"messages": [user, user]}, "[INST]"),
            ("the result of the first call arrives last", {"messages": m[:3] + [m[4]]}, {"messages": m[:3] + [m[4], m[3]]}, "[TOOL_RESULTS]")):
        x, y = prompt_ids(one), prompt_ids(two)
        k = next(i for i in range(min(len(x), len(y)) + 1) if i == min(len(x), len(y)) or x[i] != y[i])
        last = next(tok.id_to_token(t) for t in reversed(x[:k]) if t < 1000)
        check("breaks: where the prefix ends", name, last == where and k < len(x), (last, k, len(x)))


def detok():
    from core.detok import Detok
    tok, marks = tokenizer()[0], markers().out
    for v in load("parse"):
        ids, want = v["ids"], "".join(marked(v["pieces"]))
        if len(ids) > 400:
            continue
        splits = [[ids[:i], ids[i:]] for i in range(1, len(ids))] + [[ids[i:i + n] for i in range(0, len(ids), n)] for n in range(1, 9)]
        for parts in splits:
            d = Detok(tok, marks)
            steps = [d.push(list(x)) for x in parts]
            steps.append(d.flush())
            check("detok: the reply's text, every token boundary", v["name"], "".join(steps) == want, steps)
            check("detok: no partial character", v["name"], not any("\ufffd" in s for s in steps), steps)
            got = deltas(steps, v["cut"])
            check("detok + parser: every token boundary", v["name"], got == v["deltas"], got)
    s = tok.encode("a😀", add_special_tokens=False).ids[:-1]
    d = Detok(tok, marks)
    got = "".join(d.push([t]) for t in s) + d.flush()
    check("detok: no partial character", "cut inside one", "\ufffd" not in got and got.startswith("a"), got)


def track():
    tok = tokenizer()[0]
    ti = MistralThinkIds(tok)
    check("track: close sequences", "ok", ti.ok and all(x[-1] == ti.end and x.count(ti.end) == 1 for d in (ti.wrap, ti.wrap_loop, ti.bare) for x in d.values()))
    for v in load("parse"):
        ids = v["ids"]
        think = sum(len(tok.encode(p, add_special_tokens=False).ids) for p in
                    (t for k, t in v["deltas"] if k == "reasoning")) if v["name"] != "stray-markers" else 2
        for n in (1, 3, len(ids) or 1):
            tr = ti.tracker([3, 4])
            got = sum(tr.feed(ids[i:i + n]) for i in range(0, len(ids), n))
            check("track: reasoning tokens", v["name"], got == think or v["name"] == "reasoning-after-call", (got, think))
            check("track: answer seen", v["name"], tr.fresh == (not any(k != "reasoning" for k, _ in v["deltas"])), tr.fresh)
    tr = ti.tracker([3, 4] + tok.encode("[THINK]a b", add_special_tokens=False).ids)
    check("track: a reply continued inside its reasoning", "open", tr.open)


def masks():
    import numpy as np
    from features import tool_choice as tc
    from features.grammar import Constraint, Grammars, allowed
    tok, text = tokenizer()
    vocab = prof().vocab_size
    ti, buf = MistralThinkIds(tok), np.zeros(vocab // 32, np.uint32)

    def walk(m, s, end=None):
        """every token of s is allowed, also after a rollback; then: is the end token allowed"""
        for t in tok.encode(s, add_special_tokens=False).ids:
            m.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)
            if not allowed(buf, t) or not m.consume_token(t):
                return f"{tok.id_to_token(t)!r} refused"
            m.rollback(1)
            if not m.consume_token(t):
                return f"{tok.id_to_token(t)!r} refused after a rollback"
        m.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)
        return True

    def now(m, s):
        m.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)
        return allowed(buf, tok.token_to_id(s))
    tools = [{"type": "function", "function": {"name": n}} for n in ("get_weather", "get_wind", "Bash")]
    tier = F.tier()(tok, ti, {2}, None)
    for choice, good, refused in (
            ("required", ["[THINK]a b[/THINK][TOOL_CALLS]get_weather[ARGS]", "[TOOL_CALLS]get_wind[ARGS]", "[TOOL_CALLS]Bash[ARGS]"],
             ["Hello", "[THINK]a</s>", "[THINK]a[TOOL_CALLS]", "[THINK]a[/THINK]Hello", "[TOOL_CALLS]other", "</s>"]),
            ({"type": "function", "function": {"name": "Bash"}}, ["[TOOL_CALLS]Bash[ARGS]", "[THINK]x[/THINK][TOOL_CALLS]Bash[ARGS]"], ["[TOOL_CALLS]get"]),
            ("none", ["[THINK]a[/THINK]Hello</s>", "Hello"], ["[TOOL_CALLS]", "Hi[TOOL_CALLS]", "[THINK]a[TOOL_CALLS]"])):
        spec = tc.parse(choice, tools)
        for s in good:
            m = tier.matcher(spec, True)
            r = walk(m, s)
            check("masks: tool_choice", (choice, s), r is True and (choice == "none" or m.released()), r)
        for s in refused:
            check("masks: tool_choice refuses", (choice, s), walk(tier.matcher(spec, True), s) is not True)
    m = tier.matcher(tc.parse({"type": "function", "function": {"name": "Bash"}}, tools), True)
    walk(m, "[THINK]x[/THINK]")
    check("masks: tool_choice", "one name is forced", m.compute_ff_tokens() == tok.encode("[TOOL_CALLS]Bash[ARGS]", add_special_tokens=False).ids)
    g = Grammars(text, vocab, [2])
    if not g.available:
        print("SKIP masks: llguidance is not installed")
        return
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}, "required": ["city", "n"], "additionalProperties": False}
    for s, ok in (('{"city": "Łódź", "n": 3}', True), ('[THINK]Let me {think}.[/THINK]{"city": "a", "n": 1}', True),
                  ("Hello", False), ("[THINK]a[/THINK]Hello", False), ("[THINK]a</s>", False), ("[THINK]a[THINK]", False), ("[TOOL_CALLS]", False)):
        c = g.matcher(schema)
        F.structured(tok, c)
        r = walk(c.m, s)
        check("masks: json schema" if ok else "masks: json schema refuses", s, (r is True) == ok and (not ok or c.accepting()), r)
    c = g.matcher(schema)
    F.structured(tok, c)
    check("masks: json schema", "type", isinstance(c.m, ThinkFirst) and isinstance(c, Constraint) and not c.done())
    ids = tok.encode('[THINK]a b[/THINK]{"city": "x", "n": 1}', add_special_tokens=False).ids
    got = [c.legal_prefix(ids[i:i + 4], buf) for i in (0,)]
    check("masks: json schema", "legal_prefix leaves the state", got == [(4, False)] and walk(c.m, "[THINK]") is True, got)


def profile():
    import app
    p = prof()
    check("profile", "family", (p.family, p.vocab_size, p.max_position, p.eos_ids, p.mtp_layers) == ("mistral5", 262144, 1048576, [2], 1))
    s = p.sampling(True)
    check("profile", "sampling", s == p.sampling(False) and s == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "presence_penalty": 0.0}, s)
    check("profile", "the request's values win", p.sampling(True, temperature=0, min_p=0.1)["min_p"] == 0.1)
    for asked, got in ((None, 262144), ("1M", 1048576), ("2M", 1048576), ("8K", 8192)):
        a = app.parse_args(["--model", MODEL, "--engine-lib", "/none.so"] + (["--max-ctx", asked] if asked else []))
        check("profile", f"context {asked}", a.max_ctx == got and a.mtp_k == 5 and app.TOOL_FORMAT == "mistral", a.max_ctx)
    import model_profile as mp
    lines = mp.ignored_settings("mistral5", {"think": 0, "template": "x"}, {"QE_LSA": "1"})
    check("profile", "start-up notes", len(lines) == 3 and all("Mistral-5-Nano" in x for x in lines) and "gpt-oss" not in "".join(lines), lines)
    r = F.template(p).effort_rules
    for e, want in (("medium", "high"), ("minimal", "low"), ("xhigh", "max"), ("low", "low"), (None, None)):
        check("profile", f"effort {e}", r.client_effort({"reasoning_effort": e})["reasoning_effort"] == want)


def http():
    import app
    from fastapi.testclient import TestClient
    from features.grammar import Grammars
    Grammars.prepare = lambda self: None  # (the mock engine has another vocabulary size; `masks` tests the schemas)
    tok = tokenizer()[0]
    so, script, log = (os.path.join(TMP, x) for x in ("mock.so", "script.txt", "mock.log"))
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-o", so, os.path.join(HERE, "mock_engine.c")])
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    call = '[THINK]Need it.\n[/THINK]Looking. [TOOL_CALLS]get_weather[ARGS]{"city": "Łódź"}</s>'
    replies = [call, call, call, call, "[THINK]Short.[/THINK]\nWarsaw.\n</s>", "[THINK]Short. STOP[/THINK]Warsaw STOP there</s>",
               call, "[THINK]a[/THINK]Hi</s>"]
    broken = '[THINK]a[/THINK]Looking. [TOOL_CALLS]get_weather[ARGS]{"city": "a" b"}</s>'  # (no JSON, ended by the model)
    good = '[TOOL_CALLS]get_weather[ARGS]{"city": "Łódź"}</s>'
    alone = broken.replace("Looking. ", "")  # (nothing but that call)
    # the last reply but one in other pieces than the tokenizer's: every character on its own
    odd = [t for p in ("[THINK]", "Need it.\n", "[/THINK]", "Looking. ", "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Łódź", "days": 3}', "</s>")
           for t in (enc(p) if p[0] in "[<" else [t for c in p for t in enc(c)])]
    with open(script, "w") as f:
        f.writelines(",".join(map(str, x)) + "\n" for x in [enc(s) for s in replies] + [odd, enc("[THINK]a[/THINK]Hi</s>")] + [enc(broken)] * 2
                     + [enc(s) for s in (alone, call) + (alone,) * 6 + (alone[:-4] + good, )])
    os.environ.update(QE_MOCK_SCRIPT=script, QE_MOCK_LOG=log, QE_MOCK_MASK="2")
    args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--max-ctx", "16384", "--log-file", "0",
                           "--stats-file", os.path.join(TMP, "stats.json")])
    gen = app.Generator(args)
    web = app.build_app(gen, args)
    c = TestClient(web)
    check("http", "start", gen.eos == {2} and gen.can_force and type(gen.tool_tier).__name__ == "MistralTier" and gen.tool_ban, gen.eos)
    tools = load("render")[7]["request"]["tools"]
    msgs = [{"role": "user", "content": "Weather in Łódź?"}]

    def chat(stream=False, **kw):
        r = c.post("/v1/chat/completions", json={**{"model": "x", "messages": msgs, "tools": tools, "stream": stream}, **kw})
        if not stream or r.status_code != 200:
            return r.status_code, r.json()
        out, fin = {"content": "", "reasoning_content": "", "tool_calls": []}, None
        for line in r.text.splitlines():
            if line.startswith("data: {"):
                for ch in json.loads(line[6:])["choices"]:
                    for k, x in ch["delta"].items():
                        if k in out:
                            out[k] += x
                    fin = ch["finish_reason"] or fin
        return r.status_code, {"choices": [{"message": out, "finish_reason": fin}]}

    def parts(r):
        m = r[1]["choices"][0]["message"]
        return (m.get("reasoning_content"), m["content"], [(x["function"]["name"], json.loads(x["function"]["arguments"]))
                                                          for x in m.get("tool_calls") or []], r[1]["choices"][0]["finish_reason"])
    want = ("Need it.\n", "Looking. ", [("get_weather", {"city": "Łódź"})], "tool_calls")
    r = chat()
    check("http", "openai call", parts(r) == want, r)
    check("http", "openai call, streamed", parts(chat(True)) == want)
    m = r[1]["choices"][0]["message"]
    a = c.post("/v1/messages", json={"model": "x", "max_tokens": 4000, "messages": msgs, "tools": [
        {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}]}).json()
    kinds = [(b["type"], b.get("thinking") or b.get("text") or b.get("input")) for b in a["content"]]
    check("http", "anthropic call", kinds == [("thinking", "Need it.\n"), ("text", "Looking. "), ("tool_use", {"city": "Łódź"})]
          and a["stop_reason"] == "tool_use", a)
    # the turn after the call: the live sequence goes on (the mock reuses the common prefix with prompt + reply)
    r = chat()
    m = r[1]["choices"][0]["message"]
    msgs += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "Sunny"}]
    r = chat()
    check("http", "answer, whitespace kept", parts(r) == ("Short.", "\nWarsaw.\n", [], "stop"), r)
    with open(log) as f:
        starts = [line.split() for line in f if line.startswith("P ")]
    n, reused, before = int(starts[-1][1]), int(starts[-1][2]), int(starts[-2][1])
    check("http", "next turn reuses prompt and reply", reused >= before + len(enc(call)) - 1 and n > reused, (n, reused, before))
    r = chat(stop=["STOP"])
    check("http", "client stop matches the answer only", parts(r)[:2] == ("Short. STOP", "Warsaw ") and parts(r)[3] == "stop", r)
    r = chat(max_tokens=len(enc(call)) - 4)
    check("http", "cut inside a call", parts(r)[2] == [] and parts(r)[3] == "length" and "[TOOL_CALLS]get_weather" in parts(r)[1], r)
    r = chat(reasoning_effort="none", tool_choice="none")
    check("http", "effort none is served", parts(r) == ("a", "Hi", [], "stop"), r)
    r = chat(reasoning_effort="ultra")
    check("http", "an unknown effort is refused", r[0] == 400 and "reasoning_effort" in json.dumps(r[1]), r)
    with open(log) as f:
        last = [line.split()[3:] for line in f if line.startswith("P ")][-1]
    r = chat()
    m = r[1]["choices"][0]["message"]
    m["tool_calls"][0]["function"]["arguments"] = '{"days": 3, "city": "Łódź"}'  # (the client's own order)
    msgs += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "Rain"}]
    r = chat()
    with open(log) as f:
        starts = [line.split() for line in f if line.startswith("P ")]
    n, reused, before = int(starts[-1][1]), int(starts[-1][2]), int(starts[-2][1])
    check("http", "a reply in other pieces and with its arguments in another order is reused", parts(r)[1] == "Hi" and reused >= before + len(odd) - 2, (n, reused, before, len(odd)))
    for stream in (False, True):  # (the end token is the one of this tokenizer, so the model ended the reply: mend)
        r = chat(stream)
        check("http", "a call that is no JSON goes out without arguments", parts(r) == ("a", "Looking. ", [("get_weather", {})], "tool_calls"), r)
    # [m5-turn-end] nothing but such a call: sampled again while an --empty-retry is left, then without arguments
    def count(**kw):  # (the reply without its reasoning; replies sampled again, recovered, given up)
        th = dict(gen.think)
        x = parts(chat(**kw))
        return (x[1] or "", *x[2:]), [gen.think[k] - th[k] for k in ("empty_retried", "empty_retry_recovered", "empty_retry_exhausted")]
    empty = ("get_weather", {})
    r = count()
    check("http", "nothing but a call that is no JSON: sampled again", r == (want[1:], [1, 1, 0]), r)
    r = count()
    check("http", "no retry left: the call without arguments", r == (("", [empty], "tool_calls"), [2, 0, 1]), r)
    for name, kw in (("streamed", {"stream": True}), ("greedy", {"temperature": 0}), ("seeded", {"seed": 1})):
        r = count(**kw)
        check("http", f"{name}: never sampled again", r == (("", [empty], "tool_calls"), [0, 0, 0]), r)
    r = count()
    check("http", "a good call beside it: not sampled again", r == (("", [empty, *want[2]], "tool_calls"), [0, 0, 0]), r)
    lines = []
    chat(tools=tools + [{"type": "function", "function": {"name": "WaitForMcpServers", "description": "w", "parameters": {"type": "object"}}}])
    for _ in range(40):  # (the line comes half a second after the reply's start)
        if os.path.exists(os.environ["QE_DIAG_LOG"]):  # (made with the first line)
            with open(os.environ["QE_DIAG_LOG"]) as f:
                lines = [x for x in f if "HEAD_CHANGED" in x and "WaitForMcpServers" in x]
        if lines:
            break
        time.sleep(.1)
    check("http", "another tool list: one line in the log", len(lines) == 1 and "tools: added WaitForMcpServers: " in lines[0], lines)
    # /v1/messages, streamed: the client that hears the end, and the one that leaves in the middle
    import asyncio
    from core.routes_anthropic import REASONING
    if hasattr(REASONING, "fill"):
        body = json.dumps({"model": "x", "max_tokens": 4000, "stream": True, "messages": [{"role": "user", "content": "Weather?"}]}).encode()

        async def hear(leave):
            sent, gone = [], asyncio.Event()

            async def receive():
                if not sent:
                    sent.append(b"")
                    return {"type": "http.request", "body": body, "more_body": False}
                await gone.wait()
                return {"type": "http.disconnect"}

            async def send(m):
                sent.append(m.get("body", b""))
                if leave and b"text_delta" in sent[-1]:
                    gone.set()
                    await asyncio.sleep(.2)
            await web({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST", "path": "/v1/messages", "raw_path": b"/v1/messages", "root_path": "",
                       "scheme": "http", "query_string": b"", "headers": [(b"content-type", b"application/json")], "client": ("t", 1), "server": ("t", 80)}, receive, send)
            await asyncio.sleep(.1)
            return b"".join(sent)
        for leave in (False, True):
            REASONING.__init__()
            out = asyncio.run(hear(leave))
            got = [(a.text, a.reasoning) for l in REASONING.d.values() for a in l]
            if leave:
                check("http", "a client that left: its reply is known, its reasoning is not", b"message_stop" not in out and len(got) == 1 and got[0][1] is None and got[0][0] and "Looking.".startswith(got[0][0]), got)
            else:
                check("http", "a whole streamed reply: its reasoning is kept once", b"message_stop" in out and got == [("Looking.", "Need it.\n")], (got, out[-300:]))  # (the mock's script from its start again)
    check("http", "effort none is rendered as low", enc('{"reasoning_effort": "low"}') == [int(x) for x in itertools.islice(last, last.index("36") + 1, last.index("37"))])


def mended():
    """[args-mend] calls whose arguments are no JSON, as the model wrote them in real sessions: whole and in pieces, ended by the model or cut"""
    T = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}, "required": q}}} for n, q in
         (("nav", ["tabId", "url"]), ("Write", ["file_path", "content"]), ("Free", []))]
    call = lambda n, a: mark("[TOOL_CALLS]") + n + mark("[ARGS]") + a

    def run(text, step=0, ended=True, cut=False, tools=T):
        q, out = MistralParser(), ""
        for i in range(0, len(text), step or len(text)):
            out += "".join(x for _, x in q.feed(text[i:i + (step or len(text))]))
        out += "".join(x for _, x in q.feed("", final=True))
        c, rest = formats.tool_calls_or_text(q, tools, None, False, ended, cut)
        return [(x["name"], x["arguments"]) for x in c], out + rest

    url = r'https://a.b/?q=1&s=\"x: 5\"'  # (inside a string: never touched)
    good = ("nav", {"tabId": 404, "url": 'https://a.b/?q=1&s="x: 5"'})
    ok = '{"tabId": 404, "url": "%s"}' % url
    for name, bad, want in [
            ("quote behind a number", '{"tabId": 404", "url": "%s"}' % url, good),
            ("at the end", '{"url": "%s", "tabId": 404"}' % url, good),
            ("float, true, null, in a list", '{"tabId": -1.5e3", "url": [1", 2, true", null"], "z": false"}', ("nav", {"tabId": -1500.0, "url": [1, 2, True, None], "z": False})),
            ("a lone backslash in a file", '{"file_path": "/a", "content": "x[1]\\ \\ty"}', ("Write", {})),
            ("a quote that ends the string early", '{"file_path": "/a", "content": "say "hi""}', ("Write", {})),
            ("half an object", '{"file_path": "/a", "content": "x', ("Write", {})),
            ("a second object behind it", ok + ' {"b": 1}', None)]:
        for step in (0, 1, 7):
            n = want[0] if want else "nav"
            got = run("I look." + call(n, bad), step)
            if want:
                check("mended", name, got == ([want], "I look."), got)
            else:
                check("mended", name, got[0] == [good], got)
    two = run(call("nav", '{"tabId": 404", "url": "%s"}' % url) + call("nav", ok))
    check("mended", "a mended call and a good one, no text", two == ([good, good], ""), two)
    check("mended", "a good call stays", run(call("nav", ok)) == ([good], ""))
    for name, kw, n, bad in [("cut from outside", {"ended": False, "cut": True}, "Write", '{"file_path": "/a", "content": "x'), ("not ended by the model", {"ended": False}, "nav", '{"tabId": 404", "url": "u"}'),
                             ("a tool without required arguments is never run empty", {}, "Free", '{"a": "b'), ("a tool that the request does not have", {}, "Other", '{"a": "b'), ("no tools", {"tools": None}, "Write", '{"a": "b')]:
        got = run(call(n, bad), **kw)
        check("mended", name, got[0] == [] and bad in got[1], got)
    r = F.reply_content(call("nav", '{"tabId": 404", "url": "%s"}' % url))
    check("mended", "the turn that comes back is the same call", r[2] == [{"name": good[0], "arguments": good[1]}] and not r[1], r)


def main():
    have = os.path.exists(os.path.join(MODEL, "tekken.json"))
    for g in GROUPS:
        if g not in ("parser", "mended") and not have:
            print(f"SKIP {g}: no tekken.json in {MODEL}")
            continue
        globals()[g]()
    for k, (ok, n) in tally.items():
        print(f"{k}: {ok} of {n}")
    bad = sum(n - ok for ok, n in tally.values())
    print("PASS" if not bad and tally else f"FAIL: {bad} checks")
    sys.stdout.flush()
    os._exit(1 if bad or not tally else 0)


if __name__ == "__main__":
    main()
