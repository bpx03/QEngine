"""CPU test of the server with Muse Glimmer 1.5: profile, masks of tool_choice and structured output, thinking budget, date and prefix
reuse, steering, and both HTTP APIs on the mock engine. No GPU. The chat format itself: tests/test_glimmer_format.py.

  python3 tests/test_glimmer_server.py [group ...]     groups: profile date reuse own track masks steer http plain images videos bare multi
QE_GLIMMER_MODEL: a directory with config.json, tokenizer.json and chat_template.jinja (default below)."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
TMP = tempfile.mkdtemp(prefix="qe_glimmer_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"
MODEL = os.environ.get("QE_GLIMMER_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Muse-Glimmer-1.5-30B-INT4"))
GROUPS = sys.argv[1:] or ["profile", "date", "reuse", "own", "track", "masks", "steer", "http", "plain", "images", "videos", "multi"]
sys.argv = sys.argv[:1]

import numpy as np  # noqa: E402

import formats  # noqa: E402
from features import tool_choice as tc  # noqa: E402

formats.select("glimmer")
F = formats.active()
tally = {}
NEXT = "<|start|>assistant"
SELF, USER, COMM = (f" to={x}<|message|>" for x in ("self", "user", "commentary"))
EOM, EOT = "<|eom|>", "<|eot|>"
TOOLS = [{"type": "function", "function": {"name": n, "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
         for n in ("get_weather", "get_wind", "Bash", "ls")]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}, "required": ["city", "n"], "additionalProperties": False}


def call_text(name="get_weather", city="Łódź"):
    return (f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n<atem:parameter name="city">{city}</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>")


def check(group, name, ok, got=None):
    t = tally.setdefault(group, [0, 0])
    t[1] += 1
    t[0] += bool(ok)
    if not ok and t[1] - t[0] <= 8:
        print(f"FAIL {group} {name}: {str(got)[:900]}", flush=True)


_P = []


def prof():
    if not _P:
        from model_profile import Profile
        p = Profile(MODEL)
        _P.extend((p, *p.tokenizer(None)[:2]))
    return _P[0]


def tokenizer():
    prof()
    return _P[1], _P[2]


def enc(s):
    return tokenizer()[0].encode(s, add_special_tokens=False).ids


def profile():
    import app
    import model_profile as mp
    p = prof()
    check("profile", "family", (p.family, p.vocab_size, p.max_position, sorted(p.eos_ids), p.is_glimmer) == ("glimmer", 202048, 1048576, [200001, 200008], True),
          (p.family, p.vocab_size, p.max_position, p.eos_ids))
    s = p.sampling(True)
    check("profile", "sampling", s == p.sampling(False) and s == {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "presence_penalty": 0.0}, s)
    check("profile", "the request's values win", p.sampling(True, temperature=0, top_k=5)["top_k"] == 5)
    for asked, got in ((None, 262144), ("1M", 1048576), ("2M", 1048576), ("8K", 8192)):
        a = app.parse_args(["--model", MODEL, "--engine-lib", "/none.so"] + (["--max-ctx", asked] if asked else []))
        check("profile", f"context {asked}", a.max_ctx == got and a.mtp_k == 7 and app.TOOL_FORMAT == "glimmer" and a.template.startswith(MODEL), (a.max_ctx, a.mtp_k, a.template))
    for cards, more, want in (("0", [], (1024, None)), ("0,2", [], (2048, 0.10)), ("0,1,2", [], (2048, 0.10)), ("0,1,2", ["--prefill-chunk", "1024", "--prefill-share-min", "0.5"], (1024, 0.5))):
        a = app.parse_args(["--model", MODEL, "--engine-lib", "/none.so", "--devices", cards] + more)
        check("profile", f"queue defaults, cards {cards} {more}", (a.prefill_chunk, a.prefill_share_min) == want, (a.prefill_chunk, a.prefill_share_min))
    lib = os.path.join(HERE, "..", mp.FAMILIES["glimmer"]["lib"])
    if not os.path.exists(lib):
        try:
            app.parse_args(["--model", MODEL])
            check("profile", "a missing library is named", False)
        except SystemExit as ex:
            check("profile", "a missing library is named", "Muse Glimmer engine library not built" in str(ex), ex)
    lines = mp.ignored_settings("glimmer", {"think": 0, "mtp_k": 3}, {"QE_LSA": "1", "GPTOSS_SLOTS": "4"})
    check("profile", "start-up notes", len(lines) == 4 and all("Muse-Glimmer-1.5-30B" in x for x in lines), lines)
    r = F.effort_rules
    for e, want in (("medium", "medium"), ("minimal", "low"), ("max", "xhigh"), ("low", "low"), (None, None)):
        got = r.client_effort({"reasoning_effort": e}).get("reasoning_effort")
        check("profile", f"effort {e}", got == want, got)


def date():
    from formats.glimmer import Dates
    now = ["2026-12-31"]
    d = Dates(keep=2, today=lambda: now[0])
    first = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    later = first + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "more"}]
    check("date", "today", d.of(first) == "2026-12-31")
    now[0] = "2027-01-01"
    check("date", "a conversation keeps its date", d.of(later) == "2026-12-31")
    check("date", "a new one with the same words gets today's", d.of(first) == "2027-01-01")
    check("date", "the one still running keeps its own", d.of(later) == "2026-12-31" and d.of(later + [{"role": "assistant", "content": "b"}] + later[-1:]) == "2026-12-31")
    check("date", "the new one, with another first reply, too", d.of(first + [{"role": "assistant", "content": "c"}, later[-1]]) == "2027-01-01")
    check("date", "an unknown one gets today's", d.of([dict(first[0], content="t")] + later[1:]) == "2027-01-01")
    d.of([{"role": "user", "content": "x"}]), d.of([{"role": "user", "content": "y"}])
    check("date", "bounded", len(d.d) == 2)
    # the text of the prompt: with the clock moved on, the same bytes in front
    tmpl = F.template(prof()) or __import__("formats.template", fromlist=["Template"]).Template(os.path.join(MODEL, "chat_template.jinja"))
    g = types.SimpleNamespace(tmpl=tmpl, marks=None)
    F.dates, keep = Dates(today=lambda: now[0]), F.dates
    a = F.render(g, first, None, {}, None, False)
    now[0] = "2027-01-02"
    b = F.render(g, later, None, {}, None, False)
    check("date", "in the prompt", "Current date: 2027-01-01." in a and b.startswith(a[:a.rindex(NEXT)]) and "2027-01-02" not in b, (a, b))
    check("date", "the client's wins", "Current date: 1999-01-01." in F.render(g, later, None, {"current_date": "1999-01-01"}, None, False))
    check("date", "begins with the model's first token", a.startswith("<|begin_of_text|>") and a.count("<|begin_of_text|>") == 1, a[:60])
    rf = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
    check("date", "the schema is in the prompt", '"city"' in F.render(g, first, None, {"response_format": rf}, None, False))
    F.dates = keep


def reuse():
    """prompt + reply is a prefix of the next prompt, in tokens: the conversation goes on from the live window"""
    from formats.template import Template
    g = types.SimpleNamespace(tmpl=Template(os.path.join(MODEL, "chat_template.jinja")), marks=None)
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}]
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Łódź"}}}
    turns = (
        ("reasoning, text, call", SELF + "Think.\n" + EOM + NEXT + COMM + "Let me look." + EOM + NEXT + call_text() + EOT,
         {"role": "assistant", "reasoning_content": "Think.\n", "content": "Let me look.", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}),
        ("reasoning, answer", SELF + "Good." + EOM + NEXT + USER + "Sunny." + EOT, {"role": "assistant", "reasoning_content": "Good.", "content": "Sunny."},
         {"role": "user", "content": "Thanks"}),
        ("answer alone", USER + "Bye." + EOT, {"role": "assistant", "content": "Bye."}, {"role": "user", "content": "One more"}))
    for name, reply, turn, after in turns:
        before = F.render(g, msgs, TOOLS, {}, None, False)
        msgs = msgs + [turn, after]
        then = F.render(g, msgs, TOOLS, {}, None, False)
        a, b = enc(before) + enc(reply), enc(then)
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        check("reuse", name, same == len(a), (same, len(a), tokenizer()[0].decode(b[max(0, same - 4):same + 12], skip_special_tokens=False)))


def own():
    """A reply that the client sends back goes into the next prompt with the tokens the model wrote (Generator.own_ids). The "model" cuts its text
    anywhere, so nearly every word has other tokens than the tokenizer gives"""
    import collections
    import random
    import re
    from content_markers import Markers
    from core.detok import Detok
    from core.generator import Generator
    from core.routes_anthropic import anthropic_to_messages, anthropic_tools
    from formats.glimmer import TAGS, GlimmerParser
    from formats.template import Template
    from model_profile import FAMILIES
    tok, text = tokenizer()
    rnd = random.Random(5)
    ctl = re.compile("(" + "|".join(map(re.escape, TAGS)) + ")")

    def odd(s):
        out = []
        for part in ctl.split(s):
            i = 0
            while i < len(part):
                n = len(part) if part in TAGS else rnd.choice((1, 2, 3, 5, 9))
                out += enc(part[i:i + n])
                i += n
        return out

    def generator():
        g, d = Generator.__new__(Generator), FAMILIES["glimmer"]
        g.profile = types.SimpleNamespace(is_glimmer=True, is_glm=False, defaults=d)
        g.tok, g.marks = tok, Markers(tok, text)
        g.marks.out.update(F.marks(tok))
        g.tmpl = Template(os.path.join(MODEL, "chat_template.jinja"))
        g.seg_mark, g.seg_cut, g.seg_opens = (d.get(k) for k in ("seg_mark", "seg_cut", "seg_opens"))
        g.seg_cache, g.seg_bytes, g.kept_prompts, g.seg_lock = collections.OrderedDict(), 0, [], threading.Lock()
        g.gen_turns, g.replies, g.gen_turn_tokens, g.turns = collections.OrderedDict(), collections.OrderedDict(), 0, collections.OrderedDict()
        g.im_start, g.im_end, g.im_end_nl, g.im_start_user, g.vision = None, None, [], [], None
        g.args = types.SimpleNamespace(merge_system=0, drop_empty_turns=0, sort_tools=1, loop_guard_turns=0, tier_reset=0, no_prefix_share=0)
        return g
    tools = [{"name": "Write", "input_schema": {"type": "object", "required": ["path", "text"], "properties": {
        "path": {"type": "string"}, "text": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}, "force": {"type": "boolean", "default": False}}}},
        {"name": "ls", "input_schema": {"type": "object"}}]

    def write(**a):
        v = lambda x: x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)  # noqa: E731
        return " to=Write<|message|>" + "\n".join(['<atem:function_calls>\n<atem:invoke name="Write">', *(f'<atem:parameter name="{k}">{v(x)}</atem:parameter>' for k, x in a.items()),
                                                   "</atem:invoke>\n</atem:function_calls>"])

    def turn(g, msgs, reply, client=lambda b: b, keep=None, cut=False, split=odd, more="done"):
        """-> (the next prompt begins with this prompt and the reply, both in tokens; the next messages)"""
        ask = lambda m: g.prompt(anthropic_to_messages({"system": "Be brief.", "messages": m}), anthropic_tools(tools), {})[0]  # noqa: E731
        ids, out = ask(msgs), split(reply)[:keep]
        d = Detok(tok, g.marks.out)
        marked = d.push(list(out)) + d.flush()
        g.remember_turn(ids, out, marked if cut else None)
        p, blocks = GlimmerParser(), []
        parts = p.feed(marked) + p.feed("", final=True)
        calls, rest = formats.tool_calls_or_text(p, anthropic_tools(tools), None, False, not cut, cut)
        for kind, t in parts + ([("content", rest)] if rest else []):
            key = {"reasoning": "thinking", "content": "text"}[kind]
            if blocks and blocks[-1]["type"] == key:
                blocks[-1][key] += t
            else:
                blocks.append({"type": key, key: t})
        blocks = client(blocks + [{"type": "tool_use", "id": f"{len(msgs)}-{i}", "name": c["name"], "input": json.loads(json.dumps(c["arguments"]))} for i, c in enumerate(calls)])
        res = [{"type": "tool_result", "tool_use_id": b["id"], "content": more} for b in blocks if b["type"] == "tool_use"]
        msgs = msgs + [{"role": "assistant", "content": blocks}, {"role": "user", "content": res or more}]
        now = ask(msgs)
        whole = g.marks.restore(F.render(g, *render_args(g, msgs), {}, None, False))
        same = tok.decode(list(now), skip_special_tokens=False) == whole
        return list(now)[:len(ids) + len(out)] == list(ids) + list(out), same, msgs

    def render_args(g, msgs):
        from formats.tools import canonical_tools
        m = g.clean_history(anthropic_to_messages({"system": "Be brief.", "messages": msgs}), None, False)
        return g.marks.protect_messages(m), g.marks.protect(canonical_tools(anthropic_tools(tools)))
    first = [{"role": "user", "content": "Go on"}]
    prose = "The quick brown fox jumps over the lazy dog; Łódź płynie powoli.\n\n1. result = 5\n"
    edit = write(path="a & b.txt", text=prose * 3, n=5, o={"b": 1, "a": [1, "zwei"]})
    client = lambda **new: lambda bl: [dict(b, input={**new, **dict(sorted(b["input"].items()))}) if b["type"] == "tool_use" else b for b in bl]  # noqa: E731
    think = SELF + prose + EOM + NEXT
    for name, reply, k in (
            ("reasoning and answer", think + USER + prose, {}),
            ("commentary and two calls", think + COMM + "I look." + EOM + NEXT + edit + EOM + NEXT + call_text("ls"), {}),
            ("reasoning in two parts", think + COMM + "I look." + EOM + NEXT + SELF + "And more." + EOM + NEXT + edit, {}),
            ("two texts for the client", COMM + "One." + EOM + NEXT + USER + "Two.", {}),
            ("arguments in another order, a default added", think + edit, {"client": client(force=False)}),
            ("text the template changes", SELF + "it writes <|x|> and <image>" + EOM + NEXT + write(path="a", text="a <|b|> <video>", n=1), {}),
            ("the closing tags left out", think + edit[:-len("\n</atem:invoke>\n</atem:function_calls>")], {}),
            ("arguments as a JSON object", think + ' to=Write<|message|>{"path": "a", "text": "b\\nc"}', {}),
            ("cut inside the answer", think + USER + prose, {"keep": -4, "cut": True})):
        ok, same, _ = turn(generator(), first, reply, **k)
        check("own", name, ok and (same or name not in ("reasoning and answer", "commentary and two calls")), (ok, same))   # (the others: the same content in another text)
        if "cut" not in k:
            check("own", name + ", in the tokenizer's own pieces", turn(generator(), first, reply, split=enc, **{x: y for x, y in k.items() if x != "keep"})[0])
    for name, reply, k in (
            ("the client changed an argument", think + edit, {"client": lambda bl: [dict(b, input={**b["input"], "path": "c"}) if b["type"] == "tool_use" else b for b in bl]}),
            ("another text", USER + "The fox", {"client": lambda b: [{"type": "text", "text": "The dog"}]}),
            ("reasoning not sent back", think + USER + prose, {"client": lambda b: [x for x in b if x["type"] != "thinking"]}),
            ("cut inside the reasoning", think, {"keep": 9, "cut": True}),
            ("cut inside a call", think + edit, {"keep": -30, "cut": True}),
            ("a call that goes out without arguments", think + " to=Write<|message|>" + "path: a, text: b", {}),
            ("the model writes a user's turn", USER + "One." + EOM + "<|start|>user<|message|>Two.", {})):
        ok, _, _ = turn(generator(), first, reply, **k)
        check("own", "read as the client sent it: " + name, not ok)
    # a long session: every reply keeps its tokens, and only the new part is looked at
    g, msgs, ok = generator(), first, 0
    for i in range(12):
        same, _, msgs = turn(g, msgs, think + COMM + f"Step {i}." + EOM + NEXT + write(path=f"f{i}", text=prose, n=i), client=client(force=False), more=prose * 20)
        ok += same
    check("own", "12 turns", ok == 12, ok)
    ids = g.prompt(anthropic_to_messages({"system": "Be brief.", "messages": msgs}), anthropic_tools(tools), {})[0]
    check("own", "the kept prompts are used", len(g.kept_prompts) == 1 and g.kept_prompts[0][4] == len(ids), (len(g.kept_prompts), len(ids)))
    # without replies of its own the segments are the text tokenized as a whole
    fresh = generator()
    ids = fresh.prompt(anthropic_to_messages({"system": "Be brief.", "messages": msgs}), anthropic_tools(tools), {})[0]
    whole = F.render(fresh, *render_args(fresh, msgs), {}, None, False)
    check("own", "segments: the tokens of the whole text", list(ids) == enc(fresh.marks.restore(whole)), len(ids))
    check("own", "the shared part ends behind the system message", tok.decode(list(ids)[ids.hint - 1:ids.hint + 2], skip_special_tokens=False) == EOT + "<|start|>user", ids.hint)
    check("own", "where a message lies, for the log", F.message_at(tok, ids, len(ids) - 1)[1] == "assistant" and F.message_at(tok, ids, 5)[1] == "system")


def track():
    from formats.glimmer_masks import GlimmerThinkIds
    tok = tokenizer()[0]
    ti = GlimmerThinkIds(tok)
    prompt = enc("<|start|>user<|message|>Hi" + EOT + NEXT)
    check("track", "a reply may begin with reasoning", ti.ok and ti.open_at_end(prompt) and not ti.open_at_end(prompt + enc(USER)))
    t = ti.tracker(prompt)
    n = t.feed(enc(SELF + "a b c"))
    check("track", "reasoning", n == len(enc("a b c")) and t.open and t.fresh and not t.last_final, (n, t.state))
    n = t.feed(enc(EOM + NEXT + COMM + "text"))
    check("track", "commentary is text", n == 0 and not t.open and t.last_final and not t.fresh)
    t.feed(enc(EOM + NEXT + call_text()))
    check("track", "a call is no text", not t.last_final and t.answer_toks and t.state == "body")
    t.feed(enc(EOT))
    check("track", "the end", t.state == "out" and not t.open)
    recip = {tok.decode([i], skip_special_tokens=False) for i in ti.recipients()}
    check("track", "recipients", "=self" not in recip and {"=user", "=", "=B", "=get"} <= recip and "==" not in recip, len(recip))
    for name in ("get_weather", "Bash", "ls", "_x", "read-file", "mcp__a__b"):
        first = enc(NEXT + f" to={name}<|message|>")
        k = first.index(328) + 1
        check("track", f"recipient {name}", first[k] in ti.recipients(), first)
    job = types.SimpleNamespace(grammar=None, guide=None, p={"has_tools": True})
    check("track", "close with tools", ti.close_for(job) is ti.any and ti.any.wrap[""][-1] == 328 and ti.any.wrap[""][-4:-2] == [200007, 200022])
    job.p = {}
    c = ti.close_for(job)
    check("track", "close without tools", c.wrap["\n"][-len(enc(EOM + NEXT + USER)):] == enc(EOM + NEXT + USER) and c.then is None)
    check("track", "room for the longest close", ti.wrap_max == max(len(x) for c in (ti.any, ti.call, ti.answer) for x in c.wrap.values()))


def masks():
    from features.grammar import Constraint, Grammars, allowed
    from formats.glimmer_masks import GlimmerThinkIds, NotSelf
    tok, text = tokenizer()
    vocab, eos = prof().vocab_size, [200001, 200008]
    ti, buf = GlimmerThinkIds(tok), np.zeros((vocab + 31) // 32, np.uint32)

    def fill(m):
        m.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)

    def walk(m, ids):
        """every token is allowed, also after a rollback"""
        for t in ids:
            fill(m)
            if not allowed(buf, t) or not m.consume_token(t):
                return f"{tok.id_to_token(t)!r} refused"
            m.rollback(1)
            if not m.consume_token(t):
                return f"{tok.id_to_token(t)!r} refused after a rollback"
        fill(m)
        return True
    tier = F.tier()(tok, ti, set(eos), None)
    named = {"type": "function", "function": {"name": "Bash"}}
    think = SELF + "a b" + EOM + NEXT
    for choice, good, refused in (
            ("required", [call_text(), think + call_text("get_wind"), call_text("Bash"), think + call_text("ls")],
             [USER, COMM, SELF + "a" + EOT, SELF + "a<|end_of_text|>", think + USER, think + SELF, " to=other", " to=get_weather2<|message|>", "Hello", SELF + "a<|start|>"]),
            (named, [call_text("Bash"), think + call_text("Bash")], [" to=get", " to=ls", USER]),
            ("none", [USER + "Hi" + EOT, think + USER + "Hi", think + SELF + "more" + EOM + NEXT + COMM + "x" + EOM + NEXT + USER + "y"],
             [" to=get", think + " to=Bash", USER + "a" + EOM + NEXT + " to=ls"])):
        spec = tc.parse(choice, TOOLS)
        for s in good:
            m = tier.matcher(spec, True)
            r = walk(m, enc(s))
            check("masks", ("tool_choice", choice, s), r is True and (allowed(buf, 200008) or s.endswith(EOT)) and m.released() == (choice != "none"), r)
        for s in refused:
            check("masks", ("tool_choice refuses", choice, s), walk(tier.matcher(spec, True), enc(s)) is not True)
    m = tier.matcher(tc.parse(named, TOOLS), True)
    walk(m, enc(think))
    ff = m.compute_ff_tokens()
    check("masks", "one name is forced to the end of its line", tok.decode(ff, skip_special_tokens=False).startswith(' to=Bash<|message|><atem:function_calls>\n<atem:invoke name="Bash">'), ff)
    m = tier.matcher(tc.parse("required", TOOLS), True)
    walk(m, enc(SELF + "abc"))
    check("masks", "in a body a ban does what the mask does", m.idle() and {i for i in range(vocab) if not allowed(buf, i)} == set(m.body_ban()), sorted(m.body_ban()))
    m = NotSelf(ti.ids, ti.recipients())
    fill(m)
    check("masks", "after a close with tools", not allowed(buf, 19669) and allowed(buf, 76976) and m.consume_token(76976) and m.released())
    eq, me = tok.token_to_id("="), tok.token_to_id("self")
    for name, ok in (("search", True), ("9a", True), ("sel", True), ("self", False)):   # (names without a token of their own behind the =)
        m = NotSelf(ti.ids, ti.recipients())
        ids = [eq] + enc(name)
        m.consume_token(eq)
        fill(m)
        check("masks", f"after a close with tools and a bare =: {name}", not m.released() and allowed(buf, ids[1]) == ok and not allowed(buf, me)
              and m.consume_token(ids[1]) == ok and m.released() == ok, (ids, m.state))
    g = Grammars(text, vocab, eos)
    if not g.available:
        print("SKIP json schema: llguidance is not installed")
        return
    for s, ok in ((USER + '{"city": "Łódź", "n": 3}', True), (think + USER + '{"city": "a", "n": 1}', True), ("Hello", False), (USER + "Hello", False), (COMM, False),
                  (" to=get", False), (think + SELF, False), (SELF + "a" + EOT, False)):
        c = g.matcher(SCHEMA)
        F.structured(tok, c)
        r = walk(c.m, enc(s))
        check("masks", ("json schema", s), (r is True) == ok and (not ok or c.accepting()), r)
    c = g.matcher(SCHEMA)
    F.structured(tok, c)
    ids = enc(think + USER + '{"city": "x", "n": 1}')
    got = c.legal_prefix(ids, buf)
    check("masks", "a look ahead leaves the state", isinstance(c, Constraint) and got == (len(ids), False) and walk(c.m, ids) is True, got)


def steer():
    """the common loader with this model's size (src/common/steer.h), host only"""
    import struct
    exe, src = os.path.join(TMP, "steer"), os.path.join(TMP, "steer.cpp")
    with open(src, "w") as f:
        f.write('#include "common/steer.h"\nint main(int c, char** v) { int d = -1; try { auto s = qsteer::steer_load_env(6656, 52, v[1], &d);'
                ' printf("OK %zu %d %d..%d\\n", s.size(), d, s[0].flo, s[0].fhi); } catch (std::exception& e) { printf("REFUSED %s\\n", e.what()); } }\n')
    subprocess.check_call(["g++", "-O1", "-std=c++17", "-I", os.path.join(HERE, "..", "src"), "-o", exe, src])

    def gguf(path, hidden, layers):
        s = lambda x: struct.pack("<Q", len(x)) + x.encode()  # noqa: E731
        kv = [("general.architecture", 8, s("controlvector")), ("controlvector.model_hint", 8, s("muse_glimmer")),
              ("controlvector.layer_count", 4, struct.pack("<I", len(layers)))]
        out, off = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(layers), len(kv))), 0
        for k, t, v in kv:
            out += s(k) + struct.pack("<I", t) + v
        for n in layers:
            out += s(f"direction.{n}") + struct.pack("<IQIQ", 1, hidden, 0, off)
            off += hidden * 4
        out += b"\0" * (-len(out) % 32)
        v = np.random.default_rng(1).standard_normal((len(layers), hidden)).astype("<f4")
        out += (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("<f4").tobytes()
        with open(path, "wb") as f:
            f.write(out)
        with open(path[:-5] + ".json", "w") as f:
            json.dump({"name": "calm", "mode": "add", "dir": "per-layer", "scale": 1.0, "layer_range": [layers[0], layers[-1]], "hidden_size": hidden,
                       "direction": "synthetic (test)", "effects": {"intended": "none (test)"}, "provenance": "test"}, f)

    for name, hidden, layers, want in (("all", 6656, range(52), "OK 1 0 0..51"), ("some", 6656, range(20, 31), "OK 1 0 20..30"),
                                       ("wide", 4096, range(4), "REFUSED"), ("deep", 6656, range(50, 53), "REFUSED")):
        path = os.path.join(TMP, name + ".gguf")
        gguf(path, hidden, list(layers))
        env = {k: v for k, v in os.environ.items() if not k.startswith("QE_STEER")}
        r = subprocess.run([exe, MODEL], env=dict(env, QE_STEER=path), capture_output=True, text=True).stdout
        check("steer", f"loader, {name}", want in r, r)


def serve(replies, *defs, args=("--vision", "0")):
    """the app on a mock engine that writes these replies in turn; (client, generator, log lines, chat)"""
    import app
    from fastapi.testclient import TestClient
    tag = str(len(os.listdir(TMP)))
    so, script, log = (os.path.join(TMP, x + tag) for x in ("mock.so.", "script.", "log."))
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-DMOCK_VOCAB=202048", "-DMOCK_CLOSE=200007", *defs, "-o", so, os.path.join(HERE, "mock_engine.c")])
    with open(script, "w") as f:
        f.writelines(",".join(map(str, enc(s))) + "\n" for s in replies)
    os.environ.update(QE_MOCK_SCRIPT=script, QE_MOCK_LOG=log, QE_MOCK_MASK="200008")
    args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--max-ctx", "16384", "--log-file", "0",
                           "--stats-file", os.path.join(TMP, "stats.json"), *args])
    gen = app.Generator(args)
    c = TestClient(app.build_app(gen, args))

    def lines(kind):
        with open(log) as f:
            return [x.split()[1:] for x in f if x.startswith(kind + " ")]

    def chat(messages, stream=False, **kw):
        r = c.post("/v1/chat/completions", json={"model": "x", "messages": messages, "stream": stream, **kw})
        if not stream or r.status_code != 200:
            return parts(r.json()) if r.status_code == 200 else (r.status_code, r.json())
        out, fin, calls = {"content": "", "reasoning_content": ""}, None, {}
        for line in r.text.splitlines():
            if line.startswith("data: {"):
                for ch in json.loads(line[6:])["choices"]:
                    for k in out:
                        out[k] += ch["delta"].get(k) or ""
                    for x in ch["delta"].get("tool_calls") or []:
                        o = calls.setdefault(x["index"], {"name": "", "arguments": ""})
                        for k in o:
                            o[k] += x["function"].get(k) or ""
                    fin = ch["finish_reason"] or fin
        return parts({"choices": [{"message": dict(out, tool_calls=[{"function": x} for x in calls.values()]), "finish_reason": fin}]})

    def parts(r):
        ch = r["choices"][0]
        m = ch["message"]
        return (m.get("reasoning_content") or "", m["content"] or "", [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in m.get("tool_calls") or []],
                ch["finish_reason"])
    return c, gen, lines, chat


CALL = SELF + "Need it.\n" + EOM + NEXT + COMM + "Looking." + EOM + NEXT + call_text() + EOT
FORCED = SELF + "Need it.\n" + EOM + NEXT + call_text() + EOT
ANSWER = SELF + "Short." + EOM + NEXT + USER + "Warsaw." + EOT
OPEN = SELF + "a" + EOM + NEXT + call_text()[:-len("\n</atem:invoke>\n</atem:function_calls>")]   # (the closing tags are missing)
LONG_CALL = SELF + "word " * 200 + EOM + NEXT + call_text() + EOT
LONG_SEARCH = SELF + "word " * 200 + EOM + NEXT + call_text("search") + EOT
LONG = SELF + "word " * 200 + EOM + NEXT + USER + "Warsaw." + EOT
MSGS = [{"role": "user", "content": "Weather in Łódź?"}]
WEATHER = ("get_weather", {"city": "Łódź"})


def http():
    replies = [CALL, CALL, CALL, CALL, ANSWER, ANSWER, FORCED, FORCED.replace("get_weather", "Bash"), CALL, FORCED, LONG, LONG, LONG_SEARCH, LONG_CALL, SELF + "x " * 40 + EOM + NEXT + USER + '{"city": "a", "n": 1}' + EOT,
               CALL.replace(EOT, ""), OPEN + EOT, OPEN + "<|end_of_text|>", ANSWER, ANSWER, ANSWER, ANSWER, SELF + "Short. STOP" + EOM + NEXT + USER + "Warsaw STOP there" + EOT, ANSWER, ANSWER, ANSWER]
    c, gen, lines, chat = serve(replies, "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_STEER2", "-DMOCK_BIAS")
    check("http", "start", gen.eos == {200001, 200008} and gen.can_force and type(gen.tool_tier).__name__ == "GlimmerTier" and gen.tool_guide and not gen.tool_ban, gen.eos)
    want = ("Need it.\n", "Looking.", [WEATHER], "tool_calls")
    r = chat(MSGS, tools=TOOLS)
    check("http", "call", r == want, r)
    r = chat(MSGS, True, tools=TOOLS)
    check("http", "call, streamed", r == want, r)
    a = c.post("/v1/messages", json={"model": "x", "max_tokens": 4000, "messages": MSGS, "tools": [
        {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}]}).json()
    kinds = [(b["type"], b.get("thinking") or b.get("text") or b.get("input")) for b in a["content"]]
    check("http", "call, Anthropic", kinds == [("thinking", "Need it.\n"), ("text", "Looking."), ("tool_use", {"city": "Łódź"})] and a["stop_reason"] == "tool_use", a)
    # the turn behind a call goes on from the live window
    msgs = MSGS + [{"role": "assistant", "reasoning_content": "Need it.\n", "content": "Looking.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Łódź"}'}}]}, {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}]
    chat(MSGS, tools=TOOLS)
    n0 = int(lines("P")[-1][0])
    seg0 = gen.seg_bytes
    r = chat(msgs, tools=TOOLS)
    n, reused = map(int, lines("P")[-1][:2])
    check("http", "the next turn reuses prompt and reply", reused >= n0 + len(enc(CALL)) - 1 and n > reused, (n, reused, n0, len(enc(CALL))))
    check("http", "only the new messages are tokenized", 0 < gen.seg_bytes - seg0 <= 6000, (gen.seg_bytes - seg0, n - n0))
    check("http", "answer", r == ("Short.", "Warsaw.", [], "stop"), r)
    check("http", "streamed answer", chat(MSGS, True) == ("Short.", "Warsaw.", [], "stop"))
    check("http", "the prompt begins once", lines("P")[-1][2:].count("200000") == 1 and lines("P")[-1][2] == "200000")
    # tool_choice: masks in the headers only
    k0 = len(lines("K"))
    r = chat(MSGS, tools=TOOLS, tool_choice="required")
    check("http", "required", r == ("Need it.\n", "", [WEATHER], "tool_calls"), r)
    check("http", "required: the bodies run unmasked", ["200007"] in lines("X") and ["4"] in lines("B") and [x[0] for x in lines("K")[k0:]] == ["1", "0", "1", "0"],
          (lines("X"), lines("B"), lines("K")[k0:]))
    r = chat(MSGS, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "Bash"}})
    check("http", "a named call", [x[0] for x in r[2]] == ["Bash"], r)
    r = chat(MSGS, tools=TOOLS, tool_choice="none")
    check("http", "none: no call", r[2] == [] and r[1].startswith("Looking.") and r[3] == "stop", r)
    a = c.post("/v1/messages", json={"model": "x", "max_tokens": 4000, "messages": MSGS, "tool_choice": {"type": "any"}, "tools": [
        {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}]}).json()
    check("http", "required, Anthropic", [b["type"] for b in a["content"]] == ["thinking", "tool_use"], a)
    # thinking budget
    r = chat(MSGS, thinking_budget=20)
    check("http", "budget, no tools", r[1] == "Warsaw." and 0 < r[0].count("word") <= 21 and r[3] == "stop", r)
    r = chat(MSGS, thinking_budget=20, tools=TOOLS)
    check("http", "budget, tools", r[1] == "Warsaw." and 0 < r[0].count("word") <= 21, r)
    r = chat(MSGS, thinking_budget=20, tools=TOOLS + [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}])
    check("http", "budget, a tool whose name takes two tokens", r[2] == [("search", {"city": "Łódź"})] and 0 < r[0].count("word") <= 21 and r[1] == "", r)
    r = chat(MSGS, thinking_budget=20, tools=TOOLS, tool_choice="required")
    check("http", "budget, a forced call", r[2] == [WEATHER] and r[1] == "" and 0 < r[0].count("word") <= 21, r)
    r = chat(MSGS, thinking_budget=20, response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}})
    check("http", "budget, structured output", json.loads(r[1]) == {"city": "a", "n": 1} and 0 < r[0].count("x"), r)
    ids = [int(x) for x in lines("P")[-1][2:]]
    check("http", "the schema is in the prompt", '"additionalProperties"' in gen.tok.decode(ids))
    r = chat(MSGS, tools=TOOLS)
    check("http", "a call without an end token is no call", r[2] == [] or r[3] == "length", r)
    r = [chat(MSGS, x, tools=TOOLS)[2] for x in (False, True)]   # (streamed: no second try)
    check("http", "closing tags missing: a call only if the model ended its turn", r == [[WEATHER], []], r)
    # efforts
    for effort, level in ((None, 512), ("low", 8), ("none", 8), ("max", 512)):
        r = chat(MSGS, **({"reasoning_effort": effort} if effort else {}))
        text = gen.tok.decode([int(x) for x in lines("P")[-1][2:]])
        check("http", f"effort {effort}", r[3] == "stop" and f"Reasoning strength: {level}." in text, (r, text[:300]))
    r = chat(MSGS, reasoning_effort="ultra")
    check("http", "an unknown effort is refused", r[0] == 400 and "reasoning_effort" in json.dumps(r[1]), r)
    r = chat(MSGS, stop=["STOP"])
    check("http", "client stop matches the answer only", r == ("Short. STOP", "Warsaw ", [], "stop"), r)
    # steering: chosen before every start, and part of what a cached prompt is
    r = [chat(MSGS, steering=x)[1] for x in ("calm", "calm", {"vector": "terse", "layers": [20, 25]})]
    p, v = lines("P")[-3:], lines("V")
    check("http", "steering", r == ["Warsaw."] * 3 and v[-1] == ["1", "1", "-1", "20", "25"] and ["0", "1", "-1", "-1", "-1"] in v and [int(x[1]) > 0 for x in p] == [False, True, False],
          (r, v[-3:], [x[:2] for x in p]))
    r = chat(MSGS, steering={"vector": "terse", "layers": [0, 25]})
    check("http", "steering outside the file's layers is refused", r[0] == 400, r)


def plain():
    """an engine with masks only (no ban, no cut) enforces the same; logprobs go by the messages"""
    c, gen, lines, chat = serve([FORCED, CALL, ANSWER], "-DMOCK_GRAMMAR")
    r = chat(MSGS, tools=TOOLS, tool_choice="required")
    check("plain", "required", not gen.tool_guide and r == ("Need it.\n", "", [WEATHER], "tool_calls"), r)
    r = chat(MSGS, tools=TOOLS, tool_choice="none")
    check("plain", "none", r[2] == [] and r[1].startswith("Looking."), r)
    r = c.post("/v1/chat/completions", json={"model": "x", "messages": MSGS, "logprobs": True}).json()["choices"][0]
    got = "".join(x["token"] for x in r["logprobs"]["content"])
    check("plain", "logprobs of the answer only", got == "Warsaw." == r["message"]["content"], got)


def videos():
    """A video in a request: which positions, in which order, what is handed over, and what is refused"""
    import base64
    import tempfile

    import cv2
    import numpy as np

    import core.generator
    from features import video
    core.generator.QUIET_S = 1.5   # (10 s in a real server)
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_VIDEO", args=())
    kinds = lambda: [x.split() for x in open(os.environ["QE_MOCK_LOG"])]  # noqa: E731
    time.sleep(0.35)
    before = [x[1] for x in kinds() if x[0] == "R"]
    check("videos", "behind the start, nobody has asked yet: the tower's weights are read", len(before) >= 2 and set(before) == {"1"}, before)

    def film(n, w=224, h=112, rate=10, first=40):
        """n frames; frame i is the grey first + i"""
        p = tempfile.mktemp(suffix=".avi")
        o = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), rate, (w, h))
        for i in range(n):
            o.write(np.full((h, w, 3), first + i, np.uint8))
        o.release()
        b = open(p, "rb").read()
        os.remove(p)
        return base64.b64encode(b).decode()
    part = lambda v, **k: {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + v, **k}}  # noqa: E731
    say = lambda *p: [{"role": "user", "content": [x if isinstance(x, dict) else {"type": "text", "text": x} for x in p]}]  # noqa: E731
    ids = lambda: [int(x) for x in lines("P")[-1][2:]]  # noqa: E731
    START, END, SEP = 200082, 200083, 200087
    START, END, SEP = (gen.tok.token_to_id(x) for x in ("<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"))

    def read(a):
        """what stands between the marks of the first video: [(time, positions)]"""
        a = a[a.index(START) + 1:a.index(END)]
        out = [[]]
        for t in a:
            out.append([]) if t == SEP else out[-1].append(t)
        return [(gen.tok.decode([t for t in p if t < 1 << 30]), sum(t >= 1 << 30 for t in p)) for p in out]
    clip = film(40)   # 4 s at 10: 8 frames, 4 pairs
    r = chat(say("What happens?", part(clip)))
    a = ids()
    want = video.choose(40, 10)
    check("videos", "4 seconds: 4 pairs with their times", r[1] == "Warsaw." and read(a) == [(f"Time: {want[2 * i] / 10:.1f}s", 8) for i in range(4)] and want == [0, 5, 11, 16, 22, 27, 33, 39], (r, read(a), want))
    got = [int(x) for l in lines("F") for x in l[1:]]
    check("videos", "the first frame of each pair", len(got) == 4 and all(abs(g - 40 - w) <= 2 for g, w in zip(got, want[::2])), (got, want))
    # [gl15-video-cards] the tower gets its time from the hand-over on, not only when the prompt waits; the weights are read on only when nobody has asked for a while
    time.sleep(0.2)
    check("videos", "pairs were handed over: the scheduler gives the tower slices until it has nothing to do", len(lines("W")) == 3, len(lines("W")))
    k = kinds()
    at = next(i for i, x in enumerate(k) if x[0] == "F")
    after = [x[1] for x in k[at:] if x[0] == "R"]
    time.sleep(2.2)
    late = [x[1] for x in kinds() if x[0] == "R"][len([x for x in k if x[0] == "R"]):]
    check("videos", "a request came: no piece of the weights begins for a while", len(after) >= 1 and set(after) == {"0"}, after)
    check("videos", "and they are read on when nobody has asked for some time", "1" in late, late)
    n = len(lines("F"))
    r = chat(say("What happens?", part(clip)) + [{"role": "assistant", "content": r[1]}, {"role": "user", "content": "And then?"}])
    b = ids()
    check("videos", "the next turn: nothing is decoded, the ids go on", len(lines("F")) == n and b[:a.index(END)] == a[:a.index(END)], (len(lines("F")) - n))
    r = chat(say(part(clip, fps=1), "and", part(clip, max_frames=2)))
    b = ids()
    second = b[b.index(END) + 1:]
    check("videos", "one frame a second; at most two frames", [x[0] for x in read(b)] == ["Time: 0.0s", "Time: 2.6s"] and [x for x in read(second)] == [("Time: 0.0s", 8)], (read(b), read(second)))
    red = base64.b64encode(cv2.imencode(".png", np.full((56, 84, 3), 9, np.uint8))[1].tobytes()).decode()
    r = chat(say("a", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + red}}, "b", part(film(20, first=90)), "c", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + red}}))
    b = ids()
    check("videos", "between two images, in order", r[1] == "Warsaw." and b.index(200080) < b.index(START) < len(b) - 1 - b[::-1].index(200080), r)
    n = len(lines("F"))
    odd = film(3, first=150, rate=2)
    r = chat(say(part(odd)))
    check("videos", "three frames: one pair", r[1] == "Warsaw." and len(read(ids())) == 1, (r, read(ids())))
    call = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
    r = chat(MSGS + [{"role": "assistant", "content": "", "tool_calls": [call]}, dict(say(part(clip))[0], role="tool", tool_call_id="c1")], tools=TOOLS)
    check("videos", "as the result of a tool", r[1] == "Warsaw." and len(read(ids())) == 4, r)
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 100, "messages": [{"role": "user", "content": [
        {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": clip}}, {"type": "text", "text": "?"}]}]})
    check("videos", "through /v1/messages", r.status_code == 200 and len(read(ids())) == 4, r.text)
    k = len(lines("P"))
    for name, x in (("no video", base64.b64encode(b"#EXTM3U\nfile:///etc/passwd\n" * 9).decode()), ("cut off", clip[:400])):
        r = chat(say(part(x)))
        check("videos", f"{name}: refused", r[0] == 400 and "video" in json.dumps(r[1]) and len(lines("P")) == k, r)
    r = chat(say(part(clip), {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}))
    check("videos", "sound: refused, the model has no ear", r[0] == 400 and "audio input is not supported" in json.dumps(r[1]), r)
    check("videos", "said in /v1/models", "video" in json.dumps(c.get("/v1/models").json()))
    t = chat(say("a <|video|> <|vid_start|> <video>"))
    check("videos", "a quoted placeholder is text", t[1] == "Warsaw." and START not in ids(), t)
    # memory: a few frames at a time
    import tracemalloc
    w, h = 1280, 720
    big = film(60, w, h, rate=4)   # 15 s: 30 frames
    tracemalloc.start()
    r = chat(say(part(big)))
    peak = (tracemalloc.get_traced_memory()[1] - 4 * len(big)) / (3 * w * h)
    tracemalloc.stop()
    check("videos", f"30 frames of 1280 x 720: at most {peak:.0f} in memory at once", r[1] == "Warsaw." and peak < 18, (r, peak))
    # a client that leaves while its video is decoded: no further frame, the request ends
    import asyncio

    from core.routes_openai import openai_messages
    from core.request import InputError

    class Gone:
        """a request whose client leaves after 0.3 s"""
        def __init__(self, leaves=True):
            self.t, self.leaves = time.time() + 0.3, leaves

        async def receive(self):
            await asyncio.sleep(max(0.0, self.t - time.time()) if self.leaves else 3600)
            return {"type": "http.disconnect"}
    slow, real = [0], video.Clip._cv

    def slowly(self, which):
        for px in real(self, which):
            slow[0] += 1
            time.sleep(0.1)
            yield px
    video.Clip._cv = slowly
    try:
        for leaves in (True, False):
            slow[0], n, t0 = 0, len(lines("F")), time.time()
            long_ = film(120, first=30 + 60 * leaves, rate=2)   # a minute: 120 frames, 12 s of decoding here
            try:
                asyncio.run(gen.prompt_async(openai_messages(gen.known(say("What happens?", part(long_, max_frames=120 if leaves else 8)))), None, {}, req=Gone(leaves)))
                how = "the prompt was made"
            except InputError as ex:
                how = str(ex)
            if leaves:
                check("videos", "the client leaves after 0.3 s of a decoding of 12 s: no further frame is decoded", "the client has left" in how and slow[0] <= 6, (how, slow[0], time.time() - t0))
            else:
                check("videos", "a client that stays gets its prompt", how == "the prompt was made" and slow[0] == 8, (how, slow[0]))
        # the server is told to end while a video is decoded: the decoding ends, HTTP 503
        slow[0], t0 = 0, time.time()
        threading.Timer(0.3, gen.stop_requests).start()
        try:
            asyncio.run(gen.prompt_async(openai_messages(gen.known(say("What happens?", part(film(120, first=50, rate=2), max_frames=120)))), None, {}, req=Gone(False)))
            how, code = "the prompt was made", 0
        except InputError as ex:
            how, code = str(ex), ex.status
        check("videos", "the server ends while a video is decoded: no further frame, HTTP 503", "shutting down" in how and code == 503 and slow[0] <= 6, (how, code, slow[0], time.time() - t0))
        gen.stopping = False
        # the same while the first of two files is only being looked at (its frames are counted): 503 too, not "video 1 of 2: ..." with 400
        from features.vision_input import VisionUnavailable
        opened = video.open_video

        def ends(data):
            raise VisionUnavailable("server is shutting down")
        video.open_video = ends
        try:
            r = chat(say("What happens?", part(film(20, first=44)), part(film(20, first=77))))
        finally:
            video.open_video = opened
        check("videos", "the server ends while one of two files is looked at: HTTP 503", r[0] == 503, r)
    finally:
        video.Clip._cv = real
    # counting tokens: the files' headers are enough. Nothing is decoded or handed over, so the look once a second finds no work either; the count is that of the request
    clip2 = film(40, first=90)
    f, w = len(lines("F")), len(lines("W"))
    r = c.post("/v1/messages/count_tokens", json={"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "What happens?"}, part(clip2)]}]})
    time.sleep(1.5)
    n = r.json().get("input_tokens", 0)
    check("videos", "count_tokens with a video: counted, no pair and no slice for the tower", r.status_code == 200 and n > 32 and len(lines("F")) == f and len(lines("W")) == w, (r.status_code, r.text[:200], len(lines("F")) - f, len(lines("W")) - w))
    r = c.post("/v1/messages", json={"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [{"type": "text", "text": "What happens?"}, part(clip2)]}]})
    u = r.json().get("usage", {})
    u = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    check("videos", "and the request itself has as many, and decodes its video", u == n and len(lines("F")) > f, (n, r.json().get("usage")))
    # a video is looked at once: counted twice and then sent, its file is opened to look at it a single time, and once more to decode it
    clip4, opened, real_open = {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [{"type": "text", "text": "What happens?"}, part(film(40, first=70))]}]}, [], video.open_video
    video.open_video = lambda data: opened.append(1) or real_open(data)
    try:
        n = [c.post("/v1/messages/count_tokens", json={k: v for k, v in clip4.items() if k != "max_tokens"}).json().get("input_tokens") for _ in range(2)] + [len(opened)]
        c.post("/v1/messages", json=clip4)
    finally:
        video.open_video = real_open
    check("videos", "a video that was only counted is known: its file is not gone through again", n[0] == n[1] and n[2] == 1 and len(opened) == 2, (n, len(opened)))
    # nothing else runs and the engine refuses a start because the tower works in the pool's free pages: a next try, no error
    import engine
    os.environ["QE_MOCK_SLICES"] = "300"
    engine._TEST_REFUSE[:] = [engine.StartRefused.NO_ROOM] * 2
    r = chat(say("What happens?", part(film(40, first=20))))
    check("videos", "a start refused while the tower works: tried again, not HTTP 500", r[1] == "Warsaw." and not engine._TEST_REFUSE, r)
    del engine._TEST_REFUSE[:]
    # the same beside a reply that writes: the tower rests for 1.5 s, so the tries go on every half second (0.5, 1, 2, 4 s in other cases)
    c, gen, lines, chat = serve([ANSWER.replace("Warsaw.", "Warsaw. " * 200), ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_VIDEO", args=())
    os.environ["QE_MOCK_STEP_MS"], os.environ["QE_MOCK_SLICES"] = "200", "100000"
    clip3 = say("What happens?", part(film(40, first=30)))
    slow = threading.Thread(target=chat, args=(say("Hi"),))
    slow.start()
    time.sleep(0.6)
    engine._TEST_REFUSE[:] = [engine.StartRefused.NO_ROOM] * 1000   # (until the reply is through: the mock writes one at a time)
    t0, dt = time.time(), []

    def quick():
        while len(engine._TEST_REFUSE) > 996 and time.time() - t0 < 30:
            time.sleep(0.02)
        dt.extend([time.time() - t0, slow.is_alive()])
        os.environ.pop("QE_MOCK_STEP_MS", None)
        slow.join()
        del engine._TEST_REFUSE[:]
    q = threading.Thread(target=quick)
    q.start()
    r = chat(clip3)
    q.join(), slow.join()
    check("videos", "a start refused four times beside a reply while the tower works: a try every half second", r[1] == "Warsaw." and dt[0] < 2.7 and dt[1], (r, dt))
    del os.environ["QE_MOCK_SLICES"]
    gen.engine.lib.mock_tower_work(0)
    # a pass that nobody drives any more (its client has left): the scheduler looks once a second
    time.sleep(0.3)
    gen.tower_on, w = False, len(lines("W"))
    gen.engine.lib.mock_tower_work(5)
    time.sleep(2.6)
    check("videos", "work of the tower without a prompt or a hand-over: found within a second, done to its end", len(lines("W")) == w + 5, len(lines("W")) - w)
    time.sleep(1.0)   # (the slices end)
    engine._TEST_REFUSE[:] = [engine.StartRefused.NO_ROOM]
    r = chat(say("Hi"))
    check("videos", "an idle server without work for the tower: the refusal is final, as before", r[0] == 500, r)
    # --disk-cache, which this model has not: an idle server with a conversation still looks once a second (it waited 120 s for a save that never comes)
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_VIDEO", args=("--disk-cache", os.path.join(TMP, "disk")))
    chat(say("Hi"))
    time.sleep(0.5)
    w = len(lines("W"))
    gen.engine.lib.mock_tower_work(5)
    time.sleep(2.6)
    check("videos", "an idle server with --disk-cache looks at the tower and the cards' memory once a second", len(lines("W")) == w + 5, len(lines("W")) - w)
    # a model or a library without it
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", args=())
    r = chat(say(part(clip)))
    s = c.post("/v1/messages", json={"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": [{"type": "video", "source": {"type": "base64", "data": clip}}]}]})
    check("videos", "an engine without video: refused as before", r[0] == 400 and "video input is not supported (content part type 'video_url'); only text and images" in json.dumps(r[1]) and s.status_code == 400, (r, s.text))
    check("videos", "and not promised", "video" not in json.dumps(c.get("/v1/models").json()))
    # a server that has nothing to decode them with
    from features import video
    here = video.decoder
    video.decoder = lambda: ""
    try:
        c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_VIDEO", args=())
        r = chat(say(part(clip)))
        check("videos", "no decoder: HTTP 400 that says what the server needs", r[0] == 400 and "opencv-python-headless" in json.dumps(r[1]) and "image input" not in json.dumps(r[1]), r)
        check("videos", "and no video promised", "video" not in json.dumps(c.get("/v1/models").json()))
    finally:
        video.decoder = here


def images():
    import base64
    import gc
    import io
    import time
    import tracemalloc

    from PIL import Image

    from features import vision_glimmer

    def png(w, h, color, mode="RGB"):
        f = io.BytesIO()
        Image.new(mode, (w, h), color).save(f, "PNG")
        return base64.b64encode(f.getvalue()).decode()
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", args=("--max-image-pixels", str(100 * 784)))
    red, blue, big = png(56, 84, (200, 0, 0)), png(56, 84, (7, 0, 200)), png(1000, 1000, (9, 9, 9))
    say = lambda *parts: [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + p}} if len(p) > 60  # noqa: E731
                                                       else {"type": "text", "text": p} for p in parts]}]
    ids = lambda: [int(x) for x in lines("P")[-1][2:]]  # noqa: E731
    runs = lambda x: [len(r.split()) for r in "".join(" i" if t >= 1 << 30 else "," for t in x).split(",") if r]  # noqa: E731
    r = chat(say("What is this?", red, "And this?", blue))
    a = ids()
    check("images", "two images", r[1] == "Warsaw." and runs(a) == [6, 6] and a.count(200080) == a.count(200081) == 2 and 200092 not in a, (r, runs(a)))
    check("images", "handed over one by one", [x[1:] for x in lines("I")] == [["1", "pixels", "200"], ["1", "pixels", "7"], ["2", "cache", "-1"]], lines("I"))
    held = lambda: {x[0] for x in lines("I")} - {x[0] for x in lines("R")}  # noqa: E731
    t0 = time.time()
    while held() and time.time() - t0 < 5:
        time.sleep(.02)
    check("images", "an idle server lets go of the last request's images", not held(), (lines("I"), lines("R")))
    first = next(i for i, t in enumerate(a) if t >= 1 << 30)
    check("images", "stand between their marks", a[first - 1] == 200080 and a[first + 6] == 200081, a[first - 2:first + 8])
    r = chat(say("What is this?", red, "And this?", red))
    b = ids()
    reused = int(lines("P")[-1][1])
    check("images", "a known image is not sent again", r[1] == "Warsaw." and [x[1:3] for x in lines("I")[3:]] == [["2", "cache"]], lines("I"))
    n = len(lines("I"))
    r = chat(say("1", red, "2", blue, "3", red, "4", png(56, 84, (8, 8, 8))))
    check("images", "one new image: the known ones are not sent again", r[1] == "Warsaw." and [x[1:] for x in lines("I")[n:] if x[2] == "pixels"] == [["1", "pixels", "8"]]
          and lines("I")[-1][1:3] == ["4", "cache"] and runs(ids()) == [6] * 4, lines("I")[n:])
    check("images", "ids by content", b[:first + 7] == a[:first + 7] and first + 7 <= reused < len(a) and b[first:first + 6] == [t for t in b[first + 6:] if t >= 1 << 30], (first, reused))
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 100, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": big}}, {"type": "text", "text": "?"}]}]}).json()
    check("images", "Anthropic, and the limit", r["content"][-1]["text"] == "Warsaw." and runs(ids()) == [100], (r, runs(ids())))
    call = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
    r = chat(MSGS + [{"role": "assistant", "content": "", "tool_calls": [call]}, dict(say(png(30, 30, 0, "L"))[0], role="tool", tool_call_id="c1")], tools=TOOLS)
    check("images", "in a tool result", r[1] == "Warsaw." and runs(ids()) == [4], (r, runs(ids())))
    n = len(lines("P"))
    r = chat(say("x", base64.b64encode(b"no image at all " * 5).decode()))
    check("images", "a broken file is refused", r[0] == 400 and len(lines("P")) == n, r)
    # a url whose rows have left the engine is read again: it may show another picture by now
    import array
    import hashlib
    import http.server

    from features.vision_input import content_ids
    shows, sent, gone, submit = [30, 60, 84], [], set(), gen.vision.submit

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200), self.end_headers()
            self.wfile.write(base64.b64decode(png(56, shows[2], (shows[0], 1, 1))))

        def log_message(self, *a):
            pass
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=web.serve_forever, daemon=True).start()

    def engine(keys, pic=None):
        if pic is None and gone & set(keys):
            return -1
        if pic is not None:
            gone.discard(keys[0]), sent.append((keys[0], pic[0][0]))
        return submit(keys, pic)
    gen.vision.submit = engine
    u, dg = f"http://127.0.0.1:{web.server_port}/now.png", []
    for color, h in ((30, 84), (60, 84), (90, 112)):   # another colour, another size
        shows[0], shows[2] = color, h
        dg.append(hashlib.sha256(base64.b64decode(png(56, h, (color, 1, 1)))).digest())
        got = gen.vision.expand_sources(array.array("i", [200092]), [u])[0].tolist()
        check("images", f"a url read again, colour {color}, height {h}: its own ids and rows", got[1:-1] == list(content_ids(dg[-1], 2 * h // 28)) and sent[-1] == (dg[-1], color), (len(got), sent[-1][1], sent[-1][0] == dg[-1]))
        gone.add(dg[-1])
    check("images", "never another picture's rows under a key", all((k, x) in zip(dg, (30, 60, 90)) for k, x in sent), len(sent))
    gen.vision.submit = submit
    # the same request again, long enough to be kept (core/history.py): what the url shows now; a conversation keeps the picture it began with
    long = [{"role": "system", "content": "You watch a camera. " * 1000}, {"role": "user", "content": [{"type": "text", "text": "What is on the camera now?"}, {"type": "image_url", "image_url": {"url": u}}]}]
    of = lambda k: list(content_ids(hashlib.sha256(base64.b64decode(png(56, 84, (k, 1, 1)))).digest(), 6))  # noqa: E731
    got = []
    shows[2] = 84
    for k in (101, 102, 103):
        shows[0] = k
        r = chat(long)
        got.append([t for t in ids() if t >= 1 << 30] == of(k))
    check("images", "a url in an equal request: read every time", got == [True] * 3, got)
    shows[0] = 104
    r = chat(long + [{"role": "assistant", "content": r[1]}, {"role": "user", "content": "And now?"}])
    check("images", "in the next turn: the picture of the turn before", [t for t in ids() if t >= 1 << 30] == of(103), [t for t in ids() if t >= 1 << 30][:2])
    r = chat(long + [{"role": "assistant", "content": r[1]}, {"role": "user", "content": [{"type": "text", "text": "And now?"}, {"type": "image_url", "image_url": {"url": u}}]}])
    check("images", "the url named again behind the reply: the old one stays, the new one is read", [t for t in ids() if t >= 1 << 30] == of(103) + of(104), len(ids()))
    web.shutdown()
    known_images(serve, say, png)
    cut_in(serve, say, png)
    # a prompt that is too long does not reach the tower
    k = len(lines("I"))
    r = chat(say(*[png(1000, 1000, (9, 9, 200))] * 170))
    s = c.post("/v1/messages", json={"model": "x", "max_tokens": 100, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": big}}] * 170}]})
    check("images", "too long: refused before the tower gets an image", r[0] == 400 and r[1]["error"]["code"] == "context_length_exceeded" and "17" in r[1]["error"]["message"]
          and s.status_code == 400 and "too long" in s.text and len(lines("I")) == k, (r, s.text, lines("I")[k:]))
    # memory: one image at a time, none above the limit
    side = 3000
    files = [png(side, side, (i, 5, 5)) for i in range(5)]
    tracemalloc.start()
    r = chat(say(*files))
    peak = tracemalloc.get_traced_memory()[1] / (3 * side * side)
    tracemalloc.stop()
    check("images", "five large images: the pixels of one at a time", r[1] == "Warsaw." and peak < 3.5, (r, f"{peak:.1f} images"))
    files, most = [png(side, side, (i, 6, 6)) for i in range(6)], []
    room, submit = gen.vision.room, gen.vision.submit
    gen.vision.room = vision_glimmer.Room(2 * side * side)
    gen.vision.submit = lambda keys, pic=None: (pic and (most.append(gen.vision.room.now), time.sleep(.02)), submit(keys, pic))[1]
    th = [threading.Thread(target=gen.vision.expand, args=([200092], [base64.b64decode(f)])) for f in files]
    [t.start() for t in th], [t.join() for t in th]
    check("images", "six requests: two decode side by side, no more", len(most) == 6 and max(most) == 2 * side * side and gen.vision.room.now == 0, most)
    gen.vision.room, gen.vision.submit = room, submit
    k = len(lines("I"))
    t0 = time.time()
    r = chat(say("x", png(16000, 10000, 1, "1")))
    check("images", "160 million pixels in a small file: refused by the header", r[0] == 400 and "16000 x 10000" in json.dumps(r[1]) and len(lines("I")) == k, (r, time.time() - t0))
    r = chat(say("a <|patch|> <|image|> <image>", red))
    check("images", "a quoted placeholder is text", r[1] == "Warsaw." and runs(ids()) == [6], (r, runs(ids())))
    # the tower fails: 503 for the requests with images, the server goes on
    new = [png(56, 28, (i, 1, 1)) for i in range(6)]
    msg = lambda p: {"model": "x", "max_tokens": 100, "messages": [{"role": "user", "content": [  # noqa: E731
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": p}}]}]}
    r = chat(say("x", png(1, 28, 0)))
    check("images", "an unusable image is the client's fault", r[0] == 400 and "cannot use this image" in json.dumps(r[1]), r)
    for i, at in enumerate(("submit", "wait")):
        os.environ["QE_MOCK_TOWER_FAIL"] = at
        n = len(lines("P"))
        r, a = chat(say("x", new[2 * i])), c.post("/v1/messages", json=msg(new[2 * i + 1]))
        check("images", f"tower fails at {at}: 503", r[0] == 503 and r[1]["error"]["type"] == "server_error" and "image input" in r[1]["error"]["message"]
              and a.status_code == 503 and a.json()["error"]["type"] == "api_error" and len(lines("P")) == n, (r, a.status_code, a.text))
        check("images", f"tower fails at {at}: text goes on", chat(MSGS)[1] == "Warsaw.")
        s = c.get("/health")
        check("images", f"tower fails at {at}: /health says it", s.status_code == 200 and s.json()["vision"] == "broken" and "tower" in s.json()["error"], s.text)
        gen.vision.failed_at -= vision_glimmer.RETRY_S
        check("images", f"tower fails at {at}: images may come again after a while", c.get("/health").json()["vision"] == "ok")
    s = c.post("/v1/chat/completions", json={"model": "x", "stream": True, "messages": say("x", new[4])})
    check("images", "tower fails while streaming: an error event", '"code": 503' in s.text and s.text.rstrip().endswith("[DONE]"), s.text)
    del os.environ["QE_MOCK_TOWER_FAIL"]
    check("images", "and works again", chat(say("x", new[5]))[1] == "Warsaw.")
    check("images", "counted", gen.vision_stats()["unavailable"] == 5 and not gen.vision_stats()["broken"], gen.vision_stats())
    t0 = time.time()
    while held() and time.time() - t0 < 3:   # (the check of the reuse holds a request for half a second: Job.finish_start)
        gc.collect()
        time.sleep(.05)
    check("images", "every job is released", not held(), (held(), lines("I")[-3:], lines("R")[-3:]))
    s = c.get("/health").json()
    check("images", "health", s == {"status": "ok", "vision": "ok"} and "image" in json.dumps(c.get("/v1/models").json()), s)
    # two prompts in flight, the tower fails for one of them
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_MULTI", args=())

    def both(image, text):
        out = {}

        def ask(name, messages):
            try:
                out[name] = chat(messages)
            except Exception as ex:   # (HTTP 500: the test client raises what the route did not catch)
                out[name] = (500, repr(ex))
        a, b = (threading.Thread(target=ask, args=x) for x in (("image", image), ("text", text)))
        a.start()
        time.sleep(.3)   # (the image's prompt waits for its rows until the other one is in flight)
        b.start()
        a.join(30), b.join(30)
        return out
    os.environ["QE_MOCK_TOWER_FAIL"] = "late"
    text = [{"role": "user", "content": "a long prompt without an image " * 50}]
    r = both(say("x", red), text)
    check("images", "two prompts in flight: only the one with the image ends", gen.engine.can_prefill_multi() and r["image"][0] == 503 and r["text"][1:] == ("Warsaw.", [], "stop"), r)
    more = gen.engine.prefill_more

    def broken(budget, slot=None):   # an error of the engine itself, no matter which prompt
        if gen.engine.num_prefills() == 2:
            raise RuntimeError("lost the card")
        return more(budget, slot)
    gen.engine.prefill_more = broken
    r = both(say("x", blue), text)
    check("images", "any other error still ends all of them", all(r.get(k) == (500, "RuntimeError('lost the card')") for k in ("image", "text")), r)
    gen.engine.prefill_more = more
    del os.environ["QE_MOCK_TOWER_FAIL"]
    check("images", "and the server goes on", chat(say("x", red))[1] == "Warsaw." == chat(text)[1])
    os.environ["QE_MOCK_NO_TOWER"] = "1"
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_TOWER", args=())
    r = chat(say("What is this?", red))
    check("images", "no tower: a note in the prompt", gen.vision is None and r[1] == "Warsaw." and "image omitted" in gen.tok.decode(ids()), r)
    del os.environ["QE_MOCK_NO_TOWER"]


def known_images(serve, say, png):
    """[gl15-img-again] images of earlier turns that have left the engine: not decoded while their K/V is reused, decoded when the start finds that it is not"""
    import base64
    import gc
    import http.server
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_KNOWN", args=("--max-image-pixels", str(100 * 784)))
    forget, a, b, new = gen.engine.lib.mock_tower_forget, png(56, 84, (200, 0, 0)), png(56, 84, (7, 0, 200)), png(56, 84, (33, 0, 0))
    q = lambda *p: say(*p)[0]  # noqa: E731
    pixels = lambda k: [x[3] for x in lines("I")[k:] if x[2] == "pixels"]  # noqa: E731
    msgs = [{"role": "system", "content": "s"}, q("1", a, "2", b)]
    r, seen = chat(msgs), pixels(0)
    msgs += [{"role": "assistant", "content": r[1]}, {"role": "user", "content": "And now?"}]
    forget()
    k = len(lines("I"))
    r = chat(msgs)
    check("images", "gone from the engine, reused as K/V: not decoded", seen == ["200", "7"] and r[1] == "Warsaw." and pixels(k) == [] and not lines("D"), (r, lines("I")[k:], lines("D")))
    msgs += [{"role": "assistant", "content": r[1]}, q("one more", new)]
    k = len(lines("I"))
    r = chat(msgs)
    check("images", "a new one beside them: it alone is decoded", r[1] == "Warsaw." and pixels(k) == ["33"] and not lines("D"), (r, lines("I")[k:]))
    forget()
    k, n = len(lines("I")), len(lines("P"))
    r = chat([dict(msgs[0], content="another system message")] + msgs[1:])
    check("images", "nothing to reuse: the start says so, all are decoded, one start", r[1] == "Warsaw." and pixels(k) == ["200", "7", "33"] and len(lines("D")) == 1 and len(lines("P")) == n + 1, (r, lines("I")[k:], lines("D")))
    k = len(lines("I"))
    forget()
    os.environ["QE_MOCK_TOWER_FAIL"] = "submit"
    r = chat([dict(msgs[0], content="a third one")] + msgs[1:])
    del os.environ["QE_MOCK_TOWER_FAIL"]
    check("images", "the tower fails then: 503, and the server goes on", r[0] == 503 and "image input" in r[1]["error"]["message"] and chat(MSGS)[1] == "Warsaw." and len(lines("D")) == 2, r)
    forget()
    k, gen.vision.skips = len(lines("I")), False
    r = chat(msgs)
    check("images", "QE_GL_IMAGE_SKIP=0: decoded at every turn, as before", r[1] == "Warsaw." and pixels(k) == ["200", "7", "33"], (r, lines("I")[k:]))
    gen.vision.skips = True
    # urls: never left out, they may show something else by then. /N.png shows shows[N], 0: it is gone
    shows, fetched = [40, 41, 42, 43], []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            i = int(self.path[1:-4])
            fetched.append(i)
            self.send_response(200 if shows[i] else 404), self.end_headers()
            self.wfile.write(base64.b64decode(png(56, 84, (shows[i], 1, 1))) if shows[i] else b"")

        def log_message(self, *a):
            pass
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    url = lambda i: {"type": "image_url", "image_url": {"url": f"http://127.0.0.1:{web.server_port}/{i}.png"}}  # noqa: E731
    talk = lambda name, *parts: [{"role": "system", "content": name + " You watch. " * 1500}, {"role": "user", "content": [{"type": "text", "text": "?"}, *parts]}]  # noqa: E731
    more = lambda m, r: m + [{"role": "assistant", "content": r[1]}, {"role": "user", "content": "And now?"}]  # noqa: E731

    def turn(m):   # (the reply, the pixels that were sent, the urls that were fetched, starts that were refused)
        k, f, d = len(lines("I")), len(fetched), len(lines("D"))
        r = chat(m)
        return r, pixels(k), fetched[f:], len(lines("D")) - d
    m = talk("one", url(0))
    m = more(m, chat(m))
    forget()
    shows[0] = 50
    r, px, got, due = turn(m)
    check("images", "a url whose rows are gone shows something else: read and answered, though the K/V is there", r[1] == "Warsaw." and (px, got, due) == (["50"], [0], 0), (r, px, got, due))
    m = more(m, r)
    chat(MSGS), forget()
    shows[0] = 51
    r, px, got, due = turn(m)
    check("images", "K/V gone and the url changed: answered at the first try", r[1] == "Warsaw." and (px, got, due) == (["51"], [0], 0), (r, px, got, due))
    r = chat(talk("new", url(0)))
    forget()
    r, px, got, due = turn(talk("another", url(0)))
    check("images", "a new conversation names a known url: one fetch, no start refused", r[1] == "Warsaw." and (px, got, due) == (["51"], [0], 0), (r, px, got, due))
    m = talk("four", *[url(i) for i in range(4)])
    m = more(m, chat(m))
    chat(MSGS), forget()
    shows[:] = 60, 61, 62, 63
    r, px, got, due = turn(m)
    check("images", "K/V gone and four urls changed: answered at the first try, each fetched once", r[1] == "Warsaw." and (sorted(px), sorted(got), due) == (["60", "61", "62", "63"], [0, 1, 2, 3], 0), (r, px, got, due))
    # a picture sent as data beside a url: it alone is left out, and brought when the start asks for it
    m = talk("both", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + a}}, url(1))
    m = more(m, chat(m))
    forget()
    r, px, got, due = turn(m)
    check("images", "data beside a url, K/V there: only the url is read", r[1] == "Warsaw." and (px, got, due) == (["61"], [1], 0), (r, px, got, due))
    m = more(m, r)
    chat(MSGS), forget()
    r, px, got, due = turn(m)
    check("images", "data beside a url, K/V gone: both, one fetch", r[1] == "Warsaw." and (px, got, due) == (["61", "200"], [1], 1), (r, px, got, due))
    m = talk("dead", url(2))
    m = more(m, chat(m))
    chat(MSGS), forget()
    shows[2] = 0
    r, px, got, due = turn(m)
    check("images", "K/V gone and the url is dead: 400, and the server goes on", r[0] == 400 and "404" in json.dumps(r[1]) and px == [] and chat(MSGS)[1] == "Warsaw.", (r, px, got, due))
    web.shutdown()
    t0 = time.time()
    left = lambda: {x[0] for x in lines("I")} - {x[0] for x in lines("R")}  # noqa: E731
    while left() and time.time() - t0 < 5:
        gc.collect()
        time.sleep(.05)
    check("images", "every job is released, with absent images too", not left(), left())


def cut_in(serve, say, png):
    """[img-cutin] text behind an earlier image, sent while another conversation's prompt is read: it starts beside that one. When its K/V is gone at the start
    after all, its images are decoded and it waits for the long prompt, which goes on"""
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_MULTI", "-DMOCK_KNOWN", args=())
    e, go = gen.engine, threading.Event()
    more, begin, reading = e.prefill_more, e.start_begin, {}
    text = lambda slot: not any(j >= 1 << 30 for j in reading.get(slot, ()))  # noqa: E731

    def start(ids, *a, **k):
        s = begin(ids, *a, **k)
        reading[s] = list(ids)
        return s

    def slowly(budget, slot=None):   # the long prompt is not through before `go`
        if text(slot) and len(reading[slot]) > 2000 and not go.is_set():
            time.sleep(.002)
            return False
        return more(budget, slot)
    e.start_begin, e.prefill_more = start, slowly
    e.prefill_multi = lambda slots, budget, caps=None: None   # (one by one: the shared call is tested in tests/glimmer_store_unit.cpp)
    e.probe_cached = lambda ids: len(ids) - 1 if any(t >= 1 << 30 for t in ids) and not lines("D") else 0   # (the conversation with the image is cached, until a start says no)
    talk = [{"role": "system", "content": "s"}] + say("What is this?", png(56, 84, (200, 0, 0)))
    r = chat(talk)
    talk += [{"role": "assistant", "content": r[1]}, {"role": "user", "content": "And now?"}]
    long_ = [{"role": "user", "content": "a long prompt without an image " * 500}]

    def beside():   # (the turn's reply, whether it came before the long prompt was through, the long prompt's reply)
        out = {}
        ts = [threading.Thread(target=lambda k=k, m=m: out.update({k: chat(m)})) for k, m in (("long", long_), ("turn", talk))]
        go.clear()
        ts[0].start()
        t0 = time.time()
        while not e.num_prefills() and time.time() - t0 < 10:
            time.sleep(.005)
        ts[1].start()
        ts[1].join(3)
        first = "turn" in out
        go.set()
        [t.join(20) for t in ts]
        return out.get("turn"), first, out.get("long")
    r, first, other = beside()
    check("images", "text behind an old image beside a long prompt: answered first", first and r[1] == "Warsaw." == other[1] and not lines("D"), (r, first, other, lines("D")))
    chat(talk)
    gen.engine.lib.mock_tower_forget()
    k = len(lines("I"))
    chat(MSGS)   # the mock keeps one sequence: the conversation's K/V is gone
    r, first, other = beside()
    check("images", "its K/V is gone at the start: the image is decoded, it waits for the long prompt, both are answered", not first and r[3:] == ("stop",) == other[3:] and len(lines("D")) == 1   # (both write at once: the mock's one sequence mixes the texts)
          and [x[3] for x in lines("I")[k:] if x[2] == "pixels"] == ["200"] and e.num_prefills() == 0, (r, first, other, lines("D"), lines("I")[k:]))
    # the switch by the real profile (the scheduler reads it when it starts)
    from core.scheduler import Admission
    check("images", "--cutin-images 0, unset, 1", [(setattr(gen.args, "cutin_images", v), getattr(Admission(gen), "cutin_images", None))[1] for v in (0, None, 1)] == [False, True, True])


def bare():
    """without torch, as in the standard Docker image and the Windows package: images work; without Pillow too: text works. In a process of its own: here
    the modules are loaded already"""
    import base64
    import io

    from PIL import Image
    f = io.BytesIO()
    Image.new("RGB", (56, 84), (200, 0, 0)).save(f, "PNG")
    code = """import sys
sys.path[:0] = [{tests!r}]
class No:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {gone!r}:
            raise ImportError("no " + name + " here")
sys.meta_path.insert(0, No())
sys.argv = ["t", "none"]
import test_glimmer_server as t
c, gen, lines, chat = t.serve([t.ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", args=())
png = {png!r}
r = chat([dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64," + png)), dict(type="text", text="?")])])
print("RESULT", gen.vision is not None, r[1], chat(t.MSGS)[1], flush=True)
"""
    for gone, want, what in ((("torch",), "RESULT True Warsaw. Warsaw.", "no torch: images and text"), (("torch", "PIL"), "RESULT False Warsaw. Warsaw.", "no Pillow either: text, an image becomes a note")):
        r = subprocess.run([sys.executable, "-c", code.format(tests=HERE, gone=gone, png=base64.b64encode(f.getvalue()).decode())], capture_output=True, text=True)
        check("bare", what, want in r.stdout, r.stdout[-600:] + r.stderr[-1500:])


def multi():
    """several prompts in one engine call: one that fails ends alone, with the engine's reason"""
    c, gen, lines, chat = serve([ANSWER], "-DMOCK_GRAMMAR", "-DMOCK_BAN", "-DMOCK_CUT", "-DMOCK_TOWER", "-DMOCK_MULTI", args=())
    bad = enc(" zebra")[0]
    say = lambda s: [{"role": "user", "content": s * 20}]  # noqa: E731

    def both(*prompts):
        out = {}

        def ask(i, m):
            try:
                out[i] = chat(m)
            except Exception as ex:   # (the test client raises what the route did not catch)
                out[i] = (500, repr(ex))
        ts = [threading.Thread(target=ask, args=x) for x in enumerate(prompts)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        return [out.get(i) for i in range(len(prompts))]

    def failed(r, status, *words):
        return r[0] == status and all(w in json.dumps(r[1]) for w in words)
    fine = ("Short.", "Warsaw.", [], "stop")
    n = len(lines("M"))
    os.environ["QE_MOCK_PF_FAIL"] = f"-1:{bad}:2"
    for order in ((0, 1), (1, 0)):
        r = both(*[(say("a fine prompt "), say("a zebra "))[i] for i in order])
        good, wrong = r[order.index(0)], r[order.index(1)]
        check("multi", f"one of two prompts fails, order {order}: the other is answered", good == fine and failed(wrong, 500, "the reason of slot"), r)
    check("multi", "both were in one engine call", lines("M")[n:] == [["1"], ["1"]], lines("M"))
    r = both(say("a zebra "), say("one more zebra "))
    check("multi", "both fail in a call that computes nothing: each with its own reason", all(failed(x, 500, "the reason of slot") for x in r)
          and {json.dumps(x[1])[json.dumps(x[1]).index("slot "):][:6] for x in r} == {"slot 0", "slot 1"}, r)
    os.environ["QE_MOCK_PF_FAIL"] = f"-3:{bad}:2"
    r = both(say("a zebra "), say("a fine prompt "))
    check("multi", "a failed tower, reported in the shared call: 503", failed(r[0], 503, "vision tower") and r[1] == fine and c.get("/health").json()["status"] == "degraded", r)
    tower, gen.vision = gen.vision, None
    r = both(say("a zebra "), say("a fine prompt "))
    os.environ["QE_MOCK_PF_FAIL"] = f"-3:{bad}:1"
    r.append(chat(say("a zebra ")))
    gen.vision = tower
    check("multi", "the same code with --vision 0: the requests still end", None not in r and failed(r[0], 503) and r[1] == fine and failed(r[2], 503), r)
    os.environ["QE_MOCK_PF_FAIL"] = f"-1:{bad}:1"
    r = chat(say("a zebra "))
    check("multi", "a prompt that fails alone: the engine's reason too", failed(r, 500, "the reason of slot"), r)
    del os.environ["QE_MOCK_PF_FAIL"]
    r = both(say("a zebra "), say("a fine prompt ")) + [chat(say("a zebra "))]   # (at once, the mock's one sequence mixes the two replies)
    check("multi", "no slot is lost", all(x[3:] == ("stop",) for x in r) and r[2] == fine and gen.engine.num_prefills() == 0, r)


def main():
    if not os.path.exists(os.path.join(MODEL, "tokenizer.json")):
        print(f"SKIP: no tokenizer.json in {MODEL}")
        return
    for g in GROUPS:
        globals()[g]()
    for k, (ok, n) in tally.items():
        print(f"{k}: {ok} of {n}")
    bad = sum(n - ok for ok, n in tally.values())
    print("PASS" if not bad and tally else f"FAIL: {bad} checks")
    sys.stdout.flush()
    os._exit(1 if bad or not tally else 0)


if __name__ == "__main__":
    main()
