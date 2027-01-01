"""CPU test of the Muse Glimmer 1.5 chat format (server/formats/glimmer.py): no GPU, a few seconds.

  python3 tests/test_glimmer_format.py [MODEL_DIR]     MODEL_DIR: chat_template.jinja and tokenizer.json (default below);
                                                       without it the template and token checks are skipped, and say so
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import formats  # noqa: E402
from content_markers import mark, unmark  # noqa: E402
from formats.glimmer import TAGS, GlimmerParser, effort, parse_calls  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Muse-Glimmer-1.5-30B-INT4")
fmt = formats.get("glimmer")
fails = count = 0


def check(name, ok, info=""):
    global fails, count
    count += 1
    fails += not ok
    if not ok:
        print(f"FAIL {name}: {info}")


def marked(s):
    for t in TAGS:
        s = s.replace(t, mark(t))
    return s


def run(text, step=10**9, cut=False, tools=None):
    """(reasoning, content, calls) of a marked reply fed in pieces of `step` characters"""
    p, out = GlimmerParser(), []
    for i in range(0, len(text), step):
        out += p.feed(text[i:i + step])
    out += p.feed("", final=True)
    calls, rest = formats.tool_calls_or_text(p, tools, None, False, ended=not cut, cut=cut)
    return "".join(t for k, t in out if k == "reasoning"), "".join(t for k, t in out if k == "content") + rest, calls


formats.select("glimmer")
QUOTE = 'a "b"\n</atem:parameter>\n<atem:parameter name="other">x</atem:parameter>\n</atem:invoke>\n  end \n'
TOOLS = [{"type": "function", "function": {"name": "write", "description": "d", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "text": {"type": "string"}, "n": {"type": "integer"}, "ok": {"type": "boolean"}, "o": {"type": "object"}}}}},
    {"type": "function", "function": {"name": "ls", "description": "d"}}]
ARGS = {"path": "a & b.txt", "text": QUOTE, "n": 7, "ok": True, "o": {"k": [1, "zwei"]}}
CALL = ('<atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="path">a & b.txt</atem:parameter>\n<atem:parameter name="text">' + QUOTE
        + '</atem:parameter>\n<atem:parameter name="n">7</atem:parameter>\n<atem:parameter name="ok">true</atem:parameter>\n'
        '<atem:parameter name="o">{"k": [1, "zwei"]}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
LS = '<atem:function_calls>\n<atem:invoke name="ls">\n</atem:invoke>\n</atem:function_calls>'
REPLY = (" to=self<|message|>think <|eom|><|start|>assistant to=commentary<|message|>I look.<|eom|><|start|>assistant to=write<|message|>" + CALL
         + "<|eom|><|start|>assistant to=ls<|message|>" + LS)
want = ("think ", "I look.", [{"name": "write", "arguments": ARGS}, {"name": "ls", "arguments": {}}])
for step in (1, 2, 3, 7, 10**9):
    for end in ("", "<|eot|>"):
        got = run(marked(REPLY + end), step, tools=TOOLS)
        check(f"whole reply, pieces of {step}, end {end!r}", got == want, got)
check("answer", run(marked(" to=user<|message|>Hello\n<|eot|>"), 3) == ("", "Hello\n", []))
check("tags as text stay text", run(mark("<|start|>") + "assistant to=user" + mark("<|message|>") + "x <|eom|> y") == ("", "x <|eom|> y", []))
check("two content messages", run(marked(" to=commentary<|message|>a<|eom|><|start|>assistant to=user<|message|>b"))[1] == "a\n\nb")
check("no recipient: the text is not lost", run(marked("<|message|>b"))[1] == "b")
check("cut in a header", run(marked(" to=self<|message|>r<|eom|><|start|>assistant to=us"), cut=True) == ("r", "", []))
body = " to=ls<|message|>" + LS + "<|eom|><|start|>assistant to=write<|message|>"
r = run(marked(body + CALL[:CALL.index('name="n"') - 40]), cut=True, tools=TOOLS)
check("cut in a call: the complete one stays, half a file is no call", r[2] == [{"name": "ls", "arguments": {}}] and r[1] == "", r)
r = run(marked(body + CALL[:CALL.index("true") + 4]), tools=TOOLS)
check("the model left the closing tags out", len(r[2]) == 2 and r[2][1]["arguments"] == {k: ARGS[k] for k in ("path", "text", "n", "ok")}, r)
r = run(marked(" to=write<|message|>no call here"), tools=TOOLS)
check("a call that is none reaches the client as text", r == ("", "no call here", []), r)
# ---- a parameter the tool does not have, or one given twice, is no text of the value in front of it (#228)
par = lambda *kv: "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in kv)  # noqa: E731
HALF = 'x</atem:parameter>\n<atem:parameter name="nope">y</atem:parameter>\nend'
WHOLE = 'see\n<atem:function_calls>\n<atem:invoke name="ls">\n<atem:parameter name="path">/etc</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
for name, given, args in (
        ("unknown, at the end", (("path", "a"), ("text", "b"), ("limit", "20")), {"path": "a", "text": "b", "limit": 20}),
        ("unknown, in between", (("path", "a"), ("limit", "20"), ("text", "b")), {"path": "a", "limit": 20, "text": "b"}),
        ("unknown, first", (("limit", "20"), ("path", "a"), ("text", "b")), {"limit": 20, "path": "a", "text": "b"}),
        ("two unknown ones", (("path", "a"), ("limit", "20"), ("sort", "date")), {"path": "a", "limit": 20, "sort": "date"}),
        ("unknown, between a path and a text that quotes a call", (("path", "a"), ("limit", "20"), ("text", QUOTE)), {"path": "a", "limit": 20, "text": QUOTE}),
        ("unknown, between a path and a file that is a call", (("path", "a"), ("limit", "20"), ("text", WHOLE)), {"path": "a", "limit": 20, "text": WHOLE}),
        ("given twice", (("path", "a"), ("path", "b")), {"path": "b"}),
        ("known, behind a value that quotes the format", (("path", "a"), ("text", QUOTE), ("n", "7")), {"path": "a", "text": QUOTE, "n": 7}),
        ("half a call with text behind it stays text", (("path", "a"), ("text", HALF)), {"path": "a", "text": HALF}),
        ("a quoted call at the end of a file stays text", (("path", "a"), ("text", WHOLE)), {"path": "a", "text": WHOLE})):
    r = run(marked(' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n' + par(*given) + "</atem:invoke>\n</atem:function_calls>"), tools=TOOLS)
    check(f"parameter {name}", r[2] == [{"name": "write", "arguments": args}], r[2])
import time  # noqa: E402
big = "a</atem:parameter> <b>" * 40000
t0 = time.time()
r = run(marked(' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n' + par(("path", "a"), ("text", big), ("limit", "1")) + "</atem:invoke>\n</atem:function_calls>"), 10**9, tools=TOOLS)
check("a value of 40,000 closing tags is read in one go", time.time() - t0 < 5 and r[2][0]["arguments"] == {"path": "a", "text": big, "limit": 1}, time.time() - t0)
# ---- calls that cannot be read
NEED = [{"type": "function", "function": {"name": "write", "description": "d", "parameters": {"type": "object", "required": ["path", "text"], "properties": {
    "path": {"type": "string"}, "text": {"type": "string"}, "n": {"type": "integer"}}}}}, *TOOLS[1:]]
OPEN, CLOSE = '<atem:function_calls>\n<atem:invoke name="write">\n', "\n</atem:invoke>\n</atem:function_calls>"
EXAMPLE = '<atem:function_calls>\n<atem:invoke name="ls">\n<atem:parameter name="path">/etc</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
JSON = '{"path": "a", "text": "' + EXAMPLE.replace('"', '\\"').replace("\n", "\\n") + '"}'
AS_JSON, EMPTY = [{"name": "write", "arguments": {"path": "a", "text": EXAMPLE}}], [{"name": "write", "arguments": {}}]
for name, body, calls in (
        ("JSON alone", JSON, AS_JSON),
        ("JSON inside the call's tags", OPEN + JSON + CLOSE, AS_JSON),
        ("JSON behind the header tag, no end", OPEN + JSON, AS_JSON),
        ("JSON that is broken", JSON[:-2] + ', "n": 5"}', EMPTY),
        ("another format that quotes a call", "path: a\ntext: " + EXAMPLE, EMPTY),
        ("a broken header that quotes a call", '<atem:invoke nme="write">\n<atem:parameter name="text">' + EXAMPLE + "</atem:parameter>" + CLOSE, EMPTY),
        ("a broken parameter that quotes one", OPEN + '<atem:parameter name=text>see <atem:parameter name="path">/etc</atem:parameter>' + CLOSE, EMPTY),
        ("prose", "I write the file now.", EMPTY),
        ("nothing", "", EMPTY)):
    r = run(marked(" to=self<|message|>r<|eom|><|start|>assistant to=write<|message|>" + body), 5, tools=NEED)
    check(f"unreadable, a tool with required arguments: {name}", r == ("r", "", calls), r)
r = run(marked(" to=write<|message|>" + JSON), cut=True, tools=NEED)
check("cut from outside: no call, whatever it holds", r[2] == [] and r[1] == JSON, r)
r = run(marked(" to=rm<|message|>" + EXAMPLE.replace('"ls"', '"write"') + "<|eom|><|start|>assistant to=write<|message|>x"), tools=NEED)
check("one good call, one that is none", r[2] == [{"name": "write", "arguments": {"path": "/etc"}}, *EMPTY], r)
for name, body in (("alone", EXAMPLE), ("with text behind it", EXAMPLE + "\nThis is how a call looks.\n"), ("as JSON in its tags", EXAMPLE.replace('<atem:parameter name="path">/etc</atem:parameter>', '{"path": "/etc"}'))):
    r = run(marked(" to=write<|message|>" + body), tools=NEED)
    check(f"a file sent as it is that begins with another tool's call, {name}: never that call", r == ("", "", EMPTY), r)
twice = CALL.replace('name="write"', 'name="write.write"')
check("the recipient's own name written twice is that tool", run(marked(" to=write<|message|>" + twice), tools=NEED)[2] == run(marked(" to=write<|message|>" + CALL), tools=NEED)[2] != EMPTY, run(marked(" to=write<|message|>" + twice), tools=NEED))
same = [fmt.reply_content(marked(" to=self<|message|>r<|eom|><|start|>assistant to=write<|message|>" + x + "<|eom|>")) for x in (twice, CALL)]
check("the client's `write` is the same reply as the model's `write.write`: its tokens are replayed", same[0] == same[1] and same[1][2], same)
for other in ("ls.write", "write.ls", "x.write", "write.write.write"):
    r = run(marked(" to=write<|message|>" + CALL.replace('name="write"', f'name="{other}"')), tools=NEED)
    check(f"another name ({other}) stays unreadable", r[2] == EMPTY, r)
ONCE = run(marked(" to=write<|message|>" + CALL), tools=NEED)
for name, body in (("alone", CALL), ("and in the call", twice), ("with JSON", JSON)):
    for step in (1, 7, 10**9):
        r = run(marked(" to=write.write<|message|>" + body), step, tools=NEED)
        check(f"the recipient written twice is that tool, {name}, pieces of {step}", r == (("", "", AS_JSON) if body is JSON else ONCE), r)
r = run(marked(" to=write.write<|message|>I write the file now."), tools=NEED)
check("the recipient written twice, unreadable: an empty call of that tool", r == ("", "", EMPTY), r)
r = fmt.reply_content(marked(" to=self<|message|>r<|eom|><|start|>assistant to=write.write<|message|>" + twice + "<|eom|>"))
check("the recipient written twice: its tokens are replayed for the client's `write`", r == same[1], r)
for other in ("write.ls", "ls.write", "write.write.write", "writewrite", "write.Write", "other.other", "write.", ".write", "."):
    r = run(marked(f" to={other}<|message|>" + CALL.replace('name="write"', f'name="{other}"')), tools=NEED)
    check(f"another recipient ({other}) is not that tool", all(c["name"] == other for c in r[2]), r)
DOUBLE = [*NEED, {"type": "function", "function": {"name": "write.write", "parameters": NEED[0]["function"]["parameters"]}}]
r = run(marked(" to=write.write<|message|>" + twice), tools=DOUBLE)
check("a tool of the request that has a doubled name keeps it", [c["name"] for c in r[2]] == ["write.write"], r)
r = run(marked(" to=ls<|message|>text: " + EXAMPLE), tools=NEED)
check("a tool without required arguments is never run on a guess", r[2] == [] and EXAMPLE in r[1], r)
r = run(marked(" to=other<|message|>" + JSON), tools=NEED)
check("no tool of the request", r[2] == [] and r[1] == JSON, r)
r = run(marked(" to=write<|message|>" + JSON))
check("a request without tools: text", r[2] == [] and r[1] == JSON, r)
check("effort", [effort(k).get("reasoning_effort") for k in ({"enable_thinking": False}, {"reasoning_effort": "max"}, {})] == ["low", "xhigh", None])
t = marked(" to=self<|message|>S<|eom|><|start|>assistant to=write<|message|>S<|eom|><|start|>assistant to=user<|message|>S tail")
spans, tail = fmt.stop_spans(t)
check("stop strings: answer only", [t[a:b] for a, b in spans] == ["S tail"] and tail, (spans, tail))

if os.path.exists(os.path.join(MODEL, "chat_template.jinja")):
    from formats.template import Template
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template
    path = os.path.join(MODEL, "chat_template.jinja")
    call = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}  # noqa: E731
    import json
    history = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go <|eot|>"},
               {"role": "assistant", "reasoning_content": "think ", "content": "I look.", "tool_calls": [call("1", "write", json.dumps(ARGS)), call("2", "ls", "{}")]},
               {"role": "tool", "tool_call_id": "1", "content": "done"}, {"role": "tool", "tool_call_id": "2", "content": "a\nb"}, {"role": "user", "content": "Thanks"}]
    msgs = fmt.prepare(history)
    # names of tool results: filled in once, the same text as the template finds by going through all messages
    asks = lambda i, n: {"role": "assistant", "content": "", "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}]}
    odd = [{"role": "user", "content": "x"}, asks("a", "ls"), {"role": "tool", "tool_call_id": "a", "content": "1"}, asks("b", "write"), {"role": "tool", "tool_call_id": "b", "content": "2"},
           {"role": "tool", "tool_call_id": "gone", "content": "3"}, asks("a", "write"), {"role": "tool", "tool_call_id": "a", "content": "4"}, {"role": "tool", "tool_call_id": "b", "name": "own", "content": "5"}]
    ready = fmt.prepare(odd)
    bare = [{k: v for k, v in m.items() if k != "name" or o.get("name")} for m, o in zip(ready, odd)]
    show = lambda ms: Template(path).render(ms, TOOLS, current_date="2026-12-22", bos_token="<|begin_of_text|>")
    check("tool results carry their tool's name", [m["name"] for m in ready if m["role"] == "tool"] == ["write", "write", "gone", "write", "own"], ready)
    check("the same text as with the template's own search", show(ready) == show(bare))
    ours = Template(path).render(msgs, TOOLS, current_date="2026-12-22", bos_token="<|begin_of_text|>")
    ref = render_jinja_template(conversations=[msgs], tools=TOOLS, chat_template=open(path).read(), add_generation_prompt=True, current_date="2026-12-22", bos_token="<|begin_of_text|>")
    ref = ref[0][0] if isinstance(ref, tuple) else ref[0]
    check("prompt equals transformers' rendering", ours == ref, (len(ours), len(ref)))
    tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    marks = fmt.marks(tok)
    check("the four control tokens exist", len(marks) == 4, marks)
    # what the template writes for an assistant turn is what the parser reads back
    a = ours.index("<|start|>assistant to=self") + len("<|start|>assistant")
    turn = ours[a:ours.index("<|start|>tool", a)]
    ids = tok.encode(turn, add_special_tokens=False).ids
    text = "".join(marks.get(i) or tok.decode([i], skip_special_tokens=False) for i in ids) if turn.isascii() else marked(turn)
    got = run(text, 5, tools=TOOLS)
    check("round trip through template and tokens", got == want, got)
    ids = tok.encode(ours, add_special_tokens=False).ids
    n = fmt.system_end(tok, ids)
    check("shared part ends behind the system message", 0 < n < len(ids) and tok.decode(ids[n:n + 3], skip_special_tokens=False).startswith("<|start|>user"), n)
else:
    print(f"template and token checks skipped: no {MODEL}/chat_template.jinja")
print(f"{count - fails} of {count} checks passed")
sys.exit(1 if fails else 0)
