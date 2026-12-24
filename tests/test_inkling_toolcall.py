"""[rel160] CPU test of Inkling tool-call text: a call whose JSON body does not parse (seen in the 1.6.0 8-pack, cli
pack: a doubled quote after "name") is dropped, and the text that reaches the client has no control tokens; a good call parses.
No GPU, no tokenizer; well under a second.

  python3 tests/test_inkling_toolcall.py
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import inkling  # noqa: E402
from content_markers import mark  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + (f": {info}" if info and not ok else ""))
    fails += 0 if ok else 1


CALL, END = mark("<|content_invoke_tool_json|>"), mark("<|end_message|>")
bad = CALL + '{"name"""bash","args":{"command":"cat /workspace/install.sh"}}' + END
good = CALL + '{"name": "bash", "args": {"command": "ls"}}' + END
check("broken body: no call", inkling.parse_calls(bad) == [])
t = inkling.plain(bad)
check("broken body: no control tokens in the text", "<|" not in t and "content_invoke" not in t, repr(t))
check("broken body: the body text kept", '"bash"' in t and "install.sh" in t, repr(t))
check("good body parses", inkling.parse_calls(good) == [{"name": "bash", "arguments": {"command": "ls"}}])
# through app.tool_calls_or_text with the inkling tool format
sys.argv = ["app"]
import app  # noqa: E402
app.TOOL_FORMAT = "inkling"
p = types.SimpleNamespace(tool_text=bad)
calls, text = app.tool_calls_or_text(p, None, None, False)
check("app: broken call -> text without control tokens", calls == [] and "<|" not in text and "install.sh" in text, repr(text))
p = types.SimpleNamespace(tool_text=good)
calls, text = app.tool_calls_or_text(p, None, None, False)
check("app: good call", len(calls) == 1 and text == "", repr((calls, text)))
# the tool's name in every tool result, filled in once: the same text as the template finds by going through all messages for each
asks = lambda i, n: {"role": "assistant", "content": "", "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}]}  # noqa: E731
tool = lambda i, t, **k: dict({"role": "tool", "tool_call_id": i, "content": t}, **k)  # noqa: E731
odd = [{"role": "user", "content": "x"}, asks("a", "ls"), tool("a", "1"), asks("b", "write"), tool("b", "2"), tool("gone", "3"), asks("a", "write"), tool("a", "4"), tool("b", "5", name="own"),
       {"role": "tool", "content": "6"}]
ready = inkling.prepare(odd)
check("names of tool results", [m.get("name") for m in ready if m["role"] == "tool"] == ["lswrite", "write", None, "lswrite", "own", None], ready)
MODEL = os.environ.get("QE_INKLING_MODEL", os.path.join(HERE, "..", "models", "Inkling-2-Mini"))
if os.path.exists(os.path.join(MODEL, "chat_template.jinja")):
    import time
    from formats.template import Template  # noqa: E402
    tmpl = Template(os.path.join(MODEL, "chat_template.jinja"))
    bare = lambda ms, src: [{k: v for k, v in m.items() if k != "name" or o.get("name")} for m, o in zip(ms, src)]  # noqa: E731
    check("the same text as with the template's own search", tmpl.render(ready, None) == tmpl.render(bare(ready, odd), None))
    long = [{"role": "user", "content": "x"}] + [m for i in range(200) for m in (asks(f"c{i}", "ls"), tool(f"c{i}", "y"))]
    ready, t = inkling.prepare(long), []
    for ms in (bare(ready, long), ready):
        t0 = time.perf_counter()
        t.append((tmpl.render(ms, None), time.perf_counter() - t0))
    check("401 messages: the same text", t[0][0] == t[1][0])
    print(f"     401 messages: {t[0][1] * 1e3:.1f} ms with the template's search, {t[1][1] * 1e3:.1f} ms with the names")
    # the prompt is tokenized in pieces that are kept: the same ids as in one go, and the next turn of an agent (one user message, then
    # calls and results only) tokenizes its new messages, not the conversation again (175 ms at 200K tokens)
    import collections
    import threading
    from core.generator import Generator
    from model_profile import FAMILIES, Profile
    tok = Profile(MODEL).tokenizer(None)[0]
    done = [0]

    class Counting:
        def encode(self, s, **k):
            done[0] += len(s)
            return tok.encode(s, **k)
    g = types.SimpleNamespace(seg_lock=threading.Lock(), seg_mark=FAMILIES["inkling"]["seg_mark"], seg_cut=None, seg_cache=collections.OrderedDict(), seg_bytes=0,
                              gen_turns={}, tok=Counting(), marks=None, kept_prompts=[])
    same, most = True, 0
    for n in range(341, 402, 2):
        text = tmpl.render(ready[:n], None)
        done[0] = 0
        same &= list(Generator.encode(g, text)) == tok.encode(text, add_special_tokens=False).ids
        most = max(most, done[0]) if n > 341 else 0
    check("31 turns of an agent: the ids of the whole text", same)
    check("a turn tokenizes its own messages only", most < 1000, f"{most} of {len(text)} characters")
else:
    print(f"skip the template's text: no {MODEL}/chat_template.jinja")
print(f"{fails} failed")
sys.exit(1 if fails else 0)
