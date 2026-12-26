#!/usr/bin/env python3
"""DeepSeek's chat format with images: server/dsv4_chat.py against the vendor's chat_template.jinja (argument 1; without it: against the texts below). No model, no GPU."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import dsv4_chat as C  # noqa: E402

img, txt = {"type": "image"}, lambda s: {"type": "text", "text": s}
U = lambda *p: {"role": "user", "content": list(p)}   # noqa: E731
call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "shot", "arguments": {}}}]}
P, I = "<｜begin▁of▁sentence｜>", "<｜deepseek_image｜>"
cases = [("a picture behind the text", [U(txt("What is this?"), img)], P + "<｜User｜>What is this?\n\n" + I + "<｜Assistant｜></think>"),
         ("two pictures and texts, in order", [U(txt("First:"), img, txt("Second:"), img)], P + f"<｜User｜>First:\n\n{I}\n\nSecond:\n\n{I}<｜Assistant｜></think>"),
         ("a picture alone, then a second turn", [U(img), {"role": "assistant", "content": "A cat."}, U(txt("Its colour?"))], P + f"<｜User｜>{I}<｜Assistant｜></think>A cat.<｜end▁of▁sentence｜><｜User｜>Its colour?<｜Assistant｜></think>"),
         ("a picture in a tool's result", [U(txt("Take a screenshot.")), call, {"role": "tool", "tool_call_id": "1", "content": [txt("done"), img]}], None)]
bad = 0
tmpl = None
if len(sys.argv) > 1:
    import jinja2

    def fail(m):
        raise ValueError(m)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda v, **k: C._json(v)
    tmpl = env.from_string(open(sys.argv[1]).read())
for name, ms, want in cases:
    got = C.encode(ms, thinking=False)
    ref = tmpl.render(messages=ms, add_generation_prompt=True, thinking=False, enable_thinking=False, bos_token=P, eos_token="<｜end▁of▁sentence｜>") if tmpl else want
    ok = got.count(I) == sum(p.get("type") == "image" for m in ms for p in (m["content"] if isinstance(m["content"], list) else [])) and (ref is None or got == ref)
    bad += not ok
    print("ok    " if ok else "FAILED", name, "" if ok else f"\n  ours   {got!r}\n  vendor {ref!r}")
print("FAILED" if bad else "all passed")
sys.exit(bad != 0)
