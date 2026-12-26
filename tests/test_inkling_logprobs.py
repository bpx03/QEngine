"""CPU test of Inkling logprobs: an engine library with qe_logits_capture / qe_logits_read and no grammar tier serves them, and
the entries cover exactly the tokens of `content` (not the reasoning, a header or a tool call). No GPU, no model.

  python3 tests/test_inkling_logprobs.py
"""
import os
import sys
import types
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import numpy as np  # noqa: E402
import engine  # noqa: E402
from content_markers import mark, unmark  # noqa: E402
from core.job import Job  # noqa: E402
from formats import inkling  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + (f": {info}" if info and not ok else ""))
    fails += 0 if ok else 1


def caps(*more):
    lib = mock.Mock()
    lib.qe_max_context.return_value, lib.qe_num_slots.return_value = 1024, 1
    e = engine.Engine.__new__(engine.Engine)
    e.lib, e.lib_path = lib, "mock"
    with mock.patch.object(engine, "bind", lambda _: set(engine.REQUIRED) | {"qe_vocab"} | set(more)):
        e._init("m", "0", 1024, "", 8)
    return e.has("logprobs"), e.has("grammar")


LP, MASKS = ("qe_logits_capture", "qe_logits_read"), ("qe_mask_buffer", "qe_spec_io", "qe_constrain", "qe_constrained")
check("no read-back: no logprobs", caps() == (False, False), caps())
check("read-back without masks: logprobs", caps(*LP) == (True, False), caps(*LP))
check("half of the pair: no logprobs", caps(LP[0]) == (False, False))
check("masks without read-back: no logprobs", caps(*MASKS) == (False, True))
check("both tiers", caps(*LP, *MASKS) == (True, True))

WORDS = list(inkling.TAGS) + ["Hm", ".", "The", " answer", "\n", "bash", '{"name": "bash", "args": {}}', " 4"]
ID = {w: i for i, w in enumerate(WORDS)}
tok = types.SimpleNamespace(token_to_id=ID.get, id_to_token=lambda i: WORDS[i], decode=lambda ids, **k: "".join(WORDS[i] for i in ids))
T = {k: f"<|{k}|>" for k in ("message_model", "content_thinking", "content_text", "content_invoke_tool_json", "end_message",
                             "content_model_end_sampling")}
M, TH, TX, CALL, END, EOS = T.values()
job = Job.__new__(Job)
default = types.SimpleNamespace(start=None, end=None)
ti = inkling.InklingFormat.think_ids(inkling.InklingFormat.__new__(inkling.InklingFormat), tok, default)
check("the server's think ids stay the same object", ti is default)
x = np.zeros(len(WORDS), np.float32)
job.gen = types.SimpleNamespace(tok=tok, think_ids=ti, engine=types.SimpleNamespace(logits_row=lambda slot, row: x))
job.ids, job.slot, job.lp, job.lp_row, job.lpb = [], 0, 1, 0, False
reply = [M, TH, "Hm", ".", END, M, TX, "\n", "The", " answer", TX, " 4", END, M, "bash", CALL, '{"name": "bash", "args": {}}', END,
         M, TX, ".", END, EOS]
got = [e["token"] for w in reply for e in [job.lp_token(ID[w])] if e is not None]
p, text = inkling.InklingParser(), ""
for w in reply:
    text += "".join(t for k, t in p.feed(mark(w) if w in inkling.TAGS else w) if k == "content")
check("entries join to the content", "".join(got) == unmark(text) == "\nThe answer<|content_text|> 4.", (got, text))
x[ID["The"]] = 3.0
job.lp_hs = None
for w in (M, TX):
    job.lp_token(ID[w])
e = job.lp_token(ID["The"])
want = 3.0 - np.log(np.exp(3.0) + len(WORDS) - 1)
check("log-softmax of the row", abs(e["logprob"] - want) < 1e-6 and e["top_logprobs"][0]["token"] == "The", e)
print("FAILED" if fails else "ALL PASS")
sys.exit(1 if fails else 0)
