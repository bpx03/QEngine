"""CPU test of the `timings` object (llama.cpp's) on a reply ([timings-all]): every profile's reply carries it — the
non-streamed reply and the last stream chunk (the one with `usage`) of /v1/chat/completions, the reply and the
message_delta event of /v1/messages — with the counts of `usage` (prompt_n = the prompt tokens minus the cached ones,
predicted_n = the completion tokens) and rates that follow from them. With QE_TIMINGS=0 it is left out (until 2.1 only
DSV4 replied with one; that path is unchanged: the switch only adds). On the mock engine. No GPU.

  python tests/test_timings.py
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
OFF = os.environ.get("QE_TIMINGS") == "0"  # the second pass of this file: the switch off
TMP = tempfile.mkdtemp(prefix="qe_timings_")
os.environ.update(QE_DIAG_LOG=os.path.join(TMP, "diag.log"), QE_WARMUP="0")
import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

assert app.TIMINGS != OFF, (app.TIMINGS, OFF)  # read at start

so = os.path.join(TMP, "mock.so")
subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "mock_engine.c")])
script = os.path.join(TMP, "script.txt")
args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--stats-file", os.path.join(TMP, "stats.json")])
tok, _, _ = args.profile.tokenizer()
with open(script, "w") as f:
    f.write(",".join(map(str, tok.encode("Fine.<|im_end|>", add_special_tokens=False).ids)) + "\n")
os.environ.update(QE_MOCK_SCRIPT=script, QE_MOCK_LOG=os.path.join(TMP, "log.txt"))
gen = app.Generator(args)
c = TestClient(app.build_app(gen, args))
name = c.get("/v1/models").json()["data"][0]["id"]
KEYS = {"cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_n", "predicted_ms",
        "predicted_per_token_ms", "predicted_per_second", "ttft_s", "tok_s"}


def per_token_ms(per_second):
    return per_second.replace("_second", "_token_ms")


def check(t, cached, prompt_n, completion_tokens, what):
    """llama.cpp's object: the counts of `usage`, and the rates follow from the counts and the milliseconds (the reply
    rounds the milliseconds and the per-token values to 1 us, the rates to 0.01: the tolerances are those)."""
    assert set(t) == KEYS, (what, sorted(t))
    assert t["cache_n"] == cached and t["prompt_n"] == prompt_n, (what, t, cached, prompt_n)
    assert t["predicted_n"] == completion_tokens > 0 and t["predicted_ms"] > 0, (what, t, completion_tokens)
    for n, ms, per_s in (("prompt_n", "prompt_ms", "prompt_per_second"), ("predicted_n", "predicted_ms", "predicted_per_second")):
        if t[n] and t[ms] > 0:
            x = 1000.0 * t[n] / t[ms]
            assert abs(t[per_s] - x) <= x * 0.0005 / t[ms] + 0.006, (what, per_s, t)
            per_tok = per_token_ms(per_s)
            assert abs(t[per_tok] - t[ms] / t[n]) <= 0.0005 / t[n] + 0.0006, (what, per_tok, t)
        else:
            assert t[per_s] == 0.0 and t[per_token_ms(per_s)] == 0.0, (what, n, t)
    assert t["ttft_s"] >= t["prompt_ms"] / 1000.0 - 0.001, (what, t)  # the queue wait comes before the prefill


def sse_events(path, b):
    with c.stream("POST", path, json=b) as s:
        assert s.status_code == 200, s.status_code
        text = "".join(s.iter_text())
    return [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


# thinking off (the mock's scripted reply is text then, not a reasoning-only reply that is sampled again)
body = {"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 12, "reasoning_effort": "none"}

# /v1/chat/completions, not streamed
r = c.post("/v1/chat/completions", json=body)
assert r.status_code == 200, r.text[:300]
j = r.json()
u = j["usage"]
if OFF:
    assert "timings" not in j, j
else:
    check(j["timings"], u["prompt_tokens_details"]["cached_tokens"], u["prompt_tokens"] - u["prompt_tokens_details"]["cached_tokens"],
          u["completion_tokens"], "chat")

# ... streamed: on the last chunk only (the one with `usage`), not on the content chunks
evs = sse_events("/v1/chat/completions", dict(body, stream=True))
last = evs[-1]
assert last["choices"] == [] and "usage" in last and len(evs) > 1, last
assert not any("timings" in e for e in evs[:-1]), evs[:-2]
u = last["usage"]
if OFF:
    assert "timings" not in last, last
else:
    check(last["timings"], u["prompt_tokens_details"]["cached_tokens"], u["prompt_tokens"] - u["prompt_tokens_details"]["cached_tokens"],
          u["completion_tokens"], "chat, streamed")

# /v1/messages, not streamed and streamed (Anthropic usage: input_tokens are the uncached prompt tokens)
m = {"model": name, "max_tokens": 12, "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none"}
r = c.post("/v1/messages", json=m)
assert r.status_code == 200, r.text[:300]
j = r.json()
u = j["usage"]
if OFF:
    assert "timings" not in j, j
else:
    check(j["timings"], u["cache_read_input_tokens"], u["input_tokens"], u["output_tokens"], "messages")
evs = sse_events("/v1/messages", dict(m, stream=True))
md = [e for e in evs if e.get("type") == "message_delta"]
assert len(md) == 1 and evs[-1].get("type") == "message_stop", [e.get("type") for e in evs]
assert not any("timings" in e for e in evs if e is not md[0]), evs[:-1]
u = md[0]["usage"]
if OFF:
    assert "timings" not in md[0], md[0]
else:
    check(md[0]["timings"], u["cache_read_input_tokens"], u["input_tokens"], u["output_tokens"], "messages, streamed")

if not OFF:  # the same without the object
    r = subprocess.run([sys.executable, os.path.abspath(__file__)], env=dict(os.environ, QE_TIMINGS="0"),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "test_timings: ok" in r.stdout, (r.returncode, r.stdout[-400:], r.stderr[-1500:])
print("test_timings: ok", flush=True)
os._exit(0)
