"""CPU-only test of the per-request `timings` block (issue #82) on the mock engine (tests/mock_engine.c, as
tests/test_server_mock.py): every response carries llama.cpp's timings next to usage, streaming (the final chunk /
the message_delta event) and non-streaming, OpenAI and Anthropic; its numbers are the [chat] / [messages] log line's;
draft_n / draft_n_accepted come from the engine's draft counters and are left out without them. No GPU.

  python tests/test_api_timings.py
  QE_MOCK_MODEL=/path/27B python tests/test_api_timings.py   # another model directory (tokenizer + template)
"""
import contextlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_server_mock as tsm  # noqa: E402  (stubs NVML, imports the server, builds the mock library)

app = tsm.app
KEYS = {"cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_n", "predicted_ms",
        "predicted_per_token_ms", "predicted_per_second", "ttft_s", "tok_s"}
REPLY = "ok\n</think>\n\nGotowe. Done here.<|im_end|>"
EMPTY = "nothing to add\n</think>\n\n<|im_end|>"  # reasoning only: sampled again (--empty-retry)
SCRIPT = [REPLY] * 6 + [EMPTY, REPLY]


class FakeDrafts:
    """Stands in for engine_stats.DraftStats: per-slot counters [steps, MTP drafted, accepted, lookup drafted, accepted]
    that grow by STEP on every read (the server reads at the start and at the end of a request: the delta is STEP)."""
    STEP = [10, 25, 18, 5, 2]

    def __init__(self):
        self.c = {}

    def read(self, slot):
        v = self.c.get(slot, [0] * 5)
        self.c[slot] = [a + b for a, b in zip(v, self.STEP)]
        return v


def check(t, log_line, drafts, tries=1):
    assert set(t) == KEYS | ({"draft_n", "draft_n_accepted"} if drafts else set()), t
    assert t["prompt_n"] > 0 and t["predicted_n"] > 0 and t["prompt_ms"] >= 0 and t["predicted_ms"] > 0, t
    # (the rate is computed before rounding: predicted_ms has 3 decimals, sub-ms on the mock)
    ms_lo, ms_hi = t["predicted_ms"] - 0.0005, t["predicted_ms"] + 0.0005
    assert 1000.0 * t["predicted_n"] / ms_hi - 0.01 <= t["predicted_per_second"] <= 1000.0 * t["predicted_n"] / ms_lo + 0.01, t
    assert t["tok_s"] == t["predicted_per_second"], t
    # the log line: "[chat] slot S prompt P (cached C, prefill X tok/s) | gen N @ Y tok/s | stop"
    m = re.search(r"prompt (\d+) \(cached (\d+).*?prefill (\d+) tok/s\) \| gen (\d+) @ ([\d.]+) tok/s", log_line)
    assert m, log_line
    p, cached, pps, n, tps = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5])
    assert t["prompt_n"] == p - cached and t["cache_n"] == cached and t["predicted_n"] == n, (t, log_line)
    assert abs(t["predicted_per_second"] - tps) <= 0.05 + 1e-4 * tps, (t, log_line)
    if t["prompt_ms"] > 0:
        assert abs(t["prompt_per_second"] - pps) <= 0.5 + 1e-4 * pps, (t, log_line)
    if drafts:
        # MTP 25 + lookup 5, accepted 18 + 2 per try (an empty reply sampled again: both tries, like the tokens)
        assert t["draft_n"] == 30 * tries and t["draft_n_accepted"] == 20 * tries, t


def main():
    so = tsm.build_mock(False)
    log = os.path.join(tsm.TMP, "log_timings.txt")
    script = os.path.join(tsm.TMP, "script_timings.txt")
    args = app.parse_args(["--model", tsm.FLASH, "--engine-lib", so, "--metrics-port", "0",
                           "--stats-file", os.path.join(tsm.TMP, "stats_timings.json")])
    tok, _, _ = args.profile.tokenizer()
    with open(script, "w") as f:
        for r in SCRIPT:
            f.write(",".join(map(str, tok.encode(r, add_special_tokens=False).ids)) + "\n")
    os.environ["QE_MOCK_SCRIPT"], os.environ["QE_MOCK_LOG"] = script, log
    gen = app.Generator(args)
    c = tsm.TestClient(app.build_app(gen, args))
    name = c.get("/v1/models").json()["data"][0]["id"]
    ok, total = 0, 0

    def call(kind, stream, drafts, tries=1):
        nonlocal ok, total
        total += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if kind == "openai":
                r = c.post("/v1/chat/completions", json={"model": name, "stream": stream, "max_tokens": 64,
                                                         "messages": [{"role": "user", "content": f"timings {total}"}]})
            else:
                r = c.post("/v1/messages", json={"model": name, "stream": stream, "max_tokens": 64,
                                                 "messages": [{"role": "user", "content": f"timings {total}"}]})
        assert r.status_code == 200, r.text
        line = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[chat]" if kind == "openai" else "[messages]")]
        assert len(line) == 1, buf.getvalue()
        if kind == "openai" and stream:
            ev = tsm.sse_events(r.text)
            with_t = [e for e in ev if "timings" in e]
            assert len(with_t) == 1 and with_t[0] is ev[-1] and "usage" in ev[-1] and ev[-1]["choices"] == [], ev[-3:]
            t = ev[-1]["timings"]
        elif kind == "openai":
            j = r.json()
            assert "usage" in j and j["choices"][0]["message"]["content"] == "Gotowe. Done here.", j
            t = j["timings"]
        elif stream:
            evs = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: ")]
            with_t = [e for e in evs if "timings" in e]
            assert len(with_t) == 1 and with_t[0]["type"] == "message_delta" and "usage" in with_t[0], evs[-3:]
            assert evs[-1]["type"] == "message_stop", evs[-1]
            t = with_t[0]["timings"]
        else:
            j = r.json()
            assert j["type"] == "message" and "usage" in j, j
            t = j["timings"]
        check(t, line[0], drafts, tries)
        ok += 1
        print(f"  {kind} {'stream' if stream else 'json'}{' + drafts' if drafts else ''}"
              f"{f', {tries} tries' if tries > 1 else ''}: {json.dumps(t)}")

    print(f"timings on the mock engine ({tsm.FLASH}):")
    gen.dstats.fn = None  # the mock has no qe_draft_stats: no draft counters in the block
    for kind in ("openai", "anthropic"):
        for stream in (False, True):
            call(kind, stream, False)
    gen.dstats = FakeDrafts()  # an engine with draft counters (27B / Flash-Next / Qwen4 / Inkling)
    call("openai", True, True)
    call("anthropic", False, True)
    call("openai", False, True, tries=2)  # an empty reply, sampled again
    print(f"ok: {ok} of {total} responses")


if __name__ == "__main__":
    main()
