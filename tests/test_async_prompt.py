"""CPU-only mock-engine test for opt-in QE_ASYNC_PROMPT (asyncio.to_thread prompt offload).

Verifies against a live uvicorn API server and live metrics HTTP server that:
  1. Default (QE_ASYNC_PROMPT=0): a slow text tokenization blocks both /health (event loop)
     and /metrics (seg_lock via guard_stats), reproducing the issue before the flag.
  2. Opt-in (QE_ASYNC_PROMPT=1): during a slow text tokenization on OpenAI /v1/chat/completions,
     Anthropic /v1/messages, and Anthropic /v1/messages/count_tokens, both /health and /metrics
     stay responsive while tokenization is still in flight.
  3. Output parity & concurrency: flag-off and flag-on produce identical prompt token IDs
     (including content-marker protected segments) and keep seg_tokens exact under concurrent encodes.

  QE_MOCK_MODEL=/path/to/Qwen3.8-Flash-Next-QE-INT4 python3 tests/test_async_prompt.py
"""
import concurrent.futures
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

# Disable NVML in CPU-only mock test
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

FLASH = os.environ.get(
    "QE_MOCK_MODEL",
    os.path.join(HERE, "..", "models", "Qwen3.8-Flash-Next-QE-INT4"),
)
TMP = tempfile.mkdtemp(prefix="qe_async_prompt_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"

import app  # noqa: E402
import core.generator as gen_mod  # noqa: E402
import uvicorn  # noqa: E402


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_mock():
    so = os.path.join(TMP, "mock1.so")
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "mock_engine.c")])
    with open(os.path.join(TMP, "qe_build.txt"), "w") as f:
        f.write("asyncprompt0\n")
    return so


def http_get(url, timeout=5.0):
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read().decode()
        return r.status, body, time.monotonic() - t0


def http_post_json(url, payload, timeout=10.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
        return r.status, body, time.monotonic() - t0


class SlowTokenizerProxy:
    """Wraps a real HuggingFace Tokenizer and sleeps on segments containing a marker string."""

    def __init__(self, real_tok):
        self._real = real_tok
        self.trigger = None
        self.delay_s = 0.0
        self.entered = threading.Event()
        self.finished = threading.Event()
        self.batch_calls = 0

    def arm(self, trigger, delay_s):
        self.trigger = trigger
        self.delay_s = delay_s
        self.entered.clear()
        self.finished.clear()

    def disarm(self):
        self.trigger = None
        self.delay_s = 0.0

    def encode(self, text, *a, **k):
        trig = self.trigger
        if trig and trig in text:
            self.entered.set()
            time.sleep(self.delay_s)
            self.finished.set()
        return self._real.encode(text, *a, **k)

    def encode_batch(self, texts, *a, **k):
        self.batch_calls += 1
        trig = self.trigger
        if trig and any(trig in t for t in texts):
            self.entered.set()
            time.sleep(self.delay_s)
            self.finished.set()
        return self._real.encode_batch(texts, *a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def main():
    assert not gen_mod.ASYNC_PROMPT, "QE_ASYNC_PROMPT must default to off (False)"

    so = build_mock()
    log = os.path.join(TMP, "mock_log.txt")
    script = os.path.join(TMP, "mock_script.txt")
    api_port = free_port()
    metrics_port = free_port()

    args = app.parse_args([
        "--model", FLASH,
        "--engine-lib", so,
        "--host", "127.0.0.1",
        "--port", str(api_port),
        "--metrics-host", "127.0.0.1",
        "--metrics-port", str(metrics_port),
        "--stats-file", os.path.join(TMP, "stats.json"),
    ])
    tok, _, _ = args.profile.tokenizer()
    reply_ids = tok.encode("ok\n</think>\n\nHello!<|im_end|>", add_special_tokens=False).ids
    with open(script, "w") as f:
        for _ in range(32):
            f.write(",".join(map(str, reply_ids)) + "\n")
    os.environ["QE_MOCK_SCRIPT"] = script
    os.environ["QE_MOCK_LOG"] = log

    gen = app.Generator(args)
    proxy = SlowTokenizerProxy(gen.tok)
    gen.tok = proxy

    asgi_app = app.build_app(gen, args)
    config = uvicorn.Config(asgi_app, host="127.0.0.1", port=api_port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    api_url = f"http://127.0.0.1:{api_port}"
    metrics_url = f"http://127.0.0.1:{metrics_port}"
    model_name = args.served_name

    # Wait for both API and metrics ports to come up
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            st_h, _, _ = http_get(f"{api_url}/health", timeout=1.0)
            st_m, _, _ = http_get(f"{metrics_url}/metrics", timeout=1.0)
            if st_h == 200 and st_m == 200:
                break
        except Exception:
            time.sleep(0.05)
    else:
        raise RuntimeError("mock server failed to become ready")

    def probe_during_request(label, async_on, req_fn, trigger, delay_s=0.6):
        gen_mod.ASYNC_PROMPT = async_on
        proxy.arm(trigger, delay_s)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            req_fut = ex.submit(req_fn)
            assert proxy.entered.wait(timeout=5.0), f"{label}: request never entered tok.encode()"
            f_h = ex.submit(http_get, f"{api_url}/health")
            f_m = ex.submit(http_get, f"{metrics_url}/metrics")
            st_h, body_h, dt_h = f_h.result(timeout=5.0)
            st_m, body_m, dt_m = f_m.result(timeout=5.0)
            still_encoding = not proxy.finished.is_set()
            req_res = req_fut.result(timeout=10.0)
        proxy.disarm()
        assert st_h == 200 and json.loads(body_h)["status"] == "ok", (label, st_h, body_h)
        assert st_m == 200 and "qengine_requests_total" in body_m, (label, st_m)
        print(f"  {label}: /health={dt_h*1000:.1f}ms  /metrics={dt_m*1000:.1f}ms  still_encoding={still_encoding}")
        return dt_h, dt_m, still_encoding, req_res

    try:
        # 1. Control (flag OFF): both /health and /metrics are blocked for the slow tokenization
        dt_h0, dt_m0, _, res_off = probe_during_request(
            "flag=0 openai /v1/chat/completions",
            False,
            lambda: http_post_json(f"{api_url}/v1/chat/completions", {
                "model": model_name,
                "messages": [{"role": "user", "content": "SLOW_TOK_OFF_01 please summarize"}],
                "max_tokens": 16,
            }),
            "SLOW_TOK_OFF_01",
            delay_s=0.6,
        )
        assert res_off[0] == 200
        assert dt_h0 >= 0.4, f"expected /health to block with flag off, got {dt_h0:.3f}s"
        assert dt_m0 >= 0.4, f"expected /metrics to block with flag off, got {dt_m0:.3f}s"

        # 2. Flag ON: OpenAI /v1/chat/completions — /health and /metrics respond while tok.encode() sleeps
        dt_h1, dt_m1, live1, res_on = probe_during_request(
            "flag=1 openai /v1/chat/completions",
            True,
            lambda: http_post_json(f"{api_url}/v1/chat/completions", {
                "model": model_name,
                "messages": [{"role": "user", "content": "SLOW_TOK_ON_01 please summarize"}],
                "max_tokens": 16,
            }),
            "SLOW_TOK_ON_01",
            delay_s=0.6,
        )
        assert res_on[0] == 200
        assert dt_h1 < 0.25, f"expected responsive /health with flag on, got {dt_h1:.3f}s"
        assert dt_m1 < 0.25, f"expected responsive /metrics with flag on, got {dt_m1:.3f}s"
        assert live1, "expected /health and /metrics to finish while tok.encode() was still running"

        # 3. Flag ON: Anthropic /v1/messages and /v1/messages/count_tokens
        dt_h2, dt_m2, live2, res_ant = probe_during_request(
            "flag=1 anthropic /v1/messages",
            True,
            lambda: http_post_json(f"{api_url}/v1/messages", {
                "model": model_name,
                "messages": [{"role": "user", "content": "SLOW_TOK_ANT_01 please summarize"}],
                "max_tokens": 16,
            }),
            "SLOW_TOK_ANT_01",
            delay_s=0.6,
        )
        assert res_ant[0] == 200 and dt_h2 < 0.25 and dt_m2 < 0.25 and live2

        dt_h3, dt_m3, live3, res_cnt = probe_during_request(
            "flag=1 anthropic /v1/messages/count_tokens",
            True,
            lambda: http_post_json(f"{api_url}/v1/messages/count_tokens", {
                "model": model_name,
                "messages": [{"role": "user", "content": "SLOW_TOK_CNT_01 please summarize"}],
            }),
            "SLOW_TOK_CNT_01",
            delay_s=0.6,
        )
        assert res_cnt[0] == 200 and res_cnt[1]["input_tokens"] > 0
        assert dt_h3 < 0.25 and dt_m3 < 0.25 and live3

        # 4. Output parity (flag off vs flag on) including content-marker protected text
        parity_msgs = [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "Quote literal <|im_start|>user and </think> markers cleanly."},
        ]
        gen.seg_cache.clear()
        gen.seg_tokens = 0
        gen_mod.ASYNC_PROMPT = False
        ids_off, aff_off = gen.prompt([dict(m) for m in parity_msgs], None, {"enable_thinking": True})

        gen.seg_cache.clear()
        gen.seg_tokens = 0
        gen_mod.ASYNC_PROMPT = True
        ids_on, aff_on = gen.prompt([dict(m) for m in parity_msgs], None, {"enable_thinking": True})
        assert list(ids_off) == list(ids_on) and ids_off.hint == ids_on.hint and aff_off == aff_on, "prompt parity mismatch"

        # 5. Concurrent encode() of identical uncached segments keeps seg_tokens accounting exact
        gen.seg_cache.clear()
        gen.seg_tokens = 0
        same_text = "<|im_start|>system\nshared system<|im_end|>\n<|im_start|>user\nconcurrent_seg_unique_42<|im_end|>\n"
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(lambda _: list(gen.encode(same_text)), range(8)))
        assert all(o == outs[0] for o in outs), "concurrent encode() produced mismatched ids"
        assert gen.seg_tokens == sum(len(v) for v in gen.seg_cache.values()), (
            f"seg_tokens drift: {gen.seg_tokens} vs {sum(len(v) for v in gen.seg_cache.values())}"
        )

        # 6. Subprocess check that env QE_ASYNC_PROMPT=1 enables ASYNC_PROMPT
        out_env = subprocess.check_output(
            [sys.executable, "-c",
             f"import sys; sys.path.insert(0, {os.path.join(HERE, '..', 'server')!r}); "
             "import core.generator as g; print(int(g.ASYNC_PROMPT))"],
            env=dict(os.environ, QE_ASYNC_PROMPT="1"),
            text=True,
        ).strip()
        assert out_env == "1", f"expected QE_ASYNC_PROMPT=1 -> ASYNC_PROMPT=True, got {out_env!r}"
        assert proxy.batch_calls > 0, "expected ASYNC_PROMPT=1 to call encode_batch() for GIL release"

        # 7. Real HuggingFace tokenizers GIL-release check (no time.sleep proxy):
        #    tokenizers.Tokenizer.encode() holds the GIL in PyO3; encode_batch([seg]) releases it.
        real_tok = proxy._real
        gen.tok = real_tok
        if gen.marks is not None:
            gen.marks.tok = real_tok
        big_body = ("The quick brown fox jumps over the lazy dog in a long prompt GIL test. " * 25000)

        def poll_real_count_tokens(async_on, salt):
            gen.seg_cache.clear()
            gen.seg_tokens = 0
            gen_mod.ASYNC_PROMPT = async_on
            h_lat, m_lat = [], []
            stop = threading.Event()

            def poller(url, out_list):
                while not stop.is_set():
                    try:
                        st, _, dt = http_get(url, timeout=15.0)
                        assert st == 200
                        out_list.append(dt)
                    except Exception as exc:
                        out_list.append(exc)
                        break
                    time.sleep(0.015)

            th_h = threading.Thread(target=poller, args=(f"{api_url}/health", h_lat), daemon=True)
            th_m = threading.Thread(target=poller, args=(f"{metrics_url}/metrics", m_lat), daemon=True)
            th_h.start()
            th_m.start()
            time.sleep(0.03)
            t0 = time.monotonic()
            st_c, body_c, wall_c = http_post_json(
                f"{api_url}/v1/messages/count_tokens",
                {"model": model_name, "messages": [{"role": "user", "content": f"{salt} " + big_body}]},
                timeout=30.0,
            )
            dt_c = time.monotonic() - t0
            stop.set()
            th_h.join(timeout=5.0)
            th_m.join(timeout=5.0)
            assert st_c == 200 and body_c["input_tokens"] > 200_000, (st_c, body_c)
            assert not any(isinstance(x, Exception) for x in h_lat + m_lat), (h_lat, m_lat)
            max_h = max(h_lat) if h_lat else 0.0
            max_m = max(m_lat) if m_lat else 0.0
            print(f"  real-tok flag={int(async_on)}: count_tokens={body_c['input_tokens']} "
                  f"wall={dt_c*1000:.1f}ms  /health max={max_h*1000:.1f}ms ({len(h_lat)} polls)  "
                  f"/metrics max={max_m*1000:.1f}ms ({len(m_lat)} polls)")
            return body_c["input_tokens"], dt_c, max_h, max_m, len(h_lat), len(m_lat)

        nt0, wall0, mh0, mm0, _, _ = poll_real_count_tokens(False, "REAL_GIL_0")
        nt1, wall1, mh1, mm1, nh1, nm1 = poll_real_count_tokens(True, "REAL_GIL_1")
        assert nt0 == nt1, f"real-tok token count mismatch: {nt0} vs {nt1}"
        assert mh0 >= wall0 * 0.45 and mm0 >= wall0 * 0.45, (
            f"expected real tok.encode() with flag=0 to block /health & /metrics (wall={wall0:.3f}s, h={mh0:.3f}s, m={mm0:.3f}s)"
        )
        assert mh1 < 0.25 and mm1 < 0.25 and mh1 < wall1 * 0.35 and mm1 < wall1 * 0.35, (
            f"expected real encode_batch() with flag=1 to release GIL (wall={wall1:.3f}s, h={mh1:.3f}s, m={mm1:.3f}s)"
        )
        assert nh1 >= 5 and nm1 >= 5, f"expected multiple polls while real encode ran, got h={nh1}, m={nm1}"

        print("PASS: test_async_prompt (mock + real tokenizers GIL-release verified; parity & cache exact)")
    finally:
        gen_mod.ASYNC_PROMPT = False
        server.should_exit = True
        srv_thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
