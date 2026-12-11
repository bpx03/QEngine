"""Stand-in model server for panel tests (no GPU): /health, /v1/models, /v1/chat/completions (streaming SSE with
reasoning_content then a markdown answer with a code block; non-streaming too). Run behind llama-swap as a profile's
cmd, or alone. Usage: python3 stub_openai.py --port N [--served-name NAME] [--delay 0.03] [--metrics-port M]
--metrics-port: the monitoring port of the real server (server/metrics.py): / = server/dashboard.html, /api/stats
(the snapshot shape of Metrics.snapshot: rate, jobs, session, global, records, engine pool, gpus, history),
/api/stream (the same as server-sent events, 2 Hz), POST /api/reset.
Also a stand-in GitHub releases API: --github DIR serves DIR/latest.json at /repos/bpx03/QEngine/releases/latest, DIR/releases.json (or [latest.json]) at
/repos/bpx03/QEngine/releases, and
the files of DIR under /files/ (installer + .sha256)."""
import argparse
import collections
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWER = ("Here is a small example.\n\n## Python\n\n```python\ndef hello(name):\n    return f\"Hello, {name}!\"\n```\n\n"
          "- **bold** item\n- `inline code` item\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nDone.")
THINK = "The user wants an example. I will show a function."


DASH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "server", "dashboard.html")
COUNTERS = ("requests", "errors", "prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_s", "gen_tokens",
            "decode_s", "steps", "seq_steps", "images", "image_tokens", "energy_j", "uptime_s")


class Stats:
    """Counters of the stand-in, in the shape server/metrics.py's snapshot() returns."""

    def __init__(self, name):
        self.lock = threading.Lock()
        self.name, self.t0 = name, time.time()
        self.session = dict.fromkeys(COUNTERS, 0)
        self.session["cache_src"] = {}
        self.base = dict.fromkeys(COUNTERS, 0)
        self.base.update(requests=120, gen_tokens=2_400_000, prompt_tokens=9_000_000, cached_tokens=6_100_000,
                         decode_s=8_000, energy_j=5.2e6, uptime_s=90_000)
        self.records = {"peak_tok_s": 612.0, "max_agents": 6, "longest_context": 254_000}
        self.srec = dict.fromkeys(self.records, 0)
        self.jobs, self.ev, self.hist = {}, collections.deque(), collections.deque(maxlen=300)
        self.ended = collections.deque()
        threading.Thread(target=self._tick, daemon=True).start()

    def _tick(self):
        while True:
            time.sleep(1.0 - time.time() % 1.0)
            now = time.time()
            with self.lock:
                dec = sum(n for t, n in self.ev if t >= now - 1)
                act = sum(1 for j in self.jobs.values() if j["state"] != "queued")
                self.hist.append({"t": int(now) - 1, "dec": dec, "pre": 0, "active": act, "queued": 0,
                                  "power": 180.0 + 100 * act})
                self.session["energy_j"] += 180.0 + 100 * act
                if act:
                    self.session["decode_s"] += 1
                tps10 = sum(n for t, n in self.ev if t >= now - 10) / 10
                self.srec["peak_tok_s"] = max(self.srec["peak_tok_s"], tps10)

    def start(self, key, label, prompt):
        with self.lock:
            self.session["requests"] += 1
            self.session["prompt_tokens"] += prompt
            self.session["cached_tokens"] += prompt // 2
            self.jobs[key] = {"label": label, "state": "decode", "prompt": prompt, "gen": 0, "cached": prompt // 2,
                              "slot": len(self.jobs), "t_q": time.time(), "t_d": time.time(), "prefill_tps": 4100.0}
            self.srec["max_agents"] = max(self.srec["max_agents"], len(self.jobs))
            self.srec["longest_context"] = max(self.srec["longest_context"], prompt)

    def token(self, key, n=1):
        with self.lock:
            now = time.time()
            self.ev.append((now, n))
            while self.ev and self.ev[0][0] < now - 60:
                self.ev.popleft()
            self.session["gen_tokens"] += n
            self.session["seq_steps"] += 1
            if key in self.jobs:
                self.jobs[key]["gen"] += n

    def end(self, key):
        with self.lock:
            j = self.jobs.pop(key, None)
            if j:
                self.ended.append((time.time(), dict(j, state="decode")))

    def reset(self):
        with self.lock:
            self.session = dict.fromkeys(COUNTERS, 0)
            self.session["cache_src"] = {}
            self.srec = dict.fromkeys(self.records, 0)
            self.t0 = time.time()

    def snapshot(self):
        now = time.time()
        with self.lock:
            s = dict(self.session)
            s["uptime_s"] = now - self.t0
            g = {k: self.base[k] + s[k] for k in COUNTERS}
            jobs = []
            for j in self.jobs.values():
                x = dict(j)
                x["age_s"] = now - x.pop("t_q")
                x["tps"] = x["gen"] / max(now - x.pop("t_d"), 1e-6)
                x["tps_now"] = sum(n for t, n in self.ev if t >= now - 10) / 10
                jobs.append(x)
            while self.ended and self.ended[0][0] < now - 10:
                self.ended.popleft()
            r1 = sum(n for t, n in self.ev if t >= now - 1)
            r10 = sum(n for t, n in self.ev if t >= now - 10) / 10
            slots = [{"off": i * 40960, "cap": 40960, "pos": min(40960, j["prompt"] + j["gen"]), "active": True}
                     for i, j in enumerate(self.jobs.values())]
            return {"name": self.name, "version": "1.7.4", "build": "stub", "time": now, "runs": 7,
                    "first_start": self.t0 - 90_000,
                    "rate": {"tok_s_1": r1, "tok_s_10": r10, "tok_s_60": r10, "step_ms": 3.4,
                             "tokens_per_step": 2.6 if s["seq_steps"] else 0},
                    "jobs": jobs, "ended": [x for _, x in self.ended], "recent": [], "session": s, "global": g,
                    "records": dict(self.records), "session_records": dict(self.srec),
                    "engine": {"pool_tokens": 655360, "max_context": 262144, "slots": slots, "paused": 0,
                               "archives": {"ram": 3, "ram_bytes": 6 * 2**30, "disk": 1, "disk_bytes": 2**30},
                               "events": {"grow": 4, "move": 1, "evict": 0, "pause": 0, "resume": 0}},
                    "gpus": [{"i": 0, "mem": 21.2 * 2**30, "mem_total": 24 * 2**30, "util": 87 if jobs else 0,
                              "power": 280.0 if jobs else 31.0, "limit": 350.0, "temp": 61, "clock": 1890}],
                    "history": list(self.hist)}


class M(BaseHTTPRequestHandler):
    """The monitoring port (as server/metrics.py serves it)."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0]
        st = self.server.stats
        if p == "/":
            with open(DASH, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if p == "/api/stats":
            return self._send(200, json.dumps(st.snapshot()), "application/json")
        if p == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(("data: %s\n\n" % json.dumps(st.snapshot())).encode())
                    self.wfile.flush()
                    time.sleep(0.5)
            except OSError:
                return
        return self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path.split("?")[0] == "/api/reset":
            self.server.stats.reset()
            with open(os.path.join(self.server.state_dir, "reset"), "a") as f:
                f.write("1\n")
            return self._send(200, json.dumps({"ok": True}), "application/json")
        return self._send(404, "not found", "text/plain")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        a = self.server.args
        if a.github:
            if self.path == "/repos/bpx03/QEngine/releases/latest":
                with open(os.path.join(a.github, "latest.json")) as f:
                    return self._json(200, json.load(f))
            if self.path.split("?")[0] == "/repos/bpx03/QEngine/releases":     # the list (previews included)
                lp = os.path.join(a.github, "releases.json")
                if os.path.isfile(lp):
                    with open(lp) as f:
                        return self._json(200, json.load(f))
                with open(os.path.join(a.github, "latest.json")) as f:
                    return self._json(200, [json.load(f)])
            if self.path.startswith("/files/"):
                p = os.path.join(a.github, os.path.basename(self.path))
                if os.path.isfile(p):
                    with open(p, "rb") as f:
                        b = f.read()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    return self.wfile.write(b)
            return self._json(404, {"message": "Not Found"})
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": a.served_name, "object": "model"}]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        model = req.get("model", "stub")
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        with open(os.path.join(self.server.args.state_dir, "last_request.json"), "w") as f:
            json.dump(req, f)
        last = (req.get("messages") or [{}])[-1].get("content", "")
        text = ANSWER if "long" not in last else (ANSWER + "\n\n") * 40
        if not req.get("stream"):
            return self._json(200, {"id": "x", "object": "chat.completion", "model": model,
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                 "finish_reason": "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        d = self.server.args.delay

        st = self.server.stats
        key = object()
        if st:
            st.start(key, "chat %d" % (st.session["requests"] + 1), 120 + 30 * len(req.get("messages") or []))

        def ev(delta, fin=None):
            obj = {"id": "x", "object": "chat.completion.chunk", "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
        try:
            for w in THINK.split(" "):
                ev({"reasoning_content": w + " "})
                time.sleep(d)
            for i in range(0, len(text), 6):
                ev({"content": text[i:i + 6]})
                if st:
                    st.token(key, 2)
                time.sleep(d)
            ev({}, "stop")
            n_out = len(THINK.split(" ")) + (len(text) + 5) // 6     # usage in its own chunk, as the QEngine server
            u = {"id": "x", "object": "chat.completion.chunk", "model": model, "choices": [],
                 "usage": {"prompt_tokens": 17, "completion_tokens": n_out, "total_tokens": 17 + n_out,
                           "completion_tokens_details": {"reasoning_tokens": len(THINK.split(" "))}},
                 # the server's own per-request numbers (issue #82): the panel shows these, not its own measurement
                 "timings": {"cache_n": 0, "prompt_n": 17, "prompt_ms": 8.5, "prompt_per_second": 2000.0,
                             "predicted_n": n_out, "predicted_ms": 1000.0 * n_out / 123.4, "predicted_per_second": 123.4,
                             "ttft_s": 0.42, "tok_s": 123.4, "draft_n": 30, "draft_n_accepted": 20}}
            self.wfile.write(b"data: " + json.dumps(u).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.server.done += 1
        except (BrokenPipeError, ConnectionResetError):
            self.server.aborted += 1          # the client pressed Stop
            with open(os.path.join(self.server.args.state_dir, "aborted"), "a") as f:
                f.write("1\n")
        finally:
            if st:
                st.end(key)
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--served-name", default="stub")
    ap.add_argument("--delay", type=float, default=0.03)
    ap.add_argument("--github", default="")
    ap.add_argument("--state-dir", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--metrics-port", type=int, default=0)
    a, _ = ap.parse_known_args()
    s = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    s.args, s.done, s.aborted, s.stats = a, 0, 0, None
    if a.metrics_port:
        s.stats = Stats(a.served_name)
        ms = ThreadingHTTPServer(("127.0.0.1", a.metrics_port), M)
        ms.daemon_threads = True
        ms.stats, ms.state_dir = s.stats, a.state_dir
        threading.Thread(target=ms.serve_forever, daemon=True).start()
    # a start-up line like the real server's (the panel's Show logs must include the model server's output)
    if not a.github:
        print("[stub] model server %s ready on port %d" % (a.served_name, a.port), flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main()
