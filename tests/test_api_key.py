"""Optional API key (QE_API_KEY), CPU-only: no GPU or model needed.
  python3 tests/test_api_key.py
"""
import asyncio
import collections
import contextlib
import io
import os
import sys
import types
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")
_nv.nvmlInit = lambda: (_ for _ in ()).throw(RuntimeError("NVML disabled"))
sys.modules["pynvml"] = _nv

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import dsv4_app  # noqa: E402
import logtee  # noqa: E402
from api_key import add_auth, api_key, auth_headers  # noqa: E402
from core import app as app_mod  # noqa: E402
from core.app import build_app  # noqa: E402
from core.replica import Router, build_router_app  # noqa: E402


class Engine:
    max_t = 524288
    slots = [0]
    pool_tokens = 2251776
    kv_in_ram = False

    def steer_info(self):
        return []


class Gen:
    def __init__(self):
        self.engine = Engine()
        self.args = types.SimpleNamespace(mtp_k=7, metrics_port=9393, seats_wish=None)
        self.vision = None
        self.vision_lock = types.SimpleNamespace(acquire=lambda blocking=False: True)
        self.param_notes = types.SimpleNamespace(check=lambda body: None)
        self.effort_rules = types.SimpleNamespace(off=(), client_effort=lambda kw: kw)


ARGS = types.SimpleNamespace(served_name="muse-glimmer-1.5", metrics_port=9393, metrics_host="127.0.0.1",
                             think=1, reasoning_effort=None, uds=None)
PUBLIC_ROUTES = [("/health", None, 200)]
PROTECTED_ROUTES = [("/", None, 200), ("/v1/models", None, 200), ("/props", None, 200),
                    ("/v1/steering", None, 200), ("/v1/chat/completions", {}, 400),
                    ("/v1/messages", {}, 400), ("/v1/messages/count_tokens", {}, 400)]
ROUTES = PUBLIC_ROUTES + PROTECTED_ROUTES


def set_key(key):
    if key is None:
        os.environ.pop("QE_API_KEY", None)
    else:
        os.environ["QE_API_KEY"] = key


def make_app(key=None, uds=None):
    set_key(key)
    args = types.SimpleNamespace(**{**vars(ARGS), "uds": uds}) if uds else ARGS
    return build_app(Gen(), args)


def make_router(worker_app):
    rt = Router.__new__(Router)
    rt.n, rt.sizes, rt.weight = 1, [1], [1.0]
    rt.cards, rt.up, rt.ready = ["0"], [True], True
    rt.load, rt.served, rt.newconv = [0], [0], [0]
    rt.vision_ok, rt.restarts = [True], [0]
    rt.limits, rt.max_prompt = [None], [float("inf")]
    rt.keys, rt.kids = collections.OrderedDict(), collections.OrderedDict()
    rt.sticky = rt.moves = rt.slots_peak = 0
    rt.args = ARGS
    rt.clients = [httpx.AsyncClient(transport=httpx.ASGITransport(app=worker_app), base_url="http://replica")]
    return rt


def raw_asgi(app, headers, path="/v1/models", method="GET"):
    """Send raw header bytes through ASGI (which httpx/TestClient cannot construct for arbitrary bytes)."""
    import anyio

    sent = []
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode("ascii"), "query_string": b"",
             "headers": headers, "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8888)}

    done = anyio.Event()
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        sent.append(msg)
        if msg["type"] == "http.response.body" and not msg.get("more_body"):
            done.set()

    anyio.run(app, scope, receive, send)
    return sent


def main():
    bad = []

    def show(name, ok, detail=""):
        if not ok:
            bad.append(name)
        print(("OK    " if ok else "FAILED"), name, detail, flush=True)

    old = os.environ.get("QE_API_KEY")
    try:
        # 1. Default (unset) and empty / whitespace-only: every route open, zero middleware registered.
        for key in (None, "", "   ", "\t\n "):
            a = make_app(key)
            show(f"off ({key!r}): no middleware", len(a.user_middleware) == 0, f"{a.user_middleware}")
            c = TestClient(a)
            for path, body, want in ROUTES:
                r = c.get(path) if body is None else c.post(path, json=body)
                show(f"off ({key!r}): {path}", r.status_code == want, f"{r.status_code}")
            show(f"off ({key!r}): no auth_headers", auth_headers() == {})

        # 2. Explicit key arg trimming + log=False suppression (replica workers).
        fa = FastAPI()
        show("explicit whitespace key = off", add_auth(fa, key="   ") == "" and len(fa.user_middleware) == 0)
        show("explicit whitespace auth_headers = {}", auth_headers(key="   ") == {})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            got_k = add_auth(fa, key="  s3cret  ", log=False)
        show("explicit padded key strips + log=False quiet", got_k == "s3cret" and buf.getvalue() == "", repr(buf.getvalue()))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            make_app("s3cret", uds="/tmp/r0.sock")
        show("replica worker (--uds) suppresses startup log", buf.getvalue() == "", repr(buf.getvalue()))

        # 3. Control characters in QE_API_KEY fail closed without leaking the secret.
        for label, bad_key in (("newline", "sec\nret"), ("cr", "sec\rret"), ("tab", "sec\tret"), ("del", "sec\x7fret")):
            set_key(bad_key)
            try:
                api_key()
                show(f"reject {label} in env key", False, "did not raise")
            except ValueError as ex:
                msg = str(ex)
                show(f"reject {label} in env key (no leak)", "sec" not in msg and "ret" not in msg, msg)
        try:
            add_auth(FastAPI(), key="sec\x00ret")
            show("reject nul in explicit key", False, "did not raise")
        except ValueError as ex:
            msg = str(ex)
            show("reject nul in explicit key (no leak)", "sec" not in msg and "ret" not in msg, msg)

        # 4. Main app with QE_API_KEY set: GET /health stays public; every other route requires a valid key.
        c = TestClient(make_app("s3cret"))
        for label, path, hdr in (("no key", "/health", {}),
                                 ("query string", "/health?probe=1", {}),
                                 ("wrong bearer", "/health", {"Authorization": "Bearer wrong"}),
                                 ("wrong x-api-key", "/health", {"x-api-key": "wrong"})):
            r = c.get(path, headers=hdr)
            show(f"on, GET /health public ({label})", r.status_code == 200 and r.json().get("status") == "ok",
                 f"{r.status_code} {r.text[:90]}")

        for path, body, _ in PROTECTED_ROUTES:
            fn = c.get if body is None else c.post
            r = fn(path) if body is None else fn(path, json=body)
            is_ant = path == "/v1/messages" or path.startswith("/v1/messages/")
            shape_ok = (r.json().get("type") == "error" and r.json()["error"]["type"] == "authentication_error"
                        if is_ant else r.json()["error"]["code"] == "invalid_api_key")
            show(f"on, no key: {path}",
                 r.status_code == 401 and shape_ok and r.headers.get("www-authenticate") == "Bearer",
                 f"{r.status_code} {r.text[:90]}")

        # Unrelated prefix /v1/messages_other gets OpenAI error shape, not Anthropic.
        r = c.get("/v1/messages_other")
        show("on, /v1/messages_other -> OpenAI 401 shape",
             r.status_code == 401 and r.json().get("error", {}).get("code") == "invalid_api_key", r.text[:90])

        # Non-GET methods on /health and similar paths are NOT exempted.
        for method in ("HEAD", "POST", "OPTIONS"):
            r = c.request(method, "/health")
            show(f"on, {method} /health without key -> 401",
                 r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer", f"{r.status_code}")
        for path in ("/health/", "/health/extra", "/healthz", "/health_other"):
            r = c.get(path)
            show(f"on, GET {path} without key -> 401",
                 r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer", f"{r.status_code}")
        sent = raw_asgi(c.app, [], path="/health/../v1/models", method="GET")
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("on, raw GET /health/../v1/models without key -> 401", code == 401, f"{code}")

        # Wrong keys & bad schemes -> 401 with WWW-Authenticate: Bearer.
        for label, hdr in (("wrong bearer", {"Authorization": "Bearer wrong"}),
                           ("wrong x-api-key", {"x-api-key": "wrong"}),
                           ("basic scheme", {"Authorization": "Basic s3cret"}),
                           ("token scheme", {"Authorization": "Token s3cret"}),
                           ("bare Bearer", {"Authorization": "Bearer"}),
                           ("empty Bearer", {"Authorization": "Bearer   "}),
                           ("empty x-api-key", {"x-api-key": "   "})):
            r = c.get("/v1/models", headers=hdr)
            show(f"on, reject {label}",
                 r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer",
                 f"{r.status_code} {dict(r.headers)}")

        # Valid auth forms: Bearer (any case, extra spaces), x-api-key, mixed headers.
        for name, hdr in (("bearer", {"Authorization": "Bearer s3cret"}),
                          ("lowercase bearer", {"Authorization": "bearer s3cret"}),
                          ("uppercase BEARER + spaces", {"Authorization": "BEARER   s3cret  "}),
                          ("x-api-key", {"x-api-key": "s3cret"}),
                          ("wrong bearer + good x-api-key", {"Authorization": "Bearer wrong", "x-api-key": "s3cret"}),
                          ("good bearer + wrong x-api-key", {"Authorization": "Bearer s3cret", "x-api-key": "wrong"})):
            for path, body, want in ROUTES:
                fn = c.get if body is None else c.post
                r = fn(path, headers=hdr) if body is None else fn(path, json=body, headers=hdr)
                show(f"on, {name}: {path}", r.status_code == want, f"{r.status_code}")

        # Duplicate headers via raw ASGI: second header valid still passes.
        sent = raw_asgi(c.app, [(b"authorization", b"Bearer wrong"), (b"authorization", b"Bearer s3cret")])
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("duplicate authorization headers (2nd valid)", code == 200, f"{code}")

        # 5. Padded configured key + stripped header values.
        c = TestClient(make_app("  s3cret  "))
        show("padded key: bearer", c.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200)
        show("padded key: x-api-key", c.get("/v1/models", headers={"x-api-key": "  s3cret "}).status_code == 200)
        show("internal auth_headers", auth_headers() == {"Authorization": "Bearer s3cret"})

        # 6. Raw ASGI: non-ASCII header bytes -> 401 (never TypeError/500); non-ASCII configured key works.
        sent = raw_asgi(c.app, [(b"x-api-key", b"\xff")])
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("non-ASCII header -> 401", code == 401, f"{code}")

        a2 = make_app("klucz-żółć")
        sent = raw_asgi(a2, [(b"authorization", ("Bearer " + "klucz-żółć").encode("utf-8"))])
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("non-ASCII configured key (ASGI)", code == 200, f"{code}")
        show("non-ASCII auth_headers uses bytes",
             auth_headers() == {b"Authorization": ("Bearer " + "klucz-żółć").encode("utf-8")}, repr(auth_headers()))

        # 7. SSE streaming works cleanly through pure ASGI middleware.
        sa = FastAPI()
        add_auth(sa, key="s3cret", log=False)

        @sa.get("/stream")
        async def stream_ep():
            async def gen():
                for chunk in ("data: 1\n\n", "data: 2\n\n", "data: [DONE]\n\n"):
                    yield chunk
            return StreamingResponse(gen(), media_type="text/event-stream")

        sc = TestClient(sa)
        show("SSE stream blocked without key", sc.get("/stream").status_code == 401)
        r = sc.get("/stream", headers={"Authorization": "Bearer s3cret"})
        show("SSE stream passes with key",
             r.status_code == 200 and r.text == "data: 1\n\ndata: 2\n\ndata: [DONE]\n\n", repr(r.text))

        # 8. start_log must not print the key in its env header (QEngine 2.7.3 5-arg logtee.install).
        set_key("s3cret")
        captured = []
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(logtee, "install", side_effect=lambda path, mb, n, header, *a, **kw: captured.append(header)):
                app_mod.start_log(types.SimpleNamespace(log_file="auto", served_name="test",
                                                        log_mb=10, engine_lib=None))
        show("start_log redacts key", bool(captured) and "s3cret" not in "\n".join(captured)
             and "QE_API_KEY=" not in "\n".join(captured))

        # 9. DSV4-legacy app (server/dsv4_app.py): off and on (GET /health stays public).
        dsv4_stub = types.SimpleNamespace(a=types.SimpleNamespace(served_name="dsv4"),
                                          e=types.SimpleNamespace(max_ctx=32768))
        set_key(None)
        dc_off = TestClient(dsv4_app.build_app(dsv4_stub))
        show("dsv4_app off: /health 200", dc_off.get("/health").status_code == 200)
        set_key("s3cret")
        dc_on = TestClient(dsv4_app.build_app(dsv4_stub))
        show("dsv4_app on, no key: GET /health 200", dc_on.get("/health").status_code == 200)
        show("dsv4_app on, wrong key: GET /health 200",
             dc_on.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 200)
        show("dsv4_app on, no key: POST /health 401", dc_on.post("/health").status_code == 401)
        show("dsv4_app on, no key: /v1/models 401", dc_on.get("/v1/models").status_code == 401)
        show("dsv4_app on, bearer: /health 200",
             dc_on.get("/health", headers={"Authorization": "Bearer s3cret"}).status_code == 200)
        show("dsv4_app on, x-api-key: /v1/models 200",
             dc_on.get("/v1/models", headers={"x-api-key": "s3cret"}).status_code == 200)

        # 10. End-to-end replica router -> auth-protected worker (ASCII key).
        worker_app = make_app("s3cret", uds="/tmp/r0.sock")
        rt = make_router(worker_app)
        rc = TestClient(build_router_app(rt))
        show("router no key: GET /health 200", rc.get("/health").status_code == 200)
        show("router wrong key: GET /health 200",
             rc.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 200)
        for method in ("HEAD", "POST", "OPTIONS"):
            show(f"router no key: {method} /health 401 (never hits catch-all proxy)",
                 rc.request(method, "/health").status_code == 401)
        show("router no key: GET /health/ 401", rc.get("/health/").status_code == 401)
        for path, body, want in PROTECTED_ROUTES + [("/replicas", None, 200)]:
            fn = rc.get if body is None else rc.post
            r_no = fn(path) if body is None else fn(path, json=body)
            r_ok = fn(path, headers=auth_headers()) if body is None else fn(path, json=body, headers=auth_headers())
            show(f"router no key: {path}", r_no.status_code == 401, f"{r_no.status_code}")
            show(f"router -> auth worker: {path}", r_ok.status_code == want, f"{r_ok.status_code}")
        r_xapi = rc.post("/v1/messages", json={}, headers={"x-api-key": "s3cret"})
        show("router -> auth worker (x-api-key): /v1/messages", r_xapi.status_code == 400, f"{r_xapi.status_code}")

        # Internal router calls: /health probe works without auth; /v1/models requires key (read_limits carries it).
        async def check_internal():
            h_no_auth = await rt.clients[0].get("/health")
            m_no_auth = await rt.clients[0].get("/v1/models")
            await rt.read_limits(0)
            return h_no_auth.status_code, m_no_auth.status_code, rt.limits[0]

        ch_no, cm_no, lim = asyncio.run(check_internal())
        show("worker GET /health probe works without auth", ch_no == 200, f"{ch_no}")
        show("worker rejects unauthenticated /v1/models", cm_no == 401, f"{cm_no}")
        show("router read_limits populates limits with key",
             isinstance(lim, dict) and lim.get("id") == "muse-glimmer-1.5", repr(lim))

        # 11. End-to-end replica router -> auth-protected worker with non-ASCII key (bytes headers + raw proxy).
        w_utf8 = make_app("klucz-żółć", uds="/tmp/r0.sock")
        rt_u = make_router(w_utf8)
        r_app_u = build_router_app(rt_u)

        async def check_utf8_internal():
            r_h = await rt_u.clients[0].get("/health")
            await rt_u.read_limits(0)
            return r_h.status_code, rt_u.limits[0]

        uh, ulim = asyncio.run(check_utf8_internal())
        show("non-ASCII replica probe + read_limits",
             uh == 200 and isinstance(ulim, dict) and ulim.get("id") == "muse-glimmer-1.5", f"{uh} {ulim}")
        utf8_hdr = [(b"authorization", ("Bearer " + "klucz-żółć").encode("utf-8"))]
        sent = raw_asgi(r_app_u, utf8_hdr, path="/v1/models")
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("non-ASCII router /v1/models (summed)", code == 200, f"{code}")
        sent = raw_asgi(r_app_u, utf8_hdr, path="/v1/steering")
        code = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        show("non-ASCII router /v1/steering (proxy)", code == 200, f"{code}")

        # Lifespan passes cleanly through pure ASGI middleware, and /health answers without a key.
        set_key("s3cret")
        started = []
        rt_life = make_router(worker_app)

        async def fake_supervise():
            started.append(True)
            await asyncio.sleep(60)

        rt_life.supervise = fake_supervise
        with TestClient(build_router_app(rt_life)) as lc:
            show("router lifespan runs through ASGI middleware",
                 bool(started) and lc.get("/health").status_code == 200)
    finally:
        set_key(old)

    print(f"{len(bad)} cases failed" if bad else "all cases passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
