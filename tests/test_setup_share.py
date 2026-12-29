#!/usr/bin/env python3
"""What the estimates are based on, and results of users: the line in the summary, the question after a start, ./start.sh --share with its measurement, tools/setup/add_result.py.
Every model of capabilities.json in a loop, on made-up computers (tests/setup_fake.py); the server that is measured is a stub in this file. No GPU, no network.
  python3 tests/test_setup_share.py"""
import concurrent.futures
import copy
import getpass
import http.server
import io
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import test_setup_wizard as W  # noqa: E402
from tools.setup import add_result as A, choices, share, sizing, starts  # noqa: E402

F, MODELS = W.F, choices.MODELS
MACHINES = ("1x8:32", "1x12:64", "1x24:64", "2x16:64", "2x24:128", "2x32:128", "3x24:256", "4x16:256")
n = bad = 0
LOCK = threading.Lock()


def check(what, ok, more=""):
    global n, bad
    with LOCK:
        n += 1
        bad += not ok
    if not ok:
        print("FAIL ", what, str(more)[-1500:], flush=True)


def flat(t):
    return re.sub(r"\s+", " ", t)


def setup(key, text, mine=None):
    s = choices.Setup(key, dict(F.machine(text), p2p=True), "", dict(mine or {}))
    return s, s.plan()


def basis(s, p, data=None):
    return starts.basis(s.key, s.cards(), s.choice(), p, data)


# ------------------------------------------------------------------------------------------------ the line about the source
DATA = starts.load()
check("the file of starts is there", len(DATA["starts"]) >= 73 and DATA["card"] == "RTX 3090")
for key in MODELS:
    rows = [x for x in DATA["starts"] if x["model"] == key]
    for text in MACHINES:
        s, p = setup(key, text)
        line, new = basis(s, p)
        k, gb = len(s.cards()), starts.size(s.cards()[0])
        same = [x for x in rows if len(x["cards"]) == k and not x.get("held") and not x.get("issue") and all(round(c["total_mb"] / 1024) == gb for c in x["cards"])]
        held = [x for x in rows if len(x["cards"]) == k and x.get("held") and all(round(c["total_mb"] / 1024) == gb for c in x["cards"])]
        at = f"{key} on {text}"
        if gb == 24 and same:
            check(f"{at}: the count is the one of the file", f"checked against {len(same)} real start{'s' * (len(same) != 1)} of this model on {'one' if k == 1 else f'{k} x'} RTX 3090" in line, line)
        else:
            check(f"{at}: no such cards: said, and new", new == "cards" and "is known yet" in line, line)
            check(f"{at}: what it is held against instead", f"{len(held)} real start" in line and f"held to {gb} GB" in line if held else "it can be off. The nearest: " in line, line)
        check(f"{at}: two lines", len(W.talk.flow(line, 2).split("\n")) <= 2, line)
    # other cards of the same size, an empty file, results of users
    s, p = setup(key, f"{MODELS[key]['needs']['cards'][0]}x24:256")
    k = len(s.cards())
    for c in s.hw["cards"]:
        c["name"] = "RTX 4090"
    line, new = basis(s, p)
    check(f"{key}, the same number of 24 GB cards of another kind", new == "cards" and "RTX 4090 is known yet" in line and "with as much memory (RTX 3090)" in line, line)
    check(f"{key}, nothing known", basis(s, p, {"starts": []} | {"x": 1}) == ("Estimate. No start of this model is known yet, so it can be off.", "cards"), basis(s, p, {"starts": [], "x": 1}))
    mine = dict(model=key, version="2.7.3", issue=5, cards=[dict(name="RTX 4090", total_mb=24564, free_mb=None, display=False)] * k, choice=s.choice(), real=dict(ctx=p["ctx"], pool=p["pool_tokens"]), ram_total_gb=250)
    line, new = basis(s, p, {"card": "RTX 3090", "ram_total_gb": 250, "starts": rows + [mine]})
    check(f"{key}, one start of a user on such cards", "checked against 1 real start" in line and "(from users)" in line and "with settings like these" in line and not new, (line, new))
    s.mine["max_ctx"] = 32768
    check(f"{key}, a length is no other setting", basis(s, s.plan(), {"card": "RTX 3090", "starts": rows + [mine], "ram_total_gb": 250})[1] == "")
    can = MODELS[key]["can"]
    if "images" in can:
        s.mine["vision"] = 0 if can["images"]["d"] == "on" else 1
        line, new = basis(s, s.plan(), {"card": "RTX 3090", "starts": [mine], "ram_total_gb": 250})
        check(f"{key}, images: another setting", new == "settings" and "but with other settings" in line, line)
s, p = setup("qwen27", "3x24:256")
s.hw["cards"][1]["name"] = "RTX PRO 6000 Blackwell Max-Q Workstation Edition"
check("a mixture of cards, a long name", "cards like yours" in basis(s, p)[0], basis(s, p)[0])
with tempfile.TemporaryDirectory() as d:
    for what, text in (("no file", None), ("no JSON", "{"), ("a list", "[]"), ("other types", '{"starts": 5}')):
        if text is not None:
            with open(d + "/s.json", "w") as f:
                f.write(text)
        check(f"starts.json: {what}: counts as empty", starts.load(d + "/s.json") == {"starts": []})


# ------------------------------------------------------------------------------------------------ a server to measure
class Stub(http.server.ThreadingHTTPServer):
    """answers as our server does; jobs: conversations of somebody else; asked: the prompts"""
    daemon_threads = True

    def __init__(self, name, ctx, port=0):
        self.name, self.ctx, self.jobs, self.asked, self.others, self.monitor, self.broken, self.lock = name, ctx, 0, [], 0, True, False, threading.Lock()
        super().__init__(("127.0.0.1", port), Answer)
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Answer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        s = self.server
        if self.path == "/v1/models":
            return self.send(200, {"data": [{"id": s.name, "max_model_len": s.ctx}]})
        if self.path == "/props":
            return self.send(200, {"metrics_port": s.port if s.monitor else 0})
        if self.path == "/api/stats":
            return self.send(200, {"jobs": [{}] * s.jobs, "session": {"requests": len(s.asked) + s.others}})
        self.send(404, {})

    def do_POST(self):
        s, b = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with s.lock:
            s.asked.append(b)
        if s.broken:
            return self.send(500, {"error": "a secret of the server: /home/somebody"})
        words = len(b["messages"][0]["content"].split())
        x = [{"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"reasoning_content": "hm"}}]}, {"choices": [{"delta": {"content": "x"}}]}, {"choices": [], "usage": {"prompt_tokens": words * 3, "completion_tokens": b["max_tokens"], "prompt_tokens_details": {"cached_tokens": 0}}}]
        self.send_response(200)
        self.end_headers()
        for i in x:
            time.sleep(0.03)
            self.wfile.write(b"data: " + json.dumps(i).encode() + b"\n\n")
            self.wfile.flush()


def free_port():
    with socket.socket() as x:
        x.bind(("127.0.0.1", 0))
        return x.getsockname()[1]


def block(out):
    """what stands between the two lines, as somebody copies it"""
    p = [x for x in re.split(r"^-{70,}$", out, flags=re.M)]
    return p[1] if len(p) == 3 else ""


SECRET = [getpass.getuser(), socket.gethostname().split(".")[0], os.path.expanduser("~"), F.REAL, "GPU-", "served", "qengine_setup"]


def private(t, *more):
    return [x for x in [*SECRET, *more] if x and len(x) > 2 and re.search(r"(?<![\w-])" + re.escape(x) + r"(?![\w-])", t)]


def wide(out):
    return [x for x in W.screen_lines(out) if len(x) > 80 and not re.search(r"\S{45,}", x)]


def where_it_fits(key):
    return next(t for t in ("2x24:128", "3x24:256", "4x24:256") if (lambda s, p: p["fits"])(*setup(key, t)) and int(t[0]) >= MODELS[key]["needs"]["cards"][0])


# every model: a start through the wizard, the question, --share with the measurement (side by side), then add_result, and the next summary counts it
def shared(key):
    """-> (the text that --share printed, the computer)"""
    m = MODELS[key]
    text = where_it_fits(key)
    s, p = setup(key, text)
    port = free_port()
    with W.Computer(text, "p2p") as c:
        pc = json.load(open(c.top + "/machine.json"))
        for x in pc["cards"]:
            x["name"] = "RTX 4090"
        json.dump(pc, open(c.top + "/machine.json", "w"))
        with open(c.top + "/used", "w") as f:
            json.dump([[x["index"], round(v - 0.4, 1)] for x, v in zip(s.cards(), p["vram_gb"])], f)
        with open(c.top + "/pool", "w") as f:
            f.write(str(int(p["pool_tokens"] * 1.02)))
        rc, out = c.talk(W.answers({"Which model?": m["build"]}), "--port", str(port))
        t = flat(out)
        check(f"{key}: the summary says what the estimate is based on", "RTX 4090 is known yet; checked against" in t, out[-6000:-3500])
        check(f"{key}: a new kind of card: what came, and the question", rc == 0 and "First known start on such cards: one conversation" in t and "Would you share it?" in t and "--share no" in t, (rc, out[-3500:]))
        part = out[out.find("  First known"):].split("\n\n")[0]
        check(f"{key}: the question is short", len(part.split("\n")) <= 5 and not wide(out), part)
        rc, out = c.talk(W.ENTER)
        check(f"{key}: asked once only", rc == 0 and "Would you share it?" not in out, out[-2500:])
        rc, out, err = c.plain("--share")
        r0 = A.read(block(out).encode()) if block(out) else {}
        check(f"{key}: without a server: the result without speeds", rc == 0 and "does not run now" in out and r0 and "speed" not in r0 and "Nothing was sent" in out, (rc, out, err))
        stub = Stub(json.load(open(c.top + "/home/.cache/qengine/last-start.json"))["model"]["served_name"], p["ctx"], port)
        stub.ctx = json.load(open(c.top + "/home/.cache/qengine/last-start.json"))["took"]["context"]
        rc, out = c.talk(W.answers({"Measure how fast": "y"}), "--share", stop=False)
        r = A.read(block(out).encode()) if block(out) else {}
        check(f"{key}: --share with the measurement", rc == 0 and {"code", "prose", "four", "first_ms"} <= set(r.get("speed", {})) and ("read" in r["speed"]) == (stub.ctx >= share.READ_CTX), (rc, out))
        check(f"{key}: 80 columns, no question longer than 24 lines", not wide(out) and max(len(x.split("\n")) for x in re.findall(r"^\S[^\n]*\?\n.*?\]:", out, re.S | re.M)) <= 24, wide(out))
        check(f"{key}: nothing private", not private(out, c.top, c.root, stub.name), private(out, c.top, c.root, stub.name))
        check(f"{key}: the real values are those of the start", r and r["model"] == key and r["real"]["pool"] == int(p["pool_tokens"] * 1.02) and r["real"]["vram"] == [round(v - 0.4, 1) for v in p["vram_gb"]] and r["qengine"] and len(r["cards"]) == len(s.cards()), r)
        check(f"{key}: the estimate is the one of the setup", r and abs(r["estimate"]["pool"] / p["pool_tokens"] - 1) < 0.08 and abs(r["estimate"]["ctx"] / p["ctx"] - 1) < 0.08, (r and r["estimate"], p["pool_tokens"], p["ctx"]))
        prompts = [x["messages"][0]["content"] for x in stub.asked]
        check(f"{key}: the prompts are the fixed ones, greedy", all(x["temperature"] == 0 for x in stub.asked) and all(x in prompts for x in (*share.CODE, *share.PROSE, *share.FOUR)), prompts)
        url = re.search(r"^https://github\.com/bpx03/QEngine/issues/new\?template=results\.yml&\S+$", out, re.M)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url[0]).query) if url else {}
        check(f"{key}: the link holds the same result", url and len(url[0]) <= share.LINK_MAX and A.read(q["result"][0].encode()) == r, url and url[0])
        stub.shutdown()
    return block(out), pc


with concurrent.futures.ThreadPoolExecutor(len(MODELS)) as pool:
    TEXTS = dict(zip(MODELS, pool.map(shared, MODELS)))
with tempfile.TemporaryDirectory() as tmp:
    base = tmp + "/starts.json"
    shutil.copy(starts.FILE, base)
    for i, (key, m) in enumerate(MODELS.items()):
        given, pc = TEXTS[key]
        err_, sys.stderr, out_, sys.stdout = sys.stderr, io.StringIO(), sys.stdout, io.StringIO()
        try:
            with open(tmp + "/issue.md", "w") as f:
                f.write("### Output of ./start.sh --share\n\n" + given.replace("\n", "\r\n") + "\n\n### Anything else?\n\n_No response_\n")
            rc, told, table = A.main([tmp + "/issue.md", "--issue", str(100 + i)], base), sys.stderr.getvalue(), sys.stdout.getvalue()
        finally:
            sys.stderr, sys.stdout = err_, out_
        check(f"{key}: add_result takes it, shows the difference, prints the page", rc == 0 and "off by" in told and "will fail" not in told and f"issues/{100 + i})" in table and "RTX 4090" in table, (rc, told, table[-600:]))
        after = starts.load(base)
        x, h = after["starts"][-1], dict(pc, p2p=True)
        t = choices.Setup(key, h)
        line, new = starts.basis(key, t.cards(), t.choice(), t.plan(), after)
        check(f"{key}: the setup counts it", "checked against 1 real start of this model on" in line and "from users" in line and not new, line)
        check(f"{key}: the test of the estimates would take it", A.within(sizing.plan(key, starts.computer(x, after), x["choice"]), x["real"], m["size_facts"].get("lent")))
    page = A.page(starts.load(base))
    check("the page: every table row has the columns of its head", all(a.count("|") == b.count("|") for t in re.findall(r"(?:^\|.*\n?)+", page, re.M) for a, b in zip(t.strip().split("\n"), t.strip().split("\n")[1:])), page)
    check("the page: every model, users marked", all(f"## {m['name']}" in page for m in MODELS.values()) and page.count("From users:") == len(MODELS) and "nobody has sent one" not in page)
    raw = os.path.join(tmp, "audit", "glimmer", "a")                # my own starts, from the raw data of audit.py: RAM without the store of waiting conversations, and what lies in RAM where something does
    os.makedirs(raw)
    pc3 = dict(sizing.made_up("3x24:256"), p2p=True)
    def mine(key, **more):
        x = dict(model=key, case="recommended, 3 cards", choice={"cards": "0,1,2", "max_seqs": 4, "free_vram": "1,1,1"}, time="2026-12-29T00:00:00", computer=pc3, bad=[], pool=700000, context=262144,
                 asked=dict(server_cards={"0": 23.4, "1": 21., "2": 23.4}, server_ram=84.2, waiting=70., limit=None, to_come=0.))
        with open(os.path.join(raw, "raw.json"), "w") as f:
            json.dump(dict(x, **more), f)
        return A.from_audit(os.path.join(tmp, "audit"), "2.7.3", dict(DATA, starts=list(DATA["starts"])))
    t, u = A.page(mine("glimmer")), A.page(mine("flash"))
    check("my starts: RAM, cards, context", "| 3 | **as the setup recommends** | 14 GB | 23 / 21 / 23 GB | 262K | 700K |" in t and "lie on the cards" in t, t[:3000])
    check("my starts: what lies in RAM, only where something does", "What lies in RAM" in u and "part of the model (about " in u and "What lies in RAM" not in t, u[:3000])
    check("my starts: a new audit replaces the one before", len(A.from_audit(os.path.join(tmp, "audit"), "2.7.4", mine("flash"))["starts"]) == len([s for s in DATA["starts"] if not s.get("audit")]) + 1)
    try:
        mine("glimmer", bad=["17 x 23"])
        check("my starts: one that failed is refused", False)
    except A.Refused as ex:
        check("my starts: one that failed is refused", "17 x 23" in str(ex), ex)
    check("the file keeps its form", open(starts.FILE).read() == json.dumps(starts.load(), indent=1))


# ------------------------------------------------------------------------------------------------ --share when something is in the way
def started(key="glimmer", text="1x24:64", *flags, args=()):
    c = W.Computer(text, *flags)
    port = free_port()
    c.plain(MODELS[key]["build"], "--yes", "--port", str(port), *args, stop=True)
    f = c.top + "/home/.cache/qengine/last-start.json"
    return c, port, (json.load(open(f)) if os.path.exists(f) else None)


with W.Computer("1x24:64") as c:
    rc, out, err = c.plain("--share")
    check("--share without a start", rc == 1 and "no start yet" in flat(err) and "Traceback" not in err, (rc, out, err))
    os.makedirs(c.top + "/home/.cache/qengine", exist_ok=True)
    for text in ("", "[]", "{", '{"state": "ready"}', '{"state": "ready", "took": {"context": 5}, "model": {"key": "gone"}}', '{"state": "ready", "took": {"context": 5}, "model": 7}', '{"state": "starting", "model": {"key": "glimmer"}}'):
        with open(c.top + "/home/.cache/qengine/last-start.json", "w") as f:
            f.write(text)
        rc, out, err = c.plain("--share")
        check(f"--share with a broken file of the start ({text[:40]})", rc == 1 and "Traceback" not in err and len(err) > 40, (rc, err))
c, port, d = started("glimmer", "1x24:64", "bad-start")
with c:
    rc, out, err = c.plain("--share")
    check("--share after a failed start: --report is for that", rc == 1 and d["state"] == "failed" and "The last start failed" in flat(err) and "--report" in err, (rc, out, err))
c, port, d = started("mistral5", "3x24:256", args=("--max-ctx", "1M", "--kv-place", "ram", "--kv-pool", "20GB", "--idle-ram", "40", "--free-vram", "1,1,2", "--host", "0.0.0.0", "--reasoning-effort", "low"))
with c:
    rc, out, err = c.plain("--share")
    r = A.read(block(out).encode())
    check("the user's options come back in the common names", r["choice"] == {"free_vram": "1,1,2", "max_ctx": 1048576, "kv_place": "ram", "kv_pool": "20GB", "idle_ram": 40.0, "max_seqs": 4, "reasoning_effort": "low"} and all(x in flat(out) for x in ("`--kv-pool 20GB`", "`--idle-ram 40`", "`--max-ctx 1M`")), (r["choice"], out))
    check("no address, no port", "0.0.0.0" not in out and str(port) not in out)
    name = d["model"]["served_name"]
    stub = Stub(name, d["took"]["context"], port)
    rc, out, err = c.plain("--share")
    check("no terminal: not measured, and said", rc == 0 and not stub.asked and "There is no terminal here" in out and "speed" not in A.read(block(out).encode()), (rc, out, err))
    rc, out = c.talk(W.answers({"Measure how fast": "n"}), "--share", stop=False)
    check("'n': not measured", rc == 0 and not stub.asked and "speed" not in A.read(block(out).encode()), out)
    rc, out = c.talk(W.answers({"Measure how fast": "q"}), "--share", stop=False)
    check("'q': the end, nothing was sent", rc == 0 and "Nothing was sent" in out and not block(out) and not stub.asked, out)
    stub.jobs = 1
    rc, out = c.talk(W.ENTER, "--share", stop=False)
    check("the server is busy: no question, no measurement", rc == 0 and "answering somebody" in flat(out) and "Measure how fast" not in out and not stub.asked and block(out), out)
    stub.jobs, stub.others = 0, 0
    class Grows(list):
        def append(self, x):
            super().append(x)
            stub.others += 1
    stub.asked = Grows()
    rc, out, err = c.plain("--share", "--yes")
    check("somebody else asks meanwhile: the numbers are left out", rc == 0 and stub.asked and "Somebody else used" in flat(out) and "speed" not in A.read(block(out).encode()), out)
    stub.asked, stub.others, stub.monitor = [], 0, False
    rc, out, err = c.plain("--share", "--yes")
    check("--yes measures without a question; a server without its monitor, too", rc == 0 and stub.asked and "speed" in A.read(block(out).encode()), (rc, out, err))
    stub.broken = True
    rc, out, err = c.plain("--share", "--yes")
    check("a server that refuses: said, the result stays, nothing of its words is shown", rc == 0 and "did not work" in out and "secret" not in out + err and block(out), (rc, out, err))
    stub.broken, stub.name, stub.asked = False, "another", []
    rc, out, err = c.plain("--share", "--yes")
    check("another server on that port is not measured", rc == 0 and not stub.asked and "does not run now" in flat(out), out)
    stub.shutdown()
    # a folder and a file with names of their own
    d["model"]["folder"], d["settings"]["steer"].update(value="my-secret-vector.gguf", by="user"), d["settings"]["drafts"].update(value="annas-drafter", by="user"), d["settings"]["disk_cache"].update(value="annas-cache", by="user")
    d["model"]["folder"], d["model"]["served_name"], d["warnings"] = "annas-model", "annas-name", ["/home/" + "anna/x"]
    with open(c.top + "/home/.cache/qengine/last-start.json", "w") as f:
        json.dump(d, f)
    rc, out, err = c.plain("--share")
    r = A.read(block(out).encode())
    check("names of files and folders become 'own'", rc == 0 and "anna" not in out and "secret-vector" not in out and (r["choice"]["steer"], r["choice"]["drafts"], r["choice"]["disk_cache"], r["version"]) == ("own",) * 4 and "a copy of its own" in out, (rc, out, err))
with W.Computer("2x24:64") as c:
    rc, out, err = c.plain("--share", "no")
    rc2, out2 = c.talk(W.answers({"Which model?": "flash-next"}))
    check("--share no: never asked again", rc == 0 and "will not ask" in out and rc2 == 0 and "Would you share" not in out2 and c.kept()["share"]["never"] is True, (rc, out, out2[-2500:]))
with W.Computer("3x24:256", "less") as c:
    rc, out = c.talk(W.answers({"Which model?": "mistral5"}))
    check("less than estimated on known cards: both values, and the question", rc == 0 and "other values than estimated: one conversation 131K (estimate 262K)" in flat(out) and "Would you share it?" in out, out[-3500:])
with W.Computer("1x24:64") as c:
    s, p = setup("glimmer", "1x24:64")
    with open(c.top + "/pool", "w") as f:
        f.write(str(p["pool_tokens"]))
    rc, out = c.talk(W.answers({"Which model?": "glimmer"}))
    check("known cards, known settings, as estimated: no question", rc == 0 and "Would you share" not in out and "other values" not in out, out[-3500:])
    c.plain("--share")
    check("after sharing the model is remembered", c.kept()["share"]["asked"] == ["glimmer"], c.kept())


# ------------------------------------------------------------------------------------------------ what strangers send
def result(key="qwen4"):
    lo = MODELS[key]["needs"]["cards"][0]
    p = sizing.plan(key, sizing.made_up(f"{lo}x24:256"), {})
    return {"schema": 1, "qengine": "2.7.3", "build": "0123abc", "system": "Linux", "model": key, "version": (MODELS[key]["can"].get("checkpoint", {}).get("options") or [[""]])[0][0], "driver": "615.71.09", "p2p": "yes" if lo > 1 else None,
            "cards": [{"name": "RTX 4090", "arch": "8.9", "total_mb": 24564, "free_mb": 24000, "display": False, "pcie": "4.0 x16"} for _ in range(lo)], "ram_gib": 251.2, "cpu": "AMD Ryzen 9 5950X 16-Core Processor", "threads": 32, "choice": {},
            "estimate": {"ctx": p["ctx"], "pool": p["pool_tokens"], "vram": p["vram_gb"], "ram": p["ram_gb"]}, "real": {"ctx": p["ctx"], "pool": p["pool_tokens"], "seqs": 8, "kv_place": "vram", "vram": p["vram_gb"], "ram": 20.0}}


def issue(d, before="", after=""):
    return (before + "\n```json\n" + (d if isinstance(d, str) else json.dumps(d)) + "\n```\n" + after).encode()


def refused(raw):
    """the reason, or "" when it is taken; any other exception is a failure of the test"""
    try:
        A.read(raw)
        return ""
    except A.Refused as ex:
        return str(ex)


for key in MODELS:
    check(f"{key}: a plain result is taken", refused(issue(result(key))) == "", refused(issue(result(key))))
good = result()
check("text around it is ignored", refused(issue(good, "<script>alert(1)</script> @everybody", "| a | b |")) == "")
HOSTILE = ("<script>alert(1)</script>", "RTX 3090 | x |", "RTX 3090](http://evil.example)", "RTX 3090\n# Big", "RTX 3090 `rm -rf`", "RTX 3090 www.evil.example", "@bpx03 RTX 3090", "RTX 3090 <!--", "RTX " + "3" * 500, "", "RTX 3090\u202e", "RTX \u0663\u0660\u0669\u0660", "../../etc/passwd 1", None, 5, [], {}, True)
places = {"cards.0.name": HOSTILE, "cards.0.pcie": [x for x in HOSTILE if x != ""], "cards.0.arch": HOSTILE, "driver": HOSTILE, "qengine": HOSTILE, "build": [x for x in HOSTILE if x != ""], "system": HOSTILE, "version": HOSTILE, "cpu": [x for x in HOSTILE if x != ""] + ["Intel http://x", "somebody"],
          "model": [*HOSTILE, "gpt-5", "__class__", "qwen4 "], "p2p": [*[x for x in HOSTILE if x is not None], "maybe"], "real.kv_place": HOSTILE, "schema": ["1", 1.0, True, None, 2, -1],
          **{k: ["1", None, True, -1, 0, 1.5, 10 ** 400, [1], {}] for k in ("real.ctx", "real.pool", "threads", "real.seqs", "cards.0.total_mb")}, **{k: ["1", True, -1, 10 ** 400, 1e308, [], {}] for k in ("real.ram", "ram_gib", "estimate.ram", "estimate.ctx")},
          "real.vram": [None, "x", [None], ["1"], [-1], [True], [1] * 99, [1, 2], [900.0]], "cards": [None, [], {}, [1], good["cards"] * 9], "choice": [None, [], {"max_ctx": "1M"}, {"max_ctx": -5}, {"kv_bits": 8}, {"kv_bits": "77"}, {"free_vram": "1;rm"}, {"free_vram": 1}, {"kv_pool": "<b>"}, {"kv_pool": -1},
          {"steer": "x.gguf"}, {"drafts": "../x"}, {"split": "9" * 99}, {"vision": True}, {"host": "0.0.0.0"}, {"checkpoint": "a"}, {"reasoning_effort": "<b>"}, {"disk_cache": "/home/x"}, {"idle_ram": -1}, {"max_seqs": 0}],
          "speed": [None, [], {"code": "fast"}, {"code": -1}, {"code": 1e9}, {"other": 1}, {"read": 5.0}, {"first_ms": 1.5}]}
taken = []
for place, values in places.items():
    for v in values:
        d = copy.deepcopy(good)
        at, *rest = place.split(".")
        o, k = d, at
        for x in rest:
            o = o[int(k)] if isinstance(o, list) else o[k]
            k = x
        o[int(k) if isinstance(o, list) else k] = v
        why = refused(issue(d))
        if not why or "Traceback" in why or isinstance(v, str) and len(v) > 5 and v in why:
            taken.append((place, v, why))
check(f"hostile values in {len(places)} fields: every one refused with a reason that does not repeat it", not taken, taken)
for place in [k for k in good]:
    d = {k: v for k, v in good.items() if k != place}
    check(f"without {place}: refused", refused(issue(d)))
for what, raw, why in (("nothing", b"", "one block"), ("no block", b"hello", "one block"), ("two blocks", issue(good) + issue(good), "has 2"), ("huge", issue(good, "x" * 70000), "longer"), ("not UTF-8", b"\xff\xfe" + issue(good), "UTF-8"), ("half a block", issue(json.dumps(good)[:300]), "not JSON"),
                       ("a list", issue("[1]"), "schema"), ("deep", issue("[" * 30000), "nested"), ("a huge number", issue(json.dumps(good).replace("251.2", "9" * 6000)), ""), ("NaN", issue(json.dumps(good).replace("251.2", "NaN")), "number"), ("Infinity", issue(json.dumps(good).replace("251.2", "1e999")), "number"),
                       ("a field twice", issue(json.dumps(good).replace('"schema": 1', '"schema": 1, "schema": 1')), "twice"), ("an unknown field", issue(dict(good, evil="<b>")), "fields that no result has"), ("more memory than the card has", issue(dict(good, real=dict(good["real"], vram=[30.0]))), "more than the card has"),
                       ("more RAM than there is", issue(dict(good, real=dict(good["real"], ram=900.0))), "more than the computer"), ("a pool smaller than a conversation", issue(dict(good, real=dict(good["real"], pool=1000))), "smaller"), ("three cards too many", issue(dict(good, cards=good["cards"] * 6)), "cards")):
    got = refused(raw)
    check(f"{what}: refused", got and why in got, got)
r = random.Random(3)
crashed = []
for _ in range(3000):   # any change of the text: refused or taken, never another exception, and what is taken can be computed and shown
    raw = bytearray(issue(good))
    for _ in range(r.randint(1, 4)):
        raw[r.randrange(len(raw))] = r.choice(b'0123456789"{}[],:-ex <|`\n')
    try:
        d = A.read(bytes(raw))
        s = A.start_of(d, 1)
        A.difference(s, DATA)
        t = A.page({**DATA, "starts": [s]})
        if re.search(r"<(?!!--)|\]\((?!https://github\.com/bpx03/|#[a-z0-9-]+\)|\.\./README\.md\)|kv-cache\.md\))", t):
            crashed.append(t)
    except A.Refused:
        pass
    except Exception as ex:
        crashed.append((repr(ex), bytes(raw)))
check("3000 damaged results: no crash, no markup in the page", not crashed, crashed[:1])
with tempfile.TemporaryDirectory() as tmp:
    base = tmp + "/starts.json"
    shutil.copy(starts.FILE, base)
    A.add(good, 7, base)
    before = open(base).read()
    for what, d, k in (("the same issue", dict(good, ram_gib=99.0), 7), ("the same result in another issue", good, 8)):
        try:
            A.add(d, k, base)
            check(f"{what}: refused", False)
        except A.Refused as ex:
            check(f"{what}: refused", "already" in str(ex), ex)
    check("a refused result changes nothing", open(base).read() == before)
    p = subprocess.run([sys.executable, os.path.join(F.REAL, "tools/setup/add_result.py")], input=issue(good), capture_output=True)
    check("the program with stdin and without --issue: looks only", p.returncode == 0 and b"Nothing was added" in p.stderr and not p.stdout, p)
    p = subprocess.run([sys.executable, os.path.join(F.REAL, "tools/setup/add_result.py"), "--issue", "3"], input=b"hello", capture_output=True)
    check("the program refuses with exit code 1", p.returncode == 1 and p.stderr.startswith(b"Refused: ") and not p.stdout, p)
check("the file of this copy is as it was", starts.load() == DATA)

form = open(os.path.join(F.REAL, ".github/ISSUE_TEMPLATE/results.yml"), encoding="utf-8").read()
check("the form has the field that the link fills in", re.search(r"^    id: result$", form, re.M) and share.FORM.endswith("template=results.yml"), form)
print(f"test_setup_share: {n - bad} of {n} checks passed, {len(MODELS)} models")
sys.exit(bool(bad))
