"""CPU test [q4-mixrep]: mixed replica sets behind the --replicas router (server/replica.py): layout parsing, the choice
of the TP2 cards (peer access, not the desktop card; nvidia-smi rows joined to CUDA ordinals by UUID), placement by the
estimated time to the first token (capacity weights: TP2 3/4 of short streams; agent conversations with a shared tools +
system head spread over the workers; a held conversation stays unless moving is clearly faster), shared-head detection,
the context fit (conservative size, 400 context_length_exceeded handed to a larger context), image / down-worker
fallback, the hand-over only before a worker accepted the request, readiness of a mixed set and the worker watch loop,
merged /v1/models / /props / monitoring (worker identity, energy, peaks), the 3-card default rule (app.mixed_default /
replica_layout), and that N one-card replicas keep the old basics. One section per review finding.
No GPU, no model files. QE_TEST_SERVER_DIR=<dir> runs it against another server/ directory (e.g. the pre-fix one).
Usage: python3 tests/test_replica_mixed.py"""
import collections
import os
import sys
import threading
import time
import traceback
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.environ.get("QE_TEST_SERVER_DIR") or os.path.join(ROOT, "server"))
import replica  # noqa: E402

fails = []


def check(c, what):
    print(("PASS " if c else "FAIL ") + what)
    if not c:
        fails.append(what)


def section(name):
    """run a test section; an exception in it (e.g. a missing function before the fix) is one FAIL"""
    def deco(f):
        try:
            f()
        except Exception as ex:  # noqa
            check(False, f"{name}: raised {ex!r}")
            traceback.print_exc(limit=2)
        return f
    return deco


def raises(f, *a):
    try:
        f(*a)
    except ValueError:
        return True
    return False


A = types.SimpleNamespace


def router(sizes, ctx=None):
    rt = replica.Router.__new__(replica.Router)
    n = len(sizes)
    rt.n, rt.sizes = n, list(sizes)
    rt.weight = replica.weights_of(sizes, {})
    rt.max_prompt = list(ctx) if ctx else [float("inf")] * n
    rt.limits = [None] * n
    rt.up, rt.load, rt.newconv, rt.served = [True] * n, [0] * n, [0] * n, [0] * n
    rt.keys, rt.sticky, rt.moves, rt.vision_ok = collections.OrderedDict(), 0, 0, [True] * n
    rt.kids = collections.OrderedDict()
    rt.procs, rt.start_fail, rt.restarts = [None] * n, [0] * n, [0] * n
    rt.cards = ["0,2", "1"][:n] if sizes[0] == 2 else [str(i) for i in range(n)]
    rt.peak, rt.slots_peak = 0.0, 0
    return rt


def chain(conv, chars, turns=3):
    """a conversation's chain: hashes conv/0.., the last one at `chars` characters"""
    return [((conv + str(k)).encode(), int(chars * (k + 1) / turns)) for k in range(turns)]


def fill(rt, c):
    """c new conversations, each stays in flight: the split"""
    for k in range(c):
        r, _ = rt.route(chain(f"fill{c}-{k}-", 500))
        rt.load[r] += 1
    return list(rt.load)


def agent_body(conv, system_chars=30000, tools_chars=9000, anthropic=False, extra=""):
    tools = [{"type": "function", "function": {"name": f"t{i}", "description": "d" * (tools_chars // 10),
                                               "parameters": {}}} for i in range(10)]
    sysp = "You are a coding agent. " + "rule " * (system_chars // 5)
    user = {"role": "user", "content": f"task {conv}: fix the bug {extra}"}
    if anthropic:
        return {"system": sysp, "tools": tools, "messages": [user]}
    return {"tools": tools, "messages": [{"role": "system", "content": sysp}, user]}


@section("layouts")
def _():
    P = replica.parse_replicas
    check(P("", 3) == [] and P("0", 3) == [] and P("off", 3) == [] and P("1", 3) == [], "off values -> []")
    check(P("auto", 3) == [1, 1, 1] and P("2", 3) == [1, 1], "N / auto: one-card replicas as before")
    check(P("mixed", 3) == [2, 1] and P("mixed", 4) == [2, 1, 1], "mixed = TP2 + one card per other card")
    check(P("2+1", 3) == [2, 1] and P("1+2", 3) == [2, 1] and P("2+2", 4) == [2, 2], "a+b layouts, biggest first")
    check(raises(P, "mixed", 2) and raises(P, "2+2", 3) and raises(P, "x", 3) and raises(P, "2+0", 3) and raises(P, "4", 3),
          "refused: mixed on 2 cards, more cards than --devices, junk, a 0-card worker")


@section("p2p + card choice")
def _():
    topo = (" \x1b[4mGPU0\tGPU1\tGPU2\t\x1b[0m\n GPU0\tX\tOK\tOK\t\n GPU1\tOK\tX\tNS\t\n GPU2\tOK\tNS\tX\t\n\nLegend:\n")
    p2p = replica.parse_p2p(topo)
    check(p2p[("0", "1")] and p2p[("0", "2")] and not p2p[("1", "2")] and ("0", "0") not in p2p, "topo -p2p r parsed")
    box = {"0": {"used": 15, "total": 24576}, "1": {"used": 1739, "total": 24576}, "2": {"used": 2, "total": 24576}}
    allok = {(a, b): True for a in "012" for b in "012" if a != b}
    g, why = replica.choose_cards([2, 1], ["0", "1", "2"], box, allok)
    check(g == [["0", "2"], ["1"]] and "GPU 1" in why, f"our box: TP2 on 0+2, GPU1 (desktop) alone ({why})")
    g, _ = replica.choose_cards([2, 1], ["0", "1", "2"], {}, {})
    check(g == [["0", "1"], ["2"]], "no information: the --devices order")
    g, _ = replica.choose_cards([2, 1], ["0", "1", "2"], {}, {**allok, ("0", "1"): False, ("1", "0"): False})
    check(g == [["0", "2"], ["1"]], "a pair without peer access is avoided")
    g, _ = replica.choose_cards([2, 1], ["0", "1", "2"], {"0": {"used": 900, "total": 24576}}, allok)
    check(g == [["1", "2"], ["0"]], "the desktop on GPU0: TP2 on 1+2")


@section("M3 card order by UUID")
def _():
    # nvidia-smi (PCI order): 0 = 3090 B (desktop), 1 = 4090 A, 2 = 3090 C; CUDA (fastest first): A, B, C
    rows = [("0", "GPU-b", "RTX 3090", 1800.0, 24576.0), ("1", "GPU-a", "RTX 4090", 10.0, 24564.0),
            ("2", "GPU-c", "RTX 3090", 5.0, 24576.0)]
    smi_p2p = {("0", "1"): True, ("1", "0"): True, ("0", "2"): True, ("2", "0"): True, ("1", "2"): False, ("2", "1"): False}
    info, p2p, why = replica.map_cards(rows, ["GPU-a", "GPU-b", "GPU-c"], False, smi_p2p)
    check(info["0"]["name"] == "RTX 4090" and info["1"]["used"] == 1800.0 and info["GPU-c"]["name"] == "RTX 3090",
          "CUDA ordinal 0 = the 4090 (nvidia-smi 1), ordinal 1 = the desktop 3090")
    check(p2p[("0", "1")] is True and p2p[("0", "2")] is False and p2p[("1", "2")] is True, "peer matrix in CUDA ordinals")
    g, _ = replica.choose_cards([2, 1], ["0", "1", "2"], info, p2p)
    check(g == [["1", "2"], ["0"]] or g == [["0", "1"], ["2"]], f"TP2 never pairs cards without peer access ({g})")
    info2, _, why2 = replica.map_cards(rows, None, False, smi_p2p)
    check(info2 == {} and "order unknown" in why2, "different models, CUDA list unknown: no information, said why")
    info3, _, _ = replica.map_cards(rows, None, True, smi_p2p)
    check(info3["0"]["used"] == 1800.0, "CUDA_DEVICE_ORDER=PCI_BUS_ID: the nvidia-smi numbers")
    same = [(r[0], r[1], "RTX 3090", r[3], r[4]) for r in rows]
    info4, _, _ = replica.map_cards(same, None, False, smi_p2p)
    check(info4["0"]["used"] == 1800.0, "one card model: the numbers are taken as equal")
    calls = []
    real = replica._nvsmi
    replica._nvsmi = lambda argv, timeout=10.0: calls.append(argv) or ""
    try:
        replica._GPU.clear()
        replica.gpu_info()
        replica.gpu_info()
    finally:
        replica._nvsmi = real
        replica._GPU.clear()
    check(len(calls) == 1, f"nvidia-smi read once per process (nit; {len(calls)} calls)")


@section("weights")
def _():
    check(replica.weights_of([2, 1], {}) == [3.0, 1.0] and replica.weights_of([1, 1, 1], {}) == [1.0, 1.0, 1.0], "default weights")
    check(replica.weights_of([2, 1], {"QE_REPLICA_WEIGHTS": "2,1"}) == [2.0, 1.0], "QE_REPLICA_WEIGHTS")


@section("short streams split by capacity")
def _():
    check(fill(router([2, 1]), 1) == [1, 0], "c=1 -> TP2")
    check(fill(router([2, 1]), 3) == [3, 0], "c=3 -> TP2 (ties to the faster prefill)")
    check(fill(router([2, 1]), 4) == [3, 1], "c=4 -> 3 + 1")
    check(fill(router([2, 1]), 8) == [6, 2], "c=8 -> 6 + 2")
    check(fill(router([2, 1]), 16) == [12, 4], "c=16 -> 12 + 4")


def agents(rt, n, anthropic=False, keep_load=True):
    """n agent conversations (shared tools + system head) arriving one after another, each staying in flight"""
    import collections as _c
    out = _c.Counter()
    for k in range(n):
        ch = replica.prefix_chain(agent_body(k, anthropic=anthropic))
        r, why = rt.route(ch)
        rt.remember(ch, r)
        if keep_load:
            rt.load[r] += 1
        out[r] += 1
    return [out[i] for i in range(rt.n)]


@section("H1 / H2 agent workload")
def _():
    s = agents(router([2, 1]), 8)
    check(s == [6, 2], f"8 agent conversations (OpenAI, 39K-char shared head): 6 + 2, as short streams ({s})")
    s = agents(router([2, 1]), 8, anthropic=True)
    check(s == [6, 2], f"the same with the Anthropic system field: 6 + 2 ({s})")
    s = agents(router([1, 1, 1]), 9)
    check(s == [3, 3, 3], f"3 one-card replicas, 9 agent conversations: 3 / 3 / 3 (H2; {s})")
    rt = router([2, 1])
    agents(rt, 4, keep_load=False)
    ch = replica.prefix_chain(agent_body(99))
    check(rt.route(ch)[1].startswith("new"), "a shared head is no stickiness")
    # a conversation held on r1 of ~50K tokens; the next turn adds ~7K: it stays on r1 (H1 second effect)
    rt = router([2, 1])
    conv = chain("big", 175000, 6)
    rt.remember(conv, 1)
    nxt = conv + [(b"big-next", 175000 + 24500)]
    rt.load = [0, 0]
    r, why = rt.route(nxt)
    check(r == 1 and why.startswith("sticky"), f"50K held on r1 + 7K new: stays on r1 (no 57K re-prefill on TP2) ({why})")
    rt.load = [0, 4]
    r, why = rt.route(nxt)
    check(r == 0 and why.startswith("move"), f"r1 with 4 in flight, TP2 idle: the move is clearly faster ({why})")
    # a short conversation on r1 while TP2 is idle moves (TP2 decode speed for a lone stream)
    rt = router([2, 1])
    c2 = chain("B", 5000)
    rt.remember(c2, 1)
    rt.load = [0, 1]
    r, why = rt.route(c2 + [(b"B-next", 5600)])
    check(r == 0 and why.startswith("move"), f"short conversation, r1 busy, TP2 idle: moves to TP2 ({why})")
    rt.load = [3, 0]
    r, why = rt.route(c2 + [(b"B-next2", 5800)])
    check(r == 1 and why.startswith("sticky"), f"TP2 at 3 in flight: stays on r1 ({why})")


@section("long new prompts")
def _():
    rt = router([2, 1])
    rt.load = [2, 0]
    r, why = rt.route(chain("L", 60000 * 3.5))
    check(r == 0, f"a new 60K-token prompt with TP2 at 2 in flight -> TP2 (prefill 3.2 vs 5.6 s) ({why})")
    rt.load = [12, 0]
    r, why = rt.route(chain("L2", 60000 * 3.5))
    check(r == 1, f"TP2 at 12 in flight: the one-card worker (est. 6.4 vs 6.4 s) ({why})")


@section("H3 context fit")
def _():
    rt = router([2, 1], ctx=[262000, 131000])
    cjk = "漢" * 170000  # ~120K real tokens, 170K chars
    ch = replica.prefix_chain({"messages": [{"role": "user", "content": cjk}]})
    rt.remember(ch, 1)
    r, why = rt.route(ch + [(b"cjk-next", ch[-1][1] + 100)])
    check(r == 0 and "above the context of r1" in why, f"a CJK conversation on r1 that may pass its context -> r0 ({why})")
    rt.up = [False, True]
    r, why = rt.route(ch)
    check(r == 1, "TP2 down: r1 takes it (its 400 says why)")
    rt.up = [True, True]
    r, _ = rt.route(chain("Y", 400000 * 3.5))
    check(r == 0, "above every context: the largest context")


@section("L5 data strings")
def _():
    img = '{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,' + "A" * 400000 + '"}}]}'
    check(replica._text_chars(img) < 4000, "an image URL with data counts ~1K tokens")
    ant = replica._canon({"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                                   "data": "Q" * 300000}}]})
    check(replica._text_chars(ant) < 4000, "an Anthropic image source counts ~1K tokens")
    hexs = replica._canon({"role": "user", "content": "0123456789abcdef" * 12500})
    check(replica._text_chars(hexs) >= 200000, f"a 200K hex dump counts at its length ({replica._text_chars(hexs)})")


@section("down / image / skip")
def _():
    rt = router([2, 1])
    rt.up = [False, True]
    check(rt.route(chain("D", 100))[0] == 1, "TP2 down: the one-card worker serves")
    rt.up = [True, True]
    rt.vision_ok = [False, True]
    check(rt.route([], image=True)[0] == 1, "image: only a worker with a working encoder")
    rt.vision_ok = [True, True]
    check(rt.route(chain("K", 100), skip=[0])[0] == 1 and rt.route(chain("K", 100), skip=[0, 1])[0] is None,
          "skip (hand-over): the next choice, none left -> None")


@section("uniform basics")
def _():
    rt = router([1, 1, 1])
    rt.load = [2, 0, 1]
    check(rt.route(chain("u1", 100))[0] == 1, "uniform: least loaded")
    rt.load, rt.newconv = [0, 0, 0], [2, 0, 1]
    check(rt.route(chain("u2", 100))[0] == 1, "uniform: ties by new conversations")
    cu = chain("u3", 8000)
    rt.remember(cu, 2)
    rt.load = [0, 0, 1]
    r, why = rt.route(cu)
    check(r == 2 and why.startswith("sticky"), f"uniform: stays at one more in flight ({why})")
    rt.load = [0, 0, 2]
    r, why = rt.route(cu)
    check(r != 2 and why.startswith("move"), f"uniform: moves at two more in flight, cheap re-read ({why})")
    cl = chain("u4", 200000)
    rt.remember(cl, 2)
    r, why = rt.route(cl)
    check(r == 2, f"uniform: a long conversation stays at two more in flight (re-read 5.3 s) ({why})")


@section("M4 readiness")
def _():
    rt = router([2, 1])
    rt.up = [False, True]
    rt.start_fail = [1, 0]
    check(not rt.serving_set(), "TP2 failed once and retries: not ready on the one-card worker alone")
    rt.start_fail = [replica.START_TRIES, 0]
    check(rt.serving_set(), "TP2 left off: ready on the one-card worker")
    rt.up, rt.start_fail = [True, False], [0, 1]
    check(rt.serving_set(), "the one-card worker failed a start: ready on TP2")
    ru = router([1, 1])
    ru.up, ru.start_fail = [True, False], [0, 1]
    check(not ru.serving_set(), "uniform: every replica must be up (as before)")


class FakeProc:
    def __init__(self, rc, pid=999999):
        self.rc, self.pid, self.returncode = rc, pid, None

    def poll(self):
        self.returncode = self.rc
        return self.rc


def watch(rt, secs=1.5):
    rt.stopping, rt.server, rt.ready = False, None, False
    rt.exit_code, rt.backoff, rt.up_since = 0, [0.05] * rt.n, [0.0] * rt.n
    rt.spawned = [0.0] * rt.n
    rt.spawn_calls = []
    rt.spawn_one = lambda i: rt.spawn_calls.append(i) or rt.procs.__setitem__(i, FakeProc(None))
    th = threading.Thread(target=rt._watch, daemon=True)
    th.start()
    th.join(secs)
    stopped = rt.stopping
    rt.stopping = True
    th.join(2)
    return stopped


@section("M4 watch loop")
def _():
    rt = router([2, 1])
    rt.procs = [FakeProc(2), FakeProc(None)]
    check(watch(rt) and rt.exit_code == 2, "exit 2 (usage error) during the start: the server stops at once")
    rt = router([2, 1])
    rt.procs = [FakeProc(1), FakeProc(None)]
    stopped = watch(rt)
    check(not stopped and rt.start_fail[0] >= 1 and 0 in rt.spawn_calls, f"exit 1 during the start: retried ({rt.start_fail})")


@section("L4 ready line")
def _():
    rt = router([2, 1])
    rt.limits = [{"max_num_seqs": 16}, None]
    msg = rt.ready_msg(0, 12)
    check("context 0 tokens" in msg and "16 seats" in msg, f"limits without max_model_len: no exception ({msg})")


@section("L6 worker argv")
def _():
    args = A(metrics_port=9393, stats_file="~/.cache/qengine/stats.json", disk_cache="")
    argv = ["--model", "m", "--split", "1,2,1", "--vision-device=cuda:2", "--devices", "0,1,2", "--metrics-port", "9393"]
    w = replica.worker_argv(argv, 0, "/s", args, 2, 2)
    check("--split" not in w and not any(x.startswith("--vision-device") for x in w), "--split / --vision-device dropped")
    check(w[w.index("--devices") + 1] == "0,1" and w[w.index("--metrics-port") + 1] == "9394"
          and w[w.index("--metrics-host") + 1] == "127.0.0.1", "TP2 worker: devices 0,1, monitor on port + 1")


@section("merged limits")
def _():
    rt = router([2, 1])
    rt.args = A(metrics_port=9393, served_name="q")
    m0 = {"object": "list", "data": [{"id": "q", "max_model_len": 262144, "max_num_seqs": 16, "kv_pool_tokens": 900000,
                                      "input_modalities": ["text"]}]}
    m1 = {"object": "list", "data": [{"id": "q", "max_model_len": 131072, "max_num_seqs": 16, "kv_pool_tokens": 300000,
                                      "input_modalities": ["text", "image"]}]}
    d = replica.merge_limits([(1, m1), (0, m0)], "/v1/models", rt)["data"][0]
    check(d["max_model_len"] == 262144 and d["max_num_seqs"] == 32 and d["kv_pool_tokens"] == 1200000, "/v1/models merged")
    p0 = {"total_slots": 16, "slots_active": 3, "slots_peak": 5, "max_model_len": 262144, "modalities": {"vision": False}}
    p1 = {"total_slots": 16, "slots_active": 1, "slots_peak": 4, "max_model_len": 131072, "modalities": {"vision": False}}
    d = replica.merge_limits([(0, p0), (1, p1)], "/props", rt)
    check(d["total_slots"] == 32 and d["slots_active"] == 4 and d["metrics_port"] == 9393, "/props summed")
    check(d["slots_peak"] == 5, f"L7: slots_peak is not a sum of peaks ({d['slots_peak']})")
    check([w["gpus"] for w in d["workers"]] == ["0,2", "1"], "/props per-worker rows")


def snap(tok, gen, energy=100, i=0, parent=None, decode_s=30):
    return {"name": "q", "runs": 1, "rate": {"tok_s_1": tok, "tok_s_10": tok, "tok_s_60": tok, "step_ms": 10},
            "jobs": [{"label": "a", "state": "decode"}], "ended": [], "recent": [{"label": "x", "t": i}],
            "session": {"requests": 2, "gen_tokens": gen, "seq_steps": gen // 2, "energy_j": energy, "uptime_s": 50,
                        "decode_s": decode_s, "cache_src": {"live": 1}},
            "global": {"requests": 5, "gen_tokens": gen, "energy_j": 300, "uptime_s": 500, "cache_src": {}},
            "records": {"peak_tok_s": tok}, "session_records": {},
            "engine": {"pool_tokens": 100, "max_context": 100, "slots": [{"off": 0, "cap": 100, "pos": 1}], "conversations": [],
                       "archives": {"ram": 1}, "events": {"grow": 2}, "paused": 0},
            "gpus": [{"i": 0, "mem": 1, "power": 1, "temp": 30, "util": 0}], "history": [],
            "loop_guard": {"fired": 1, "recent": [{"t": 5 + i}]}, "agents": {"alarm": {"session": "s"} if i else None},
            "sched": {"pauses": 1}, "replica": {"id": str(i), "parent": str(parent or os.getpid())}}


@section("merged stats + L2 / L7")
def _():
    ms = replica.merge_stats([snap(600, 1000), snap(300, 400, i=1)], "q", ["r0 TP2 GPU 0,2", "r1 GPU 1"])
    check(ms["rate"]["tok_s_10"] == 900 and ms["session"]["gen_tokens"] == 1400, "rates / counters summed")
    check(ms["session"]["decode_s"] == 30, f"L7: decode_s is wall time, not summed ({ms['session']['decode_s']})")
    check(len(ms["loop_guard"]["recent"]) == 2 and ms["loop_guard"]["fired"] == 2, "L2: loop guard events of every worker")
    check(ms["agents"]["alarm"] == {"session": "s"} and ms["sched"]["pauses"] == 2, "L2: alarm of any worker, sched summed")


class FakeProcAlive:
    def __init__(self, pid):
        self.pid = pid


@section("M2 monitor identity + L7 energy")
def _():
    rt = router([2, 1])
    rt.args = A(metrics_port=9393, served_name="q")
    rt.procs = [FakeProcAlive(11), FakeProcAlive(12)]
    mon = replica.Monitor(rt)
    import json as _j
    data = {0: snap(600, 1000, energy=100), 1: snap(300, 400, energy=100, i=1, parent=1)}  # r1's port: another server
    posted = []

    def fetch(i, path, method="GET"):
        if method == "POST":
            posted.append(i)
            return b"{}"
        return _j.dumps(data[i]).encode()
    mon.fetch = fetch
    m = mon.snapshot()
    check(len(m["workers"]) == 1 and m["session"]["gen_tokens"] == 1000, "a foreign monitor on r1's port is left out")
    mon.reset()
    check(posted == [0], f"the dashboard reset reaches only this router's workers ({posted})")
    data[1] = snap(300, 400, energy=100, i=1)
    mon.e_last, mon.energy = {}, 0.0
    e1 = mon.snapshot()["session"]["energy_j"]
    data[0] = snap(600, 1000, energy=160)
    data[1] = snap(300, 400, energy=160, i=1)
    e2 = mon.snapshot()["session"]["energy_j"]
    rt.procs[0] = FakeProcAlive(21)  # r0 restarted: its counter starts again
    data[0] = snap(600, 1000, energy=5)
    data[1] = snap(300, 400, energy=200, i=1)
    mon.snapshot()
    data[0] = snap(600, 1000, energy=25)
    data[1] = snap(300, 400, energy=220, i=1)
    e4 = mon.snapshot()["session"]["energy_j"]
    check(e1 == 100 and e2 == 160 and e4 == 220, f"energy keeps growing across a worker restart ({e1}, {e2}, {e4})")
    import metrics  # noqa (prometheus reuses metrics.Metrics.prometheus)
    txt = mon.prometheus()
    check("# TYPE qengine_replica_generated_tokens_total counter" in txt, "nit: per-replica series typed")


# ---- hand-over through the router app
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class Body(httpx.AsyncByteStream):  # (a streamed body, as a worker's: Response(json=...) is read at once)
    def __init__(self, b):
        self.b = b

    async def __aiter__(self):
        yield self.b


def handler(code, calls):
    def h(request):
        calls.append(request.url.path)
        if code == "refuse":
            raise httpx.ConnectError("refused")
        if code == "ctimeout":
            raise httpx.ConnectTimeout("timeout")
        if code == "died":
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if code == "ctx":
            b = b'{"error": {"message": "too long", "type": "invalid_request_error", "code": "context_length_exceeded"}}'
            return httpx.Response(400, headers={"content-type": "application/json", "content-length": str(len(b))}, stream=Body(b))
        if request.url.path == "/v1/models":
            b = b'{"data": [{"max_model_len": 1000, "max_prompt_tokens": 990}]}'
            return httpx.Response(200, headers={"content-type": "application/json"}, stream=Body(b))
        return httpx.Response(code, headers={"content-type": "application/json"}, stream=Body(b'{"from": %d}' % code))
    return h


def app_with(codes, up=None, ctx=None):
    rt = router([2, 1], ctx=ctx)
    rt.args = A(metrics_port=0, served_name="q")
    rt.ready = True
    rt.up = up or [True, True]
    rt.calls = [[], []]
    rt.clients = [httpx.AsyncClient(transport=httpx.MockTransport(handler(c, rt.calls[i])), base_url="http://w")
                  for i, c in enumerate(codes)]
    return rt, TestClient(replica.build_router_app(rt))


body = {"messages": [{"role": "user", "content": "hi"}]}


@section("hand-over")
def _():
    rt, c = app_with([503, 200])
    r = c.post("/v1/chat/completions", json=body)
    check(r.status_code == 200 and r.json() == {"from": 200} and rt.load == [0, 0], "503 on TP2 -> served by r1")
    check(rt.served == [0, 1] and rt.newconv == [0, 1], f"L3: the refused attempt is not counted ({rt.served}, {rt.newconv})")
    ch = replica.prefix_chain(body)
    check(all(0 not in rt.keys[h] for h, _ in ch), "L3: the refusing worker does not hold the prefix")
    rt, c = app_with(["refuse", 200])
    check(c.post("/v1/chat/completions", json=body).status_code == 200, "connection refused -> r1")
    rt, c = app_with(["ctimeout", 200])
    check(c.post("/v1/chat/completions", json=body).status_code == 200, "connect timeout -> r1")
    rt, c = app_with(["died", 200])
    r = c.post("/v1/chat/completions", json=body)
    check(r.status_code == 502 and rt.calls[1] == [], f"M1: accepted then died: 502, never replayed ({r.status_code})")
    rt, c = app_with([503, 200], up=[True, False])
    r = c.post("/v1/chat/completions", json=body)
    check(r.status_code == 503 and r.json() == {"from": 503}, "lone worker: its own 503 (no hand-over)")


@section("H3 context hand-over")
def _():
    rt, c = app_with([200, "ctx"], ctx=[262000, 131000])
    rt.load = [5, 0]  # (r1 is the first choice)
    r = c.post("/v1/chat/completions", json=body)
    check(r.status_code == 200 and r.json() == {"from": 200}, f"400 context_length_exceeded on r1 -> served by r0 ({r.status_code})")
    ch = replica.prefix_chain(body)
    check(all(1 not in rt.keys[h] and 0 in rt.keys[h] for h, _ in ch), "the conversation now sticks to r0")
    check("/v1/models" in rt.calls[1], "L1: r1's limits are read again after the 400")
    rt, c = app_with([200, "ctx"], ctx=[131000, 131000])
    rt.load = [5, 0]
    r = c.post("/v1/chat/completions", json=body)
    check(r.status_code == 400, "no larger context anywhere: the 400 reaches the client")


@section("3-card default (app)")
def _():
    import app
    q35 = A(q35=True)
    big = {"0": 24576, "1": 24576, "2": 24576}
    md = app.mixed_default
    check(md(A(devices="0,1,2"), {}, big)[0] == "mixed", "3 x 24 GB: mixed by default")
    check(md(A(devices="0,1"), {}, big)[0] == "", "2 cards: off (unchanged)")
    check(md(A(devices="0,1,2"), {}, {**big, "1": 12288})[0] == "", "a 12 GB card: off")
    check(md(A(devices="0,1,2"), {}, {})[0] == "", "memory unknown: off")
    check(md(A(devices="0,1,2"), {"FLASH_PAR": "pp"}, big)[0] == "", "FLASH_PAR=pp: off")
    check(md(A(devices="0,1,2"), {"FLASH_PAR": "tp"}, big)[0] == "", "nit: FLASH_PAR=tp: tensor parallel as asked")
    RL = app.replica_layout
    check(RL(A(replicas="", uds="", profile=q35, devices="0,1,2"), {}, big)[0] == [2, 1], "unset on 3 cards -> 2+1")
    check(RL(A(replicas="0", uds="", profile=q35, devices="0,1,2"), {}, big)[0] == [], "0 = the off-switch")
    check(RL(A(replicas="2", uds="", profile=q35, devices="0,1"), {}, big)[0] == [1, 1], "--replicas 2 as before")


print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAIL'}")
sys.exit(1 if fails else 0)
