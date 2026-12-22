"""[qetop-pf] CPU test of the live prefill progress in /api/stats and qetop (no GPU, no model files).

  python3 tests/test_qetop_prefill.py

Checks: Generator.pf_progress writes rows done / to compute / live rate into the prefill job's metrics entry after each
chunk (cached rows at the start excluded), never touches a decoding job, never raises (engine error, job gone);
prefill_done overwrites it with the final numbers; the metrics snapshot answers while a fake engine call is in flight
on another thread; qetop.view names a prefill of more than a second in the top panel and shows its live rate in the
headline (an average over reading time only, which stands still when none runs); the line has its row all the time, so nothing below it moves.
"""
import io
import os
import sys
import tempfile
import threading
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
_nv = types.ModuleType("pynvml")  # no NVML in this test


def _no_nvml():
    raise RuntimeError("NVML disabled")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

import app  # noqa: E402
import qetop  # noqa: E402
from metrics import Metrics  # noqa: E402
from rich.console import Console  # noqa: E402

FAILS = []


def check(what, ok, got=""):
    print(f"  {'ok ' if ok else 'FAIL'} {what}" + (f": {got}" if got != "" else ""))
    if not ok:
        FAILS.append(what)


class FakeEngine:
    def __init__(self):
        self.pos = {}
        self.boom = False

    def prefill_pos(self, slot):
        if self.boom:
            raise RuntimeError("engine gone")
        return self.pos.get(slot, -1)


def render(snap, width=160):
    c = Console(file=io.StringIO(), width=width, height=60, record=True)
    c.print(qetop.view(snap, width))
    return c.export_text()


def rows_of(out):  # where the panels start: must not depend on what is being prefilled
    return [i for i, ln in enumerate(out.splitlines()) if ln.startswith("╭")]


def main():
    m = Metrics(os.path.join(tempfile.mkdtemp(prefix="qetop_pf_"), "stats.json"), "test")
    e = FakeEngine()
    g = types.SimpleNamespace(metrics=m, engine=e)
    prog = lambda jobs, others=(): app.Generator.pf_progress(g, jobs, others)
    long_ = types.SimpleNamespace(ids=list(range(60000)), slot=1, pf0=10000, reused=10000, src="")
    dec = types.SimpleNamespace(ids=list(range(500)), slot=2, pf0=0, reused=0, src="")
    m.queued(long_, "long agent")
    m.queued(dec, "decoder")
    m.prefill_start(dec)
    m.prefill_done(dec)
    m.prefill_start(long_)
    m.jobs[id(long_)]["t_p"] = time.time() - 2.0  # began 2 s ago

    prog([long_])  # nothing in flight yet (-1): no fields
    x = m.snapshot()["jobs"][0]
    check("no progress before the first chunk", "prefill_tok" not in x, x.get("prefill_tok"))
    e.pos[1] = 30000
    prog([long_, dec])
    jobs = {j["label"]: j for j in m.snapshot()["jobs"]}
    lj = jobs["long agent"]
    check("rows done exclude the cached start", lj.get("prefill_tok") == 20000, lj.get("prefill_tok"))
    check("rows to compute", lj.get("prefill_total") == 50000, lj.get("prefill_total"))
    check("cached rows shown while the prompt is still prefilled", lj.get("cached") == 10000, lj.get("cached"))
    check("live rate ~10K tok/s", 9000 < (lj.get("prefill_tps") or 0) < 10100, lj.get("prefill_tps"))
    check("decoding job untouched", "prefill_total" not in jobs["decoder"])
    e.boom = True
    try:
        prog([long_])
        check("engine error swallowed", True)
    except Exception as ex:
        check("engine error swallowed", False, ex)
    e.boom = False
    prog([types.SimpleNamespace(ids=[1], slot=1, pf0=0)])  # a job metrics does not know
    check("unknown job ignored", True)

    # a waiting prompt's rate decays (others, no engine read); a prompt whose rows do not move yet writes nothing
    short = types.SimpleNamespace(ids=list(range(3000)), slot=3, pf0=0, reused=0, src="")
    m.queued(short, "cut-in")
    m.prefill_start(short)
    e.pos[3] = 0  # (Flash-Next mode B: rows move only at the finish)
    t_before = m.jobs[id(long_)]["prefill_tps"]
    m.jobs[id(long_)]["t_p"] -= 2.0  # 2 s more without a chunk of its own
    calls = []
    real = e.prefill_pos
    e.prefill_pos = lambda s: (calls.append(s), real(s))[1]
    prog([short], [long_, short])
    e.prefill_pos = real
    jobs = {j["label"]: j for j in m.snapshot()["jobs"]}
    check("waiting prompt's rate decays", abs(jobs["long agent"]["prefill_tps"] - t_before / 2) < 100,
          jobs["long agent"]["prefill_tps"])
    check("no engine read for the waiting prompt", calls == [3], calls)
    check("no rows yet: no progress fields", "prefill_total" not in jobs["cut-in"])
    check("rows done unchanged while waiting", jobs["long agent"]["prefill_tok"] == 20000)
    narrow = render(m.snapshot(), 80)
    check("KPI row kept at width 80, one prefill line for two prompts", "active" in narrow and "W on GPUs" in narrow
          and narrow.count("prefill long agent") == 1 and "prefill cut-in" not in narrow, narrow.count("prefill long agent"))
    m.finished(short)
    m.jobs[id(long_)]["t_p"] += 2.0
    prog([long_])

    # qetop: top bar + headline from the live numbers
    out = render(m.snapshot())
    check("top panel names the running prefill", "prefill long agent: 20.0 k / 50.0 k (40 %)" in out,
          [ln for ln in out.splitlines() if "prefill" in ln][:2])
    busy_rows = rows_of(out)
    t_p = m.jobs[id(long_)]["t_p"]
    m.jobs[id(long_)]["t_p"] = time.time() - 0.3  # a short prompt, as agents send them all the time
    out_short = render(m.snapshot())
    m.jobs[id(long_)]["t_p"] = t_p
    check("a prefill under a second is not named", "prefill long agent" not in out_short and "prefill –" in out_short)
    check("the panels stand still", len(busy_rows) > 3 and rows_of(out_short) == busy_rows, (busy_rows, rows_of(out_short)))
    # the headline: the server's average over its reading time; a finished prompt or an idle minute does not move it
    from core.scheduler import ReadRate
    r = ReadRate()
    check("no reading yet", r.value() == 0)
    for _i in range(30):
        r.add(8000, 0.5)
    check("steady reading: 16,000 tok/s over about 10 s", abs(r.value() - 16000) < 1 and 10 <= r.s < 10.6, (r.value(), r.s))
    time.sleep(0.3)
    check("a pause does not count", abs(r.value() - 16000) < 1)
    r.add(0, 1.0)
    check("a pass whose rows come later does not pull it down", abs(r.value() - 16000) < 1)
    r.add(16000, 0.0)
    check("its time counts with its rows", abs(r.value() - 16000) < 1)
    for _i in range(25):
        r.add(4000, 0.5)
    check("it follows a slower phase", abs(r.value() - 8000) < 1, r.value())
    r.add(100, 10.0)
    r.add(25, 2.7)
    check("a few tokens that took long do not count", abs(r.value() - 8000) < 1, r.value())
    r = ReadRate()
    r.add(25, 2.7)
    check("... nor as the first prompt of a new server", r.value() == 0, r.value())
    j1, j2 = (types.SimpleNamespace(ids=list(range(n)), pf0=p0, pf_pos=0) for n, p0 in ((9000, 1000), (500, 0)))
    rows = app.Generator.rows_read
    got = [rows([j1, j2], [])]
    j1.pf_pos = 5000
    left = app.Generator.rows_left
    got += [rows([j1, j2], [j2]) + left(j2), rows([j1], []), rows([j1], [j1]) + left(j1)]
    check("rows of a pass: only new ones, without the cached start", got == [0, 4500, 0, 4000], got)
    # DSV4, GLM: position 0 at the start although 198,000 tokens come from the cache, which only the end tells
    j = types.SimpleNamespace(ids=list(range(200000)), pf0=0, pf_pos=199000, est=2000, reused=0)
    got = [rows([j], [])]
    j.reused = 198000
    got += [rows([j], [j]) + left(j)]
    check("cached rows that the engine names only at the end are no reading", got == [0, 2000], got)
    snap = m.snapshot()
    snap["engine"] = {"read_tok_s": 12345, "read_win": 98000, "read_tokens": 300000, "read_s": 20.0}
    out = render(snap)
    check("headline is the server's reading speed, with the tokens it comes from", "12 345 (98.0 k)" in out)
    col = lambda txt: [ln.index("active") for ln in txt.splitlines() if "tok/s now" in ln and "active" in ln]
    snap["engine"].update(read_tok_s=900, read_win=600)
    check("the columns beside it stand still", col(render(snap)) == col(out) != [], (col(render(snap)), col(out)))
    check("statistics: average over all reading since the start", any("prefill tok/s" in ln and "15 000" in ln for ln in out.splitlines()))
    snap["engine"] = {}
    snap["session"].update(prefill_tokens=90000, prefill_s=9.0)
    check("... from the prompts on an older server", any("prefill tok/s" in ln and "10 000" in ln for ln in render(snap).splitlines()[20:]))
    r = ReadRate()
    r.add(0, 60.0)
    r.given_up()
    r.add(4000, 0.8)
    check("a prompt that was given up does not slow the next one down", abs(r.value() - 5000) < 1, r.value())
    r = ReadRate()
    r.add(6000, 0.5)
    r.add(100, 0.1)
    a = r.stats(1.0)
    check("totals count every pass", (a["read_tokens"], a["read_s"], a["read_tok_s"]) == (6100, 0.6, 12000), a)
    check("a reset of the statistics starts them over, the speed stays", r.stats(2.0) == {"read_tok_s": 12000, "read_win": 6000, "read_tokens": 0, "read_s": 0.0})
    qetop._seen.update(tok=None, s=0.0, last=[])
    se = {"prefill_tokens": 0, "prefill_s": 0.0}
    seen = [qetop.prompt_rate(dict(se))]
    for tok, sec in ((25, 2.7), (60025, 6.7), (60025, 6.7), (60125, 16.7), (61125, 26.7), (91125, 28.7)):
        seen.append(qetop.prompt_rate({"prefill_tokens": tok, "prefill_s": sec}))
    seen = [x[0] and round(x[0]) for x in seen]
    P = lambda tok, el: {"prefill_tok": tok, "prefill_tps": tok / el, "elapsed_s": el + 0.1}
    got = [qetop.live_rate(x) for x in ([], [P(20000, 2.0)], [P(20000, 2.0), P(4000, 1.0)], [P(300, 2.0)], [{"elapsed_s": 3.0}], [P(5000, 0.2)])]
    check("older server: the prompt that is read now", got == [(None, 0), (10000, 20000), (12000, 24000), (None, 0), (None, 0), (None, 0)], got)
    snap = m.snapshot()  # "long agent" is being read: 20,000 rows in 2 s
    snap["engine"] = {}
    qetop._seen.update(tok=None, s=0.0, last=[])
    top = render(snap).splitlines()[1:5]
    a, b = top[1].split(" tok/s")[0].split("·")[-1].strip(), [x for x in top[2].strip("│ ").split("   ") if x.strip()][2].strip()
    check("the headline shows what the orange line shows, no dash", b == a + " (20.0 k)", (a, b))
    snap["engine"] = {"read_tok_s": 0, "read_tokens": 0, "read_s": 0.0}
    check("... also on a new server before its first pass ended", "prefill tok/s" in render(snap) and b in render(snap))
    check("older server: neither an idle minute nor a small prompt that waited moves it", seen == [None, None, 15000, 15000, 15000, 15000, 15000], seen)
    qetop.prompt_rate({"prefill_tokens": 30, "prefill_s": 0.1})
    check("older server restarted: starts over", qetop.prompt_rate({"prefill_tokens": 8030, "prefill_s": 1.1}) == (8000, 8000))
    qetop.LANG = "en"
    check("renders in EN", "prefill long agent" in render(m.snapshot()))
    qetop.LANG = "pl"

    # the snapshot answers while an engine call runs on the scheduler thread (ctypes releases the GIL; time.sleep too)
    busy = threading.Event()

    def engine_call():
        busy.set()
        time.sleep(0.5)

    th = threading.Thread(target=engine_call)
    th.start()
    busy.wait()
    t0 = time.time()
    m.snapshot()
    check("snapshot during an engine call < 50 ms", time.time() - t0 < 0.05, f"{(time.time() - t0) * 1e3:.1f} ms")
    th.join()

    # the end: prefill_done's final numbers replace the live ones; no live mark any more
    m.prefill_done(long_)
    lj = m.snapshot()["jobs"]
    lj = next(j for j in lj if j["label"] == "long agent")
    check("final rows after prefill_done", lj["state"] == "decode" and lj["prefill_tok"] == 50000, lj.get("prefill_tok"))
    out = render(m.snapshot())
    check("not named any more once decoding, the panels still in place", "prefill long agent" not in out and rows_of(out) == busy_rows, rows_of(out))
    # the start-up warning of a K/V pool below the asked M5_KV_RAM_TOKENS (Mistral 5)
    w = app.pool_short_line
    check("4M asked, 1,274,880 there: a warning with both", all(s in w("4M", 1274880) for s in ("warning", "=4M:", "1274880")))
    check("no warning: near the wish, none, GiB", [w("4M", 3999744), w("1100K", 1099776), w(None, 5), w("", 5), w("20G", 5)] == [""] * 5)
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all ok")
    return 1 if FAILS else 0


def test_qetop_prefill():  # pytest
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
