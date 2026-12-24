#!/usr/bin/env python3
"""qetop — live terminal monitor of the QEngine server (like htop / nvtop).
Reads http://127.0.0.1:9393/api/stats (server --metrics-port); waits while the server is down.
  qetop [--url http://127.0.0.1:9393] [--interval 0.5] [--lang en|pl]
keys: l = switch language (EN / PL), Ctrl+R = reset "since start" stats (POST /api/reset), q = quit"""
import argparse
import json
import select
import sys
if sys.platform == "win32":  # [win] no termios / tty: keys from the console with msvcrt
    import msvcrt
    termios = tty = None
else:
    import termios
    import tty
import time
import urllib.error
import urllib.request

from rich import box
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

EN = {"dekoduje": "decoding", "czeka": "waiting", "działa": "up", "start nr": "run #",
      "tok/s teraz": "tok/s now", "aktywnych": "active", "w kolejce": "queued", "tok/krok MTP": "tok/step MTP", "śr.": "avg", "czas": "time", "przel.": "computed", "zakończony": "finished",
      "W na GPU": "W on GPUs", "stan": "state", "kontekst": "context", "z cache": "cached", "wygen.": "generated",
      "nikt teraz nie pracuje": "nobody is working right now", "pula": "pool", "zarezerwowane": "reserved",
      "w użyciu": "in use", "archiwum": "archive", "dysk": "disk", "wzrosty": "grown", "przesunięcia": "moved",
      "wysiedlenia": "evicted", "przy dopuszczeniu": "on admission", "kolejka LRU": "next out (LRU)", "dopuszczone obok": "backfilled",
      "nie rozpoznano głównego agenta w sesji": "main agent not identified in session",
      "pętla między turami": "cross-turn loop", "rozmowa": "conversation", "ta sama tura": "same turn",
      "bez lookup": "no lookup", "razem": "total", "wstrzymane": "paused", "wstrzymania": "preempted", "wznowienia": "resumed", "od startu": "since start", "łącznie": "all time", "czas pracy": "uptime",
      "zapytania": "requests", "wygenerowane tokeny": "generated tokens", "tokeny promptów": "prompt tokens",
      "trafienia cache": "cache hits", "śr. tok/s przy pracy": "avg tok/s busy", "śr. prefill tok/s przy pracy": "avg prefill tok/s busy", "energia": "energy",
      "tokenów / dżul": "tokens / joule", "rekord tok/s (10 s)": "record tok/s (10 s)",
      "rekord agentów naraz": "record agents at once", "najdłuższy kontekst": "longest context",
      "dekodowanie": "decode", "przepustowość (3 min)": "throughput (3 min)", "agenci i kolejka": "agents and queue",
      "karty": "GPUs", "pula KV": "KV pool", "statystyki": "statistics",
      "qengine nie działa — czekam na": "qengine is not running — waiting for",
      "statystyki wyzerowane": "stats reset", "reset nie powiódł się": "reset failed",
      "ten serwer nie obsługuje resetu (potrzebny restart)": "reset not supported by this server (restart needed)",
      "trzymany": "held", "zapisane": "saved", "wczytane": "loaded", "usunięte": "dropped", "pominięte": "skipped",
      "ostatni start z": "last start from", "w VRAM": "in VRAM", "na kartę": "per card", "na miejscu": "in place",
      "z hosta": "from host", "wspólne prefiksy": "shared prefixes", "ponowne prefille": "re-prefills", "utworzone": "made", "użyte": "used",
      "ostatni": "last", "przebiegi": "passes", "ms / przebieg": "ms / pass", "brak": "none"}
LANG = "en"


def _(pl):
    return EN.get(pl, pl) if LANG == "en" else pl


SPARK = "▁▂▃▄▅▆▇█"
SLOT_COLORS = ["blue", "green", "dark_orange", "magenta", "red", "cyan", "yellow", "orchid"]
PF_LINE_S = 1.0  # s: from here on a running prefill is named in the top panel
STATE = {"decode": ("dekoduje", "green"), "prefill": ("prefill", "dark_orange"), "queued": ("czeka", "grey62")}  # _()


def fmt(n, d=0):
    return "–" if n is None else f"{n:,.{d}f}".replace(",", " ")


def big(n):
    return (f"{n / 1e9:.2f} G" if n >= 1e9 else f"{n / 1e6:.2f} M" if n >= 1e6 else
            f"{n / 1e3:.1f} k" if n >= 1e4 else fmt(n))


def dur(s):
    s = int(s)
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d} d {h} h" if d else f"{h} h {m} min" if h else f"{m} min {s % 60} s" if m else f"{s} s"


def spark(vals, width):
    vals = vals[-width:]
    top = max(max(vals, default=0), 1)
    return "".join(SPARK[min(7, int(v / top * 7.999))] if v > 0 else " " for v in vals), top


def dsv4_view(d):
    """the DSV4 server's engine panel (engine.dsv4 of /api/stats: one held sequence, the host archive, the K/V pool)"""
    out = []
    mc = d.get("max_ctx") or 0
    out.append(Text(f"{_('kontekst')}: {_('trzymany')} {big(d.get('held', 0))} / {big(mc)} · {d.get('mode', '')}", style="grey62"))
    a = d.get("archive")
    if a:
        out.append(Text(f"{_('archiwum')}: RAM {a['entries']} ({a['bytes'] / 2**30:.1f} / {a.get('cap_gib', 0):.0f} GB) · "
                        f"{_('zapisane')} {a['saved']}, {_('wczytane')} {a['loaded']}, {_('usunięte')} {a['dropped']}, "
                        f"{_('pominięte')} {a['skipped']} · {_('ostatni start z')} {a.get('last_src') or _('brak')}", style="grey62"))
    k = d.get("kvpool")
    if k:
        out.append(Text(f"{_('pula')}: {k['parked_vram']} {_('w VRAM')} ({k['vram_mb_card']:.0f} MB {_('na kartę')}), host "
                        f"{k['host_mb']:.0f} MB · {_('na miejscu')} {k['in_place']}, {_('przesunięcia')} {k['moved']}, "
                        f"{_('z hosta')} {k['from_host']}, {_('wysiedlenia')} {k['evicted']}, {_('usunięte')} {k['dropped']}",
                        style="grey62"))
    rf = d.get("refills")  # [dsv4-rel8-refill] re-prefills (K/V gone from the archive): also in the prefill counters
    if rf is not None:
        out.append(Text(f"{_('ponowne prefille')}: {rf['count']} · {big(rf['tokens'])} tok · {rf['s']:.1f} s",
                        style="bold yellow" if rf["count"] else "grey62"))
    p = d.get("prefix")
    if p:
        out.append(Text(f"{_('wspólne prefiksy')}: {_('utworzone')} {p['made']}, {_('użyte')} {p['used']}", style="grey62"))
    if d.get("last_ttft_s") is not None:
        out.append(Text(f"TTFT: {_('ostatni')} {d['last_ttft_s']:.2f} s · {_('śr.')} {d.get('avg_ttft_s') or 0:.2f} s", style="grey62"))
    ps = d.get("passes")
    if ps and ps.get("passes"):
        out.append(Text(f"{_('przebiegi')} {fmt(ps['passes'])} · {_('ms / przebieg')} {ps['pass_ms'] / ps['passes']:.1f} · "
                        f"tok / {_('przebiegi')} {ps['tokens'] / ps['passes']:.2f}", style="grey50"))
    return Group(*out)


_seen = {"tok": None, "s": 0.0, "last": []}


def prompt_rate(se, keep=20, min_tok=512):
    """Older servers: the rate of the last large prompt that finished, from the counters of two polls; without a large one the
    middle one by tokens; with its size. Their seconds include waiting, so no average: 100 tokens that waited 10 s must not hide 60,000"""
    tok, sec = se.get("prefill_tokens", 0), se.get("prefill_s", 0.0)
    if _seen["tok"] is None or tok < _seen["tok"]:  # the first poll, or a new session
        _seen.update(tok=0, s=0.0, last=[])
    if tok - _seen["tok"] >= min_tok and sec > _seen["s"]:
        _seen["last"] = _seen["last"][1 - keep:] + [(tok - _seen["tok"], sec - _seen["s"])]
    _seen.update(tok=tok, s=sec)
    for t, d in reversed(_seen["last"]):
        if t >= 4096:
            return t / d, t
    half = sum(t for t, _d in _seen["last"]) / 2
    for r, n in sorted((t / d, t) for t, d in _seen["last"]):
        half -= n
        if half <= 0:
            return r, n
    return None, 0


def live_rate(pfl, min_s=0.5, min_tok=512):
    """What the prompts being read have so far: their rows over the time of the longest one up to its last pass (one prompt: the
    rate in its line), and the rows. Not up to now: the number would sink between two passes"""
    run = [j for j in pfl if j.get("prefill_tok") and j.get("prefill_tps") and j["elapsed_s"] >= min_s]
    tok = sum(j["prefill_tok"] for j in run)
    return (tok / max(j["prefill_tok"] / j["prefill_tps"] for j in run), tok) if tok >= min_tok else (None, 0)


def view(s, width=140, note=None):
    r, se, gl, en, rec = s["rate"], s["session"], s["global"], s.get("engine") or {}, s["records"]
    jobs = s["jobs"]
    act = [j for j in jobs if j["state"] != "queued"]
    queued = [j for j in jobs if j["state"] == "queued"]
    pfl = [j for j in act if j["state"] == "prefill"]
    # the headline's reading speed: the server's average over its last 10 s of prompt passes; it stands still while nothing
    # is read. Without it (older servers, or nothing finished yet): the prompt that is read now, else the last one
    # In brackets: from how many tokens the number comes
    done_pre = prompt_rate(se)
    last_pre, pre_n = (en["read_tok_s"], en.get("read_win")) if en.get("read_tok_s") else live_rate(pfl)
    if not last_pre and "read_tok_s" not in en:
        last_pre, pre_n = done_pre
    power = sum(g["power"] for g in s["gpus"])

    ver = f"{s['version']} (build {s.get('build', 'unknown')}) " if s.get("version") else ""  # older servers: none
    ctx = f" · ctx {big(s['max_ctx'])}" if s.get("max_ctx") else ""  # (DSV4 server)
    head = Text.assemble(("QEngine ", "bold"), (ver, "bold"), (f"{s.get('name', '')}{ctx}  ", "cyan"),
                         (f"{_('działa')} {dur(se['uptime_s'])} · {_('start nr')} {s['runs']}", "grey62"),
                         (f"   {note[0]}", note[1]) if note else ("   l PL/EN · Ctrl+R reset · q", "grey35"))
    al = (s.get("agents") or {}).get("alarm")
    if al:  # the scheduler could not tell the main agent thread (server/agents.py): its priority is off
        head = Group(head, Text(f"⚠ {_('nie rozpoznano głównego agenta w sesji')} {al['session'][:8]}… "
                                f"({al['requests']}) · QE_MAIN_AGENT_RE", style="bold red"))
    lg = (s.get("loop_guard") or {}).get("recent") or []
    lg_on = bool(lg and time.time() - lg[-1]["t"] < 600)
    if lg_on:  # a conversation repeated the same turn (server/features/loop_guard.py)
        g = lg[-1]
        head = Group(head, Text(f"⚠ {_('pętla między turami')}: {_('rozmowa')} {g['conversation']} "
                                f"({g['turns']}× {_('ta sama tura')}) · presence {g['presence']:.1f}, "
                                f"{_('bez lookup')} · {_('razem')} {s['loop_guard']['triggers']}", style="bold yellow"))
    # the prefill line always has its row, so the panels below never move; it speaks only for prompts that take longer than
    # PF_LINE_S (agents send short ones all the time: those are in the table and in the headline's rate)
    slow = sorted((j for j in pfl if j["elapsed_s"] >= PF_LINE_S), key=lambda j: -j["elapsed_s"])
    if slow:
        j = slow[0]
        tot, done = j.get("prefill_total"), j.get("prefill_tok")
        prog = (f"{big(done)} / {big(tot)} ({100 * done / max(tot, 1):.0f} %) · {fmt(j.get('prefill_tps'))} tok/s · "
                if tot else "")
        pf_line = Text(f"prefill {j['label'][:24]}: {prog}{j['elapsed_s']:.1f} s · ctx {big(j['prompt'])}"
                       f"{' · +' + str(len(slow) - 1) if len(slow) > 1 else ''}", style="dark_orange",
                       no_wrap=True, overflow="ellipsis")
    else:
        pf_line = Text("prefill –", style="grey35")
    head = Group(head, pf_line)
    kpi = Table.grid(expand=True, padding=(0, 2))
    for col in range(7):  # (the third one has room for its brackets, so the others do not move with them)
        kpi.add_column(justify="center", min_width=17 if col == 2 and width >= 120 else None)
    cell = lambda v, l, st="bold": Text.assemble((v + "\n", st), (l, "grey62"))
    kpi.add_row(cell(fmt(r["tok_s_10"]), "tok/s (10 s)", "bold bright_blue"), cell(fmt(r["tok_s_1"]), _("tok/s teraz")),
                Text.assemble((fmt(last_pre), "bold dark_orange"), (f" ({big(pre_n)})" if last_pre and pre_n else "", "grey62"), ("\nprefill tok/s", "grey62")), cell(str(len(act)), _("aktywnych"), "bold green"),
                cell(str(len(queued)), _("w kolejce")), cell(fmt(r["tokens_per_step"], 2), _("tok/krok MTP")),
                cell(fmt(power), _("W na GPU")))

    # throughput sparkline (last ~minutes, 1 s per column)
    hist = s["history"]
    now = int(s["time"])
    by = {b["t"]: b for b in hist}
    dec = [by.get(t, {}).get("dec", 0) for t in range(now - 180, now)]
    pre = [by.get(t, {}).get("pre", 0) for t in range(now - 180, now)]
    sw = max(20, width - 34)
    sd, td = spark(dec, sw)
    sp, tp = spark(pre, sw)
    chart = Group(Text.assemble((f"{_('dekodowanie'):<12}", "bright_blue"), (sd, "bright_blue"), (f"  max {fmt(td)}", "grey62")),
                  Text.assemble((f"{'prefill':<12}", "dark_orange"), (sp, "dark_orange"), (f"  max {fmt(tp)}", "grey62")))

    t = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, padding=(0, 1))
    for c, j in (("agent", "left"), ("stan", "left"), ("#", "right"), ("ctx", "right"),
                 ("cache", "right"), ("przel.", "right"), ("pf/s", "right"), ("gen", "right"), ("tok/s", "right"), ("śr.", "right"),
                 ("czas", "right")):
        t.add_column(_(c), justify=j, no_wrap=True, overflow="ellipsis",
                     max_width=16 if c == "agent" else (14 if c == "stan" else None),
                     min_width=None if c in ("agent", "stan") else len(_(c)))
    order = {"decode": 0, "prefill": 1, "queued": 2}
    ended = s.get("ended", [])
    rows = [(j, False) for j in sorted(jobs, key=lambda j: (order[j["state"]], -j.get("gen", 0)))]
    for j, done in rows + [(j, True) for j in ended]:
        lab, col = (("zakończony", "grey50") if done else STATE[j["state"]])
        extra = f" {j['wait_s']:.1f} s" if j["state"] == "queued" else (
            f" {j['elapsed_s']:.1f} s" if j["state"] == "prefill" else "") if not done else ""
        t.add_row(j["label"], Text(_(lab) + extra, style=col), str(j["slot"]) if j["slot"] >= 0 else "–",
                  big(j["prompt"] + j.get("gen", 0)),
                  f"{100 * j['cached'] / max(j['prompt'], 1):.0f} %" if j["state"] == "decode" else "–",
                  big(j["prefill_tok"]) if "prefill_tok" in j else "–",
                  fmt(j["prefill_tps"]) if j.get("prefill_tps") else "–",
                  fmt(j.get("gen")), fmt(j["tps_now"]) if j.get("tps_now") is not None else "–",
                  fmt(j.get("tps")) if j.get("tps") else "–", "{}:{:02d}".format(*divmod(int(j["age_s"]), 60)) if "age_s" in j else "–",
                  style="grey50" if done else None)
    if not jobs and not ended:
        t.add_row(Text(_("nikt teraz nie pracuje"), style="grey62"), *[""] * 10)

    # KV pool bar
    pool = Text()
    if en.get("pool_tokens"):
        P, W = en["pool_tokens"], max(30, width // 2 - 8)
        cells = [("·", "grey35")] * W
        used = held = 0
        for i, x in enumerate(en["slots"]):
            if not x["cap"]:
                continue
            used += x["cap"]
            held += x["pos"]
            a, b = int(x["off"] / P * W), max(int((x["off"] + x["cap"]) / P * W), int(x["off"] / P * W) + 1)
            fill = a + int(min(x["pos"], x["cap"]) / x["cap"] * (b - a))
            col = SLOT_COLORS[i % len(SLOT_COLORS)]
            for k in range(a, min(b, W)):
                cells[k] = (str(i) if k == a else ("█" if k < fill else "░"), ("bold " if x["active"] else "") + col)
        for ch, st in cells:
            pool.append(ch, style=st)
        a, ev, sc = en["archives"], en["events"], s.get("sched") or {}
        pool = Group(pool, Text(f"{_('pula')} {big(P)} · {_('zarezerwowane')} {big(used)} ({100 * used / P:.0f} %) · {_('w użyciu')} {big(held)}",
                                style="grey62"),
                     Text(f"{_('archiwum')}: RAM {a['ram']} ({a['ram_bytes'] / 2**30:.1f} GB), {_('dysk')} {a['disk']} "
                          f"({a['disk_bytes'] / 2**30:.1f} GB) · {_('wzrosty')} {ev['grow']}, {_('przesunięcia')} {ev['move']}, "
                          f"{_('wysiedlenia')} {ev['evict']} · {_('wstrzymane')} {en.get('paused', 0)} "
                          f"({_('wstrzymania')} {ev.get('pause', 0)}, {_('wznowienia')} {ev.get('resume', 0)}"
                          f"{', ' + _('przy dopuszczeniu') + ' ' + str(sc['pauses']) if sc.get('pauses') else ''})"
                          f"{' · ' + _('dopuszczone obok') + ' ' + str(sc['backfills']) if sc.get('backfills') else ''}",
                          style="grey62"),
                     Text(_('kolejka LRU') + ": " + ", ".join(
                         f"#{c['id']} {big(c['tokens'])} {c['where'].replace('slot ', 's') if c['where'] != 'archive' else _('archiwum')}"
                         f"{' ' + str(int(c['idle_s'])) + 's' if c.get('idle_s') is not None else ''}{'*' if c.get('generating') else ''}"
                         for c in (en.get("conversations") or [])[:8]) if en.get("conversations") else "", style="grey50"))

    if not en.get("pool_tokens") and en.get("dsv4"):  # the DSV4 server: no paged slot pool, its archive / K/V pool
        pool = dsv4_view(en["dsv4"])

    g = []
    for x in s["gpus"]:
        frac = x["mem"] / x["mem_total"]
        n = int(frac * 10)
        g.append(Text.assemble((f"GPU{x['i']} ", "bold"), ("█" * n, "bright_blue"), ("·" * (10 - n), "grey35"),
                               f" {x['mem'] / 2**30:4.1f}/{x['mem_total'] / 2**30:.0f} GB {x['util']:3d}%"))
        g.append(Text(f"     {x['power']:3.0f}/{x['limit']:.0f} W  {x['temp']}°C  {x['clock']} MHz", style="grey50"))

    st = Table(box=None, expand=True, pad_edge=False)
    st.add_column("", style="grey62", no_wrap=True)
    st.add_column(_("od startu"), justify="right", no_wrap=True)
    st.add_column(_("łącznie"), justify="right", no_wrap=True)
    hit = lambda x: f"{100 * x['cached_tokens'] / x['prompt_tokens']:.0f} %" if x["prompt_tokens"] else "–"
    avg = lambda x: fmt(x["gen_tokens"] / x["decode_s"]) if x["decode_s"] else "–"
    # reading time only (this server keeps it since its start); older servers: per prompt, with its waiting
    read = lambda x: ((fmt(en["read_tokens"] / en["read_s"]) if x is se and en["read_s"] else "–") if "read_s" in en else
                      fmt(x["prefill_tokens"] / x["prefill_s"]) if x.get("prefill_s") else "–")
    tpj = lambda x: fmt(x["gen_tokens"] / x["energy_j"], 2) if x["energy_j"] else "–"
    for k, f in (("czas pracy", lambda x: dur(x["uptime_s"])), ("zapytania", lambda x: fmt(x["requests"])),
                 ("wygenerowane tokeny", lambda x: big(x["gen_tokens"])), ("tokeny promptów", lambda x: big(x["prompt_tokens"])),
                 ("trafienia cache", hit), ("śr. tok/s przy pracy", avg), ("śr. prefill tok/s przy pracy", read),
                 ("energia", lambda x: f"{x['energy_j'] / 3.6e6:.3f} kWh"), ("tokenów / dżul", tpj)):
        st.add_row(_(k), f(se), f(gl))
    srec = s.get("session_records") or dict.fromkeys(rec, 0)
    st.add_row(_("rekord tok/s (10 s)"), fmt(srec["peak_tok_s"]), fmt(rec["peak_tok_s"]))
    st.add_row(_("rekord agentów naraz"), str(srec["max_agents"]), str(rec["max_agents"]))
    st.add_row(_("najdłuższy kontekst"), big(srec["longest_context"]), big(rec["longest_context"]))

    lay = Layout()
    lay.split_column(Layout(Panel(Group(head, kpi), box=box.ROUNDED), size=6 + bool(al) + lg_on),
                     Layout(Panel(chart, title=_("przepustowość (3 min)"), box=box.ROUNDED), size=4),
                     Layout(name="mid"), Layout(name="bot", size=15))
    lay["mid"].split_row(Layout(Panel(t, title=_("agenci i kolejka"), box=box.ROUNDED), ratio=5),
                         Layout(Panel(Group(*g), title=_("karty"), box=box.ROUNDED), size=35))
    lay["bot"].split_row(Layout(Panel(pool, title=_("pula KV"), box=box.ROUNDED), ratio=1),
                         Layout(Panel(st, title=_("statystyki"), box=box.ROUNDED), ratio=1))
    return lay


def reset_stats(url):
    """POST /api/reset (same as the dashboard's "reset session"). Returns (message, style) for the status line."""
    try:
        req = urllib.request.Request(url + "/api/reset", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=3) as r:
            r.read()
        return _("statystyki wyzerowane"), "bold green"
    except urllib.error.HTTPError as e:
        if e.code in (404, 405, 501):  # older server without the endpoint
            return _("ten serwer nie obsługuje resetu (potrzebny restart)"), "bold yellow"
        return f"{_('reset nie powiódł się')}: HTTP {e.code}", "bold red"
    except Exception as e:
        return f"{_('reset nie powiódł się')}: {e}", "bold red"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9393")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--lang", choices=("pl", "en"), default="en", help="interface language (default: en; pl: Polish)")
    a = ap.parse_args()
    global LANG
    LANG = a.lang  # (English by default, user 2026-12-08: Polish only with --lang pl or the l key)
    waiting = Panel(Text(f"{_('qengine nie działa — czekam na')} {a.url} …", style="grey62"), box=box.ROUNDED)
    # keys: l = language, Ctrl+R = reset session stats, q = quit (stdin in cbreak mode when it is a terminal:
    # ICANON off, so ^R (0x12) is not taken by the line discipline's REPRINT and arrives as a byte)
    fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    win = termios is None  # [win] (a console reads single keys without a mode change)
    old = termios.tcgetattr(fd) if fd is not None and not win else None
    if fd is not None and not win:
        tty.setcbreak(fd)
    note, note_until = None, 0.0
    try:
        with Live(waiting, screen=True, refresh_per_second=4) as live:
            while True:
                try:
                    with urllib.request.urlopen(a.url + "/api/stats", timeout=2) as r:
                        live.update(view(json.load(r), live.console.width, note if time.time() < note_until else None))
                except Exception:
                    waiting = Panel(Text(f"{_('qengine nie działa — czekam na')} {a.url} …", style="grey62"), box=box.ROUNDED)
                    live.update(waiting)
                end = time.time() + a.interval
                while time.time() < end:
                    if fd is None:
                        time.sleep(end - time.time())
                        break
                    if win:  # [win] poll the console every 50 ms
                        if not msvcrt.kbhit():
                            time.sleep(min(0.05, max(end - time.time(), 0)))
                            continue
                        k = msvcrt.getwch().lower()
                    elif select.select([sys.stdin], [], [], max(end - time.time(), 0))[0]:
                        k = sys.stdin.read(1).lower()
                    else:
                        continue
                    if k == "q":
                        return
                    if k == "\x12":  # Ctrl+R
                        note, note_until = reset_stats(a.url), time.time() + 2.0
                        break
                    if k == "l":
                        LANG = "en" if LANG == "pl" else "pl"
                        break
    finally:
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
