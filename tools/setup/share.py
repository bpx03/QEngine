"""./start.sh --share: what the last start really took on this computer beside what the setup had estimated, as Markdown for people with one JSON block for
tools/setup/add_result.py, and, when the user agrees and the server is idle, a short measurement. It is printed, then the address of the form on GitHub: nothing is sent.

It comes from the file of the last start (server/core/start_file.py), so a start by hand or by llama-swap counts, too. Only what is named here goes in: of a path, a
file name or an address never more than "own". The JSON is described by add_result.check()."""
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from . import add_result, choices, command, hub, hw, report, sizing, starts
from .choices import GB, GIB, MODELS
from .talk import bold, choose, dim, flow, say, yellow

SCHEMA = 1
FORM = "https://github.com/bpx03/QEngine/issues/new?template=results.yml"
LINK_MAX = 4000                                  # (GitHub takes about 8,000 characters, and nobody wants to see more of them in a terminal)
LAST = "~/.cache/qengine/last-start.json"
OPTIONS = [k for k in command.ORDER if k not in ("cards", "port", "host", "thinking_budget")]


class No(Exception):
    """there is nothing to share, and why"""


# ------------------------------------------------------------------------------------------------ the last start
def last_start():
    try:
        with open(os.path.expanduser(LAST), encoding="utf-8") as f:
            d = json.load(f)
        state, key = d.get("state"), (d.get("model") or {}).get("key")
    except (OSError, ValueError, AttributeError):
        raise No("There is no start yet that could be shared. Start a model first: ./start.sh") from None
    if state == "failed":
        raise No("The last start failed, so there are no values to share. This prints what a GitHub issue about it needs: ./start.sh --report")
    if state != "ready" or not (d.get("took") or {}).get("context"):
        raise No("The last start is not ready yet, or was stopped before it was. Run this again once the engine runs.")
    if key not in MODELS:
        raise No("The last start was a model that this copy of QEngine does not know.")
    return d


def chosen(d):
    """what the user or the setup chose for this start, in the values of sizing.py; what the engine does by itself is left out"""
    out, can = {}, MODELS[d["model"]["key"]]["can"]
    for k in OPTIONS:
        r = (d.get("settings") or {}).get(k) or {}
        v = r.get("asked") if r.get("asked") is not None else r.get("value")
        if v in (None, "", "none") or r.get("no_effect") or r.get("by") == "engine" and r.get("asked") is None:
            continue
        try:
            if k in ("steer", "disk_cache"):
                v = "own"
            elif k == "drafts":
                v = str(v) if str(v) in choices.common.DRAFTS else "own"
            elif k == "idle_ram":                # (the file has it in GiB, as the engines count)
                v = round(float(v) * GIB / GB, 1)
            elif k == "reasoning_effort":
                v = str(v) if str(v) in can["thinking"]["levels"] else None
            elif k == "split" and choices.common.shares(str(v)):
                v = None
            else:
                v = command.value(k, str(v))
        except (ValueError, TypeError):
            continue                             # (an older name with a meaning of its own)
        if v is not None and not (r.get("by") == "engine_memory" and v == can.get({"max_ctx": "ctx", "max_seqs": "slots"}.get(k), {}).get("d")):
            out[k] = v
    return out


def version(d, kept):
    """the version of the weights: its value in capabilities.json, "" for a model with one version, "own" for a folder that no download has"""
    key, name = d["model"]["key"], d["model"].get("folder")
    m = MODELS[key]
    options = m["can"].get("checkpoint", {}).get("options") or [["", "", "", ""]]
    for o in options:
        e = hub.entry(o[3] or m["repo"])
        if e and name in (*hub.names(e), e.get("sub")):
            return o[0]
    folder = (kept.get("last") or {}).get("folder") or ""
    if name and os.path.basename(folder.rstrip("/")) == name:      # (under a name of its own: the setup knows the folder)
        v = sizing.version(sizing.Ask(key, {}, {"folder": folder}))
        return v or options[0][0]
    return "own"


def processor():
    """AMD Ryzen 9 5950X 16-Core Processor: letters, digits and - only; "" for a name that is no processor's (a virtual machine can have any)"""
    m = re.search(r"model name\s*: (.*)", report._read("/proc/cpuinfo"))
    t = re.sub(r"\((R|TM)\)|\bCPU\b|@.*", " ", m[1] if m else "", flags=re.I)
    t = " ".join(re.sub(r"[^A-Za-z0-9 -]", " ", t).split())[:60].strip()
    return t if re.fullmatch(add_result.CPU, t, re.A) else ""


def collect(d, kept):
    """the result as data (the JSON block)"""
    key, took, choice = d["model"]["key"], d["took"], chosen(d)
    every = {int(c["index"]): c for c in report.cards()}
    used = {c["card"]: c for c in took.get("cards") or []}
    ids = sorted(used) or [int(x) for x in re.findall(r"\d+", str((d.get("settings") or {}).get("cards", {}).get("value") or ""))] or sorted(every)[:MODELS[key]["needs"]["cards"][1]]
    ids = [i for i in ids if i in every]
    if not ids:
        raise No("The cards of the last start are not in this computer any more.")
    cards = []
    for i in ids:
        c, u = every[i], used.get(i)
        total = int(report._mib(c["memory.total"]) or 0)
        if not total:
            raise No(f"nvidia-smi does not say how much memory card {i} has, so there is nothing to compare with the estimate.")
        gen, width = c["pcie.link.gen.max"], c["pcie.link.width.current"]
        x = dict(name=re.sub(r"[^A-Za-z0-9 -]", " ", starts.kind(c["name"])), arch=c["compute_cap"], total_mb=total, free_mb=None, display=c["display_active"] == "Enabled", pcie=f"{gen}.0 x{width}" if gen.isdigit() and width.isdigit() else "")
        if u:                                    # what was free before this start, as nvidia-smi counts it: without what the driver keeps
            x["free_mb"] = max(0, round((u["used_gb"] + u["free_gb"]) * GB / 1048576 - max(400, sizing.DRIVER * total)))
            if (total - 400 - x["free_mb"]) * 1048576 > sizing.BUSY + 0.5e9:
                x["stays"] = True                # (another program, and it was there all the time)
        cards.append(x)
    links = report.links() if len(ids) > 1 else {}
    between = [links.get((a, b), (False,))[0] for a in ids for b in ids if a != b]
    ram, v = hw.detect().get("ram_total_gb"), version(d, kept)
    est = sizing.plan(key, dict(cards=[dict(c, index=i) for i, c in enumerate(cards)], ram_total_gb=ram), {**choice, **({"checkpoint": v} if v not in ("", "own") else {})})
    number, build = re.match(r"\d+\.\d+\.\d+(-[a-z0-9.]+)?$", str(d.get("version"))), re.match(r"[0-9a-f]{7,40}\b", str(d.get("build")))
    return {"schema": SCHEMA, "qengine": number[0] if number else "", "build": build[0] if build else "", "system": d.get("system") if d.get("system") in ("Linux", "Windows", "Linux in a container") else "Linux", "model": key, "version": v,
            "driver": every[ids[0]]["driver_version"], "p2p": None if len(ids) < 2 else "yes" if all(between) else "some" if any(between) else "no", "cards": cards,
            "ram_gib": ram and round(ram, 1), "cpu": processor(), "threads": os.cpu_count(), "choice": choice,
            "estimate": {"ctx": est["ctx"], "pool": est["pool_tokens"], "vram": est["vram_gb"], "ram": est["ram_gb"]},
            "real": {"ctx": took["context"], "pool": took.get("pool_tokens"), "seqs": took.get("max_seqs"), "kv_place": {"RAM": "ram", "cards": "vram"}.get(took.get("kv_place")), "vram": [used[i]["used_gb"] for i in ids] if used else [], "ram": took.get("ram_gb")}}


# ------------------------------------------------------------------------------------------------ the measurement
CODE = ("Write a Python class for an LRU cache with tests and explain every method.", "Write a C++ thread pool with a small example.")
PROSE = ("Write a long story about a lighthouse keeper who finds a map.", "Describe a winter market in an old town in detail.")
FOUR = ("Explain step by step how bricks are made.", "Explain step by step how pencils are made.", "Explain step by step how mirrors are made.", "Explain step by step how bells are made.")
WORDS = "river stone cloud garden window copper silver forest market bridge candle engine planet mirror basket thunder velvet orange pepper anchor".split()
WRITE, READ_WORDS, READ_CTX = 400, 2700, 12000   # tokens of a reply; words of the long prompt, about 8,000 tokens; a shorter context has no room for it
WHAT = ("Asks the running model the same few questions as on every computer: code and stories, one after the other, then four at once, then two texts of about 8,000 tokens to read. "
        "Nobody else should use the model meanwhile.")


class Server:
    """the server of the last start on this computer"""
    def __init__(self, port):
        self.url, self.open = f"http://127.0.0.1:{port}", urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        self.name, self.asked = "", 0

    def get(self, path, url=None):
        with self.open((url or self.url) + path, timeout=5) as f:
            return json.loads(f.read(8 << 20))

    def is_the_one(self, d):
        """is this the server that the file of the last start speaks of?"""
        try:
            m = self.get("/v1/models")["data"][0]
            self.name = m["id"]
            return m["id"] == d["model"].get("served_name") and m.get("max_model_len") in (None, d["took"]["context"])
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            return False

    def state(self):
        """(how many conversations are at work, how many questions were asked so far), or None: its monitor is off"""
        try:
            s = self.get("/api/stats", f"http://127.0.0.1:{int(self.get('/props')['metrics_port'])}")
            return len(s["jobs"]), s.get("session", {}).get("requests")
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            return None

    def ask(self, prompt, most):
        """one question, greedy: seconds to the first token, tokens of the prompt, how many of them were known already, tokens of the reply and how long they took"""
        self.asked += 1
        body = {"model": self.name, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": most, "stream": True, "stream_options": {"include_usage": True}}
        start, first, last, usage = time.monotonic(), None, None, {}
        with self.open(urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as f:
            for line in f:
                if not line.startswith(b"data: {"):
                    continue
                x = json.loads(line[6:])
                if x.get("error"):
                    raise ValueError("the server answered with an error")
                usage = x.get("usage") or usage
                for c in x.get("choices") or []:
                    if c["delta"].get("reasoning_content") or c["delta"].get("content"):
                        last = time.monotonic()
                        first = first or last
        if first is None or not usage.get("completion_tokens"):
            raise ValueError("the server sent no text")
        return dict(first=first - start, prompt=usage["prompt_tokens"], known=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, tokens=usage["completion_tokens"], writing=last - first, start=start, end=last)


def long_text(seed, run):
    r = random.Random(seed)
    return f"Text {run}. " + " ".join(r.choice(WORDS) + str(r.randrange(100)) for _ in range(READ_WORDS)) + "\nWrite one sentence about the sea."


def measure(s, ctx, seqs, tell=lambda what: None):
    """The standard measurement: the same prompts for every model. The number in front of what is read keeps the server from knowing it already"""
    run, out = random.randrange(100000, 1000000), {}
    rate = lambda rows: round(sum(x["tokens"] - 1 for x in rows) / max(sum(x["writing"] for x in rows), 1e-6), 1)
    s.ask("Say hello.", 40)
    for name, prompts in (("code", CODE), ("prose", PROSE)):
        tell(f"writing, {name}")
        out[name] = rate([s.ask(p, WRITE) for p in prompts])
    if (seqs or 0) >= len(FOUR):
        tell("four at once")
        with concurrent.futures.ThreadPoolExecutor(len(FOUR)) as e:
            rows = list(e.map(lambda p: s.ask(p, WRITE), FOUR))
        out["four"] = round(sum(x["tokens"] for x in rows) / (max(x["end"] for x in rows) - min(x["start"] for x in rows)), 1)
    tell("the first token")
    out["first_ms"] = round(1000 * sorted(s.ask(f"Question {run + i}: which day comes after Monday?", 16)["first"] for i in range(3))[1])
    if ctx >= READ_CTX:
        tell("reading")
        rows = [s.ask(long_text(i, run), 16) for i in (1, 2)]
        if not any(x["known"] > 0.1 * x["prompt"] for x in rows):
            out["read"], out["read_tokens"] = round(sum(x["prompt"] for x in rows) / sum(x["first"] for x in rows)), round(sum(x["prompt"] for x in rows) / len(rows))
    return out


def speeds(d, terminal, yes):
    """the measurement with the user's consent, or None with a word why not"""
    port = str((d.get("settings") or {}).get("port", {}).get("value") or "")
    s = Server(port if port.isdigit() else "8080")
    without = "The result comes without speeds."
    if not s.is_the_one(d):
        return say(f"The engine of this start does not run now. {without} To add them, start it and run this in a second terminal.", 2, yellow)
    before = s.state()
    if before and before[0]:
        return say(f"The engine is answering somebody right now. {without} Run this again when it is idle.", 2, yellow)
    if not yes and not terminal:
        return say(f"There is no terminal here to ask whether the speed may be measured. {without} With --yes it is measured.", 2, yellow)
    if not yes and not choose("Measure how fast it is, too?", WHAT, "measure it", "only what it took of the memory"):
        return None
    try:
        got = measure(s, d["took"]["context"], d["took"].get("max_seqs"), lambda what: say(f"Measuring: {what} ...", 2, dim))
    except (OSError, ValueError, LookupError, TypeError) as ex:
        why = "the server refused a question" if isinstance(ex, urllib.error.HTTPError) else str(ex) if type(ex) is ValueError else "the connection broke"
        return say(f"The measurement did not work: {why}. {without}", 2, yellow)
    after = s.state()
    if before and after and (after[0] or None not in (before[1], after[1]) and after[1] - before[1] > s.asked):
        return say(f"Somebody else used the engine meanwhile, so the numbers would be wrong. {without}", 2, yellow)
    return got


# ------------------------------------------------------------------------------------------------ the text
def model_name(r):
    o = next((x for x in MODELS[r["model"]]["can"].get("checkpoint", {}).get("options") or [] if x[0] == r["version"]), None)
    return MODELS[r["model"]]["name"] + (f", {o[1]}" if o else ", a copy of its own" if r["version"] == "own" else "")


def options(r):
    """the settings in the common names, with the values that the options take"""
    return [f"{choices.common.flag(k)} {command.word(k, v) if k not in ('steer', 'drafts') else v}" for k, v in r["choice"].items()]


def wrapped(r):
    """JSON in lines that a terminal does not break"""
    lines = [""]
    for x in re.split(r'(?<=,) (?=["{])', json.dumps(r)):
        if len(lines[-1]) + 1 + len(x) > 78:
            lines.append("")
        lines[-1] += (" " if lines[-1] else "") + x
    return "\n".join(lines)


def markdown(r):
    n, e, x, cards = lambda v: f"{v:,}" if isinstance(v, int) and v else "-", r["estimate"], r["real"], r["cards"]
    one = lambda c: f"{c['name']}, {starts.size(c)} GB"
    alike, slots = len(set(map(one, cards))) == 1, ", ".join(sorted({c["pcie"] or "?" for c in cards}))
    title = starts.named(cards) if alike else " + ".join(c["name"] for c in cards)
    p2p = {None: "", "some": "; P2P: between some of them"}.get(r["p2p"], f"; P2P: {r['p2p']}")
    ram = f"{choices.sold(r['ram_gib'])} GB of RAM" if r["ram_gib"] else "RAM: ?"
    build, where = f" (build {r['build']})" if r["build"] else "", {"ram": " (in RAM)", "vram": " (on the cards)"}.get(x["kv_place"], "")
    set_ = " ".join(f"`{o}`" for o in options(r)) or "none, as the engine does by itself"
    out = [f"### {MODELS[r['model']]['name']} on {title}", "", "| | |", "|---|---|", f"| QEngine | {r['qengine'] or '?'}{build}, {r['system']} |", f"| Model | {model_name(r)} |",
           f"| Cards | {f'{len(cards)} x {one(cards[0])}' if alike else ' + '.join(map(one, cards))} |", f"| Slots | PCIe {slots}{p2p} |", f"| Driver | {r['driver']} |", f"| Computer | {ram}, {r['threads']} threads |",
           f"| Processor | {r['cpu'] or '?'} |", "", flow("Options: " + set_, 0), "", "| | Estimated | Real |", "|---|---:|---:|", f"| One conversation, tokens | {n(e['ctx'])} | {n(x['ctx'])} |"]
    if not MODELS[r["model"]]["size_facts"].get("lent"):
        out.append(f"| All conversations, tokens{where} | {n(e['pool'])} | {n(x['pool'])} |")
    out += [f"| Card {i}, GB | {e['vram'][i] if i < len(e['vram']) else '-'} | {v} |" for i, v in enumerate(x["vram"])]
    out.append(f"| RAM of the server, GB | {e['ram'] or '-'} | {x['ram'] or '-'} |")
    if r.get("speed"):
        s = r["speed"]
        rows = (("Writing code, one conversation", "code", "tokens/s"), ("Writing prose, one conversation", "prose", "tokens/s"), ("Writing, four at once, together", "four", "tokens/s"), (f"Reading a prompt of {n(s.get('read_tokens'))} tokens", "read", "tokens/s"), ("First token of a short question", "first_ms", "ms"))
        out += ["", "| Speed (fixed prompts, greedy) | |", "|---|---:|", *(f"| {a} | {s[k]:,} {u} |" for a, k, u in rows if k in s)]
    return "\n".join(out + ["", "```json", wrapped(r), "```"])


def link(r):
    """the form with the JSON filled in, or "" when that is too long for a browser"""
    q = urllib.parse.urlencode({"title": f"Result: {MODELS[r['model']]['name']} on {starts.named(r['cards'])}".replace("cards like yours", f"{len(r['cards'])} cards"), "result": "```json\n" + json.dumps(r, separators=(",", ":")) + "\n```"}, quote_via=urllib.parse.quote, safe=":,/")
    return f"{FORM}&{q}" if len(FORM) + len(q) < LINK_MAX else ""


def run(kept, terminal, yes):
    """prints everything; -> the key of the model"""
    d = last_start()
    r = collect(d, kept)
    print()
    say(f"The last start: {MODELS[r['model']]['name']}, {d.get('time')}.")
    got = speeds(d, terminal, yes)
    if got:
        r["speed"] = got
    text, url = markdown(r), link(r)
    print("\n" + dim("-" * 79) + f"\n{text}\n" + dim("-" * 79) + "\n")
    say([("Nothing was sent.", bold), "The text between the lines is all there is: no names, folders, serial numbers or conversations. If you want to share it, copy it into this form (you need a GitHub account):"])
    print(f"\n    {FORM}\n")
    if url:
        say("Or open this link, which has the part for programs filled in already:")
        print(f"\n{url}\n")
    return r["model"]
