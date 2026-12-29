#!/usr/bin/env python3
"""A result that a user sent in with ./start.sh --share goes into tools/setup/starts.json, from which the setup says what its estimates are based on.

  python3 tools/setup/add_result.py [FILE]               look at the text of an issue (FILE or stdin): is it right, how far is the estimate off; nothing is written
  python3 tools/setup/add_result.py [FILE] --issue 231   the same, then add it with this source; the page of all results goes to stdout
  python3 tools/setup/add_result.py --table              only that page (docs/results.md)
  python3 tools/setup/add_result.py --audit DIR VERSION  my own starts with everything measured, from the raw data of audit.py (its QE_OUT); they replace those of the audit before

The text comes from strangers. Only its one JSON block is read, every field has a type, a range and a form (check()), unknown fields are refused, and nothing of the rest is
printed. The names in it are letters, digits, blanks and - only, so they cannot be a link or markup in a page. Whether the numbers are true nobody can check: they are marked as
a user's. Exit codes: 0 fine, 1 refused, 2 the command line is wrong."""
import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tools.setup import sizing, starts  # noqa: E402

LIMIT = 65536            # characters of an issue
LOOSE = 0.5              # tests/test_setup_sizing.py: a result of a user may be off by this part of the tokens; more needs a look at sizing.py first
MODELS = sizing.CAP["models"]
CARD = r"(?=.*\d)(RTX|GTX|TITAN|Quadro|Tesla|CMP|GH|GB|[ABHLPTV]\d)[A-Za-z0-9 -]{1,40}"
CPU = r"((AMD|Intel|Ampere|Genuine|Virtual|Common|QEMU|Cortex|Neoverse|Xeon|13th|12th|11th|14th)[A-Za-z0-9 -]{0,60})?"


class Refused(Exception):
    pass


# ------------------------------------------------------------------------------------------------ what a field may be
def number(lo, hi, whole=False, none=False):
    def f(v, at):
        if v is None and none:
            return
        if type(v) is not int and (whole or type(v) is not float) or type(v) is float and not math.isfinite(v):
            raise Refused(f"{at} is not {'a whole number' if whole else 'a number'}")
        if not lo <= v <= hi:
            raise Refused(f"{at} is not between {lo:g} and {hi:g}")
    return f


def text(form, what):
    def f(v, at):
        if type(v) is not str or len(v) > 80 or not re.fullmatch(form, v, re.A):
            raise Refused(f"{at} is not {what}")
    return f


def one_of(*values):
    def f(v, at):
        if not any(type(v) is type(x) and v == x for x in values):
            raise Refused(f"{at} is not one of {', '.join(map(str, values))}")
    return f


def numbers(lo, hi):
    def f(v, at):
        if type(v) is not list or len(v) > 8:
            raise Refused(f"{at} is not a list of numbers")
        for i, x in enumerate(v):
            number(lo, hi)(x, f"{at}[{i}]")
    return f


def fields(form, optional=()):
    def f(v, at):
        if type(v) is not dict:
            raise Refused(f"{at or 'the block'} is not an object")
        dot = at + "." if at else ""
        if set(v) - set(form):
            raise Refused(f"{at or 'the block'} has {len(set(v) - set(form))} fields that no result has")
        for k in form:
            if k in v:
                form[k](v[k], dot + k)
            elif k not in optional:
                raise Refused(f"{dot}{k} is missing")
    return f


TOKENS, GBS, SPEED = number(256, 1 << 28, True), number(0, 8192), number(0.1, 200000)


def choice(model):
    """what may be chosen for this model; values as in starts.json"""
    can, kv = MODELS[model]["can"], [b for _, b, _ in sizing.forms(model)]
    form = dict(max_ctx=number(256, 1 << 24, True), max_seqs=number(1, 512, True), idle_ram=GBS, free_ram=GBS, cpu_threads=number(1, 1024, True), kv_place=one_of("ram", "vram"), kv_bits=one_of(*kv),
                free_vram=text(r"\d{1,3}(\.\d{1,3})?(,\d{1,3}(\.\d{1,3})?){0,7}", "GB, one value a card"), split=text(r"tp|pp|copies|auto|[1-9](\+[1-9]){1,7}", "a way to share the work"), links=one_of("auto", "p2p", "host"), drafts=one_of("auto", "off", "mtp", "dflash", "own"),
                weights=one_of("fast", "original"), sparse_prompts=one_of(0, 1), vision=one_of(0, 1), think=one_of(0, 1), disk_cache=one_of("own"), steer=one_of("own"), reasoning_effort=one_of(*can["thinking"]["levels"]))

    def pool(v, at):
        (text(r"\d{1,4}(\.\d{1,3})?GB", "tokens or GB") if type(v) is str else TOKENS)(v, at)
    return fields(dict(form, kv_pool=pool), {*form, "kv_pool"})


def check(d):
    """raises Refused with the reason, or returns the result"""
    if type(d) is not dict or type(d.get("schema")) is not int:
        raise Refused("the block has no schema number: it is not from ./start.sh --share")
    if d["schema"] != 1:
        raise Refused("this schema number is not known here: a newer QEngine wrote it")
    if type(d.get("model")) is not str or d["model"] not in MODELS:
        raise Refused("model is not one that QEngine has")
    m, lines = MODELS[d["model"]], [x[0] for x in MODELS[d["model"]]["can"].get("checkpoint", {}).get("options") or [["", ""]]]
    card = fields(dict(name=text(CARD, "the name of an NVIDIA card"), arch=text(r"\d{1,2}\.\d", "a version like 8.6"), total_mb=number(4000, 400000, True), free_mb=number(0, 400000, True, True), display=one_of(True, False), stays=one_of(True), pcie=text(r"([1-7]\.0 x(1|2|4|8|16))?", "a slot like 4.0 x16")), {"stays"})

    def cards(v, at):
        lo, hi = m["needs"]["cards"]
        if type(v) is not list or not lo <= len(v) <= hi:
            raise Refused(f"cards is not a list of {lo} to {hi} cards, as {m['name']} takes them")
        for i, x in enumerate(v):
            card(x, f"cards[{i}]")
            if (x["free_mb"] or 0) > x["total_mb"]:
                raise Refused(f"cards[{i}] has more free memory than it has")
    top = max(1 << 22, m["can"]["ctx"]["max"])
    fields(dict(schema=number(1, 1, True), qengine=text(r"\d{1,2}\.\d{1,3}\.\d{1,3}(-[a-z0-9.]{1,20})?", "a version like 2.7.3"), build=text(r"([0-9a-f]{7,40})?", "a build number"), system=one_of("Linux", "Windows", "Linux in a container"), model=one_of(d["model"]), version=one_of(*lines, "own"),
                driver=text(r"\d{3}\.\d{2,3}(\.\d{2,3})?", "a driver like 615.71.09"), p2p=one_of("yes", "no", "some", None), cards=cards, ram_gib=number(4, 8192), cpu=text(CPU, "the name of a processor"), threads=number(1, 2048, True), choice=choice(d["model"]),
                estimate=fields(dict(ctx=number(0, 1 << 28, True), pool=number(0, 1 << 28, True), vram=numbers(0, 400), ram=number(0, 8192, none=True))),
                real=fields(dict(ctx=number(256, top, True), pool=TOKENS, seqs=number(1, 512, True), kv_place=one_of("ram", "vram"), vram=numbers(0.1, 400), ram=number(0.1, 8192, none=True))),
                speed=fields(dict(code=SPEED, prose=SPEED, four=SPEED, first_ms=number(1, 3600000, True), read=SPEED, read_tokens=number(1000, 100000, True)), {"code", "prose", "four", "first_ms", "read", "read_tokens"})), {"speed"})(d, "")
    r = d["real"]
    if r["vram"] and len(r["vram"]) != len(d["cards"]):
        raise Refused("real.vram has not one value for every card")
    if any(v > c["total_mb"] * 1048576 / 1e9 + 0.2 for v, c in zip(r["vram"], d["cards"])):
        raise Refused("real.vram: more than the card has")
    if r["ram"] and r["ram"] > d["ram_gib"] * 1.074 + 1:
        raise Refused("real.ram: more than the computer has")
    if r["pool"] < 0.9 * r["ctx"]:
        raise Refused("real.pool is smaller than one conversation")
    if ("read" in d.get("speed", {})) != ("read_tokens" in d.get("speed", {})):
        raise Refused("speed.read and speed.read_tokens belong together")
    return d


def once(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise Refused("the block names a field twice")
    return d


def nonsense(x):
    raise Refused("the block has a number that is none")


def read(raw):
    """bytes of an issue -> the checked result"""
    if len(raw) > LIMIT:
        raise Refused(f"the text is longer than {LIMIT:,} characters")
    try:
        t = raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise Refused("the text is not UTF-8") from None
    blocks = re.findall(r"^```json[ \t]*\n(.*?)^```[ \t]*$", t, re.S | re.M)
    if len(blocks) != 1:
        raise Refused(f"it needs exactly one block that starts with ```json, and has {len(blocks)}")
    try:
        d = json.loads(blocks[0], object_pairs_hook=once, parse_constant=nonsense)
    except RecursionError:
        raise Refused("the block is nested too deeply") from None
    except ValueError:
        raise Refused("the block is not JSON: was a part of it lost while copying?") from None
    return check(d)


# ------------------------------------------------------------------------------------------------ into the file
def start_of(d, issue):
    """in the form of starts.json"""
    s = dict(model=d["model"], version=d["qengine"], date=time.strftime("%Y-%m-%d"), issue=issue, cards=d["cards"], ram_total_gb=d["ram_gib"], choice=dict(d["choice"]), real={k: v for k, v in d["real"].items() if v not in (None, [])},
             **{k: d[k] for k in ("system", "driver", "p2p", "cpu", "threads")})
    if d["version"] not in ("", "own", (MODELS[d["model"]]["can"].get("checkpoint", {}).get("options") or [[""]])[0][0]):
        s["choice"]["checkpoint"] = d["version"]
    if d["version"] == "own":
        s["note"] = "a copy of the model of the user's own"
    if d.get("speed"):
        s["speed"] = d["speed"]
    return s


def off(real, estimated):
    return f"{100 * (estimated / real - 1):+.0f} %" if real else "-"


def difference(s, data):
    """the start beside today's estimate, for whoever adds it; -> (text, is it within what the test allows)"""
    p, x = sizing.plan(s["model"], starts.computer(s, data), s["choice"]), s["real"]
    lent = MODELS[s["model"]]["size_facts"].get("lent")
    rows = [("one conversation, tokens", p["ctx"], x["ctx"], off(x["ctx"], p["ctx"])), *([] if lent else [("all together, tokens", p["pool_tokens"], x["pool"], off(x["pool"], p["pool_tokens"]))]),
            *((f"card {i}, GB", a, b, f"{a - b:+.1f} GB") for i, (a, b) in enumerate(zip(p["vram_gb"], x.get("vram", [])))), *([("RAM of the server, GB", p["ram_gb"], x["ram"], f"{(p['ram_gb'] or 0) - x['ram']:+.1f} GB")] if "ram" in x else [])]
    out = [f"{MODELS[s['model']]['name']} on {' + '.join(c['name'] + ' ' + str(starts.size(c)) + ' GB' for c in s['cards'])}, QEngine {s['version']}, {shown(s)}", f"{'':26}{'estimated':>14}{'real':>14}{'off by':>10}"]
    out += [f"{a:26}{b:>14,}{c:>14,}{d:>10}" for a, b, c, d in rows]
    return "\n".join(out), p["loads"] and within(p, x, lent)


def within(p, x, lent=False):
    """a start of a user against its estimate, as tests/test_setup_sizing.py holds it"""
    return all(abs(a / b - 1) <= LOOSE for a, b in ((p["ctx"], x["ctx"]), *(() if lent else ((p["pool_tokens"], x["pool"]),))))


def add(d, issue, path=starts.FILE):
    data = starts.load(path)
    if not data["starts"]:
        raise Refused(f"{os.path.basename(path)} cannot be read")
    s = start_of(d, issue)
    for x in data["starts"]:
        if x.get("issue") == issue:
            raise Refused(f"the result of issue #{issue} is there already")
        if x.get("issue") and all(x.get(k) == s.get(k) for k in ("model", "version", "cards", "choice", "real", "cpu")):
            raise Refused(f"the same result is there already, from issue #{x['issue']}")
    data["starts"].append(s)
    with open(path + ".new", "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=1))
    os.replace(path + ".new", path)
    return data


# ------------------------------------------------------------------------------------------------ the page
def shown(s):
    """the settings of a start in the common names"""
    c = {k: v for k, v in s["choice"].items()}
    tok = lambda v: sizing.tok(v) if isinstance(v, int) else str(v)
    return ", ".join(f"`--{k.replace('_', '-')} {tok(v) if k in ('max_ctx', 'kv_pool') else v}`" if k != "checkpoint" else f"{v} version" for k, v in c.items()) or "usual settings"


def span(values):
    lo, hi = thousands(min(values)), thousands(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def cards_text(s, data):
    c = starts.cards_of(s, data)
    if len({(y["name"], starts.size(y)) for y in c}) == 1:
        return f"{len(c)} x {c[0]['name']}, {starts.size(c[0])} GB"
    return " + ".join(f"{y['name']} {starts.size(y)} GB" for y in c)


def from_audit(folder, version, data):
    """the raw.json files of audit.py as starts: with the settings as they were given, but for the cards, which the row names"""
    new = []
    for d, _, files in sorted(os.walk(folder)):
        if "raw.json" in files:
            with open(os.path.join(d, "raw.json"), encoding="utf-8") as f:
                x = json.load(f)
            if x["bad"]:
                raise Refused(f"{x['model']}, {x['case']}: {'; '.join(x['bad'])}")
            at, q = x["choice"]["cards"].split(","), x["asked"]
            real = dict(pool=x["pool"], ctx=x["context"], vram=[q["server_cards"][i] for i in at], ram=round(q["server_ram"] - q["waiting"] + q["to_come"], 1))
            if q["waiting"] or q["limit"]:
                real["idle_ram"] = q["waiting"] or q["limit"]
            new.append(dict(model=x["model"], version=version, date=x["time"][:10], cards=[{k: c.get(k) for k in ("total_mb", "free_mb", "display", "sms")} for c in x["computer"]["cards"] if str(c["index"]) in at],
                            choice={k: v for k, v in x["choice"].items() if k != "cards"}, case=x["case"], real=real, log=[], audit=True))
    if not new:
        raise Refused(f"no raw.json in {folder}")
    order = list(MODELS)
    data["starts"] = [s for s in data["starts"] if not s.get("audit")] + sorted(new, key=lambda s: (order.index(s["model"]), len(s["cards"]), not s["case"].startswith("recommended")))
    return data


def in_ram(s, data):
    """what of the model and of the running conversations lies in RAM in this start, by the setup's own count; "" when nothing does"""
    p = sizing.plan(s["model"], starts.computer(s, data), s["choice"])["ram_parts_gb"]
    parts = [("part of the model", p["experts"] + p["tables"]), ("running conversations", p["conversations"])]
    return ", ".join(f"{what} (about {gb:.0f} GB)" for what, gb in parts if gb >= 0.5)


def page(data):
    """docs/results.md: a row for a start, with what it took. My older starts, which did not measure the RAM, are only shown where nothing else is known: on cards that were held to a smaller size"""
    users, full = [s for s in data["starts"] if s.get("issue")], [s for s in data["starts"] if s.get("audit")]
    small = [s for s in data["starts"] if s.get("held")]
    out = ["# What fits on which cards", "", "<!-- made by tools/setup/add_result.py --table; do not edit by hand -->", "", "Back to the [README](../README.md).", "",
           "Real starts: which settings, how much memory they took, and how much text fitted. For your own computer `./start.sh` tells it before you start.", "",
           "**Models:** " + " · ".join(f"[{m['name']}](#{re.sub(r'[^a-z0-9 -]', '', m['name'].lower()).replace(' ', '-')})" for k, m in MODELS.items() if any(s["model"] == k for s in full + users + small)), "",
           "## How to read the tables", "",
           f"- **My computer:** up to three {data.get('card')} cards with 24 GB and {data['ram_total_gb']:.0f} GB of RAM. Every row is one start, measured after the first answer.",
           "- **RAM:** what the model itself takes. Conversations that wait come on top, in RAM that is free ([how much each takes](kv-cache.md)); you can limit them with `--idle-ram`.",
           "- **Each card:** what the server takes of it. Most models fill the cards on purpose, because free memory becomes room for conversations.",
           "- **One conversation, all together:** the longest conversation, and the room for all that run, in tokens. 1K is about 1,000 tokens, or 750 words.", "",
           "Is your computer another one? Start a model and run `./start.sh --share` in a second terminal. It shows a text without anything private and the address of the form."
           + ("" if users else " So far nobody has sent one."), ""]
    for key, m in MODELS.items():
        mine, theirs, held = ([s for s in x if s["model"] == key] for x in (full, users, small))
        if not mine and not theirs and not held:
            continue
        lent = m["size_facts"].get("lent")
        room = lambda s: "shared with the model" if lent else thousands(s["real"]["pool"])
        out += [f"## {m['name']}", ""]
        if mine:
            lies = [in_ram(s, data) for s in mine]
            extra = any(lies)                                          # (a column only for models that keep something there)
            out += ["| Cards | Settings | RAM |" + (" What lies in RAM |" if extra else "") + " Each card | One conversation | All together |", "|---|---|:---:|" + ("---|" if extra else "") + ":---:|:---:|:---:|"]
            out += [f"| {len(s['cards'])} | {'**as the setup recommends**' if s['case'].startswith('recommended') else shown(dict(s, choice={k: v for k, v in s['choice'].items() if k != 'free_vram'}))} | {s['real']['ram']:.0f} GB |" + (f" {what or 'nothing of it'} |" if extra else "") + f" {' / '.join(f'{v:.0f}' for v in s['real']['vram'])} GB | {thousands(s['real']['ctx'])} | {room(s)} |" for s, what in zip(mine, lies)]
            if not extra:
                out += ["", "The model and its running conversations lie on the cards; the RAM is what the server itself needs."]
            out.append("")
        if held:
            out += ["Smaller cards, imitated: a card of 24 GB was told to use less. The RAM was not measured in these starts.", "", "| Cards | Settings | One conversation | All together |", "|---|---|:---:|:---:|"]
            out += [f"| {len(starts.cards_of(s, data))} x {starts.size(starts.cards_of(s, data)[0])} GB | {shown(s)} | {thousands(s['real']['ctx'])} | {room(s)} |"
                    for s in sorted(held, key=lambda s: (len(s["cards"]), -starts.size(starts.cards_of(s, data)[0])))]
            out.append("")
        if theirs:
            out += ["From users: I have not measured these myself.", "", "| Cards | RAM of the computer | Settings | One conversation: estimated / real | All together: estimated / real | Writing: code / prose / four at once, tokens/s | Reading, tokens/s | First token | Source |",
                    "|---|:---:|---|:---:|:---:|:---:|:---:|:---:|---|"]
        for s in theirs:
            est, x, v = sizing.plan(key, starts.computer(s, data), s["choice"]), s["real"], s.get("speed", {})
            both = lambda a, b: f"{thousands(a) if a else '-'} / {thousands(b)}"
            n = lambda k: f"{v[k]:,.0f}" if k in v else "-"
            out.append(f"| {cards_text(s, data)} | {round(s['ram_total_gb'])} GiB | {shown(s)} | {both(est['ctx'], x['ctx'])} | {'shared with the model' if lent else both(est['pool_tokens'], x['pool'])} | {n('code')} / {n('prose')} / {n('four')} | {n('read')} | "
                       + (f"{v['first_ms']:,.0f} ms " if "first_ms" in v else "- ") + f"| [#{s['issue']}](https://github.com/bpx03/QEngine/issues/{s['issue']}), QEngine {s['version']} |")
        if theirs:
            out.append("")
    return "\n".join(out)


def thousands(n):
    """384 x 1,024 and 393,184 side by side: both by 1,000, so that the larger one also looks larger"""
    return sizing.tok(n if n % 1024 or n >= 950000 else n + 1)


def main(argv=None, path=starts.FILE):
    ap = argparse.ArgumentParser(prog="add_result.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="the text of the issue; without it: stdin")
    ap.add_argument("--issue", type=int, help="its number: adds the result")
    ap.add_argument("--table", action="store_true", help="only print the page of all results")
    ap.add_argument("--audit", nargs=2, metavar=("DIR", "VERSION"), help="my own starts, from the raw data of audit.py")
    a = ap.parse_args(argv)
    if a.audit:
        try:
            data = from_audit(*a.audit, starts.load(path))
        except Refused as ex:
            print(ex, file=sys.stderr)
            return 1
        with open(path + ".new", "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1))
        os.replace(path + ".new", path)
        print(page(data))
        return 0
    if a.table:
        print(page(starts.load(path)))
        return 0
    if a.issue is not None and not 0 < a.issue < 10 ** 7:
        ap.error("--issue: the number of the issue")
    try:
        if a.file:
            with open(a.file, "rb") as f:
                raw = f.read(LIMIT + 1)
        else:
            raw = sys.stdin.buffer.read(LIMIT + 1)
        d = read(raw)
        told, fine = difference(start_of(d, a.issue or 0), starts.load(path))
        print(told, file=sys.stderr)
        if not fine:
            print(f"\nThe estimate is off by more than {100 * LOOSE:.0f} %: tests/test_setup_sizing.py will fail with this result until tools/setup/sizing.py is right for it (or the result is wrong).", file=sys.stderr)
        if a.issue is None:
            print("\nLooks right. Nothing was added: --issue NUMBER does that.", file=sys.stderr)
            return 0
        data = add(d, a.issue, path)
    except OSError as ex:
        print(f"{a.file}: {ex.strerror}", file=sys.stderr)
        return 1
    except Refused as ex:
        print(f"Refused: {ex}.", file=sys.stderr)
        return 1
    print(f"\nAdded, from issue #{a.issue}. The page of all results follows.", file=sys.stderr)
    print(page(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
