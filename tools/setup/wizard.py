"""The setup wizard: ./start.sh (this computer, model, folder, settings, download, build, start) and the questions of ./build.sh without a name (--build).

What can be chosen and what it costs: choices.py; the command: command.py; downloads: hub.py; tools and packages: prereq.py; is the engine built: built.py; the
terminal: talk.py. Answers are kept in ~/.config/qengine/setup.json. Nothing is written, downloaded or built before the user has agreed to it.
Exit codes: 0 done, 1 something failed, 2 the command line is wrong or questions have no terminal, 3 something is missing that only the user can bring, 130 Ctrl+C."""
import argparse
import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

from . import built, choices, command, hub, hw, prereq, report, share, sizing, starts, talk
from .choices import GB, GIB, MODELS, ROOT, Setup, common, look, many, sold, tok
from .talk import Back, Quit, ask, bold, choose, cyan, dim, flow, green, red, say, title, yellow

OK, FAILED, USAGE, MISSING, STOPPED = 0, 1, 2, 3, 130
NOTHING = "Nothing was changed. Run it again at any time."
stage = {"text": NOTHING}             # what Ctrl+C says at this moment
FULL = 3e9                            # more than this in use on a card is another program, not a desktop


class End(Exception):
    """the run ends here: (exit code, text)"""


# ------------------------------------------------------------------------------------------------ what is kept
def kept_file():
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "qengine", "setup.json")


def load_kept():
    """{last, defaults, share}; an old or broken file counts as none. share: {asked: models whose start was offered for sharing or shared, never: the user said no}"""
    try:
        with open(kept_file(), encoding="utf-8") as f:
            d = json.load(f)
        return {"last": d.get("last") if isinstance(d.get("last"), dict) else None, "defaults": d["defaults"] if isinstance(d.get("defaults"), dict) else {},
                "share": d["share"] if isinstance(d.get("share"), dict) and isinstance(d["share"].get("asked", []), list) else {}}
    except (OSError, ValueError, AttributeError):
        return {"last": None, "defaults": {}, "share": {}}


def save_kept(d):
    p = kept_file()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".new", "w", encoding="utf-8") as f:
            json.dump({"format": 1, **d}, f, indent=1)
        os.replace(p + ".new", p)
    except OSError as ex:
        say(f"(your choices could not be saved: {ex.strerror})", 2, yellow)


def share_kept(asked=None, never=None):
    """remembers that this model was offered or shared, or that the user does not want to be asked"""
    d = load_kept()
    d["share"] = {"asked": sorted({x for x in d["share"].get("asked", []) if isinstance(x, str)} | ({asked} if asked else set())), "never": bool(d["share"].get("never")) if never is None else never}
    save_kept(d)


def machine(pc):
    return [[c["name"], choices.card_gb(c)] for c in pc["cards"]]


def record(s):
    return {"model": s.key, "folder": s.folder, "mine": s.mine, "cards": machine(s.hw), "as_is": s.as_is}


def restore(d, pc):
    """(a Setup from what record() has written, what could not be taken over) or (None, "")"""
    if not isinstance(d, dict) or d.get("model") not in MODELS or not isinstance(d.get("mine"), dict):
        return None, ""
    m, mine, lost = MODELS[d["model"]], {}, []
    for k, v in d["mine"].items():
        try:
            if k == "checkpoint" and v in [o[0] for o in m["can"].get(k, {}).get("options", [])] or k == "desk" and isinstance(v, (int, float)) and 0 <= v < 100:
                mine[k] = v
            elif k in command.ORDER and k != "cards":
                mine[k] = command.value(k, command.word(k, v))
            elif k != "cards" and v is not None:
                lost.append(k)
        except (ValueError, TypeError):
            lost.append(k)                         # (a file that somebody has edited, or a vector that is gone)
    changed = d.get("cards") != machine(pc)
    if "cards" in d["mine"]:
        ids = re.findall(r"\d+", str(d["mine"]["cards"]))
        lo, hi = m["needs"]["cards"]
        if not changed and lo <= len(ids) <= hi and all(i in [str(c["index"]) for c in pc["cards"]] for i in ids):
            mine["cards"] = ",".join(ids)
        else:
            mine.pop("free_vram", None)
    mine = {k: v for k, v in mine.items() if v is not None}
    s = Setup(d["model"], pc, d["folder"] if isinstance(d.get("folder"), str) else "", mine)
    s.as_is = d.get("as_is") is True
    return s, " ".join(x for x in ("The cards of this computer are not the same as then: the settings are made for the ones that are here now." if changed else "",
                                   f"Left out, because it does not hold any more (a file that is gone, or another value): {', '.join(common.flag(k) for k in lost)}." if lost else "") if x)


# ------------------------------------------------------------------------------------------------ this computer
def computer():
    pc = hw.detect()
    links = report.links() if len(pc["cards"]) > 1 else {}
    pc["p2p"] = bool(links) and all(v[0] for v in links.values())
    return pc


def used_gb(card):
    if card.get("free_mb") is None or not card.get("total_mb"):
        return None
    return (card["total_mb"] - card["free_mb"]) * 1048576 / GB


def show_computer(pc):
    print("\n" + bold("This computer"))
    for c in pc["cards"]:
        u = used_gb(c)
        print(f"  Card {c['index']}   {c['name']}, {choices.card_gb(c)} GB" + (f", {u:.1f} GB in use" if u is not None else "") + (", draws your screen" if c["display"] else ""))
    if any((used_gb(c) or 0) * GB > FULL for c in pc["cards"]):
        say("! Another program is using the cards. The estimates below are for free cards: end it before the start.", 2, yellow)
    if not pc["cards"]:
        print("  Cards    " + ("an NVIDIA card is there, but its driver does not answer" if pc.get("nvidia") and not pc.get("driver") else "no NVIDIA card found"))
    free = hub.free_bytes(ROOT)
    print(f"  RAM      {str(sold(pc['ram_total_gb'])) + ' GB' if pc.get('ram_total_gb') else '?'}\n  Disk     {f'{free / GB:.0f} GB free here' if free is not None else '?'}")
    for k, v in report.short():
        print(f"  {k.ljust(8)} " + flow(v, 11, 11))


def need_driver(pc):
    """ends the run when no card can be used"""
    m = next((x for x in prereq.missing(pc) if x["key"] == "driver"), None)
    if m or not pc["cards"]:
        raise End(MISSING, f"Missing: {m['what']}. {m['why']}" if m else "No NVIDIA card was found.")


# ------------------------------------------------------------------------------------------------ model and folder
def pick_model(pc, now=None):
    all_ = choices.judge_all(pc)
    good = [(k, j) for k, j in all_ if j["ok"]]
    best = next((k for k, j in good if not j["slow"]), None)
    title("Which model?", "These models fit this computer.")
    bad = [f"{MODELS[k]['name']} ({j['why']})" for k, j in all_ if not j["ok"]]
    if bad:
        say("Not on this computer: " + ", ".join(bad), 2, dim)
    o = []
    for k, j in good:
        m, e = MODELS[k], hub.entry(MODELS[k]["repo"])
        o.append((k, m["name"], [f"{m['size']} GB", m["about"], (j["slow"], yellow), ("recommended" if k == best else "", green), ("downloaded" if have(e) else "", green)]))

    def other(t):
        k, wrong = choices.find(t)
        if not k:
            return wrong if len(t) > 2 and not t.isdecimal() else None
        j = dict(all_)[k]
        if j["ok"]:
            return k, ""
        if len(pc["cards"]) < MODELS[k]["needs"]["cards"][0]:
            return f"{MODELS[k]['name']} {j['why']}, this computer has {len(pc['cards'])}."
        return k, f"By my estimate it does not run here: {j['why']}. You can try it anyway."
    if not good:
        say("By my estimate no model fits this computer.", 2, red)
        o = [("", "end here", "")]
    k = ask(dict(options=o, title=None, now=now if now in dict(good) else best or o[0][0], typed=("the name of another one, to try it anyway" if bad else "", other), show=lambda v: MODELS[v]["name"] if v else ""))
    if not k:
        raise Quit
    return k


def have(e):
    """is the model on this computer already"""
    return any((look(e, d) or {}).get("complete") for d in choices.places(e))


def address(s):
    """(http://HOST:PORT for this computer, who can use it): a server that listens on one address only is not at 127.0.0.1"""
    c = s.choice()
    host = str(c.get("host") or "127.0.0.1")
    own = host in ("127.0.0.1", "localhost", "::1")
    every = host in ("0.0.0.0", "::", "*")
    name = "127.0.0.1" if every else f"[{host}]" if ":" in host else host
    return f"http://{name}:{c.get('port', 8080)}", "(this computer only)" if own else "and from your network" if every else "(only at this address, also from your network)"


def ask_download(st, about=None):
    """True: download what is missing; False: not now, or, with somebody's own copy, go on with what is there"""
    if st and st["use"]:
        return choose("Download what is missing?", about, "download it before the engine starts", "no, use the files that are there")
    return choose("Download the model?", about, "download it before the engine starts", "not now, I put it there myself")


def right_folder(s, typed):
    """(folder, state, what to say) for a typed path, or a text that says what is wrong with it"""
    e, path = s.entry(), choices.absolute(typed)
    if os.path.isfile(path):
        return f"{typed} is a file. The folder of the model is needed."
    for d in (path, *(os.path.join(path, n) for n in hub.names(e))):
        d = hub.top(e, d)
        st = look(e, d)
        if st and (st["complete"] or os.path.exists(os.path.join(d, hub.RECORD))):
            is_ = choices.known(hub.model_path(e, d))
            if is_ and is_ != s.key:
                return f"There is a model in {d}, but it is not {s.m['name']}."
            return d, st, ""
    is_ = choices.known(path)
    if is_ and is_ != s.key:
        return f"There is a model in {path}, but it is not {s.m['name']}."
    if look(e, path) and os.path.basename(path) not in hub.names(e):
        if look(e, path)["have_gb"] > 0 and choices.known(path) == s.key:
            return path, look(e, path), ""
        d = os.path.join(path, e["folder"])        # (a folder with other things in it: the model gets its own)
        return d, look(e, d), f"That folder holds other files, so the model gets its own in it: {d}"
    return path, look(e, path), ""


def own_version(s):
    """a folder that holds another version than the one that was chosen: take that one"""
    o = s.can.get("checkpoint", {}).get("options")
    if not o or not s.folder:
        return
    name = os.path.basename(s.folder)
    by_name = next((x[0] for x in o if x[3] and x[3].split("/")[-1] == name), None)
    v = by_name or sizing.version(argparse.Namespace(version="", key=s.key, c={"folder": s.folder}))
    if v and v != s.version()[0]:
        s.put("checkpoint", v, o[0][0])
        say(f"That is the {s.version()[1]} version.", 2, green)
    elif not v and s.version()[0] in ("int6", "int8"):
        s.mine.pop("checkpoint")
        say(f"That is the {s.version()[1]} version.", 2, green)


def writable(folder):
    p = os.path.abspath(folder)
    while not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    return os.path.isdir(p) and os.access(p, os.W_OK)


def pick_folder(s):
    """asks where the model is or goes; True: it is to be downloaded"""
    e = s.entry()
    first = hub.top(e, s.folder) if s.folder else choices.usual_folder(e)[0]
    while True:
        remark = ""
        about = ["If you already have it, type the path of its folder."]
        if not s.folder and not first.startswith(ROOT + os.sep) and not look(e, first):
            about.append(f"The drive of this folder is too small ({(hub.free_bytes(ROOT) or 0) / GB:.0f} GB free), so another one is suggested.")
        found = {}

        def typed(t):
            if not re.search(r"^[~.]|/", t) and not os.path.isdir(choices.absolute(t)):      # ("yes", "ok", a number)
                return None if len(t) < 2 else f"There is no folder called {t} here. Enter takes the marked one; a new folder needs its path, for example ./{t} or ~/models."
            r = right_folder(s, t)
            if isinstance(r, str):
                return r
            found["remark"] = r[2]
            return r[0], ""
        s_folder = ask(dict(title="Where is the model, or where should it go?", about=about, options=[(first, choices.relative(first), "")], now=first, typed=("the path of another folder", typed), show=lambda v: ""))
        remark = found.get("remark", "")
        st = look(e, s_folder)
        if remark:
            say(remark)
        if st and st["complete"]:
            s.folder = s_folder
            say("Found the model there.", 2, green)
            own_version(s)
            return False
        need = st["need_gb"] if st else e["sizeGB"]
        free = (hub.free_bytes(s_folder) or 0) / GB
        also = f", with {s.m['also']}" if s.m.get("also") else ""
        if st and st["have_gb"] > 0:
            say([f"{st['have_gb']:.1f} of {st['total_gb']:.1f} GB are there. Still to download:", (f"{need:.1f} GB", bold), f"from huggingface.co/{e['hfRepo']}{also}"])
        else:
            say(["Not there yet. Download:", (f"{need:g} GB", bold), f"from huggingface.co/{e['hfRepo']}{also}"])
        if not writable(s_folder):
            say("This folder cannot be written. Choose another one.", 2, red)
            continue
        if free < need + 2:
            say(f"Only {free:.0f} GB are free on this drive, {need + 2:.0f} GB are needed. Choose a folder on another drive.", 2, red)
            continue
        say(["The folder:", (os.path.abspath(s_folder), bold)])
        say(f"{free:.0f} GB are free there. The download can be stopped and goes on where it was.", 2, dim)
        try:
            load = ask_download(st)
        except Back:
            continue
        s.folder, s.as_is = s_folder, bool(st and st["use"] and not load)
        return load


# ------------------------------------------------------------------------------------------------ the summary
def summary(s, load=False):
    c, p, m, can = s.choice(), s.plan(), s.m, s.can
    cards, lent, bar = s.cards(c), m["size_facts"].get("lent"), "=" * talk.width()
    n, ram = len(cards), p["kv_place"] == "ram"
    e, st = s.entry(), look(s.entry(), s.folder)
    idle, whole = sizing.idle_gb(p), sizing.full(p) if p["loads"] else ""
    print("\n" + bold(bar) + "\n" + bold(f" {m['name']} on {many(n, 'card')}") + "\n" + bold(bar))
    rows = [("Model folder", choices.relative(s.folder) + (f"   (downloaded first, {st['need_gb'] if st else e['sizeGB']:g} GB)" if load else "")),
            ("Cards", ", ".join(f"{x['index']}: {x['name']} {choices.card_gb(x)} GB" + (" (screen)" if x.get("display") else "") for x in cards))]
    if n > 1:
        ways = can["split"].get("ways")
        rows.append(("Work on the cards", choices.SPLIT[c.get("split", "auto")][0] if ways and c.get("split", "auto") in choices.SPLIT else str(c["split"]) if ways else can["split"]["is"] + ", the only way of this model"))
    if c.get("free_vram") and s.screen(c):
        at = next(i for i, x in enumerate(cards) if x.get("display"))
        keep = str(c["free_vram"]).split(",")
        rows.append(("Free for the desktop", f"{keep[min(at, len(keep) - 1)]} GB on card {cards[at]['index']}"))
    rows += [("One conversation", f"up to {tok(p['ctx'])} tokens, about {max(1, p['ctx'] * 600 // 262144)} pages" + (f"; {whole}" if whole else "")),
             ("All conversations", ("" if lent else f"about {tok(p['pool_tokens'])} tokens ({p['kv_form']}) ") + ("in RAM" if ram else "on the cards") + f", at most {p['seqs']} at once" + (" (in turns)" if can["slots"].get("turns") else "")),
             ("Stored as", p["kv_form"] + (f": {sizing.a_token(p)}".replace(f" ({p['kv_form']})", "") if p["loads"] else "")),
             ("Idle conversations", f"up to {idle:.0f} GB of RAM, about {many(sizing.idle_talks(p), 'conversation')} of 100K tokens" if idle else "not kept"),
             ("Images", ("yes, videos too" if "video" in can else "yes") if s.images() else "no" if "images" in can else "this model reads text only"),
             ("Steering vector", (os.path.basename(c["steer"]) if c.get("steer") else "none") if "vectors" in can else "not supported by this model")]
    v = s.version()
    if v:
        rows.append(("Version", v[1]))
    for k, name in (("mode", "Weights"), ("disk_cache", "Saved on disk"), ("long_prompts", "Faster long prompts")):
        q = choices.generic(k)(s) if can.get(k, {}).get("options") else None
        if q:
            rows.append((name, next(o[1] for o in q["options"] if o[0] == q["now"])))
    rows += [("Thinking", s.effort() + (f", at most {c['thinking_budget']} tokens" if c.get("thinking_budget") else "")),
             ("Address", "{}/v1  {}".format(*address(s)))]
    for k, v in rows:
        print(f"  {k.ljust(20)} " + flow(v, 23, 23))
    word, rest = starts.basis(s.key, cards, c, p)[0].split(" ", 1)
    print("\n" + flow([(word, bold), rest], 2))
    say("The engine fits the exact values when it starts. 1 GB is 1,000,000,000 bytes, so a card sold with 24 GB has 25.8.", 2, dim)
    if p["cards_gb"]:
        head, body = sizing.summary(p, s.hw)
        print()
        for name, values in [("GB", head), *body]:
            line = "  " + name.ljust(27) + "".join(x.rjust(8) for x in values)
            print((bold if "together" in name else dim if name == "GB" else str)(line.rstrip()))
        print()
    w = [x for x in p["notes"] if not x.startswith("Conversations: about")]   # (stands in the line above)
    if s.hw.get("ram_total_gb") and sold(s.hw["ram_total_gb"]) < s.ram()[1] and not any("needs about" in x for x in w):
        w.append(f"{s.ram()[1]} GB of RAM are recommended for this model.")
    if c.get("kv_place") == "ram" and "kv_place" not in s.mine:
        w.append(f"The conversations go to RAM: {s.why()['kv_place']}.")
    if s.narrow(c):
        w.append("So long a conversation fits on the cards only as long as the desktop takes no more memory than now. In RAM it is safe.")
    if c.get("disk_cache"):
        w.append("Conversations are saved on disk: this wears out an SSD. Every save writes the whole conversation again, 2 to 4 GB for 100K tokens. Without it they wait in RAM.")
    if "network" in address(s)[1]:
        w.append("Anyone in your network can use it: there is no password.")
    for x in w:
        print("  " + yellow("! ") + flow([(x, yellow)], 4, 4))
    print(f"\n  {bold('The command for this')} {dim('(you can also run it without the wizard)')}\n\n" + cyan(command.fold(["server/run.sh", *command.words(s)], 4, 2, " \\", 80)) + "\n")


# ------------------------------------------------------------------------------------------------ getting what is missing
def again(what):
    """after a failed step: another try, or the end"""
    talk.no_way_back("There is nothing to go back to here: y tries again, n ends.")
    if not choose(f"Try {what} again?", None, "try it again", "end here, a later ./start.sh goes on from here"):
        raise End(FAILED, "Stopped here. What is there stays; ./start.sh goes on from there.")


def attempt(run, what, asking):
    while True:
        try:
            return run()
        except hub.Problem as ex:
            say(str(ex), 2, red)
            if not asking:
                raise End(FAILED, "") from None
            again(what)


def with_bar(name, get):
    bar = talk.Bar(name)
    try:
        return get(bar)
    finally:
        bar.end()


def download(s, asking):
    e = s.entry()
    stage["text"] = "Stopped. The download goes on from here the next time: ./start.sh"
    st = attempt(lambda: with_bar(f"Downloading {s.m['name']}", lambda bar: hub.download(e, s.folder, bar)), "the download", asking)
    if not st["complete"]:
        raise End(FAILED, f"The download is not complete: {', '.join(st['missing'][:3])}. ./start.sh goes on with it.")
    choices._asked.clear()
    new, old = st.get("fetched", 0), st.get("kept", 0)
    say(("Complete. Every file has the checksum that Hugging Face names for it." if not old else (f"Complete. {many(new, 'file')} downloaded now, with the right checksum; " if new else "Complete. ") +
         f"{many(old, 'file')} {'was' if old == 1 else 'were'} there before and {'looks' if old == 1 else 'look'} complete, judged by the size: what is in there was not read again."), 2, green)


def extras(s):
    """[(what, how to get it)] that these settings need besides the model"""
    out, e = [], s.entry()
    if s.images():
        i = hub.images_state(e, s.folder)
        if i and not i["complete"]:
            out.append((f"the files for images ({i['need_gb']:.1f} GB)", lambda: with_bar("Files for images", lambda bar: hub.download_images(e, s.folder, lambda done, total, line: bar(done, total or 1, "")))))
        if not s.can["images"].get("free") and not prereq.has_torch():
            out.append(("PyTorch for images (several GB, once)", lambda: with_lines("Installing PyTorch into .venv", lambda tell: prereq.install_torch(s.hw, tell))))
    v = s.can.get("vectors", {})
    if s.mine.get("steer") and s.mine["steer"] == v.get("file") and v.get("url") and not os.path.isfile(os.path.join(ROOT, v["file"])):
        out.append(("the steering vector", lambda: get_vector(v)))
    return out


def get_vector(v):
    path = os.path.join(ROOT, v["file"])
    try:
        with open(path[:-5] + ".json", encoding="utf-8") as f:
            sha = json.load(f)["vector_file_sha256"]
        hub.fetch(v["url"], path, {"size": prereq._length(v["url"]), "sha256": sha})
    except (OSError, ValueError, KeyError) as ex:
        raise hub.Problem(hub.plain_error(ex)) from ex
    say(f"{v['file']} is there.", 2, green)


def with_lines(what, run):
    """a step that reports lines: one line in its place on a terminal"""
    live = sys.stdout.isatty()
    print(f"  {what} ...", end="" if live else "\n", flush=True)
    t0 = time.time()

    def tell(line):
        if live:
            print("\r" + f"  {what} ... {time.time() - t0:.0f} s  {line.strip()}"[:talk.width()].ljust(talk.width()), end="", flush=True)
    try:
        run(tell)
        print("\r" + f"  {what} ... done".ljust(talk.width()) if live else "  done")
    except BaseException:
        print()
        raise


class Work:
    """what has to be built and installed; the questions come first, so that nobody has to wait for the next one"""
    def __init__(self, names, pc, asking, series=None):
        self.names, self.pc, self.asking, self.series = names, pc, asking, series
        self.home, self.system, self.ran = [], None, False

    def tools(self):
        """asks about the tools that are missing"""
        items = {}
        for n in self.names:
            for x in prereq.missing(self.pc, n):
                if x["key"] != "driver":
                    items.setdefault(x["key"], x)
        root = [x for x in items.values() if x["root"]]
        self.home = [x for x in items.values() if not x["root"]]
        if [x["key"] for x in root] == ["git"]:
            root = []                              # (only updates need it)
        if self.home:
            toolkit = any(x["key"] in ("cuda", "cublas") for x in self.home)
            size = prereq.cuda_mb(self.blas()) if toolkit else 0
            text = "Building the engine needs " + ", ".join(x["what"] for x in self.home) + "." + (f" The parts of the toolkit that it needs are a download of {size} MB." if size else "")
            if self.asking:
                how = ask(dict(title="How should the missing tools be installed?", about=[text, *dict.fromkeys(x["why"] for x in self.home if x["key"] in ("cuda", "cublas"))],
                               options=[("home", "install them for me", ("into my home folder; " if toolkit else "into QEngine's own folder; ") + "no administrator rights, your driver is not touched"), ("own", "show me the commands", "I install them myself")], now="home", best="home"))
                if how == "own":
                    self.show([*self.home, *root])
        if root:
            line = prereq.system_command(root, self.pc.get("distro"))
            what = " and ".join(x["what"] for x in root)
            if any(not x["command"] for x in root) or not line:
                raise End(MISSING, f"Missing: {what}. " + " ".join(x["why"] for x in root))
            if not self.asking:
                raise End(MISSING, f"Missing: {what}. Install it with the command below, then start this again.\n    {line}")
            if not choose(f"Install {what}?", f"Runs: {line}", "install it (asks for your password)", "not now, I do it myself"):
                self.show([*self.home, *root])
            self.system = line

    def blas(self):
        """the engine that decides which parts of the toolkit are needed: one with cuBLAS, if there is one"""
        return next((n for n in self.names if n in prereq.BLAS_ENGINES), self.names[0])

    def show(self, items):
        root = [x for x in items if x["root"] and x["command"]]      # (one command for all packages of the system)
        lines = list(dict.fromkeys([x["command"] for x in items if x["command"] and x not in root] + ([prereq.system_command(root, self.pc.get("distro"))] if root else [])))
        raise End(MISSING, "These commands install what is missing (in the folder of QEngine). Then run this again.\n\n" + "\n".join("    " + x for x in lines))

    def password(self):
        """the command that asks for the password: right after the questions, not behind a long download"""
        if self.system and not self.ran:
            print(dim(f"\n  {self.system}"), flush=True)
            if not prereq.run(self.system):
                raise End(FAILED, "That command failed, see above. When it works, run this again.")
            self.ran = True

    def run(self):
        stage["text"] = "Stopped. What is there stays; the next run goes on from there."
        self.password()
        keys = {x["key"] for x in self.home}
        if keys & {"cuda", "cublas"}:
            attempt(lambda: with_bar("CUDA Toolkit 13.1", lambda bar: prereq.install_cuda(None, bar, self.blas())), "it", self.asking)
        if keys & {"cmake", "ninja"}:
            attempt(lambda: with_lines("Installing cmake and ninja into .venv", prereq.install_tools), "it", self.asking)
        if self.home or self.system:
            self.pc["tools"] = hw.tools()
        words = ["./build.sh", *self.names, *(["--for", ",".join(self.series)] if self.series else [])]
        print("\n  " + cyan(" ".join(words)) + "\n", flush=True)
        p = subprocess.Popen(["bash", *words], cwd=ROOT, env=dict(prereq.build_env(self.pc), QE_BUILD_ENV="1", QE_FROM_SETUP="1"), stdin=subprocess.DEVNULL)
        if follow(p):
            raise End(FAILED, "The build failed; the reason stands above. When it is not clear, ./start.sh --report prints what a GitHub issue needs.")


def follow(p):
    """waits for a program that shares the terminal; Ctrl+C reaches both: it ends first, then this"""
    try:
        return p.wait()
    except KeyboardInterrupt:
        try:
            p.wait(20)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            p.terminate()
            p.wait()
        raise


# ------------------------------------------------------------------------------------------------ the start
def port_busy(port, host="127.0.0.1"):
    with socket.socket() as x:
        x.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            x.bind((host if re.fullmatch(r"[\d.]+", host) else "127.0.0.1", port))
            return False
        except OSError:
            return True


def ours(port, host="127.0.0.1"):
    """the model of a QEngine server on this port, or "". Whatever listens there: no error, and no long wait"""
    got = []

    def look():
        try:
            at = host if re.fullmatch(r"[0-9.]+", host) and host != "0.0.0.0" else "127.0.0.1"
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://{at}:{port}/v1/models", timeout=2) as r:
                m = json.loads(r.read(65536))["data"][0]
            if m.get("owned_by") == "qengine":
                got.append(str(m["id"]))
        except Exception:      # (an SSH server, binary data, half an answer, a list that is none)
            pass
    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(4)                  # (one that sends a byte a second)
    return got[0] if got else ""


def last_start(pid, want, wait):
    """The file of the last start (server/core/start_file.py) once it says this about our server, or None"""
    p, end = os.path.expanduser("~/.cache/qengine/last-start.json"), time.time() + wait
    while True:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("pid") == pid and want(d):
                return d
        except (OSError, ValueError, AttributeError):
            pass
        if time.time() > end:
            return None
        time.sleep(0.2)


PHASES = ((r"warm-?up|warming", "warming up"), (r"KV pool|host RAM plan|budget", "fitting the memory"))
ADVICE = ((r"port\b.*\b(in use|busy|taken)|address already in use", "Another program uses this port. Choose another one: ./start.sh {name} --port {port}"),
          (r"out of memory|does not fit|not enough|no room|too (small|large)|memory", "Give it less to hold: a shorter context (--max-ctx 128K), fewer conversations at once (--max-seqs 1), fewer bits for them where the model has the choice (--kv-bits 4). End other programs that use the cards; nvidia-smi lists them."),
          (r"not built|\.so\b", "Build the engine: ./build.sh {name}"),
          (r"safetensors|checksum|no such file|not found|incomplete|header", "A file of the model may be missing or damaged. ./start.sh {name} looks at the files and downloads what is not there."))


def failed(s, p, lines):
    d = last_start(p.pid, lambda d: d.get("state") == "failed", 3)
    said = (d or {}).get("error") or ""
    print(red(bold("\n  The engine did not start.")) + "\n")
    if said:
        for x in said.strip().split("\n"):
            say(x, 4)
    else:
        print("\n".join("    " + x[:200] for x in list(lines)[-12:]))
    port = int(s.choice().get("port", 8080))
    a = next((a for r, a in ADVICE if re.search(r, said or "\n".join(lines), re.I)), "")
    if a:
        print()
        say(["What to change:", a.format(name=s.m["build"], port=port + 1)])
    print()
    say("The settings can be chosen again with ./start.sh. Not clear? This prints your hardware and this start, ready to paste into a GitHub issue:")
    print("    ./start.sh --report\n")
    return FAILED


def start(s, asking):
    """server/run.sh in the foreground until it ends"""
    c = s.choice()
    est = s.plan()
    stage["text"] = "The engine is stopped."
    lines, state = collections.deque(maxlen=60), {"ready": False, "phase": "loading the model"}
    live = sys.stdout.isatty()
    print()
    p = subprocess.Popen(["bash", "server/run.sh", *command.words(s)], cwd=ROOT, env=command.environment(s), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)

    def reader():
        for x in p.stdout:
            x = x.rstrip("\n")
            lines.append(x)
            if not live:
                print(x, flush=True)
            if "[server] ready:" in x:
                state["ready"] = True
            elif not state["ready"]:
                state["phase"] = next((name for r, name in PHASES if re.search(r, x, re.I)), state["phase"])
    t = threading.Thread(target=reader, daemon=True)
    t.start()

    def stop(sig, frame):
        p.send_signal(signal.SIGTERM)
    old = signal.signal(signal.SIGTERM, stop)
    t0, stopped = time.time(), 0
    try:
        while p.poll() is None and not state["ready"]:
            if live:
                print(f"\r  {state['phase']} ... {time.time() - t0:.0f} s".ljust(50), end="", flush=True)
            time.sleep(0.2)
        if live:
            print("\r" + " " * 50 + "\r", end="")
        if not state["ready"]:
            t.join(5)
            return failed(s, p, lines) if p.returncode else OK
        d = last_start(p.pid, lambda d: d.get("state") == "ready" and d.get("took"), 6) or {}
        ready(s, est, d)
        stage["text"] = ""
        rc = p.wait()
        if rc not in (0, -signal.SIGTERM, 128 + signal.SIGTERM):
            t.join(5)
            print(red(bold("\n  The engine has ended by itself.")) + " Its last lines:\n")
            print("\n".join("    " + x[:200] for x in list(lines)[-12:]) + "\n\n  ./start.sh starts it again, ./start.sh --report prints what a GitHub issue needs.\n")
            return FAILED
        return OK
    except KeyboardInterrupt:                      # (the server got it, too)
        print("\n  Stopping the engine ...", flush=True)
        end = time.time() + (3 if not state["ready"] else 1e9)
        while p.poll() is None:
            try:
                p.wait(1)
            except subprocess.TimeoutExpired:
                if time.time() > end:              # (while it loads there is nothing to save)
                    stopped += 1
                    (p.terminate if stopped == 1 else p.kill)()
                    end = time.time() + 10
            except KeyboardInterrupt:
                p.terminate()
        print("  The engine is stopped. Start it again: ./start.sh, then Enter." if state["ready"] else "  The engine is stopped, it was not ready yet.")
        return OK if state["ready"] else STOPPED
    finally:
        signal.signal(signal.SIGTERM, old)


def log_file(name):
    return "~/.cache/qengine/logs/" + re.sub(r"[^\w.-]+", "_", name) + ".log"


def clients(s, name, base):
    print(f"""
  OpenAI address      {bold(base + '/v1')}
  Anthropic address   {base}
  Model name          {name}
  API key             any text
  Dashboard           http://127.0.0.1:9393

  Try it:
    curl {base}/v1/chat/completions \\
      -H 'Content-Type: application/json' \\
      -d '{{"model": "{name}",
           "messages": [{{"role": "user", "content": "Hello"}}]}}'

  A chat page in the browser (Open WebUI, needs Docker), then open
  http://127.0.0.1:3000
    docker run -d --name open-webui --network host \\
      -v open-webui:/app/backend/data -e HOST=127.0.0.1 -e PORT=3000 \\
      -e OPENAI_API_BASE_URL={base}/v1 -e OPENAI_API_KEY=none \\
      ghcr.io/open-webui/open-webui:main

  Claude Code
    ANTHROPIC_BASE_URL={base} ANTHROPIC_AUTH_TOKEN=dummy \\
      CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
""")


def swap(s):
    print("  llama-swap (switches between models by itself): add this to its config.yaml\n")
    print("\n".join("    " + x for x in command.swap_entry(s).split("\n")))
    print("\n" + flow("Do not start the engine here then: llama-swap starts it with the first request. Its address: http://127.0.0.1:8080/v1", 4) + "\n")


def offer_share(s, est, came, other):
    """after a start that differs from the estimate, or that is new for it: once for a model, never after a no"""
    k = load_kept()["share"]
    new = starts.basis(s.key, s.cards(), s.choice(), est)[1]
    if not came or not (other or new) or k.get("never") or s.key in k.get("asked", []):
        return
    if not other:
        say(f"First known start {'on such cards' if new == 'cards' else 'with such settings'}: " + ", ".join(f"{what} {a}" + (f" (estimate {b})" if a != b else "") for what, a, b, _ in came) + ".", 2, dim)
    say(["Would you share it? In a second terminal:", ("./start.sh --share", cyan), "(or --share no)"])
    share_kept(asked=s.key)


def ready(s, est, d):
    t, name = d.get("took") or {}, (d.get("model") or {}).get("served_name") or command.served(s)
    ctx, pool = t.get("context") or est["ctx"], t.get("pool_tokens") or est["pool_tokens"]
    lent = s.m["size_facts"].get("lent")
    print(green(bold("  Ready.")) + f"  One conversation up to {tok(ctx)}" + ("" if lent else f", {tok(pool)} for all together"))
    came = starts.compare(est, t, lent)
    other = [f"{what} {a} (estimate {b})" for what, a, b, far in came if far]
    place = {"RAM": "ram", "cards": "vram"}.get(t.get("kv_place"), est["kv_place"])
    if place != est["kv_place"]:
        other.append("conversations " + ("in RAM" if place == "ram" else "on the cards"))
    if other:
        say("The engine took other values than estimated: " + "; ".join(other) + ".", 2, dim)
    offer_share(s, est, came, bool(other))
    clients(s, name, address(s)[0])
    swap(s)
    print(f"""  What was chosen, by whom and why     ~/.cache/qengine/last-start.md
  The log
    {log_file(name)}

  Something wrong? This prints your hardware, the links between the cards and
  that file, ready to paste into a GitHub issue:
    ./start.sh --report

  {bold('Ctrl+C stops the engine.')} Next time: ./start.sh, then Enter.
""", flush=True)


def finish(s, asking, load, kept=None, sure=False):
    """after the summary: questions about tools and build, then download, tools, build, start. sure: the start itself is not asked about, it was the answer already"""
    talk.no_way_back("The questions about the model are behind you. To change an answer: n (or q) here, then ./start.sh again.")
    e, key = s.entry(), s.key
    st = look(e, s.folder)
    there = bool(st and (st["complete"] or st["use"] and load is False))
    if st and st["use"] and s.as_is and load is not True:
        there = True
    if not there and load is None:
        load = ask_download(st, f"It is not complete in {os.path.abspath(s.folder)}." if st else f"It is not in {os.path.abspath(s.folder)}.") if asking else True
        there = s.as_is = bool(not load and st and st["use"])
        if there and kept is not None:
            kept["last"] = record(s)
            save_kept(kept)
    how, work = built.state(key, s.cards()), None
    name = s.m["name"]
    if how:
        q = {"missing": ("Build the engine?", f"The engine for {name} has to be built once. That uses all processor cores.", "build it now", "not now"),
             "cards": ("Build the engine again?", f"The engine for {name} that is here has no code for your cards.", "build it for these cards", "not now"),
             "old": ("Build the engine again?", "Its source files are newer than the engine itself, as after an update.", "build it again", "use the one that is there")}[how]
        if not asking or choose(*q):
            work = Work([s.m["build"]], s.hw, asking, built.missing_series(key, s.hw["cards"]) if how == "cards" else None)
            work.tools()
            work.password()
    if load and not there:
        print()
        download(s, asking)
        there = True
    more = extras(s) if there else []
    for what, get in more:
        print()
        stage["text"] = "Stopped. The next run goes on from there: ./start.sh"
        say(f"Now {what}.")
        attempt(get, "it", asking)
    if work:
        work.run()
        how = built.state(key, s.cards())
        if how in ("missing", "cards"):
            raise End(FAILED, f"The build ended, but the engine still is {'not there' if how == 'missing' else 'without code for these cards'}: {choices.relative(built.library(key))}")
    stage["text"] = "Not started. ./start.sh, then Enter, starts it at any time."
    if not there or how in ("missing", "cards"):
        print()
        if not there:
            say(["Not started: the model is not there yet. Put it into", choices.relative(s.folder), "or let ./start.sh download it."])
        if how in ("missing", "cards"):
            say(f"Not started: the engine is not built. ./build.sh {s.m['build']} builds it.")
        say("Then run ./start.sh and press Enter.")
        print()
        return OK
    port, host = int(s.choice().get("port", 8080)), s.choice().get("host", "127.0.0.1")
    if port_busy(port, host):
        free = next((x for x in range(port + 1, port + 50) if not port_busy(x, host)), port + 1)
        if runs := ours(port, host):
            raise End(FAILED, f"QEngine is running already: {runs} on port {port}. Stop it first (Ctrl+C in its window, or its container or service), then run this again. To run a second one on other cards, "
                              f"add --cards and --port {free}.")
        if not asking:
            raise End(FAILED, f"Another program uses port {port}. Choose another one, for example --port {free}")
        q = choices.q_port(s)
        s.mine["port"] = ask(dict(q, title=f"Port {port} is used by another program. Which one instead?", about="The number in the address.", options=[(free, str(free), "")], now=free, best=free))
        if kept is not None:
            kept["last"] = record(s)
            save_kept(kept)
    now = {c["index"]: used_gb(c) for c in hw.detect()["cards"]}
    busy = [str(c["index"]) for c in s.cards() if (now.get(c["index"]) or 0) * GB > FULL]
    if busy:
        print()
        say(f"! Another program holds memory of card {' and '.join(busy)}: the engine will have less, or not start. nvidia-smi shows which one.", 2, yellow)
    if asking and not (sure and not busy and s.plan()["loads"] and s.plan()["fits"]) and not choose("Start the engine?", None, "start it now", "do not start, only show how to start it later (also with llama-swap)"):
        print("\n" + flow("Not started. The command above starts it at any time, or run ./start.sh and press Enter.", 0) + "\n")
        swap(s)
        return OK
    return start(s, asking)


# ------------------------------------------------------------------------------------------------ the conversation
def question(q, mine):
    if "info" in q:
        print()
        say(q["info"], 0, dim)
        return False
    if q.get("only"):
        title(q["title"], q["about"])
        v, label, note = q["options"][0]
        say([(label + ":", bold), note])
        q["take"](v)
        return False
    q["take"](ask(q, mine))
    return True


def talk_through(pc, kept, key, preset):
    """model, folder, settings; -> (setup, is the model to be downloaded). preset: options of the command line"""
    state, named, s, own, load, full = "model" if not key else "folder", key, None, None, None, False
    i, done = 0, []                                # the next question; [(question, the answers before it)] of those that were asked
    while True:
        try:
            if state == "model":
                key = pick_model(pc, key)
                state = "folder"
            if state == "folder":
                own, gone = restore(kept["defaults"].get(key), pc)
                if own:
                    own.mine.update(preset)
                s = Setup(key, pc, own.folder if own else "", dict(own.mine if own else preset))
                q = choices.q_version(s)
                if q:
                    before = s.mine.get("checkpoint")
                    question(q, bool(own))
                    if s.mine.get("checkpoint") != before:
                        s.folder = ""
                load = pick_folder(s)
                if gone:
                    say(gone, 2, yellow)
                state = "how"
            if state == "how":
                r = Setup(key, pc, s.folder, {**{k: v for k, v in s.mine.items() if k == "checkpoint"}, **preset})
                if own:
                    m = Setup(key, pc, s.folder, {**own.mine, **{k: v for k, v in s.mine.items() if k == "checkpoint"}})
                    how = ask(dict(title=f"Which settings for {s.m['name']}?", options=[("mine", "your default", m.short()), ("rec", "recommended", r.short()), ("all", "go through all questions", "starting from your default")], now="mine"))
                    r.as_is = m.as_is = s.as_is
                    s, full = (r if how == "rec" else m), how == "all"
                else:
                    full = not choose("Use the recommended settings for this computer?", None, r.short(), "choose everything myself")
                    r.as_is, s = s.as_is, r
                i, done, state = 0, [], "steps" if full else "end"
            while state == "steps":
                if i >= len(choices.QUESTIONS):
                    state = "end"
                    break
                q = choices.QUESTIONS[i](s)
                if q:
                    before = dict(s.mine)
                    if question(q, bool(own)):
                        done.append((i, before))
                i += 1
            summary(s, load)
            kept["last"] = record(s)
            save_kept(kept)
            if s.mine != (own.mine if own else {}):
                if choose(f"Save these settings as your default for {s.m['name']}?", "Then every question starts from these answers next time.", "save them", "do not save", usual=False):
                    kept["defaults"][key] = record(s)
                    save_kept(kept)
                    say("Saved. Next time every question starts from these answers.", 2, green)
            return s, load
        except Back:
            if state == "folder":
                state = "model" if not named else "folder"
            elif state == "how":
                state = "folder"
            elif state in ("steps", "end") and full and done:
                i, s.mine = done.pop()
                state = "steps"
            else:
                state = "how"


# ------------------------------------------------------------------------------------------------ ./build.sh without a name
def build_questions(pc, asking=True):
    """which engines, for which cards; then build.sh with the names"""
    keys, judged = list(MODELS), dict(choices.judge_all(pc)) if pc["cards"] else {}
    here = built.series(pc["cards"]) or ["3000"]
    best = next((k for k, j in judged.items() if j["ok"] and not j["slow"]), choices.RANK[min(max(len(pc["cards"]), 1), max(choices.RANK))][0])
    pick, kinds, at = [best], here, 0

    def several(t):
        if t.lower() == "all":
            return keys, ""
        v = [int(x) for x in re.findall(r"\d+", t)]
        if re.fullmatch(r"[\d\s,;+]+", t) and len(v) > 1:
            return ([keys[x - 1] for x in dict.fromkeys(v)], "") if all(1 <= x <= len(keys) for x in v) else f"The numbers go from 1 to {len(keys)}."
        k, wrong = choices.find(t) if len(t) > 2 and not t.isdecimal() else (None, None)
        return ([k], "") if k else wrong

    def some(t):
        v = sorted({x for x in re.findall(r"\d+", t)})
        return (v, "") if v and all(x in built.SERIES for x in v) else "The series are 3000, 4000 and 5000, e.g. 3000,5000." if v else None
    names = lambda v: ", ".join(built.SERIES[x][1] for x in v)
    while at < 3:
        try:
            if at == 0:
                o = []
                for k in keys:
                    m, st = MODELS[k], built.state(k, pc["cards"])
                    no = judged.get(k)
                    o.append(([k], m["name"], [("already built", green) if not st else ("built from older sources", yellow) if st == "old" else ("built, but not for these cards", yellow) if st == "cards" else "",
                                               (f"does not run on this computer: {no['why']}", dim) if no and not no["ok"] else "", m.get("build_only", "")]))
                pick = ask(dict(title="Which engines should be built?", about="Each model has its own engine. Build only what you run; more can be added at any time.", options=o, now=pick, best=[best],
                                typed=(f"several numbers, e.g. 1,3, or: all (every model, {len(keys)} engines)", several), show=lambda v: ", ".join(MODELS[k]["name"] for k in v)))
            elif at == 1:
                if all(MODELS[k].get("build_only") for k in pick):
                    print()
                    say(f"{'This engine is' if len(pick) == 1 else 'These engines are'} always built in the same way: " + "; ".join(f"{MODELS[k]['name']}, {MODELS[k]['build_only']}" for k in pick) + ".", 2, dim)
                    kinds = here
                else:
                    kinds = ask(dict(title="For which cards?", about="Code for more kinds of cards takes longer to build. Needed only if the engine moves to another computer.",
                                     options=[(here, "the cards of this computer", names(here)), (list(built.SERIES), "all", names(built.SERIES))], now=kinds, best=here, typed=("the series, e.g. 3000,5000", some), show=names))
            else:
                series = kinds if kinds != here or any(built.state(k, pc["cards"]) == "cards" for k in pick) else None
                words = ["./build.sh", *(MODELS[k]["build"] for k in pick), *(["--for", ",".join(series)] if series else [])]
                print(f"\n  {bold('The command for this')} {dim('(you can also run it without the questions)')}\n\n" + cyan(command.fold(words, 4, 2, " \\", 80)))
                w = Work([MODELS[k]["build"] for k in pick], pc, True, series)
                w.tools()
                if not choose("Build now?", "Uses all processor cores.", "build it now", "not now"):
                    print("\nNothing was built. The command above builds it at any time.")
                    return OK
            at += 1
        except Back:
            at = max(0, at - 1)
            if at == 1 and all(MODELS[k].get("build_only") for k in pick):
                at = 0
    w.run()
    print("\n" + green(bold("  Done.")) + " " + flow(f"Built: {', '.join(MODELS[k]['name'] for k in pick)}", 2, 8) + f"\n\n  Next: ./start.sh {MODELS[pick[0]]['build']}\n")
    return OK


# ------------------------------------------------------------------------------------------------ the command line
ABOUT = {
    "max_ctx": ("TOKENS", "length of one conversation: 262144, 800K, 1M; twice as long, twice the memory once it is full"),
    "disk_cache": ("FOLDER", "keep conversations also in this folder on disk, so that they survive a restart. WARNING: wears out an SSD, each save writes the whole conversation again (2 to 4 GB for 100K tokens)"),
    "vision": ("{0,1}", "1: the model sees images; the encoder takes up to 1.5 GB of one card, or up to 3.5 GB of RAM"),
    "think": ("{0,1}", "0: no thinking"),
    "reasoning_effort": ("LEVEL", "how long the model thinks: low, high, ... as the model has them"),
    "thinking_budget": ("TOKENS", "limit for thinking"),
    "port": ("PORT", "port of the API (default 8080)"),
    "host": ("ADDRESS", "127.0.0.1: this computer only (default); 0.0.0.0: also others in your network")}


def parser():
    names = "\n".join(f"  {m['build'].ljust(13)} {m['name']}" for m in MODELS.values())
    ap = argparse.ArgumentParser(prog="./start.sh", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter, usage="./start.sh [MODEL] [--yes | --last | --dry-run] [options]",
                                 description="Sets up a model and starts it, with questions: which model, where it goes, which settings. It downloads the\nmodel and builds the engine when they are not there. With --yes it asks nothing.\n\nmodels:\n" + names,
                                 epilog="examples:\n  ./start.sh                                 with questions\n  ./start.sh glimmer --yes                   recommended settings, no questions\n  ./start.sh mistral5 --max-ctx 1M --kv-place ram --yes\n  ./start.sh --last                          as the last time\n\nWhere conversations lie, how exactly they are stored and what that costs: docs/kv-cache.md")
    ap.add_argument("name", nargs="?", metavar="MODEL", help=argparse.SUPPRESS)
    g = ap.add_argument_group("without questions")
    g.add_argument("--yes", "-y", action="store_true", help="recommended settings (or your default for this model) and the options below: download, build and start")
    g.add_argument("--last", action="store_true", help="the settings of the last time")
    g.add_argument("--dry-run", action="store_true", help="only print the command")
    g.add_argument("--report", action="store_true", help="hardware, links between the cards and the last start, for a GitHub issue")
    g.add_argument("--share", nargs="?", const="yes", choices=("yes", "no"), metavar="no", help="what the last start really took on this computer, ready to paste into a form on GitHub; it asks before it measures the speed, and sends nothing by itself. no: never ask for it")
    g.add_argument("--build", action="store_true", help=argparse.SUPPRESS)      # (build.sh without a name)
    g = ap.add_argument_group("settings, the same names and values as in server/run.sh")
    g.add_argument("--model", metavar="FOLDER", help="folder of the model, when it is not in models/")

    def typed(name):
        def f(v):
            try:
                return command.value(name, v.strip())
            except ValueError as ex:
                raise argparse.ArgumentTypeError(str(ex)) from None
        return f
    for k in [x for x in command.ORDER if x not in ("port", "host")] + ["port", "host"]:
        meta, text = common.HELP.get(k) or ABOUT[k]
        g.add_argument(common.flag(k), dest=k, type=typed(k), default=argparse.SUPPRESS, metavar=meta or "{" + ",".join(map(str, common.CHOICES[k])) + "}", help=text.replace("%", "%%"))
    return ap


def checked(s):
    """the options of the command line against this model: what it cannot follow is said and left out"""
    for k, why in command.ignored(s):
        print(yellow(f"  {common.flag(k)} has no effect on {s.m['name']}: {why}"), file=sys.stderr)
        s.mine.pop(k, None)
    longest = s.can["ctx"]["max"]
    if int(s.mine.get("max_ctx") or 0) > longest:
        print(yellow(f"  --max-ctx {command.size(s.mine['max_ctx'])}: {s.m['name']} reads at most {tok(longest)} tokens in one conversation, {tok(longest)} is used"), file=sys.stderr)
        s.mine["max_ctx"] = longest
    top = choices.most_at_once(s) if s.mine.get("max_seqs") else 0
    if top and int(s.mine["max_seqs"]) > top:
        print(yellow(f"  --max-seqs {s.mine['max_seqs']}: {s.m['name']} answers at most {top} at once here, {top} is used"), file=sys.stderr)
        s.mine["max_seqs"] = top
    e, levels = s.mine.get("reasoning_effort"), s.can["thinking"]["levels"]
    if e and e not in levels:
        raise End(USAGE, f"--reasoning-effort {e}: {s.m['name']} knows {', '.join(levels)}")
    if e == "off":
        s.mine.pop("reasoning_effort")
        s.mine["think"] = 0
    ids, there = [x for x in str(s.mine.get("cards") or "").split(",") if x], [str(c["index"]) for c in s.hw["cards"]]
    gone = [x for x in ids if x not in there]
    if gone:
        raise End(USAGE, f"--cards {s.mine['cards']}: there is no card {', '.join(gone)} in this computer. Its cards: {', '.join(there)}.")
    if ids and not s.lo <= len(ids) <= s.hi:
        raise End(USAGE, f"--cards {s.mine['cards']}: {s.m['name']} runs on {s.lo if s.lo == s.hi else f'{s.lo} to {s.hi}'} card{'' if s.hi == 1 else 's'} here.")
    if len(there) < s.lo:
        raise End(MISSING, f"{s.m['name']} needs {many(s.lo, 'card')}, this computer has {len(there)}.")


def without_questions(a, pc, kept, key, preset):
    """--yes, --last, --dry-run"""
    gone = ""
    if a.last:
        s, gone = restore(kept["last"], pc)
        if not s:
            raise End(USAGE, "There is no last time yet. Run ./start.sh, or name a model: ./start.sh glimmer --yes")
        if key and s.key != key:
            raise End(USAGE, f"The last time it was {s.m['name']}. For another model: ./start.sh {a.name} --yes")
        s.mine.update(preset)
    else:
        if not key:
            raise End(USAGE, "Which model? For example: ./start.sh glimmer --yes\nThe names: " + ", ".join(m["build"] for m in MODELS.values()))
        own, gone = restore(kept["defaults"].get(key), pc)
        s = Setup(key, pc, own.folder if own else "", {**(own.mine if own else {}), **preset})
        if own and not a.dry_run:
            say(f"These are your default settings for {s.m['name']}.", 2, dim)
    if gone:
        print(yellow(flow(gone, 2)), file=sys.stderr)
    checked(s)
    if a.model:
        r = right_folder(s, a.model)
        if isinstance(r, str):
            raise End(USAGE, f"--model {a.model}: {r}")
        s.folder = r[0]
    elif s.folder and not os.path.isdir(s.folder) and os.path.abspath(s.folder) != os.path.abspath(choices.usual_folder(s.entry())[0]):
        raise End(MISSING, f"The model was in {s.folder}, and this folder is not there now. Is its drive connected? If the model has moved: ./start.sh {s.m['build']} --model FOLDER --yes")
    elif not s.folder or not look(s.entry(), s.folder):
        s.folder = choices.usual_folder(s.entry())[0]
    if a.model or not a.dry_run:
        own_version(s)
    if a.dry_run:
        for x in s.plan()["notes"]:
            print(dim(flow("! " + x, 2)), file=sys.stderr)
        print(command.text(s))
        return OK
    st = look(s.entry(), s.folder)
    load = not (st and (st["complete"] or st["use"] and s.as_is))
    summary(s, load)
    if not (a.last and gone):                      # (what was left out this time may hold again: a drive that comes back)
        kept["last"] = record(s)
        save_kept(kept)
    return finish(s, False, load, kept)


def run(argv):
    a = parser().parse_args(argv)
    preset = {k: v for k, v in vars(a).items() if k in command.ORDER}
    preset = {k: v for k, v in preset.items() if v is not None}
    key = None
    if a.name:
        key, wrong = choices.find(a.name)
        if not key:
            raise End(USAGE, wrong + "\nThe names: " + ", ".join(m["build"] for m in MODELS.values()))
    if a.report:
        print(dim("Reading the hardware and measuring the links ..."), file=sys.stderr)
        print(report.text() + "\n")
        try:
            with open(os.path.expanduser("~/.cache/qengine/last-start.md"), encoding="utf-8") as f:
                print(f.read())
        except OSError:
            print("No start yet.")
        return OK
    if a.share == "no":
        share_kept(never=True)
        print("The setup will not ask for it again. ./start.sh --share works all the same.")
        return OK
    if a.share:
        stage["text"] = "Stopped. Nothing was sent."
        try:
            share_kept(asked=share.run(load_kept(), sys.stdin.isatty() and sys.stdout.isatty(), a.yes))
        except share.No as ex:
            raise End(FAILED, flow(str(ex), 0)) from None
        return OK
    quiet = a.yes or a.last or a.dry_run
    if not quiet and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise End(USAGE, "There is no terminal here to ask questions on. Name the model and add --yes: ./start.sh glimmer --yes\nThe names: " + ", ".join(m["build"] for m in MODELS.values()) + "\nAll options: ./start.sh --help")
    pc, kept = computer(), load_kept()
    if a.model and not key:
        key = choices.known(choices.absolute(a.model))
        if not key:
            raise End(USAGE, f"--model {a.model}: no model that QEngine knows. When it is still to be downloaded, name it, too: ./start.sh glimmer --model {a.model}")
    if quiet:
        need_driver(pc)
        return without_questions(a, pc, kept, key, preset)
    print(bold("\nQEngine build" if a.build else "\nQEngine setup"))
    say("Type the number or letter of an answer. Enter takes the marked one (>). b goes back, q quits.", 0, dim)
    show_computer(pc)
    if a.build:
        return build_questions(pc)
    need_driver(pc)
    if not key and not preset:
        last, gone = restore(kept["last"], pc)
        if last:
            try:
                if choose("Use the settings from last time?", None, f"{last.m['name']}, {last.short()}: starts at once", "choose again"):
                    if gone:
                        say(gone, 2, yellow)
                    if not last.folder:
                        last.folder = choices.usual_folder(last.entry())[0]
                    summary(last)
                    return finish(last, True, None, kept, sure=not gone)      # (one Enter; not when a part of the settings no longer holds)
            except Back:
                pass
    if key:
        probe = Setup(key, pc, "", preset)
        checked(probe)
        preset = probe.mine
        j = choices.judge(key, pc)
        if not j["ok"]:
            say(f"By my estimate {MODELS[key]['name']} does not run here: {j['why']}. You can try it anyway.", 2, yellow)
    if a.model:
        kept = dict(kept, defaults={**kept["defaults"], key: {**(kept["defaults"].get(key) or record(Setup(key, pc))), "folder": choices.absolute(a.model)}})
    s, load = talk_through(pc, kept, key, preset)
    return finish(s, True, load, kept)


def main():
    try:
        code = run(sys.argv[1:])
    except End as ex:
        code = ex.args[0]
        if ex.args[1]:
            print("\n" + ex.args[1] + "\n", file=sys.stderr, flush=True)
    except Quit:
        print(stage["text"])
        code = OK
    except KeyboardInterrupt:
        print("\n" + stage["text"], flush=True)
        code = STOPPED
    sys.exit(code)


if __name__ == "__main__":
    main()
