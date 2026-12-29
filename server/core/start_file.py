"""The file of the last start: ~/.cache/qengine/last-start.md for people, last-start.json for programs (QE_START_FILE=0: off).

Written by every start, however it was started: the model, each setting in the common names (core/options.py) with who chose it
(the user, the setup wizard, the engine, the engine because of memory) and why, what the engine really took, every warning,
version and build. begin() writes it with the state "starting" before the engine loads, ready() once requests are served
(in a thread of its own), failed() with the message when the start ends early. A process that the engine ends itself cannot
do that any more: the log process, which outlives it, calls from_log() (server/logtee.py; it loads this file alone, so only the
standard library is imported at the top).

People send this file: clean() takes out what TAKEN_OUT says, which also stands at the top of the page for them.
Nothing here may stop or slow a start: every entry catches everything.

The wizard says what it chose with QE_SETUP_NOTE: JSON, or the path of a JSON file: {"max_ctx": "why"} or {"max_ctx": {"value":
"1M", "by": "user", "why": "..."}}; a value that is not the one of the start any more was changed by the user.
"""
import getpass
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

NAME = "last-start"
FORMAT = 1
BY = {"user": "you", "wizard": "the setup wizard", "engine": "the engine", "engine_memory": "the engine, because of memory"}
# in the order of --help; the option, what a person calls it
SETTINGS = {
    "cards": "Cards", "free_vram": "Card memory left free (GB)", "split": "How the cards share the work", "links": "How the cards exchange data", "max_ctx": "Longest conversation (tokens)",
    "kv_place": "Where conversations lie", "kv_pool": "Memory of all conversations", "kv_bits": "Bits of stored conversations", "max_seqs": "Conversations at once",
    "idle_ram": "RAM for idle conversations (GB)", "free_ram": "RAM left free (GB)", "disk_cache": "Conversations on disk", "vision": "Images", "think": "Thinking", "reasoning_effort": "Thinking level",
    "thinking_budget": "Limit for thinking (tokens)", "drafts": "Drafts (faster writing)", "weights": "Exactness of the weights", "sparse_prompts": "Faster very long prompts", "steer": "Steering vector", "cpu_threads": "Processor threads for experts",
    "port": "Port", "host": "Address"}
WARNING = re.compile(r"\bwarn(ing)?\b|^\[settings\]|\b(lowered|reduced (from|to)|does not fit|do not fit|trying less|once more with(out)?|D3 off)\b", re.I)
FACTS = re.compile(r"^context: |host RAM plan: |\bK/?V pool\b|parallel mode: ", re.I)
TROUBLE = re.compile(r"error|fail|cannot|could not|not enough|out of memory|refus|qengine:|not started|missing|no room|too (small|many|large)", re.I)
STAMP = re.compile(r"^\d{4}-\d\d-\d\d [\d:.]{8,12} ")
_S = {"data": None, "args": None, "log": None, "at": 0, "paths": [], "private": None, "lock": threading.RLock()}


def folder():
    return os.path.expanduser("~/.cache/qengine")   # (as the logs: logtee.default_path)


def _off():
    return (os.environ.get("QE_START_FILE") or "").strip().lower() in ("0", "off", "no")


def _safe(f):
    """never an exception, never a stopped start"""
    def run(*a, **kw):
        try:
            return f(*a, **kw)
        except Exception as ex:
            try:
                print(f"[server] the file of this start was not written: {clean(repr(ex))}", flush=True)
            except Exception:
                pass
            return None
    return run


# ---------------------------------------------------------------- nothing private
TAKEN_OUT = ("the folders of paths (the last part stays)", "your user name and the name of this computer", "mail addresses", "network addresses (127.0.0.1 and 0.0.0.0 stay)", "user names and passwords in links",
             "the values of names with KEY, TOKEN, SECRET or PASSWORD, and what looks like a key", "the serial codes (UUID) of the cards")
# A folder can have blanks in its name: between two slashes they belong to the path. Where a line has a path and later a slash of something else, the text between them goes, too: rather that than a name
_PART = r"""(?:[^\s/\\'"`:;,()<>|=]|\([^()/\\\n]*\))+"""
_POSIX = re.compile(rf"""(?<![\w:/.~<\\])(?:~|\.{{1,2}})?/(?:{_PART}(?:[ \t]+{_PART})*/+)*{_PART}/?""")
_WIN = re.compile(rf"""(?:\b[A-Za-z]:[\\/]+|\\\\)(?:{_PART}(?:[ \t]+{_PART})*[\\/]+)*{_PART}[\\/]?""")
_QUOTED = re.compile(r"""(['"`])((?:~|\.{1,2})?/[^'"`\n]+|[A-Za-z]:[\\/][^'"`\n]+|\\\\[^'"`\n]+)\1""")
_LINK = re.compile(rf"""\b(?:file|smb|nfs|cifs|s?ftp|ssh)://+(?:{_PART}(?::\d+)?(?:[ \t]+{_PART})*/+)*{_PART}/?""", re.I)
_LOGIN = re.compile(r"(?<=://)[^\s/@'\"]+@")
_VALUE = r"""(?:"[^"\n]*"|'[^'\n]*'|[^\s,;]+)"""
_NAMED = re.compile(rf"""(?<![A-Za-z0-9])((?:[A-Z0-9]+_)*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|CREDENTIALS?)(?:_[A-Z0-9]+)*(?<!_PASS_FORM)(?<!_PASS_STAMP)=){_VALUE}""")
_KEYS = re.compile(rf"""\b(?:hf_|sk-|gh[pousr]_|github_pat_|xox[a-z]-)[\w-]{{8,}}|(?i:\b(?:bearer|authorization:\s*basic)\s+)[\w.~+/=-]{{6,}}|(?i:\b(?:\w+[_-])?(?:api[_-]?key|token(?!:\s+\d+\b)|password|passwd|secret)["']?\s*[=:]\s*)(?=["']?[^\s,;]{{6,}}){_VALUE}""")
_MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)|(?<![\w:.])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?:%\w+)?(?![\w:])")
_UUID = re.compile(r"\b(?:GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I)
_COMMON_WORDS = {"root", "user", "admin", "home", "localhost", "server", "model", "cards", "card", "engine", "qengine", "data", "test", "none", "auto",
                 "desktop", "laptop", "computer", "screen", "linux", "ubuntu", "debian", "fedora", "gpu", "ram"}   # (as a name of a computer they say nothing, and they stand in our own sentences)


def last(path):
    """the last part of a path"""
    p = re.split(r"[\\/]+", str(path).rstrip("\\/"))
    return p[-1] or str(path)


def _private():
    """[(name, what stands there instead)], asked once"""
    if _S["private"] is not None:
        return _S["private"]
    out = _S["private"] = []
    for f, to in ((getpass.getuser, "<user>"), (socket.gethostname, "<computer>")):
        try:
            n = f()
        except Exception:
            continue
        out.extend((x, to) for x in {n, n.split(".")[0]} if len(x) > 2 and x.lower() not in _COMMON_WORDS)
    return out


def _address(m):
    """a network address -> <address>; this computer itself and what is none (a time, a version) stay"""
    try:
        a = ipaddress.ip_address(m[0].split("%")[0])
        return m[0] if str(a) in ("127.0.0.1", "0.0.0.0", "::1", "::") else "<address>"
    except ValueError:
        return m[0]


def clean(text):
    """without what TAKEN_OUT names"""
    s = str(text)[:20000]                          # (a line of the log; what follows would only cost time)
    home = os.path.expanduser("~")
    for p in sorted({p for p in _S["paths"] if p}, key=len, reverse=True):   # (these may hold spaces)
        s = s.replace(p, last(p))
    if len(home) > 3:
        s = s.replace(home, "~")
    s = _LOGIN.sub("", _UUID.sub("<card>", s))
    s = _KEYS.sub("<key>", _NAMED.sub(r"\1<key>", s))
    s = _IP.sub(_address, _MAIL.sub("<mail>", s))
    s = _QUOTED.sub(lambda m: m[1] + last(m[2]) + m[1], s)
    for r in (_LINK, _WIN, _POSIX):
        s = r.sub(lambda m: last(m[0]), s)
    for n, to in _private():
        s = re.sub(rf"(?<![\w-]){re.escape(n)}(?![\w-])", to, s)
    return s.strip()


def _deep(x):
    if isinstance(x, dict):
        return {k: _deep(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_deep(v) for v in x]
    return clean(x) if isinstance(x, str) else x


# ---------------------------------------------------------------- the settings
def _note():
    t = (os.environ.get("QE_SETUP_NOTE") or "").strip()
    try:
        if t and not t.startswith("{"):
            with open(os.path.expanduser(t), encoding="utf-8") as f:
                t = f.read()
        d = json.loads(t) if t else {}
        return {k: v if isinstance(v, dict) else {"why": str(v)} for k, v in d.items()} if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _older(dest, key, args):
    """"NAME=value" of the older name that sets this, or "" """
    from core import options
    env, given = getattr(args, "env0", None) or {}, getattr(args, "given", None) or {}
    if dest == "cards":
        names = options.DEVICES_OLD[:2] + ("CUDA_VISIBLE_DEVICES",)
        if (env.get("QE_RUNSH_DEVICES") or "") == "all":   # (server/run.sh lists every card by itself)
            names = ()
    elif dest in options.WAYS:
        way = options.WAYS[dest][key]
        names = getattr(way, "old", ())
        if dest == "split" and not options.shares(given.get("split")):
            names = ()
    else:
        names = {"reasoning_effort": ("QE_REASONING_EFFORT",), "thinking_budget": ("QE_THINKING_BUDGET",)}.get(dest, ())
    for n, v in options._old_values(names, given, env, args):
        return f"{n}{' ' if n.startswith('--') else '='}{v}"
    return ""


def _usual(key):
    """what "automatic" means for this model, as the setup knows it; {} without tools/setup (the Docker image)"""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/setup/capabilities.json"), encoding="utf-8") as f:
            can = json.load(f)["models"][key]["can"]
        return {k: v for k, v in {"kv_bits": can["kv_format"]["d"], "weights": can.get("mode", {}).get("d"), "drafts": can["drafts"].get("is"), "reasoning_effort": can["thinking"].get("d")}.items() if v}
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return {}


def settings(args):
    """{setting: {option, value, by, why}} as far as they are known before the engine loads"""
    from core import options
    key, given, done, note = options.key_of(args.profile), args.given, getattr(args, "common_set", {}), _note()
    out, usual = {}, _usual(key)
    for d in SETTINGS:
        row = {"option": options.flag(d), "value": None, "by": "engine", "why": ""}
        if d in usual:
            row["usual"] = usual[d]
        mine = d in given and not (d in ("port", "host") and str(given[d]) in ("8080", "127.0.0.1"))   # (server/run.sh always gives both)
        if mine:
            row["value"] = given[d] if d == "max_ctx" else options.show(given[d])
            row["by"] = "user"
            if d in ("disk_cache", "steer", "drafts"):
                row["value"] = last(row["value"])
            elif d == "host" and row["value"] not in ("0.0.0.0", "::", "::1", "localhost"):
                row["value"] = "another address of this computer"
            if done.get(d, {}).get("no"):
                row["no_effect"] = done[d]["no"]
        elif older := _older(d, key, args):
            row.update(value=clean(older.split("=", 1)[-1] if "=" in older else older.split(" ", 1)[-1]), by="user", why=f"set with {clean(older)}")
        elif d in ("port", "host", "max_ctx", "think", "vision"):
            v = getattr(args, d, None)
            row["value"] = int(v) if isinstance(v, bool) else v
        elif d in ("disk_cache", "steer", "thinking_budget"):
            row["value"] = "none"
        n = note.get(d)
        if n:
            same = "value" not in n or not mine or options.show(given[d]) == str(n["value"])
            if mine and same:
                row["by"] = n.get("by") if n.get("by") in BY else "wizard"
            if n.get("why") and same:
                row["why"] = str(n["why"])
        out[d] = row
    return out


# ---------------------------------------------------------------- the file
def _write(data):
    if _off():
        return
    os.makedirs(folder(), exist_ok=True)
    data = {**_deep(data), "version": str(data.get("version") or "")}   # (1.3.4.1 is no network address)
    for ext, text in ((".json", json.dumps(data, indent=1, ensure_ascii=False) + "\n"), (".md", markdown(data))):
        p = os.path.join(folder(), NAME + ext)
        tmp = f"{p}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, p)


def _cell(x):
    return str(x).replace("|", "\\|").replace("\n", " ")


def _value(d, v):
    if v is None or v == "":
        return "automatic"
    if d in ("vision", "think", "sparse_prompts") and str(v) in ("0", "1"):
        return "on" if str(v) == "1" else "off"
    return f"{v:,}" if isinstance(v, int) and d not in ("port",) else str(v)


def markdown(d):
    state = {"ready": "running", "starting": "did not finish yet (or was ended from outside)", "failed": "**failed**"}.get(d.get("state"), d.get("state"))
    m = d.get("model") or {}
    out = ["# The last start of QEngine", "", "Written by the server, so that it can go into a GitHub issue. Taken out: " + "; ".join(TAKEN_OUT) + ". Names of files, the last folder of the model and the model's name in the API stay: look it over before you post it.", "",
           f"- Model: {m.get('name') or 'unknown'} (folder `{m.get('folder') or '?'}`, in the API: `{m.get('served_name') or '?'}`)",
           f"- Start: {d.get('time')}, {state}" + (f" after {d['seconds']} s" if d.get("seconds") is not None else ""),
           f"- QEngine {d.get('version') or '?'}, build {d.get('build') or '?'}, {d.get('system') or '?'}"]
    if d.get("error"):
        out += ["", "## Why it failed", "", d["error"]]
    if d.get("last_lines"):
        out += ["", "The last lines of the log:", "", "```text", *d["last_lines"], "```"]
    t = d.get("took") or {}
    if t:
        out += ["", "## What the engine took", ""]
        rows = [("Longest conversation", t.get("context"), "tokens"), ("All conversations together", t.get("pool_tokens"), "tokens" + (f", {t['kv_place']}" if t.get("kv_place") else "")),
                ("Conversations at once", t.get("max_seqs"), ""), ("RAM", t.get("ram_gb"), "GB")]
        out += [f"- {a}: {f'{v:,}' if isinstance(v, int) else v} {u}".rstrip() for a, v, u in rows if v is not None]
        out += [f"- Card {c['card']} ({c['name']}): {c['used_gb']} of {c['total_gb']} GB, {c['free_gb']} GB free" for c in t.get("cards") or []]
        if t.get("split"):
            out.append(f"- Cards share the work: {t['split']}")
    if d.get("settings"):
        out += ["", "## Settings", "", "| Setting | Option | Value | Chosen by | Why |", "|---|---|---|---|---|"]
        for k, r in d["settings"].items():
            v = _value(k, r.get("value"))
            if v == "automatic" and r.get("usual"):
                v += f" (usually {r['usual']})"
            if r.get("asked") is not None:
                v += f" (asked for: {_value(k, r['asked'])})"
            why = f"has no effect: {r['no_effect']}" if r.get("no_effect") else r.get("why", "")
            out.append(f"| {SETTINGS[k]} | `{r['option']}` | {_cell(v)} | {BY.get(r['by'], r['by'])} | {_cell(why)} |")
    if d.get("warnings"):
        out += ["", "## Warnings", "", *(f"- {x}" for x in d["warnings"])]
    if d.get("engine_lines"):
        out += ["", "## What the engine said", "", "```text", *d["engine_lines"], "```"]
    return "\n".join(out) + "\n"


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _system():
    return {"linux": "Linux", "win32": "Windows", "darwin": "macOS"}.get(sys.platform, sys.platform) + (" in a container" if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv") else "")


def _base():
    return {"format": FORMAT, "state": "starting", "time": _now(), "pid": os.getpid(), "system": _system(), "version": "", "build": "", "model": {}, "settings": {}, "took": {}, "warnings": [], "engine_lines": []}


def _add_warnings(data, lines):
    for x in lines:
        x = clean(x)[:600]
        if x and x not in data["warnings"] and not x.startswith(("[settings] common options for ", "[settings] common names for ")) and len(data["warnings"]) < 60:   # (what is translated is no warning)
            data["warnings"].append(x)


@_safe
def begin(args, version, build, log=None, lines=()):
    """Before the engine loads. log: the persistent log of this start, or None; lines: what was said so far"""
    from core import options
    if getattr(args, "uds", "") or _off():
        return
    with _S["lock"]:
        _S.update(args=args, log=log, at=os.path.getsize(log) if log and os.path.exists(log) else 0, t0=time.monotonic())
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        paths = [v for v in vars(args).values() if isinstance(v, str) and ("/" in v or "\\" in v)] + [root, os.getcwd(), str((args.env0 or {}).get("QE_STEER") or "")]
        _S["paths"] = [p for x in paths if x for p in {x, os.path.abspath(os.path.expanduser(x)), os.path.realpath(os.path.expanduser(x))} if len(p) > 3]
        key = options.key_of(args.profile)
        data = _S["data"] = {**_base(), "version": version, "build": build, "settings": settings(args),
                             "model": {"key": key, "name": options.NAMES[key], "folder": last(args.model), "served_name": args.served_name}}
        _add_warnings(data, [*getattr(args, "ignored_start", ()), *lines])
        _write(data)


def private_paths():
    """for the log process: the folders of this start, so that from_log() can take them out"""
    return list(_S["paths"])


@_safe
def failed(message, argv=None):
    """The start ended early with this message (nothing after ready())"""
    argv = sys.argv[1:] if argv is None else argv
    if _off() or any(a == "--uds" or a.startswith("--uds=") for a in argv):
        return
    with _S["lock"]:
        data = _S["data"]
        if data is None:   # (the command line itself was refused)
            data = _S["data"] = _base()
            m = next((argv[i + 1] if a == "--model" else a[8:] for i, a in enumerate(argv) if a.startswith("--model=") or (a == "--model" and i + 1 < len(argv))), "")
            _S["paths"] = [a.split("=", 1)[-1] for a in argv if "/" in a or "\\" in a]
            data["model"] = {"folder": last(m) if m else ""}
        if data["state"] == "ready" or data.get("error"):
            return
        data.update(state="failed", error=clean(message)[:4000])
        _write(data)


def exited(code, said=""):
    """SystemExit of the start: its text, or its number with what was said before"""
    if code not in (0, None):
        failed(code if isinstance(code, str) else said or f"the start ended with exit code {code}, see the log")


def from_log(pid, status, recent, paths=()):
    """In the log process, when the server is gone: a start that never became ready gets the reason. status: how it ended;
    recent: its last lines; paths: private_paths() of the server"""
    p = os.path.join(folder(), NAME + ".json")
    if _off() or not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("pid") != pid or data.get("state") == "ready":
        return False
    _S["paths"] = list(paths) or _S["paths"]
    lines = [clean(x)[:400] for x in recent if x.strip() and not x.startswith(("argv: ", "env: ", "===="))]   # (the head of the log)
    said = next((x for x in reversed(lines) if TROUBLE.search(x) and "see the message above" not in x), lines[-1] if lines else "")
    if not data.get("error") or "see the message above" in data["error"]:
        data["error"] = said or status
    data.update(state="failed", ended=status, last_lines=lines[-12:])
    _write(data)
    return True


# ---------------------------------------------------------------- what the engine took
def log_lines(path, at, most=4 << 20):
    """The lines of this start in the persistent log, without their time"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(at if f.tell() >= at else 0)   # (rotated meanwhile)
            t = f.read(most).decode("utf-8", "replace")
    except (OSError, TypeError):
        return []
    return [STAMP.sub("", x) for x in t.splitlines()]


def _smi(*q):
    try:
        t = subprocess.run(["nvidia-smi", *q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[x.strip() for x in r.split(",")] for r in t.splitlines() if r.strip()]


def cards_now(pids, before=None):
    """[{card, name, used_gb, free_gb, total_gb}] of the cards that these processes use. In a container their numbers are not
    those of nvidia-smi: then the cards whose use grew since `before` ({uuid: MiB})."""
    rows = [r for r in _smi("--query-gpu=index,uuid,name,memory.used,memory.total") if len(r) == 5 and re.fullmatch(r"[\d.]+", r[3]) and re.fullmatch(r"[\d.]+", r[4])]
    mine = {}
    for r in _smi("--query-compute-apps=gpu_uuid,pid,used_memory"):
        if len(r) == 3 and r[1].isdigit() and int(r[1]) in pids and r[2].isdigit():
            mine[r[0]] = mine.get(r[0], 0) + int(r[2])
    if not mine and before:
        mine = {r[1]: float(r[3]) - before[r[1]] for r in rows if r[1] in before and float(r[3]) - before[r[1]] > 1024}
    g = 1048576 / 1e9
    return [{"card": int(i), "name": n.replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""), "used_gb": round(mine[u] * g, 1), "free_gb": round((float(t) - float(used)) * g, 1), "total_gb": round(float(t) * g, 1)}
            for i, u, n, used, t in rows if u in mine]


def _shared_once(pids):
    """kB of these processes, memory that several of them map counted once; None where the system does not say it"""
    kb = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/smaps_rollup") as f:
                x = dict(re.findall(r"^(Pss_Anon|Pss_Shmem):\s+(\d+)", f.read(), re.M))
        except OSError:
            continue
        if len(x) < 2:
            return None
        kb += sum(map(int, x.values()))
    return kb or None


def ram_now(pids, twice=0.):
    """GB of RAM that these processes need, or None. Without RssFile: the model's file, mapped and read once, stays in the system's cache and counts as resident, but the system gives it up when
    somebody needs the room (Inkling-2-Mini: 21 GB resident, 3 GB needed). twice: GB that would be in the sum more than once, because several copies of the model map the same memory; the
    system counts that by itself (Pss), and correctly also when the copies did not share it after all (little RAM: they read the table from its file)"""
    if twice:
        once = _shared_once(pids)
        if once is not None:
            return max(round(once * 1024 / 1e9, 1), 0.1)
    kb = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/status") as f:
                x = dict(re.findall(r"^(VmRSS|RssAnon|RssShmem):\s+(\d+)", f.read(), re.M))
        except (OSError, ValueError):
            continue
        kb += int(x["RssAnon"]) + int(x.get("RssShmem", 0)) if "RssAnon" in x else int(x.get("VmRSS", 0))
    return max(round(kb * 1024 / 1e9 - twice, 1), 0.1) if kb else None


def _limit(args):
    """The longest conversation that the model itself reads"""
    from core import options
    p = getattr(args.profile, "max_position", None)
    return 262144 if options.key_of(args.profile) == "glm" else p if isinstance(p, int) and p > 0 else 0


def compare(data, took, args):
    """The settings after the load: what the engine chose by itself, and where it took less than was asked for"""
    s, why = data["settings"], {}
    for x in data["warnings"]:   # (the engine's own words for a smaller context or pool)
        if re.search(r"context", x, re.I) and re.search(r"lowered|reduced|does not fit|instead of|asked", x, re.I):
            why.setdefault("max_ctx", x)

    def less(k, got, asked, reason):
        if got is None:
            return
        r = s[k]
        if asked and got < asked and not r.get("no_effect"):
            r.update(asked=asked, value=got, by="engine_memory", why=reason)
        elif r["value"] is None or r["by"] == "engine":
            r["value"] = got
    asked, got, top = getattr(args, "max_ctx", None), took.get("context"), _limit(args)
    if getattr(args, "max_ctx_model", False):   # (Inkling: the model's limit is no wish)
        asked = None
    if got and top and asked and got < asked and got >= top:
        s["max_ctx"].update(asked=asked if s["max_ctx"]["by"] != "engine" else None, value=got, why="the longest that the model reads")
        if s["max_ctx"]["by"] == "user":
            s["max_ctx"]["by"] = "engine"
    else:
        less("max_ctx", got, asked, why.get("max_ctx", "more does not fit into the memory"))
    wish = getattr(args, "seats_wish", None)
    n = wish[1] if wish else None
    if n is None and s["max_seqs"]["value"] and str(s["max_seqs"]["value"]).isdigit():
        n = int(s["max_seqs"]["value"])
    from core import options
    top = options.SEATS_MAX[args.profile.family]
    less("max_seqs", took.get("max_seqs"), n, "the engine has or can hold no more")
    if n and n > top and s["max_seqs"].get("asked") and took["max_seqs"] >= top:
        s["max_seqs"].update(by="engine", why=f"at most {top} on this model")
    pool = getattr(args, "kv_pool", None)
    tokens = getattr(pool, "tokens", 0)
    if took.get("pool_tokens") and tokens and took["pool_tokens"] < 0.95 * tokens:
        less("kv_pool", took["pool_tokens"], tokens, "more does not fit into the memory")
    elif took.get("pool_tokens") and s["kv_pool"]["value"] is None:
        s["kv_pool"]["value"] = took["pool_tokens"]
    place = {"RAM": "ram", "cards": "vram"}.get(took.get("kv_place"))
    r = s["kv_place"]
    if place and r["value"] in ("ram", "vram") and r["value"] != place and not r.get("no_effect"):
        r.update(asked=r["value"], value=place, by="engine", why="see the warnings")
    elif place and r["by"] == "engine":
        r["value"] = place
    if s["cards"]["by"] == "engine" and took.get("cards"):
        s["cards"]["value"] = ",".join(str(c["card"]) for c in took["cards"])
    if s["split"]["by"] == "engine" and took.get("split"):
        s["split"]["value"] = took["split"]
    if s["idle_ram"]["by"] == "engine" and took.get("idle_ram_gb") is not None:
        s["idle_ram"]["value"] = took["idle_ram_gb"]


def _finish(took, pids, before, wait):
    data, args = _S["data"], _S["args"]
    twice = took.get("shared_twice_gb") or 0.
    took = {k: v for k, v in took.items() if k != "shared_twice_gb"}
    time.sleep(wait)   # (the last lines are on their way through the log process)
    took = {k: v for k, v in {**took, "cards": cards_now(pids, before), "ram_gb": ram_now(pids, twice)}.items() if v not in (None, [])}
    lines = log_lines(_S["log"], _S["at"]) if _S["log"] else []
    with _S["lock"]:   # (not around what may take long: failed() must never wait)
        _add_warnings(data, [x for x in lines if WARNING.search(x) and "reduced: nothing" not in x])
        data["engine_lines"] = list(dict.fromkeys(clean(x)[:600] for x in lines if FACTS.search(x) and not x.startswith(("argv:", "env:"))))[:20]
        data["took"] = took
        compare(data, took, args)
        _write(data)
    print(f"[server] this start in short: ~/.cache/qengine/{NAME}.md", flush=True)


@_safe
def ready(took, pids=(), wait=1.0):
    """Requests are served. took: what the engine says (took_of, or the router of several copies); the rest is gathered in a
    thread, so that the first request does not wait"""
    if _S["data"] is None or _off():
        return None
    d = _S["data"]
    if d["state"] == "starting":
        d["seconds"] = round(time.monotonic() - _S.get("t0", time.monotonic()))
    d["state"] = "ready"
    d.pop("error", None)
    from core import replica
    rows = (replica._GPU.get("v") or ({},))[0]   # (as read at the start; nothing is asked again)
    before = {v["uuid"]: v["used"] for v in rows.values() if v.get("uuid")}
    t = threading.Thread(target=_safe(_finish), args=(took, set(pids) or {os.getpid()}, before, wait), name="start-file", daemon=True)
    t.start()
    return t


def took_of(gen, args):
    """What the loaded engine reports"""
    from core.scheduler import seats_of
    e = gen.engine
    hm = {}
    try:
        hm = e.host_mem() if hasattr(e, "host_mem") else {}
    except Exception:
        pass
    n = len([x for x in (args.devices or "").split(",") if x.strip()])
    mode = (getattr(e, "par", None) or {}).get("mode")
    return {"context": int(e.max_t), "pool_tokens": int(e.pool_tokens), "max_seqs": seats_of(e, args), "kv_place": "RAM" if getattr(e, "kv_in_ram", False) else "cards",
            "split": {"dsv4": "pp"}.get(mode, mode) if n > 1 else None, "idle_ram_gb": hm.get("archive_gb") if isinstance(hm, dict) else None}
