#!/usr/bin/env python3
"""Every command that the public docs show works: ./start.sh, ./build.sh, server/run.sh and python3 -m / tools/... with their options and names; and every link between the pages leads somewhere.
Nothing is started. The pages: this repo's, or the branch next of the public one beside it. python3 tests/test_docs_commands.py"""
import contextlib
import io
import os
import posixpath
import re
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "server")]
from tools.setup import choices, wizard  # noqa: E402

env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
if os.path.isfile(os.path.join(ROOT, "docs", "features.md")):
    FILES = {os.path.relpath(os.path.join(d, f), ROOT) for d, _, fs in os.walk(ROOT) for f in fs if ".git" not in d.split(os.sep)}
    read = lambda p: open(os.path.join(ROOT, p), encoding="utf-8").read()
else:
    common = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    P = os.path.join(os.path.dirname(common), "public")
    r = subprocess.run(["git", "-C", P, "ls-tree", "-r", "--name-only", "next"], capture_output=True, text=True, env=env)
    if r.returncode:
        print("test_docs_commands: skipped, no docs here")
        sys.exit(0)
    FILES = set(r.stdout.split("\n"))
    read = lambda p: subprocess.run(["git", "-C", P, "show", "next:" + p], capture_output=True, text=True, env=env).stdout
PAGES = {p: read(p) for p in sorted(FILES) if p.endswith(".md") and (p == "README.md" or p.startswith("docs/"))}
HELP = subprocess.run([sys.executable, "server/app.py", "--help"], cwd=ROOT, capture_output=True, text=True, env=env).stdout
SERVER = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", HELP)) | {"--port", "--model", "--host"}
BUILD = open(os.path.join(ROOT, "build.sh")).read()
NAMES = {m["build"] for m in choices.MODELS.values()}
n = bad = 0


def check(page, cmd, wrong):
    global n, bad
    n += 1
    if wrong:
        bad += 1
        print(f"FAIL  {page}: {cmd[:150]}\n      {wrong}")


def words(line):
    line = re.sub(r"\s#\s.*", "", line)                       # a remark behind it
    line = re.sub(r"\$\{?\w+\}?|<[^>]+>|\.\.\.|…", "X", line)      # placeholders
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def start(w):
    if any(x.startswith("X") or x in ("NAME", "MODEL", "[MODEL]") for x in w[:1]):
        w = w[1:]
    while w and w[-1] == "X" and (len(w) < 2 or not w[-2].startswith("--") or w[-2] in ("--yes", "--last", "--dry-run")):      # "..." at the end: and so on
        w.pop()
    w = ["8080" if x == "X" else x for x in w]
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            a = wizard.parser().parse_args(w)
    except SystemExit as ex:
        return "" if ex.code in (0, None) else err.getvalue().strip().split("\n")[-1]
    return "" if not a.name or choices.find(a.name)[0] else f"no model is called {a.name}"


def build(w):
    w = [x for i, x in enumerate(w) if x != "--for" and (i == 0 or w[i - 1] != "--for")]
    wrong = [x for x in w if not x.startswith("--for=") and x not in NAMES | {"all", "--help", "X", "NAME", "MODEL"} and not subprocess.run(
        ["bash", "-c", "case \"$1\" in " + ") ;; ".join(re.findall(r"^\s{8}([\w.*|-]+)\) WANT\+=", BUILD, re.M)) + ") ;; *) exit 1;; esac", "_", x]).returncode == 0]
    return f"build.sh does not know {', '.join(wrong)}" if wrong else ""


def server(w):
    wrong = [x.split("=")[0] for x in w if x.startswith("--") and x.split("=")[0] not in SERVER]
    return f"server/run.sh does not know {', '.join(wrong)}" if wrong else ""


COMMAND = re.compile(r"^[ \t>|]*(?:\$ )?((?:[A-Z][A-Z0-9_]*=\S+ +)*)(?:exec )?(\./start\.sh|\./build\.sh|(?:\./|/\S*/)?server/run\.sh|python3 -m tools\.\S+|python3 tools/\S+)((?:[^\n\\]|\\\n|\\.)*)", re.M)
for page, text in PAGES.items():
    inline = "\n".join(re.findall(r"`(\./(?:start|build)\.sh[^`\n]*|server/run\.sh[^`\n]*)`", text))
    code = "\n".join(re.findall(r"^[ ]*```[^\n]*\n(.*?)^[ ]*```", text, re.M | re.S))
    for _, prog, rest in COMMAND.findall(code + "\n" + inline):
        rest = rest.replace("\\\n", " ").split("&&")[0].split(" | ")[0].split(";")[0]
        w = words(rest)
        if prog == "./start.sh":
            wrong = start(w)
        elif prog == "./build.sh":
            wrong = build(w)
        elif prog.endswith("run.sh"):
            wrong = server(w)
        elif prog.startswith("python3 -m "):
            f = prog[11:].replace(".", "/") + ".py"
            wrong = "" if os.path.isfile(os.path.join(ROOT, f)) or f in FILES else f"there is no {f}"
        else:
            f = prog[8:]
            wrong = "" if os.path.isfile(os.path.join(ROOT, f)) or f in FILES else f"there is no {f}"
        check(page, prog + rest, wrong)


# links between the pages, with their anchors
def anchors(text):
    out, seen = set(re.findall(r'(?:id|name)="([^"]+)"', text)), {}
    for h in re.findall(r"^#{1,6}\s+(.*?)\s*#*$", re.sub(r"^[ ]*```.*?^[ ]*```", "", text, flags=re.M | re.S), re.M):
        h = re.sub(r"<[^>]+>", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h)).replace("`", "").strip().lower()
        s = re.sub(r"[^\w\- ]", "", h).replace(" ", "-")
        k = seen[s] = seen.get(s, -1) + 1
        out.add(f"{s}-{k}" if k else s)
    return out


ANCHORS = {p: anchors(t) for p, t in PAGES.items()}
for page, text in PAGES.items():
    plain = re.sub(r"^[ ]*```.*?^[ ]*```", "", text, flags=re.M | re.S)
    for to in set(re.findall(r"\]\(([^)\s]+)\)", plain)):
        if re.match(r"[a-z]+:", to):
            continue
        path, _, anchor = to.partition("#")
        f = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
        there = f in FILES or any(x.startswith(f.rstrip("/") + "/") for x in FILES)
        check(page, to, "" if there and (not anchor or f not in ANCHORS or anchor in ANCHORS[f]) else "this link leads nowhere")
print(f"test_docs_commands: {n - bad} of {n} checks passed, {len(PAGES)} pages")
sys.exit(bool(bad))
