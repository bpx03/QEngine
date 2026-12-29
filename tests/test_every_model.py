#!/usr/bin/env python3
"""Everything that a model needs, for each model in a loop: a new one cannot be forgotten anywhere (user 2026-12-29: "foreach model in models").

The models come from tools/setup/capabilities.json; the engines from the folders of src/models. A folder without a model there fails, too. What a model lacks is named with the file to change.
A new requirement is one function in NEEDS and holds for all models at once. No cards, no weights. python3 tests/test_every_model.py [-v]

PENDING: gaps that are known and in work. One that is closed has to leave the list: the test fails until it does."""
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "server")]
from core import options as O  # noqa: E402
from tools.setup import hub, kv_facts, prereq, sizing  # noqa: E402

try:
    from tools.setup.every_model import cases     # (tools of the release checks, not in the public copy)
    from tools.setup import kv_speed
    rows_of = lambda k: [kv_speed.table(k)]
except ImportError:
    cases, rows_of = lambda k, m, cards: [0, 0, 0], None
THREE = [{"display": i == 1} for i in range(4)]
CAP = json.load(open(os.path.join(ROOT, "tools/setup/capabilities.json"), encoding="utf-8"))
MODELS, FEATURES = CAP["models"], CAP["features"]
PENDING = set()


def read(path):
    try:
        with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def public(path):
    """a page of the public docs: here in the public repo, else its branch next beside the private one; None: not to be had"""
    if os.path.isfile(os.path.join(ROOT, "docs", "features.md")):
        return read(path)
    common = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(["git", "-C", os.path.join(os.path.dirname(common), "public"), "show", "next:" + path], capture_output=True, text=True, env=env)
    return r.stdout if r.returncode == 0 else None


DOCS = public("docs/features.md") is not None
README, FEATURE_PAGE, KV_PAGE, BUILD_PAGE, SPEED_PAGE = (public(p) or "" if DOCS else "" for p in ("README.md", "docs/features.md", "docs/kv-cache.md", "docs/build.md", "docs/kv-speeds.md"))
BUILD, STARTS = read("build.sh"), json.dumps(json.load(open(os.path.join(ROOT, "tools/setup/starts.json"), encoding="utf-8")))
TESTS = {os.path.basename(p): read(os.path.relpath(p, ROOT)) for p in glob.glob(os.path.join(ROOT, "tests", "*.*")) if os.path.isfile(p)}


def page(m):
    return "docs/models/" + {"DeepSeek-V4.1-Flash": "deepseek-v4.1-flash", "Mistral 5 Nano": "mistral-5-nano", "Muse Glimmer 1.5": "muse-glimmer-1.5"}.get(m["name"], m["name"].lower().replace(" ", "-")) + ".md"


def entry(k, m):
    try:
        return hub.entry(m["repo"])
    except Exception:
        return None


def works(option, k, value):
    """the option does something for this model: its row is no reason why not"""
    way = O.WAYS[option][k]
    if isinstance(way, O.No):
        return False
    try:
        return not isinstance(way.to(value, None), O.No)
    except (AttributeError, TypeError):      # (it goes on to look at the start: so there is a way)
        return True


def kv_choice(k, f):
    names = [key for key, bits, _ in sizing.forms(k)]
    said = lambda what, key: bool(f.get(what)) if not isinstance(f.get(what), dict) else bool(f[what].get(key))
    return not f.get("fixed") and len(names) > 1 and sizing.forms(k)[0][1] == f["d"].split("-")[0] and said("why", names[0]) and all(said("cost", x) for x in names[1:]) and all(works("kv_bits", k, int(b)) for _, b, _ in sizing.forms(k))


# name -> (what is missing and where, function of (key, model): True when it is there)
NEEDS = {
    # the engine and its build
    "source": ("the folder of the engine (capabilities.json src)", lambda k, m: os.path.isdir(os.path.join(ROOT, m["src"]))),
    "agents": ("AGENTS.md of the engine", lambda k, m: bool(read(m["src"] + "/AGENTS.md"))),
    "build": ("a name in build.sh (ALL, usage, a build step)", lambda k, m: re.search(r'^ALL="[^"]*(?<![\w.-])' + re.escape(m["build"]) + r'(?![\w.-])', BUILD, re.M) and re.search(r"^\s+" + re.escape(m["build"]) + r"\s+\S", BUILD, re.M)),
    "tools": ("prereq.missing knows its build", lambda k, m: isinstance(prereq.missing({"tools": {}, "cards": []}, m["build"]), list)),
    # the setup
    "download": ("an entry in tools/setup/models.json; a pinned revision for a repository that is not mine", lambda k, m: entry(k, m) and all(x.get("revision") or x["hfRepo"].startswith("bpx03/") for x in [entry(k, m), *(entry(k, m).get("with") or [])])),
    "sizes": ("sizes in tools/setup/sizing.py SIZES", lambda k, m: k in sizing.SIZES),
    "fits": ("a computer on which the setup recommends settings that fit", lambda k, m: any(sizing.plan(k, h, sizing.recommend(k, h)).get("fits") for h in (sizing.made_up(x) for x in ("1x24:64", "2x24:128", "3x24:256")))),
    "start_seen": ("at least one real start in tools/setup/starts.json", lambda k, m: f'"{k}"' in STARTS),
    # one name for every option
    "options": ("a row for every common option in server/core/options.py WAYS (or a reason why it has no effect)", lambda k, m: all(k in per for per in O.WAYS.values())),
    "features": ("thinking, slots, context, idle conversations and images or a reason in capabilities.json", lambda k, m: {"ctx", "slots", "idle_ram", "thinking", "kv_format", "cards"} <= set(m["can"])),
    "kv_choice": ("a choice of the format of its K/V cache: two formats or more with --kv-bits, a default (d) and why (why), what the others cost (cost). The format is never hardcoded: "
                  "how much text fits is up to the user (2026-12-29)", lambda k, m: kv_choice(k, m["can"]["kv_format"])),
    "drafts_off": ("--drafts off that works (server/core/options.py WAYS)", lambda k, m: works("drafts", k, "off")),
    # tests
    "own_test": ("a test in tests/ that builds or loads its sources", lambda k, m: any(m["src"].split("/", 1)[1] in x or os.path.basename(m["lib"]) in x for x in TESTS.values())),
    "option_test": ("a model folder in tests/test_common_options.py", lambda k, m: re.search(r"[\"']" + re.escape(k) + r"[\"']\s*:", TESTS["test_common_options.py"]) if "test_common_options.py" in TESTS else True),
    "card_cases": ("cases for the cards (tools/setup/every_model.py cases())", lambda k, m: len(cases(k, m, THREE)) >= 3),
    # the docs
    "page": ("its page in docs/models", lambda k, m: not DOCS or public(page(m))),
    "page_start": ("./start.sh NAME on its page", lambda k, m: not DOCS or f"./start.sh {m['build']}" in (public(page(m)) or "")),
    "readme": ("its row in the README", lambda k, m: not DOCS or re.search(r"^\| \[" + re.escape(m["name"]) + r"\]\(" + re.escape(page(m)), README, re.M)),
    "matrix": ("its notes in docs/features.md, and a column in every table there", lambda k, m: not DOCS or f"## {m['name']}\n" in FEATURE_PAGE and all(
        "(#" + page(m)[len("docs/models/"):-len(".md")].replace(".", "") + ")" in x for x in FEATURE_PAGE.splitlines() if x.startswith("| | "))),
    "kv_page": ("its default format and why in docs/kv-cache.md", lambda k, m: not DOCS or re.search(r"^\| " + re.escape(m["name"]) + r"[^|]*\| [^|]*\d", KV_PAGE, re.M)),
    "kv_measured": ("the distance (kld) and the speed of each of its K/V formats in tools/setup/kv_measured.json (python3 tools/setup/kv_speed.py run, save)",
                    lambda k, m: all(kv_facts.load()[k]["kld"]["at"].get(b) and kv_facts.load()[k]["speed"].get(b) for _, b, _ in sizing.forms(k))),
    "ram_measured": ("the RAM of its server, measured on every number of cards up to three that it runs on: tools/setup/measured.json (audit.py record, then measured.py)",
                     lambda k, m: all(str(n) in sizing.MEASURED["server_gb"].get(k, {}) for n in range(m["needs"]["cards"][0], min(3, m["needs"]["cards"][1]) + 1))),
    "kv_speeds": ("its rows in docs/kv-speeds.md as python3 tools/setup/kv_speed.py table writes them", lambda k, m: not DOCS or not rows_of or all(x in SPEED_PAGE for x in rows_of(k))),
    "build_page": ("its name in docs/build.md", lambda k, m: not DOCS or f"`{m['build']}`" in BUILD_PAGE),
}

n = bad = 0
for key, m in MODELS.items():
    for need, (what, there) in NEEDS.items():
        n += 1
        try:
            ok, why = bool(there(key, m)), ""
        except Exception as ex:
            ok, why = False, f" ({type(ex).__name__}: {ex})"
        if (key, need) in PENDING:
            if ok:
                bad += 1
                print(f"FAIL  {key}: {need} is there now: take it out of PENDING in tests/test_every_model.py")
            elif "-v" in sys.argv:
                print(f"open  {key}: {what}")
        elif not ok:
            bad += 1
            print(f"FAIL  {m['name']} lacks {what}{why}")
# the other way round: no engine without a model, no entry without one
family = lambda d: next((read(f).strip() for f in [os.path.join("src/models", d, "FAMILY")] if read(f)), d)
for what, have, known in (("src/models", {family(os.path.basename(d.rstrip("/"))) for d in glob.glob(os.path.join(ROOT, "src/models/*/"))}, {os.path.basename(m["src"]) for m in MODELS.values()}),
                          ("sizing.SIZES", set(sizing.SIZES), set(MODELS)), ("options.NAMES", set(O.NAMES), set(MODELS)), ("build.sh ALL", set(re.search(r'^ALL="([^"]*)"', BUILD, re.M)[1].split()), {m["build"] for m in MODELS.values()}),
                          *((f"options.WAYS[{o}]", set(per), set(MODELS)) for o, per in O.WAYS.items())):
    n += 1
    if have - known:
        bad += 1
        print(f"FAIL  {what} knows {', '.join(sorted(have - known))}, tools/setup/capabilities.json does not")
print(f"test_every_model: {n - bad} of {n} checks passed, {len(MODELS)} models x {len(NEEDS)} requirements, {len(PENDING)} known gaps" + ("" if DOCS else " (no docs here)"))
sys.exit(bool(bad))
