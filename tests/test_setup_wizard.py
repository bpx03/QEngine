"""The setup wizard (start.sh, ./build.sh without a name) as a person meets it: conversations on a pseudo terminal, on made-up computers (tests/setup_fake.py: cards,
downloads, installers, compilers and the engine are stand-ins; the wizard, server/run.sh, the command line of the server and the file of the last start are real).
No GPU, no network. Independent cases run side by side.

  python3 tests/test_setup_wizard.py [words of the names of cases]      QE_KEEP=1: the screens of all cases go to $TMPDIR/setup_wizard_screens"""
import concurrent.futures
import fcntl
import json
import os
import pty
import re
import select
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import setup_fake as F  # noqa: E402
from tools.setup import built, choices, command, hub, sizing, talk, wizard  # noqa: E402

done = bad = 0
lock = threading.Lock()
CASES = []
SCREENS = os.path.join(tempfile.gettempdir(), "setup_wizard_screens") if os.environ.get("QE_KEEP") else ""


def check(what, ok, more=""):
    global done, bad
    with lock:
        done += 1
        bad += not ok
        if not ok or os.environ.get("QE_KEEP"):
            print(("ok    " if ok else "FAIL  ") + what + ("" if ok else f": {str(more)[-1800:]}"), flush=True)


def case(f):
    CASES.append((f.__name__, f))
    return f


class Computer:
    """one made-up computer with its folder; talk() runs the wizard in a terminal, plain() without one"""
    def __init__(self, text, *flags, **kw):
        self.top, self.root = F.make(text, **kw)
        for x in flags:
            self.flag(x)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        shutil.rmtree(self.top, ignore_errors=True)

    def flag(self, name):
        open(os.path.join(self.top, name), "w").close()

    def journal(self, what=""):
        try:
            with open(self.top + "/journal") as f:
                return [x for x in f.read().split("\n") if x.startswith(what) and x]
        except OSError:
            return []

    def server(self):
        return [json.loads(x[7:]) for x in self.journal("server {")]

    def kept(self):
        with open(self.top + "/home/.config/qengine/setup.json") as f:
            return json.load(f)

    def command_of(self, args, program=None):
        return program or [sys.executable, F.__file__, "--wizard", *args]

    def plain(self, *args, stop=False, env=None, program=None):
        """-> (exit code, stdout, stderr); stop: SIGTERM once the engine is ready"""
        before = len(self.journal("server {"))
        p = subprocess.Popen(self.command_of(args, program), cwd=self.root, env={**F.env_of(self.top, self.root), **(env or {})}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if stop:
            t = threading.Thread(target=self._stop, args=(p, before), daemon=True)
            t.start()
        out, err = p.communicate(timeout=60)
        return p.returncode, out, err

    def _stop(self, p, before):
        end = time.time() + 40
        while p.poll() is None and time.time() < end:
            if len(self.journal("server {")) > before:
                time.sleep(1)
                p.send_signal(signal.SIGTERM)
                return
            time.sleep(0.1)

    def talk(self, answer, *args, env=None, program=None, seconds=50, stop=True):
        """answer(the text since the last answer, its number) -> what is typed, or bytes for a key; -> (exit code, screen)"""
        m, s = pty.openpty()
        fcntl.ioctl(s, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 80, 0, 0))
        p = subprocess.Popen(self.command_of(args, program), cwd=self.root, env={**F.env_of(self.top, self.root), "NO_COLOR": "1", **(env or {})}, stdin=s, stdout=s, stderr=s, start_new_session=True,
                             preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        os.close(s)
        out, at, k, end = "", 0, 0, time.time() + seconds
        while time.time() < end:
            r, _, _ = select.select([m], [], [], 0.05)
            if r:
                try:
                    d = os.read(m, 1 << 16)
                except OSError:
                    break
                if not d:
                    break
                out += d.decode("utf-8", "replace")
                if not re.search(r"\]: (\x1b\[0m)?$", out[at:]) and "then Enter.\r\n\r\n" not in out[at:]:
                    a = answer(out[at:], -1) if "%" in out[at:] or "..." in out[at:] else None      # (something runs)
                    if isinstance(a, bytes):
                        at = len(out)
                        os.write(m, a)
                    continue
            if re.search(r"\]: (\x1b\[0m)?$", out[at:]):
                a = answer(out[at:].replace("\r\n", "\n"), k)
                k, at = k + 1, len(out)
                if isinstance(a, bytes):
                    time.sleep(0.05)               # (a Ctrl+C in the moment between the prompt and the read would wait for the next key; nobody is that fast)
                os.write(m, a if isinstance(a, bytes) else (a + "\n").encode())
            elif stop and "Next time: ./start.sh, then Enter." in out[at:]:
                at = len(out)
                os.write(m, b"\x03")
        else:
            p.kill()
            out += "\n[the test gave up waiting]"
        rc = p.wait()
        os.close(m)
        out = out.replace("\r\n", "\n")
        if SCREENS:
            os.makedirs(SCREENS, exist_ok=True)
            with open(os.path.join(SCREENS, re.sub(r"\W+", "_", threading.current_thread().name) + f"_{time.time():.3f}.txt"), "w") as f:
                f.write(out)
        return rc, out


def screen_lines(out):
    """as the terminal shows it: a line that was written over counts as its last form"""
    return [x.split("\r")[-1].rstrip() for x in out.split("\n")]


def shown_command(out):
    """the arguments of the command that the summary shows"""
    t = out.split("The command for this", 1)[1].split("\n\n")[1]
    return shlex.split(t.replace("\\\n", " "))[1:]


ENTER = lambda text, k: ""


def answers(pairs=(), other=ENTER):
    """{part of a question: what is typed}; the first that fits"""
    def f(text, k):
        if k < 0:
            return None
        return next((v for q, v in dict(pairs).items() if q in text), None) if any(q in text for q in dict(pairs)) else other(text, k)
    return f


# ------------------------------------------------------------------------------------------------ every model on every computer
MACHINES = ("1x8:32", "1x12:32", "1x16:32", "1x24:64", "2x16:64", "2x24:64", "3x24:256", "4x16:256")


def last_option(text, k):
    n = [int(x) for x in re.findall(r"^  [> ] (\d+)\. ", text, re.M)]
    return str(n[-1]) if n else "y" if "Save these settings" in text else ""


def second_option(text, k):
    n = re.findall(r"^  [> ] (\d+)\. ", text, re.M)
    return "2" if len(n) > 1 else ""


WAYS = {"recommended": {}, "all, Enter": {"Use the recommended settings": "n"}, "all, second": {"Use the recommended settings": "n"}, "all, last": {"Use the recommended settings": "n"}}
OTHER = {"all, second": second_option, "all, last": last_option}


def whole(text, key, way):
    what = f"{choices.MODELS[key]['build']} on {text}, {way}"
    kinds = ("p2p",) if way == "all, last" else ()
    with Computer(text, *kinds) as c:
        rc, out = c.talk(answers({"Which model?": choices.MODELS[key]["build"], "Where is the model": "", "How should the cards share": "" if way != "all, second" else "2", **WAYS[way]}, OTHER.get(way, ENTER)))
        got = c.server()
        ok = rc == 0 and len(got) == 1 and "refused" not in got[0] and "The engine is stopped" in out
        check(f"{what}: from the first question to a running engine and Ctrl+C", ok, (rc, got[:1], out[-1500:]))
        if not ok:
            return
        g = got[0]
        check(f"{what}: the server follows every option", not [x for x in g["ignored"] if "no effect" in x or "is used, not" in x or "has at most" in x], g["ignored"])
        shown, real = shown_command(out), g["argv"]
        real = real[real.index("--model"):] if way != "all, last" else real
        i = shown.index("--model") + 1
        check(f"{what}: the command that is shown is the one that runs", shown[i + 1:] == [x for x in real[real.index("--model") + 2:]] or sorted(shown[i + 1:]) == sorted(x.replace(c.root + "/", "") for x in real[real.index("--model") + 2:]), (shown, real))
        wide = [x for x in screen_lines(out) if len(x) > 80 and not re.search(r"\S{45,}", x)]
        check(f"{what}: no line is wider than 80 columns", not wide, wide)
        questions_fit(what, out)
        check(f"{what}: no time is promised", not re.search(r"\d+ (seconds?|minutes?|hours?)\b", out), out)
        by = {k: v["by"] for k, v in g["settings"].items()}
        lines = [q[0] for q in choices.FEATURES["kv_ram"]["without"] if key in q[1]]
        check(f"{what}: why conversations stay on the cards is said in the long way only", all((x in re.sub(r"\s+", " ", out)) == (way != "recommended") for x in lines), out)
        if way in ("recommended", "all, Enter"):
            check(f"{what}: nobody but the wizard and the engine chose", "user" not in by.values(), by)
        else:
            check(f"{what}: the file of the start knows what the user chose", "user" in by.values() or len(shown) <= 2, (by, shown))
        check(f"{what}: no speed is promised", not re.search(r"tok/s|tokens per second|MB/s", out), out)
        if "Not started" not in out:
            check(f"{what}: address, name, llama-swap entry and how to stop", all(x in out for x in ("/v1/chat/completions", "Model name", "checkEndpoint: /health", "Ctrl+C stops the engine", "last-start.md", "Claude Code", "open-webui")), out)


def questions_fit(what, out):
    """every question with its answers is on one screen of 24 lines"""
    high, block = [], []
    for x in screen_lines(out):
        block = [x] if re.match(r"\S.*\?$", x) else block + [x]
        if re.match(r"  (Choice|Number) \[.*\]:", x) and re.match(r"\S", block[0]):
            if len(block) > 24:
                high.append((len(block), block[0]))
    check(f"{what}: no question is longer than 24 lines", not high, high)


# what a question says and what it means: the answer is given to a copy of the setup, and the plans before and after are compared
def answered(s, make, value):
    t = choices.Setup(s.key, s.hw, s.folder, s.mine)
    make(t)["take"](value)
    return t


def flat(note):
    return " ".join(x[0] if isinstance(x, tuple) else x for x in ([note] if isinstance(note, (str, tuple)) else note))


ASKED = [choices.q_cards, choices.q_desk, choices.q_bits, choices.q_ctx, choices.q_place, choices.q_pool, choices.q_split, choices.q_slots, choices.q_idle, choices.q_images, choices.generic("mode"), choices.generic("checkpoint")]


def told_right(s, what):
    """every amount in the questions of this setup is the one of sizing.py"""
    wrong, n = [], 0
    for make in ASKED:
        q = make(s)
        if not q or "info" in q:
            continue
        base = answered(s, make, q.get("best")).plan()
        for value, label, note in q["options"]:
            p, note = answered(s, make, value).plan(), flat(note)
            at = (q["title"], label, note)
            if not p["loads"]:
                continue
            for amount, way in re.findall(r"([\d.]+ GB) (more|less) of the experts in RAM", note):
                n += 1
                d = round(p["experts_ram_gb"] - base["experts_ram_gb"], 1)
                if amount != sizing.gb(abs(d) * 1e9) or way != ("more" if d > 0 else "less"):
                    wrong.append((at, "experts", d))
            for amount, way in re.findall(r"room for ([\d.]+[KM]) tokens (more|less)", note):
                n += 1
                d = p["pool_tokens"] - base["pool_tokens"]
                if amount != sizing.tok(abs(d)) or way != ("more" if d > 0 else "less"):
                    wrong.append((at, "room", d))
            for amount in re.findall(r"(?:^|; )([\d.]+ GB) of the experts in RAM", note):
                n += 1
                if amount != sizing.gb(p["experts_ram_gb"] * 1e9):
                    wrong.append((at, "experts", p["experts_ram_gb"]))
            for amount in re.findall(r"room for ([\d.]+[KM]) tokens(?! more| less)", note):
                n += 1
                if amount != sizing.tok(p["pool_tokens"]):
                    wrong.append((at, "room", p["pool_tokens"]))
            t = p["token_bytes"]
            tokens = value if make is choices.q_ctx else p["pool_tokens"]
            if make in (choices.q_ctx, choices.q_place, choices.q_pool) and "more than" not in note and "too long" not in note and "next question" not in note:
                n += 1
                cards, ram = [max(0, tokens - (p["lent_from"] if make is choices.q_ctx else 0)) * x / 1e9 for x in t["card"]], tokens * t["ram"] / 1e9
                for x in (ram, max(cards)):
                    if x >= 0.05 and sizing.gb(x * 1e9)[:-3] not in note:
                        wrong.append((at, "memory", x))
                if (ram >= 0.05 or max(cards) >= 0.05) and f"({p['kv_form']})" not in note:
                    wrong.append((at, "the format is not named", p["kv_form"]))
            if make is choices.q_pool and "more than" not in note:
                n += 1
                if f": {choices.many(max(1, p['full_conversations']), 'conversation')} of {sizing.tok(p['ctx'])}" not in note:
                    wrong.append((at, "conversations", p["full_conversations"]))
            if make is choices.q_bits:
                n += 1
                x = t["ram"] or max(t["card"])
                if f"{x / 1000:.1f}" not in note or f"({p['kv_form']})" not in note:
                    wrong.append((at, "a token", x))
            if make is choices.q_idle and value != 0:
                n += 1
                if f"about {int(int(label.split()[0]) / p['idle_talk_gb'])} conversation" not in note:
                    wrong.append((at, "idle", p["idle_talk_gb"]))
            if make is choices.q_images and value:
                n += 1
                for x in (sizing.IMAGES[s.key][0] / 1e9, sizing.IMAGES[s.key][1] / 1e9):
                    if x >= 0.05 and f"{x:.1f} GB" not in note:
                        wrong.append((at, "images", x))
        for x in (q.get("more") or "").strip("\n").split("\n"):
            for a, b, c in re.findall(r"([\d,]+)(?: tokens)? x ([\d,]+) bytes = ([\d.]+) GB", x):
                n += 1
                if abs(int(a.replace(",", "")) * int(b.replace(",", "")) / 1e9 - float(c)) > (0.051 if float(c) < 10 else 0.51):
                    wrong.append((q["title"], x))
        high = [y for x in (q.get("more") or "").strip("\n").split("\n") for y in (x if x.startswith("  ") and len(x) < 79 else talk.flow(x, 2)).split("\n")]
        if len(high) > 22 or max(map(len, high)) > 80:
            wrong.append((q["title"], "the explanation is too large", len(high)))
    check(f"{what}: every amount is the one of sizing.py", not wrong and n, wrong[:4])
    return n


@case
def costs_of_every_answer():
    """nine models on every computer, with the settings that change the memory"""
    n = 0
    for text in MACHINES:
        pc = dict(F.machine(text), p2p=True)
        for key in choices.MODELS:
            if not choices.judge(key, pc)["ok"]:
                continue
            others = [b for _, b, _ in sizing.forms(key)[1:]]
            for mine in ({}, *({"kv_bits": b} for b in others), {"max_ctx": 1048576}, *({"kv_place": "ram", "kv_bits": b} for b in others), {"max_seqs": 7, "idle_ram": 5}):
                if "kv_place" in mine and "bytes" not in choices.MODELS[key]["can"].get("kv_ram", {}):
                    continue
                s = choices.Setup(key, pc, "", dict(mine))
                n += told_right(s, f"{key} on {text} with {mine or 'nothing chosen'}")
    check("many amounts were compared", n > 1500, n)


@case
def costs_follow_the_answers():
    """another format, another number of cards, another length: other numbers, each from sizing.py, and the format is named"""
    def full(mine, text="2x24:64", key="qwen27"):
        s = choices.Setup(key, dict(F.machine(text), p2p=True), "", mine)
        p, q = s.plan(), choices.q_ctx(s)
        note = flat(next(o[2] for o in q["options"] if o[0] == q["now"]))
        want = sizing.where([p["ctx"] * x / 1e9 for x in p["token_bytes"]["card"]], p["ctx"] * p["token_bytes"]["ram"] / 1e9, p["kv_form"])
        check(f"{key} on {text} with {mine}: a full conversation takes what sizing.py says", want and want in note, (want, note))
        return want
    a = [full({}), full({"kv_bits": "4"}), full({}, "3x24:64"), full({"max_ctx": 131072}), full({"max_ctx": 131072, "kv_bits": "4"}), full({"max_ctx": 131072}, "3x24:64")]
    check("the 27B: format, cards and length change the amount", len(set(a)) == len(a), a)
    check("the format is named", all(("(4-bit)" if i in (1, 4) else "(8-bit)") in x for i, x in enumerate(a)), a)
    a = [full({"kv_place": "ram"}, k, "flash") for k in ("2x24:256", "3x24:256")] + [full({"kv_place": "ram", "kv_bits": "4"}, "3x24:256", "flash"), full({"kv_place": "ram", "max_ctx": 1048576}, "3x24:256", "flash")]
    check("Flash-Next in RAM: the same", len({x.split(" and ")[0] for x in a}) == 3 and "(4-bit)" in a[2], a)
    for k in choices.MODELS:                                           # every model, every format: named, and the usual one is the first
        for i, (_, bits, name) in enumerate(sizing.forms(k)):
            text = "3x24:256" if choices.MODELS[k]["needs"]["cards"][0] > 1 else "2x24:64"
            if choices.MODELS[k]["size_facts"].get("lent"):           # (they borrow from the experts; DeepSeek's usual conversation has its place already)
                s = choices.Setup(k, dict(F.machine(text), p2p=True), "", {"kv_bits": bits})
                check(f"{k}: stored in {bits} bits, called {name}", f"({name})" in flat(next(note for v, _, note in choices.q_bits(s)["options"] if v == bits)))
            else:
                check(f"{k}: stored in {bits} bits, called {name}", f"({name})" in full({"kv_bits": bits}, text, k) and (i or full({}, text, k) == full({"kv_bits": bits}, text, k)))
    with Computer("2x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "qwen3.8-27b", "Use the recommended": "n", "How exactly should": "2", "How long may": "?", "Start the engine?": "n"}, lambda t, k: ""), seconds=6)
        check("'?' explains with the format that was chosen a question before", "Stored as 4-bit: 262,144 tokens x 10,240 bytes" in re.sub(r"\s+", " ", out), out[-1500:])
    for bits, row in (("1", "8-bit"), ("2", "4-bit")):
        with Computer("2x24:64") as c:
            rc, out = c.talk(answers({"Which model?": "qwen3.8-27b", "Use the recommended": "n", "How exactly should": bits, "Start the engine?": "n"}))
            p = choices.Setup("qwen27", dict(F.machine("2x24:64"), p2p=False), "", {"kv_bits": bits == "2" and "4" or "8"}).plan()
            head, rows = sizing.summary(p, F.machine("2x24:64"))
            shown = [re.split(r"\s{2,}", x.strip()) for x in out.split("Estimate")[-1].split("\n")]
            check(f"the table of the summary is the plan ({row})", all([k, *[x for x in v if x]] in shown for k, v in rows) and f"Conversations ({row})" in out, (rows, shown[:16]))


@case
def no_typed_amounts():
    """no amount of memory is typed into a text of choices.py, but for examples of what may be typed (20GB, without a blank)"""
    import ast
    with open(os.path.join(F.REAL, "tools/setup/choices.py")) as f:
        tree = ast.parse(f.read())
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr)}
    found = [(n.lineno, n.value[:80]) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and re.search(r"\d\s+(KB|MB|GB|GiB|bytes)\b|\d(KB|MB|GiB)\b", n.value)]
    check("no memory number is typed into choices.py", not found, found)
    examples = {x for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs for x in re.findall(r"[^ ]*\d+GB\b", n.value)}
    check("amounts without a blank are only examples of an answer", examples <= {"20GB", "(20GB", "(6GB", "40GB", "5GB"}, examples)


def fitting():
    out = []
    for text in MACHINES:
        pc = dict(F.machine(text), p2p=False)
        for key, j in choices.judge_all(pc):
            if j["ok"]:
                out.append((text, key))
            else:
                check(f"{key} on {text}: the reason why it does not run", re.match(r"(needs|fits only|RTX)", j["why"]), j)
    return out


@case
def not_here():
    """a model that does not fit can be tried when there are enough cards for it, and not when there are too few"""
    with Computer("1x12:32") as c:
        seen = []

        def f(text, k):
            seen.append(text)
            return ["gpt-oss", "nonsense model", "glimmer", "", "n", "", "", "q"][min(k, 7)] if k >= 0 else None
        rc, out = c.talk(f)
        check("too few cards: said, and asked again", "needs 3 cards, this computer has 1" in seen[1], seen[1])
        check("a name that no model has", "no model named" in seen[2], seen[2])
        check("a model that is too large by the estimate: may be tried", "You can try it anyway" in re.sub(r"\s+", " ", seen[3]) and "Where is the model" in seen[3], seen[3])
        check("it says in the summary that it does not fit", "does not fit this card" in out.replace("\n    ", " "), out)


# ------------------------------------------------------------------------------------------------ without questions
@case
def yes_last_dry():
    with Computer("3x24:128") as c:
        rc, out, err = c.plain("mistral5", "--max-ctx", "1M", "--kv-place", "ram", "--dry-run")
        check("--dry-run: one line, the command", rc == 0 and out.strip().split("\n") == [out.strip()] and out.startswith("server/run.sh --model models/Mistral-5-Nano") and "--max-ctx 1M --kv-place ram" in out, (rc, out, err))
        check("--dry-run: nothing happens", not c.journal() and not os.path.exists(c.top + "/home/.config") and not os.path.exists(c.root + "/models"), c.journal())
        rc, out, err = c.plain("--last")
        check("--last without a last time", rc == 2 and "no last time" in err, (rc, err))
        rc, out, err = c.plain("mistral5", "--max-ctx", "1M", "--yes", stop=True)
        g = c.server()
        check("--yes without a terminal: downloads, builds, starts; SIGTERM ends the engine", rc == 0 and len(g) == 1 and c.journal("download") and c.journal("build.sh mistral5") and c.journal("server ended"), (rc, c.journal(), out[-500:], err))
        check("--yes: 1M beside a desktop goes to RAM without being told", g and "--kv-place" in g[0]["argv"] and g[0]["settings"]["kv_place"]["by"] == "wizard" and g[0]["settings"]["max_ctx"]["by"] == "user", g)
        rc, out, err = c.plain("--last", "--port", "9000", stop=True)
        g2 = c.server()
        check("--last: the same again, with one more option", rc == 0 and len(g2) == 2 and "9000" in g2[1]["argv"] and "1M" in g2[1]["argv"] and len(c.journal("download")) == 1 and len(c.journal("build.sh")) == 1, (rc, c.journal(), err))
        rc, out, err = c.plain("glimmer", "--last")
        check("--last of another model: refused", rc == 2 and "Mistral 5 Nano" in err, (rc, err))
        pc = F.machine("2x24:64")
        with open(c.top + "/machine.json", "w") as f:
            json.dump(pc, f)
        rc, out, err = c.plain("--last", "--dry-run")
        check("a card less than last time: said, and the settings fit the ones that are there", rc == 0 and "not the same as then" in err and "--max-ctx 1M" in out and "0.8,0.8,1.5" not in out, (rc, out, err))


@case
def every_option():
    given = {"cards": "0,2", "free_vram": "1,2.5", "max_ctx": "200K", "kv_place": "ram", "kv_pool": "2.5M", "max_seqs": "7", "idle_ram": "40", "vision": "1", "reasoning_effort": "max", "thinking_budget": "4000", "weights": "original", "port": "8123", "host": "0.0.0.0"}
    with Computer("3x24:256") as c:
        args = [x for k, v in given.items() for x in ("--" + k.replace("_", "-"), v)]
        rc, out, err = c.plain("mistral5", *args, "--yes", stop=True)
        g = c.server()
        argv = g[0]["argv"] if g else []
        lost = {k: v for k, v in given.items() if k not in ("host", "port", "kv_place") and argv[argv.index("--" + k.replace("_", "-")) + 1:][:1] != [v]} if rc == 0 and g and "refused" not in g[0] else "?"
        check("every common option reaches the server with its name and value", not lost and "8123" in argv and argv.count("0.0.0.0") == 1, (lost, argv, err))
        check("what the engine does anyway is left out (conversations in RAM on two cards)", "--kv-place" not in argv and g and g[0]["settings"]["kv_pool"]["value"] == "2.5M", argv)
        check("they all count as the user's", g and all(g[0]["settings"][k]["by"] == "user" for k in given if k != "kv_place"), g and {k: v["by"] for k, v in g[0]["settings"].items()})
        check("images: PyTorch is installed", c.journal("install_torch") == ["install_torch"], c.journal())
        for args, code, text in ((["glimmer", "--kv-bits", "12", "--dry-run"], 0, "--kv-bits has no effect on Muse Glimmer 1.5"), (["qwen3.8-27b", "--kv-bits", "5", "--dry-run"], 2, "allowed are 16, 12, 8, 4"), (["glimmer", "--reasoning-effort", "off", "--dry-run"], 2, "knows low, medium"),
                                 (["glimmer", "--cards", "0,7", "--dry-run"], 2, "no card 7"), (["gpt-oss", "--cards", "0,1", "--dry-run"], 2, "runs on 3 cards"), (["nothing", "--yes"], 2, "no model named"), (["qwen", "--yes"], 2, "can be"), (["--yes"], 2, "Which model?"),
                                 (["glimmer", "--max-ctx", "long", "--yes"], 2, "not a number of tokens"), ([], 2, "no terminal"), (["mistral5", "--steer", "nowhere.gguf", "--yes"], 2, "no file")):
            rc, out, err = c.plain(*args)
            check(f"start.sh {' '.join(args)}: {text}", rc == code and text in err and (code or "has no" not in out), (rc, out, err))
        rc, out, err = c.plain("qwen3.8-27b", "--think", "0", "--sparse-prompts", "1", "--disk-cache", "my-cache", "--kv-bits", "4", "--dry-run")
        check("options of another model", rc == 0 and all(x in out for x in ("--think 0", "--sparse-prompts 1", "--disk-cache my-cache", "--kv-bits 4")), (rc, out, err))
        rc, out, err = c.plain("glimmer", "--drafts", "off", "--links", "host", "--free-ram", "20GB", "--cpu-threads", "8", "--dry-run")
        check("drafts, links and RAM that stays free: handed on; threads for experts: said and left out", rc == 0 and all(x in out for x in ("--drafts off", "--links host", "--free-ram 20")) and "--cpu-threads" not in out and "--cpu-threads has no effect on Muse Glimmer" in err, (rc, out, err))
        os.makedirs(c.root + "/models/my drafter", exist_ok=True)
        open(c.root + "/models/my drafter/model.safetensors", "w").close()
        rc, out, err = c.plain("glimmer", "--drafts", c.root + "/models/my drafter", "--links", "auto", "--dry-run")
        check("--drafts FOLDER; what is usual is left out", rc == 0 and "--drafts 'models/my drafter'" in out and "--links" not in out, (rc, out, err))
        for args, text in ((("--drafts", "of"), "auto, off, mtp, dflash"), (("--drafts", "./nowhere"), "no folder"), (("--links", "ce"), "auto, p2p, host"), (("--cpu-threads", "none"), "number of threads")):
            rc, out, err = c.plain("glimmer", *args, "--yes")
            check(f"start.sh glimmer {' '.join(args)}: {text}", rc == 2 and text in err, (rc, err))
        rc, out, err = c.plain("--help")
        check("--help: every option and every model", rc == 0 and all("--" + k.replace("_", "-") in out for k in command.ORDER) and all(m["build"] in out for m in choices.MODELS.values()), out)
        rc, out, err = c.plain("--report")
        check("--report: the hardware and the last start", rc == 0 and "Hardware report" in out and "The last start of QEngine" in out and "Mistral-5-Nano" in out, (rc, out, err))


@case
def only_what_works():
    for key, cards, mine, most in (("gpt-oss", "3x24:256", {}, 8), ("gpt-oss", "3x24:256", {"max_ctx": 16384}, 4), ("inkling", "1x24:64", {}, 8), ("inkling", "2x24:64", {}, 8), ("qwen4", "1x16:64", {}, 4), ("qwen4", "1x24:64", {}, 32),
                                   ("flash", "3x24:256", {}, 32), ("flash", "2x16:256", {}, 16), ("glm", "3x24:256", {}, 64), ("glimmer", "1x24:64", {}, 32)):
        s = choices.Setup(key, F.machine(cards), "", dict(mine))
        o = [x[0] for x in choices.q_slots(s)["options"]]
        check(f"conversations at once, {key}, {cards} {mine or ''}: at most {most}", choices.most_at_once(s) == most and max(o) == min(most, 32), (choices.most_at_once(s), o))
    s = choices.Setup("gpt-oss", F.machine("3x24:256"), "", {})
    check("a typed number above that: what is possible is said", "1 to 8" in choices.q_slots(s)["typed"][1]("16"), choices.q_slots(s)["typed"][1]("16"))
    for key, bits in (("deepseek", ["16", "4"]), ("qwen27", ["8", "4", "16"])):
        q = choices.q_bits(choices.Setup(key, F.machine("3x24:256"), "", {}))
        check(f"{key}: the formats that the server takes, the usual one first", [x[0] for x in q["options"]] == bits and q["best"] == bits[0], q)
    with Computer("3x24:256") as c:
        rc, out, err = c.plain("gpt-oss", "--max-seqs", "16", "--dry-run")
        check("start.sh gpt-oss --max-seqs 16: said, and what works is used", rc == 0 and "at most 8 at once" in err and "--max-seqs 16" not in out, (rc, out, err))
        rc, out, err = c.plain("deepseek", "--kv-bits", "4", "--dry-run")
        check("start.sh deepseek --kv-bits 4: handed on", rc == 0 and "--kv-bits 4" in out, (rc, out, err))
        rc, out, err = c.plain("flash-next", "--max-ctx", "2M", "--dry-run")
        check("start.sh flash-next --max-ctx 2M: 1M is the most", rc == 0 and "2M" not in out, (rc, out, err))


@case
def missing_things():
    with Computer("2x24:64", tools=False) as c:
        rc, out, err = c.plain("glimmer", "--yes")
        check("--yes: what needs the administrator is said, not run", rc == 3 and "sudo apt install g++-14" in err and not c.journal(), (rc, err, c.journal()))
        rc, out = c.talk(answers({"Which model?": "glimmer", "How should the missing tools": "2"}))
        check("'show me the commands': shown, nothing installed or downloaded", rc == 3 and "--install-cuda" in out and "sudo apt update && sudo apt install g++-14 git" in out and out.count("apt update") == 1 and not c.journal(), (rc, out[-900:], c.journal()))
        check("the toolkit: how large the download is, without cuBLAS", "a download of 78 MB" in flat_text(out), out[-900:])
        rc, out = c.talk(answers({}))
        check("then Enter all the way: the password first, then the download, the toolkit, the build, the start", rc == 0 and [x.split()[0] for x in c.journal() if not x.startswith("server")] == ["run", "download", "install_cuda", "build.sh"], (rc, c.journal(), out[-900:]))
        check("one command for the system's packages, with the lists of packages first; it is shown as it runs", [x for x in c.journal("run")] == ["run sudo apt update && sudo apt install g++-14 git"] and "Runs: sudo apt update && sudo apt install g++-14 git" in out, (c.journal("run"), out[-900:]))
        check("after the download: what was checked", "Every file has the checksum that Hugging Face names" in flat_text(out), out)
    with Computer("3x24:256", tools=False) as c:
        rc, out = c.talk(answers({"Which model?": "gpt-oss", "How should the missing tools": "2"}))
        check("the toolkit with cuBLAS: the size with it", rc == 3 and "a download of 876 MB" in flat_text(out), (rc, out[-900:]))
    for what, change, text in (("no card", {"cards": [], "driver": None, "nvidia": False}, "No NVIDIA card was found"), ("no driver", {"cards": [], "driver": None}, "no working driver"), ("an old driver", {"cuda": "12.8", "driver": "570.1"}, "570.1")):
        with Computer("1x24:64") as c:
            with open(c.top + "/machine.json", "w") as f:
                json.dump({**F.machine("1x24:64"), **change}, f)
            rc, out = c.talk(ENTER)
            rc2, out2, err = c.plain("glimmer", "--yes")
            check(f"{what}: said at once", (rc, rc2) == (3, 3) and text in out and text in err, (rc, out, err))
    with Computer("1x24:64") as c:
        pc = F.machine("1x24:64")
        pc["tools"]["gxx"], pc["distro"] = None, dict(id="arch", version="", name="Arch Linux", like=[])
        with open(c.top + "/machine.json", "w") as f:
            json.dump(pc, f)
        rc, out = c.talk(ENTER)
        check("a system without a fitting g++ package: a sentence, no command", rc == 3 and "AUR" in out and "sudo" not in out, out[-600:])


def flat_text(out):
    return re.sub(r"\s+", " ", out)


# ------------------------------------------------------------------------------------------------ what people type
@case
def pasted():
    """paths as file managers and terminals give them, words that are no path, digits that are none, addresses"""
    with Computer("1x24:64") as c:
        a, keep = c.top + "/My disk/ä b", os.environ.get("QE_FROM")
        os.makedirs(a), os.makedirs(c.top + "/'odd' name\\x")
        os.environ["QE_FROM"] = c.top
        try:
            for t in (a, f"'{a}'", f'"{a}"', f" '{a}' ", a.replace(" ", "\\ "), "file://" + a.replace(" ", "%20").replace("ä", "%C3%A4"), "file://localhost" + a.replace(" ", "%20"), "'My disk/ä b'", "My\\ disk/ä\\ b", "My disk/ä b", a + "/"):
                check(f"the folder typed as {t.replace(c.top, '')}", choices.absolute(t) == a, choices.absolute(t))
            check("a name that really has quotes and a backslash", choices.absolute("'odd' name\\x") == c.top + "/'odd' name\\x", choices.absolute("'odd' name\\x"))
            check("a new folder, in quotes, and the home folder", choices.absolute("'/no/such one'") == "/no/such one" and choices.absolute("'~/m'") == os.path.expanduser("~/m"))
        finally:
            os.environ.pop("QE_FROM") if keep is None else os.environ.update(QE_FROM=keep)
        typed, seen = iter(["yes", "ok", "5", f"'{a}/new one'"]), []

        def f(t, k):
            if k >= 0:
                seen.append(t)
            return None if k < 0 else "glimmer" if "Which model?" in t else next(typed, "") if "Where is the model" in t or "no folder called" in t or "Please type a number" in t else ""
        rc, out = c.talk(f)
        check("'yes' and 'ok' are no folders: said, asked again", "There is no folder called yes here" in out and "There is no folder called ok here" in out and not os.path.exists(c.root + "/yes"), out[1500:4000])
        check("a pasted path in quotes: the download goes there", rc == 0 and c.journal("download") == [f"download {hub.entry('glimmer')['hfRepo']} {a}/new one"], (rc, c.journal()))
        q = next((x for x in seen if "Download the model?" in x), "")
        check("the full path of the folder stands in front of the question about the download", f"{a}/new one" in q.split("Download the model?")[0], q)
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "glimmer", "Start the engine?": "n"}))
        check("... also of the usual folder", f"{c.root}/models/{hub.entry('glimmer')['folder']}" in out.split("Download the model?")[0], out[:3500])
        n = iter(["²", "①", ""])
        rc, out = c.talk(lambda t, k: None if k < 0 else "n" if "last time" in t or "Start the engine?" in t else next(n, "") if "Which model?" in t or "Please type a number" in t else "")
        check("² is no number: asked again, no crash", rc == 0 and out.count("Please type a number") == 2 and "Traceback" not in out, (rc, out[:3000]))
    # processor threads: asked where the processor computes experts, on every model that has the option, and nowhere else
    for key, m in choices.MODELS.items():
        for n in range(m["needs"]["cards"][0], min(3, m["needs"]["cards"][1]) + 1):
            s = choices.Setup(key, dict(F.machine(f"{n}x24:256"), p2p=True, threads=48))
            q, want = choices.q_threads(s), "cpu" in m["can"] and (key != "mistral5" or n == 1)
            check(f"{key}, {n} cards: processor threads are {'asked' if want else 'not asked'}", bool(q) == want, q)
            if q:
                top = {"mistral5": 16, "glm": 47, "deepseek": 48}[key]
                q["take"](8)
                check(f"{key}: 8 threads reach the server", s.choice()["cpu_threads"] == 8 and command.word("cpu_threads", 8) == "8" and "cpu_threads" in command.ORDER)
                check(f"{key}: 1 to {top}, no others", q["typed"][1](str(top)) == (top, "") and f"1 to {top}" in q["typed"][1](str(top + 1)) and f"1 to {top}" in q["typed"][1]("0") and q["typed"][1]("²") is None)
                choices.q_threads(s)["take"](None)
                check(f"{key}: the recommended number is not kept as the user's", "cpu_threads" not in s.mine)
                check(f"{key}: nothing to ask on a computer with one thread", choices.q_threads(choices.Setup(key, dict(s.hw, threads=1))) is None)
    s = choices.Setup("mistral5", dict(F.machine("3x24:256"), p2p=True, threads=48), "", {"cards": "0", "cpu_threads": 8})
    choices.q_cards(s)["take"]("0,1,2")
    check("one card, 8 threads, then three cards: the threads are gone", "cpu_threads" not in s.mine, s.mine)
    s = choices.Setup("glimmer", dict(F.machine("1x24:64"), p2p=False))
    for make, name in ((choices.q_slots, "conversations at once"), (choices.q_port, "port")):
        check(f"{name}: ² is no number", make(s)["typed"][1]("²") is None)
    try:
        command.value("port", "²")
        check("--port ²: refused", False)
    except ValueError as ex:
        check("--port ²: refused", "is not a port" in str(ex), ex)
    with Computer("1x24:64") as c:
        for host, want, who in (("127.0.0.1", "127.0.0.1", "(this computer only)"), ("0.0.0.0", "127.0.0.1", "and from your network"), ("192.168.1.5", "192.168.1.5", "(only at this address"), ("::1", "[::1]", "(this computer only)")):
            rc, out, err = c.plain("glimmer", "--yes", "--host", host, stop=True)
            t = flat_text(out)
            check(f"--host {host}: the addresses in the summary and for the applications", rc == 0 and f"Address http://{want}:8080/v1 {who}" in t and f"OpenAI address http://{want}:8080/v1" in t and f"curl http://{want}:8080/v1/chat" in t and f"ANTHROPIC_BASE_URL=http://{want}:8080 " in t
                  and ("there is no password" in t) == (who != "(this computer only)"), (rc, out[-3000:], err))
        rc, out, err = c.plain("glimmer", "--cards", "3", "--dry-run")
        check("a card that is not there: which ones there are", rc == 2 and "There is no card 3 in this computer. Its cards: 0." in err.replace("there is", "There is"), err)


@case
def nonsense():
    tries = ("zzz", "0", "99", "-3", "?!", "1,5,x")
    with Computer("3x24:256") as c:
        n = {}

        def f(text, k):
            if k < 0:
                return None
            q = f.q = re.findall(r"^\S.*\?$", text, re.M)[-1:] or f.q
            n[q[0]] = n.get(q[0], 0) + 1
            if "Use the recommended" in q[0] and n[q[0]] > len(tries):
                return "n"
            return tries[n[q[0]] - 1] if n[q[0]] <= len(tries) else ""
        f.q = [""]
        rc, out = c.talk(f)
        g = c.server()
        odd = {q: k for q, k in n.items() if k <= len(tries)}
        check("nonsense at every question: asked again with a hint, then Enter goes on", rc == 0 and len(g) == 1 and len(n) > 15 and set(odd) <= {"Which cards?", "How much RAM for conversations that are idle?", "Where is the model, or where should it go?"}, (rc, odd, out[-600:]))


@case
def amounts():
    pairs = {"Which model?": "mistral5", "Use the recommended": "n", "How much memory should stay": "2,5", "How long may": "2,5", "Where should conversations": "2", "How much memory for all": "20GB", "How many conversations at once": "7", "idle?": "40GB", "Which port": "9001", "Which cards": "0,2"}
    with Computer("3x24:256") as c:
        rc, out = c.talk(answers(pairs))
        a = " ".join(c.server()[0]["argv"]) if c.server() else ""
        check("typed amounts: 2,5 GB, 2.5M (more than the model reads), 20GB, 40GB", rc == 0 and all(x in a for x in ("--cards 0,2", "--free-vram 0.8,2.5", "--max-ctx 1M", "--kv-pool 20GB", "--max-seqs 7", "--idle-ram 40", "--port 9001")) and "at most 1M tokens" in out, (rc, a, out[-300:]))
    with Computer("2x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "qwen3.8-27b", "Use the recommended": "n", "How long may": "800K", "How much memory for all": "20"}, ENTER), seconds=8)
        check("'20' of memory: tokens or GB?", "20 of what?" in out, out[-500:])


@case
def back():
    way = [("Which model?", "mistral5"), ("Where is", "b"), ("Which model?", "mistral5"), ("Where is", ""), ("Download the", "b"), ("Where is", ""), ("Download the", ""), ("Use the rec", "b"), ("Where is", ""), ("Download the", ""), ("Use the rec", "n"),
           ("Fast or", "2"), ("Which cards?", "b"), ("Fast or", "1"), ("Which cards?", ""), ("How much memory should", "b"), ("Which cards?", "b"), ("Fast or", "b"), ("Use the rec", "n"), ("Fast or", "2"), *((x, "") for x in ("Which cards?", "How much memory should", "How exactly should", "How long may", "Where should", "How many", "How much RAM", "Should the", "Use a", "How long should", "Who may")),
           ("Which port?", "9000"), ("Save these", "b"), ("Which port?", "b"), ("Who may", ""), ("Which port?", "9001"), ("Save these", ""), ("Build the", ""), ("Start the", "")]
    with Computer("3x24:256") as c:
        seen = []

        def f(text, k):
            if k < 0:
                return None
            seen.append((re.findall(r"^\S.*\?$", text, re.M) or ["?"])[-1])
            return way[k][1] if k < len(way) else ""
        rc, out = c.talk(f)
        wrong = next((i for i, (q, x) in enumerate(zip(way, seen)) if not x.startswith(q[0])), None)
        check("b goes back to the question that was asked before, from every place", rc == 0 and wrong is None and len(seen) == len(way), (wrong, seen))
        a = c.server()[0]["argv"] if c.server() else []
        check("the answers are those of the last time that each was asked", "9001" in a and "original" in a, a)


@case
def folders():
    pairs = {"Which model?": "glimmer"}
    with Computer("1x24:64") as c:
        e = hub.entry("glimmer")
        F.model("glimmer", e, c.root + "/models/" + e["folder"])
        rc, out = c.talk(answers(pairs))
        check("a copy in models/ is found, no download", rc == 0 and "Found the model there" in out and not c.journal("download"), (rc, out[:3000]))
    with Computer("3x24:256") as c:                # a copy from somewhere else whose index names a file that is not there
        e = hub.entry("flash-next")
        d = c.root + "/models/" + e["folder"]
        F.model("flash", e, d)
        with open(d + "/model.safetensors.index.json", "w") as f:
            json.dump({"weight_map": {"a": "model.safetensors", "b": "gone.safetensors"}}, f)
        with open(d + "/model.safetensors", "ab") as f:      # (as large as a real one says it is: enough to count as weights)
            f.truncate(20 << 20)
        rc, out = c.talk(answers({"Which model?": "flash-next", "what is missing?": "n"}))
        check("a copy that may be incomplete: the hub is asked once, then the user may use it as it is", rc == 0 and c.journal("asked") == ["asked the hub"] and "use the files that are there" in out and not c.journal("download") and len(c.server()) == 1, (rc, c.journal(), out[1500:4000]))
        rc, out = c.talk(ENTER)
        rc2, _, err = c.plain("--last", stop=True)
        check("and is not asked about it again", (rc, rc2) == (0, 0) and "what is missing?" not in out and not c.journal("download") and len(c.server()) == 3, (rc, rc2, c.journal(), out[:3000], err))
    with Computer("1x24:64") as c:
        os.makedirs(c.top + "/other/things")
        F.model("qwen4", hub.entry("qwen4"), c.top + "/other/wrong")
        typed = iter([c.top + "/other/wrong", "../other"])
        rc, out = c.talk(lambda t, k: None if k < 0 else "glimmer" if "Which model?" in t else next(typed, "") if "Where is the model" in t or "it is not Muse" in t else "")
        t = re.sub(r"\s+", " ", out)
        check("another model in that folder: said", "it is not Muse Glimmer 1.5" in t, out[:3500])
        check("a folder with other things: the model gets its own in it; a relative path counts from the caller's folder", c.journal("download") and c.journal("download")[0].endswith("/other/Muse-Glimmer-1.5-30B-INT4") and "holds other files" in t, (c.journal(), out[:3500]))
        check("a full path in the command", rc == 0 and c.top + "/other/Muse-Glimmer-1.5-30B-INT4" in c.server()[0]["argv"], c.server())
    with Computer("1x24:64", "full-disk") as c:
        rc, out = c.talk(answers(pairs))
        check("this drive is full: another one is suggested", "too small (10 GB free)" in re.sub(r"\s+", " ", out) and c.journal("download")[0].split()[-1].startswith(c.top + "/big/models"), (c.journal(), out[:3000]))
        typed = iter([c.top + "/small", ""])
        rc, out = c.talk(lambda t, k: None if k < 0 else "qwen4" if "Which model?" in t else "n" if "last time" in t else next(typed, "") if "Where is the model" in t else "")
        check("a typed folder on a full drive: refused, asked again", "Only 10 GB are free" in out and rc == 0, out[:4500])


@case
def the_disk_is_spared():
    """conversations on disk wear out an SSD (user 2026-12-29: "it has to be heard"): in the question, in the summary, in --help and in the server's log; never recommended"""
    flat_out = lambda x: re.sub(r"\s+", " ", x)
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "qwen3.8-27b", "Use the recommended": "n", "Keep conversations on disk": "2"}))
        at = flat_out(out)
        check("saved on disk: the question warns", "this wears out an SSD" in at.split("Keep conversations on disk")[1][:400] and "wears out the SSD" in at, out[-1500:])
        check("saved on disk: the summary warns", "! Conversations are saved on disk: this wears out an SSD" in at and "--disk-cache" in out, out[-2500:])
        rc, out, err = c.plain("--help")
        check("saved on disk: --help warns", "WARNING: wears out an SSD" in flat_out(out + err), out[-1500:])
    for k, m in choices.MODELS.items():
        d = m["can"].get("disk_cache")
        check(f"{k}: the disk is not recommended", d is None or d["d"] == "off" and "wears out" in d["options"][1][2], d)
    code = ("import sys; sys.path[:0] = [%r]; from core import args; a = args.parse_args(['--model', %r, '--engine-lib', sys.executable, '--disk-cache', '/tmp/x', '--disk-eager'])" % (os.path.join(F.REAL, "server"), "%s"))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        F.model("qwen27", choices.hub.entry(choices.MODELS["qwen27"]["repo"]), d)
        r = subprocess.run([sys.executable, "-c", code % d], capture_output=True, text=True, env=dict(os.environ, QE_START_FILE="0"))
        check("saved on disk: the server's log warns", "WARNING: --disk-cache wears out an SSD" in r.stdout and "after every reply" in r.stdout, (r.stdout[-600:], r.stderr[-900:]))


@case
def last_time_no_longer_holds():
    """one Enter starts the last settings, but only when they still hold (review of 2026-12-29): else what is gone is said, and the start is asked about"""
    asked = "Start the engine?"
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "glimmer"}))
        check("a first start", rc == 0 and len(c.server()) == 1, out[-900:])
        good, p = c.kept(), c.top + "/home/.config/qengine/setup.json"

        def with_last(**mine):
            with open(p, "w") as f:
                json.dump({**good, "last": {**good["last"], "mine": {**good["last"]["mine"], **mine}}}, f)
        rc, out = c.talk(ENTER)
        check("they hold: no second question", asked not in out and len(c.server()) == 2, out[-900:])
        for what, mine, option in (("a vector that is gone", {"steer": c.top + "/gone.gguf"}, "--steer"), ("a value that no version takes", {"kv_bits": 77}, "--kv-bits"), ("two at once", {"kv_bits": 77, "steer": "gone.gguf"}, "--steer")):
            with_last(**mine)
            n = len(c.server())
            rc, out = c.talk(answers({asked: "n"}))
            flat_out = re.sub(r"\s+", " ", out)
            check(f"{what}: said, and asked", "Left out" in flat_out and option in flat_out and asked in out and len(c.server()) == n, out[-1500:])
            with_last(**mine)
            rc, out, err = c.plain("--last", "--dry-run")
            check(f"{what}, --last: said", "Left out" in re.sub(r"\s+", " ", out + err) and option in out + err, (out[-700:], err))
        with_last(max_seqs=8)
        rc, out = c.talk(ENTER)
        check("a value that holds is taken", asked not in out and "8" in c.server()[-1]["argv"], out[-900:])
        m = c.top + "/machine.json"
        with open(m) as f:
            pc = json.load(f)
        with open(m, "w") as f:
            json.dump(dict(pc, cards=[dict(x, free_mb=3000) for x in pc["cards"]]), f)
        n = len(c.server())
        rc, out = c.talk(answers({asked: "n"}))
        check("another program holds the card: asked", asked in out and "holds memory of card" in re.sub(r"\s+", " ", out) and len(c.server()) == n, out[-900:])
    with Computer("3x24:256") as c:                                    # less RAM than last time: the model no longer fits
        rc, out = c.talk(answers({"Which model?": "glm"}))
        m = c.top + "/machine.json"
        with open(m) as f:
            pc = json.load(f)
        with open(m, "w") as f:
            json.dump(dict(pc, ram_total_gb=62.0, ram_free_gb=50.0), f)
        n = len(c.server())
        rc, out = c.talk(answers({asked: "n"}))
        check("too little RAM now: asked", asked in out and len(c.server()) == n, (n, out[-1500:]))


@case
def back_after_the_summary():
    """b behind the summary: nothing is lost, nothing is downloaded twice (review of 2026-12-29: it forgot the folder)"""
    for at in ("Build the engine?", "Start the engine?"):
        for named in ((), ("glimmer",)):
            with Computer("1x24:64") as c:
                seen, folder = [0], c.top + "/another drive/glimmer"

                def f(text, k):
                    if k < 0:
                        return None
                    if at in text and not seen[0]:
                        seen[0] += 1
                        return "b"
                    if "Where is the model" in text:
                        return folder
                    return "glimmer" if "Which model?" in text else ENTER(text, k)
                rc, out = c.talk(f, *named)
                what = f"b at {at}{', named' if named else ''}"
                flat_out = re.sub(r"\s+", " ", out)
                check(f"{what}: it says how, and the question stands", rc == 0 and seen[0] == 1 and "To change an answer" in flat_out and "Traceback" not in out and out.count("Where is the model") == 1, (rc, out[-1200:]))
                check(f"{what}: one download, into the folder that was typed, and that one starts", len(c.journal("download")) == 1 and len(c.server()) == 1 and folder in c.server()[0]["argv"], (c.journal(), c.server()))


@case
def a_drive_that_is_gone():
    """--last, and the saved default with --yes: the folder of the model is not there: no second download elsewhere"""
    with Computer("1x24:64") as c:
        folder = c.top + "/drive/glimmer"
        rc, out = c.talk(lambda text, k: None if k < 0 else folder if "Where is the model" in text else "y" if "Save these" in text else "n" if "Use the recommended" in text else "8" if "conversations at once" in text else "glimmer" if "Which model?" in text else ENTER(text, k))
        check("a model on another drive", rc == 0 and len(c.journal("download")) == 1 and folder in c.server()[0]["argv"], out[-900:])
        before = c.kept()
        os.rename(c.top + "/drive", c.top + "/unplugged")
        for args in (("--last",), ("glimmer", "--yes"), ("--last", "--dry-run")):
            rc, out, err = c.plain(*args)
            check(f"{' '.join(args)}: says that the folder is gone", rc != 0 and "not there now" in re.sub(r"\s+", " ", out + err) and len(c.journal("download")) == 1 and len(c.server()) == 1, (rc, out[-600:], err))
        check("what was kept stays", c.kept() == before, c.kept())
        os.rename(c.top + "/unplugged", c.top + "/drive")
        rc, out, err = c.plain("--last", stop=True)
        check("the drive is back: it starts", len(c.server()) == 2 and folder in c.server()[1]["argv"], (rc, err))


@case
def kept_answers():
    with Computer("2x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "qwen3.8-27b", "Use the recommended": "n", "How many conversations at once": "8", "Save these": "y"}))
        check("saved as the default", rc == 0 and "Saved." in out and c.kept()["defaults"]["qwen27"]["mine"] == {"max_seqs": 8}, (rc, c.kept()))
        rc, out = c.talk(ENTER)
        check("one Enter is enough to start with last time's settings", "Start the engine?" not in out and len(c.server()) == 2, out[-900:])
        check("next time: last time's settings with Enter, nothing is downloaded or built again", rc == 0 and "Use the settings from last time?" in out and "up to 8 conversations" in re.sub(r"\s+", " ", out) and len(c.journal("download")) == len(c.journal("build.sh")) == 1 and "8" in c.server()[1]["argv"], (rc, out[:2000]))
        rc, out = c.talk(answers({"last time?": "n", "Which model?": "qwen3.8-27b", "Which settings for": "3"}))
        check("go through all questions from the user's default", "your default" in out and rc == 0 and "8" in c.server()[2]["argv"], out[2000:5000])
        rc, out = c.talk(answers({"last time?": "n", "Which model?": "qwen3.8-27b", "Which settings for": "2"}))
        check("recommended instead of the default: 4 at once", rc == 0 and c.server()[3]["argv"][-2:] == ["--max-seqs", "4"], c.server()[3]["argv"])
        rc, out, err = c.plain("qwen3.8-27b", "--dry-run")
        check("--dry-run starts from the default, too", "--max-seqs 8" in out, out)
        p, good = c.top + "/home/.config/qengine/setup.json", c.kept()
        for name, text in (("no JSON", "{"), ("a list", "[]"), ("an empty file", ""), ("other types", json.dumps({"last": 5, "defaults": [1]})), ("a model that is gone", json.dumps({"last": {"model": "gone", "mine": {}}, "defaults": {}})),
                           ("values of an older version", json.dumps({"last": {**good["last"], "mine": {"max_ctx": "much", "cards": [1], "nothing": 1, "kv_bits": 77, "desk": "x", "steer": "gone.gguf"}}, "defaults": {"qwen27": {"model": "qwen27"}}})), ("no folder", json.dumps({"last": {"model": "qwen27", "mine": {}}}))):
            with open(p, "w") as f:
                f.write(text)
            rc, out = c.talk(answers({"Start the engine?": "n"}))
            check(f"a broken file of answers ({name}) stops nothing", rc == 0 and ("Not started" in out or "Ready" in out) and "Traceback" not in out, (rc, out[-900:]))
    with Computer("2x24:64") as c:
        os.makedirs(c.top + "/home/.config")
        os.chmod(c.top + "/home/.config", 0o500)
        rc, out = c.talk(answers({"Which model?": "glimmer"}))
        check("answers that cannot be written stop nothing", rc == 0 and "could not be saved" in out, (rc, out[-500:]))
        os.chmod(c.top + "/home/.config", 0o700)


# ------------------------------------------------------------------------------------------------ what goes wrong
@case
def failures():
    m = {"Which model?": "glimmer"}
    with Computer("1x24:64", "bad-build") as c:
        rc, out = c.talk(answers(m))
        check("a build that fails: said, exit code 1, no start", rc == 1 and "FAILED: engine.cu" in out and "The build failed" in out and not c.server(), (rc, out[-700:]))
        os.remove(c.top + "/bad-build")
        rc, out = c.talk(ENTER)
        check("after it: Enter goes on from there", rc == 0 and len(c.journal("download")) == 1 and len(c.journal("build.sh")) == 2, (rc, c.journal()))
    with Computer("1x24:64", "bad-start") as c:
        rc, out = c.talk(answers(m))
        check("a start that fails: the server's message, what to change, --report", rc == 1 and "Not enough memory on card 0: 21.0 GB" in out and "--max-ctx 128K" in out and "./start.sh --report" in out, (rc, out[-900:]))
        check("a start that fails: no line is wider than 80 columns", not [x for x in screen_lines(out) if len(x) > 80 and not re.search(r"\S{45,}", x)], out[-900:])
    with Computer("1x24:64", "dies") as c:
        rc, out = c.talk(answers(m), stop=False)
        check("an engine that ends by itself: its last lines", rc == 1 and "has ended by itself" in out and "engine: a fault" in out, (rc, out[-900:]))
    with Computer("1x24:64", "bad-download") as c:
        rc, out = c.talk(answers(m))
        check("a download that breaks: the reason, then again", rc == 0 and "No connection" in out and "Try the download again?" in out and len(c.journal("download")) == 2, (rc, c.journal()))
    with Computer("1x24:64", "bad-download") as c:
        rc, out, err = c.plain("glimmer", "--yes")
        check("without questions a broken download ends it", rc == 1 and "No connection" in out and len(c.journal("download")) == 1, (rc, out[-500:], err))
    with Computer("1x24:64", "busy-8080") as c:
        rc, out = c.talk(answers(m))
        check("a port that is taken: another one", rc == 0 and "Port 8080 is used" in out and "8081" in c.server()[0]["argv"], (rc, out[-900:]))
        rc, out, err = c.plain("glimmer", "--yes")
        check("a port that is taken, without questions", rc == 1 and "--port 8081" in err, (rc, err))
    with Computer("3x24:128", "less") as c:
        rc, out = c.talk(answers({"Which model?": "mistral5"}))
        check("the engine took less than estimated: said in one line", rc == 0 and "other values than estimated: one conversation 131K" in re.sub(r"\s+", " ", out), out[-3500:-2000])
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({**m, "Download the model?": "n", "Build the engine?": "n"}))
        check("neither model nor engine: what is still to do", rc == 0 and "the model is not there yet" in re.sub(r"\s+", " ", out) and "./build.sh glimmer builds it" in out and not c.journal(), (rc, out[-700:]))
        rc, out = c.talk(answers({"last time?": "n", **m, "Start the engine?": "n"}))
        check("not started: the llama-swap entry", rc == 0 and "checkEndpoint" in out and not c.server(), (rc, out[-700:]))


@case
def second_downloads():
    with Computer("3x24:256") as c:
        rc, out = c.talk(answers({"Which model?": "deepseek", "Use the recommended": "n", "see images": "2"}))
        check("DeepSeek with images: its files for images and PyTorch", rc == 0 and c.journal("download images") and c.journal("install_torch") and "--vision" in c.server()[0]["argv"], (rc, c.journal(), out[-600:]))
    with Computer("3x24:256") as c:
        rc, out = c.talk(answers({"Which model?": "mistral5", "Use the recommended": "n", "steering vector?": "2"}))
        check("Mistral's vector is fetched", rc == 0 and len(c.journal("fetch https://huggingface.co/")) == 1 and "vectors/mistral5_refusal.gguf" in " ".join(c.server()[0]["argv"]), (rc, c.journal(), out[-600:]))


def interrupted(k):
    """Ctrl+C at question k of the long way"""
    with Computer("3x24:128") as c:
        ended = []

        def f(text, n):
            if n == k:
                ended.append(text)
                return b"\x03"
            return None if n < 0 else "mistral5" if "Which model?" in text else "n" if "Use the recommended" in text else ""
        rc, out = c.talk(f)
        if ended and "Start the engine?" in ended[0]:
            check("Ctrl+C before the start: what is there stays", rc == 130 and "Not started" in out and not c.server(), (rc, out[-300:]))
        elif ended:
            check(f"Ctrl+C at question {k + 1}: a polite end, nothing done", rc == 130 and "Nothing was changed" in out and "Traceback" not in out and not c.journal("download"), (rc, out[-500:], c.journal()))
        return bool(ended)


@case
def ctrl_c_at_work():
    for flag, sign, text in (("slow-download", "%", "The download goes on from here"), ("slow-build", "building", "What is there stays"), ("slow-start", "loading the model ... ", "it was not ready yet")):
        with Computer("1x24:64", flag) as c:
            t0 = time.time()
            rc, out = c.talk(lambda t, k: (b"\x03" if sign in t and "Ctrl" not in t else None) if k < 0 else "glimmer" if "Which model?" in t else "")
            check(f"Ctrl+C with {flag[5:]}: ends at once and says what happens next", rc == 130 and text in out and "Traceback" not in out and time.time() - t0 < 25, (rc, out[-600:]))
            os.remove(os.path.join(c.top, flag))
            rc, out = c.talk(ENTER)
            check(f"after Ctrl+C with {flag[5:]}: Enter goes on", rc == 0 and len(c.server()) == 1, (rc, out[-600:]))
    with Computer("1x24:64") as c:
        rc, out = c.talk(lambda t, k: b"\x04" if k == 1 else None if k < 0 else "")
        check("the end of the input (Ctrl+D): a polite end", rc == 0 and "Nothing was changed" in out, (rc, out[-300:]))
        rc, out = c.talk(lambda t, k: None if k < 0 else "q")
        check("q", rc == 0 and "Nothing was changed" in out, (rc, out[-300:]))


# ------------------------------------------------------------------------------------------------ build.sh
@case
def build_script():
    with Computer("2x24:64") as c:
        rc, out = c.talk(answers({"Which engines": "1,3", "For which cards": "2"}), "--build")
        check("./build.sh asks: two engines for all cards", rc == 0 and c.journal("build.sh") == ["build.sh qwen4 mistral5 --for 3000,4000,5000"] and "Next: ./start.sh qwen4" in out, (rc, c.journal(), out[-600:]))
        check("'all' is every model", "every model" in re.sub(r"\s+", " ", out) and "9" in out, out)
        rc, out = c.talk(answers({"Which engines": "all", "Build now?": "n"}), "--build")
        check("all: every engine in the command, nothing built when the user says no", rc == 0 and all(m["build"] in out.split("The command for this")[1] for m in choices.MODELS.values()) and len(c.journal("build.sh")) == 1, (rc, out[-900:]))
        check("an engine that is there is marked", "already built" in out, out[:2500])
        rc, out = c.talk(answers({"Which engines": "inkling", "For which": "x"}), "--build")
        check("an engine for RTX 3000 only: no question about cards", rc == 0 and "For which cards?" not in out and "Inkling-2-Mini, RTX 3000 only" in re.sub(r"\s+", " ", out) and c.journal("build.sh")[-1] == "build.sh inkling", (rc, c.journal()))
        # the real build.sh with an engine that only says what it was called with
        shutil.copy(F.REAL + "/build.sh", c.root + "/build.sh")
        os.remove(c.root + "/src")
        os.makedirs(c.root + "/src/models/glimmer")
        with open(c.root + "/src/models/glimmer/build.sh", "w") as f:
            f.write('mkdir -p "$OUT"; echo "ARCHS=$ARCHS nvcc=$(command -v nvcc)"; : > "$OUT/libqglimmer.so"\n')
        for d in (c.top + "/bin", c.top + "/home/.local/share/qengine/cuda-13.1/bin"):
            os.makedirs(d, exist_ok=True)
            for x in ("nvcc", "g++"):
                with open(f"{d}/{x}", "w") as f:
                    f.write("#!/bin/bash\n" + ("echo 14\n" if x == "g++" else "echo 'Cuda compilation tools, release " + ("12.4" if d.endswith("/bin") and "cuda" not in d else "13.1") + ", V1'\n"))
                os.chmod(f"{d}/{x}", 0o755)
        sh = lambda *a: c.plain(program=["bash", c.root + "/build.sh", *a])
        for a, want in ((["glimmer"], "ARCHS= "), (["glimmer", "--for", "3000,5000"], "ARCHS=86;120 "), (["--for=4000", "glimmer"], "ARCHS=89 ")):
            rc, out, err = sh(*a)
            check(f"build.sh {' '.join(a)}: {want}", rc == 0 and want in out and "start.sh glimmer" in out, (rc, out, err))
        check("build.sh takes the toolkit in the home folder when the one on PATH is another version", c.top + "/home/.local/share/qengine/cuda-13.1/bin/nvcc" in out or os.path.exists("/usr/local/cuda/bin/nvcc"), out)
        for a, text in ((["glimmer", "--for", "2000"], "3000, 4000 and 5000"), (["--for", "3000"], "which model?"), (["glimmer", "--for"], "--for needs")):
            rc, out, err = sh(*a)
            check(f"build.sh {' '.join(a)}: refused with an example", rc == 2 and text in err, (rc, err))
        rc, out, err = sh()
        check("build.sh without a name and without a terminal: the list, as before", rc == 2 and all(m["build"] in out for m in choices.MODELS.values()), (rc, out))
        os.remove(c.top + "/bin/nvcc")


@case
def built_or_not():
    def fat(*entries):
        body = b"".join(struct.pack("<HHIQ", kind, 1, 64, 16) + b"\0" * 12 + struct.pack("<I", arch) + b"\0" * 32 + b"x" * 16 for kind, arch in entries)
        return b"ELF" * 100 + struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body + b"\0" * 50
    with tempfile.TemporaryDirectory() as d:
        lib = os.path.join(d, choices.MODELS["glimmer"]["lib"])
        src = os.path.join(d, choices.MODELS["glimmer"]["src"])
        os.makedirs(os.path.dirname(lib))
        os.makedirs(src)
        os.makedirs(d + "/src/common")
        open(src + "/engine.cu", "w").close()
        st = lambda *a: built.state("glimmer", [dict(arch=x) for x in a], d)
        check("no library: missing", st("8.6") == "missing")
        for entries, arch, want in ((((2, 86), (1, 86)), "8.6", ""), (((2, 86), (1, 86)), "12.0", ""), (((2, 86),), "12.0", "cards"), (((2, 86),), "8.9", ""), (((2, 120), (1, 120)), "8.6", "cards"), ((), "8.6", "")):
            with open(lib, "wb") as f:
                f.write(fat(*entries) if entries else b"")
            check(f"a library with {entries} for a card {arch}: {want or 'can be used'}", st(arch) == want, st(arch))
        os.utime(src + "/engine.cu", (time.time() + 9, time.time() + 9))
        check("a source file that is newer: old", st("8.6") == "old", st("8.6"))
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({"Which model?": "glimmer"}))
        lib = c.root + "/build_glimmer/libqglimmer.so"
        with open(lib, "wb") as f:
            f.write(fat((2, 120), (1, 120)))
        rc, out = c.talk(ENTER)
        check("an engine for other cards is built again, with the code it had", rc == 0 and "no code for your cards" in re.sub(r"\s+", " ", out) and c.journal("build.sh")[-1] == "build.sh glimmer --for 3000,5000", (rc, c.journal("build.sh")))
        os.utime(lib, (1, 1))
        rc, out = c.talk(answers({"Build the engine again?": "n"}))
        check("an engine that is older than its sources: offered, not forced", rc == 0 and "newer than the engine" in re.sub(r"\s+", " ", out) and len(c.journal("build.sh")) == 2, (rc, c.journal("build.sh")))


# ------------------------------------------------------------------------------------------------ small things
@case
def small_things():
    for k, v in (("max_ctx", 262144), ("max_ctx", 131072), ("max_ctx", 97280), ("max_ctx", 1048576), ("max_ctx", 2621440), ("max_ctx", 100001), ("kv_pool", 838860), ("kv_pool", "20GB"), ("kv_pool", "2.5GB"), ("free_vram", "0.8,1.5"), ("kv_bits", "4"), ("max_seqs", 7), ("split", "2+1"), ("cards", "0,2"), ("port", 9000), ("vision", 1)):
        check(f"{k} {v}: the option says the same", command.value(k, command.word(k, v)) == v, (command.word(k, v), command.value(k, command.word(k, v))))
    check("--idle-ram 40 stays 40 on its way through the wizard", command.word("idle_ram", command.value("idle_ram", "40")) == "40")
    check("40 GB of RAM are 40 GB for the server, too", command.word("idle_ram", 40) == "40")
    for name, key in (("glimmer", "glimmer"), ("Muse Glimmer 1.5", "glimmer"), ("MISTRAL", "mistral5"), ("27b", "qwen27"), ("flash-next", "flash"), ("gptoss", "gpt-oss"), ("deep", "deepseek"), ("Qwen4-35B-A3B", "qwen4"), ("mistralai/NemoChonk-Nano-95B-A7B-Preview".split("/")[1], "mistral5")):
        check(f"the name {name}", choices.find(name)[0] == key, choices.find(name))
    check("nothing about a single model in the code of the wizard", not [(f, k) for f in ("wizard", "choices", "command", "built", "talk") for k in re.findall(r'["\'](qwen4|qwen27|glimmer|mistral5|flash|gpt-oss|inkling|glm|deepseek)["\']', open(os.path.join(F.REAL, "tools/setup", f + ".py")).read())])
    # 1M beside a desktop, as measured on 2026-12-29 (three cards, 2.2 GB of desktop: 618,496 tokens on the cards)
    pc = dict(F.machine("3x24:256", used=2.6), p2p=True)
    s = choices.Setup("mistral5", pc, "", {"max_ctx": 1048576})
    check("1M beside a desktop of 2.2 GB: RAM is offered, with the reason", s.choice()["kv_place"] == "ram" and s.plan()["fits"] and "does not fit on the cards" in s.why()["kv_place"], (s.choice(), s.why()))
    check("without a desktop on the cards 1M stays on them", "kv_place" not in choices.Setup("mistral5", dict(pc, cards=[dict(x, display=False, free_mb=24100) for x in pc["cards"]]), "", {"max_ctx": 1048576}).choice())
    check("the usual context stays where the engine puts it", "kv_place" not in choices.Setup("mistral5", pc).choice())
    told = {k: choices.q_place(choices.Setup(k, dict(F.machine("3x24:256"), p2p=True))) for k in choices.MODELS}
    check("where conversations cannot lie in RAM, it is said", all(("info" in (q or {})) == ("kv_ram" not in choices.MODELS[k]["can"]) for k, q in told.items()), told)
    for k, m in choices.MODELS.items():                                # the question about the format: on every model, with the default first and its reason, and what each other one costs
        q = choices.q_bits(choices.Setup(k, dict(F.machine("3x24:256"), p2p=True)))
        texts, f = [(v, flat(note)) for v, _, note in q["options"]], m["can"]["kv_format"]
        words = [f[w][key] if isinstance(f[w], dict) else f[w] for w, (key, _, _) in zip(["why"] + ["cost"] * 9, choices.sizing.forms(k))]      # first the reason, or what it costs
        check(f"{k}: the format is asked for: {', '.join(v for v, _ in texts)}", len(texts) > 1 and q["best"] == texts[0][0] == m["can"]["kv_format"]["d"].split("-")[0] and all(x.startswith(w) and "per token" in x for (_, x), w in zip(texts, words)), (texts, words))
    from http.server import BaseHTTPRequestHandler, HTTPServer
    for who, want in (("qengine", "some-model"), ("somebody", "")):    # QEngine itself on the port: said by name, not "another program"
        class Models(BaseHTTPRequestHandler):
            def do_GET(self):
                b = json.dumps({"data": [{"id": "some-model", "owned_by": who}]}).encode()
                self.send_response(200), self.send_header("Content-Length", str(len(b))), self.end_headers(), self.wfile.write(b)
            log_message = lambda *a: None
        web = HTTPServer(("127.0.0.1", 0), Models)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        check(f"a server of {who} on the port", wizard.ours(web.server_port) == want, wizard.ours(web.server_port))
        web.shutdown(), web.server_close()
    check("nothing on the port", wizard.ours(1) == "")
    import socket as so
    for what, says in (("an SSH server", b"SSH-2.0-OpenSSH_9.6\r\n"), ("binary data", bytes(range(256))), ("half an answer", b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{\"data\": ["),
                       ("no list", b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]"), ("deep nesting", b"HTTP/1.1 200 OK\r\nContent-Length: 60000\r\n\r\n" + b"[" * 60000), ("silence", b"")):
        x = so.socket()
        x.bind(("127.0.0.1", 0)), x.listen(4)

        def serve(x=x, says=says):
            try:
                c = x.accept()[0]
                c.recv(1000), c.sendall(says)
                time.sleep(0 if says else 6)
                c.close()
            except OSError:
                pass
        threading.Thread(target=serve, daemon=True).start()
        t0 = time.time()
        try:
            got = wizard.ours(x.getsockname()[1])
        except Exception as ex:
            got = repr(ex)
        check(f"{what} on the port: no error, no long wait", got == "" and time.time() - t0 < 5, (got, time.time() - t0))
        x.close()
    check("cards without P2P: a model that needs it gets one card", len(choices.Setup("inkling", dict(pc, p2p=False)).cards()) == 1 and choices.Setup("inkling", pc).hi == 2)
    with Computer("1x24:64") as c:
        rc, out = c.talk(answers({"Which model?": b"\x03"}), env={"NO_COLOR": "", "TERM": "xterm-256color"})
        check("colours on a terminal", "\x1b[" in out, out[:300])
        rc, out = c.talk(answers({"Which model?": b"\x03"}), env={"NO_COLOR": "1", "TERM": "xterm-256color"})
        check("NO_COLOR: none", "\x1b[" not in out, out[:300])


def main():
    want = [x.lower() for x in sys.argv[1:]]
    jobs = [(n, f, ()) for n, f in CASES] + [(f"interrupted {k}", interrupted, (k,)) for k in range(24)] + [(f"whole {t} {k} {w}", whole, (t, k, w)) for t, k in fitting() for w in WAYS]
    jobs = [j for j in jobs if not want or all(w in j[0].lower() for w in want)]
    t0 = time.time()

    def run(j):
        threading.current_thread().name = j[0]
        try:
            return j[1](*j[2])
        except Exception as ex:
            import traceback
            check(f"case {j[0]}", False, traceback.format_exc() if not isinstance(ex, AssertionError) else ex)
    with concurrent.futures.ThreadPoolExecutor(max(4, min(32, (os.cpu_count() or 4)))) as p:
        got = list(p.map(run, jobs))
    if not want:
        stops = sum(1 for j, g in zip(jobs, got) if j[0].startswith("interrupted") and g)
        check("Ctrl+C was tried at every question of the long way", 15 <= stops < 24, stops)
    print(f"test_setup_wizard: {done - bad} of {done} checks passed ({len(jobs)} conversations, {time.time() - t0:.0f} s)")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
