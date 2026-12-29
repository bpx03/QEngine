"""The terminal side of the setup wizard: colours, text broken at the width, one question after the other, a line of progress.

  ask(q)      a question as a dict (choices.py makes them): title, about, options [(value, label, note)], now, best, typed (hint, parse), more, show, told (what is said about a typed value; default: show)
  choose()    y / n
b goes back (Back), q or the end of the input ends (Quit). Colours only on a terminal and without NO_COLOR."""
import os
import re
import shutil
import sys

TTY = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


class Back(Exception):
    """one question back"""


class Quit(Exception):
    """the user has had enough"""


def c(code):
    return lambda s: f"\033[{code}m{s}\033[0m" if TTY and s else s


bold, dim, green, yellow, red, cyan, plain = c("1"), c("2"), c("32"), c("33"), c("31"), c("36"), str


def width():
    return max(50, min(shutil.get_terminal_size((80, 24)).columns, 100)) - 1   # (a full last column would make some terminals break the line)


def flow(parts, indent=0, at=None, between=1):
    """text broken at the width, with its colours: parts: a text or [(text, colour)]; indent of the lines after the first; at: the column where the first one starts (default: indent, which is then written); between: blanks between two parts"""
    parts = [(parts, plain)] if isinstance(parts, str) else [p if isinstance(p, tuple) else (p, plain) for p in parts]
    lines, line, col = [], [], indent if at is None else at
    start, room = col, width()
    for n, (text, style) in enumerate(p for p in parts if p[0]):
        for i, w in enumerate(text.split()):
            gap = 0 if col == start else between if n and not i else 1
            if col > start and col + gap + len(w) > room:
                lines.append(line)
                line, col, start, gap = [], indent, indent, 0
            if line and line[-1][1] is style and gap == 1 and i:
                line[-1][0] += " " + w
            else:
                line.append([w, style, gap])
            col += gap + len(w)
    lines.append(line)
    text = ("\n" + " " * indent).join("".join(" " * g + style(w) for w, style, g in x) for x in lines)
    return (" " * indent if at is None else "") + text


def say(parts="", indent=2, style=None):
    print(flow([(parts, style)] if style else parts, indent) if parts else "", flush=True)


def title(s, *about):
    print("\n" + flow([(s, bold)], 0))
    for x in about:
        if x:
            say(x, 2, dim)


_end = [""]


def no_way_back(why):
    """from here on b leads nowhere: it says why, and the question stands"""
    _end[0] = why


def read(prompt):
    while True:
        try:
            s = input(cyan(prompt)).strip()
        except EOFError:
            print()
            raise Quit from None
        if s.lower() in ("q", "quit", "exit"):
            raise Quit
        if s.lower() not in ("b", "back"):
            return s
        if not _end[0]:
            raise Back
        say(_end[0], 2, yellow)


def ask(q, mine=False):
    """The value that was chosen. q["typed"] = (what may be typed, parse): parse gives (value, remark) or None, or a text that says what is wrong. mine: the marked answers are the user's own default"""
    show, typed, now = q.get("show") or str, q.get("typed"), q["now"]
    options = [tuple(o) for o in q["options"]]
    if now not in [o[0] for o in options] and typed:
        options.append((now, show(now), "typed by you"))
    d = next((i for i, o in enumerate(options) if o[0] == now), 0)
    plainly = q.get("numbers")      # the answers are small numbers themselves: no numbers of lines beside them, what is typed is the answer
    if q["title"]:
        title(q["title"], *([q["about"]] if isinstance(q.get("about"), str) else q.get("about") or []))
    w = min(max(len(o[1]) for o in options), 34)
    for i, (value, label, note) in enumerate(options):
        n = f"  {'>' if i == d else ' '} " + ("" if plainly else f"{i + 1}. ")
        note = [note] if isinstance(note, (str, tuple)) else list(note)
        if "best" in q and value == q["best"]:
            note.append(("recommended", green))
        if mine and i == d:
            note.append(("your default", cyan))
        note = [x for x in note if (x[0] if isinstance(x, tuple) else x)]
        print((green(n) if i == d else n) + (bold if i == d else plain)(label.ljust(w) if note else label), end="")
        at = len(n) + max(len(label), w) + 3
        if note and (len(label) > w or width() - at < 24):   # (a path: what there is to say goes below it)
            print("\n" + flow(note, len(n), None, 2))
        else:
            print("   " + flow(note, at, at, 2) if note else "")
    if typed and typed[0]:
        print("    " + flow([("or type", cyan), typed[0]], 12, 4))
    while True:
        s = read(f"  {'Number' if plainly else 'Choice'} [Enter = {show(now) if plainly else d + 1}{', ? = explain' if q.get('more') else ''}]: ")
        if not s:
            return options[d][0]
        if s == "?" and q.get("more"):
            print("\n" + "\n".join(x if x.startswith("  ") else flow(x, 2) for x in q["more"].strip("\n").split("\n")) + "\n")
            continue
        if s.isdecimal() and 1 <= int(s) <= len(options) and not plainly:
            return options[int(s) - 1][0]
        v = typed[1](s) if typed else None
        if isinstance(v, tuple):
            if v[1]:
                say(v[1], 2, yellow)
            say(q.get("told", show)(v[0]), 2, dim)
            return v[0]
        say(v if isinstance(v, str) else ("Please type a number" if plainly else f"Please type a number from 1 to {len(options)}") + (f", or {typed[0]}." if typed and typed[0] else "."), 2, yellow)


def choose(q, about, yes, no, usual=True):
    """A yes / no question. yes, no: what each letter does; the capital one is what Enter takes"""
    title(q, *([about] if about else []))
    for key, what in (("y", yes), ("n", no)):
        on = (key == "y") == usual
        print(f"  {green('>') if on else ' '} {key} = " + flow(what, 8, 8))
    while True:
        s = read(f"  Choice [{'Y/n' if usual else 'y/N'}]: ").lower()
        if s in ("", "y", "yes", "n", "no"):
            return usual if not s else s[0] == "y"
        say("Please type y or n.", 2, yellow)


class Bar:
    """A line of progress: in its place on a terminal, else one line at every tenth. Bytes, or steps when total is small"""
    def __init__(self, name):
        self.name, self.last, self.open = name, -1, False
        self.live = sys.stdout.isatty()

    def __call__(self, done, total, what=""):
        k = min(100, int(100 * done / total)) if total else 0
        size = f"{done / 1e9:.1f} of {total / 1e9:.1f} GB" if total > 1e6 else ""
        if not self.live:
            if k // 10 != self.last:
                self.last = k // 10
                print(f"  {self.name} {k} %  {size}".rstrip(), flush=True)
            return
        n = max(8, min(30, width() - len(self.name) - len(size) - 16))
        note = re.sub(r"^.*?: (?=checking|connection)", "", what) if re.search(r"checking|connection|unpacking", what) else ""
        line = f"  {self.name} [{'#' * (n * k // 100)}{'.' * (n - n * k // 100)}] {k:3d} %  {size}"
        if note:
            line = f"  {self.name} {k:3d} %  {note}"
        print("\r" + line[:width()].ljust(min(width(), max(len(line), self.last))), end="", flush=True)
        self.last, self.open = len(line), True

    def end(self):
        if self.open:
            print(flush=True)
        self.open, self.last = False, -1
