"""What can be chosen for a model on this computer: which questions there are, their values, what each value costs, which one is recommended.

Everything about a model comes from capabilities.json, every amount from sizing.py, as a number and in words (full, where, then, ...): no text here has an amount of memory
typed in, and no model is named. A Setup is one model on one computer with what the
user has chosen (mine); the rest is recommended or left to the engine. QUESTIONS: functions Setup -> a question for talk.ask(), or None when there is nothing to choose
(info: a line instead of a question, where people would look for one).

mine: the common options without dashes (max_ctx, kv_pool, ...) in the values of sizing.py, and checkpoint (the version of the model), desk (GB that stay free on the
card with the screen). idle_ram is in GB (1e9 bytes) as every amount."""
import os
import re
import sys
import urllib.parse

from . import hub, kv_facts, sizing
from .talk import green, yellow

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(ROOT, "server"))
from core import options as common  # noqa: E402  (the server's own table: values, limits, who can follow; only the standard library)

CAP = sizing.CAP
FEATURES = CAP["features"]
MODELS = {k: m for k, m in CAP["models"].items() if os.path.isdir(os.path.join(ROOT, m["src"])) or os.path.exists(os.path.join(ROOT, m["lib"]))}   # (a copy of QEngine can come without an engine)
RANK = {int(k): v for k, v in CAP["rank"].items()}
K, M, GB, GIB = 1024, 1024 * 1024, 1e9, 1 << 30
tok = sizing.tok
SPLIT = {"auto": ("automatic", "the engine picks what suits your cards and settings"),
         "tp": ("side by side (tp)", "every card computes a part of each layer; best for one chat"),
         "pp": ("one after the other (pp)", "every card has its own layers; for long prompts, many chats, slow slots or cards of different size"),
         "2+1": ("2 + 1", "two cards as one engine, the third as a second one; good for agents"),
         "copies": ("separate copies", "one complete engine on each card; for many short chats")}
SOLD = (8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024)


def sold(gib):
    """62.7 -> 64: the size as it stands on the box (a part of the RAM belongs to the firmware)"""
    return next((n for n in SOLD if n * 0.93 <= gib <= n), round(gib))


def card_gb(card):
    return round((card.get("total_mb") or 0) / 1024)


def many(n, what):
    return f"{n} {what}{'' if n == 1 else 's'}"


def option_of(words):
    """"--weights original" -> {"weights": "original"}: what an option of capabilities.json sets"""
    w = words.split()
    return {w[i][2:].replace("-", "_"): w[i + 1] for i in range(0, len(w) - 1, 2)} if w and w[0].startswith("--") else {}


def find(name):
    """(the model of this name, "") or (None, what to type): as build.sh calls it, its full name, its folder, or a beginning of one of them"""
    flat = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    names = {k: {flat(x) for x in (k, m["build"], m["name"], m["folder"], m["repo"].split("/")[-1])} for k, m in MODELS.items()}
    want = flat(name)
    hits = [k for k, v in names.items() if want in v] or [k for k, v in names.items() if len(want) > 2 and any(x.startswith(want) for x in v)] or [k for k, v in names.items() if len(want) > 2 and any(want in x for x in v)]
    if len(hits) == 1:
        return hits[0], ""
    return None, f"There is no model named \"{name}\"." if not hits else f"\"{name}\" can be {' or '.join(MODELS[k]['build'] for k in hits)}."


def known(folder):
    """the model in a folder by its files, or None"""
    try:
        from model_profile import Profile
        if not any(os.path.isfile(os.path.join(folder, f)) for f in ("config.json", "params.json")) and not any(n.endswith(".gguf") for n in os.listdir(folder)):
            return None
        return common.key_of(Profile(folder))
    except (Exception, SystemExit):   # (a broken file: the server says at the start what is wrong with it)
        return None


# ------------------------------------------------------------------------------------------------ one model on this computer
class Setup:
    def __init__(self, key, hw, folder="", mine=None):
        self.key, self.folder, self.mine = key, folder, dict(mine or {})
        self.as_is = False                         # somebody's own copy of the model, to be used although files seem to be missing
        self.m = MODELS[key]
        self.can, self.lo, self.hi = self.m["can"], *self.m["needs"]["cards"]
        if "no_p2p" not in self.can and not hw.get("p2p") and self.lo == 1:
            self.hi = 1                            # (its cards must exchange data directly, and these cannot)
        self.hw = hw

    # ---- what is chosen
    def cards(self, choice=None):
        ids = [int(x) for x in str((choice or self.choice()).get("cards") or "").split(",") if x.strip()]
        every = {c["index"]: c for c in self.hw["cards"]}
        return [every[i] for i in ids if i in every] or self.hw["cards"][:self.hi]

    def screen(self, choice=None):
        """does one of the cards draw the screen?"""
        return any(c.get("display") for c in self.cards(choice))

    def _free(self, ids, desk):
        """--free-vram for these cards: the engine's own reserve, desk on the one with the screen"""
        base, by = self.can["desk"]["base"], {c["index"]: c for c in self.hw["cards"]}
        return ",".join(f"{desk if by[int(i)].get('display') else base:g}" for i in ids.split(","))

    def recommended(self):
        """what is recommended beside the user's own choices (without these)"""
        own = {k: v for k, v in self.mine.items() if k in ("kv_bits", "kv_place", "weights", "vision", "split", "max_seqs", "checkpoint", "free_vram")}
        if self.folder:
            own["folder"] = self.folder
        hw, ids = self.hw, self.mine.get("cards")
        if not ids and len(sizing.order(hw, self.m)) > self.hi:
            most = {c.index for c in sizing.order(hw, self.m)[:self.hi]}
            hw = dict(hw, cards=[c for c in hw["cards"] if c["index"] in most])
        if ids:
            hw = dict(hw, cards=[c for c in hw["cards"] if str(c["index"]) in ids.split(",")])
        r = sizing.recommend(self.key, hw, own, exact=bool(ids))
        if "desk" in self.mine and "desk" in self.can and r and "free_vram" not in own:
            own["free_vram"] = self._free(r["cards"], self.mine["desk"])
            r = sizing.recommend(self.key, dict(hw, cards=[c for c in hw["cards"] if str(c["index"]) in r["cards"].split(",")]), own, exact=True)
        return {k: v for k, v in r.items() if k not in self.mine}

    def choice(self, **more):
        """everything that is set: recommended, the user's, more (None: as if it was not chosen); for sizing.plan()"""
        c = {**self.recommended(), **self.mine, **more}
        c = {k: v for k, v in c.items() if v is not None and k != "desk"}
        if self.folder:
            c["folder"] = self.folder
        kr = self.can.get("kv_ram", {})
        if "kv_place" not in c and "bytes" in kr and not kr.get("hidden") and self._ram_helps(c):
            c["kv_place"] = "ram"
        if "bytes" in kr and "kv_pool" in c and sizing.plan(self.key, self.hw, c)["kv_place"] != "ram":
            c.pop("kv_pool")                       # (on the cards the pool of these models has a size of its own)
        return c

    def _ram_helps(self, c):
        """A conversation of this length does not fit on the cards, or only as long as the desktop takes no more than now, but it does with conversations in RAM"""
        c = {k: v for k, v in c.items() if k != "kv_pool"}   # (a small memory for all in RAM is no reason to go back to the cards)
        p = sizing.plan(self.key, self.hw, c)
        if p["kv_place"] == "ram" or not c.get("max_ctx") or p["fits"] and not self.narrow(c):
            return False
        r = sizing.plan(self.key, self.hw, dict(c, kv_place="ram"))
        return r["loads"] and (r["fits"] or r["ctx"] > p["ctx"])

    def narrow(self, c):
        """a context above the usual one that no longer fits when the desktop takes 1 GB more"""
        if (sizing.tokens(c.get("max_ctx")) or 0) <= self.can["ctx"]["d"] or not self.screen(c) or "desk" not in self.can:
            return False
        ids = c["cards"].split(",") if c.get("cards") else [str(x["index"]) for x in self.cards(c)]
        keep = str(c.get("free_vram") or self.can["desk"]["base"]).split(",")
        shown = {str(x["index"]) for x in self.hw["cards"] if x.get("display")}
        more = ",".join(f"{sizing.gigabytes(keep[min(i, len(keep) - 1)]) / GB + (x in shown):g}" for i, x in enumerate(ids))
        return not sizing.plan(self.key, self.hw, dict(c, free_vram=more))["fits"]

    def plan(self, **more):
        return sizing.plan(self.key, self.hw, self.choice(**more))

    def tried(self, **answers):
        """the plan as it would be with these answers (None: without the user's own one)"""
        mine = {k: v for k, v in {**self.mine, **answers}.items() if v is not None}
        return Setup(self.key, self.hw, self.folder, mine).plan()

    def why(self):
        """{option: why} for what was not chosen by the user"""
        c = self.choice()
        out = sizing.explain(self.key, self.hw, c)
        if c.get("kv_place") == "ram" and "kv_place" not in self.mine:
            out["kv_place"] = f"a conversation of {tok(sizing.tokens(c.get('max_ctx')) or 0)} does not fit on the cards beside everything else" if not sizing.plan(self.key, self.hw, {k: v for k, v in c.items() if k != "kv_place"})["fits"] \
                else "on the cards it would fit only as long as the desktop takes no more memory than now"
        return {k: v for k, v in out.items() if k not in self.mine}

    def put(self, name, value, best=None):
        """The user's answer. The recommended value is not kept as theirs: it may change with the answers before it"""
        if value is None or value == best:
            self.mine.pop(name, None)
        else:
            self.mine[name] = value

    # ---- in words
    def ctx(self, p=None):
        return (p or self.plan())["ctx"]

    def effort(self):
        return "off" if str(self.mine.get("think", 1)) == "0" else self.mine.get("reasoning_effort") or self.can["thinking"]["d"]

    def images(self):
        return bool(int(self.mine.get("vision", self.can.get("images", {}).get("d") == "on"))) and "images" in self.can

    def version(self):
        """the option of capabilities.json for the version of the model: [value, label, note, repository], or None"""
        o = self.can.get("checkpoint", {}).get("options")
        return next((x for x in o if x[0] == self.mine.get("checkpoint")), o[0]) if o else None

    def entry(self):
        """the download of this version in models.json"""
        v = self.version()
        return hub.entry(v[3] if v and v[3] else self.m["repo"])

    def ram(self):
        """[GB of RAM that the model needs to run well, GB that are recommended] on these cards"""
        n = self.m["needs"]
        return n.get(f"ram{len(self.cards())}", n["ram"])

    def short(self):
        p = self.plan()
        n = len(self.cards())
        return f"{many(n, 'card')}, context {tok(p['ctx'])}, up to {many(p['seqs'], 'conversation')} at once" + (f", images {'on' if self.images() else 'off'}" if "images" in self.can else "") + f", thinking {self.effort()}"


# ------------------------------------------------------------------------------------------------ does it fit
def judge(key, hw):
    """{setup, plan, ok: it runs here, slow: what is wrong although it runs, why: why it does not run}"""
    s = Setup(key, hw)
    p = s.plan() if hw["cards"] else dict(loads=False)
    slow = ""
    if p["loads"] and hw.get("ram_total_gb") and sold(hw["ram_total_gb"]) < s.ram()[0]:
        slow = f"needs {s.ram()[0]} GB of RAM to run well"
    if p["loads"] and not p["fits"]:
        slow = "fills these cards to the last bit: may not start"
    return dict(setup=s, plan=p, ok=p["loads"], slow=slow, why="" if p["loads"] else _reason(key, hw))


def _reason(key, hw):
    m = MODELS[key]
    lo, hi = m["needs"]["cards"]
    cards = hw["cards"]
    if not cards:
        return "no NVIDIA card found"
    only = m["needs"].get("only")
    if only and not sizing.order(hw, m):
        return f"{only}000 cards only"
    if len(cards) < lo:
        return f"needs {many(lo, 'card')}"

    def runs(h):
        return bool(Setup(key, h).plan()["loads"])

    def with_ram(h):
        return next((n for n in SOLD if n > (hw.get("ram_total_gb") or 0) and runs(dict(h, ram_total_gb=n))), None)
    if any(c.get("display") for c in cards) and runs(dict(hw, cards=[dict(c, display=False, free_mb=None) for c in cards])):
        return "fits only on a card without a desktop"
    ram = with_ram(hw)
    if ram:
        return f"needs {ram} GB of RAM"
    use = min(len(cards), hi)
    for gb in SOLD:
        h = dict(hw, cards=[dict(c, total_mb=max(gb * K, c.get("total_mb") or 0), free_mb=None) for c in cards[:use]])
        if runs(h):
            return f"needs {'a card' if use == 1 else f'{use} cards'} with {gb} GB"
        ram = with_ram(h) if gb >= 12 else None
        if ram:
            return f"needs {'a card' if use == 1 else f'{use} cards'} with {gb} GB, and {ram} GB of RAM"
    return "needs a larger computer"


def judge_all(hw):
    """[(key, judge())], the recommended model first; those that do not run last"""
    rank = RANK.get(min(len(hw["cards"]), max(RANK)), [])
    all_ = [(k, judge(k, hw)) for k in MODELS]
    return sorted(all_, key=lambda x: (not x[1]["ok"], bool(x[1]["slow"]), rank.index(x[0]) if x[0] in rank else 9))


# ------------------------------------------------------------------------------------------------ the questions
CTX_MORE = """
A token is about three quarters of an English word. The context is everything the model sees at once: your messages, its replies, files, tool results. When it is full, the oldest part has to be dropped or summarised.
  128K   long chats, a few files
  262K   coding agents, a book of about 600 pages
  1M     whole code bases or many documents in ONE conversation
A larger limit only allows a conversation to grow. One that really is that long is read slowly the first time, writes more slowly and takes this memory:
"""
POOL_MORE = """
All conversations share one memory. A conversation takes only what it really uses: ten chats of 20K tokens take 200K. When the memory is full, the conversation that was idle longest moves to RAM and comes back when you write there again.
  one person, one chat           the size of one context is enough
  a coding agent with helpers    3 to 5 long conversations: 1M
  several people, many agents    3M to 4M
"""
BITS_MORE = """
For every token of a conversation the model keeps numbers that it looks at again for every new word. The format says how many bits each of them has. Fewer bits: the same text takes less memory, so a conversation can get longer, more of them fit, or more of the model stays on the cards. The numbers are rounded more; how far that moves the answers is measured as a distance (KLD): 0 is the same model.
"""
PLACE_MORE = """
On the cards the conversations share the memory with the model. In RAM they have far more room, and only an index of them stays on the cards; the engine fetches what it needs for each word. Take RAM for one very long conversation or for many long ones, the cards when RAM is short.
"""
IDLE_MORE = """
A conversation that waits for your next message leaves the cards when others need the room. Kept in RAM, it goes on at once; without a copy the whole text is read again. When this memory is full, the one that waited longest is dropped. The RAM is taken as conversations arrive, not at the start.
"""


def example(p, tokens=None):
    """the calculation for one conversation, for the end of an explanation"""
    return "  " + sizing.example(p, tokens or p["ctx"]) if p["loads"] else ""


def q_version(s):
    o = s.can.get("checkpoint", {}).get("options")
    return generic("checkpoint")(s) if o else None


def generic(key):
    """a question that lives in capabilities.json alone: a new function of a model needs no code"""
    def q(s):
        v, f = s.can.get(key, {}), FEATURES[key]
        o = v.get("options")
        if not o or v.get("from_ctx") and s.ctx() < v["from_ctx"]:
            return None
        sets = {x[0]: {"checkpoint": x[0]} if key == "checkpoint" else option_of(x[3]) for x in o}
        now = next((x[0] for x in o[1:] if sets[x[0]] and all(str(s.mine.get(a)) == b for a, b in sets[x[0]].items())), o[0][0])

        def take(value):
            for x in sets.values():
                for a in x:
                    s.mine.pop(a, None)
            if value != o[0][0]:
                s.mine.update(sets[value])
        clear = {a: None for x in sets.values() for a in x}
        plans = {x[0]: s.tried(**{**clear, **(sets[x[0]] if x is not o[0] else {})}) for x in o} if clear else {}

        def note(x):
            p = plans.get(x[0])
            if not p or x is o[0]:
                return x[2]
            return sizing.and_so(x[2], sizing.each(sizing.heavier(p, plans[o[0][0]]), "more"), sizing.then(p, plans[o[0][0]]))
        return dict(title=f["ask"], about=f["about"], options=[(x[0], x[1], note(x)) for x in o], now=now, best=o[0][0], take=take)
    return q


def q_cards(s):
    every = s.hw["cards"]
    if len(every) <= s.lo:
        return None
    own = s.mine.pop("cards", None)
    best = s.recommended().get("cards") or ",".join(str(c["index"]) for c in every[:s.hi])
    by, o = [c.index for c in sizing.order(s.hw, s.m)], []
    shown = {c["index"] for c in every if c.get("display")}
    for n in range(min(s.hi, len(by)), s.lo - 1, -1):
        ids = sorted(by[:n])
        v = ",".join(map(str, ids))
        p = s.tried(cards=v, free_vram=None)
        if v == best or p["loads"]:
            o.append((v, f"{many(n, 'card')} ({', '.join(map(str, ids))})", sizing.and_so(sizing.holds(p) if p["loads"] else "", sizing.experts(p), "the screen's card stays free" if shown & set(by) and not shown & set(ids) else "")))
    if own:
        s.mine["cards"] = own

    def typed(t):
        v = sorted({int(x) for x in re.findall(r"\d+", t)})
        if not v or re.search(r"[^\d\s,;+]", t):
            return None
        gone = [str(i) for i in v if i not in {c["index"] for c in every}]
        if gone:
            return f"There is no card {', '.join(gone)} in this computer. Its cards: {', '.join(str(c['index']) for c in every)}."
        if not s.lo <= len(v) <= s.hi:
            return f"{s.m['name']} runs on {s.lo} to {s.hi} cards." if s.lo < s.hi else f"{s.m['name']} runs on {many(s.lo, 'card')}."
        return ",".join(map(str, v)), ""

    def take(v):
        s.put("cards", v, best)
        s.mine.pop("free_vram", None)
        if s.can.get("cpu", {}).get("cards", len(v.split(","))) != len(v.split(",")):
            s.mine.pop("cpu_threads", None)        # (with so many cards the processor computes nothing of it)
    return dict(title="Which cards?", about="More cards are faster. Cards you leave out stay free for other programs.", options=o, now=own or best, best=best,
                typed=("the numbers of the cards, e.g. 0,2 (one card alone with a comma: 2,)", typed), show=lambda v: "cards " + v.replace(",", ", "), take=take)


def q_desk(s):
    if "desk" not in s.can or not s.screen():
        return None
    own = {k: s.mine.pop(k) for k in ("desk", "free_vram") if k in s.mine}
    c = s.choice()
    ids, base = [str(x["index"]) for x in s.cards(c)], s.can["desk"]["base"]
    at = next(i for i, x in enumerate(s.cards(c)) if x.get("display"))

    def of(v):
        v = str(v or base).split(",")
        return sizing.gigabytes(v[min(at, len(v) - 1)]) / GB
    best = of(c.get("free_vram"))
    now = own.get("desk") or (of(own["free_vram"]) if own else best)
    s.mine.update(own)
    use = {0.5: "almost nothing else open", 1.5: "a normal desktop", 3.0: "browser with video, games in the background"}
    use = {k: v for k, v in use.items() if k > base}
    if best not in use:
        use = {best: "the least that the engine leaves free: this model needs the rest here", **use}
    usual = s.tried(desk=None, free_vram=None)
    does = lambda v: sizing.then(s.tried(desk=v, free_vram=None), usual) if v != best else []
    o = [(v, f"{v:g} GB", sizing.and_so(use.get(v, "typed by you"), does(v))) for v in dict.fromkeys([*use, now])]
    one = sizing.and_so(does(best + 1))

    def typed(t):
        v = sizing.gigabytes(t)
        most = card_gb(s.cards(c)[at])
        if v is None:
            return None
        if v / GB >= most * 0.8:
            return f"Card {ids[at]} has only {most} GB, and the model needs a part of it."
        if v / GB < base:
            return base, f"The engine keeps {base:g} GB free in any case."
        return v / GB, ""

    def take(v):
        s.mine.pop("free_vram", None)
        s.put("desk", v, best)
    return dict(title="How much memory should stay free on the card that draws your screen?", about=["Too little makes the desktop stutter. A browser with many tabs or a second monitor needs more.", f"One GB more there: {one}." if one else ""],
                options=o, now=now, best=best, typed=("any amount in GB, e.g. 2.5", typed), show=lambda v: f"{v:g} GB", take=take)


def q_bits(s):
    kv, says = sizing.forms(s.key), s.can["kv_format"]
    plans = {b: s.tried(kv_bits=b) for _, b, _ in kv}
    first = plans[kv[0][1]]
    about = lambda what, key: says[what][key] if isinstance(says[what], dict) else says[what]

    def note(key, b):
        p = plans[b]
        if not p["loads"]:
            return ""
        if p is first:
            return sizing.and_so(about("why", key), sizing.full(p) if p["borrows"] else sizing.roomy(p, False) or f"one conversation up to {sizing.tok(p['ctx'])}", sizing.a_token(p))
        return sizing.and_so(about("cost", key), sizing.full(p) if p["borrows"] else sizing.beside(p, first), sizing.then(p, first, named=False), kv_facts.speed(s.key, b, kv[0][1]),      # what changes, then the bytes
                             sizing.a_token(p) + sizing.smaller(p, first))
    best = kv[0][1]
    measured = any(kv_facts.speed(s.key, b, best) for _, b, _ in kv)
    return dict(title="How exactly should conversations be stored?", about=["Fewer bits: more text in the same memory, a little less exact. Change it when a conversation does not fit.",
                                                                             f"Speeds: measured on RTX 3090. Expect about the same percentages, not the same speeds: {kv_facts.PAGE}" if measured else ""], options=[(b, name, note(key, b)) for key, b, name in kv],
                more=BITS_MORE + example(first), now=str(s.mine.get("kv_bits", best)), best=best, take=lambda v: s.put("kv_bits", v, best))


def q_ctx(s):
    top = s.can["ctx"]["max"]
    own = s.mine.pop("max_ctx", None)
    r = s.plan()
    best = r["ctx"] or min(32768, top)
    if own:
        s.mine["max_ctx"] = own
        r = s.tried(max_ctx=best)
    ram = "bytes" in s.can.get("kv_ram", {}) and not s.can["kv_ram"].get("hidden")

    def look(v):
        """(fits, [note])"""
        p = s.plan(max_ctx=v, kv_place=s.mine.get("kv_place"))
        if not p["fits"]:
            in_ram = ram and s.plan(max_ctx=v, kv_place="ram")["fits"]
            return in_ram, ["fits with conversations in RAM (next question)" if in_ram else (f"too long for {'this card' if len(s.cards()) == 1 else 'these cards'}: about {tok(p['ctx'])} fit ({p['kv_form']})", yellow)]
        n = p["full_conversations"]
        t = sizing.and_so("fits with conversations in RAM (next question)" if p["kv_place"] == "ram" and r["kv_place"] != "ram" else "fits", sizing.full(p, v), f"room for {n if n > 1 else 'one'} of them" if n and not p["borrows"] else "", sizing.then(p, r, False))
        if v > 262144:
            t += "; writing gets slower as it grows" + ("; beyond what the model was trained for" if s.m["size_facts"].get("stretched") else "")
        return True, [t]
    o, over = [], 0
    for v in sorted({131072, 262144, 524288, 1048576, best, own or best}):
        if v not in (best, own) and (v > min(top, 1048576) or v < best // 2):
            continue
        ok, note = look(v)
        over += not ok
        if ok or over < 2 or v in (best, own):
            o.append((v, tok(v), note))

    def typed(t):
        v = sizing.tokens(t.replace(",", ".") if re.fullmatch(r"\d+[.,]\d+\s*[kKmM]?", t) else t)
        if v is not None and re.fullmatch(r"\d+[.,]\d+", t):
            v = int(float(t.replace(",", ".")) * M)          # (2.5 can only mean millions)
        if v is None:
            return None
        if v < 4096:
            return "That is very short: at least 4K tokens. K stands for thousands, M for millions, e.g. 200K."
        ok, note = look(min(v, top))
        remark = f"{s.m['name']} reads at most {tok(top)} tokens; I take that." if v > top else ""
        if not ok:
            remark = (remark + " " if remark else "") + note[0][0][0].upper() + note[0][0][1:] + ". The engine will lower it."
        return min(v, top), remark

    def told(v):
        ok, note = look(v)
        return f"{tok(v)}: {note[0]}" if ok else tok(v)
    return dict(title="How long may one conversation get (context)?", about="262K tokens are about 600 pages. Most people never need more; coding agents like 262K.", options=o, now=own or best, best=best,
                typed=("any length, e.g. 200K, 800K or 1M", typed), more=CTX_MORE + example(r, best), show=tok, told=told, take=lambda v: s.put("max_ctx", v, best))


def q_place(s):
    kr = s.can.get("kv_ram", {})
    if "bytes" not in kr or kr.get("hidden"):
        why = next((text for text, models in FEATURES["kv_ram"]["without"] if s.key in models), "")
        return dict(info=why) if why else None
    own = s.mine.pop("kv_place", None)
    usual = s.plan()["kv_place"]
    if own:
        s.mine["kv_place"] = own
    want = sizing.tokens(s.choice().get("max_ctx")) or s.can["ctx"]["d"]
    on, off = s.plan(kv_place="vram", kv_pool=None), s.plan(kv_place="ram")
    o = []
    if on["loads"] and on["ctx"] >= want:
        tight = s.narrow(s.choice(kv_place="vram"))
        o.append(("vram", "on the cards", sizing.and_so(sizing.all_talks(on), sizing.experts(on)) + ("; only as long as the desktop takes no more memory than now" if tight else "")))
    elif not off["loads"]:
        return None
    o.append(("ram", "in RAM", (sizing.and_so(sizing.all_talks(off), sizing.experts(off), "you choose how much") if off["loads"] else "more than your RAM allows") + ("" if o else f"; needed for a context of {tok(want)} here")))
    about = "The cards' memory is fastest but small. RAM holds millions of tokens; writing gets a little slower."
    best = usual if usual in [x[0] for x in o] else o[0][0]

    def take(v):
        s.put("kv_place", v, usual)
        if v != "ram":
            s.mine.pop("kv_pool", None)
    return dict(title="Where should conversations be kept?", about=about, options=o, now=own if own in [x[0] for x in o] else best, best=best, take=take, only=len(o) == 1, more=PLACE_MORE + example(off if off["loads"] else on))


def q_pool(s):
    if "pool" not in s.can:
        return None
    c, p = s.choice(), s.plan(kv_pool=None)
    ram = p["kv_place"] == "ram"
    if "bytes" in s.can.get("kv_ram", {}) and not ram:
        return None
    ctx, have = p["ctx"], p["pool_tokens"]
    n = lambda q: many(max(1, q["full_conversations"]), "conversation") + f" of {tok(q['ctx'])}"      # (the plan's number, as in the question about the length)
    takes = lambda q: sizing.where(*sizing.pool_gb(q), q["kv_form"])
    o = [(None, tok(have) if ram else "all that is free", ("" if ram else f"about {tok(have)} tokens, ") + f"{takes(p)}: {n(p)}" + ("; what the engine takes by itself" if ram else ""))]
    mine = s.mine.get("kv_pool")
    if ram:
        for v in sorted({1 * M, 2 * M, 3 * M, 4 * M, *([mine] if isinstance(mine, int) else [])}):
            if v == mine or v >= ctx and abs(v - have) > 0.06 * have:
                q = sizing.plan(s.key, s.hw, dict(c, kv_pool=v))
                o.append((v, tok(v), sizing.and_so(f"{takes(q)}: {n(q)}", sizing.then(q, p, "length")) if q["loads"] and q["pool_tokens"] >= 0.92 * v else [("more than fits here", yellow)]))
    else:
        for v in sorted({262144, 1 * M, 2 * M, *([mine] if isinstance(mine, int) else [])}):
            if v == mine or ctx <= v < have * 0.8:
                q = s.plan(kv_pool=v)
                o.append((v, tok(v), f"{takes(q)}: {n(q)}; the rest stays free for other programs"))

    def typed(t):
        gb = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*gb?", t, re.I)
        v = t.replace(",", ".").replace(" ", "").upper() if gb else sizing.tokens(t)
        if not gb and re.fullmatch(r"\d+[.,]\d+", t):
            v = int(float(t.replace(",", ".")) * M)
        if v is None:
            return None
        if not gb and v < 1024:
            return f"{t} of what? Tokens need K or M (800K, 2.5M), memory needs GB (20GB)."
        if gb and not float(gb[1].replace(",", ".")):
            return "Conversations need some memory, e.g. 5GB."
        r = s.plan(kv_pool=v)
        if not gb and v < ctx or gb and sizing.gigabytes(v) < 0.98 * ctx * (p["token_bytes"]["ram"] or max(p["token_bytes"]["card"])):
            return ctx, f"One conversation may get {tok(ctx)} long, so I take {tok(ctx)}."
        if not ram and r["pool_tokens"] >= 0.98 * have:
            return None, f"About {tok(have)} fit on the cards, so I take all that is free."
        if ram and not gb and r["pool_tokens"] < 0.93 * v:
            return v, f"About {tok(r['pool_tokens'])} fit here: the engine will take that."
        return v, ""

    def show(v):
        r = s.plan(kv_pool=v)
        return f"about {tok(r['pool_tokens'])} tokens, {takes(r)}" if v is not None else "all that is free"
    now = s.mine.get("kv_pool") if s.mine.get("kv_pool") is None or not isinstance(s.mine["kv_pool"], int) or s.mine["kv_pool"] >= ctx else None
    return dict(title="How much memory for all conversations together?", about="This is not the length of one conversation, but the room they all share." if ram else "They share the cards' memory. By default the engine takes all that is free.",
                options=o, now=now, best=None, typed=("any amount: tokens (2.5M, 6M) or " + ("RAM (20GB)" if ram else "memory of each card (6GB)"), typed), more=POOL_MORE + example(p), show=show, take=lambda v: s.put("kv_pool", v))


def q_split(s):
    n = len(s.cards())
    ways = s.can["split"].get("ways", [])
    if n < 2 or not ways:
        return None
    ram = s.plan()["kv_place"] == "ram"
    w = [x for x in ways if not (x == "2+1" and n != 3) and not (x == "pp" and ram)]
    about = ["Automatic is right for most. tp and pp are the names used by other engines, too."]
    if "pp" in ways and "pp" not in w:
        about.append("pp is not offered here: it needs the conversations on the cards, and yours are in RAM.")
    now, usual = s.mine.get("split", "auto"), s.tried(split=None)
    return dict(title="How should the cards share the work?", about=about, options=[(x, SPLIT[x][0], sizing.and_so(SPLIT[x][1], sizing.then(s.tried(split=x), usual) if x != "auto" else "")) for x in ("auto", *w)], now=now if now in w else "auto", best="auto", take=lambda v: s.put("split", v, "auto"))


def q_threads(s):
    """processor threads that compute the experts in RAM (--cpu-threads): only where the processor takes part. of, keep, most: the engines' own limits (moe_placer.cuh, moe_lane.h pool_threads; options.py
    _threads_glm); d or the most of it: what the engine takes by itself; GLM chooses by the cores, so no number is named"""
    x = s.can.get("cpu")
    if not x or x.get("cards", len(s.cards())) != len(s.cards()):
        return None
    here = s.hw.get("threads") or common.processors()
    top = max(1, min(here // x.get("of", 1) - x.get("keep", 0), x.get("most", here)))
    if top < 2:
        return None
    usual = min(x["d"], top) if "d" in x else top if "of" in x else None
    own, half = s.mine.get("cpu_threads"), max(1, (usual or top // 2) // 2)
    o = [(None, str(usual) if usual else "automatic", [f"{'' if usual else 'the engine chooses by the cores; '}this computer has {here}", ("recommended", green)])] + ([(half, str(half), "other programs keep more of the processor")] if half != usual else [])
    if own is not None and own not in [v[0] for v in o]:
        o.append((own, str(own), "typed by you"))

    def typed(t):
        if not t.isdecimal():
            return None
        return (int(t), "") if 1 <= int(t) <= top else f"{s.m['name']} takes 1 to {top} on this computer."
    return dict(title="How many processor threads may the model use?", about=f"The model does not fit completely on your card{'s' if len(s.cards()) > 1 else ''}. A part of it stays in RAM, and the processor helps to compute it. Type how many of its {here} threads it may use. Take fewer when other programs need the processor, or when answers are slower than you expect: more is not always faster.",
                options=o, now=own, best=None, typed=(f"any number up to {top}", typed), show=lambda v: "as recommended" if v is None else str(v), take=lambda v: s.put("cpu_threads", v))


def most_at_once(s):
    """what --max-seqs can reach on these cards with this length of a conversation: more than the engine takes by itself only where the server hands it on (model_profile.common_seats)"""
    import model_profile as mp
    x, c = s.can["slots"], s.choice(max_seqs=None)
    p, cards = s.plan(max_seqs=None), s.cards(c)
    size = [(k.get("total_mb") or 0) / 1024 for k in cards]
    free = [a if k.get("free_mb") is None or a - k["free_mb"] / 1024 > 3 else k["free_mb"] / 1024 for a, k in zip(size, cards)]   # (another program there: as if it had ended)
    host = dict(q35=s.key == common.QWEN4, cards=len(cards), max_ctx=p["ctx"] or s.can["ctx"]["d"], ctx_fit=p["kv_place"] != "ram", gib=lambda want=0: (min(size), min(free)) if size and min(size) else None)
    own = p["seqs"]
    return max([own, *(v for v in range(own + 1, x.get("most", x["max"]) + 1) if not mp.common_seats(v, common.FAMILY[s.key], host))])


def q_slots(s):
    x, top = s.can["slots"], most_at_once(s)
    best = min(sizing.AT_ONCE, s.plan(max_seqs=None)["seqs"])
    o = {1: "only you, one chat", 4: "you, also with a coding agent", 8: "an agent with several helpers at once", 16: "several agents or people", 32: "many at once"}
    now = min(int(s.mine.get("max_seqs", best)), top)
    o = {**{k: v for k, v in o.items() if k <= top}, best: o.get(best, ""), now: o.get(now, "typed by you")}
    usual = s.tried(max_seqs=None)
    o = {k: sizing.and_so(v, sizing.for_seats(s.tried(max_seqs=k), usual) if k != best else "") for k, v in o.items()}
    one = "" if x.get("turns") else sizing.seats(s.key, usual)

    def typed(t):
        if not t.isdecimal():
            return None
        return (int(t), "") if 1 <= int(t) <= top else f"{s.m['name']} holds 1 to {top} at once here."
    return dict(title="How many conversations at once, at most?", numbers=True,
                about="More than that wait in a queue." + (" This model answers them in turns: one is on the cards, the others wait in RAM." if x.get("turns") else " Together they write more in total, but each one more slowly.") + (f" Each one takes {one}." if one else ""),
                options=[(k, str(k), o[k]) for k in sorted(o)], now=now, best=best, typed=(f"any number up to {top}", typed), take=lambda v: s.put("max_seqs", v, best))


def q_idle(s):
    if "idle_ram" not in s.can:
        return None
    own = s.mine.get("idle_ram")
    p = s.plan(idle_ram=None)
    auto = int(sizing.idle_gb(p))
    fit = lambda v: f"about {many(sizing.idle_talks(p, v), 'conversation')} of 100K tokens"
    o = [(None, f"{auto} GB", [sizing.and_so(fit(auto), sizing.prompts(p)), ("recommended for this computer", green)])] + ([(auto // 2, f"{auto // 2} GB", fit(auto // 2))] if auto >= 8 else []) + ([(0, "none", "a conversation that had to leave is read again from the start")] if auto else [])
    if own is not None and own not in [x[0] for x in o]:
        o.append((own, f"{own:g} GB", sizing.and_so(fit(own), "typed by you")))

    def typed(t):
        v = sizing.gigabytes(t)
        if v is None:
            return None
        if s.hw.get("ram_total_gb") and v > s.hw["ram_total_gb"] * GIB * 0.95:
            return f"This computer has {sold(s.hw['ram_total_gb'])} GB of RAM."
        got = s.plan(idle_ram=v / GB)
        got = sizing.idle_gb(got) if got["idle_ram_gb"] is not None else None
        return v / GB, f"Only about {got:.0f} GB are left for it here: the engine will take that." if got is not None and got < 0.9 * v / GB - 1 else ""
    return dict(title="How much RAM for conversations that are idle?", about=f"They leave the cards and come back without being read again, which saves long waits. One of 100K tokens takes {sizing.one_idle(p)}.", options=o, now=own, more=IDLE_MORE + f"  100,000 tokens x {p['token_bytes']['idle']:,.0f} bytes and the states of the model = {sizing.one_idle(p)}." if p["loads"] else IDLE_MORE,
                typed=("any amount in GB, e.g. 40GB", typed), show=lambda v: "as recommended" if v is None else f"{v:g} GB", take=lambda v: s.put("idle_ram", v))


def q_images(s):
    v = s.can.get("images")
    if not v:
        return None
    free, video, best = v.get("free"), "video" in s.can, v.get("d") == "on"
    on, off = s.tried(vision=1), s.tried(vision=0)
    own = s.entry().get("images")
    o = [(False, "no", "text only"), (True, "yes", sizing.and_so(sizing.for_image(on, off) if on["loads"] and off["loads"] else "", sizing.then(on, off), "no extra download" if free else f"its image files: {own['sizeGB']:.1f} GB to download" if own else ""))]
    return dict(title="Should the model see images" + (" and videos?" if video else "?"), about="You can then send screenshots and photos." + ("" if free else " Needs PyTorch: one more download of several GB, once."),
                options=o, now=s.images(), best=best, take=lambda x: s.put("vision", int(x), int(best)))


def q_vector(s):
    v = s.can.get("vectors")
    if not v or v.get("hidden"):
        return None
    o = [(None, "no", "the model as published")]
    if v.get("file"):
        o.append((v["file"], "fewer refusals", "the model declines less often. This removes a safety behaviour; you are responsible for the output" + v.get("file_note", "")))

    def typed(t):
        if not re.search(r"[./]", t):
            return None
        path = absolute(t)
        if os.path.isdir(path):
            return f"{t} is a folder. The path of the .gguf file itself is needed."
        if not path.endswith(".gguf"):
            return "A steering vector is a .gguf file."
        return (path, "") if os.path.isfile(path) else f"There is no such file: {path}"
    return dict(title="Use a steering vector?", about=f"A small file that shifts the model's behaviour while it writes; {sizing.vector()}. Most people do not need one.", options=o, now=s.mine.get("steer"), best=None,
                typed=("the path of your own .gguf file", typed), show=lambda x: x or "none", take=lambda x: s.put("steer", x))


LEVEL = {"off": "answers at once", "low": "short", "xhigh": "long", "max": "longest"}


def q_effort(s):
    t = s.can["thinking"]

    def take(v):
        s.mine.pop("think", None)
        s.put("reasoning_effort", v, t["d"])
        if v == "off":
            s.mine.pop("reasoning_effort")
            s.mine["think"] = 0
    return dict(title="How long should the model think before it answers?", about="More thinking gives better answers to hard questions and takes longer. An application can still ask for another level.",
                options=[(e, e, [LEVEL.get(e, ""), ("the model's own default", green) if e == t["d"] else ""]) for e in t["levels"]], now=s.effort(), take=take)


def q_lan(s):
    return dict(title="Who may use it?", about="There is no password. Open it only in a network you trust.",
                options=[(None, "this computer only", ""), ("0.0.0.0", "other computers in my network too", "for a laptop or phone")], now=s.mine.get("host"), best=None, take=lambda v: s.put("host", v))


def q_port(s):
    def typed(t):
        if not t.isdecimal():
            return None
        return (int(t), "") if 1023 < int(t) < 65536 else "A port is a number from 1024 to 65535."
    return dict(title="Which port?", about="The number in the address. Change it only if another program uses it.", options=[(8080, "8080", "")], now=int(s.mine.get("port", 8080)), best=8080,
                typed=("another number", typed), take=lambda v: s.put("port", v, 8080))


OWN = {"cards": (q_cards, q_desk), "kv_format": (q_bits,), "ctx": (q_ctx,), "pool": (q_place, q_pool), "split": (q_split,), "cpu": (q_threads,), "slots": (q_slots, q_idle), "images": (q_images,), "vectors": (q_vector,), "thinking": (q_effort, q_lan, q_port)}   # questions that calculate
QUESTIONS = [q for k, f in FEATURES.items() if k != "checkpoint" for q in (OWN.get(k) or ((generic(k),) if f.get("ask") else ()))]


# ------------------------------------------------------------------------------------------------ folders
def absolute(path):
    """a typed or pasted path; a relative one counts from where ./start.sh was called. A file manager and a terminal give 'a path', a\\ path and file:///a%20path: each means the same"""
    def full(p):
        return os.path.normpath(os.path.join(os.environ.get("QE_FROM") or os.getcwd(), os.path.expanduser(p)))
    path = path.strip()
    if os.path.exists(full(path)):                 # (a name that really has quotes or a backslash in it)
        return full(path)
    if len(path) > 2 and path[0] == path[-1] and path[0] in "'\"`":
        path = path[1:-1].strip()
    elif "\\" in path:
        path = re.sub(r"\\(.)", r"\1", path)
    link = re.match(r"file://(?:localhost)?(?=/)", path, re.I)
    return full(urllib.parse.unquote(path[link.end():]) if link else path)


def relative(path):
    """inside this folder without its beginning"""
    return os.path.relpath(path, ROOT) if os.path.abspath(path).startswith(ROOT + os.sep) else path


def drives():
    """[(free GB, folder)] of the drives where this user may write, the largest free space first"""
    out, seen = [], set()
    try:
        with open("/proc/mounts") as f:
            rows = [x.split() for x in f]
    except OSError:
        return []
    for dev, path, kind, *_ in rows:
        path = path.replace("\\040", " ")
        if kind in ("ext4", "xfs", "btrfs", "zfs", "f2fs", "ntfs3", "fuseblk") and dev not in seen and not path.startswith(("/boot", "/var", "/etc")) and os.access(path, os.W_OK):
            seen.add(dev)
            out.append(((hub.free_bytes(path) or 0) / GB, path))
    return sorted(out, reverse=True)


def places(e):
    """the folders where this model may be, the usual one first"""
    return [os.path.join(d, n) for d in dict.fromkeys([os.path.join(ROOT, "models"), os.path.expanduser("~/models"), *(os.path.join(p, "models") for _, p in drives())]) for n in hub.names(e)]


_asked = {}


def look(e, folder):
    """hub.state() of a folder, None when nothing is there. A copy that this setup did not make is judged by its files; only when these look incomplete the hub's list decides
    (the index of a complete model can name files that nobody needs). ours: made by this setup; use: somebody else's copy with weights in it, which may be used as it is"""
    try:
        if not os.path.isdir(folder) or not os.listdir(folder):
            return None
        st = hub.state(e, folder, online=False)
        if not st["complete"] and st["by"] == "files" and st["have_gb"] > 0:
            if folder not in _asked:
                _asked[folder] = hub.state(e, folder)
            st = _asked[folder] if _asked[folder]["by"] == "hub" else st
        return dict(st, use=st["by"] != "record" and st["have_gb"] > 0 and known(hub.model_path(e, folder)) is not None)
    except OSError:
        return None


def usual_folder(e):
    """(folder, state or None): where the model is already (complete, else begun), else models/ here, else models/ on the drive with the most room"""
    begun = None
    for d in places(e):
        st = look(e, d)
        if st:
            if st["complete"]:
                return d, st
            if begun is None and st["have_gb"] > 0:
                begun = d, st
    here = os.path.join(ROOT, "models", e["folder"])
    if begun or (hub.free_bytes(here) or 0) / GB > e["sizeGB"] + 2:
        return begun or (here, None)
    best = drives()[:1]
    return (os.path.join(best[0][1], "models", e["folder"]) if best and best[0][0] > e["sizeGB"] + 2 else here), None
