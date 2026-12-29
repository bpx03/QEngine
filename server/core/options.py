"""The common options: one name on every model (--cards, --free-vram, --kv-pool, ...), and what each becomes for the loaded one.

WAYS is the one table: option -> model -> Way (the engine's own name and how the value is written there) or No (why the
model cannot follow). args.py resolve_model_args calls apply() as soon as the model is known, before anything reads the
values; the engines keep reading their own names. The names of the models are those of tools/setup/capabilities.json
(tests/test_capabilities.py compares both with the engines' code).

Rules: the common option wins over an older name for the same thing, and one line says so; an option that the model cannot
follow gives one line and never stops a start; a value that no model knows is refused with the allowed ones. --max-seqs and
--idle-ram (on some models --kv-bits and --links) go through the common environment names (model_profile.COMMON), so that the
limits of model_profile.common_fit hold for them too.

A new option has to earn its place in --help: people want it, and two models or more have it. What only tunes, measures or
tests one engine stays an environment variable (tests/test_public_names.py: none of those is new on the public model pages).
"""
import argparse
import os
import re

from model_profile import COMMON, DSV4, GL, GLM, GPTOSS, INK, KV_FORMS, M5, MODEL_NAMES, Q27, QFN, SEATS_MAX, kv_bits_known

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QWEN4, FLASH = "qwen4", "flash"
KEYS = {Q27: "qwen27", QFN: FLASH, DSV4: "deepseek", GLM: "glm", GPTOSS: "gpt-oss", INK: "inkling", M5: "mistral5", GL: "glimmer"}
FAMILY = {**{k: f for f, k in KEYS.items()}, QWEN4: QFN}
NAMES = {**{k: MODEL_NAMES[f] for f, k in KEYS.items()}, QWEN4: "Qwen4-35B-A3B"}


def key_of(prof):
    """The model's name in capabilities.json"""
    return QWEN4 if getattr(prof, "q35", False) else KEYS[prof.family]


# ---------------------------------------------------------------- values
_NUM = r"(\d+(?:\.\d+|,\d{1,2})?)"
KNOWN = {"131K": 131072, "262K": 262144, "524K": 524288}   # (these are known by the rounded number)
UNITS = {"": 1e9, "G": 1e9, "GB": 1e9, "GIB": 1 << 30, "M": 1e6, "MB": 1e6, "MIB": 1 << 20}


def _bad(what):
    raise argparse.ArgumentTypeError(what)


def _num(s):
    return float(s.replace(",", "."))


def tokens(v):
    """262144, 256K, 2.5M; K = 1024 and M = 1024 x 1024 tokens"""
    m = re.fullmatch(rf"\s*{_NUM}\s*([kKmM]?)\s*", v)
    if not m or (not m[2] and not m[1].isdigit()):
        _bad(f"'{v}' is not a number of tokens, for example 262144, 800K or 2.5M")
    if m[2] and m[1] + m[2].upper() in KNOWN:
        return KNOWN[m[1] + m[2].upper()]
    return int(_num(m[1]) * {"": 1, "k": 1024, "m": 1024 * 1024}[m[2].lower()])


class Pool:
    """--kv-pool: a number of tokens, or bytes of memory"""

    def __init__(self, v):
        self.text = v.strip()
        m = re.fullmatch(rf"{_NUM}\s*(GiB|GB|G|MiB|MB)", self.text, re.I)
        self.bytes = _num(m[1]) * UNITS[m[2].upper()] if m else 0
        try:
            self.tokens = 0 if m else tokens(v)
        except argparse.ArgumentTypeError:
            _bad(f"'{v}' is neither a number of tokens (800K, 2.5M) nor an amount of memory (20GB)")
        if self.bytes <= 0 and self.tokens < 1024:
            _bad(f"'{v}' is too small: at least 1K tokens, for example 800K, 2.5M or 20GB")

    def __str__(self):
        return self.text


def gb_list(v):
    """--free-vram: GB (1e9 bytes) for every card, or one value a card"""
    out = []
    for x in v.split(","):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(GiB|GB|G|MiB|MB)?\s*", x, re.I)
        if not m:
            _bad(f"'{v}' is not an amount of GB: one number for every card (1.5), or one a card in the order of --cards (0.5,2,0.5)")
        out.append(float(m[1]) * UNITS[(m[2] or "").upper()] / 1e9)
    return out


def gb(v):
    m = re.fullmatch(rf"\s*{_NUM}\s*(GiB|GB|G)?\s*", v, re.I)
    if not m:
        _bad(f"'{v}' is not an amount of GB, for example 50 (0: off)")
    return _num(m[1]) * UNITS[(m[2] or "").upper()] / (1 << 30)   # typed in GB (1e9 bytes) as every amount; what the engines read counts GiB


def ram_gb(v):
    """--free-ram: GB (1e9 bytes)"""
    m = re.fullmatch(rf"\s*{_NUM}\s*(GiB|GB|G)?\s*", v, re.I)
    if not m:
        _bad(f"'{v}' is not an amount of GB, for example 32")
    return _num(m[1]) * UNITS[(m[2] or "").upper()] / 1e9


def card_list(v):
    ids = [x.strip() for x in v.split(",")]
    if not all(re.fullmatch(r"\d+", x) for x in ids):
        _bad(f"'{v}' is not a list of cards: the numbers that nvidia-smi shows, for example 0 or 0,2")
    if len(set(ids)) < len(ids):
        _bad(f"'{v}' names a card twice")
    return ",".join(str(int(x)) for x in ids)


def count(v):
    if not re.fullmatch(r"\s*[1-9]\d*\s*", v):
        _bad(f"'{v}' is not a number of conversations from 1 on")
    return int(v)


def threads(v):
    if not re.fullmatch(r"\s*[1-9]\d*\s*", v):
        _bad(f"'{v}' is not a number of threads from 1 on, for example 16")
    return int(v)


DRAFTS = ("auto", "off", "mtp", "dflash")


def drafts(v):
    """auto, off, mtp, dflash, or where the draft model lies"""
    s = v.strip()
    if s.lower() in DRAFTS:
        return s.lower()
    if "/" in s or os.sep in s or os.path.exists(os.path.expanduser(s)):
        return s
    _bad(f"'{v}': allowed are {', '.join(DRAFTS)}, or the folder of a draft model")


SPLITS = ("tp", "pp", "2+1", "copies", "auto")


def split(v):
    """tp, pp, 2+1, copies, auto; a list of numbers is the older meaning, the share of every card (--split 176,160,176)"""
    s = v.strip().lower()
    if s in SPLITS or shares(s) or re.fullmatch(r"[1-9](\+[1-9])+", s):
        return s
    _bad(f"'{v}': allowed are {', '.join(SPLITS)} (or, as before, the share of every card: 176,160,176)")


def shares(v):
    """--split in its older meaning"""
    return re.fullmatch(r"\s*(\d+(\.\d+)?(\s*,\s*\d+(\.\d+)?)*)?\s*", str(v or "")) is not None


def steer_file(v, model):
    """(QE_STEER's value, "" or what is wrong): a file from here, from QEngine's folder, from the model's or the name of one in vectors/"""
    path, scale = v, ""
    m = re.fullmatch(r"(.+):([+-]?\d+(?:\.\d+)?)", v)   # (the engine's form: FILE:SCALE)
    if m and not os.path.exists(v):
        path, scale = m[1], ":" + m[2]
    path = os.path.expanduser(path)
    for p in (path, os.path.join(ROOT, path), os.path.join(model or "", path), os.path.join(ROOT, "vectors", path + ".gguf")):
        if os.path.isfile(p):
            return os.path.abspath(p) + scale, ""
    return "", f"--steer {v}: there is no such file. It takes a vector (.gguf), or off"


# ---------------------------------------------------------------- what an option becomes
class No(str):
    """The model cannot follow; the text says why"""


SAME = object()   # the model does this anyway: nothing to set, nothing to say
KEEP = object()   # (in a dict of several names) this older name says something else: it stays as it is


class Way:
    """name: the engine's own name (an environment variable, or --flag of this server). to(value, ctx): what is set there: a
    value, None (unset: the engine chooses), a dict of several names, SAME, or No(why). old: every name that says the
    same thing and loses against the option (default: name)."""

    def __init__(self, name, to=None, old=()):
        self.name, self.to, self.old = name, to or (lambda v, c: v), (name, *old)


class Ctx:
    """What the conversions may ask about this start"""

    def __init__(self, key, env, args, card_gib=None):
        self.key, self.env, self.args = key, env, args
        self.given = getattr(args, "given", None) or {}
        self.worker = bool(getattr(args, "uds", ""))   # one of several copies: its router has said everything already
        self.bits, self.notes, self._gib = {}, [], card_gib
        devs = [x for x in (getattr(args, "devices", None) or "").split(",") if x.strip()]
        vis = [x for x in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if x.strip()]
        self.n = len(devs) or len(vis) or 3
        if key == "deepseek":
            self.n = int(env.get("DSV4_NC") or 3) if (env.get("DSV4_NC") or "3").isdigit() else 3
        elif key == "inkling" and (not devs or (env.get("QE_RUNSH_DEVICES") or "").strip() == "all"):   # (args.py inkling_devices)
            self.n = 1

    def card_gib(self):
        return self._gib() if self._gib else None

    def restarted(self):
        return bool((self.env.get("FLASH_PAR_FALLBACK") or "").strip())

    def kv_ram(self):
        """Are the conversations in RAM on this start?"""
        if self.key == "mistral5":
            return (self.env.get("M5_KV") or ("ram" if self.n <= 2 else "")).strip() == "ram"
        if self.key in (FLASH, QWEN4):
            return (self.env.get("FLASH_KV") or "").strip() == "ram"
        return False


# bytes of the rows of one token: on every card, and in RAM where conversations can lie there (tests/test_capabilities.py: as capabilities.json)
CARD_BYTES = {"qwen27": {8: {1: 34816, 2: 17408, 3: 11800}, 4: {1: 20480, 2: 10240, 3: 6827}, 16: {1: 69632, 2: 34816, 3: 34816}},
              "gpt-oss": {16: {3: 13824}, 12: {3: 8856}, 8: {3: 7128}}, "glimmer": {0: {1: 4256, 2: 2128, 3: 2128}}}
# (Glimmer: the long-range layers have 4 bits in every format. Inkling and Mistral 5 take an amount of memory as it is and count with the bytes of their own format)
# (Qwen3.8-27B with 16 bits on three cards: two K/V heads lie on two cards each, whole: engine_setup.inc QE_KV_SPLIT needs 8 or 4)
RAM_BYTES = {FLASH: {8: 13520, 4: 7488}, QWEN4: {8: 11440, 4: 6336}}   # (Flash-Next 13 layers, Qwen4 11: 1,040 or 576 bytes each)
RINGS = {8: 78, 16: 156, 4: 48}   # Glimmer: pages of the short-range layers of one conversation (kv_form.h KvSet::rings), beside them the drafter's 40, which the cards share


def _bits(c):
    """the format of this start, for a pool that is given as an amount of memory"""
    forms, own = KV_FORMS[FAMILY[c.key]], COMMON["QE_KV_BITS"][1][FAMILY[c.key]]
    if c.key == "qwen27" and (c.env.get("QE_KV_FP8") or "").strip() == "0":
        return 16
    for name in ("QE_KV_BITS",) if c.key == "qwen27" else (own, "QE_KV_BITS"):
        v = (c.env.get(name) or "").strip()
        for bits, x in forms.items():
            if v and v == str(x if name == own else bits):
                return bits
    return 16 if c.key == "gpt-oss" else 8


def _per(table, c):
    t = table[c.key]
    t = t.get(_bits(c)) or next(iter(t.values()))
    return t if not isinstance(t, dict) else t.get(c.n) or next(iter(t.values())) * next(iter(t)) / c.n


def _pool_tokens(table):
    return lambda v, c: v.tokens or int(v.bytes / _per(table, c)) // 1024 * 1024


def _pool_flash(v, c):
    if not c.kv_ram():
        return No("on the cards the pool has the size that --max-ctx needs. With --kv-place ram it can be chosen")
    return _pool_tokens(RAM_BYTES)(v, c)


def _pool_mistral(v, c):
    if not c.kv_ram():
        return No("on the cards the pool takes all that is free. With --kv-place ram it can be chosen")
    return v.tokens or f"{v.bytes / (1 << 30):.4f}G"   # (the engine counts a size in GiB)


def _pool_glimmer(v, c):
    if v.bytes:
        return f"{v.bytes / 1e9:g}"
    rings = (RINGS[_bits(c)] + 40) // 2 if c.n == 1 else RINGS[_bits(c)] + 40 // 2   # (one card: both K/V heads share its pages)
    return f"{(v.tokens + rings * 512) * _per(CARD_BYTES, c) / 1e9:.3f}"


def _each(v, c):
    """one value a card; the last is repeated"""
    return (v + v[-1:] * c.n)[:max(c.n, 1)]


def _free_gb(v, c):
    return ",".join(f"{x:g}" for x in _each(v, c))


def _free_mib(v, c):
    return ",".join(str(round(x * 1e9 / (1 << 20))) for x in _each(v, c))


def _one(v, c):
    if len(set(_each(v, c))) > 1:
        c.notes.append(f"--free-vram: {NAMES[c.key]} knows one amount for all cards, {max(_each(v, c)):g} GB is used")
    return max(_each(v, c))


def _free_gptoss(v, c):   # (beside the 384 MiB that the engine keeps anyway)
    if getattr(c.args, "kv_pool", None) or (c.env.get("GPTOSS_POOL_ROWS") or "").strip():
        return No("the pool of all conversations was given a size (--kv-pool)")
    return max(0, round(_one(v, c) * 1e9 / (1 << 20)) - 384)


def _free_glm(v, c):
    return round(_one(v, c) * 1e9 / (1 << 20))


def _free_deepseek(v, c):   # (more on a card that other programs use: the engine finds it by itself)
    x = _each(v, c)
    return {"--engine-args": f"{_without(c.args.engine_args, '--reserve-gb')} --reserve-gb {min(x):g}".strip(),
            "DSV4_DISPLAY_RESERVE_GB": f"{max(x) - min(x):g}" if max(x) > min(x) else None}


def _without(words, flag):
    return re.sub(rf"(^|\s){flag}\s+\S+", "", words or "").strip()


def _choice(names, why):
    """a fixed set of values: {value: what is set}; the others are No"""
    return lambda v, c: names[v] if v in names else No(why)


def _pool_inkling(v, c):
    return v.tokens or f"{v.bytes / (1 << 30):.4f}G"   # (as Mistral 5: the engine divides by the bytes of its own format)


def _bits_qwen27(v, c):
    if v not in KV_FORMS[Q27]:
        return No(f"it knows {kv_bits_known(Q27)}")
    return {"QE_KV_BITS": None if v == 16 else v, "QE_KV_FP8": 0 if v == 16 else None}


def _place_flash(v, c):
    if v == "ram" and c.n > 4:
        return No(f"{c.n} cards work one after the other, which keeps conversations on the cards")
    if v == "ram" and c.n == 4 and not c.restarted():   # (the engine's own choice there can be pp, which ends the start with conversations in RAM)
        was = (c.env.get("FLASH_PAR") or "").strip()
        if was not in ("", "auto", "tp"):
            c.notes.append(f"--kv-place ram: the 4 cards work side by side (tp), not FLASH_PAR={was}")
        return {"FLASH_KV": v, "FLASH_PAR": "tp"}
    return v


def _place_mistral(v, c):
    if v == "vram":
        return "split"
    # two cards: the engine's own choice is RAM, and only then does it give the freed card memory to the experts (capi.cpp
    # rows_to_host); M5_KV=ram keeps 4 GB a card free. Cards that hold the whole model would stay with the cards: they are told
    gib = c.card_gib() if c.n == 2 else None
    return None if c.n == 2 and not (gib and gib[0] >= 40) else "ram"


def _split_none(what, *same):
    return lambda v, c: SAME if v in ("auto", *same) else No(what)


def _split_flash(v, c):
    if c.restarted():   # (the engine started this process again in the way that works: capi_load.inc; --split must not undo it)
        return {"--replicas": "0"}
    if v == "auto":
        return {"FLASH_PAR": "tp" if c.n == 4 and c.kv_ram() else None, "--replicas": ""}
    if v not in ("tp", "pp"):   # copies, 2+1
        if c.key != QWEN4:
            return No("it does not fit one card, so there are no separate copies")
        need = c.n if v == "copies" else sum(int(x) for x in v.split("+"))
        if c.n < 2 or need > c.n:
            return No(f"it needs {max(need, 2)} cards, this start has {c.n}")
        return {"FLASH_PAR": None, "--replicas": "auto" if v == "copies" else v}
    if v == "pp" and c.n < 2:
        return No("one card has nothing to share")
    if v == "pp" and c.kv_ram():
        return No("conversations in RAM (--kv-place ram) need cards that work side by side")
    if v == "tp" and c.n > 4:
        return No(f"at most 4 cards work side by side, this start has {c.n}")
    return {"FLASH_PAR": v, "--replicas": "0"}


def _seats(v, c):
    top = SEATS_MAX[FAMILY[c.key]]
    if c.key == "qwen27" and v > top:   # (the other models: model_profile.common_fit)
        c.notes.append(f"--max-seqs {v}: {NAMES[c.key]} has at most {top}, {top} is used")
        return top
    return v


def _lsa(v, c):
    given = str(getattr(c.args, "lsa", None) or c.env.get("QE_LSA") or "").strip()
    if v and given.lower() not in ("", "0", "off", "false", "no", "none"):
        return SAME   # (a map was named: that is what is asked for)
    return "auto" if v else "off"


def _built_in(v, c):
    return SAME if v else No("skipping the unimportant parts of long texts belongs to the model, it cannot be turned off")


def _no_sparse(v, c):
    return No("it always reads everything") if v else SAME


def _steer(v, c):
    if v.strip().lower() in ("off", "0", "none"):
        return None
    path, wrong = steer_file(v.strip(), getattr(c.args, "model", ""))
    if wrong:
        raise SystemExit("QEngine: " + wrong)
    return path


def _weights(names):
    return lambda v, c: names[v]


# ---- drafts. ways: {value: {name: what is set} or No}; the other names of the model stay unless they say the opposite
def _says_off(name, c):
    was = c.given.get(name[2:].replace("-", "_")) if name.startswith("--") else c.env.get(name)
    was = "" if was is None else str(was).strip().lower()
    if name in ("--no-dspark", "DSV4_LOOKUP"):   # (its copies are off anyway)
        return name == "--no-dspark" and was == "true"
    return was in ("0", "off", "no", "false", "none") or name == "GPTOSS_LOOKUP" and was == "1"


def _drafts(names, ways, place=None):
    def to(v, c):
        r = ways[v] if v in DRAFTS else place(v, c) if place else No("it has no draft model of its own")
        if isinstance(r, No):
            return r
        out = dict(r)
        for n in names:
            if n not in out:   # (a kind of drafts says nothing about the copies of earlier text, which come beside it)
                out[n] = None if v != "off" and _says_off(n, c) and (v == "auto" or not n.endswith("_LOOKUP")) else KEEP
        return SAME if all(x is KEEP for x in out.values()) else out
    return Way(names[0], to, names[1:])


def _draft_place(name, files, folder, also=None):
    """--drafts FOLDER: the draft model there. files: how its file can be called; folder: the engine wants the folder, not the file"""
    def place(v, c):
        if c.worker and (c.env.get(name) or "").strip():   # (its router found it, maybe from another folder)
            return {name: KEEP, **(also or {})}
        v = os.path.expanduser(v)
        for p in (v, os.path.join(ROOT, v), os.path.join(getattr(c.args, "model", "") or "", v)):
            for f in (p, *(os.path.join(p, x) for x in files)):
                if os.path.isfile(f):
                    return {name: os.path.abspath(os.path.dirname(f) if folder else f), **(also or {})}
        raise SystemExit(f"QEngine: --drafts {v}: there is no draft model ({' or '.join(files)}). It takes {', '.join(DRAFTS)}, or the folder of a draft model")
    return place


def _draft_place_deepseek(v, c):
    p = _draft_place("dir", ("dspark.bin",), True)(v, c)["dir"]
    if re.search(r"\s", p):
        return No("its engine cannot read a folder with a space in its name")
    return {"--no-dspark": False, "--engine-args": f"{_without(c.args.engine_args, '--dspark-dir')} --dspark-dir {p}".strip()}


_DSPARK = No("its drafts have one kind (DSpark): auto or off")
_MTP_ONLY = No("its drafts have one kind (mtp)")


# ---- the way between the cards
def _links(names, host, p2p=None):
    def to(v, c):
        if v != "auto" and c.n < 2:
            return SAME if c.worker else No("one card has nothing to exchange")
        out = {**dict.fromkeys(names), **{"host": host, "p2p": p2p or {}, "auto": {}}[v]}
        if v == "host" and c.key in (FLASH, QWEN4) and c.n == 4 and c.kv_ram() and (c.env.get("FLASH_PAR") or "").strip() != "tp":
            c.notes.append("--links host: with conversations in RAM the 4 cards work side by side (tp)")   # (the engine's own choice without P2P is pp, which ends the start then)
            out["FLASH_PAR"] = "tp"
        return out
    return Way(names[0], to, names[1:])


def _links_inkling(v, c):
    return No("two cards of it exchange directly or not at all" if c.n > 1 else "one card has nothing to exchange") if v == "host" else SAME


# ---- the processor, RAM
def processors():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):   # (Windows)
        return os.cpu_count() or 1


def _most_threads(v, c, most):
    if v > most:
        c.notes.append(f"--cpu-threads {v}: at most {most} here, {most} are used")
    return min(v, most)


def _threads_glm(v, c):   # (one for the thread that leads the step; the engine has room for 64)
    return _most_threads(v, c, max(1, min(64, processors() - 1)))


def _threads_deepseek(v, c):
    return {"--engine-args": f"{_without(c.args.engine_args, '--cpu-threads')} --cpu-threads {_most_threads(v, c, processors())}".strip()}


def _threads_mistral(v, c):   # (the engine itself keeps four processors for the other threads)
    return v if c.n == 1 else No("with two cards and more the cards compute every expert; the processor helps on one card")


LEAST_RAM = 2.0


def _free_ram(names, unit=1e9, least=LEAST_RAM, why="the system itself needs that much"):
    def to(v, c):
        if v < least:
            c.notes.append(f"--free-ram {v:g}: {least:g} GB is used, {why}")
        return dict.fromkeys(names, f"{max(v, least) * 1e9 / unit:.10g}")
    return Way(names[0], to, names[1:])


def _common(name, to=None):
    """an option that goes through a common environment name; the model's own names for it lose"""
    def way(key):
        own = COMMON[name][1].get(FAMILY[key], ())
        own = own[0] if isinstance(own, tuple) and own else own
        more = {"QE_MAX_SEQS": {"qwen27": ("QE_SLOTS",)}, "QE_KV_ARCHIVE_GB": {}, "QE_KV_BITS": {}}[name].get(key, ())
        return Way(name, to, ((own,) if own else ()) + more)
    return way


_max_seqs, _idle_ram = _common("QE_MAX_SEQS", _seats), _common("QE_KV_ARCHIVE_GB", lambda v, c: f"{v:.10g}")


def _kv_bits(key, more=""):
    """the formats of KV_FORMS"""
    fam = FAMILY[key]
    why = f"it knows {kv_bits_known(fam)}{more}"
    if fam == QFN:   # (through the common name)
        return _common("QE_KV_BITS", _choice({b: b for b in KV_FORMS[fam]}, why))(key)
    return Way(COMMON["QE_KV_BITS"][1][fam], _choice(KV_FORMS[fam], why), ("QE_KV_BITS",))


_VRAM = Way("", _choice({"vram": SAME}, "it reads the whole conversation for every word, which would be several times slower from RAM. Idle conversations wait in RAM anyway (--idle-ram)"))
_VRAM_YET = Way("", _choice({"vram": SAME}, "its conversations lie on the cards for now. Idle ones wait in RAM (--idle-ram)"))   # (sparse attention: it could be built)
_ONE_FORM = Way("", _choice({"fast": SAME}, "its weights have one form. Other versions of the model are separate downloads"))
_TP = Way("", _split_none("its cards always work side by side (tp)", "tp"))
_STEER = Way("QE_STEER", _steer)

WAYS = {
    "free_vram": {
        "qwen27": Way("QE_RESERVE_GB", _free_gb), "mistral5": Way("QE_RESERVE_GB", _free_gb), "glimmer": Way("GLIMMER_KEEP_GB", _free_gb),
        FLASH: Way("FLASH_EC_MARGIN_MB", _free_mib), QWEN4: Way("FLASH_EC_MARGIN_MB", _free_mib), "glm": Way("GLM_MARGIN_MB", _free_glm),
        "gpt-oss": Way("GPTOSS_POOL_RESERVE_MB", _free_gptoss), "deepseek": Way("DSV4_DISPLAY_RESERVE_GB", _free_deepseek, ("--engine-args --reserve-gb",)),
        "inkling": No("its engine takes what is free. A smaller --kv-pool leaves more")},
    "kv_bits": {
        "qwen27": Way("QE_KV_BITS", _bits_qwen27, ("QE_KV_FP8",)), "gpt-oss": _kv_bits("gpt-oss", " (12: keys, their values in 8)"), "deepseek": _kv_bits("deepseek", " (packed, the same values)"),
        "glimmer": _kv_bits("glimmer", ", for its short-range layers; the others have the 4 bits that it was trained with"), **{k: _kv_bits(k) for k in (FLASH, QWEN4, "inkling", "mistral5", "glm")}},
    "kv_place": {
        FLASH: Way("FLASH_KV", _place_flash), QWEN4: Way("FLASH_KV", _place_flash),
        "mistral5": Way("M5_KV", _place_mistral), **{k: _VRAM for k in ("qwen27", "glimmer", "gpt-oss", "inkling")}, "glm": _VRAM_YET, "deepseek": _VRAM_YET},
    "kv_pool": {
        "qwen27": Way("QE_POOL_TOKENS", _pool_tokens(CARD_BYTES), ("QE_SLOTS",)), "glimmer": Way("GLIMMER_POOL_GB", _pool_glimmer),
        FLASH: Way("FLASH_KV_RAM_TOKENS", _pool_flash), QWEN4: Way("FLASH_KV_RAM_TOKENS", _pool_flash),
        "mistral5": Way("M5_KV_RAM_TOKENS", _pool_mistral), "gpt-oss": Way("GPTOSS_POOL_ROWS", _pool_tokens(CARD_BYTES)), "inkling": Way("INK_POOL", _pool_inkling),
        "glm": No("conversations borrow what they need from the experts' memory, up to --max-ctx"),
        "deepseek": No("conversations borrow what they need from the experts' memory, up to --max-ctx")},
    "max_seqs": {k: _max_seqs(k) for k in NAMES},
    "idle_ram": {k: _idle_ram(k) for k in NAMES},
    "split": {
        QWEN4: Way("FLASH_PAR", _split_flash, ("QE_REPLICAS", "--replicas")), FLASH: Way("FLASH_PAR", _split_flash, ("QE_REPLICAS", "--replicas")),
        "deepseek": Way("", _split_none("each of its cards has its own layers, and attention and output head are already shared by all", "pp")),
        **{k: _TP for k in ("qwen27", "glimmer", "mistral5", "gpt-oss", "inkling", "glm")}},
    "weights": {
        "mistral5": Way("M5_GDP", _weights({"original": "bf16", "fast": "int8"})),
        "inkling": Way("--dense-weights", _weights({"original": "g15", "fast": None}), ("INK_DENSE8",)),   # (fast: the engine's default, 8-bit where its file is there)
        **{k: _ONE_FORM for k in ("qwen27", FLASH, QWEN4, "glimmer", "gpt-oss", "glm", "deepseek")}},
    "sparse_prompts": {
        "qwen27": Way("--lsa", _lsa, ("QE_LSA",)), **{k: Way("", _built_in) for k in (FLASH, QWEN4, "mistral5", "glm", "deepseek")},
        **{k: Way("", _no_sparse) for k in ("glimmer", "gpt-oss", "inkling")}},
    "steer": {**{k: _STEER for k in NAMES if k != "gpt-oss"}, "gpt-oss": No("its engine has no steering vectors")},
    "drafts": {
        "qwen27": _drafts(("QE_DRAFTER", "QE_LOOKUP", "--mtp-k", "QE_DFLASH"), {"auto": {"QE_DRAFTER": None}, "mtp": {"QE_DRAFTER": "mtp"}, "dflash": {"QE_DRAFTER": "dflash2"},
                          "off": {"QE_DRAFTER": "mtp", "QE_LOOKUP": 0, "--mtp-k": 0}},
                          _draft_place("QE_DFLASH", ("model.safetensors",), False, {"QE_DRAFTER": None})),
        QWEN4: _drafts(("FLASH_DFLASH", "FLASH_LOOKUP", "--mtp-k", "FLASH_MTP_K", "FLASH_DFLASH_MODEL"), {"auto": {"FLASH_DFLASH": None}, "mtp": {"FLASH_DFLASH": 0}, "dflash": {"FLASH_DFLASH": 1},
                       "off": {"FLASH_DFLASH": 0, "FLASH_LOOKUP": 0, "--mtp-k": 0}}, _draft_place("FLASH_DFLASH_MODEL", ("model.safetensors",), False, {"FLASH_DFLASH": None})),
        FLASH: _drafts(("FLASH_LOOKUP", "--mtp-k", "FLASH_MTP_K"), {"auto": {}, "mtp": {}, "dflash": _MTP_ONLY, "off": {"FLASH_LOOKUP": 0, "--mtp-k": 0}}),
        "mistral5": _drafts(("M5_LOOKUP", "--mtp-k", "M5_MTP"), {"auto": {}, "mtp": {}, "dflash": _MTP_ONLY, "off": {"--mtp-k": 0}}),   # (args.py hands the number to the engine as M5_MTP; 0: the copies of earlier text are off, too)
        "glm": _drafts(("GLM_MTP", "--mtp-k"), {"auto": {}, "mtp": {}, "dflash": _MTP_ONLY, "off": {"GLM_MTP": None, "--mtp-k": 0}}),   # (--mtp-k 0 sets GLM_MTP=0: args.py)
        "glimmer": _drafts(("GLIMMER_DRAFTER", "--assistant"), {"auto": {}, "dflash": {}, "mtp": No("its drafts have one kind (dflash)"), "off": {"GLIMMER_DRAFTER": None, "--assistant": "off"}},
                           _draft_place("--assistant", ("model.safetensors",), True, {"GLIMMER_DRAFTER": None})),
        "gpt-oss": _drafts(("GPTOSS_LOOKUP",), {"auto": {}, "off": {"GPTOSS_LOOKUP": 0}, **dict.fromkeys(("mtp", "dflash"), No("it only copies earlier text: auto or off"))}),
        "inkling": _drafts(("INK_DRAFTER", "INK_DRAFTER_FILE"), {"auto": {}, "off": {"INK_DRAFTER": 0}, "mtp": _DSPARK, "dflash": _DSPARK},
                           _draft_place("INK_DRAFTER_FILE", ("mtp_qe.safetensors", "mtp.safetensors"), False)),
        "deepseek": _drafts(("--no-dspark", "DSV4_LOOKUP"), {"auto": {"--no-dspark": False}, "off": {"--no-dspark": True, "DSV4_LOOKUP": None}, "mtp": _DSPARK, "dflash": _DSPARK}, _draft_place_deepseek)},
    "links": {   # host: no peer access at all, the way of cards that have none (QE_P2P=0), so prompts and replies alike
        "qwen27": _links(("QE_COMM", "QE_DECODE_COMM", "QE_P2P"), {"QE_P2P": 0}, {"QE_COMM": "ce", "QE_DECODE_COMM": "p2p"}),   # (ce: from card to card by the copy engines, its own form; p2p would be an older one)
        "mistral5": _links(("QE_COMM", "QE_DECODE_COMM", "QE_P2P"), {"QE_P2P": 0}, {"QE_COMM": "p2p", "QE_DECODE_COMM": "p2p"}),
        **{k: _links(("QE_COMM", "FLASH_COMM", "QE_DECODE_COMM", "QE_P2P", "FLASH_PP_P2P"), {"QE_P2P": 0}, {"QE_COMM": "p2p", "QE_DECODE_COMM": "p2p"}) for k in (FLASH, QWEN4)},
        "glimmer": _links(("QE_P2P",), {"QE_P2P": 0}), "glm": _links(("QE_P2P", "GLM_P2P"), {"QE_P2P": 0}),   # (these four take P2P wherever all cards have it: p2p = auto)
        "gpt-oss": _links(("GPTOSS_COMM",), {"GPTOSS_COMM": "host"}),   # (GPTOSS_COMM=p2p would end the start without P2P)
        "deepseek": _links(("DSV4_NOP2P",), {"DSV4_NOP2P": 1}), "inkling": Way("", _links_inkling)},
    "cpu_threads": {
        "glm": Way("GLM_CPU_THREADS", _threads_glm, ("GLM_LANE_CPUS",)), "deepseek": Way("", _threads_deepseek, ("--engine-args --cpu-threads",)), "mistral5": Way("M5_LANE_WORKERS", _threads_mistral),
        **{k: No("the cards compute everything") for k in ("qwen27", FLASH, QWEN4, "glimmer", "gpt-oss", "inkling")}},
    "free_ram": {
        **{k: _free_ram(("QE_MEM_MARGIN_GB", "QE_HOST_RESERVE_GB")) for k in ("qwen27", FLASH, QWEN4)},
        "mistral5": _free_ram(("QE_HOST_RESERVE_GB",)),   # (QE_MEM_MARGIN_GB also counts against the experts in RAM, and could end the start: load.cuh pins.take)
        **{k: _free_ram(("QE_MEM_MARGIN_GB",)) for k in ("glimmer", "glm")}, **{k: _free_ram(("QE_KV_ARCHIVE_MARGIN_GB",), 1 << 30) for k in ("gpt-oss", "inkling")},
        "deepseek": _free_ram(("DSV4_ARCH_FLOOR_GIB",), 1 << 30, 12.9, "with less the experts would leave the RAM before the conversations")},
}
ORDER = ("weights", "kv_bits", "kv_place", "kv_pool", "free_vram", "split", "links", "cpu_threads", "drafts", "max_seqs", "idle_ram", "free_ram", "sparse_prompts", "steer")   # (a later one may ask what an earlier one set)
CARDS_MOST = {"mistral5": 4, "gpt-oss": 4, "glm": 4, "deepseek": 4}   # more would stop the start (GLM: are not used); the others say it themselves or have no limit
DEVICES_OLD = ("QE_DEVICES", "--devices", "DSV4_NC", "GLM_NGPU")


# ---------------------------------------------------------------- the command line
HELP = {
    "cards": ("LIST", "graphics cards to use, by the numbers that nvidia-smi shows, for example 0,2 (default: all; Inkling-2-Mini one). More cards: more room for conversations, less of the model in RAM"),
    "free_vram": ("GB", "card memory that stays free for the desktop and other programs, in GB: one number for every card, or one a card in the order of --cards (0.5,2,0.5). Conversations get that much less, or a part of the model moves to RAM"),
    "kv_bits": ("BITS", "how exactly conversations are stored: 16, 8 or 4 bits (gpt-oss also 12), as far as the model offers them. Fewer bits, more room: about 1.7 times with 4 instead of 8 on the Qwen models; a little less exact. Default: by the model"),
    "kv_pool": ("SIZE", "memory of all conversations together: tokens (800K, 2.5M) or an amount (20GB: of RAM with conversations in RAM, else of every card). In RAM it also takes a little of the cards for an index"),
    "kv_place": (None, "where conversations lie: on the cards (vram) or in RAM (ram: much longer ones, writing gets a little slower; 5 to 15 GB of RAM for 1M tokens instead of card memory)"),
    "max_seqs": ("N", "conversations at once, the others wait. One that runs takes up to 0.4 GB of a card beside its text"),
    "idle_ram": ("GB", "RAM for conversations that wait for their next message, so that they need not be read again (0: off). One of 100K tokens takes 0.3 to 4 GB, by model"),
    "split": ("WAY", "how the cards share the work: tp (side by side), pp (one after the other), 2+1 or copies (separate copies of a small model, each with all of its memory), auto (default)"),
    "links": (None, "how several cards exchange data: p2p (from card to card), host (through RAM), auto (default: what is there, and faster)"),
    "cpu_threads": ("N", "processor threads that compute experts in RAM (GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano on one card; default: by the model and the processor)"),
    "free_ram": ("GB", "RAM that stays free for other programs, in GB: conversations that wait make room first (default: 8 or more, by the size of the RAM)"),
    "drafts": ("KIND", "words guessed ahead and checked, which makes writing faster with the same text: auto (default), off, or where a model has both, mtp or dflash; also the folder of a draft model that lies elsewhere. A draft model takes up to 1.6 GB of one card"),
    "weights": (None, "original: the weights exactly as published; fast: the default, with some of them rounded a little. original takes up to 2 GB more of each card"),
    "sparse_prompts": (None, "1: very long prompts are read faster and a little less exactly (Qwen3.8-27B; other models do it by themselves or not at all)"),
    "steer": ("FILE", "steering vector (.gguf) that changes the model's behaviour; off: none. It takes a few MB"),
}
TYPES = {"cards": card_list, "free_vram": gb_list, "kv_pool": Pool, "max_seqs": count, "idle_ram": gb, "split": split, "drafts": drafts, "cpu_threads": threads, "free_ram": ram_gb}
CHOICES = {"kv_bits": (16, 12, 8, 4), "kv_place": ("vram", "ram"), "weights": ("original", "fast"), "sparse_prompts": (0, 1), "links": ("auto", "p2p", "host")}


def flag(dest):
    return "--" + dest.replace("_", "-")


def _one_of(values):
    def read(v):
        got = [x for x in values if str(x) == v.strip().lower()]
        return got[0] if got else _bad(f"'{v}': allowed are {', '.join(map(str, values))}")
    return read


def add(group, *dests):
    """The options to an argparse group"""
    for d in dests:
        meta, text = HELP[d]
        kw = dict(type=_one_of(CHOICES[d]), metavar="{" + ",".join(map(str, CHOICES[d])) + "}") if d in CHOICES else dict(type=TYPES.get(d, str), metavar=meta)
        group.add_argument(flag(d), default=None, help=text, **kw)


def show(v):
    return ",".join(f"{x:g}" for x in v) if isinstance(v, list) else f"{v:g}" if isinstance(v, float) else str(v)


# ---------------------------------------------------------------- the translation
def _old_values(names, given, env, args):
    """[(name, value)] of the older names that are set beside the option"""
    out = []
    for n in names:
        if n.startswith("--engine-args "):   # (a word of DeepSeek's engine)
            m = re.search(rf"(?:^|\s){n.split()[1]}\s+(\S+)", getattr(args, "engine_args", "") or "")
            if m:
                out.append((n, m[1]))
        elif n.startswith("--"):
            if n[2:].replace("-", "_") in given:
                out.append((n, given[n[2:].replace("-", "_")]))
        elif n and (env.get(n) or "").strip():
            out.append((n, env[n]))
    return out


def _beats(opt, v, old):
    n, was = old
    return f"[settings] {flag(opt)} {show(v)} is used, not {n}{'' if was is True else (' ' if n.startswith('--') else '=') + str(was)}: the common option wins over older names"


def _put(name, v, args, envs):
    if name.startswith("--"):
        setattr(args, name[2:].replace("-", "_"), v)
        return
    for e in envs:
        if v is None:
            e.pop(name, None)
        else:
            e[name] = str(v)


def cards(args, key, given, env, envs):
    """--cards: CUDA_VISIBLE_DEVICES and --devices, as QE_DEVICES gives them through server/run.sh. Lines for the log."""
    ids, lines = given["cards"].split(","), []
    if getattr(args, "uds", ""):   # (a worker of several copies: its router gave it its cards)
        return lines
    most = CARDS_MOST.get(key)
    if most and len(ids) > most:
        lines.append(f"[settings] --cards {given['cards']}: {NAMES[key]} runs on at most {most} cards, {','.join(ids[:most])} are used")
        ids = ids[:most]
    want = ",".join(ids)
    n = str(len(ids))
    for name, was in _old_values(DEVICES_OLD, given, env, args):
        if was not in (given["cards"], want, ",".join(str(i) for i in range(len(ids)))) and not (name == "DSV4_NC" and (key != "deepseek" or was.strip() == n)) and not (name == "GLM_NGPU" and key != "glm"):
            lines.append(_beats("cards", given["cards"], (name, was)))
    _put("CUDA_VISIBLE_DEVICES", want, args, envs)
    if not (env.get("CUDA_DEVICE_ORDER") or "").strip():   # (nvidia-smi's numbers; CUDA's own order puts the fastest card first)
        start = getattr(args, "env0", None)   # (for the workers of several copies)
        _put("CUDA_DEVICE_ORDER", "PCI_BUS_ID", args, envs + ((start,) if start is not None else ()))
    _put("QE_RUNSH_DEVICES", "qe", args, envs)
    _put("QE_DEVICES", None, args, envs)
    if key == "deepseek" and len(ids) >= 2:
        _put("DSV4_NC", n if n != "3" else None, args, envs)   # (3 is what it takes without it)
    if key == "glm":
        _put("GLM_NGPU", None, args, envs)
    args.devices = given["devices"] = ",".join(str(i) for i in range(len(ids)))
    return lines


def _worker_values(v, env):
    """--free-vram of a worker of several copies: the values of its cards, by the order that its router noted (QE_CARD_ORDER)"""
    order, mine = (env.get("QE_CARD_ORDER") or "").split(","), (env.get("CUDA_VISIBLE_DEVICES") or "").split(",")
    full = v + v[-1:] * len(order)
    return [full[order.index(x)] for x in mine] if len(v) > 1 and all(x in order for x in mine) else v


def apply(args, env, card_gib=None):
    """Translates the common options of the command line (args.given) for the loaded model: sets args and env. Fills
    args.common_env (the environment as started with the changes, for model_profile.common_settings), args.common_lines
    (for the log), args.common_set {option: {"names": what was set, "no": why not}} (for the file of the start)."""
    given = args.given
    key = key_of(args.profile)
    start = getattr(args, "env0", None)
    args.common_env = dict(env if start is None else start)
    envs = (env, args.common_env)
    lines, done, told = [], {}, []
    args.common_lines, args.common_set = lines, done
    if "cards" in given:
        lines += cards(args, key, given, env, envs)
        done["cards"] = {"names": {"CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES", "")}, "no": ""}
    c = Ctx(key, env, args, card_gib)
    if start is not None and not getattr(args, "uds", ""):
        vis = [x.strip() for x in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if x.strip()]
        devs = [x.strip() for x in (getattr(args, "devices", None) or "").split(",") if x.strip()] or [str(i) for i in range(len(vis))]
        order = [vis[int(d)] if d.isdigit() and int(d) < len(vis) else d for d in devs]
        if len(given.get("free_vram") or ()) > 1:
            start["QE_CARD_ORDER"] = ",".join(order)
    for opt in ORDER:
        if opt not in given or (opt == "split" and shares(given["split"])):
            continue
        v, way = given[opt], WAYS[opt][key]
        if opt == "steer" and getattr(args, "uds", "") and (env.get("QE_STEER") or "").strip():
            continue   # (a worker of several copies: its router found the file, maybe from another folder)
        if opt == "free_vram" and getattr(args, "uds", ""):
            v = _worker_values(v, env)
        r = way if isinstance(way, No) else way.to(v, c)
        if opt == "split":
            args.split = None   # (the shares of the cards: the model's own)
        if isinstance(r, No):
            lines.append(f"[settings] {flag(opt)} {show(v)} has no effect on {NAMES[key]}: {r}")
        done[opt] = {"names": {}, "no": str(r) if isinstance(r, No) else ""}
        if isinstance(r, No) or r is SAME:
            continue
        sets = r if isinstance(r, dict) else {way.name: r}
        old = [n for n in way.old if n and sets.get(n) is not KEEP]
        sets = {n: x for n, x in sets.items() if x is not KEEP}
        lines += [_beats(opt, v, o) for o in _old_values(old, given, env, args)]
        for n in old if not (opt == "split" and c.restarted()) else ():
            if n not in sets and not n.startswith("--"):
                _put(n, None, args, envs)
            given.pop(n[2:].replace("-", "_"), None) if n.startswith("--") and " " not in n else None
        if opt == "steer" and not (env.get("QE_STEER_DIR") or "").strip():
            _put("QE_STEER_DEFAULT", None, args, envs)   # (else the vector that is asked for would not be the default)
        for n, x in sets.items():
            _put(n, x, args, envs)
        done[opt]["names"] = {n: x for n, x in sets.items() if x is not None and x is not False}
        told += [f"{flag(opt)} {show(v)} -> {n}{' ' if n.startswith('--') else '='}{x}" for n, x in done[opt]["names"].items()
                 if n not in COMMON or key == "qwen27" or key not in (FLASH, QWEN4) and n == "QE_COMM"]
        if opt == "steer" and start is not None:
            _put("QE_STEER", env.get("QE_STEER"), args, (start,))
        if opt == "split" and start is not None:   # (the copies get the environment as started, and not --split)
            for n in ("FLASH_PAR", "QE_REPLICAS"):
                start.pop(n, None)
    lines += ["[settings] " + n for n in c.notes]
    if told:
        lines.insert(0, f"[settings] common options for {NAMES[key]}: " + ", ".join(told))
    return args


def by_option(line, given):
    """A line of common_settings about a common environment name, with the option that the user really typed"""
    for opt, name in (("max_seqs", "QE_MAX_SEQS"), ("idle_ram", "QE_KV_ARCHIVE_GB"), ("kv_bits", "QE_KV_BITS"), ("links", "QE_COMM")):
        if opt in given:
            if opt == "idle_ram":      # (typed in GB, handed on in GiB: the line shows what was typed)
                line = re.sub(rf"{name}=([\d.]+)", lambda m: f"{name}={round(float(m[1]) * (1 << 30) / 1e9, 3):g}GB", line, count=1)
            line = re.sub(rf"(?<!\w){name}\b", flag(opt), re.sub(rf"(?<!\w){name}=", flag(opt) + " ", line))
    return line
