"""From what was chosen (choices.Setup) to the start: the command line in the common option names, only what differs from what the engine does by itself; the entry
for llama-swap; QE_SETUP_NOTE, from which the file of the last start knows who chose what and why (server/core/start_file.py)."""
import json
import os
import shlex
import sys
import types

from . import choices, hub, sizing
from .choices import GB, GIB, K, M, ROOT, common

NAMED = {131072: "131K", 262144: "262K", 524288: "524K"}   # (the server knows these by their round names)
ORDER = ("port", "cards", "free_vram", "max_ctx", "kv_place", "kv_pool", "kv_bits", "max_seqs", "idle_ram", "free_ram", "split", "links", "cpu_threads", "drafts", "weights", "sparse_prompts", "disk_cache", "vision", "steer", "think", "reasoning_effort", "thinking_budget", "host")


def size(n):
    """1M, 2.5M, 800K, else the plain number"""
    t = f"{n / M:.3f}".rstrip("0").rstrip(".")
    return NAMED.get(n) or (t + "M" if n >= M and round(float(t) * M) == n else f"{n // K}K" if n % K == 0 else str(n))


def word(name, v):
    """a value of the setup as the server's option takes it"""
    if name in ("max_ctx", "kv_pool") and isinstance(v, int):
        return size(v)
    if name == "idle_ram":
        return f"{round(float(v), 1):g}"
    if name == "free_ram":
        return f"{float(v):g}"
    if name == "steer" or name == "drafts" and v not in common.DRAFTS:
        return choices.relative(v)
    return str(v)


def value(name, text):
    """word() backwards: the value of an option of the server, or a ValueError that says what is wrong with it"""
    def one_of(*names):
        if text not in names:
            raise ValueError(f"'{text}': allowed are {', '.join(names)}")
        return text
    try:
        if name == "max_ctx":
            return common.tokens(text)
        if name == "kv_pool":
            p = common.Pool(text)
            return p.tokens or f"{p.bytes / GB:g}GB"
        if name == "idle_ram":
            return round(common.gb(text) * GIB / GB, 3)
        if name == "drafts":
            v = common.drafts(text)
            if v in common.DRAFTS:
                return v
            path = next((p for p in (choices.absolute(v), os.path.join(ROOT, v)) if os.path.exists(p)), "")
            if not path:
                raise ValueError(f"there is no folder {v}. It takes {', '.join(common.DRAFTS)}, or the folder of a draft model")
            return choices.relative(path)
        if name == "free_vram":
            return ",".join(f"{x:g}" for x in common.gb_list(text))
        if name in common.CHOICES:
            v = common._one_of(common.CHOICES[name])(text)
            return v if name == "sparse_prompts" else str(v)
        if name in ("vision", "think"):
            return int(one_of("0", "1"))
        if name == "port":
            if not text.isdecimal() or not 0 < int(text) < 65536:
                raise ValueError(f"'{text}' is not a port, for example 8080")
            return int(text)
        if name == "steer":
            if text.lower() in ("off", "none", "0"):
                return None
            path = next((p for p in (choices.absolute(text), os.path.join(ROOT, text)) if os.path.isfile(p)), "")
            if not path and text not in [m["can"].get("vectors", {}).get("file") for m in choices.MODELS.values()]:
                raise ValueError(f"there is no file {text}. It takes a vector (.gguf), or off")
            return choices.relative(path or text)
        return common.TYPES[name](text) if name in common.TYPES else text
    except common.argparse.ArgumentTypeError as ex:
        raise ValueError(str(ex)) from None


def by_itself(s):
    """{option: value} of what the engine does without being told"""
    can, free = s.can, {"max_seqs", "kv_place"}
    p = sizing.plan(s.key, s.hw, {k: v for k, v in s.choice().items() if k not in free})
    ids, usual = [str(c["index"]) for c in s.hw["cards"]], can["cards"].get("usual")
    return {"cards": ",".join(ids) if usual in (None, len(ids)) else None, "max_ctx": can["ctx"]["d"], "kv_place": p["kv_place"], "max_seqs": p["seqs"], "kv_bits": sizing.forms(s.key)[0][1],
            "split": "auto", "links": "auto", "drafts": "auto", "weights": "fast", "sparse_prompts": 0, "vision": int(can.get("images", {}).get("d") == "on"), "think": 1, "reasoning_effort": can["thinking"]["d"], "port": 8080, "host": "127.0.0.1", "idle_ram": None}


def options(s):
    """[(option, its value as text)] that the command needs"""
    c, usual = s.choice(), by_itself(s)
    return [(k, word(k, c[k])) for k in ORDER if k in c and (usual.get(k) is None or word(k, c[k]) != word(k, usual[k]))]


def model_folder(s):
    return choices.relative(hub.model_path(s.entry(), s.folder))


def words(s):
    """the arguments of server/run.sh"""
    return ["--model", model_folder(s), *(x for k, v in options(s) for x in (common.flag(k), v))]


def fold(args, indent, more, end, width):
    """a command broken at the width, an option stays with its value. more: the further indent of the lines after the first; end: what stands at the end of a line"""
    parts, i = [], 0
    while i < len(args):
        n = 2 if args[i].startswith("--") and i + 1 < len(args) else 1
        parts.append(" ".join(x if x == "${PORT}" else shlex.quote(x) for x in args[i:i + n]))
        i += n
    out = [" " * indent + parts[0]]
    for x in parts[1:]:
        if len(out[-1]) + 1 + len(x) + len(end) > width:
            out[-1] += end
            out.append(" " * (indent + more) + x)
        else:
            out[-1] += " " + x
    return "\n".join(out)


def text(s):
    """the command in one line"""
    return " ".join(["server/run.sh", *map(shlex.quote, words(s))])


def ignored(s):
    """[(option, why)] of the user's options that this model cannot follow, by the server's own table; they are left out"""
    c, out = s.choice(), []
    n = len(s.cards(c))
    place = s.plan()["kv_place"]
    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, range(n))), **({"FLASH_KV": "ram", "M5_KV": "ram"} if place == "ram" else {"M5_KV": "split"})}
    for k in [k for k in s.mine if k in common.WAYS]:
        way = common.WAYS[k][s.key]
        ctx = common.Ctx(s.key, dict(env), types.SimpleNamespace(devices=env["CUDA_VISIBLE_DEVICES"], engine_args="", lsa=None, kv_pool=s.mine.get("kv_pool"), model=""))
        ctx.n = n
        if k == "split" and common.shares(str(s.mine[k])) or k == "steer" and not isinstance(way, common.No):
            continue
        v = word(k, s.mine[k])
        v = common.TYPES[k](v) if k in common.TYPES else common._one_of(common.CHOICES[k])(v) if k in common.CHOICES else v
        r = way if isinstance(way, common.No) else way.to(v, ctx)
        if isinstance(r, common.No):
            out.append((k, str(r)))
    for k, feature in (("vision", "images"), ("disk_cache", "disk_cache"), ("thinking_budget", "budget")):
        if k in s.mine and feature not in s.can and str(s.mine[k]) not in ("0", ""):
            out.append((k, f"{s.m['name']} does not have it"))
    if str(s.mine.get("think", 1)) == "0" and "think_off" not in s.can:
        out.append(("think", f"thinking cannot be turned off; its lowest level is --reasoning-effort {s.can['thinking']['levels'][0]}"))
    return out


# ------------------------------------------------------------------------------------------------ for the server and for llama-swap
def note(s):
    """QE_SETUP_NOTE"""
    out, given, why = {}, dict(options(s)), s.why()
    for k, v in given.items():
        if k in common.TYPES:
            v = common.show(common.TYPES[k](v))
        elif k == "max_ctx":
            v = str(common.tokens(v))
        out[k] = {"by": "user" if k in s.mine or k == "free_vram" and "desk" in s.mine else "wizard", **({} if k in ("steer", "disk_cache") or k == "drafts" and v not in common.DRAFTS else {"value": v}), "why": why.get(k, "") if k not in s.mine else ""}
    for k, w in why.items():
        out.setdefault(k, {"why": w})
    return out


def environment(s):
    env = dict(os.environ, QE_SETUP_NOTE=json.dumps(note(s)))
    if os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(ROOT, ".venv")):
        env["PYTHON"] = os.path.join(ROOT, ".venv", "bin", "python")   # (else server/run.sh would take the Python of an active conda)
    return env


def served(s):
    """the model's name in the API"""
    import model_profile as mp
    family = common.FAMILY[s.key]
    name = {**mp.FAMILIES[family], **(mp.Q35_DEFAULTS if s.key == common.QWEN4 else {})}["served_name"]
    if s.folder and os.path.isdir(hub.model_path(s.entry(), s.folder)):
        try:
            name = mp.Profile(hub.model_path(s.entry(), s.folder)).defaults["served_name"]   # (a version can have a name of its own)
        except (Exception, SystemExit):
            pass
    return name


def swap_entry(s):
    """What goes into the config.yaml of llama-swap for these settings: full paths, the port comes from llama-swap, which also is the one that opens the network"""
    args = [x for k, v in options(s) if k not in ("port", "host") for x in (common.flag(k), os.path.join(ROOT, v) if k == "steer" or k == "drafts" and v not in common.DRAFTS else v)]
    cmd = fold([os.path.join(ROOT, "server/run.sh"), "--port", "${PORT}", "--model", os.path.join(ROOT, model_folder(s)), *args], 6, 0, "", 75)
    return f"""healthCheckTimeout: 900   # once, at the top: large models load slowly
models:
  {served(s)}:
    cmd: >-
{cmd}
    checkEndpoint: /health"""
