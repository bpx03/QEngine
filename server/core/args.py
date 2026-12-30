"""Command line (parse_args), per-model defaults from the model profile (resolve_model_args) and the replica
layout of a Qwen4-35B-A3B start."""
import argparse
import glob
import json
import os
import re
import shlex
import sys
import time

from core import options
from core.runtime import ROOT
from core.scheduler import PARK_RESERVE, PARK_RESERVE_MULTI, PAUSE_WAIT
from features import loop_guard
from features import think_budget
from features.think_budget import BudgetMap
import formats
from model_profile import INK, MODEL_NAMES, Profile, common_settings, has_disk_cache, ignored_settings
from qe_env import env_float, env_int, env_str


BUILD_NAMES = {"qwen38-27b": "qwen3.8-27b", "qwen38-flash-next": "flash-next", "glm53-flash": "glm", "dsv4": "deepseek", "gptoss": "gpt-oss",
               "inkling": "inkling", "mistral5": "mistral5", "glimmer": "glimmer"}   # as build.sh calls them
INK_CTX_MAX = 1 << 20  # the Inkling engine's own cap (qe_create)


def model_ctx_limit(v):
    """[ink-ctx-cap] review L6: a config's context limit as a sane int (None: none / a "no limit" sentinel above the
    engine's cap counts as the cap, a non-number as none)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not v == v or v < 1024:
        return None
    return int(min(v, INK_CTX_MAX))


def _c_atoi(v):
    """C atoi: the leading integer of v (else 0), as the Inkling engine parses INK_DENSE8"""
    m = re.match(r"\s*[+-]?\d+", v or "")
    return int(m.group()) if m else 0


def ink_dense8_lines(model, env):
    """[ink-pf8] review L3 / review2 L2: the start-up line when INT8 dense weights are asked for explicitly (INK_DENSE8 != 0
    by the engine's atoi, or INK_DENSE8_RTN) but will not come from dense8.safetensors. Engine rules (src/models/inkling/load.inc):
    INK_DENSE8 set and atoi 0 = g15; INK_DENSE8_RTN (non-empty, not starting with 0) = RTN at load; a set INK_DENSE8_FILE
    that does not exist stops the start; else the file next to the checkpoint, RTN at load when it is missing."""
    e8 = env.get("INK_DENSE8")
    rtn = env.get("INK_DENSE8_RTN") or ""
    rtn_on = bool(rtn) and not rtn.startswith("0")
    if (e8 and not _c_atoi(e8)) or not ((e8 and _c_atoi(e8)) or rtn_on) or rtn_on:
        return []  # g15 / the engine's default (its own line) / RTN asked for by name
    f = env.get("INK_DENSE8_FILE")
    if f:
        return [] if os.path.exists(f) else [f"[settings] INK_DENSE8_FILE={f} does not exist: the Inkling engine will not start "
                                             "(unset it to use dense8.safetensors next to the checkpoint)"]
    d8f = os.path.join(model, "dense8.safetensors")
    if os.path.exists(d8f):
        return []
    return [f"[settings] INT8 dense weights asked for but {d8f} is missing: RTN INT8 at load (lower quality than GPTQ: "
            "set-2 KL 0.00589 vs 0.00539); put dense8.safetensors next to the checkpoint, or --dense-weights g15 for the "
            "original weights"]


def inkling_devices(given, env):
    """[ink-ctx-dev] Inkling's cards (indices within CUDA_VISIBLE_DEVICES) and start-up lines. given: --devices from the
    command line (None / "": not given); env: os.environ. One card unless asked: an explicit --devices, QE_DEVICES
    through server/run.sh (mapped to --devices), or QE_DEVICES on a direct start (the engine's old way, indices).
    run.sh's own every-visible-GPU list (QE_RUNSH_DEVICES=all) is not a request: tensor parallelism needs P2P and two
    cards are the measured best, so it is never implicit. Raises ValueError for a malformed or repeated list."""
    src = (env.get("QE_RUNSH_DEVICES") or "").strip()
    q = (env.get("QE_DEVICES") or "").strip()
    given = (given or "").strip() or None
    lines = []
    if given is not None and src != "all":
        dev = given
        if q and not src:  # a direct start: QE_DEVICES would have been the engine's own list
            lines.append(f"[settings] QE_DEVICES={q} is set but has no effect for Inkling-2-Mini (--devices {given} wins)")
    elif q and not src:
        dev = q
    else:
        dev = "0"
        if src == "all" and given and given != "0":
            lines.append(f"[ink] one card (index 0 of the visible GPUs); tensor parallel: QE_DEVICES=a,b server/run.sh or --devices 0,1")
    if not re.fullmatch(r"\d+(,\d+)*", dev.replace(" ", "")):
        raise ValueError(f"--devices / QE_DEVICES '{dev}': a comma list of GPU indices (0,1)")
    ids = [int(x) for x in dev.replace(" ", "").split(",")]
    if len(set(ids)) < len(ids) and (env.get("INK_VIRTUAL_TP") or "").strip() in ("", "0"):
        raise ValueError(f"--devices '{dev}' repeats a card (several ranks on one card are an engine test: INK_VIRTUAL_TP=1)")
    vis = [x for x in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if x.strip()]
    if vis and max(ids) >= len(vis):
        raise ValueError(f"--devices '{dev}': index {max(ids)} but only {len(vis)} visible GPU(s) (CUDA_VISIBLE_DEVICES={','.join(vis)})")
    return ",".join(map(str, ids)), lines


def model_folder(path):
    """--model as a full path without a slash at the end: other names are made from it (<model>-assistant)."""
    path = os.path.expanduser(path)
    full = os.path.abspath(path)
    if os.path.exists(path) and not (os.path.exists(full) and os.path.samefile(path, full)):   # link/../x: the text of the path leads elsewhere
        full = os.path.realpath(path)
    return full if os.path.exists(full) else path


def model_there(path):
    """Stops the start when the folder holds no model this server knows, and says what is near it."""
    full = os.path.abspath(model_folder(path))

    def known(d):
        c = os.path.join(d, "config.json")
        if os.path.isfile(c):
            try:
                with open(c) as f:
                    return "assistant" if "DFlash2DraftModel" in (json.load(f).get("architectures") or []) else "model"
            except (OSError, ValueError, AttributeError):
                return "model"   # (the profile says what is wrong with it)
        return "model" if os.path.isfile(os.path.join(d, "params.json")) or glob.glob(os.path.join(glob.escape(d), "*.gguf")) else ""

    def near(d):
        try:
            return [x for x in sorted(os.listdir(d)) if known(os.path.join(d, x)) == "model"][:12]
        except OSError:
            return []
    if not os.path.isdir(full):
        up = os.path.dirname(full)
        there = near(up)
        sys.exit(f"QEngine: model folder not found: {full}" + (f"\nModels in {up}: {', '.join(there)}" if there else "") +
                 "\nThe model pages have the download commands: https://github.com/bpx03/QEngine#supported-models")
    kind = known(full)
    if kind == "assistant":
        sys.exit(f"QEngine: {full} is a draft model (an assistant), which cannot run alone. --model takes the folder of the model itself")
    if not kind:
        there = near(full)
        sys.exit(f"QEngine: no model in {full}: there is no config.json, params.json or .gguf file" +
                 (f"\nModels in its subfolders: {', '.join(there)}" if there else "\nIs the download complete?"))


def engine_there(prof, lib):
    """Stops the start when the engine of this model is not built, with the command that builds it: no other engine can run the model."""
    if os.path.exists(lib):
        return
    if os.name == "nt":   # (the packaged profiles name their library; the engines of CMake have other names there)
        if prof.family in ("inkling", "mistral5", "glimmer", "gptoss"):
            sys.exit(f"QEngine: the engine of this model is missing: {os.path.normpath(lib)} (name it with --engine-lib or QE_LIB)")
        return
    name = "qwen4" if getattr(prof, "q35", False) else BUILD_NAMES[prof.family]
    sys.exit(f"QEngine: the engine of this model is not built: {os.path.normpath(lib)} is missing. Build it with: {os.path.normpath(os.path.join(ROOT, 'build.sh'))} {name}")


def one_library(lib):
    """Profiles written for 2.7.2 or older may name the Mistral library of one number of cards (build_mistral5_2/libqmistral5.so, qmistral5_2.dll). There is one for all now: it is taken where the named one is gone.
    One that is still on the disk is an old build: it runs as named, and the log says so."""
    now = re.sub(r"build_mistral5_[124](?=[/\\\\])", "build_mistral5", re.sub(r"qmistral5_[124](?=\.(?:dll|so)$)", "qmistral5", lib or ""))
    if not lib or now == lib or not os.path.exists(now):
        return lib
    if os.path.exists(lib):
        print(f"QEngine: WARNING {lib} is an older build, for one number of cards, and stays as it is with an update. The engine of this version is {now}: name that one in the profile, or none", flush=True)
        return lib
    print(f"QEngine: {lib} is not there: Mistral 5 Nano has one library for every number of cards now, {now} (change the profile)", flush=True)
    return now


def glimmer_assistant(args, env=os.environ):
    """Muse Glimmer: the folder of the assistant (--assistant, GLIMMER_DRAFTER, else <model>-assistant), told to the engine.
    A missing one that was asked for stops the start; without the usual one the model runs, slower, and the log says what to do."""
    asked = args.assistant or (env.get("GLIMMER_DRAFTER") or "").strip()
    if asked == "off":
        env["GLIMMER_DRAFTER"] = "off"
        return []
    path = model_folder(asked or args.model + "-assistant")
    if os.path.isfile(os.path.join(path, "model.safetensors")):
        env["GLIMMER_DRAFTER"] = path
        return []
    if asked:
        sys.exit(f"Muse Glimmer: no assistant model in {os.path.abspath(path)} (no model.safetensors there); it was named with {'--assistant' if args.assistant else 'GLIMMER_DRAFTER'}")
    env["GLIMMER_DRAFTER"] = "off"
    args.no_assistant = True
    return [f"[server] WARNING: the assistant model of Muse Glimmer is missing, so replies are much slower. It is a second download (1.75 GB), expected in {path}:",
            f"[server]   hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir {shlex.quote(path)}",
            "[server]   (in another folder: --drafts FOLDER; to run without it: --drafts off)"]


def resolve_model_args(args):
    """Fill the per-model defaults (None on the command line) from the model profile."""
    if args.model in ("glm", "glm53-flash"):  # the GLM engine's default checkpoint (model_profile.py default_dir)
        from model_profile import FAMILIES
        args.model = os.environ.get("QE_GLM_MODEL") or FAMILIES["glm53-flash"]["default_dir"]
        if not os.path.isdir(args.model):  # [glm-rel-host] a clear message instead of a load error
            sys.exit(f"GLM-5.3-Flash checkpoint not found at {args.model}. Download the QEngine quant "
                     f"({FAMILIES['glm53-flash']['hf_repo']}, e.g. `hf download {FAMILIES['glm53-flash']['hf_repo']} "
                     f"--local-dir <dir>`) and start with --model <dir> (or set QE_GLM_MODEL=<dir>).")
    args.model = model_folder(args.model)
    prof = args.profile = Profile(args.model)
    d = prof.defaults
    if isinstance(getattr(args, "given", None), dict):   # the common options -> what this model's engine reads (WAYS)
        options.apply(args, os.environ, lambda: common_host(args, os.environ)["gib"]())
    if prof.family == "dsv4":  # [shared-srv] the DSV4 server's own defaults (dsv4_app): context, chunk, library, stats
        if not getattr(args, "max_ctx_given", True):
            if d["max_ctx"] == "auto":  # [dsv4-rel8-ctxdef] 262144 with the lazy and the static reservation (user 11-19): the engine knows at load
                args.max_ctx, args.ctx_static = d["max_ctx_lazy"], d["max_ctx_static"]
            else:
                args.max_ctx = d["max_ctx"]
        if args.prefill_chunk is None:
            args.prefill_chunk = d["prefill_chunk"]
        if not args.engine_lib:
            args.engine_lib = os.environ.get("QE_DSV4_LIB")
            if not args.engine_lib:
                args.engine_lib = os.path.join(ROOT, d["lib"])
                engine_there(prof, args.engine_lib)
        if args.stats_file == STATS_DEFAULT:
            args.stats_file = d["stats_file"]
    args.ink_lines = []
    if d.get("max_ctx") in ("model", "cap"):  # [ink-ctx-cap] Inkling: the model's limit (capped at the KV pool); cap: only a larger --max-ctx is cut to it
        mx = model_ctx_limit(prof.max_position)
        if d["max_ctx"] == "model" and not getattr(args, "max_ctx_given", True):
            args.max_ctx = mx or args.max_ctx
            args.max_ctx_model = True  # (review L1: the start-up context line says nothing is "lowered")
        elif mx and args.max_ctx > mx:  # (review L2)
            args.ink_lines.append(f"[settings] --max-ctx {args.max_ctx} is above what {MODEL_NAMES[prof.family]} serves: "
                                  f"capped at its {mx:,} tokens (and the KV pool)")
            args.max_ctx = mx
    if getattr(args, "prefill_turns", "auto") == "auto":
        args.prefill_turns = d.get("prefill_turns", "time")
    if args.served_name is None:
        args.served_name = d["served_name"]
    if prof.is_mistral5:  # the engine takes the number at its start: with 0 it does not load the MTP layer
        if args.mtp_k is None:
            args.mtp_k = env_int("M5_MTP", None)
        if args.mtp_k is not None:
            args.mtp_k = min(max(args.mtp_k, 0), d["mtp_k"])
            os.environ["M5_MTP"] = str(args.mtp_k)
    if args.mtp_k is None:
        args.mtp_k = d["mtp_k"]
    if prof.is_glm and args.mtp_k <= 0:  # the engine gets the number with every request; told at its start, prompts leave out the MTP layer
        os.environ["GLM_MTP"] = "0"
    # [loop-guards-def] the loop guards' defaults come from the profile: on for the Qwen4 family only (user 2026-12-21: only
    # Qwen4 ever looped), off for every other model; a set --loop-guard-turns / QE_LOOP_GUARD_TURNS / QE_THINK_LOOP_GUARD wins
    if getattr(args, "loop_guard_turns", 0) is None:
        args.loop_guard_turns = d.get("loop_guard_turns", 0)
    tg = env_int("QE_THINK_LOOP_GUARD", None)
    think_budget.CYCLE_GUARD = bool(d.get("think_loop_guard", False)) if tg is None else tg != 0
    if prof.family == "inkling":  # [ink-ctx-dev] review H1 / M1 / M2 / L4 / L5
        try:
            args.devices, lines = inkling_devices(args.devices if "devices" in getattr(args, "given", {}) else None, os.environ)
        except ValueError as ex:
            sys.exit(f"Inkling-2-Mini: {ex}")
        args.ink_lines += lines
        # [ink-pf8] --dense-weights (any card count): the flag wins over INK_DENSE8
        dw = getattr(args, "dense_weights", None)
        if dw:
            os.environ["INK_DENSE8"] = "1" if dw == "int8" else "0"
        for ln in ink_dense8_lines(args.model, os.environ):
            args.ink_lines.append(ln)
    if args.devices is None:
        vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        args.devices = ",".join(str(i) for i in range(len(vis))) if vis else "0,1,2"
    if args.split is None:
        # the profile's split is per GPU (Flash-Next: 3 values); another GPU count uses the engine's default
        sp = d["split"] or ""
        args.split = sp if len([x for x in sp.split(",") if x]) in (0, len(args.devices.split(","))) else ""
    if args.prefill_chunk_idle is None:
        args.prefill_chunk_idle = d.get("prefill_chunk_idle", 0)
    args.prefill_chunk_auto = args.prefill_chunk is None
    own = d.get("by_cards", {}).get(len([x for x in args.devices.split(",") if x.strip()]), {})   # Glimmer: queue defaults for this number of cards
    if args.prefill_chunk is None:
        args.prefill_chunk = own.get("prefill_chunk", d.get("prefill_chunk", 2048))
    if getattr(args, "prefill_share_min", None) is None:   # (None: core/scheduler.py takes the profile's or the family's)
        args.prefill_share_min = own.get("prefill_share_min")
    for k in ("drop_empty_turns", "merge_system"):
        v = getattr(args, k)
        setattr(args, k, bool(d[k]) if v is None else bool(v))
    named = args.engine_lib or env_str("QE_LIB")
    if prof.family == "mistral5" and named and (now := one_library(named)) != named:
        args.engine_lib = now
    if not args.engine_lib and not env_str("QE_LIB"):
        cards = len([x for x in args.devices.split(",") if x.strip()])
        lo, hi = d.get("cards", (0, 99))
        if not lo <= cards <= hi:
            sys.exit(f"Mistral 5 Nano runs on {lo} to {hi} cards; --devices {args.devices} lists {cards} (QE_DEVICES, for example 0,1,2)")
        if prof.family == "mistral5" and cards == 1 and os.name == "nt":   # (it needs card memory that lies in host RAM, which not every Windows driver offers; #220: it ran with a library that was named by hand, and still does)
            sys.exit("Mistral 5 Nano on one card is not supported on Windows: only tried by hand there. Give it two cards or more (--devices 0,1; QE_DEVICES), or run it on Linux. "
                     f"To try it all the same, name the library: --engine-lib {os.path.normpath(os.path.join(ROOT, 'build', 'qmistral5.dll'))}")
        lib = os.path.join(ROOT, d["lib"])
        engine_there(prof, lib)
        args.engine_lib = lib if os.path.exists(lib) else os.path.join(ROOT, "build", "libqengine.so")
    if d.get("own_template"):  # GLM: the model's own template unless one was given explicitly
        own = os.path.join(args.model, "chat_template.jinja")
        if os.path.exists(own) and (args.template is None or os.path.basename(args.template) == "qwen38_syssafe.jinja"):
            args.template = own
    formats.select(d.get("tool_format", "qwen"))  # TOOL_FORMAT and its reply parser (formats/__init__.py)
    if args.vision is None:
        args.vision = int(d.get("vision_on", 0))
    if args.vision and not d["vision"]:  # (logged by the feature table: ignored_settings)
        args.vision = 0
    return args


def common_host(args, env):
    """[common-names] what model_profile.common_fit asks about this machine; the card and RAM sizes are read only when needed"""
    devs = [d.strip() for d in (args.devices or "").split(",") if d.strip()]

    def gib(want=0):
        from core import replica
        free, flat = None, 0
        while True:  # (a model switch: the previous server may still be giving its memory back, so while it grows, wait)
            g = card_gib(replica.gpu_info(fresh=free is not None)[0])
            if g is None or g[0] < want or g[1] >= want or flat >= 3:
                return g
            flat = 0 if free is not None and g[1] > free + 0.25 else flat + 1
            free = g[1]
            time.sleep(1)

    def card_gib(info):
        vis = [v.strip() for v in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if v.strip()]
        rows = [info.get(vis[int(d)] if d.isdigit() and int(d) < len(vis) else d) for d in devs]
        if not rows or not all(r and r.get("total") for r in rows):
            return None
        return min(r["total"] for r in rows) / 1024, min(r["total"] - r["used"] for r in rows) / 1024

    def ram_gib():
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
        except (AttributeError, ValueError, OSError):  # (Windows: unknown)
            return None

    ctx, cap = args.max_ctx, (env.get("GPTOSS_MAX_CTX") or "").strip()
    if args.profile.family == "gptoss" and cap.isdigit():
        ctx = min(ctx, int(cap))
    own = (env.get("INK_MAX_CTX") or "").strip()
    if args.profile.family == INK and own.isdigit() and int(own) > 0:
        ctx = min(ctx, int(own))
    share = (env.get("QE_REPLICA_SHARE") or "").strip()
    kv_ram = (env.get("FLASH_KV") or "").strip() == "ram"
    return dict(q35=bool(getattr(args.profile, "q35", False)), cards=len(set(devs)), max_ctx=ctx, gib=gib, ram_gib=ram_gib,
                windows=sys.platform == "win32", share=int(share) if share.isdigit() else 1,
                kv_ram=kv_ram, ctx_fit=not kv_ram and (env.get("FLASH_CTX_FIT") or "1").strip() != "0")


STATS_DEFAULT = "~/.cache/qengine/stats.json"


def dsv4_flags(ap):
    """[shared-srv] the DSV4 engine's flags (dsv4_app's, same names and defaults); other models ignore them"""
    g = ap.add_argument_group("DSV4 (DeepSeek-V4.1-Flash GGUF)")
    g.add_argument("--engine-args", default="", help="DSV4: extra engine flags (--dspark-dir, --profile, --cpu-threads ...)")
    g.add_argument("--cache-dir", default=None, help="DSV4: the engine's cache directory")
    g.add_argument("--no-dspark", action="store_true", help="DSV4 off-switch: plain decode without the DSpark drafter")
    g.add_argument("--archive-gib", type=float, default=32.0,
                   help="DSV4: host RAM for idle conversations (their KV state, LRU; it shrinks when MemAvailable runs low); "
                        "0 = off: a different conversation drops the held one")
    g.add_argument("--kv-pool-mib", type=int, default=0,
                   help="DSV4: VRAM per card for the compressed K/V of idle conversations beyond one --max-ctx sequence "
                        "(default 0: idle ones use what the active conversation does not)")
    g.add_argument("--tier-reset", action="store_true",
                   help="DSV4: greedy text independent of earlier unrelated requests: the expert tier back to its post-load "
                        "state after each request (in the background; -2..-10 %% tok/s); requests then one at a time")
    g.add_argument("--route-margin", type=float, default=None,
                   help="DSV4 opt-in, default off. APPROXIMATES the routing: a cold expert choice whose router score is within "
                        "this margin of a VRAM-resident expert is replaced by that expert (measured 11-17: NLL 1.623 -> 1.641 "
                        "at 0.05, +6..+11 %% speed at 256 tokens); <= 0 = off (also over DSV4_ROUTE_MARGIN)")
    g.add_argument("--drop-w", type=float, default=None,
                   help="DSV4: adaptive top-k at decode (lossy); default 0 = exact routing; also DSV4_DROP_W")
    g.add_argument("--slice-passes", type=int, default=16,
                   help="DSV4: decode passes of one request before the next one in service takes its turn")
    g.add_argument("--no-prefix-share", action="store_true",
                   help="DSV4 off-switch: no shared prompt-prefix entries (by default the system message of a second "
                        "prompt that shares it is kept once and reused by later prompts)")
    g.add_argument("--serial", action="store_true",
                   help="DSV4 off-switch: one request at a time to its end (also with --tier-reset or --archive-gib 0)")
    g.add_argument("--prefill-turns", choices=("auto", "time", "slices", "rounds"), default="auto",
                   help="prompt chunks beside decoding requests: slices = every decoder gets one --slice-passes slice "
                        "between two chunks (DSV4's default, as its old server); time = --prefill-share of the time; rounds = "
                        "the prompt is read first, all running replies together get --prompt-rounds steps between two chunks "
                        "([gl15-tg-prompt]: the replies end no later, the prompt's first token comes sooner); auto = "
                        "the model profile's (other models: time)")
    g.add_argument("--prompt-rounds", type=int, default=1,
                   help="--prefill-turns rounds: steps of the running replies between two prompt chunks (default 1)")
    g.add_argument("--max-active", type=int, default=8,
                   help="DSV4: requests in service at once (time-sliced; more wait in the queue)")


def given_flags(ap, argv=None):
    """{dest: value} of the flags given on the command line (argparse's own parse with every default suppressed, so
    abbreviations and --x=v count as argparse reads them)."""
    saved = [(a, a.default) for a in ap._actions]
    try:
        for a, _ in saved:
            a.default = argparse.SUPPRESS
        ns, _ = ap.parse_known_args(argv)
    except SystemExit:
        return {}
    finally:
        for a, d in saved:
            a.default = d
    return {k: v for k, v in vars(ns).items() if k != "help"}


class Help(argparse.HelpFormatter):
    """--help: the paragraphs of the last part stay apart"""

    def _fill_text(self, text, width, indent):
        return "\n\n".join(argparse.HelpFormatter._fill_text(self, x, width, indent) for x in text.split("\n\n"))


class Parser(argparse.ArgumentParser):
    said = ""   # the last refusal, for the file of the start (core/start_file.py)

    def error(self, message):
        Parser.said = message
        super().error(message)


DETAILS = """Details

--max-ctx: 262144, 256K or 1M (K = 1024 tokens). Default 262144; Inkling-2-Mini: the model's 1,048,576. Qwen4-35B-A3B: native up to 1M (no YaRN; 2 cards: above 786432
plain TP2 instead of D3). The Qwen3.8 models: above 262144 (up to 1M) turns on YaRN RoPE scaling, factor context / 262144 (27B: QE_YARN, Flash-Next: FLASH_YARN, and
needs --kv-place ram). Never above the memory of all conversations (--kv-pool): a smaller one lowers it and the server starts anyway (start-up line 'context: requested ..., KV
pool ..., served ...').

--reasoning-effort: for requests that send none: xhigh, high = xhigh, max = xhigh, medium, low, minimal = low, none = thinking off unless a request turns it on or names
an effort. A request's reasoning_effort, chat_template_kwargs.reasoning_effort or reasoning.effort wins, and a request's none turns thinking off (as
enable_thinking=false, also over its own enable_thinking=true); OpenRouter reasoning.enabled false / true is read last; other values render as medium. Env
QE_REASONING_EFFORT; default: unset = the template's own.

--thinking-budget: for requests that send none (0 = off): at the budget the server closes the thinking with a short wrap-up and the model answers. One number for every
request, or a budget per reasoning effort, e.g. low:4096,medium:16384,xhigh:32768 with an optional default:N (or *:N) for the rest; the effort is the one the prompt is
rendered with (Qwen3.8: high / max = xhigh, minimal = low, unknown = medium; none = thinking off, no server budget; an entry < 0 = no budget for that effort). A
malformed value stops the start-up. A request's thinking.budget_tokens (Anthropic) / thinking_budget (OpenAI, also in chat_template_kwargs; aliases
thinking_token_budget, max_thinking_tokens, custom_params.thinking_budget, reasoning.max_tokens) wins, a negative one turns it off. Env QE_THINKING_BUDGET.

--vision: 27B: about 1.3 GB on one card, less room for conversations; Flash-Next: about 0.6 GB, weights streamed from RAM; Qwen4-35B-A3B: weights in pinned RAM, about 0.9 GB,
card memory only while an image is read, lent by the engine; Muse Glimmer 1.5: on by default, it costs nothing before the first image.

--split also takes the share of every card, as before: Flash-Next 176,160,176 expert groups (its default on three cards), GLM-5.3-Flash expert columns, Qwen3.8-27B.

--drafts: mtp, dflash: Qwen4-35B-A3B and Qwen3.8-27B have both. Gives greedy replies the same text. A folder: where the draft model lies (Muse Glimmer 1.5: its assistant).
Older names that only tune the drafts (--mtp-k, how many at most) work beside it.

--links host: what cards without P2P do, for prompts and replies. It is slower on most boards; try it when long prompts come out wrong or the start warns about the links.

An option that the loaded model cannot follow gets one line at the start ("has no effect on ...") and never stops it. The older names of single engines (environment
variables, --dense-weights, --max-active and others) still work; a common option on the command line wins over them."""


def common_flags(ap):
    """The options that mean the same on every model, first in --help. Those with a translation: core/options.py"""
    g = ap.add_argument_group("Common options, the same for every model")
    g.add_argument("--model", metavar="FOLDER", default=os.path.join(ROOT, "models/Qwen3.8-27B-INT4"), help="folder of the model")
    g.add_argument("--port", type=int, default=8080, help="port of the API (default 8080)")
    g.add_argument("--host", default="127.0.0.1", help="address of the API (default 127.0.0.1: this computer only; 0.0.0.0: also for others)")
    options.add(g, "cards", "free_vram", "split", "links")
    g.add_argument("--max-ctx", type=options.tokens, default=262144, metavar="TOKENS",
                   help="the longest conversation, for example 200K or 1M (default 262144; more in the details below). Twice as long: twice the memory once it is full")
    options.add(g, "kv_place", "kv_pool", "kv_bits", "max_seqs", "idle_ram", "free_ram")
    g.add_argument("--disk-cache", default="", metavar="FOLDER", help="keep conversations also in this folder on disk, so that they survive a restart (default off: cards and RAM only). WARNING: wears out an SSD, each save writes the whole conversation again (2 to 4 GB for 100K tokens)")
    g.add_argument("--vision", type=int, default=None, metavar="{0,1}",   # (None: 0, or the model's "vision_on")
                   help="1: the model reads images (default 0; Muse Glimmer 1.5: 1). The encoder takes up to 1.5 GB of one card, or up to 3.5 GB of RAM")
    g.add_argument("--think", type=int, default=1, metavar="{0,1}", help="0: no thinking, for requests that do not say (default 1)")
    g.add_argument("--reasoning-effort", default=env_str("QE_REASONING_EFFORT"), metavar="LEVEL",
                   help="how much the model thinks, for requests that do not say: low, medium, high, xhigh, max, as far as the model knows them; none: off")
    g.add_argument("--thinking-budget", default=env_str("QE_THINKING_BUDGET"), metavar="TOKENS",
                   help="the most tokens of thinking, for requests that do not say (0: no limit), or one for every level: low:4096,xhigh:32768")
    options.add(g, "drafts", "weights", "sparse_prompts", "steer", "cpu_threads")
    return g


def parse_args(argv=None):
    prog = "python server/app.py" if os.name == "nt" else "server/run.sh"
    ap = Parser(prog=prog, usage=prog + " --model FOLDER [options]", formatter_class=Help, epilog=DETAILS)
    common = common_flags(ap)
    dsv4_flags(ap)
    ap.add_argument("--assistant", default="", help="Muse Glimmer 1.5: folder of its assistant model, or off (default: the model's folder name + -assistant)")
    default_tmpl = os.path.join(ROOT, "server/templates/qwen38_syssafe.jinja")
    ap.add_argument("--template", default=default_tmpl if os.path.exists(default_tmpl) else None,
                    help="chat template (default: server/templates/qwen38_syssafe.jinja, else the model's own)")
    ap.add_argument("--devices", default=None,
                    help="GPU indices within CUDA_VISIBLE_DEVICES (default: every visible GPU, else 0,1,2); "
                         "Flash-Next: 2 or 3 cards: tp; 4 cards: tp with peer access between all of them, else pp; "
                         "5+ cards: pp (pipeline stages; see the README)")
    ap.add_argument("--dense-weights", choices=("int8", "g15"), default=None,
                    help="Inkling-2-Mini: form of the dense attention weights, on any card count. "
                         "g15 = original weights (lossless, bit-exact to the checkpoint; set-2 KL vs the FP32 reference "
                         "0.00495); int8 = GPTQ INT8 g128 from dense8.safetensors next to the checkpoint: faster decode, "
                         "small quality loss (set-2 KL 0.00539 decode form, 0.00544 prefill form on 2 cards; one card "
                         "0.00538 / 0.00558); without that file int8 is RTN INT8 at load (lower quality, KL 0.00589; logged "
                         "at start). Default: int8 on any card count when dense8.safetensors is present, else g15. "
                         "Env: INK_DENSE8=1 (int8) / 0 (g15); the flag wins")
    ap.add_argument("--mtp-k", type=int, default=None,
                    help="max MTP drafts per step (adaptive; default per model: 27B 7, Flash-Next 3, Mistral 5 Nano 5). Mistral 5 Nano: "
                         "0 to 5; 0 = no drafts of any kind, also none copied from the text, and the MTP layer is not loaded")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default when request has none, both modes (model card: thinking 1.0, non-thinking 0.7)")
    ap.add_argument("--top-p", type=float, default=None, help="default when request has none, both modes (model card: thinking 0.95, non-thinking 0.80)")
    ap.add_argument("--top-k", type=int, default=None, help="default when request has none, both modes (model card: 20)")
    ap.add_argument("--min-p", type=float, default=None, help="default when request has none, both modes (model card: 0)")
    ap.add_argument("--mtp-file", default=None,
                    help="MTP head weights for the engine (sets $QE_MTP_FILE; default: the engine's own choice, "
                         "for 27B model_mtp_ft.safetensors when present, else downloaded once from a QEngine "
                         "release into ~/.cache/qengine/assets; QE_FETCH_ASSETS=0: no download)")
    ap.add_argument("--lsa", nargs="?", const="auto", default=None, metavar="MAP",
                    help="27B: Latent Sparse Attention for long contexts (opt-in, lossy). --lsa (or QE_LSA=auto): "
                         "the released D-LSA index map, downloaded once (pinned URL + sha256), converted and "
                         "cached in $QE_LSA_DIR / $QE_DISK_CACHE/lsa / ~/.cache/qengine/lsa; offline without a cached "
                         "map the server starts with full attention. --lsa MAP (or QE_LSA=MAP): a safetensors map, or "
                         "the released .pt (converted into the cache). Sets $QE_LSA ($QE_LSA_MODE block / dlsa: default block below "
                         "--max-ctx 1M, dlsa from 1M on). Rows at positions >= $QE_LSA_PF_MIN (prefill) / "
                         "$QE_LSA_DEC_MIN (decode) attend sparsely")
    ap.add_argument("--served-name", default=None,
                    help="model id in the API (default per model: qwen3.8-27b-qengine / qwen3.8-flash-next-qengine)")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer.json to use as is (default: the model's, Flash-Next pre-tokenizer patched in)")
    ap.add_argument("--engine-lib", default=None,
                    help="engine shared library (default: $QE_LIB, else build/libqengine.so for 27B, "
                         "build/libqflash.so for Flash-Next if present)")
    ap.add_argument("--drop-empty-turns", type=int, default=None,
                    help="1: drop earlier assistant turns with only reasoning from the history "
                         "(default per model: Flash-Next 1, 27B 0)")
    ap.add_argument("--merge-system", type=int, default=None,
                    help="1: merge several leading system messages into one before the template "
                         "(default per model: Flash-Next 1, 27B 0; qwen38_syssafe.jinja merges them anyway)")
    ap.add_argument("--vision-device", default="", help="torch device of the encoder (default: last GPU)")
    ap.add_argument("--max-image-pixels", type=int, default=4 * 1024 * 1024,
                    help="larger images are downscaled (1 token per 32x32 pixels)")
    ap.add_argument("--min-image-pixels", type=int, default=None,
                    help="smaller images are upscaled to this area floor (default: pack preprocessor "
                         "value; clamped to --max-image-pixels)")
    ap.add_argument("--prefill-chunk", type=int, default=None,
                    help="prompt chunk (tokens) between decode bursts of the running sequences "
                         "(0: a prompt is prefilled at once, the others wait; default 2048, Flash-Next with passes bound "
                         "by host-backed expert copies: --prefill-chunk-idle, its big batch)")
    ap.add_argument("--prefill-chunk-idle", type=int, default=None,
                    help="prompt chunk (tokens) while no other sequence decodes or waits (default per "
                         "model: Flash-Next 4096 = its big prefill batch, gpt-oss 10240 = its engine chunk, 27B 0 = --prefill-chunk)")
    ap.add_argument("--prefill-share", type=float, default=0.5,
                    help="share of the GPU time the running sequences keep while another prompt "
                         "is prefilled (0.5: they decode at ~half their speed, the prefill takes "
                         "~2x longer; with the INT8 prefill, 8 agents + a 30K prompt: TTFT 11.5 s "
                         "as with 0.3 before it, at 69 instead of 41 tok/s per agent)")
    ap.add_argument("--prefill-share-min", type=float, default=None,
                    help="queue-aware split (engines without shared prefill batches: 27B, gpt-oss, GLM): while the "
                         "prompt to prefill next has at most --prefill-short rows, passes run back to back with one decode "
                         "step between them; a longer one leaves the decoders A / (A + W) of the time (A decoding, W waiting), "
                         "within [this, --prefill-share]; over the last ~2 s the decoders never get less than this share "
                         "(default 0.10 for the 27B, = --prefill-share elsewhere; = --prefill-share: the fixed split of earlier releases)")
    ap.add_argument("--park", type=int, default=None,
                    help="requests beyond the decode seats (27B, Flash-Next on 3+ cards in TP): prefill on one of --park-reserve seats kept for prompts, "
                         "send the first token, park the reply in host memory (its KV rows and state, bit-identical resume) "
                         "and resume it, oldest first, when a decode seat frees (default 1 for those; 0: such requests "
                         "wait for a seat before their prefill, as before)")
    ap.add_argument("--park-reserve", type=int, default=None,
                    help=f"seats kept for prompts while replies are parked (--park; default {PARK_RESERVE}, Flash-Next "
                         f"{PARK_RESERVE_MULTI})")
    ap.add_argument("--prefill-short", type=int, default=4096,
                    help="rows to prefill that count as short for --prefill-share-min (also the cut-in limit of the "
                         "queue-aware split)")
    ap.add_argument("--bg-archive", type=int, default=64,
                    help="MB per GPU per step of archiving idle conversations to host memory while "
                         "the server is idle (0 = off: a conversation is archived only when its slot "
                         "is taken, on that request's path)")
    ap.add_argument("--prefill-aging", type=float, default=4000,
                    help="queue order: least prefill work first, every second of waiting counts "
                         "as this many tokens (0 = pure shortest-first)")
    ap.add_argument("--burst-wait", type=float, default=5.0,
                    help="ms: on an idle server, the first request of a burst waits until none has arrived for this long "
                         "(at most 30 ms) so the burst shares one prefill batch (0 = start at once)")
    ap.add_argument("--preempt-max", type=int, default=None,
                    help="a queued request with at most this many tokens to prefill (a tool turn "
                         "of a cached conversation) is started between the chunks of a long "
                         "prefill in progress (0 = off; default 1024, Flash-Next with --long-share > 0: 8192)")
    ap.add_argument("--preempt-min", type=int, default=8192,
                    help="only a prefill with at least this many tokens left is cut in on, and "
                         "at most once per this many tokens of its progress (27B; Flash-Next with --long-share 0)")
    ap.add_argument("--cutin-images", type=int, default=None,
                    help="1 = a request whose images are all in the caches (a text message behind an earlier screenshot) counts as "
                         "text for --preempt-max and shared prefill batches; 0 = a request with an image anywhere in its "
                         "conversation waits until no other prompt is being read (default 1 on every model with image input); "
                         "2 (Flash-Next, Qwen4) = as 1, and a request with new images cuts in too")
    ap.add_argument("--long-share", type=float, default=None,
                    help="Flash-Next shared prefill batches: a request up to --preempt-max tokens joins the next batch "
                         "at once and the longest prompt in flight keeps this share of the batch rows (default 0.5 where "
                         "passes are bound by host-backed expert copies, else 0; 0 = the old rule: cut-ins up to 1024 "
                         "tokens at most once per --preempt-min tokens of the long prompt)")
    ap.add_argument("--fill-passes", type=int, default=0,
                    help="Flash-Next shared prefill batches with --long-share > 0: 1 = the other prompts in flight take "
                         "each batch first, oldest first, and the longest prompt fills the rest of every pass, keeping at "
                         "least --long-share of its rows; 0 (default) = the per-pass credit rule (the long prompt leads "
                         "whole batches while it is owed passes)")
    ap.add_argument("--main-bonus", type=float, default=None, help=argparse.SUPPRESS)  # removed 11-12: accepted, ignored
    ap.add_argument("--pause-wait", type=float, default=PAUSE_WAIT,
                    help="a request that does not fit the KV pool pauses the most recently admitted decoding "
                         "sequences only after waiting this many seconds (and never while one is paused already)")
    ap.add_argument("--backfill-wait", type=float, default=30,
                    help="a queued request that does not fit the KV pool lets smaller ones that fit start "
                         "first until it has waited this many seconds (0 = strict order: it blocks the queue)")
    ap.add_argument("--main-agent-re", default=None,
                    help="regex for the main agent thread, searched in the system prompt and the tool names "
                         "(overrides the automatic detection; env QE_MAIN_AGENT_RE)")
    ap.add_argument("--sort-tools", type=int, default=1,
                    help="render the tools sorted by name with sorted JSON keys, so a client that reorders the same "
                         "tools between turns keeps the prompt cache (0 = the client's order)")
    ap.add_argument("--empty-retry", type=int, default=env_int("QE_EMPTY_RETRY", 2),
                    help="a non-streamed sampled reply that ends (EOS) with no text and no tool call (reasoning only, "
                         "or a tool call that does not parse) is sampled again up to N times: agent harnesses end the "
                         "task on such a turn. Never for streams, greedy (temperature 0) or seeded requests, "
                         "structured output or client stop sequences (0 = off); env QE_EMPTY_RETRY")
    ap.add_argument("--loop-guard-tokens", type=int, default=600,
                    help="end a reply whose last N+ tokens are one short fragment repeated (0 = off)")
    ap.add_argument("--presence-penalty", type=float, default=env_float("QE_PRESENCE_PENALTY", None),
                    help="presence penalty of sampled requests that send none (Claude Code's Anthropic API never "
                         "does), both modes (model card: thinking 0, non-thinking 1.5); env QE_PRESENCE_PENALTY")
    ap.add_argument("--frequency-penalty", type=float, default=env_float("QE_FREQUENCY_PENALTY", 0.0),
                    help="frequency penalty of sampled requests that send none; env QE_FREQUENCY_PENALTY")
    ap.add_argument("--logit-bias-file", default=env_str("QE_LOGIT_BIAS_FILE"), metavar="FILE",
                    help="JSON file {token id: bias} in the form of the OpenAI logit_bias field (-100 bans, 100 forces): the "
                         "default of every request, on both APIs; a request's logit_bias overrides it token by token; "
                         "env QE_LOGIT_BIAS_FILE")
    ap.add_argument("--loop-guard-turns", type=int, default=env_int("QE_LOOP_GUARD_TURNS", None),
                    help="cross-turn loop guard: after N turns that repeat earlier (reply, tool result) turns of a "
                         "conversation the next turn runs with --loop-guard-penalty on the repeated reply's tokens "
                         "and no lookup drafts, again at 2N and 4N turns, then every 24 turns (0 = off, else 2 to 24; "
                         "default: 3 on Qwen4-35B-A3B, 0 on the other models); env QE_LOOP_GUARD_TURNS")
    ap.add_argument("--loop-guard-penalty", type=float,
                    default=env_float("QE_LOOP_GUARD_PENALTY", 1.5),
                    help="presence penalty of a guarded turn (2.0 from 2N repeated turns); env QE_LOOP_GUARD_PENALTY")
    ap.add_argument("--loop-guard-think", type=int, default=env_int("QE_LOOP_GUARD_THINK", 2048),
                    help="a guarded turn of a request without reasoning is generated with reasoning on, at most this "
                         "many reasoning tokens, on top of the client's max_tokens (0 = off); env QE_LOOP_GUARD_THINK")
    ap.add_argument("--loop-guard-note", type=int, default=env_int("QE_LOOP_GUARD_NOTE", 1),
                    help="guarded turn: append a server note to the latest tool result (the same call returned the "
                         "same result N times, change the approach); 0 = off; env QE_LOOP_GUARD_NOTE")
    ap.add_argument("--metrics-port", type=int, default=9393,
                    help="live monitoring (dashboard, qetop, /metrics) on this port; 0 = off")
    ap.add_argument("--metrics-host", default="127.0.0.1")
    # [qwen4-replica] one engine replica per card behind a router (server/replica.py)
    ap.add_argument("--replicas", default=env_str("QE_REPLICAS", ""),
                    help="Qwen4-35B-A3B on 2+ cards: independent engines behind one port (every conversation runs on "
                         "one of them, sticky for its prefix cache). 0 = off (tensor parallel over the cards); N = N "
                         "one-card replicas on the first N cards of --devices; auto = one per card; mixed = a TP2 "
                         "engine on the two cards with the least memory in use (not the desktop card) + one-card "
                         "engines on the others; a layout like 2+1 = engines of 2 and 1 cards. Default: mixed on 3 "
                         "cards of 22+ GB, else off. Env QE_REPLICAS")
    ap.add_argument("--uds", default="", help=argparse.SUPPRESS)  # (replica workers: serve on this Unix socket)
    ap.add_argument("--stats-file", default=STATS_DEFAULT,
                    help="all-time monitoring totals (dashboard)")
    ap.add_argument("--disk-cache-gb", type=float, default=200)
    ap.add_argument("--persist-idle", type=float, default=120,
                    help="seconds idle before live conversations are saved to the disk cache")
    ap.add_argument("--disk-eager", action="store_true",
                    help="with --disk-cache (Qwen3.8-27B / Flash-Next): write each conversation to the disk cache in the "
                         "background right after every finished reply (a kill -9 then keeps the last turn), instead of "
                         "only at --persist-idle and at shutdown. Off by default: it writes the whole conversation file "
                         "after every turn (NVMe wear)")
    ap.add_argument("--log-file", default=env_str("QE_LOG_FILE", "auto"),
                    help="persistent log: the server's whole output (also the engine's) is appended to this file with "
                         "a timestamp per line and survives crashes and restarts (auto: "
                         "~/.cache/qengine/logs/<served-name>.log; '' or 0: off); env QE_LOG_FILE (0: off, empty: unset)")
    ap.add_argument("--log-mb", type=float, default=env_float("QE_LOG_MB", 64.0),
                    help="size of the persistent log before it is rotated (3 old files are kept); env QE_LOG_MB")
    ap._optionals.title = "More options, for special cases and tests"
    ap._action_groups.sort(key=lambda x: x is not common)   # (the common ones first in --help)
    env0 = dict(os.environ)  # [feature-matrix] the environment as started (before the server sets its own variables)
    args = ap.parse_args(argv)
    args.given, args.env0 = given_flags(ap, argv), env0
    # (argparse also takes an unambiguous abbreviation: --max-c, --max-ct; review shared_server L9)
    args.max_ctx_given = any((lambda k: k.startswith("--max-c") and "--max-ctx".startswith(k))(x.split("=", 1)[0])
                             for x in (argv or sys.argv[1:]))
    if args.min_image_pixels is not None and args.min_image_pixels < 0:
        ap.error(f"--min-image-pixels {args.min_image_pixels}: must be >= 0 (0 disables upscaling)")
    if args.loop_guard_turns is not None and args.loop_guard_turns > 0 and not 2 <= args.loop_guard_turns <= loop_guard.WINDOW:
        # 1 flags every reply with a call (a reply that repeats nothing is a stretch of one), above the window nothing
        # ever fires (review 2 L7). The flag is refused; the env value warns and keeps the default (as qe_env does)
        if any(x == "--loop-guard-turns" or x.startswith("--loop-guard-turns=") for x in (argv or sys.argv[1:])):
            ap.error(f"--loop-guard-turns {args.loop_guard_turns}: 0 (off) or 2 to {loop_guard.WINDOW}")
        print(f"[env] warning: QE_LOOP_GUARD_TURNS={args.loop_guard_turns} is not 0 (off) or 2 to {loop_guard.WINDOW}, "
              f"using the model's default", file=sys.stderr, flush=True)
        args.loop_guard_turns = None  # (resolve_model_args: the profile's default)
    if args.logit_bias_file:  # [logit-bias] absolute (replica workers run in another directory: replica.worker_argv)
        args.logit_bias_file = os.path.abspath(os.path.expanduser(args.logit_bias_file))
    if args.main_bonus is not None:  # (review M2: old command lines keep starting)
        print("[sched] --main-bonus is ignored: no main-thread priority since 2026-11-12 (every conversation alike)", flush=True)
    if args.model not in ("glm", "glm53-flash"):
        model_there(args.model)
    resolve_model_args(args)
    # [common-names] QE_MAX_SEQS & co. -> the loaded model's own names. env0 stays as started: a replica worker gets it
    # and maps for itself
    own, common_lines, args.seats_wish = common_settings(args.profile.family, args.given, args.common_env, common_host(args, args.common_env))
    common_lines = args.common_lines + [options.by_option(x, args.given) for x in common_lines]
    for k, v in own.items():
        if k.startswith("--"):
            setattr(args, k[2:].replace("-", "_"), v)
        elif v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    # [feature-matrix] flags / variables that have no effect for this model: logged by main() after the log starts
    args.ignored_start = common_lines + ignored_settings(args.profile.family, args.given, args.common_env, args=args) + getattr(args, "ink_lines", [])
    if args.profile.family == "glimmer":
        args.ignored_start = args.ignored_start + glimmer_assistant(args)
    if not args.template:
        args.template = os.path.join(args.model, "chat_template.jinja")
    args.think = bool(args.think)
    try:
        args.thinking_budget = BudgetMap.parse(args.thinking_budget)
    except ValueError as ex:
        ap.error(f"--thinking-budget / QE_THINKING_BUDGET: {ex}")
    if args.reasoning_effort is not None:
        args.reasoning_effort = args.reasoning_effort.strip().lower() or None  # '' = unset, like the env var
    # (an unknown --reasoning-effort is reported once the chat template's effort rules are probed: effort_warning)
    # the MTP head fine-tuned on the engine's own answers: +8% accepted drafts
    ft = os.path.join(args.model, "model_mtp_ft.safetensors")
    # --lsa wins over $QE_LSA (the engine reads $QE_LSA as the map path); auto / a .pt resolve in main() (lsa_map.py)
    from_env = args.lsa is None
    if from_env:
        args.lsa = os.environ.get("QE_LSA")
    if args.lsa is not None:
        import lsa_map
        spec = args.lsa.strip()
        if spec.lower() in lsa_map.OFF:
            os.environ.pop("QE_LSA", None)
            args.lsa = None
        elif spec.lower() in lsa_map.AUTO:
            os.environ.pop("QE_LSA", None)
            args.lsa = "auto"
        elif args.profile.is_flash:  # (Flash-Next ignores the map; an explicit missing / wrong file stops as before)
            if not from_env and not os.path.isfile(spec):
                sys.exit(f"--lsa: no such file {spec}")
            if not from_env and not lsa_map.is_safetensors(spec):
                sys.exit(f"--lsa: {spec} is not a safetensors file")
            os.environ["QE_LSA"] = os.path.abspath(spec)
        elif from_env and not lsa_map.is_pt(spec):
            pass  # $QE_LSA=<path> as before: the engine checks it (a bad map: `LSA off: map ...`, full attention)
        else:
            try:  # --lsa PATH: checked now, SystemExit as before; a released .pt is converted into the cache
                args.lsa = lsa_map.resolve(spec, args.model)
            except SystemExit as ex:
                if not from_env:
                    raise
                print(f"[server] LSA: off: $QE_LSA {ex}; the server starts with full attention", flush=True)
                args.lsa = None
                os.environ.pop("QE_LSA", None)
            else:
                os.environ["QE_LSA"] = args.lsa
    if args.mtp_file:
        os.environ["QE_MTP_FILE"] = args.mtp_file
    elif env_str("QE_MTP_FILE") is None and os.path.exists(ft):
        import assets  # 27B INT8 checkpoints keep their own head unless QE_INT8_MTP_FT=1 (Flash-Next's D2 has INT8 groups too: unchanged)
        if args.profile.is_flash or assets.use_mtp_ft(args.model):
            os.environ["QE_MTP_FILE"] = ft
    if args.disk_cache and has_disk_cache(args.profile.family):
        print("[settings] WARNING: --disk-cache wears out an SSD: each save writes the whole conversation again, 2 to 4 GB for 100K tokens"
              + (", and --disk-eager does so after every reply" if args.disk_eager else "") + ". Without it conversations wait in RAM and are lost only at a restart", flush=True)
    if args.disk_cache:  # (also the directory of the start-up cache, comm_cache.h: on Flash-Next too)
        os.environ["QE_DISK_CACHE"] = args.disk_cache
        os.environ["QE_DISK_CACHE_GB"] = str(args.disk_cache_gb)
    # Flash-Next: its disk tier has its own variables. QE_DISK_CACHE alone only moves the start-up cache there (documented),
    # so setting it never turns the tier on; without the flag it is off
    os.environ.pop("FLASH_DISK_CACHE", None)
    os.environ.pop("FLASH_DISK_EAGER", None)
    os.environ.pop("QE_DISK_EAGER", None)
    if args.disk_cache and args.disk_eager and not args.profile.is_flash:  # (27B: engine.cpp disk_eager_)
        os.environ["QE_DISK_EAGER"] = "1"
    if args.disk_cache and args.profile.is_flash:
        os.environ["FLASH_DISK_CACHE"] = args.disk_cache
        os.environ["FLASH_DISK_CACHE_GB"] = str(args.disk_cache_gb)
        if args.disk_eager:
            os.environ["FLASH_DISK_EAGER"] = "1"
    if args.disk_eager and not args.disk_cache:
        print("[settings] --disk-eager has no effect without --disk-cache DIR", flush=True)
    elif args.disk_eager and not args.bg_archive:  # (review L3: the copy after a reply is the idle archiver's)
        print("[settings] --disk-eager has no effect with --bg-archive 0 (the idle archiver makes the copy it writes)", flush=True)
    return args


MIXED_MIN_GB = 22.0  # [q4-mixrep] the mixed default needs every card this big (measured on 3 x 24 GB)


def mixed_default(args, env, mem_total=None):
    """[q4-mixrep] the Qwen4 3-card default when --replicas / QE_REPLICAS is unset: (layout, reason) or ("", reason).
    Mixed (TP2 + one card) where every card has >= MIXED_MIN_GB (+23..32 % aggregate at c=4..16 over TP2,
    TP3 below both); other counts / smaller cards / a pipeline request (FLASH_PAR) keep tensor parallel as before.
    mem_total: {physical card: MiB} (None: nvidia-smi)."""
    devs = [d.strip() for d in (args.devices or "").split(",") if d.strip()]
    if len(devs) != 3 or len(set(devs)) != 3:
        return "", ""
    if (env.get("FLASH_PAR") or "").strip():  # (review nit: FLASH_PAR=tp asks for tensor parallel over the 3 cards too)
        return "", f"FLASH_PAR={env.get('FLASH_PAR')}: tensor / pipeline parallel as asked"
    vis = [v.strip() for v in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if v.strip()]
    phys = [vis[int(d)] if d.isdigit() and int(d) < len(vis) else d for d in devs]
    if mem_total is None:
        from core import replica
        mem_total = {k: v["total"] for k, v in replica.gpu_info()[0].items()}
    small = [p for p in phys if (mem_total.get(p) or 0) < MIXED_MIN_GB * 1024]
    if small:
        return "", (f"GPU {', '.join(small)}: " + ("memory size unknown" if not any(mem_total.get(p) for p in small)
                                                  else f"under {MIXED_MIN_GB:g} GB") + ": tensor parallel over the 3 cards")
    return "mixed", "the 3-card default; --replicas 0 or QE_REPLICAS=0: tensor parallel over the 3 cards"


def replica_layout(args, env=None, mem_total=None):
    """[qwen4-replica] [q4-mixrep] --replicas / QE_REPLICAS -> (cards per worker, biggest first; [] = the single engine
    as before, reason for the start-up line)."""
    env = os.environ if env is None else env
    v = str(args.replicas or "").strip().lower()
    if args.uds:
        return [], ""
    if not getattr(args.profile, "q35", False):
        if v not in ("", "0", "1", "off", "no"):
            print(f"[server] --replicas {v} ignored: replica mode is for Qwen4-35B-A3B (a model that fits one card)", flush=True)
        return [], ""
    devs = [d for d in (args.devices or "").split(",") if d.strip()]
    why = ""
    if v == "":
        v, why = mixed_default(args, env, mem_total)
        if not v:
            if why:
                print(f"[server] replicas: off ({why})", flush=True)
            return [], ""
    from core import replica
    try:
        sizes = replica.parse_replicas(v, len(devs))
    except ValueError as ex:
        sys.exit(f"--replicas / QE_REPLICAS {ex}")
    n = sum(sizes)
    if len(set(devs[:n])) < n:
        sys.exit(f"--replicas {v}: --devices {args.devices} repeats a card")
    return sizes, why


def replica_count(args):
    """[qwen4-replica] number of engine replicas (0: the single engine as before); kept for callers of the old name"""
    return len(replica_layout(args)[0])
