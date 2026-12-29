"""The Generator: one engine, the request queue and the scheduler thread (prompt rendering and tokenizing,
prefix reuse, admission, decode loop, hang monitor). Requests become Jobs (core/job.py)."""
import array
import asyncio
import collections
import contextlib
import contextvars
import faulthandler
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jinja2

from agents import Tracker, head_diff
from content_markers import Markers, SENT, escape_out, mark, text_ids, unmark
from core import history, job as job_mod, read_ahead
from core.job import Cancelled, Job
from core.request import CLIENT_EFFORTS, InputError, KNOWN_EFFORTS, VisionDown, effort_warning, no_video
from core.runtime import (LOOP_PROF, LoopProf, STEP_PROF, _NoProf, _pc, diag, hard_exit, hard_exit_guard, native_stacks,
                          run_bounded, version_info)
from core.detok import Detok
from core.scheduler import AHEAD_NEAR, Admission, Ids, QaSplit, ReadRate, id_array
from core.turns import WS, canon_turn, same_reply, turn_key
from engine import Engine, EngineRefused, ImagesDue, ImagesFailed, SequenceFault, StartRefused
import engine_stats
from features import loop_guard, tool_choice
from features.grammar import Grammars
from features import logit_bias
from features.steering import DEFAULT as STEER_DEFAULT
from features.think_budget import BudgetMap, ThinkIds, budget_banner, probe_rules
import formats
from formats.template import Template
from formats.tools import canonical_tools
from model_profile import (DroppedTurnLog, ParamNotes, Profile, drop_empty_turns, engine_caps, has_disk_cache,
                           ignored_settings, merge_leading_system)
from qe_env import env_float, env_int, env_str


# forward progress (issue #3): the scheduler loop beats a heartbeat; no beat for QE_HANG_S seconds (an engine call that
# never returns) -> Python + native stacks, the requests end with an error, exit 75 (docker / systemd restart it).
# A start refused after admission for lack of room (KV pool full, prompts in flight) is requeued while sequences run,
# for up to QE_START_RETRY_S seconds, before it fails; bad input and too-long refusals fail at once.
# A queued request that fits nowhere while nothing runs (a KV pool shrunk under VRAM pressure: nothing here will free
# room) ends with an error after QE_NO_ROOM_S seconds, 0 = no deadline; the server goes on.
# A sequence that gets no token for QE_NO_PROGRESS_STEPS steps and QE_NO_PROGRESS_S seconds while not paused fails.
HANG_S = env_float("QE_HANG_S", 180.0)
START_RETRY_S = env_float("QE_START_RETRY_S", 60.0)
SOON_S = 0.2  # a start whose host memory the engine prepares beside running replies (StartRefused.SOON) comes again after this


NO_ROOM_S = env_float("QE_NO_ROOM_S", 10.0)
NOPROG_STEPS = env_int("QE_NO_PROGRESS_STEPS", 64)
NOPROG_S = env_float("QE_NO_PROGRESS_S", 10.0)
PAUSE_TIMEOUT_S = env_float("QE_PAUSE_TIMEOUT_S", 900.0)  # deadline of a reply waiting for VRAM another process holds (preemption pauses: none)
# the hang deadline while the slots are persisted to the disk cache (--disk-cache: idle and at shutdown)
HANG_PERSIST_S = env_float("QE_HANG_PERSIST_S", 3600.0)
# [dsv4-rel8-hang] an engine call that may (re-)prefill (DSV4: a whole prompt is one call, a switch may re-prefill the
# conversation) gets QE_HANG_S plus its tokens at this rate (a floor about 10x below the measured 2,645 tok/s at 236K, review
# rel8 L6: 1M tokens -> 70 min, 262K -> 20 min); decode passes QE_HANG_S
HANG_PREFILL_TPS = max(1.0, env_float("QE_HANG_PREFILL_TPS", 250.0))


QE_HANG_DIAG_S = env_float("QE_HANG_DIAG_S", 30.0)  # hang monitor: time for the diagnostics before the hard exit


PROMPTS_KEPT = 24  # prompts kept whole (Generator.encode): the next turn of a conversation starts with one of them
SEG_BYTES = 256 << 20  # chat segments kept (Generator.encode), text and ids: ten agents of 400K tokens are about 35 MB
QUIET_S = read_ahead.IDLE_S  # 10 seconds without a request after which work behind the start may go on (Generator.quiet: the weights for images)
LONG_TEXT = 16384  # characters of new text from which it is tokenized without seg_lock (Generator.read_ahead): about 5 ms
LONG_THREADS = 8  # threads that tokenize the long texts of requests with images (Generator.read_ahead)
LONG_POOL = contextvars.ContextVar("long_pool", default=None)  # their pool, in the thread of such a request
KEPT_BYTES = 384 << 20  # prompts kept whole: text and ids (a list costs 8 bytes a token, its numbers up to 28, the array 4)


def context_line(asked, e):
    """The start-up line of the context: requested (--max-ctx), the KV pool and the context served per conversation
    (/v1/models max_model_len, /props n_ctx, the request length check). The served one is never above the pool: a
    smaller pool lowers it, the server starts anyway (club-3090 #1966)."""
    ln = f"context: requested {asked} tokens, KV pool {e.pool_tokens} tokens, served {e.max_t} tokens per conversation"
    if e.max_t >= asked:
        return ln
    if getattr(e, "max_t_engine", e.max_t) > e.max_t:
        why = "the engine reported more than its KV pool"
    else:
        why = "by the engine (KV pool, GPU memory or the YaRN factor; see its start-up lines)"
    return f"{ln} (lowered: {why}; longer requests get 400 context_length_exceeded)"


def pool_short_line(wish, pool):
    """Mistral 5 with M5_KV=ram: a warning when the pool holds clearly less than M5_KV_RAM_TOKENS asked for (the index rows
    stay in VRAM, the card with the least free VRAM bounds the pool). "" when there is nothing to say; a size in GiB (20G)
    or a value the engine reads its own way: nothing."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)([KkMm]?)\s*", wish or "")
    want = float(m[1]) * {"": 1, "K": 1e3, "M": 1e6}[m[2].upper()] if m else 0
    if want <= 0 or pool >= 0.9 * want:
        return ""
    return (f"[settings] warning: M5_KV_RAM_TOKENS={wish.strip()}: the K/V pool of all conversations together holds only {pool} "
            f"tokens (the engine's start-up lines name the bound). If that is VRAM, closing programs on the card with the "
            f"least free VRAM before the start makes it larger; conversations that do not fit wait")


GENERIC = re.compile(r"^(you are claude code, anthropic's official cli|you are a claude agent, built on|"
                     r"x-anthropic-billing-header)", re.I)
ROLE = re.compile(r"^\s*you are (?:an? |the )?\*{0,2}([A-Za-z0-9][\w.\-]*(?: [\w.\-]+){0,3}?)\*{0,2}"
                  r"(?=[,.:;!\n]| -| —| the | an? )", re.I)


def agent_label(sys_txt, messages):
    """Short name of the agent behind a request (monitoring): the main Claude Code agent, a
    subagent named in its task ("You are **lumen-pm**, ..."), or the first specific line of the
    system prompt (background tasks such as session titles)."""
    lines = [l.strip() for l in sys_txt.splitlines() if l.strip()]
    specific = [l for l in lines if not GENERIC.match(l)]
    if any(GENERIC.match(l) and "official CLI" in l for l in lines) and any(
            "interactive agent" in l or "software engineering tasks" in l for l in specific[:3]):
        return "main agent"
    first_user = next((m.get("content") for m in messages if m.get("role") == "user"), "")
    if isinstance(first_user, list):
        first_user = " ".join(p.get("text", "") for p in first_user if isinstance(p, dict))
    m = ROLE.match(first_user or "")
    if m and len(m.group(1)) <= 40 and m.group(1).lower() not in ("claude", "a helpful assistant"):
        return m.group(1)
    for l in specific:
        l = re.sub(r"^you are (an? |the )?", "", l, flags=re.I).rstrip(".")
        if l:
            return l[:40] + ("…" if len(l) > 40 else "")
    task = " ".join((first_user or "").split(None, 40)[:40])  # (its first 36 characters are asked for, not all of a file)
    if lines and task:  # a subagent without a name: the start of its task
        return task[:36] + ("…" if len(task) > 36 else "")
    return "chat" if not lines else "agent"


def system_of(messages):
    """(text of the system prompt, its hash: the conversation's affinity)"""
    def make():
        s = "".join(str(m.get("content")) for m in messages[:1] if m.get("role") == "system")
        return s, int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
    return history.once(messages[0], "system", make) if messages else make()


def lcp_len(a, b):
    """Length of the common prefix of two token lists: blocks compared at C speed up to the first that differs, that block by halves.
    (Halving the whole lists copied and compared them 17 times: 1-2 ms per 200K tokens and list, with the GIL held while
    the scheduler wanted to start the reply.)"""
    n = min(len(a), len(b))
    lo = 0
    while lo < n and a[lo:lo + 4096] == b[lo:lo + 4096]:
        lo += 4096
    if lo >= n:
        return n
    hi = min(lo + 4096, n)
    while lo < hi:
        m = (lo + hi + 1) // 2
        if a[lo:m] == b[lo:m]:
            lo = m
        else:
            hi = m - 1
    return lo


# generated ids of recent assistant turns (Generator.remember_turn): 8M tokens = 32 MB
GEN_TURNS_TOKENS = int(os.environ.get("QE_GEN_TURNS_TOKENS", 8_000_000))
REPLY_TOKENS = 200  # what a kept reply (class Reply) takes beside its tokens, in tokens of 4 bytes: 850 bytes, of a short one more than its tokens
REPLIES_KEPT = 16  # replies kept to one and the same prompt (Generator.replies): agents that start alike, a repeated request. Those that
# went back into a prompt stay beyond it, up to four times as many: a conversation goes on behind each


class Reply:
    """A generated reply, kept to go into later prompts with the tokens the model wrote"""
    __slots__ = ("ids", "same", "after")

    def __init__(self, ids):
        self.ids = ids
        self.same = {}  # hash of a text the client sent -> whether it is this reply
        self.after = set()  # hashes of what stood behind it, up to the next reply, in the prompts it went into


class Generator:
    def __init__(self, args):
        self.args = args
        self.profile = prof = getattr(args, "profile", None) or Profile(args.model)
        # [logit-bias] the server-wide default map, read before the weights load (a bad file ends the start at once)
        try:
            self.bias_default = logit_bias.Default(getattr(args, "logit_bias_file", None), prof.vocab_size or 1 << 31)
        except logit_bias.LogitBiasError as ex:
            raise EngineRefused(str(ex)) from None
        self.tok, tok_json, tok_note = prof.tokenizer(getattr(args, "tokenizer", None))
        # (Qwen4-35B-A3B runs the Flash engine family's server behaviour: its own name first, the family after)
        fam = f"qwen4-35b-a3b, engine family {prof.family}" if getattr(prof, "q35", False) else prof.family
        print(f"model {fam} ({prof.model_type or 'no model_type'}), tokenizer {tok_note}", flush=True)
        # [shared-srv] a family with its own prompt format renders through its renderer (DSV4: dsv4_chat.encode)
        if prof.defaults.get("renderer") == "dsv4":
            from dsv4_engine import Dsv4Template
            self.tmpl = Dsv4Template(prof)
        else:
            pf = formats.of_profile(prof)
            self.tmpl = pf.template(prof) or Template(args.template, pf)
        self.history = history.History() if history.KEEP else None  # the messages of the latest requests, with what was made of them
        self.readers = ThreadPoolExecutor(2, thread_name_prefix="prompt")  # prompt_async; more of them would only wait for the GIL
        # Requests with images wait and decode in asyncio's pool of up to 32 threads. A thread that has tokenized a long text keeps up to 170 MB of it
        # (glibc: an arena a thread; 500K tokens), so that part is done in a few threads of its own: +11.0 -> +6.0 GB behind 32 such requests at once. Nobody waits for memory or a
        # download in those. (Fewer arenas for all threads, M_ARENA_MAX=4: 2.8 GB, but eight long texts took four times as long, and the scheduler's own allocations 26 times)
        self.long_texts = ThreadPoolExecutor(LONG_THREADS, thread_name_prefix="tokens")
        # encode(): the prompt is tokenized segment by segment at this atomic special token
        self.seg_cut, self.seg_opens = prof.defaults.get("seg_cut"), prof.defaults.get("seg_opens")
        self.seg_mark = "<｜User｜>" if prof.defaults.get("renderer") == "dsv4" else prof.defaults.get("seg_mark", "<|im_start|>")
        self.marks = Markers(self.tok, tok_json)  # markers in content stay plain text (issue #7)
        self.marks.plain_tok()  # at start, not on the event loop of the first request that needs it (review M2)
        fmt = formats.active()  # the reply side of the model's chat format (TOOL_FORMAT, set by resolve_model_args)
        # [srv-gptoss] harmony / [ink-srv-capi] Inkling: their control tokens come out marked too (only real ones count)
        self.marks.out.update(fmt.marks(self.tok))
        self.im_start_user = self.tok.encode("<|im_start|>user", add_special_tokens=False).ids
        self.seg_cache = collections.OrderedDict()
        self.kept_prompts = []  # the latest last: (text up to where the reply begins, ids, as array('i'), hint, ids that belong to the text, their hash)
        self.seg_bytes = 0
        self.turns = collections.OrderedDict()  # affinity -> recent (prompt, generated) (see check_reuse)
        self.gen_turns = collections.OrderedDict()  # see remember_turn
        self.replies = collections.OrderedDict()  # formats with seg_cut: hash of a prompt (Ids.at) -> its replies, the latest last
        self.gen_turn_tokens = 0
        self.im_start = self.tok.token_to_id("<|im_start|>")
        # image rows in the grammar lookup history (grammar.TokenLookup): the pad, as in the engines' own lookup;
        # a tokenizer without it has no image prompts, eos is then only a valid placeholder
        self.image_pad = self.tok.token_to_id("<|image_pad|>")
        if self.image_pad is None:
            self.image_pad = min(prof.eos_ids) if prof.eos_ids else 0
        self.im_end_nl = self.tok.encode("<|im_end|>\n", add_special_tokens=False).ids
        # loop guard (server/loop_guard.py): the repeated reply's tokens seed the penalty, without special tokens
        # (ids from <|endoftext|> on) and whitespace-only pieces
        self.asst_ids = self.tok.encode("assistant\n", add_special_tokens=False).ids
        self.im_end = self.tok.token_to_id("<|im_end|>")
        self.turn_end = self.tok.token_to_id(fmt.TURN_END)  # the end token only the model writes (Job.model_ended)
        self.special_min = self.tok.token_to_id("<|endoftext|>") or 1 << 30
        wsch = set("ĠĊĉčĀ \t\n")  # byte-level BPE spellings of whitespace
        self.ws_ids = {i for t, i in self.tok.get_vocab().items() if i < self.special_min and t and set(t) <= wsch}
        self.guards = {"triggers": 0, "recent": []}  # /api/stats loop_guard
        self.guard_seen = collections.OrderedDict()  # loop guard: stretch -> (total, repeats) for guard_total
        self.seg_lock = threading.Lock()
        # end of turn: generation_config.json eos_token_id ([<|im_end|>, <|endoftext|>] for both
        # models) plus those two tokens by name
        self.eos = set(prof.eos_ids) | {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")
                                        if self.tok.token_to_id(t) is not None}
        self.sampling_defaults = {t: prof.sampling(t, args.temperature, args.top_p, args.top_k, args.min_p, args.presence_penalty)
                                  for t in (True, False)}
        # per-mode defaults (opt-in): QE_SAMPLING_THINKING / QE_SAMPLING_NON_THINKING = "temperature=0.6,top_p=0.95,top_k=20"
        # (one server serving both modes, e.g. thinking chosen per request / per model alias, with each mode's own values)
        for t, var in ((True, "QE_SAMPLING_THINKING"), (False, "QE_SAMPLING_NON_THINKING")):
            for item in (env_str(var) or "").split(","):
                k, _, v = item.partition("=")
                k = k.strip()
                if k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") and v.strip():
                    self.sampling_defaults[t][k] = int(v) if k == "top_k" else float(v)
        for t, name in ((True, "thinking"), (False, "non-thinking")):
            sd = self.sampling_defaults[t]
            print("sampling defaults, %s (when the request has none): temperature %.2f, top_p %.2f, top_k %d, min_p %s, "
                  "presence_penalty %.2f" % (name, sd["temperature"], sd["top_p"], sd["top_k"],
                                             ("%.2f" if round(sd["min_p"], 2) == sd["min_p"] else "%g") % sd["min_p"], sd["presence_penalty"]),
                  flush=True)
        self.vision = None
        if args.vision and not prof.is_glimmer:  # before the engine, so that its KV cache planning sees the memory used
            if getattr(prof, "is_mistral5", False):  # [m5-vision] Pixtral-form encoder, on demand (features/vision_mistral.py)
                from features.vision_mistral import MistralVision as VisionEncoder
            elif prof.is_dsv4:  # [dsv4-images]
                from features.vision_deepseek import DeepseekVision as VisionEncoder
            else:
                from features.vision import VisionEncoder
            dev = args.vision_device or ("cuda:0" if prof.is_dsv4 else f"cuda:{len(args.devices.split(',')) - 1}")
            t0 = time.time()
            floor = {} if prof.is_dsv4 or prof.is_mistral5 else {"min_pixels": args.min_image_pixels}  # (the Qwen encoder only)
            try:
                self.vision = VisionEncoder(args.model, dev, args.max_image_pixels, **floor)
            except FileNotFoundError as ex:  # DeepSeek: its image weights are a file of their own
                raise EngineRefused(f"--vision 1: {ex}") from None
            self.vision_lock = threading.Lock()
            if prof.is_dsv4:  # read by the engine at its start: the file with the experts' bias for images
                os.environ["DSV4_IMAGES"] = self.vision.path
            elif hasattr(self.vision, "most_bytes") and self.vision.cuda:  # Mistral 5 on four small cards keeps this free (state.cuh)
                os.environ["M5_VISION_ROOM"] = f"{self.vision.dev.index or 0}:{self.vision.room_bytes()}"
            self.vision.few_threads()
            floor_s = (f", floor {self.vision.min_pixels / 1e6:.2f} MPix"
                       if floor.get("min_pixels") is not None else "")
            print(f"vision encoder on {dev} in {time.time() - t0:.1f}s "
                  f"(max {args.max_image_pixels / 1e6:.1f} MPix per image{floor_s})", flush=True)
        if prof.defaults.get("adapter"):  # [shared-srv] an engine with its own Python adapter (DSV4: server/dsv4_engine.py)
            import importlib
            mod, cls = prof.defaults["adapter"].split(":")
            self.engine = getattr(importlib.import_module(mod), cls)(args, vocab=prof.vocab_size)
        else:
            # [dyn-slots-r45fix] (user 2026-12-09) 27B one card: without --max-ctx the engine loads DFlash2 and serves the
            # largest context that fits next to it; an explicit --max-ctx keeps the asked context (MTP when DFlash2 does not fit)
            os.environ["QE_CTX_AUTO"] = "0" if getattr(args, "max_ctx_given", True) else "1"
            self.engine = Engine(args.model, args.devices, args.max_ctx, getattr(args, "split", "") or "",
                                 lib_path=getattr(args, "engine_lib", None) or None,
                                 vocab=prof.vocab_size)
        self.dstats = engine_stats.DraftStats(self.engine)  # per-slot draft counters (qe_draft_stats)
        asked = args.max_ctx  # review rel8 L5: the DSV4 default served at its static value is no "lowered" request
        if getattr(args, "max_ctx_model", False):  # [ink-ctx-cap] review L1: the model's limit, not a request
            asked = min(asked, self.engine.max_t)
        if getattr(args, "ctx_static", 0) and self.engine.max_t == args.ctx_static:
            asked = args.ctx_static
        print(context_line(asked, self.engine), flush=True)
        # (one card keeps its K/V rows in host RAM by default: qe_kv_in_ram says what the engine did)
        if (os.environ.get("M5_KV") == "ram" or (not os.environ.get("M5_KV") and getattr(self.engine, "kv_in_ram", False))) and getattr(self.profile, "family", None) == "mistral5":
            short = pool_short_line(os.environ.get("M5_KV_RAM_TOKENS"), self.engine.pool_tokens)
            if short:
                print(short, flush=True)
        if not self.engine.has("stops"):  # no undo of the steps past a stop sequence
            job_mod.STOP_ROLLBACK = 0
        if getattr(self.profile, "is_gptoss", False) and "qe_set_penalty" not in getattr(self.engine, "fns", ()):
            print("[server] gpt-oss: presence / frequency penalties are not applied by this engine (requests are accepted, "
                  "the penalty is ignored; the loop guard keeps its note and thinking turn)", flush=True)
        missing = self.engine.missing_optional()
        if missing:
            print(f"engine: optional C API not provided (fallbacks in use): {', '.join(missing)}", flush=True)
        # structured output (response_format): llguidance matchers, masks written into the engine
        self.grammars = None
        print(f"engine parallel mode: {self.engine.par.get('mode', 'tp')} ({self.engine.par.get('why', '')})", flush=True)
        if self.vision is not None and not self.engine.has("vision"):  # (PP x TP: no image input)
            print(f"--vision ignored: {self.engine.refused.get('vision', 'the engine has no image input')}", flush=True)
            self.vision = None
        if self.vision is not None and hasattr(self.engine, "driver_gate"):  # [qfn-stress2-lazy] (no-op without qe_drv_gate)
            self.vision.gate = self.engine.driver_gate  # the encoder's launches between engine jobs (vision.py embed)
        if self.vision is not None and getattr(self.vision, "dev", None) is not None and self.vision.dev.type == "cuda":
            vdev = self.vision.dev.index or 0
            eng = self.engine

            def lend(nbytes, vdev=vdev, eng=eng):
                fn = getattr(eng, "vram_lend", None)  # (an engine adapter without it: no lending)
                free = fn(vdev, nbytes) if fn is not None else None
                if free is not None and free < nbytes:
                    print(f"vision: {nbytes / 2**20:.0f} MiB wanted on cuda:{vdev}, {free / 2**20:.0f} MiB free after the "
                          "engine's lending", flush=True)
            # [i127-vision-oom] a device failure of the encoder (both modes) frees its memory, lends room and retries once
            self.vision.reclaim = lend
        if self.vision is not None and getattr(self.vision, "ondemand", False):  # [q35-vision] no resident encoder VRAM
            self.vision.reserve = self.vision.reclaim
            print(f"vision encoder: on demand (weights in pinned host memory, device memory only during an encode, the "
                  f"engine lends it; QE_VISION_ONDEMAND=0: resident)", flush=True)
        if self.vision is not None and hasattr(self.vision, "borrow") and getattr(self.vision, "cuda", False):
            # [m5-vision] Mistral 5: every encode borrows free pages of the engine's pool on the encoder's card and gives them
            # back after empty_cache (qe_vram_lend). The engine lends on its worker between two steps: never called under the
            # driver gate, so the device-failure reclaim and the shared reserve hook are off for it
            vdev, eng = self.vision.dev.index or 0, self.engine
            self.vision.borrow = lambda nbytes: (eng.vram_lend(vdev, nbytes) or 0) >= nbytes
            self.vision.release = lambda: eng.vram_lend(vdev, 0)
            self.vision.reclaim = self.vision.reserve = None
            print(f"vision encoder: Mistral 5, device memory borrowed from free pages of the KV pool on cuda:{vdev} per image "
                  f"(QE_VISION_WAIT_S {self.vision.wait_s:.0f} s at most)", flush=True)
        if args.vision and prof.is_glimmer:  # [gl15-srv-img] the tower runs in the engine
            try:
                from features.vision_glimmer import EngineVision
                self.vision, why = EngineVision.open(self.engine, self.tok, args.max_image_pixels)
            except ImportError as ex:  # (on by default: text must work without Pillow)
                self.vision, why = None, f"vision: off, images need Pillow (pip install pillow): {ex}"
            if self.vision is not None: self.vision.too_long = self.too_long  # noqa: E701
            if self.vision is not None and "qe_vision_work" in self.engine.fns:  # [gl15-video-cards] the tower begins while a video's later frames are decoded
                self.vision.wake = self.tower_wake
            self.vision_lock = contextlib.nullcontext()  # (it has locks of its own: requests decode side by side)
            print(why, flush=True)
        if self.engine.has("grammar"):
            self.grammars = Grammars(tok_json, self.engine.vocab(), sorted(self.eos))
            self.grammars.prepare()
        # thinking budget (server/think_budget.py): the forced close of <think> goes through the grammar tier
        self.think_ids = ThinkIds(self.tok, self.profile.defaults.get("think_close", "\n\n")
                                  if getattr(self, "profile", None) is not None else "\n\n")
        # [srv-gptoss-think] harmony: the analysis channel; the close opens the final channel
        self.think_ids = fmt.think_ids(self.tok, self.think_ids)
        # (tool_choice none without masks: the reply ends at the call token; Inkling: the call's body token)
        self.tool_tier_call = self.tok.token_to_id(fmt.CALL_TOKEN)
        self.can_force = self.engine.has("grammar") and self.think_ids.ok
        self.think = {"requests_with_budget": 0, "forced_budget": 0, "forced_max_tokens": 0, "forced_loop": 0,
                      "forced_failed": 0, "empty_replies": 0, "empty_stop": 0, "empty_length": 0,
                      "empty_after_forced_close": 0, "empty_retried": 0, "empty_retry_recovered": 0, "empty_retry_exhausted": 0,
                      "budget_from": {}}
        self.think_mu = threading.Lock()  # (counted from the scheduler thread and the event loop: review server F9)
        self.drop_log = DroppedTurnLog()  # --drop-empty-turns (HF #50): logged once per conversation
        # tool_choice (server/tool_choice.py): masks through the same grammar tier
        # DSV4: DSML block headers, gpt-oss: harmony message headers, GLM: <tool_call>NAME<arg_key>..
        tier = fmt.tier()
        self.tool_tier = tier(self.tok, self.think_ids, self.eos, self.im_start) \
            if self.engine.has("grammar") else None
        if self.tool_tier is not None and not self.tool_tier.ok:
            self.tool_tier = None
        self.tool_choice_noted = False  # the first request whose required / named tool_choice is not enforced
        # [tool-choice-ban] tool_choice none through the engine's static token ban (no constrained path); QE_TOOL_BAN=0:
        # the mask path as before (off-switch)
        # (none_ids() empty: no token of its own marks a call, Glimmer: masks)
        self.tool_ban = (self.tool_tier is not None and self.engine.has("qe_ban_tokens") and env_int("QE_TOOL_BAN", 1) != 0
                         and bool(self.tool_tier.none_ids()))
        # [gl15-srv-guide] masks in the message headers only, bodies on the normal path (Job.guide_step); QE_TOOL_GUIDE=0: masks for
        # the whole forced part
        self.tool_guide = (getattr(self.tool_tier, "guided", False) and self.engine.has("qe_ban_tokens")
                           and self.engine.has("qe_cut_after") and env_int("QE_TOOL_GUIDE", 1) != 0)
        # [q4-tc-batch] tool_choice required / named replies that open inside <think>: the thinking under the static ban
        # (the think state's blocked tokens) instead of a constrained slot, the engine cuts a step at the model's own
        # </think> (qe_cut_after), then the call header goes to qe_force; the slot stays in the batched step with its
        # drafts and launch-ahead. QE_TOOL_THINK_BAN=0: the constrained path for the whole forced part, as before
        self.tool_think_ban = (self.tool_ban and type(self.tool_tier) is tool_choice.Tier and self.think_ids.ok
                               and self.engine.has("qe_cut_after") and self.engine.has("qe_force")
                               and len(self.tool_tier.blocked_think - {None}) <= 7 and env_int("QE_TOOL_THINK_BAN", 1) != 0)
        if self.tool_tier is None:
            print("tool_choice: not enforced through masks (the engine has no grammar C API"
                  f"{': ' + self.engine.refused['grammar'] if getattr(self.engine, 'refused', {}).get('grammar') else ''}"
                  "): none ends a reply at its first tool call, required / any / a named tool decode as auto",
                  flush=True)
        # [feature-matrix] what the loaded engine can do: start-up lines for flags / variables that need a capability
        # it lacks, and the request parameters it does not support (model_profile.FLAGS / ENV / PARAMS)
        self.caps = engine_caps(self.engine, prof.family, grammar=self.grammars is not None, force=self.can_force,
                                vision=self.vision is not None, tool_tier=self.tool_tier is not None)
        for line in ignored_settings(prof.family, getattr(args, "given", None), getattr(args, "env0", None),
                                     caps=self.caps, args=args):
            print(line, flush=True)
        if not has_disk_cache(prof.family):
            args.disk_cache = ""  # (the start has said so: an idle server would wait --persist-idle, 120 s, for a save that saves nothing and not look at the cards' memory meanwhile)
        self.param_notes = ParamNotes(prof.family, self.caps)
        self.engine_bias = getattr(self.engine, "bias_mode", "")
        self.bias_vocab = int(self.engine.vocab() or prof.vocab_size or 0)  # [logit-bias] ids of a request's map are below it
        if self.bias_default.map and getattr(self.engine, "bias_mode", "") and max(self.bias_default.map) >= self.bias_vocab:
            raise EngineRefused(f"--logit-bias-file / QE_LOGIT_BIAS_FILE {self.bias_default.path}: token id "
                                f"{max(self.bias_default.map)} is outside the model's vocabulary ({self.bias_vocab})")
        for line in logit_bias.banner(self.bias_default, getattr(self.engine, "bias_mode", ""), self.param_notes.name):
            print(line, flush=True)
        # [gptoss-lows] gpt-oss's idle-chunk rules (pfidle L1 / L2); pf_pass: rows of one engine prefill pass (0: unknown)
        self.gptoss = prof.family == "gptoss"
        pc = getattr(self.engine, "prefill_chunk", None) if self.gptoss else None
        self.pf_pass = int(pc()) if pc is not None else 0
        if not self.can_force:
            print("thinking budget: not enforced (the engine has no grammar C API or the tokenizer no <think> "
                  "tokens): budgets are ignored and max_tokens may end inside <think>", flush=True)
        # how the template renders reasoning_effort (the key of a per-effort budget map; issue #4)
        probe = [{"role": "user", "content": "probe"}]
        self.effort_rules = getattr(self.tmpl, "effort_rules", None) or fmt.effort_rules or probe_rules(
            lambda e: self.tmpl.render([dict(m) for m in probe], None, enable_thinking=True, reasoning_effort=e),
            log=lambda m: print(m, flush=True))
        self.budget_map = BudgetMap.parse(getattr(args, "thinking_budget", 0))
        side = (env_str("QE_SIDE_EFFORT") or "low").strip().lower()
        if side not in ("0", "off") and formats.of_profile(prof).SIDE_EFFORT:
            print(f"Claude Code's requests that ask for no reasoning (one message, no tools): effort {side} (QE_SIDE_EFFORT=0: the session's)"
                  if side in KNOWN_EFFORTS + CLIENT_EFFORTS else f"[server] warning: QE_SIDE_EFFORT={side!r} is no effort: they keep the session's", flush=True)
        w = effort_warning(getattr(args, "reasoning_effort", None), self.effort_rules)
        if w:
            print(w, flush=True)
        if self.can_force:
            for line in budget_banner(self.budget_map, self.effort_rules):
                print(line, flush=True)
        from metrics import Metrics
        stats = os.path.expanduser(args.stats_file)
        self.metrics = Metrics(stats, args.served_name)
        # main agent thread detection (server/agents.py) and the scheduler's counters, both in /api/stats
        self.agents = Tracker(override=getattr(args, "main_agent_re", None))
        self.sched = {"pauses": 0, "backfills": 0}
        snap = self.metrics.snapshot
        version, build = version_info(getattr(self.engine, "lib_path", None))  # qetop / dashboard header
        # parallel mode of the engine (FLASH_PAR / the boot-time pick: mode, why, probe numbers)
        par_info = getattr(self.engine, "par_info", None)
        host_mem = getattr(self.engine, "host_mem", None)  # the host-RAM plan of the boot (src/common/memory_budget.h)
        graph_info = getattr(self.engine, "graph_info", None)  # cached CUDA graphs per card (FLASH_GRAPH_MB)
        def wrapped():
            base = snap()
            extra = dict(agents=self.agents.stats(), sched=dict(self.sched), loop_guard=self.guard_stats(),
                         parallel=par_info() if par_info else {"mode": "tp"},
                         host_memory=host_mem() if host_mem else {},
                         graphs=graph_info() if graph_info else {},
                         thinking=self.think_snapshot(), history_drops=self.drop_log.stats(),
                         steering=self.steer_stats(), version=version, build=build,
                         vision=self.vision_stats())
            if env_str("QE_REPLICA_PARENT"):  # [q4-mixrep] review M2: the router checks whose monitor answered
                extra["replica"] = {"id": env_str("QE_REPLICA_ID", "0"), "parent": env_str("QE_REPLICA_PARENT")}
            clash = base.keys() & extra.keys()  # a shadowed metrics key breaks the dashboards (see history_drops)
            assert not clash, f"/api/stats keys shadow metrics keys: {sorted(clash)}"
            return dict(base, **extra)
        self.metrics.snapshot = wrapped
        if args.metrics_port:
            self.metrics.serve(args.metrics_host, args.metrics_port)
        if env_str("QE_WARMUP", "1") != "0":  # pre-build decode graphs (no first-use stalls)
            # sampling mode: requests normally carry a temperature (Claude Code does), and the
            # server defaults sample too
            print(f"graph warm-up: {self.engine.warmup(greedy=self.sampling_defaults[True]['temperature'] <= 0):.1f}s", flush=True)
        if self.vision is not None and getattr(self.vision, "borrow", None) and len(args.devices.split(",")) == 4:
            # small cards: a pool that can never lend enough is said now, not after QE_VISION_WAIT_S; after the warm-up, which takes room too (#190)
            self.vision.room = self.vision.most_room()
            if self.vision.room is not None:
                print(f"vision encoder: WARNING cuda:{self.vision.dev.index or 0} has at most {self.vision.room / 2**20:.0f} MiB for an image, the "
                      f"largest needs {self.vision.most_bytes() / 2**20:.0f}: larger images are refused (free VRAM on that card, or a smaller "
                      "--max-image-pixels)", flush=True)
        self.jobs_ref, self.starting, self.in_start = ([], []), None, False  # in_start: from the first call of a start or a prompt to the next step of a reply
        if hasattr(self.vision, "serve") and not prof.is_glimmer:  # [media] Mistral 5: what it does once the engine is there (more cards, the weights read ahead)
            self.vision.serve(self.engine, len(args.devices.split(",")), self.too_long,
                              lambda: 2 if self.jobs_ref[0] else 1 if self.jobs_ref[1] or self.starting is not None else 0, self.quiet,
                              lambda: self.in_start and (any(self.jobs_ref) or self.starting is not None))
        self.engine.set_concurrent(True)
        self.cv = threading.Condition()
        self.queue = []
        self.stopping = False  # SIGTERM / SIGINT: requests end with an error event (stop_requests)
        self.ctrl = []  # (fn, done event) run by the scheduler thread when nothing is generating
        self.n_faults = 0  # engine NaN guard faults seen (faults())
        self.cur_slot = -1
        self.dirty = False  # slots changed since the last persist
        self.hb, self.hb_what, self.hb_limit = time.monotonic(), "start", HANG_S  # scheduler heartbeat (_hang_monitor)
        self.jobs_ref = ([], [])  # the scheduler's (active, prefills), for the hang monitor
        self.retry_q = []  # (time, job, retry_gen): starts refused after admission (see _loop)
        self.retry_gen = 0  # +1 whenever a sequence or a prefill ends: the refused starts try again
        self.starting = None  # the job inside begin_start (hang monitor)
        self.asked_at = float("-inf")  # the last request that came or was open (quiet)
        self.decoding = set()  # events of the requests whose files are being decoded (video.LEFT)
        self.engine.set_exit_hook(self._on_engine_exit)
        threading.Thread(target=self._loop, daemon=True).start()
        if HANG_S > 0:
            threading.Thread(target=self._hang_monitor, daemon=True).start()
        self.heads = None  # [srv-read-ahead] the system parts of the last conversations, read again while nobody asks
        if prof.defaults.get("read_ahead") and env_str("QE_READ_AHEAD", "1") != "0":
            self.heads = read_ahead.ReadAhead(self, read_ahead.path_of(args.model, formats.of_profile(prof).name), self.bias_vocab)
            self.heads.start()
        if hasattr(self.vision, "serve") and prof.is_glimmer:  # [gl15-video-cards] the tower's weights, read while nobody asks
            self.vision.serve(self.quiet)

    def quiet(self):
        """[media] Time for work behind the start: nothing is open, nobody has asked for anything for QUIET_S, and the system parts are read again (Mistral 5, read_ahead)"""
        try:
            if self.queue or self.retry_q or any(self.jobs_ref) or self.starting is not None:
                self.asked_at = time.monotonic()
            return time.monotonic() - self.asked_at >= QUIET_S and not self.ctrl and not (self.heads is not None and self.heads.todo)
        except AttributeError:  # (the start is not through)
            return False

    def idle_budget(self, budget, busy, prefills, adm):
        """The rows of the next prefill call: the larger idle chunk when nothing decodes (see the rules below), else
        `budget` (--prefill-chunk)."""
        idle = self.args.prefill_chunk_idle
        # the larger idle batch when nothing decodes: one prompt and nothing waiting, or several sharing it; on
        # 2 cards (pass_bound: a pass costs ~0.6 s of PCIe expert copies whatever its rows) also while requests
        # wait (8 x 16K burst 3.0K -> 4.4K tok/s; 3 cards: no gain)
        # gpt-oss (review pfidle L2): a queued request that can never cut in (larger than any cut-in: it waits for the
        # whole prompt anyway) does not take the idle chunk away from it (2,048-row calls slowed both). One that may cut
        # in later (the fairness gap after a cut-in: review lows M1) keeps the small chunk, as before. (pick_next only
        # reads the queue here; the engine thread is its only remover.)
        gpo = getattr(self, "gptoss", False)
        waiting = bool(self.queue)
        if waiting and gpo and not adm.pick_next(time.time(), prefills):
            cut = max(adm.pre_max or 0, adm.short if adm.qa_cut else 0)
            waiting = any(j.est is None or j.est <= cut for j in list(self.queue))
        if idle > budget and not busy and ((len(prefills) == 1 and not waiting) or
                                           (adm.multi and (len(prefills) >= 2 or adm.pass_bound))):
            budget = idle
            if gpo and self.pf_pass > 0 and budget > self.pf_pass:
                # a call splits into the fewest equal engine passes: keep it a multiple of the engine's chunk
                # where that is cut below the idle chunk (no P2P without host lanes, low pinned RAM: pfidle L1)
                budget = budget // self.pf_pass * self.pf_pass
        return budget

    def count_refills(self):
        """[dsv4-rel8-refill] (qetop review L2) re-prefills the engine ran inside its last call (DSV4: a switch to a
        conversation whose K/V left the archive) are prefill: their tokens and seconds go to the prefill counters of
        /api/stats (the count and totals: engine.dsv4.refills). Other engines have no take_refills: nothing."""
        f = getattr(self.engine, "take_refills", None)
        ev = f() if f is not None else None
        if not ev:
            return
        m = self.metrics  # (server/metrics.py stays as it is: its session counters under its lock)
        try:
            with m.lock:
                for _slot, n, dt, in_pf in ev:  # (review rel8 L3: a redo inside a prompt's prefill: its time is in
                    m.session["prefill_tokens"] += n  # that prefill's already, only the extra tokens count)
                    if not in_pf:
                        m.session["prefill_s"] += dt
                    m.cur["pre"] += n
        except Exception as ex:
            print(f"[stats] re-prefill counters: {ex!r}", flush=True)

    def call_limit(self, kind, slots=()):
        """[dsv4-rel8-hang] the hang deadline of the next engine call (None: QE_HANG_S). An engine whose calls can prefill
        a whole prompt or re-prefill a conversation (DSV4) says how many tokens the call may prefill; the others: None."""
        f = getattr(self.engine, "call_tokens", None)
        n = f(kind, slots) if f is not None else 0
        return HANG_S + n / HANG_PREFILL_TPS if n > 0 and HANG_S > 0 else None

    def beat(self, what, limit=None):
        """Scheduler heartbeat. limit: the hang deadline until the next beat (a known long operation, e.g. the disk
        persist), else HANG_S."""
        self.hb, self.hb_what, self.hb_limit = time.monotonic(), what, limit or HANG_S

    def fail_open(self, ex):
        """Every open request (queued, waiting for a retry, starting, prefilling, generating) ends with `ex` now, without
        an engine call and without the scheduler's lock (the engine or the scheduler is the stuck part; the process
        exits next). Twice, a moment apart: a request that was being queued during the first pass."""
        for k in range(2):
            active, prefills = self.jobs_ref
            for j in list(active) + list(prefills) + list(getattr(self, "parked_ref", [])) + list(self.queue) + \
                    [r[1] for r in self.retry_q] + \
                    ([self.starting] if self.starting is not None else []):
                if not j.finished:
                    j.error, j.finished = ex, True
                    j.done.set()
            if k == 0:
                time.sleep(0.2)

    def vision_stats(self):
        """[i127-vision-oom] /api/stats vision: encodes, CUDA errors, recoveries, requests refused while broken, the state"""
        if self.vision is None:
            return {}
        h = dict(self.vision._health())
        h["mode"] = "on demand" if getattr(self.vision, "ondemand", False) else "resident"
        h["floored"] = getattr(self.vision, "n_floored", 0)  # [vision-floor] images upscaled to the floor (review point 2)
        return h

    def _on_engine_exit(self, reason):
        """The engine ends the process (a stall seen by its run() monitor, a CUDA error, a failed check): the open
        requests get an error event first (engine thread, bounded by QE_EXIT_HOOK_S)."""
        self.stopping = True
        print(f"[fatal] the engine is ending the process ({reason or 'fatal error'}): the open requests end with an "
              f"error", flush=True)
        self.fail_open(SequenceFault(f"{reason or 'fatal error'}; the server restarts"))  # (the API adds "engine error:")
        time.sleep(2.0)  # the error events reach the clients

    def _hang_monitor(self):
        """No scheduler heartbeat for HANG_S seconds: an engine call does not return (a worker stuck in the driver, a
        stalled GPU). The requests end with an error, new ones are refused and a hard exit is armed first; then the
        Python and native stacks and the GPUs' state are logged (bounded), and the server exits (75) so it is
        restarted, instead of hanging silently (issue #3). Also during a shutdown (SIGTERM), with twice the deadline."""
        while True:
            time.sleep(2.0)
            age = time.monotonic() - self.hb  # monotonic: a wall-clock step (NTP) is no hang
            limit = self.hb_limit * (2 if self.stopping else 1)
            if age < limit:
                continue
            t_hang = time.monotonic()
            # 1. no new work, every open request gets its error now (no engine call: the engine is the stuck part;
            # no lock: the stuck scheduler may hold self.cv), and the hard exit is armed before any diagnostics
            self.stopping = True
            hard_exit_guard(QE_HANG_DIAG_S + 3.0)
            what = self.hb_what
            print(f"[hang] the scheduler has not advanced for {age:.0f} s (deadline {limit:.0f} s, QE_HANG_S {HANG_S:.0f}); "
                  f"last: {what}. The open requests end with an error; stacks follow (at most {QE_HANG_DIAG_S:.0f} s), "
                  f"then the server exits (75).", flush=True)
            self.fail_open(SequenceFault(f"engine hang: no progress for {age:.0f} s (last: {what}); the server restarts"))
            # 2. diagnostics, each bounded by what is left of QE_HANG_DIAG_S
            def left():
                return QE_HANG_DIAG_S - (time.monotonic() - t_hang)
            try:
                faulthandler.dump_traceback(all_threads=True)
                native_stacks(timeout=max(1.0, left() - 10.0))
                if left() > 2.0:
                    out = run_bounded(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,pstate",
                                       "--format=csv,noheader"], min(10.0, left() - 1.0))
                    if out is not None:
                        print(f"[hang] nvidia-smi: {out.strip()}", flush=True)
            except Exception as e2:
                print(f"[hang] diagnostics: {e2!r}", flush=True)
            # 3. the error events reach the clients (at least 3 s after they were set), then exit
            time.sleep(max(0.0, min(3.0 - (time.monotonic() - t_hang), left())))
            hard_exit(75)

    tower_on = False  # [gl15-video-cards] images were handed to the engine's tower: the scheduler gives it slices of time until it says that it has none left

    def tower_slice(self):
        """A slice of time for the tower: it has more to do"""
        if self.vision is None or "qe_vision_work" not in self.engine.fns:
            return False
        try:
            return self.engine.lib.qe_vision_work(self.engine.h) == 1
        except Exception as ex:
            print(f"vision: no slice for the tower ({ex!r})", flush=True)
            return False

    def tower_look(self):
        """Once a second, and when a start finds no room: work of the tower that nobody drives, a pass whose prompt was cancelled, goes on to its end, and its memory goes back"""
        if not self.tower_on and self.tower_slice():   # (never set to False here: a hand-over during the call sets it)
            self.tower_on = True

    def tower_wake(self):
        """Any thread: pairs of a video are in the engine's hands"""
        self.tower_on = True
        with self.cv:
            self.cv.notify()

    async def prompt_async(self, messages, *a, req=None, counts=False, **k):
        """prompt() for the HTTP routes (they run on the event loop): a request with image parts, while vision is on, is
        rendered in a worker thread, since the encode (0.3-1.5 s) and the encoder's wait for pool pages (Mistral 5: up to
        QE_VISION_WAIT_S) would hold every other stream and /health meanwhile. So is a text request that brings much new text
        (200K tokens: 0.3 s), in threads of its own (image requests can wait in the common ones for minutes). A turn of a known
        conversation stays inline: a few ms, less than the way through a thread can cost while another one has the GIL. The state
        prompt() shares is under its locks (history.lock, agents.lock, seg_lock, vision_lock, those of the formats)."""
        messages = Generator.known(self, messages)
        if self.vision is not None and any(isinstance(m.get("content"), list) and
                                           any(isinstance(p, dict) and p.get("type") in ("image", "video") for p in m["content"])
                                           for m in messages):
            def prompt():  # (to_thread takes the context along, a copy: what is set here stays here)
                LONG_POOL.set(getattr(self, "long_texts", None))
                return self.prompt(messages, *a, **k)
            if req is None:
                return await asyncio.to_thread(prompt)
            # [gl15-video-cards] a client that leaves while its video is decoded (minutes for a long one): the thread sees it between two frames (features/video.py)
            from features import video
            left = threading.Event()
            self.decoding.add(left)
            if self.stopping:
                self.end_decoding()

            async def watch():
                try:
                    while True:
                        if (await req.receive()).get("type") == "http.disconnect":
                            left.set()
                            return
                        await asyncio.sleep(0.05)
                except Exception:  # (no receive channel: no watch)
                    return
            token, only, w = video.LEFT.set(left), video.COUNTS.set(counts), asyncio.ensure_future(watch())
            try:
                return await asyncio.to_thread(prompt)
            finally:
                self.decoding.discard(left)
                video.LEFT.reset(token)
                video.COUNTS.reset(only)
                w.cancel()
        if history.THREAD and history.new_text(messages) > history.MUCH_NEW:
            return await asyncio.get_running_loop().run_in_executor(self.readers, partial(self.prompt, messages, *a, **k))
        return self.prompt(messages, *a, **k)

    def known(self, messages):
        """The messages with the kept objects for those that came before (core/history.py). Kept ones: as they are"""
        hist = getattr(self, "history", None)
        return messages if hist is None or not messages or messages[0].__class__ is history.Msg else hist.known(messages)

    @contextlib.contextmanager
    def asked(self, messages):
        """known() for a request of the HTTP routes while its prompt is made. Refused or failed: nothing that it brought is kept (core/history.py forget); HTTP 503 and
        a client that left: it may come again. Then accept(), or forget() if it is too long"""
        hist = getattr(self, "history", None)
        if hist is None or not messages:
            yield messages
            return
        kept = hist.known(messages, wait=True)
        try:
            yield kept
        except BaseException as ex:
            if isinstance(ex, Exception) and getattr(ex, "status", 400) != 503:
                hist.forget(kept)
            else:
                hist.accept(kept, history.LATER)
            raise

    def accept(self, kept, ok=history.ACCEPTED):
        if getattr(self, "history", None) is not None:
            self.history.accept(kept, ok)

    def forget(self, kept):
        if getattr(self, "history", None) is not None:
            self.history.forget(kept)

    def prompt(self, messages, tools, kw, meta=None, track=False, guard_on=True, guard_think=True):
        """Returns (ids, affinity): affinity = hash of the system prompt, so the main agent and
        each kind of subagent keep returning to their own sequence slot. ids.hint = position of
        the first user turn (end of the system part). track: a generation request (not a token
        count): the main-thread tracker sees it (meta: the request's metadata, its session id). guard_think: a guarded
        turn may be generated with reasoning on (kw["enable_thinking"] is then set True: the caller's parser follows
        it; False for structured output, constrained from the first token)."""
        self.asked_at = time.monotonic()
        info, hist, ahead = None, getattr(self, "history", None), getattr(self, "heads", None) if track else None
        if ahead is not None:
            ahead.request()
        messages = asked = Generator.known(self, messages)
        if track:
            try:
                info = self.agents.observe(messages, tools, meta, system_of(messages)[1])
            except Exception as ex:  # monitoring / priority only: never fail a request for it
                print(f"agents: {ex!r}", flush=True)
        # (before the images are rewritten: without vision they become one fixed text, not a repeated result)
        guard = self.loop_check(messages, info) if track and guard_on else None
        images, again = [], set()  # again: those behind the last reply: a url among them is read, whether it is known or not
        last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)

        def shown(m, new):  # image and video parts in prompt order -> placeholders (+ their sources)
            if not isinstance(m.get("content"), list):
                return m
            before = len(images)
            for p in m["content"]:
                if p.get("type") == "video":
                    if not getattr(self.vision, "video", False):
                        raise no_video(p.get("_as", "video"), getattr(self.vision, "no_video", ""))
                    images.append((p["_src"], p.get("fps"), p.get("max_frames")))
                elif p.get("type") == "image" and self.vision is not None:
                    images.append(p["_src"])
            again.update(range(before, len(images)) if new else ())
            return history.once(m, "shown", lambda: dict(m, content=[
                {"type": "video"} if p.get("type") == "video" else p if p.get("type") != "image" else {"type": "image"} if self.vision is not None else
                {"type": "text", "text": "[image omitted: this server runs without vision]"} for p in m["content"]]))
        messages = [shown(m, i > last) for i, m in enumerate(messages)]
        plain, kw0 = messages, dict(kw)  # (a note that would not fit: the turn goes without it, below)
        if guard and self.args.loop_guard_note and not guard["human"]:  # the repeated results tell it it is looping
            messages, guard["note"] = loop_guard.add_note(messages, guard["turns"], guard["distinct"])

        def build(messages, tools, kw):
            messages = self.clean_history(messages, info, track)
            mk = getattr(self, "marks", None)

            def in_order():
                t = canonical_tools(tools) if getattr(self.args, "sort_tools", 1) else tools
                return t, mk.protect(t) if mk is not None else t
            tools, r_tools = hist.of_tools(tools, in_order) if hist is not None else in_order()
            r_msgs = mk.protect_messages(messages) if mk is not None else messages
            # the model's own render rules (formats/<format>.py render: efforts, thinking off, the loop guard's thinking turn)
            text = formats.of_profile(self.profile).render(self, r_msgs, r_tools, kw, guard, guard_think)
            sys_txt, affinity = system_of(messages)
            label = "main agent" if info is not None and info.main else "chat" if not messages else history.once(
                messages[0], "label", lambda: agent_label(sys_txt, messages), (next((m for m in messages if m.get("role") == "user"), None),))
            if env_str("QE_DUMP_PROMPTS"):
                d = env_str("QE_DUMP_PROMPTS")
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{time.time():.3f}.txt"), "w") as f:
                    f.write(mk.restore(text) if mk is not None else text)
            ids = self.encode(text, tools)
            if getattr(self.profile, "is_dsv4", False):  # [dsv4-rel6-xprefix] the shared part: the system message with the tools
                ids.hint = 0 if (self.args.tier_reset or self.args.no_prefix_share) else \
                    self.tmpl.system_hint(r_msgs, r_tools, kw, ids, self.encode)
            return ids, label, affinity

        try:
            ids, label, affinity = build(messages, tools, kw)
        except jinja2.TemplateError as ex:  # the template's own checks (no messages, an unknown role, ...): HTTP 400
            raise InputError(f"the chat template refused the messages: {ex}") from ex
        except TypeError as ex:  # [gptoss-rel1-parts] gpt-oss's template joins strings: a message field of another type
            if not getattr(self.profile, "is_gptoss", False):
                raise
            print(f"[server] gpt-oss: render TypeError (HTTP 400): {traceback.format_exc(limit=3)!r}", flush=True)  # (review rel1 L14)
            raise InputError(f"the chat template could not render the messages (a field of an unexpected type): {ex}") from ex
        raw = []  # the request's images, read once

        def finish(ids, label):  # the GLM system-part hint, the labels, the image tokens
            if getattr(self.profile, "is_gptoss", False) and (self.args.tier_reset or self.args.no_prefix_share):
                ids.hint = 0  # [srv-gptoss-cache] no shared system-part snapshot
            if getattr(self.profile, "is_inkling", False):  # [ink-srv-capi] the system part (tools, system, effort)
                u = self.tok.token_to_id("<|message_user|>")
                ids.hint = ids.index(u) if u is not None and u in ids else 0
            end = formats.of_profile(self.profile).system_end(self.tok, ids)
            if end is not None:
                ids.hint = end
            if self.profile.is_glm:
                ids.hint = 0  # (encode()'s Qwen rule would match a literal "<|im_start|>user" inside the text)
                # GLM: one segment (no <|im_start|>); the end of the system part = the first <|user|> token (round 18: the
                # engine keeps a prefix snapshot there, shared by conversations with the same system prompt and tools)
                u = self.tok.token_to_id("<|user|>")
                if u is not None:
                    try:
                        ids.hint = ids.index(u)
                    except ValueError:
                        pass
            ids.label, ids.agent, ids.guard = label, info, guard
            if images:
                from features.vision_input import VisionUnavailable, load_image_bytes
                t0, films = time.time(), sum(isinstance(s, tuple) for s in images)
                what = "image input" if not films else "video input" if films == len(images) else "image or video input"
                try:
                    if getattr(self.vision, "parallel", False):  # [media] it knows its sources
                        exp, emb, rope3, delta = self.vision.expand_sources(id_array(ids), images, again)
                        again.clear()  # (rendered a second time: the same pictures)
                    else:
                        raw[:] = raw or [load_image_bytes(s) for s in images]
                        with self.vision_lock:
                            exp, emb, rope3, delta = self.vision.expand(list(ids), raw)
                except InputError:
                    raise
                except VisionUnavailable as ex:  # [i127-vision-oom] the encoder failed on the device and did not recover
                    raise VisionDown(f"{what}: {ex}") from ex
                except Exception as ex:  # undecodable base64 / not an image / URL not reachable / placeholder mismatch
                    raise InputError(f"{what}: {ex}") from ex
                hint, at, own = ids.hint, ids.at, ids.own
                ids = Ids(exp if isinstance(exp, list) else exp.tolist())
                if not isinstance(exp, list):
                    ids.keep(exp)
                ids.hint, ids.mm, ids.label, ids.agent, ids.guard = hint, (emb, rope3, delta), label, info, guard
                ids.at, ids.own = at, own
                ids.img = (len(images), emb.shape[0])
                told = getattr(self.vision, "told", "")
                print(f"{len(images)} image(s): {emb.shape[0]} tokens, encoded in {time.time() - t0:.2f}s{told and f' ({told})'}", flush=True)
            return ids

        ids = finish(ids, label)
        if guard and guard.get("note") and self.too_long(ids):
            # the note would push the prompt over the context (review L6): the guarded turn goes without it (reasoning
            # and penalty stay), rendered again from the client's own messages (checked with the image tokens)
            kw.clear()
            kw.update(kw0)
            guard.pop("think", None)
            guard["note"] = False
            print(f"loop guard: the note would make the prompt {len(ids)} tokens, over the context: left out", flush=True)
            ids, label, affinity = build(plain, tools, kw)
            ids = finish(ids, label)
        for m in asked:  # (history.new_text: until here the same messages in another request are as new as in this one)
            if m.__class__ is history.Msg:
                m.made["ready"] = (), True
        if ahead is not None:
            ahead.seen(ids)
        return ids, affinity

    def loop_check(self, messages, info):
        """Cross-turn loop guard (server/loop_guard.py): None, or the guard of this request's turn."""
        a = self.args
        if getattr(a, "loop_guard_turns", 0) <= 0:
            return None
        try:
            st = loop_guard.state(messages)
        except Exception as ex:  # a guard must never fail a request
            print(f"loop guard: {ex!r}", flush=True)
            return None
        k = st["turns"]
        if k >= loop_guard.WINDOW:
            st = dict(st, total=self.guard_total(st, getattr(getattr(info, "conv", None), "id", None)))
        # a human just spoke: guarded at once, unless the turn before had human text too (a client that adds text after
        # every result: the back-off then holds, review 2 L2)
        human_now = st["human"] and not st.get("human_prev")
        if k < a.loop_guard_turns or not (human_now or loop_guard.due(st, a.loop_guard_turns)):
            return None
        # the human just spoke (maybe "run it again"): only think first, no penalty, no note
        pres = 0.0 if human_now else a.loop_guard_penalty if k < 2 * a.loop_guard_turns else max(a.loop_guard_penalty, 2.0)
        conv = getattr(getattr(info, "conv", None), "id", None)
        sess = getattr(getattr(info, "session", None), "key", "") or ""
        return {"turns": k, "distinct": st["distinct"], "human": human_now, "presence": pres, "conv": conv,
                "session": sess[2:10], "main": bool(getattr(info, "main", False))}

    def guard_total(self, st, conv):
        """The turn count due() keys on past the window (review 2 L3): the history's own, while it grows; a client that
        keeps only its last turns sends the same count on every turn, so a repeat of the same stretch at the same count
        adds one (a re-sent identical request counts as a turn too). Bounded: the last 256 stretches."""
        key = (conv, st.get("key"))
        with self.seg_lock:
            seen = self.guard_seen.get(key)
            n = seen[1] + 1 if seen is not None and seen[0] == st["total"] else 0
            self.guard_seen[key] = (st["total"], n)
            self.guard_seen.move_to_end(key)
            while len(self.guard_seen) > 256:
                self.guard_seen.popitem(last=False)
        return st["total"] + n

    def guard_note(self, guard):
        """A guarded turn starts: warning line, diag log, /api/stats (qetop)."""
        ev = {"t": time.time(), "turns": guard["turns"], "conversation": guard["conv"], "session": guard["session"],
              "main": guard["main"], "presence": guard["presence"]}
        with self.seg_lock:
            self.guards["triggers"] += 1
            self.guards["recent"] = (self.guards["recent"] + [ev])[-8:]
        print(f"WARNING loop guard: conversation {guard['conv']} (session {guard['session'] or '-'}) repeated the "
              f"same turns {guard['turns']} times ({guard['distinct']} different): next turn with presence penalty "
              f"{guard['presence']:.2f} on the repeated reply ({guard.get('seed', 0)} tokens), lookup drafts off"
              f"{', note appended to the tool result' if guard.get('note') else ''}"
              f"{', reasoning on (budget %d)' % guard['think'] if guard.get('think') else ''}"
              f"{', after a human message' if guard.get('human') else ''}", flush=True)
        diag("LOOP_GUARD", f"conversation {guard['conv']} session {guard['session']} turns {guard['turns']} "
             f"distinct {guard['distinct']} presence {guard['presence']:.2f} note {int(bool(guard.get('note')))} "
             f"think {guard.get('think', 0)} human {int(bool(guard.get('human')))}")

    def steer_stats(self):
        """/api/stats steering: loaded vector names, the default, and the vectors dropped at start (with the reason)"""
        st = getattr(self, "steer", None) or {}
        return {"enabled": bool(st.get("vectors")), "default": st.get("default"), "default_active": st.get("default") is not None,
                "vectors": [v.get("name") for v in st.get("vectors", [])], "dropped": st.get("dropped", [])}

    def pf_progress(self, jobs, others=()):
        """Live prefill progress for /api/stats (qetop, dashboard), after each prefill chunk / shared batch: the prompt rows
        computed so far (prefill_tok), the rows to compute (prefill_total), the rate since the prefill began (prefill_tps,
        as prefill_done counts it, which overwrites them with the final numbers). Before, the prefill row had only its
        elapsed time until the whole prompt was done. One prefill_pos read per prompt per chunk; never raises. others:
        the other prompts in flight, whose rate only decays while they wait (no engine read: Flash-Next pf_of ignores
        the slot without the batch API)."""
        m, now = self.metrics, time.time()
        for j in others:
            if any(j is k for k in jobs):
                continue
            try:
                with m.lock:
                    x = m.jobs.get(id(j))
                    if x is not None and x.get("state") == "prefill" and "prefill_total" in x:
                        x["prefill_tps"] = x["prefill_tok"] / max(now - x["t_p"], 1e-6)
            except Exception:
                pass
        for j in jobs:
            try:
                pos = self.engine.prefill_pos(j.slot)
                if pos <= getattr(j, "pf0", 0):  # done (-1: finish_start counts it), or no rows yet (Flash-Next mode B
                    continue  # moves them only at its finish): the row keeps its elapsed time
                p0 = getattr(j, "pf0", 0)
                j.pf_pos = pos
                with m.lock:
                    x = m.jobs.get(id(j))
                    if x is None or x.get("state") != "prefill":
                        continue
                    done = max(pos - p0, 0)
                    x["prefill_tok"], x["prefill_total"] = done, max(len(j.ids) - p0, 0)
                    x["cached"] = p0  # (0 until prefill_done before: a prompt served from the archive looked uncached)
                    x["prefill_tps"] = done / max(now - x["t_p"], 1e-6)
            except Exception:
                pass

    @staticmethod
    def rows_read(jobs, finished):
        """Prompt rows that the last pass computed for these prompts (pf_progress left the engine's position in j.pf_pos). The rest
        of a finished one: rows_left, when the engine has said how much came from the cache"""
        n = 0
        for j in jobs:
            p0 = getattr(j, "pf0", 0)
            if j in finished or p0 <= 0 and (getattr(j, "est", None) or len(j.ids)) < len(j.ids):
                continue  # (the second: DSV4 and GLM start at position 0 also behind cached rows, which are not read)
            now = max(getattr(j, "pf_pos", 0), p0)
            n += max(now - max(getattr(j, "pf_read", 0), p0), 0)
            j.pf_read = now
        return n

    @staticmethod
    def rows_left(j):
        return max(len(j.ids) - max(getattr(j, "pf_read", 0), getattr(j, "pf0", 0), getattr(j, "reused", 0) or 0), 0)

    def guard_stats(self):
        with self.seg_lock:
            return {"turns": getattr(self.args, "loop_guard_turns", 0), "triggers": self.guards["triggers"],
                    "recent": list(self.guards["recent"])}

    def clean_history(self, messages, info=None, track=False):
        """Model-specific history fixes before the template (--merge-system, --drop-empty-turns). track: a
        generation request (info: the agent tracker's view of it); the HF #50 drop is logged once per
        conversation and again only when its count grows."""
        # [srv-gptoss] gpt-oss: reasoning -> thinking, tool arguments as objects; [ink-srv-capi] Inkling: text parts,
        # reasoning_content, arguments as objects (the prompt side of the format: by the model profile)
        messages = formats.of_profile(self.profile).prepare(messages)
        if self.args.merge_system:
            messages = merge_leading_system(messages)
        if self.args.drop_empty_turns:
            messages, n = drop_empty_turns(messages)
            if n and track:
                conv = getattr(getattr(info, "conv", None), "id", None)
                if conv is not None:
                    key, who = ("conv", conv), f"conversation {conv}"
                else:  # no tracker conversation (--main-agent-re): the conversation's root (system + first user)
                    root = json.dumps(messages[:2], sort_keys=True, default=str)
                    key = ("root", hashlib.blake2b(root.encode(), digest_size=8).hexdigest())
                    who = f"conversation {key[1][:8]}"
                sess = (getattr(getattr(info, "session", None), "key", "") or "")[2:10]
                prev = self.drop_log.note(key, n)
                if prev is not None:
                    print(f"history: {who}{f' (session {sess})' if sess else ''}: the client's history has {n} "
                          f"assistant turn(s) with reasoning only{f' (was {prev})' if prev else ''}; left out of "
                          f"the prompt (HF #50, --drop-empty-turns 0 keeps them)", flush=True)
        return messages

    def own_ids(self, seg, nxt, made, tools):
        """The tokens of the one of `made` (Replies to one and the same prompt) that the client sent back as seg; None: it sent
        something else. The model may write a word in other pieces than the tokenizer, and a client writes the arguments of a call
        anew (another order, defaults added): what counts is the content. All or nothing: the engine goes on from the end of a
        reply, a reply that is the same up to some place saves nothing. nxt: what stands behind it. Of several with this content
        the one that has stood in front of nxt before, so a conversation keeps its tokens; else the latest."""
        k, n, sent, b = hash(seg), hash(nxt), None, None
        for r in reversed(made):
            if n in r.after and r.same.get(k):
                return r.ids
        mk, content = self.marks, formats.active().reply_content
        for r in reversed(made):
            if k not in r.same:
                # (a reply that ended inside a character: the client never got the rest of it, as Detok.flush)
                if sent is None:
                    sent = mk.restore(seg)
                same = self.tok.decode(list(r.ids), skip_special_tokens=False).rstrip("\ufffd") == sent
                if not same and content is not None:
                    if b is None:
                        tags = re.compile("|".join(re.escape(unmark(x)) for x in mk.out.values()))
                        b = content(mk.restore(tags.sub(lambda m: mark(m.group()), escape_out(seg))))
                    a = content(Detok(self.tok, mk.out)._dec(list(r.ids)).rstrip("\ufffd"))
                    same = a is not None and b is not None and same_reply(a, b, tools)
                r.same[k] = same
            if r.same[k]:
                r.after.add(n)
                return r.ids
        return None

    def encode(self, text, tools=None):
        """Tokenize chat text segment by segment (each starts with <|im_start|>, an atomic special
        token, so the result equals tokenizing the whole text) with a cache: every turn of a long
        conversation only tokenizes its new messages (84K tokens: ~85 ms -> <1 ms). A segment with
        content markers (sentinels, see prompt()) is tokenized with those markers as plain text.
        Of a prompt that goes on from a kept one only the part behind it is looked at: putting 200K ids together from
        130 cached segments took 5-9 ms of every turn.
        With a cut every reply of the history is a segment of its own: the server's own reply to exactly this prompt (the hash of
        all tokens in front of it) keeps the tokens the model wrote (own_ids; tools: the request's)."""
        ids, arr = Ids(), array.array("i")
        replies = getattr(self, "replies", None)
        mk = getattr(self, "marks", None)
        kept = getattr(self, "kept_prompts", None)
        with self.seg_lock:
            sm = getattr(self, "seg_mark", "<|im_start|>")
            cut, opens = getattr(self, "seg_cut", None), getattr(self, "seg_opens", False)
            whole, used, at0 = text, None, 0
            h, h_end, own = hashlib.blake2b(digest_size=16) if cut else None, None, []
            if kept:  # the longest one this text starts with
                # (without a cut a kept text ends in front of a segment: the new one must have a segment begin there too, or the tokens would run over the border)
                used = max((k for k in kept if text.startswith(k[0]) and (cut or len(text) == len(k[0]) or text.startswith(sm, len(k[0])))), key=lambda k: len(k[0]), default=None)
                if used is not None:
                    at0, ids, arr = len(used[0]), Ids(used[1]), used[2][:used[4]]
                    del ids[used[4]:]
                    ids.hint = used[3]
                    if cut:
                        h, own = used[5].copy(), list(used[1].own)
                    text = text[at0:]
            # where this prompt can be cut for the next turn: behind the last special token before the reply, else in front of
            # the last segment. Both are borders of a segment below, so the ids of the two parts are those of the whole
            end = max((whole.rfind(c) + len(c) for c in cut if c in whole), default=0) if cut else 0
            end, n_end, pos = end or max(whole.rfind(sm), 0), 0, at0

            def segs():
                for i, part in enumerate(text.split(sm)):
                    seg = part if i == 0 else sm + part
                    # the prompt's last part has no reply yet: cut in front of the reply, else the next turn, which has one,
                    # would tokenize the whole part (a file of 200K tokens: 0.26 s) a second time
                    # (marker texts of the request are sentinels here: what is found is the template's own)
                    # (opens: the cut is the head of an assistant turn right behind seg_mark; the turn's later messages have the same head)
                    at = max((len(sm + c) for c in cut if i and part.startswith(c)) if opens else (seg.rfind(c) + len(c) for c in cut if c in seg), default=0) if cut else 0
                    if at:
                        yield seg[:at]
                    yield seg[at:]
            parts = list(segs())
            Generator.read_ahead(self, parts, mk)
            for k, seg in enumerate(parts):
                if pos == end:
                    n_end, h_end = len(ids), h.copy() if cut else None
                if not seg:
                    continue
                pos += len(seg)
                at, t, prot = h.digest() if cut and replies else None, None, mk is not None and SENT in seg
                made = replies.get(at) if at is not None else None
                if made:
                    own.append(at)
                    try:
                        t = self.own_ids(seg, parts[k + 1] if k + 1 < len(parts) else "", made, tools)
                    except Exception as ex:  # (never fail a request for it, and never print what it was about)
                        print(f"look-up of own replies: {type(ex).__name__}, the reply is read as the client sent it", flush=True)
                if t is None:
                    t = self.seg_cache.get(seg)
                    if t is not None:
                        self.seg_cache.move_to_end(seg)
                if t is None and seg.startswith("<|im_start|>assistant"):
                    t = self.gen_turns.get(turn_key(mk.restore(seg) if prot else seg))
                    if t is not None:
                        t = list(t) + self.im_end_nl if seg.endswith("<|im_end|>\n") else None
                    if t is not None:
                        self.seg_cache[seg] = t = array.array("i", t)
                        self.seg_bytes += sys.getsizeof(seg) + 4 * len(t)
                if t is None:
                    t = array.array("i", mk.encode_segment(seg) if prot else text_ids(self.tok, seg))
                    self.seg_cache[seg] = t
                    self.seg_bytes += sys.getsizeof(seg) + 4 * len(t)
                    # (ten agents of 400K tokens are 4M: with the former limit of 2M every turn tokenized its whole
                    # conversation again, 0.4 s per 400K under this lock; 4 bytes per token beside the text)
                    while self.seg_bytes > SEG_BYTES and len(self.seg_cache) > 1:
                        txt, old = self.seg_cache.popitem(last=False)
                        self.seg_bytes -= sys.getsizeof(txt) + 4 * len(old)
                # (harmony, segments at <|start|>: the system and developer messages end at the first user message)
                if not ids.hint and (seg.startswith("<|im_start|>user") or (sm == "<|start|>" and seg.startswith("<|start|>user"))):
                    ids.hint = len(ids)
                ids.extend(t)
                arr.extend(t)
                if cut:
                    h.update(t)
            if pos == end:
                n_end, h_end = len(ids), h.copy() if cut else None
            if cut:
                ids.at, ids.own = h.digest(), own
                for at in own:  # in use, all of them: the oldest replies of a long conversation must not go first
                    if at in replies:
                        replies.move_to_end(at)
            if kept is not None:
                if used is not None:  # (gone already: another prompt went on from it while read_ahead had let go of the lock)
                    kept[:] = [k for k in kept if k is not used]
                # (the lists themselves with the number of ids that belong to the text: nobody changes a prompt's ids)
                kept += [(whole[:end], ids, arr, ids.hint, n_end, h_end)] if n_end and end > at0 else [used] if used is not None else []
                del kept[:-PROMPTS_KEPT]
                while len(kept) > 1 and sum(sys.getsizeof(k[0]) + 40 * len(k[1]) for k in kept) > KEPT_BYTES:
                    del kept[0]
        ids.keep(arr)
        return ids

    def read_ahead(self, parts, mk):
        """Called by encode() with seg_lock held. Much new text (a file, a conversation that comes for the first time) is tokenized
        with the lock let go: the scheduler takes it at the end of every reply, and all replies would wait. All pieces in one batch,
        on several cores and without the GIL (text_ids)."""
        if not history.THREAD or sum(map(len, parts)) < LONG_TEXT or not hasattr(self.tok, "encode_batch_fast"):
            return
        new = [s for s in dict.fromkeys(parts) if s and s not in self.seg_cache]
        if self.gen_turns:  # (encode() takes the model's own tokens for its replies: the tokenizer's must not stand in seg_cache in front of them)
            new = [s for s in new if not s.startswith("<|im_start|>assistant") or turn_key(mk.restore(s) if mk is not None and SENT in s else s) not in self.gen_turns]
        if sum(map(len, new)) < LONG_TEXT:
            return

        def tokens():
            text = [s for s in new if mk is None or SENT not in s]
            made = {s: array.array("i", e.ids) for s, e in zip(text, self.tok.encode_batch_fast(text, add_special_tokens=False))}
            made.update((s, array.array("i", mk.encode_segment(s))) for s in new if s not in made)
            return made
        pool = LONG_POOL.get()  # (a request with images)
        self.seg_lock.release()
        try:
            made = pool.submit(tokens).result() if pool is not None else tokens()
        finally:
            self.seg_lock.acquire()
        for s, t in made.items():
            if s not in self.seg_cache:
                self.seg_cache[s] = t
                self.seg_bytes += sys.getsizeof(s) + 4 * len(t)
        while self.seg_bytes > SEG_BYTES and len(self.seg_cache) > len(made):
            s, t = self.seg_cache.popitem(last=False)
            self.seg_bytes -= sys.getsizeof(s) + 4 * len(t)

    def remember(self, affinity, prompt, out):
        with self.seg_lock:
            lst = self.turns.setdefault(affinity, [])
            po = id_array(prompt)
            po.extend(out)
            lst.append((len(prompt), len(out), po))
            del lst[:-16]
            self.turns.move_to_end(affinity)
            while sum(len(t[2]) for v in self.turns.values() for t in v) > 30_000_000:  # ~120 MB
                k = next(iter(self.turns))
                if len(self.turns) == 1:
                    del self.turns[k][:-1]
                    break
                self.turns.popitem(last=False)

    def recent_turns(self, job):
        """The last replies of the job's kind of conversation, for check_reuse: taken before this reply joins them. Without
        seg_lock: the scheduler would wait for a prompt that is being tokenized (a list copy is one step under the GIL)."""
        return list(self.turns.get(job.affinity, []))

    def check_reuse(self, job, cand=None):
        """Diagnostics: a request continuing one of our recent replies should resume from the live
        state (cached ~ previous prompt + reply). Logs when the reply came back different from
        what was generated, or when it matched but the engine still re-prefilled it. And when a long read has its cause
        further up: the history itself differs from the earlier prompts, before the end of the one that shares most."""
        ids = id_array(job.ids)
        cand = self.recent_turns(job) if cand is None else cand
        best = far = None
        for np_, no, po in cand:
            l = lcp_len(po, ids)
            if far is None or (l, -np_) > (far[1], -far[0]):
                far = (np_, l)
            if l >= np_ and (best is None or (np_, l) > (best[0], best[3])):  # (agents that start with the same prompt: its own reply)
                best = (np_, no, po, l)
        if far is not None and far[1] < min(far[0], len(ids)):
            self.history_changed(job, ids, *far)
        if best is None:
            return
        np_, no, po, l = best
        if l < np_ + no:
            if l == len(ids):
                return  # a retry / shorter continuation
            dec = lambda t: self.tok.decode(list(t), skip_special_tokens=False)
            # [i101-turnkey] the same turn with its tool-call arguments in another key order (a re-prefill cost, not a
            # changed reply): REPLY_REORDERED; anything else REPLY_CHANGED
            e = next((i for i in range(np_, len(ids)) if ids[i] == self.im_end), len(ids))
            gen, sent = dec(po[np_:np_ + no]).split("<|im_end|>")[0], dec(ids[np_:e])
            same = WS.sub("", canon_turn(gen)) == WS.sub("", canon_turn(sent))
            diag("REPLY_REORDERED" if same else "REPLY_CHANGED",
                 f"slot {job.slot} prompt {len(ids)} cached {job.reused}: reply of {no} tok "
                 f"differs at +{l - np_} after {dec(po[max(np_, l - 12):l])!r}: generated "
                 f"{dec(po[l:l + 24])!r} sent back {dec(ids[l:l + 24])!r}")
        elif job.reused < np_ + no - 2:
            diag("REPLY_REPREFILLED", f"slot {job.slot} prompt {len(ids)} cached {job.reused} "
                 f"(src {job.src or 'live/snapshot'}): previous prompt {np_} + reply {no} matched "
                 f"but was computed again")

    def head_changed(self, job):
        """One line when a conversation is read again because the client sent another tool list or system prompt: they stand in
        front of the messages, so everything behind the change is computed again. Compares hashes kept with the conversation
        (agents.py), nothing that grows with it. Names of tools only."""
        info = getattr(job.ids, "agent", None)
        if info is None or info.conv is None:
            return
        prev = info.before()
        new, old = info.front(), prev.front() if prev is not None else None
        what = head_diff(old, new, not getattr(self.args, "sort_tools", 1)) if old is not None else ""
        if old is not None and not what:
            info.head = old  # (equal: one of them is enough)
        again = min(info.end or 0, len(job.ids)) - job.reused
        if what and again > 2:
            diag("HEAD_CHANGED", f"slot {job.slot} prompt {len(job.ids)} cached {job.reused}: conversation {info.conv.id} came back with "
                 f"{what}: {again} tokens computed again")

    def history_changed(self, job, ids, before, l):
        """One line for a long read that no reply explains: the prompt shares l tokens with an earlier one of `before` tokens and
        goes on in another way. Numbers and roles only, never text of the conversation."""
        if before - l < 4096 or len(ids) - job.reused < 16384:  # (a branch near the end, a short read; first: what follows scans the prompt)
            return
        fmt = formats.of_profile(self.profile)
        at, last = (fmt.message_at(self.tok, ids, i) for i in (l, len(ids) - 1))
        if at is None or at[0] < 4:  # (no reply in front of it: another conversation that starts alike)
            return
        diag("HISTORY_CHANGED", f"slot {job.slot} prompt {len(ids)} cached {job.reused}: differs from an earlier prompt of {before} tokens at "
             f"{l}, {before - l} before its end, in message {at[0]} of {last[0] - 1} ({at[1]})")  # (the last one is the reply to come)

    def own_tokens(self, out):
        """Whether a reply may go back into a prompt with the tokens the model wrote: its control tokens are those the format says
        its replies are made of (REPLY_TAGS). A model can write any other one too, and in a
        prompt it has a meaning that no text of a client can have (content_markers.py): an image placeholder is counted as an
        image (HTTP 400 on every later turn), others open a turn, a tool result or the settings. Such a reply is read as text."""
        mk = getattr(self, "marks", None)
        return mk is None or set(mk.atom_id.values()).difference(mk.atom_id.get(t) for t in formats.active().REPLY_TAGS).isdisjoint(out)

    def remember_turn(self, prompt, out, cut=None):
        """The engine's live state holds the tokens the model generated; re-tokenizing the reply
        when the client sends it back often gives other ids (merged whitespace, trimmed reasoning,
        re-serialized tool arguments), so the next request would roll back to the end of the
        previous prompt and prefill the whole reply again. Keep the generated ids (with the
        assistant header from the prompt) keyed by the turn's text without whitespace; encode()
        uses them for a matching assistant segment.
        Bounded by tokens (GEN_TURNS_TOKENS), not by turns: a turn whose ids differ from its re-tokenized text (a
        real tag token the Parser passed through as text comes back as plain text, review L2; merged whitespace)
        must keep its ids as long as its KV can still be reused (the live pool and the RAM archive hold far fewer
        reply tokens than the bound), or the same history would tokenize differently once the turn was evicted
        (up to 1.3.4.3: 1024 turns, which agent sessions pass while the main thread's KV is still archived).
        A format with seg_cut (Mistral) has no such header: its replies are kept by their place, see encode / own_ids.
        Never a reply with a control token that is no part of a reply (own_tokens), nor one that something else than the model
        ended (cut: its marked text) inside its reasoning or a call: with the tokens of the open block the history would hold a
        turn's end inside it, which neither the model wrote nor the client sent."""
        if not self.own_tokens(out):
            return
        if cut is not None:
            try:
                if formats.active().cut_open(cut):
                    return
            except Exception as ex:  # (on the scheduler's thread)
                print(f"look-up of own replies: {type(ex).__name__}, a cut reply is not kept", flush=True)
                return
        if getattr(self, "seg_cut", None):
            at = getattr(prompt, "at", None)
            if at is None or not len(out):
                return
            with self.seg_lock:
                made = self.replies.setdefault(at, [])
                made.append(Reply(array.array("i", out)))
                self.replies.move_to_end(at)
                self.gen_turn_tokens += len(out) + REPLY_TOKENS
                while len(made) > REPLIES_KEPT:  # the oldest that never came back; no such one: the oldest of far too many
                    i = next((i for i, r in enumerate(made[:-1]) if not r.after), None if len(made) <= 4 * REPLIES_KEPT else 0)
                    if i is None:
                        break
                    self.gen_turn_tokens -= len(made.pop(i).ids) + REPLY_TOKENS
                while self.gen_turn_tokens > GEN_TURNS_TOKENS and len(self.replies) > 1:
                    self.gen_turn_tokens -= sum(len(r.ids) + REPLY_TOKENS for r in self.replies.popitem(last=False)[1])
            return
        if self.im_start not in prompt[-16:]:
            return
        head = prompt[len(prompt) - prompt[::-1].index(self.im_start) - 1:]
        t = array.array("i", list(head) + list(out))
        k = turn_key(self.tok.decode(list(t), skip_special_tokens=False) + "<|im_end|>")
        with self.seg_lock:
            old = self.gen_turns.pop(k, None)
            n = getattr(self, "gen_turn_tokens", 0) - (len(old) if old is not None else 0) + len(t)
            self.gen_turns[k] = t
            while n > GEN_TURNS_TOKENS and len(self.gen_turns) > 1:
                _, x = self.gen_turns.popitem(last=False)
                n -= len(x)
            self.gen_turn_tokens = n

    def system_end(self, ids):
        """Position of the first user turn: a snapshot there lets new sessions / subagents with
        the same system prompt and tools skip re-computing it."""
        if isinstance(ids, Ids):
            return ids.hint
        pat = self.im_start_user
        for i in range(len(ids) - len(pat) + 1):
            if ids[i:i + len(pat)] == pat:
                return i
        return 0

    def too_long(self, ids):
        """The error message when the prompt does not fit the largest context slot (checked before a stream starts:
        Anthropic clients compact the conversation on a 400 'prompt is too long'), else None."""
        cap = max(self.engine.slots) - self.args.mtp_k - 2
        return f"prompt is too long: {len(ids)} tokens > {cap} maximum" if len(ids) > cap else None

    def think_snapshot(self):
        with self.think_mu:
            out = dict(self.think)
            out["budget_from"] = dict(out.get("budget_from") or {})
        bm = getattr(self, "budget_map", None)
        if bm is not None:
            out["budget_default"] = bm.config()
            out["effort_rules"] = self.effort_rules.describe()
        return out

    def think_src(self, src):
        with self.think_mu:
            d = self.think.setdefault("budget_from", {})
            d[src] = d.get(src, 0) + 1

    def forced_close_time(self, dt):
        """[forced-batch] step calls made while a reply's forced close of <think> was in flight: count and wall time
        (/api/stats thinking.forced_close_calls / forced_close_ms)"""
        with self.think_mu:
            self.think["forced_close_calls"] = self.think.get("forced_close_calls", 0) + 1
            self.think["forced_close_ms"] = round(self.think.get("forced_close_ms", 0) + dt * 1e3, 1)

    def think_add(self, key, n=1):
        with self.think_mu:
            self.think[key] = self.think.get(key, 0) + int(n)

    def no_room_msg(self, n, k, waited):
        """Why a request that fits nowhere while nothing runs ends. Another process is named only when the pool is smaller
        than at start and the request would have fit at that size (the pool shrinks only under VRAM pressure)."""
        e = self.engine
        cur, start = e.pool_now(), e.pool_tokens
        facts = f"requested {n} tokens, KV pool now {cur} tokens (at start {start}), nothing else running, waited {waited:.0f} s"
        gpus = ", ".join(f"GPU{x['i']} {(x['mem_total'] - x['mem']) / 2**30:.1f} GB" for x in self.metrics.gpus)
        if gpus:
            facts += f", free VRAM {gpus}"
        if cur < start and n + k + 2 <= min(start, e.max_t):
            mem = "host RAM" if getattr(e, "kv_in_ram", False) else "GPU memory"  # FLASH_KV=ram (lazy pinning) shrinks with host RAM
            return (f"no room in the KV pool: another process took the {mem} and this request can't be finished ({facts}). "
                    f"Free the {mem} and send it again.")
        return f"no room in the KV pool: this request doesn't fit ({facts}). No sign of another process taking memory."

    def cancel_note(self, j, where):
        """[srv-disconnect] one line per request whose client left before its end: where it was stopped and how long
        after the disconnect its slot was free (the latency of the cancel path)"""
        c = j.cancelled
        why = getattr(c, "why", "client")
        if why != "client":
            return
        self.sched["cancelled"] = self.sched.get("cancelled", 0) + 1
        t = getattr(c, "t", None)
        dt = f"{time.monotonic() - t:.2f} s" if t is not None else "?"
        print(f"[sched] client gone: request of {len(j.ids)} tokens cancelled while {where}; slot free {dt} after the "
              f"disconnect", flush=True)

    def drop_cancelled_queued(self):
        """[srv-disconnect] requests whose client left while they waited (queue, refused-start retries) end now, before
        any engine work (they were admitted and prefilled in full before)"""
        with self.cv:
            gone = [j for j in self.queue if j.cancelled()] + [r[1] for r in self.retry_q if r[1].cancelled()]
            if not gone:
                return
            self.queue[:] = [j for j in self.queue if not j.cancelled()]
            self.retry_q = [r for r in self.retry_q if not r[1].cancelled()]
        for j in gone:
            j.slot = -1
            j.fail(Cancelled("cancelled while queued"))
            self.cancel_note(j, "queued")

    def end_decoding(self):
        """The server ends: a video that is being decoded (up to video.MAX_S) ends between two frames, HTTP 503"""
        from features.vision_input import VisionUnavailable
        for left in list(self.decoding):
            left.why = VisionUnavailable("server is shutting down")
            left.set()

    def stop_requests(self):
        """Shutdown (SIGTERM / SIGINT, before uvicorn waits for the open streams): queued requests fail now, prompts
        being prefilled at the scheduler's next pass, generating ones at their next step; each ends with an error
        event, so the server exits instead of waiting for them (docker stop without SIGKILL)."""
        with self.cv:
            self.stopping = True
            q, self.queue = self.queue, []
            q += [r[1] for r in self.retry_q]  # starts refused for room, waiting to be requeued (review server F6)
            self.retry_q = []
            for j in q:
                j.fail(SequenceFault("server is shutting down"))
            self.cv.notify()
        self.end_decoding()
        if q:
            print(f"shutdown: {len(q)} queued requests ended", flush=True)

    def bring_images(self, job):
        """[gl15-img-again] In the request's own thread: its prompt was going to reuse the K/V of images that are neither decoded nor in the engine, and at its start
        that K/V was not there. They are decoded now, and it goes back into the queue, with the time it has waited so far"""
        from features import video
        t0, left = time.time(), video.Left(job.cancelled)
        self.decoding.add(left)
        if self.stopping:
            self.end_decoding()
        token = video.LEFT.set(left)
        try:
            job.ids.mm[0].bring()
            print(f"{job.ids.img[0]} image(s) needed again, decoded in {time.time() - t0:.2f}s", flush=True)
        except Exception as ex:
            job.fail(Cancelled("cancelled while its images were decoded") if job.cancelled() else ImagesFailed(f"image input: {ex}"))
            return
        finally:
            self.decoding.discard(left)
            video.LEFT.reset(token)
        with self.cv:
            if not self.stopping:
                job.due, job.est = False, None
                job.done.clear()
                self.queue.append(job)
                self.cv.notify()
                return
        job.fail(SequenceFault("server is shutting down"))

    def run(self, ids, p, on_text, cancelled, affinity=0):
        """Blocking generation; calls on_text(str) for new text. Returns stats dict."""
        if self.stopping:
            raise SequenceFault("server is shutting down")
        if len(ids) + self.args.mtp_k + 2 > max(self.engine.slots):
            raise ValueError(f"prompt has {len(ids)} tokens; the largest context slot holds "
                             f"{max(self.engine.slots)}")
        job = Job(self, ids, p, on_text, cancelled, affinity)
        img = getattr(ids, "img", (0, 0))
        self.metrics.queued(job, getattr(ids, "label", "") or "chat", img[0], img[1])
        with self.cv:
            self.queue.append(job)
            self.cv.notify()
        job.done.wait()
        while job.due and not job.finished:
            self.bring_images(job)
            job.done.wait()
        if job.error:
            raise job.error
        if getattr(job, "shut", False):
            raise SequenceFault("server is shutting down: the reply was cut")
        return job.stats

    # ------------------------------------------------------------ scheduler (engine thread)
    def faults(self, jobs):
        """The engine's NaN guard failed sequences (non-finite values): those requests end with an error, the
        others go on. True when one of `jobs` failed."""
        n = self.engine.fault_count()
        if n == self.n_faults:
            return False
        self.n_faults = n
        hit = False
        for j in jobs:
            msg = None if j.finished else self.engine.slot_fault(j.slot)
            # (rel160: Inkling too: its C API is the gpt-oss port and logs "the reply ends with finish_reason length", but
            # the server answered HTTP 500, 1.6.0 stress gate)
            if msg and (getattr(self.profile, "is_gptoss", False) or getattr(self.profile, "is_inkling", False) or
                        getattr(self.profile, "is_mistral5", False) or getattr(self.profile, "is_glimmer", False)) \
                    and msg.startswith("KV pool full"):
                # [gptoss-rel1-full] no room for the reply to grow (or its context is full): the reply ends as at
                # max_tokens (finish_reason length), not with an error; the engine keeps the conversation's rows
                print(f"engine: slot {j.slot} ({len(j.ids)} prompt tokens, {getattr(j, 'n', 0)} generated): {msg}; the "
                      f"reply ends with finish_reason length", flush=True)
                j.max_new = getattr(j, "n", 0)  # (review rel1 L6: through feed, which flushes the held-back tail text)
                j.feed([])
                j.finish, j.finished = "length", True
                continue
            if msg:
                print(f"engine fault: request on slot {j.slot} ({len(j.ids)} prompt tokens, {getattr(j, 'n', 0)} "
                      f"generated) failed: {msg}", flush=True)
                j.fail(SequenceFault(msg))
                hit = True
        return hit

    def step_logprobs(self, j, active, tr):
        """One step of a logprobs reply, alone (single-sequence path): the engine keeps its raw logits per slot until its
        next step. Tokens are fed one by one: each reads its own row. Returns the tokens of the step."""
        e = self.engine
        if self.cur_slot != j.slot:
            e.resume(j.slot)
            self.cur_slot = j.slot
        ts = time.time()
        self.beat("step")
        toks = e.step()
        self.in_start = False
        if not toks:
            self.cur_slot = -1
        tr("step", ts, 1, len(toks))
        self.metrics.step([j], [len(toks)], time.time() - ts)
        self.count_refills()
        self.faults(active)  # (all of them: a settle in pp can file another slot's fault)
        if j.finished:
            return 0
        self.feed_lp(j, toks)
        self.no_progress(j, len(toks))
        return len(toks)

    @staticmethod
    def feed_lp(j, toks):
        """A logprobs reply's step, one token at a time: token i reads row i of the step."""
        j.step_n = len(toks)
        for i, t in enumerate(toks):
            j.lp_row = i
            j.lp_more = i + 1 < len(toks)
            j.feed([t])
        j.lp_more, j.step_n = False, 0

    def no_progress(self, j, n):
        """A sequence that gets no token for NOPROG_STEPS steps and NOPROG_S seconds while it is not paused fails
        with an error (and the pool state is logged) instead of looping silently (issue #3 D2)."""
        if n or j.finished or NOPROG_STEPS <= 0 or NOPROG_S <= 0:  # QE_NO_PROGRESS_STEPS / _S = 0: off
            j.empty_n, j.t_tok, j.t_vwait = 0, time.time(), None
            return
        j.empty_n = getattr(j, "empty_n", 0) + 1
        t_tok = getattr(j, "t_tok", None) or time.time()
        j.t_tok = t_tok
        if j.empty_n < NOPROG_STEPS or time.time() - t_tok < NOPROG_S:
            return
        try:
            pi = self.engine.pool_info(convs=False)
            pz = pi["slots"][j.slot]["paused"]
            if pz:  # paused: preempted by a reply worth more (waits for it, no deadline, as before), or waiting for
                # GPU memory another process holds (vram): a long, explicit deadline (QE_PAUSE_TIMEOUT_S), counted from
                # when the VRAM wait began, not from the last token (a preemption before it does not count, R6-L1)
                if not pi["slots"][j.slot].get("vram"):
                    j.t_vwait = None
                    return
                if getattr(j, "t_vwait", None) is None:
                    j.t_vwait = time.time()
                if time.time() - j.t_vwait < PAUSE_TIMEOUT_S:
                    return
                why = "no GPU memory for this reply's context: another process holds VRAM the KV cache gave up"
                print(f"engine: slot {j.slot} waited {time.time() - j.t_vwait:.0f} s for VRAM ({why}): the request ends with an error",
                      flush=True)
                j.fail(SequenceFault(f"the reply waited {time.time() - j.t_vwait:.0f} s for GPU memory: {why}; try again later"))
                return
        except Exception:
            pi = None
        print(f"engine error: no progress on slot {j.slot} ({len(j.ids)} prompt tokens, {getattr(j, 'n', 0)} generated): "
              f"{j.empty_n} steps without a token in {time.time() - t_tok:.0f} s; pool: {json.dumps(pi)[:2000]}", flush=True)
        j.fail(SequenceFault("engine error: no progress (no token for "
                             f"{j.empty_n} steps); see the server log"))

    def run_on_engine(self, fn):
        """Run fn() on the scheduler thread between requests and wait for it."""
        ev = threading.Event()
        with self.cv:
            self.ctrl.append((fn, ev))
            self.cv.notify()
        ev.wait()

    def _loop(self):
        e = self.engine
        active = []
        idle_persist = self.args.persist_idle
        idle_since = None  # start of the idle time before the idle disk persist
        last_snap = 0.0
        # prompts being prefilled chunk by chunk: at most two, the newest first; a short prompt
        # (little left to compute) may be started while a long one is in progress and runs to
        # completion between its chunks (see pick_next)
        prefills = []
        decode_until = 0.0  # while another prompt is prefilled, decode steps run until this time
        # --prefill-turns slices (DSV4's profile default, dsv4_app's policy): after a prompt chunk every decoding request
        # gets one slice of --slice-passes passes before the next chunk, instead of the --prefill-share time split
        turns = getattr(self.args, "prefill_turns", "time") in ("slices", "rounds")
        rounds = getattr(self.args, "prefill_turns", "time") == "rounds"  # [gl15-tg-prompt] so many engine calls for all replies together
        dec_left = 0
        bg_done = True  # idle archiving has nothing left (reset only when a request ends without a decode step; else the idle persist)
        # [ink-ctx-arch] Inkling, [gptoss-rearm] gpt-oss: re-armed after every finished reply too (their archive is host RAM
        # only; before, a reply that ended after decode steps was archived only on the next prompt's path: Inkling +1.6 s
        # TTFT per 109K rows on TP2)
        ink_rearm = bg_rearm_after_reply(self.profile, os.environ, self.args)
        burst_wait = max(0.0, getattr(self.args, "burst_wait", 5.0)) / 1000.0

        adm = Admission(self)
        # (shared prefill batches: short prompts next leave the decoders the floor share after every pass too, not only over
        # the window: arrivals during that short decode window join the next shared batch; back to back passes at 16 in
        # flight: TTFT p50 0.55 s vs 0.35 s)
        qa = QaSplit(adm.share_min, self.args.prefill_share, adm.share_min if adm.multi else 0.0)
        read_rate = ReadRate()
        parked = []  # [q27-park-c] replies parked after their first token (engine handle in j.park_h), oldest first

        trace = open(env_str("QE_SCHED_TRACE"), "w", buffering=1) if env_str("QE_SCHED_TRACE") else None
        prof_last = 0.0  # QE_STEP_PROF: return time of the last single step (0: none to chain from)

        def tr(kind, t0, n=0, toks=0, j=None):  # scheduler trace (QE_SCHED_TRACE=file): one JSON line per event
            if trace:  # (j: the job, as its id; finish_start also its enqueue time, its slot, the cached rows)
                x = [kind, round(t0, 6), round(time.time() - t0, 6), n, toks]
                if j is not None:
                    x.append(id(j))
                    if kind == "finish_start":
                        x += [round(j.t_enq, 6), j.slot, getattr(j, "reused", 0)]
                trace.write(json.dumps(x) + "\n")
        last_mg = 0.0
        stuck_since = None  # since when requests have been queued with nothing running and nothing admitted
        lp = LoopProf() if LOOP_PROF else _NoProf()  # [srv-gptoss-gap]
        while True:
            lp.top(active)
            self.beat("scheduler loop")
            self.jobs_ref = (active, prefills)
            self.parked_ref = parked  # (fail_open: parked replies are open requests too)
            if active or prefills:
                stuck_since = None
            if self.retry_q:  # refused starts back to the queue (in order): a sequence or prefill ended since the
                # refusal (retry_gen), the backoff ran out, or nothing runs any more (the last try decides)
                tn = time.monotonic()
                idle = not active and not prefills and not self.tower_on
                with self.cv:
                    keep = []
                    for r in self.retry_q:
                        if self.stopping:  # (shutdown: never admitted again)
                            r[1].fail(SequenceFault("server is shutting down"))
                        elif idle or r[2] != self.retry_gen or r[0] <= tn:
                            self.queue.append(r[1])
                        else:
                            keep.append(r)
                    self.retry_q = keep
            if self.queue or self.retry_q:  # [srv-disconnect] a client gone while its request waits: out of the queue now
                self.drop_cancelled_queued()
            lp.mark("retry")
            if time.time() - last_mg > 1.0:  # host memory pressure: the archive gives memory back (engine)
                last_mg = time.time()
                try:
                    e.mem_guard()
                except Exception:
                    pass
                self.tower_look()
            if self.tower_on:  # [gl15-video-cards] images wait in the engine's tower and no prompt waits for them yet: a slice of its work behind the steps so far
                self.tower_on = False  # (first: a hand-over during the call sets it again)
                if self.tower_slice():
                    self.tower_on = True
                    if not active and not prefills:
                        time.sleep(0.001)  # (nothing else to do: the slice computes)
            if not active or time.time() - last_snap > 0.5:  # monitoring: KV pool / archives
                try:
                    pi = e.pool_info()
                    self.metrics.engine_snapshot(dict(pi, **read_rate.stats(self.metrics.t0)) if pi else pi)
                except Exception:
                    pass
                last_snap = time.time()
            lp.mark("memsnap")
            if not active and not prefills:  # [gl15-srv-img] idle: nothing here keeps the last request (its images stay held with it)
                cur = admit = j = r = long_ = order = ready = finished = others = q0 = None  # noqa: F841
            ctrl = []
            with self.cv:
                while not self.queue and not active and not self.ctrl and not prefills and not parked and not self.tower_on:
                    self.beat("idle")
                    if self.retry_q:  # (released at the top of the loop when idle)
                        break
                    # idle: archive the idle conversations to host memory piece by piece (~64 MB
                    # per GPU per call, a few ms each), so that evicting them later for another
                    # prompt costs nothing on its path; then wait for work
                    if self.args.bg_archive and not bg_done:
                        self.cv.release()
                        try:
                            bg_done = e.archive_more(self.args.bg_archive << 20)
                        finally:
                            self.cv.acquire()
                        continue
                    # long idle: save the conversations to the disk cache (they then survive a
                    # restart / model swap even without a clean shutdown)
                    # (waited in slices of at most HANG_S / 2 with a beat in between: --persist-idle above QE_HANG_S
                    # must not look like a hang)
                    # an archiver stopped for host memory retries once a second here too, also while the disk
                    # persist waits for --persist-idle (qfn_archive_loss re-review L1)
                    if bg_done == 2 and time.time() - last_mg > 1.0:
                        last_mg = time.time()
                        bg_done = False
                        continue
                    if self.dirty and idle_persist > 0 and self.args.disk_cache:
                        if idle_since is None:
                            idle_since = time.monotonic()
                        rest = idle_persist - (time.monotonic() - idle_since)
                        if rest > 0:
                            w = min(rest, HANG_S / 2) if HANG_S > 0 else rest
                            self.cv.wait(min(w, 1.0))
                            # the host memory check once a second here too, as in the idle wait below (before, an idle
                            # server with --disk-cache skipped it until the persist: a hog got no pressure response for
                            # up to --persist-idle); [disk-eager] the engine also collects its finished writes there
                            # (Flash-Next dk_reap: a superseded file goes, the index and the disk budget follow)
                            if time.time() - last_mg > 1.0:
                                last_mg = time.time()
                                self.cv.release()
                                try:
                                    # (only the host-memory part, review M2: no idle reclaim / VRAM tick before the persist)
                                    mp = getattr(e, "mem_pressure", None)
                                    if mp is not None:
                                        mp()
                                except Exception:
                                    pass
                                finally:
                                    self.cv.acquire()
                                if bg_done == 2:  # (review M1) the archiver stopped for host memory retries, as below
                                    bg_done = False
                            continue
                        idle_since = None
                        if not self.queue and not self.ctrl:
                            self.ctrl.append((e.persist, None))
                            self.dirty = False
                    elif not self.cv.wait(1.0) and time.time() - last_mg > 1.0:
                        # idle: the host memory check still runs (another process may grow meanwhile)
                        last_mg = time.time()
                        self.cv.release()
                        try:
                            self.tower_look()
                            e.mem_guard()
                            tick = getattr(e, "idle_tick", None)  # [dsv4-rel8-giveback] (DSV4) only here: never while queued
                            if tick is not None and not self.queue and not self.ctrl:
                                tick()
                        except Exception:
                            pass
                        finally:
                            self.cv.acquire()
                        if bg_done == 2:  # the archiver stopped for host memory: try again (it says 2 again while short)
                            bg_done = False
                if self.queue or active or prefills or self.ctrl:
                    idle_since = None
                if not active and not prefills:
                    ctrl, self.ctrl = self.ctrl, []
            lp.mark("idlewait")
            for fn, ev in ctrl:
                try:
                    t0 = time.time()
                    # the disk persist (27B --disk-cache) can take minutes: its own, longer hang deadline
                    self.beat("persist" if fn == e.persist else f"ctrl {getattr(fn, '__name__', '?')}",
                              max(HANG_S, HANG_PERSIST_S) if fn == e.persist else None)
                    fn()
                    if fn == e.persist:
                        print(f"persisted slots to the disk cache in {time.time() - t0:.1f}s "
                              f"({e.num_disk_archives()} archives on disk)", flush=True)
                finally:
                    if ev:
                        ev.set()
            lp.mark("ctrl")
            resume_due = False  # parked replies wait for room a seat has: new prompts do not take it first (review M3)
            if parked:  # [q27-park-c] resume parked replies (oldest first) while a decode seat is free
                if self.stopping:
                    for j in parked:
                        e.park_drop(j.park_h)
                        j.slot = -1
                        j.fail(SequenceFault("server is shutting down"))
                    parked = []
                else:
                    for j in [j for j in parked if j.cancelled()]:  # client gone: no resume just to release (review L4)
                        e.park_drop(j.park_h)
                        parked.remove(j)
                        j.slot = -1
                        j.fail(Cancelled("cancelled while parked"))
                        self.cancel_note(j, "parked")
                    dec = sum(1 for x in active if not x.finished)
                    ps = e.pause_state() if hasattr(e, "pause_state") else None
                    paused_now = bool(ps and ps[1] > 0)  # a paused reply resumes first (as admit_next; review M4)
                    # (shared prefill batches keep up to --park-reserve prompts in flight: no 2-prompt gate there, the
                    # engine checks its own limit; nothing waiting for a seat: any free seat, qfn_park_review M4 / H1)
                    # (a resume prefilled in pieces holds its slot and region: its next piece comes first, whatever the
                    # seat conditions, else it and a paused reply could wait on each other; review kb M3)
                    while parked and (getattr(parked[0], "resuming", False) or (
                            (adm.cap is None or dec + len(prefills) < adm.cap) and (adm.multi or len(prefills) < 2) and not paused_now and
                            (dec < adm.seats - adm.reserve or not active or (not self.queue and dec + len(prefills) < adm.seats)))):
                        j = parked[0]
                        tu = time.time()
                        try:
                            r = e.unpark(j.park_h, self.args.mtp_k)
                        except Exception as ex:  # (review L3: one reply fails, the scheduler goes on)
                            parked.pop(0)
                            self.cur_slot = -1
                            e.park_drop(j.park_h)
                            j.slot = -1
                            j.fail(ex)
                            continue
                        if r is False:  # a resume prefilled in pieces: the next piece after the others' turn
                            j.resuming = True
                            self.cur_slot = -1  # (the engine bound the resuming slot)
                            resume_due = True
                            break
                        if r is None:
                            resume_due = bool(active or prefills)
                            if not active and not prefills:
                                time.sleep(0.02)  # (nothing runs that could free room: no hot spin)
                            break
                        parked.pop(0)
                        j.resuming = False
                        j.slot, extra = r
                        j.park_h, j.ds0 = None, self.dstats.read(j.slot)  # (draft counters are per slot: from here on)
                        j.empty_n, j.t_tok = 0, time.time()  # (the no-progress guard restarts: review L4)
                        self.cur_slot = -1
                        tr("unpark", tu, 1, 0, j)
                        active.append(j)
                        dec += 1
                        if extra is not None:  # (the held state did not serve: the engine prefilled the pending token)
                            j.feed([extra], prefill=True)
            while True:  # several prompts in one batch: every request that can join is admitted before the next batch
                with self.cv:
                    if not self.queue and not active and not prefills:
                        break
                    if burst_wait > 0 and self.queue and not active and not prefills and not adm.turn_waits(time.time()):
                        # idle server, a request arrived: wait until no new one has come for burst_wait (at most 30 ms),
                        # so a burst shares the first prefill batch. Without it the first request of an 8-request burst
                        # was often prefilled alone and the rest queued behind it (1 + 4 + 3 batches, TTFT p90 2.2 vs 0.8 s)
                        t_cap = time.time() + 0.03
                        while True:
                            rest = min(max((j.t_enq for j in self.queue), default=0.0) + burst_wait, t_cap) - time.time()  # (empty: turn_waits ended a refused request)
                            if rest <= 0:
                                break
                            self.cv.wait(rest)
                    # admit the next request (shortest remaining prefill first, aged) while a
                    # sequence slot is free and the pool has room for it
                    admit = None
                    i = None if resume_due else adm.admit_next(time.time(), prefills, sum(1 for j in active if not j.finished))
                    if i is not None:
                        admit = self.queue.pop(i)
                        long_ = max(prefills, key=lambda j: len(j.ids) - max(0, e.prefill_pos(j.slot))) if prefills else None
                        if long_ is not None and not getattr(admit, "n_refused", 0) and not getattr(admit, "asked_soon", False) and \
                                (not adm.multi or len(long_.ids) - max(0, e.prefill_pos(long_.slot)) +
                                 admit.est > adm.join_cap()):  # a cut-in on the long prompt in progress (once per request)
                            if not any(j is not long_ for j in prefills):
                                long_.round_tok = 0  # a new cut-in round
                            long_.round_tok += adm.cut_tokens(admit)
                            long_.cut_at = max(0, e.prefill_pos(long_.slot))
                            print(f"[sched] {admit.est} tokens to prefill cut in on {len(long_.ids)} at {long_.cut_at}",
                                  flush=True)
                if admit is None:
                    break
                self.dirty = True
                prof_last = 0.0  # QE_STEP_PROF: no gap across a prefill
                try:
                    tb = time.time()
                    self.beat("start")
                    self.in_start = True
                    self.starting = admit  # (the hang monitor fails it too: out of the queue, not in prefills yet)
                    admit.begin_start()
                    self.starting = None
                    # the engine is bound to the new prompt's slot now: the next single step must resume its own
                    # sequence first (without this, a step in a --prefill-share window decoded the slot of the prompt
                    # just admitted, and the running request streamed another conversation's tokens)
                    self.cur_slot = -1
                    tr("begin_start", tb, len(admit.ids), 0, admit)
                    prefills.append(admit)
                except ImagesDue:  # [gl15-img-again] back in the queue when its thread has decoded them (bring_images)
                    self.cur_slot, self.starting = -1, None
                    admit.slot, admit.due = -1, True
                    admit.done.set()
                except Exception as ex:
                    # a prompt refused after the engine's checks of its input may have switched the engine's current
                    # slot: the next single-sequence step must resume its own slot first
                    soon = isinstance(ex, StartRefused) and ex.code == StartRefused.SOON  # [m5-pin-slices] no refusal, it comes again at once
                    if soon or not (isinstance(ex, StartRefused) and ex.code != StartRefused.NO_ROOM):
                        self.cur_slot = -1
                    self.starting = None
                    # admitted (can_admit said yes) but the start found no room, e.g. a donor conversation that is
                    # generating cannot be shared in place: wait for the running sequences instead of failing at once.
                    # Only a refusal that can go away (no room, prompts in flight) and only while something runs (idle,
                    # nothing can change: the refusal is final); bad input / too long fail at once with their message
                    t_ref = getattr(admit, "t_refused", None) or time.monotonic()
                    # (a disk cache read ends by itself, also with nothing running; so does a pass of the image tower, which works in free pages of the pool
                    # and gives them back when a start has asked for them [gl15-video-cards]: for 1.5 s, so the next try comes before that, beside replies too)
                    if isinstance(ex, StartRefused) and ex.code == StartRefused.NO_ROOM:
                        self.tower_look()
                    tower = self.tower_on
                    retry = isinstance(ex, StartRefused) and ex.retry and (active or prefills or soon or tower or ex.code == StartRefused.DISK) and not self.stopping
                    if retry and (soon or time.monotonic() - t_ref < START_RETRY_S):
                        admit.slot = -1
                        admit.asked_soon = soon or getattr(admit, "asked_soon", False)
                        if not soon:
                            admit.t_refused = t_ref
                            admit.n_refused = getattr(admit, "n_refused", 0) + 1
                        elif not active and not prefills:
                            time.sleep(0.02)  # (the others ended meanwhile: it is asked again in the next round, no hot spin)
                        if not soon and admit.n_refused == 1:  # logged once per request
                            try:
                                pi = e.pool_info(convs=False)
                                busy = sum(1 for x in pi["slots"] if x["active"])
                                note = f"{busy} active slots, {pi['events']['evict']} evictions, {pi['paused']} paused"
                            except Exception:
                                note = "pool info unavailable"
                            print(f"[sched] start of {len(admit.ids)} tokens refused after admission ({ex}; {note}): "
                                  f"requeued until a running sequence finishes (at most {START_RETRY_S:.0f} s)", flush=True)
                        # back when a sequence or prefill ends (retry_gen), else after a backoff of 0.5 .. 4 s
                        back = SOON_S if soon else (0.5 if active or prefills else 0.05) if tower else min(4.0, 0.5 * 2 ** (admit.n_refused - 1))
                        self.retry_q.append((time.monotonic() + back, admit, self.retry_gen))
                    else:
                        if getattr(admit, "n_refused", 0):
                            print(f"[sched] start of {len(admit.ids)} tokens failed after {admit.n_refused} refusals in "
                                  f"{time.monotonic() - t_ref:.1f} s: {ex}", flush=True)
                        admit.fail(ex)
                if not adm.multi:
                    break
            lp.mark("admit")
            if self.stopping and prefills:  # shutdown: prompts being prefilled end now (stop_requests)
                for j in prefills:
                    j.fail(SequenceFault("server is shutting down"))
                prefills = []
            if prefills:
                # [srv-disconnect] a client that left while its prompt is prefilled: the prompt stops here, between two
                # engine calls (27B / Flash-Next / gpt-oss: one chunk; DSV4: a chunk too, its engine reads the cancel
                # flag inside a call; GLM [glm-rel-pfgate]: its prefill returns inside a prompt, qe_prefill_cancel stops
                # the window job, the engine keeps the whole windows done). The release drops the prompt in flight
                # (every engine's qe_release handles a prompt abandoned before start_finish)
                for j in [j for j in prefills if j.cancelled()]:
                    pos = e.prefill_pos(j.slot)
                    pc = getattr(e, "prefill_cancel", None)
                    if pc is not None:
                        pc(j.slot)
                    self.cur_slot = -1  # (the engine may be bound to this slot: the next single step resumes its own)
                    j.fail(Cancelled("cancelled while its prompt was prefilled"))
                    prefills.remove(j)
                    read_rate.given_up()
                    self.retry_gen += 1  # (a slot freed: refused starts try again)
                    self.cancel_note(j, f"its prompt was prefilled ({max(0, pos)}/{len(j.ids)} rows done)")
            if not self.queue and not active and not prefills:
                continue
            # no step queued ahead of a prefill chunk, nor next to a logprobs reply's own steps (it would be undone each time);
            # [q4-d3poll] a prompt the engine's pipeline runs (Qwen4 D3) has no chunk for the decode ranks: steps go ahead
            piped = getattr(e, "prefill_piped", None)
            e.set_lookahead(not any(piped is None or not piped(j.slot) for j in prefills)
                            and not any(j.lp is not None and not j.lpb for j in active))
            if prefills:
                lp.ok = False
                # prompt chunks interleaved with decode steps of the running sequences: small
                # chunks while others decode (they keep generating), whole ones otherwise
                cur = prefills[-1]
                busy = any(not j.finished for j in active)
                # always chunked (the engine prefills in 2048-token chunks anyway): between the
                # chunks the queue is checked, so a short request can cut in even when nothing
                # decodes; the decoders' share of the time only applies while they run
                budget = self.args.prefill_chunk if self.args.prefill_chunk > 0 else 1 << 30
                # adaptive chunk: no other slot decoding or waiting -> the larger idle chunk (Flash-Next: its
                # 4096-row batch); decided per chunk, so a request that arrives meanwhile gets 2048 again
                budget = self.idle_budget(budget, busy, prefills, adm)
                share = self.args.prefill_share if busy and self.args.prefill_chunk > 0 else 0.0
                rd_tok, rd_s = 0, 0.0  # prompt tokens and seconds of this pass (read_rate)
                try:
                    finished = []
                    if busy and (dec_left > 0 if turns else time.time() < decode_until):  # the decoders' share
                        dec_left -= 1  # (slices: one engine decode call per loop below)
                    else:
                        tc = time.time()
                        ready = None
                        self.beat("prefill", self.call_limit("prefill"))  # (DSV4: a whole prompt is one call)
                        self.in_start = True
                        if adm.multi and len(prefills) >= 2:  # one batch over the prompts in flight
                            order = adm.batch_order(tc, prefills, budget)
                            slots = [j.slot for j in order]
                            # (row caps only with --fill-passes: the long prompt leads capped to its share)
                            ready = (e.prefill_multi(slots, budget, caps=[adm.caps.get(id(j), 0) for j in order])
                                     if adm.caps else e.prefill_multi(slots, budget))
                            if ready is not None:
                                self.cur_slot = -1  # a piece prefilled alone binds its own slot: the next step resumes
                                tr("prefill_multi", tc, len(order))
                                finished = [j for j in order if j.slot in ready]
                                # [gl15-srv-multi] prompts the engine gave up in this call end alone, the others go on
                                for slot, ex in (getattr(e, "multi_failed", None) or {}).items():
                                    j = next(x for x in order if x.slot == slot)
                                    order.remove(j)
                                    prefills.remove(j)
                                    if isinstance(ex, ImagesFailed) and self.vision is not None:
                                        self.vision.failed(str(ex))
                                    j.fail(ex)
                                    self.retry_gen += 1  # (a slot freed: refused starts try again)
                                self.sched["multi_batches"] = self.sched.get("multi_batches", 0) + 1
                            else:
                                cur = order[0]  # no shared batch (layout, image rows ...): the first one alone
                        if ready is None:
                            p0 = max(0, e.prefill_pos(cur.slot)) if trace else 0
                            done = e.prefill_more(budget, cur.slot)
                            self.count_refills()  # (DSV4: a banned first token's redo whose trim failed)
                            tr("prefill", tc, len(cur.ids),
                               ((len(cur.ids) if done else max(0, e.prefill_pos(cur.slot))) - p0) if trace else 0, cur)
                            self.cur_slot = cur.slot
                            if done:
                                finished = [cur]
                        adm.account(prefills, budget)  # (a no-op unless batch_order set a long prompt's share)
                        self.pf_progress(order if ready is not None else [cur], prefills)  # /api/stats: rows done so far
                        tc = time.time() - tc
                        rd_tok, rd_s = self.rows_read(order if ready is not None else [cur], finished), tc
                        if adm.qa and share > 0:  # queue-aware split (busy, chunked)
                            qa.add(0, tc)
                            decode_until = time.time() + qa.window(tc, adm, [j for j in prefills if j not in finished],
                                                                   self.queue, active)
                        else:
                            decode_until = time.time() + (tc * share / (1 - share) if 0 < share < 1 else 0)
                        if turns and share > 0:  # (busy, chunked)
                            # (rounds: the step of this very pass of the loop is the first one)
                            dec_left = (max(1, int(getattr(self.args, "prompt_rounds", 1))) - 1 if rounds else
                                        max(1, int(getattr(self.args, "slice_passes", 16))) * sum(1 for j in active if not j.finished))
                    if finished:
                        self.retry_gen += 1  # a prefill ended (in-flight limit, donor done)
                    for cur in finished:
                        tf = time.time()
                        try:
                            cur.finish_start()
                            rd_tok, rd_s = rd_tok + self.rows_left(cur), rd_s + time.time() - tf
                            tr("finish_start", tf, len(cur.ids), 0, cur)
                            # [q27-park-c] beyond the decode seats while others wait for a prompt seat: park after the
                            # first token (the waiting moves behind it, as the reply would wait for the seat anyway)
                            # ([qfn-ttft-park] only beyond the seats: while every open request fits one, nobody waits
                            # for a seat and a park only takes decode time from the others: Flash-Next 16 agents on 16
                            # seats with reserve 4, out -14 %)
                            ndec = sum(1 for x in active if not x.finished)
                            if adm.park and cur.parkable() and ndec >= adm.seats - adm.reserve and \
                                    (self.queue or parked or any(x is not cur for x in prefills)) and \
                                    ndec + len(prefills) + len(self.queue) + len(parked) > adm.seats:
                                tpk = time.time()
                                if self.queue and hasattr(e, "protect_ids"):  # [ink-archprot] review2 L4: the queue head's source stays
                                    try:  # (review3 nit: never a failed start of cur)
                                        q0 = self.queue[0]
                                        e.set_steering(*q0.p.get("steering_sel", STEER_DEFAULT))  # [ink-steer] review L1
                                        e.protect_ids(q0.ids, q0)
                                    except Exception:
                                        pass
                                h = e.park(cur.slot)
                                if h is not None:
                                    cur.park_h, cur.t_park = h, time.time()
                                    self.cur_slot = -1
                                    tr("park", tpk, 1, 0, cur)
                                    parked.append(cur)
                                    prefills.remove(cur)
                                    self.retry_gen += 1  # (a slot freed: refused starts try again)
                                    continue
                            active.append(cur)
                        except Exception as ex:
                            # the engine may be bound to this slot now (start_finish binds it before it fails or
                            # before a later call raises): the next single step must resume its own sequence
                            self.cur_slot = -1
                            cur.fail(ex)
                        prefills.remove(cur)
                    if rd_s:
                        read_rate.add(rd_tok, rd_s)
                except Exception as ex:
                    self.retry_gen += 1
                    self.cur_slot = -1  # (as above: the engine's bound slot is unknown after a failed prefill)
                    read_rate.given_up()
                    if isinstance(ex, ImagesFailed) and self.vision is not None:
                        self.vision.failed(str(ex))
                    # (a SequenceFault here is prefill_more's: the engine refused this one prompt, the others in flight are sound)
                    for j in list(prefills) if adm.multi and len(prefills) >= 2 and not isinstance(ex, SequenceFault) else [cur]:
                        j.fail(ex)
                        prefills.remove(j)
            n_active = len(active)
            active = [j for j in active if not j.check_done()]
            if len(active) < n_active:
                bg_done = False  # a conversation went idle: worth archiving
                self.retry_gen += 1  # room may have freed: refused starts try again
            if not active:
                prof_last = 0.0
                if self.queue and not prefills:  # nothing running and nothing admitted
                    # nothing will free room: the pool is smaller than the request (shrunk under VRAM pressure; it grows back
                    # if the memory returns, every can_admit tries). A bounded wait, then a clear error (review M4)
                    now = time.time()
                    stuck_since = stuck_since or now
                    with self.cv:
                        # (the last can_admit: a request that fits was only not tried yet, e.g. behind a refused start)
                        for j in [j for j in self.queue if NO_ROOM_S > 0 and now - max(stuck_since, j.t_enq) >= NO_ROOM_S
                                  and not e.can_admit(len(j.ids) + adm.k + 2)]:
                            self.queue.remove(j)
                            msg = self.no_room_msg(len(j.ids), adm.k, now - max(stuck_since, j.t_enq))
                            print(f"[sched] ERROR, the request ends, the server goes on: {msg}", flush=True)
                            j.fail(SequenceFault(msg))
                        self.cv.wait(0.05)
                continue
            lp.mark("lookahead")
            if any(j.cancelled() and not j.finished for j in active):
                # [srv-disconnect] a reply whose client left ends before the next step (review M3: on DSV4 that step
                # could be a turn switch or a whole re-prefill for nobody)
                active = [j for j in active if not (j.cancelled() and j.check_done())]
                self.retry_gen += 1
                bg_done = False
            t_dec = time.time()
            try:
                for j in active:
                    if j.finished:
                        continue
                    stop = bool(j.stops and job_mod.STOP_ROLLBACK) and j.stop_risk()
                    near = j.tc is not None and not AHEAD_NEAR and j.tc.near()  # a forced close may come: nothing decoded ahead of it
                    if (j.stops and job_mod.STOP_ROLLBACK) or j.tc is not None:
                        e.set_no_ahead(j.slot, stop or near)
                lp.mark("noahead")
                others = active
                # logprobs replies on the constrained path step alone, the others as usual ([q4-logprobs-batch]: those the
                # engine takes in the batched launch step with the others, also when they are the only one)
                if any(j.lp is not None and not j.lpb for j in active):
                    others = [j for j in active if j.lp is None or j.lpb]
                    got = 0
                    for j in active:
                        if j.lp is not None and not j.lpb and not j.finished:
                            got += self.step_logprobs(j, active, tr)
                    others = [j for j in others if not j.finished]
                    if not others and not got and not prefills:  # paused / waiting: no hot spin (N-L7)
                        time.sleep(0.02)
                if not others:
                    pass
                elif len(others) == 1 and not others[0].lpb:
                    j = others[0]
                    if self.cur_slot != j.slot:
                        e.resume(j.slot)
                        self.cur_slot = j.slot
                    ts = time.time()
                    self.beat("step", self.call_limit("step", (j.slot,)))  # (DSV4: a switch may re-prefill)
                    if STEP_PROF:
                        p0 = _pc()
                    lp.mark("pre")
                    fc = j.tc is not None and j.tc.active()  # [forced-batch] time of the calls with a forced close in flight
                    toks = e.step()
                    self.in_start = False
                    lp.mark("call")
                    if fc:
                        self.forced_close_time(time.time() - ts)
                    lp.n = (len(toks), 1)
                    if not toks:  # no token (paused, refused by the engine's slot check ...): resume explicitly next time
                        self.cur_slot = -1
                    if STEP_PROF:
                        p1 = _pc()
                    tr("step", ts, 1, len(toks))
                    self.metrics.step(others, [len(toks)], time.time() - ts)
                    self.count_refills()
                    if STEP_PROF:
                        p2 = _pc()
                    lp.mark("metrics")
                    if self.faults(others) or j.finished:
                        continue
                    j.feed(toks)
                    self.no_progress(j, len(toks))
                    lp.mark("feed")
                    if not toks and not prefills:  # paused / waiting for room: no hot spin (N-L7; never while a prompt prefills, R4-L2)
                        time.sleep(0.02)
                    if STEP_PROF:
                        p3 = _pc()
                        gap = p0 - prof_last if prof_last else 0.0  # previous step's return -> this call
                        j.prof.append((p1 - p0, len(toks), p2 - p1, p3 - p2, gap, j.prof_detok, j.prof_emit))
                        j.prof_detok = j.prof_emit = 0.0
                        prof_last = p1
                else:
                    self.cur_slot = -1  # batch steps undo the queued-ahead single step
                    ts = time.time()
                    self.beat("batch step", self.call_limit("step", [j.slot for j in others]))
                    lp.mark("pre")
                    fc = any(j.tc is not None and j.tc.active() for j in others)
                    res = e.step_batch([j.slot for j in others])
                    self.in_start = False
                    lp.mark("call")
                    if fc:
                        self.forced_close_time(time.time() - ts)
                    lp.n = (sum(len(r) for r in res), len(others))
                    tr("batch", ts, len(others), sum(len(r) for r in res))
                    self.metrics.step(others, [len(r) for r in res], time.time() - ts)
                    self.count_refills()
                    lp.mark("metrics")
                    tf = time.time()
                    self.faults(others)
                    for j, toks in zip(others, res):
                        if not j.finished:
                            if j.lpb:  # (one token at a time: each reads its own row)
                                self.feed_lp(j, toks)
                            else:
                                j.feed(toks)
                            self.no_progress(j, len(toks))
                    lp.mark("feed")
                    tr("feed", tf, len(others))
                    if not any(res) and not prefills:  # every slot paused / waiting: no hot spin (N-L7; not while a prompt prefills, R4-L2)
                        time.sleep(0.02)
            except Exception as ex:
                for j in active:
                    j.fail(ex)
                active = []
            if adm.qa:
                qa.add(1, time.time() - t_dec)
            n_active = len(active)
            active = [j for j in active if not j.check_done()]
            lp.mark("done")
            if len(active) < n_active:
                self.retry_gen += 1  # room may have freed: refused starts try again
                if ink_rearm:  # [ink-ctx-arch] / [gptoss-rearm], Glimmer: a finished reply goes to host RAM while the server idles (no disk files)
                    bg_done = False


def bg_rearm_after_reply(profile, env, args=None):
    """[ink-ctx-arch] idle archiving re-armed after every finished reply: Inkling, ([gptoss-rearm]) gpt-oss and Glimmer (their
    archive is host RAM only; the 27B / Flash-Next / GLM / DSV4 keep the 1.3.5 rule: re-arm only after a reply without
    decode steps). Off-switches: INK_BG_REARM=0 (Inkling), GPTOSS_BG_REARM=0 (gpt-oss), GLIMMER_BG_REARM=0; 0 / false / off / no
    (any case) mean off ([gptoss-rearm] review L3).
    [disk-eager] the 27B and Flash-Next with --disk-cache and the opt-in --disk-eager: re-armed too, so the idle archiver
    copies the conversation after each reply and its file is written right away (the 27B writes a file whenever an
    archive is complete; Flash-Next FLASH_DISK_EAGER, set by the server)."""
    if (args is not None and getattr(args, "disk_eager", False) and getattr(args, "disk_cache", "")
            and getattr(profile, "family", None) in ("qwen38-27b", "qwen38-flash-next")):  # (model_profile Q27 / QFN)
        return True
    if getattr(profile, "is_inkling", False):
        key = "INK_BG_REARM"
    elif getattr(profile, "is_gptoss", False):
        key = "GPTOSS_BG_REARM"
    elif getattr(profile, "is_glimmer", False):
        key = "GLIMMER_BG_REARM"
    else:
        return False
    return (env.get(key) or "1").strip().lower() not in ("0", "false", "off", "no")
