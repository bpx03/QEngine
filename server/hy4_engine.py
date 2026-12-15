"""[hy4-p3c] HY4 (Tencent Hy4-flash W8A16) behind server/app.py's engine interface.

Mirrors server/dsv4_engine.py's single-sequence virtual-slot adapter for src/hy4/hy4_capi.cpp
(libqhy4.so), keeping zero runtime dependencies on DSV4 modules so Hy4 can be built and served
independently:
  - virtual slots with time-sliced decode (--max-active, --slice-passes, --archive-gib);
  - DFly2 5-layer speculative drafter (--dfly / --no-dfly, --dfly-tau default 0.45);
  - optional Engram residency (--engram-ram 0 = NVMe/disk default, 1 = host RAM);
  - Hy4-flash chat template markers (<think:opensource>, <tool_calls:opensource>,
    <tool_call:opensource>, <arg_key:opensource>, <arg_value:opensource>), thinking-budget
    forced close (Hy4ThinkIds), and tool_choice enforcement (Hy4ToolTier).
"""
import ctypes
import json
import os
import re
import time

import numpy as np

from content_markers import OUT_MARK, mark, unmark
from engine import SequenceFault
from steering import SteeringMixin
from think_budget import LOOP_WRAP, WRAP, EffortRules
from qe_env import env_str
import tool_choice as _tc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 1 << 30
GRAM_PASS = os.environ.get("QE_HY4_GRAM_PASS", "1") != "0"

HY4_START = "<｜hy_start:opensource｜>"
HY4_END = "<｜hy_end:opensource｜>"
HY4_THINK_START = "<think:opensource>"
HY4_THINK_END = "</think:opensource>"
HY4_TOOLCALLS_START = "<tool_calls:opensource>"
HY4_TOOLCALLS_END = "</tool_calls:opensource>"
HY4_TOOLCALL_START = "<tool_call:opensource>"
HY4_TOOLCALL_END = "</tool_call:opensource>"
HY4_ARGKEY_START = "<arg_key:opensource>"
HY4_ARGKEY_END = "</arg_key:opensource>"
HY4_ARGVAL_START = "<arg_value:opensource>"
HY4_ARGVAL_END = "</arg_value:opensource>"

HY4_EFFORT_RULES = EffortRules(
    "hy4-flash", ("high",), "high", "high",
    client={"minimal": "high", "low": "high", "medium": "high", "xhigh": "high", "max": "high"},
    other="high",
)


def marks(tok):
    """{token id: marked text} for Hy4's real thinking / tool-call special tokens (Detok)."""
    tags = (HY4_THINK_START, HY4_THINK_END, HY4_TOOLCALLS_START, HY4_TOOLCALLS_END,
            HY4_TOOLCALL_START, HY4_TOOLCALL_END)
    return {i: mark(t) for t in tags for i in [tok.token_to_id(t)] if i is not None}


def parse_tool_calls(text, tools, coerce=None):
    """Hy4-flash: <tool_calls:opensource><tool_call:opensource>name<arg_key:opensource>k</arg_key:opensource>
    <arg_value:opensource>v</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>."""
    schemas = {}
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties")
        schemas[f.get("name")] = props if isinstance(props, dict) and props else None
    calls = []
    if OUT_MARK in text:
        c0 = re.escape(mark(HY4_TOOLCALL_START))
        c1 = re.escape(mark(HY4_TOOLCALL_END))
        blocks = [unmark(b) for b in re.findall(c0 + "(.*?)(?:" + c1 + "|$)", text, re.S)]
    else:
        c0 = re.escape(HY4_TOOLCALL_START)
        c1 = re.escape(HY4_TOOLCALL_END)
        blocks = re.findall(c0 + "(.*?)(?:" + c1 + "|$)", text, re.S)
    arg_rx = re.compile(
        re.escape(HY4_ARGKEY_START) + "(.*?)" + re.escape(HY4_ARGKEY_END) + r"\s*" +
        re.escape(HY4_ARGVAL_START) + "(.*?)(?:" + re.escape(HY4_ARGVAL_END) + "|$)",
        re.S,
    )
    for block in blocks:
        name = block.split(HY4_ARGKEY_START, 1)[0].strip()
        if not re.fullmatch(r"[A-Za-z0-9_.:\-]{1,128}", name):
            continue
        props = schemas.get(name)
        args = {}
        for key, val in arg_rx.findall(block):
            key = key.strip()
            sch = (props or {}).get(key)
            if coerce is not None:
                val = coerce(val, sch)
            else:
                ptype = (sch or {}).get("type")
                if ptype != "string":
                    try:
                        val = json.loads(val)
                    except Exception:
                        pass
            args[key] = val
        calls.append({"name": name, "arguments": args})
    return calls


class Hy4ThinkIds:
    """Thinking-budget forced-close token sequences for Hy4-flash (<think:opensource> / </think:opensource>)."""

    def __init__(self, tok, after=""):
        self.start = tok.token_to_id(HY4_THINK_START)
        self.end = tok.token_to_id(HY4_THINK_END)
        self.hy_start = tok.token_to_id(HY4_START)
        self.tok, self.spaces = tok, {}
        self.ok = self.start is not None and self.end is not None
        body = env_str("QE_THINK_WRAP", WRAP).strip()
        loop_body = env_str("QE_THINK_LOOP_WRAP", LOOP_WRAP).strip()
        enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
        self.wrap = {p: enc(p + body + "\n" + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        self.wrap_loop = {p: enc(p + loop_body + "\n" + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        self.bare = {p: enc(p + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        k = 2 if after else 1
        self.wrap_max = max(len(v) for d in (self.wrap, self.wrap_loop) for v in d.values())
        for d in (self.wrap, self.wrap_loop, self.bare):
            for _p, ids in d.items():
                if not self.ok or ids.count(self.end) != 1 or len(ids) < k or ids[-k] != self.end:
                    self.ok = False

    def is_space(self, t):
        v = self.spaces.get(t)
        if v is None:
            v = self.spaces[t] = not self.tok.decode([t], skip_special_tokens=False).strip()
        return v

    def open_at_end(self, ids, im_start):
        stops = {x for x in (self.hy_start, im_start) if x is not None}
        for t in reversed(ids):
            if t == self.end:
                return False
            if t == self.start:
                return True
            if t in stops:
                return False
        return False


class Hy4ToolTier(_tc.Tier):
    """tool_choice enforcement for Hy4-flash (<tool_calls:opensource><tool_call:opensource>NAME)."""
    think_lead = ""

    def __init__(self, tok, think_ids, eos, im_start):
        self.tok, self.ti = tok, think_ids
        self.call = tok.token_to_id(HY4_TOOLCALLS_START)
        self.ok = self.call is not None
        self.blocked_think = {self.call, *eos}
        tc1 = tok.token_to_id(HY4_TOOLCALL_START)
        if tc1 is not None:
            self.blocked_think.add(tc1)
        self._masks = {}
        self._tries = {}

    def header(self, lead, name):
        pfx = lead + HY4_TOOLCALLS_START + HY4_TOOLCALL_START + name
        h = self.enc(pfx)
        for tail in (HY4_ARGKEY_START + "x" + HY4_ARGKEY_END + HY4_ARGVAL_START + "v" + HY4_ARGVAL_END + HY4_TOOLCALL_END,
                     HY4_TOOLCALL_END):
            f = self.enc(pfx + tail)
            k = 0
            while k < len(h) and k < len(f) and h[k] == f[k]:
                k += 1
            h = h[:k]
        return h


def mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return -1


class CtxNoRoom(SequenceFault):
    """The request's context KV could not grow."""


class PrefillCancelled(SequenceFault):
    """The request's cancel flag stopped its prefill at a chunk boundary."""


class Hy4CLib:
    """ctypes wrapper of src/hy4/hy4_capi.cpp (libqhy4.so)."""

    def __init__(self, lib, args):
        self.L = L = ctypes.CDLL(lib)
        L.hy4_create.restype = ctypes.c_void_p
        L.hy4_create.argtypes = [ctypes.c_char_p]
        for f in ("hy4_start", "hy4_step", "hy4_pos", "hy4_max_ctx"):
            getattr(L, f).restype = ctypes.c_int
        L.hy4_start.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.hy4_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.hy4_pos.argtypes = [ctypes.c_void_p]
        if hasattr(L, "hy4_stats"):
            L.hy4_stats.restype = ctypes.c_int
            L.hy4_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self.has_sched = hasattr(L, "hy4_resume")
        if self.has_sched:
            L.hy4_resume.restype = ctypes.c_int
            L.hy4_resume.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.hy4_prefill_part.restype = ctypes.c_int
            L.hy4_prefill_part.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            L.hy4_reusable.restype = ctypes.c_int
            L.hy4_reusable.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.hy4_set_live.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.hy4_end_live.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.has_abort = hasattr(L, "hy4_set_abort")
        if self.has_abort:
            L.hy4_set_abort.restype = None
            L.hy4_set_abort.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.has_follow = hasattr(L, "hy4_prefill_follow")
        if self.has_follow:
            L.hy4_prefill_follow.restype = None
            L.hy4_prefill_follow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.has_pfx = hasattr(L, "hy4_set_prefix_hint")
        if self.has_pfx:
            L.hy4_set_prefix_hint.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.hy4_prefix_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_long)]
        L.hy4_max_ctx.argtypes = [ctypes.c_void_p]
        L.hy4_set_sampling.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                                       ctypes.c_ulonglong]
        L.hy4_reset.argtypes = [ctypes.c_void_p]
        L.hy4_reset.restype = None
        L.hy4_end_request.restype = ctypes.c_double
        L.hy4_end_request.argtypes = [ctypes.c_void_p]
        L.hy4_trim.restype = ctypes.c_int
        L.hy4_trim.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.hy4_archive_info.restype = ctypes.c_int
        L.hy4_archive_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
                                       ctypes.POINTER(ctypes.c_long)]
        L.hy4_archive_pressure.argtypes = [ctypes.c_void_p]
        L.hy4_set_nocache.argtypes = [ctypes.c_void_p]
        L.hy4_kvpool_info.restype = ctypes.c_int
        L.hy4_kvpool_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                                      ctypes.POINTER(ctypes.c_long)]
        self.has_kvhost = hasattr(L, "hy4_kvhost_info")
        if self.has_kvhost:
            L.hy4_kvhost_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                                          ctypes.POINTER(ctypes.c_long)]
        self.has_logits = hasattr(L, "hy4_step_logits") and hasattr(L, "hy4_set_next") and hasattr(L, "hy4_vocab")
        if self.has_logits:
            L.hy4_step_logits.restype = ctypes.c_int
            L.hy4_step_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
            L.hy4_set_next.restype = ctypes.c_int
            L.hy4_set_next.argtypes = [ctypes.c_void_p, ctypes.c_int]
        for f in ("hy4_vocab", "hy4_eos"):
            if hasattr(L, f):
                getattr(L, f).restype = ctypes.c_int
                getattr(L, f).argtypes = []
        self.has_idle = hasattr(L, "hy4_ctx_idle")
        if self.has_idle:
            L.hy4_ctx_idle.restype = ctypes.c_int
            L.hy4_ctx_idle.argtypes = [ctypes.c_void_p]
        self.has_kvram = hasattr(L, "hy4_kv_in_ram") and hasattr(L, "hy4_kv_pool_tokens")
        if self.has_kvram:
            L.hy4_kv_in_ram.restype = ctypes.c_int
            L.hy4_kv_in_ram.argtypes = [ctypes.c_void_p]
            L.hy4_kv_pool_tokens.restype = ctypes.c_longlong
            L.hy4_kv_pool_tokens.argtypes = [ctypes.c_void_p]
        self.has_disk = hasattr(L, "hy4_persist") and hasattr(L, "hy4_disk_flush") and hasattr(L, "hy4_disk_info")
        if self.has_disk:
            L.hy4_persist.restype = None
            L.hy4_persist.argtypes = [ctypes.c_void_p]
            L.hy4_disk_flush.restype = ctypes.c_int
            L.hy4_disk_flush.argtypes = [ctypes.c_void_p, ctypes.c_double]
            L.hy4_disk_info.restype = ctypes.c_int
            L.hy4_disk_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self.has_mm = hasattr(L, "hy4_set_mm")
        if self.has_mm:
            L.hy4_set_mm.restype = None
            L.hy4_set_mm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self._mm_refs = None
        self.h = L.hy4_create(args.encode())
        if not self.h:
            raise RuntimeError("hy4_create failed (see the messages above)")
        self.max_ctx = L.hy4_max_ctx(self.h)
        self.kv_in_ram = bool(L.hy4_kv_in_ram(self.h)) if self.has_kvram else False
        self.kv_pool_tokens = int(L.hy4_kv_pool_tokens(self.h)) if self.has_kvram else self.max_ctx
        self.out = (ctypes.c_int * 32)()

    def set_sampling(self, t, top_p, top_k, min_p, seed):
        self.L.hy4_set_sampling(self.h, float(t), float(top_p), int(top_k), float(min_p), int(seed) & ((1 << 64) - 1))

    abort = None
    on_lost = None

    def _armed(self, fn, *a):
        if not self.has_abort or self.abort is None:
            return fn(*a)
        self.L.hy4_set_abort(self.h, ctypes.addressof(self.abort))
        try:
            return fn(*a)
        finally:
            self.L.hy4_set_abort(self.h, None)

    def _cancelled(self):
        if self.on_lost:
            self.on_lost()
        raise PrefillCancelled("cancelled while its prompt was prefilled (the client left)")

    def _lost(self):
        if self.on_lost:
            self.on_lost()
        raise CtxNoRoom("no VRAM for this request's context KV (a smaller --max-ctx avoids it)")

    @staticmethod
    def _cint_buf(ids):
        arr = ids if isinstance(ids, np.ndarray) and ids.dtype == np.int32 and ids.flags.c_contiguous else np.ascontiguousarray(ids, dtype=np.int32)
        return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(arr.size)

    @staticmethod
    def pack_mm(mm):
        if mm is None:
            return None
        emb, rope3, delta = mm
        emb_u16 = None
        if emb is not None:
            if isinstance(emb, np.ndarray):
                emb_u16 = np.ascontiguousarray(emb.view(np.uint16))
            else:
                import torch
                emb_u16 = np.ascontiguousarray(emb.detach().cpu().contiguous().view(torch.uint16).numpy())
        rope_i32 = np.ascontiguousarray(rope3, dtype=np.int32) if rope3 is not None else None
        return (emb_u16, rope_i32, int(delta))

    def set_mm(self, mm_packed):
        if not self.has_mm or mm_packed is None:
            return
        emb_u16, rope_i32, delta = mm_packed
        self._mm_refs = (emb_u16, rope_i32)
        ep = ctypes.c_void_p(emb_u16.ctypes.data) if emb_u16 is not None and emb_u16.size else None
        en = int(emb_u16.shape[0]) if emb_u16 is not None and emb_u16.size else 0
        rp = rope_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if rope_i32 is not None and rope_i32.size else None
        rn = int(rope_i32.shape[0]) if rope_i32 is not None and rope_i32.size else 0
        self.L.hy4_set_mm(self.h, ep, en, rp, rn, int(delta))

    def start(self, ids, cache=True):
        if not cache:
            self.L.hy4_set_nocache(self.h)
        _arr, ptr, n = self._cint_buf(ids)
        reuse = ctypes.c_int(0)
        t = self._armed(self.L.hy4_start, self.h, ptr, n, ctypes.byref(reuse))
        if t == -2:
            self._lost()
        if t == -5:
            self._cancelled()
        return t, reuse.value

    def stats(self):
        if not hasattr(self.L, "hy4_stats"):
            return None
        v = (ctypes.c_double * 7)()
        return list(v) if self.L.hy4_stats(self.h, v) else None

    def resume(self, ids):
        _arr, ptr, n = self._cint_buf(ids)
        return bool(self.L.hy4_resume(self.h, ptr, n))

    def reusable(self, ids):
        _arr, ptr, n = self._cint_buf(ids)
        return self.L.hy4_reusable(self.h, ptr, n)

    def prefix_hint(self, n):
        if self.has_pfx:
            self.L.hy4_set_prefix_hint(self.h, int(n))

    def prefix_info(self):
        if not self.has_pfx:
            return 0, 0
        m, u = ctypes.c_long(0), ctypes.c_long(0)
        self.L.hy4_prefix_info(self.h, ctypes.byref(m), ctypes.byref(u))
        return m.value, u.value

    def set_live(self, jid):
        self.L.hy4_set_live(self.h, int(jid))

    def end_live(self, jid):
        self.L.hy4_end_live(self.h, int(jid))

    def prefill_part(self, ids, follow=0):
        if self.has_follow:
            self.L.hy4_prefill_follow(self.h, max(0, int(follow)))
        _arr, ptr, n = self._cint_buf(ids)
        reuse = ctypes.c_int(0)
        r = self._armed(self.L.hy4_prefill_part, self.h, ptr, n, ctypes.byref(reuse))
        if r == -2:
            self._lost()
        if r == -5:
            self._cancelled()
        if r < 0:
            raise RuntimeError("context overflow")
        return reuse.value

    def archive_info(self):
        b, src, c = ctypes.c_double(0), ctypes.c_int(0), (ctypes.c_long * 4)()
        n = self.L.hy4_archive_info(self.h, ctypes.byref(b), ctypes.byref(src), c)
        srcs = ("", "held", "snapshot", "archive", "disk")
        return n, b.value, srcs[src.value] if 0 <= src.value < len(srcs) else "", list(c)

    def persist(self):
        if self.has_disk:
            self.L.hy4_persist(self.h)

    def disk_flush(self, seconds):
        return bool(self.L.hy4_disk_flush(self.h, float(seconds))) if self.has_disk else True

    def disk_info(self):
        if not self.has_disk:
            return 0, 0.0
        b = ctypes.c_double(0)
        n = self.L.hy4_disk_info(self.h, ctypes.byref(b))
        return int(n), float(b.value)

    def kvpool_info(self):
        v, hm, c = ctypes.c_double(0), ctypes.c_double(0), (ctypes.c_long * 5)()
        n = self.L.hy4_kvpool_info(self.h, ctypes.byref(v), ctypes.byref(hm), c)
        return n, v.value, hm.value, list(c)

    def kvhost_info(self):
        if not self.has_kvhost:
            return 0.0, 0.0, [0, 0, 0]
        pm, cm, c = ctypes.c_double(0), ctypes.c_double(0), (ctypes.c_long * 3)()
        self.L.hy4_kvhost_info(self.h, ctypes.byref(pm), ctypes.byref(cm), c)
        return pm.value, cm.value, list(c)

    def archive_pressure(self):
        self.L.hy4_archive_pressure(self.h)

    def ctx_idle(self):
        return self.L.hy4_ctx_idle(self.h) if self.has_idle else 1

    def end_request(self):
        return self.L.hy4_end_request(self.h)

    def trim(self, keep):
        return bool(self.L.hy4_trim(self.h, int(keep)))

    def step(self, cap=32):
        n = self.L.hy4_step(self.h, self.out, max(1, min(32, cap)))
        if n == -2:
            raise CtxNoRoom("no VRAM for this request's context KV (a smaller --max-ctx avoids it)")
        return [self.out[i] for i in range(n)]

    def step_logits(self):
        if not hasattr(self, "_lg"):
            self._lg = np.empty(self.L.hy4_vocab(), dtype=np.float32)
        n = self.L.hy4_step_logits(self.h, self._lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if n == -2:
            raise CtxNoRoom("no VRAM for this request's context KV (a smaller --max-ctx avoids it)")
        return self._lg[:n] if n > 0 else None

    def set_next(self, t):
        return self.L.hy4_set_next(self.h, int(t))


def _parse_tok_env(v, default):
    if not v:
        return default
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*", str(v))
    if not m:
        return default
    return int(float(m.group(1)) * {"": 1, "k": 1024, "m": 1024 * 1024}[m.group(2).lower()])


def hy4_engine_args(a):
    """Build the hy4_create argument string from server CLI flags."""
    given = getattr(a, "given", {}) or {}
    dfly_off = bool(getattr(a, "no_dfly", False) or getattr(a, "no_dspark", False))
    args = f"--ckpt {a.model} --ctx {a.max_ctx} --dfly {0 if dfly_off else 1}"
    dfly_tau = getattr(a, "dfly_tau", None)
    if dfly_tau is not None:
        args += f" --dfly-tau {float(dfly_tau)}"
    engram_ram = int(getattr(a, "engram_ram", 0) or 0)
    args += f" --engram-ram {1 if engram_ram else 0}"
    cpu_lane = "0" if getattr(a, "no_cpu_lane", False) else str(getattr(a, "cpu_lane", "auto") or "auto")
    if cpu_lane != "auto":
        args += f" --cpu-lane {cpu_lane}"
    cpu_threads = int(getattr(a, "cpu_threads", 0) or 0)
    if cpu_threads > 0:
        args += f" --cpu-threads {cpu_threads}"
    kv_ram = str(getattr(a, "kv_ram", "auto") or "auto")
    if "kv_ram" not in given and os.environ.get("HY4_KV"):
        kv_ram = os.environ["HY4_KV"].strip().lower()
    args += f" --kv-ram {kv_ram}"
    kv_ram_tokens = int(getattr(a, "kv_ram_tokens", 4194304) or 0)
    if "kv_ram_tokens" not in given and os.environ.get("HY4_KV_RAM_TOKENS"):
        kv_ram_tokens = _parse_tok_env(os.environ["HY4_KV_RAM_TOKENS"], kv_ram_tokens)
    if kv_ram_tokens > 0:
        args += f" --kv-ram-tokens {kv_ram_tokens}"
    if getattr(a, "tier_reset", False):
        args += " --tier-reset 1"
    arch_gib = getattr(a, "archive_gib", 32.0)
    if "archive_gib" in given or arch_gib <= 0 or kv_ram in ("vram", "0"):
        args += f" --archive-gib {arch_gib}"
    elif kv_ram_tokens > a.max_ctx:
        a.archive_gib = max(arch_gib, round(((kv_ram_tokens - a.max_ctx) * 14592.0) / GIB + 0.75, 2))
    if getattr(a, "route_margin", None) is not None:
        if not (a.route_margin <= 1.0):
            raise SystemExit("--route-margin: a value <= 1 (<= 0 = off)")
        args += f" --car-margin {a.route_margin if a.route_margin > 0 else -1}"
    if getattr(a, "drop_w", None) is not None:
        if not (0.0 <= a.drop_w <= 1.5):
            raise SystemExit("--drop-w: a value in [0, 1.5] (0 = exact routing)")
        args += f" --drop-w {a.drop_w}"
    disk_dir = getattr(a, "disk_cache", "") or ""
    if disk_dir:
        args += f" --disk-cache {disk_dir} --disk-cache-gb {float(getattr(a, 'disk_cache_gb', 200.0))}"
        if getattr(a, "disk_eager", False):
            args += " --disk-eager 1"
    ea = getattr(a, "engine_args", "") or ""
    vdev = str(getattr(a, "vision_device", "") or "cpu")
    if getattr(a, "vision", 0) and not vdev.startswith("cpu") and "--reserve-gb" not in ea:
        # Leave headroom on the vision GPU for PyTorch ViT activations up to 4K (3840x2160)
        args += " --reserve-gb 1.5"
    if ea:
        args += " " + ea
    return args


def _sample_host(x, samp, rng):
    temp, top_p, top_k, min_p, _seed = samp
    if not np.isfinite(x).any() or temp <= 0:
        return int(np.argmax(x))
    k = top_k if 0 < top_k <= 64 else 64
    idx = np.argpartition(-x, min(k, x.shape[0]) - 1)[:k]
    idx = idx[np.isfinite(x[idx])]
    v = x[idx].astype(np.float64) / temp
    o = np.argsort(-v)
    idx, v = idx[o], v[o]
    p = np.exp(v - v[0])
    p /= p.sum()
    if min_p > 0:
        keep = p >= min_p * p[0]
        idx, p = idx[keep], p[keep]
    if top_p < 1.0:
        cut = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:cut], p[:cut]
    p = p / p.sum()
    return int(rng.choice(idx, p=p))


class _Seq:
    __slots__ = ("ids", "ids_arr", "mm", "jid", "hint", "fed", "reuse", "first", "out", "samp", "sw", "limit", "done", "served",
                 "cache", "mask", "sio", "constrained", "ban", "pf_s", "trim_ok", "rng", "banmask", "trim_lost",
                 "check", "gbuf", "abort")

    def __init__(self, ids, jid, hint, limit, mm=None):
        self.ids, self.jid, self.hint = list(ids), jid, hint
        self.ids_arr = np.ascontiguousarray(self.ids, dtype=np.int32)
        self.mm = Hy4CLib.pack_mm(mm)
        self.fed, self.reuse, self.first, self.out = 0, None, None, []
        self.samp = (0.0, 1.0, 0, 0.0, 0)
        self.sw, self.limit, self.done, self.served, self.cache = 0, limit, False, False, True
        self.mask = self.sio = None
        self.constrained, self.ban, self.pf_s = False, (), 0.0
        self.trim_ok, self.rng, self.banmask = True, None, None
        self.trim_lost = False
        self.abort = None
        self.check, self.gbuf = None, None


class Hy4Engine(SteeringMixin):
    """QEngine slot-engine adapter over libqhy4.so (Hy4-flash W8A16 + DFly2 + INT8/BF16 Engram)."""

    def __init__(self, a, vocab=None):
        self.a = a
        self.lib_path = a.engine_lib
        given = getattr(a, "given", {}) or {}
        if "slice_passes" not in given:
            a.slice_passes = 64
        a.slice_passes = max(1, int(getattr(a, "slice_passes", 64)))
        a.max_active = max(1, int(getattr(a, "max_active", 8)))
        ma = mem_available()
        if 0 <= ma < 150 * GIB:
            print(f"[hy4] note: MemAvailable {ma / GIB:.1f} GiB (Hy4 W8A16 host experts need ~141 GiB pinned RAM)",
                  flush=True)
        t0 = time.time()
        self.c = c = Hy4CLib(a.engine_lib, hy4_engine_args(a))
        self.lib, self.h = c.L, c.h
        self.max_t = self.max_t_engine = c.max_ctx
        self.kv_in_ram = bool(c.kv_in_ram)
        self.pool_tokens = int(c.kv_pool_tokens)
        print(f"[hy4] engine ready in {time.time() - t0:.0f} s; context {c.max_ctx}, "
              f"KV {'host RAM' if self.kv_in_ram else 'VRAM'} (pool {self.pool_tokens} tokens)", flush=True)
        self.sched = c.has_sched and a.archive_gib > 0 and not a.serial and not a.tier_reset
        print(f"[hy4] requests: {'time-sliced (chunks %d, slices %d, max_active %d)' % (a.prefill_chunk, a.slice_passes, a.max_active) if self.sched else 'one at a time'}",
              flush=True)
        self.slots = [max(64, c.max_ctx - 9)] * (a.max_active if self.sched else 1)
        self._vocab = c.L.hy4_vocab() if hasattr(c.L, "hy4_vocab") else vocab
        self.eos = c.L.hy4_eos() if hasattr(c.L, "hy4_eos") else 120025
        self.par = {"mode": "hy4", "why": "one active sequence; requests time-sliced" if self.sched else "one request at a time"}
        self.refused = {}
        self.fns = {"hy4_disk_flush"} if c.has_disk else set()
        self.caps = {"chunked": True, "batch": True, "cache": True, "archive": True, "monitor": True, "stops": True,
                     "grammar": c.has_logits, "logprobs": False, "vision": c.has_mm, "qe_ban_tokens": c.has_logits}
        self.seqs = {}
        self.jid = 0
        self.held = None
        c.on_lost = self._lost_hold
        self.slot_faults = {}
        self.n_faults = 0
        self.want = None
        self.turn, self.passes = None, 0
        self.bound = None
        self.last_src = ""
        self.counters = {"switches": 0, "reprefills": 0, "chunks": 0, "constrained_steps": 0,
                         "gram_passes": 0, "gram_tokens": 0, "gram_viol": 0,
                         "refill_tokens": 0, "refill_s": 0.0}
        self.refill_new = []
        self._in_pf = False
        self.rng = np.random.default_rng()

    # ---- capabilities
    def has(self, feature):
        return bool(self.caps.get(feature, False))

    def missing_optional(self):
        return [g for g, ok in self.caps.items() if not ok]

    def par_info(self):
        return dict(self.par)

    def set_exit_hook(self, fn):
        return False

    def vocab(self):
        return self._vocab

    def warmup(self, greedy=False, sampling=True):
        return 0.0

    def set_concurrent(self, on=True):
        pass

    def set_lookahead(self, on):
        pass

    def can_prefill_multi(self):
        return False

    def prefill_pass_bound(self):
        return False

    def prefill_multi(self, slots, budget, caps=None):
        return None

    def add_corpus(self, ids):
        pass

    def set_no_lookup(self, slot, off=True):
        pass

    def set_prio(self, slot, prio):
        pass

    def set_penalty(self, presence=0.0, frequency=0.0, seed=()):
        return False

    def watch_stops(self, slot, on=True):
        pass

    def set_no_ahead(self, slot, on):
        pass

    def drafts(self, slot):
        return []

    def fault_count(self):
        return self.n_faults

    def slot_fault(self, slot):
        return self.slot_faults.get(slot)

    def _lost_hold(self):
        self.held = None

    def pause_state(self):
        return None

    def pause_for(self, n, prio):
        return False

    def pool_now(self):
        return self.pool_tokens

    def persist(self):
        self.c.persist()

    def disk_flush(self, seconds):
        return self.c.disk_flush(seconds)

    def num_disk_archives(self):
        return self.c.disk_info()[0]

    def num_pinned(self):
        return 0

    def last_copied(self):
        return 0

    def last_from_archive(self):
        return self.last_src == "archive"

    def num_archives(self):
        return self.c.archive_info()[0]

    def archive_more(self, budget=64 << 20):
        return True

    def mem_guard(self):
        self.c.archive_pressure()

    def mem_pressure(self):
        self.c.archive_pressure()

    def idle_tick(self):
        if not self.seqs and not self.a.tier_reset and hasattr(self.c, "ctx_idle"):
            self.c.ctx_idle()

    def reset(self):
        self.c.L.hy4_reset(self.h)
        self.held = None

    def close(self):
        pass

    # ---- admission
    def can_admit(self, n):
        return len(self.seqs) < len(self.slots) and n <= self.max_t

    def probe_cached(self, ids):
        return self.c.reusable(list(ids)) if ids and self.c.has_sched else 0

    # ---- prefill
    def start_begin(self, ids, k=5, affinity=0, hint=0, mm=None):
        if mm is not None and not self.caps["vision"]:
            raise RuntimeError("this engine has no image input (rebuild libqhy4.so with hy4_set_mm)")
        from engine import StartRefused
        if len(ids) + 16 > self.max_t:
            raise StartRefused(StartRefused.TOO_LONG)
        slot = next((i for i in range(len(self.slots)) if i not in self.seqs), None)
        if slot is None:
            raise StartRefused(StartRefused.NO_ROOM)
        self.jid += 1
        self.seqs[slot] = _Seq(ids, self.jid, int(hint or 0), self.max_t, mm=mm)
        self.bound = slot
        return slot

    def set_trim(self, slot, on):
        s = self.seqs.get(slot)
        if s is not None:
            s.trim_ok = bool(on)

    def set_no_cache(self, slot):
        s = self.seqs.get(slot)
        if s is not None:
            s.cache = False

    def set_sampling(self, temperature, top_p=1.0, top_k=0, min_p=0.0, seed=0):
        s = self.seqs.get(self.bound)
        if s is not None:
            s.samp = (float(temperature), float(top_p), int(top_k or 0), float(min_p or 0.0), int(seed) & 0xFFFFFFFF)

    def _apply_sampling(self, s, bump):
        t, p, k, m, seed = s.samp
        if bump:
            s.sw += 1
            seed = (seed + 0x9E3779B1 * s.sw) & 0xFFFFFFFF
        self.c.set_sampling(t, p, k, m, seed)

    def call_tokens(self, kind, slots=()):
        if kind == "prefill":
            return max((len(s.ids) - s.fed for s in self.seqs.values() if s.first is None), default=0)
        live = [x for x in slots if x in self.seqs and self.seqs[x].first is not None]
        if len(live) > 1:
            live = [self._next_turn(live)[0]]
        n = 0
        for x in live:
            s = self.seqs[x]
            if x != self.held or ((s.ban or s.check is not None) and s.trim_lost):
                n = max(n, len(s.ids) + len(s.out))
        return n

    def prefill_pos(self, slot):
        s = self.seqs.get(slot)
        return -1 if s is None or s.first is not None else s.fed

    def num_prefills(self):
        return sum(1 for s in self.seqs.values() if s.first is None)

    def set_abort_flag(self, slot, flag):
        s = self.seqs.get(slot)
        if s is not None:
            s.abort = flag

    def prefill_more(self, budget, slot=None):
        self._in_pf = True
        if slot is None:
            slot = max((i for i, s in self.seqs.items() if s.first is None), key=lambda i: self.seqs[i].jid)
        s = self.seqs.get(slot)
        self.c.abort = s.abort if s is not None and getattr(self.c, "has_abort", False) else None
        try:
            return self._prefill_more(budget, slot)
        except PrefillCancelled:
            if s is not None:
                s.fed = max(s.fed, min(len(s.ids), int(self.c.L.hy4_pos(self.c.h))))
            return False
        finally:
            self._in_pf = False
            self.c.abort = None

    def _prefill_more(self, budget, slot=None):
        if slot is None:
            slot = max((i for i, s in self.seqs.items() if s.first is None), key=lambda i: self.seqs[i].jid)
        s = self.seqs[slot]
        if s.first is not None:
            return True
        c, ids, ids_arr = self.c, s.ids, s.ids_arr
        s.served = True
        if self.held != slot:
            self._apply_sampling(s, False)
        ch = int(budget) if budget and budget > 0 else 0
        # Always chunk long prefills when time-slicing is on (even if alone) so queued short requests
        # can cut in between 4K chunks (~4-6 s) and dashboard prefill progress updates live.
        if self.sched and 0 < ch < (1 << 30):
            if s.reuse is None and s.cache:
                s.fed = c.reusable(ids_arr)
            if len(ids) - s.fed > ch:
                if not s.cache and s.reuse is None:
                    c.L.hy4_set_nocache(c.h)
                if s.reuse is not None:
                    c.end_live(s.jid)
                c.prefix_hint(s.hint)
                if s.mm is not None:
                    c.set_mm(s.mm)
                tp = time.time()
                r = c.prefill_part(ids_arr[:s.fed + ch], 0)
                s.pf_s += time.time() - tp
                c.set_live(s.jid)
                self.held = slot
                if s.reuse is None:
                    s.reuse = r
                s.fed += ch
                self.counters["chunks"] += 1
                return False
        if not s.cache and s.reuse is None:
            c.L.hy4_set_nocache(c.h)
        if s.reuse is not None:
            c.end_live(s.jid)
        c.prefix_hint(s.hint)
        if s.mm is not None:
            c.set_mm(s.mm)
        tp = time.time()
        if s.constrained:
            r = c.prefill_part(ids_arr[:-1]) if len(ids) > 1 else 0
            self.held = slot
            c.set_next(ids[-1])
            t = self._masked_step(s)
            reuse = r
        else:
            t, reuse = c.start(ids_arr, True)
            if t >= 0 and s.ban and t in s.ban:
                self.held = slot
                s.out = []
                self._back_to(s, len(ids))
                t = self._masked_step(s, s.banmask)
                self.counters["ban_redo"] = self.counters.get("ban_redo", 0) + 1
        s.pf_s += time.time() - tp
        if t < 0:
            raise RuntimeError("context overflow")
        if self.sched:
            c.set_live(s.jid)
        self.held = slot
        if s.reuse is None:
            s.reuse = reuse
        s.fed, s.first, s.out = len(ids), t, [t]
        self.last_src = c.archive_info()[2]
        return True

    def start_finish(self, slot=None):
        s = self.seqs[slot]
        self.want = slot
        if self.held == slot:
            self.turn, self.passes = slot, 0
        return s.first, s.reuse or 0, slot

    # ---- decode
    def set_limit(self, slot, tokens):
        s = self.seqs.get(slot)
        if s is not None:
            s.limit = max(0, int(tokens))

    def resume(self, slot):
        self.want = slot

    def _activate(self, slot):
        if self.held == slot:
            return None
        s, c = self.seqs[slot], self.c
        self._apply_sampling(s, True)
        self.counters["switches"] += 1
        self.held = slot
        seq = s.ids + s.out
        if c.resume(seq):
            if self.sched:
                c.set_live(s.jid)
            return None
        self.counters["reprefills"] += 1
        if len(seq) + 16 > self.max_t:
            return -1
        tp = time.time()
        if s.mm is not None:
            c.set_mm(s.mm)
        if s.constrained:
            r = c.prefill_part(seq[:-1])
            c.set_next(seq[-1])
            if self.sched:
                c.set_live(s.jid)
            self._refilled(slot, len(seq) - 1 - max(0, r or 0), tp)
            return None
        t, reuse = c.start(seq, True)
        if self.sched:
            c.set_live(s.jid)
        self._refilled(slot, len(seq) - max(0, reuse or 0), tp)
        return t

    def _refilled(self, slot, n, tp):
        dt = time.time() - tp
        self.counters["refill_tokens"] += max(0, n)
        self.counters["refill_s"] += dt
        self.refill_new.append((slot, max(0, n), dt, self._in_pf))

    def take_refills(self):
        r, self.refill_new = self.refill_new, []
        return r

    def _pass(self, slot):
        s = self.seqs.get(slot)
        if s is None or s.first is None or s.limit <= 0:
            return []
        try:
            return self._pass_i(slot, s)
        except CtxNoRoom as ex:
            self.slot_faults[slot] = str(ex)
            self.n_faults += 1
            s.limit = 0
            return []

    def _pass_i(self, slot, s):
        r = self._activate(slot)
        if r is not None:
            toks = [] if r < 0 else [r]
        elif s.constrained and s.check is not None and GRAM_PASS and (s.samp[0] <= 0 or s.samp[2] == 1):
            toks = self._gram_pass(s)
        elif s.constrained:
            t = self._masked_step(s)
            toks = [] if t < 0 else [t]
        else:
            toks = self.c.step(min(32, s.limit))
            if s.ban and any(t in s.ban for t in toks):
                toks = self._unban(s, toks)
        toks = toks[:s.limit]
        s.out += toks
        s.limit -= len(toks)
        return toks

    def step(self):
        slot = self.want if self.want in self.seqs else self.turn
        if slot not in self.seqs:
            slot = next((i for i, s in self.seqs.items() if s.first is not None), None)
            if slot is None:
                return []
        self.turn = slot
        return self._pass(slot)

    def step_batch(self, slots):
        live = [x for x in slots if x in self.seqs and self.seqs[x].first is not None]
        if not live:
            return [[] for _ in slots]
        self.turn, self.passes = self._next_turn(live)
        self.passes += 1
        toks = self._pass(self.turn)
        return [toks if x == self.turn else [] for x in slots]

    def _next_turn(self, live):
        if self.turn not in live or self.passes >= self.a.slice_passes:
            nxt = [x for x in sorted(live) if self.turn is None or x > self.turn]
            return (nxt[0] if nxt else sorted(live)[0]), 0
        return self.turn, self.passes

    def trim(self, slot, pos):
        if self.held != slot or slot not in self.seqs or not self.seqs[slot].trim_ok:
            return False
        return self.c.trim(int(pos))

    def release(self, slot):
        self.slot_faults.pop(slot, None)
        s = self.seqs.pop(slot, None)
        if s is None:
            return
        if self.want == slot:
            self.want = None
        if self.turn == slot:
            self.turn, self.passes = None, 0
        if self.sched:
            self.c.end_live(s.jid)
        if self.held == slot:
            self.held = None
        self._log(s)
        if s.served and not self.seqs:
            try:
                self.c.end_request()
            except Exception:
                pass

    def _log(self, s):
        try:
            na, ab, _src, cnt = self.c.archive_info()
            pm, pu = self.c.prefix_info()
            print(f"[hy4] request: prompt {len(s.ids)}, reused {s.reuse or 0} ({self.last_src or 'none'}), "
                  f"completion {max(0, len(s.out))}, prefill {s.pf_s:.3f} s; archive {na} ({ab / 1e9:.2f} GB, "
                  f"saved {cnt[0]} loaded {cnt[1]} dropped {cnt[2]}); switches {s.sw}; shared prefixes made {pm} used {pu}",
                  flush=True)
            if (st := self.c.stats()) is not None:
                print("[hy4] stats: passes %d tokens %d pass_ms %.1f lane_ms %.1f route_ms %.1f host_gb %.3f lane_gb %.3f"
                      % tuple(st), flush=True)
        except Exception as ex:
            print(f"[hy4] request line: {ex!r}", flush=True)

    # ---- monitoring
    def pool_info(self, convs=True):
        c = self.c
        (na, ab, src, cnt), (kn, kv, kh, kc), (hp, hc, hn), (pm, pu), (nd, db) = (
            c.archive_info(), c.kvpool_info(), c.kvhost_info(), c.prefix_info(), c.disk_info())
        cur = self.turn if self.turn in self.seqs else self.held
        slots = []
        off = 0
        for i in range(len(self.slots)):
            s = self.seqs.get(i)
            pos = (s.fed if s.first is None else len(s.ids) + len(s.out)) if s is not None else 0
            cap = self.max_t if (s is not None or i == 0) else 0
            if cap > 0 and off + cap > self.pool_tokens:
                cap = max(0, self.pool_tokens - off)
            slots.append({"off": off, "cap": cap, "pos": pos,
                          "active": s is not None, "used": 0, "prio": 1,
                          "paused": bool(s is not None and s.first is not None and i != cur), "vram": False})
            off += cap
        d = {"held": c.L.hy4_pos(c.h), "max_ctx": self.max_t,
             "mode": (f"time-sliced, up to {self.a.max_active} in service" if self.sched else "one at a time"),
             "archive": {"entries": na, "bytes": ab, "last_src": src, "saved": cnt[0], "loaded": cnt[1],
                         "dropped": cnt[2], "skipped": cnt[3], "cap_gib": self.a.archive_gib},
             "prefix": {"made": pm, "used": pu}, "sched": dict(self.counters),
             "refills": {"count": self.counters["reprefills"], "tokens": self.counters["refill_tokens"],
                         "s": round(self.counters["refill_s"], 3)}}
        es = c.stats()
        if es is not None:
            d["passes"] = dict(zip(("passes", "tokens", "pass_ms", "lane_ms", "route_ms", "host_gb", "lane_gb"), es))
        return {"pool_tokens": self.pool_tokens, "max_context": self.max_t, "slots": slots, "conversations": [],
                "archives": {"ram": na, "ram_bytes": ab, "disk": nd, "disk_bytes": db, "pinned_bytes": hp * 1e6, "pinned_used": 0},
                "events": {"grow": 0, "move": kc[1], "evict": kc[3], "pause": 0, "resume": cnt[1]}, "paused": 0, "hy4": d}

    # ---- grammar / thinking budget / tool_choice
    def mask_buffer(self, slot):
        s = self.seqs[slot]
        if s.mask is None:
            s.mask = np.full((8, (self._vocab + 31) // 32), 0xFFFFFFFF, np.uint32)
        return s.mask

    def spec_io(self, slot):
        s = self.seqs[slot]
        if s.sio is None:
            s.sio = np.zeros(32, np.int32)
        return s.sio

    def constrain(self, slot, on=True):
        if on and not self.caps["grammar"]:
            raise RuntimeError("this HY4 library has no hy4_step_logits (grammar off)")
        self.mask_buffer(slot)
        self.seqs[slot].constrained = bool(on)
        self.seqs[slot].check = None

    def set_check(self, slot, fn):
        s = self.seqs.get(slot)
        if s is not None:
            s.check = fn
            if fn is not None and s.gbuf is None:
                s.gbuf = np.zeros((self._vocab + 31) // 32, np.uint32)

    def _gram_pass(self, s):
        base = len(s.ids) + len(s.out)
        toks = self.c.step(min(32, s.limit))
        if not toks:
            return []
        k, bad = s.check(toks, s.gbuf)
        self.counters["gram_passes"] += 1
        self.counters["gram_tokens"] += k
        if not bad:
            if k < len(toks) and not self.c.trim(base + k):
                s.trim_lost = True
                self.held = None
            return toks[:k]
        self.counters["gram_viol"] += 1
        s.out += toks[:k]
        self._back_to(s, base + k)
        del s.out[len(s.out) - k:]
        t = self._masked_step(s, s.gbuf)
        return toks[:k] + ([] if t < 0 else [t])

    def constrained(self, slot):
        s = self.seqs.get(slot)
        return bool(s is not None and s.constrained)

    def ban_tokens(self, slot, ids):
        s = self.seqs[slot]
        s.ban = frozenset(int(t) for t in ids)
        s.banmask = None
        if s.ban:
            m = np.full((self._vocab + 31) // 32, 0xFFFFFFFF, np.uint32)
            for t in s.ban:
                m[t >> 5] &= np.uint32(~(1 << (t & 31)) & 0xFFFFFFFF)
            s.banmask = m

    def _back_to(self, s, n):
        seq = s.ids + s.out
        if self.c.trim(n):
            return
        tp = time.time()
        s.trim_lost = True
        if s.mm is not None:
            self.c.set_mm(s.mm)
        r = self.c.prefill_part(seq[:n - 1])
        self.c.set_next(seq[n - 1])
        self.counters["reprefills"] += 1
        self._refilled(self.held, n - 1 - max(0, r or 0), tp)

    def _unban(self, s, toks):
        k = next(i for i, t in enumerate(toks) if t in s.ban)
        base = len(s.ids) + len(s.out)
        s.out += toks[:k]
        self._back_to(s, base + k)
        del s.out[len(s.out) - k:]
        t = self._masked_step(s, s.banmask)
        self.counters["ban_redo"] = self.counters.get("ban_redo", 0) + 1
        return toks[:k] + ([] if t < 0 else [t])

    def _masked_step(self, s, mask=None):
        x = self.c.step_logits()
        if x is None:
            return -1
        self.counters["constrained_steps"] += 1
        m = mask if mask is not None else (s.mask[0] if s.mask is not None else None)
        if m is not None:
            bits = np.unpackbits(m.view(np.uint8), bitorder="little")[:x.shape[0]].astype(bool)
            x = np.where(bits, x, -np.inf)
        if s.rng is None:
            s.rng = np.random.default_rng(s.samp[4] + 0x9E3779B1 * s.sw)
        t = _sample_host(x, s.samp, s.rng)
        self.c.set_next(t)
        return t
