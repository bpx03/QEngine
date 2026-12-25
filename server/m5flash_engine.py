"""Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) behind server/core/app.py's engine interface.

Adapts src/models/mistral5_flash/capi.cpp (libqm5flash.so) to QEngine's slot-engine contract
(mirroring server/dsv4_engine.py), giving Mistral 5 Flash the unified OpenAI + Anthropic server,
Tekken tokenizer (server/formats/tekken.py), MistralFormat (server/formats/mistral.py), lazy
0-VRAM Pixtral vision (server/features/vision_mistral.py via vram_lend), structured outputs /
tool_choice / thinking-budget masks (m5c_step_logits), live :9393 dashboard, and TP-independent
RAM + NVMe .m5k conversation archiving:

  - virtual slots with time-sliced decode (--max-active, --slice-passes, --archive-gib);
  - chunked prefill (live progress + abort check at chunk boundaries);
  - native MXFP4 routed experts + load-time W8A16 INT8 trunk + unified 1M BF16 KV cache;
  - adaptive MTP speculative drafter (M5_DF_OPT=1, up to k=3 drafts/step);
  - content-hashed image token IDs (>= IMG_TOKEN) mapped to BF16 vision embeddings on prefill
    and preserved in RAM/NVMe archive keys for 0 ms image prefix reuse.
"""
import bisect
import contextlib
import ctypes
import json
import os
import time

import numpy as np

from engine import EngineRefused, SequenceFault
from features.steering import SteeringMixin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 1 << 30
IMG_TOKEN_MIN = 1 << 30  # server/features/vision.py IMG_TOKEN content-hash threshold
IMG_PLACEHOLDER = 10     # Mistral 5 [IMG] token id (safe vocab index for tok_emb lookup)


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


def _sample_host(logits, samp, rng):
    """Host sampler for constrained (grammar / tool_choice / ban / thinking-budget) steps."""
    temp, top_p, top_k, min_p, _seed = samp
    x = np.asarray(logits, dtype=np.float32)
    if temp <= 0.0 or top_k == 1:
        return int(np.argmax(x))
    x = x / float(temp)
    mx = float(np.max(x))
    if not np.isfinite(mx):
        return 0
    if top_k > 0 and top_k < x.size:
        idx = np.argpartition(x, -top_k)[-top_k:]
        vals = x[idx]
    else:
        idx = None
        vals = x
    p = np.exp(vals - mx).astype(np.float64)
    if min_p > 0.0:
        p = np.where(p >= float(min_p) * float(np.max(p)), p, 0.0)
    s = float(p.sum())
    if s <= 0.0:
        return int(np.argmax(x))
    p /= s
    if 0.0 < top_p < 1.0:
        order = np.argsort(p)[::-1]
        sp = p[order]
        cs = np.cumsum(sp)
        cut = int(np.searchsorted(cs, top_p)) + 1
        keep = order[:max(1, cut)]
        kp = p[keep]
        kp /= kp.sum()
        pick = int(rng.choice(keep, p=kp))
    else:
        pick = int(rng.choice(p.size, p=p))
    return int(idx[pick]) if idx is not None else pick


class M5FlashCLib:
    """ctypes wrapper of src/models/mistral5_flash/capi.cpp (libqm5flash.so)."""

    def __init__(self, lib, args):
        self._apply_env(args)
        self.L = L = ctypes.CDLL(lib)
        L.m5c_create.restype = ctypes.c_void_p
        L.m5c_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.m5c_forward.restype = ctypes.c_int
        L.m5c_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.has_mm = hasattr(L, "m5c_forward_embeds")
        if self.has_mm:
            L.m5c_forward_embeds.restype = ctypes.c_int
            L.m5c_forward_embeds.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
            ]
        L.m5c_vram_reserve.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        L.m5c_vram_release.argtypes = [ctypes.c_void_p]
        self.has_vram_lend = hasattr(L, "m5c_vram_lend")
        if self.has_vram_lend:
            L.m5c_vram_lend.restype = ctypes.c_size_t
            L.m5c_vram_lend.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.has_drv_gate = hasattr(L, "m5c_drv_gate")
        if self.has_drv_gate:
            L.m5c_drv_gate.restype = ctypes.c_int
            L.m5c_drv_gate.argtypes = [ctypes.c_int]
        L.m5c_logits.restype = ctypes.POINTER(ctypes.c_float)
        L.m5c_logits.argtypes = [ctypes.c_void_p]
        self.has_logits = hasattr(L, "m5c_step_logits")
        if self.has_logits:
            L.m5c_step_logits.restype = ctypes.POINTER(ctypes.c_float)
            L.m5c_step_logits.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "m5c_fetch_row_logits"):
            L.m5c_fetch_row_logits.restype = ctypes.POINTER(ctypes.c_float)
            L.m5c_fetch_row_logits.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "m5c_set_copy_logits"):
            L.m5c_set_copy_logits.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5c_reset.argtypes = [ctypes.c_void_p]
        for fn in ("m5c_pos", "m5c_max_ctx", "m5c_vocab", "m5c_num_gpus", "m5c_vram_slots", "m5c_kv_cap", "m5c_kv_in_ram", "m5c_has_mtp"):
            if hasattr(L, fn):
                getattr(L, fn).restype = ctypes.c_int
                getattr(L, fn).argtypes = [ctypes.c_void_p]
        L.m5c_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5c_restore.restype = ctypes.c_int
        L.m5c_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5c_archive_save.restype = ctypes.c_int
        L.m5c_archive_save.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.has_arch_snap = hasattr(L, "m5c_archive_save_snap")
        if self.has_arch_snap:
            L.m5c_archive_save_snap.restype = ctypes.c_int
            L.m5c_archive_save_snap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                ctypes.c_int, ctypes.c_int]
        self.has_arch_ram = hasattr(L, "m5c_archive_save_ram")
        if self.has_arch_ram:
            L.m5c_archive_save_ram.restype = ctypes.c_int
            L.m5c_archive_save_ram.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.m5c_archive_restore.restype = ctypes.c_int
        L.m5c_archive_restore.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.has_arch_ex = hasattr(L, "m5c_archive_restore_ex")
        if self.has_arch_ex:
            L.m5c_archive_restore_ex.restype = ctypes.c_int
            L.m5c_archive_restore_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            L.m5c_archive_reusable.restype = ctypes.c_int
            L.m5c_archive_reusable.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            L.m5c_archive_stats.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_int),
            ]
        if hasattr(L, "m5c_archive_pressure"):
            L.m5c_archive_pressure.argtypes = [ctypes.c_void_p]
        self.has_disk = hasattr(L, "m5c_disk_persist")
        if self.has_disk:
            L.m5c_disk_persist.argtypes = [ctypes.c_void_p]
            L.m5c_disk_flush.restype = ctypes.c_int
            L.m5c_disk_flush.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.has_abort = hasattr(L, "m5c_set_abort")
        if self.has_abort:
            L.m5c_set_abort.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.m5c_set_mtp_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5c_spec_begin.restype = ctypes.c_int
        L.m5c_spec_begin.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                     ctypes.c_ulonglong, ctypes.c_int, ctypes.c_float]
        self.has_spec_k = hasattr(L, "m5c_spec_begin_k")
        if self.has_spec_k:
            L.m5c_spec_begin_k.restype = ctypes.c_int
            L.m5c_spec_begin_k.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                                           ctypes.c_ulonglong, ctypes.c_int, ctypes.c_float]
        L.m5c_spec_step.restype = ctypes.c_int
        L.m5c_spec_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        L.m5c_spec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        L.m5c_stats.restype = ctypes.c_char_p
        L.m5c_stats.argtypes = [ctypes.c_void_p]
        L.m5c_destroy.argtypes = [ctypes.c_void_p]

        max_ctx = int(getattr(args, "max_ctx", 1048576) or 1048576)
        chunk = int(getattr(args, "prefill_chunk", 8192) or 8192)
        threads = int(getattr(args, "cpu_threads", 0) or 0)
        lane_cores = str(os.environ.get("M5_LANE_CORES", "") or "")
        self.h = L.m5c_create(args.model.encode(), max_ctx, chunk, threads, lane_cores.encode(), 1)
        if not self.h:
            raise EngineRefused(f"libqm5flash.so failed to load {args.model}")
        self.max_ctx = int(L.m5c_max_ctx(self.h)) if hasattr(L, "m5c_max_ctx") else max_ctx
        self.vocab = int(L.m5c_vocab(self.h)) if hasattr(L, "m5c_vocab") else 262144
        self.num_gpus = int(L.m5c_num_gpus(self.h)) if hasattr(L, "m5c_num_gpus") else 1
        self.kv_in_ram = bool(L.m5c_kv_in_ram(self.h)) if hasattr(L, "m5c_kv_in_ram") else True
        self.has_mtp = bool(L.m5c_has_mtp(self.h))
        self.spec_k = 0 if getattr(args, "no_mtp", False) else max(0, min(3, int(getattr(args, "mtp_k", 3) or 0)))
        self.spec_tau = float(getattr(args, "mtp_tau", 0.0) or 0.0)
        if self.has_mtp and self.spec_k > 0:
            L.m5c_set_mtp_prefill(self.h, 1)
        self._spec_buf = (ctypes.c_int * 8)()
        self.abort = None

    @staticmethod
    def _apply_env(args):
        given = getattr(args, "given", {}) or {}
        if "devices" in given and getattr(args, "devices", None) and not os.environ.get("M5_DEVICES"):
            os.environ["M5_DEVICES"] = str(args.devices)
        if getattr(args, "archive_gib", None) is not None and (not os.environ.get("M5_ARCHIVE_GIB") or "archive_gib" in given):
            os.environ["M5_ARCHIVE_GIB"] = str(args.archive_gib)
        if getattr(args, "disk_cache", None) and (not os.environ.get("M5_DISK_CACHE") or "disk_cache" in given):
            os.environ["M5_DISK_CACHE"] = str(args.disk_cache)
        if getattr(args, "disk_cache_gb", None) is not None and (not os.environ.get("M5_DISK_CACHE_GB") or "disk_cache_gb" in given):
            os.environ["M5_DISK_CACHE_GB"] = str(args.disk_cache_gb)
        if getattr(args, "disk_eager", False):
            os.environ["M5_DISK_EAGER"] = "1"
        if getattr(args, "cpu_lane", None) and ("cpu_lane" in given or not os.environ.get("M5_CPU_LANE")):
            os.environ["M5_CPU_LANE"] = str(args.cpu_lane)
        if getattr(args, "kv_ram", None) and ("kv_ram" in given or not os.environ.get("M5_KV_RAM")):
            os.environ["M5_KV_RAM"] = str(args.kv_ram)
        if "M5_DF_OPT" not in os.environ:
            os.environ["M5_DF_OPT"] = "1"

    @staticmethod
    def _cint_buf(ids):
        arr = (ids if isinstance(ids, np.ndarray) and ids.dtype == np.int32 and ids.flags.c_contiguous
               else np.ascontiguousarray(ids, dtype=np.int32))
        return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(arr.size)

    def _armed(self, fn, *a):
        if not self.has_abort or self.abort is None:
            return fn(*a)
        self.L.m5c_set_abort(self.h, ctypes.addressof(self.abort))
        try:
            return fn(*a)
        finally:
            self.L.m5c_set_abort(self.h, None)

    def forward(self, ids_safe):
        _arr, ptr, n = self._cint_buf(ids_safe)
        r = self._armed(self.L.m5c_forward, self.h, ptr, n)
        if r == -5:
            raise PrefillCancelled("prefill cancelled")
        if r < 0:
            raise CtxNoRoom("context overflow or engine error")
        return int(r)

    def forward_embeds(self, ids_safe, rel_pos, emb_u16):
        _arr, ptr, n = self._cint_buf(ids_safe)
        _pa, pptr, n_img = self._cint_buf(rel_pos)
        ea = np.ascontiguousarray(emb_u16, dtype=np.uint16)
        eptr = ea.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        r = self._armed(self.L.m5c_forward_embeds, self.h, ptr, n, pptr, eptr, n_img)
        if r == -5:
            raise PrefillCancelled("prefill cancelled")
        if r < 0:
            raise CtxNoRoom("context overflow or engine error")
        return int(r)

    def step_logits(self, tok):
        p = self.L.m5c_step_logits(self.h, int(tok))
        if not p:
            return None
        return np.ctypeslib.as_array(p, shape=(self.vocab,)).copy()

    def spec_begin(self, samp):
        temp, top_p, top_k, min_p, seed = samp
        s = (int(seed) & 0xFFFFFFFFFFFFFFFF) or 1 if seed else 0
        kmax = self.spec_k if self.has_mtp else 0
        if self.has_spec_k:
            return int(self.L.m5c_spec_begin_k(self.h, float(temp), float(top_p), int(top_k or 0),
                                               float(min_p), s, kmax, float(self.spec_tau)))
        return int(self.L.m5c_spec_begin(self.h, float(temp), float(top_p), float(min_p), s, kmax, float(self.spec_tau)))

    def spec_step(self):
        k = int(self.L.m5c_spec_step(self.h, self._spec_buf))
        if k <= 0:
            return []
        return [int(self._spec_buf[i]) for i in range(k)]

    def pos(self):
        return int(self.L.m5c_pos(self.h))

    def reset(self):
        self.L.m5c_reset(self.h)

    def snapshot(self, slot=0):
        self.L.m5c_snapshot(self.h, int(slot))

    def restore(self, slot=0):
        return bool(self.L.m5c_restore(self.h, int(slot)))

    def archive_save(self, ids, computed_toks):
        _arr, ptr, n = self._cint_buf(ids)
        return bool(self.L.m5c_archive_save(self.h, ptr, n, int(computed_toks)))

    def archive_save_snap(self, slot, ids, computed_toks):
        if not self.has_arch_snap:
            return False
        _arr, ptr, n = self._cint_buf(ids)
        return bool(self.L.m5c_archive_save_snap(self.h, int(slot), ptr, n, int(computed_toks)))

    def archive_save_ram(self, ids):
        _arr, ptr, n = self._cint_buf(ids)
        if self.has_arch_ram:
            return bool(self.L.m5c_archive_save_ram(self.h, ptr, n))
        return bool(self.L.m5c_archive_save(self.h, ptr, n, 0))

    def archive_restore(self, ids, allow_exact=False):
        _arr, ptr, n = self._cint_buf(ids)
        if self.has_arch_ex:
            return int(self.L.m5c_archive_restore_ex(self.h, ptr, n, 1 if allow_exact else 0))
        return int(self.L.m5c_archive_restore(self.h, ptr, n))

    def archive_reusable(self, ids, allow_exact=False):
        if not self.has_arch_ex:
            return 0
        _arr, ptr, n = self._cint_buf(ids)
        return int(self.L.m5c_archive_reusable(self.h, ptr, n, 1 if allow_exact else 0))

    def archive_stats(self):
        if not self.has_arch_ex:
            return (0, 0, 0, 0, 0, 0, 0, 0, "")
        rn, dn, src = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        rb, db = ctypes.c_longlong(0), ctypes.c_longlong(0)
        sv, lr, ld, ev = ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_longlong(0)
        self.L.m5c_archive_stats(
            self.h, ctypes.byref(rn), ctypes.byref(rb), ctypes.byref(dn), ctypes.byref(db),
            ctypes.byref(sv), ctypes.byref(lr), ctypes.byref(ld), ctypes.byref(ev), ctypes.byref(src),
        )
        names = ("", "snapshot", "ram", "disk")
        s = names[src.value] if 0 <= src.value < len(names) else ""
        return (rn.value, rb.value, dn.value, db.value, sv.value, lr.value, ld.value, ev.value, s)

    def archive_pressure(self):
        if hasattr(self.L, "m5c_archive_pressure"):
            self.L.m5c_archive_pressure(self.h)

    def persist(self):
        if self.has_disk:
            self.L.m5c_disk_persist(self.h)

    def disk_flush(self, seconds):
        return bool(self.L.m5c_disk_flush(self.h, float(seconds))) if self.has_disk else True

    def vram_lend(self, dev, nbytes):
        if self.has_vram_lend:
            return int(self.L.m5c_vram_lend(self.h, int(dev), int(nbytes)))
        if nbytes > 0:
            self.L.m5c_vram_reserve(self.h, int(nbytes))
            return int(nbytes)
        self.L.m5c_vram_release(self.h)
        return 0

    @contextlib.contextmanager
    def driver_gate(self):
        if not self.has_drv_gate:
            yield
            return
        self.L.m5c_drv_gate(1)
        try:
            yield
        finally:
            self.L.m5c_drv_gate(0)

    def stats_dict(self):
        raw = self.L.m5c_stats(self.h)
        if not raw:
            return {}
        try:
            return json.loads(raw.decode())
        except Exception:
            return {}

    def close(self):
        if self.h:
            self.L.m5c_destroy(self.h)
            self.h = None


def _pack_mm(ids, mm):
    """Map QEngine's MistralVision (emb, None, 0) + content-hashed IMG_TOKEN ids -> (safe_ids, img_pos, emb_u16)."""
    arr = np.asarray(ids, dtype=np.int64)
    img_idx = np.nonzero(arr >= IMG_TOKEN_MIN)[0].astype(np.int32)
    safe = np.where(arr >= IMG_TOKEN_MIN, IMG_PLACEHOLDER, arr).astype(np.int32)
    if mm is None or img_idx.size == 0:
        return safe, img_idx[:0], None
    emb = mm[0]
    if emb is None:
        return safe, img_idx[:0], None
    if isinstance(emb, np.ndarray):
        emb_u16 = np.ascontiguousarray(emb.view(np.uint16))
    else:
        import torch
        t = emb.detach().cpu()
        if t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        emb_u16 = np.ascontiguousarray(t.contiguous().view(torch.uint16).numpy())
    if emb_u16.shape[0] != img_idx.size:
        raise ValueError(f"vision embedding rows ({emb_u16.shape[0]}) != image token positions ({img_idx.size})")
    return safe, img_idx, emb_u16


class _Seq:
    __slots__ = ("ids", "ids_arr", "safe_ids", "img_pos", "emb_u16", "jid", "hint", "limit",
                 "fed", "reuse", "first", "out", "samp", "sw", "pf_s", "cache", "served",
                 "constrained", "mask", "sio", "rng", "ban", "banmask", "check", "gbuf",
                 "abort", "pending_tok", "spec_armed", "trim_ok")

    def __init__(self, ids, jid, hint, limit, mm=None):
        self.ids = [int(t) for t in ids]
        self.ids_arr = np.ascontiguousarray(self.ids, dtype=np.int32)
        self.safe_ids, self.img_pos, self.emb_u16 = _pack_mm(self.ids, mm)
        self.jid = jid
        self.hint = int(hint or 0)
        self.limit = int(limit)
        self.fed = 0
        self.reuse = None
        self.first = None
        self.out = []
        self.samp = (1.0, 1.0, 0, 0.005, 0)
        self.sw = 0
        self.pf_s = 0.0
        self.cache = True
        self.served = False
        self.constrained = False
        self.mask = None
        self.sio = None
        self.rng = None
        self.ban = frozenset()
        self.banmask = None
        self.check = None
        self.gbuf = None
        self.abort = None
        self.pending_tok = None
        self.spec_armed = False
        self.trim_ok = True


def _lcp_len(a, b, strict=True):
    lim = min(len(a), len(b))
    if strict and lim == len(b):
        lim -= 1
    k = 0
    while k < lim and a[k] == b[k]:
        k += 1
    return max(0, k)


class M5FlashEngine(SteeringMixin):
    """QEngine v2.6.2 slot-engine adapter over libqm5flash.so (Mistral 5 Flash 422B-A24B)."""

    def __init__(self, a, vocab=None, _clib=None):
        self.a = a
        self.lib_path = getattr(a, "engine_lib", "")
        given = getattr(a, "given", {}) or {}
        if "slice_passes" not in given:
            a.slice_passes = 32
        a.slice_passes = max(1, int(getattr(a, "slice_passes", 32)))
        a.max_active = max(1, int(getattr(a, "max_active", 8)))
        ma = mem_available()
        if 0 <= ma < 220 * GIB:
            print(f"[m5flash] note: MemAvailable {ma / GIB:.1f} GiB (Mistral 5 Flash MXFP4 experts need ~206 GiB pinned RAM)",
                  flush=True)
        t0 = time.time()
        self.c = c = _clib if _clib is not None else M5FlashCLib(a.engine_lib, a)
        self.lib, self.h = getattr(c, "L", None), getattr(c, "h", None)
        self.max_t = self.max_t_engine = int(c.max_ctx)
        self.kv_in_ram = bool(c.kv_in_ram)
        self.pool_tokens = self.max_t
        print(f"[m5flash] engine ready in {time.time() - t0:.1f} s; TP={c.num_gpus}, context {self.max_t}, "
              f"KV {'unified host RAM' if self.kv_in_ram else 'VRAM'}, MTP={'on' if c.has_mtp and c.spec_k > 0 else 'off'} (k={c.spec_k})",
              flush=True)
        self.sched = (float(getattr(a, "archive_gib", 32.0) or 0.0) > 0.0
                      and not getattr(a, "serial", False)
                      and not getattr(a, "tier_reset", False))
        print(f"[m5flash] requests: {'time-sliced (chunks %d, slices %d, max_active %d)' % (a.prefill_chunk, a.slice_passes, a.max_active) if self.sched else 'one at a time'}",
              flush=True)
        self.slots = [max(64, self.max_t - 9)] * (a.max_active if self.sched else 1)
        self._vocab = int(c.vocab or vocab or 262144)
        self.eos = 2  # </s>
        self.par = {"mode": "m5flash", "tp": int(c.num_gpus),
                    "why": "one active sequence; requests time-sliced" if self.sched else "one request at a time"}
        self.refused = {}
        self.bias_mode = "ban" if c.has_logits else ""
        self.fns = {"m5c_disk_flush"} if c.has_disk else set()
        self.caps = {
            "chunked": True, "batch": True, "cache": True, "archive": True, "monitor": True, "stops": False,
            "grammar": bool(c.has_logits), "logprobs": False, "vision": bool(c.has_mm),
            "qe_ban_tokens": bool(c.has_logits),
        }
        self.seqs = {}
        self.jid = 0
        self.held = None
        self.live_ids = []      # exact tokens committed into engine KV+GDP (len == c.pos())
        self.snap_ids = []      # exact tokens stored in engine snapshot slot 0
        self._archived_len = 0
        self._unarchived = False
        self._pending_snap = False
        self._unarchived_computed = 0
        self._idle_dirty = False
        self._last_done_t = 0.0
        self._persist_idle = float(getattr(a, "persist_idle", 30.0) or 0.0)
        self.slot_faults = {}
        self.n_faults = 0
        self.want = None
        self.turn, self.passes = None, 0
        self.last_src = ""
        self.counters = {
            "switches": 0, "reprefills": 0, "chunks": 0, "constrained_steps": 0,
            "ban_redo": 0, "refill_tokens": 0, "refill_s": 0.0,
        }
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

    def pause_state(self):
        return None

    def pause_for(self, n, prio):
        return False

    def pool_now(self):
        return self.pool_tokens

    def persist(self):
        self._flush_pending_archive()
        self.c.persist()
        self._idle_dirty = False

    def disk_flush(self, seconds):
        self._flush_pending_archive()
        return self.c.disk_flush(seconds)

    def vram_lend(self, dev, nbytes):
        return self.c.vram_lend(dev, nbytes)

    def driver_gate(self):
        """Serialize PyTorch vision launches / empty_cache between engine steps (m5c_drv_gate -> qe_drv::hold)."""
        return self.c.driver_gate()

    def num_disk_archives(self):
        return int(self.c.archive_stats()[2])

    def num_pinned(self):
        return 0

    def last_copied(self):
        return 0

    def last_from_archive(self):
        return self.last_src in ("ram", "disk")

    def num_archives(self):
        return int(self.c.archive_stats()[0])

    def archive_more(self, budget=64 << 20):
        # Return True (nothing left to archive) so Generator._loop sleeps on self.cv instead of spinning at 100% CPU!
        return True

    def mem_guard(self):
        self.c.archive_pressure()
        return None

    def mem_pressure(self):
        self.c.archive_pressure()
        return False

    def idle_tick(self):
        if self._unarchived and self.live_ids:
            self._flush_pending_archive()
        if self._idle_dirty and self._persist_idle > 0 and self._last_done_t > 0:
            if (time.monotonic() - self._last_done_t) >= self._persist_idle:
                self.c.persist()
                self._idle_dirty = False
        self.c.archive_pressure()

    def reset(self):
        self.c.reset()
        self.held = None
        self.live_ids = []
        self.snap_ids = []
        self._unarchived = False
        self._pending_snap = False
        self._unarchived_computed = 0

    def close(self):
        self._flush_pending_archive()
        self.c.disk_flush(60.0)
        self.c.close()

    # ---- admission & start
    def can_admit(self, n):
        return len(self.seqs) < len(self.slots)

    def probe_cached(self, ids):
        ids_l = [int(t) for t in ids]
        k = _lcp_len(self.live_ids, ids_l, strict=True) if self.live_ids else 0
        if self.snap_ids:
            k = max(k, _lcp_len(self.snap_ids, ids_l, strict=True))
        k = max(k, self.c.archive_reusable(ids_l, allow_exact=False))
        return k

    def start_begin(self, ids, k=5, affinity=0, hint=0, mm=None):
        slot = next((i for i in range(len(self.slots)) if i not in self.seqs), None)
        if slot is None:
            raise RuntimeError("no free virtual slot")
        self.jid += 1
        self.seqs[slot] = _Seq(ids, self.jid, hint, self.slots[slot], mm=mm)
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
        # Generator calls set_sampling right after start_begin (or before resuming a slot)
        samp = (float(temperature), float(top_p), int(top_k), float(min_p), int(seed or 0))
        target = self.want if self.want in self.seqs else (max(self.seqs) if self.seqs else None)
        if target is not None and target in self.seqs:
            self.seqs[target].samp = samp

    def call_tokens(self, kind, slots=()):
        if kind == "prefill":
            return max((len(s.ids) - s.fed for s in self.seqs.values() if s.first is None), default=0)
        live = [x for x in slots if x in self.seqs and self.seqs[x].first is not None]
        if len(live) > 1:
            live = [self._next_turn(live)[0]]
        n = 0
        for x in live:
            s = self.seqs[x]
            if x != self.held:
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

    def _flush_pending_archive(self, computed=0):
        if not self._unarchived:
            return
        comp = computed or self._unarchived_computed
        # Prefer saving the clean pre-[THINK] prompt snapshot (slot 0) without disturbing live_ids:
        # survives Open WebUI [THINK]-stripping AND supersedes older .m5k files cleanly (1 file/chat).
        if (self._pending_snap and self.snap_ids and self.live_ids
                and len(self.snap_ids) <= len(self.live_ids)
                and self.live_ids[:len(self.snap_ids)] == self.snap_ids):
            if self.c.archive_save_snap(0, self.snap_ids, comp):
                self._archived_len = len(self.snap_ids)
                self._unarchived = False
                self._pending_snap = False
                self._unarchived_computed = 0
                self._idle_dirty = True
                return
        if self.live_ids and self.c.pos() == len(self.live_ids):
            self.c.archive_save(self.live_ids, comp)
            self._archived_len = len(self.live_ids)
            self._unarchived = False
            self._pending_snap = False
            self._unarchived_computed = 0
            self._idle_dirty = True

    def _save_archive_now(self, computed=0):
        if self.live_ids and self.c.pos() == len(self.live_ids):
            self.c.archive_save(self.live_ids, computed)
            self._archived_len = len(self.live_ids)
            self._unarchived = False
            self._pending_snap = False
            self._unarchived_computed = 0
            self._idle_dirty = True

    def _park_held(self):
        """Park an active slot into RAM before switching away: flush clean prompt snapshot first,
        then save mid-decode state as RAM-only so [THINK] tails never overwrite clean disk checkpoints."""
        if self._unarchived and self._pending_snap:
            self._flush_pending_archive()
        if self.live_ids and self.c.pos() == len(self.live_ids):
            hs = self.seqs.get(self.held)
            if hs is not None and hs.first is None:
                self.c.archive_save(self.live_ids, 0)
            else:
                self.c.archive_save_ram(self.live_ids)

    def _forward_slice(self, s, p0, p1):
        """Feed s.ids[p0:p1] into the engine, passing any BF16 vision embeddings in [p0, p1)."""
        if p1 <= p0:
            return 0
        rest_safe = s.safe_ids[p0:p1]
        if s.emb_u16 is not None and s.img_pos.size > 0:
            lo = int(bisect.bisect_left(s.img_pos, p0))
            hi = int(bisect.bisect_left(s.img_pos, p1))
            if hi > lo:
                rel_pos = (s.img_pos[lo:hi] - p0).astype(np.int32)
                sub_emb = s.emb_u16[lo:hi]
                r = self.c.forward_embeds(rest_safe, rel_pos, sub_emb)
                self.live_ids.extend(s.ids[p0:p1])
                return r
        r = self.c.forward(rest_safe)
        self.live_ids.extend(s.ids[p0:p1])
        return r

    def _prepare_prefix(self, s, end_len):
        """Restore the longest cached prefix < end_len (from live KV, snapshot 0, RAM archive, or NVMe disk)."""
        if self.held is not None and self.held in self.seqs and self.live_ids:
            self._park_held()
        if not s.cache or end_len <= 1:
            self.c.reset()
            self.live_ids = []
            self.last_src = ""
            return 0
        target = s.ids[:end_len]
        # Candidate 1: exact live engine state is already a strict prefix
        k_live = len(self.live_ids) if (0 < len(self.live_ids) < end_len and self.c.pos() == len(self.live_ids)
                                        and self.live_ids == target[:len(self.live_ids)]) else 0
        # Candidate 2: snapshot slot 0 is a strict prefix
        k_snap = len(self.snap_ids) if (0 < len(self.snap_ids) < end_len
                                        and self.snap_ids == target[:len(self.snap_ids)]) else 0
        # Candidate 3: RAM / NVMe archive
        k_arch = self.c.archive_reusable(target, allow_exact=False)
        best = max(k_live, k_snap, k_arch)
        if best == 0:
            self.c.reset()
            self.live_ids = []
            self.last_src = ""
            return 0
        if k_live == best:
            self.last_src = "live"
            return k_live
        if k_snap == best and self.c.restore(0):
            self.live_ids = list(self.snap_ids)
            self.last_src = "snapshot"
            return k_snap
        if k_arch > 0:
            k_got = self.c.archive_restore(target, allow_exact=False)
            if k_got > 0:
                self.live_ids = list(target[:k_got])
                self.last_src = self.c.archive_stats()[8] or "ram"
                return k_got
        self.c.reset()
        self.live_ids = []
        self.last_src = ""
        return 0

    def prefill_more(self, budget, slot=None):
        self._in_pf = True
        if slot is None:
            slot = max((i for i, s in self.seqs.items() if s.first is None), key=lambda i: self.seqs[i].jid)
        s = self.seqs.get(slot)
        self.c.abort = s.abort if s is not None and self.c.has_abort else None
        try:
            return self._prefill_more(budget, slot)
        except PrefillCancelled:
            if s is not None:
                pos = self.c.pos()
                self.live_ids = list(s.ids[:pos])
                s.fed = max(s.fed, min(len(s.ids), pos))
                if pos > (s.reuse or 0):
                    self._unarchived = True
                    self._pending_snap = False
                    self._unarchived_computed = pos - (s.reuse or 0)
                    self._idle_dirty = True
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
        s.served = True
        n_total = len(s.ids)
        ch = int(budget) if budget and budget > 0 else int(getattr(self.a, "prefill_chunk", 8192) or 8192)
        tp = time.time()

        # First entry into prefill for this slot: find & load best prefix
        if s.reuse is None:
            k = self._prepare_prefix(s, n_total)
            s.reuse = k
            s.fed = k
            self.held = slot
        elif self.held != slot:
            # Another slot ran in between: restore our partial prefill from archive
            k_got = self.c.archive_restore(s.ids[:s.fed], allow_exact=True) if s.fed > 0 else 0
            if k_got == s.fed and s.fed > 0:
                self.live_ids = list(s.ids[:s.fed])
            else:
                k = self._prepare_prefix(s, n_total)
                s.fed = k
            self.held = slot

        # Intermediate chunk if more than `ch` tokens remain (keeps :9393 prefill tok/s live & allows interleaving)
        rem = n_total - s.fed
        if rem > ch:
            nxt_end = s.fed + ch
            self._forward_slice(s, s.fed, nxt_end)
            s.fed = nxt_end
            s.pf_s += time.time() - tp
            self.counters["chunks"] += 1
            if self.sched and len(self.seqs) > 1:
                self._save_archive_now(ch)
            return False

        # Final chunk
        if s.constrained:
            if s.fed < n_total - 1:
                self._forward_slice(s, s.fed, n_total - 1)
            s.fed = n_total
            t = self._masked_step_tok(s, int(s.safe_ids[-1]), real_tok=s.ids[-1])
            self.c.snapshot(0)
            self.snap_ids = list(s.ids)
            computed = n_total - (s.reuse or 0)
            if n_total < 65536 or (n_total - self._archived_len) >= 65536:
                self._save_archive_now(computed)
            else:
                self._unarchived = True
                self._pending_snap = True
                self._unarchived_computed = computed
                self._idle_dirty = True
            s.spec_armed = False
        else:
            self._forward_slice(s, s.fed, n_total)
            s.fed = n_total
            # Snapshot prompt state + smart archive (defer tiny follow-ups on huge >=64K chats to avoid TTFT stall)
            self.c.snapshot(0)
            self.snap_ids = list(s.ids)
            computed = n_total - (s.reuse or 0)
            if n_total < 65536 or (n_total - self._archived_len) >= 65536:
                self._save_archive_now(computed)
            else:
                self._unarchived = True
                self._pending_snap = True
                self._unarchived_computed = computed
                self._idle_dirty = True
            t = self.c.spec_begin(s.samp)
            s.spec_armed = True
            s.pending_tok = t
            if t >= 0 and s.ban and t in s.ban:
                # Re-sample first token with banmask applied to current last logits
                x = self.c.L.m5c_fetch_row_logits(self.c.h, 0)
                if x:
                    arr = np.ctypeslib.as_array(x, shape=(self._vocab,)).copy()
                    t = self._sample_masked(s, arr, s.banmask)
                    s.pending_tok = t
                    s.spec_armed = False
                    self.counters["ban_redo"] += 1

        s.pf_s += time.time() - tp
        if t < 0:
            raise CtxNoRoom("context overflow")
        s.first = t
        s.out = [t]
        self.held = slot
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
        """Ensure `slot`'s KV+GDP holds (s.ids + s.out)[:-1] with pending token s.out[-1]."""
        if self.held == slot:
            return None
        s = self.seqs[slot]
        # Park the currently held slot cleanly before switching
        if self.held is not None and self.held in self.seqs and self.live_ids:
            self._park_held()
        self.counters["switches"] += 1
        s.sw += 1
        self.held = slot
        full = s.ids + s.out
        need_in = full[:-1]
        last_tok = full[-1]
        k = self.c.archive_restore(need_in, allow_exact=True) if need_in else 0
        if k == len(need_in):
            self.live_ids = list(need_in)
            s.pending_tok = last_tok
            s.spec_armed = False
            return None
        # Partial or miss: re-prefill remainder
        self.counters["reprefills"] += 1
        tp = time.time()
        if k > 0:
            self.live_ids = list(need_in[:k])
        else:
            self.c.reset()
            self.live_ids = []
        # Feed prompt portion with embeddings if needed, then generated suffix
        p_len = len(s.ids)
        if k < p_len and k < len(need_in):
            p_end = min(p_len, len(need_in))
            self._forward_slice(s, k, p_end)
            k = p_end
        if k < len(need_in):
            self.c.forward(need_in[k:])
            self.live_ids.extend(need_in[k:])
        self._refilled(slot, len(need_in) - k, tp)
        s.pending_tok = last_tok
        s.spec_armed = False
        return None

    def _refilled(self, slot, n, tp):
        dt = time.time() - tp
        self.counters["refill_tokens"] += max(0, n)
        self.counters["refill_s"] += dt
        self.refill_new.append((slot, max(0, n), dt, self._in_pf))

    def take_refills(self):
        r, self.refill_new = self.refill_new, []
        return r

    def _arm_spec(self, s):
        """Feed pending token and arm MTP speculative state -> returns the next sampled token."""
        tok = int(s.pending_tok)
        self.c.forward([tok])
        self.live_ids.append(tok)
        samp = (s.samp[0], s.samp[1], s.samp[2], s.samp[3],
                (s.samp[4] + 0x9E3779B1 * (s.sw + len(s.out))) & 0xFFFFFFFF)
        nxt = self.c.spec_begin(samp)
        s.pending_tok = nxt
        s.spec_armed = True
        return nxt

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
        self._activate(slot)
        if s.constrained or s.ban:
            t = self._masked_step_tok(s, int(s.pending_tok))
            s.spec_armed = False
            toks = [] if t < 0 else [t]
        elif not s.spec_armed:
            t = self._arm_spec(s)
            toks = [] if t < 0 else [t]
        else:
            prev_tok = int(s.pending_tok)
            toks = self.c.spec_step()
            if toks:
                # spec_step committed prev_tok + toks[:-1] into KV+GDP and armed toks[-1]
                self.live_ids.append(prev_tok)
                if len(toks) > 1:
                    self.live_ids.extend(toks[:-1])
                s.pending_tok = toks[-1]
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
        return False

    def release(self, slot):
        self.slot_faults.pop(slot, None)
        s = self.seqs.pop(slot, None)
        if s is None:
            return
        if self.want == slot:
            self.want = None
        if self.turn == slot:
            self.turn, self.passes = None, 0
        if self.held == slot:
            if s.served and self.live_ids:
                self._flush_pending_archive(0)
            self.held = None
        self._last_done_t = time.monotonic()
        self._log(s)

    def _log(self, s):
        try:
            rn, rb, dn, db, sv, lr, ld, ev, _src = self.c.archive_stats()
            print(f"[m5flash] request: prompt {len(s.ids)}, reused {s.reuse or 0} ({self.last_src or 'none'}), "
                  f"completion {max(0, len(s.out))}, prefill {s.pf_s:.3f} s; archive ram {rn} ({rb / 1e9:.2f} GB) "
                  f"disk {dn} ({db / 1e9:.2f} GB, saved {sv} ram_hit {lr} disk_hit {ld} evict {ev}); switches {s.sw}",
                  flush=True)
        except Exception:
            pass

    def pool_info(self, convs=True):
        rn, rb, dn, db, sv, lr, ld, ev, src = self.c.archive_stats()
        st = self.c.stats_dict()
        slots, off = [], 0
        cur = self.turn if self.turn in self.seqs else self.held
        for i, cap in enumerate(self.slots):
            s = self.seqs.get(i)
            pos = 0 if s is None else (len(s.ids) + len(s.out) if s.first is not None else s.fed)
            slots.append({
                "off": off, "cap": cap, "pos": pos, "active": s is not None, "used": 0, "prio": 1,
                "paused": bool(s is not None and s.first is not None and i != cur), "vram": False,
            })
            off += cap
        d = {
            "held": self.c.pos(), "max_ctx": self.max_t,
            "mode": f"time-sliced, up to {self.a.max_active} in service" if self.sched else "one at a time",
            "archive": {"entries": rn, "bytes": rb, "last_src": src, "saved": sv, "loaded": lr + ld,
                        "dropped": ev, "skipped": 0, "cap_gib": float(getattr(self.a, "archive_gib", 32.0))},
            "sched": dict(self.counters),
            "refills": {"count": self.counters["reprefills"], "tokens": self.counters["refill_tokens"],
                        "s": round(self.counters["refill_s"], 3)},
        }
        if st:
            d["engine"] = st
        return {
            "pool_tokens": self.pool_tokens, "max_context": self.max_t, "slots": slots, "conversations": [],
            "archives": {"ram": rn, "ram_bytes": rb, "disk": dn, "disk_bytes": db, "pinned_bytes": 0, "pinned_used": 0},
            "events": {"grow": 0, "move": 0, "evict": ev, "pause": 0, "resume": lr + ld},
            "paused": 0, "m5flash": d,
        }

    # ---- grammar / thinking budget / tool_choice / logit_bias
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
            raise RuntimeError("this Mistral 5 Flash library has no m5c_step_logits (grammar off)")
        self.mask_buffer(slot)
        s = self.seqs[slot]
        s.constrained = bool(on)
        s.check = None
        if on:
            s.spec_armed = False

    def set_check(self, slot, fn):
        s = self.seqs.get(slot)
        if s is not None:
            s.check = fn
            if fn is not None and s.gbuf is None:
                s.gbuf = np.zeros((self._vocab + 31) // 32, np.uint32)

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
                if 0 <= t < self._vocab:
                    m[t >> 5] &= np.uint32(~(1 << (t & 31)) & 0xFFFFFFFF)
            s.banmask = m
            s.spec_armed = False

    def _sample_masked(self, s, logits, mask=None):
        m = mask
        if m is None and s.constrained and s.mask is not None:
            m = s.mask[0]
        if m is not None and s.banmask is not None and m is not s.banmask:
            m = np.bitwise_and(m, s.banmask)
        elif m is None and s.banmask is not None:
            m = s.banmask
        x = logits
        if m is not None:
            bits = np.unpackbits(m.view(np.uint8), bitorder="little")[:x.shape[0]].astype(bool)
            x = np.where(bits, x, -np.inf)
        if s.rng is None:
            s.rng = np.random.default_rng((s.samp[4] or 1) + 0x9E3779B1 * s.sw)
        return _sample_host(x, s.samp, s.rng)

    def _masked_step_tok(self, s, feed_tok, real_tok=None, mask=None):
        x = self.c.step_logits(feed_tok)
        if x is None:
            return -1
        self.live_ids.append(int(feed_tok if real_tok is None else real_tok))
        self.counters["constrained_steps"] += 1
        t = self._sample_masked(s, x, mask=mask)
        s.pending_tok = t
        return t
