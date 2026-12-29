"""ctypes wrapper around an engine library (one engine per process, used from a single thread).

The same wrapper serves libqengine (Qwen3.8-27B, every function below) and engines that export
a subset of the C API (Qwen3.8-Flash-Next while it is being ported): REQUIRED must exist, each
OPTIONAL group is used when all its functions exist and falls back to single-sequence behaviour
otherwise (contract: server/qe_capi.h)."""
import contextlib
import ctypes
import json
import os
import re

from features.steering import SteeringMixin
from qe_env import env_str, env_write

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

c_void_p, c_int, c_char_p, c_float = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_float
c_u64, c_i64, c_double, P_int = ctypes.c_ulonglong, ctypes.c_longlong, ctypes.c_double, ctypes.POINTER(ctypes.c_int)
P_i64, P_double = ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_double)

# name: (restype, argtypes)
SIGS = {
    # ---- required
    "qe_create": (c_void_p, [c_char_p, c_char_p, c_int, c_char_p]),
    "qe_destroy": (None, [c_void_p]),
    "qe_max_context": (c_int, [c_void_p]),
    "qe_set_sampling": (None, [c_void_p, c_float, c_float, c_int, c_float, c_u64]),
    "qe_start3": (c_int, [c_void_p, P_int, c_int, c_int, c_u64, c_int]),
    "qe_spec_step": (c_int, [c_void_p, P_int]),
    "qe_last_reused": (c_int, [c_void_p]),
    "qe_last_slot": (c_int, [c_void_p]),
    "qe_release": (None, [c_void_p, c_int]),
    "qe_par_info": (c_int, [c_void_p, c_char_p, c_int]),
    # ---- optional
    "qe_vocab": (c_int, [c_void_p]),
    "qe_num_slots": (c_int, [c_void_p]),
    "qe_pool_tokens": (c_i64, [c_void_p]),
    "qe_kv_in_ram": (c_int, [c_void_p]),
    "qe_host_mem_info": (c_int, [c_void_p, c_char_p, c_int]),
    "qe_graph_info": (c_int, [c_void_p, c_char_p, c_int]),
    "qe_can_admit": (c_int, [c_void_p, c_int]),
    "qe_pause_for": (c_int, [c_void_p, c_int, c_int]),
    "qe_protect_ids": (None, [c_void_p, P_int, c_int]),
    "qe_set_limit": (None, [c_void_p, c_int, c_int]),
    "qe_set_ignore_eos": (None, [c_void_p, c_int, c_int]),  # GLM (review r25-M2): steps do not stop at an EOS
    "qe_park": (c_int, [c_void_p, c_int]),
    "qe_unpark": (c_int, [c_void_p, c_int, c_int, P_int]),
    "qe_park_drop": (None, [c_void_p, c_int]),
    "qe_num_parked": (c_int, [c_void_p]),
    "qe_warmup": (c_double, [c_void_p, c_int]),
    "qe_reset": (None, [c_void_p]),
    "qe_end": (None, [c_void_p]),  # optional (Mistral 5): the last call before os._exit, large host memory goes back faster than the system does it
    "qe_set_exit_hook": (None, [c_void_p]),
    "qe_start_begin": (c_int, [c_void_p, P_int, c_int, c_int, c_u64, c_int, c_void_p, c_int, P_int, c_int]),
    "qe_prefill_more": (c_int, [c_void_p, c_int]),
    "qe_start_finish": (c_int, [c_void_p]),
    "qe_prefill_more_slot": (c_int, [c_void_p, c_int, c_int]),
    "qe_prefill_multi": (c_int, [c_void_p, P_int, c_int, c_int, P_int]),
    "qe_prefill_multi_caps": (c_int, [c_void_p, P_int, c_int, c_int, P_int, P_int]),
    "qe_prefill_pass_bound": (c_int, [c_void_p]),
    "qe_prefill_chunk": (c_int, [c_void_p]),  # gpt-oss: rows of one engine prefill pass (pfidle L1)
    "qe_start_finish_slot": (c_int, [c_void_p, c_int]),
    "qe_num_prefills": (c_int, [c_void_p]),
    "qe_prefill_pos": (c_int, [c_void_p, c_int]),
    "qe_prefill_piped": (c_int, [c_void_p, c_int]),
    "qe_set_lookahead": (None, [c_void_p, c_int]),
    "qe_set_concurrent": (None, [c_void_p, c_int]),
    "qe_resume": (None, [c_void_p, c_int]),
    "qe_step_batch": (None, [c_void_p, P_int, c_int, P_int, P_int]),
    "qe_probe_cached": (c_int, [c_void_p, P_int, c_int]),
    "qe_set_prio": (None, [c_void_p, c_int, c_int]),
    "qe_num_pinned": (c_int, [c_void_p]),
    "qe_archive_more": (c_int, [c_void_p, c_i64]),
    "qe_persist": (None, [c_void_p]),
    "qe_num_archives": (c_int, [c_void_p]),
    "qe_num_disk_archives": (c_int, [c_void_p]),
    "qe_disk_flush": (c_int, [c_void_p, ctypes.c_double]),
    "qe_last_copied": (c_int, [c_void_p]),
    "qe_last_from_archive": (c_int, [c_void_p]),
    "qe_slot_info": (None, [c_void_p, c_int, P_i64]),
    "qe_archive_info": (None, [c_void_p, P_double]),
    "qe_conv_list": (c_int, [c_void_p, P_i64, c_int]),
    "qe_pool_counters": (None, [c_void_p, P_i64]),
    "qe_pool_pages": (c_int, [c_void_p, P_i64, c_int]),
    "qe_slot_counters": (c_int, [c_void_p, P_i64, c_int]),  # optional (Qwen4 / Flash-Next): dynamic slots
    "qe_watch_stops": (None, [c_void_p, c_int, c_int]),
    "qe_set_no_ahead": (None, [c_void_p, c_int, c_int]),
    "qe_ahead_tokens": (c_int, [c_void_p]),  # optional (Mistral 5): tokens a slot can have queued beyond those taken
    "qe_step_tokens": (c_int, [c_void_p]),  # optional (Glimmer): the most tokens one step brings
    "qe_drafts": (c_int, [c_void_p, c_int, P_int]),
    "qe_trim": (c_int, [c_void_p, c_int, c_int]),
    "qe_mask_buffer": (ctypes.POINTER(ctypes.c_uint32), [c_void_p, c_int]),
    "qe_spec_io": (ctypes.POINTER(ctypes.c_int32), [c_void_p, c_int]),
    "qe_constrain": (None, [c_void_p, c_int, c_int]),
    "qe_constrained": (c_int, [c_void_p, c_int]),
    "qe_force": (c_int, [c_void_p, c_int, P_int, c_int]),
    "qe_ban_tokens": (None, [c_void_p, c_int, P_int, c_int]),
    "qe_logit_bias": (c_int, [c_void_p, c_int, P_int, ctypes.POINTER(c_float), c_int]),
    "qe_cut_after": (c_int, [c_void_p, c_int, c_int]),
    "qe_logits_capture": (None, [c_void_p, c_int, c_int]),
    "qe_logits_read": (c_int, [c_void_p, c_int, c_int, ctypes.POINTER(c_float)]),
    "qe_logits_batched": (c_int, [c_void_p, c_int]),
    "qe_logits_top": (c_int, [c_void_p, c_int, c_int, P_int, ctypes.POINTER(c_float), P_double]),
    "qe_start_mm": (c_int, [c_void_p, P_int, c_int, c_int, c_u64, c_int, c_void_p, c_int, P_int, c_int]),
    "qe_vision_init": (c_int, [c_void_p, c_int]),
    "qe_vision_tokens": (c_int, [c_void_p, c_int, c_int]),
    "qe_vision_submit": (c_int, [c_void_p, c_int, ctypes.POINTER(ctypes.c_char_p), P_int, P_int, ctypes.POINTER(c_u64)]),
    "qe_vision_job": (c_int, [c_void_p, c_int, ctypes.POINTER(c_u64)]),  # optional (Glimmer): images whose rows are gone may be absent
    "qe_video_tokens": (c_int, [c_void_p, c_int, c_int]),
    "qe_video_submit": (c_int, [c_void_p, c_int, ctypes.POINTER(ctypes.c_char_p), c_int, c_int, ctypes.POINTER(c_u64)]),
    "qe_start_vision": (c_int, [c_void_p, P_int, c_int, c_int, c_u64, c_int, c_int]),
    "qe_vision_release": (None, [c_void_p, c_int]),
    "qe_vision_work": (c_int, [c_void_p]),  # optional (Glimmer): a slice of time for the image tower while no prompt waits for it yet
    "qe_vision_read": (c_int, [c_void_p, c_int]),  # optional (Glimmer): the tower's weights behind the start, while nobody asks
    "qe_lookup_corpus": (None, [c_void_p, P_int, c_int]),
    "qe_set_steering": (c_int, [c_void_p, c_int, c_float]),
    "qe_set_steering_ex": (c_int, [c_void_p, c_int, c_float, c_int, c_int, c_int]),
    "qe_steer_info": (c_char_p, [c_void_p]),
    "qe_capture": (c_int, [c_void_p, P_int, c_int, c_int, ctypes.POINTER(c_float)]),
    "qe_set_penalty": (None, [c_void_p, c_float, c_float, P_int, c_int]),
    "qe_set_no_lookup": (None, [c_void_p, c_int, c_int]),
    "qe_mem_guard": (None, [c_void_p]),
    "qe_mem_pressure": (None, [c_void_p]),
    "qe_vram_lend": (c_i64, [c_void_p, c_int, c_i64]),
    "qe_fault_count": (c_i64, [c_void_p]),
    "qe_prefill_cancel": (None, [c_void_p, c_int]),
    "qe_slot_fault": (c_int, [c_void_p, c_int, c_char_p, c_int]),
    "qe_drv_gate": (c_int, [c_int]),
}



def mm_rows(emb):
    """Image rows as the engines read them: bf16 [rows][hidden], contiguous. An encoder on the CPU (--vision-device cpu,
    Mistral 5) gives float32 rows; passed as they are, the engine would read their bytes as bf16 (other numbers, no
    error). A no-op for rows that are bf16 already."""
    import torch
    if emb.dim() != 2:
        raise ValueError(f"image rows must be [rows, hidden], got {tuple(emb.shape)}")
    return emb.to(torch.bfloat16).contiguous()

class EngineRefused(RuntimeError):
    """qe_create refused the start (it printed the reason): the server exits with code 3, no traceback."""


class SequenceFault(RuntimeError):
    """The engine's NaN guard failed this request (non-finite values in its forward); the server goes on."""


class ImagesFailed(SequenceFault):
    """[gl15-srv-img] the engine's vision tower failed while a prompt waited for its rows: the request ends with HTTP 503 (the client may
    try again), the server goes on."""
    status = 503


class ImagesDue(SequenceFault):
    """[gl15-img-again] qe_start_vision returned -7: images that were left out of the job (their K/V was going to be reused) are needed after all.
    Nothing has begun; the request's thread hands them over and queues it again (Generator.bring_images)"""


class StartRefused(SequenceFault):
    """qe_start_begin refused a prompt (its return code). retry: the refusal can go away when the running sequences
    finish (no room in the KV pool, prompts in flight); the others are final (bad input, too long)."""
    NO_ROOM, BAD_INPUT, TOO_LONG, BUSY, DISK, SOON = -1, -2, -3, -4, -5, -6
    MSG = {NO_ROOM: "KV pool full: no room for this prompt next to the running sequences",
           BAD_INPUT: "invalid prompt: a token id outside the vocabulary, or image rows that do not match the images "
                      "(see the server log)",
           TOO_LONG: "prompt is too long for the engine's context",
           BUSY: "too many prompts are being prefilled at once",
           DISK: "its conversation is being read back from the disk cache",
           SOON: "host memory for its rows is being prepared"}

    def __init__(self, code):
        self.code = code if code in self.MSG else self.NO_ROOM  # an older engine: -1 = no room
        self.retry = self.code in (self.NO_ROOM, self.BUSY, self.DISK, self.SOON)
        super().__init__(self.MSG[self.code])
_TEST_REFUSE = [int(x) for x in (env_str("QE_TEST_START_REFUSE") or "").split(",") if x.strip()]
REQUIRED = ("qe_create", "qe_destroy", "qe_max_context", "qe_set_sampling", "qe_start3", "qe_spec_step",
            "qe_last_reused", "qe_last_slot", "qe_release")
# feature -> functions that must all exist for it
GROUPS = {
    "chunked": ("qe_start_begin", "qe_prefill_more", "qe_start_finish", "qe_prefill_more_slot",
                "qe_start_finish_slot", "qe_num_prefills", "qe_prefill_pos"),
    "batch": ("qe_step_batch", "qe_resume", "qe_set_concurrent"),
    "cache": ("qe_probe_cached", "qe_set_prio", "qe_num_pinned", "qe_last_copied", "qe_last_from_archive"),
    "archive": ("qe_archive_more", "qe_persist", "qe_num_archives", "qe_num_disk_archives"),
    "monitor": ("qe_slot_info", "qe_archive_info", "qe_pool_counters"),
    "stops": ("qe_watch_stops", "qe_set_no_ahead", "qe_drafts", "qe_trim"),
    "grammar": ("qe_mask_buffer", "qe_spec_io", "qe_constrain", "qe_constrained", "qe_vocab"),
    "logprobs": ("qe_logits_capture", "qe_logits_read", "qe_mask_buffer", "qe_spec_io", "qe_constrain", "qe_constrained",
                 "qe_vocab"),
    "vision": ("qe_start_mm", "qe_start_begin"),
    "video": ("qe_video_tokens", "qe_video_submit"),
    "tower": ("qe_vision_init", "qe_vision_tokens", "qe_vision_submit", "qe_start_vision", "qe_vision_release", "qe_start_begin"),
}
SINGLE = ("qe_par_info", "qe_host_mem_info", "qe_graph_info", "qe_set_exit_hook", "qe_vocab", "qe_num_slots", "qe_pool_tokens", "qe_kv_in_ram", "qe_pool_pages", "qe_can_admit", "qe_pause_for", "qe_set_limit", "qe_warmup",
          "qe_reset", "qe_set_lookahead", "qe_ban_tokens", "qe_logit_bias", "qe_force", "qe_cut_after",
          "qe_logits_batched", "qe_logits_top")


def bind(lib):
    """Set the signatures of the functions the library has; returns the set of their names."""
    have = set()
    for name, (res, args) in SIGS.items():
        try:
            f = getattr(lib, name)
        except AttributeError:
            continue
        f.restype, f.argtypes = res, args
        have.add(name)
    return have


LOG_DRAIN = []  # qe_log_drain of the loaded engine libraries (Flash-Next: async engine log streams)


def drain_logs():
    """The engine libraries' buffered log lines to fd 1 / fd 2 now (os._exit skips the atexit drain)."""
    for f in LOG_DRAIN:
        try:
            f()
        except Exception:
            pass


def c_ints(ids):
    """ids as a C int array: the one that a prompt keeps (core.scheduler.Ids.c_ints), else a new one. The engine only reads it."""
    f = getattr(ids, "c_ints", None)
    return f() if f is not None else (ctypes.c_int * len(ids))(*ids)


class Engine(SteeringMixin):  # + steer_info / set_steering / capture (server/steering.py)
    def __init__(self, model_dir, devices="0,1,2", max_t=262144, split="", lib_path=None, vocab=None):
        self.lib_path = lib_path or env_str("QE_LIB") or os.path.join(_ROOT, "build", "libqengine.so")
        with env_write():  # its constructor writes the environment (qe_process_env) while a fetch thread may run (FX11-L1)
            self.lib = ctypes.CDLL(self.lib_path)
        try:  # the engine's buffered log lines (qe_log.h), written before an os._exit
            LOG_DRAIN.append(self.lib.qe_log_drain)
        except AttributeError:
            pass
        self._init(model_dir, devices, max_t, split, vocab)

    def _init(self, model_dir, devices, max_t, split, vocab):
        L = self.lib
        self.fns = bind(L)
        miss = [f for f in REQUIRED if f not in self.fns]
        if miss:
            raise RuntimeError(f"{self.lib_path}: required engine functions missing: {', '.join(miss)}")
        self.caps = {g: all(f in self.fns for f in fs) for g, fs in GROUPS.items()}
        # [ink-logprobs] an engine without masks (Inkling) that keeps a captured slot's logits itself, one token per step
        self.caps["logprobs"] = self.caps["logprobs"] or (not self.caps["grammar"] and all(
            f in self.fns for f in ("qe_logits_capture", "qe_logits_read", "qe_vocab")))
        self._vocab = vocab
        self._bout = (ctypes.c_int * (32 * 64))()  # kMaxSegs sequences per batched step
        self._bcnt = (ctypes.c_int * 32)()
        self._buf = (ctypes.c_int * 64)()
        self._dbuf = (ctypes.c_int * 64)()
        self._pending = {}   # emulated start_begin (no chunked API): slot -> start arguments / first token
        self._active = set()  # slots started and not released (can_admit emulation)
        self._masks, self._sio = {}, {}
        self._bb = {}  # [logit-bias] bias_mode "ban": slot -> its banned ids, allowed-token words, tool ban, constrained
        self.h = L.qe_create(model_dir.encode(), devices.encode(), max_t, (split or "").encode())
        if not self.h:  # the engine printed why (not enough VRAM / host RAM, a refused setting): a refusal, not a crash
            raise EngineRefused(f"the engine did not start for {model_dir} (see the message above)")
        self.max_t = L.qe_max_context(self.h)
        self.pool_tokens = L.qe_pool_tokens(self.h) if "qe_pool_tokens" in self.fns else self.max_t
        # the context served per conversation fits the KV pool it lives in (club-3090 #1966; the engines fit it
        # themselves, this covers a library that reports a larger context than its pool)
        self.max_t_engine = self.max_t
        if 0 < self.pool_tokens < self.max_t:
            self.max_t = int(self.pool_tokens)
        self.kv_in_ram = bool(L.qe_kv_in_ram(self.h)) if "qe_kv_in_ram" in self.fns else False
        self.ahead = int(L.qe_ahead_tokens(self.h)) if "qe_ahead_tokens" in self.fns else 0  # (think_budget.py near())
        self.step_most = int(L.qe_step_tokens(self.h)) if "qe_step_tokens" in self.fns else 0  # (think_budget.py _cap())
        # parallel mode of the run (FLASH_PAR / the boot-time pick); PP x TP serves no images: those
        # requests are refused with a clear message instead of reaching the engine
        self.par = {"mode": "tp"}
        if "qe_par_info" in self.fns:
            buf = ctypes.create_string_buffer(2048)
            L.qe_par_info(self.h, buf, 2048)
            raw = buf.value.decode(errors="replace")
            try:
                self.par = json.loads(raw or "{}") or {"mode": "tp"}
            except ValueError as ex:  # (review server F9: never silently tp, PP x TP must keep vision off)
                m = re.search(r'"mode":\s*"(\w+)"', raw)
                self.par = {"mode": m.group(1) if m else "tp"}
                if '"pptp"' in raw:
                    self.par["pptp"] = True
                print(f"WARNING engine parallel-mode info is not valid JSON ({ex}); mode {self.par['mode']} from the "
                      f"raw text: {raw[:300]!r}", flush=True)
        if self.par.get("mode") == "pp" and "pptp" in self.par:
            self.caps["vision"] = False
            self.refused = {"vision": "image input is not supported with FLASH_PAR=pptp; run the server with "
                                      "FLASH_PAR=tp or pp"}
        else:
            self.refused = {}
        n = L.qe_num_slots(self.h) if "qe_num_slots" in self.fns else 1
        if n > 1 and not (self.caps["chunked"] and self.caps["batch"]):
            raise RuntimeError(f"{self.lib_path}: {n} slots need the chunked-prefill and batch functions")
        # KV pool: every slot can grow up to max_t (regions are assigned on demand)
        self.slots = [self.max_t] * n

    # ------------------------------------------------------------------ capabilities
    def has(self, feature):
        """Feature group (GROUPS) or single function name available."""
        return self.caps.get(feature, feature in self.fns)

    @contextlib.contextmanager
    def driver_gate(self):
        """The vision encoder's kernel launches between engine jobs (qe_drv_gate; Flash-Next, 27B): with --vision CUDA module
        loading is LAZY, and a kernel's first launch (a new image shape) can synchronize the card's context while the
        engine's collectives spin there (cross-card hang). No-op without the call."""
        if "qe_drv_gate" not in self.fns:
            yield
            return
        self.lib.qe_drv_gate(1)
        try:
            yield
        finally:
            self.lib.qe_drv_gate(0)

    def par_info(self):
        """The parallel mode of the run (JSON of qe_par_info, refreshed: mode B adds its prompt counters)."""
        if "qe_par_info" not in self.fns:
            return self.par
        buf = ctypes.create_string_buffer(2048)
        self.lib.qe_par_info(self.h, buf, 2048)
        try:
            return json.loads(buf.value.decode() or "{}")
        except ValueError:
            return self.par

    def host_mem(self):
        """The host-RAM plan of the boot (JSON of qe_host_mem_info: MemTotal / MemAvailable, reserve, each consumer's
        planned size, what was reduced and why) and, under "pressure", the runtime host-memory pressure state (read on
        every call); {} when the engine has none."""
        if "qe_host_mem_info" not in self.fns:
            return {}
        buf = ctypes.create_string_buffer(16384)
        n = self.lib.qe_host_mem_info(self.h, buf, 16384)
        try:
            self._host_mem = json.loads(buf.value.decode(errors="replace")) if n >= 0 else {}
        except ValueError:
            self._host_mem = getattr(self, "_host_mem", {})
        return self._host_mem

    def graph_info(self):
        """Cached CUDA graphs per card (JSON of qe_graph_info: estimated MB now / peak, the FLASH_GRAPH_MB budget,
        graphs destroyed for the budget, too big for it, instantiate OOMs, eager fallbacks); {} without it."""
        if "qe_graph_info" not in self.fns:
            return {}
        buf = ctypes.create_string_buffer(4096)
        n = self.lib.qe_graph_info(self.h, buf, 4096)
        try:
            return json.loads(buf.value.decode()) if n >= 0 else {}
        except ValueError:
            return {}

    EXIT_HOOK = ctypes.CFUNCTYPE(None, ctypes.c_char_p)

    def set_exit_hook(self, fn):
        """fn(reason: str) runs (on an engine thread, at most QE_EXIT_HOOK_S seconds) right before the engine ends the
        process on a fatal error (a stall, a CUDA error): the server fails its open requests with an error event. It
        must not call into the engine."""
        if "qe_set_exit_hook" not in self.fns:
            return False
        if fn is None:  # (before the interpreter shuts down)
            self.lib.qe_set_exit_hook(None)
            return True
        self._exit_hook = self.EXIT_HOOK(lambda r: fn((r or b"").decode(errors="replace")))  # kept alive
        self.lib.qe_set_exit_hook(ctypes.cast(self._exit_hook, c_void_p))
        return True

    def missing_optional(self):
        # (images in the engine and videos have no fallback, most models have neither; an engine with a tower of its own takes no rows from the server)
        none = {"video", "tower"} | ({"vision"} if self.caps.get("tower") else set())
        return [g for g, ok in self.caps.items() if not ok and g not in none] + [f for f in SINGLE if f not in self.fns]

    # activation steering: steer_info / set_steering / capture come from server/steering.py (SteeringMixin)

    # ------------------------------------------------------------------ sequences
    def set_sampling(self, temperature, top_p=1.0, top_k=40, min_p=0.0, seed=0):
        self.lib.qe_set_sampling(self.h, float(temperature), float(top_p), int(top_k),
                                 float(min_p), int(seed))

    def set_penalty(self, presence=0.0, frequency=0.0, seed=()):
        """Presence / frequency penalty of the current slot (after set_sampling, which turns it off; sampled
        requests only). seed: token ids that count as already generated (each once). False: not supported."""
        if "qe_set_penalty" not in self.fns:
            return False
        seed = list(seed)[-8192:]
        arr = (ctypes.c_int * max(1, len(seed)))(*seed)
        self.lib.qe_set_penalty(self.h, float(presence), float(frequency), arr, len(seed))
        return True

    def set_no_lookup(self, slot, off=True):
        """No lookup drafts for the slot's reply (until its next start)."""
        if "qe_set_no_lookup" in self.fns:
            self.lib.qe_set_no_lookup(self.h, int(slot), int(bool(off)))

    def start(self, ids, k=3, affinity=0, hint=0, mm=None):
        """Prefill (reusing cached prefixes) in the best sequence slot; affinity is a 64-bit
        conversation key (e.g. system-prompt hash). mm = (image embeddings [rows, hidden] bf16
        tensor, M-RoPE positions int32 [n, 3], position shift) for prompts with image rows.
        Returns (first token, reused, slot)."""
        arr = c_ints(ids)
        if mm is not None:
            if not self.caps["vision"]:
                raise RuntimeError(self.refused.get("vision", "this engine has no image input (qe_start_mm)"))
            emb, rope3, delta = mm
            emb = mm_rows(emb)
            r3 = rope3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if rope3 is not None else None  # (no positions: Mistral 5)
            tok = self.lib.qe_start_mm(self.h, arr, len(ids), k, affinity & (2**64 - 1), int(hint),
                                       ctypes.c_void_p(emb.data_ptr()), emb.shape[0], r3, int(delta))
        else:
            tok = self.lib.qe_start3(self.h, arr, len(ids), k, affinity & (2**64 - 1), int(hint))
        if tok < 0:
            raise StartRefused(tok)
        slot = self.lib.qe_last_slot(self.h)
        self._active.add(slot)
        return tok, self.lib.qe_last_reused(self.h), slot

    def start_begin(self, ids, k=3, affinity=0, hint=0, mm=None):
        """Prefill in steps: returns the slot (prefill_more until True, then start_finish).
        Without the chunked API (one slot): the whole prompt is prefilled by the first
        prefill_more (qe_start3), after the caller's set_sampling."""
        L = self.lib
        if _TEST_REFUSE:  # test hook QE_TEST_START_REFUSE=c1,c2,...: the n-th start returns code c_n (0 = the engine's)
            c = _TEST_REFUSE.pop(0)
            if c < 0:
                print(f"[test] start refused with code {c} (QE_TEST_START_REFUSE)", flush=True)
                raise StartRefused(c)
        if not self.caps["chunked"]:
            if mm is not None:
                raise RuntimeError("this engine has no image input (qe_start_mm)")
            self._pending[0] = {"args": (list(ids), k, affinity, hint), "tok": None}
            return 0
        arr = c_ints(ids)
        if mm is not None and hasattr(mm[0], "job"):  # (features/vision_glimmer.py: the engine has the rows, or makes them)
            slot = L.qe_start_vision(self.h, arr, len(ids), k, affinity & (2**64 - 1), int(hint), mm[0].job)
            if slot == -7:
                raise ImagesDue("images are needed that were left out")
        elif mm is not None:
            if not self.caps["vision"]:
                raise RuntimeError(self.refused.get("vision", "this engine has no image input (qe_start_mm)"))
            emb, rope3, delta = mm
            emb = mm_rows(emb)
            self._mm_keep = (emb, rope3)  # alive until the prefill is done
            slot = L.qe_start_begin(self.h, arr, len(ids), k, affinity & (2**64 - 1), int(hint),
                                    ctypes.c_void_p(emb.data_ptr()), emb.shape[0],
                                    rope3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if rope3 is not None else None, int(delta))
        else:
            slot = L.qe_start_begin(self.h, arr, len(ids), k, affinity & (2**64 - 1), int(hint),
                                    None, 0, None, 0)
        if slot < 0:
            raise StartRefused(slot)
        self._bb.pop(slot, None)
        self._active.add(slot)
        return slot

    def add_corpus(self, ids):
        """A finished reply (token ids) into the engine's global lookup corpus (drafts across requests)."""
        if "qe_lookup_corpus" in self.fns and len(ids):
            arr = c_ints(ids)
            self.lib.qe_lookup_corpus(self.h, arr, len(ids))

    def set_lookahead(self, on):
        if "qe_set_lookahead" in self.fns:
            self.lib.qe_set_lookahead(self.h, int(bool(on)))

    def prefill_more(self, budget, slot=None):
        """Next chunks (<= budget tokens) of the newest prefill, or of the given slot's prompt
        (up to 2 prompts may be in flight); True once that prompt is done."""
        if not self.caps["chunked"]:
            p = self._pending.get(0 if slot is None else slot)
            if p is not None and p["tok"] is None:
                p["tok"] = self.start(*p["args"])
            return True
        r = self.lib.qe_prefill_more(self.h, int(budget)) if slot is None else self.lib.qe_prefill_more_slot(self.h, int(slot), int(budget))
        if r < 0:   # (of this prompt alone: Generator._loop)
            raise self.prompt_fault(self.lib.qe_last_slot(self.h) if slot is None else slot, r)
        return bool(r)

    def prompt_fault(self, slot, code):
        """The error of a prompt whose prefill returned a code < 0 (qe_prefill_more, done[] of qe_prefill_multi)"""
        if code == -3:
            return ImagesFailed("image input: the vision tower failed; try again later")
        return SequenceFault(self.slot_fault(slot) or f"the prompt could not be computed (code {code}); see the server log")

    def can_prefill_multi(self):
        return "qe_prefill_multi" in self.fns and self.caps["chunked"]

    def prefill_chunk(self):
        """Rows of one engine prefill pass (a longer call splits into equal passes); 0: not reported."""
        return int(self.lib.qe_prefill_chunk(self.h)) if "qe_prefill_chunk" in self.fns else 0

    def prefill_pass_bound(self):
        """True: each prefill pass copies the host-backed experts over PCIe (2 cards): larger batches pay off."""
        return "qe_prefill_pass_bound" in self.fns and bool(self.lib.qe_prefill_pass_bound(self.h))

    def prefill_multi(self, slots, budget, caps=None):
        """One batch over several prompts in flight (Flash-Next, batched prefill): rows of the prompts on `slots` (priority
        order) up to `budget` tokens. Returns the slots whose prompts are complete (start_finish next), or None when no
        shared batch ran (the caller prefills one prompt on its own). multi_failed: {slot: error} of the prompts the engine gave up in this
        call; the others are sound."""
        self.multi_failed = {}
        if not self.can_prefill_multi() or len(slots) < 2:
            return None
        arr = (ctypes.c_int * len(slots))(*slots)
        done = (ctypes.c_int * len(slots))()
        if caps and any(caps) and "qe_prefill_multi_caps" in self.fns:  # caps[i] > 0: at most that many rows of slots[i]
            ca = (ctypes.c_int * len(slots))(*[int(c or 0) for c in caps])
            n = self.lib.qe_prefill_multi_caps(self.h, arr, len(slots), int(budget), done, ca)
        else:
            n = self.lib.qe_prefill_multi(self.h, arr, len(slots), int(budget), done)
        self.multi_failed = {s: self.prompt_fault(s, d) for s, d in zip(slots, done) if d < 0}
        if n <= 0 and not self.multi_failed:
            return None
        return [s for s, d in zip(slots, done) if d > 0]

    def start_finish(self, slot=None):
        """First token; (tok, reused, slot) like start()."""
        if not self.caps["chunked"]:
            p = self._pending.pop(0 if slot is None else slot)
            return p["tok"] if p["tok"] is not None else self.start(*p["args"])
        tok = self.lib.qe_start_finish(self.h) if slot is None else self.lib.qe_start_finish_slot(self.h, int(slot))
        self._mm_keep = None
        if tok == -2 and "qe_slot_fault" in self.fns:  # the NaN guard failed the prompt
            s = self.lib.qe_last_slot(self.h)
            raise SequenceFault(self.slot_fault(s) or "non-finite values in the prefill")
        return tok, self.lib.qe_last_reused(self.h), self.lib.qe_last_slot(self.h)

    def num_prefills(self):
        return self.lib.qe_num_prefills(self.h) if self.caps["chunked"] else len(self._pending)

    def prefill_pos(self, slot):
        """Prompt rows of the slot prefilled so far (-1: no prefill of it in flight)."""
        if not self.caps["chunked"]:
            return 0 if slot in self._pending else -1
        return self.lib.qe_prefill_pos(self.h, int(slot))

    def prefill_piped(self, slot):
        """[q4-d3poll] True while the engine's pipeline (Qwen4 D3) runs the slot's prompt with no TP work for it: decode
        steps may be launched ahead beside it."""
        return "qe_prefill_piped" in self.fns and bool(self.lib.qe_prefill_piped(self.h, int(slot)))

    def step(self):
        """One decoding step; returns 1..k+1 new tokens."""
        if self._bb:
            self._bb_masks()
        n = self.lib.qe_spec_step(self.h, self._buf)
        return list(self._buf[:n])

    def step_batch(self, slots):
        """One speculative step for several active slots together; returns a token list each."""
        if not self.caps["batch"]:
            raise RuntimeError("this engine runs one sequence at a time (no qe_step_batch)")
        if self._bb:
            self._bb_masks()
        arr = (ctypes.c_int * len(slots))(*slots)
        self.lib.qe_step_batch(self.h, arr, len(slots), self._bout, self._bcnt)
        return [list(self._bout[i * 64:i * 64 + self._bcnt[i]]) for i in range(len(slots))]

    def release(self, slot):
        self._active.discard(slot)
        self._pending.pop(slot, None)
        self._bb.pop(slot, None)
        self.lib.qe_release(self.h, slot)

    def prefill_cancel(self, slot):
        """[glm-rel-pfgate] stop the slot's prompt inside its prefill (optional; the engine keeps what it finished)."""
        if "qe_prefill_cancel" in self.fns:
            self.lib.qe_prefill_cancel(self.h, int(slot))

    def can_park(self):
        return all(f in self.fns for f in ("qe_park", "qe_unpark", "qe_park_drop"))

    def park(self, slot):
        """[q27-park-c] Park a decoding slot (state to host memory, slot released): a handle, or None when refused."""
        if not self.can_park():
            self.protect_clear()   # ([ink-archprot] review3 nit: no stale prompt for a later park)
            return None
        h = self.lib.qe_park(self.h, int(slot))
        if h < 0:
            return None
        self._active.discard(slot)
        return h

    def unpark(self, h, k=3):
        """Resume a parked sequence: (slot, extra token or None), or None when no slot / room is free now, or False while
        a resume whose held copy did not serve is prefilled piece by piece (call again with the same handle; the other
        requests run in between)."""
        x = ctypes.c_int(-1)
        slot = self.lib.qe_unpark(self.h, int(h), int(k), ctypes.byref(x))
        if slot == -4:
            return False
        if slot == -2:
            raise RuntimeError(f"unpark: unknown handle {h}")
        if slot <= -3:
            raise RuntimeError("unpark: the resume failed (the engine log says why)")
        if slot < 0:
            return None
        self._active.add(slot)
        return slot, (x.value if x.value >= 0 else None)

    def park_drop(self, h):
        if "qe_park_drop" in self.fns:
            self.lib.qe_park_drop(self.h, int(h))

    def resume(self, slot):
        """Make an active slot the current single sequence (for step())."""
        if "qe_resume" in self.fns:
            self.lib.qe_resume(self.h, slot)

    def set_concurrent(self, on=True):
        if "qe_set_concurrent" in self.fns:
            self.lib.qe_set_concurrent(self.h, int(on))

    def can_admit(self, n):
        """A new sequence of n tokens fits next to the running ones (free slot + pool room)."""
        if "qe_can_admit" in self.fns:
            return bool(self.lib.qe_can_admit(self.h, int(n)))
        return len(self._active) < len(self.slots) and n <= self.max_t

    def pool_now(self):
        """The KV pool's size in tokens now (the pool_tokens attribute is its size at start)."""
        return self.lib.qe_pool_tokens(self.h) if "qe_pool_tokens" in self.fns else self.pool_tokens

    def pause_state(self):
        """(pause events so far, sequences paused now) from the pool counters; None without them."""
        if "qe_pool_counters" not in self.fns:
            return None
        c = (ctypes.c_longlong * 6)()
        self.lib.qe_pool_counters(self.h, c)
        return int(c[3]), int(c[5])

    def protect_ids(self, ids, owner=None):
        """[ink-archprot] the prompt the next pause_for / park makes room for: its host-store source is kept (engines
        with qe_protect_ids; else nothing). owner: the request; its ctypes copy of ids is kept on it (archprot_review2 L1
        / review3 L2: one array per waiting prompt, not one per admission pass)."""
        if "qe_protect_ids" in self.fns and ids:
            c = getattr(owner, "_prot_arr", None)
            if c is None or c[0] is not ids or c[1] != len(ids):
                c = (ids, len(ids), c_ints(ids))
                if owner is not None:
                    owner._prot_arr = c
            self.lib.qe_protect_ids(self.h, c[2], c[1])

    def protect_clear(self):
        """[ink-archprot] a pending protect_ids that no pause / park consumed is dropped (review3 nit)."""
        if "qe_protect_ids" in self.fns:
            self.lib.qe_protect_ids(self.h, None, 0)

    def pause_for(self, n, prio):
        """Pause decoding sequences (never a prefill), the most recently admitted first (src/common/kv_order.h; prio is
        not read), until a new sequence of n tokens fits; True: it fits now (nothing is paused when it cannot be
        made to fit). Paused sequences are not counted as used here (can_admit counts them): the caller must not
        call it while one is paused, or the newcomer takes the room the paused one waits for."""
        if "qe_pause_for" not in self.fns:
            return False
        return bool(self.lib.qe_pause_for(self.h, int(n), int(prio)))

    def set_limit(self, slot, tokens):
        """The reply of the slot may emit at most `tokens` more tokens (max_tokens): its steps
        verify only the drafts that fit, so the slot ends exactly at the returned reply."""
        if "qe_set_limit" in self.fns:
            self.lib.qe_set_limit(self.h, int(slot), int(tokens))

    def set_ignore_eos(self, slot, on):
        """ignore_eos replies (benchmarks): the engine's steps accept rows past an EOS (GLM; others: no-op). The
        engine resets it when the slot is released."""
        if "qe_set_ignore_eos" in self.fns:
            self.lib.qe_set_ignore_eos(self.h, int(slot), 1 if on else 0)

    def warmup(self, greedy=False, sampling=True):
        """Pre-build the decode CUDA graphs of slot 0 (seconds spent)."""
        if "qe_warmup" not in self.fns:
            return 0.0
        return self.lib.qe_warmup(self.h, int(greedy) | (int(sampling) << 1))

    def reset(self):
        """Forget every cached prefix (slots, snapshots, archives)."""
        if "qe_reset" in self.fns:
            self.lib.qe_reset(self.h)

    def vocab(self):
        if "qe_vocab" in self.fns:
            return self.lib.qe_vocab(self.h)
        return self._vocab

    # ------------------------------------------------------------------ prompt cache / archive
    def last_copied(self):
        """Prompt tokens of the last start() whose KV was copied from another slot."""
        return self.lib.qe_last_copied(self.h) if "qe_last_copied" in self.fns else 0

    def last_from_archive(self):
        return bool(self.lib.qe_last_from_archive(self.h)) if "qe_last_from_archive" in self.fns else False

    def num_archives(self):
        return self.lib.qe_num_archives(self.h) if "qe_num_archives" in self.fns else 0

    def num_disk_archives(self):
        return self.lib.qe_num_disk_archives(self.h) if "qe_num_disk_archives" in self.fns else 0

    def persist(self):
        """Archive every live slot (memory + disk cache). 27B: waits for the disk writes; Flash-Next: disk_flush waits."""
        if "qe_persist" in self.fns:
            self.lib.qe_persist(self.h)

    def disk_flush(self, seconds):
        """Flash-Next: persist() only queues the files; wait for them, at most `seconds`. True: all written."""
        return bool(self.lib.qe_disk_flush(self.h, float(seconds))) if "qe_disk_flush" in self.fns else True

    def fault_count(self):
        """NaN guard faults so far (each failed one request)."""
        return self.lib.qe_fault_count(self.h) if "qe_fault_count" in self.fns else 0

    def slot_fault(self, slot):
        """The slot's NaN guard message (read once), else None."""
        if "qe_slot_fault" not in self.fns:
            return None
        buf = ctypes.create_string_buffer(1024)
        return buf.value.decode(errors="replace") if self.lib.qe_slot_fault(self.h, int(slot), buf, 1024) else None

    def mem_guard(self):
        """Host memory pressure check of the archive (gives memory back below MemAvailable - margin)."""
        if "qe_mem_guard" in self.fns:
            self.lib.qe_mem_guard(self.h)

    def vram_lend(self, dev, nbytes):
        """[q35-vision] room for the on-demand vision encoder on CUDA device dev: the engine moves its coldest resident expert
        groups to host memory until nbytes are free there (they come back by themselves afterwards). Call under
        driver_gate. Returns the free bytes after it; None without the call."""
        if "qe_vram_lend" not in self.fns:
            return None
        return int(self.lib.qe_vram_lend(self.h, int(dev), int(nbytes)))

    def mem_pressure(self):
        """Only the host-memory part of mem_guard (the idle persist wait; [disk-eager] review M2): no VRAM tick, no idle
        reclaim (Flash-Next). An engine without it: nothing."""
        if "qe_mem_pressure" in self.fns:
            self.lib.qe_mem_pressure(self.h)

    def archive_more(self, budget=64 << 20):
        """Archive idle conversations to host memory, about `budget` bytes per GPU per call
        (call when nothing runs); truthy when nothing is left to archive now: 1 done, 2 not now (the host is below its
        memory margin: ask again later)."""
        if "qe_archive_more" not in self.fns:
            return True
        return int(self.lib.qe_archive_more(self.h, int(budget)))

    def set_prio(self, slot, prio):
        """Eviction value of the slot's conversation: 0 finished, 1 normal, 2 main thread."""
        if "qe_set_prio" in self.fns:
            self.lib.qe_set_prio(self.h, int(slot), int(prio))

    def probe_cached(self, ids):
        """Prompt tokens a start() of ids would resume from now (no side effects)."""
        if "qe_probe_cached" not in self.fns:
            return 0
        return self.lib.qe_probe_cached(self.h, c_ints(ids), len(ids))

    def num_pinned(self):
        return self.lib.qe_num_pinned(self.h) if "qe_num_pinned" in self.fns else 0

    def pool_info(self, convs=True):
        """Monitoring snapshot (call from the engine thread): slots, archives, pool events; convs: also the known
        conversations, LRU first (the metrics snapshot; internal callers pass False)."""
        L, h = self.lib, self.h
        slots = []
        b = (ctypes.c_longlong * 7)()
        for i in range(len(self.slots)):
            if "qe_slot_info" in self.fns:
                L.qe_slot_info(h, i, b)
                slots.append({"off": b[0], "cap": b[1], "pos": b[2], "active": bool(b[3]), "used": b[4], "prio": b[5],
                              "paused": bool(b[6]), "vram": b[6] == 2})  # (2: paused / waiting under VRAM pressure)
            else:
                slots.append({"off": 0, "cap": self.max_t, "pos": 0, "active": i in self._active, "used": 0, "prio": 1,
                              "paused": False})
        a = (ctypes.c_double * 6)()
        if "qe_archive_info" in self.fns:
            L.qe_archive_info(h, a)
        c = (ctypes.c_longlong * 6)()  # grow, move, evict, pause, resume, paused now
        if "qe_pool_counters" in self.fns:
            L.qe_pool_counters(h, c)
        # [dyn-slots-r1] dynamic slots (Qwen4 / Flash-Next): slots claimed now of the max, peak, picks; kept for /props
        if "qe_slot_counters" in self.fns:
            d = (ctypes.c_longlong * 23)()
            k = L.qe_slot_counters(h, d, 23)
            names = ("max", "active", "peak", "grows", "reuses", "free_taken", "queued", "reclaims", "dynamic",
                     "claims", "claim_us_sum", "claim_us_max", "claim_groups_dropped", "prearchived",
                     "reuse_write_us_sum", "reuse_write_us_max", "lazy_maps", "lazy_map_us_sum", "lazy_map_refused",
                     "lazy_map_moved_mb", "state_keeps", "state_keep_us_sum", "state_keep_refused")  # ([dyn-slots-r2fix] review L3: on-path archive writes)
            self.slot_dyn = {nm: (bool(d[i]) if nm == "dynamic" else int(d[i])) for i, nm in enumerate(names[:k])}
        cl = []
        if convs and "qe_conv_list" in self.fns:  # least recently used first: the next to leave VRAM / the archive
            m = 256
            cb = (ctypes.c_longlong * (6 * m))()
            for k in range(L.qe_conv_list(h, cb, m)):
                r = cb[6 * k:6 * k + 6]
                cl.append({"id": r[0], "tokens": r[1], "where": "slot %d" % r[2] if r[2] >= 0 else "archive",
                              "idle_s": round(r[3] / 1000.0, 1) if r[3] >= 0 else None, "generating": bool(r[5])})
        pp = None
        if "qe_pool_pages" in self.fns:  # (Mistral 5) the page pool: pages, free, lent, replies waiting for a page, positions per page, host RAM
            q = (ctypes.c_longlong * 6)()
            k = L.qe_pool_pages(h, q, 6)
            pp = dict(zip(("pages", "free", "lent", "waiting", "page_tokens", "host_ram"), (int(x) for x in q[:k])))
            if "host_ram" in pp:
                pp["host_ram"] = bool(pp["host_ram"])
        return {"pool_tokens": self.pool_tokens, "max_context": self.max_t, "slots": slots, "conversations": cl,
                "pool_pages": pp,
                "archives": {"ram": int(a[0]), "ram_bytes": a[1], "disk": int(a[2]), "disk_bytes": a[3],
                             "pinned_bytes": a[4], "pinned_used": a[5]},
                "events": {"grow": c[0], "move": c[1], "evict": c[2], "pause": c[3], "resume": c[4]},
                "paused": c[5], "slots_dynamic": getattr(self, "slot_dyn", None)}

    # ------------------------------------------------------------------ stop sequences
    def watch_stops(self, slot, on=True):
        """The slot's reply has stop sequences: the engine keeps the drafts of its next step for
        drafts() and the undo of its last step for trim()."""
        if self.caps["stops"]:
            self.lib.qe_watch_stops(self.h, int(slot), int(on))

    def set_no_ahead(self, slot, on):
        """No step of the slot queued ahead of the one in flight (a stop may start in it)."""
        if self.caps["stops"]:
            self.lib.qe_set_no_ahead(self.h, int(slot), int(bool(on)))

    def drafts(self, slot):
        """The drafts the slot's step in flight / next step verifies (watch_stops)."""
        if not self.caps["stops"]:
            return []
        n = self.lib.qe_drafts(self.h, int(slot), self._dbuf)
        return list(self._dbuf[:n])

    def trim(self, slot, pos):
        """End the slot's tokens at position pos (within its last step): True if done."""
        if not self.caps["stops"]:
            return False
        return bool(self.lib.qe_trim(self.h, int(slot), int(pos)))

    # ------------------------------------------------------------------ structured output
    def mask_buffer(self, slot):
        """Pinned host bitmasks of a slot as a numpy view [8][words] (uint32, bit t = token t
        allowed; row j: after the pending token and planned drafts 1..j), see spec_io."""
        import numpy as np
        if slot not in self._masks:
            words = (self.vocab() + 31) // 32
            self._masks[slot] = np.ctypeslib.as_array(self.lib.qe_mask_buffer(self.h, int(slot)), shape=(8, words))
        return self._masks[slot]

    def spec_io(self, slot):
        """Pinned int32[32] of a constrained slot: [0] drafts the model made, [1..] the drafts;
        [16] drafts to verify next step, [17..] those tokens (written by the caller)."""
        import numpy as np
        if slot not in self._sio:
            self._sio[slot] = np.ctypeslib.as_array(self.lib.qe_spec_io(self.h, int(slot)), shape=(32,))
        return self._sio[slot]

    def constrain(self, slot, on=True):
        """Grammar-constrained decoding of a slot (after start_begin, mask_buffer(slot)[0] filled
        first): never queued ahead; every step verifies the drafts planned in spec_io(slot)
        with the per-row masks of mask_buffer(slot)."""
        self.mask_buffer(slot)
        b = self._bb.get(slot)
        if b is not None:  # (a constrained slot: the ban goes into its masks, _bb_masks)
            b["con"] = bool(on)
            if on:
                self._bb_masks()
            self._bb_push(slot)
        self.lib.qe_constrain(self.h, int(slot), int(on))

    def constrained(self, slot):
        return bool(self.lib.qe_constrained(self.h, int(slot)))

    def force(self, slot, ids):
        """[forced-batch] the slot's next tokens are ids (qe_force; [] drops the rest): True when the engine took them."""
        a = (ctypes.c_int * max(1, len(ids)))(*[int(t) for t in ids])
        return bool(self.lib.qe_force(self.h, int(slot), a, len(ids)))

    def ban_tokens(self, slot, ids):
        """[tool-choice-ban] tokens the slot's reply never gets (qe_ban_tokens: after start_begin; the slot stays on the
        normal decode path: batched, run ahead, with its drafts); [] clears it (the next start does too)."""
        assert len(ids) <= 7, "qe_ban_tokens: at most 7 ids"
        b = self._bb.get(slot)
        if b is not None:
            b["tool"] = [int(t) for t in ids]
            return self._bb_push(slot)
        a = (ctypes.c_int * max(1, len(ids)))(*[int(t) for t in ids])
        self.lib.qe_ban_tokens(self.h, int(slot), a, len(ids))

    # ------------------------------------------------------------------ [logit-bias] OpenAI logit_bias
    @property
    def bias_mode(self):
        """"full": qe_logit_bias (Qwen4 / Flash-Next). "ban": only the -100 entries, through the static ban of any number of ids
        (the 27B's bitmask; the flash engine's qe_ban_tokens, known by qe_cut_after, holds 7). "": no logit_bias."""
        if "qe_logit_bias" in self.fns:
            return "full"
        return "ban" if "qe_ban_tokens" in self.fns and "qe_cut_after" not in self.fns else ""

    def set_logit_bias(self, slot, bias):
        """The slot's reply decodes under `bias` (features/logit_bias.BiasMap; after start_begin, which clears it). False: the
        engine refused it (nothing applied)."""
        mode = self.bias_mode
        if mode == "full":
            return bool(self.lib.qe_logit_bias(self.h, int(slot), bias.ids.ctypes.data_as(P_int),
                                               bias.vals.ctypes.data_as(ctypes.POINTER(c_float)), len(bias)))
        if mode != "ban":
            return False
        ids = bias.banned()
        if len(ids):
            import numpy as np
            bits = np.ones((self.vocab() + 31) // 32 * 32, np.uint8)
            bits[ids] = 0
            self._bb[slot] = {"ids": ids, "allow": np.packbits(bits, bitorder="little").view(np.uint32), "tool": [], "con": False}
            self._bb_push(slot)
        return True

    def _bb_push(self, slot):
        """bias_mode "ban": the slot's engine ban = its tool ban + its banned ids (a constrained slot: the tool ban alone)."""
        b = self._bb[slot]
        ids = b["tool"] if b["con"] else b["tool"] + b["ids"].tolist()
        self.lib.qe_ban_tokens(self.h, int(slot), (ctypes.c_int * max(1, len(ids)))(*ids), len(ids))

    def _bb_masks(self):
        """bias_mode "ban": the banned ids out of the constrained slots' mask rows; a row that allows only banned tokens keeps
        them (the grammar wins, as in qe_logit_bias). Before every step: the rows are rewritten for each."""
        for slot, b in self._bb.items():
            if b["con"]:
                for row in self.mask_buffer(slot)[:1 + max(0, min(int(self.spec_io(slot)[16]), 7))]:
                    x = row & b["allow"]
                    if x.any():
                        row[:] = x

    def cut_after(self, slot, tok):
        """[q4-tc-batch] a step of the slot ends its tokens at tok (qe_cut_after; the rows past it are undone, nothing is
        launched ahead after it); tok < 0 turns it off. True when the engine took it."""
        if "qe_cut_after" not in self.fns:
            return False
        return bool(self.lib.qe_cut_after(self.h, int(slot), int(tok)))

    def capture_logits(self, slot):
        """OpenAI logprobs: the slot decodes constrained with every token allowed (one token per step unless drafts are
        planned, never ahead) and keeps the target head's raw logits; ends with the constraint."""
        self.lib.qe_logits_capture(self.h, int(slot), 1)

    def logits_batched(self, slot):
        """[q4-logprobs-batch] the captured logprobs slot steps unconstrained in the batched launch (qe_logits_batched; its
        rows reduced on the device, read with logits_top); True when the engine took it."""
        if "qe_logits_batched" not in self.fns:
            return False
        return bool(self.lib.qe_logits_batched(self.h, int(slot)))

    def logits_top(self, slot, row):
        """Row `row` of a batched logprobs slot's last step: (ids, vals, lse) with the merged top candidates (descending)
        and the log-sum-exp over the vocabulary (logprob = val - lse); None: not a batched row (use logits_row);
        False: no such row."""
        import numpy as np
        if "qe_logits_top" not in self.fns:
            return None
        if getattr(self, "_lpt", None) is None:
            self._lpt = (np.empty(64, dtype=np.int32), np.empty(64, dtype=np.float32), ctypes.c_double())
        ids, vals, lse = self._lpt
        n = self.lib.qe_logits_top(self.h, int(slot), int(row), ids.ctypes.data_as(P_int),
                                   vals.ctypes.data_as(ctypes.POINTER(c_float)), ctypes.byref(lse))
        if n == 0:
            return None
        if n < 0:
            return False
        return ids[:n].copy(), vals[:n].copy(), lse.value

    def logits_row(self, slot, row):
        """Raw logits (float32, token order) that emitted token `row` of the slot's last step was chosen from; None: no such row."""
        import numpy as np
        x = np.empty(self.vocab(), dtype=np.float32)
        n = self.lib.qe_logits_read(self.h, int(slot), int(row), x.ctypes.data_as(ctypes.POINTER(c_float)))
        return x if n > 0 else None

    def end(self):
        """The process is about to end (os._exit): the engine gives large host memory back now, where it can do so faster than the system would afterwards."""
        if self.h and "qe_end" in self.fns:
            self.lib.qe_end(self.h)

    def close(self):
        if self.h:
            self.lib.qe_destroy(self.h)
            self.h = None
