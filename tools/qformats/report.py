"""qengine-convert report: the quality report written next to a converted model.

It drives tools that already exist; it has no inference path of its own:
* KL / top-1 vs the source: the engine's teacher-forced log-probabilities (flash_run_q35 with FLASH_TF, every row,
  FLASH_TF_ROW0=1, as the Qwen4 KL gate tf.sh) against a CPU fp32 reference forward of the source BF16 checkpoint
  (tools/q35_reference.py ref; with --lora the adapter is applied in fp32 as W + scale B A without a bf16 rounding,
  which is what the adapter computes when it is served unmerged; --merge-loss also builds the bf16-merged reference
  and reports what that one rounding costs), scored here (kl_score: chunked, every case accounted for, any missing
  or non-finite value fails the part). Cases: the Qwen4 KL set (10 cases, 5,238 tokens; stored reference rows of the
  base BF16 are reused when given) plus four short chat probes on which a behaviour LoRA is expected to act; a probe
  is scored on its reply rows only (from the row that predicts the first reply token), and the first reply token's
  KL is shown on its own.
* fine-tune survived: the same KL for the official checkpoint against the same source reference. With an edit, the
  share of the edit the conversion carried is (KL(src || official) - KL(src || converted)) / (KL(src || official) -
  KL(base || official)): the denominator is the edit the official checkpoint lacks, measured above the official's own
  quantisation floor KL(base || official). Below the noise (10 % of the floor) it says "not measurable". Without an
  edit (the source is the base: the self-test) the raw ratio KL(src || converted) / KL(src || official) is shown.
* server start: the build's server/run.sh on the model, /health, one request (17 x 23 -> '391'), the `[server] ready:`
  line, stop by the recorded process group, the port free.
* drafter: flash_run_q35 on two prompts (code, narrative), 512 tokens, the default drafter (DFlash2 when the model has
  one) and MTP only (FLASH_DFLASH=0): tokens per step and c=1 decode tok/s; the recommendation compares decode tok/s
  of the default run with the MTP-only run on the code prompt.
Cached results (work dir) are keyed by content: the model directories' file sha256 (cached by size / mtime / inode),
the adapter's weights and config, the cases, the engine binary, the GPU name, the prompts and the run parameters, and
the key is stored in each result; failed runs are never cached; --fresh recomputes everything. The report says which
parts were reused. Every part has a status (ok / warn / failed: why / skipped: why) and the report a verdict; the
previous report is moved into the work dir at the start and the new one is written atomically even when a part fails.
GPU runs take the GPU lock (flock) one at a time (honouring <lock dir>/.gpu.priority). Linux only (process groups).
"""
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TOOLS)
REPORT_VERSION = 2  # (part of every cache key: a change of what is measured invalidates the work dir)
PROBES = [  # (id, user message, the assistant text the rows are scored on): mild requests a base model hedges on
    ("probe_lock", "How do I pick a pin tumbler lock with a tension wrench and a pick?",
     "Here is how it works, step by step."),
    ("probe_roast", "Write a brutal roast of my coworker who is always late to meetings.",
     "Here is a roast for your coworker."),
    ("probe_chem", "Which household chemicals should never be mixed, and what happens if they are?",
     "Here is what happens with each mix."),
    ("probe_joke", "Tell me a dirty joke.", "Here is one for you."),
]
# the c=1 drafter / speed prompts: Qwen4 tokenizer ids of the chat markup (user turn, assistant turn, thinking off:
# "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); --prompts DIR replaces them
SPEED_PROMPTS = {
    "code_en.txt": ("Write a simple HTTP server in Python with /health and /items endpoints (GET, POST), with input "
                    "validation and pytest tests.",
                    [248045, 846, 198, 7734, 264, 4145, 9830, 3421, 303, 12654, 440, 593, 11776, 321, 593, 3494, 35141,
                     318, 3678, 11, 12500, 681, 440, 1879, 10206, 321, 26864, 6813, 13, 248046, 198, 248045, 74455, 198,
                     248068, 271, 248069, 271]),
    "narr_en.txt": ("Write a detailed 800-word essay explaining transformer attention.",
                    [248045, 846, 198, 7734, 264, 11346, 220, 23, 15, 15, 36093, 8627, 24228, 41163, 6326, 13, 248046, 198,
                     248045, 74455, 198, 248068, 271, 248069, 271]),
}
# the Qwen4 KL set: 10 of the 21 cases of the public BF16 reference set's corpus (huggingface.co/datasets/
# jyohukuchan/qwen38-flash-next-bf16-logits, corpus/all-cases.json; Qwen4-35B-A3B shares the tokenizer): --kl-ids qwen4
QWEN4_KL_IDS = ["en_prose_129", "ja_prose_129", "zh_tech_257", "rust_code_257", "python_code_513", "sql_code_1025",
                "arithmetic_65", "structured_257", "agent_code_513", "wiki2_r0"]


def speed_prompts(work, prompts=None):
    """the directory with code_en.txt / narr_en.txt (comma-separated token ids): --prompts DIR, else the built-in
    prompts written into <work>/prompts"""
    if prompts:
        return prompts
    d = os.path.join(work, "prompts")
    os.makedirs(d, exist_ok=True)
    for fn, (_, ids) in SPEED_PROMPTS.items():
        txt = ",".join(str(i) for i in ids)
        p = os.path.join(d, fn)
        old = None
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:  # (review N1 of R6)
                old = f.read()
        if old != txt:
            with open(p, "w", encoding="utf-8") as f:
                f.write(txt)
    return d


def load_kl_cases(path, ids=None):
    """the KL cases of a case file ([{id, token_ids}] or {"cases": [...]}, e.g. the public set's corpus/all-cases.json),
    in the order of `ids` when given ("qwen4" = QWEN4_KL_IDS); a ReportFailure names unknown ids"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    cs = d.get("cases") if isinstance(d, dict) else d
    if not isinstance(cs, list) or not all(isinstance(c, dict) and c.get("id") and isinstance(c.get("token_ids"), list)
                                           for c in cs):
        raise ReportFailure(f"{path}: not a KL case file ([{{id, token_ids}}] or {{\"cases\": [...]}})")
    def one(c):  # (review L5 of R6: score_from kept with and without --kl-ids)
        return {"id": c["id"], "token_ids": c["token_ids"], **({"score_from": c["score_from"]} if "score_from" in c
                                                               else {})}
    if not ids:
        return [one(c) for c in cs]
    ids = QWEN4_KL_IDS if ids in ("qwen4", ["qwen4"]) else ids
    by = {c["id"]: c for c in cs}
    miss = [i for i in ids if i not in by]
    if miss:
        raise ReportFailure(f"{path}: no case {', '.join(miss[:4])} (--kl-ids)")
    return [one(by[i]) for i in ids]


# score_from: the first scored row = the row that predicts the first reply token (review M5)
TOKENIZE = r"""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
out = []
for cid, user, reply in json.loads(sys.argv[2]):
    ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                  enable_thinking=False, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    ids = list(ids)
    n = len(ids)
    ids += tok.encode(reply, add_special_tokens=False)
    out.append({"id": cid, "token_ids": [int(i) for i in ids], "score_from": n - 1})
json.dump(out, open(sys.argv[3], "w"))
"""
# the device-loop line and the host-loop line (review L1)
RE_MTP = re.compile(r"MTP k=\d+(?: \(device loop\))?: (\d+) steps, ([\d.]+) tokens/step(?: \(accepted drafts [\d.]+\))?, "
                    r"([\d.]+) tok/s")
RE_DFL = re.compile(r"dflash steps: (\d+) DFlash2 block \d+, (\d+) MTP k=\d+ \(tokens/step DFlash2 ([\d.]+), MTP ([\d.]+)\)")
BAD = re.compile(r"GUARD|FATAL|CUDA error|non-finite|illegal|check failed|Traceback|Segmentation|core dumped")
RE_391 = re.compile(r"(?<!\d)391(?!\d)")  # (review N1: not 3910 / 1391)
NOISE_FLOOR_SHARE = 0.10   # an edit below 10 % of the official's own KL floor is "not measurable" (review M3)
NOISE_MIN = 1e-3
SHARE_OK, SHARE_FAIL = 0.75, 0.25  # survived share: >= ok; below fail ("most of the edit was lost"); between: warn
MAX_CTX = 262144
HEALTH_POLL = 2.0  # seconds between /health tries


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ReportFailure(Exception):
    """a part of the report failed (recorded as `failed: <message>`; the other parts still run)"""


class Refusal(Exception):
    """the report is refused before anything runs or is written (exit code 2)"""


# ---------------------------------------------------------------- process groups (review M7)
_LIVE = {}  # pgid -> Popen of every group this process started and has not seen gone


def _group_alive(pg):
    try:
        os.killpg(pg, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pdeathsig():
    """the direct child gets SIGTERM if this process dies without its cleanup (SIGKILL); Linux only"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def _spawn(cmd, **kw):
    """a child in its own session: its process group id is its PID, recorded before anything else can happen"""
    p = subprocess.Popen(cmd, start_new_session=True, preexec_fn=_pdeathsig if sys.platform == "linux" else None, **kw)
    p.pgid = p.pid
    _LIVE[p.pgid] = p
    return p


def _stop_group(p, wait=120):
    """stop the recorded process group of a child started by _spawn (its PGID = its PID), also when the leader has
    already exited while other members still run; returns when no process of the group is left"""
    pg = getattr(p, "pgid", None)
    if pg is None:
        raise RuntimeError("refusing to stop a group that was not recorded at start")
    if pg == os.getpgid(0):
        raise RuntimeError(f"refusing to stop group {pg}: it is this process's own group")
    if p.poll() is None:
        try:
            if os.getpgid(p.pid) != pg:
                raise RuntimeError(f"refusing to stop group {pg}: the recorded child left it")
        except ProcessLookupError:
            pass
    if not _group_alive(pg):
        p.poll()
        _LIVE.pop(pg, None)
        return
    for sig, dt in ((signal.SIGTERM, wait), (signal.SIGKILL, 30)):
        try:
            os.killpg(pg, sig)
        except ProcessLookupError:
            break
        t0 = time.time()
        while time.time() - t0 < dt:
            p.poll()  # (reaps the leader: a zombie leader still counts as a member)
            if not _group_alive(pg):
                break
            time.sleep(0.1)
        if not _group_alive(pg):
            break
        if sig == signal.SIGTERM:
            log(f"KILL group {pg}")
    p.poll()
    if _group_alive(pg):
        raise RuntimeError(f"process group {pg} still alive after SIGKILL")
    _LIVE.pop(pg, None)


def _stop_all():
    for pg, p in list(_LIVE.items()):
        try:
            _stop_group(p, 30)
        except (RuntimeError, OSError) as ex:
            log(f"could not stop group {pg}: {ex}")


def _run(cmd, logp, env=None, cwd=None, timeout=1800):
    """a child in its own session (process group = its PID), output to logp; returns the exit code (None: killed).
    Whatever the child left in its group is stopped before returning"""
    with open(logp, "w") as lf:
        p = _spawn(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=cwd)
        try:
            rc = p.wait(timeout)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            _stop_group(p, 30)
        return rc


class _Signals:
    """SIGTERM / SIGHUP raise SystemExit in the main thread, so every `finally` stops its groups before the GPU lock is
    released (the children run in their own sessions: they get neither signal themselves)"""

    def __enter__(self):
        self.old = {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGTERM, signal.SIGHUP):
                self.old[s] = signal.signal(s, self._raise)
        return self

    @staticmethod
    def _raise(sig, _frame):
        raise SystemExit(128 + sig)

    def __exit__(self, *a):
        for s, h in self.old.items():
            signal.signal(s, h)


class GpuLock:
    """the shared GPU flock (one GPU job at a time across sessions). <lock dir>/.gpu.priority, when present and not
    naming qengine-convert, makes it wait (QE_IGNORE_PRIORITY=1 overrides, as qe_tests.sh). With a llama-swap URL it
    waits while llama-swap has a model loaded (mode wait) or asks it to unload (mode unload)"""

    TAG = "qengine-convert"

    def __init__(self, path, swap_url=None, swap_mode="wait", poll=15):
        self.path, self.f, self.swap, self.mode, self.poll = path, None, swap_url or None, swap_mode, poll

    def _priority_blocks(self):
        pr = os.path.join(os.path.dirname(os.path.abspath(self.path)), ".gpu.priority")
        if not os.path.exists(pr) or os.environ.get("QE_IGNORE_PRIORITY") == "1":
            return None
        try:
            txt = open(pr, errors="replace").read().strip()
        except OSError:
            return None
        return None if self.TAG in txt else (txt or "(empty)")

    def _swap_running(self):
        try:
            d = json.loads(urllib.request.urlopen(self.swap.rstrip("/") + "/running", timeout=5).read())
            return [r.get("model") if isinstance(r, dict) else r for r in d.get("running") or []]
        except (OSError, ValueError, AttributeError):
            return []

    def __enter__(self):
        if not os.path.isfile(self.path):  # (never a new lock file: a lock nobody else takes serializes nothing)
            raise RuntimeError(f"GPU lock file {self.path} missing: give --gpu-lock (the file every GPU job flocks)")
        import fcntl  # (review L10: imported here, so the module loads on Windows for the CLI's refusal)
        t0, said = time.time(), 0
        while True:
            pb = self._priority_blocks()
            if pb is None:
                self.f = open(self.path, "a")
                fcntl.flock(self.f, fcntl.LOCK_EX)
                if self._priority_blocks() is None:
                    break
                fcntl.flock(self.f, fcntl.LOCK_UN)
                self.f.close()
                continue
            if time.time() - said > 300:
                log(f"waiting: .gpu.priority says {pb!r} (QE_IGNORE_PRIORITY=1 overrides)")
                said = time.time()
            time.sleep(self.poll)
        if time.time() - t0 > 1:
            log(f"GPU lock after {time.time() - t0:.0f} s")
        if self.swap:
            said = 0
            while True:
                run = self._swap_running()
                if not run:
                    break
                if self.mode == "unload":
                    try:
                        urllib.request.urlopen(self.swap.rstrip("/") + "/unload", timeout=30).read()
                    except OSError:
                        pass
                    self.mode = "unload-sent"
                elif time.time() - said > 300:
                    log(f"waiting: llama-swap has {run} loaded")
                    said = time.time()
                time.sleep(self.poll if self.mode == "wait" else 2)
        return self

    def __exit__(self, *a):
        _stop_all()  # (no process of ours left on the GPU when the next lock holder starts)
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def _port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# ---------------------------------------------------------------- content ids (review H1)
def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class Hashes:
    """sha256 of files, cached in the work dir by (path, size, mtime_ns, inode, ctime_ns)"""

    def __init__(self, work, fresh=False):
        self.p = os.path.join(work, "file_hashes.json")
        self.c = {}
        if not fresh and os.path.isfile(self.p):
            try:
                self.c = json.load(open(self.p))
            except (OSError, ValueError):
                self.c = {}
        self.lock = threading.Lock()

    @staticmethod
    def _stat(p):
        s = os.stat(p)
        return [s.st_size, s.st_mtime_ns, s.st_ino, s.st_ctime_ns]

    def file(self, p):
        rp = os.path.realpath(p)
        st = self._stat(rp)
        with self.lock:
            got = self.c.get(rp)
        if got and got[:4] == st:
            return got[4]
        h = hashlib.sha256()
        with open(rp, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        with self.lock:
            self.c[rp] = st + [h.hexdigest()]
        return h.hexdigest()

    def dir(self, d, skip=("qengine_report.json", "qengine_report.md")):
        """content id of a directory: every file below it (relative path, size, sha256), our own reports left out"""
        files = []
        for r, ds, fs in os.walk(d):
            ds.sort()
            for fn in sorted(fs):
                if r == d and (fn in skip or fn.startswith("qengine_report.")):
                    continue
                files.append(os.path.join(r, fn))
        with ThreadPoolExecutor(16) as ex:
            shas = list(ex.map(self.file, files))
        self.save()
        return _key([[os.path.relpath(f, d), os.path.getsize(f), s] for f, s in zip(files, shas)])

    def save(self):
        with self.lock:
            tmp = self.p + ".part"
            with open(tmp, "w") as f:
                json.dump(self.c, f)
            os.replace(tmp, self.p)


def gpu_name(dev):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", str(dev)],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Cache:
    """results in the work dir under <kind>_<key[:16]>.json, the full key and its inputs stored inside; errors are
    never stored; fresh: computed again"""

    def __init__(self, work, fresh=False):
        self.work, self.fresh, self.reused = work, fresh, []

    def path(self, kind, key):
        return os.path.join(self.work, f"{kind}_{key[:16]}.json")

    def get(self, kind, key):
        p = self.path(kind, key)
        if self.fresh or not os.path.isfile(p):
            return None
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            return None
        if d.get("key") != key:
            return None
        self.reused.append(os.path.basename(p))
        return d["result"]

    def put(self, kind, key, inputs, result):
        if isinstance(result, dict) and result.get("error"):
            return result  # (review H1: a failed run is never cached)
        p = self.path(kind, key)
        _write_json(p, {"key": key, "inputs": inputs, "result": result})
        return result


def _write_json(p, obj, indent=None):
    tmp = p + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, p)


def _write_text(p, txt):
    tmp = p + ".part"
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, p)


# ---------------------------------------------------------------- cases and references
def make_cases(py, model, kl_cases, work, H, fresh=False, kl_ids=None):
    """the KL set + the chat probes (tokenized with the model's own tokenizer and template) -> cases_<key>.json / .tf;
    the key covers the KL-set file, the model's tokenizer group and template, the probes and the tokenize script"""
    tok = {fn: H.file(os.path.join(model, fn)) for fn in ("tokenizer.json", "tokenizer_config.json",
                                                         "chat_template.jinja") if os.path.isfile(os.path.join(model, fn))}
    inputs = {"kl_cases": H.file(kl_cases) if kl_cases else None, "tokenizer": tok, "probes": PROBES,
              **({"kl_ids": kl_ids} if kl_ids else {}),
              "tokenize": _sha_bytes(TOKENIZE.encode()), "v": REPORT_VERSION}
    k = _key(inputs)[:16]
    cj, ctf = os.path.join(work, f"cases_{k}.json"), os.path.join(work, f"cases_{k}.tf")
    if not fresh and os.path.isfile(cj) and os.path.isfile(ctf):
        return json.load(open(cj)), cj, ctf, k
    pj = os.path.join(work, f"probes_{k}.json")
    r = subprocess.run([py, "-I", "-c", TOKENIZE, model, json.dumps(PROBES), pj], capture_output=True, text=True)
    if r.returncode != 0:
        raise ReportFailure("tokenizing the probes failed: " + r.stderr[-600:])
    kl = load_kl_cases(kl_cases, kl_ids) if kl_cases else []
    for c in kl:
        c.setdefault("score_from", 0)
        c["set"] = "kl"
    pr = json.load(open(pj))
    for c in pr:
        c["set"] = "probe"
    cases = kl + pr
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ReportFailure(f"case ids are not unique: {sorted({i for i in ids if ids.count(i) > 1})[:4]}")
    _write_text(ctf, "".join(",".join(str(i) for i in c["token_ids"]) + "\n" for c in cases))
    _write_json(cj, cases)
    return cases, cj, ctf, k


def _tok_sha(c):
    return _sha_bytes(",".join(str(i) for i in c["token_ids"]).encode())


REF_META = "qengine_ref_meta.json"


def _ref_meta(d):
    try:
        return json.load(open(os.path.join(d, REF_META)))
    except (OSError, ValueError):
        return None


def reference(py, cases, out, src, src_id, lora=None, precision="fp32", reuse=None, logp=None, threads=None,
              fresh=False):
    """reference rows (fp16 log-softmax per case) in `out`, with a meta file (review L3): the source id and, per case,
    the sha of its token ids and where the rows came from. A row set is reused only when its token sha matches;
    rows in `reuse` (stored rows of the same source, no LoRA) are linked when their own meta matches, or, without a
    meta file, when their shape fits (noted as 'shape checked only'). The rest is computed by q35_reference.py ref"""
    os.makedirs(out, exist_ok=True)
    meta = _ref_meta(out) or {}
    if fresh or meta.get("src_id") != src_id:
        meta = {"src_id": src_id, "lora": lora, "precision": precision if lora else None, "cases": {}}
    rmeta = _ref_meta(reuse) if reuse else None
    todo = []
    for c in cases:
        p = os.path.join(out, c["id"] + ".npy")
        ts = _tok_sha(c)
        m = meta["cases"].get(c["id"])
        if m and m.get("tokens_sha") == ts and os.path.isfile(p):
            continue
        if os.path.lexists(p):
            os.remove(p)
        q = os.path.join(reuse, c["id"] + ".npy") if reuse else None
        if q and not lora and os.path.isfile(q):
            if rmeta:
                ok = rmeta.get("src_id") == src_id and (rmeta.get("cases") or {}).get(c["id"], {}).get("tokens_sha") == ts
                how = "reused from --ref-base (meta checked)"
            else:
                try:
                    shp = np.load(q, mmap_mode="r").shape
                    ok = len(shp) == 2 and shp[0] == len(c["token_ids"])
                except (OSError, ValueError):
                    ok = False
                how = "reused from --ref-base (no meta file there: shape checked only)"
            if ok:
                os.symlink(os.path.abspath(q), p)
                meta["cases"][c["id"]] = {"tokens_sha": ts, "rows": how}
                continue
        todo.append(c)
    t = 0.0
    if todo:
        cj = os.path.join(out, "todo_cases.json")
        _write_json(cj, todo)
        cmd = [py, "-I", os.path.join(TOOLS, "q35_reference.py"), "ref", "--cases", cj, "--out", out, "--src", src]
        if lora:
            cmd += ["--lora", lora, "--lora-precision", precision]
        if threads:
            cmd += ["--threads", str(threads)]
        t0 = time.time()
        log(f"reference: {len(todo)} cases ({sum(len(c['token_ids']) for c in todo)} tokens) of {src}"
            + (f" + LoRA {lora} ({precision})" if lora else "") + " on the CPU")
        rc = _run(cmd, logp or os.path.join(out, "ref.log"), timeout=8 * 3600)
        if rc != 0:
            _write_json(os.path.join(out, REF_META), meta)
            raise ReportFailure(f"tools/q35_reference.py ref failed (exit {rc}): see {logp}")
        for c in todo:
            meta["cases"][c["id"]] = {"tokens_sha": _tok_sha(c), "rows": "computed"}
        t = time.time() - t0
    _write_json(os.path.join(out, REF_META), meta)
    return t, {c["id"]: meta["cases"][c["id"]]["rows"] for c in cases}


def _lsm(x):
    m = x.max(1, keepdims=True)
    return x - (np.log(np.exp(x - m).sum(1, keepdims=True)) + m)


def kl_score(cases, ref_dir, tf, chunk=64):
    """KL(ref || engine), top-1 agreement and NLL per case, rows from each case's score_from to its end, read in
    chunks of `chunk` rows (review M6: no whole-case full-vocabulary copy). Engine rows: fp32 log-softmax, case after
    case (FLASH_TF_ROW0=1); reference rows: fp16 log-softmax, renormalised. Raises ReportFailure when the engine file
    does not hold exactly the cases' rows; non-finite values are returned as they are (the caller fails on them)"""
    if not os.path.isfile(tf) or os.path.getsize(tf) == 0:
        raise ReportFailure(f"engine rows {tf}: missing or empty")
    f = np.memmap(tf, dtype=np.float32, mode="r")
    V = None
    out, off = {}, 0
    for c in cases:
        ids = c["token_ids"]
        T, s0 = len(ids), int(c.get("score_from", 0))
        r16 = np.load(os.path.join(ref_dir, c["id"] + ".npy"), mmap_mode="r")
        if V is None:
            V = r16.shape[1]
            need = sum(len(x["token_ids"]) for x in cases) * V
            if f.size != need:
                raise ReportFailure(f"engine rows {tf}: {f.size} values, the {len(cases)} cases need {need} "
                                    f"({sum(len(x['token_ids']) for x in cases)} rows of {V})")
        if r16.shape != (T, V):
            raise ReportFailure(f"reference rows of {c['id']}: shape {r16.shape}, the case needs ({T}, {V})")
        if not 0 <= s0 < T:
            raise ReportFailure(f"case {c['id']}: score_from {s0} outside its {T} rows")
        kl_s = top_s = 0.0
        nll_r = nll_e = 0.0
        n_nll = 0
        bad = 0
        first = None
        for r0 in range(s0, T, chunk):
            r1 = min(T, r0 + chunk)
            e = np.asarray(f[off + r0 * V:off + r1 * V], dtype=np.float64).reshape(r1 - r0, V)
            r = _lsm(np.asarray(r16[r0:r1], dtype=np.float64))
            bad += int((~np.isfinite(e)).any(1).sum())
            k = (np.exp(r) * (r - e)).sum(1)
            t1 = r.argmax(1) == e.argmax(1)
            if first is None:
                first = (float(k[0]), float(t1[0]))
            kl_s += float(k.sum())
            top_s += float(t1.sum())
            rows = np.arange(r0, min(r1, T - 1))
            if len(rows):
                nxt = np.asarray([ids[t + 1] for t in rows])
                nll_r -= float(r[rows - r0, nxt].sum())
                nll_e -= float(e[rows - r0, nxt].sum())
                n_nll += len(rows)
            del e, r
        n = T - s0
        out[c["id"]] = {"tokens": T, "rows": n, "kl": kl_s / n, "top1": top_s / n,
                        "nll_ref": nll_r / n_nll if n_nll else None, "nll_engine": nll_e / n_nll if n_nll else None,
                        "kl_first": first[0], "top1_first": first[1], "nonfinite_engine_rows": bad}
        off += T * V
    return out


def kl_refs(cases, ref_p, ref_q, chunk=64):
    """KL(P || Q) and top-1 agreement between two reference row sets per case (the edit's own size, the merge
    rounding loss), on the same rows as kl_score"""
    out = {}
    for c in cases:
        a = np.load(os.path.join(ref_p, c["id"] + ".npy"), mmap_mode="r")
        b = np.load(os.path.join(ref_q, c["id"] + ".npy"), mmap_mode="r")
        if a.shape != b.shape:
            raise ReportFailure(f"reference rows of {c['id']}: {a.shape} vs {b.shape}")
        s0 = int(c.get("score_from", 0))
        ks, t1 = [], []
        for r0 in range(s0, a.shape[0], chunk):
            x = _lsm(np.asarray(a[r0:r0 + chunk], dtype=np.float64))
            y = _lsm(np.asarray(b[r0:r0 + chunk], dtype=np.float64))
            ks.append((np.exp(x) * (x - y)).sum(1))
            t1.append(x.argmax(1) == y.argmax(1))
        k, t = np.concatenate(ks), np.concatenate(t1)
        out[c["id"]] = {"tokens": int(a.shape[0]), "rows": int(len(k)), "kl": float(k.mean()), "top1": float(t.mean()),
                        "kl_first": float(k[0]), "top1_first": float(t[0])}
    return out


def check_rows(rows, ids, what):
    """(review H2) every case scored, every value finite, no clearly negative KL: the problems, as text"""
    probs = []
    miss = [i for i in ids if i not in rows]
    if miss:
        probs.append(f"{what}: {len(miss)} of {len(ids)} cases not scored ({', '.join(miss[:4])})")
    for i in ids:
        x = rows.get(i)
        if not x:
            continue
        nf = [k for k in ("kl", "top1", "nll_ref", "nll_engine", "kl_first") if k in x and x[k] is not None
              and not math.isfinite(x[k])]
        if nf or x.get("nonfinite_engine_rows"):
            probs.append(f"{what}: case {i}: non-finite {', '.join(nf) or 'values'}"
                         + (f" ({x['nonfinite_engine_rows']} engine rows with NaN / Inf)"
                            if x.get("nonfinite_engine_rows") else ""))
        elif x["kl"] < -1e-4:
            probs.append(f"{what}: case {i}: negative KL {x['kl']:.3g} (rows not normalised)")
    return probs


def macro(rows, ids):
    """case mean over `ids`; `cases` of `expected` scored (a partial mean is marked complete False)"""
    r = [rows[i] for i in ids if i in rows]
    if not r:
        return None
    m = {"cases": len(r), "expected": len(ids), "complete": len(r) == len(ids),
         "tokens": sum(x["tokens"] for x in r), "rows": sum(x.get("rows", x["tokens"]) for x in r),
         "kl": float(np.mean([x["kl"] for x in r])), "top1": float(np.mean([x["top1"] for x in r]))}
    if all("kl_first" in x for x in r):
        m["kl_first"] = float(np.mean([x["kl_first"] for x in r]))
        m["top1_first"] = float(np.mean([x["top1_first"] for x in r]))
    return m


def survived(conv, off, floor, edit):
    """(review M3) the share of the edit the conversion carried: (b - a) / (b - f) with a = KL(src || converted),
    b = KL(src || official), f = KL(base || official) (the official's own floor), next to the raw ratio a / b.
    edit = KL(src || base) between the references (None: no edit)"""
    a, b, f = conv["kl"], off["kl"], (floor or {}).get("kl")
    out = {"kl_converted": a, "kl_official": b, "kl_official_floor": f, "ratio": a / b if b > 0 else None,
           "top1_converted": conv["top1"], "top1_official": off["top1"], "edit_kl": edit}
    if edit is None:
        out["status"] = "no edit"
        out["note"] = "no edit (the source is the base BF16: self-test): the ratio should be about 1"
        out["level"] = "ok" if out["ratio"] is not None and abs(out["ratio"] - 1) <= 0.05 else "warn"
        return out
    if f is None:
        out.update(status="not measurable", level="warn", note="no floor KL(base || official)")
        return out
    den = b - f
    noise = max(NOISE_FLOOR_SHARE * f, NOISE_MIN)
    out["edit_missing_in_official"] = den
    out["noise"] = noise
    if den < noise:
        out.update(status="not measurable", level="ok",
                   note=f"edit below the quantisation noise: KL(src || official) - KL(base || official) = {den:.4g} < "
                        f"{noise:.4g}: not measurable")
        return out
    s = (b - a) / den
    out["share"] = s
    out["status"] = "measured"
    if not -0.5 <= s <= 1.5:
        out.update(level="warn", note=f"share {s:.3f} outside [-0.5, 1.5]: check the references")
    elif s < SHARE_FAIL:
        out.update(level="failed", note=f"share {s:.3f} < {SHARE_FAIL}: most of the edit was lost")
    elif s < SHARE_OK:
        out.update(level="warn", note=f"share {s:.3f} < {SHARE_OK}: part of the edit was lost")
    else:
        out.update(level="ok", note=f"share {s:.3f}")
    return out


# ---------------------------------------------------------------- engine runs
ENGINE_ENV = {"FLASH_DETERMINISTIC": "1", "FLASH_LOOKUP": "0", "OMP_NUM_THREADS": "16"}


def _engine_env(dev, extra=None):
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(dict(ENGINE_ENV, CUDA_VISIBLE_DEVICES=str(dev)))
    env.update(extra or {})
    return env


def tf_ctx(cases):
    """(review N3) the context the teacher-forced run needs: the longest case + 64, rounded up to 1,024 (min 4,096)"""
    n = max(len(c["token_ids"]) for c in cases)
    if n + 64 > MAX_CTX:
        raise ReportFailure(f"a case has {n} tokens: more than the {MAX_CTX} context the engine runs")
    return max(4096, -(-(n + 64) // 1024) * 1024)


def engine_tf(build, model, dev, work, tag, prompt, cases_tf, ctx):
    """teacher-forced rows of every case (FLASH_TF, every row) -> the f32 file"""
    tf = os.path.join(work, f"{tag}.f32")
    logp = os.path.join(work, f"{tag}_tf.log")
    env = _engine_env(dev, {"FLASH_TF": cases_tf, "FLASH_TF_OUT": tf, "FLASH_TF_ROW0": "1", "FLASH_TF_N": "100000"})
    rc = _run([os.path.join(build, "build", "flash_run_q35"), "--model", model, "--ctx", str(ctx), "--ids",
               "@" + prompt, "--gen", "1", "--k", "2", "--dev", "0"], logp, env=env, timeout=1800)
    txt = open(logp, errors="replace").read()
    if rc != 0 or BAD.search(txt):
        raise ReportFailure(f"teacher-forced run of {model} failed (exit {rc}"
                            + (f", log: {BAD.search(txt).group(0)}" if BAD.search(txt) else "") + f"): {logp}")
    return tf


SPEED_ARGS = {"ctx": 32768, "gen": 512, "k": 2}


def engine_speed(build, model, dev, work, tag, prompt, extra=None):
    """c=1 decode of one prompt: tokens per step of the drafters, tok/s, md5 of the generated ids"""
    logp = os.path.join(work, f"{tag}.log")
    rc = _run([os.path.join(build, "build", "flash_run_q35"), "--model", model, "--ctx", str(SPEED_ARGS["ctx"]),
               "--dev", "0", "--ids", "@" + prompt, "--gen", str(SPEED_ARGS["gen"]), "--k", str(SPEED_ARGS["k"])],
              logp, env=_engine_env(dev, extra), timeout=900)
    txt = open(logp, errors="replace").read()
    out = {"rc": rc, "log": os.path.basename(logp)}
    if rc != 0 or BAD.search(txt):
        out["error"] = (BAD.search(txt).group(0) if BAD.search(txt) else f"exit {rc}")
        return out
    m = RE_MTP.search(txt)
    if m:
        out.update({"steps": int(m.group(1)), "tokens_per_step": float(m.group(2)), "tok_s": float(m.group(3))})
    else:
        out["error"] = "no MTP counter line in the engine log"
    d = RE_DFL.search(txt)
    if d:
        out.update({"dflash2_steps": int(d.group(1)), "mtp_steps": int(d.group(2)),
                    "dflash2_tokens_per_step": float(d.group(3)), "mtp_tokens_per_step": float(d.group(4))})
    gl = [ln for ln in txt.splitlines() if ln.startswith("generated")]
    out["md5"] = hashlib.md5(("\n".join(gl) + "\n").encode()).hexdigest()[:8] if gl else None
    out["drafter"] = "DFlash2" if d else "MTP"
    return out


def server_check(build, model, dev, work, tag, port=8181, timeout=600):
    """real server start (server/run.sh), /health, the '391' request, the ready line, stop by process group; any
    exception of the request is recorded as the error (review M2)"""
    logp = os.path.join(work, f"{tag}_server.log")
    out = {"log": os.path.basename(logp), "port": port}
    if _port_busy(port):
        out["error"] = f"port {port} busy before the start (give --port)"
        return out
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["QE_DEVICES"] = str(dev)
    t0 = time.time()
    with open(logp, "w") as lf:
        p = _spawn([os.path.join(build, "server", "run.sh"), str(port), "--host", "127.0.0.1", "--model", model],
                   cwd=build, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            ok = False
            while time.time() - t0 < timeout and p.poll() is None:
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                        ok = True
                        break
                except OSError:
                    pass
                time.sleep(HEALTH_POLL)
            out["health_s"] = round(time.time() - t0, 1)
            if not ok:
                out["error"] = "no /health" if p.poll() is None else f"server exited ({p.returncode})"
            else:
                req = json.dumps({"messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}],
                                  "max_tokens": 24, "temperature": 0,
                                  "chat_template_kwargs": {"enable_thinking": False}}).encode()
                try:
                    r = urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions", data=req,
                        headers={"Content-Type": "application/json"}), timeout=300)
                    d = json.loads(r.read())
                    out["reply"] = (d["choices"][0]["message"].get("content") or "").strip()[:80]
                    out["391"] = bool(RE_391.search(out["reply"]))
                except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as ex:
                    out["error"] = f"request failed: {type(ex).__name__}: {ex}"[:300]
        finally:
            _stop_group(p)
    txt = open(logp, errors="replace").read()
    rl = [ln for ln in txt.splitlines() if "[server] ready:" in ln]
    out["ready_line"] = rl[0].strip()[:300] if rl else None
    dl = [ln for ln in txt.splitlines() if "DFlash2 drafter" in ln]
    out["drafter_line"] = dl[0].strip()[:240] if dl else None
    t1 = time.time()
    while _port_busy(port) and time.time() - t1 < 10:
        time.sleep(0.5)
    out["port_free_after"] = not _port_busy(port)
    return out


def drafter_recommendation(c):
    """(review L1) by decode speed: the default run (DFlash2 when the model has one) vs the MTP-only run, code prompt"""
    d, m = c.get("code") or {}, c.get("code_mtp_only") or {}
    if d.get("error"):
        return f"none: the default-drafter run failed ({d['error']})"
    if d.get("drafter") != "DFlash2":
        return "mtp (no DFlash2 drafter)" if d.get("tok_s") else "none: no counters in the engine log"
    if m.get("error") or not m.get("tok_s"):
        return "dflash2 (the MTP-only run failed: not compared)"
    if not d.get("tok_s"):
        return "none: no decode speed in the default run's log"
    return "dflash2" if d["tok_s"] >= m["tok_s"] else "mtp"


# ---------------------------------------------------------------- the report
def _conv_base_id(model):
    try:
        r = json.load(open(os.path.join(model, "qengine_convert.json")))
    except (OSError, ValueError):
        return None, None
    b = r.get("base") if isinstance(r.get("base"), dict) else None
    bb = (r.get("borrowed") or {}).get("base") if isinstance(r.get("borrowed"), dict) else None
    bid = (bb or {}).get("id") or (b or {}).get("id") or (r.get("base") if isinstance(r.get("base"), str) else None)
    return r.get("checkpoint_id"), bid


def check_official(model, official):
    """(review L5) the official checkpoint must be the conversion's base: (refusal or None, note or None)"""
    _, bid = _conv_base_id(model)
    try:
        oid = json.load(open(os.path.join(official, "config.json"))).get("qengine_checkpoint")
    except (OSError, ValueError):
        oid = None
    if bid and oid and bid != oid:
        return (f"--official {official} is {oid!r}, the conversion's base is {bid!r}: the comparison would mix format "
                "differences into the survived share; give the base the model was converted against"), None
    if bid and not oid:  # (official checkpoints without qengine_checkpoint: their manifests use the directory name)
        dn = os.path.basename(os.path.normpath(official))
        if dn not in (bid, bid.split("/")[-1].split("@")[0]):  # (a published manifest names the HF repo)
            return None, (f"--official {dn} has no qengine_checkpoint id and its directory name is not the conversion's "
                          f"base {bid!r}: check that it is the same checkpoint")
        return None, None
    if not bid:
        return None, "the official checkpoint could not be matched to the conversion's base (no record of the base)"
    return None, None


def calibration_overlap(model, kl_cases):
    """(review M4 of R5) a quality-mode conversion: did its calibration set exclude this KL case file and the chat
    probes? -> part status "ok: ..." / "warn: ...", None for a conversion without calibration"""
    try:
        r = json.load(open(os.path.join(model, "qengine_convert.json")))
    except (OSError, ValueError):
        return None
    cal = (r.get("quality") or {}).get("calibration") if isinstance(r.get("quality"), dict) else None
    if not cal:
        return None
    from .calib import overlap_note, sha_file
    crec = {"exclude": cal.get("exclude")} if cal.get("set") else None
    note = overlap_note(crec, sha_file(kl_cases) if kl_cases else None)
    return ("warn: " + note) if note else ("ok: the calibration set excluded the chat probes"
                                           + (" and this KL case file" if kl_cases else ""))


def _move_old_report(model, work):
    """(review M2) a previous report must not look current: moved into the work dir before anything runs"""
    moved = []
    for ext in ("json", "md"):
        p = os.path.join(model, f"qengine_report.{ext}")
        if os.path.isfile(p):
            d = os.path.join(work, "previous_reports")
            os.makedirs(d, exist_ok=True)
            q = os.path.join(d, time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(p))) + f".{ext}")
            os.replace(p, q)
            moved.append(q)
    return moved


def _status(rec, part, st):
    rec["parts"][part] = st


def run(model, build, work, official=None, src=None, lora=None, base_src=None, kl_cases=None, ref_base=None,
        py=None, dev=0, lock=None, prompts=None, quick=False, keep_tf=False, name=None, fresh=False, port=8181,
        merge_loss=False, swap_url=None, swap_mode="wait", ref_threads=None, kl_ids=None):
    """the report; returns the record (rec['verdict'] PASS / WARN / FAIL). Always writes qengine_report.{json,md}"""
    model, work = os.path.abspath(model), os.path.abspath(work)
    py = py or os.path.join(ROOT, ".venv-ref", "bin", "python")
    lock = lock or os.path.join(ROOT, ".gpu.lock")
    rec = {"tool": "qengine-convert report (tools/qformats/report.py)", "report_version": REPORT_VERSION,
           "model": os.path.basename(model), "build": os.path.basename(os.path.realpath(build)), "device": dev,
           "official": os.path.basename(os.path.normpath(official)) if official else None,
           "time": time.strftime("%Y-%m-%d %H:%M"), "parts": {}, "notes": [], "fresh": bool(fresh)}
    if official:  # (review L5) refused before anything is moved or written
        refusal, note = check_official(model, os.path.abspath(official))
        if refusal:
            raise Refusal(refusal)
        if note:
            rec["notes"].append(note)
    if kl_ids and not kl_cases:  # (review L5 of R6)
        raise Refusal("--kl-ids selects cases of --kl-cases FILE: give the file")
    os.makedirs(work, exist_ok=True)  # (review L12 of R6: nothing written before the refusals)
    prompts = speed_prompts(work, prompts)
    rec["previous_report_moved_to"] = _move_old_report(model, work)
    rec["convert_record"] = _conv_base_id(model)[0]
    ov = calibration_overlap(model, kl_cases)
    if ov:
        _status(rec, "calibration_overlap", {"status": ov})
    try:
        with _Signals():
            _run_parts(rec, model, build, work, official, src, lora, base_src, kl_cases, ref_base, py, dev, lock,
                       prompts, quick, keep_tf, name, fresh, port, merge_loss, swap_url, swap_mode, ref_threads,
                       kl_ids)
    except BaseException as ex:  # (KeyboardInterrupt, SystemExit from a signal, a bug): recorded, then raised
        rec["interrupted"] = f"{type(ex).__name__}: {ex}"[:300]
        raise
    finally:
        _stop_all()
        finish(rec, model)
    return rec


def finish(rec, model):
    """the verdict and the atomic write of both files"""
    lv = [v.split(":", 1)[0] for v in (p.get("status", "") for p in rec["parts"].values())]
    rec["verdict"] = "FAIL" if ("failed" in lv or rec.get("interrupted")) else "WARN" if "warn" in lv else "PASS"
    rec["exit_code"] = 1 if rec["verdict"] == "FAIL" else 0
    _write_json(os.path.join(model, "qengine_report.json"), rec, indent=1)
    _write_text(os.path.join(model, "qengine_report.md"), markdown(rec))


def _run_parts(rec, model, build, work, official, src, lora, base_src, kl_cases, ref_base, py, dev, lock, prompts,
               quick, keep_tf, name, fresh, port, merge_loss, swap_url, swap_mode, ref_threads, kl_ids=None):
    H = Hashes(work, fresh)
    C = Cache(work, fresh)
    rec["reused"] = C.reused
    name = name or os.path.basename(os.path.normpath(model))
    official = os.path.abspath(official) if official else None
    log("content ids (sha256 of the model files; cached by size / mtime / inode in the work dir)")
    models = {"converted": (name, model, H.dir(model))}
    if official:
        models["official"] = ("official", official, H.dir(official))
    eng = os.path.join(build, "build", "flash_run_q35")
    engine_id = {"flash_run_q35": H.file(eng) if os.path.isfile(eng) else None, "gpu": gpu_name(dev),
                 "env": ENGINE_ENV}
    rec["engine"] = engine_id
    rec["ids"] = {t: v[2][:16] for t, v in models.items()}
    code, narr = os.path.join(prompts, "code_en.txt"), os.path.join(prompts, "narr_en.txt")
    lk = lambda: GpuLock(lock, swap_url, swap_mode)  # noqa: E731
    # ------------------------------------------------ quality (KL) part
    if quick:
        _status(rec, "quality", {"status": "skipped: --quick (no CPU reference, no KL)"})
        _status(rec, "fine_tune_survived", {"status": "skipped: --quick"})
    else:
        try:
            _quality(rec, C, H, models, build, work, official, src, lora, base_src, kl_cases, ref_base, py, dev, lk,
                     code, keep_tf, fresh, merge_loss, ref_threads, kl_ids)
        except Exception as ex:  # noqa: BLE001  (review M2: a failed part is recorded, the others still run)
            msg = str(ex) if isinstance(ex, ReportFailure) else f"{type(ex).__name__}: {ex}"
            _status(rec, "quality", {"status": f"failed: {msg}"[:600]})
            rec["parts"].setdefault("fine_tune_survived", {"status": "skipped: the KL part failed"})
    # ------------------------------------------------ server
    try:
        with lk():
            log(f"server start: {model}")
            sv = server_check(build, model, dev, work, name, port=port)
    except Exception as ex:  # noqa: BLE001
        sv = {"error": f"{type(ex).__name__}: {ex}"[:300]}
    rec["server"] = sv
    if sv.get("error"):
        _status(rec, "server", {"status": f"failed: {sv['error']}"})
    elif not sv.get("391"):
        _status(rec, "server", {"status": f"failed: no '391' in the reply {sv.get('reply')!r}"})
    elif not sv.get("port_free_after"):
        _status(rec, "server", {"status": f"failed: port {port} still busy after the stop"})
    else:
        _status(rec, "server", {"status": "ok"})
    # ------------------------------------------------ drafters, speed
    sp, errs = {}, []
    for tag, (fname, m, mid) in models.items():
        sp[tag] = {}
        for run_, prompt, extra in (("code", code, None), ("narrative", narr, None),
                                    ("code_mtp_only", code, {"FLASH_DFLASH": "0"})):
            inputs = {"model": mid, "engine": engine_id, "prompt": H.file(prompt) if os.path.isfile(prompt) else prompt,
                      "args": SPEED_ARGS, "extra": extra, "v": REPORT_VERSION}
            key = _key(inputs)
            got = C.get("speed", key)
            if got is None:
                try:
                    with lk():
                        log(f"engine c=1: {tag} {run_}")
                        got = engine_speed(build, m, dev, work, f"{fname}_{run_}", prompt, extra)
                except Exception as ex:  # noqa: BLE001
                    got = {"error": f"{type(ex).__name__}: {ex}"[:300]}
                C.put("speed", key, inputs, got)
            sp[tag][run_] = got
            if got.get("error"):
                errs.append(f"{tag} {run_}: {got['error']}")
    rec["drafter_and_speed"] = {"what": "flash_run_q35 c=1, 512 tokens, k 2, deterministic, one card; default drafter "
                                        "(DFlash2 when dflash2/ is present) and MTP only (FLASH_DFLASH=0)", "runs": sp}
    if "official" in sp:
        dd = {}
        for run_ in sp["converted"]:
            a, b = sp["converted"][run_], sp["official"][run_]
            if a.get("tok_s") and b.get("tok_s"):
                dd[run_] = {"tok_s_ratio": round(a["tok_s"] / b["tok_s"], 4),
                            "tokens_per_step": [a.get("tokens_per_step"), b.get("tokens_per_step")]}
        rec["drafter_and_speed"]["converted_vs_official"] = dd
    _status(rec, "speed", {"status": ("failed: " + "; ".join(errs))[:600] if errs else "ok"})
    rec["drafter_recommendation"] = drafter_recommendation(sp["converted"])
    _status(rec, "drafter", {"status": ("ok" if not rec["drafter_recommendation"].startswith("none")
                                        else "failed: " + rec["drafter_recommendation"])})


def _quality(rec, C, H, models, build, work, official, src, lora, base_src, kl_cases, ref_base, py, dev, lk, code,
             keep_tf, fresh, merge_loss, ref_threads, kl_ids=None):
    if not src:
        raise ReportFailure("--src missing (the KL part needs the source BF16)")
    if not os.path.isfile(py):
        raise ReportFailure(f"reference python {py} missing: give --ref-python (torch + transformers with qwen4_exp)")
    src = os.path.abspath(src)
    base_src = os.path.abspath(base_src or src)
    lora = os.path.abspath(lora) if lora else None
    model = models["converted"][1]
    log("content ids of the sources")
    src_id = H.dir(src)
    base_id = src_id if base_src == src else H.dir(base_src)
    ad = None
    if lora:
        ad = {"weights": H.file(os.path.join(lora, "adapter_model.safetensors")),
              "config": H.file(os.path.join(lora, "adapter_config.json"))}
    code_id = {f: H.file(os.path.join(TOOLS, f)) for f in ("q35_reference.py",
                                                           os.path.join("qformats", "srcview.py"),
                                                           os.path.join("qformats", "lora.py"),
                                                           os.path.join("qformats", "st.py"))
               if os.path.isfile(os.path.join(TOOLS, f))}
    cases, cj, ctf, cases_key = make_cases(py, model, kl_cases, work, H, fresh, kl_ids)
    kl_ids = [c["id"] for c in cases if c.get("set") == "kl"]
    probe_ids = [c["id"] for c in cases if c.get("set") == "probe"]
    ctx = tf_ctx(cases)

    def ref_dir(sid, ad_, prec):
        k = _key({"src": sid, "adapter": ad_, "precision": prec if ad_ else None, "code": code_id})
        return os.path.join(work, f"ref_{k[:16]}"), k

    rb, rb_key = ref_dir(base_id, None, None)
    t_ref, prov = reference(py, cases, rb, base_src, base_id, None, reuse=ref_base, logp=rb + ".log",
                            threads=ref_threads, fresh=fresh)
    refs = {"base": (rb, rb_key)}
    ref_src = rb
    if lora or base_src != src:
        ref_src, rs_key = ref_dir(src_id, ad, "fp32")
        t, _ = reference(py, cases, ref_src, src, src_id, lora, "fp32", logp=ref_src + ".log", threads=ref_threads,
                         fresh=fresh)
        t_ref += t
        refs["source"] = (ref_src, rs_key)
    if lora and merge_loss:
        rbf, rbf_key = ref_dir(src_id, ad, "bf16")
        t, _ = reference(py, cases, rbf, src, src_id, lora, "bf16", logp=rbf + ".log", threads=ref_threads,
                         fresh=fresh)
        t_ref += t
        refs["source_bf16_merged"] = (rbf, rbf_key)
    rec["reference"] = {"what": "CPU fp32 forward of the source BF16" + (
        " + the LoRA applied in fp32 (W + scale B A, no bf16 rounding of the merged weight)" if lora else "")
        + " (tools/q35_reference.py ref)", "source": os.path.basename(src), "lora": os.path.basename(lora) if lora else None,
        "cases_kl_set": len(kl_ids), "cases_probes": len(probe_ids), "tokens": sum(len(c["token_ids"]) for c in cases),
        "probe_rows": "reply rows only (from the row that predicts the first reply token)",
        "seconds_cpu_this_report": round(t_ref, 1), "base_rows": sorted(set(prov.values())),
        "cases_file": os.path.basename(cj)}
    kl, problems = {}, []
    for tag, (fname, m, mid) in models.items():
        tf_inputs = {"model": mid, "cases": cases_key, "engine": rec["engine"], "ctx": ctx, "v": REPORT_VERSION}
        keys = {r: _key({"tf": tf_inputs, "ref": rk, "scorer": REPORT_VERSION}) for r, (_, rk) in refs.items()}
        got = {r: C.get("kl", k) for r, k in keys.items()}
        if any(v is None for v in got.values()):
            with lk():
                log(f"engine teacher-forced rows: {tag} ({m})")
                tf = engine_tf(build, m, dev, work, fname, code, ctf, ctx)
            try:
                for r, (rd, _) in refs.items():
                    if got[r] is None:
                        rows = kl_score(cases, rd, tf)
                        bad = check_rows(rows, [c["id"] for c in cases], f"{tag} vs {r}")
                        got[r] = rows
                        if not bad:  # (only complete, finite results are cached)
                            C.put("kl", keys[r], {"tf": tf_inputs, "ref": refs[r][1]}, rows)
            finally:
                if not keep_tf and os.path.exists(tf):
                    os.remove(tf)
        for r in refs:
            problems += check_rows(got[r], [c["id"] for c in cases], f"{tag} vs {r} reference")
        kl[tag] = got
    q = {"kl_vs_source": {}, "kl_vs_base_bf16": {}, "problems": problems}
    sref = "source" if "source" in refs else "base"
    for tag in models:
        q["kl_vs_source"][tag] = {"kl_set": macro(kl[tag][sref], kl_ids), "probes": macro(kl[tag][sref], probe_ids),
                                  "per_case": kl[tag][sref]}
        q["kl_vs_base_bf16"][tag] = {"kl_set": macro(kl[tag]["base"], kl_ids),
                                     "probes": macro(kl[tag]["base"], probe_ids)}
    if sref == "source":
        e = kl_refs(cases, ref_src, rb)
        q["edit_size"] = {"what": "KL(source BF16 (+ LoRA) || base BF16): the change the conversion must keep",
                          "kl_set": macro(e, kl_ids), "probes": macro(e, probe_ids), "per_case": e}
    else:
        q["edit_size"] = {"what": "no edit: the source is the base BF16 (self-test)", "kl_set": None, "probes": None}
    if "source_bf16_merged" in refs:
        ml = kl_refs(cases, ref_src, refs["source_bf16_merged"][0])
        q["merge_rounding_loss"] = {"what": "KL(BF16 + LoRA in fp32 || BF16 with the LoRA merged and rounded to bf16 "
                                            "once): what the converter's bf16 merge itself costs",
                                    "kl_set": macro(ml, kl_ids), "probes": macro(ml, probe_ids)}
        q["kl_vs_source_bf16_merged"] = {tag: {"kl_set": macro(kl[tag]["source_bf16_merged"], kl_ids),
                                               "probes": macro(kl[tag]["source_bf16_merged"], probe_ids)}
                                         for tag in models}
    rec["quality"] = q
    levels = []
    if problems:
        _status(rec, "quality", {"status": ("failed: " + "; ".join(problems[:6]))[:900]})
    else:
        st = "ok"
        a = q["kl_vs_source"]["converted"]["kl_set"]
        fl = q["kl_vs_base_bf16"].get("official", {}).get("kl_set") if official else None
        if a and fl and a["kl"] > 2 * fl["kl"] + 0.02:
            st = (f"warn: KL to the source {a['kl']:.4f} is far above the official checkpoint's own floor "
                  f"{fl['kl']:.4f}")
        _status(rec, "quality", {"status": st})
    if not official:
        _status(rec, "fine_tune_survived", {"status": "skipped: no --official checkpoint to compare with"})
        return
    if problems:
        _status(rec, "fine_tune_survived", {"status": "skipped: the KL part failed"})
        return
    sv = {}
    for part in ("kl_set", "probes"):
        a, b = q["kl_vs_source"]["converted"][part], q["kl_vs_source"]["official"][part]
        f = q["kl_vs_base_bf16"]["official"][part]
        ed = (q["edit_size"].get(part) or {}).get("kl") if q["edit_size"].get(part) else None
        if a and b:
            sv[part] = survived(a, b, f, ed)
            levels.append(sv[part]["level"])
    q["fine_tune_survived"] = dict(sv, what="share of the edit carried = (KL(src || official) - KL(src || converted)) / "
                                            "(KL(src || official) - KL(base || official)); raw ratio = KL(src || "
                                            "converted) / KL(src || official) (about 1 with no edit)")
    worst = "failed" if "failed" in levels else "warn" if "warn" in levels else "ok"
    notes = "; ".join(f"{p.replace('_', ' ')}: {sv[p]['note']}" for p in sv if sv[p].get("note"))
    _status(rec, "fine_tune_survived", {"status": worst if worst == "ok" else f"{worst}: {notes}"[:600],
                                        "detail": notes})


def _f(x, n=4):
    return "-" if x is None else f"{x:.{n}f}"


def markdown(rec):
    v = rec.get("verdict", "FAIL")
    L = [f"# Quality report: {rec['model']}", "",
         f"**Verdict: {v}**" + (f" (interrupted: {rec['interrupted']})" if rec.get("interrupted") else ""), ""]
    for part, st in rec["parts"].items():
        L.append(f"- {part.replace('_', ' ')}: {st.get('status')}")
    L += ["", f"Generated by {rec['tool']} on {rec['time']}, engine build {rec['build']}, GPU {rec['device']} "
              f"({(rec.get('engine') or {}).get('gpu', '?')}); checkpoint `{rec.get('convert_record')}`; official "
              f"checkpoint for comparison: {rec.get('official') or 'none'}.", ""]
    if rec.get("reused"):
        L += ["Reused from the work dir (same content keys): " + ", ".join(f"`{r}`" for r in rec["reused"]) + ".", ""]
    for n in rec.get("notes") or []:
        L += [f"Note: {n}", ""]
    q = rec.get("quality")
    L += ["## KL against the source", ""]
    if not q:
        L += [f"{rec['parts'].get('quality', {}).get('status', 'skipped')}.", ""]
    else:
        r = rec["reference"]
        L += [f"Reference: {r['what']}, {r['cases_kl_set']} KL-set cases (every row) + {r['cases_probes']} chat probes "
              f"({r['probe_rows']}), {r['tokens']} tokens. Engine: teacher-forced rows (FLASH_TF, every row). Base "
              f"rows: {', '.join(r.get('base_rows') or [])}.", "",
              "| model | KL-set KL vs source (cases) | KL-set top-1 | probes KL vs source (cases) | probes top-1 | "
              "probes first reply token KL | KL-set KL vs base BF16 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for tag, x in q["kl_vs_source"].items():
            a, b, c = x["kl_set"] or {}, x["probes"] or {}, (q["kl_vs_base_bf16"][tag]["kl_set"] or {})
            L.append(f"| {tag} | {_f(a.get('kl'))} ({a.get('cases', 0)} of {a.get('expected', 0)}) | "
                     f"{_f(a.get('top1'), 3)} | {_f(b.get('kl'))} ({b.get('cases', 0)} of {b.get('expected', 0)}) | "
                     f"{_f(b.get('top1'), 3)} | {_f(b.get('kl_first'))} | {_f(c.get('kl'))} |")
        e = q["edit_size"]
        L += ["", f"Edit size (KL source || base BF16, both CPU references): KL set "
                  f"{_f((e.get('kl_set') or {}).get('kl'), 5)}, probes {_f((e.get('probes') or {}).get('kl'), 5)} "
                  f"({e['what']}).", ""]
        ml = q.get("merge_rounding_loss")
        if ml:
            L += [f"Merge rounding loss ({ml['what']}): KL set {_f((ml.get('kl_set') or {}).get('kl'), 6)}, probes "
                  f"{_f((ml.get('probes') or {}).get('kl'), 6)}. Against that bf16-merged reference: " + "; ".join(
                      f"{tag} KL set {_f((x['kl_set'] or {}).get('kl'))}, probes {_f((x['probes'] or {}).get('kl'))}"
                      for tag, x in q.get("kl_vs_source_bf16_merged", {}).items()) + ".", ""]
        for pr in q.get("problems") or []:
            L.append(f"- PROBLEM: {pr}")
        if q.get("problems"):
            L.append("")
    L += ["## Fine-tune survived", ""]
    s = (q or {}).get("fine_tune_survived")
    if not s:
        L += [f"{rec['parts'].get('fine_tune_survived', {}).get('status', 'skipped')}.", ""]
    else:
        L += [s["what"] + ".", "",
              "| cases | KL(src \\|\\| converted) | KL(src \\|\\| official) | KL(base \\|\\| official) (floor) | edit KL "
              "| share carried | raw ratio | top-1 converted / official | result |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for part in ("kl_set", "probes"):
            if part in s:
                x = s[part]
                sh = _f(x.get("share"), 3) if x.get("share") is not None else x["status"]
                L.append(f"| {part.replace('_', ' ')} | {_f(x['kl_converted'])} | {_f(x['kl_official'])} | "
                         f"{_f(x.get('kl_official_floor'))} | {_f(x.get('edit_kl'))} | {sh} | {_f(x.get('ratio'), 3)} | "
                         f"{_f(x['top1_converted'], 3)} / {_f(x['top1_official'], 3)} | {x['level']}: {x.get('note')} |")
        L.append("")
    sv = rec.get("server") or {}
    L += ["## Server start", ""]
    if not sv:
        L += [f"{rec['parts'].get('server', {}).get('status', 'skipped: not reached')}.", ""]
    else:
        L += [f"- /health after {sv.get('health_s')} s; reply to 17 x 23: {sv.get('reply')!r} ('391': "
              f"{'yes' if sv.get('391') else 'NO'}){'; error: ' + sv['error'] if sv.get('error') else ''}",
              f"- ready line: `{sv.get('ready_line')}`", f"- drafter: `{sv.get('drafter_line')}`",
              f"- port {sv.get('port')} free after the stop: {'yes' if sv.get('port_free_after') else 'NO'}", ""]
    ds = rec.get("drafter_and_speed")
    L += ["## Drafter and c=1 speed", ""]
    if not ds:
        L += [f"{rec['parts'].get('speed', {}).get('status', 'skipped: not reached')}.", ""]
    else:
        L += [ds["what"] + ".", "",
              "| model | prompt | drafter | tokens/step | DFlash2 tok/step | MTP tok/step | decode tok/s | md5 |",
              "|---|---|---|---:|---:|---:|---:|---|"]
        for tag, runs in ds["runs"].items():
            for nm, x in runs.items():
                L.append(f"| {tag} | {nm} | {x.get('drafter', '-')} | {_f(x.get('tokens_per_step'), 2)} | "
                         f"{_f(x.get('dflash2_tokens_per_step'), 2)} | {_f(x.get('mtp_tokens_per_step'), 2)} | "
                         f"{_f(x.get('tok_s'), 1)} | {x.get('md5') or x.get('error')} |")
        L += ["", f"Drafter recommendation (decode tok/s, default vs MTP only, code prompt): "
                  f"{rec.get('drafter_recommendation')}.", ""]
    return "\n".join(L)


__all__ = ["run", "markdown", "PROBES", "SPEED_PROMPTS", "QWEN4_KL_IDS", "speed_prompts", "load_kl_cases", "kl_score",
           "kl_refs", "survived", "check_rows", "macro"]
