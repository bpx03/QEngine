"""[qwen4-replica] Replica-per-card server mode (plan W6).

A model that fits one card (Qwen4-35B-A3B) runs as N independent engines: N worker processes (server/app.py each, its
own scheduler / step thread / KV pool / RAM archive / prefix cache, serving on a Unix socket) behind this router, which
owns the public port and has no engine. [q4-mixrep] A worker may span several cards: `--replicas mixed` / `2+1` (the
Qwen4 default on 3 cards) = a TP2 engine on the two cards with the least memory in use (not the desktop card), with peer
access, plus one-card engines on the rest.

Why worker processes and not N engines in one process: the engine library keeps process-wide state (pinned-memory
records, the driver gate, the host-RAM plan, lookup switches) and was built and tested as one engine per process; a
worker has exactly the tested one-card path. The only host memory worth sharing is the n-gram table (20.8 GB): the router
copies the n-gram file into a memfd (no name in /dev/shm: nothing is left behind if the router is killed, no collision
between servers or containers, not bounded by the /dev/shm size), space reserved up front with posix_fallocate (no
SIGBUS later; on failure every worker pins its own copy), filled while the workers load and then sealed against
growing; every worker maps and registers the same pages (FLASH_NGRAM_FD, flash.cu pin_host_memfd). Review M10-M12.

Routing (one decision per request, the event loop's thread, no locks), [q4-mixrep] by the estimated time to the first
token at each worker (review H1 / H2):
- a request's prefix is a hash chain: tools + system (the head), then each message; every worker that served a request
  holds the chain's hashes (LRU, QE_REPLICA_KEYS entries). A key that has led into 2+ different next keys is a shared
  head (one agent's tools + system prompt under many conversations): it counts as held by every worker (each prefills
  it once), never as stickiness;
- score(worker) = uncached tokens there / its prefill rate (QE_REPLICA_PF_TPS "10700,15400,19000": one card; TP2 below
  6,144 new tokens; TP2 above, with D3) + QE_REPLICA_LOAD_S (0.75 s) x (in flight + 1) / weight. Weight = 1 per
  one-card engine, 3 for TP2 (the best split gives TP2 3/4 of the streams; QE_REPLICA_WEIGHTS=3,1);
- a new conversation goes to the lowest score (ties: the bigger worker, then fewer new conversations, then the index):
  the first three short streams run on TP2, the one-card worker takes the 4th of every 4;
- a conversation stays on the worker that holds it (its own keys, not the shared head) unless another worker's score
  is lower by more than QE_REPLICA_MOVE_S (= LOAD_S, one more request in flight): then it moves (the other worker
  re-prefills it; the archives are per process, so a move is a re-prefill, not a copy);
- context: a prompt whose conservative size (1.2 characters per token) is above a worker's context never goes there;
  a worker's 400 context_length_exceeded hands the request to a worker with a larger context (review H3);
- a worker that refuses the connection or answers 503 hands the request to the next choice once (never after it
  accepted the request: review M1).
With equal weights and no shared head this is the old rule (least loaded, ties by new conversations, stay unless two
more in flight).
"""
import asyncio
import collections
import ctypes
import sys
IS_WIN = sys.platform == "win32"  # [win] workers on localhost TCP ports, no memfd / fcntl / prctl
if not IS_WIN:
    import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from api_key import add_auth, auth_headers
from core import start_file
from core.options import shares
from core.start_page import start_page
from qe_env import env_float, env_int, env_str, ready_line

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..")  # the repository / install root (<server>/.., as before the move)
CHARS_PER_TOK = 3.5     # prefill time estimate
FIT_CHARS_PER_TOK = 1.2  # [q4-mixrep] review H3: the context fit check counts conservatively (CJK / dense code)
KEYS = env_int("QE_REPLICA_KEYS", 200000)
LOG_ROUTES = env_int("QE_REPLICA_LOG", 0)
# [q4-mixrep] score = uncached tokens / prefill rate + LOAD_S x (in flight + 1) / weight; a held conversation moves only
# when another worker scores better by more than MOVE_S. The old knobs keep their meaning: LOAD_S = MIGRATE_S / IMB
# (1.5 s / 2: stay unless two more in flight and the re-read is cheap)
LOAD_S = env_float("QE_REPLICA_LOAD_S", env_float("QE_REPLICA_MIGRATE_S", 1.5) / max(1, env_int("QE_REPLICA_IMB", 2)))
MOVE_S = env_float("QE_REPLICA_MOVE_S", LOAD_S)
TP_LONG = 6144  # new tokens from which a 2-card worker prefills with D3 (the engine's FLASH_CP_MIN_TOKENS)


def _pf_rates():
    """prefill tok/s: one card, TP2 short (< TP_LONG new tokens), TP2 long with D3 ( A: 1 card 10K 0.93 s /
    32K 3.0 s; TP2 10K 0.66-0.72 s; D3 32K 1.68 s, 90K 4.82 s)"""
    v = env_str("QE_REPLICA_PF_TPS") or ""
    try:
        r = [float(x) for x in v.split(",")] if v else []
        if len(r) == 3 and all(x > 0 for x in r):
            return r
        if v:
            print(f"[replica] QE_REPLICA_PF_TPS={v} ignored: 3 positive numbers (one card, TP2, TP2 with D3)", flush=True)
    except ValueError:
        print(f"[replica] QE_REPLICA_PF_TPS={v} ignored: 3 positive numbers (one card, TP2, TP2 with D3)", flush=True)
    return [10700.0, 15400.0, 19000.0]


PF_TPS = _pf_rates()
START_TRIES = env_int("QE_REPLICA_START_TRIES", 3)       # [q4-mixrep] starts of a mixed-set worker that never came up
IMAGE_CHARS = 3500                                       # an image counts as ~1K tokens of prefix (its data not at all)
SHARED = b"*"  # kids[] value of a key that led into 2+ different next keys
CTX = object()  # proxy(): the worker answered 400 context_length_exceeded (review H3)
# flags of the router's command line that each worker gets its own value of (name -> takes a value)
OWN = {"--replicas": True, "--devices": True, "--port": True, "--host": True, "--metrics-port": True,
       "--log-file": True, "--stats-file": True, "--disk-cache": True, "--uds": True, "--metrics-host": True,
       "--split": True, "--vision-device": True}
# [q4-mixrep] review L5: only image data counts as IMAGE_CHARS (an image URL with data, an image source's base64 data);
# any other long string (hex dumps, sequences, a base64 file sent as text) counts at its length
DATA_STR = re.compile(r'"data:(?:image|video)/[^"]{64,}"|"data":"[A-Za-z0-9+/=]{512,}"')
HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
HOP_B = {h.encode() for h in HOP}
# [i127-vision-oom] a request with an image part (OpenAI image_url / input_image, Anthropic image): routed only to replicas
# whose vision encoder works (their /health "vision"), while at least one does
IMAGE_PART = re.compile(rb'"type"\s*:\s*"(?:image_url|input_image|image|video_url|input_video|video)"')


def _canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prefix_chain(body):
    """[(hash, chars)] of the request's growing prefixes: the head (tools + system) alone when it has any (review H2:
    in the Anthropic format the system field joins the first message; alone it is the key agents share), then each
    message."""
    head = _canon({"tools": body.get("tools"), "system": body.get("system")})
    h = hashlib.blake2b(head.encode(), digest_size=16)
    chars = _text_chars(head)
    out = [(h.digest(), chars)] if (body.get("tools") or body.get("system")) else []
    for m in body.get("messages") or []:
        s = _canon(m)
        h.update(b"\x1e" + s.encode())
        chars += _text_chars(s)
        out.append((h.digest(), chars))
    return out
def _text_chars(s):
    """[q4-mixrep] characters that become prompt tokens: an image's base64 data counts as IMAGE_CHARS, not its length
    (a 1 MB image is ~1K tokens; its length made every image request a 'long prompt')"""
    if len(s) < 512:
        return len(s)
    n = len(s)
    for m in DATA_STR.finditer(s):
        n -= len(m.group(0)) - IMAGE_CHARS
    return max(n, 0)


def parse_replicas(v, ndev):
    """[q4-mixrep] --replicas value -> cards per worker (biggest first), [] = off. N / auto: N one-card replicas (as
    before); mixed: one TP2 worker + one-card workers on the other cards; 'a+b+...': workers of a, b, ... cards.
    Raises ValueError with the reason."""
    v = str(v or "").strip().lower()
    if v in ("", "0", "1", "off", "no"):
        return []
    if v == "auto":
        sizes = [1] * ndev
    elif v == "mixed":
        if ndev < 3:
            raise ValueError(f"mixed needs 3+ cards (a TP2 worker + one-card workers); --devices has {ndev}")
        sizes = [2] + [1] * (ndev - 2)
    elif "+" in v:
        try:
            sizes = [int(x) for x in v.split("+")]
        except ValueError:
            raise ValueError(f"{v!r}: worker sizes like 2+1 (cards per worker)") from None
        if any(s < 1 for s in sizes):
            raise ValueError(f"{v!r}: every worker needs at least one card")
    else:
        try:
            sizes = [1] * int(v)
        except ValueError:
            raise ValueError(f"{v!r}: a number of replicas, auto, mixed, a layout like 2+1, or 0 (off)") from None
    if sum(sizes) > ndev:
        raise ValueError(f"{v}: {sum(sizes)} card(s) needed, --devices has {ndev}")
    if len(sizes) < 2:
        return []
    return sorted(sizes, reverse=True)


def _nvsmi(argv, timeout=10.0):
    try:
        return subprocess.run(["nvidia-smi"] + argv, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:  # (no nvidia-smi / hung driver: no information, the plain order is used)
        return ""


# CUDA ordinal -> UUID in CUDA's own order (CUDA_DEVICE_ORDER as set; CUDA_VISIBLE_DEVICES numbers mean these ordinals),
# read in a child process so the router never holds a CUDA context
_CUDA_UUIDS = r"""
import ctypes, sys
try:
    L = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
except OSError:
    sys.exit(1)
if L.cuInit(0):
    sys.exit(1)
n = ctypes.c_int()
L.cuDeviceGetCount(ctypes.byref(n))
for i in range(n.value):
    d = ctypes.c_int()
    b = (ctypes.c_ubyte * 16)()
    if L.cuDeviceGet(ctypes.byref(d), i) or L.cuDeviceGetUuid(b, d):
        sys.exit(1)
    h = bytes(b).hex()
    print("GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:]))
"""


def cuda_uuids(timeout=20.0):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    try:
        p = subprocess.run([sys.executable, "-c", _CUDA_UUIDS], capture_output=True, text=True, timeout=timeout, env=env)
        u = [x.strip() for x in p.stdout.splitlines() if x.strip().startswith("GPU-")]
        return u if p.returncode == 0 and u else None
    except Exception:
        return None


def map_cards(rows, uuids, pci_order, p2p_smi):
    """[q4-mixrep] review M3: nvidia-smi rows [(index, uuid, name, used MiB, total MiB)] -> ({card: {'used', 'total'}},
    {(a, b): peer ok}, why) keyed by CUDA ordinal (str) and by UUID. nvidia-smi numbers cards in PCI order, CUDA in its
    own (FASTEST_FIRST unless CUDA_DEVICE_ORDER=PCI_BUS_ID): joined by UUID when the CUDA list is known; without it the
    numbers are taken as equal only when they must be (PCI order asked) or cannot differ in effect (one card model);
    otherwise no information (the --devices order, why says so)."""
    by_uuid = {r[1]: r for r in rows}
    if uuids:
        ordinal = {u: str(i) for i, u in enumerate(uuids)}
    elif pci_order or len({r[2] for r in rows}) <= 1:
        ordinal = {r[1]: r[0] for r in rows}
    else:
        return {}, {}, ("card order unknown (different card models, CUDA_DEVICE_ORDER is not PCI_BUS_ID and the CUDA "
                        "list could not be read): --devices order")
    info, idx2key = {}, {}
    for u, r in by_uuid.items():
        if u not in ordinal:
            continue
        d = {"used": r[3], "total": r[4], "name": r[2], "uuid": u}
        info[ordinal[u]] = d
        info[u] = d
        idx2key[r[0]] = ordinal[u]
    p2p = {}
    for (a, b), ok in (p2p_smi or {}).items():
        if a in idx2key and b in idx2key:
            ka, kb = idx2key[a], idx2key[b]
            p2p[(ka, kb)] = ok
            p2p[(by_uuid_key(info, ka), by_uuid_key(info, kb))] = ok
    return info, p2p, ""


def by_uuid_key(info, k):
    return info[k]["uuid"]


_GPU = {}


def gpu_info(fresh=False):
    """[q4-mixrep] ({card: {'used', 'total', 'name', 'uuid'}}, {(a, b): peer ok}, why) keyed by CUDA ordinal (str) and
    UUID; read once per process (review nit: one nvidia-smi pass at start). Empty when it cannot tell."""
    if _GPU and not fresh:
        return _GPU["v"]
    rows = []
    for ln in _nvsmi(["--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"]).splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 5 and p[0].isdigit():
            try:
                rows.append((p[0], p[1], p[2], float(p[3]), float(p[4])))
            except ValueError:
                pass
    if not rows:
        _GPU["v"] = ({}, {}, "")
        return _GPU["v"]
    pci = (os.environ.get("CUDA_DEVICE_ORDER") or "").strip().upper() == "PCI_BUS_ID"
    uu = None if pci else cuda_uuids()
    _GPU["v"] = map_cards(rows, uu, pci, parse_p2p(_nvsmi(["topo", "-p2p", "r"])))
    return _GPU["v"]
def parse_p2p(txt):
    """'nvidia-smi topo -p2p r' matrix -> {(a, b): True when OK} over physical indices (str)"""
    txt = re.sub(r"\x1b\[[0-9;]*m", "", txt or "")
    cols, out = None, {}
    for ln in txt.splitlines():
        t = ln.split()
        if not t:
            continue
        if cols is None and all(re.fullmatch(r"GPU\d+", x) for x in t):
            cols = [x[3:] for x in t]
            continue
        if cols and re.fullmatch(r"GPU\d+", t[0]) and len(t) - 1 == len(cols):
            for c, cell in zip(cols, t[1:]):
                if c != t[0][3:]:
                    out[(t[0][3:], c)] = cell == "OK"
    return out


BUSY_MIB = 256  # a card with more memory in use before the start drives a desktop (or another job): no TP rank there


def choose_cards(sizes, cards, info=None, p2p=None):
    """[q4-mixrep] physical cards per worker (in the order of sizes). A multi-card worker takes the group with peer
    access between all of its cards first, then the fewest busy cards (> BUSY_MIB in use: the desktop card), then the
    least memory in use, then the --devices order; one-card workers take the rest in order. Returns (groups, why)."""
    import itertools
    info, p2p = info or {}, p2p or {}
    left = list(cards)
    groups, why = [], []
    for s in sizes:
        if s == 1:
            groups.append(None)
            continue
        def peer(g):
            return all(p2p.get((a, b), True) and p2p.get((b, a), True) for a, b in itertools.combinations(g, 2))

        def key(g):
            used = [info.get(c, {}).get("used", 0.0) for c in g]
            return (not peer(g), sum(u > BUSY_MIB for u in used), sum(used), [cards.index(c) for c in g])
        g = min(itertools.combinations(left, s), key=key)
        for c in g:
            left.remove(c)
        groups.append(list(g))
        busy = [c for c in cards if c not in g and info.get(c, {}).get("used", 0.0) > BUSY_MIB]
        if busy:
            why.append(f"GPU {', '.join(busy)} " + ("has" if len(busy) == 1 else "have")
                       + " " + " / ".join(f"{info[c]['used'] / 1024:.1f}" for c in busy)
                       + " GB in use (desktop): one-card worker there")
        if p2p:
            why.append(f"peer access GPU {' <-> '.join(g)}: " + ("yes" if peer(g) else "no (no pair has it)"))
    for i, s in enumerate(sizes):
        if groups[i] is None:
            groups[i] = [left.pop(0)]
    return groups, "; ".join(why)


def default_weight(size):
    """[q4-mixrep] capacity of a worker of `size` cards relative to one card (TP2 3/4 of the streams)"""
    return 1.0 if size == 1 else 3.0 + 0.3 * (size - 2)


def weights_of(sizes, env=None):
    """QE_REPLICA_WEIGHTS=3,1 (one per worker, biggest first) or the default per size"""
    v = ((env if env is not None else os.environ).get("QE_REPLICA_WEIGHTS") or "").strip()
    if v:
        try:
            w = [float(x) for x in v.split(",")]
            if len(w) == len(sizes) and all(x > 0 for x in w):
                return w
        except ValueError:
            pass
        print(f"[replica] QE_REPLICA_WEIGHTS={v} ignored: {len(sizes)} positive numbers expected", flush=True)
    return [default_weight(s) for s in sizes]


def worker_argv(argv, i, sock, args, n, ncards=1):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        k = a.split("=", 1)[0]
        if k in OWN:
            skip = OWN[k] and "=" not in a
            continue
        out.append(a)
    # [q4-mixrep] the router owns --metrics-port (the aggregate monitor); worker i serves its own on the next ports
    out += ["--replicas", "0", "--devices", ",".join(str(k) for k in range(ncards)), "--uds", sock, "--host", "127.0.0.1",
            "--port", "0", "--metrics-host", "127.0.0.1",
            "--metrics-port", str(args.metrics_port + 1 + i if args.metrics_port else 0)]
    out += ["--log-file", "0"]  # (review L16: every worker line is in the router's log already, prefixed [r<i>])
    st = os.path.expanduser(args.stats_file)
    out += ["--stats-file", (st[:-5] if st.endswith(".json") else st) + f".r{i}.json"]
    if args.disk_cache:
        out += ["--disk-cache", os.path.join(args.disk_cache, f"r{i}")]
    if getattr(args, "logit_bias_file", None):  # (the absolute path, also of QE_LOGIT_BIAS_FILE)
        out += ["--logit-bias-file", args.logit_bias_file]
    return out


# (Linux ABI values: some Python builds lack os.memfd_create and the fcntl seal names)
MFD_CLOEXEC, MFD_ALLOW_SEALING = 1, 2
F_ADD_SEALS, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1033, 1, 2, 4


def _memfd_create(name):
    f = getattr(os, "memfd_create", None)
    if f is not None:
        return f(name.decode(), MFD_CLOEXEC | MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(ctypes.c_char_p(name), ctypes.c_uint(MFD_CLOEXEC | MFD_ALLOW_SEALING))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return fd


def _exiting(pid):
    """The process has started to exit (PF_EXITING in /proc/<pid>/stat), e.g. after a SIGKILL."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read()
        return (int(st[st.rindex(")") + 2:].split()[6]) & 0x4) != 0 or st[st.rindex(")") + 2] in "ZX"
    except (OSError, ValueError, IndexError):
        return False


# [pr56-ngram-q6] the quantized n-gram tables a model directory may hold, in the engine's pick order when FLASH_NGRAM is
# unset (src/models/qfn/format_ngram.h ngram_fmt_env; ngram_int8.safetensors holds the INT8 table)
NGRAM_FILES = (("int8", "ngram_int8.safetensors"), ("q6", "ngram_q6.safetensors"), ("q5", "ngram_q5.safetensors"),
               ("q4g32", "ngram_q4g32.safetensors"))


def ngram_file(model, want=None):
    """The quantized n-gram file the engine will pin for FLASH_NGRAM=want (None / '': unset), by the engine's rule: a
    named format's file, else the first present of int8, q6, q5, q4g32. None: BF16, an unknown value (the engine
    refuses it at start) or no such file."""
    files = dict(NGRAM_FILES)
    if want:
        names = [files[want]] if want in files else []
    else:
        names = [f for _, f in NGRAM_FILES]
    for n in names:
        path = os.path.join(model, n)
        if os.path.isfile(path):
            return path
    return None


def ngram_memfd(model, want=None):
    """(fd, path, size) of a memfd for a byte copy of the n-gram file the engine will pin (ngram_file: the same pick as
    the engine, so the workers accept the copy), its pages reserved now (posix_fallocate); None when there is no such
    file or no room (then each worker pins its own copy, as before)."""
    if IS_WIN:  # [win] no memfd: each worker pins its own copy (2 x 20.8 GB is fine on a large host)
        return None
    path = ngram_file(model, want)
    if path is None:
        return None
    try:
        size = os.stat(path).st_size
    except OSError:
        return None
    try:
        fd = _memfd_create(b"qe-ngram")
    except OSError as ex:
        print(f"[replica] n-gram table not shared (memfd: {ex}): each replica pins its own copy", flush=True)
        return None
    try:
        os.posix_fallocate(fd, 0, size)
    except OSError as ex:
        os.close(fd)
        print(f"[replica] n-gram table not shared: no room for {size / 1e9:.1f} GB of shared memory ({ex}); each replica "
              f"pins its own copy", flush=True)
        return None
    return fd, path, size


def fill_memfd(fd, path, size, threads=16):
    """Copy the file into the memfd (parallel preads into a shared mapping), then seal it: F_SEAL_GROW tells the
    workers it is complete. A failure leaves size 0 (sealed too): the workers see the mismatch and pin their own copy."""
    import mmap
    t0 = time.time()
    ok = False
    try:
        src = os.open(path, os.O_RDONLY)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        mv = memoryview(mm)
        blk = 64 << 20
        err = []

        def part(t):
            try:
                for o in range(t * blk, size, threads * blk):
                    want, got = min(blk, size - o), 0
                    while got < want:
                        k = os.preadv(src, [mv[o + got:o + want]], o + got)
                        if k <= 0:
                            raise OSError(f"short read at {o + got}")
                        got += k
            except Exception as ex:  # noqa
                err.append(ex)

        th = [threading.Thread(target=part, args=(t,)) for t in range(threads)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        mv.release()
        mm.close()
        try:
            os.posix_fadvise(src, 0, size, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        os.close(src)
        if err:
            raise err[0]
        ok = True
    except Exception as ex:  # noqa
        print(f"[replica] n-gram table copy failed ({ex}): each replica pins its own copy", flush=True)
        os.ftruncate(fd, 0)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL)
    if ok:
        print(f"[replica] n-gram table copied to shared memory: {size / 1e9:.1f} GB in {time.time() - t0:.1f} s", flush=True)


class Router:
    # [q4-mixrep] defaults for routers built without __init__ (tests): N one-card replicas
    sizes = None
    weight = None
    max_prompt = None
    limits = None
    groups = None
    start_fail = None
    kids = None
    ready_sig = None

    def __init__(self, args, sizes, gpuinfo=None):
        if isinstance(sizes, int):  # (N one-card replicas, the old call)
            sizes = [1] * sizes
        n = len(sizes)
        self.args, self.n, self.sizes = args, n, list(sizes)
        vis = [v for v in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if v.strip()]
        devs = [int(d) for d in args.devices.split(",")[:sum(sizes)]]
        if vis and any(d >= len(vis) for d in devs):  # (review L12: an index past the visible list was taken as a
            sys.exit(f"--replicas: --devices {args.devices} names a card that CUDA_VISIBLE_DEVICES={','.join(vis)} "
                     "does not have")                # physical id, so two replicas could share a card)
        phys = [vis[d] if d < len(vis) else str(d) for d in devs]
        if len(set(phys)) < len(phys):
            sys.exit(f"--replicas {n}: two replicas would share a card ({', '.join(phys)})")
        if any(s > 1 for s in sizes):
            info, p2p, mwhy = gpuinfo if gpuinfo is not None else gpu_info()
            self.groups, self.pick_why = choose_cards(self.sizes, phys, info, p2p)
            self.pick_why = "; ".join(x for x in (mwhy, self.pick_why) if x)
        else:  # (one-card replicas: the --devices order, as before)
            self.groups, self.pick_why = [[c] for c in phys], ""
        self.cards = [",".join(g) for g in self.groups]
        self.weight = weights_of(self.sizes)
        self.max_prompt = [float("inf")] * n  # from each worker's /v1/models once it is up
        self.limits = [None] * n
        self.start_fail = [0] * n             # mixed sets: failed first starts of a worker that never came up
        self.peak = 0.0
        self.kids = collections.OrderedDict()  # chain hash -> its one next key, or SHARED (review H2)
        self.ready_sig = None                  # (context, seats) of the last ready line (review M4)
        self.slots_peak = 0                    # peak of the summed active slots seen in /props (review L7)
        self.spawned = [0.0] * n               # start time of each worker's current process
        # (review L16: a private directory; an existing one must be ours and not open to others)
        if IS_WIN:  # [win] each worker serves on a free localhost TCP port ("tcp:<port>" in --uds)
            import socket
            self.rundir = None
            self.socks = []
            for _ in range(n):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as so:
                    so.bind(("127.0.0.1", 0))
                    self.socks.append(f"tcp:{so.getsockname()[1]}")
        else:
            self.rundir = os.path.join(env_str("XDG_RUNTIME_DIR") or "/tmp", f"qengine-replicas-{os.getpid()}")
            os.makedirs(self.rundir, mode=0o700, exist_ok=True)
            st = os.lstat(self.rundir)
            if st.st_uid != os.getuid() or (st.st_mode & 0o077) or not os.path.isdir(self.rundir) or os.path.islink(self.rundir):
                sys.exit(f"--replicas: {self.rundir} exists and is not a private directory of this user")
            self.socks = [os.path.join(self.rundir, f"r{i}.sock") for i in range(n)]
        self.ngfd = None
        self.procs = [None] * n
        self.up = [False] * n
        self.ready = False
        self.load = [0] * n          # requests in flight per replica
        self.newconv = [0] * n       # requests that started a conversation there
        self.served = [0] * n
        self.moves = 0
        self.sticky = 0
        self.keys = collections.OrderedDict()  # chain hash -> {replica: time}
        self.clients = [None] * n
        self.exit_code = 0
        self.misses = [0] * n        # failed /health probes in a row (review M13)
        self.backoff = [2.0] * n
        self.restarts = [0] * n
        self.signaled = set()
        self.up_since = [0.0] * n
        self.shared = 0  # bytes of the table that every worker maps
        self.vision_ok = [True] * n  # [i127-vision-oom] the worker's /health "vision" is not "broken"

    # ---- workers
    def spawn(self):
        ng = ngram_memfd(self.args.model, (getattr(self.args, "env0", None) or os.environ).get("FLASH_NGRAM"))
        if ng is not None:
            self.ngfd, self.shared = ng[0], ng[2]
            threading.Thread(target=fill_memfd, args=ng, daemon=True).start()
        for i in range(self.n):
            self.spawn_one(i)
        threading.Thread(target=self._watch, daemon=True).start()

    def spawn_one(self, i):
        env = dict(getattr(self.args, "env0", None) or os.environ)  # (as started: parse_args set its own variables)
        env.pop("QE_DEVICES", None)
        env.update(CUDA_VISIBLE_DEVICES=self.cards[i], QE_REPLICAS="0", QE_REPLICA_ID=str(i),  # (a TP2 worker: "0,2")
                   QE_RUNSH_DEVICES="given", QE_REPLICA_PARENT=str(os.getpid()))
        env.pop("FLASH_NGRAM_FD", None)
        if self.ngfd is not None:
            env["FLASH_NGRAM_FD"] = str(self.ngfd)
        # review M14: each worker plans 1/N of the host (reserve and the shared table once) and 1/N of the default archive /
        # prefix budgets; a user's FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB is per replica (issue #72; flash_capi.cpp QE_REPLICA_SHARE)
        env["QE_REPLICA_SHARE"] = str(self.n)
        if env_str("QE_SCHED_TRACE"):
            env["QE_SCHED_TRACE"] = env_str("QE_SCHED_TRACE") + f".r{i}"
        try:
            if not IS_WIN:
                os.unlink(self.socks[i])
        except OSError:
            pass
        cmd = [sys.executable, os.path.join(ROOT, "server", "app.py")] + worker_argv(sys.argv[1:], i, self.socks[i], self.args,
                                                                                       self.n, len(self.groups[i]))
        kw = {} if IS_WIN else {"pass_fds": (self.ngfd,) if self.ngfd is not None else ()}  # [win] (no pass_fds)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT, **kw)
        self.misses[i] = 0
        self.spawned[i] = time.time()
        self.vision_ok[i] = True  # (a new process: a new encoder; its /health says otherwise if it is not)
        self.procs[i] = p
        threading.Thread(target=self._pipe, args=(i, p), daemon=True).start()
        print(f"[replica] r{i}: GPU {self.cards[i]}" + (f" (TP{len(self.groups[i])})" if len(self.groups[i]) > 1 else "")
              + f", pid {p.pid}, socket {self.socks[i]}", flush=True)

    def _pipe(self, i, p):
        tag = f"[r{i}] ".encode()
        out = sys.stdout.buffer
        for line in iter(p.stdout.readline, b""):
            try:
                out.write(tag + line)
                out.flush()
            except Exception:
                pass

    def _watch(self):
        """Exited workers: during the first start the server stops (as a single server whose load fails); later the
        replica is taken out of the routing and restarted after a back-off (2 s, doubling to 60 s; reset after 10
        minutes up). Review M15."""
        due = [None] * self.n
        while not self.stopping:
            now = time.time()
            for i, p in enumerate(self.procs):
                if self.stopping:  # (shutdown: stop_workers collects the exit codes)
                    return
                if p is not None and self.up[i] and p.poll() is None and _exiting(p.pid):
                    # a killed worker with 20 GB pinned and a CUDA context takes seconds to exit, its socket still
                    # accepting: out of the routing now, restarted once it is gone (drill_2)
                    self.up[i] = False
                    print(f"[replica] r{i} (pid {p.pid}) is exiting: out of the routing", flush=True)
                if p is not None and p.poll() is not None:
                    rc = p.returncode
                    rc = 128 - rc if rc < 0 else rc
                    self.up[i] = False
                    self.procs[i] = None
                    print(f"[replica] r{i} (GPU {self.cards[i]}, pid {p.pid}) exited with {rc}"
                          + ("" if self.ready else " during start-up"), flush=True)
                    if self.mixed and self.up_since[i] == 0.0 and rc != 2:
                        # [q4-mixrep] a worker of a mixed set that never came up (its card is short of memory, taken by
                        # another job, ...): the others serve; it gets START_TRIES starts, then stays off. (Exit 2 = a
                        # usage error of the shared command line: every worker has it, the server stops at once, M4)
                        self.start_fail[i] += 1
                        if self.start_fail[i] >= START_TRIES:
                            print(f"[replica] r{i}: failed {self.start_fail[i]} starts: left off (restart the server to "
                                  f"try it again); serving on {', '.join(f'r{j}' for j in range(self.n) if j != i and not self.dead(j)) or 'none'}",
                                  flush=True)
                            if all(self.dead(j) for j in range(self.n)):
                                self.exit_code = rc or 1
                                print("[replica] no worker could start: stopping the server", flush=True)
                                self.stopping = True
                                if self.server is not None:
                                    self.server.should_exit = True
                                return
                            continue
                        due[i] = now + self.backoff[i]
                        print(f"[replica] r{i}: start {self.start_fail[i]} of {START_TRIES} failed; next try in "
                              f"{self.backoff[i]:.0f} s, the other workers serve meanwhile", flush=True)
                        self.backoff[i] = min(60.0, self.backoff[i] * 2)
                        continue
                    if not self.ready:
                        self.exit_code = rc or 1
                        print("[replica] a replica failed to start: stopping the server", flush=True)
                        self.stopping = True
                        if self.server is not None:
                            self.server.should_exit = True
                        return
                    if now - self.up_since[i] > 600:
                        self.backoff[i] = 2.0
                    due[i] = now + self.backoff[i]
                    print(f"[replica] r{i}: restart in {self.backoff[i]:.0f} s; serving on {sum(self.up)} of {self.n} "
                          f"replicas meanwhile", flush=True)
                    self.backoff[i] = min(60.0, self.backoff[i] * 2)
                if self.procs[i] is None and due[i] is not None and now >= due[i]:
                    due[i] = None
                    self.restarts[i] += 1
                    self.spawn_one(i)
            time.sleep(0.5)

    def kill_hung(self, i, why):
        p = self.procs[i]
        self.up[i] = False
        if p is not None and p.poll() is None:
            print(f"[replica] r{i} (pid {p.pid}) {why}: SIGKILL, restart follows", flush=True)
            try:
                p.kill()
            except OSError:
                pass

    stopping = False
    server = None

    @property
    def mixed(self):
        """[q4-mixrep] a set with a multi-card worker"""
        return any(s > 1 for s in (self.sizes or ()))

    def dead(self, j):
        """[q4-mixrep] a mixed-set worker left off after START_TRIES failed starts"""
        return self.procs[j] is None and bool(self.start_fail) and self.start_fail[j] >= START_TRIES

    def serving_set(self):
        """readiness: every worker up. Mixed sets: the biggest worker(s) up or left off (review M4: never ready on the
        one-card worker's smaller context while TP2 still retries), every other worker up or failed a start, one up."""
        if not self.mixed:
            return all(self.up)
        top = max(self.sizes)
        return (any(self.up) and all(self.up[j] or self.dead(j) for j in range(self.n) if self.sizes[j] == top)
                and all(self.up[j] or self.start_fail[j] > 0 for j in range(self.n)))

    def signal_workers(self):
        # once per process: after its server loop a worker takes a second SIGTERM as "exit now" (it would cut its
        # disk-cache save)
        for p in self.procs:
            if p is not None and p.poll() is None and p.pid not in self.signaled:
                self.signaled.add(p.pid)
                try:
                    if IS_WIN:  # [win] no SIGTERM delivery: TerminateProcess (the worker holds no state worth saving)
                        p.terminate()
                    else:
                        p.send_signal(signal.SIGTERM)
                except OSError:
                    pass

    def stop_workers(self, wait_s=120.0):
        self.stopping = True
        live = [(i, p) for i, p in enumerate(self.procs) if p is not None and p.poll() is None]
        self.signal_workers()  # (the ones not signalled yet)
        t0 = time.time()
        for i, p in live:
            try:
                p.wait(max(1.0, wait_s - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                print(f"[replica] r{i} pid {p.pid} still running after {wait_s:.0f} s: SIGKILL", flush=True)
                p.kill()
                p.wait()
            print(f"[replica] r{i} stopped (exit {p.returncode})", flush=True)
            if p.returncode:
                rc = p.returncode
                self.exit_code = self.exit_code or (128 - rc if rc < 0 else rc)
        for s in ([] if IS_WIN else self.socks):
            try:
                os.unlink(s)
            except OSError:
                pass
        try:
            if self.rundir:
                os.rmdir(self.rundir)
        except OSError:
            pass

    async def supervise(self):
        """Readiness and liveness of the workers: a worker is up once its /health answers; an up worker that misses
        QE_REPLICA_PROBE_MISSES (3) probes in a row (QE_REPLICA_PROBE_S 5 s apart, 5 s timeout each) is hung beyond
        its own hang monitor (its HTTP loop is stuck): out of the routing, SIGKILL, restarted (review M13)."""
        t0 = time.time()
        for i in range(self.n):
            tcp = self.socks[i].startswith("tcp:")  # [win] localhost TCP
            self.clients[i] = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport() if tcp else httpx.AsyncHTTPTransport(uds=self.socks[i]),
                                                base_url=f"http://127.0.0.1:{self.socks[i][4:]}" if tcp else "http://replica",
                                                timeout=httpx.Timeout(None, connect=30.0),
                                                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64))
        probe_s, max_miss = env_float("QE_REPLICA_PROBE_S", 5.0), env_int("QE_REPLICA_PROBE_MISSES", 3)
        last = [0.0] * self.n
        nprobe = [0] * self.n

        async def probe(i):
            try:
                r = await self.clients[i].get("/health", headers=auth_headers(), timeout=probe_s)
                if r.status_code != 200:
                    return False
                try:
                    self.set_vision(i, r.json().get("vision") != "broken", r.json().get("error"))
                except Exception:
                    pass
                return True
            except Exception:
                return False

        while not self.stopping:
            now = time.time()
            for i in range(self.n):
                p = self.procs[i]
                if p is None or p.poll() is not None:
                    continue
                if not self.up[i]:
                    if await probe(i):
                        await self.read_limits(i)  # (before it takes requests: the context routing needs it)
                        self.up[i], self.misses[i], self.up_since[i] = True, 0, time.time()
                        print(self.ready_msg(i, time.time() - self.spawned[i]), flush=True)
                elif now - last[i] >= probe_s:
                    last[i] = now
                    if await probe(i):
                        self.misses[i] = 0
                        nprobe[i] += 1
                        if nprobe[i] % 6 == 0:  # review L1: context / seats can shrink at run time (VRAM pressure)
                            await self.read_limits(i)
                    else:
                        self.misses[i] += 1
                        if self.misses[i] >= max_miss:
                            self.kill_hung(i, f"did not answer /health {self.misses[i]} times in a row")
            if not self.ready and self.serving_set():
                self.ready = True
                up = [i for i in range(self.n) if self.up[i]]
                print(f"[replica] {len(up)} of {self.n} replicas serving (GPUs {' | '.join(self.cards[i] for i in up)}) "
                      f"after {time.time() - t0:.0f} s; n-gram table {'shared' if self.ngfd is not None else 'per replica'}",
                      flush=True)
                await self.print_ready()
            elif self.ready and self.limits_sig() != self.ready_sig:
                # review M4: a worker came up / back or its limits changed: the line with the context / seats now
                print("[replica] the serving set changed: " + ", ".join(
                    f"r{i} {'up' if self.up[i] else 'down'}" for i in range(self.n)), flush=True)
                await self.print_ready()
            await asyncio.sleep(0.5)

    def ready_msg(self, i, secs):
        """the worker-up line (review L4: a /v1/models without the fields must not raise in supervise(), whose task
        would end silently and leave the server 'loading'); secs: since this process started"""
        lim = (self.limits[i] if self.limits else None) or {}
        return (f"[replica] r{i} ready after {secs:.0f} s" + (f" (restart {self.restarts[i]})" if self.restarts[i] else "")
                + (f": context {lim.get('max_model_len') or 0:,} tokens, {lim.get('max_num_seqs')} seats" if lim else ""))

    def limits_sig(self):
        ms = [self.limits[i] for i in range(self.n) if self.up[i] and self.limits[i]]
        if not ms:
            return self.ready_sig  # (none up: nothing new to say)
        return (max(m.get("max_model_len") or 0 for m in ms), sum(m.get("max_num_seqs") or 0 for m in ms))

    async def read_limits(self, i):
        """[q4-mixrep] the worker's /v1/models limits (context, seats, KV pool): routing by prompt length and reports"""
        try:
            m = (await self.clients[i].get("/v1/models", headers=auth_headers(), timeout=10.0)).json()["data"][0]
        except Exception:
            return
        self.limits[i] = m
        mp = m.get("max_prompt_tokens") or m.get("max_model_len")
        self.max_prompt[i] = float(mp) if mp else float("inf")

    async def print_ready(self):
        """[ready-line] the server's uniform ready line (qe_env.ready_line), once every replica serves and the router's
        port listens: the largest context of the workers (prompts above a worker's context go to a bigger one), seats
        summed over the replicas (as /v1/models)."""
        for _ in range(600):  # (the router binds long before the engines load; bounded wait all the same)
            srv = getattr(self, "server", None)
            if srv is not None and srv.started:
                break
            await asyncio.sleep(0.1)
        ms = [self.limits[i] for i in range(self.n) if self.up[i] and self.limits[i]]
        if not ms:
            return
        self.ready_sig = self.limits_sig()
        big = max(ms, key=lambda m: m.get("max_model_len") or 0)
        print(ready_line(self.args.served_name, big.get("max_model_len"), sum(m.get("max_num_seqs") or 0 for m in ms),
                         big.get("kv_cache") == "ram", self.args.host, self.args.port), flush=True)
        start_file.ready({"context": big.get("max_model_len"), "max_seqs": sum(m.get("max_num_seqs") or 0 for m in ms), "pool_tokens": sum(m.get("kv_pool_tokens") or 0 for m in ms),
                          "kv_place": "RAM" if big.get("kv_cache") == "ram" else "cards", "split": "+".join(str(n) for n in self.sizes),
                          "shared_twice_gb": self.shared / 1e9 * max(sum(1 for p in self.procs if p) - 1, 0)}, [p.pid for p in self.procs if p])

    def set_vision(self, i, ok, why=None):
        """[i127-vision-oom] a worker's vision encoder broke (its /health) or works again: image requests avoid it meanwhile"""
        if ok != self.vision_ok[i]:
            self.vision_ok[i] = ok
            print(f"[replica] r{i}: vision encoder " + ("works again: image requests go there again" if ok else
                  f"broken ({why}): image requests go to the other replicas while it is"), flush=True)

    # ---- routing
    def _w(self, r):
        return self.weight[r] if self.weight else 1.0

    def _nload(self, r):
        """[q4-mixrep] in flight per capacity, counting the request being placed (equal weights: the plain count)"""
        return (self.load[r] + 1) / self._w(r)

    def _size(self, r):
        return self.sizes[r] if self.sizes else 1

    def pf_rate(self, r, new_tok):
        """prefill tok/s of worker r for new_tok uncached tokens (PF_TPS: one card, TP2, TP2 with D3)"""
        if self._size(r) == 1:
            return PF_TPS[0]
        return PF_TPS[2] if new_tok >= TP_LONG else PF_TPS[1]

    def score(self, r, tok, held_chars):
        """[q4-mixrep] review H1: estimated seconds to the first token at r: the uncached part / its prefill rate + the
        load term (LOAD_S per unit of in-flight-per-weight)"""
        new = max(0.0, tok - held_chars / CHARS_PER_TOK)
        return new / self.pf_rate(r, new) + LOAD_S * self._nload(r)

    def route(self, chain, image=False, skip=()):
        alive = [r for r in range(self.n) if self.up[r] and r not in skip]
        if not alive:
            return None, "down"
        if image:  # [i127-vision-oom] (every encoder broken: the request goes as usual and gets the replica's 503)
            alive = [r for r in alive if self.vision_ok[r]] or alive
        # held: the longest prefix each worker has (a shared head counts for every worker: each prefills it once);
        # conv: the longest of the conversation's own keys there (stickiness; review H2)
        held, conv = [0] * self.n, [0] * self.n
        # shared: a key seen under 2+ next keys, or that this request leads somewhere new (the 2nd conversation on a
        # head), and every key before such a branch point (the tools part ahead of a shared system prompt)
        last = -1
        for k, (h, _) in enumerate(chain):
            v = self.kids.get(h) if self.kids is not None else None
            if v is SHARED or (v is not None and k + 1 < len(chain) and v != chain[k + 1][0]):
                last = k
        for k, (h, c) in enumerate(chain):
            if k <= last:
                held = [c] * self.n
                continue
            d = self.keys.get(h)
            if d:
                for r in d:
                    held[r] = conv[r] = c
        chars = chain[-1][1] if chain else 0
        tok = chars / CHARS_PER_TOK
        note = ""
        mp = self.max_prompt or [float("inf")] * self.n
        # context (review H3): a conservative size, so a worker whose context the prompt may pass is left out
        fit = [r for r in alive if chars / FIT_CHARS_PER_TOK <= mp[r]]
        if not fit:
            top = max(mp[r] for r in alive)
            fit = [r for r in alive if mp[r] == top]
        if len(fit) < len(alive):
            note = (f"; ~{chars / FIT_CHARS_PER_TOK:.0f} tokens at most: above the context of r"
                    + ", r".join(str(r) for r in alive if r not in fit))
        sc = {r: self.score(r, tok, held[r]) for r in fit}
        best = min(fit, key=lambda x: (round(sc[x], 6), -self._w(x), self.newconv[x], x))
        own = max(conv[r] for r in fit)
        if own > 0:
            r = max(fit, key=lambda x: (conv[x], -sc[x], -x))  # the worker holding the conversation
            if best != r and sc[r] - sc[best] > MOVE_S:
                self.moves += 1
                return best, (f"move r{r}->r{best} (est. {sc[r]:.2f} vs {sc[best]:.2f} s to the first token, in flight "
                              f"{self.load[r]} vs {self.load[best]}){note}")
            self.sticky += 1
            return r, f"sticky ({conv[r]} chars, est. {sc[r]:.2f} s){note}"
        self.newconv[best] += 1
        return best, f"new conversation (est. {sc[best]:.2f} s){note}"

    def remember(self, chain, r):
        now = time.time()
        for k, (h, _) in enumerate(chain):
            d = self.keys.get(h)
            if d is None:
                d = self.keys[h] = {}
            else:
                self.keys.move_to_end(h)
            d[r] = now
            if self.kids is not None and k + 1 < len(chain):  # review H2: a key under 2+ next keys is a shared head
                nxt = chain[k + 1][0]
                v = self.kids.get(h)
                if v is None:
                    self.kids[h] = nxt
                elif v is not SHARED and v != nxt:
                    self.kids[h] = SHARED
                if v is not None:
                    self.kids.move_to_end(h)
        while len(self.keys) > KEYS:
            self.keys.popitem(last=False)
        while self.kids is not None and len(self.kids) > KEYS:
            self.kids.popitem(last=False)

    def forget(self, chain, r):
        """review L3: a worker that refused the request does not hold its prefix"""
        for h, _ in chain:
            d = self.keys.get(h)
            if d is not None:
                d.pop(r, None)
    def status(self):
        return {"replicas": self.n, "gpus": self.cards, "up": self.up, "in_flight": self.load, "served": self.served,
                "new_conversations": self.newconv, "sticky": self.sticky, "moves": self.moves, "keys": len(self.keys),
                "restarts": self.restarts, "vision_ok": self.vision_ok,
                "workers": self.workers_view()}

    def workers_view(self):
        """[q4-mixrep] per worker: cards, tensor-parallel size, weight, state, limits"""
        out = []
        for i in range(self.n):
            lim = (self.limits or [None] * self.n)[i] or {}
            out.append({"id": f"r{i}", "gpus": self.cards[i], "tp": (self.sizes or [1] * self.n)[i], "weight": self._w(i),
                        "up": self.up[i], "in_flight": self.load[i], "served": self.served[i],
                        "max_model_len": lim.get("max_model_len"), "max_num_seqs": lim.get("max_num_seqs"),
                        "kv_pool_tokens": lim.get("kv_pool_tokens")})
        return out


def merge_limits(outs, path, rt):
    """[q4-mixrep] /v1/models or /props of the whole server from the workers' [(index, json)]: seats / pools summed,
    context = the largest (a prompt above a smaller worker's context is routed to the one that has it), vision if any
    worker has it, per-worker rows under "workers" (/props)."""
    def body(o):
        return o["data"][0] if path == "/v1/models" and o.get("data") else o
    outs = sorted(outs, key=lambda xo: xo[0])
    big = max(outs, key=lambda xo: (body(xo[1]).get("max_model_len") or 0, -xo[0]))
    d = json.loads(json.dumps(big[1]))
    tgt = body(d)
    for k in ("max_num_seqs", "kv_pool_tokens", "total_slots", "slots_active"):
        if k in tgt and tgt[k] is not None:
            tgt[k] = sum((body(o).get(k) or 0) for _, o in outs)
    if tgt.get("slots_peak") is not None:  # review L7: the peak of the sum (as seen here), not a sum of peaks
        pk = max([tgt.get("slots_active") or 0, getattr(rt, "slots_peak", 0) or 0]
                 + [body(o).get("slots_peak") or 0 for _, o in outs])
        rt.slots_peak = tgt["slots_peak"] = pk
    if path == "/v1/models":
        mods = set()
        for _, o in outs:
            mods.update(body(o).get("input_modalities") or [])
        if mods:
            tgt["input_modalities"] = [m for m in ("text", "image") if m in mods] + sorted(mods - {"text", "image"})
    else:
        if "modalities" in tgt:
            tgt["modalities"] = {"vision": any((o.get("modalities") or {}).get("vision") for _, o in outs)}
        tgt["metrics_port"] = rt.args.metrics_port if getattr(rt, "args", None) is not None else tgt.get("metrics_port")
        wv = rt.workers_view()
        tgt["workers"] = [dict(wv[x], max_model_len=body(o).get("max_model_len"), max_num_seqs=body(o).get("max_num_seqs"),
                               kv_pool_tokens=body(o).get("kv_pool_tokens"))
                          for x, o in outs]
    tgt["replicas"] = rt.n
    return d


# ---- [q4-mixrep] monitoring of the whole server (the router owns --metrics-port; worker i serves its own on port + 1 + i)
SUM_KEYS = ("requests", "errors", "prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_s", "gen_tokens",
            "steps", "seq_steps", "images", "image_tokens")


def _sum_counters(dicts):
    out = {k: sum((d.get(k) or 0) for d in dicts) for k in SUM_KEYS}
    # every worker's NVML loop sees every GPU: energy and uptime are the same clock, not additive; decode_s is wall time
    # with any job active (review L7: summed it counted overlapping seconds twice; the max is the closest bound)
    for k in ("energy_j", "uptime_s", "decode_s"):
        out[k] = max([d.get(k) or 0 for d in dicts] or [0])
    src = {}
    for d in dicts:
        for k, v in (d.get("cache_src") or {}).items():
            src[k] = src.get(k, 0) + v
    out["cache_src"] = src
    return out


def merge_stats(snaps, names, tags, peak=0.0):
    """One /api/stats snapshot (metrics.Metrics.snapshot shape) from the workers' snapshots: rates and counters summed,
    request rows tagged with the worker, the KV pools side by side, GPUs from the first worker (each sees all), history
    summed per second; "workers" holds each worker's own rate / counters. names: the served name; tags: per worker
    'r0 TP2 GPU 0,2'."""
    snaps = [s for s in snaps if s]
    if not snaps:
        return None
    s0 = snaps[0]
    rate = {k: sum((s.get("rate") or {}).get(k, 0) or 0 for s in snaps) for k in ("tok_s_1", "tok_s_10", "tok_s_60")}
    seq = sum((s.get("session") or {}).get("seq_steps", 0) for s in snaps)
    rate["tokens_per_step"] = sum((s.get("session") or {}).get("gen_tokens", 0) for s in snaps) / seq if seq else 0
    rate["step_ms"] = max((s.get("rate") or {}).get("step_ms", 0) or 0 for s in snaps)

    def tagged(rows, t):
        return [dict(x, label=f"[{t.split()[0]}] {x.get('label', '')}", worker=t.split()[0]) for x in rows or []]
    jobs, ended, recent = [], [], []
    for s, t in zip(snaps, tags):
        jobs += tagged(s.get("jobs"), t)
        ended += tagged(s.get("ended"), t)
        recent += tagged(s.get("recent"), t)
    recent.sort(key=lambda x: -(x.get("t") or 0))
    eng, off = {}, 0
    if any(s.get("engine") for s in snaps):
        eng = {"pool_tokens": 0, "max_context": 0, "slots": [], "conversations": [], "paused": 0,
               "archives": {}, "events": {}}
        for s, t in zip(snaps, tags):
            e = s.get("engine") or {}
            for sl in e.get("slots") or []:
                eng["slots"].append(dict(sl, off=(sl.get("off") or 0) + off, worker=t.split()[0]))
            for c in e.get("conversations") or []:
                eng["conversations"].append(dict(c, where=f"{t.split()[0]} {c.get('where', '')}"))
            off += e.get("pool_tokens") or 0
            eng["pool_tokens"] += e.get("pool_tokens") or 0
            eng["max_context"] = max(eng["max_context"], e.get("max_context") or 0)
            eng["paused"] += e.get("paused") or 0
            for k in ("read_tok_s", "read_win", "read_tokens", "read_s"):
                if k in e:
                    eng[k] = eng.get(k, 0) + e[k]
            for k in ("archives", "events"):
                for kk, v in (e.get(k) or {}).items():
                    if isinstance(v, (int, float)):
                        eng[k][kk] = eng[k].get(kk, 0) + v
    hist = {}
    for s in snaps:
        for b in s.get("history") or []:
            h = hist.setdefault(b["t"], {"t": b["t"], "dec": 0, "pre": 0, "active": 0, "queued": 0, "power": 0.0})
            for k in ("dec", "pre", "active", "queued"):
                h[k] += b.get(k) or 0
            h["power"] = max(h["power"], b.get("power") or 0)
    recs = [s.get("records") or {} for s in snaps]
    srecs = [s.get("session_records") or {} for s in snaps]

    def rec(rs, mine):
        return {"peak_tok_s": max([mine] + [r.get("peak_tok_s", 0) for r in rs]),
                "max_agents": max([r.get("max_agents", 0) for r in rs] or [0]),
                "longest_context": max([r.get("longest_context", 0) for r in rs] or [0])}
    workers = []
    for s, t in zip(snaps, tags):
        se = s.get("session") or {}
        workers.append({"worker": t, "tok_s_10": (s.get("rate") or {}).get("tok_s_10", 0),
                        "active": sum(1 for j in s.get("jobs") or [] if j.get("state") != "queued"),
                        "queued": sum(1 for j in s.get("jobs") or [] if j.get("state") == "queued"),
                        "requests": se.get("requests", 0), "gen_tokens": se.get("gen_tokens", 0),
                        "prompt_tokens": se.get("prompt_tokens", 0), "cached_tokens": se.get("cached_tokens", 0),
                        "pool_tokens": (s.get("engine") or {}).get("pool_tokens"),
                        "max_context": (s.get("engine") or {}).get("max_context")})
    # the dashboard's subtitle shows the name: the per-worker line rides on it
    line = " | ".join(f"{w['worker']}: {w['tok_s_10']:.0f} tok/s, {w['active']} active" for w in workers)
    out = {k: v for k, v in s0.items() if k not in ("jobs", "ended", "recent", "session", "global", "records",
                                                     "session_records", "engine", "history", "rate")}
    out.update(name=f"{names} · {line}", rate=rate, jobs=jobs, ended=ended, recent=recent[:12],
               session=_sum_counters([s.get("session") or {} for s in snaps]),
               records=rec(recs, peak), session_records=rec(srecs, peak), engine=eng,
               history=[hist[t] for t in sorted(hist)][-300:], workers=workers, time=max(s.get("time", 0) for s in snaps))
    g = _sum_counters([s.get("global") or {} for s in snaps])
    out["global"] = g
    out["gpus"] = s0.get("gpus") or []
    # review L2: the fields qetop / the dashboard read beyond the metrics core, over every worker
    lg = [s.get("loop_guard") for s in snaps if isinstance(s.get("loop_guard"), dict)]
    if lg:
        m = {k: sum(x.get(k) or 0 for x in lg) for k in lg[0] if isinstance(lg[0][k], (int, float))
             and not isinstance(lg[0][k], bool)}
        m["recent"] = sorted((r for x in lg for r in (x.get("recent") or [])), key=lambda r: r.get("t") or 0)
        out["loop_guard"] = dict(lg[0], **m)
    ag = [s.get("agents") for s in snaps if isinstance(s.get("agents"), dict)]
    if ag:
        out["agents"] = dict(ag[0], alarm=next((a["alarm"] for a in ag if a.get("alarm")), None))
    sc = [s.get("sched") for s in snaps if isinstance(s.get("sched"), dict)]
    if sc:
        out["sched"] = {k: sum(x.get(k) or 0 for x in sc) for k in sc[0]}
    out.pop("replica", None)
    return out


class Monitor:
    """[q4-mixrep] the router's monitoring port: the same endpoints as a single server (metrics.py), over the workers"""

    def __init__(self, rt):
        self.rt = rt
        self.e_last = {}      # review L7: last energy counter per worker process
        self.energy = 0.0     # energy over the router's life (deltas; a restarted worker starts its counter at 0)
        self.foreign = set()  # review M2: worker ports where another server answered

    def worker_port(self, i):
        return self.rt.args.metrics_port + 1 + i

    def mine(self, i, snap):
        """review M2: the snapshot is from this router's worker i (app.py puts {"id", "parent"} into a worker's stats);
        anything else on that port (another server) is left out and said once"""
        rep = snap.get("replica") if isinstance(snap, dict) else None
        ok = isinstance(rep, dict) and str(rep.get("id")) == str(i) and str(rep.get("parent")) == str(os.getpid())
        if not ok and i not in self.foreign:
            self.foreign.add(i)
            print(f"[replica] monitor: port {self.worker_port(i)} is not r{i}'s monitor (another server holds it?): "
                  f"r{i} left out of the monitor", flush=True)
        elif ok:
            self.foreign.discard(i)
        return ok

    def reset(self):
        """dashboard reset: only to ports that answer as this router's workers (review M2: never another server's)"""
        done = []
        for i in range(self.rt.n):
            try:
                s = json.loads(self.fetch(i, "/api/stats") or b"null")
            except Exception:
                continue
            if self.mine(i, s):
                self.fetch(i, "/api/reset", "POST")
                done.append(i)
        self.rt.peak = 0.0
        self.e_last, self.energy = {}, 0.0
        return done

    def add_energy(self, snaps_by_worker):
        """the GPUs' energy since the router's monitor started: per worker process the counter's growth (a restart
        resets it), the same GPUs seen by every worker: the largest growth of the round"""
        if not self.e_last:  # first look: the oldest worker's counter
            self.energy = max([e for _, e in snaps_by_worker] or [0.0])
            self.e_last = dict(snaps_by_worker)
            return self.energy
        inc = 0.0
        for key, e in snaps_by_worker:
            last = self.e_last.get(key)
            if last is not None:  # (a new process: from its next reading on)
                inc = max(inc, e - last if e >= last else e)
            self.e_last[key] = e
        self.energy += inc
        return self.energy

    def fetch(self, i, path, method="GET"):
        import urllib.request
        try:
            rq = urllib.request.Request(f"http://127.0.0.1:{self.worker_port(i)}{path}", method=method,
                                        data=b"" if method == "POST" else None)
            with urllib.request.urlopen(rq, timeout=3.0) as r:
                return r.read()
        except Exception:
            return None

    def snapshot(self):
        rt = self.rt
        snaps, tags, ekeys = [], [], []
        for i in range(rt.n):
            if not rt.up[i]:
                continue
            b = self.fetch(i, "/api/stats")
            try:
                s = json.loads(b)
            except Exception:
                continue
            if not self.mine(i, s):
                continue
            snaps.append(s)
            p = rt.procs[i] if rt.procs else None
            ekeys.append(((i, getattr(p, "pid", None)), (s.get("session") or {}).get("energy_j") or 0.0))
            tags.append(f"r{i} " + (f"TP{rt.sizes[i]} " if rt.sizes and rt.sizes[i] > 1 else "") + f"GPU {rt.cards[i]}")
        m = merge_stats(snaps, rt.args.served_name or "", tags, rt.peak)
        if m:
            m["session"]["energy_j"] = self.add_energy(ekeys)
            rt.peak = max(rt.peak, m["rate"]["tok_s_10"])
            m["records"]["peak_tok_s"] = max(m["records"]["peak_tok_s"], rt.peak)
            m["session_records"]["peak_tok_s"] = max(m["session_records"]["peak_tok_s"], rt.peak)
        return m

    def prometheus(self):
        import types
        import metrics
        m = self.snapshot()
        if not m:
            return ""
        txt = metrics.Metrics.prometheus(types.SimpleNamespace(snapshot=lambda: m))
        rows = []
        for name, key, help_, typ in (("decode_tokens_per_second", "tok_s_10", "decode rate per replica (10 s)", "gauge"),
                                      ("active_sequences", "active", "sequences running per replica", "gauge"),
                                      ("queued_requests", "queued", "requests waiting per replica", "gauge"),
                                      ("generated_tokens_total", "gen_tokens", "tokens generated per replica", "counter")):
            rows.append(f"# HELP qengine_replica_{name} {help_}\n# TYPE qengine_replica_{name} {typ}")
            for w in m["workers"]:
                v = round(w[key], 2) if isinstance(w[key], float) else w[key]
                rows.append(f'qengine_replica_{name}{{replica="{w["worker"].split()[0]}"}} {v}')
        return txt + "\n".join(rows) + "\n"

    def serve(self, host, port):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        me = self
        page = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard.html")  # (server/)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                b = body.encode() if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                if self.path.split("?")[0] == "/api/reset":
                    me.reset()
                    self._send(200, json.dumps({"ok": True}), "application/json")
                else:
                    self._send(404, "not found", "text/plain")

            def do_GET(self):
                p = self.path.split("?")[0]
                if p in ("/", "/dashboard"):
                    self._send(200, open(page, "rb").read(), "text/html; charset=utf-8")
                elif p == "/api/stats":
                    m = me.snapshot()
                    self._send(200 if m else 503, json.dumps(m or {"status": "loading"}), "application/json")
                elif p == "/metrics":
                    self._send(200, me.prometheus(), "text/plain; version=0.0.4")
                elif p == "/api/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while not me.rt.stopping:
                            m = me.snapshot()
                            if m:
                                self.wfile.write(f"data: {json.dumps(m)}\n\n".encode())
                                self.wfile.flush()
                            time.sleep(0.5)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self._send(404, "not found", "text/plain")

        try:
            srv = ThreadingHTTPServer((host, port), H)
        except OSError as ex:
            print(f"[replica] metrics: port {port} unavailable ({ex}); the workers' own monitors are on "
                  f"{', '.join(str(self.worker_port(i)) for i in range(self.rt.n))}", flush=True)
            return
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"monitoring: http://{host}:{port}/  (qetop, /api/stats, /metrics; all replicas; each replica's own: "
              f"{', '.join(f'r{i} :{self.worker_port(i)}' for i in range(self.rt.n))})", flush=True)


def build_router_app(rt: Router):
    import contextlib

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.get_running_loop().create_task(rt.supervise())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)
    add_auth(app)

    @app.get("/health")
    async def health():
        vdown = [i for i in range(rt.n) if rt.up[i] and not rt.vision_ok[i]]  # [i127-vision-oom]
        if rt.ready and all(rt.up) and not vdown:
            return {"status": "ok", "replicas": sum(rt.up)}
        if rt.ready and any(rt.up):  # (review M15: still serving, but say so)
            return {"status": "degraded", "replicas": sum(rt.up), "of": rt.n, "down": [i for i in range(rt.n) if not rt.up[i]],
                    "vision_down": vdown}
        return JSONResponse({"status": "loading" if not rt.ready else "down"}, status_code=503)

    @app.get("/")
    async def start(req: Request):   # (not a worker's: its ports are its own)
        return start_page(req, rt.args)

    @app.get("/replicas")
    async def replicas():
        return rt.status()

    async def proxy(req: Request, r, body, path, handoff=False, ctx_handoff=False):
        """handoff: [q4-mixrep] a worker that never got the request (connection refused / connect timeout) or answers
        503 returns None: the caller tries the next choice (review M1: never after the worker accepted it).
        ctx_handoff: a 400 context_length_exceeded returns CTX (a worker with a larger context exists, review H3)."""
        rt.load[r] += 1
        rt.served[r] += 1
        released = False

        def release():
            nonlocal released
            if not released:
                released = True
                rt.load[r] -= 1

        hdr = [(k, v) for k, v in req.headers.raw if k.lower() not in HOP_B]
        url = path + (("?" + req.url.query) if req.url.query else "")
        send = asyncio.ensure_future(rt.clients[r].send(rt.clients[r].build_request(req.method, url, headers=hdr,
                                                                                     content=body), stream=True))

        async def disconnected():  # (the body is read: the next receive() is the client's disconnect)
            while True:
                m = await req.receive()
                if m.get("type") == "http.disconnect":
                    return

        # review M8: a non-streamed reply sends its headers only at the end; until then the router waits in send(), so
        # the client's disconnect is watched here and closes the upstream request (the worker cancels the slot)
        disc = asyncio.ensure_future(disconnected())
        try:
            await asyncio.wait({send, disc}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not send.done():
                send.cancel()
            disc.cancel()
        if not send.done() or send.cancelled():
            release()
            return Response(status_code=499)
        try:
            up = send.result()
        except Exception as ex:
            release()
            if handoff and isinstance(ex, (httpx.ConnectError, httpx.ConnectTimeout)):
                print(f"[replica] r{r} unavailable ({ex!r}): the request goes to the next choice", flush=True)
                rt.served[r] -= 1
                return None
            return JSONResponse({"error": {"message": f"replica r{r} unavailable: {ex}", "type": "server_error"}},
                                status_code=502)
        if handoff and up.status_code == 503:
            release()
            rt.served[r] -= 1
            await up.aclose()
            print(f"[replica] r{r} answered 503: the request goes to the next choice", flush=True)
            return None
        rh = {k: v for k, v in up.headers.items() if k.lower() not in HOP and k.lower() not in ("date", "server")}
        if (ctx_handoff and up.status_code == 400 and up.headers.get("content-type", "").startswith("application/json")
                and int(up.headers.get("content-length") or 0) < (64 << 10)):
            raw = await up.aread()
            await up.aclose()
            release()
            if b"context_length_exceeded" in raw:
                rt.served[r] -= 1
                return CTX
            return Response(content=raw, status_code=400, headers=rh)
        sse = up.headers.get("content-type", "").startswith("text/event-stream")

        async def relay():
            try:
                async for chunk in up.aiter_raw():
                    yield chunk
            except httpx.HTTPError as ex:  # review M15: the worker died mid-reply: an error the client can see
                print(f"[replica] r{r}: reply cut ({ex!r})", flush=True)
                if sse:
                    yield ("data: " + json.dumps({"error": {"message": f"replica r{r} failed mid-reply; retry the request",
                                                            "type": "server_error"}}) + "\n\n").encode()
            finally:
                release()
                await up.aclose()

        return StreamingResponse(relay(), status_code=up.status_code, headers=rh, background=BackgroundTask(release))

    async def routed(req: Request, path):
        body = await req.body()
        if not rt.ready:
            return JSONResponse({"error": {"message": "loading", "type": "server_error"}}, status_code=503)
        try:  # (review L16: a body of hundreds of KB is parsed off the event loop, so the streams keep flowing)
            chain = (prefix_chain(json.loads(body)) if len(body) < (256 << 10)
                     else await asyncio.to_thread(lambda: prefix_chain(json.loads(body))))
        except Exception:
            chain = []  # (the replica answers the bad request)
        image = IMAGE_PART.search(body) is not None
        tried, handed, ctx_done = [], False, False
        while True:
            r, why = rt.route(chain, image=image, skip=tried)
            if r is None:
                if tried:  # (the last refusal: as a single server would answer)
                    return JSONResponse({"error": {"message": f"replica r{tried[-1]} unavailable", "type": "server_error"}},
                                        status_code=503)
                return JSONResponse({"error": {"message": "no replica is serving", "type": "server_error"}}, status_code=503)
            if LOG_ROUTES or why.startswith("move") or tried:
                print(f"[replica] {path} -> r{r}: {why}; in flight {rt.load}", flush=True)
            # [q4-mixrep] one hand-over to the next choice (only when another worker serves: a lone worker's own error
            # reaches the client as before); one more for a context the worker does not have
            other = not handed and any(rt.up[x] for x in range(rt.n) if x != r)
            mp = rt.max_prompt or [float("inf")] * rt.n
            bigger = not ctx_done and any(rt.up[x] and mp[x] > mp[r] for x in range(rt.n) if x != r)
            rt.remember(chain, r)  # (before the reply: parallel requests sharing the prefix follow it)
            out = await proxy(req, r, body, path, handoff=other, ctx_handoff=bigger)
            if out is not None and out is not CTX:
                return out
            rt.forget(chain, r)  # review L3: the refusing worker holds nothing of it
            if why.startswith("new"):
                rt.newconv[r] -= 1
            if out is CTX:  # review H3: only workers with a larger context; the limits are read again (L1)
                ctx_done = True
                print(f"[replica] r{r}: context_length_exceeded: the request goes to a worker with a larger context",
                      flush=True)
                asyncio.ensure_future(rt.read_limits(r))
                tried += [x for x in range(rt.n) if mp[x] <= mp[r] and x not in tried]
            else:
                handed = True
                tried.append(r)
    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        return await routed(req, "/v1/chat/completions")

    @app.post("/v1/messages")
    async def messages(req: Request):
        return await routed(req, "/v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await req.body()
        alive = [x for x in range(rt.n) if rt.up[x]] or [0]
        if IMAGE_PART.search(body):  # [i127-vision-oom] (image tokens are counted by the encoder)
            alive = [x for x in alive if rt.vision_ok[x]] or alive
        return await proxy(req, min(alive, key=lambda x: rt.load[x]), body, "/v1/messages/count_tokens")

    async def summed(req: Request, path):  # review L14: what the server serves as a whole
        alive = [x for x in range(rt.n) if rt.up[x]]
        if not alive:
            return JSONResponse({"status": "loading"}, status_code=503)
        outs = []
        for x in alive:
            try:
                r = await rt.clients[x].get(path, headers=auth_headers(), timeout=10.0)
                outs.append((x, r.json()))
            except Exception:
                pass
        if not outs:
            return JSONResponse({"error": {"message": "no replica answered", "type": "server_error"}}, status_code=502)
        return merge_limits(outs, path, rt)

    @app.get("/v1/models")
    async def models(req: Request):
        return await summed(req, "/v1/models")

    @app.get("/props")
    async def props(req: Request):
        return await summed(req, "/props")

    @app.api_route("/{path:path}", methods=["GET", "POST", "HEAD", "OPTIONS"])
    async def other(req: Request, path: str):  # /v1/models, /props, /v1/steering, ...: the first serving replica
        body = await req.body()
        alive = [x for x in range(rt.n) if rt.up[x]]
        if not alive:
            return JSONResponse({"status": "loading"}, status_code=503)
        return await proxy(req, alive[0], body, "/" + path)

    return app


def _pdeathsig():
    """In a worker: end with SIGTERM when the router dies (no orphaned engine holding a card)."""
    if IS_WIN:  # [win] a thread waits on the router's process handle and ends this worker with it
        par = env_str("QE_REPLICA_PARENT")
        if not par:
            return
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, int(par))  # SYNCHRONIZE
        if not h:
            os._exit(1)
        def wait():
            k32.WaitForSingleObject(ctypes.c_void_p(h), 0xFFFFFFFF)
            os._exit(1)
        threading.Thread(target=wait, daemon=True).start()
        return
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        return
    par = env_str("QE_REPLICA_PARENT")
    if par and os.getppid() != int(par):
        os.kill(os.getpid(), signal.SIGTERM)


def main(args, sizes, why=""):
    rt = Router(args, sizes)
    n = rt.n
    if rt.mixed:  # [q4-mixrep]
        parts = [f"r{i} " + (f"TP{len(g)} on GPUs {', '.join(g)}" if len(g) > 1 else f"one card on GPU {g[0]}")
                 for i, g in enumerate(rt.groups)]
        print(f"[replica] mixed replica set{f' ({why})' if why else ''}: {'; '.join(parts)} behind port {args.port}"
              + (f" ({rt.pick_why})" if rt.pick_why else ""), flush=True)
        print(f"[replica] placement: by estimated time to the first token (uncached tokens / prefill rate "
              f"{'/'.join(f'{x:,.0f}' for x in PF_TPS)} tok/s + {LOAD_S:g} s x in flight / weight, weights "
              f"{':'.join(f'{w:g}' for w in rt.weight)}): short new conversations fill r0 first, a conversation stays "
              f"where its cache is unless another worker is {MOVE_S:g} s faster; prompts above a worker's context go to "
              f"a larger one; --replicas 0: tensor parallel over all {sum(rt.sizes)} cards", flush=True)
    else:
        print(f"[replica] replica mode: {n} one-card engines on GPUs {', '.join(rt.cards)} behind port {args.port} "
              f"(--replicas 0: tensor parallel over the cards)", flush=True)
    for flag, what in (("--split", "per-card split of one engine"), ("--vision-device", "encoder card")):  # review L6
        if any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:]) and (flag != "--split" or shares(getattr(args, "given", {}).get("split"))):   # (--split 2+1: that is this)
            print(f"[replica] {flag} ignored: the {what} does not apply to the workers (each uses its own cards; the "
                  f"encoder goes on a worker's last card)", flush=True)
    rt.spawn()
    if args.metrics_port:  # [q4-mixrep] one monitor for the whole server on the usual port
        Monitor(rt).serve(args.metrics_host, args.metrics_port)

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            # review M9: the workers hear it at once (their stop_requests ends the open replies, then they save and
            # exit); before, uvicorn drained every in-flight generation first and a supervisor's kill could come first
            if not rt.stopping:
                rt.stopping = True
                rt.signal_workers()
            super().handle_exit(sig, frame)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: None)
    try:
        rt.server = Server(uvicorn.Config(build_router_app(rt), host=args.host, port=args.port, log_level="warning"))
        rt.server.run()
    finally:
        rt.stop_workers()
    print(f"[replica] stopped: {json.dumps(rt.status())}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rt.exit_code)
