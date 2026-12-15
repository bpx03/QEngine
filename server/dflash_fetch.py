"""27B DFlash2 block drafter without manual steps: find or fetch the drafter checkpoint.

The drafter is the W4A16 build syvai/Qwen3.8-27B-DFlash2-W4A16 (Apache-2.0; GPTQ requantization of
incoai/Qwen3.8-27B-DFlash2, Apache-2.0), revision pinned below, one file (model.safetensors, 1.28 GB) checked against
its pinned sha256. The engine looks for it in this order: QE_DFLASH (a directory or the file), <model>/dflash2, a
sibling directory Qwen3.8-27B-DFlash2; when none exists the server fetches it once into $QE_DFLASH_DIR, else
$QE_DISK_CACHE/dflash2, else ~/.cache/qengine/dflash2 (Docker: the qengine-cache volume) and passes it as QE_DFLASH.

Never stops the start: QE_DRAFTER=mtp (nothing fetched), QE_FETCH_ASSETS=0, no network or a failed check logs one line
and the engine drafts with MTP only. The download runs in a thread; the start waits at most QE_FETCH_WAIT_S (120 s), a
later finish is used from the next start. QE_DFLASH_URL overrides the source URL (a mirror; the sha256 pin still
applies). Dependency-free (hashlib, urllib).

[q4-dfl-fetch] Qwen4-35B-A3B (kind "q35"): its drafter RadixArk/Qwen4-35B-A3B-Dflash2 (0.79 GB, revision + sha256 pinned)
the same way, with the Qwen4 engine's own lookup (FLASH_DFLASH_MODEL alone when set, a file; else
<model>/dflash2/model.safetensors, else the sibling Qwen4-35B-A3B-DFlash2/model.safetensors), the cache subdirectory
dflash2-q35, the mirror FLASH_DFLASH_URL and the off-switch FLASH_DFLASH=0 (QE_DRAFTER / QE_MTP_FILE are 27B knobs).
The start waits for the download only where the engine will load the drafter by default (cards with the free memory of
its non-small mode, or FLASH_DFLASH=1 set); else it downloads in the background for a later start."""
import hashlib
import json
import os
import threading
import time
import urllib.request

from qe_env import env_int, env_str, fetch_open, set_env

# [q4-dfl-fetch] per-model drafters: "q27" (the 27B, as before) and "q35" (Qwen4-35B-A3B: until now found only when the
# user downloaded it by hand into <model>/dflash2 or a sibling dir; a model fetched from its HF repo alone ran MTP only)
REPO = "syvai/Qwen3.8-27B-DFlash2-W4A16"
REVISION = "4d30ec736ffc6b8688dc2ae2b502d9b48bdec279"
FILE = {"name": "model.safetensors", "size": 1280633960,
        "sha256": "ec26996e6a0745ab5edb857117220ce1e219ad524f71e6e149b703804947d8e7"}
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE['name']}"
LICENSE_NOTE = f"DFlash2 drafter {REPO}@{REVISION[:8]} (Apache-2.0; base incoai/Qwen3.8-27B-DFlash2, Apache-2.0)"
TIMEOUT = 30
SIBLING = "Qwen3.8-27B-DFlash2"
SPECS = {
    "q27": {"repo": REPO, "revision": REVISION, "file": FILE, "url": URL, "note": LICENSE_NOTE, "sibling": SIBLING,
            "env": "QE_DFLASH", "mtp": "model_mtp.safetensors", "sub": "dflash2", "url_env": "QE_DFLASH_URL"},
    "q35": {"repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
            "file": {"name": "model.safetensors", "size": 790326352,
                     "sha256": "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"},
            "note": "DFlash2 drafter RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55", "sibling": "Qwen4-35B-A3B-DFlash2",
            "env": "FLASH_DFLASH_MODEL", "mtp": "mtp.safetensors", "sub": "dflash2-q35", "url_env": "FLASH_DFLASH_URL"},
}
SPECS["q35"]["url"] = (f"https://huggingface.co/{SPECS['q35']['repo']}/resolve/{SPECS['q35']['revision']}/"
                       f"{SPECS['q35']['file']['name']}")


def _log(msg):
    print(f"[server] DFlash2: {msg}", flush=True)


def cache_dir(env=None, kind="q27"):
    env = os.environ if env is None else env
    sub = SPECS[kind]["sub"]
    d = (env.get("QE_DFLASH_DIR") or "").strip()
    if d and kind != "q27":
        d = os.path.join(d, sub)  # (a shared QE_DFLASH_DIR keeps the two drafters apart)
    if not d:
        d = (env.get("QE_DISK_CACHE") or "").strip()
        d = os.path.join(d, sub) if d else "~/.cache/qengine/" + sub
    return os.path.abspath(os.path.expanduser(d))


def _local(model_dir, kind="q27"):
    """The engine's own lookup (its env, <model>/dflash2, sibling): the first that exists, else None."""
    sp = SPECS[kind]
    m = os.path.abspath(model_dir).rstrip("/")
    if kind == "q35":  # the Qwen4 engine: FLASH_DFLASH_MODEL alone when set (a file); else the two file paths
        user = (env_str(sp["env"]) or "").strip()
        if user:
            if os.path.isfile(user):
                return user
            f = os.path.join(user, sp["file"]["name"])
            if os.path.isdir(user) and os.path.isfile(f):  # (a directory: its model.safetensors, handed on as the file)
                set_env(sp["env"], f)
                return f
            return None
        for f in (os.path.join(m, "dflash2", sp["file"]["name"]), os.path.join(os.path.dirname(m), sp["sibling"], sp["file"]["name"])):
            if os.path.isfile(f):
                return f
        return None
    for c in [(env_str(sp["env"]) or "").strip(), os.path.join(m, "dflash2"), os.path.join(os.path.dirname(m), sp["sibling"])]:
        if not c:
            continue
        for f in (c, os.path.join(c, sp["file"]["name"])):
            if os.path.isfile(f):
                return f
    return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_marker(path, kind="q27"):
    """the sha256-ok marker, atomically; a read-only cache only costs a re-hash at the next start (review M6)"""
    try:
        st = os.stat(path)
        tmp = f"{path}.ok.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"sha256": SPECS[kind]["file"]["sha256"], "size": st.st_size, "mtime": st.st_mtime}, f)
        os.replace(tmp, path + ".ok")
    except OSError:
        pass


def _verified(path, kind="q27"):
    """The cached file passes its sha256 check (a marker with its size and mtime, so a start does not hash the file)."""
    F = SPECS[kind]["file"]
    try:
        st = os.stat(path)
        d = json.load(open(path + ".ok"))
        if d.get("sha256") == F["sha256"] and d.get("size") == st.st_size == F["size"] and d.get("mtime") == st.st_mtime:
            return True
    except (OSError, ValueError):
        pass
    try:
        ok = os.path.getsize(path) == F["size"] and _sha256(path) == F["sha256"]
    except OSError:
        return False
    if ok:
        _write_marker(path, kind)
    return ok


def _fetch(cache, out, res, kind="q27"):
    sp = SPECS[kind]
    FILE = sp["file"]  # (this drafter's file)
    try:
        url = (env_str(sp["url_env"]) or "").strip() or sp["url"]
        os.makedirs(cache, exist_ok=True)
        tmp = os.path.join(cache, f".{FILE['name']}.{os.getpid()}.part")
        try:
            _log(f"downloading the drafter ({FILE['size'] / 1e9:.2f} GB) from {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "qengine-dflash2"})
            got, h = 0, hashlib.sha256()
            with fetch_open(req, TIMEOUT) as r, open(tmp, "wb") as f:  # (ENV_LOCK, review FX11-L1)
                total = int(r.headers.get("Content-Length") or 0)
                if total and total != FILE["size"]:
                    raise IOError(f"{total} bytes offered, {FILE['size']} expected")
                while True:
                    b = r.read1(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    got += len(b)
                    if got > FILE["size"]:
                        raise IOError(f"more than the {FILE['size']} bytes expected")
            if got != FILE["size"]:
                raise IOError(f"got {got} of {FILE['size']} bytes")
            if h.hexdigest() != FILE["sha256"]:
                raise ValueError(f"sha256 mismatch ({h.hexdigest()[:12]}... != {FILE['sha256'][:12]}...), file discarded")
            os.replace(tmp, out)
            _write_marker(out, kind)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        if res.get("late"):
            _log(f"downloaded to {out} (sha256 ok): used from the next start")
    except Exception as ex:
        res["err"] = ex
        if res.get("late"):
            _log(f"background download failed ({type(ex).__name__}: {ex})")


def _big_cards(devices):
    """[q4-dfl-fetch] (review M2) every selected card has the free memory of the Qwen4 engine's non-small mode (1 card
    16 GiB, 2+ cards 9.4 GiB each: flash_pp small_card), so it loads the drafter by default; None when unknown"""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        free = {int(a): float(b) for a, b in (l.split(",") for l in out.strip().splitlines() if "," in l)}
        sel = [int(x) for x in str(devices or "").replace(" ", "").split(",") if x.strip().isdigit()] or sorted(free)
        need = 16 * 1024 if len(sel) == 1 else 9.4 * 1024
        return bool(sel) and all(free.get(d, 0) >= need for d in sel)
    except Exception:
        return None


def resolve(model_dir, kind="q27", devices=None, wait=None, fetch=True):
    """Sets the engine's drafter env (27B: QE_DFLASH, Qwen4: FLASH_DFLASH_MODEL) to a usable checkpoint when the engine
    would find none; never raises, never stops the start."""
    sp = SPECS[kind]
    FILE = sp["file"]
    try:
        drafter = (env_str("QE_DRAFTER") or "auto").strip().lower() if kind == "q27" else "auto"  # (review L2: 27B knob)
        if drafter == "mtp":
            return None
        if kind == "q35" and env_int("FLASH_DFLASH", 1) == 0:  # (the Qwen4 engine's own off-switch: nothing to fetch)
            return None
        if kind == "q35" and wait is None:  # (review M2) wait only where the engine loads it by default
            wait = bool(env_str("FLASH_DFLASH")) or bool(_big_cards(devices))
        p = _local(model_dir, kind)
        if p:
            return p
        user = (env_str(sp["env"]) or "").strip()
        if user:  # the user's path is kept (the engine reports it missing and drafts with MTP), never replaced (review L7)
            _log(f"{sp['env']}={user} does not exist: MTP drafts (nothing fetched)")
            return None
        mtp = ((env_str("QE_MTP_FILE") or "").strip() if kind == "q27" else "") or os.path.join(model_dir, sp["mtp"])
        if not os.path.isfile(mtp):  # the drafter runs only next to an MTP head
            return None
        cache = cache_dir(kind=kind)
        out = os.path.join(cache, FILE["name"])
        if os.path.isfile(out):
            if _verified(out, kind):
                set_env(sp["env"], out)
                return out
            _log(f"cached {out} fails its sha256 check: fetched again")
            try:
                os.remove(out)
            except OSError:
                pass
        if not fetch:  # (a replica worker: its router fetched once, review M1)
            return None
        if env_int("QE_FETCH_ASSETS", 1) == 0 or (env_str("HF_HUB_OFFLINE") or "").strip().lower() in ("1", "true", "yes", "on"):
            _log(f"not in {cache} and downloads are off (QE_FETCH_ASSETS=0 / HF_HUB_OFFLINE): MTP drafts only")
            return None
        try:  # temporary files of a start killed mid-download (older than an hour)
            for f in os.listdir(cache):
                q = os.path.join(cache, f)
                if f.endswith(".part") and time.time() - os.path.getmtime(q) > 3600:
                    os.remove(q)
        except OSError:
            pass
        res = {}
        t = threading.Thread(target=_fetch, args=(cache, out, res, kind), daemon=True)
        t.start()
        if wait is False:  # (review M2) a small-card / unknown layout start does not wait for a file it may not load
            res["late"] = True
            _log(f"downloading in the background into {cache}: used from the next start where the engine loads the drafter")
            return None
        wait = max(0, env_int("QE_FETCH_WAIT_S", 120))
        t.join(wait)
        if t.is_alive():
            res["late"] = True
            _log(f"still downloading after {wait} s (QE_FETCH_WAIT_S): MTP drafts for this start, the drafter is used from "
                 f"the next start ({cache})")
            return None
        if res.get("err"):
            _log(f"fetch failed ({type(res['err']).__name__}: {res['err']}): MTP drafts only; by hand: "
                 f"curl -L -o {out} {sp['url']} (sha256 {FILE['sha256'][:16]}...)")
            return None
        _log(f"{sp['note']}: {out}")
        set_env(sp["env"], out)
        return out
    except Exception as ex:  # never a stop
        _log(f"lookup failed ({type(ex).__name__}: {ex}): MTP drafts only")
        return None
