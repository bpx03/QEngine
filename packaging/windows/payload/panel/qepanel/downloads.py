"""Model downloads from Hugging Face: file list, sizes and hashes from huggingface_hub (pinned to one revision), the
bytes by HTTP range requests, so a download shows progress and speed, can be paused / cancelled at any moment and
resumes where it stopped (also after a restart or a lost connection). Every file is checked (SHA-256 for large files,
the git blob hash for small ones) before it gets its final name.

State per model in <data>/downloads.json: repo, revision, folder, files {name: {size, sha256|blob}}, state.
Partial files: <folder>/<name>.part. Requests go only to the Hugging Face hub; nothing about the machine is sent.
"""
import collections
import hashlib
import os
import shutil
import threading
import time
import urllib.error
import urllib.request

from . import hw
from .util import data_dir, read_json, version, write_json

CHUNK = 1 << 20
READ = 256 << 10
_lock = threading.RLock()
_jobs = {}            # model id -> Job (running or finished in this session)


def _state_path():
    return os.path.join(data_dir(), "downloads.json")


def load_states():
    """Per model: the saved record (without its file list), overlaid with the live job of this session."""
    with _lock:
        st = read_json(_state_path(), {}) or {}
        out = {}
        for mid, rec in st.items():
            rec = dict(rec)
            rec["fileCount"] = len(rec.pop("files", {}) or {})
            live = _jobs.get(mid)
            if rec.get("state") == "running" and not (live and live.thread.is_alive()):
                rec["state"] = "paused"       # the panel was closed during the download
            out[mid] = rec
        for mid, job in _jobs.items():
            if mid in out and job.thread.is_alive():
                out[mid].update(job.public())
        return out


def _save(mid, rec):
    with _lock:
        st = read_json(_state_path(), {}) or {}
        if rec is None:
            st.pop(mid, None)
        else:
            st[mid] = rec
        write_json(_state_path(), st)


def _record(mid):
    with _lock:
        return (read_json(_state_path(), {}) or {}).get(mid)


def _hf_api():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import HfApi
    return HfApi(headers={"user-agent": "qengine-panel/%s" % version()})


def _lfs_sha(sib):
    lfs = getattr(sib, "lfs", None)
    if not lfs:
        return None
    return getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)


def remote_manifest(repo, revision=None):
    """(revision sha, {file: {size, sha256 | blob}}) of a repo at a revision (None = the newest)."""
    info = _hf_api().model_info(repo, revision=revision, files_metadata=True)
    files = {}
    for s in info.siblings:
        if s.rfilename in (".gitattributes",) or s.rfilename.endswith("/.gitattributes"):
            continue
        sha = _lfs_sha(s)
        files[s.rfilename] = {"size": int(s.size or 0), "sha256": sha} if sha else {"size": int(s.size or 0),
                                                                                     "blob": s.blob_id}
    return info.sha, files


def model_manifest(model, folder):
    """remote_manifest of a model and of the repositories that belong to it (models.json "with": hfRepo, revision, suffix). The files of
    those lie beside the model's folder, in <folder><suffix>: "../<folder><suffix>/<file>", each with its own repo and revision."""
    rev, files = remote_manifest(model["hfRepo"], model.get("revision"))
    for w in model.get("with") or []:
        r, more = remote_manifest(w["hfRepo"], w.get("revision"))
        beside = os.path.basename(os.path.normpath(folder)) + w["suffix"]
        files.update({"../%s/%s" % (beside, n): dict(f, repo=w["hfRepo"], revision=r, file=n) for n, f in more.items()})
    return rev, files


def _folders(folder, files):
    """{folder: its files}: the model's folder, and those beside it that hold files of the same download"""
    out = {folder: []}
    for n in files:
        if n.startswith("../"):
            _, d, rest = n.split("/", 2)
            out.setdefault(os.path.join(os.path.dirname(os.path.normpath(folder)), d), []).append(rest)
        else:
            out[folder].append(n)
    return out


def file_url(repo, revision, name):
    from huggingface_hub import hf_hub_url
    return hf_hub_url(repo, name, revision=revision)


def _hasher(meta):
    if meta.get("sha256"):
        return hashlib.sha256()
    h = hashlib.sha1()
    h.update(b"blob %d\0" % meta["size"])
    return h


def _digest_ok(meta, h):
    return h.hexdigest() == (meta.get("sha256") or meta.get("blob"))


class Job:
    def __init__(self, model, folder, revision, files, old_files=None):
        self.mid, self.repo, self.folder = model["id"], model["hfRepo"], folder
        self.revision, self.files, self.old_files = revision, files, old_files or {}
        self.total = sum(f["size"] for f in files.values())
        self.done = 0
        self.state = "running"
        self.phase = ""
        self.error = ""
        self.speed = 0.0
        self.samples = collections.deque(maxlen=64)     # (time, bytes done) of recent reads: the shown speed
        self.current = ""
        self.stop_flag = threading.Event()
        self.discard = False
        self.thread = threading.Thread(target=self.run, daemon=True, name="dl-" + self.mid)

    def _speed(self):
        now = time.time()
        recent = [x for x in self.samples if now - x[0] <= 4.0]
        if self.state != "running" or len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.2:
            return 0.0
        return (recent[-1][1] - recent[0][1]) / max(now - recent[0][0], 0.2)

    def public(self):
        self.speed = self._speed()
        return {"state": self.state, "phase": self.phase, "error": self.error, "doneBytes": self.done,
                "totalBytes": self.total, "doneGB": round(self.done / 1e9, 2), "speedMBs": round(self.speed / 1e6, 1),
                "current": self.current, "revision": self.revision, "folder": self.folder, "repo": self.repo}

    def _persist(self, state):
        rec = {"repo": self.repo, "revision": self.revision, "folder": self.folder, "files": self.files,
               "state": state, "doneBytes": self.done, "totalBytes": self.total, "doneGB": round(self.done / 1e9, 2),
               "error": self.error, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        if state == "done":
            rec["completed"] = rec["updated"]
        _save(self.mid, rec)

    # ---- the worker
    def run(self):
        try:
            os.makedirs(self.folder, exist_ok=True)
            self._persist("running")
            throttle = float(os.environ.get("QE_PANEL_DL_THROTTLE_KBPS", "0") or 0) * 1000
            order = sorted(self.files, key=lambda n: self.files[n]["size"])   # small files first: config visible early
            done_before = 0
            for name in order:
                if self.stop_flag.is_set():
                    break
                meta = self.files[name]
                self.current = name
                final = os.path.join(self.folder, *name.split("/"))
                if self._already_have(name, meta, final):
                    done_before += meta["size"]
                    self.done = done_before
                    continue
                self._fetch(name, meta, final, done_before, throttle)
                if self.stop_flag.is_set():
                    break
                done_before += meta["size"]
                self.done = done_before
            if self.stop_flag.is_set():
                if self.discard:
                    self._remove_partials()
                    self.state = "cancelled"
                    _save(self.mid, None)
                else:
                    self.state = "paused"
                    self._persist("paused")
                return
            # files of the previous revision that the new one no longer has (update): removed; other files stay
            for name in self.old_files:
                if name not in self.files:
                    p = os.path.join(self.folder, *name.split("/"))
                    if os.path.isfile(p):
                        os.remove(p)
            self.state, self.phase, self.current, self.speed = "done", "", "", 0.0
            self._persist("done")
        except Exception as e:          # network, disk, hash: shown to the user, resumable
            self.state = "error"
            self.error = _plain_error(e)
            self.speed = 0.0
            self._persist("error")

    def _already_have(self, name, meta, final):
        if not os.path.isfile(final) or os.path.getsize(final) != meta["size"]:
            return False
        old = self.old_files.get(name)
        if old and (old.get("sha256") or old.get("blob")) == (meta.get("sha256") or meta.get("blob")):
            return True          # unchanged since the last finished download
        self.phase = "checking %s" % name
        h = _hasher(meta)
        with open(final, "rb") as f:
            for b in iter(lambda: f.read(CHUNK * 8), b""):
                if self.stop_flag.is_set():
                    return False
                h.update(b)
        self.phase = ""
        return _digest_ok(meta, h)

    def _fetch(self, name, meta, final, base, throttle):
        part = final + ".part"
        os.makedirs(os.path.dirname(final), exist_ok=True)
        h = _hasher(meta)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > meta["size"]:
            os.remove(part)
            have = 0
        if have:
            self.phase = "checking the partial file"
            with open(part, "rb") as f:
                left = have
                while left:
                    b = f.read(min(CHUNK * 8, left))
                    if not b:
                        break
                    h.update(b)
                    left -= len(b)
                    if self.stop_flag.is_set():
                        return
        self.phase = ""
        url = file_url(meta.get("repo") or self.repo, meta.get("revision") or self.revision, meta.get("file") or name)
        tries = 0
        while have < meta["size"]:
            req = urllib.request.Request(url, headers={"User-Agent": "qengine-panel/%s" % version()})
            if have:
                req.add_header("Range", "bytes=%d-" % have)
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if have and r.status != 206:      # the server ignored the range: start the file again
                        have = 0
                        h = _hasher(meta)
                        open(part, "wb").close()
                    with open(part, "ab") as out:
                        t0 = time.time()
                        got0 = have
                        while True:
                            if self.stop_flag.is_set():
                                return
                            b = r.read(READ)
                            if not b:
                                break
                            out.write(b)
                            h.update(b)
                            have += len(b)
                            self.done = base + have
                            self.samples.append((time.time(), self.done))
                            if throttle:
                                lag = (have - got0) / throttle - (time.time() - t0)
                                if lag > 0:
                                    time.sleep(min(lag, 1.0))
                tries = 0
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                    raise
                tries += 1
                if tries > 5:
                    raise
                self.phase = "connection lost, retrying (%d of 5)" % tries
                for _ in range(int(2 ** tries)):
                    if self.stop_flag.is_set():
                        return
                    time.sleep(1)
                self.phase = ""
                continue
            if have < meta["size"]:
                tries += 1
                if tries > 5:
                    raise IOError("the download of %s keeps stopping early" % name)
        if not _digest_ok(meta, h):
            os.remove(part)
            raise IOError("%s did not match its checksum (removed; press Resume to fetch it again)" % name)
        os.replace(part, final)

    def _remove_partials(self):
        for name in self.files:
            p = os.path.join(self.folder, *name.split("/")) + ".part"
            if os.path.exists(p):
                os.remove(p)
        rec = _record(self.mid)
        if not (rec and rec.get("state") == "done"):
            # nothing finished from an earlier download: the folder goes too if only our files are in it
            for d, names in _folders(self.folder, self.files).items():
                _remove_tree_if_ours(d, names)


def _remove_tree_if_ours(folder, files):
    if not os.path.isdir(folder):
        return
    ours = {os.path.normcase(os.path.join(folder, *n.split("/"))) for n in files}
    for dp, _, fns in os.walk(folder):
        for fn in fns:
            p = os.path.normcase(os.path.join(dp, fn))
            if p not in ours and not p.endswith(".part"):
                return              # a file we did not write: keep the folder
    shutil.rmtree(folder, ignore_errors=True)


def _plain_error(e):
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return "Hugging Face refused the download (HTTP %d). The model may need you to accept its terms on its " \
                   "Hugging Face page." % e.code
        if e.code == 404:
            return "The file is no longer on Hugging Face (HTTP 404). Check for a model update."
        return "Hugging Face answered HTTP %d. Try again later." % e.code
    if isinstance(e, urllib.error.URLError):
        return "No connection to Hugging Face (%s). Check the internet connection, then press Resume." % e.reason
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
        return "The disk is full. Free some space or choose another models folder, then press Resume."
    return str(e) or e.__class__.__name__


# ---------------------------------------------------------------- the panel's calls
def start(model, folder, update=False):
    """Start or resume a download (update=True: move a finished model to the newest revision)."""
    with _lock:
        j = _jobs.get(model["id"])
        if j and j.thread.is_alive():
            return {"ok": False, "error": "This model is already downloading."}
        rec = _record(model["id"])
        old_files = {}
        if rec and rec.get("state") == "done" and not update:
            return {"ok": False, "error": "This model is already downloaded."}
        if rec and rec.get("state") == "done" and update:
            old_files = rec.get("files", {})
            revision, files = model_manifest(model, folder)
        elif rec and rec.get("revision") and rec.get("state") in ("paused", "error", "running"):
            revision, files = rec["revision"], rec["files"]          # resume the same revision
            folder = rec.get("folder") or folder
        else:
            revision, files = model_manifest(model, folder)   # (models.json may pin a revision)
        need = sum(f["size"] for n, f in files.items() if not _complete_on_disk(folder, n, f, old_files))
        partial = sum(os.path.getsize(os.path.join(folder, *n.split("/")) + ".part") for n in files
                      if os.path.exists(os.path.join(folder, *n.split("/")) + ".part"))
        need_gb = (need - partial) / 1e9
        free = hw.free_gb_at(folder)
        if free is not None and free < need_gb + 1:
            return {"ok": False, "error": "Not enough disk space in %s: the download needs %.1f GB, %.1f GB are free."
                                          % (folder, need_gb + 1, free)}
        j = Job(model, folder, revision, files, old_files)
        _jobs[model["id"]] = j
        j.thread.start()
        return {"ok": True}


def _complete_on_disk(folder, name, meta, old_files):
    p = os.path.join(folder, *name.split("/"))
    old = old_files.get(name)
    return (os.path.isfile(p) and os.path.getsize(p) == meta["size"] and old is not None and
            (old.get("sha256") or old.get("blob")) == (meta.get("sha256") or meta.get("blob")))


def stop(mid, discard=False):
    with _lock:
        j = _jobs.get(mid)
        if j and j.thread.is_alive():
            j.discard = discard
            j.stop_flag.set()
            j.thread.join(timeout=30)
            return {"ok": True}
        if discard:
            rec = _record(mid)
            if rec and rec.get("state") != "done":
                j = Job({"id": mid, "hfRepo": rec["repo"]}, rec["folder"], rec["revision"], rec["files"])
                j._remove_partials()
                _save(mid, None)
                return {"ok": True}
        return {"ok": False, "error": "No download of this model is running."}


def delete(mid, folder):
    with _lock:
        j = _jobs.get(mid)
        if j and j.thread.is_alive():
            return {"ok": False, "error": "Stop the download first."}
        rec = _record(mid) or {}
        ours = rec.get("folder") and os.path.normcase(os.path.abspath(rec["folder"])) == os.path.normcase(os.path.abspath(folder))
        for d in _folders(folder, (rec.get("files") or {}) if ours else {}):
            if os.path.isdir(d):
                shutil.rmtree(d)
        _save(mid, None)
        _jobs.pop(mid, None)
        return {"ok": True}


def busy():
    with _lock:
        return [m for m, j in _jobs.items() if j.thread.is_alive()]


def check_update(mid, pinned=None):
    """For a finished download with a known revision: (newer revision or None, bytes to fetch). pinned: the revision that
    models.json names for the model; then only that one counts as newer."""
    rec = _record(mid)
    if not rec or rec.get("state") != "done" or not rec.get("revision"):
        return None, 0
    if pinned and pinned == rec["revision"]:
        return None, 0
    rev, files = remote_manifest(rec["repo"], pinned)
    if rev == rec["revision"]:
        return None, 0
    old = rec.get("files", {})
    size = sum(f["size"] for n, f in files.items()
               if (old.get(n, {}).get("sha256") or old.get(n, {}).get("blob")) != (f.get("sha256") or f.get("blob")))
    return rev, size
