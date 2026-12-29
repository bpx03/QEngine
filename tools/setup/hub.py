"""Models from Hugging Face, for the setup wizard of Linux and the panel of Windows (build_package.sh copies this file into it). Only the standard library.

  entry(key)                          a model of models.json, by its id, the name of its engine or its repository
  state(entry, folder)                what is there already, what is missing, how much room there is
  download(entry, folder, progress)   fetches what is missing; stopped or cut off, the next call goes on where it was
  images_state(entry, folder), download_images(entry, folder, progress)     a second download that only images need (DeepSeek)

Every file is written as <name>.part and gets its name once its checksum (SHA-256, the git hash for small files) is right. What is there and whole is never
fetched again or written over, wherever it came from (hf download, a copy). Requests go to the hub only (HF_ENDPOINT: a mirror) and say nothing about this computer.

A model's folder can come from somebody else, and a mirror is somebody else, too. So names of files, from a list of the hub or from the record in the folder, become paths
in path_of() and for_writing() only, which never lead out of the model's folder; what a record says about repositories and revisions has to be what models.json says; and
the checksum of a file that is fetched always comes from the hub."""
import contextlib
import errno
import fnmatch
import hashlib
import http.client
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK, READ = 8 << 20, 256 << 10
TRIES, BACKOFF = 5, 2.0        # a connection that breaks: so many new tries without a byte in between, after 2, 4, 8, .. seconds
SPARE = 1e9                    # stays free on the drive
AGENT = "model-download/1"
RECORD = ".qengine-files.json"  # in the model's folder: the list of files of the last download()
HERE = os.path.dirname(os.path.abspath(__file__))


class Problem(Exception):
    """something the user can do something about; its text is a sentence for them"""


class DiskError(OSError):
    """writing failed: no new try helps"""


# ------------------------------------------------------------------------------------------------ models.json
def load(path=None):
    with open(path or os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        return json.load(f)


def entry(key, catalog=None):
    """the model with this id, repository or engine (the name for build.sh; its first model), or None"""
    c = catalog or load()
    every = c["models"] + c.get("more", [])
    for field in ("id", "hfRepo", "engine"):
        for m in every:
            if m.get(field) == key:
                return m
    return None


def names(e):
    """the names that the model's folder may have, the usual one first"""
    return list(dict.fromkeys([e["folder"], *e.get("aliases", []), e["hfRepo"].split("/")[-1]]))


# ------------------------------------------------------------------------------------------------ the list of files
def endpoint():
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def file_url(repo, revision, name):
    return "%s/%s/resolve/%s/%s" % (endpoint(), repo, urllib.parse.quote(revision, safe=""), urllib.parse.quote(name))


def _open(url, timeout, offset=0):
    q = urllib.request.Request(url, headers={"User-Agent": AGENT})
    if offset:
        q.add_header("Range", "bytes=%d-" % offset)
    return urllib.request.urlopen(q, timeout=timeout)


def remote_files(repo, revision=None, timeout=30):
    """(full name of the revision, {file: {size, sha256 | blob}}) of a repository; revision None: the newest"""
    with _open("%s/api/models/%s/revision/%s?blobs=true" % (endpoint(), repo, urllib.parse.quote(revision or "main", safe="")), timeout) as r:
        d = json.load(r)
    files = {}
    for s in d["siblings"]:
        name = str(s["rfilename"])
        if name.split("/")[-1] not in (".gitattributes", RECORD):
            sha = (s.get("lfs") or {}).get("sha256")
            files[name] = {"size": int(s.get("size") or 0), **({"sha256": sha} if sha else {"blob": s.get("blobId")})}
    return d["sha"], files


def wanted(files, e):
    """those that the engine needs: "include" and "exclude" of models.json, patterns as in hf download"""
    def hit(name, patterns):
        return any(fnmatch.fnmatchcase(name, p) for p in patterns)
    return {n: f for n, f in files.items() if (not e.get("include") or hit(n, e["include"])) and not hit(n, e.get("exclude", []))}


def manifest(e, folder, remote=remote_files):
    """remote_files of a model and of what belongs to it ("with" in models.json). With a suffix that lies beside the model, in <folder><suffix>: its files are called
    "../<folder><suffix>/<file>"; without one in the same folder. Each of these has its own repo, revision and file name."""
    rev, files = remote(e["hfRepo"], e.get("revision"))
    files = wanted(files, e)
    for n in files:
        path_of(folder, n, {})                     # (none of the model's own files lies beside its folder)
    for w in e.get("with") or []:
        r, more = remote(w["hfRepo"], w.get("revision"))
        front = "../%s%s/" % (os.path.basename(os.path.abspath(folder)), w["suffix"]) if w.get("suffix") else ""
        files.update({front + n: dict(f, repo=w["hfRepo"], revision=r, file=n) for n, f in wanted(more, w).items()})
    for n in files:
        path_of(folder, n, e)
    return rev, files


def suffixes(e=None):
    """what the names of the folders beside a model's folder end with ("with" of models.json); without e: of every model; {}: none"""
    every = [e] if e is not None else [m for k in ("models", "more") for m in load().get(k, [])]
    return {w["suffix"] for m in every for w in m.get("with") or [] if w.get("suffix")}


def _split(folder, name, e=None):
    """(the folder that a file of a download belongs to, the parts of its name in there), or a Problem: a name that leads out of the folder, on Linux or on Windows"""
    folder = os.path.abspath(folder)
    parts = name.split("/") if isinstance(name, str) else [""]
    if parts[0] == ".." and len(parts) > 2 and parts[1] in {os.path.basename(folder) + x for x in suffixes(e)}:
        folder, parts = os.path.join(os.path.dirname(folder), parts[1]), parts[2:]
    if any(not p or p != p.rstrip(" .") or re.search(r"[\\:\x00-\x1f]", p) for p in parts):      # (Windows takes "..  " for ".."; an absolute name begins with an empty part)
        raise Problem("The list of files names one that does not belong into the folder of a model: %s. Nothing is written there." % ascii(name)[:120])
    return folder, parts


def path_of(folder, name, e=None):
    """The path of a file of the download, for its name in the list: in the model's folder, or in <folder><suffix> beside it for "../<folder><suffix>/<file>".
    e: the model; without it the suffixes of every model count"""
    folder, parts = _split(folder, name, e)
    return os.path.join(folder, *parts)


def for_writing(folder, name, e=None):
    """path_of() for a file that is about to be written: no link in the folder leads it somewhere else either"""
    folder, parts = _split(folder, name, e)
    path, real = os.path.join(folder, *parts), lambda p: os.path.normcase(os.path.realpath(p))
    for p in (os.path.dirname(path), path + ".part"):      # (a link at the place of the file itself is replaced, not followed)
        if real(p) != real(folder) and not real(p).startswith(real(folder).rstrip(os.sep) + os.sep):
            raise Problem("A link in the folder of the model leads out of it: %s. Remove it, then start the download again." % p)
    return path


# ------------------------------------------------------------------------------------------------ one file
def hasher(meta):
    if meta.get("sha256"):
        return hashlib.sha256()
    h = hashlib.sha1()
    h.update(b"blob %d\0" % meta["size"])
    return h


def digest_ok(meta, h):
    return h.hexdigest() == (meta.get("sha256") or meta.get("blob"))


def _write(out, b):
    try:
        out.write(b)
    except OSError as e:
        raise DiskError(e.errno, e.strerror, getattr(out, "name", None)) from e


def fetch(url, final, meta, on_bytes=None, stop=None, say=None, patience=None):
    """One file with its checksum (meta: size, sha256 or blob), going on with <final>.part. True: there; False: stop() said so. on_bytes(bytes of the file so far).
    patience: tries without a byte in between, TRIES if not given."""
    on_bytes, stop, say = on_bytes or (lambda n: None), stop or (lambda: False), say or (lambda s: None)
    part, size = final + ".part", meta["size"]
    os.makedirs(os.path.dirname(final), exist_ok=True)
    h, have = hasher(meta), os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have:
        say("checking the partial file")
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(CHUNK), b""):
                h.update(b)
                if stop():
                    return False
    say("")
    on_bytes(have)
    tries = 0
    if not size:
        open(part, "wb").close()
    while have < size:
        before, why = have, None
        try:
            with _open(url, 60, have) as r:
                if have and r.status != 206:      # the server sends the whole file: start again
                    have, h = 0, hasher(meta)
                    open(part, "wb").close()
                try:
                    out = open(part, "ab")
                except OSError as e:
                    raise DiskError(e.errno, e.strerror, part) from e
                try:
                    while True:
                        if stop():
                            return False
                        b = r.read(READ)
                        if not b:
                            break
                        _write(out, b)
                        h.update(b)
                        have += len(b)
                        on_bytes(have)
                finally:
                    try:
                        out.close()
                    except OSError as e:
                        raise DiskError(e.errno, e.strerror, part) from e
        except DiskError:
            raise
        except (OSError, http.client.HTTPException) as e:   # (URLError and timeouts are OSErrors)
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                raise
            why = e
        if have >= size:
            break
        tries = 1 if have > before else tries + 1
        if tries > (TRIES if patience is None else patience):
            raise why or IOError("the download of %s keeps stopping early" % os.path.basename(final))
        say("connection lost, retrying (%d of %d)" % (tries, TRIES))
        end = time.time() + BACKOFF ** tries
        while time.time() < end:
            if stop():
                return False
            time.sleep(min(0.5, max(0, end - time.time())))
        say("")
    if have != size or not digest_ok(meta, h):
        os.remove(part)
        raise IOError("%s did not match its checksum (removed; the next try fetches it again)" % os.path.basename(final))
    os.replace(part, final)
    return True


def plain_error(e, again="start the download again"):
    """an error of a download as a sentence for the user"""
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return "Hugging Face refused the download (HTTP %d). The model may need you to accept its terms on its Hugging Face page." % e.code
        if e.code == 404:
            return "The file is no longer on Hugging Face (HTTP 404). Check for a model update."
        return "Hugging Face answered HTTP %d. Try again later." % e.code
    if isinstance(e, OSError) and e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        return "The disk is full. Free some space or choose another models folder, then %s." % again
    if isinstance(e, OSError) and e.errno == errno.EFBIG:
        return "This drive cannot hold files of this size (FAT32: at most 4 GB). Choose a folder on another drive."
    if isinstance(e, (PermissionError, DiskError)) or isinstance(e, OSError) and e.errno == errno.EROFS:
        return "The folder cannot be written: %s." % (e.strerror or e)
    if isinstance(e, urllib.error.URLError):
        return "No connection to Hugging Face (%s). Check the internet connection, then %s." % (e.reason, again)
    if isinstance(e, (TimeoutError, ConnectionError, http.client.HTTPException)):
        return "The connection to Hugging Face broke (%s). Check the internet connection, then %s." % (e or e.__class__.__name__, again)
    if isinstance(e, json.JSONDecodeError):
        return "Hugging Face gave an answer that is no list of files (a login page of the network?). Check the internet connection, then %s." % again
    return str(e) or e.__class__.__name__


# ------------------------------------------------------------------------------------------------ what is there
def free_bytes(folder):
    """free space of the drive of a folder that may not exist yet, or None"""
    p = os.path.abspath(folder)
    while not os.path.isdir(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def whole_safetensors(path):
    """the file is as long as its own header says"""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 1 << 30:
                return False
            head = json.loads(f.read(n))
        end = max((t["data_offsets"][1] for k, t in head.items() if k != "__metadata__"), default=0)
        return os.path.getsize(path) == 8 + n + end
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return False


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def _matters(name):
    """without a readme, a licence or a picture the model runs"""
    n = os.path.basename(name).lower()
    return not (n.endswith((".md", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".pdf")) or n.startswith(("license", "notice", ".git")))


def _good(path, meta):
    """there and whole. Another size than on the hub is another revision of it, and fine, as long as the file itself is whole"""
    n = _size(path)
    if n == meta["size"]:
        return True
    if path.endswith(".safetensors"):
        return n > 0 and whole_safetensors(path)
    return n > 0 and not path.endswith((".gguf", ".bin", ".pt"))


def top(e, folder):
    """the folder of the download, also when the one inside it was named that --model takes (DeepSeek: .../UD-IQ2_XXS)"""
    folder = os.path.abspath(os.path.expanduser(folder))
    return os.path.dirname(folder) if e.get("sub") and os.path.basename(folder) == e["sub"] else folder


def model_path(e, folder):
    """what --model gets"""
    return os.path.join(top(e, folder), e["sub"]) if e.get("sub") else top(e, folder)


HASH = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def _record(e, folder):
    """What the last download() wrote into the folder, or None. The folder can come from somebody else: a record that names files outside of it, or another repository or revision
    than models.json does, counts as none, and the files are judged like those of any copy"""
    def is_hash(x):
        return isinstance(x, str) and HASH.fullmatch(x)

    def same(revision, pin):
        return is_hash(revision) and (revision == pin or not (current and is_hash(pin)))
    try:
        with open(os.path.join(folder, RECORD), encoding="utf-8") as f:
            d = json.load(f)
        current = d.get("pinned") == _pinned(e)      # (else it is of an older models.json: its revisions are only compared, never fetched)
        ok = d["repo"] == e["hfRepo"] and same(d["revision"], e.get("revision"))
        for n, f in d["files"].items():
            path_of(folder, n, e)
            w = next((w for w in e.get("with") or [] if w["hfRepo"] == f.get("repo")), None)
            front = "../%s%s/" % (os.path.basename(os.path.abspath(folder)), w["suffix"]) if w and w.get("suffix") else ""
            ok = ok and type(f["size"]) is int and f["size"] >= 0 and all(f.get(k) is None or is_hash(f[k]) for k in ("sha256", "blob")) and (
                same(f["revision"], w.get("revision")) and front + f["file"] == n if w else not {"repo", "revision", "file"} & set(f) and not n.startswith("../"))
        return d if ok else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, Problem):
        return None


def _pinned(e):
    return [e.get("revision")] + [w.get("revision") for w in e.get("with") or []]


def _as_recorded(e, rec):
    """the model with the revisions of its record: a download that was stopped goes on with these, although the hub may have newer ones meanwhile"""
    got = {f["repo"]: f["revision"] for f in rec["files"].values() if f.get("repo")}
    return dict(e, revision=rec["revision"], **{"with": [dict(w, revision=got.get(w["hfRepo"], w.get("revision"))) for w in e.get("with") or []]})


def _offline(e, folder, alone=True):
    """what is missing, judged by the files alone: the weights that the index names, a tokenizer, what belongs to the model"""
    folder = model_path(e, folder)
    try:
        have = os.listdir(folder)
    except OSError:
        return ["the model"]
    out = []
    gguf = [n for n in have if n.endswith(".gguf")]
    if gguf:
        for n in gguf:
            base, _, last = n[:-5].rpartition("-of-")
            if last.isdigit():
                out += [x for x in ("%s-%05d-of-%s.gguf" % (base[:-6], i, last) for i in range(1, int(last) + 1)) if x not in have]
    else:
        need = set()
        for n in have:
            if n.endswith(".safetensors.index.json"):
                try:
                    with open(os.path.join(folder, n), encoding="utf-8") as f:
                        need |= set(json.load(f)["weight_map"].values())
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    out.append(n)
        need |= {n for n in have if n.endswith(".safetensors")}
        out += [str(n) for n in need if not _there(folder, n)]
        if not need:
            out.append("the weights")
        if not {"config.json", "params.json"} & set(have):
            out.append("config.json")
        if alone and not {"tokenizer.json", "tekken.json", "tokenizer.model"} & set(have) and "tiktoken" not in have:
            out.append("the tokenizer")
    if any(n.endswith(".part") for n in have):
        out.append("a file that was not finished")
    for w in e.get("with") or []:
        if w.get("suffix"):
            out += [w["hfRepo"] + ": " + x for x in _offline({"hfRepo": w["hfRepo"]}, folder + w["suffix"], alone=False)]     # (a drafter comes without a tokenizer)
        else:
            out += [n for n in w.get("include", []) if not whole_safetensors(os.path.join(folder, n))]
    return sorted(set(out))


def _there(folder, name):
    """a weight file that the index of a copy names is there and whole"""
    try:
        return whole_safetensors(path_of(folder, name, {}))
    except Problem:
        return False


def _judge(files, folder, e):
    """(names that are missing, bytes there, bytes still to fetch)"""
    missing, have, need = [], 0, 0
    for n, f in files.items():
        p = path_of(folder, n, e)
        if _good(p, f):
            have += f["size"]
        elif _matters(n):
            got = min(max(_size(p + ".part"), 0), f["size"])
            have, need = have + got, need + f["size"] - got
            missing.append(n)
    return missing, have, need


def state(e, folder, online=True):
    """{complete, have_gb, need_gb (still to fetch), total_gb, free_gb, missing (names), by, update}
    by: "record" (a download of ours, no request needed), "hub" (compared with the list there), "files" (no connection: judged by the files alone; need_gb is then a guess
    from models.json). update: complete, but models.json names a newer revision than the one that we fetched; download() then fetches what has changed."""
    folder = top(e, folder)
    free = free_bytes(folder)
    rec, by, files = _record(e, folder), "record", None
    newer = bool(rec) and rec.get("pinned") != _pinned(e)
    if rec:
        files = rec["files"]
    elif online:
        try:
            _, files = manifest(e, folder, lambda repo, rev: remote_files(repo, rev, timeout=10))
            by = "hub"
        except (OSError, ValueError, KeyError, http.client.HTTPException, Problem):
            pass
    if files is not None:
        missing, have, need = _judge(files, folder, e)
        total = sum(f["size"] for f in files.values())
    else:
        by, missing = "files", _offline(e, folder)
        total = (e.get("sizeGB") or 0) * 1e9
        have = total if not missing else min(total, sum(_size(os.path.join(d, n)) for d in {folder, model_path(e, folder)} if os.path.isdir(d) for n in os.listdir(d) if os.path.isfile(os.path.join(d, n))))
        need = total - have
    return {"complete": not missing, "have_gb": round(have / 1e9, 3), "need_gb": round(need / 1e9, 3), "total_gb": round(total / 1e9, 3),
            "free_gb": None if free is None else round(free / 1e9, 1), "missing": missing, "by": by, "update": not missing and newer}


# ------------------------------------------------------------------------------------------------ download
@contextlib.contextmanager
def _alone(folder):
    """one download at a time into a folder (Linux)"""
    try:
        import fcntl
        fd = os.open(folder, os.O_RDONLY)
    except (ImportError, OSError):
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("Another download into this folder is running: %s" % folder) from None
        except OSError:      # (a network drive without locks)
            pass
        yield
    finally:
        os.close(fd)


def _keep_record(e, folder, rev, files, pinned=None):
    p = os.path.join(folder, RECORD)
    if os.path.lexists(p + ".new"):                # (left over; or a link, which would be written through)
        os.remove(p + ".new")
    with open(p + ".new", "x", encoding="utf-8") as f:
        json.dump({"repo": e["hfRepo"], "revision": rev, "pinned": pinned or _pinned(e), "files": files}, f, indent=1)
    os.replace(p + ".new", p)


def download(e, folder, progress=None, stop=None):
    """Fetches what is missing and returns state(), with the number of files that were fetched and checked now, and of those that were there (kept). progress(bytes there, bytes in all, name of the file or what happens now) is called often. stop() -> True ends it, as
    Ctrl+C does; the next call goes on. A Problem says in a sentence what went wrong; nothing that is whole is lost then."""
    folder, progress = top(e, folder), progress or (lambda done, total, what: None)
    try:
        os.makedirs(folder, exist_ok=True)
        with _alone(folder):
            rec = _record(e, folder)
            old = rec["files"] if rec else {}
            if rec and rec.get("pinned") == _pinned(e):
                rev, files = rec["revision"], old      # the same revision to the end, although the hub may have a newer one meanwhile
            else:
                rev, files = manifest(e, folder)

            def there(n):
                f, o, p = files[n], old.get(n), path_of(folder, n, e)
                if o and (o.get("sha256") or o.get("blob")) != (f.get("sha256") or f.get("blob")):
                    return False                       # we fetched it, and it has changed since
                return _good(p, f)
            todo = sorted((n for n in files if not there(n)), key=lambda n: files[n]["size"])    # small files first
            fetched = 0
            if todo and files is old:              # sizes and checksums of what is fetched come from the hub, not from the folder
                _, new = manifest(_as_recorded(e, rec), folder)
                if any(new.get(n) != files[n] for n in todo):
                    rec, old, files = None, {}, new
                    todo = sorted((n for n in files if not there(n)), key=lambda n: files[n]["size"])
            to = {n: for_writing(folder, n, e) for n in todo}
            total = sum(f["size"] for f in files.values())
            done = total - sum(files[n]["size"] for n in todo)
            left = sum(files[n]["size"] - min(files[n]["size"], max(0, _size(to[n] + ".part"))) for n in todo)
            free = free_bytes(folder)
            if todo and free is not None and free < left + SPARE:
                raise Problem("Not enough disk space in %s: %.1f GB are needed, %.1f GB are free." % (folder, (left + SPARE) / 1e9, free / 1e9))
            if not rec:
                _keep_record(e, folder, rev, files)
            for n in todo:
                f = files[n]
                if not fetch(file_url(f.get("repo") or e["hfRepo"], f.get("revision") or rev, f.get("file") or n), for_writing(folder, n, e), f,
                             lambda b, at=done, n=n: progress(at + b, total, n), stop, lambda s, at=done, n=n: s and progress(at, total, "%s: %s" % (n, s))):
                    return state(e, folder)
                done += f["size"]
                fetched += 1
                if files is not old and rec:           # an update: what has arrived is not fetched again when this is stopped
                    old[n] = f
                    _keep_record(e, folder, rec["revision"], old, rec.get("pinned"))
            if files is not old:
                _keep_record(e, folder, rev, files)
            progress(total, total, "")
    except (OSError, ValueError, KeyError, http.client.HTTPException) as ex:
        raise Problem(plain_error(ex)) from ex
    return dict(state(e, folder), fetched=fetched, kept=len(files) - fetched)


# ------------------------------------------------------------------------------------------------ the second download that only images need
def images_state(e, folder):
    """None: images need no download of their own; else {complete, need_gb, folder}"""
    v = e.get("images")
    if not v:
        return None
    places = [os.path.join(d, v["folder"]) for d in (top(e, folder), model_path(e, folder))]
    good = [d for d in places if whole_safetensors(os.path.join(d, v["file"]))]
    return {"complete": bool(good), "need_gb": 0 if good else v["sizeGB"], "folder": (good or places)[0]}


def download_images(e, folder, progress=None):
    """runs the script that models.json names; progress(done, total, line) with its lines"""
    s = images_state(e, folder)
    if s is None or s["complete"]:
        return s
    free = free_bytes(s["folder"])
    if free is not None and free < s["need_gb"] * 1e9 + SPARE:
        raise Problem("Not enough disk space in %s: %.1f GB are needed, %.1f GB are free." % (s["folder"], s["need_gb"] + SPARE / 1e9, free / 1e9))
    for_writing(os.path.dirname(s["folder"]), e["images"]["folder"] + "/" + e["images"]["file"], {})
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "..", *e["images"]["script"].split("/")), s["folder"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = ""
    try:
        for i, line in enumerate(p.stdout, 1):
            last = line.strip() or last
            if progress:
                progress(i, e["images"].get("steps", 0), line.strip())
    finally:
        if p.poll() is None and sys.exc_info()[0]:
            p.terminate()
        p.wait()
    if p.returncode:
        raise Problem("The files for images could not be fetched: %s" % last)
    return images_state(e, folder)
