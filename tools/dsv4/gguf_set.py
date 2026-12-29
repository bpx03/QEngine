#!/usr/bin/env python3
"""Check or assemble a DeepSeek-V4.1-Flash GGUF set for QEngine. Standard library only; no GPU; nothing is downloaded.

A package directory holds a manifest (qengine_set.json: files, sizes, SHA-256), one directory with the GGUF split set and
the drafter in dspark/ next to it:

  gguf_set.py check DIR [--full]        what is missing, incomplete or wrong, and the command that fetches it.
                                        Default: sizes and the first and last MiB of every file; --full: every byte
  gguf_set.py assemble DIR --from SRC   for people who already have the quantizer's original files: makes the expert files
                                        of the set from them instead of a second download (download the package without
                                        those files first). --mode:
                                          auto     a reflink copy (btrfs, XFS on one filesystem: no extra space), else stop
                                          copy     a full copy (the original stays as it is)
                                          inplace  patches the original files themselves and links them into DIR
                                        All sources are checked against the originals' SHA-256 before anything is written
  gguf_set.py restore FILE...           turns an original patched with --mode inplace back, bit by bit

The patch changes header bytes only, nothing moves: split.count gets the set's file count, and the first letter of every
tensor name except the routed experts (ffn_gate_exps, ffn_up_exps, ffn_down_exps) becomes "x", because file 1 of the set
holds those tensors in the types the engine reads, and a name may occur only once in a set. The rule needs no log: the
original letter follows from the rest of the name. split.count is written first and restored last, so a file whose
split.count fits its own name is never half done.
"""
import argparse
import concurrent.futures
import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import sys
import threading

MANIFEST = "qengine_set.json"
MIB = 1 << 20
HEAD = 64 * MIB                       # the header of a split file (tokenizer included) is far smaller
EXPERT = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")
ROOTS = ("blk.", "output", "token_embd")   # every other tensor name starts with one of these
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # GGUF scalar value types
STOP = threading.Event()              # Ctrl-C: the reading threads end at the next chunk
PROG = "python3 " + shlex.quote(sys.argv[0] or "gguf_set.py")   # (the script also ships inside the model package)


class SetError(Exception):
    pass


# ---------------------------------------------------------------- the header and the patch
def header(buf):
    """-> {"split.no": (offset, value), "split.count": (offset, value)} (u16 keys) and [(tensor name, offset of its first
    byte)] of a GGUF v2 / v3 header"""
    if len(buf) < 24 or buf[:4] != b"GGUF" or struct.unpack_from("<I", buf, 4)[0] not in (2, 3):
        raise SetError("not a GGUF file")
    nt, nkv = struct.unpack_from("<QQ", buf, 8)
    damaged = SetError("truncated or damaged GGUF header")

    def string(o):
        n = struct.unpack_from("<Q", buf, o)[0]
        if n > len(buf) - o - 8:
            raise damaged
        return bytes(buf[o + 8:o + 8 + n]), o + 8 + n

    def skip(t, o):
        if t in SIZE:
            return o + SIZE[t]
        if t == 8:
            return string(o)[1]
        if t != 9:
            raise damaged
        et, n = struct.unpack_from("<IQ", buf, o)
        o += 12
        if n > len(buf) - o or not (et in SIZE or et == 8):   # (no writer nests arrays)
            raise damaged
        if et in SIZE:
            return o + SIZE[et] * n
        for _ in range(n):
            o = string(o)[1]
        return o

    split, names, o = {}, [], 24
    try:
        for _ in range(nkv):
            key, o = string(o)
            t = struct.unpack_from("<I", buf, o)[0]
            if key in (b"split.no", b"split.count"):
                if t != 2:
                    raise SetError(f"{key.decode()} is not a 16-bit number")
                split[key.decode()] = (o + 4, struct.unpack_from("<H", buf, o + 4)[0])
            o = skip(t, o + 4)
        for _ in range(nt):
            at = o + 8
            name, o = string(o)
            names.append((name.decode(), at))
            nd = struct.unpack_from("<I", buf, o)[0]
            if nd > 4:
                raise damaged
            o += 4 + 8 * nd + 12
    except (struct.error, UnicodeDecodeError):
        raise damaged from None
    if o > len(buf):
        raise damaged
    if len(split) != 2:
        raise SetError("no split.no / split.count: not a file of a split set")
    return split, names


def original_name(name):
    """The name before the patch (hidden names start with x)."""
    if name.startswith("x"):
        for r in ROOTS:
            if name[1:].startswith(r[1:]):
                return r[0] + name[1:]
    return name


def edits(buf, count, hide):
    """{offset: bytes}: split.count = count (the first entry) and the hidden (hide) or original names"""
    split, names = header(buf)
    if not split["split.no"][1] < count < 65536:
        raise SetError(f"split.no {split['split.no'][1]} does not fit a set of {count} files")
    out = {split["split.count"][0]: struct.pack("<H", count)}
    for name, o in names:
        orig = original_name(name)
        if EXPERT.match(orig):
            continue
        if not orig.startswith(ROOTS):
            raise SetError(f"unexpected tensor {name}")
        out[o] = b"x" if hide else orig[:1].encode()
    return out


def holds(buf, ed):
    return all(buf[o:o + len(x)] == x for o, x in ed.items())


def read_head(path):
    with open(path, "rb") as f:
        return f.read(HEAD)


def digests(path, *variants):
    """SHA-256 of the file with each variant's edits ({offset: bytes}, all inside the first chunk) applied"""
    hs = [hashlib.sha256() for _ in variants]
    with open(path, "rb") as f:
        head = f.read(HEAD)
        for h, v in zip(hs, variants):
            b = bytearray(head)
            for o, x in v.items():
                b[o:o + len(x)] = x
            h.update(b)
        while True:
            b = f.read(16 * MIB)
            if not b:
                return [h.hexdigest() for h in hs]
            if STOP.is_set():
                raise SetError("stopped")
            for h in hs:
                h.update(b)


def ends(path):
    """SHA-256 of the first and the last MiB: finds a partial download or an unpatched file without reading it all"""
    n = os.path.getsize(path)
    with open(path, "rb") as f:
        h = hashlib.sha256(f.read(MIB))
        f.seek(max(0, n - MIB))
        h.update(f.read(MIB))
    return h.hexdigest()


def write_edits(path, ed, count_last=False):
    """split.count (the first entry) goes to the disk before the names, or after them (count_last)"""
    items = list(ed.items())
    with open(path, "r+b") as f:
        for part in ((items[1:], items[:1]) if count_last else (items[:1], items[1:])):
            for o, x in part:
                f.seek(o)
                f.write(x)
            f.flush()
            os.fsync(f.fileno())


def name_count(path):
    m = re.search(r"-of-(\d{5})\.gguf$", path)
    return int(m.group(1)) if m else None


def source_count(src):
    n = name_count(src)
    if n is None:
        raise SetError(f"{src}: not a split file name (...-NNNNN-of-NNNNN.gguf)")
    return n


# ---------------------------------------------------------------- check
def load(d):
    p = os.path.join(d, MANIFEST)
    try:
        with open(p, encoding="utf-8") as f:
            man = json.load(f)
    except FileNotFoundError:
        raise SetError(f"{p} not found: DIR is the package directory (the one with {MANIFEST} and dspark/)") from None
    except ValueError as e:
        raise SetError(f"{p} is damaged ({e}): download it again") from None
    if not isinstance(man, dict) or man.get("format") != 1:
        raise SetError(f"{p}: not a manifest of format 1, which this script reads (update QEngine)")
    try:
        paths = [man["model_dir"]] + [f["path"] for f in man["files"] if f["size"] >= 0 and f["sha256"] and f["ends_sha256"]]
    except (KeyError, TypeError):
        raise SetError(f"{p} is damaged (a field is missing): download it again") from None
    for x in paths:
        if os.path.isabs(x) or "\\" in x or ":" in x or any(c in ("", ".", "..") for c in x.split("/")):
            raise SetError(f"{p}: path {x!r} leaves the package directory")
    return man


def state(d, f, full):
    """-> 'ok' or what is wrong with one file of the manifest"""
    p = os.path.join(d, f["path"])
    try:
        if not os.path.exists(p):
            return f"missing (broken link, leads to {os.path.realpath(p)}: in a container, mount that path too)" if os.path.islink(p) else "missing"
        n = os.path.getsize(p)
        if n != f["size"]:
            return f"wrong size: {n} of {f['size']} bytes (incomplete download?)"
        if (digests(p, {})[0] == f["sha256"]) if full else (ends(p) == f["ends_sha256"]):
            return "ok"
        if f.get("source"):
            try:
                buf = read_head(p)
                if not holds(buf, edits(buf, f["split_count"], True)):
                    return "an original file, not patched for this set (move it out of DIR, then use assemble --from)"
            except SetError:
                pass
        return "wrong content (SHA-256 differs)"
    except OSError as e:
        return f"cannot be read: {e.strerror}"


def check(d, full, out=print):
    man = load(d)
    q = shlex.quote(d)
    wrong, refetch, n = [], [], len(man["files"])
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        try:
            for f, s in zip(man["files"], ex.map(lambda f: state(d, f, full), man["files"])):
                out(f"{'ok  ' if s == 'ok' else 'FAIL'} {f['size'] / 1e9:8.2f} GB  {f['path']}{'' if s == 'ok' else ': ' + s}")
                if s != "ok":
                    wrong.append(f)
                    if s.startswith("wrong content"):
                        refetch.append(f)
        except KeyboardInterrupt:
            STOP.set()
            raise
    md = os.path.join(d, man["model_dir"])
    known = {os.path.basename(f["path"]) for f in man["files"]}
    extra = sorted(x for x in (os.listdir(md) if os.path.isdir(md) else []) if x.endswith(".gguf") and x not in known)
    for x in extra:
        out(f"FAIL {man['model_dir']}/{x}: not part of this set; the engine loads every .gguf in the directory: move it away")
    if wrong:
        out(f"\n{n - len(wrong)} of {n} files ok. To fetch the rest ({sum(f['size'] for f in wrong) / 1e9:.1f} GB):")
        for fs, opt in (([f for f in wrong if f not in refetch], ""), (refetch, " --force-download")):   # hf trusts an unchanged file date
            if fs:
                out(f"  hf download {shlex.quote(man['repo'])} " + " ".join(shlex.quote(f["path"]) for f in fs) + f" --local-dir {q}{opt}")
        if any(f.get("source") for f in wrong):
            out(f"If you have the original expert files already: {PROG} assemble {q} --from <their directory>")
    elif not extra:
        out(f"\n{n} of {n} files ok ({'every byte' if full else 'sizes, first and last MiB; --full reads every byte'}). "
            f"Start: server/run.sh --port 8080 --model {shlex.quote(os.path.abspath(md))}")
    return not wrong and not extra


# ---------------------------------------------------------------- assemble / restore
def reflink(src, dst):
    """A copy that shares the data blocks (FICLONE, Linux: btrfs, XFS); False when the filesystem cannot"""
    try:
        import fcntl
    except ImportError:
        return False
    with open(src, "rb") as a, open(dst, "wb") as b:
        try:
            fcntl.ioctl(b.fileno(), 0x40049409, a.fileno())
            return True
        except OSError as e:
            if e.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EXDEV, errno.EINVAL, errno.ENOSYS):
                raise
    os.remove(dst)
    return False


def find(root, name):
    """every file of that name under root (linked directories too), each real file once"""
    out, seen, real = [], set(), set()
    for base, dirs, files in os.walk(root, followlinks=True):
        r = os.path.realpath(base)
        if r in seen:
            dirs[:] = []
            continue
        seen.add(r)
        dirs.sort()
        p = os.path.join(r, name)   # (the real directory, but the file's own name: restore reads the count from it)
        if name in files and os.path.exists(p) and os.path.realpath(p) not in real:
            real.add(os.path.realpath(p))
            out.append(p)
    return out


def verify_source(f, cands, out):
    """-> (path, edits) of the candidate whose bytes are the original of f (patched or half patched already: the same)"""
    src, why = f["source"], []
    for p in cands:
        n = os.path.getsize(p)
        if n != f["size"]:
            why.append(f"{p}: {n} of {f['size']} bytes (incomplete download?)")
            continue
        out(f"checking {p}")
        buf = read_head(p)
        try:
            new, old = edits(buf, f["split_count"], True), edits(buf, source_count(src["path"]), False)
        except SetError as e:
            why.append(f"{p}: {e}")
            continue
        got_old, got_new = digests(p, old, new)   # as the original and as this set's file: one read
        if got_old == src["sha256"] and got_new == f["sha256"]:
            return p, new
        why.append(f"{p}: is not the file this set was made from (SHA-256 {got_old}, expected {src['sha256']})")
    raise SetError("\n".join(why) + f"\nneeded: {src['path']} of {src['repo']}, revision {src['revision']}. Nothing was changed")


def write_one(d, f, src, new, mode):
    dst = os.path.join(d, f["path"])
    tmp = dst + ".part"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(tmp):
        os.remove(tmp)
    try:
        if mode == "inplace":
            os.symlink(src, tmp)   # the link first: where links do not work, the original stays as it is
            if not os.path.samefile(tmp, src):
                raise SetError(f"{tmp} does not lead to {src}")
            write_edits(src, new)
        else:
            if not reflink(src, tmp):
                shutil.copyfile(src, tmp)
            write_edits(tmp, new)
        if ends(tmp) != f["ends_sha256"]:
            raise SetError(f"{tmp}: wrong content after the patch")
        os.replace(tmp, dst)
    except BaseException:
        if os.path.lexists(tmp):
            os.remove(tmp)
        raise


def assemble(d, src, mode, out=print):
    man = load(d)
    todo, plan = [f for f in man["files"] if f.get("source") and state(d, f, False) != "ok"], []
    md = os.path.realpath(os.path.join(d, man["model_dir"]))
    for f in todo:
        if os.path.lexists(os.path.join(d, f["path"])):
            raise SetError(f"{f['path']} exists in {d} but is not right: move it away first")
        cands = find(src, os.path.basename(f["source"]["path"]))
        if not cands:
            raise SetError(f"{os.path.basename(f['source']['path'])} not found under {src}")
        if mode == "inplace" and any(md in (os.path.dirname(p), os.path.dirname(os.path.realpath(p))) for p in cands):
            raise SetError(f"the original files are in {md}, where the engine would load them a second time: move them to another directory first")
        plan.append((f, cands))
        if mode == "auto":   # asked before the sources are read: a probe copy of the same kind, removed again
            tmp = os.path.join(d, f["path"] + ".part")
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            if not reflink(cands[0], tmp):
                raise SetError(f"no reflink copy from {cands[0]} to {md} (needs btrfs or XFS, both on one filesystem). Choose --mode copy "
                               "(needs the disk space a second time) or --mode inplace (patches the original files)")
            os.remove(tmp)
    if mode == "copy":
        free, need = shutil.disk_usage(d).free, sum(f["size"] for f in todo)
        if need > free:
            raise SetError(f"--mode copy needs {need / 1e9:.1f} GB, {d} has {free / 1e9:.1f} GB free")
    plan = [(f,) + verify_source(f, cands, out) for f, cands in plan]   # everything is checked before the first write
    done = []
    try:
        for f, p, new in plan:
            done.append(p)
            write_one(d, f, p, new, mode)
            out(f"made {f['path']}")
    except BaseException:
        if mode == "inplace" and done:
            out("Stopped. These originals may be patched already; run assemble again, or undo it with:\n  " + PROG + " restore "
                + " ".join(shlex.quote(p) for p in done))
        raise
    if mode == "inplace" and plan:
        out("\nThe set links to the original files, now patched: keep them where they are; for Docker, mount these directories at the same paths: "
            + " ".join(sorted({shlex.quote(os.path.dirname(x)) for _, p, _ in plan for x in (p, os.path.realpath(p))})) + ". "
            "Undo: " + PROG + " restore " + " ".join(shlex.quote(p) for _, p, _ in plan))
    out("")
    return check(d, False, out)


def restore(path, count=None):
    """-> SHA-256 of the restored original"""
    p, names = path, [path]
    while os.path.islink(p) and len(names) < 40:   # a set's link, a Hugging Face cache link: the last split file name counts
        p = os.path.join(os.path.dirname(p), os.readlink(p))
        names.append(p)
    known = [n for n in map(name_count, names) if n]
    if count is None and not known:
        raise SetError(f"{path}: no file count in its name (...-of-NNNNN.gguf): give the original set's with --count")
    given, count = count, count or known[-1]
    buf = read_head(p)
    split, tensors = header(buf)
    hidden = any(original_name(n) != n for n, _ in tensors)
    if given is None and hidden and split["split.count"][1] == count:
        raise SetError(f"{path} is a file of the assembled set, not a patched original: left as it is (to turn this copy into the original "
                       "too, give the original set's file count with --count)")
    ed = edits(buf, count, False)
    if not holds(buf, ed):
        write_edits(p, ed, count_last=True)
    return digests(p, {})[0]


# ---------------------------------------------------------------- the manifest (made once, by the packager)
def manifest(d, repo, model_dir, sources, out=print):
    """sources: {"repo", "revision", "files": {path in the set: path in the source repo}} or None"""
    model_dir, files = model_dir.strip("/"), []
    for base, dirs, names in os.walk(d):
        dirs.sort()
        for n in sorted(names):
            rel = os.path.relpath(os.path.join(base, n), d).replace(os.sep, "/")
            if rel.startswith((model_dir + "/", "dspark/")):
                files.append(rel)
    gg = [f for f in files if f.startswith(model_dir + "/") and f.endswith(".gguf")]
    src = (sources or {}).get("files", {})
    if not gg or set(src) - set(gg):
        raise SetError(f"no GGUF files in {model_dir}/" if not gg else f"sources that are not in the set: {sorted(set(src) - set(gg))}")
    nos, seen = [], {}
    for rel in gg:   # what the engine's reader requires of a set
        buf = read_head(os.path.join(d, rel))
        split, tensors = header(buf)
        if split["split.count"][1] != len(gg):
            raise SetError(f"{rel}: split.count {split['split.count'][1]}, the set has {len(gg)} files")
        if rel in src and not holds(buf, edits(buf, len(gg), True)):
            raise SetError(f"{rel}: not patched")
        nos.append(split["split.no"][1])
        for n, _ in tensors:
            if n in seen:
                raise SetError(f"tensor {n} is in {seen[n]} and {rel}")
            seen[n] = rel
    if sorted(nos) != list(range(len(gg))):
        raise SetError(f"split numbers {nos}")

    def one(rel):
        p = os.path.join(d, rel)
        e = {"path": rel, "size": os.path.getsize(p), "sha256": None, "ends_sha256": ends(p)}
        if rel in src:
            a, b = digests(p, {}, edits(read_head(p), source_count(src[rel]), False))
            e.update(sha256=a, split_count=len(gg), source={"repo": sources["repo"], "revision": sources["revision"], "path": src[rel], "sha256": b})
        else:
            e["sha256"] = digests(p, {})[0]
        out(f"{e['sha256']}  {rel}")
        return e

    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        ent = list(ex.map(one, files))
    man = {"format": 1, "repo": repo, "model_dir": model_dir, "files": ent}
    with open(os.path.join(d, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--full", action="store_true")
    a = sp.add_parser("assemble")
    a.add_argument("dir")
    a.add_argument("--from", dest="src", required=True)
    a.add_argument("--mode", choices=["auto", "copy", "inplace"], default="auto")
    r = sp.add_parser("restore")
    r.add_argument("files", nargs="+")
    r.add_argument("--count", type=int, help="the original set's file count (default: from the file name ...-of-NNNNN.gguf)")
    m = sp.add_parser("manifest", help="packager only: write the manifest of a finished package directory")
    m.add_argument("dir")
    m.add_argument("--repo", required=True)
    m.add_argument("--model-dir", required=True)
    m.add_argument("--sources", help="JSON file: repo, revision, files {set path: source path}")
    o = ap.parse_args(argv)
    try:
        if o.cmd == "check":
            return 0 if check(o.dir, o.full) else 1
        if o.cmd == "assemble":
            return 0 if assemble(o.dir, o.src, o.mode) else 1
        if o.cmd == "restore":
            for p in o.files:
                print(f"restored {p}: SHA-256 {restore(p, o.count)}", flush=True)
            return 0
        src = None
        if o.sources:
            with open(o.sources, encoding="utf-8") as f:
                src = json.load(f)
        manifest(o.dir, o.repo, o.model_dir, src)
        return 0
    except (SetError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
