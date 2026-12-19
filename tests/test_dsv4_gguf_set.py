"""CPU test of tools/dsv4/gguf_set.py (check / assemble / restore of a DeepSeek-V4.1-Flash GGUF set) on small fake GGUF
files: no GPU, no model files, standard library only.  python3 tests/test_dsv4_gguf_set.py [scratch dir]
(a scratch dir on btrfs or XFS also runs the reflink path; the last line says which path ran)"""
import hashlib
import json
import os
import random
import shutil
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "dsv4"))
import gguf_set as S  # noqa: E402

EXPERTS = ["blk.%d.ffn_%s_exps.weight" % (l, w) for l in (0, 1) for w in ("gate", "up", "down")]
DENSE = ["token_embd.weight", "output.weight", "output_norm.weight", "blk.0.attn_kv.weight", "blk.0.ffn_gate_shexp.weight",
         "blk.1.exp_probs_b.bias"]
ORIG = "orig-0000%d-of-00003.gguf"
SET = "set-0000%d-of-00004.gguf"
NOTES = {}


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def gguf(names, no, count, fill, pad=3 * S.MIB):
    """a GGUF v3 file with string, array and number keys, one 32-byte tensor per name, and pad bytes after them"""
    kv = [s("general.architecture") + struct.pack("<I", 8) + s("deepseek41"),
          s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("split.count") + s("b"),   # a key name as a value
          s("primes") + struct.pack("<IIQ3i", 9, 5, 3, 2, 3, 5),
          s("split.no") + struct.pack("<IH", 2, no), s("split.count") + struct.pack("<IH", 2, count)]
    ti = [s(n) + struct.pack("<IQIQ", 1, 8, 0, 32 * i) for i, n in enumerate(names)]
    h = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(kv)) + b"".join(kv) + b"".join(ti)
    h += b"\0" * (-len(h) % 32)
    return h + bytes([fill]) * (32 * len(names)) + bytes([fill + 1]) * pad


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def get(path):
    with open(path, "rb") as f:
        return f.read()


def build(root):
    """src/q: the quantizer's original files 2 and 3 of 3; ref/: the finished package of 4 set files + drafter"""
    src, ref = os.path.join(root, "src"), os.path.join(root, "ref")
    orig = {2: gguf(EXPERTS[:3] + DENSE[:4], 1, 3, 10), 3: gguf(DENSE[4:] + EXPERTS[3:], 2, 3, 20)}
    for n, b in orig.items():
        put(os.path.join(src, "q", ORIG % n), b)
    put(os.path.join(ref, "M", SET % 1), gguf(DENSE, 0, 4, 30))
    put(os.path.join(ref, "M", SET % 4), gguf(["blk.1.engram_embd.weight"], 3, 4, 40))
    put(os.path.join(ref, "dspark", "dspark.bin"), b"d" * 100)
    put(os.path.join(ref, "dspark", "dspark.json"), b"{}")
    for n, b in orig.items():   # the reference patch, independent of the tool: same-length replacements
        for name in DENSE:
            b = b.replace(s(name), s("x" + name[1:]))
        b = b.replace(s("split.count") + struct.pack("<IH", 2, 3), s("split.count") + struct.pack("<IH", 2, 4))
        put(os.path.join(ref, "M", SET % n), b)
    srcs = {"repo": "a/b", "revision": "r1", "files": {"M/" + SET % n: "q/" + ORIG % n for n in orig}}
    put(os.path.join(root, "sources.json"), json.dumps(srcs).encode())
    S.manifest(ref, "me/set", "M/", srcs, NOTES.setdefault("log", []).append)
    man = json.loads(get(os.path.join(ref, S.MANIFEST)))
    assert len(man["files"]) == 6
    for f in man["files"]:
        assert f["sha256"] == hashlib.sha256(get(os.path.join(ref, f["path"]))).hexdigest(), f["path"]
        if "source" in f:   # the original's SHA-256 is derived from the patched file
            n = int(f["source"]["path"][-18:-14])
            assert f["source"]["sha256"] == hashlib.sha256(orig[n]).hexdigest()
    assert sum("source" in f for f in man["files"]) == 2
    return src, ref, orig


def partial(ref, d):
    """the package as downloaded without the expert files"""
    shutil.copytree(ref, d, ignore=shutil.ignore_patterns("set-0000[23]-*"))
    return d


def run(fn, *a):
    out = []
    return fn(*a, out.append), "\n".join(out)


def same(ref, d):
    for f in json.loads(get(os.path.join(ref, S.MANIFEST)))["files"]:
        assert get(os.path.join(ref, f["path"])) == get(os.path.join(d, f["path"])), f["path"]


def refused(needle, fn, *a):
    out = []
    try:
        fn(*a, out.append)
    except S.SetError as e:
        assert needle in str(e), (needle, str(e))
        return "\n".join(out)
    raise AssertionError("not refused: " + needle)


def test_check(root, src, ref, orig):
    for full in (False, True):
        ok, t = run(S.check, ref, full)
        assert ok and "6 of 6 files ok" in t and os.path.abspath(os.path.join(ref, "M")) in t, t
    d = partial(ref, os.path.join(root, "chk it"))
    ok, t = run(S.check, d, False)
    assert not ok and "4 of 6 files ok" in t and t.count("missing") == 2, t
    assert "hf download me/set M/%s M/%s --local-dir '%s'" % (SET % 2, SET % 3, d) in t and "--force" not in t, t
    e = os.path.join(d, "M", SET % 4)
    b = get(e)
    put(e, b[:-5])
    assert "wrong size" in run(S.check, d, False)[1]
    mid = len(b) // 2
    put(e, b[:mid] + b"?" + b[mid + 1:])   # damage in the middle: only --full sees it
    assert "wrong content" not in run(S.check, d, False)[1]
    t = run(S.check, d, True)[1]
    assert "wrong content" in t and "hf download me/set M/%s --local-dir '%s' --force-download" % (SET % 4, d) in t, t
    put(e, b)
    put(os.path.join(d, "M", SET % 2), orig[2])
    assert "not patched" in run(S.check, d, False)[1]
    shutil.copy(os.path.join(ref, "M", SET % 2), os.path.join(d, "M"))
    os.symlink("/nowhere/x", os.path.join(d, "M", SET % 3))
    assert "leads to /nowhere/x" in run(S.check, d, False)[1]
    os.remove(os.path.join(d, "M", SET % 3))
    shutil.copy(os.path.join(ref, "M", SET % 3), os.path.join(d, "M"))
    assert run(S.check, d, False)[0]
    put(os.path.join(d, "M", "other.gguf"), b"x")
    ok, t = run(S.check, d, False)
    assert not ok and "not part of this set" in t, t
    refused("not found", S.check, os.path.join(d, "M"), False)


def test_assemble(root, src, ref, orig):
    d = partial(ref, os.path.join(root, "copy"))
    assert run(S.assemble, d, src, "copy")[0]
    same(ref, d)
    assert run(S.assemble, d, src, "copy")[0]   # again: nothing to do
    d = partial(ref, os.path.join(root, "auto"))   # reflink where the filesystem can, else a clear stop
    try:
        assert run(S.assemble, d, src, "auto")[0]
        same(ref, d)
        NOTES["reflink"] = "ran"
    except S.SetError as e:
        NOTES["reflink"] = "not on this filesystem"
        assert "--mode copy" in str(e) and len(os.listdir(os.path.join(d, "M"))) == 2
        assert "checking" not in refused("--mode copy", S.assemble, d, src, "auto")   # before the long read
    for n, b in orig.items():
        assert get(os.path.join(src, "q", ORIG % n)) == b   # the originals are untouched


def test_inplace_restore(root, src, ref, orig):
    s2 = os.path.join(root, "src2")
    shutil.copytree(src, s2)
    d = partial(ref, os.path.join(root, "inpl"))
    os.makedirs(os.path.join(root, "far", "away"))
    os.symlink(os.path.join(s2, "q"), os.path.join(root, "far", "away", "lnk"))
    ok, t = run(S.assemble, d, os.path.join(root, "far", "away", "lnk", "..", "q"), "inplace")   # ".." after a linked directory
    assert ok and "restore" in t, t
    same(ref, d)
    link = os.path.join(d, "M", SET % 2)
    assert os.path.islink(link)
    d2 = partial(ref, os.path.join(root, "inpl2"))   # a second set from the patched originals
    assert run(S.assemble, d2, s2, "inplace")[0]
    assert get(link) != orig[2]
    assert S.restore(link) == hashlib.sha256(orig[2]).hexdigest()   # through the set's link: the original's count
    p3 = os.path.join(s2, "q", ORIG % 3)
    assert S.main(["restore", p3, p3]) == 0   # twice: the second does nothing
    for n, b in orig.items():
        assert get(os.path.join(s2, "q", ORIG % n)) == b


def test_interrupted(root, src, ref, orig):
    """any part of the patch in the written order (split.count first, restored last), then patch or restore: exact"""
    rng = random.Random(0)
    p = os.path.join(root, "cut", ORIG % 2)
    good = get(os.path.join(ref, "M", SET % 2))
    new, old = S.edits(orig[2], 4, True), S.edits(orig[2], 3, False)
    for _ in range(40):
        for start, ed in ((orig[2], list(new.items())), (good, list(old.items())[1:] + list(old.items())[:1])):
            b = bytearray(start)
            for o, x in ed[:rng.randrange(len(ed) + 1)]:
                b[o:o + len(x)] = x
            put(p, bytes(b))
            assert S.restore(p) == hashlib.sha256(orig[2]).hexdigest() and get(p) == orig[2]
            put(p, bytes(b))
            S.write_edits(p, S.edits(S.read_head(p), 4, True))
            assert get(p) == good


def test_restore_guards(root, src, ref, orig):
    c = os.path.join(root, "rg", SET % 2)   # a file of the set under its own name: refused, unchanged
    put(c, get(os.path.join(ref, "M", SET % 2)))
    try:
        S.restore(c)
        raise AssertionError("a set file was restored")
    except S.SetError as e:
        assert "--count" in str(e)
    assert get(c) == get(os.path.join(ref, "M", SET % 2))
    S.restore(c, 3)
    assert get(c) == orig[2]
    S.write_edits(c, S.edits(orig[2], 3, True))   # a set with as many files as the original: --count decides
    S.restore(c, 3)
    assert get(c) == orig[2]
    blob, snap = os.path.join(root, "hf", "blobs", "abc"), os.path.join(root, "hf", "snapshots", "r1", "q")
    put(blob, orig[2])   # the Hugging Face cache: a link to a file without a split name
    put(os.path.join(root, "hf", "snapshots", "r0", "q", ORIG % 2), bytes(len(orig[2])))   # another revision: skipped
    put(os.path.join(snap, ORIG % 3), orig[3])
    os.symlink(os.path.relpath(blob, snap), os.path.join(snap, ORIG % 2))
    d = partial(ref, os.path.join(root, "hfset"))
    assert run(S.assemble, d, os.path.join(root, "hf"), "inplace")[0]
    same(ref, d)
    S.restore(os.path.join(d, "M", SET % 2))
    assert get(blob) == orig[2]


def test_refusals(root, src, ref, orig):
    s3 = os.path.join(root, "src3")
    shutil.copytree(src, s3)
    p = os.path.join(s3, "q", ORIG % 3)
    d = partial(ref, os.path.join(root, "bad"))
    bad = bytearray(orig[3])
    bad[-S.MIB - 100] ^= 1
    put(p, bytes(bad))   # another version of one file: nothing is written, the good one included
    refused("is not the file this set was made from", S.assemble, d, s3, "inplace")
    assert get(p) == bytes(bad) and get(os.path.join(s3, "q", ORIG % 2)) == orig[2] and len(os.listdir(os.path.join(d, "M"))) == 2
    other = os.path.join(root, "src3", "a", ORIG % 3)   # the right one beside it is found
    put(other, orig[3])
    assert run(S.assemble, d, s3, "copy")[0]
    same(ref, d)
    shutil.rmtree(d)
    partial(ref, d)
    os.remove(other)
    put(p, orig[3][:-1])
    refused("incomplete download", S.assemble, d, s3, "copy")
    os.remove(p)
    refused("not found under", S.assemble, d, s3, "copy")
    for n in orig:   # originals inside the model directory
        put(os.path.join(d, "M", ORIG % n), orig[n])
    refused("move them to another directory", S.assemble, d, d, "inplace")
    for n in orig:   # the same as links
        os.remove(os.path.join(d, "M", ORIG % n))
        os.symlink(os.path.join(src, "q", ORIG % n), os.path.join(d, "M", ORIG % n))
    refused("move them to another directory", S.assemble, d, d, "inplace")
    for n in orig:
        os.remove(os.path.join(d, "M", ORIG % n))
    if os.geteuid() != 0:   # the model directory cannot be written: the originals stay as they are
        os.chmod(os.path.join(d, "M"), 0o555)
        try:
            S.assemble(d, src, "inplace", lambda x: None)
            raise AssertionError("assembled into a read-only directory")
        except OSError:
            pass
        finally:
            os.chmod(os.path.join(d, "M"), 0o755)
        assert get(os.path.join(src, "q", ORIG % 2)) == orig[2]
    refused("damaged", lambda out: S.header(orig[2][:300]))
    refused("damaged", lambda out: S.header(orig[2].replace(struct.pack("<IIQ", 9, 5, 3), struct.pack("<IIQ", 9, 5, 1 << 62))))
    refused("not a GGUF", lambda out: S.header(b"x" * 64))
    refused("unexpected tensor", lambda out: S.edits(gguf(["vision.weight"], 0, 1, 1), 4, True))
    refused("does not fit", lambda out: S.edits(orig[3], 2, True))


def test_manifest(root, src, ref, orig):
    m = os.path.join(ref, S.MANIFEST)
    good = get(m)
    for path in ("../x", "/x", "M/../../x", "M\\x", ""):
        j = json.loads(good)
        j["files"][0]["path"] = path
        put(m, json.dumps(j).encode())
        refused("leaves the package directory", S.check, ref, False)
    for bad in (good[:100], b"{\"format\": 1}", b"{\"format\": 1, \"model_dir\": \"M\", \"files\": [{}]}"):
        put(m, bad)
        refused("damaged", S.check, ref, False)
    put(m, b"[]")
    refused("not a manifest", S.check, ref, False)
    put(m, good)
    d = os.path.join(root, "mk")
    shutil.copytree(ref, d)
    srcs = json.loads(get(os.path.join(root, "sources.json")))
    refused("not in the set", S.manifest, d, "r", "M", dict(srcs, files={"M/no.gguf": "q/" + ORIG % 2}))
    os.remove(os.path.join(d, "M", SET % 4))
    refused("the set has 3 files", S.manifest, d, "r", "M", srcs)
    put(os.path.join(d, "M", SET % 4), gguf([DENSE[0]], 3, 4, 1))
    refused("is in", S.manifest, d, "r", "M", srcs)


if __name__ == "__main__":
    tests = [test_check, test_assemble, test_inplace_restore, test_interrupted, test_restore_guards, test_refusals, test_manifest]
    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as tmp:
        fx = build(tmp)
        for t in tests:
            t(tmp, *fx)
            print("ok  ", t.__name__)
    print("test_dsv4_gguf_set: PASS, %d of %d tests (reflink: %s)" % (len(tests), len(tests), NOTES["reflink"]))
