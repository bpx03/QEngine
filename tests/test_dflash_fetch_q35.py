#!/usr/bin/env python3
"""[q4-dfl-fetch] regression test: a Qwen4-35B-A3B model directory as downloaded from its HF repo (no dflash2/, no
sibling drafter dir) must get the DFlash2 drafter resolved by the server (fetched once, here: found in the cache) and
handed to the engine through FLASH_DFLASH_MODEL; the Qwen4 engine's lookup order, the off-switches, replica workers
(no fetch) and the unchanged 27B paths. Before the fix the server resolved drafters for the 27B only (dflash_fetch had
no Qwen4 spec): the engine drafted with MTP only.
CPU only, no network (the cache file is a sparse file of the pinned size with its sha256 marker).
usage: python3 tests/test_dflash_fetch_q35.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))

KEYS = ("FLASH_DFLASH_MODEL", "QE_DFLASH", "QE_DRAFTER", "FLASH_DFLASH", "QE_DFLASH_DIR", "QE_DISK_CACHE",
        "QE_FETCH_ASSETS", "QE_MTP_FILE", "FLASH_DFLASH_URL", "QE_DFLASH_URL")


def clean():
    for k in KEYS:
        os.environ.pop(k, None)


def run(root):
    import dflash_fetch as df
    ok = [True]

    def check(name, cond):
        print(f"{'pass' if cond else 'FAIL'}: {name}")
        ok[0] = ok[0] and bool(cond)

    model = os.path.join(root, "models", "qengine_akf")
    os.makedirs(model)
    open(os.path.join(model, "mtp.safetensors"), "wb").close()
    cache = os.path.join(root, "cache")
    os.environ["QE_DFLASH_DIR"] = cache
    os.environ["QE_FETCH_ASSETS"] = "0"  # (no network in the test)
    sp = df.SPECS["q35"]
    check("q35 spec present (revision + sha256 pinned)", len(sp["revision"]) == 40 and len(sp["file"]["sha256"]) == 64)
    check("27B cache path unchanged (QE_DFLASH_DIR itself)", df.cache_dir(kind="q27") == os.path.abspath(cache))
    # 1. HF-style directory, nothing cached, downloads off: MTP only, no env set
    r = df.resolve(model, "q35", wait=True)
    check("nothing cached, downloads off: no drafter", r is None and "FLASH_DFLASH_MODEL" not in os.environ)
    os.environ["QE_FETCH_ASSETS"] = "1"  # (a worker returns before any download: no network touched)
    r = df.resolve(model, "q35", fetch=False)
    check("replica worker, nothing cached: no download", r is None and not os.path.exists(df.cache_dir(kind="q35")))
    os.environ["QE_FETCH_ASSETS"] = "0"
    # 2. the drafter in the cache (pinned size, marker): resolved and handed to the engine
    cdir = df.cache_dir(kind="q35")
    check("q35 cache dir apart from the 27B's", cdir != df.cache_dir(kind="q27") and cdir.startswith(cache))
    os.makedirs(cdir, exist_ok=True)
    f = os.path.join(cdir, sp["file"]["name"])
    with open(f, "wb") as fh:
        fh.truncate(sp["file"]["size"])
    st = os.stat(f)
    json.dump({"sha256": sp["file"]["sha256"], "size": st.st_size, "mtime": st.st_mtime}, open(f + ".ok", "w"))
    r = df.resolve(model, "q35", fetch=False)
    check("replica worker (fetch=False): the cached file, never a download", r == f and os.environ.get("FLASH_DFLASH_MODEL") == f)
    os.environ.pop("FLASH_DFLASH_MODEL", None)
    r = df.resolve(model, "q35", wait=True)
    check("cached drafter resolved into FLASH_DFLASH_MODEL", r == f and os.environ.get("FLASH_DFLASH_MODEL") == f)
    check("the 27B env untouched", "QE_DFLASH" not in os.environ)
    os.environ.pop("FLASH_DFLASH_MODEL", None)
    # 3. off-switch; QE_DRAFTER / QE_MTP_FILE are 27B knobs (ignored for Qwen4)
    os.environ["FLASH_DFLASH"] = "0"
    check("FLASH_DFLASH=0: nothing resolved", df.resolve(model, "q35") is None and "FLASH_DFLASH_MODEL" not in os.environ)
    os.environ.pop("FLASH_DFLASH")
    os.environ["QE_DRAFTER"] = "mtp"
    os.environ["QE_MTP_FILE"] = os.path.join(root, "nope.safetensors")
    check("QE_DRAFTER / QE_MTP_FILE ignored for Qwen4", df.resolve(model, "q35", wait=True) == f)
    os.environ.pop("QE_DRAFTER"); os.environ.pop("QE_MTP_FILE"); os.environ.pop("FLASH_DFLASH_MODEL", None)
    # 4. the Qwen4 engine's own lookup: the sibling file; FLASH_DFLASH_MODEL alone when set
    sib = os.path.join(root, "models", sp["sibling"])
    os.makedirs(sib)
    sf = os.path.join(sib, "model.safetensors")
    open(sf, "wb").close()
    r = df.resolve(model, "q35")
    check("sibling drafter found by the engine's order", r == sf and "FLASH_DFLASH_MODEL" not in os.environ)
    os.environ["FLASH_DFLASH_MODEL"] = os.path.join(root, "missing.safetensors")
    check("env names a missing path: not the sibling (the engine uses the env alone)", df.resolve(model, "q35") is None)
    os.environ["FLASH_DFLASH_MODEL"] = sib
    r = df.resolve(model, "q35")
    check("env names a directory: its model.safetensors handed on as the file", r == sf and os.environ["FLASH_DFLASH_MODEL"] == sf)
    os.environ.pop("FLASH_DFLASH_MODEL")
    # 5. no MTP head: no drafter (the drafter runs only next to it)
    os.remove(sf)
    os.remove(os.path.join(model, "mtp.safetensors"))
    check("no MTP head: nothing resolved", df.resolve(model, "q35") is None)
    return ok[0]


def main():
    clean()
    try:
        with tempfile.TemporaryDirectory() as root:
            ok = run(root)
    finally:
        clean()
    print("test_dflash_fetch_q35:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
