"""Is the engine of a model there, does it have code for these cards, is it older than its sources.

python3 -m tools.setup.built --env: for build.sh: the tools that hw.tools() finds, as lines for the shell; exit code 3 with a sentence when this toolkit cannot compile here"""
import mmap
import os
import shlex
import struct
import sys

from .choices import MODELS, ROOT

SERIES = {"3000": ("86", "RTX 3000"), "4000": ("89", "RTX 4000"), "5000": ("120", "RTX 5000")}   # --for of build.sh: ARCHS, name
MAGIC = struct.pack("<I", 0xBA55ED50)
SOURCES = (".cu", ".cuh", ".cpp", ".h", ".inc", ".sh")


def series(cards):
    """the kinds of these cards, for --for"""
    arch = {(c.get("arch") or "").replace(".", "") for c in cards}
    return [k for k, (a, _) in SERIES.items() if a in arch]


def codes(path):
    """{(kind, number)}: what a library holds for cards: ("sass", 86) runs on that kind and later ones of the same generation, ("ptx", 86) on every later one (the driver
    compiles it at the start). Read from the headers of the fat binaries in the file: magic, version, size of the header, size; then an entry for each"""
    out = set()
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        at = m.find(MAGIC)
        while at >= 0:
            _, head, size = struct.unpack_from("<HHQ", m, at + 4)
            p, end = at + head, min(at + head + size, len(m))
            while p + 64 <= end:
                kind, _, h, n = struct.unpack_from("<HHIQ", m, p)
                if h < 64 or kind not in (1, 2):
                    break
                out.add(("ptx" if kind == 1 else "sass", struct.unpack_from("<I", m, p + 28)[0]))
                p += h + n
            at = m.find(MAGIC, max(p, at + 4))
    return out


def library(key, root=ROOT):
    return os.path.join(root, MODELS[key]["lib"])


def newest(key, root=ROOT):
    """the time of the newest source file of the engine"""
    out = 0.
    for d in (MODELS[key]["src"], "src/common"):
        for here, dirs, files in os.walk(os.path.join(root, d)):
            dirs[:] = [x for x in dirs if x not in ("tests", "__pycache__")]
            out = max([out, *(os.path.getmtime(os.path.join(here, f)) for f in files if f.endswith(SOURCES))])
    return out


def state(key, cards=(), root=ROOT):
    """"" (can be used), "missing", "cards" (no code for one of these cards) or "old" (a source file is newer)"""
    lib = library(key, root)
    if not os.path.exists(lib):
        return "missing"
    try:
        have = codes(lib)
    except (OSError, ValueError, struct.error):
        have = set()
    for c in cards:
        a = int((c.get("arch") or "0").replace(".", ""))
        if have and a and not any(n <= a and (kind == "ptx" or n // 10 == a // 10) for kind, n in have):
            return "cards"
    return "old" if newest(key, root) > os.path.getmtime(lib) else ""


def missing_series(key, cards):
    """--for of a build for these cards, with what the library has already; [] when build.sh finds it by itself"""
    try:
        have = {str(n) for _, n in codes(library(key))}
    except (OSError, ValueError, struct.error):
        have = set()
    return [k for k, (a, _) in SERIES.items() if a in have or k in series(cards)]


def main():
    from . import hw, prereq
    pc = {"tools": hw.tools()}
    if (pc["tools"].get("nvcc") or {}).get("clash"):
        print("build.sh: NVIDIA's CUDA Toolkit 13.1 cannot compile with the C library of this system (glibc 2.43 or newer).\n"
              "A corrected copy goes into your home folder, without administrator rights:  python3 -m tools.setup.prereq --install-cuda   (or run ./start.sh)", file=sys.stderr)
        sys.exit(3)
    env = prereq.build_env(pc)
    if os.path.dirname(env.get("CXX") or "") in os.environ.get("PATH", "").split(os.pathsep):
        env.pop("CXX")                             # (build.sh finds it by itself, in its own order)
    print("\n".join(f"export {k}={shlex.quote(env[k])}" for k in ("PATH", "CXX", "LD_RUN_PATH") if env.get(k) and env[k] != os.environ.get(k)))


if __name__ == "__main__":
    main()
