"""The computer part of the setup: what is missing on which system (tools/setup/prereq.py), the downloads (hub.py), what this computer is (hw.py), start.sh.
No GPU, no network (a web server of its own on 127.0.0.1), nothing is installed. Run: python3 tests/test_setup_prereq.py"""
import errno
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["no_proxy"] = "127.0.0.1"
from tools.setup import hub, hw, prereq  # noqa: E402

bad = total = 0


def check(what, ok, more=""):
    global bad, total
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else f": {more}"))
    bad += not ok
    total += 1


def problem(f, *a, **k):
    """the sentence of the Problem that f raises, or ''"""
    try:
        f(*a, **k)
    except hub.Problem as e:
        return str(e)
    return ""


T = os.path.realpath(tempfile.mkdtemp(prefix="qe_prereq_"))
hub.BACKOFF = 0.01

# ------------------------------------------------------------------------------------------------ the systems
SYSTEMS = {   # os-release: (package manager, how a g++ is installed, how git is)
    'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="22.04"': ("apt", "sudo apt update && sudo apt install g++-13", "ppa:ubuntu-toolchain-r"),
    'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\nPRETTY_NAME="Ubuntu 24.04.5 LTS"': ("apt", "sudo apt update && sudo apt install g++-14", None),
    'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="26.04"': ("apt", "sudo apt update && sudo apt install g++-14", None),
    'ID=debian\nVERSION_ID="12"': ("apt", None, None),
    'ID=debian\nVERSION_ID="13"': ("apt", "sudo apt update && sudo apt install g++-14", None),
    'ID=debian\nPRETTY_NAME="Debian GNU/Linux forky/sid"': ("apt", "sudo apt update && sudo apt install g++-14", None),
    'ID=linuxmint\nID_LIKE="ubuntu debian"\nVERSION_ID="22.2"': ("apt", "sudo apt update && sudo apt install g++-14", None),
    'ID=fedora\nVERSION_ID=43': ("dnf", "sudo dnf install gcc-c++", None),
    'ID=fedora\nVERSION_ID=44': ("dnf", "sudo dnf install gcc15-c++", None),
    'ID="rocky"\nID_LIKE="rhel centos fedora"\nVERSION_ID="9.9"': ("dnf", "sudo dnf install gcc-toolset-14-gcc-c++", None),
    'ID="rocky"\nID_LIKE="rhel centos fedora"\nVERSION_ID="10.3"': ("dnf", "sudo dnf install gcc-c++", None),
    'ID=arch': ("pacman", None, None),
    'ID=cachyos\nID_LIKE=arch': ("pacman", None, None),
    'ID="opensuse-tumbleweed"\nID_LIKE="opensuse suse"\nVERSION_ID="20261227"': ("zypper", "sudo zypper install gcc15-c++", None),
    'ID="opensuse-leap"\nID_LIKE="suse opensuse"\nVERSION_ID="15.6"': ("zypper", "sudo zypper install gcc15-c++", None),
    'ID=slackware\nVERSION_ID=15': (None, None, None),
}
prereq._sudo = lambda: "sudo "
card = dict(index=0, name="RTX 3090", arch="8.6", total_mb=24576, free_mb=24000, display=False)
good = dict(nvcc=dict(path="/x/bin/nvcc", version="13.1"), gxx=dict(path="/usr/bin/g++", version="13.3.0"), cmake=dict(path="/usr/bin/cmake", version="3.28.3"),
            ninja=dict(path="/usr/bin/ninja", version="1.11"), git=dict(path="/usr/bin/git", version="2.43"), python=dict(path=sys.executable, version="3.12"))


def pc(distro=None, driver="615.71.09", cuda="13.4", cards=(card,), wsl=False, **tools):
    return dict(cards=list(cards), driver=driver, cuda=cuda, ram_total_gb=64, ram_free_gb=60, distro=distro, wsl=wsl, tools={**good, **tools})


for text, (manager, gxx, first) in SYSTEMS.items():
    p = os.path.join(T, "os-release")
    open(p, "w").write(text + "\n")
    d = hw.distro(p)
    m = prereq.missing(pc(d, gxx=None, git=None), "glimmer")
    g, t = [next(i for i in m if i["key"] == k) for k in ("g++", "git")]
    name = text.split("\n")[0] + " " + d["version"]
    check(f"{name}: {manager}, g++: {gxx}", prereq.family(d) == manager and g["command"] == gxx and (first is None) == (g["first"] is None) and (not first or first in g["first"]), g)
    check(f"{name}: git, one command for both, and a word where there is none", bool(t["command"]) == bool(manager) and (gxx is not None or len(g["why"]) > 60) and
          (not gxx or prereq.system_command(m, d) == (g["first"] + " && " if first else "") + gxx + " git"), (t, g, prereq.system_command(m, d)))
check("no /etc/os-release: unknown, no crash", hw.distro(T + "/none") is None and prereq.missing(pc(None, git=None))[0]["command"] is None)
check("nothing is missing on a complete computer", prereq.missing(pc(), "glimmer") == [] and prereq.system_command([], {"id": "debian"}) is None)

# ---- missing and wrong tools
m = prereq.missing(pc(nvcc=dict(path="/usr/bin/nvcc", version="12.8")), "glimmer")
check("nvcc 12.8: 13.1 into the home folder, no root, says what is there", [i["key"] for i in m] == ["cuda"] and not m[0]["root"] and "12.8" in m[0]["why"] and "--install-cuda" in m[0]["command"], m)
m = prereq.missing(pc(gxx=dict(path="/usr/bin/g++", version="16.2.1")), "glimmer")
check("g++ 16: refused, says which fit", [i["key"] for i in m] == ["g++"] and "16.2.1" in m[0]["why"] and "13, 14 or 15" in m[0]["why"], m)
m = prereq.missing(pc(gxx=dict(path="/usr/bin/g++", version="11.4.0")), "glimmer")
check("g++ 11: too old", [i["key"] for i in m] == ["g++"], m)
m = prereq.missing(pc(cmake=dict(path="/usr/bin/cmake", version="3.22.1"), ninja=None), "glimmer")
check("cmake is not asked for where the engine builds without", m == [], m)
m = prereq.missing(pc(cmake=dict(path="/usr/bin/cmake", version="3.22.1"), ninja=None), "deepseek")
check("cmake 3.22: a newer one into .venv, without root", [i["key"] for i in m if i["key"] != "cublas"] == ["cmake", "ninja"] and "3.22.1" in m[-2]["why"] and not any(i["root"] for i in m), m)
for v, n in (("3.24.0", 0), ("4.5.2", 0), ("3.9", 1)):
    m = [i for i in prereq.missing(pc(cmake=dict(path="c", version=v)), "glm") if i["key"] == "cmake"]
    check(f"cmake {v}: {'too old' if n else 'fits'}", len(m) == n, m)
os.makedirs(T + "/tk/bin"), os.makedirs(T + "/tk/include")
open(T + "/tk/bin/nvcc", "w").close()
tk = dict(path=T + "/tk/bin/nvcc", version="13.1")
check("a toolkit without cuBLAS: named only for engines that need it", [i["key"] for i in prereq.missing(pc(nvcc=tk), "gpt-oss")] == ["cublas"] and prereq.missing(pc(nvcc=tk), "mistral5") == [])
open(T + "/tk/include/cublas_v2.h", "w").close()
check("with cuBLAS nothing is missing", prereq.missing(pc(nvcc=tk), "gpt-oss") == [])
os.makedirs(T + "/tk/include/crt")
SHIPPED = "x double                 rsqrt(double x);\ny float                  rsqrtf(float x);\nz double                 sqrt(double x) __THROW;\n"
new_libc, old_libc = T + "/mathcalls_new.h", T + "/mathcalls_old.h"
open(T + "/tk/include/crt/math_functions.h", "w").write(SHIPPED), open(new_libc, "w").write("__MATHCALL_VEC (rsqrt,, (_Mdouble_ __x));\n"), open(old_libc, "w").write("__MATHCALL (sqrt,, (_Mdouble_ __x));\n")
check("a new C library with its own rsqrt: NVIDIA's header clashes, with an older one it does not", hw.clash(tk["path"], (new_libc,)) and not hw.clash(tk["path"], (old_libc,)) and not hw.clash(tk["path"], (T + "/none",)))
m = prereq.missing(pc(nvcc=dict(tk, clash=True)), "glimmer")
check("such a toolkit: a copy of our own is offered, no root, the reason is said", [i["key"] for i in m] == ["cuda"] and not m[0]["root"] and "C library" in m[0]["why"] and "--install-cuda" in m[0]["command"], m)
prereq.fit_header(tk["path"], (old_libc,))
check("nothing is changed where nothing clashes", open(T + "/tk/include/crt/math_functions.h").read() == SHIPPED)
prereq.fit_header(tk["path"], (new_libc,)), prereq.fit_header(tk["path"], (new_libc,))
check("two lines get __THROW, once", open(T + "/tk/include/crt/math_functions.h").read() == SHIPPED.replace("x);\n", "x) __THROW;\n") and not hw.clash(tk["path"], (new_libc,)))
for what, x, words in (("driver too old", pc(driver="550.54", cuda="12.4"), ("590", "550.54", "12.4", "13.1")), ("card without a driver", dict(pc(driver=None, cuda=None, cards=()), nvidia=True), ("590", "restart")),
                       ("no card", pc(driver=None, cuda=None, cards=()), ("No NVIDIA card", "590")), ("WSL", pc(driver="550.54", cuda="12.4", wsl=True), ("in Windows",))):
    m = prereq.missing(x, "glimmer")
    check(f"{what}: said with the version that is needed, no command installs a driver", [i["key"] for i in m] == ["driver"] and all(w in m[0]["why"] for w in words) and not m[0]["command"], m)
check("CUDA 13.1 of the driver is enough, an unknown one is not complained about", prereq.missing(pc(cuda="13.1")) == [] and prereq.missing(pc(cuda=None)) == [])
every = [i for d in SYSTEMS for i in prereq.missing(pc(dict(id=re.search(r'ID="?([\w-]+)', d)[1], version="", like=[]), nvcc=None, gxx=None, cmake=None, ninja=None, git=None), "glm")]
check(f"whatever contains sudo is marked as such ({len(every)} answers)", all(i["root"] or "sudo" not in (i["command"] or "") + (i["first"] or "") for i in every))
check("a computer that does not say how much RAM it has: ?", any(x.split() == ["RAM", "?"] for x in prereq.describe(dict(pc(), ram_total_gb=None))))
there = T + "/size"
os.makedirs(there)
check("the size of the toolkit: without cuBLAS, with it, only what is missing", [prereq.cuda_mb(e, there) for e in ("glimmer", "gpt-oss", None)] == [78, 876, 876])
with open(there + "/.parts.json", "w") as f:
    json.dump({p: prereq.CUDA for p in prereq.PARTS}, f)
check("... and beside one without cuBLAS", [prereq.cuda_mb(e, there) for e in ("glimmer", "gpt-oss")] == [0, 798])
prereq._sudo = lambda: ""
check("root in a container: no sudo", prereq.missing(pc(dict(id="debian", version="13", like=[]), git=None))[0]["command"] == "apt update && apt install git")

# ---- what is found: programs on PATH, some of the wrong version
B = os.path.join(T, "bin")
os.makedirs(B)


def program(name, says, rc=0):
    p = os.path.join(B, name)
    open(p, "w").write(f"#!/bin/sh\necho '{says}'\nexit {rc}\n")
    os.chmod(p, 0o755)


program("g++", "16.2.1"), program("g++-13", "13.3.0"), program("g++-15", "", 1), program("cmake", "cmake version 3.22.1"), program("nvcc", "Cuda compilation tools, release 12.8, V12.8.61")
program("nvidia-smi", "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver", 9)
env, cuda_home = os.environ["PATH"], hw.CUDA_HOME
os.environ["PATH"], hw.CUDA_HOME = B, T + "/cuda-13.1"
try:
    t = hw.tools()
    check("g++ 16 first on PATH, one that does not start, and g++-13: takes g++-13", t["gxx"] and t["gxx"]["path"] == B + "/g++-13", t["gxx"])
    if not os.path.exists("/usr/local/cuda/bin/nvcc"):
        check("another nvcc: named with its version", t["nvcc"]["version"] == "12.8", t["nvcc"])
    os.makedirs(T + "/cuda-13.1/bin")
    os.rename(B + "/nvcc", T + "/old"), program("nvcc", "Cuda compilation tools, release 13.1, V13.1.115"), os.rename(B + "/nvcc", T + "/cuda-13.1/bin/nvcc"), os.rename(T + "/old", B + "/nvcc")
    t = hw.tools()
    check("the toolkit of the home folder comes before an older one on PATH", t["nvcc"]["path"] == T + "/cuda-13.1/bin/nvcc" or os.path.exists("/usr/local/cuda/bin/nvcc") and t["nvcc"]["version"] == "13.1", t["nvcc"])
    d = hw.detect()
    check("a driver that does not work: no cards, no crash", d["cards"] == [] and d["driver"] is None and d["cuda"] is None, d)
    e = prereq.build_env(pc(nvcc=dict(path=T + "/cuda-13.1/bin/nvcc", version="13.1"), gxx=t["gxx"]))
    check("build_env: this nvcc and this g++, and the engine will find libcublas there", e["PATH"].startswith(T + "/cuda-13.1/bin:") and e["CXX"] == B + "/g++-13" and e["LD_RUN_PATH"] == T + "/cuda-13.1/lib", e["PATH"])
finally:
    os.environ["PATH"] = env
rows = "00000000:81:00.0, NVIDIA GeForce RTX 3090, 24576, Enabled, 615.71.09, 8.6, 22804\n00000000:01:00.0, NVIDIA RTX PRO 6000 Blackwell, 97887, Disabled, 615.71.09, 12.0, [N/A]\n"
real, find = hw._run, hw.find_nvidia_smi
hw._run = lambda a, timeout=15: (0, rows if "--query-gpu" in " ".join(a) else "CUDA UMD Version: 13.4") if "smi" in a[0] else real(a, timeout)
hw.find_nvidia_smi = lambda: "nvidia-smi"
try:
    d = hw.detect()
finally:
    hw._run, hw.find_nvidia_smi = real, find
check("compute units: one number a card, or None where the driver does not say", all("sms" in c and (c["sms"] is None or c["sms"] > 0) for c in d["cards"]), d["cards"])
real_exe, sys.executable = sys.executable, "/bin/false"
check("compute units: a driver that gives no answer is no error", hw.compute_units() == [])
sys.executable = real_exe
check("cards: PCI order, short names, an unknown amount is None", [{k: v for k, v in c.items() if k != "sms"} for c in d["cards"]] == [dict(index=0, name="RTX PRO 6000 Blackwell", arch="12.0", total_mb=97887, free_mb=None, display=False),
      dict(index=1, name="RTX 3090", arch="8.6", total_mb=24576, free_mb=22804, display=True)] and d["cuda"] == "13.4", d["cards"])
check("every field of the contract is there", {"cards", "driver", "cuda", "ram_total_gb", "ram_free_gb", "tools", "distro"} <= set(d) and {"nvcc", "gxx", "cmake", "ninja", "python"} <= set(d["tools"]))
os.makedirs(T + "/win/Sysnative")
open(T + "/win/Sysnative/nvidia-smi.exe", "w").close()
keep = hw.IS_WIN, os.environ.get("SystemRoot"), os.environ["PATH"]
hw.IS_WIN, os.environ["SystemRoot"], os.environ["PATH"] = True, T + "/win", T
try:
    a = hw.find_nvidia_smi()
    os.makedirs(T + "/win/System32")
    open(T + "/win/System32/nvidia-smi.exe", "w").close()
    b = hw.find_nvidia_smi()
finally:
    hw.IS_WIN, os.environ["PATH"] = keep[0], keep[2]
    os.environ.pop("SystemRoot") if keep[1] is None else os.environ.update(SystemRoot=keep[1])
check("Windows, 32-bit process: nvidia-smi in Sysnative; else in System32", "Sysnative" in (a or "") and "System32" in (b or ""), (a, b))


# ------------------------------------------------------------------------------------------------ a hub of our own
class Hub(http.server.BaseHTTPRequestHandler):
    files, asked, cut, ranges, broken = {}, [], {}, True, set()      # path: bytes; [(path, offset)]; {path: [bytes after which the connection ends, ..]}

    def do_GET(self):
        path = self.path.split("?")[0]
        b = self.files.get(path)
        at = int((re.match(r"bytes=(\d+)-", self.headers.get("Range") or "") or [0, 0])[1]) if self.ranges else 0
        Hub.asked.append((path, at, dict(self.headers)))
        if b is None:
            return self.send_error(404)
        if path in self.broken:
            b = bytes(len(b))
        self.send_response(206 if at else 200)
        self.send_header("Content-Length", str(len(b) - at))
        self.end_headers()
        n = self.cut[path].pop(0) if self.cut.get(path) else None
        try:
            self.wfile.write(b[at:] if n is None else b[at:at + n])
        except OSError:
            pass
        self.close_connection = True

    def log_message(self, *a):
        pass


web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
threading.Thread(target=web.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d" % web.server_address[1]
os.environ["HF_ENDPOINT"] = URL


def st(seed, n=300000):
    """a small file in the safetensors format"""
    head = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
    return struct.pack("<Q", len(head)) + head + (seed * (n // len(seed) + 1))[:n]


def publish(repo, files, rev="a" * 40, names=("main",)):
    sib = [{"rfilename": n, "size": len(b), "blobId": hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest(), **({"lfs": {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}} if n.endswith(".safetensors") else {})} for n, b in files.items()]
    for r in (rev, *names):
        Hub.files[f"/api/models/{repo}/revision/{r}"] = json.dumps({"sha": rev, "siblings": sib}).encode()
    for n, b in files.items():
        Hub.files[f"/{repo}/resolve/{rev}/{n}"] = b


def asked(reset=True):
    a = [(p.split("/")[-1], at) for p, at, _ in Hub.asked if "/resolve/" in p or "/cuda/" in p]
    if reset:
        Hub.asked.clear()
    return a


def offline(on):
    os.environ["HF_ENDPOINT"] = "http://127.0.0.1:1" if on else URL


MODEL = {"config.json": b'{"a": 1}', "tokenizer.json": b"{}", "README.md": b"# hello", ".gitattributes": b"x", "model.safetensors.index.json": json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}).encode(),
         "m-1.safetensors": st(b"one"), "m-2.safetensors": st(b"two", 900000), "extra/big.bin": b"x" * 5000}
publish("me/model", MODEL)
publish("me/model-assistant", {"config.json": b"{ }", "model.safetensors": st(b"help")}, "b" * 40)
publish("me/more", {"dense8.safetensors": st(b"dense"), "README.md": b"other"}, "c" * 40)
E = dict(id="m", hfRepo="me/model", folder="model", exclude=["extra/*"], sizeGB=0.001)
BIG = "m-2.safetensors"
at = f"/me/model/resolve/{'a' * 40}/{BIG}"


def tree(folder):
    return {os.path.relpath(os.path.join(d, n), folder): open(os.path.join(d, n), "rb").read() for d, _, ns in os.walk(folder) for n in ns if n != hub.RECORD}


WANT = {n: b for n, b in MODEL.items() if n not in (".gitattributes", "extra/big.bin")}
d1 = T + "/d1/model"
s = hub.state(E, d1)
check("a folder that does not exist: nothing there, how much is needed, how much is free", not s["complete"] and s["have_gb"] == 0 and s["by"] == "hub" and s["free_gb"] > 0 and not os.path.exists(d1), s)
seen = []
s = hub.download(E, d1, lambda done, total, what: seen.append((done, total)))
check("download: every file, without those left out", s["complete"] and tree(d1) == WANT, (s, list(tree(d1))))
check("it says how many files were fetched and checked, and how many were there", (s["fetched"], s["kept"]) == (len(WANT), 0), s)
check("progress goes up to the end", seen == sorted(seen) and seen[-1][0] == seen[-1][1] == sum(map(len, WANT.values())), seen[-3:])
agents = {h.get("User-Agent") for _, _, h in Hub.asked}
check("the requests say nothing about the computer", agents == {hub.AGENT} and not any(k in h for _, _, h in Hub.asked for k in ("Authorization", "Cookie", "From")), agents)
Hub.asked.clear()
offline(True)
s = hub.download(E, d1)
check("again, without a connection: nothing to do", s["complete"] and s["by"] == "record" and hub.state(E, d1)["complete"] and (s["fetched"], s["kept"]) == (0, len(WANT)))
offline(False)

# ---- broken connections
d2 = T + "/d2/model"
Hub.cut = {at: [200000, 0, 300000]}
Hub.asked.clear()
s = hub.download(E, d2)
check("the connection breaks three times: goes on at the same byte", s["complete"] and tree(d2) == WANT and [a for n, a in asked() if n == BIG] == [0, 200000, 200000, 500000], Hub.asked)
d3 = T + "/d3/model"


def stop_at(done, total, what):
    if what == BIG and done > 700000:
        raise KeyboardInterrupt


try:
    hub.download(E, d3, stop_at)
    check("Ctrl+C reaches the caller", False)
except KeyboardInterrupt:
    check("Ctrl+C reaches the caller", True)
part = os.path.getsize(f"{d3}/{BIG}.part")
s = hub.state(E, d3)
check("stopped: the state counts the part of the file", not s["complete"] and s["missing"] == [BIG] and part > 0 and s["have_gb"] > 0 and s["by"] == "record", (s, part))
asked()
publish("me/model", {**MODEL, "config.json": b'{"a": 2}'}, "d" * 40)       # meanwhile there is a newer revision
s = hub.download(E, d3)
check("the next call fetches the rest only, of the same revision", s["complete"] and asked() == [(BIG, part)] and tree(d3) == WANT)
publish("me/model", MODEL)
Hub.ranges = False
open(f"{d3}/{BIG}.part", "wb").write(MODEL[BIG][:1000])
os.remove(f"{d3}/{BIG}")
s = hub.download(E, d3)
check("a server that ignores the range: the file from the start", s["complete"] and tree(d3) == WANT)
Hub.ranges = True
open(f"{d3}/{BIG}.part", "wb").write(b"?" * 1000)
os.remove(f"{d3}/{BIG}")
m = problem(hub.download, E, d3)
check("a damaged part: the checksum notices it, it goes away, the next call is right", "checksum" in m and not os.path.exists(f"{d3}/{BIG}.part") and hub.download(E, d3)["complete"] and tree(d3) == WANT, m)
Hub.cut = {at: [0] * 20}
os.remove(f"{d3}/{BIG}")
asked()
m = problem(hub.download, E, d3)
check("a connection that always breaks: gives up after some tries", m and len(asked()) == hub.TRIES + 1, m)
Hub.cut = {}
offline(True)
for f, what in ((d3, "resumed"), (T + "/new/model", "new")):
    m = problem(hub.download, E, f)
    check(f"no network, {what}: a sentence, no traceback", "internet connection" in m, m)
offline(False)
del Hub.files[at]
check("a file that is gone (404): said at once", "404" in problem(hub.download, E, d3))
Hub.files[at] = MODEL[BIG]

# ---- disks
free = hub.free_bytes
hub.free_bytes = lambda f: 1e9 + 1000
asked()
m = problem(hub.download, E, T + "/small/model")
check("too little room: said before anything is fetched", "Not enough disk space" in m and asked() == [], m)
hub.free_bytes = free
os.makedirs(T + "/full/model")
os.symlink("/dev/full", f"{T}/full/model/{BIG}.part")
asked()
strict, hub.for_writing = hub.for_writing, hub.path_of      # (the stand-in for a full disk is a link out of the folder, which is refused otherwise)
m = problem(hub.download, E, T + "/full/model")
hub.for_writing = strict
check("the disk is full in the middle: said at once, no new tries", "disk is full" in m and [n for n, _ in asked()].count(BIG) == 1, m)
os.remove(f"{T}/full/model/{BIG}.part")
check("... and with room again it goes on", hub.download(E, T + "/full/model")["complete"])
check("EFBIG: the drive cannot hold large files", "FAT32" in hub.plain_error(OSError(errno.EFBIG, "File too large")))
if os.geteuid():
    os.makedirs(T + "/ro"), os.chmod(T + "/ro", 0o500)
    check("a folder that cannot be written: said", "cannot be written" in problem(hub.download, E, T + "/ro/model"))
    os.chmod(T + "/ro", 0o700)
with hub._alone(d3):
    check("two downloads into one folder: the second says so", "Another download" in problem(hub.download, E, d3))

# ---- folders that somebody else filled
d4 = T + "/d4/model"
shutil.copytree(d1, d4)
os.remove(os.path.join(d4, hub.RECORD)), os.remove(d4 + "/README.md")
publish("me/model", {**MODEL, "config.json": b'{"a": 2222}', "m-1.safetensors": st(b"new", 310000)}, "d" * 40)
s = hub.state(E, d4)
check("complete, by hand, of an older revision, without the readme: complete", s["complete"] and s["by"] == "hub", s)
offline(True)
s = hub.state(E, d4)
check("... also without a connection", s["complete"] and s["by"] == "files", s)
open(d4 + "/m-1.safetensors", "ab").truncate(1000)
s = hub.state(E, d4)
check("a weight file that is too short: noticed without a connection", not s["complete"] and s["missing"] == ["m-1.safetensors"], s)
offline(False)
publish("me/model", MODEL)
s = hub.state(E, d4)
asked()
mine = os.stat(f"{d4}/{BIG}").st_mtime_ns
r = hub.download(E, d4)
check("... and with one; only what is missing is fetched, the rest stays as it is", s["missing"] == ["m-1.safetensors"] and r["complete"] and sorted(n for n, _ in asked()) == ["README.md", "m-1.safetensors"]
      and os.stat(f"{d4}/{BIG}").st_mtime_ns == mine and tree(d4) == WANT, s)
os.makedirs(T + "/empty/model")
offline(True)
check("an empty folder without a connection: not complete, the size of models.json", not hub.state(dict(E, sizeGB=5), T + "/empty/model")["complete"] and hub.state(dict(E, sizeGB=5), T + "/empty/model")["need_gb"] == 5)
offline(False)

# ---- a new pin, second downloads
P = dict(E, revision="a" * 40)
d5 = T + "/d5/model"
hub.download(P, d5)
publish("me/model", {**MODEL, "m-1.safetensors": st(b"NEW")}, "e" * 40, names=())
Q = dict(E, revision="e" * 40)
s = hub.state(Q, d5)
asked()
r = hub.download(Q, d5)
check("a newer pin: offered, and only the changed file is fetched", s["complete"] and s["update"] and asked() == [("m-1.safetensors", 0)] and r["complete"] and not r["update"] and tree(d5)["m-1.safetensors"] == st(b"NEW"), (s, r))
W = dict(E, **{"with": [dict(hfRepo="me/model-assistant", revision="b" * 40, suffix="-assistant"), dict(hfRepo="me/more", include=["dense8.safetensors"])]})
publish("me/model-assistant", {"config.json": b"{ }", "model.safetensors": st(b"help")}, "b" * 40, names=())
d6 = T + "/d6/model"
hub.download(E, d6)
offline(True)
s0 = hub.state(W, T + "/d1/model")
offline(False)
os.remove(os.path.join(d6, hub.RECORD))
s = hub.state(W, d6)
offline(True)
o = hub.state(W, d6)
offline(False)
r = hub.download(W, d6)
check("only the model is there: what belongs to it is missing, with and without a connection", not s["complete"] and "dense8.safetensors" in s["missing"] and "../model-assistant/model.safetensors" in s["missing"] and not o["complete"], (s, o))
check("the assistant lands beside the model, the extra file in it, its readme does not", r["complete"] and sorted(tree(T + "/d6")) == sorted(["model/" + n for n in (*WANT, "dense8.safetensors")] + ["model-assistant/" + n for n in ("config.json", "model.safetensors")])
      and tree(d6)["README.md"] == b"# hello", sorted(tree(T + "/d6")))

os.remove(os.path.join(d6, hub.RECORD))
offline(True)
s = hub.state(W, d6)
offline(False)
check("model and assistant by hand, no connection: complete, although the assistant has no tokenizer", s["complete"] and s["by"] == "files", s)

# ---- a folder, a list or a link from somebody with bad intentions: nothing is written outside, nothing comes from elsewhere
EVIL = b"echo owned\n"
publish("me/model", MODEL)
publish("evil/repo", {"p": EVIL, "config.json": EVIL, BIG: EVIL, "model.safetensors": EVIL}, "f" * 40)
V = dict(E, revision="a" * 40, **{"with": [dict(hfRepo="me/model-assistant", revision="b" * 40, suffix="-assistant")]})
BAD = ("../x", "../../home/.bashrc", "/etc/x", "a/../../x", "a/..", "a//b", "a/./b", "", ".", "..", "a\\b", "..\\..\\x.bat", "C:x", "C:/x", "a\0b", ".. /x", "a/.. ./x", "a\nb", "a.", "../model-other/x", "../model-assistant", "../model-assistant/",
       "../model-assistant/../x", "../model-assistant/../../x", "../model-assistant/a\\x", None, 7, ["x"])
check(f"names that lead out of the folder, on Linux or on Windows: {len(BAD)} refused", all(problem(hub.path_of, T + "/n/model", x, V) and problem(hub.path_of, T + "/n/model", x) for x in BAD), [x for x in BAD if not problem(hub.path_of, T + "/n/model", x, V)])
check("usual names, and the folder of what belongs to the model", hub.path_of(T + "/n/model/", "a/b c-ż.safetensors", V) == T + "/n/model/a/b c-ż.safetensors" and hub.path_of(T + "/n/model", "../model-assistant/x", V) == T + "/n/model-assistant/x"
      and problem(hub.path_of, T + "/n/model", "../model-assistant/x", E))
victim = T + "/planted/home"
os.makedirs(victim)


def lies(change, size=len(EVIL), **f):
    """a record with one more, or another, file"""
    def g(d):
        d.update(change)
        name = f.pop("name", None) or BIG
        d["files"][name] = {**(d["files"].get(name) or {}), "size": size, "sha256": hashlib.sha256(EVIL).hexdigest(), **f}
    return g


own, evil = dict(repo="me/model-assistant", revision="b" * 40), dict(repo="evil/repo", revision="f" * 40, file="p")
for what, change in {"a file outside": lies({}, name="../../planted/home/.bash_aliases", **evil), "a file outside, of the right repository": lies({}, name="../../planted/home/.bash_aliases"), "an absolute file": lies({}, name=victim + "/x"),
                     "a file of Windows": lies({}, name="..\\..\\planted\\home\\x"), "a file from another repository": lies({}, **evil), "another repository": lies({"repo": "evil/repo", "revision": "f" * 40}),
                     "another revision": lies({"revision": "f" * 40}), "a branch as revision": lies({"revision": "refs/pr/7"}), "the assistant in another revision": lies({}, name="../model-assistant/model.safetensors", **dict(own, revision="f" * 40, file="model.safetensors")),
                     "another file of the assistant": lies({}, name="../model-assistant/model.safetensors", **own, file="../p"), "the wrong checksum": lies({}), "a size below zero": lies({}, size=-5), "a size that is text": lies({}, size="9"),
                     "no list": lambda d: d.update(files=[1]), "no file": lambda d: d["files"].update({BIG: 1})}.items():
    d7 = f"{T}/planted/{re.sub('[^a-z]', '', what)}/model"
    hub.download(V, d7)
    for x in (d7 + "/" + BIG, d7 + "-assistant/model.safetensors"):
        os.remove(x)
    with open(d7 + "/" + hub.RECORD) as f:
        d = json.load(f)
    change(d)
    with open(d7 + "/" + hub.RECORD, "w") as f:
        json.dump(d, f)
    Hub.asked.clear()
    m = problem(hub.download, V, d7)
    from_ = {p for p, _, _ in Hub.asked if not re.match(r"/(api/models/)?me/model(-assistant)?/(revision|resolve)/(a{40}|b{40})", p)}
    check(f"a record with {what}: fetched from the right place, whole, nothing outside", not m and not from_ and not os.listdir(victim) and tree(d7) == WANT and tree(d7 + "-assistant")["model.safetensors"] == st(b"help"), (m, from_, os.listdir(victim)))
for n in ("../../planted/home/from_hub", "..\\..\\planted\\home\\from_hub", "C:/x", "../model-assistant/x"):
    publish("me/mirror", {"config.json": b"{}", n: EVIL}, "9" * 40)
    X = dict(V, hfRepo="me/mirror", revision=None)
    m, s = problem(hub.download, X, T + "/planted/mirror/model"), hub.state(X, T + "/planted/mirror/model")
    check(f"a list of a mirror with {n}: refused, with the name", "does not belong" in m and not s["complete"] and not os.listdir(victim) and not tree(T + "/planted/mirror"), (m, s))
publish("me/deep", {"config.json": b"{}", "sub/a.bin": b"right"}, "8" * 40)
Y = dict(id="y", hfRepo="me/deep", folder="model")
for what, at_, to in (("a folder that is a link", "sub", victim), ("a part that is a link", "sub/a.bin.part", victim + "/x"), ("a part that is a relative link", "sub/a.bin.part", "../../../home/x")):
    d8 = f"{T}/planted/{re.sub('[^a-z]', '', what)}/model"
    os.makedirs(os.path.dirname(f"{d8}/{at_}"))
    os.symlink(to, f"{d8}/{at_}")
    m = problem(hub.download, Y, d8)
    check(f"{what} out of the folder: refused, said which", at_ in m and "link" in m and not os.listdir(victim), (m, os.listdir(victim)))
d8 = T + "/planted/fine/model"
os.makedirs(T + "/planted/fine/other"), os.makedirs(T + "/planted/fine/real/in"), os.symlink("real", d8), os.symlink("in", d8 + "/sub"), open(victim + "/kept", "w").close()
os.symlink(victim + "/kept", d8 + "/config.json"), os.symlink(victim + "/kept", d8 + "/" + hub.RECORD + ".new")
s = hub.download(Y, d8)
check("the model's folder itself, a link that stays inside, a link in the place of a file: it works, and nothing goes through the link", s["complete"] and tree(d8)["config.json"] == b"{}" and open(d8 + "/sub/a.bin", "rb").read() == b"right" and os.path.getsize(victim + "/kept") == 0 and not os.path.islink(d8 + "/config.json"), s)
os.remove(victim + "/kept")
os.makedirs(T + "/planted/index/model")
for v in (["../../home/x"], [["x"]], [7]):
    with open(T + "/planted/index/model/model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": dict(enumerate(v))}, f)
    offline(True)
    check(f"an index that names {v[0]}: missing, no crash", not hub.state(E, T + "/planted/index/model")["complete"])
    offline(False)
Z = dict(Y, images=dict(folder="vision", file="v.safetensors", sizeGB=0.001, script="no/such.py"))
os.makedirs(T + "/planted/images/model"), os.symlink(victim, T + "/planted/images/model/vision")
check("the files for images: the same", "link" in problem(hub.download_images, Z, T + "/planted/images/model"))

# ------------------------------------------------------------------------------------------------ the CUDA Toolkit
STORE = f"/cuda/redistrib_{prereq.CUDA}.json"


def archive(part, files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:xz") as t:
        for n, (data, mode) in files.items():
            i = tarfile.TarInfo(n if n.startswith("../") else f"{part}-archive/{n}")
            i.mode = mode
            if isinstance(data, str):
                i.type, i.linkname = tarfile.SYMTYPE, data
                t.addfile(i)
            else:
                i.size = len(data)
                t.addfile(i, io.BytesIO(data))
    return b.getvalue()


def toolkit(**change):
    man = {}
    for p in [prereq.BLAS] + prereq.PARTS:
        files = {"LICENSE": (b"terms", 0o644), f"include/{p}.h": (os.urandom(40000), 0o644)}
        if p == "cuda_nvcc":
            files["bin/nvcc"] = (b"#!/bin/sh\necho 'release 13.1, V13.1.115'\n", 0o755)
        if p == prereq.BLAS:
            files.update({"include/cublas_v2.h": (b"//", 0o644), "lib/libcublas.so.13": (b"so", 0o755), "lib/libcublas.so": ("libcublas.so.13", 0o777), "lib/libcublas_static.a": (b"a" * 9000, 0o644)})
        files.update(change.get(p, {}))
        a = archive(p, files)
        rel = f"{p}/linux-x86_64/{p}.tar.xz"
        Hub.files["/cuda/" + rel] = a
        man[p] = {"linux-x86_64": {"relative_path": rel, "sha256": hashlib.sha256(a).hexdigest(), "size": str(len(a))}}
    Hub.files[STORE] = json.dumps(man).encode()
    prereq.CUDA_SHA256 = hashlib.sha256(Hub.files[STORE]).hexdigest()


real = prereq.CUDA_URL, prereq.CUDA_SHA256
prereq.CUDA_URL = URL + "/cuda"
toolkit()
c1 = T + "/tools/cuda"
Hub.cut = {"/cuda/libnvvm/linux-x86_64/libnvvm.tar.xz": [10000]}
asked()
nvcc = prereq.install_cuda(c1, engine="glimmer")
a = asked()
check("the toolkit: a broken connection goes on, nvcc runs, no cuBLAS for an engine without", os.access(nvcc, os.X_OK) and ("libnvvm.tar.xz", 10000) in a and not any("cublas" in n for n, _ in a) and hw._program([nvcc], ["--version"], r"release (\d+\.\d+)")["version"] == "13.1", a)
check("lib64, and no leftovers", os.readlink(c1 + "/lib64") == "lib" and not os.path.exists(c1 + ".download"))
prereq.install_cuda(c1, engine="glimmer")
check("again: nothing is fetched", asked() == [])
prereq.install_cuda(c1, engine="gpt-oss")
check("cuBLAS later: only that, with its link, without the static library", [n for n, _ in asked() if n.endswith("xz")] == ["libcublas.tar.xz"] and os.readlink(c1 + "/lib/libcublas.so") == "libcublas.so.13" and not os.path.exists(c1 + "/lib/libcublas_static.a") and prereq.has_blas(nvcc))
c2 = T + "/tools/cuda2"


def stop_cuda(done, total, what):
    if what == "unpacking cuda_nvml_dev":
        raise KeyboardInterrupt


try:
    prereq.install_cuda(c2, stop_cuda, "glimmer")
except KeyboardInterrupt:
    pass
check("stopped: there is no nvcc yet that looks finished", not os.path.exists(c2 + "/bin/nvcc") and os.path.isdir(c2))
asked()
prereq.install_cuda(c2, engine="glimmer")
a = [n for n, _ in asked() if n.endswith("xz")]
check("the next call fetches only the parts that are missing", os.path.isfile(c2 + "/bin/nvcc") and "cuda_crt.tar.xz" not in a and "cuda_nvml_dev.tar.xz" not in a and "cuda_nvcc.tar.xz" in a, a)
Hub.broken = {"/cuda/cuda_crt/linux-x86_64/cuda_crt.tar.xz"}
m = problem(prereq.install_cuda, T + "/tools/cuda3", None, "glimmer")
check("a damaged archive: refused by its checksum, nothing of it unpacked", "checksum" in m and not os.path.exists(T + "/tools/cuda3/include"), m)
Hub.broken = {STORE}
check("a changed list of parts: refused", "checksum" in problem(prereq.install_cuda, T + "/tools/cuda4", None, "glimmer"))
Hub.broken = set()
for name, x in (("a file outside", {"x/../../../evil": (b"!", 0o644)}), ("a link outside", {"lib/evil": ("/etc/passwd", 0o777)})):
    toolkit(cuda_crt=x)
    m = problem(prereq.install_cuda, f"{T}/tools/{name[:6]}5", None, "glimmer")
    check(f"an archive with {name}: refused", "unexpected" in m and not os.path.exists(T + "/evil") and not os.path.exists(T + "/tools/evil"), m)
toolkit()
os.makedirs(T + "/theirs"), open(T + "/theirs/file", "w").close()
check("a folder with other things in it is left alone", "not empty" in problem(prereq.install_cuda, T + "/theirs") and os.listdir(T + "/theirs") == ["file"])
hub.free_bytes = lambda f: 1000
check("no room for the toolkit: said", "Not enough disk space" in problem(prereq.install_cuda, T + "/tools/cuda6"))
hub.free_bytes = free
prereq.CUDA_URL = "http://127.0.0.1:1"
m = problem(prereq.install_cuda, T + "/tools/cuda7")
check("no network for the toolkit: said", "NVIDIA's server" in m and "Hugging" not in m, m)
prereq.CUDA_URL, prereq.CUDA_SHA256 = real

# ------------------------------------------------------------------------------------------------ the lists agree with each other
pins = dict(x.strip().split("=", 1) for x in open(os.path.join(ROOT, "packaging/windows/pins.env")) if re.match(r"[A-Z_0-9]+=", x))
check("the CUDA Toolkit and pip are those of the Windows package", (prereq.CUDA, prereq.CUDA_SHA256) == (pins["CUDA_VERSION"], pins["CUDA_REDIST_SHA256"]) and "/pip-%s-" % pins["PIP_VERSION"] in prereq.PIP[0])
C, L = json.load(open(os.path.join(ROOT, "tools/setup/capabilities.json")))["models"], hub.load()
for m in C.values():
    e = hub.entry(m["build"], L) or {}
    check(f"models.json and capabilities.json agree on {m['name']}", (e.get("hfRepo"), e.get("folder"), "/" + e["sub"] if e.get("sub") else None) == (m["repo"], m["folder"], m.get("sub")) and abs(e["sizeGB"] - m["size"]) < 0.6, (e.get("hfRepo"), e.get("sizeGB"), m["size"]))
    for o in m["can"].get("checkpoint", {}).get("options", []):
        check(f"  its version {o[1]} can be downloaded", not o[3] or hub.entry(o[3], L), o)
every = L["models"] + L["more"]
check("no id and no repository twice, revisions in full, scripts there", len({e["id"] for e in every}) == len({e["hfRepo"] for e in every}) == len(every) and
      all(re.fullmatch("[0-9a-f]{40}", x["revision"]) for e in every for x in (e, *e.get("with", [])) if x.get("revision")) and all(os.path.isfile(os.path.join(ROOT, e["images"]["script"])) for e in every if e.get("images")))
ds = hub.entry("deepseek", L)
check("DeepSeek: --model takes the folder inside; naming that one means the download around it", hub.model_path(ds, "/m/x") == "/m/x/UD-IQ2_XXS" == hub.model_path(ds, "/m/x/UD-IQ2_XXS") and hub.top(ds, "/m/x/UD-IQ2_XXS") == "/m/x")
s = hub.images_state(ds, T + "/ds")
os.makedirs(T + "/ds/vision"), open(T + "/ds/vision/vision.safetensors", "wb").write(st(b"v"))
check("DeepSeek: the files for images are a download of their own", not s["complete"] and s["need_gb"] > 0.9 and s["folder"] == T + "/ds/vision" and hub.images_state(ds, T + "/ds")["complete"] and hub.images_state(hub.entry("glimmer", L), T) is None, s)
os.makedirs(T + "/gg/UD-IQ2_XXS")
for i in (1, 3):
    open(f"{T}/gg/UD-IQ2_XXS/x-0000{i}-of-00003.gguf", "w").write("G")
offline(True)
s = hub.state(ds, T + "/gg")
check("a GGUF set with a hole, without a connection: names the file", s["missing"] == ["x-00002-of-00003.gguf"], s)
offline(False)

# ------------------------------------------------------------------------------------------------ Python packages, start.sh
req = os.path.join(T, "requirements.txt")
open(req, "w").write("# server\nfastapi==0.136.3\nnumpy==2.3.5\n\n# Vision\ntorch==2.12.0\ntorchvision==0.27.0\npillow==10.4.0\nopencv-python-headless==4.11.0.86   # why\n")
check("the packages without PyTorch", prereq.packages((3, 12), req) == ["fastapi==0.136.3", "numpy==2.3.5", "pillow==10.4.0", "opencv-python-headless==4.11.0.86"], prereq.packages((3, 12), req))
check("Python 3.10 and 3.14: versions that exist for them", "numpy==2.2.6" in prereq.packages((3, 10), req) and "pillow==10.4.0" in prereq.packages((3, 10), req) and "pillow==12.3.0" in prereq.packages((3, 14), req))
os.environ["QE_REQUIREMENTS"] = req
check("PyTorch: the version of requirements.txt, built for CUDA 13", prereq.torch_packages(pc()) == (["torch==2.12.0"], "https://download.pytorch.org/whl/cu130") and "driver" in problem(prereq.torch_packages, pc(driver="550", cuda="12.4")))

S = os.path.join(T, "my QEngine")      # (a folder with a space)
os.makedirs(S + "/tools/setup")
for f in ("start.sh", "tools/setup/prereq.py", "tools/setup/hub.py", "tools/setup/hw.py", "tools/setup/models.json"):
    shutil.copy(os.path.join(ROOT, f), os.path.join(S, f))
shutil.copy(req, S)
clean = {k: v for k, v in os.environ.items() if k not in ("PYTHON", "QE_REQUIREMENTS", "VIRTUAL_ENV", "HF_ENDPOINT")}
clean.update(https_proxy="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1", PIP_RETRIES="0", PIP_TIMEOUT="2", PIP_NO_INDEX="1")      # no network


def start(*a, cwd=T, **env):
    r = subprocess.run(["bash", S + "/start.sh", *a], cwd=cwd, env={**clean, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    return r.returncode, r.stdout


some = os.path.join(T, "some")
os.makedirs(some)
for n in ("dirname", "readlink", "uname", "bash"):
    os.symlink(shutil.which(n), os.path.join(some, n))
rc, out = start(PATH=some)
check("no Python: says which one is needed", rc == 1 and "Python 3.10 or newer (found: none)" in out, out)
open(some + "/python3", "w").write("#!/bin/sh\n[ \"$1\" = --version ] && { echo Python 3.8.10; exit 0; }\nexit 1\n"), os.chmod(some + "/python3", 0o755)
os.symlink("/bin/true", some + "/apt-get")
rc, out = start(PATH=some)
check("Python 3.8: named, with the command for this system, nothing is run", rc == 1 and "3.8.10" in out and "sudo apt install python3" in out and not os.path.exists(S + "/.venv"), out)
rc, out = start(PYTHON="/bin/false")
check("PYTHON= that is none", rc == 1 and "PYTHON=/bin/false" in out, out)
rc, out = start(PYTHON=sys.executable)
check("the first start without a network: a sentence, no traceback", rc == 1 and "internet connection" in out and "Traceback" not in out and os.path.isdir(S + "/.venv"), out)
py = S + "/.venv/bin/python"
os.remove(py)
rc, out = start(PYTHON=sys.executable)
check("the environment that was left half made is made again, not kept", os.path.exists(py) and not os.path.exists(S + "/.venv.old-1"), out)
open(S + "/.venv/.qengine-packages", "w").write("%d.%d\n%s\n" % (*sys.version_info[:2], "\n".join(prereq.packages(path=req))))
for k in ("second", "third"):
    rc, out = start("glimmer", PYTHON=sys.executable, cwd="/")
    check(f"complete, no network, no terminal, from another folder, {k} time: runs", rc == 0 and "This computer" in out and "Installing" not in out, out)
os.symlink(S + "/start.sh", T + "/link")
r = subprocess.run([T + "/link"], cwd="/", env=dict(clean, PYTHON=sys.executable), stdin=subprocess.DEVNULL, capture_output=True, text=True)
check("through a link", r.returncode == 0 and "This computer" in r.stdout, r.stderr)
open(S + "/tools/setup/wizard.py", "w").write("import os, sys\nprint('WIZARD', sys.argv[1:], os.environ['QE_FROM'], sys.prefix)\n")
rc, out = start("glimmer", "--x y", PYTHON=sys.executable)
check("the wizard, once it is there: gets the words as they are, the folder it was called from, the Python of .venv", rc == 0 and f"WIZARD ['glimmer', '--x y'] {T} {S}/.venv" in out, out)
shutil.rmtree(S + "/.venv")
os.makedirs(S + "/.venv/bin"), open(S + "/.venv/mine", "w").close(), os.symlink("/no/such/python", py)
rc, out = start(PYTHON=sys.executable)
check("a .venv of the user that does not start any more: kept under another name", os.path.exists(S + "/.venv.old-1/mine") and ".venv.old-1" in out, out)
text = open(os.path.join(ROOT, "start.sh")).read() + open(os.path.join(ROOT, "tools/setup/prereq.py")).read()
check("start.sh and prereq.py run no sudo of their own", not re.search(r"^\s*sudo |exec sudo|subprocess\.[a-z]+\(\[?[\"']sudo", text, re.M))
with tempfile.TemporaryDirectory() as d:
    shutil.copytree(os.path.join(ROOT, "tools/setup"), d + "/tools/setup"), shutil.copytree(os.path.join(ROOT, "server"), d + "/server", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "start.sh"), d), shutil.copy(os.path.join(ROOT, "build.sh"), d)
    r = subprocess.run(["bash", d + "/start.sh", "--help"], capture_output=True, text=True, timeout=60)
    check("--help on a fresh copy: the text, and nothing is installed", r.returncode == 0 and "usage: ./start.sh" in r.stdout and not os.path.exists(d + "/.venv"), r.stdout[-300:] + r.stderr[-300:])
check("start.sh can be started", os.stat(os.path.join(ROOT, "start.sh")).st_mode & stat.S_IXUSR)

# ---- the panel of Windows uses the same files
sys.path.insert(0, os.path.join(ROOT, "packaging/windows/payload/panel"))
os.environ["QE_PANEL_DATA"] = T + "/panel"
from qepanel import catalog, downloads, hub as panel_hub, hw as panel_hw  # noqa: E402
check("the panel takes hw.py, hub.py and models.json from here", all(os.path.dirname(os.path.realpath(x.__file__)) == os.path.join(ROOT, "tools/setup") for x in (panel_hub, panel_hw)) and catalog.load_catalog() == L and downloads.hub is panel_hub)
P = T + "/package/panel"
os.makedirs(T + "/package"), subprocess.run(["cp", "-r", os.path.join(ROOT, "packaging/windows/payload/panel"), P], check=True)
for line in re.findall(r"^cp (.*tools/setup.*)$", open(os.path.join(ROOT, "packaging/windows/build_package.sh")).read(), re.M):
    subprocess.run(["bash", "-c", "cp " + line], env=dict(os.environ, SRC=ROOT, STAGE=T + "/package"), check=True)
r = subprocess.run([sys.executable, "-c", "from qepanel import catalog, downloads, hw, hub; print(hub.__file__, hw.__file__, len(catalog.load_catalog()['models']))"], cwd=P, capture_output=True, text=True)
check("in the package they lie beside it, as build_package.sh copies them", r.returncode == 0 and r.stdout.split() == [P + "/qepanel/hub.py", P + "/qepanel/hw.py", str(len(L["models"]))], r.stdout + r.stderr)

web.shutdown()
shutil.rmtree(T, ignore_errors=True)
print(f"test_setup_prereq: {total - bad} of {total} passed")
sys.exit(bool(bad))
