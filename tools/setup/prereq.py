"""What this computer lacks to build and run an engine, and how to get it. Only the standard library (start.sh uses it before anything is installed).

  missing(hw, engine)             [{what, why, command, root, key, packages}]; hw: hw.detect() or a made-up computer, engine: a name of build.sh
  system_command(items)           one command for all packages of the system in that list (sudo ...), or None
  run(command)                    runs a command that the user has agreed to
  install_cuda(folder, progress)  the CUDA Toolkit into a folder of the user: no root, the driver is not touched
  setup_venv()                    .venv with the packages of the server (start.sh calls it)
  install_tools(), install_torch()  cmake and ninja, and PyTorch (only images need it, not Muse Glimmer 1.5), into .venv
  build_env(hw)                   the environment for build.sh, with the tools that were found

By hand: python3 -m tools.setup.prereq [ENGINE]   (what is missing);   --install-cuda [FOLDER] [--engine ENGINE]"""
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

from . import hub, hw as _hw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV = os.path.join(ROOT, ".venv")
Problem = hub.Problem

# the toolkit: NVIDIA's own archives, one for each part. The same version and checksum as packaging/windows/pins.env (a test compares them)
CUDA, CUDA_SHA256 = "13.1.1", "97cf605ccc4751825b1865f4af571c9b50dd29ffd13e9a38b296a9ecb1f0d422"
CUDA_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
PARTS = ["cuda_crt", "cuda_cudart", "libnvvm", "cuda_cccl", "cuda_nvml_dev", "cuda_nvtx", "cuda_profiler_api", "cuda_cuobjdump", "cuda_nvcc"]   # nvcc last: it is there only once all the others are
BLAS = "libcublas"                                         # ten times as large as the rest together
CMAKE_ENGINES = ("qwen4", "qwen3.8-27b", "flash-next", "glm", "deepseek")
BLAS_ENGINES = ("glm", "deepseek", "gpt-oss", "inkling")     # the three Qwen engines and GLM share CMakeLists.txt, which leaves GLM out without it
DRIVER = "590"                                             # the first series of the Linux driver that supports CUDA 13.1
DRIVER_CUDA = (13, 1)
PIP = ("https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/pip-25.3-py3-none-any.whl", 1778622, "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd")
WHEELS = ["cmake==4.5.2", "ninja==1.13.2"]
TORCH_CUDA = "cu130"                                       # the build of PyTorch that requirements.txt names
OLD_PYTHON = {"numpy": "numpy==2.2.6"}                     # Python 3.10: the last one for it
NEW_PYTHON = {"pillow": "pillow==12.3.0"}                  # Python 3.14: the pinned one has no wheel for it


def num(version):
    return tuple(int(x) for x in re.findall(r"\d+", version or "")[:3])


# ------------------------------------------------------------------------------------------------ packages of the system
def family(distro):
    """apt, dnf, pacman, zypper or None"""
    d = distro or {}
    names = [d.get("id") or "", *(d.get("like") or [])]
    for key, ids in (("apt", ("debian", "ubuntu")), ("dnf", ("fedora", "rhel", "centos")), ("pacman", ("arch",)), ("zypper", ("suse", "opensuse", "sles"))):
        if any(n == i or i == "suse" and "suse" in n for n in names for i in ids):
            return key
    return None


def _sudo():
    return "" if getattr(os, "geteuid", lambda: 1)() == 0 else "sudo "


FIRST = {"apt": "apt update"}      # a new system or a container has no lists of packages yet: without them apt finds nothing
INSTALL = {"apt": "apt install", "dnf": "dnf install", "pacman": "pacman -S --needed", "zypper": "zypper install"}


def packages_command(distro, packages):
    f = family(distro)
    return " && ".join(_sudo() + x for x in (FIRST.get(f), f"{INSTALL[f]} {' '.join(dict.fromkeys(packages))}") if x) if f and packages else None


def gxx_package(distro):
    """(package with a g++ from 13 to 15 or None, a command that has to come first or None, a remark). Looked up in the distributions themselves on 2026-12-29"""
    d, f = distro or {}, family(distro)
    name, v = d.get("id"), num(d.get("version"))
    if f == "apt":
        if name == "ubuntu" and v and v < (24, 4) or name == "linuxmint" and v and v < (22,) or name == "pop" and v and v < (24, 4):
            return "g++-13", f"{_sudo()}add-apt-repository -y ppa:ubuntu-toolchain-r/test", "This system's own g++ is too old; the first command adds Ubuntu's archive of newer compilers."
        if name == "debian" and v and v < (13,):
            return None, None, "Debian 12 has g++ 12 at most. Debian 13 has one that fits; or use the Docker image."
        return "g++-14", None, ""
    if f == "dnf":
        if name == "fedora":
            return "gcc15-c++" if v >= (44,) else "gcc-c++", None, ""
        return "gcc-toolset-14-gcc-c++" if v and v < (10,) else "gcc-c++", None, ""
    if f == "pacman":
        return None, None, "Arch has only the newest g++, which nvcc refuses. gcc15 is in the AUR (it is compiled there, which takes long); or use the Docker image."
    if f == "zypper":
        return "gcc15-c++", None, ""
    return None, None, "Install one with the package manager of your system."


def has_blas(nvcc):
    """cuBLAS lies beside this nvcc"""
    top = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    return any(os.path.isfile(os.path.join(top, d, "cublas_v2.h")) for d in ("include", "targets/x86_64-linux/include"))


def missing(hw, engine=None):
    """What is not there, or does not fit. key: driver, cuda, cublas, g++, cmake, ninja, git. root: the command needs the administrator (sudo): ask, and show it.
    command None: nothing that can be typed (the driver; a system that is not known). packages: the names behind the command, for system_command()"""
    t, distro, out = hw.get("tools") or {}, hw.get("distro"), []
    f = family(distro)

    def add(key, what, why, command=None, root=False, packages=(), first=None):
        out.append(dict(key=key, what=what, why=why, command=command, root=root, packages=list(packages), first=first))
    link = "https://www.nvidia.com/en-us/drivers/" + (" (install it in Windows, not in Linux)" if hw.get("wsl") else "")
    if not hw.get("driver"):
        if hw.get("cards") or hw.get("nvidia"):
            add("driver", "the NVIDIA driver", f"An NVIDIA card is there, but no working driver. Install driver {DRIVER} or newer, then restart the computer: {link}")
        else:
            add("driver", "an NVIDIA card with its driver", f"No NVIDIA card was found. QEngine needs an RTX 3000, 4000 or 5000 card and driver {DRIVER} or newer: {link}")
    elif hw.get("cuda") and num(hw["cuda"])[:2] < DRIVER_CUDA:
        add("driver", f"NVIDIA driver {DRIVER} or newer", f"This driver ({hw['driver']}) supports CUDA {hw['cuda']}; QEngine needs CUDA {DRIVER_CUDA[0]}.{DRIVER_CUDA[1]}, which driver {DRIVER} and newer have. Update it: {link}")
    nvcc, blas = t.get("nvcc"), engine in BLAS_ENGINES
    own = f"python3 -m tools.setup.prereq --install-cuda{f' --engine {engine}' if engine else ''}"
    if not nvcc or num(nvcc.get("version"))[:2] != (13, 1):
        there = f"CUDA Toolkit {nvcc['version']} is there, but the engines are made with 13.1. The other one stays." if nvcc else "NVIDIA's compiler (nvcc) builds the engine."
        add("cuda", "the CUDA Toolkit 13.1", there + " It goes into your home folder: no administrator rights, your driver is not touched.", own)
    elif nvcc.get("clash"):
        add("cuda", "a CUDA Toolkit 13.1 that fits this system", "The one that is there cannot compile here: this system's C library is newer than NVIDIA's headers (rsqrt). "
            + ("The setup corrects two lines in its own copy." if inside(nvcc["path"]) else "A corrected copy goes into your home folder: no administrator rights; the other one stays as it is."), own)
    elif blas and not has_blas(nvcc["path"]):
        if inside(nvcc["path"]):
            add("cublas", "cuBLAS, a part of the CUDA Toolkit", "This engine uses it.", own)
        else:
            add("cublas", "cuBLAS, a part of the CUDA Toolkit", "This engine uses it, and the toolkit of this system comes without. A complete one goes into your home folder.", own)
    g = t.get("gxx")
    if not g or not 13 <= num(g.get("version"))[0] <= 15:
        p, first, remark = gxx_package(distro)
        why = (f"g++ {g['version']} is there, but nvcc 13.1 needs 13, 14 or 15." if g else "The C++ compiler: nvcc needs g++ 13, 14 or 15.") + (" " + remark if remark else "")
        add("g++", "g++ 13, 14 or 15", why, packages_command(distro, [p]) if p else None, True, [p] if p else [], first)
    if engine is None or engine in CMAKE_ENGINES:
        c, venv = t.get("cmake"), f"{shlex.quote(os.path.join('.venv', 'bin', 'python'))} -m pip install {' '.join(WHEELS)}"
        if not c or num(c["version"])[:2] < (3, 24):
            add("cmake", "cmake 3.24 or newer", (f"cmake {c['version']} is there, which is too old." if c else "It runs the build.") + " It goes into QEngine's own folder (.venv).", venv)
        if not t.get("ninja"):
            add("ninja", "ninja", "It starts the compilers side by side. It goes into QEngine's own folder (.venv).", venv)
    if not t.get("git"):
        add("git", "git", "Updates need it.", packages_command(distro, ["git"]), True, ["git"] if f else [])
    return out


def system_command(items, distro):
    """the packages of all these items in one command, with what has to come first; None: no packages"""
    names = [p for i in items for p in i["packages"]]
    line = packages_command(distro, names)
    return " && ".join([*dict.fromkeys(i["first"] for i in items if i.get("first")), line]) if line else None


def run(command):
    """A command that the user has seen and agreed to. True: it worked. The terminal belongs to it meanwhile (sudo asks for the password)."""
    return subprocess.run(["bash", "-c", command], cwd=ROOT).returncode == 0


# ------------------------------------------------------------------------------------------------ the CUDA Toolkit
def inside(path, folder=None):
    """path lies in the toolkit that install_cuda makes"""
    folder = os.path.realpath(folder or _hw.CUDA_HOME)
    return os.path.realpath(path).startswith(folder + os.sep)


def _unpack(archive, to):
    """the contents of the one folder in it; static cuBLAS libraries (2 GB) are left out"""
    with tarfile.open(archive, "r:xz") as t:
        for m in t:
            name = m.name.split("/", 1)[1] if "/" in m.name else ""
            if not name or m.isdir() or name.endswith(".a") and "cublas" in name:
                continue
            path = os.path.normpath(os.path.join(to, name))
            link = os.path.normpath(os.path.join(os.path.dirname(path), m.linkname)) if m.issym() else path
            if not (path.startswith(to + os.sep) and link.startswith(to + os.sep)) or not (m.isreg() or m.issym()):
                raise Problem("%s holds something unexpected: %s" % (os.path.basename(archive), m.name))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if os.path.lexists(path):
                os.remove(path)
            if m.issym():
                os.symlink(m.linkname, path)
                continue
            with t.extractfile(m) as i, open(path, "wb") as o:
                shutil.copyfileobj(i, o, 1 << 20)
            os.chmod(path, 0o755 if m.mode & 0o100 else 0o644)


def fit_header(nvcc, system=_hw.MATHCALLS):
    """In our own copy of the toolkit: rsqrt is declared as the system's C library declares it, where that has one (hw.clash). Two lines, nothing else changes"""
    if _hw.clash(nvcc, system):
        path = _hw.math_header(nvcc)
        with open(path, errors="surrogateescape", newline="") as f:
            text = f.read()
        with open(path + ".new", "w", errors="surrogateescape", newline="") as f:
            f.write(_hw.RSQRT.sub(r"\1 __THROW;", text))
        os.replace(path + ".new", path)
    return nvcc


SIZE_MB = {"cuda": 78, BLAS: 798}      # what is downloaded: PARTS together, cuBLAS (the "size" of redistrib_13.1.1.json)


def cuda_mb(engine=None, folder=None):
    """MB that install_cuda() downloads for this engine: what its folder does not have yet"""
    have = _cuda_there(os.path.join(folder or _hw.CUDA_HOME, ".parts.json"))
    todo = {p for p in cuda_parts(engine) if have.get(p) != CUDA}
    return (SIZE_MB["cuda"] if todo - {BLAS} else 0) + (SIZE_MB[BLAS] if BLAS in todo else 0)


def _cuda_there(path):
    """{part: version} of the toolkit that install_cuda() made, {} when there is none"""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def cuda_parts(engine=None):
    return ([BLAS] if engine is None or engine in BLAS_ENGINES else []) + PARTS


def install_cuda(folder=None, progress=None, engine=None):
    """The parts of the CUDA Toolkit that the build of this engine needs (None: of every engine) into a folder of the user, by default hw.CUDA_HOME. Each archive is checked
    (SHA-256); stopped, the next call goes on; parts that are there stay. progress(bytes there, bytes in all, what). Returns the path of nvcc."""
    folder, progress = os.path.abspath(os.path.expanduser(folder or _hw.CUDA_HOME)), progress or (lambda done, total, what: None)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise Problem("This installs the CUDA Toolkit for Linux on x86-64 only.")
    list_, work = os.path.join(folder, ".parts.json"), folder + ".download"
    have = _cuda_there(list_)
    if not have and os.path.isdir(folder) and os.listdir(folder):
        raise Problem(f"{folder} is not empty and was not made by this setup. Name another folder.")
    nvcc = os.path.join(folder, "bin", "nvcc")
    todo = [p for p in cuda_parts(engine) if have.get(p) != CUDA]
    if not todo:
        return fit_header(nvcc)
    try:
        os.makedirs(work, exist_ok=True)
        os.makedirs(folder, exist_ok=True)
        with hub._alone(work):
            path = os.path.join(work, f"redistrib_{CUDA}.json")
            if not os.path.isfile(path):
                hub.fetch(f"{CUDA_URL}/redistrib_{CUDA}.json", path, {"size": _length(f"{CUDA_URL}/redistrib_{CUDA}.json"), "sha256": CUDA_SHA256})
            with open(path) as f:
                d = json.load(f)
            m = {p: d[p]["linux-x86_64"] for p in todo}
            size = {p: int(m[p]["size"]) for p in todo}
            total, done = sum(size.values()), 0
            free = hub.free_bytes(folder)
            need = total + sum(size[p] * (1 if p == BLAS else 5) for p in todo)     # the archives and what comes out of them
            if free is not None and free < need:
                raise Problem("Not enough disk space in %s: %.1f GB are needed, %.1f GB are free." % (folder, need / 1e9, free / 1e9))
            for p in todo:
                a = os.path.join(work, os.path.basename(m[p]["relative_path"]))
                if not os.path.isfile(a):
                    hub.fetch(f"{CUDA_URL}/{m[p]['relative_path']}", a, {"size": size[p], "sha256": m[p]["sha256"]},
                              lambda b, at=done, p=p: progress(at + b, total, p), None, lambda s, at=done, p=p: s and progress(at, total, f"{p}: {s}"))
                done += size[p]
                progress(done, total, f"unpacking {p}")
                _unpack(a, folder)
                have[p] = CUDA
                if not os.path.lexists(os.path.join(folder, "lib64")):       # the name that nvcc and the build scripts know
                    os.symlink("lib", os.path.join(folder, "lib64"))
                with open(list_ + ".new", "w") as f:
                    json.dump(have, f)
                os.replace(list_ + ".new", list_)
                os.remove(a)
        shutil.rmtree(work, ignore_errors=True)
    except (OSError, ValueError, KeyError, tarfile.TarError, EOFError) as e:
        raise Problem(hub.plain_error(e, "start this again").replace("Hugging Face", "NVIDIA's server").replace("choose another models folder", "name another folder")) from e
    progress(total, total, "")
    return fit_header(nvcc)


def _length(url):
    with hub._open(url, 30) as r:
        return int(r.headers["Content-Length"])


# ------------------------------------------------------------------------------------------------ packages for Python
def packages(python=sys.version_info[:2], path=None):
    """the lines of requirements.txt without PyTorch, for this version of Python"""
    path = path or os.environ.get("QE_REQUIREMENTS") or os.path.join(ROOT, "requirements.txt")
    swap = OLD_PYTHON if python < (3, 11) else NEW_PYTHON if python >= (3, 14) else {}
    out = []
    try:
        with open(path) as f:
            for line in f:
                m = re.match(r"([A-Za-z0-9_.-]+)[^#\n]*", line)
                if m and m[1].lower() not in ("torch", "torchvision"):
                    out.append(swap.get(m[1].lower(), m[0].strip()))
    except OSError as e:
        raise Problem(f"{path} cannot be read ({e.strerror}). Is this folder complete?") from e
    return out


def _pip(args, say=None):
    """pip of .venv; say(line) with each line. A Problem with pip's own last words when it fails"""
    p = subprocess.Popen([os.path.join(VENV, "bin", "python"), "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--no-input", *args], stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        if say:
            say(line.rstrip())
    if p.wait():
        text = "\n".join(lines)
        if "No space left" in text:
            raise Problem("The disk is full. Free some space, then start this again.")
        if re.search(r"NewConnectionError|NameResolutionError|Max retries|ConnectionError|Connection broken|ReadTimeout", text):
            raise Problem("No connection to the Python package index. Check the internet connection, then start this again.")
        raise Problem("pip could not install %s: %s" % (" ".join(a for a in args if not a.startswith("-")), next((x for x in reversed(lines) if x.startswith("ERROR")), lines[-1] if lines else "?")))


def _runs(python):
    """(3, 12) of a Python that starts, or None"""
    try:
        p = subprocess.run([python, "-c", "import sys; print(*sys.version_info[:2])"], capture_output=True, text=True, timeout=60)
        return tuple(int(x) for x in p.stdout.split()) if p.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def setup_venv(say=print):
    """.venv with the packages of the server. Does nothing, and needs no network, when it is there and complete; goes on when it was interrupted. A .venv that somebody
    made by hand is used and completed; one that does not start any more is made anew (theirs is kept as .venv.old-1)."""
    ours, done, py = os.path.join(VENV, ".qengine-setup"), os.path.join(VENV, ".qengine-packages"), os.path.join(VENV, "bin", "python")
    try:
        version = _runs(py)
        if version and version >= (3, 10):
            want = "%d.%d\n%s\n" % (*version, "\n".join(packages(version)))
            try:
                with open(done) as f:
                    if f.read() == want:
                        return
            except OSError:
                pass
        import fcntl
        with open(os.path.join(ROOT, "start.sh")) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                say("Another ./start.sh is setting up here; waiting for it ...")
                fcntl.flock(lock, fcntl.LOCK_EX)
                return setup_venv(say)
            except OSError:
                pass
            if not version or version < (3, 10):
                if os.path.lexists(VENV):
                    if os.path.exists(ours) or os.path.isdir(VENV) and not os.listdir(VENV):
                        shutil.rmtree(VENV)
                    else:
                        n = next(i for i in range(1, 1000) if not os.path.lexists("%s.old-%d" % (VENV, i)))
                        say("The .venv here does not start (or is too old): it is kept as .venv.old-%d" % n)
                        os.rename(VENV, "%s.old-%d" % (VENV, n))
                say("Making a Python environment in .venv (Python %d.%d) ..." % sys.version_info[:2])
                os.makedirs(VENV)
                open(ours, "w").close()
                with open(os.path.join(VENV, ".gitignore"), "w") as f:
                    f.write("*\n")
                p = subprocess.run([sys.executable, "-m", "venv", "--without-pip", VENV], capture_output=True, text=True)
                version = _runs(py)
                if p.returncode or not version:
                    raise Problem("The Python environment could not be made: %s" % ((p.stderr or p.stdout).strip().split("\n") or ["?"])[-1])
            if subprocess.run([py, "-c", "import pip"], capture_output=True).returncode:      # (Debian and Ubuntu have ensurepip in a package of its own; this needs none)
                wheel = os.path.join(VENV, PIP[0].split("/")[-1])
                hub.fetch(PIP[0], wheel, {"size": PIP[1], "sha256": PIP[2]}, patience=1)
                p = subprocess.run([py, os.path.join(wheel, "pip"), "install", "--disable-pip-version-check", "--no-index", "-q", wheel], capture_output=True, text=True)
                if p.returncode:
                    raise Problem("pip could not be installed: %s" % p.stderr.strip()[-300:])
                os.remove(wheel)
            say("Installing the Python packages of the server into .venv (once, about 100 MB) ...")
            need = packages(version)
            _pip(need)
            with open(done, "w") as f:
                f.write("%d.%d\n%s\n" % (*version, "\n".join(need)))
            say("  done.")
    except OSError as e:
        raise Problem(hub.plain_error(e, "start this again").replace("Hugging Face", "the Python package index").replace(" or choose another models folder", "")) from e


def install_tools(say=None):
    """cmake and ninja into .venv: no administrator rights"""
    _pip(WHEELS, say)


def has_torch():
    try:
        return subprocess.run([os.path.join(VENV, "bin", "python"), "-c", "import torch, safetensors"], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def torch_packages(hw):
    """(packages, address of the index) for this driver"""
    if hw.get("cuda") and num(hw["cuda"])[:1] < (13,):
        raise Problem(f"PyTorch needs a newer driver: this one ({hw['driver']}) supports CUDA {hw['cuda']}, 13.1 is needed.")
    path = os.environ.get("QE_REQUIREMENTS") or os.path.join(ROOT, "requirements.txt")
    with open(path) as f:
        text = f.read()
    return [re.search(r"^torch==[\w.]+", text, re.M)[0]], f"https://download.pytorch.org/whl/{TORCH_CUDA}"


def install_torch(hw, say=None):
    """PyTorch for images (every model but Muse Glimmer 1.5): several GB, once"""
    names, index = torch_packages(hw)
    free = hub.free_bytes(VENV)
    if free is not None and free < 12e9:
        raise Problem("Not enough disk space in %s: PyTorch needs about 12 GB while it is installed, %.1f GB are free." % (ROOT, free / 1e9))
    _pip([*names, "--index-url", index, "--extra-index-url", "https://pypi.org/simple"], say)


# ------------------------------------------------------------------------------------------------ the build
def build_env(hw):
    """os.environ for build.sh, with the tools of hw["tools"]: they need not be on PATH"""
    env, t = dict(os.environ), hw.get("tools") or {}
    first = []
    for k, names in (("nvcc", ("nvcc",)), ("cmake", ("cmake",)), ("ninja", ("ninja",))):
        p = (t.get(k) or {}).get("path")
        if p and os.path.basename(p) in names and shutil.which(names[0]) != p:
            first.append(os.path.dirname(p))
    env["PATH"] = os.pathsep.join([*dict.fromkeys(first), env.get("PATH", "")])
    if t.get("gxx") and "CXX" not in env:
        env["CXX"] = t["gxx"]["path"]
    if t.get("nvcc") and inside(t["nvcc"]["path"]):      # the finished engine finds libcublas.so there, too: the linker writes this path into it
        env["LD_RUN_PATH"] = os.path.join(os.path.dirname(os.path.dirname(t["nvcc"]["path"])), "lib")
    return env


# ------------------------------------------------------------------------------------------------ by hand
def describe(hw):
    """the computer in a few lines"""
    out = []
    for c in hw["cards"]:
        out.append(f"Card {c['index']}   {c['name']}, {round((c['total_mb'] or 0) / 1024)} GB" + (f", {c['free_mb'] / 1024:.1f} GB free" if c["free_mb"] is not None else "") + (", draws your screen" if c["display"] else ""))
    if not out:
        out.append("Cards    none found")
    out.append(f"Driver   {hw['driver'] or '-'}" + (f", CUDA {hw['cuda']}" if hw["cuda"] else ""))
    out.append(f"RAM      {hw['ram_total_gb']:.0f} GB" if hw.get("ram_total_gb") else "RAM      ?")
    out.append("System   " + ((hw["distro"] or {}).get("name") or "?") + (" (WSL)" if hw["wsl"] else ""))
    names = {"nvcc": "nvcc", "gxx": "g++", "cmake": "cmake", "ninja": "ninja", "git": "git", "python": "Python"}
    out.append("Tools    " + ", ".join(f"{names[k]} {v['version'] if v else '-'}" for k, v in hw["tools"].items()))
    return out


class Bar:
    """a line of progress: in place on a terminal, else one line at every tenth"""
    def __init__(self, name):
        self.name, self.tty, self.last, self.t = name, sys.stdout.isatty(), -1, 0.0

    def __call__(self, done, total, what=""):
        k = int(100 * done / total) if total else 0
        if self.tty and (time.time() - self.t > 0.2 or done >= total):
            self.t = time.time()
            print(f"\r\033[K  {self.name} {k:3d} %  {done / 1e9:.2f} of {total / 1e9:.2f} GB  {what}"[:shutil.get_terminal_size().columns + 4], end="\n" if done >= total and not what else "", flush=True)
        elif not self.tty and k // 10 != self.last:
            self.last = k // 10
            print(f"  {self.name} {k} %", flush=True)


def main(a):
    if a[:1] == ["--packages"]:
        print("\n".join(packages()))
    elif a[:1] == ["--venv"]:     # (start.sh)
        setup_venv(lambda line: print(line, flush=True))
    elif a[:1] == ["--install-cuda"]:
        engine = a[a.index("--engine") + 1] if "--engine" in a[:-1] else None
        folder = a[1] if len(a) > 1 and not a[1].startswith("-") else None
        print("  nvcc: " + install_cuda(folder, Bar("CUDA Toolkit 13.1"), engine))
    else:
        h = _hw.detect()
        print("\nThis computer\n" + "\n".join("  " + x for x in describe(h)))
        m = missing(h, a[0] if a and not a[0].startswith("-") else None)
        print("\nMissing" if m else "\nNothing is missing to build an engine.")
        for i in m:
            print(f"  {i['what']}\n    {i['why']}" + (f"\n    {i['first']}" if i["first"] else "") + (f"\n    {i['command']}" if i["command"] else ""))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Problem as e:
        sys.exit(f"  {e}")
    except KeyboardInterrupt:
        sys.exit("\n  Stopped. The next start goes on from here.")
