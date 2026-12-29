"""Hardware facts, read only: graphics adapters (Windows: Win32_VideoController through CIM; NVIDIA: nvidia-smi), the
driver's CUDA version, HAGS, RAM, fixed drives and free space, compilers. Nothing here changes the system. Only the standard library.
Two users: detect() is for the setup wizard of Linux, probe() for the panel of Windows (build_package.sh copies this file into it).

Tests: QE_PANEL_PROBE=<file.json> replaces the probes with canned facts (same shape as probe() returns), so the
Windows cases (AMD card, iGPU + NVIDIA laptop, old driver, small card, low disk) run anywhere.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

IS_WIN = os.name == "nt"
_NO_WINDOW = 0x08000000 if IS_WIN else 0   # CREATE_NO_WINDOW: no console flashes from pythonw
_cache = {"t": 0.0, "facts": None}
_lock = threading.Lock()


def _run(args, timeout=15):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW,
                           encoding="utf-8", errors="replace")
        return p.returncode, p.stdout
    except (OSError, subprocess.SubprocessError):
        return -1, ""


def find_nvidia_smi():
    if os.environ.get("QE_NVIDIA_SMI"):
        return os.environ["QE_NVIDIA_SMI"]
    p = shutil.which("nvidia-smi")
    if p:
        return p
    if IS_WIN:      # (a 32-bit process sees SysWOW64 as System32; the real one is Sysnative there, and only there)
        root = os.environ.get("SystemRoot", r"C:\Windows")
        places = [os.path.join(root, d, "nvidia-smi.exe") for d in ("System32", "Sysnative")]
    else:           # (WSL: the driver of Windows, not always on PATH)
        places = ["/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]
    return next((p for p in places if os.path.exists(p)), None)


def _nvidia(smi):
    out = {"smi": bool(smi), "driver": None, "cuda": None, "gpus": [], "error": None}
    if not smi:
        return out
    q = "pci.bus_id,name,memory.total,display_active,driver_version"
    rc, text = _run([smi, "--query-gpu=" + q + ",compute_cap,memory.free", "--format=csv,noheader,nounits"])
    has_cc = rc == 0
    if rc != 0:   # old drivers do not know compute_cap
        rc, text = _run([smi, "--query-gpu=" + q, "--format=csv,noheader,nounits"])
    if rc != 0:
        out["error"] = "nvidia-smi failed (exit %d)" % rc
        return out
    rows = []
    for line in text.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 5:
            continue
        try:
            mem = int(float(f[2]))
        except ValueError:
            mem = 0
        free = int(float(f[6])) if has_cc and len(f) > 6 and re.match(r"^\d+(\.\d+)?$", f[6]) else None
        rows.append({"bus": f[0], "name": f[1], "vramGB": round(mem / 1024, 1), "totalMB": mem, "freeMB": free, "display": f[3] == "Enabled",
                     "driver": f[4], "cc": (f[5] if has_cc and len(f) > 5 and re.match(r"^\d+\.\d+$", f[5]) else None)})
    # display_active is "Disabled" on every card while the monitor sleeps (driver 610.88): then a card with a monitor plugged in (display_attached,
    # newer drivers; older ones refuse the field) is the display card. Only then: an unused cable in a second card does not count (as qengine.ps1)
    rc, text = (1, "") if any(r["display"] for r in rows) else _run([smi, "--query-gpu=pci.bus_id,display_attached", "--format=csv,noheader,nounits"])
    if rc == 0:
        attached = {f[0]: f[1] for f in ([x.strip() for x in line.split(",")] for line in text.splitlines()) if len(f) == 2}
        for r in rows:
            r["display"] = attached.get(r["bus"]) == "Yes"
    rows.sort(key=lambda r: r["bus"])
    for i, r in enumerate(rows):
        r["id"] = i
    out["gpus"] = rows
    out["driver"] = rows[0]["driver"] if rows else None
    rc, text = _run([smi])
    out["cuda"] = cuda_from_header(text)
    return out


def cuda_from_header(text):
    """The highest CUDA version the driver supports, from nvidia-smi's header: "CUDA Version: 13.1" (older drivers) or
    "CUDA UMD Version: 13.5" (newer drivers, next to "KMD Version"). None when neither is there."""
    m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)", text or "")
    return m.group(1) if m else None


def _adapters_windows():
    ps = ("Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,AdapterRAM,PNPDeviceID,"
          "DriverVersion | ConvertTo-Json -Compress")
    rc, text = _run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=30)
    if rc != 0 or not text.strip():
        return []
    try:
        j = json.loads(text)
    except ValueError:
        return []
    if isinstance(j, dict):
        j = [j]
    res = []
    for a in j:
        ram = a.get("AdapterRAM") or 0
        res.append({"name": (a.get("Name") or "").strip(), "maker": (a.get("AdapterCompatibility") or "").strip(),
                    "pnp": a.get("PNPDeviceID") or "", "vramGB": round(ram / 2**30, 1) if ram > 0 else None})
    return res


def _adapters_linux():
    rc, text = _run(["lspci", "-mm"])
    res = []
    if rc == 0:
        for line in text.splitlines():
            if re.search(r'"(VGA compatible controller|3D controller|Display controller)"', line):
                parts = re.findall(r'"([^"]*)"', line)
                if len(parts) >= 3:
                    res.append({"name": "%s %s" % (parts[1], parts[2]), "maker": parts[1], "pnp": "", "vramGB": None})
    return res


def ram_gb():
    if IS_WIN:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return round(m.ullTotalPhys / 2**30, 1)
        return None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return None


def hags():
    """HwSchMode: 2 = hardware-accelerated GPU scheduling on, 1 = off, None = unknown / not Windows."""
    if not IS_WIN:
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers") as k:
            return int(winreg.QueryValueEx(k, "HwSchMode")[0])
    except OSError:
        return None


def fixed_drives():
    res = []
    if IS_WIN:
        import ctypes
        import string
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        for i, letter in enumerate(string.ascii_uppercase):
            if not mask & (1 << i):
                continue
            root = letter + ":\\"
            if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) != 3:   # DRIVE_FIXED
                continue
            try:
                u = shutil.disk_usage(root)
            except OSError:
                continue
            res.append({"path": root, "freeGB": round(u.free / 1e9, 1), "totalGB": round(u.total / 1e9, 1)})
    else:
        seen = set()
        for p in ("/", os.path.expanduser("~")):
            try:
                st = os.stat(p).st_dev
                if st in seen:
                    continue
                seen.add(st)
                u = shutil.disk_usage(p)
                res.append({"path": p, "freeGB": round(u.free / 1e9, 1), "totalGB": round(u.total / 1e9, 1)})
            except OSError:
                pass
    return res


def free_gb_at(path):
    """Free space of the drive that holds path (the nearest existing parent)."""
    stub = _stub()
    if stub is not None and "modelsDiskFreeGB" in stub:
        return float(stub["modelsDiskFreeGB"])
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return round(shutil.disk_usage(p).free / 1e9, 1)
    except OSError:
        return None


def _stub():
    f = os.environ.get("QE_PANEL_PROBE")
    if not f:
        return None
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def probe(force=False):
    """All facts in one dict; cached for 30 s (the CIM query takes about a second)."""
    with _lock:
        if not force and _cache["facts"] and time.time() - _cache["t"] < 30:
            return _cache["facts"]
        stub = _stub()
        if stub is not None:
            facts = {"os": stub.get("os", "windows"), "adapters": stub.get("adapters", []),
                     "nvidia": stub.get("nvidia", {"smi": False, "gpus": []}), "hags": stub.get("hags"),
                     "ramGB": stub.get("ramGB"), "drives": stub.get("drives", []), "stub": True}
        else:
            facts = {"os": "windows" if IS_WIN else "linux",
                     "adapters": _adapters_windows() if IS_WIN else _adapters_linux(),
                     "nvidia": _nvidia(find_nvidia_smi()), "hags": hags(), "ramGB": ram_gb(),
                     "drives": fixed_drives(), "stub": False}
        facts["nvidia"].setdefault("gpus", [])
        _cache.update(t=time.time(), facts=facts)
        return facts


# ------------------------------------------------------------------------------------------------ the setup wizard of Linux
CUDA_HOME = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "qengine", "cuda-13.1")   # where prereq.install_cuda puts it


def _version(args, pattern):
    """the version that a program reports, or None (it does not run)"""
    rc, text = _run(args)
    m = re.search(pattern, text) if rc == 0 else None
    return m.group(1) if m else None


def _program(paths, args, pattern):
    """{"path", "version"} of the first of these programs that runs, or None"""
    for p in dict.fromkeys(filter(None, paths)):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            v = _version([p, *args], pattern)
            if v:
                return {"path": p, "version": v}
    return None


def compilers():
    """every g++ under its usual names: [{"path", "version"}]"""
    out = [_program([shutil.which(n)], ["-dumpfullversion"], r"^(\d+(?:\.\d+)*)") for n in ("g++", "g++-15", "g++-14", "g++-13", "g++-12", "g++-11")]
    out += [_program([p], ["-dumpfullversion"], r"^(\d+(?:\.\d+)*)") for p in sorted(glob.glob("/opt/rh/gcc-toolset-1[345]/root/usr/bin/g++"))]     # (Red Hat 9)
    return [x for x in out if x]


def math_header(nvcc):
    """crt/math_functions.h of the toolkit of this nvcc, or None"""
    top = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    return next((p for p in (os.path.join(top, d, "crt", "math_functions.h") for d in ("include", "targets/x86_64-linux/include")) if os.path.isfile(p)), None)


RSQRT = re.compile(r"(\b(?:double\s+rsqrt\(double x\)|float\s+rsqrtf\(float x\)))\s*;")     # as NVIDIA ships it: without __THROW
MATHCALLS = ("/usr/include/bits/mathcalls.h", "/usr/include/x86_64-linux-gnu/bits/mathcalls.h")


def clash(nvcc, system=MATHCALLS):
    """The header of CUDA 13.1 does not go with this system's C library: glibc 2.43 (Fedora 44) has an rsqrt of its own, and nvcc refuses every file. prereq.fit_header() mends it"""
    def has(path, what):
        try:
            with open(path, errors="replace") as f:
                return bool(re.search(what, f.read()))
        except (OSError, TypeError):
            return False
    return any(has(p, r"__MATHCALL\w*\s*\(\s*rsqrt\b") for p in system) and has(math_header(nvcc), RSQRT)


def tools(extra=()):
    """{nvcc, gxx, cmake, ninja, git, python}: {"path", "version"} or None. What fits comes before what is first on PATH. extra: folders to look into first, e.g. .venv/bin"""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    extra = [*extra, os.path.join(root, ".venv", "bin")]

    def every(name):
        return [os.path.join(d, name) for d in extra] + [shutil.which(name)]
    nvcc = [_program([p], ["--version"], r"release (\d+\.\d+)") for p in (*every("nvcc"), os.path.join(CUDA_HOME, "bin", "nvcc"), "/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.1/bin/nvcc", "/opt/cuda/bin/nvcc")]
    nvcc = [dict(x, clash=True) if x["version"] == "13.1" and clash(x["path"]) else x for x in nvcc if x]
    gxx = compilers()
    cmake = [x for x in (_program([p], ["--version"], r"version (\d+(?:\.\d+)*)") for p in every("cmake")) if x]

    def num(x):
        return tuple(int(n) for n in x["version"].split("."))
    return {"nvcc": min((x for x in nvcc if x["version"] == "13.1"), key=lambda x: "clash" in x, default=nvcc[0] if nvcc else None),
            "gxx": max((x for x in gxx if 13 <= num(x)[0] <= 15), key=num, default=gxx[0] if gxx else None),
            "cmake": next((x for x in cmake if num(x) >= (3, 24)), cmake[0] if cmake else None),
            "ninja": _program(every("ninja") + [shutil.which("ninja-build")], ["--version"], r"^(\d+(?:\.\d+)*)"),
            "git": _program([shutil.which("git")], ["--version"], r"version (\d+(?:\.\d+)*)"),
            "python": {"path": sys.executable, "version": "%d.%d.%d" % sys.version_info[:3]}}


def distro(path="/etc/os-release"):
    """{"id", "version", "name", "like"} of /etc/os-release, or None"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            v = dict(re.findall(r"""^([A-Z_]+)=["']?(.*?)["']?\s*$""", f.read(), re.M))
    except OSError:
        return None
    return {"id": v.get("ID", "").lower(), "version": v.get("VERSION_ID", ""), "name": v.get("PRETTY_NAME") or v.get("NAME", ""), "like": v.get("ID_LIKE", "").lower().split()}


def _meminfo():
    try:
        with open("/proc/meminfo") as f:
            m = dict(re.findall(r"^(\w+):\s+(\d+) kB", f.read(), re.M))
        return tuple(round(int(m[k]) / 2**20, 1) if k in m else None for k in ("MemTotal", "MemAvailable"))
    except (OSError, ValueError):
        return ram_gb(), None


SMS = """import ctypes, json, os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
c, n, d, v = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
assert not c.cuInit(0) and not c.cuDeviceGetCount(ctypes.byref(n))
out = []
for i in range(n.value):
    assert not c.cuDeviceGet(ctypes.byref(d), i) and not c.cuDeviceGetAttribute(ctypes.byref(v), 16, d)
    out.append(v.value)
print(json.dumps(out))"""


def compute_units():
    """[number of SMs of each card in PCI order], from the driver alone, in a process of its own; [] when it does not say. No memory of a card is taken"""
    try:
        p = subprocess.run([sys.executable, "-c", SMS], text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        return [int(x) for x in json.loads(p.stdout)] if p.returncode == 0 else []
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return []


def detect():
    """This computer for the setup wizard. A field is None when it is not known; a made-up computer is a dict of the same form.
      cards: in PCI order [{index, name, arch ("8.6"), total_mb, free_mb, display, sms}]; [] without a card or a driver
      driver, cuda: "615.71.09", "13.1" (the newest CUDA that the driver can run); nvidia: a card is there, even without a driver
      ram_total_gb, ram_free_gb; tools: see tools(); distro: see distro(); wsl: Linux under Windows, whose driver belongs to Windows"""
    smi = find_nvidia_smi()
    nv = _nvidia(smi)
    total, free = _meminfo()
    sms = compute_units() if nv["gpus"] else []
    sms = sms if len(sms) == len(nv["gpus"]) else [None] * len(nv["gpus"])
    try:
        with open("/proc/version") as f:
            wsl = "microsoft" in f.read().lower()
    except OSError:
        wsl = False
    return {"cards": [{"index": g["id"], "name": g["name"].replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""), "arch": g["cc"], "total_mb": g["totalMB"] or None,
                       "free_mb": g["freeMB"], "display": g["display"], "sms": n} for g, n in zip(nv["gpus"], sms)],
            "driver": nv["driver"], "cuda": nv["cuda"], "nvidia": bool(nv["gpus"]) or _pci_nvidia(), "ram_total_gb": total, "ram_free_gb": free, "tools": tools(), "distro": distro(), "wsl": wsl}


def _pci_nvidia():
    """an NVIDIA graphics card on the PCI bus, by its vendor number; needs no program"""
    for d in glob.glob("/sys/bus/pci/devices/*"):
        try:
            with open(d + "/vendor") as v, open(d + "/class") as c:
                if v.read().strip() == "0x10de" and c.read().startswith("0x03"):
                    return True
        except OSError:
            pass
    return False
