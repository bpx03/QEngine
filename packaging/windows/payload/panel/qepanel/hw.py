"""Hardware facts, read only: graphics adapters (Windows: Win32_VideoController through CIM; NVIDIA: nvidia-smi), the
driver's CUDA version, HAGS, RAM, fixed drives and free space. Nothing here changes the system.

Tests: QE_PANEL_PROBE=<file.json> replaces the probes with canned facts (same shape as probe() returns), so the
Windows cases (AMD card, iGPU + NVIDIA laptop, old driver, small card, low disk) run anywhere.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time

from .util import IS_WIN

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
    if IS_WIN:
        p = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        if os.path.exists(p):
            return p
    return None


def _nvidia(smi):
    out = {"smi": bool(smi), "driver": None, "cuda": None, "gpus": [], "error": None}
    if not smi:
        return out
    q = "pci.bus_id,name,memory.total,display_active,driver_version,compute_cap"
    rc, text = _run([smi, "--query-gpu=" + q, "--format=csv,noheader,nounits"])
    has_cc = rc == 0
    if rc != 0:   # old drivers do not know compute_cap
        rc, text = _run([smi, "--query-gpu=" + q.rsplit(",", 1)[0], "--format=csv,noheader,nounits"])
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
        rows.append({"bus": f[0], "name": f[1], "vramGB": round(mem / 1024, 1), "display": f[3] == "Enabled",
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
