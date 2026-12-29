"""What this computer is, for the setup wizard and for a GitHub issue: cards, links between them (P2P, measured speeds), PCIe, NUMA, RAM, system, tools.
Only the standard library and the NVIDIA driver. No names of the computer or the user, no serial numbers, no card UUIDs, no addresses, no folders."""
import ctypes
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

from . import hw

PROBE_MB, PROBE_FREE_MB = 32, 500   # a buffer of the measurement; a card with less free memory is left alone


def _run(*cmd, timeout=15):
    try:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def cards():
    names = ("index", "name", "pci.bus_id", "memory.total", "memory.used", "driver_version", "compute_cap", "pcie.link.gen.max", "pcie.link.width.max", "pcie.link.width.current", "power.limit", "display_active")
    out = []
    for line in _run("nvidia-smi", "--query-gpu=" + ",".join(names), "--format=csv,noheader,nounits").splitlines():
        v = dict(zip(names, [x.strip() for x in line.split(",")]))
        if len(v) == len(names):
            bus = v["pci.bus_id"].lower()
            v["bus"] = bus[4:] if len(bus) == 16 else bus
            v["numa"] = _read(f"/sys/bus/pci/devices/{v['bus']}/numa_node").strip()
            out.append(v)
    if out and not any(v["display_active"] == "Enabled" for v in out):      # the monitor sleeps: then the card that it is plugged into (as hw.py)
        for v, line in zip(out, _run("nvidia-smi", "--query-gpu=display_attached", "--format=csv,noheader").splitlines()):
            v["display_active"] = "Enabled" if line.strip() == "Yes" else "Disabled"
    bar = re.findall(r"BAR1 Memory Usage\s+Total\s+: (\d+) MiB", _run("nvidia-smi", "-q", "-d", "MEMORY"))
    for v, b in zip(out, bar):
        v["bar"] = int(b)
    return out


def _mib(x):
    """an amount of memory of nvidia-smi, or None for "[N/A]" (cards that share the memory of the computer)"""
    try:
        return float(x)
    except ValueError:
        return None


def _matrix(text):
    """a table of nvidia-smi topo: {(a, b): word}"""
    out, cols = {}, None
    for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        t = line.split()
        if t and cols is None and t[0] == "GPU0" and (len(t) == 1 or t[1].startswith(("GPU", "CPU"))):
            cols = [x for x in t if re.fullmatch(r"GPU\d+", x)]
        elif t and cols and re.fullmatch(r"GPU\d+", t[0]):
            for c, w in zip(cols, t[1:]):
                if c != t[0]:
                    out[int(t[0][3:]), int(c[3:])] = w
    return out


def links():
    """{(a, b): (P2P works by the driver's word, how the two are connected)}"""
    p2p, way = _matrix(_run("nvidia-smi", "topo", "-p2p", "r")), _matrix(_run("nvidia-smi", "topo", "-m"))
    return {k: (p2p.get(k) == "OK", way.get(k, "?")) for k in sorted(set(p2p) | set(way))}


WAY = {"PIX": "same PCIe switch", "PXB": "several PCIe switches", "PHB": "through the processor", "NODE": "through the processor, other PCIe root", "SYS": "through two processors (NUMA)"}


def probe():
    """GB/s, measured through the driver alone: {"h0": to card 0, "0h": from it, "01": card 0 to 1, ...}. Runs in a process of its own (report.py --probe)"""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    L = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    P, S, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    D = ctypes.c_uint64
    for f, args in {"cuCtxCreate_v2": [P, ctypes.c_uint, I], "cuMemAlloc_v2": [P, S], "cuMemHostAlloc": [P, S, ctypes.c_uint], "cuMemcpyHtoDAsync_v2": [D, P, S, P], "cuMemcpyDtoHAsync_v2": [P, D, S, P], "cuCtxSetCurrent": [P],
                    "cuMemcpyPeerAsync": [D, P, D, P, S, P], "cuDeviceCanAccessPeer": [P, I, I], "cuCtxEnablePeerAccess": [P, ctypes.c_uint], "cuMemGetInfo_v2": [P, P], "cuDeviceGet": [P, I], "cuDeviceGetCount": [P]}.items():
        getattr(L, f).argtypes = args

    def ok(r, what):
        if r:
            raise RuntimeError(f"{what}: error {r}")
    ok(L.cuInit(0), "cuInit")
    n = I()
    ok(L.cuDeviceGetCount(ctypes.byref(n)), "count")
    size, ctx, mem, res = PROBE_MB << 20, {}, {}, {}
    used = [int(x) for x in _run("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()]
    host = P()
    for i in range(n.value):
        if i < len(used) and used[i] < PROBE_FREE_MB:
            res[f"skip{i}"] = 1
            continue
        d, c, m = I(), P(), D()
        ok(L.cuDeviceGet(ctypes.byref(d), i), "device")
        ok(L.cuCtxCreate_v2(ctypes.byref(c), 0, d), f"card {i}")
        ok(L.cuMemAlloc_v2(ctypes.byref(m), size), f"memory of card {i}")
        ctx[i], mem[i] = (c, d), m
        if not host:
            ok(L.cuMemHostAlloc(ctypes.byref(host), size, 1), "host memory")

    def rate(on, f):
        ok(L.cuCtxSetCurrent(ctx[on][0]), "context")
        for k in range(3):   # the link wakes up from its power saving first
            ok(f(), "copy")
        ok(L.cuCtxSynchronize(), "wait")
        best = 0.
        for _ in range(3):
            t = time.perf_counter()
            for k in range(8):
                ok(f(), "copy")
            ok(L.cuCtxSynchronize(), "wait")
            best = max(best, 8 * size / (time.perf_counter() - t) / 1e9)
        return round(best, 1)
    for i in ctx:
        res[f"h{i}"] = rate(i, lambda: L.cuMemcpyHtoDAsync_v2(mem[i], host, size, None))
        res[f"{i}h"] = rate(i, lambda: L.cuMemcpyDtoHAsync_v2(host, mem[i], size, None))
    for a in ctx:
        for b in ctx:
            if a != b:
                can = I()
                L.cuDeviceCanAccessPeer(ctypes.byref(can), ctx[a][1], ctx[b][1])
                if can.value:
                    ok(L.cuCtxSetCurrent(ctx[a][0]), "context")
                    L.cuCtxEnablePeerAccess(ctx[b][0], 0)
                res[f"{a}{b}"] = rate(a, lambda: L.cuMemcpyPeerAsync(mem[b], ctx[b][0], mem[a], ctx[a][0], size, None))
                res[f"p{a}{b}"] = can.value
    return res


def measure():
    """probe() in another process: an error there, or a driver that hangs, does no harm here. (numbers, why not)"""
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--probe"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if p.returncode == 0:
            return json.loads(p.stdout.strip().split("\n")[-1]), ""
        return {}, (p.stderr.strip().split("\n") or ["?"])[-1][:200]
    except (OSError, ValueError, subprocess.SubprocessError) as ex:
        return {}, str(ex)[:200]


def system():
    """[(what, value)]"""
    cpu = re.search(r"model name\s*: (.*)", _read("/proc/cpuinfo"))
    flags = (re.search(r"flags\s*: (.*)", _read("/proc/cpuinfo")) or ["", ""])[1].split()
    nodes = sorted(glob.glob("/sys/devices/system/node/node[0-9]*"))
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", _read("/proc/meminfo")))
    osname = re.search(r'PRETTY_NAME="?([^"\n]*)', _read("/etc/os-release"))
    version = _read("/proc/version")
    where = "WSL" if "microsoft" in version.lower() else "container" if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv") else ""
    iommu = " ".join(re.findall(r"\b(?:amd_iommu|intel_iommu|iommu)=[a-z,]+", _read("/proc/cmdline")))
    lock = _run("bash", "-c", "ulimit -l").strip()
    gb = lambda k: f"{int(mem[k]) / 1048576:.0f} GB" if k in mem else "?"
    out = [("System", " ".join(x for x in (osname[1] if osname else platform.system(), "kernel " + platform.release(), where and f"({where})") if x)),
           ("Processor", f"{cpu[1].strip() if cpu else platform.processor() or '?'}, {os.cpu_count()} threads, {'AVX-512' if 'avx512f' in flags else 'AVX2' if 'avx2' in flags else 'no AVX2'}"),
           ("NUMA", f"{len(nodes)} node{'s' if len(nodes) != 1 else ''}" + ("" if len(nodes) < 2 else ": " + "; ".join(f"{os.path.basename(n)} = CPUs {_read(n + '/cpulist').strip()}" for n in nodes))),
           ("RAM", f"{gb('MemTotal')}, {gb('MemAvailable')} available, swap {gb('SwapTotal')}, lockable {'unlimited' if lock == 'unlimited' else f'{int(lock) // 1024} MB' if lock.isdigit() else '?'}"),
           ("IOMMU", ("on" if glob.glob("/sys/class/iommu/*") else "off") + (f" ({iommu})" if iommu else ""))]
    tools, found = [], hw.tools()
    for name, cmd, rx in (("nvcc", ("nvcc", "--version"), r"release ([\d.]+)"), ("g++", ("g++", "-dumpfullversion"), r"([\d.]+)"), ("cmake", ("cmake", "--version"), r"version ([\d.]+)"), ("ninja", ("ninja", "--version"), r"(\d+(?:\.\d+)*)")):
        v = re.search(rx, _run(*cmd)) if shutil.which(cmd[0]) else None
        other = None if v else (found.get({"g++": "gxx"}.get(name, name)) or {}).get("version")      # (nvcc in the home folder is not on the PATH)
        tools.append(f"{name} {v[1] if v else other or '-'}")
    return out + [("Tools", ", ".join(tools) + f", Python {platform.python_version()}")]


def short():
    """the lines for the start of the wizard: [(what, value)]"""
    c, l = cards(), links()
    if not c:
        return []
    slots = sorted({f"PCIe {v['pcie.link.gen.max']}.0 x{v['pcie.link.width.current']}" for v in c})
    out = [("Driver", f"{c[0]['driver_version']}"), ("Slots", ", ".join(slots) + ("; Resizable BAR is off" if any("bar" in v and v["bar"] < (_mib(v["memory.total"]) or 0) for v in c) else ""))]      # (a driver that does not say: nothing is said)
    if len(c) > 1:
        yes = [k for k, v in l.items() if v[0]]
        out.append(("P2P", "yes, the cards exchange data directly" if l and len(yes) == len(l) else "between some of the cards only" if yes else "no, the cards exchange data through RAM (works too, a little slower)"))
    n = len(glob.glob("/sys/devices/system/node/node[0-9]*"))
    return out + ([("NUMA", f"{n} nodes: cards on different processors are slower together")] if n > 1 else [])


def text(fast=False, extra=()):
    """the report as Markdown; fast: without the measurement; extra: more (what, value) rows, e.g. the chosen settings"""
    c, l = cards(), links()
    speed, why = ({}, "not measured") if fast or not c else measure()
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    version = _read(os.path.join(here, "VERSION")).strip()
    commit = _run("git", "-C", here, "rev-parse", "--short", "HEAD").strip() if version else ""
    out = ["### Hardware report", "", "| | |", "|---|---|", f"| QEngine | {version or 'not installed'}{f' ({commit})' if commit else ''} |"]
    out += [f"| {k} | {v} |" for k, v in system()]
    if c:
        out.append(f"| NVIDIA driver | {c[0]['driver_version']}, CUDA {(re.search(r'CUDA.*?Version *: *([0-9.]+)', _run('nvidia-smi')) or ['', '?'])[1]} |")
    out += [f"| {k} | {v} |" for k, v in extra]
    if not c:
        return "\n".join(out + ["", "No NVIDIA card found."])
    out += ["", "| Card | Memory | Free | Slot | Resizable BAR | NUMA | Power limit | Screen | To / from the card |", "|---|---|---|---|---|---|---|---|---|"]
    for i, v in enumerate(c):
        total, used = _mib(v["memory.total"]), _mib(v["memory.used"])
        size = lambda b, digits: "?" if b is None else f"{b / 1024:.{digits}f} GB"
        now, best = v["pcie.link.width.current"], v["pcie.link.width.max"]
        rate = f"{speed[f'h{i}']} / {speed[f'{i}h']} GB/s" if f"h{i}" in speed else "too little free memory" if f"skip{i}" in speed else "-"
        out.append(f"| {i}: {v['name'].replace('NVIDIA ', '')} ({v['compute_cap']}) | {size(total, 0)} | {size(None if None in (total, used) else total - used, 1)} | PCIe {v['pcie.link.gen.max']}.0 x{now}" + (f" (the card can x{best})" if now != best else "") +
                   f" | {('on' if v['bar'] >= total else 'off') if 'bar' in v and total else '?'} | {v['numa'] if v['numa'] not in ('', '-1') else '-'} | {'?' if _mib(v['power.limit']) is None else v['power.limit'].split('.')[0] + ' W'} | {'yes' if v['display_active'] == 'Enabled' else 'no'} | {rate} |")
    if l:
        out += ["", "| Between cards | Connected | P2P | Measured |", "|---|---|---|---|"]
        for (a, b), (p2p, way) in l.items():
            if a < b:
                r = f"{speed[f'{a}{b}']} / {speed[f'{b}{a}']} GB/s" + ("" if speed.get(f"p{a}{b}") else ", through RAM") if f"{a}{b}" in speed and f"{b}{a}" in speed else "-"
                out.append(f"| {a} and {b} | {way}: {WAY.get(way, 'NVLink' if way.startswith('NV') else '?')} | {'yes' if p2p else 'no'} | {r} |")
    if why:
        out += ["", f"Speeds: {why}."]
    return "\n".join(out)


if __name__ == "__main__":
    print(json.dumps(probe()) if "--probe" in sys.argv else text(fast="--fast" in sys.argv))
