"""Persistent server log: everything the server process writes to its stdout / stderr (Python, the
engine's C / CUDA code, tracebacks) is also appended to a size-capped, rotated file with a timestamp
per line, so the reason of a crash survives the restart (llama-swap keeps only the current
process's output).

install() (server/app.py, before the engine loads) puts a pipe on file descriptors 1 and 2 and
starts this file as a separate process that reads it: the console / llama-swap still gets every
byte, and whatever the server wrote before it died is in the file even when it was killed (abort,
SIGKILL by the OOM killer), because the bytes are in the pipe, not in the dying process. When the
pipe closes the tee appends the server's exit status (when it can still read it), what it means, and the
kernel's lines about it (OOM kill, Xid) from the last minutes. When the tee is killed together with the server
(Windows: taskkill /T, a shutdown) that line is missing: the next start says so (unclosed()).

usage (internal): python3 -I server/logtee.py <path> <max MB> <rotations> <server pid> [JSON: folders to leave out of the file of the start]
"""
import ctypes
import faulthandler
import json
import mmap
import os
import re
import signal
import subprocess
import sys
import time

IS_WIN = os.name == "nt"


def default_path(name):
    return os.path.join(os.path.expanduser("~/.cache/qengine/logs"), re.sub(r"[^\w.-]+", "_", name) + ".log")


def install(path, max_mb=64, keep=3, header="", private=()):
    """Tee fd 1 / fd 2 into `path` (rotated at max_mb, `keep` old files). Returns the tee's pid."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    out = os.dup(1)  # the original stdout (terminal / llama-swap pipe) for the tee
    r, w = os.pipe()
    # own session: a SIGINT / SIGTERM to the server's process group does not end the tee before the server's
    # last lines (it ends at the pipe's EOF, i.e. when the server and everything that inherited its fds exit)
    child = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), path, str(max_mb), str(keep),
                              str(os.getpid()), json.dumps(list(private))], stdin=r, stdout=out, stderr=out, close_fds=True,
                             start_new_session=True)
    os.close(r)
    os.dup2(w, 1)
    os.dup2(w, 2)
    os.close(w)
    os.close(out)
    reattach(header)
    return child.pid


def reattach(header=""):
    """The process side of a tee: line buffering, crash stacks, the header. Alone after the engine's restart in the same
    process (exec keeps fd 1 / fd 2 on the running tee's pipe, a second tee would write every line twice)."""
    # the C stdio stdout is fully buffered on a pipe: line-buffered, so an abort() loses at most a partial line
    try:
        libc = ctypes.CDLL(None)
        libc.setvbuf(ctypes.c_void_p.in_dll(libc, "stdout"), None, 1, 0)  # _IOLBF
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    faulthandler.enable(all_threads=True)  # SIGSEGV / SIGABRT / SIGBUS: Python stacks of every thread
    if header:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"  # (a path outside the code page of a Windows pipe: escaped)
        print(header.encode(enc, "backslashreplace").decode(enc), flush=True)


# ----------------------------------------------------------------------------- the tee process

STOPPED = "the engine or Python stopped itself after an error, see the lines above"
OUTSIDE = "ended from outside"
# exit codes of the server itself (hard_exit in core/, _exit in src/common/kernels/watchdog.cu)
CODES = {0: "a normal end",
         3: "the start was refused (often too little memory) or the engine stopped itself after an error, see the lines above",
         70: STOPPED, 75: "a graphics card or the engine was stuck, the server ended itself so that it can be started again"}
ONE = "a Python error or a refused start, see the lines above"
ONE_WIN = ONE + "; if they show none, it was " + OUTSIDE + " (Task Manager and taskkill /F give this code)"
SIGNALS = {"SIGKILL": OUTSIDE + " (kill -9, a container that stops, or no memory left: then a [kernel] line follows)",
           "SIGTERM": OUTSIDE + ", asked to stop", "SIGINT": "Ctrl+C", "SIGHUP": "its terminal was closed", "SIGABRT": STOPPED,
           "SIGSEGV": "a fault in the program: it touched memory that is not its own", "SIGBUS": "a fault in the program or a file it could not read",
           "SIGILL": "a fault in the program: an instruction this processor does not know"}
NTSTATUS = {0xC0000005: "a fault in the program: an access violation (it touched memory that is not its own)",
            0xC00000FD: "a fault in the program: a stack overflow", 0xC0000374: "a fault in the program: its heap was damaged",
            0xC0000409: STOPPED, 0xE06D7363: STOPPED, 0xC000001D: "a fault in the program: an instruction this processor does not know",
            0xC0000006: "a file could not be read from its disk", 0xC0000017: "out of memory", 0xC000009A: "Windows ran out of memory or handles",
            0xC000012D: "out of memory: RAM + pagefile are used up", 0xC000013A: "Ctrl+C, or its console window was closed",
            0xC0000135: "a DLL is missing", 0xC0000142: "a DLL did not start", 0xFFFFFFFF: OUTSIDE + " (PowerShell's Stop-Process gives this code)"}
MEMORY = re.compile(rb"out of memory|bad_alloc|MemoryError|ErrorMemoryAllocation|not enough (?:host |GPU |device )?(?:RAM|memory)|paging file", re.I)


def exit_text(code, win=IS_WIN):
    """"exit code N: what it means" for a code the process ended with (Windows: 32 bits, unsigned)."""
    what = CODES.get(code) or NTSTATUS.get(code) or ((ONE_WIN if win else ONE) if code == 1 else "")
    if not what and 128 < code < 160:  # hard_exit(128 + signal), gpu_diag.h
        try:
            what = SIGNALS.get(signal.Signals(code - 128).name, "")
        except ValueError:
            pass
    return f"exit code {f'0x{code:08X}' if code > 0xFFFF else code}{': ' + what if what else ''}"


def _kernel32():
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.WaitForSingleObject.restype = ctypes.c_uint32
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    return k


def win_open(pid):
    """(kernel32, a handle of the process) or None; the handle keeps the exit code readable after its end."""
    try:
        k = _kernel32()
        h = k.OpenProcess(0x00100000 | 0x1000, 0, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        return (k, h) if h else None
    except Exception:
        return None


def win_status(k, h, wait_ms=5000):
    """The exit code of a process behind an open handle, in words."""
    code = ctypes.c_uint32()
    if k.WaitForSingleObject(h, wait_ms) != 0 or not k.GetExitCodeProcess(h, ctypes.byref(code)):
        return "exit code not available (the process has not ended)"
    return exit_text(code.value, True)


def closing_line(pid, status, recent):
    """The last line of a server's log; recent: its last lines (bytes), which may tell of memory that ran out."""
    mem = next((x for x in reversed(recent) if MEMORY.search(x)), b"") if not status.startswith("exit code 0:") else b""
    if mem:
        status += f"; memory ran short before: \"{mem.decode('utf-8', 'replace').strip()[:200]}\""
    return f"==== server pid {pid}: output closed, {status} ====".encode()


def _alive(pid):
    if IS_WIN:  # (os.kill(pid, 0) is no test there: it sends Ctrl+C)
        o = win_open(pid)
        if not o:
            return False
        k, h = o
        up = k.WaitForSingleObject(h, 0) != 0
        k.CloseHandle(h)
        return up
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


HEAD = re.compile(rb"[-\d]{10} [:.\d]{12} ==== log of server pid (\d+)(?:, log process (\d+))? ====")
STAMP = re.compile(rb"^([-\d]{10} [:\d]{8})\.\d{3} ", re.M)


def unclosed(path):
    """What to say when the previous run in this log (or in the file rotated last) has no closing line, else "". Nothing while
    its log process still runs: another server with the same log, or one that is about to write the line."""
    texts = []
    for p in (path, path + ".1"):
        try:
            with open(p, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                at = m.rfind(b" ==== log of server pid ")
                head = HEAD.match(m[max(0, at - 23):at + 100]) if at >= 0 else None
                texts.append(m[max(0, at - 23) if head else max(0, len(m) - (1 << 20)):])
        except (OSError, ValueError):  # (no file, an empty one)
            continue
        if head:
            break
    else:
        head = None
    run = b"".join(reversed(texts))
    if not run or re.search(rb"==== server pid %s: output closed" % (head[1] if head else rb"\d+"), run):
        return ""
    if head:
        pid = int(head[2] or head[1])
        if pid not in (os.getpid(), os.getppid()) and _alive(pid):  # (containers: the same numbers at every start)
            return ""
    last = STAMP.findall(run[-(1 << 17):])
    who = f"the server before this one{f' (pid {int(head[1])})' if head else ''}"
    return (f"==== {who} has no closing line{f', its last line is from {last[-1].decode()}' if last else ''}: it was {OUTSIDE} together with the "
            "process that writes this log. " + ("Normal after Stop, 'qengine stop' and when llama-swap changes the model; otherwise Task Manager, a "
            "shutdown or a power cut" if IS_WIN else "Normal when a container stops; otherwise a shutdown or a power cut") + ". An error of the server itself leaves a closing line ====")


def _exit_status(pid):
    """The server's exit status while it is a zombie (its parent has not reaped it yet), else None."""
    for _ in range(10):
        try:
            with open(f"/proc/{pid}/stat") as f:
                s = f.read()
        except OSError:
            return None
        rest = s[s.rfind(")") + 2:].split()
        if rest and rest[0] in ("Z", "X") and len(rest) >= 50:
            code = int(rest[49])  # field 52: exit_code (waitpid format)
            if code & 0x7F:
                sig = code & 0x7F
                try:
                    name = signal.Signals(sig).name
                except ValueError:
                    name = str(sig)
                what = SIGNALS.get(name)
                return f"killed by signal {sig} ({name}){' (core dumped)' if code & 0x80 else ''}{': ' + what if what else ''}"
            return exit_text(code >> 8)
        time.sleep(0.05)
    return None


def _kernel_lines(pid, since):
    """The kernel's lines about the end of the server: OOM kills, Xid errors, segfaults since `since`."""
    try:
        r = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short-iso", "--since",
                            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since))],
                           capture_output=True, text=True, timeout=5)
    except Exception:
        return []
    pat = re.compile(rf"Xid|Out of memory|oom-kill|Killed process {pid}\b|\[{pid}\]|pid={pid}\b")
    return [x for x in r.stdout.splitlines() if pat.search(x)][-20:]


def start_failed(pid, status, recent, private):
    """A server that ended before it was ready: the reason into the file of the start (core/start_file.py, loaded alone: this process runs with -I)"""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("start_file", os.path.join(os.path.dirname(os.path.abspath(__file__)), "core", "start_file.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.from_log(pid, status, [x.decode("utf-8", "replace") for x in recent], json.loads(private))
    except Exception:   # (only the log matters here)
        pass


def main(path, max_mb, keep, pid, private="[]"):
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # [win] no SIGHUP on Windows
        s = getattr(signal, name, None)
        if s is not None:
            signal.signal(s, signal.SIG_IGN)
    cap = max(1, int(float(max_mb) * (1 << 20)))
    keep = max(0, int(keep))
    pid = int(pid)
    t_start = time.time()
    server = win_open(pid) if IS_WIN else None
    try:
        before = unclosed(path)
    except Exception:  # (never without a log because of the last one)
        before = ""

    def rotate(f):
        f.close()
        for i in range(keep, 0, -1):
            src = path if i == 1 else f"{path}.{i - 1}"
            if os.path.exists(src):
                try:
                    os.replace(src, f"{path}.{i}")
                except OSError:
                    pass
        if keep == 0:
            try:
                os.unlink(path)
            except OSError:
                pass
        return open(path, "ab", buffering=0)

    f = open(path, "ab", buffering=0)
    console = True
    part = b""

    def ts():
        t = time.time()
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)).encode() + b".%03d " % int(t % 1 * 1000)

    def put(lines):
        nonlocal f
        if not lines:
            return
        stamp = ts()
        try:
            f.write(b"".join(stamp + x + b"\n" for x in lines))
            if f.tell() > cap:
                f = rotate(f)
        except OSError:
            pass

    recent = []  # the last lines, for the closing line
    if before:
        put([before.encode()])
    put([b"==== log of server pid %d, log process %d ====" % (pid, os.getpid())])
    while True:
        try:
            d = os.read(0, 1 << 16)
        except InterruptedError:
            continue
        except OSError:
            break
        if not d:
            break
        if console:
            try:
                os.write(1, d)
            except OSError:  # the console / llama-swap went away: the file still gets everything
                console = False
        lines = (part + d).split(b"\n")
        part = lines.pop()
        if len(part) > 1 << 16:  # a very long line without a newline
            lines.append(part)
            part = b""
        put(lines)
        recent = (recent + lines)[-40:]
    if part:
        put([part])
        recent.append(part)
    if IS_WIN:
        st = win_status(*server) if server else "exit code not available (it ended before this log's process had started)"
    else:
        st = _exit_status(pid) or "exit status not available (already reaped)"
    put([closing_line(pid, st, recent)])
    start_failed(pid, st, recent, private)
    for x in _kernel_lines(pid, max(t_start, time.time() - 600)):
        put([b"[kernel] " + x.encode(errors="replace")])
    f.close()


if __name__ == "__main__":
    main(*sys.argv[1:6])
