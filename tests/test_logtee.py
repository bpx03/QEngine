"""The server's own log file (server/logtee.py): its last line says how the server ended, and the next start says when that
line is missing. No model, no GPU; Linux and Windows.

Children install the log as server/core/app.py does and then exit, crash or get killed (only PIDs recorded here). What only
Windows answers (GetExitCodeProcess) is checked with a stand-in for kernel32 as well.

usage: python3 tests/test_logtee.py   (Windows: the package's python\\python.exe; a venv's starter has another PID than the server)
"""
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
import logtee  # noqa: E402

WIN = os.name == "nt"
CHILD = ("import sys, os, time; sys.path.insert(0, sys.argv[1]); import logtee, faulthandler\n"
         "pid = logtee.install(sys.argv[2], 16, 3, 'header ' + sys.argv[2])\n"
         "open(sys.argv[2] + '.pid', 'w').write(str(pid))\n"
         "time.sleep(0.4)\n")   # (the log process opens the server at its start)
results = []


def check(ok, what):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {what}", flush=True)


def text(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def wait_for(path, pat, secs=15):
    t0 = time.time()
    while time.time() - t0 < secs:
        m = re.search(pat, text(path))
        if m:
            return m
        time.sleep(0.05)
    return None


def spawn(path, code):
    if os.path.exists(path + ".pid"):
        os.unlink(path + ".pid")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    return subprocess.Popen([sys.executable, "-c", CHILD + code, os.path.join(ROOT, "server"), path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


def tee_pid(path):
    m = wait_for(path + ".pid", r"^\d+$")
    return int(m.group(0))


def end_line(path, p):
    """The closing line of server p; p is reaped only afterwards (Linux: the log process reads the status of the zombie)."""
    m = wait_for(path, rf"==== server pid {p.pid}: output closed, .*")
    p.wait(20)
    return m.group(0) if m else "(no closing line)"


def children(work):
    print("== a server that exits, crashes, is killed: the closing line")
    exits = [("exit 0", "os._exit(0)", ["exit code 0", "normal"]),
             ("exit 75", "os._exit(75)", ["exit code 75", "stuck"]),
             ("exit 3", "print('qengine: not enough GPU memory', flush=True); os._exit(3)",
              ["exit code 3", "refused", "not enough GPU memory"]),
             ("a Python error", "raise ValueError('x')", ["exit code 1", "Python"]),
             ("an access violation", "faulthandler._sigsegv()",
              ["0xC0000005", "access violation"] if WIN else ["signal 11 (SIGSEGV)", "not its own"]),
             ("abort()", "os.abort()", ["exit code"] if WIN else ["signal 6 (SIGABRT)", "stopped itself"])]
    if WIN:
        exits.append(("a stack overflow", "faulthandler._raise_exception(0xC00000FD, 1)", ["0xC00000FD", "stack overflow"]))
    for i, (name, code, want) in enumerate(exits):
        path = os.path.join(work, f"exit{i}.log")
        got = end_line(path, spawn(path, code))
        check(all(w in got for w in want), f"{name}: {got}")

    path = os.path.join(work, "killed.log")
    p = spawn(path, "print('up', flush=True); time.sleep(60)")
    wait_for(path, r" up\n")
    p.kill()   # Windows: TerminateProcess(1), as Task Manager and taskkill /F
    got = end_line(path, p)
    check(all(w in got for w in (["exit code 1", "Task Manager"] if WIN else ["signal 9 (SIGKILL)", "from outside"])),
          f"killed alone: {got}")

    print("== the log process killed with the server: the next start says it")
    path = os.path.join(work, "both.log")
    p = spawn(path, "print('last words', flush=True); time.sleep(60)")
    wait_for(path, r"last words\n")
    if WIN:   # as llama-swap and the launcher stop a server: the tree
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, check=True)
    else:
        os.kill(tee_pid(path), signal.SIGKILL)
        p.kill()
    p.wait(20)
    check("output closed" not in text(path), "no closing line in the file")
    q = spawn(path, "os._exit(0)")
    end_line(path, q)
    t = text(path)
    m = re.search(r"==== .*no closing line.*", t)
    check(m and str(p.pid) in m.group(0) and t.index("last words") < m.start() < t.index(f"log of server pid {q.pid}"),
          f"the next start: {m.group(0) if m else '(nothing)'}")
    n = t.count("no closing line")
    end_line(path, spawn(path, "os._exit(0)"))
    check(n == 1 and text(path).count("no closing line") == n, "a start behind a closed log says nothing")

    print("== a path with a space and letters outside ASCII")
    d = os.path.join(work, "U\u017cytkownik \u0141ukasz", "QEngine", "logs")   # (made by install)
    path = os.path.join(d, "qe-x.log")
    os.makedirs(d)
    p = spawn(path, "print('after the header', flush=True); os._exit(0)")
    got = end_line(path, p)
    check("exit code 0" in got and "after the header" in text(path) and " header " in text(path), f"written there: {got}")


def previous(work):
    print("== which logs count as not closed")
    ts = b"2026-12-27 22:59:57.700 "
    head, line = ts + b"==== log of server pid 4001, log process %d ====\n", ts + b"[stats] a line\n"
    end = ts + b"==== server pid 4001: output closed, exit code 0 ====\n"
    p = spawn(os.path.join(work, "gone.log"), "os._exit(0)")
    p.wait(20)
    dead = p.pid
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    f = getattr(logtee, "unclosed", None)
    check(f is not None, "logtee.unclosed is defined")
    if f is None:
        return
    old = ts + b"==== log of server pid 4001 ====\n"   # (written by 2.7.1 and before)
    old_dead = old.replace(b"4001", b"%d" % dead)
    late = ts + b"==== server pid 3999: output closed, exit code 1 ====\n"
    for i, (name, now, before, want) in enumerate([
            ("no file", None, None, False),
            ("an empty file", b"", None, False),
            ("closed", head % dead + line + end, None, False),
            ("closed, kernel lines behind it", head % dead + line + end + ts + b"[kernel] Xid\n", None, False),
            ("not closed", head % dead + line, None, True),
            ("not closed, of an older version", old_dead + line, None, True),
            ("the closing line of an earlier server came late", head % dead + late + line, None, True),
            ("a second server that still runs, or one whose log process is not done", head % live.pid + line, None, False),
            ("rotated in the run", line, head % dead + line, True),
            ("rotated in the run, closed", line + end, head % dead + line, False),
            ("rotated by the closing line", b"", head % dead + line + end, False),
            ("rotated twice in the run", line, line, True),
            ("rotated twice in the run, closed", line + end, line, False)]):
        path = os.path.join(work, f"prev{i}.log")
        for q, data in ((path, now), (path + ".1", before)):
            if data is not None:
                with open(q, "wb") as o:
                    o.write(data)
        got = f(path)
        check(bool(got) == want and (not got or "2026-12-27 22:59:57" in got), f"{name}: {got[:90] or 'nothing'}")
    live.kill()
    live.wait()


class Kernel32:
    """A stand-in: the process ended with `code`, or still runs (None)."""
    def __init__(self, code):
        self.code = code

    def WaitForSingleObject(self, h, ms):
        return 0x102 if self.code is None else 0

    def GetExitCodeProcess(self, h, p):
        p._obj.value = self.code
        return 1


def windows_codes():
    print("== Windows exit codes in words")
    f = getattr(logtee, "win_status", None)
    check(f is not None, "logtee.win_status is defined")
    if f is None:
        return
    for code, want in ((0, ["exit code 0", "normal"]), (75, ["exit code 75", "stuck"]), (1, ["exit code 1", "Task Manager"]),
                       (0xC0000005, ["0xC0000005", "access violation"]), (0xC00000FD, ["0xC00000FD", "stack overflow"]),
                       (0xC0000409, ["0xC0000409", "stopped itself"]), (0xC0000017, ["0xC0000017", "memory"]),
                       (0xC000012D, ["0xC000012D", "pagefile"]), (0xC000013A, ["0xC000013A", "console"]),
                       (0xFFFFFFFF, ["0xFFFFFFFF", "from outside"]), (0xC0001234, ["0xC0001234"]), (42, ["exit code 42"]),
                       (None, ["not available"])):
        got = f(Kernel32(code), 1)
        check(all(w in got for w in want), got)
    oom = [b"[qflash] pinned 44 GB", b"CUDA error cudaErrorMemoryAllocation at x.cu:1: out of memory", b"[fatal] the engine is ending the process"]
    got = logtee.closing_line(7, f(Kernel32(0xC0000409), 1), oom).decode()
    check("0xC0000409" in got and "memory ran short before: \"CUDA error cudaErrorMemoryAllocation" in got, got)
    got = logtee.closing_line(7, f(Kernel32(0), 1), oom).decode()
    check("memory" not in got, got)


def main():
    with tempfile.TemporaryDirectory(prefix="qe-logtee-", ignore_cleanup_errors=True) as work:
        children(work)
        previous(work)
        windows_codes()
    print(f"{sum(results)} of {len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
