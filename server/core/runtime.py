"""Server runtime helpers: install root and version, profiling switches (QE_STEP_PROF / QE_REQ_PROF /
QE_LOOP_PROF), SSE keep-alive, the hang path (stacks, hard exit) and the diagnostics log (QE_DIAG_LOG)."""
import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

from engine import drain_logs
from qe_env import env_float, env_int, env_str


ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..")  # the repository / install root (the same string as before the split: <server>/..)

if sys.platform == "win32":
    # [win] timed waits (threading Condition.wait(timeout), the scheduler's --burst-wait, lock timeouts) run on the
    # system timer, 15.6 ms by default: a 5 ms burst wait took ~20 ms of every first token. QE_WIN_TIMER_MS (default 1;
    # 0 = the system default) asks for a finer timer for the server's lifetime.
    _win_timer_ms = env_int("QE_WIN_TIMER_MS", 1)
    if _win_timer_ms > 0:
        try:
            ctypes.WinDLL("winmm").timeBeginPeriod(_win_timer_ms)
        except OSError:
            pass


def _hash7(h):
    """a git hash cut to 7 characters, a "-dirty" suffix kept"""
    m = re.fullmatch(r"([0-9a-f]{7,40})(-dirty)?", h)
    return m.group(1)[:7] + (m.group(2) or "") if m else h


def _tree_hash():
    """HEAD of the server's own git tree (+ "-dirty": tracked files changed), or "" outside one (also when ROOT is a
    tree without .git unpacked inside another repository)"""
    def git(*a):
        return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=3).stdout.strip()
    try:
        top = git("rev-parse", "--show-toplevel")
        if not top or os.path.realpath(top) != os.path.realpath(ROOT):
            return ""
        h = git("rev-parse", "--short=7", "HEAD")
        return h + ("-dirty" if h and git("status", "--porcelain", "-uno") else "")
    except Exception:
        return ""


@functools.lru_cache(maxsize=None)
def _version_info(lib):
    try:
        with open(os.path.join(ROOT, "VERSION")) as f:
            version = f.read().strip()
    except OSError:
        version = ""
    build = ""
    try:  # written by the build next to the libraries (CMakeLists.txt target qe_build_id; the Docker image copies it)
        with open(os.path.join(os.path.dirname(lib), "qe_build.txt")) as f:
            build = f.read().strip()
    except OSError:
        pass
    if build in ("", "unknown"):  # a library copied out of its build: libqflash-<hash>.so
        m = re.search(r"-([0-9a-f]{7,40})\.so$", os.path.basename(lib))
        build = m.group(1) if m else ""
    tree = _tree_hash()
    if not build and not tree:  # an old build directory without qe_build.txt, named qengine-<hash>
        m = re.fullmatch(r"qengine-([0-9a-f]{7,40})", os.path.basename(os.path.realpath(ROOT)))
        build = m.group(1) if m else ""
    build = _hash7(build) if build else "unknown"
    if tree and tree != build:  # the library was built from other code than the tree the server runs from
        build = f"{build}, tree {tree}"
    return version or "dev", build


def version_info(lib=None):
    """(version, build) of this install for the start-up log and /api/stats (qetop, web dashboard); computed once per
    library. version: the VERSION file at the tree root (bumped by the release flow; in the git tree, the public
    export and the Docker image), else "dev". build: the hash the loaded engine library was built from (qe_build.txt
    next to it, else a -<hash>.so file name), "unknown" if neither; ", tree <hash>" is added when the server's git
    tree is at another commit or has uncommitted changes."""
    return _version_info(os.path.realpath(lib or os.path.join(ROOT, "build", "libqengine.so")))


# QE_STEP_PROF=1: per-step host timing of the single-sequence decode loop (ctypes step call, metrics,
# feed = detokenize + parser hand-off, check_done, the rest of the loop iteration), one JSON line per
# request to $QE_STEP_PROF_FILE (default step_prof.jsonl) with the prompt ids, plus a log summary
STEP_PROF = env_str("QE_STEP_PROF", "0") != "0"
REQ_PROF = env_str("QE_REQ_PROF", "0") != "0"  # [ink-srv-gap] per streamed request: server-side stamps (chat handler)
# [srv-gptoss-gap] QE_LOOP_PROF=1: scheduler iterations that only decode (no prefill), split by named marks (each mark
# takes the time since the previous one; "call" = the engine step); a summary line each time the server goes idle
LOOP_PROF = env_str("QE_LOOP_PROF", "0") != "0"


class LoopProf:
    """[srv-gptoss-gap] QE_LOOP_PROF accumulator over decode-only scheduler iterations."""

    def __init__(self):
        self.acc, self.cur, self.t, self.ok = {}, {}, 0.0, False
        self.it = self.toks = self.rows = 0
        self.n = (0, 0)

    def top(self, active):
        """Start of a loop iteration: the previous one counts when it decoded and prefilled nothing."""
        now = _pc()
        if self.ok and "call" in self.cur:
            self.mark("rest", now)
            for k, v in self.cur.items():
                self.acc[k] = self.acc.get(k, 0.0) + v
            self.it += 1
            self.toks += self.n[0]
            self.rows += self.n[1]
        self.cur, self.t, self.ok, self.n = {}, now, True, (0, 0)
        if not active and self.it:
            self.report()

    def mark(self, k, now=None):
        now = now or _pc()
        self.cur[k] = self.cur.get(k, 0.0) + now - self.t
        self.t = now

    def report(self):
        tot = sum(self.acc.values())
        parts = " ".join(f"{k} {1e3 * v / self.it:.3f}" for k, v in self.acc.items())
        print(f"[loopprof] {self.it} decode iterations, {self.rows / self.it:.2f} slots, {self.toks / self.it:.2f} tok "
              f"each: ms/iter {1e3 * tot / self.it:.3f} = {parts}; host {100 * (tot - self.acc.get('call', 0)) / tot:.1f} %, "
              f"{self.toks / tot:.1f} tok/s", flush=True)
        self.acc, self.it, self.toks, self.rows = {}, 0, 0, 0


class _NoProf:
    ok = False

    def top(self, active):
        pass

    def mark(self, k, now=None):
        pass


# streamed replies: an SSE keep-alive after this many seconds without an event (a reply queued, parked or waiting for its
# turn: GLM / DSV4 time slicing can hold one for 30-40 s), so proxies and clients with read timeouts keep the stream;
# OpenAI streams get the comment ": keep-alive", Anthropic streams a ping event (0 = off)
SSE_KEEPALIVE_S = env_float("QE_SSE_KEEPALIVE", 10.0)
KEEPALIVE = object()  # stream_bridge item: nothing new for SSE_KEEPALIVE_S seconds


def keepalive_due(last):
    """review M1: a keep-alive is due when nothing was written for SSE_KEEPALIVE_S (items that the parser holds back,
    a tool call or hidden reasoning, write nothing); last: [monotonic time of the last write], kept by stamped()"""
    return SSE_KEEPALIVE_S > 0 and time.monotonic() - last[0] >= SSE_KEEPALIVE_S


async def stamped(it, last):
    """the SSE generator's writes, each stamping last[0] (keepalive_due)"""
    async for x in it:
        last[0] = time.monotonic()
        yield x


def run_bounded(cmd, timeout):
    """stdout of cmd, or None. Never blocks past `timeout`: on expiry the child is killed and abandoned (no wait():
    a child stuck in the driver (D state) ignores SIGKILL until the driver call returns, and CPython's
    subprocess.run(timeout=) waits for it without a bound)."""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             text=True, start_new_session=True)
    except Exception as ex:
        print(f"[hang] {cmd[0]}: {ex}", flush=True)
        return None
    try:
        out, _ = p.communicate(timeout=max(0.1, timeout))
        return out
    except subprocess.TimeoutExpired:
        try:
            p.kill()
        except Exception:
            pass
        print(f"[hang] {os.path.basename(cmd[0])} did not finish in {timeout:.0f} s: abandoned", flush=True)
        return None
    except Exception as ex:
        print(f"[hang] {cmd[0]}: {ex}", flush=True)
        return None


def task_states():
    """[(tid, comm, state, wchan, syscall)] of this process's threads (from /proc, never blocks on the driver)."""
    out = []
    for t in sorted(os.listdir("/proc/self/task"), key=int):
        def rd(f):
            try:
                with open(f"/proc/self/task/{t}/{f}") as h:
                    return h.read().strip()
            except OSError:
                return "?"
        stat = rd("stat")
        out.append((t, rd("comm"), stat[stat.rfind(")") + 2:][:1], rd("wchan"), rd("syscall")[:60]))
    return out


def native_stacks(timeout=20.0):
    """Native stacks of every thread of this process to stdout: the /proc task states, then gdb (when installed and no
    thread is in uninterruptible sleep: gdb's attach waits for such a thread, and a killed gdb can leave the process
    stopped). Bounded by `timeout`."""
    ts = task_states()
    for t, comm, st, wchan, sc in ts:
        print(f"[hang] task {t} {comm}: state {st}, wchan {wchan}, syscall {sc}", flush=True)
    gdb = shutil.which("gdb")
    if not gdb:
        return
    if any(st == "D" for _, _, st, _, _ in ts):
        print("[hang] a thread is in uninterruptible sleep (D, stuck in the driver): no gdb", flush=True)
        return
    try:  # Yama ptrace_scope 1: allow the child gdb to attach to its parent
        import ctypes
        ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1 & 0xFFFFFFFFFFFFFFFF), 0, 0, 0)
    except Exception:
        pass
    out = run_bounded([gdb, "-p", str(os.getpid()), "-batch", "-ex", "thread apply all bt"], timeout)
    if out:
        print(out[-200000:], flush=True)


def hard_exit(code):
    """os._exit after the engine's buffered log lines are out (os._exit skips the atexit drain; qe_log.h)."""
    drain_logs()
    os._exit(code)


def hard_exit_guard(after_s, code=75):
    """The hard bound of the hang path: an in-process timer exits with `code` after `after_s`, and an outside watcher
    process SIGKILLs this one (SIGCONT first: a killed gdb can leave it stopped) after_s + 10 s later if it still
    runs. The watcher ends quietly when this process exits first (its pipe closes)."""
    t = threading.Timer(after_s, lambda: hard_exit(code))
    t.daemon = True
    t.start()
    try:
        r, w = os.pipe()  # the watcher reads r: EOF = this process is gone
        src = ("import os, select, signal, sys\n"
               "r = select.select([0], [], [], float(sys.argv[2]))[0]\n"
               "if not r:\n"
               "    p = int(sys.argv[1])\n"
               "    for s in (signal.SIGCONT, signal.SIGKILL):\n"
               "        try: os.kill(p, s)\n"
               "        except OSError: pass\n")
        subprocess.Popen([sys.executable, "-I", "-c", src, str(os.getpid()), str(after_s + 10.0)], stdin=r,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        os.close(r)
        os.set_inheritable(w, False)
        hard_exit_guard.keep = w  # held open until the process exits
    except Exception as ex:
        print(f"[hang] outside watcher not started: {ex}", flush=True)
_pc = time.perf_counter


# (not env_str: an empty or blank QE_DIAG_LOG turns the file off, it does not mean unset)
DIAG_PATH = os.path.expanduser(os.environ.get("QE_DIAG_LOG", "~/.local/state/qengine/diag.log").strip())
DIAG_PATH = os.path.abspath(DIAG_PATH) if DIAG_PATH else ""  # [kb-server] a bare file name: in the working directory (was never written)


def diag(kind, msg):
    """Anomalies worth a look (QE_DIAG_LOG, default ~/.local/state/qengine/diag.log; "" = off):
    own reply re-prefilled, reply sent back different from what was generated, tool calls
    without their required arguments. Also printed to the server log."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {kind} {msg}"
    print("diag: " + line, flush=True)
    if DIAG_PATH:
        try:
            os.makedirs(os.path.dirname(DIAG_PATH), exist_ok=True)
            with open(DIAG_PATH, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


def diag_dump(kind, text):
    """Full text of an anomaly next to the diagnostics log; returns its path."""
    if not DIAG_PATH:
        return ""
    d = os.path.join(os.path.dirname(DIAG_PATH), "raw")
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{kind}.txt")
        with open(path, "w") as f:
            f.write(text)
        return path
    except OSError:
        return ""
