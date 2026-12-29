"""Start / stop / status of the local server (llama-swap and the model server behind it).

Windows: through launcher/qengine.ps1 (the same checks, config and hidden start as the 'qengine' command), run
without a console window. Elsewhere (development): QE_PANEL_START_CMD is started as the server and stopped by its PID.
"""
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .util import IS_WIN, ROOT, data_dir, log_dir, swap_base

_NO_WINDOW = 0x08000000 if IS_WIN else 0
_lock = threading.Lock()
_last = {"action": "", "ok": True, "output": "", "explain": "", "at": 0}
_dev_proc = {"p": None}
# the panel's own model load (chat auto-load / Load now): model, state loading / ready / error, a plain explanation
_load = {"model": "", "state": "", "error": "", "explain": "", "at": 0}
_load_log0 = {"text": ""}     # llama-swap's log when the load began (the explanation reads only what came after)


def _get(url, timeout=1.5, accept="application/json"):
    req = urllib.request.Request(url, headers={"Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def metrics_base(settings):
    try:
        port = int(settings.get("metricsPort") or 9393)
    except (TypeError, ValueError):
        port = 9393
    return "http://127.0.0.1:%d" % port


def stats(settings, timeout=1.0):
    """The model server's live counters (server/metrics.py snapshot, the same as qetop reads), or None."""
    try:
        return json.loads(_get(metrics_base(settings) + "/api/stats", timeout=timeout))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def status(settings):
    base = swap_base(settings)
    up, models, running = False, [], []
    try:
        j = json.loads(_get(base + "/v1/models"))
        models = [m.get("id") for m in j.get("data", []) if m.get("id")]
        up = True
    except (urllib.error.URLError, OSError, ValueError):
        pass
    if up:
        try:
            j = json.loads(_get(base + "/running"))
            running = [{"model": r.get("model"), "state": r.get("state")} for r in j.get("running", [])]
        except (urllib.error.URLError, OSError, ValueError):
            pass
    if up:
        loading = [r for r in running if r["state"] not in ("ready",)]
        if loading:
            text = "Running. Loading %s (the first start of a model can take a few minutes)." % loading[0]["model"]
        elif running:
            text = "Running. Model ready: %s." % ", ".join(r["model"] for r in running)
        else:
            text = "Running. No model loaded yet: a model loads when it gets its first message."
    else:
        text = "Stopped."
    busy = _last["action"] if _last["action"] in ("starting", "stopping") else ""
    # the real state wins: a start still finishing (the launcher returns after llama-swap answers) shows what runs
    if busy == "stopping" or (busy == "starting" and not up):
        text = {"starting": "Starting...", "stopping": "Stopping..."}[busy]
    live = None
    if up and running:
        st = stats(settings, timeout=0.5)
        if st:
            live = {"tokS": round((st.get("rate") or {}).get("tok_s_10", 0), 1),
                    "active": sum(1 for j in st.get("jobs", []) if j.get("state") != "queued"),
                    "queued": sum(1 for j in st.get("jobs", []) if j.get("state") == "queued")}
    return {"up": up, "busy": busy, "text": text, "baseUrl": base + "/v1", "models": models, "running": running,
            "last": dict(_last), "logDir": log_dir(), "live": live, "load": dict(_load)}


def _launcher(cmd):
    ps1 = os.path.join(ROOT, "launcher", "qengine.ps1")
    args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", ps1, cmd]
    # the output goes to a file, not a pipe: llama-swap (started by the launcher) inherits the launcher's handles, and
    # a pipe would stay open as long as llama-swap runs, so the panel waited for its end (status "Starting...")
    out = os.path.join(log_dir(), "panel-launcher.out")
    with open(out, "wb") as f:
        p = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, timeout=180, creationflags=_NO_WINDOW,
                           stdin=subprocess.DEVNULL)
    with open(out, "rb") as f:
        return p.returncode, f.read().decode("utf-8", "replace")


def _dev_start(settings):
    cmd = os.environ.get("QE_PANEL_START_CMD")
    if not cmd:
        return 2, "Server control needs Windows (or QE_PANEL_START_CMD for development)."
    name = os.path.join(log_dir(), "llama-swap.log")   # one start per file, the last three stay, as the launcher does
    for i in (3, 2, 1):
        src = name if i == 1 else "%s.%d" % (name, i - 1)
        if os.path.isfile(src):
            os.replace(src, "%s.%d" % (name, i))
    log = open(name, "wb")
    p = subprocess.Popen(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    _dev_proc["p"] = p
    with open(os.path.join(data_dir(), "llama-swap.pid"), "w") as f:
        f.write(str(p.pid))
    t0 = time.time()
    while time.time() - t0 < 30:
        if p.poll() is not None:
            return 1, "llama-swap exited (code %s); see %s" % (p.returncode, log.name)
        try:
            _get(swap_base(settings) + "/v1/models", timeout=1)
            return 0, "llama-swap is up"
        except (urllib.error.URLError, OSError):
            time.sleep(0.3)
    return 1, "llama-swap did not answer within 30 s"


def _dev_stop():
    p = _dev_proc["p"]
    if not p or p.poll() is not None:
        return 0, "no llama-swap started by this panel is running"
    p.terminate()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(5)
    return 0, "stopped"


EXPLAIN = [
    (r"nvidia-smi\.exe not found", "The NVIDIA driver is not installed. Install it (see 'This computer'), then start "
                                   "again."),
    (r"supports CUDA .*needs CUDA", "The NVIDIA driver is too old. Update it (see 'This computer'), then start again."),
    (r"no NVIDIA GPU listed", "No NVIDIA card was found. See 'This computer'."),
    (r"no card left for QEngine", "No card is free for QEngine. Choose the cards in Settings."),
    (r"no profile fits", "None of the setups fits the cards of this computer. See 'This computer'."),
    (r"bind|address already in use|Only one usage of each socket address",
     "The port is used by another program. Choose another port in Settings, or close the other program."),
    (r"llama-swap exited", "The server stopped right after it started. Often another program already uses the port; "
                           "choose another port in Settings. The log says more."),
    (r"did not answer within", "The server did not answer in time. Try once more; if it happens again, the log says "
                               "more."),
    (r"Server control needs Windows", "Starting the server from the panel works on Windows only."),
]


def explain(output):
    for pat, text in EXPLAIN:
        if re.search(pat, output or "", re.I):
            return text
    return "Something went wrong. The details are in the log."


def _do(action, settings):
    _load.update(model="", state="", error="", explain="")   # a load belongs to the server run it started in
    if action == "restart":         # new settings: stop, then start (the start writes the config again)
        _do("stop", settings)
        _last["action"] = "starting"
        action = "start"
    try:
        if action == "start":
            rc, out = _launcher("start") if IS_WIN else _dev_start(settings)
        else:
            rc, out = _launcher("stop") if IS_WIN else _dev_stop()
    except (OSError, subprocess.SubprocessError) as e:
        rc, out = 1, str(e)
    ok = rc == 0
    if not ok and action == "start":
        out += _log_tail()
    with open(os.path.join(log_dir(), "panel-server.log"), "a", encoding="utf-8") as f:
        f.write("%s %s (exit %s)\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), action, rc, out))
    _last.update(action=action, ok=ok, output=out[-4000:], explain="" if ok else explain(out), at=time.time())


def _log_tail(n=3000):
    """The end of llama-swap's own log files: the real reason (port in use, bad config) is there."""
    text = ""
    for name in ("llama-swap.log", "llama-swap.log.err"):
        p = os.path.join(log_dir(), name)
        if os.path.isfile(p) and os.path.getsize(p):
            with open(p, "rb") as f:
                f.seek(max(0, os.path.getsize(p) - n))
                text += "\n--- %s (end)\n%s" % (p, f.read().decode("utf-8", "replace"))
    return text


def run(action, settings, wait=False):
    """Start or stop in the background (the page polls the status)."""
    with _lock:
        if _last["action"] in ("starting", "stopping"):
            return {"ok": False, "error": "Already %s." % _last["action"]}
        _last.update(action="stopping" if action in ("stop", "restart") else "starting", ok=True, output="", explain="")
    t = threading.Thread(target=_do, args=(action, settings), daemon=True)
    t.start()
    if wait:
        t.join()
    return {"ok": True}


LOAD_EXPLAIN = [
    (r"not enough host RAM", "Not enough system memory (RAM) to load this model. Close other programs and try again."),
    (r"not enough GPU memory|not enough device memory|out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation",
     "The model does not fit in the graphics card's memory. Close other programs that use the card, or choose fewer "
     "conversations at once in Settings, then send the message again."),
    (r"driver version is insufficient|CUDA_ERROR_INSUFFICIENT_DRIVER",
     "The NVIDIA driver is too old for QEngine. Update it (see 'This computer'), then try again."),
    (r"compute capability|no kernel image is available|unsupported (gpu|card|architecture)|CUDA_ERROR_NO_BINARY_FOR_GPU",
     "This graphics card is not supported by this model. See 'This computer' for the supported cards."),
    (r"No such file or directory|FileNotFoundError|not found at|does not appear to have a file named|"
     r"could not find (a |suitable )?(handler|model)|model .{0,80} not found|unknown model",
     "The model files were not found. Open the Models page and download the model (or check the models folder in "
     "Settings)."),
]


def explain_load(text):
    for pat, plain in LOAD_EXPLAIN:
        if re.search(pat, text or "", re.I):
            return plain
    return "The model could not be loaded. Server > Show logs has the details."


def _swap_log(settings, model=None, secs=1.0, keep=8000):
    """The model server's own output as llama-swap keeps it (/logs/stream/<model> or /logs/stream/upstream: the kept
    history first, then live lines; read for `secs`), its last `keep` characters."""
    out = b""
    for path in (["/logs/stream/" + urllib.request.quote(model, safe="")] if model else []) + ["/logs/stream/upstream"]:
        try:
            with urllib.request.urlopen(swap_base(settings) + path, timeout=secs) as r:
                t0 = time.time()
                while time.time() - t0 < secs:
                    b = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
                    if not b:
                        break
                    out += b
        except (urllib.error.URLError, OSError):     # (a read timeout ends the history)
            pass
        if out:
            break
    return out.decode("utf-8", "replace")[-keep:]


def _load_thread(settings, model, mark):
    """Loads through llama-swap's /upstream/<model>/health: llama-swap stops the model that runs (one at a time) and
    starts this one; the call returns when it answers, or with llama-swap's error when its server did not start."""
    err = ""
    try:
        _get(swap_base(settings) + "/upstream/%s/health" % urllib.request.quote(model, safe=""), timeout=900)
    except urllib.error.HTTPError as e:
        try:
            err = e.read().decode("utf-8", "replace")
        except OSError:
            err = ""
        err = ("HTTP %d: %s" % (e.code, err)).strip()
    except (urllib.error.URLError, OSError) as e:
        err = str(e)
    if _load["model"] != model or _load["at"] != mark:
        return            # a newer load replaced this one
    if err:
        log, log0 = _swap_log(settings, model, keep=10 ** 7), _load_log0["text"]
        new = log[len(log0):] if log0 and log.startswith(log0) else log[-8000:]
        text = err + "\n" + new[-8000:]
        _load.update(state="error", error=err[-600:], explain=explain_load(text))
    else:
        _load.update(state="ready", error="", explain="")


def load_model(settings, model, wait=False):
    """Load a model now (the chat does this before it sends; the Server page's Load now). Returns at once; the status
    (load) shows loading / ready / error with a plain explanation."""
    if not model:
        return {"ok": False, "error": "No model given."}
    if _load["model"] == model and _load["state"] == "loading":
        return {"ok": True}
    mark = time.time()
    _load_log0["text"] = _swap_log(settings, model, secs=0.3, keep=10 ** 7)
    _load.update(model=model, state="loading", error="", explain="", at=mark)
    t = threading.Thread(target=_load_thread, args=(settings, model, mark), daemon=True)
    t.start()
    if wait:
        t.join()
    return {"ok": True}


def why(settings, text=""):
    """A plain explanation of a failed chat request (llama-swap's message + the end of its log)."""
    return {"explain": explain_load((text or "") + "\n" + _swap_log(settings, keep=4000))}


_OTHER_LOGS = ("llama-swap.log", "panel-server.log", "panel.log")     # what else lies in log_dir()


def _server_log_files():
    """The model server's own log files, newest first (server/logtee.py; they keep the output of earlier runs and crashes):
    <profile>.log in the log folder (QE_LOG_FILE of the generated config), and the server's default place, where QEngine
    2.7.1 and before wrote and a config.user.yaml without QE_LOG_FILE still does: ~/.cache/qengine/logs. On Windows
    Python's ~ is %USERPROFILE% (HOME is ignored), on Linux the profiles' HOME; both are looked at."""
    files = {}
    for d in [log_dir()] + [os.path.join(h, ".cache", "qengine", "logs") for h in (os.path.expanduser("~"), data_dir())]:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            try:
                if n.endswith(".log") and not (d == log_dir() and n in _OTHER_LOGS) and os.path.isfile(p):
                    files[os.path.normcase(os.path.abspath(p))] = (os.path.getmtime(p), p)
            except OSError:      # (rotated away meanwhile)
                pass
    return [p for _, p in sorted(files.values(), reverse=True)]


def logs(settings):
    """Recent log text: llama-swap's own buffer (its proxy messages), the model server's output (llama-swap's upstream
    stream: its kept history; llama-swap's /logs has it only with logToStdout upstream), the newest model server log
    file, or the log files."""
    parts = []
    try:
        txt = _get(swap_base(settings) + "/logs", timeout=2, accept="text/plain").decode("utf-8", "replace")
        parts.append(("llama-swap (live)", txt[-60000:]))
    except (urllib.error.URLError, OSError):
        pass
    live = bool(parts and parts[0][1])
    if parts:
        running = []
        try:
            running = [r.get("model") for r in json.loads(_get(swap_base(settings) + "/running")).get("running", [])
                       if r.get("model")]
        except (urllib.error.URLError, OSError, ValueError):
            pass
        txt = _swap_log(settings, running[0] if running else None, secs=1.0, keep=60000)
        if txt.strip():
            parts.append(("model server (live%s)" % (": " + running[0] if running else ""), txt))
    newest = _server_log_files()[:1]
    for p in newest:
        try:
            with open(p, "rb") as f:
                f.seek(max(0, os.path.getsize(p) - 30000))
                parts.append((p, f.read().decode("utf-8", "replace")))
        except OSError:
            pass
    for name in ("llama-swap.log", "llama-swap.log.err", "panel-server.log", "panel.log"):
        p = os.path.join(log_dir(), name)
        if os.path.isfile(p) and not (live and name.startswith("llama-swap.log")):
            with open(p, "rb") as f:
                f.seek(max(0, os.path.getsize(p) - 30000))
                parts.append((p, f.read().decode("utf-8", "replace")))
    return {"logDir": log_dir(), "serverLog": newest[0] if newest else "", "parts": [{"name": n, "text": t} for n, t in parts]}
