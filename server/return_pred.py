import collections
import json
import os
import re
import threading
import time

TWO_WORD = {"git", "docker", "npm", "pnpm", "yarn", "npx", "cargo", "go", "make", "uv", "dotnet", "cmake",
            "pip", "pip3", "kubectl", "bun", "deno", "mvn", "gradle", "ctest", "python", "python3"}
WRAPPERS = {"sudo", "time", "nice", "nohup", "env", "stdbuf", "exec"}
TOOL_DEFAULT = {"bash": 30.0, "shell": 30.0, "task": 300.0, "agent": 300.0, "webfetch": 15.0, "websearch": 15.0}
QUICK_DEFAULT = 3.0
FINAL = "final"
FINAL_DEFAULT = 120.0
CUT_DEFAULT = 5.0
GUESS_CAP = 120.0
MIN_GAP = 1.0
MAX_GAP = 3 * 3600.0


def _unit(v, u):
    return float(v) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}.get(u or "", 1)


def _call_fields(call):
    tool, cmd, tmo = "", "", None
    m = re.search(r"<function=([\w.:-]+)>", call)
    if m:
        tool = m.group(1)
        pm = re.search(r"<parameter=(?:command|cmd|script)>\s*(.*?)\s*</parameter>", call, re.S)
        cmd = pm.group(1) if pm else ""
        tm = re.search(r"<parameter=timeout>\s*(\d+(?:\.\d+)?)", call)
        tmo = float(tm.group(1)) if tm else None
    else:
        try:
            d = json.loads(call.strip())
        except Exception:
            d = None
        if isinstance(d, dict):
            tool = str(d.get("name") or "")
            a = d.get("arguments") or d.get("parameters") or {}
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except Exception:
                    a = {}
            if isinstance(a, dict):
                cmd = str(a.get("command") or a.get("cmd") or a.get("script") or "")
                t = a.get("timeout")
                tmo = float(t) if isinstance(t, (int, float)) else None
        else:
            nm = re.search(r'"name"\s*:\s*"([\w.:-]+)"', call)
            tool = nm.group(1) if nm else ""
            cm = re.search(r'"command"\s*:\s*"((?:[^"\\]|\\.)*)"', call)
            cmd = cm.group(1) if cm else ""
    if tmo is not None and tmo > 3600:
        tmo /= 1000.0
    return tool.lower(), cmd, tmo


def _program(cmd):
    for seg in re.split(r"&&|\|\||;|\n", cmd):
        words = seg.strip().split()
        while words and (re.match(r"^\w+=", words[0]) or words[0] in WRAPPERS):
            words.pop(0)
        if words and words[0] == "timeout":
            words = words[1:]
            while words and (words[0].startswith("-") or re.match(r"^\d", words[0])):
                words.pop(0)
        if not words or words[0] in ("cd", "pushd", "popd", "source", ".", "export", "set", "echo", "true", "sleep"):
            continue
        p = os.path.basename(words[0])
        if p in TWO_WORD and len(words) > 1:
            nxt = next((w for w in words[1:] if not w.startswith("-")), "")
            if p in ("python", "python3") and "-m" in words:
                nxt = words[words.index("-m") + 1] if words.index("-m") + 1 < len(words) else ""
            if nxt:
                return p + " " + os.path.basename(nxt)
        return p
    return ""


def _explicit(cmd):
    s = sum(_unit(v, u) for v, u in re.findall(r"\bsleep\s+(\d+(?:\.\d+)?)([smhd]?)\b", cmd))
    return s


def _median(xs):
    v = sorted(xs)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


class ReturnPredictor:
    def __init__(self, path=None, keep=32, default=None):
        self.path = path
        self.keep = keep
        self.default = default
        self.lock = threading.Lock()
        self.gaps = {}
        self.t_saved = 0.0
        self.dirty = False
        self.pending = collections.OrderedDict()
        if path:
            try:
                with open(path) as f:
                    d = json.load(f)
                for k, v in (d.get("gaps") or {}).items():
                    self.gaps[k] = collections.deque([float(x) for x in v][-keep:], maxlen=keep)
            except Exception:
                pass

    def kinds(self, call_text):
        if call_text is None:
            return FINAL, FINAL, 0.0, None
        tool, cmd, tmo = _call_fields(call_text)
        tool = tool or "tool"
        prog = _program(cmd) if cmd else ""
        kind = tool + ":" + prog if prog else tool
        return kind, tool, _explicit(cmd) if cmd else 0.0, tmo

    def _learned(self, key):
        g = self.gaps.get(key)
        return _median(g) if g and len(g) >= 2 else None

    def predict(self, call_text, cut=False):
        if cut:
            return CUT_DEFAULT, None
        kind, tool, expl, tmo = self.kinds(call_text)
        with self.lock:
            p = self._learned(kind)
            if p is None:
                p = self._learned(tool)
        if p is None:
            if kind == FINAL:
                p = FINAL_DEFAULT
            elif self.default is not None:
                p = self.default
            else:
                p = TOOL_DEFAULT.get(tool, QUICK_DEFAULT if tool not in ("tool",) else 30.0)
            p = min(p, GUESS_CAP)
        if expl > 0:
            p = max(p, expl + 2.0)
        if tmo is not None and tmo > 0:
            p = min(p, tmo + 2.0)
        return max(1.0, p), kind

    def learn(self, kind, gap):
        if not kind or gap is None or gap < 0 or gap > MAX_GAP:
            return
        tool = kind.split(":", 1)[0]
        with self.lock:
            for k in {kind, tool}:
                self.gaps.setdefault(k, collections.deque(maxlen=self.keep)).append(float(gap))
            self.dirty = True
        self.save()

    def ended(self, conv_id, kind, now=None):
        if conv_id is None:
            return
        with self.lock:
            self.pending[conv_id] = (time.time() if now is None else now, kind)
            self.pending.move_to_end(conv_id)
            while len(self.pending) > 1024:
                self.pending.popitem(last=False)

    def started(self, conv_id, now=None):
        if conv_id is None:
            return
        t = time.time() if now is None else now
        with self.lock:
            x = self.pending.get(conv_id)
            if x is None or t - x[0] < MIN_GAP:
                return
            del self.pending[conv_id]
        self.learn(x[1], t - x[0])

    def save(self, force=False):
        if not self.path or not self.dirty:
            return
        with self.lock:
            now = time.time()
            if not self.dirty or (not force and now - self.t_saved < 60):
                return
            d = {"gaps": {k: list(v) for k, v in self.gaps.items()}}
            self.dirty = False
            self.t_saved = now
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                tmp = self.path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(d, f)
                os.replace(tmp, self.path)
            except Exception:
                pass

    def stats(self):
        with self.lock:
            return {k: {"n": len(v), "median_s": round(_median(v), 1)} for k, v in sorted(self.gaps.items()) if v}
