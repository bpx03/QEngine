"""The QEngine panel: a small local web app (127.0.0.1 only) served by the bundled Python, opened in the default
browser. Static pages in ../static, a JSON API under /api, and /v1/* passed through to llama-swap for the chat page.

Every POST must carry the header X-QEngine-Panel: 1 (a browser sends it only from the panel's own page), and the Host
header must name 127.0.0.1 / localhost: other web sites cannot drive the panel.
"""
import http.client
import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import catalog as cat
from . import control, downloads, hw, updates
from .util import (IS_WIN, STATIC_DIR, data_dir, load_settings, panel_command, save_settings, set_start_with_windows,
                   slots_value, swap_base, swap_port, version)

APP_ID = "qengine-panel"
_catalog = {"c": None}
_stop = threading.Event()
_server = {"s": None}


def get_catalog():
    if _catalog["c"] is None:
        _catalog["c"] = cat.load_catalog()
    return _catalog["c"]


def model_by_id(mid):
    for m in get_catalog()["models"]:
        if m["id"] == mid:
            return m
    return None


def _states(settings):
    """Download records plus models found on disk without a record (downloaded by hand: config.json present)."""
    st = downloads.load_states()
    mdir = settings.get("modelsDir") or ""
    for m in get_catalog()["models"]:
        if m["id"] in st:
            continue
        # every name the model's folder may have: the panel's own (downloads go there), the aliases of models.json (the
        # docs' --local-dir names) and the Hugging Face repo name (a plain `hf download` / git clone)
        names = folder_names(m)
        paths = [os.path.join(mdir, n) for n in names]
        if m.get("launcherKey") and settings.get("models", {}).get(m["launcherKey"]):
            p = settings["models"][m["launcherKey"]]
            if os.path.normcase(os.path.basename(os.path.normpath(p))) in {os.path.normcase(n) for n in names}:
                paths.insert(0, p)
        for p in paths:
            if looks_like_model(p):
                st[m["id"]] = {"state": "present", "folder": p}
                break
    return st


def folder_names(m):
    """The model's folder name first, then its aliases and the repo's own name (no duplicates)."""
    out = []
    for n in [m["folder"]] + list(m.get("aliases") or []) + [(m.get("hfRepo") or "").rsplit("/", 1)[-1]]:
        if n and n not in out:
            out.append(n)
    return out


def looks_like_model(p):
    """A finished model folder by its files, not its name: config.json (Mistral's own layout: params.json and
    tekken.json) plus the weights (a safetensors index or a .safetensors file), or GGUF weights. Half-downloaded folders
    (only .part files) do not count."""
    if not os.path.isdir(p):
        return False
    try:
        names = os.listdir(p)
    except OSError:
        return False
    if any(n.endswith(".gguf") for n in names):
        return True
    idx = "consolidated.safetensors.index.json"             # Mistral's shards: an interrupted `hf download` has the index and not all of them
    if idx in names:
        try:
            with open(os.path.join(p, idx), encoding="utf-8") as f:
                shards = set((json.load(f).get("weight_map") or {}).values())
        except (OSError, ValueError, AttributeError):
            return False
        if not shards <= set(names):
            return False
    described = "config.json" in names or ("params.json" in names and "tekken.json" in names)
    return described and any(n.endswith(".safetensors.index.json") or n.endswith(".safetensors") for n in names)


def _ready(st):
    return st.get("state") in ("done", "present")


def _auto_use(settings, states):
    """A launcher slot (MODEL_Q4 / ...) points at a ready variant: if it points at nothing usable, take the first ready
    one, so the launcher finds a model downloaded into another folder or under another variant's name."""
    changed = False
    mdir = settings.get("modelsDir") or ""
    for key in {m.get("launcherKey") for m in get_catalog()["models"] if m.get("launcherKey")}:
        variants = [m for m in get_catalog()["models"] if m.get("launcherKey") == key]
        cur = settings.get("models", {}).get(key) or os.path.join(mdir, variants[0]["folder"])
        if looks_like_model(cur):
            continue
        for m in variants:
            st = states.get(m["id"], {})
            if _ready(st):
                settings.setdefault("models", {})[key] = st.get("folder") or os.path.join(mdir, m["folder"])
                changed = True
                break
    if changed:
        save_settings(settings)


def api_models():
    s = load_settings()
    states = _states(s)
    _auto_use(s, states)
    facts = hw.probe()
    models, plan = cat.evaluate(facts, s, get_catalog(), states)
    upd = updates.state().get("models", {}) if s.get("updateChecks", True) else {}
    for e in models:
        e["ready"] = _ready(e["download"])
        if e["id"] in upd and "revision" in upd[e["id"]]:
            e["update"] = upd[e["id"]]
    return {"models": models, "modelsDir": s.get("modelsDir"), "freeGB": hw.free_gb_at(s.get("modelsDir") or "."),
            "busy": downloads.busy()}


def api_system(force=False):
    s = load_settings()
    facts = hw.probe(force=force)
    checks, plan = cat.checks(facts, s, get_catalog())
    return {"os": facts["os"], "stub": facts.get("stub", False), "checks": checks,
            "cards": [{k: g[k] for k in ("id", "name", "vramGB", "display", "cc", "supported", "why")} for g in plan["all"]],
            "adapters": facts.get("adapters", []), "ramGB": facts.get("ramGB"), "drives": facts.get("drives", []),
            "driver": facts["nvidia"].get("driver"), "cuda": facts["nvidia"].get("cuda")}


# The reasoning_effort values the QEngine server honours per chat template (server/think_budget.py: QWEN4_RULES,
# QWEN_RULES; app.template_kwargs: `none` = thinking off for every model). Only the distinct levels are listed (the
# server's aliases, e.g. Qwen4 medium = high, Qwen3.8 high = xhigh, minimal = low, render the same prompt).
# default: the level a request without reasoning_effort gets (the template's own default; the launcher config sets
# no --reasoning-effort).
EFFORTS = {
    "MODEL_Q4": {"levels": ["none", "low", "high", "xhigh"], "default": "high"},      # Qwen4-35B-A3B
    "MODEL_27": {"levels": ["none", "low", "medium", "xhigh"], "default": "xhigh"},   # Qwen3.8-27B
    "MODEL_FN": {"levels": ["none", "low", "medium", "xhigh"], "default": "xhigh"},   # Qwen3.8-Flash-Next
    "MODEL_M5": {"levels": ["low", "high", "max"], "default": "high"},                # Mistral 5 Nano (no "off": it is low)
    "MODEL_GL": {"levels": ["low", "medium", "high", "xhigh"], "default": "xhigh"},   # Muse Glimmer 1.5 (no "off": it is low)
}


def chat_models():
    """Profiles of ready models that fit this machine, as {id, label, name, efforts}."""
    s = load_settings()
    states = _states(s)
    facts = hw.probe()
    models, _ = cat.evaluate(facts, s, get_catalog(), states)
    listed = control.status(s)["models"]
    # [#134] the launcher serves config.user.yaml as it is when it exists, so a profile it defines (even under a
    # built-in id) runs what that file says, not the model picked on the Models page: label those from the file below
    prof = user_profiles(user_config()) if listed and os.path.isfile(user_config()) else {}
    out = []
    for e in models:
        if not (e["runnable"] and e["active"] and _ready(e["download"])):
            continue
        for su in [e["setup"]] + e["otherSetups"]:
            if not su.get("profile") or any(o["id"] == su["profile"] for o in out):
                continue
            if listed and su["profile"] not in listed:
                continue          # the generated config has no such profile on this machine
            if su["profile"] in prof:
                continue          # defined in config.user.yaml: described from that file
            short = "%s (%s)" % (e["name"], e["variant"].split(" (")[0])
            out.append({"id": su["profile"], "label": "%s - %s" % (short, su["label"]), "name": short,
                        "speed": su.get("speedText"), "efforts": EFFORTS.get(e.get("launcherKey") or "")})
    if listed and os.path.isfile(user_config()):
        # the user's own llama-swap config (the launcher runs it instead of the generated one): its other profiles as
        # llama-swap lists them, by their ids, described from the config itself ([#129]: llama-swap's name /
        # description, else the comment line under the profile's key, else the model the profile serves) and with the
        # thinking control when the profile runs a QEngine model whose levels the panel knows
        for mid in listed:
            if any(o["id"] == mid for o in out):
                continue
            up = prof.get(mid, {})
            key, model = custom_model(up)
            desc = up.get("description") or up.get("name") or up.get("comment") or \
                ("%s (%s)" % (model["name"], model["variant"].split(" (")[0]) if model else ENGINE_NAMES.get(key, ""))
            out.append({"id": mid, "label": "%s - %s (config.user.yaml)" % (mid, desc) if desc and desc != mid
                        else "%s (config.user.yaml)" % mid, "name": desc or mid, "speed": None,
                        "efforts": EFFORTS.get(key or ""), "custom": True, "aliases": up.get("aliases") or {}})
    return out


# QE_LIB file name (without lib / extension) -> the launcher model slot it serves (launcher/config.template.yaml)
# (qmistral5_2 and _4: libraries of 2.7.2 and older, still named in profiles that a user wrote; the server takes qmistral5 for them)
ENGINE_LIBS = {"qflash_q35": "MODEL_Q4", "qflash": "MODEL_FN", "qengine": "MODEL_27", "qmistral5": "MODEL_M5", "qmistral5_2": "MODEL_M5", "qmistral5_4": "MODEL_M5", "qglimmer": "MODEL_GL"}
ENGINE_NAMES = {"MODEL_Q4": "Qwen4-35B-A3B", "MODEL_FN": "Qwen3.8-Flash-Next", "MODEL_27": "Qwen3.8-27B", "MODEL_M5": "Mistral 5 Nano", "MODEL_GL": "Muse Glimmer 1.5 30B"}


def _yaml_scalar(v):
    """A one-line YAML value without its comment and quotes (enough for the fields read here)."""
    v = v.strip()
    if v[:1] in ("'", '"'):
        q = v[0]
        end = v.find(q, 1)
        return v[1:end] if end > 0 else v[1:]
    return re.sub(r"\s+#.*$", "", v).strip()


def user_profiles(path):
    """[#129] What config.user.yaml says about each profile, read line by line (no YAML library in the bundled Python):
    {id: {name, description, comment, model (--model path), lib (QE_LIB), aliases ({low, xhigh, off} from
    QE_EFFORT_BY_MODEL when all three are there)}}. Unreadable files and unusual layouts give fewer fields, never an
    error."""
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return {}
    out, cur, key_indent, in_models, models_indent = {}, None, None, False, None
    for ln in lines:
        if not ln.strip():
            continue
        ind = len(ln) - len(ln.lstrip(" "))
        s = ln.strip()
        if ind == 0 and not s.startswith("#"):
            in_models = re.match(r"^models\s*:\s*(#.*)?$", s) is not None
            cur, key_indent = None, None
            continue
        if not in_models:
            continue
        if s.startswith("#"):
            # the first comment line right under a profile key describes it (the generated config's own layout)
            if cur is not None and not cur["_fields"] and "comment" not in cur and ind > key_indent:
                cur["comment"] = s.lstrip("#").strip()
            continue
        if models_indent is None:
            models_indent = ind
        if ind == models_indent:
            m = re.match(r"""^("([^"]+)"|'([^']+)'|([^\s:#][^:#]*?))\s*:\s*(#.*)?$""", s)
            cur = None
            if m:
                pid = m.group(2) or m.group(3) or m.group(4)
                cur = out.setdefault(pid, {"_fields": 0})
                key_indent = ind
            continue
        if cur is None:
            continue
        cur["_fields"] += 1
        m = re.match(r"^(name|description)\s*:\s*(.+)$", s)
        if m and m.group(1) not in cur:
            v = _yaml_scalar(m.group(2))
            if v and v not in ("|", ">", "|-", ">-"):
                cur[m.group(1)] = v
        m = re.search(r"""--model(?:\s+|=)("([^"]+)"|'([^']+)'|(\S+))""", s)
        if m and "model" not in cur:
            cur["model"] = m.group(2) or m.group(3) or m.group(4)
        m = re.search(r"QE_LIB\s*[=:]\s*(.+)$", s)
        if m:       # (paths with spaces: C:/Program Files/...; "- QE_LIB=..." items are quoted as a whole)
            v = m.group(1).strip()
            v = v[:-1] if v[-1:] in ("'", '"') else re.sub(r"\s+#.*$", "", v)
            cur["lib"] = v.lstrip("'\"").strip()
        m = re.search(r"""QE_EFFORT_BY_MODEL\s*[=:]\s*["']?([^"'\s]+)""", s)
        if m:
            al = {}
            for part in m.group(1).split(","):
                k, _, v = part.partition("=")
                if k and v in ("low", "xhigh", "none"):
                    al["off" if v == "none" else v] = k.strip()
            if set(al) == {"low", "xhigh", "off"}:
                cur["aliases"] = al
    for v in out.values():
        v.pop("_fields", None)
    return out


def custom_model(prof):
    """(launcher model slot, catalog model or None) a config.user.yaml profile serves: the catalog model whose folder
    names match the --model path's last folder, else only the slot from the QE_LIB file name; (None, None) when the
    profile does not run a QEngine model the panel knows (e.g. another server)."""
    path = (prof.get("model") or "").rstrip("/\\")
    base = os.path.normcase(re.split(r"[\\/]", path)[-1]) if path else ""
    if base:
        for m in get_catalog()["models"]:
            if base in {os.path.normcase(n) for n in folder_names(m)}:
                return m.get("launcherKey"), m
    lib = os.path.basename((prof.get("lib") or "").replace("\\", "/")).lower()
    lib = re.sub(r"\.(dll|so)$", "", lib)
    lib = lib[3:] if lib.startswith("lib") else lib
    return ENGINE_LIBS.get(lib), None


def user_config():
    """launcher/qengine.ps1 $UserConfig: used as it is instead of the generated config.yaml when it exists."""
    return os.path.join(data_dir(), "config.user.yaml")


def effort_aliases(profile):
    m = re.match(r"^(.*)-(\d+[km])$", profile)
    if not m:
        return {}
    return {e: "%s-%s-%s" % (m.group(1), e, m.group(2)) for e in ("low", "xhigh", "off")}


def api_connect():
    s = load_settings()
    st = control.status(s)
    names = []
    for c in chat_models():
        aliases = (c.get("aliases") or {}) if c.get("custom") else effort_aliases(c["id"])
        names.append({"id": c["id"], "label": c["label"], "aliases": aliases,
                      "efforts": c["efforts"]})
    return {"baseUrl": swap_base(s) + "/v1", "anthropicUrl": swap_base(s), "port": swap_port(s), "up": st["up"],
            "models": names, "listed": st["models"]}


def api_settings_get():
    s = load_settings()
    return {"modelsDir": s.get("modelsDir"), "port": swap_port(s), "updateChecks": bool(s.get("updateChecks", True)),
            "startWithWindows": bool(s.get("startWithWindows", False)), "gpus": s.get("gpus") or "",
            "allowDisplayCard": bool(s.get("allowDisplayCard", False)), "isWindows": IS_WIN, "dataDir": data_dir(),
            "maxConversations": s.get("maxConversations") or "",
            "version": version(), "drives": hw.probe().get("drives", [])}


def api_settings_post(body):
    s = load_settings()
    errors = []
    if "modelsDir" in body:
        d = str(body["modelsDir"]).strip()
        if not d or not os.path.isabs(d):
            errors.append("The models folder must be a full path, for example D:\\QEngine\\models.")
        elif downloads.busy():
            errors.append("Wait for the downloads to finish (or pause them) before changing the models folder.")
        else:
            try:
                os.makedirs(d, exist_ok=True)
                s["modelsDir"] = d
            except OSError as e:
                errors.append("Cannot use %s: %s" % (d, e.strerror or e))
    if "port" in body:
        try:
            p = int(body["port"])
            if not 1024 <= p <= 65535 or p == int(s.get("panelPort", 9290)):
                raise ValueError
            s["listen"] = "127.0.0.1:%d" % p
        except (TypeError, ValueError):
            errors.append("The port must be a number from 1024 to 65535 (not the panel's own port).")
    if "updateChecks" in body:
        s["updateChecks"] = bool(body["updateChecks"])
    if "gpus" in body:
        g = re.sub(r"\s", "", str(body["gpus"] or ""))
        if g and not re.match(r"^\d+(,\d+)*$", g):
            errors.append("Cards: give card numbers like 0,2 (or leave it empty for the automatic choice).")
        else:
            ids = [g2["id"] for g2 in hw.probe()["nvidia"].get("gpus", [])]
            bad = [x for x in g.split(",") if x and int(x) not in ids]
            if bad:
                errors.append("There is no card %s on this computer." % ", ".join(bad))
            else:
                s["gpus"] = g
    if "allowDisplayCard" in body:
        s["allowDisplayCard"] = bool(body["allowDisplayCard"])
    restart = False
    if "maxConversations" in body:
        v = slots_value(body["maxConversations"])
        if v is None:
            errors.append("Max conversations at once: choose a number from 1 to 32 (or Automatic).")
        elif v != (s.get("maxConversations") or ""):
            s["maxConversations"] = v
            restart = True
    if "startWithWindows" in body:
        on = bool(body["startWithWindows"])
        ok, msg = set_start_with_windows(on, panel_command(no_browser=True))
        if ok:
            s["startWithWindows"] = on
        elif on:
            errors.append(msg)
    save_settings(s)
    out = api_settings_get()
    out["errors"] = errors
    out["ok"] = not errors
    if restart and control.status(s)["up"]:
        control.run("restart", s)
        out["note"] = ("The server restarts now to use the new number of conversations. A chat that is answering "
                       "right now stops; the model loads again with its next message.")
    return out


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "QEnginePanel"
    sys_version = ""

    def log_message(self, fmt, *args):     # quiet; errors go to panel.log via stderr
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def _send(self, code, obj=None, ctype="application/json; charset=utf-8", body=None, headers=None):
        data = body if body is not None else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 50 * 1024 * 1024:
            raise ValueError("request too large")
        raw = self.rfile.read(n) if n else b""
        return raw

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "forbidden host"})
        path = urllib.parse.urlparse(self.path).path
        try:
            if path.startswith("/api/"):
                return self._api_get(path)
            if path == "/v1/models":
                return self._proxy("GET", path, b"")
            if path == "/monitor-dash" or path.startswith("/monitor-dash/"):
                return self._proxy_metrics("GET", path)
            return self._static(path)
        except Exception as e:
            sys.stderr.write("GET %s: %r\n" % (path, e))
            return self._send(500, {"error": str(e)})

    do_HEAD = do_GET

    def _same_origin(self):
        """The request comes from a page of this panel (the Origin a browser sends with every POST)."""
        o = urllib.parse.urlparse(self.headers.get("Origin") or "")
        return o.hostname in ("127.0.0.1", "localhost", "::1") and o.port == self.server.server_address[1]

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/monitor-dash/api/reset" and self._host_ok() and self._same_origin():
            return self._proxy_metrics("POST", path)    # the dashboard's own "reset session" button
        if not self._host_ok() or self.headers.get("X-QEngine-Panel") != "1":
            return self._send(403, {"error": "forbidden"})
        try:
            raw = self._body()
            if path.startswith("/v1/"):
                return self._proxy("POST", path, raw)
            body = json.loads(raw or b"{}")
            return self._api_post(path, body)
        except Exception as e:
            sys.stderr.write("POST %s: %r\n" % (path, e))
            return self._send(500, {"error": str(e)})

    # ---- static files
    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        rel = os.path.normpath(urllib.parse.unquote(path).lstrip("/"))
        if rel.startswith("..") or os.path.isabs(rel):
            return self._send(404, {"error": "not found"})
        f = os.path.join(STATIC_DIR, rel)
        if not os.path.isfile(f):
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(f)[0] or "application/octet-stream"
        if f.endswith(".woff2"):
            ctype = "font/woff2"
        elif f.endswith(".woff"):
            ctype = "font/woff"
        elif f.endswith(".ttf"):
            ctype = "font/ttf"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        if f.endswith(".js"):
            ctype = "text/javascript; charset=utf-8"
        with open(f, "rb") as fh:
            data = fh.read()
        hdr = {}
        if f.endswith(".html"):
            hdr["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                              "connect-src 'self'; frame-ancestors 'none'")
        return self._send(200, ctype=ctype, body=data, headers=hdr)

    # ---- API
    def _api_get(self, path):
        s = load_settings()
        if path == "/api/ping":
            return self._send(200, {"app": APP_ID, "version": version()})
        if path == "/api/system":
            return self._send(200, api_system())
        if path == "/api/models":
            return self._send(200, api_models())
        if path == "/api/server":
            return self._send(200, control.status(s))
        if path == "/api/server/logs":
            return self._send(200, control.logs(s))
        if path == "/api/chat/models":
            return self._send(200, {"models": chat_models(), "server": control.status(s)})
        if path == "/api/connect":
            return self._send(200, api_connect())
        if path == "/api/monitor":
            st = control.stats(s)
            if st is None:
                srv = control.status(s)
                return self._send(200, {"stats": None, "serverUp": srv["up"], "running": srv["running"]})
            return self._send(200, {"stats": st, "serverUp": True})
        if path == "/api/updates":
            st = updates.state()
            st["enabled"] = bool(s.get("updateChecks", True))
            return self._send(200, st)
        if path == "/api/settings":
            return self._send(200, api_settings_get())
        return self._send(404, {"error": "unknown endpoint"})

    def _api_post(self, path, body):
        s = load_settings()
        m = re.match(r"^/api/models/([^/]+)/(download|update|pause|cancel|delete|use)$", path)
        if m:
            model = model_by_id(m.group(1))
            if not model:
                return self._send(404, {"error": "unknown model"})
            act = m.group(2)
            folder = os.path.join(s.get("modelsDir") or "", model["folder"])
            states = _states(s)
            st = states.get(model["id"], {})
            if act in ("download", "update"):
                if act == "download":
                    ev = next(e for e in cat.evaluate(hw.probe(), s, get_catalog(), states)[0] if e["id"] == model["id"])
                    if not ev["runnable"] and not body.get("force"):
                        return self._send(200, {"ok": False, "error": ev["reason"] or "This model cannot run here."})
                try:
                    r = downloads.start(model, st.get("folder") or folder, update=(act == "update"))
                except Exception as e:
                    r = {"ok": False, "error": "Could not read the model's file list from Hugging Face: %s" % e}
                return self._send(200, r)
            if act == "pause":
                return self._send(200, downloads.stop(model["id"]))
            if act == "cancel":
                return self._send(200, downloads.stop(model["id"], discard=True))
            if act == "delete":
                if control.status(s)["running"]:
                    return self._send(200, {"ok": False, "error": "Stop the server first (Server page): a model in use "
                                                                  "cannot be deleted."})
                target = st.get("folder") or folder
                r = downloads.delete(model["id"], target)
                key = model.get("launcherKey")
                if r.get("ok") and key and s.get("models", {}).get(key) == target:
                    s["models"].pop(key, None)
                    save_settings(s)
                return self._send(200, r)
            if act == "use":
                key = model.get("launcherKey")
                if not key or not _ready(st):
                    return self._send(200, {"ok": False, "error": "Download the model first."})
                s.setdefault("models", {})[key] = st.get("folder") or folder
                save_settings(s)
                return self._send(200, {"ok": True, "note": "Restart the server to use it." if control.status(s)["up"] else ""})
        if path == "/api/system/refresh":
            return self._send(200, api_system(force=True))
        if path == "/api/server/start":
            return self._send(200, control.run("start", s))
        if path == "/api/server/stop":
            return self._send(200, control.run("stop", s))
        if path == "/api/server/load":
            return self._send(200, control.load_model(s, str(body.get("model", ""))))
        if path == "/api/server/why":
            return self._send(200, control.why(s, str(body.get("text", ""))[:4000]))
        if path == "/api/updates/check":
            return self._send(200, updates.check_all(get_catalog(), force=True))
        if path == "/api/updates/install":
            info = (updates.state().get("engine") or {})
            return self._send(200, updates.install(info, request_quit))
        if path == "/api/settings":
            return self._send(200, api_settings_post(body))
        if path == "/api/quit":
            self._send(200, {"ok": True})
            request_quit()
            return None
        return self._send(404, {"error": "unknown endpoint"})

    # ---- the model server's monitoring page (server/dashboard.html on --metrics-port), passed through under
    # /monitor-dash/: same origin as the panel, works offline; its relative api/stats, api/stream, api/reset follow
    def _proxy_metrics(self, method, path):
        s = load_settings()
        sub = path[len("/monitor-dash"):] or "/"
        q = urllib.parse.urlparse(self.path).query
        allowed = sub in ("/", "/api/stats", "/api/stream") or (method == "POST" and sub == "/api/reset")
        if not allowed:
            return self._send(404, {"error": "not found"})
        port = int(urllib.parse.urlparse(control.metrics_base(s)).port)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(method, sub + ("?" + q if q and sub == "/" else ""), body=b"" if method == "POST" else None)
            r = conn.getresponse()
        except OSError:
            conn.close()
            return self._send(502, ctype="text/html; charset=utf-8", body=(
                "<!doctype html><meta charset=utf-8><body style='font-family:system-ui;color:#5d6677;text-align:center;"
                "padding-top:15vh'><h2>Server not running</h2><p>The monitor shows numbers once a model is loaded.</p>"
                ).encode())
        try:
            self.send_response(r.status)
            if r.getheader("Content-Type"):
                self.send_header("Content-Type", r.getheader("Content-Type"))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                b = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
                if not b:
                    break
                self.wfile.write(b)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            conn.close()
            self.close_connection = True
        return None

    # ---- /v1 pass-through to llama-swap (streams the answer as it comes)
    def _proxy(self, method, path, raw):
        s = load_settings()
        conn = http.client.HTTPConnection("127.0.0.1", swap_port(s), timeout=900)
        try:
            conn.request(method, path, body=raw or None,
                         headers={"Content-Type": "application/json", "Accept": self.headers.get("Accept", "*/*")})
            r = conn.getresponse()
        except OSError:
            conn.close()
            return self._send(502, {"error": {"message": "The server is not running. Start it on the Server page."}})
        try:
            self.send_response(r.status)
            for k in ("Content-Type",):
                if r.getheader(k):
                    self.send_header(k, r.getheader(k))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                b = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
                if not b:
                    break
                self.wfile.write(b)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass        # the page pressed Stop: closing the upstream connection cancels the generation
        finally:
            conn.close()
            self.close_connection = True
        return None


def request_quit():
    def _q():
        time.sleep(0.3)
        _stop.set()
        if _server["s"]:
            _server["s"].shutdown()
    threading.Thread(target=_q, daemon=True).start()


def port_file():
    return os.path.join(data_dir(), "panel.port")


def serve(port, on_ready=None):
    srv = None
    for p in range(port, port + 10):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    if srv is None:
        raise OSError("no free port from %d to %d" % (port, port + 9))
    srv.daemon_threads = True
    _server["s"] = srv
    real = srv.server_address[1]
    with open(port_file(), "w") as f:
        f.write(str(real))
    threading.Thread(target=updates.scheduler, args=(load_settings, get_catalog, _stop), daemon=True).start()
    if on_ready:
        on_ready(real)
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()
        try:
            os.remove(port_file())
        except OSError:
            pass
    return real
