"""Paths, settings and small helpers of the QEngine panel.

The panel shares %LOCALAPPDATA%\\QEngine\\settings.json with launcher/qengine.ps1: the launcher reads modelsDir, gpus,
allowDisplayCard, listen, metricsPort and models (per-model folder overrides); the panel adds its own keys
(updateChecks, startWithWindows, panelPort) and keeps every key it does not know.
"""
import json
import os
import re
import sys
import threading

IS_WIN = os.name == "nt"
# the user's registry (the installed QEngine's models folder, the start-up entry); QE_PANEL_NO_REGISTRY=1 (the panel tests):
# never read or written, so a test run on a machine with QEngine installed does not change its settings
USE_REG = IS_WIN and os.environ.get("QE_PANEL_NO_REGISTRY") != "1"
PANEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # .../panel
STATIC_DIR = os.path.join(PANEL_DIR, "static")
ROOT = os.environ.get("QE_PANEL_ROOT") or os.path.dirname(PANEL_DIR)        # the install folder

DEFAULT_SWAP_PORT = 9292
DEFAULT_PANEL_PORT = 9290


def data_dir():
    d = os.environ.get("QE_PANEL_DATA")
    if not d:
        if IS_WIN:
            d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "QEngine")
        else:
            d = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "qengine-panel")
    os.makedirs(d, exist_ok=True)
    return d


def log_dir():
    d = os.path.join(data_dir(), "logs")
    os.makedirs(d, exist_ok=True)
    return d


def version():
    for p in (os.path.join(ROOT, "VERSION"), os.path.join(ROOT, "launcher", "package_version.txt")):
        try:
            with open(p, encoding="utf-8") as f:
                v = f.read().strip()
            if v:
                return v
        except OSError:
            pass
    return "0.0.0-dev"


def version_tuple(v):
    """'v1.7.4' / '2.0' / '1.3.5.9' / '2.0-preview.1' -> comparable tuple. A pre-release ranks below its release
    (2.0-preview.1 < 2.0-rc1 < 2.0 by the text order of the labels: 'preview' < 'rc'), and pre-releases of the same
    version compare by their dot-separated parts, numbers as numbers (2.0-preview.1 < 2.0-preview.2 < 2.0-preview.10)."""
    v = str(v).strip().lstrip("vV")
    main, _, pre = v.partition("-")
    nums = []
    for part in main.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 4:
        nums.append(0)
    if not pre:
        return tuple(nums) + ((1,),)
    key = []
    for part in re.split(r"[.\-]", pre.lower()):
        m = re.match(r"^([a-z]*)(\d*)$", part)
        if m:                                      # 'rc1' -> ('rc', 1), '1' -> ('', 1), 'preview' -> ('preview', -1)
            key.append((m.group(1), int(m.group(2)) if m.group(2) else -1))
        else:
            key.append((part, -1))
    return tuple(nums) + ((0,) + tuple(key),)


def is_prerelease(v):
    return "-" in str(v).strip()


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def gb(nbytes):
    return round(nbytes / 1e9, 1)


# ---------------------------------------------------------------- settings
_settings_lock = threading.Lock()


def settings_path():
    return os.path.join(data_dir(), "settings.json")


def _registry_models_dir():
    """The models folder the installer asked for (HKCU\\Software\\QEngine ModelsDir), or ''."""
    if not USE_REG:
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\QEngine") as k:
            return str(winreg.QueryValueEx(k, "ModelsDir")[0] or "")
    except OSError:
        return ""


def _registry(name):
    if not USE_REG:
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\QEngine") as k:
            return str(winreg.QueryValueEx(k, name)[0] or "")
    except OSError:
        return ""


def _write_registry(name, value):
    if not USE_REG:
        return
    try:
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\QEngine") as k:
            winreg.SetValueEx(k, name, 0, winreg.REG_SZ, str(value))
    except OSError:
        pass


def _write_registry_models_dir(path):
    _write_registry("ModelsDir", path)


def slots_value(v):
    """maxConversations as saved: '' (automatic) or an int 1..32; None for anything else."""
    if v in ("", None, "auto"):
        return ""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 32 else None


def default_models_dir(drives=None):
    """The fixed drive with the most free space: <drive>\\QEngine\\models, or the user folder on the system drive."""
    if not IS_WIN:
        return os.path.join(os.path.expanduser("~"), "QEngine-models")
    from . import hw
    drives = drives if drives is not None else hw.fixed_drives()
    sysdrive = (os.environ.get("SystemDrive") or "C:").upper().rstrip("\\") + "\\"
    best = max(drives, key=lambda d: d.get("freeGB", 0), default=None)
    if not best or best["path"].upper() == sysdrive:
        return os.path.join(os.path.expanduser("~"), "QEngine", "models")
    return os.path.join(best["path"], "QEngine", "models")


def load_settings():
    with _settings_lock:
        s = read_json(settings_path(), {}) or {}
        changed = False
        if not s.get("modelsDir"):
            s["modelsDir"] = _registry_models_dir() or default_models_dir()
            changed = True
        s.setdefault("listen", "127.0.0.1:%d" % DEFAULT_SWAP_PORT)
        s.setdefault("models", {})
        if not isinstance(s.get("models"), dict):
            s["models"] = {}
        s.setdefault("updateChecks", True)
        s.setdefault("startWithWindows", False)
        s.setdefault("panelPort", DEFAULT_PANEL_PORT)
        s.setdefault("maxConversations", "")
        # choices made in the installer (models folder, max conversations): applied once per install
        stamp = _registry("InstallStamp")
        if stamp and stamp != s.get("installStamp"):
            if _registry("ModelsDir"):
                s["modelsDir"] = _registry("ModelsDir")
            mc = slots_value(_registry("MaxConversations"))
            if mc is not None:
                s["maxConversations"] = mc
            s["installStamp"] = stamp
            changed = True
        if changed:
            write_json(settings_path(), s)
        return s


def save_settings(s):
    with _settings_lock:
        write_json(settings_path(), s)
    if s.get("modelsDir"):
        _write_registry_models_dir(s["modelsDir"])
    _write_registry("MaxConversations", s.get("maxConversations") or "auto")


def swap_port(s):
    try:
        return int(str(s.get("listen", "")).rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return DEFAULT_SWAP_PORT


def swap_base(s):
    return "http://127.0.0.1:%d" % swap_port(s)


def set_start_with_windows(on, command):
    """HKCU Run entry 'QEngine panel' (no admin). Returns (ok, message)."""
    if not USE_REG:
        return False, "Starting with the system is only available on Windows."
    try:
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as k:
            if on:
                winreg.SetValueEx(k, "QEngine panel", 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(k, "QEngine panel")
                except FileNotFoundError:
                    pass
        return True, ""
    except OSError as e:
        return False, "Could not change the Windows start-up entry: %s" % e


def panel_command(no_browser=False):
    """The command line that starts this panel without a console window (pythonw next to python)."""
    exe = sys.executable
    if IS_WIN:
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.exists(w):
            exe = w
    script = os.path.join(PANEL_DIR, "qengine_panel.py")
    cmd = '"%s" "%s"' % (exe, script)
    return cmd + (" --no-browser" if no_browser else "")
