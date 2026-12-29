"""Update checks: the engine (GitHub releases of bpx03/QEngine, public API, no token) and downloaded models (a newer
Hugging Face revision). At start and once a day, unless turned off in Settings. Requests carry only a generic
user agent; nothing about this machine is sent.

Release assets this relies on (stable from 2.0 on): QEngine-<version>-win-x64-setup.exe and
QEngine-<version>-win-x64.sha256 (sha256sum format: '<hex>  <file name>' per line), on a release whose tag is
v<version>.

Which releases count: a stable install (VERSION without '-') looks only at the newest stable release
(releases/latest), so it is never offered a preview. A pre-release install (e.g. 2.0-preview.1) looks at the recent
releases, previews included, and is offered the highest version above its own that carries the two assets (a later
preview, or the stable release it leads to).
"""
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request

from . import downloads
from .util import IS_WIN, data_dir, is_prerelease, read_json, version, version_tuple, write_json

REPO = "bpx03/QEngine"
_lock = threading.Lock()
_dl = {"state": "", "error": "", "doneBytes": 0, "totalBytes": 0, "file": ""}


def _api_base():
    return os.environ.get("QE_PANEL_GITHUB_API", "https://api.github.com").rstrip("/")


def _state_path():
    return os.path.join(data_dir(), "updates.json")


def state():
    st = read_json(_state_path(), {}) or {}
    st["installer"] = dict(_dl)
    st["current"] = version()
    return st


def _get_json(url):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "qengine-panel/%s" % version()})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def asset_names(ver):
    return "QEngine-%s-win-x64-setup.exe" % ver, "QEngine-%s-win-x64.sha256" % ver


def _has_assets(rel):
    ver = (rel.get("tag_name") or "").lstrip("vV")
    names = {a.get("name") for a in rel.get("assets", [])}
    return all(n in names for n in asset_names(ver))


def _pick_release():
    """The release to compare against: releases/latest for a stable install; for a pre-release install the highest
    non-draft release (previews included) that has the Windows assets, else the highest one at all."""
    if not is_prerelease(version()):
        return _get_json("%s/repos/%s/releases/latest" % (_api_base(), REPO))
    rels = [r for r in _get_json("%s/repos/%s/releases?per_page=30" % (_api_base(), REPO)) or []
            if isinstance(r, dict) and not r.get("draft") and r.get("tag_name")]
    if not rels:
        return {}
    key = lambda r: version_tuple(r["tag_name"])     # noqa: E731
    with_assets = [r for r in rels if _has_assets(r)]
    return max(with_assets or rels, key=key)


def check_engine():
    rel = _pick_release()
    tag = rel.get("tag_name") or ""
    ver = tag.lstrip("vV")
    setup_name, sha_name = asset_names(ver)
    assets = {a.get("name"): a for a in rel.get("assets", [])}
    res = {"latest": ver, "current": version(), "newer": False, "notes": "", "url": rel.get("html_url"),
           "setup": None, "sha256": None, "sizeMB": None, "prerelease": bool(rel.get("prerelease"))}
    if ver and version_tuple(ver) > version_tuple(version()) and setup_name in assets and sha_name in assets:
        res["newer"] = True
        res["setup"] = assets[setup_name].get("browser_download_url")
        res["sha256"] = assets[sha_name].get("browser_download_url")
        res["sizeMB"] = round((assets[setup_name].get("size") or 0) / 1e6)
        body = rel.get("body") or ""
        res["notes"] = body[:1500] + ("..." if len(body) > 1500 else "")
    return res


def check_models(catalog):
    res = {}
    states = downloads.load_states()
    for m in catalog["models"]:
        st = states.get(m["id"])
        if not st or st.get("state") != "done":
            continue
        try:
            rev, size = downloads.check_update(m["id"], m.get("revision"), m)
        except Exception as e:     # one unreachable repo must not stop the others
            res[m["id"]] = {"error": str(e)}
            continue
        if rev:
            res[m["id"]] = {"revision": rev, "sizeGB": round(size / 1e9, 2)}
    return res


def check_all(catalog, force=False):
    """Run the checks if due (or forced); returns the saved state."""
    with _lock:
        st = read_json(_state_path(), {}) or {}
        if not force and time.time() - st.get("checkedAt", 0) < 24 * 3600:
            return state()
        out = {"checkedAt": time.time(), "checked": time.strftime("%Y-%m-%d %H:%M")}
        try:
            out["engine"] = check_engine()
        except Exception as e:
            out["engine"] = {"error": "Could not reach GitHub (%s)." % e}
        try:
            out["models"] = check_models(catalog)
        except Exception as e:
            out["models"] = {}
            out["modelsError"] = str(e)
        write_json(_state_path(), out)
        return state()


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "qengine-panel/%s" % version()})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
        _dl["totalBytes"] = int(r.headers.get("Content-Length") or 0)
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            _dl["doneBytes"] += len(b)
    os.replace(dest + ".part", dest)


def _install_worker(info, quit_cb):
    try:
        d = os.path.join(data_dir(), "updates")
        os.makedirs(d, exist_ok=True)
        setup_name, sha_name = asset_names(info["latest"])
        _dl.update(state="downloading", error="", doneBytes=0, totalBytes=0, file=setup_name)
        sha_path = os.path.join(d, sha_name)
        _download(info["sha256"], sha_path)
        want = None
        with open(sha_path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
                if m and m.group(2) == setup_name:
                    want = m.group(1).lower()
        if not want:
            raise IOError("the checksum file has no line for %s" % setup_name)
        exe = os.path.join(d, setup_name)
        _dl.update(doneBytes=0)
        _download(info["setup"], exe)
        _dl["state"] = "verifying"
        h = hashlib.sha256()
        with open(exe, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        if h.hexdigest() != want:
            os.remove(exe)
            raise IOError("the downloaded installer does not match its SHA-256 (removed). Try again later.")
        _dl["state"] = "verified"
        if IS_WIN and not os.environ.get("QE_PANEL_NO_RUN_INSTALLER"):
            # the installer stops the server, replaces the program files (settings and models stay) and offers to
            # open the panel again; this panel must exit so its files can be replaced
            subprocess.Popen([exe], close_fds=True, creationflags=0x00000008 | 0x00000200)  # DETACHED, NEW_GROUP
            _dl["state"] = "installer started"
            threading.Timer(1.5, quit_cb).start()
    except Exception as e:
        _dl.update(state="error", error=str(e))


def install(info, quit_cb):
    if _dl["state"] in ("downloading", "verifying"):
        return {"ok": False, "error": "The update is already downloading."}
    if not info or not info.get("newer"):
        return {"ok": False, "error": "No newer version to install."}
    threading.Thread(target=_install_worker, args=(info, quit_cb), daemon=True).start()
    return {"ok": True}


def scheduler(get_settings, get_catalog, stop_event):
    """Background loop: check at start and then once a day while the panel runs."""
    first = True
    while not stop_event.is_set():
        try:
            if get_settings().get("updateChecks", True):
                check_all(get_catalog(), force=first)
                first = False
        except Exception:
            pass
        stop_event.wait(3600)
