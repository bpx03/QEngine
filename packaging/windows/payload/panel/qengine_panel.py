"""QEngine panel: start it (or bring up the one already running) and open it in the default browser.

  pythonw.exe panel\\qengine_panel.py               the desktop / Start-menu shortcut (no console window)
  python panel/qengine_panel.py --no-browser       headless (tests, start with Windows)
  python panel/qengine_panel.py --quit             ask a running panel to exit (the installer does this)
  options: --port N (first port to try, default from settings, 9290)
"""
import argparse
import json
import os
import sys
import urllib.request
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)        # the embedded Python's ._pth does not add the script folder

from qepanel import app  # noqa: E402
from qepanel.util import load_settings, log_dir  # noqa: E402


def _running_port():
    try:
        with open(app.port_file()) as f:
            port = int(f.read().strip())
        with urllib.request.urlopen("http://127.0.0.1:%d/api/ping" % port, timeout=2) as r:
            if json.loads(r.read()).get("app") == app.APP_ID:
                return port
    except (OSError, ValueError):
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description="QEngine panel")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--quit", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()

    if sys.stdout is None or sys.stderr is None or os.path.basename(sys.executable).lower() == "pythonw.exe":
        # pythonw: no console; everything printed goes to the panel log
        f = open(os.path.join(log_dir(), "panel.log"), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f

    port = _running_port()
    if a.quit:
        if port:
            req = urllib.request.Request("http://127.0.0.1:%d/api/quit" % port, data=b"{}", method="POST",
                                         headers={"X-QEngine-Panel": "1", "Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=5).read()
            except OSError:
                pass
        return 0
    if port:     # already running: just show it
        if not a.no_browser:
            webbrowser.open("http://127.0.0.1:%d/" % port)
        return 0

    first = a.port or int(load_settings().get("panelPort") or 9290)

    def ready(p):
        print("QEngine panel on http://127.0.0.1:%d/" % p, flush=True)
        if not a.no_browser:
            webbrowser.open("http://127.0.0.1:%d/" % p)

    app.serve(first, on_ready=ready)
    return 0


if __name__ == "__main__":
    sys.exit(main())
