"""Browser check of the web dashboard's throughput chart (server/dashboard.html, headless Chromium, Playwright for Python) against a
stand-in monitor with invented numbers: the values of the second under the pointer, a second without data, a hidden series, a finger,
a narrow screen.

Usage: python3 dashboard_check.py [--page dashboard.html] [--out DIR]     (run it with an interpreter that has playwright)
"""
import argparse
import http.server
import json
import os
import sys
import threading
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_panel import check, results  # noqa: E402

GAP = 40            # every 40th second has no entry
PAD_L, PAD_R = 44, 30


def entry(t):
    return {"t": t, "dec": 1000 + t % 100, "pre": 5000 + t % 100, "active": t % 7, "power": 300 + t % 50}


def state():
    now = int(time.time())
    total = {"uptime_s": 5, "requests": 1, "errors": 0, "gen_tokens": 1, "prompt_tokens": 1, "cached_tokens": 0, "prefill_tokens": 1,
             "prefill_s": 1, "decode_s": 1, "images": 0, "image_tokens": 0, "energy_j": 1}
    return {"version": "0", "build": "x", "name": "<b>model</b>", "runs": 1, "rate": {}, "session": total, "global": total, "engine": {}, "jobs": [],
            "recent": [], "records": {}, "gpus": [], "history": [entry(t) for t in range(now - 300, now) if t % GAP]}


class Monitor(http.server.BaseHTTPRequestHandler):
    page = b""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        if self.path != "/api/stream":
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            return self.wfile.write(self.page)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            while True:
                self.wfile.write(b"data: " + json.dumps(state()).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.5)
        except OSError:
            pass


TIP = """() => { const t = document.querySelector('#tip'), p = document.querySelector('#chart').getBoundingClientRect(), r = t.getBoundingClientRect();
  return t.hidden ? null : {rows: [...t.children].map((d) => [d.childNodes[d.childNodes.length - 2].textContent, d.lastChild.textContent]),
    inside: r.left >= p.left && r.right <= p.right && r.top >= p.top && r.bottom <= p.bottom}; }"""


def values(tip):
    return [v for _, v in tip["rows"][1:]] if tip else None


def at(page, ago):
    """the point of the chart `ago` seconds back"""
    b = page.locator("#chart").bounding_box()
    return b["x"] + PAD_L + (b["width"] - PAD_L - PAD_R) * (300 - ago) / 300, b["y"] + 100


def wanted(ago):
    e = entry(int(time.time()) - ago)
    return ["{:,}".format(e[k]) for k in ("dec", "pre", "active", "power")] if e["t"] % GAP else ["–"] * 4


def look(page, ago, act):
    """The popup at a place and what it must say, read within one second"""
    for _ in range(5):
        x, y = at(page, ago)
        act(x, y)
        want, tip = wanted(ago), page.evaluate(TIP)
        if want == wanted(ago):
            return want, tip
    return want, tip


def run(browser, url, out, name, **ctx):
    c = browser.new_context(**ctx)
    page = c.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.locator("#status:text('live')").wait_for(timeout=10000)
    page.locator("#chart").scroll_into_view_if_needed()
    check(page.evaluate(TIP) is None, name + ": no popup before the pointer is there")
    touch = ctx.get("has_touch")
    act = page.touchscreen.tap if touch else page.mouse.move
    good = []
    for ago in (5, 60, 149, 151, 230, 299):
        want, tip = look(page, ago, act)
        good.append(tip is not None and values(tip) == want and tip["inside"])
    check(all(good), "%s: the values of six seconds, the popup inside the chart (%d of 6)" % (name, sum(good)))
    now = int(time.time())
    want, tip = look(page, next(a for a in range(20, 20 + GAP) if (now - a) % GAP == 0), act)
    gap = [look(page, a, act) for a in range(20, 20 + GAP + 1)] if values(tip) != ["–"] * 4 else [(["–"] * 4, tip)]
    check(any(values(t) == ["–"] * 4 for _, t in gap), name + ": a second without data has dashes, not 0")
    _, tip = look(page, 100, act)
    first = values(tip)
    page.wait_for_timeout(2300)
    check(page.evaluate(TIP) is not None and values(page.evaluate(TIP)) != first, name + ": the values go on below a pointer that rests")
    if out:
        page.screenshot(path=os.path.join(out, "dashboard-%s.png" % name))
    if touch:
        page.touchscreen.tap(20, 20)
    else:
        page.mouse.move(5, 5)
    check(page.evaluate(TIP) is None, name + ": gone outside the chart")
    page.click('.tog[data-series="pre"]')
    _, tip = look(page, 50, act)
    check(tip and [k for k, _ in tip["rows"][1:]] == ["decode tok/s", "agents", "GPU power (W)"], name + ": a hidden series has no row")
    check(page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name + ": the page is not wider than the screen")
    check(not errors, "%s: no script error %s" % (name, errors[:2]))
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default=os.path.join(HERE, "..", "..", "..", "server", "dashboard.html"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    Monitor.page = open(a.page, "rb").read()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Monitor)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/" % srv.server_address[1]
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        run(b, url, a.out, "mouse", viewport={"width": 1280, "height": 860})
        run(b, url, a.out, "finger", viewport={"width": 390, "height": 780}, has_touch=True, is_mobile=True)
        b.close()
    srv.shutdown()
    n = sum(1 for r, _ in results if r)
    print("%d of %d passed" % (n, len(results)))
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
