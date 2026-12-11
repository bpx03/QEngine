"""Browser check of the QEngine panel pages (Chromium + Firefox, headless, Playwright for Python) with screenshots.

Sets up a demo machine (stubbed 3 x RTX 3090 probe, Qwen4 A-KF present on disk, a stand-in model server behind a real
llama-swap as the qe-q4-2c-768k profile, a stand-in GitHub API with a newer release), then walks every page: checks
the content, sends a chat message (streamed markdown + code block + copy button), presses Stop on a long answer,
starts / stops the server, and saves PNGs.

Usage: python3 browser_check.py --python PY --llama-swap PATH --out DIR [--browsers chromium,firefox]
  (run it with an interpreter that has playwright; --python runs the panel and needs huggingface_hub)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_panel as tp  # noqa: E402

results = tp.results
STATE = {"dir": ""}     # the stand-in model server's state folder (last_request.json)


def setup(py, work, llama_swap):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "root"))
    open(os.path.join(work, "root", "VERSION"), "w").write("1.7.4\n")
    models = os.path.join(work, "models")
    q4 = os.path.join(models, "Qwen4-35B-A3B-KF4-DenseINT8-QEngine")
    os.makedirs(q4)
    open(os.path.join(q4, "config.json"), "w").write("{}")
    open(os.path.join(q4, "model.safetensors"), "w").write("")  # (a folder counts as a model by its files)
    swap_port = tp.free_port()
    gh_port = tp.free_port()
    metrics_port = tp.free_port()
    gh = os.path.join(work, "gh")
    os.makedirs(gh)
    blob = b"stand-in installer"
    name = "QEngine-2.0.0-win-x64-setup.exe"
    open(os.path.join(gh, name), "wb").write(blob)
    open(os.path.join(gh, "QEngine-2.0.0-win-x64.sha256"), "w").write("%s  %s\n" % (hashlib.sha256(blob).hexdigest(), name))
    base = "http://127.0.0.1:%d" % gh_port
    json.dump({"tag_name": "v2.0.0", "html_url": base, "body": "## QEngine 2.0\n\n- Windows panel with chat and one-click "
               "model downloads\n- **Faster** prefill on 2 cards",
               "assets": [{"name": a, "size": 262000000, "browser_download_url": base + "/files/" + a}
                          for a in (name, "QEngine-2.0.0-win-x64.sha256")]}, open(os.path.join(gh, "latest.json"), "w"))
    state = STATE["dir"] = os.path.join(work, "stub-state")
    os.makedirs(state)
    cfg = os.path.join(work, "swap.yaml")
    stub = os.path.join(HERE, "stub_openai.py")
    with open(cfg, "w") as f:
        f.write("healthCheckTimeout: 60\nmodels:\n")
        for prof in ("qe-q4-2c-768k", "qe-q4-262k"):
            f.write("  %s:\n    cmd: %s %s --port ${PORT} --served-name %s --delay 0.04 --state-dir %s --metrics-port %d\n"
                    "    checkEndpoint: /health\n" % (prof, sys.executable, stub, prof, state, metrics_port))
    ghp = subprocess.Popen([sys.executable, stub, "--port", str(gh_port), "--github", gh])
    env = {"QE_PANEL_GITHUB_API": base, "QE_PANEL_NO_RUN_INSTALLER": "1",
           "QE_PANEL_START_CMD": "%s -config %s -listen 127.0.0.1:%d" % (llama_swap, cfg, swap_port)}
    p = tp.Panel(py, work, "browser", probe="win_3x3090", env=env)
    ok = p.start({"modelsDir": models, "listen": "127.0.0.1:%d" % swap_port, "metricsPort": metrics_port})
    return p, ghp, ok


def wait_restarted(port, timeout=60):
    """After a settings change: the panel's last server action is a successful start that ended after now - 30 s."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = tp.req(port, "/api/server")[1]
        last = s.get("last", {})
        if not s.get("busy") and s.get("up") and last.get("action") == "start" and last.get("ok") and last.get("at", 0) > t0 - 30:
            return True
        time.sleep(0.5)
    return False


def run_browser(bt, name, port, out):
    print("== %s" % name)
    browser = bt.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 860}, bypass_csp=True)   # wait_for_function evaluates strings
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("dialog", lambda d: d.accept())
    url = "http://127.0.0.1:%d/" % port

    def shot(n):
        for i in range(3):           # headless Chromium without a GPU now and then refuses one capture
            try:
                page.wait_for_timeout(300)
                return page.screenshot(path=os.path.join(out, "%s-%s.png" % (name, n)))
            except Exception:
                if i == 2:
                    raise
    try:
        page.goto(url)
        page.wait_for_function("location.hash.length > 1", timeout=10000)
        tp.check(page.evaluate("location.hash") == "#chat", "%s: first page with a model on disk is Chat" % name)

        page.goto(url + "#computer")
        page.wait_for_selector(".check .title", timeout=10000)
        txt = page.inner_text("#view")
        tp.check("3 supported NVIDIA cards" in txt and "NVIDIA driver is new enough" in txt, "%s: This computer lists the checks" % name)
        shot("computer")

        page.goto(url + "#models")
        page.wait_for_selector(".model", timeout=10000)
        page.wait_for_selector("#update-banner:not(.hidden)", timeout=15000)
        txt = page.inner_text("#view")
        tp.check("recommended for this computer" in txt.lower() and "Not in the Windows package yet" in txt and "Downloaded" in txt,
                 "%s: Models page: recommendation, downloaded model, greyed-out reasons" % name)
        tp.check(page.locator(".model.off").count() >= 4, "%s: greyed-out models shown (%d)" % (name, page.locator(".model.off").count()))
        btxt = page.inner_text("#update-banner")
        tp.check("QEngine 2.0.0 is available" in btxt, "%s: update banner with version" % name)
        shot("models")
        page.click("#upd-notes")
        tp.check("Faster" in page.inner_text("#upd-notes-box"), "%s: update notes rendered" % name)

        page.goto(url + "#server")
        page.wait_for_selector("#st-text")
        page.wait_for_function("document.querySelector('#st-text').textContent.startsWith('Stopped')", timeout=10000)
        page.click("#st-start")
        page.wait_for_function("document.querySelector('#st-text').textContent.startsWith('Running')", timeout=40000)
        tp.check(True, "%s: Server: Start -> Running" % name)
        page.click("#st-logs")
        page.wait_for_selector("#logs:not(.hidden)")
        tp.check("Log folder" in page.inner_text("#logs"), "%s: Show logs" % name)
        page.click("#st-logs")
        shot("server")
        tp.req(port, "/api/server/stop", body={})       # the chat starts the server and loads the model itself
        page.wait_for_function("document.querySelector('#st-text').textContent.startsWith('Stopped')", timeout=30000)

        page.goto(url + "#chat")
        page.wait_for_selector("#c-model option", state="attached")
        opts = page.eval_on_selector_all("#c-model option", "os => os.map(o => o.value)")
        tp.check(opts and opts[0] == "qe-q4-2c-768k", "%s: chat model menu (%s)" % (name, opts))
        eff = page.eval_on_selector_all("#c-effort option", "os => os.map(o => o.value)")
        tp.check(eff == ["none", "low", "high", "xhigh"] and page.input_value("#c-effort") == "high",
                 "%s: thinking levels = the server's reasoning_effort values for Qwen4, default high (%s)" % (name, eff))
        page.fill("#c-input", "Show me a small Python example")
        page.press("#c-input", "Enter")
        page.wait_for_selector("text=Loading Qwen4-35B-A3B (A-KF)", timeout=30000)
        tp.check(True, "%s: chat with the server stopped: starts it and shows 'Loading <model>'" % name)
        page.wait_for_selector(".msg.assistant .code", timeout=60000)
        page.wait_for_selector("#c-send:not(.hidden)", timeout=60000)
        page.wait_for_selector(".msg.assistant .stats", timeout=10000)
        stats = page.inner_text(".msg.assistant .stats")
        tp.check("17 in" in stats and " out (10 thinking)" in stats and "123.4 tok/s" in stats and "first token 0.42 s" in stats,
                 "%s: stats line under the reply: speed + first token from the server's timings (%s)" % (name, stats))
        own = page.evaluate("replyStats({prompt_tokens: 5, completion_tokens: 11}, null, {sent: 0, first: 500, last: 1500})")
        tp.check(own == "5 in · 11 out · 10 tok/s · first token 0.50 s",
                 "%s: stats line without the server's timings: measured in the browser (%s)" % (name, own))
        page.wait_for_function("document.querySelector('#pill-text').textContent.startsWith('Ready: Qwen4')", timeout=10000)
        tp.check("reasoning_effort" not in json.load(open(os.path.join(STATE["dir"], "last_request.json"))),
                 "%s: default thinking level: no reasoning_effort sent (%s)" % (name, page.inner_text("#pill-text")))
        body = page.inner_html(".msg.assistant .body")
        tp.check("<h3>Python</h3>" in body and "<table>" in body and "<strong>bold</strong>" in body and "details" in body,
                 "%s: answer rendered as markdown (heading, table, bold, thinking)" % name)
        tp.check(page.locator(".msg.assistant button.copy-code").count() == 1, "%s: copy button on the code block" % name)
        shot("chat")
        page.select_option("#c-model", "qe-q4-262k")      # another model + another level: the chat switches models
        page.select_option("#c-effort", "low")
        page.fill("#c-input", "long answer please")
        page.press("#c-input", "Enter")
        page.wait_for_selector("#c-stop:not(.hidden)")
        page.wait_for_function("[...document.querySelectorAll('.msg.assistant')].pop().querySelectorAll('.body p').length > 1",
                               timeout=30000)
        page.click("#c-stop")
        page.wait_for_selector("text=(stopped)", timeout=10000)
        last = json.load(open(os.path.join(STATE["dir"], "last_request.json")))
        run = [r["model"] for r in tp.req(port, "/api/server")[1]["running"]]
        tp.check(last.get("model") == "qe-q4-262k" and last.get("reasoning_effort") == "low" and run == ["qe-q4-262k"],
                 "%s: model switch (running %s) + reasoning_effort low sent; Stop ends the answer" % (name, run))
        page.select_option("#c-model", "qe-q4-2c-768k")
        page.select_option("#c-effort", "high")
        n = page.evaluate("JSON.parse(localStorage.getItem('qe.chats.v1')).length")
        page.click("#c-new")
        tp.check(n == 1 and "Ask anything" in page.inner_text("#c-msgs"), "%s: chat saved in the browser, New chat" % name)
        page.reload()
        page.wait_for_selector(".chat-item", state="attached")
        tp.check(page.locator(".chat-item").count() == 1, "%s: conversation list kept after reload" % name)

        # Monitor: the server's own dashboard in the panel while an answer streams
        import threading
        def stream():
            try:
                rq = tp.urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(
                    {"model": "qe-q4-2c-768k", "messages": [{"role": "user", "content": "long"}], "stream": True}).encode(),
                    headers={"Content-Type": "application/json", "X-QEngine-Panel": "1"})
                with tp.urllib.request.urlopen(rq, timeout=120) as r:
                    for _ in r:
                        pass
            except OSError:
                pass
        th = threading.Thread(target=stream, daemon=True)
        th.start()
        page.goto(url + "#monitor")
        fr = page.frame_locator("#mon-frame")
        fr.locator("#status:text('live')").wait_for(timeout=20000)
        page.wait_for_timeout(3500)
        jtxt = fr.locator("#jobs").inner_text()
        tp.check("decoding" in jtxt, "%s: Monitor shows the server's dashboard with the writing conversation" % name)
        page.wait_for_function("document.querySelector('#pill-text').textContent.includes('1 active')", timeout=15000)
        pill = page.inner_text("#pill-text")
        tp.check(pill.startswith("Ready: Qwen4") and "tok/s" in pill and "1 active" in pill, "%s: sidebar live line (%s)" % (name, pill))
        shot("monitor")
        th.join(90)
        page.goto(url + "#connect")
        page.wait_for_selector(".copyline code")
        txt = page.inner_text("#view")
        tp.check("/v1" in txt and "qe-q4-2c-768k" in txt, "%s: Connect page: base URL + model names" % name)
        page.click("text=Python")
        tp.check("OpenAI(base_url=" in page.inner_text("#ex-body"), "%s: Connect examples" % name)
        shot("connect")

        page.goto(url + "#settings")
        page.wait_for_selector("#f-dir")
        page.fill("#f-port", "80")
        page.click("#f-save")
        page.wait_for_selector(".msg-err")
        tp.check("1024 to 65535" in page.inner_text("#f-msg"), "%s: Settings: bad port explained" % name)
        shot("settings")
        page.fill("#f-port", str(tp.req(port, "/api/settings")[1]["port"]))
        page.uncheck("#f-mc-auto")
        page.fill("#f-mc-n", "4")
        page.click("#f-save")
        page.wait_for_selector(".msg-ok")
        tp.check("restarts" in page.inner_text("#f-msg") and tp.req(port, "/api/settings")[1]["maxConversations"] == 4,
                 "%s: Settings: max conversations 4 saved, server restart announced" % name)
        tp.check(wait_restarted(port), "%s: server stopped and started again with the new setting" % name)
        page.goto(url + "#settings")
        page.wait_for_selector("#f-mc-auto:not(:checked)")
        tp.check(page.input_value("#f-mc-n") == "4", "%s: Settings shows 4 after a reload" % name)
        page.check("#f-mc-auto")
        page.click("#f-save")
        page.wait_for_selector(".msg-ok")
        wait_restarted(port)
        page.evaluate("document.querySelector('#view').scrollTop = 0")

        page.goto(url + "#server")
        page.wait_for_selector("#st-stop:not([disabled])", timeout=10000)
        page.click("#st-stop")
        page.wait_for_function("document.querySelector('#st-text').textContent.startsWith('Stopped')", timeout=30000)
        tp.check(True, "%s: Server: Stop -> Stopped" % name)
        page.emulate_media(color_scheme="dark")
        page.goto(url + "#models")
        page.wait_for_selector(".model")
        shot("models-dark")
        real = [e for e in errors if "favicon" not in e]
        tp.check(not real, "%s: no JavaScript errors%s" % (name, (": %s" % real[:3]) if real else ""))
    finally:
        browser.close()


def extra_shots(bt, py, work, out):
    """Pages of machines that cannot run everything: AMD card, a 16 GB card, a laptop with an Intel iGPU, a 12 GB +
    16 GB pair with the 16 GB display card first in Settings (issues #112 / #113)."""
    print("== other machines (chromium)")
    browser = bt.launch(headless=True)
    try:
        for probe, pg, needle, extra in (("win_amd", "computer", "AMD Radeon RX 7900 XTX", {}),
                                         ("win_16gb", "models", "1 card with 16 GB (small-VRAM mode, automatic)", {}),
                                         ("win_laptop_igpu", "computer", "Intel(R) UHD Graphics: not used", {}),
                                         ("win_12gb_16gb", "models", "2 cards with 12 GB (small-VRAM mode, automatic)",
                                          {"gpus": "1,0"})):
            p = tp.Panel(py, work, "shot-" + probe, probe=probe)
            p.start(dict({"modelsDir": os.path.join(work, "models-" + probe), "updateChecks": False,
                          "listen": "127.0.0.1:%d" % tp.free_port()}, **extra))
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 860})
                page.goto("http://127.0.0.1:%d/#%s" % (p.port, pg))
                page.wait_for_selector(".check, .model")
                page.wait_for_timeout(500)
                tp.check(needle in page.inner_text("#view"), "%s: %s page says %r" % (probe, pg, needle))
                page.screenshot(path=os.path.join(out, "%s-%s.png" % (probe.replace("win_", ""), pg)))
                page.close()
            finally:
                p.stop()
    finally:
        browser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True)
    ap.add_argument("--llama-swap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "qe-panel-browser"))
    ap.add_argument("--browsers", default="chromium,firefox")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p, ghp, ok = setup(a.python, a.work, a.llama_swap)
    try:
        tp.check(ok, "panel starts (demo machine: 3 x RTX 3090, Qwen4 A-KF on disk)")
        with sync_playwright() as pw:
            for b in a.browsers.split(","):
                if p.p.poll() is not None:
                    break
                try:
                    run_browser(getattr(pw, b), b, p.port, a.out)
                except Exception as e:
                    tp.check(False, "%s: %s" % (b, str(e).splitlines()[0]))
                tp.req(p.port, "/api/server/stop", body={})
                time.sleep(1)
            extra_shots(pw.chromium, a.python, a.work, a.out)
    finally:
        tp.req(p.port, "/api/server/stop", body={})
        time.sleep(1)
        p.stop()
        ghp.terminate()
        ghp.wait(5)
    n_ok = sum(1 for r, _ in results if r)
    print("%d of %d passed" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
