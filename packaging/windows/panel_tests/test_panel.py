"""Linux / any-OS test of the QEngine panel (no GPU): starts the real panel process with stubbed hardware facts and
checks its API, pages, a real small Hugging Face download with pause / resume / crash-resume / update / delete,
the engine update check + installer download against a stand-in GitHub API, and the server start / chat
streaming / stop through a real llama-swap with a stand-in model server.

Usage: python3 test_panel.py --python PY [--llama-swap PATH] [--only NAME,...] [--work DIR]
  --python      the interpreter that runs the panel (needs huggingface_hub)
  --llama-swap  a llama-swap binary for this OS (the server / chat part is skipped without it)
Prints PASS / FAIL per check and 'N of M passed'; exit 1 on any failure.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = os.path.join(HERE, "..", "payload", "panel", "qengine_panel.py")
PROBES = os.path.join(HERE, "probes")
TINY = "hf-internal-testing/tiny-random-gpt2"     # public, about 12.5 MB in 9 files
# the files of static/vendor/katex, one after another: compared with katex-0.19.4.tgz of the npm registry (sha512 A6BFAST8DIJs...) on 2026-12-29
KATEX = "e35be33911cecf37df11a28c3b957d4362165efcaf621938bc171b5e21b6daf4"
results = []


def check(cond, what):
    results.append((bool(cond), what))
    print(("  PASS  " if cond else "  FAIL  ") + what, flush=True)
    return bool(cond)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def req(port, path, body=None, header=True, timeout=30, raw=False, host=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    if header and body is not None:
        h["X-QEngine-Panel"] = "1"
    if host:
        h["Host"] = host
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, headers=h,
                               method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            b = resp.read()
            return resp.status, (b if raw else json.loads(b or b"{}"))
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return e.code, json.loads(b)
        except ValueError:
            return e.code, b


class Panel:
    def __init__(self, py, work, name, probe=None, env=None):
        self.port = free_port()
        self.data = os.path.join(work, "data-" + name)
        os.makedirs(self.data, exist_ok=True)
        self.env = dict(os.environ, QE_PANEL_DATA=self.data, QE_PANEL_ROOT=os.path.join(work, "root"),
                        HF_HUB_DISABLE_TELEMETRY="1", QE_PANEL_NO_REGISTRY="1")   # (on Windows: the installed QEngine's settings stay as they are)
        self.env.pop("QE_PANEL_PROBE", None)
        if probe:
            self.env["QE_PANEL_PROBE"] = os.path.join(PROBES, probe + ".json")
        self.env.update(env or {})
        self.py = py
        self.p = None

    def start(self, settings=None):
        if settings is not None:
            # never the default port 9292: a real llama-swap may run there on a development machine
            settings.setdefault("listen", "127.0.0.1:%d" % free_port())
            settings.setdefault("metricsPort", free_port())
            with open(os.path.join(self.data, "settings.json"), "w") as f:
                json.dump(settings, f)
        self.log = open(os.path.join(self.data, "panel-test.log"), "ab")
        self.p = subprocess.Popen([self.py, PANEL, "--no-browser", "--port", str(self.port)], env=self.env,
                                  stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 20:
            try:
                with open(os.path.join(self.data, "panel.port")) as f:
                    self.port = int(f.read())
                if req(self.port, "/api/ping", timeout=2)[1].get("app") == "qengine-panel":
                    return True
            except (OSError, ValueError):
                pass
            time.sleep(0.2)
        return False

    def stop(self, kill=False):
        if self.p and self.p.poll() is None:
            if kill:
                self.p.kill()
            else:
                self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait(5)
        try:
            os.remove(os.path.join(self.data, "panel.port"))
        except OSError:
            pass


# ---------------------------------------------------------------- scenarios: hardware probes
SCEN = {
    # probe: (gpu check status, {model id: runnable}, recommended, text that must be in some reason)
    "win_3x3090": ("ok", {"qwen4-akf": True, "qwen3.8-27b": True, "qwen3.8-flash-next": True, "mistral-5-nano": True, "muse-glimmer-1.5": True, "glm-5.3-flash": False},
                   "qwen4-akf", "Not in the Windows package"),
    "win_amd": ("fail", {"qwen4-akf": False, "qwen3.8-27b": False}, None, "AMD Radeon RX 7900 XTX"),
    "win_laptop_igpu": ("ok", {"qwen4-akf": True, "qwen3.8-27b": False}, "qwen4-akf", "Too little VRAM: needs 24 GB per card, this computer has 8 GB"),
    "win_8gb": ("ok", {"qwen4-akf": True, "qwen3.8-27b": False}, "qwen4-akf", "Too little VRAM"),
    "win_16gb": ("ok", {"qwen4-akf": True, "qwen3.8-flash-next": False, "mistral-5-nano": False, "muse-glimmer-1.5": False}, "qwen4-akf", "Needs 2 NVIDIA cards"),
    "win_old_driver": ("ok", {"qwen4-akf": False}, None, "NVIDIA driver too old (supports CUDA 12.3, needs 13.1)"),
    "win_low_disk": ("ok", {"qwen4-akf": False, "qwen3.8-27b": True}, "qwen3.8-27b", "Not enough disk space"),
    "win_gtx1080": ("fail", {"qwen4-akf": False}, None, "GTX 1080 is older than the RTX 30 series"),
    "win_no_driver": ("fail", {"qwen4-akf": False}, None, "The NVIDIA driver is not installed"),
    "win_1x3090_display": ("ok", {"qwen4-akf": True, "qwen3.8-flash-next": False}, "qwen4-akf", "Needs 2 NVIDIA cards"),
    # issues #112-#115: 12 GB + 16 GB display card, 127.9 GB RAM, driver 621.47 (CUDA UMD 13.5); automatic cards
    "win_12gb_16gb": ("ok", {"qwen4-akf": True, "qwen3.8-flash-next": False}, "qwen4-akf", "one of yours drives the screen"),
}


def test_scenarios(py, work):
    print("== hardware scenarios (stubbed probes)")
    for probe, (gstat, runnable, rec, text) in SCEN.items():
        p = Panel(py, work, probe, probe=probe)
        if not check(p.start({"modelsDir": os.path.join(work, "models-" + probe)}), "%s: panel starts" % probe):
            continue
        try:
            _, s = req(p.port, "/api/system")
            g = next((c for c in s["checks"] if c["id"] == "gpu"), {})
            check(g.get("status") == gstat, "%s: card check is '%s' (%s)" % (probe, gstat, g.get("title")))
            _, m = req(p.port, "/api/models")
            by = {e["id"]: e for e in m["models"]}
            bad = [k for k, v in runnable.items() if by[k]["runnable"] != v]
            check(not bad, "%s: runnable as expected%s" % (probe, (" (differs: %s)" % bad) if bad else ""))
            r = [e["id"] for e in m["models"] if e["recommended"]]
            check(r == ([rec] if rec else []), "%s: recommended %s (got %s)" % (probe, rec, r))
            texts = " | ".join([e["reason"] + " " + (e.get("comingSoon") or "") for e in m["models"]] +
                               [c["detail"] for c in s["checks"]])
            check(text in texts, "%s: plain reason contains %r" % (probe, text))
            greyed = [e for e in m["models"] if not e["runnable"]]
            check(all(e["reason"] for e in greyed), "%s: every greyed-out model says why (%d of %d)" %
                  (probe, sum(1 for e in greyed if e["reason"]), len(greyed)))
            shown = [su for e in m["models"] if e["runnable"] for su in [e["setup"]] + e["otherSetups"]]
            check(all("P2P on" not in (su.get("speedSource") or "") for su in shown) and
                  all(not su.get("speedText") or su.get("speedSource") for su in shown),
                  "%s: no GPU-P2P numbers shown, every speed names its source" % probe)
            if probe in ("win_1x3090_display", "win_3x3090"):
                want = 1 if probe == "win_1x3090_display" else 2
                check(by["qwen4-akf"]["setup"]["cards"] == want and by["qwen3.8-27b"]["setup"]["cards"] == want,
                      "%s: the %d-card setup is shown first (Qwen4, 27B)" % (probe, want))
            if probe in ("win_8gb", "win_16gb", "win_1x3090_display"):  # [small-fix] the small-VRAM setup picked by itself
                su = by["qwen4-akf"]["setup"]
                want = {"win_8gb": "1 card with 8 GB (small-VRAM mode, automatic)",
                        "win_16gb": "1 card with 16 GB (small-VRAM mode, automatic)", "win_1x3090_display": "1 card, 262K context"}[probe]
                check(su["label"] == want and su["profile"] == "qe-q4-262k" and
                      not any(x["profile"] == "qe-q4-262k" for x in by["qwen4-akf"]["otherSetups"]),
                      "%s: Qwen4 setup '%s' (profile qe-q4-262k, no same-profile alternatives)" % (probe, su["label"]))
                if probe != "win_1x3090_display":
                    check("memory limited to" in su["speedSource"] and "Linux" in su["speedSource"] and su["speedNote"],
                          "%s: speed labelled '%s' with the server note" % (probe, su["speedSource"]))
            if probe == "win_laptop_igpu":
                check(any(c["id"] == "gpu-other" and "Intel" in c["detail"] for c in s["checks"]),
                      "laptop: the Intel iGPU is named as not used")
        finally:
            p.stop()


# ---------------------------------------------------------------- in-process checks of the panel's rules
# nvidia-smi headers: the new layout is real output of driver 615.71.09 (Linux) and of driver 621.47 (Windows, issue
# #114); the old one is the layout drivers printed before the KMD / UMD names
SEP = "+-----------------------------------------------------------------------------------------+"
SMI_HEADERS = [
    ("old 591.86", "| NVIDIA-SMI 591.86                 Driver Version: 591.86         CUDA Version: 13.1     |", "13.1"),
    ("old 546.33", "| NVIDIA-SMI 546.33                 Driver Version: 546.33         CUDA Version: 12.3     |", "12.3"),
    ("UMD 615.71.09", "| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |", "13.4"),
    ("UMD 621.47", "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |", "13.5"),
    ("no version", "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: N/A      |", None),
]


def _pair(gb, display=(False, False), names=("NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090")):
    gpus = [{"id": i, "bus": "00000000:0%d:00.0" % (i + 1), "name": names[i], "vramGB": gb[i], "display": display[i],
             "driver": "621.47", "cc": "8.6"} for i in range(len(gb))]
    return {"os": "windows", "adapters": [{"name": g["name"], "maker": "NVIDIA"} for g in gpus],
            "nvidia": {"smi": True, "driver": "621.47", "cuda": "13.5", "gpus": gpus}, "hags": 2, "ramGB": 127.9,
            "drives": []}


def server_logs(work):
    """Where the panel finds the model server's own logs: the data folder's logs, and the place of 2.7.1 and before."""
    from qepanel import control            # noqa: E402
    keep = {k: os.environ.get(k) for k in ("HOME", "USERPROFILE", "QE_PANEL_DATA")}
    home = os.path.join(work, "U\u017cytkownik \u0141ukasz")
    data = os.path.join(home, "AppData", "Local", "QEngine")
    os.environ.update(HOME=home, USERPROFILE=home, QE_PANEL_DATA=data)
    try:
        now, old = os.path.join(data, "logs"), os.path.join(home, ".cache", "qengine", "logs")
        os.makedirs(now)
        os.makedirs(old)
        t = time.time() - 100
        for i, p in enumerate((os.path.join(old, "qe-old.log"), os.path.join(now, "qe-new.log"), os.path.join(now, "qe-new.log.1"),
                               os.path.join(now, "llama-swap.log"), os.path.join(now, "panel.log"), os.path.join(now, "panel-server.log"))):
            open(p, "w").write("text of %s\n" % os.path.basename(p))
            os.utime(p, (t + i, t + i))
        got = [os.path.basename(p) for p in control._server_log_files()]
        check(got == ["qe-new.log", "qe-old.log"], "server logs: the new place and the old one, newest first, not llama-swap's or the panel's (%s)" % got)
        lg = control.logs({"listen": "127.0.0.1:%d" % free_port()})
        check(lg.get("serverLog") == os.path.join(now, "qe-new.log") and any("text of qe-new.log" in x["text"] for x in lg["parts"]),
              "Show logs: the server log beside llama-swap's is shown and named (%s)" % lg.get("serverLog"))
        os.utime(os.path.join(old, "qe-old.log"))      # (a config.user.yaml without QE_LOG_FILE: still written there)
        lg = control.logs({"listen": "127.0.0.1:%d" % free_port()})
        check(lg.get("serverLog") == os.path.join(old, "qe-old.log"), "Show logs: the old place when the last server wrote there")
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_units(work):
    print("== panel rules in-process: nvidia-smi header, card order, 2-card Qwen4 on smaller cards")
    os.environ["QE_PANEL_DATA"], os.environ["QE_PANEL_NO_REGISTRY"] = os.path.join(work, "data-units"), "1"
    os.environ.pop("QE_PANEL_PROBE", None)
    sys.path.insert(0, os.path.dirname(PANEL))
    from qepanel import catalog as cat, hw     # noqa: E402
    server_logs(work)
    for name, line, want in SMI_HEADERS:
        got = hw.cuda_from_header("\n".join(["Thu Dec 10 15:53:22 2026", SEP, line, SEP]))
        check(got == want, "[#114] nvidia-smi header %s -> CUDA %s (got %s)" % (name, want, got))
    # display_active says Disabled on every card while the monitor sleeps (driver 610.88): then display_attached decides, and only then
    buses = ["00000000:41:00.0", "00000000:81:00.0", "00000000:82:00.0"]
    for name, active, attached, want in (("the monitor sleeps", "00", "01", "01"), ("a cable in a second card that shows nothing", "10", "11", "10"),
                                         ("three cards, a cable in the second", "100", "110", "100"), ("one card with its monitor", "1", "1", "1"),
                                         ("one card, the monitor sleeps", "0", "1", "1"), ("one card without a cable", "0", "0", "0"),
                                         ("the driver does not know the field", "00", None, "00"), ("the same, a monitor in use", "01", None, "01")):
        rows = "\n".join("%s, NVIDIA GeForce RTX 3090, 24576, %s, 610.88, 8.6" % (b, "Enabled" if x == "1" else "Disabled") for b, x in zip(buses, active))
        attached = attached and "\n".join("%s, %s" % (b, "Yes" if x == "1" else "No") for b, x in zip(buses, attached))
        want = [x == "1" for x in want]

        def fake_run(args, timeout=15, attached=attached, rows=rows):
            q = " ".join(args)
            if "display_attached" in q:
                return (0, attached) if attached is not None else (2, "")
            return (0, rows) if "--query-gpu" in q else (0, "")
        real, hw._run = hw._run, fake_run
        try:
            got = [g["display"] for g in hw._nvidia("nvidia-smi")["gpus"]]
        finally:
            hw._run = real
        check(got == want, "display card, %s: %s" % (name, got))
    catalog = cat.load_catalog()
    mdir = os.path.join(work, "models-units")

    def q4(facts, settings):
        models, plan = cat.evaluate(facts, dict(settings, modelsDir=mdir), catalog, {})
        e = next(m for m in models if m["id"] == "qwen4-akf")
        return e, plan

    rep = json.load(open(os.path.join(PROBES, "win_12gb_16gb.json")))
    e, plan = q4(rep, {"gpus": "1,0"})
    check([g["id"] for g in plan["base"]] == [1, 0], "[#113] gpus '1,0' keeps its order (%s)" % [g["id"] for g in plan["base"]])
    check(e["setup"]["label"] == "2 cards with 12 GB (small-VRAM mode, automatic)" and
          e["setup"]["profile"] == "qe-q4-2c-768k" and [x["label"] for x in e["otherSetups"]] ==
          ["1 card with 16 GB (small-VRAM mode, automatic)"],
          "[#112 #113] 12 GB + 16 GB (display), gpus '1,0': %s; also %s" % (e["setup"]["label"],
                                                                         [x["label"] for x in e["otherSetups"]]))
    e, plan = q4(rep, {"gpus": "0,1"})
    check([x["label"] for x in e["otherSetups"]] == ["1 card with 12 GB (small-VRAM mode, automatic)"],
          "[#113] gpus '0,1': the 1-card setup is the 12 GB card's (%s)" % [x["label"] for x in e["otherSetups"]])
    e, plan = q4(rep, {})
    check([g["id"] for g in plan["base"]] == [0] and e["setup"]["label"] == "1 card with 12 GB (small-VRAM mode, automatic)",
          "automatic cards on that machine: the card without a display, 1 card (%s)" % e["setup"]["label"])
    for gb, disp, want in (((24.0, 24.0), (False, False), "2 cards, 768K context"),
                           ((16.0, 16.0), (False, False), "2 cards with 16 GB"),
                           ((16.0, 16.0), (False, True), "2 cards with 16 GB"),
                           ((12.0, 12.0), (False, False), "2 cards with 12 GB (small-VRAM mode, automatic)"),
                           ((8.0, 16.0), (False, False), "2 cards with 8 GB (small-VRAM mode, automatic)"),
                           ((8.0, 8.0), (False, False), "2 cards with 8 GB (small-VRAM mode, automatic)")):
        e, _ = q4(_pair(gb, disp), {"gpus": "0,1"})
        profs = [x["profile"] for x in [e["setup"]] + e["otherSetups"]]
        check(e["runnable"] and e["setup"]["label"] == want and e["setup"]["profile"] == "qe-q4-2c-768k" and
              len(profs) == len(set(profs)) and e["setup"]["speedText"] and "without P2P" in e["setup"]["speedSource"]
              if gb[0] < 24 else e["setup"]["label"] == want,
              "[#112] %s GB%s: Qwen4 '%s', one entry per profile %s" % (
                  " + ".join("%g" % x for x in gb), " (2nd drives a display)" if disp[1] else "", e["setup"]["label"], profs))
    # [#129] checkpoint B has the same smaller-card setups as A-KF (same engine, smaller dense part)
    for gb, want in (((12.0, 16.0), "2 cards with 12 GB (small-VRAM mode, automatic)"),
                     ((8.0, 8.0), "2 cards with 8 GB (small-VRAM mode, automatic)"),
                     ((16.0, 16.0), "2 cards with 16 GB"), ((24.0, 24.0), "2 cards, 768K context")):
        models, _ = cat.evaluate(_pair(gb), {"gpus": "0,1", "modelsDir": mdir}, catalog, {})
        e = next(m for m in models if m["id"] == "qwen4-b")
        check(e["runnable"] and e["setup"]["label"] == want and e["setup"]["profile"] == "qe-q4-2c-768k",
              "[#129] Qwen4 B on %s GB: '%s'" % (" + ".join("%g" % x for x in gb), e["setup"]["label"]))
    for gb, want in (((12.0, 16.0), "2 cards with 12 GB (small-VRAM mode, automatic)"), ((16.0, 16.0), "2 cards with 16 GB"),
                     ((8.0, 8.0), "2 cards with 8 GB (small-VRAM mode, automatic)")):
        models, _ = cat.evaluate(_pair(gb), {"gpus": "0,1", "modelsDir": mdir}, catalog, {})
        e = next(m for m in models if m["id"] == "qwen4-aint6")
        check(e["runnable"] and e["setup"]["label"] == want, "[#129] Qwen4 A-INT6 on %s GB: '%s'" % (
            " + ".join("%g" % x for x in gb), e["setup"]["label"]))
    models, _ = cat.evaluate(_pair((16.0,)), {"modelsDir": mdir}, catalog, {})
    check(not next(m for m in models if m["id"] == "qwen4-aint6")["runnable"], "[#129] Qwen4 A-INT6 stays 2-card only")
    for gb, want in ((8.0, "1 card with 8 GB (small-VRAM mode, automatic)"), (12.0, "1 card with 12 GB (small-VRAM mode, "
                     "automatic)"), (16.0, "1 card with 16 GB (small-VRAM mode, automatic)")):
        models, _ = cat.evaluate(_pair((gb,)), {"modelsDir": mdir}, catalog, {})
        e = next(m for m in models if m["id"] == "qwen4-b")
        check(e["runnable"] and e["setup"]["label"] == want and e["setup"]["profile"] == "qe-q4-262k" and
              e["setup"]["speedText"] and "memory limited to" in e["setup"]["speedSource"],
              "[#129] Qwen4 B on one %g GB card: '%s' (%s)" % (gb, e["setup"]["label"], e["setup"].get("speedText")))
    # [#129] config.user.yaml profiles: description and thinking levels from the file itself
    from qepanel import app      # noqa: E402
    ucfg = os.path.join(work, "config.user.yaml")
    with open(ucfg, "w", newline="\r\n") as f:
        f.write("healthCheckTimeout: 600\nmacros:\n  QE_SRV: x --model y\nmodels:\n"
                "  # a comment above a key is not its description\n"
                "  my-b-262k:\n    # Qwen4 B on my 16 + 12 GB pair\n"
                '    cmd: ${QE_SRV} --model "D:/QEngine/models/Qwen4-35B-A3B-INT4-DenseINT4-QEngine" --served-name my-b-262k\n'
                "    aliases: [my-b-low, my-b-xhigh, my-b-off]\n    env:\n"
                '      - "QE_LIB=C:/Program Files/QEngine/build/qflash_q35.dll"\n'
                '      - "QE_EFFORT_BY_MODEL=my-b-low=low,my-b-xhigh=xhigh,my-b-off=none"\n'
                '  "fn-own":\n    name: "Flash-Next, my settings"  # a comment\n    description: >\n'
                "    cmd: run --model=/m/whatever\n    env:\n      - QE_LIB=/opt/qe/build/libqflash.so\n"
                "  other-server:\n    description: 'llama.cpp, not QEngine'\n    cmd: llama-server -m x.gguf\n"
                "  q27:\n    cmd: ${QE_SRV} --model 'E:\\models\\Qwen3.8-27B-INT4'\n"
                "groups:\n  g:\n    members: [x]\n")
    up = app.user_profiles(ucfg)
    b = up.get("my-b-262k", {})
    check(sorted(up) == ["fn-own", "my-b-262k", "other-server", "q27"] and b.get("comment") == "Qwen4 B on my 16 + 12 GB pair"
          and b.get("lib") == "C:/Program Files/QEngine/build/qflash_q35.dll" and b.get("aliases") == {"low": "my-b-low", "xhigh": "my-b-xhigh", "off": "my-b-off"} and
          up["fn-own"].get("name") == "Flash-Next, my settings" and "description" not in up["fn-own"] and
          up["other-server"].get("description") == "llama.cpp, not QEngine",
          "[#129] config.user.yaml read line by line: %s" % up)
    keys = {k: (app.custom_model(v)[0], (app.custom_model(v)[1] or {}).get("id")) for k, v in up.items()}
    check(keys == {"my-b-262k": ("MODEL_Q4", "qwen4-b"), "fn-own": ("MODEL_FN", None), "other-server": (None, None),
                   "q27": ("MODEL_27", "qwen3.8-27b")}, "[#129] model of each profile (folder, else QE_LIB): %s" % keys)
    check(app.user_profiles(os.path.join(work, "missing.yaml")) == {}, "[#129] no config.user.yaml: no profiles, no error")
    check(app.custom_model({"lib": "C:/q/build/qmistral5_2.dll"}) == ("MODEL_M5", None) and
          app.EFFORTS["MODEL_M5"]["levels"] == ["low", "high", "max"], "Mistral 5: slot from QE_LIB, thinking levels low / high / max")
    # Mistral 5: 3 cards (with the display card opted in) and 2 cards; the pinned revision is what is downloaded and compared
    e3 = next(m for m in cat.evaluate(dict(_pair((24.0, 24.0, 24.0), (False, True, False), ("NVIDIA GeForce RTX 3090",) * 3)),
                                      {"allowDisplayCard": True, "modelsDir": mdir}, catalog, {})[0] if m["id"] == "mistral-5-nano")
    e2 = next(m for m in cat.evaluate(_pair((24.0, 24.0)), {"modelsDir": mdir}, catalog, {})[0] if m["id"] == "mistral-5-nano")
    check(e3["setup"]["profile"] == "qe-m5-3c-262k" and [x["profile"] for x in e3["otherSetups"]] == ["qe-m5-3c-1m", "qe-m5-2c-262k"] and
          e2["setup"]["profile"] == "qe-m5-2c-262k" and not e2["otherSetups"],
          "Mistral 5: 3 cards -> %s, also %s; 2 cards -> %s" % (e3["setup"]["profile"], [x["profile"] for x in e3["otherSetups"]], e2["setup"]["profile"]))
    # four cards: 16 GB cards get the 4-card setup, 24 GB cards the tested 3-card one first; a display card only with the opt-in
    def four(gb, disp, **s):
        return next(m for m in cat.evaluate(_pair((gb,) * 4, disp, ("NVIDIA GeForce RTX 3090",) * 4), dict(s, modelsDir=mdir), catalog, {})[0]
                    if m["id"] == "mistral-5-nano")
    a, b = four(16.0, (False,) * 4), four(24.0, (False,) * 4)
    c, d = four(16.0, (False, True, False, False)), four(16.0, (False, True, False, False), allowDisplayCard=True)
    check(a["setup"]["profile"] == "qe-m5-4c-262k" and not a["otherSetups"] and b["setup"]["profile"] == "qe-m5-3c-262k" and
          "qe-m5-4c-262k" in [x["profile"] for x in b["otherSetups"]] and not c["runnable"] and d["runnable"],
          "Mistral 5 on 4 cards: 16 GB -> %s; 24 GB -> %s first; display card: %s" % (a["setup"]["profile"], b["setup"]["profile"], c["reason"]))
    # offered on every supported card generation, with the note that it was measured on RTX 3090 cards
    for name, cc in (("NVIDIA GeForce RTX 5090", "12.0"), ("NVIDIA GeForce RTX 4090", "8.9")):
        f = _pair((32.0,) * 3, (False,) * 3, (name,) * 3)
        for g in f["nvidia"]["gpus"]:
            g["cc"] = cc
        by = {m["id"]: m for m in cat.evaluate(f, {"modelsDir": mdir}, catalog, {})[0]}
        e = by["mistral-5-nano"]
        check(e["runnable"] and "3090" in e["setup"]["speedNote"], "Mistral 5 on 3 x %s: offered (%s)" % (name, (e["setup"] or {}).get("speedNote")))
    from qepanel import downloads      # noqa: E402
    asked, real, record = [], downloads.remote_manifest, downloads._record
    m5 = next(m for m in catalog["models"] if m["id"] == "mistral-5-nano")
    try:
        downloads.remote_manifest = lambda repo, revision=None: (asked.append(revision), (revision or "newest", {"params.json": {"size": 1 << 60, "blob": "0"}}))[1]
        r = downloads.start(m5, os.path.join(work, "models-m5"))      # (1 EB: refused for lack of space, nothing is fetched)
        check(asked == [m5["revision"]] and not r["ok"] and "disk space" in r["error"], "Mistral 5: the download asks for the pinned revision (%s)" % asked)
        downloads._record = lambda mid: {"state": "done", "revision": m5["revision"], "repo": m5["hfRepo"], "files": {}}
        check(downloads.check_update(m5["id"], m5["revision"]) == (None, 0), "a pinned model at its revision: no update offered")
        check(downloads.check_update(m5["id"], "b" * 40)[0] == "b" * 40, "a new pin in models.json: offered as an update")
    finally:
        downloads.remote_manifest, downloads._record = real, record
    glimmer(work, mdir, catalog, cat, app, downloads)
    checks, _ = cat.checks(_pair((12.0, 16.0)), {"modelsDir": mdir}, catalog)
    drv = next(c for c in checks if c["id"] == "driver")
    ram = next(c for c in checks if c["id"] == "ram")
    check(drv["status"] == "ok" and "CUDA 13.5" in drv["detail"], "[#114] driver 621.47 / CUDA 13.5: '%s'" % drv["title"])
    check(ram["status"] == "ok" and "every Windows model" in ram["detail"], "[#115] 127.9 GB of RAM: '%s'" % ram["detail"])


def glimmer(work, mdir, catalog, cat, app, downloads):
    """Muse Glimmer: one card with 24 GB, two or three from 16 GB; a model of two repositories (its assistant lies beside it)"""
    hub_module = downloads.hub
    gl = next(m for m in catalog["models"] if m["id"] == "muse-glimmer-1.5")

    def on(*gb):
        e = next(m for m in cat.evaluate(_pair(gb, (False,) * len(gb), ("NVIDIA GeForce RTX 3090",) * len(gb)), {"modelsDir": mdir}, catalog, {})[0]
                 if m["id"] == gl["id"])
        return e["runnable"] and e["setup"]["profile"]
    got = {k: on(*k) for k in ((24.0,), (16.0,), (16.0, 16.0), (24.0, 24.0, 24.0), (12.0, 12.0))}
    check(got == {(24.0,): "qe-gl-262k", (16.0,): False, (16.0, 16.0): "qe-gl-2c-262k", (24.0, 24.0, 24.0): "qe-gl-3c-262k", (12.0, 12.0): False}, "Glimmer by cards: %s" % got)
    check(app.custom_model({"lib": "C:/q/build/qglimmer.dll"}) == ("MODEL_GL", None) and app.EFFORTS["MODEL_GL"]["levels"] == ["low", "medium", "high", "xhigh"],
          "Glimmer: slot from QE_LIB, thinking levels low .. xhigh")
    # a stand-in hub in a folder: <hub>/<repo>/<file>
    hub, dst = os.path.join(work, "gl-hub"), os.path.join(work, "gl-models", gl["folder"])
    files = {gl["hfRepo"]: {"config.json": b"{}", "model.safetensors": b"m" * 5000}, gl["with"][0]["hfRepo"]: {"config.json": b"{ }", "model.safetensors": b"a" * 3000}}
    for repo, fs in files.items():
        for n, b in fs.items():
            os.makedirs(os.path.join(hub, repo), exist_ok=True)
            with open(os.path.join(hub, repo, n), "wb") as f:
                f.write(b)
    asked, real, url = [], downloads.remote_manifest, downloads.file_url
    try:
        downloads.remote_manifest = lambda repo, revision=None: (asked.append((repo, revision)), (revision, {
            n: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in files[repo].items()}))[1]
        downloads.file_url = lambda repo, revision, name: "file://" + urllib.request.pathname2url(os.path.join(hub, repo, name))
        r = downloads.start(gl, dst)
        downloads._jobs[gl["id"]].thread.join(30)
        have = {os.path.relpath(os.path.join(d, n), os.path.dirname(dst)).replace(os.sep, "/"): os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(os.path.dirname(dst)) for n in ns}
        name = gl["folder"]
        check(r["ok"] and downloads.load_states()[gl["id"]]["state"] == "done" and have == {
            name + "/config.json": 2, name + "/model.safetensors": 5000, name + "-assistant/config.json": 3, name + "-assistant/model.safetensors": 3000},
            "Glimmer: the model and its assistant side by side: %s" % have)
        check(asked == [(gl["hfRepo"], gl["revision"]), (gl["with"][0]["hfRepo"], gl["with"][0]["revision"])], "both at their pinned revisions")
        check(downloads.check_update(gl["id"], gl["revision"]) == (None, 0), "no update offered at these revisions")
        downloads.delete(gl["id"], dst)
        check(os.listdir(os.path.dirname(dst)) == [], "deleted together")
        downloads.start(gl, dst)
        downloads._jobs[gl["id"]].thread.join(30)
        downloads._save(gl["id"], None)                      # not downloaded by the panel: only the model's own folder goes
        downloads.delete(gl["id"], dst)
        check(os.listdir(os.path.dirname(dst)) == [name + "-assistant"], "a folder that the panel has no record of stays")
        # names that lead out of the folder: from a list, and from a record that somebody changed
        out = os.path.join(work, "gl-outside")
        os.makedirs(out)
        body, right = b"owned", downloads.remote_manifest
        for bad in ("../../gl-outside/x", "..\\..\\gl-outside\\x", "C:/x", "../%s-other/x" % name, "../%s-assistant/../../gl-outside/x" % name):
            shutil.rmtree(os.path.dirname(dst), ignore_errors=True)
            meta = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            downloads.remote_manifest = lambda repo, revision=None: (revision, {"config.json": dict(meta), bad: dict(meta)})
            try:
                downloads.start(gl, dst)
                said = ""
            except hub_module.Problem as e:
                said = str(e)
            downloads._save(gl["id"], {"repo": gl["hfRepo"], "revision": gl["revision"], "folder": dst, "state": "paused", "files": {bad: dict(meta)}})
            try:
                downloads.start(gl, dst)
                downloads._jobs[gl["id"]].thread.join(30)
                again = downloads._jobs[gl["id"]].error
            except hub_module.Problem as e:
                again = str(e)
            for call in (lambda: downloads.stop(gl["id"], discard=True), lambda: downloads.delete(gl["id"], dst)):
                try:
                    call()
                except hub_module.Problem:
                    pass
            check("does not belong" in said and "does not belong" in again and os.listdir(out) == [] and not os.path.exists(dst), "a name that leads out of the folder is refused: %s" % ascii(bad))
            downloads._save(gl["id"], None)
        downloads.remote_manifest = right
    finally:
        downloads.remote_manifest, downloads.file_url = real, url


# ---------------------------------------------------------------- pages + security
def test_pages(py, work):
    print("== static pages, API endpoints, request guards")
    p = Panel(py, work, "pages", probe="win_3x3090")
    check(p.start({"modelsDir": os.path.join(work, "models-pages")}), "panel starts")
    try:
        for path, needle in (("/", b"<title>QEngine</title>"), ("/app.js", b"pageChat"), ("/md.js", b"QEMarkdown"),
                             ("/app.css", b".chat"), ("/icon.svg", b"<svg"),
                             ("/vendor/katex/katex.min.js", b"renderToString"),
                             ("/vendor/katex/katex.min.css", b".katex")):
            code, b = req(p.port, path, raw=True)
            check(code == 200 and needle in b, "GET %s" % path)
        with urllib.request.urlopen("http://127.0.0.1:%d/vendor/katex/fonts/KaTeX_Main-Regular.woff2" % p.port,
                                    timeout=30) as resp:
            check(resp.status == 200 and resp.headers.get("Content-Type") == "font/woff2" and len(resp.read()) > 1000,
                  "GET /vendor/katex/fonts/KaTeX_Main-Regular.woff2 (font/woff2)")
        h = hashlib.sha256()
        for d, dirs, files in os.walk(os.path.join(os.path.dirname(PANEL), "static", "vendor", "katex")):
            dirs.sort()
            for f in sorted(files):
                h.update(open(os.path.join(d, f), "rb").read())
        check(h.hexdigest() == KATEX, "the bundled KaTeX is the npm package katex 0.19.4, byte for byte (%s)" % h.hexdigest()[:12])
        for path in ("/api/ping", "/api/system", "/api/models", "/api/server", "/api/server/logs", "/api/chat/models",
                     "/api/connect", "/api/updates", "/api/settings"):
            code, j = req(p.port, path)
            check(code == 200 and isinstance(j, dict) and "error" not in j, "GET %s" % path)
        code, _ = req(p.port, "/../qepanel/app.py", raw=True)
        check(code == 404, "no files outside static/ (path traversal -> %d)" % code)
        code, _ = req(p.port, "/api/settings", body={"updateChecks": False}, header=False)
        check(code == 403, "POST without the panel header refused (%d)" % code)
        code, _ = req(p.port, "/api/ping", host="evil.example:%d" % p.port)
        check(code == 403, "foreign Host header refused (DNS rebinding) (%d)" % code)
        code, j = req(p.port, "/api/settings", body={"port": 80})
        check(code == 200 and not j["ok"], "settings: port 80 refused with a message")
        code, j = req(p.port, "/api/settings", body={"modelsDir": "relative/path"})
        check(not j["ok"], "settings: relative models folder refused")
        code, j = req(p.port, "/api/settings", body={"gpus": "0,7"})
        check(not j["ok"] and "no card 7" in " ".join(j["errors"]), "settings: card 7 refused (3 cards)")
        newdir = os.path.join(work, "models-new")
        code, j = req(p.port, "/api/settings", body={"modelsDir": newdir, "port": 19555, "updateChecks": False, "gpus": "0,2"})
        st = json.load(open(os.path.join(p.data, "settings.json")))
        check(j["ok"] and st["modelsDir"] == newdir and st["listen"] == "127.0.0.1:19555" and st["gpus"] == "0,2" and
              st["updateChecks"] is False and os.path.isdir(newdir), "settings saved in the launcher's settings.json keys")
        code, j = req(p.port, "/api/settings", body={"startWithWindows": True})
        check(not j["ok"] and "only available on Windows" in " ".join(j["errors"]), "start with Windows: refused off Windows")
        code, j = req(p.port, "/api/connect")
        check(j["baseUrl"] == "http://127.0.0.1:19555/v1", "connect page shows the base URL of the set port")
    finally:
        p.stop()


# ---------------------------------------------------------------- downloads
def _catalog(work, size_gb=0.0125):
    cat = json.load(open(os.path.join(HERE, "..", "..", "..", "tools", "setup", "models.json")))
    cat["models"].insert(0, {"id": "tiny", "name": "Tiny test model", "variant": "test", "summary": "test",
                             "hfRepo": TINY, "folder": "tiny-random-gpt2", "launcherKey": "MODEL_TINY", "sizeGB": size_gb,
                             "windows": True, "rank": 0, "docs": "https://huggingface.co/" + TINY,
                             "setups": [{"cards": 1, "minVramGB": 8, "minRamGB": 8, "profile": "stub-262k",
                                         "label": "1 card", "decode": [10, 20], "prefill10k": None, "speedSource": "stub"}]})
    path = os.path.join(work, "catalog-%s.json" % size_gb)
    json.dump(cat, open(path, "w"))
    return path


def _wait_state(p, mid, states, timeout=120):
    t0 = time.time()
    e = {}
    while time.time() - t0 < timeout:
        _, m = req(p.port, "/api/models")
        e = next(x for x in m["models"] if x["id"] == mid)
        if (e.get("download") or {}).get("state") in states:
            return e
        time.sleep(0.3)
    return e


def _verify_files(folder):
    from_api = json.load(open(os.path.join(folder, "..", "..", "manifest.json")))
    bad = []
    for name, meta in from_api.items():
        f = os.path.join(folder, name)
        if not os.path.isfile(f):
            bad.append(name + " missing")
            continue
        data = open(f, "rb").read()
        if meta.get("sha256"):
            ok = hashlib.sha256(data).hexdigest() == meta["sha256"]
        else:
            ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == meta["blob"]
        if not ok:
            bad.append(name + " hash")
    return bad


def test_downloads(py, work):
    print("== real Hugging Face download (%s): progress, pause, resume, crash-resume, update, delete" % TINY)
    models = os.path.join(work, "dl", "models")
    os.makedirs(models, exist_ok=True)
    # reference manifest straight from the hub (the panel computes its own)
    out = subprocess.run([py, "-c", "import json,sys; sys.path.insert(0, sys.argv[1]); from qepanel import downloads; "
                          "r, f = downloads.remote_manifest(sys.argv[2]); print(json.dumps(f))",
                          os.path.join(HERE, "..", "payload", "panel"), TINY], capture_output=True, text=True)
    json.dump(json.loads(out.stdout), open(os.path.join(work, "dl", "manifest.json"), "w"))
    env = {"QE_PANEL_CATALOG": _catalog(work), "QE_PANEL_DL_THROTTLE_KBPS": "1500"}
    p = Panel(py, work, "dl", probe="win_1x3090_display", env=env)
    check(p.start({"modelsDir": models, "updateChecks": False}), "panel starts")
    folder = os.path.join(models, "tiny-random-gpt2")
    try:
        _, r = req(p.port, "/api/models/tiny/download", body={})
        check(r.get("ok"), "download starts")
        e = _wait_state(p, "tiny", ("running",), 10)
        time.sleep(2.5)
        _, m = req(p.port, "/api/models")
        d = next(x for x in m["models"] if x["id"] == "tiny")["download"]
        check(d.get("state") == "running" and 0 < d.get("doneBytes", 0) < d.get("totalBytes", 1) and d.get("speedMBs", 0) > 0,
              "progress shown (%.1f of %.1f MB, %s MB/s)" % (d.get("doneBytes", 0) / 1e6, d.get("totalBytes", 0) / 1e6, d.get("speedMBs")))
        _, r = req(p.port, "/api/models/tiny/pause", body={})
        e = _wait_state(p, "tiny", ("paused",), 15)
        parts = [f for f in os.listdir(folder) if f.endswith(".part")]
        done_at_pause = e["download"].get("doneBytes", 0)
        check(e["download"].get("state") == "paused" and parts, "pause keeps a partial file (%s)" % parts)
        # resume, then kill the panel mid-download (power loss / crash), start it again and resume
        _, r = req(p.port, "/api/models/tiny/download", body={})
        check(r.get("ok"), "resume starts")
        time.sleep(2.0)
        _, m = req(p.port, "/api/models")
        d = next(x for x in m["models"] if x["id"] == "tiny")["download"]
        check(d.get("doneBytes", 0) > done_at_pause, "resume continues from the partial file (%d > %d bytes)" %
              (d.get("doneBytes", 0), done_at_pause))
        p.stop(kill=True)
        check(p.start(), "panel restarts after a kill during the download")
        _, m = req(p.port, "/api/models")
        d = next(x for x in m["models"] if x["id"] == "tiny")["download"]
        check(d.get("state") == "paused", "after the crash the download shows as paused (%s)" % d.get("state"))
        _, r = req(p.port, "/api/models/tiny/download", body={})
        e = _wait_state(p, "tiny", ("done", "error"), 120)
        check(e["download"].get("state") == "done" and e["ready"], "download completes after crash + resume (%s)" %
              (e["download"].get("error") or "ok"))
        bad = _verify_files(folder)
        check(not bad, "every file matches the hub's SHA-256 / blob hash (9 files)%s" % (": %s" % bad if bad else ""))
        check(not [f for f in os.listdir(folder) if f.endswith(".part")], "no partial files left")
        check(e["active"], "the downloaded model is the one in use for its launcher slot")
        _, r = req(p.port, "/api/models/tiny/download", body={})
        check(not r.get("ok") and "already downloaded" in r.get("error", ""), "second download refused: already there")
        # model update: pretend the saved revision is older and one file changed on the hub
        dl = json.load(open(os.path.join(p.data, "downloads.json")))
        dl["tiny"]["revision"] = "0" * 40
        dl["tiny"]["files"]["config.json"]["blob"] = "0" * 40
        json.dump(dl, open(os.path.join(p.data, "downloads.json"), "w"))
        out = subprocess.run([py, "-c", "import sys,json; sys.path.insert(0, sys.argv[1]); from qepanel import downloads; "
                              "print(json.dumps(downloads.check_update('tiny')))", os.path.join(HERE, "..", "payload", "panel")],
                             capture_output=True, text=True, env=dict(os.environ, QE_PANEL_DATA=p.data))
        rev, size = json.loads(out.stdout)
        check(rev and rev != "0" * 40 and size == 807, "update check: newer revision found, download size = the changed file "
              "(%s bytes)" % size)
        mtime_big = os.path.getmtime(os.path.join(folder, "tf_model.h5"))
        _, r = req(p.port, "/api/models/tiny/update", body={})
        e = _wait_state(p, "tiny", ("done", "error"), 60)
        dl = json.load(open(os.path.join(p.data, "downloads.json")))
        check(e["download"].get("state") == "done" and dl["tiny"]["revision"] == rev and
              os.path.getmtime(os.path.join(folder, "tf_model.h5")) == mtime_big,
              "model update: only the changed file fetched, revision saved")
        # cancel + discard of a fresh download removes its files
        _, r = req(p.port, "/api/models/tiny/delete", body={})
        check(r.get("ok") and not os.path.exists(folder), "delete removes the model folder")
        _, r = req(p.port, "/api/models/tiny/download", body={})
        time.sleep(1.5)
        _, r = req(p.port, "/api/models/tiny/cancel", body={})
        time.sleep(0.5)
        _, m = req(p.port, "/api/models")
        e = next(x for x in m["models"] if x["id"] == "tiny")
        check(r.get("ok") and not e["download"] and not os.path.exists(folder), "cancel discards the partial download")
    finally:
        p.stop()
    # disk-space check before the start
    env2 = {"QE_PANEL_CATALOG": _catalog(work, size_gb=500.0)}
    p = Panel(py, work, "dl-disk", probe="win_low_disk", env=env2)
    p.start({"modelsDir": models, "updateChecks": False})
    try:
        _, m = req(p.port, "/api/models")
        e = next(x for x in m["models"] if x["id"] == "tiny")
        check(not e["runnable"] and "Not enough disk space" in e["reason"], "low disk: the model is greyed out with the "
              "space it needs (%s)" % e["reason"][:80])
        _, r = req(p.port, "/api/models/tiny/download", body={})
        check(not r.get("ok") and "disk" in r.get("error", ""), "low disk: download refused before it starts")
    finally:
        p.stop()


# ---------------------------------------------------------------- updates
def test_updates(py, work):
    print("== engine update check + installer download against a stand-in GitHub API")
    gh = os.path.join(work, "gh")
    os.makedirs(gh, exist_ok=True)
    port = free_port()
    blob = os.urandom(300000)
    name = "QEngine-9.9.9-win-x64-setup.exe"
    open(os.path.join(gh, name), "wb").write(blob)
    open(os.path.join(gh, "QEngine-9.9.9-win-x64.sha256"), "w").write(
        "%s  QEngine-9.9.9-win-x64.zip\n%s  %s\n" % ("a" * 64, hashlib.sha256(blob).hexdigest(), name))
    base = "http://127.0.0.1:%d" % port

    def rel(tag, assets):
        json.dump({"tag_name": tag, "html_url": "https://example.invalid/r", "body": "## Changes\n- faster\n- **new** panel",
                   "assets": [{"name": a, "size": 300000, "browser_download_url": base + "/files/" + a} for a in assets]},
                  open(os.path.join(gh, "latest.json"), "w"))
    rel("v9.9.9", [name, "QEngine-9.9.9-win-x64.sha256", "QEngine-9.9.9-win-x64.zip"])
    stub = subprocess.Popen([sys.executable, os.path.join(HERE, "stub_openai.py"), "--port", str(port), "--github", gh])
    p = Panel(py, work, "upd", probe="win_3x3090", env={"QE_PANEL_GITHUB_API": base, "QE_PANEL_NO_RUN_INSTALLER": "1"})
    try:
        time.sleep(0.5)
        check(p.start({"modelsDir": os.path.join(work, "models-upd")}), "panel starts")
        _, u = req(p.port, "/api/updates/check", body={})
        e = u.get("engine", {})
        check(e.get("newer") and e.get("latest") == "9.9.9" and e.get("current") == "1.7.4" and "faster" in e.get("notes", ""),
              "newer release found with notes (9.9.9 > 1.7.4)")
        _, r = req(p.port, "/api/updates/install", body={})
        t0 = time.time()
        while time.time() - t0 < 20:
            _, u = req(p.port, "/api/updates")
            if u["installer"]["state"] in ("verified", "error"):
                break
            time.sleep(0.3)
        check(u["installer"]["state"] == "verified", "installer downloaded and its SHA-256 verified (%s)" % u["installer"].get("error"))
        # a tampered installer is refused
        open(os.path.join(gh, name), "wb").write(blob[:-1] + b"x")
        _, r = req(p.port, "/api/updates/install", body={})
        t0 = time.time()
        while time.time() - t0 < 20:
            _, u = req(p.port, "/api/updates")
            if u["installer"]["state"] in ("verified", "error"):
                break
            time.sleep(0.3)
        check(u["installer"]["state"] == "error" and "SHA-256" in u["installer"]["error"], "tampered installer refused")
        rel("v1.7.4", [])
        _, u = req(p.port, "/api/updates/check", body={})
        check(not u["engine"]["newer"], "same version: no update banner")
        rel("v9.9.10", ["QEngine-9.9.10-win-x64.zip"])
        _, u = req(p.port, "/api/updates/check", body={})
        check(not u["engine"]["newer"], "release without a Windows installer: no banner")
        # pre-release tags: a stable install never sees a preview; a preview install sees later previews and the
        # stable release it leads to (latest = the newest stable, the list includes previews)
        def entry(tag, pre, win=True):
            v = tag.lstrip("v")
            names = ["QEngine-%s-win-x64-setup.exe" % v, "QEngine-%s-win-x64.sha256" % v] if win else []
            return {"tag_name": tag, "prerelease": pre, "draft": False, "html_url": "https://example.invalid/" + tag,
                    "body": "notes " + tag, "assets": [{"name": a, "size": 1000, "browser_download_url": base + "/files/" + a}
                                                       for a in names]}
        relfile, verfile = os.path.join(gh, "releases.json"), os.path.join(work, "root", "VERSION")

        def releases(rs):
            json.dump(rs, open(relfile, "w"))
        json.dump(entry("v1.7.4", False, win=False), open(os.path.join(gh, "latest.json"), "w"))
        releases([entry("v2.0-preview.1", True), entry("v1.7.4", False, win=False)])
        _, u = req(p.port, "/api/updates/check", body={})
        check(not u["engine"]["newer"], "stable 1.7.4 install: a 2.0 preview is not offered (latest = 1.7.4)")
        try:
            open(verfile, "w").write("2.0-preview.1\n")
            _, u = req(p.port, "/api/updates/check", body={})
            check(not u["engine"]["newer"] and u["engine"]["current"] == "2.0-preview.1",
                  "2.0-preview.1 install, newest = itself: no banner")
            releases([entry("v2.0-preview.2", True), entry("v2.0-preview.1", True), entry("v1.7.4", False, win=False)])
            _, u = req(p.port, "/api/updates/check", body={})
            check(u["engine"]["newer"] and u["engine"]["latest"] == "2.0-preview.2", "2.0-preview.1 install: 2.0-preview.2 offered")
            releases([entry("v2.0-preview.10", True, win=False), entry("v2.0-preview.2", True), entry("v2.0", False),
                      entry("v2.0-preview.1", True)])
            json.dump(entry("v2.0", False), open(os.path.join(gh, "latest.json"), "w"))
            _, u = req(p.port, "/api/updates/check", body={})
            check(u["engine"]["newer"] and u["engine"]["latest"] == "2.0" and not u["engine"]["prerelease"],
                  "2.0-preview.1 install: stable 2.0 offered over the previews (got %s)" % u["engine"].get("latest"))
            open(verfile, "w").write("2.0\n")
            releases([entry("v2.1-preview.1", True), entry("v2.0", False)])
            _, u = req(p.port, "/api/updates/check", body={})
            check(not u["engine"]["newer"], "stable 2.0 install: a 2.1 preview is not offered")
        finally:
            open(verfile, "w").write("1.7.4\n")
            os.remove(relfile)
    finally:
        p.stop()
        stub.terminate()
        stub.wait(5)


# ---------------------------------------------------------------- server + chat through llama-swap
def test_server_chat(py, work, llama_swap):
    print("== server start / status / chat streaming / stop / logs through llama-swap + a stand-in model server")
    swap_port = free_port()
    metrics_port = free_port()
    state = os.path.join(work, "stub-state")
    os.makedirs(state, exist_ok=True)
    cfg = os.path.join(work, "swap.yaml")
    stub = os.path.join(HERE, "stub_openai.py")
    with open(cfg, "w") as f:
        f.write("healthCheckTimeout: 60\nmodels:\n")
        for prof in ("stub-262k",):
            f.write("  %s:\n    cmd: %s %s --port ${PORT} --served-name %s --delay 0.05 --state-dir %s --metrics-port %d\n"
                    "    aliases: [stub-low-262k, stub-xhigh-262k, stub-off-262k]\n    checkEndpoint: /health\n"
                    % (prof, sys.executable, stub, prof, state, metrics_port))
        oom = os.path.join(work, "oom_server.py")     # a model server that does not fit the card
        open(oom, "w").write("import sys\nprint('qflash: not enough GPU memory: GPU0 has 1.0 GB free', flush=True)\nsys.exit(1)\n")
        f.write("  stub-oom-262k:\n    cmd: %s %s --port ${PORT}\n    checkEndpoint: /health\n" % (sys.executable, oom))
    home = os.path.join(work, "chat-home")      # the panel's ~ (it looks for the model server's log files there)
    os.makedirs(home, exist_ok=True)
    env = {"QE_PANEL_CATALOG": _catalog(work), "QE_PANEL_START_CMD": "%s -config %s -listen 127.0.0.1:%d" %
           (llama_swap, cfg, swap_port), "HOME": home, "USERPROFILE": home}
    models = os.path.join(work, "chat", "models")
    tiny = os.path.join(models, "tiny-random-gpt2")
    os.makedirs(tiny, exist_ok=True)
    open(os.path.join(tiny, "config.json"), "w").write("{}")      # a model 'downloaded by hand'
    open(os.path.join(tiny, "model.safetensors"), "w").write("")  # (its weights: a folder counts by its files)
    p = Panel(py, work, "chat", probe="win_1x3090_display", env=env)
    check(p.start({"modelsDir": models, "updateChecks": False, "listen": "127.0.0.1:%d" % swap_port,
                   "metricsPort": metrics_port}), "panel starts")
    try:
        _, s = req(p.port, "/api/server")
        check(not s["up"] and s["text"] == "Stopped.", "status: Stopped.")
        _, mo = req(p.port, "/api/monitor")
        code, page = req(p.port, "/monitor-dash/", raw=True)
        check(mo["stats"] is None and not mo["serverUp"] and code == 502 and b"Server not running" in page,
              "monitor while stopped: 'Server not running' (HTTP %d)" % code)
        _, r = req(p.port, "/api/server/start", body={})
        t0 = time.time()
        while time.time() - t0 < 40:
            _, s = req(p.port, "/api/server")
            if s["up"] and not s["busy"]:
                break
            time.sleep(0.3)
        check(s["up"] and "No model loaded yet" in s["text"], "start: running (%s)" % s["text"])
        _, cm = req(p.port, "/api/chat/models")
        check([m["id"] for m in cm["models"]] == ["stub-262k"], "chat model list = the ready model's profile")
        # [#112] the user's own config.user.yaml (the launcher runs it instead of the generated config): every profile
        # llama-swap lists is offered, the ones the panel does not know by their ids
        ucfg = os.path.join(p.data, "config.user.yaml")
        open(ucfg, "w").write("# test\n")
        _, cm = req(p.port, "/api/chat/models")
        _, c = req(p.port, "/api/connect")
        os.remove(ucfg)
        oom = next((m for m in cm["models"] if m["id"] == "stub-oom-262k"), {})
        cs = {m["id"]: m for m in c["models"]}
        check([m["id"] for m in cm["models"]] == ["stub-262k", "stub-oom-262k"] and
              oom.get("label") == "stub-oom-262k (config.user.yaml)" and oom.get("efforts") is None and
              cs.get("stub-oom-262k", {}).get("aliases") == {} and cs["stub-262k"]["aliases"].get("low") == "stub-low-262k",
              "[#112] config.user.yaml: its other profiles are offered too (%s)" % [m["label"] for m in cm["models"]])
        # [#129] the same profile described in config.user.yaml: its comment line and Qwen4's thinking levels
        open(ucfg, "w").write("models:\n  stub-oom-262k:\n    # my Qwen4 B, 2 small cards\n    cmd: x\n    env:\n"
                              '      - "QE_LIB=C:/Program Files/QEngine/build/qflash_q35.dll"\n'
                              '      - "QE_EFFORT_BY_MODEL=oom-low=low,oom-xhigh=xhigh,oom-off=none"\n')
        _, cm = req(p.port, "/api/chat/models")
        _, c = req(p.port, "/api/connect")
        os.remove(ucfg)
        oom = next((m for m in cm["models"] if m["id"] == "stub-oom-262k"), {})
        cs = {m["id"]: m for m in c["models"]}
        check(oom.get("label") == "stub-oom-262k - my Qwen4 B, 2 small cards (config.user.yaml)" and
              (oom.get("efforts") or {}).get("default") == "high" and
              cs.get("stub-oom-262k", {}).get("aliases") == {"low": "oom-low", "xhigh": "oom-xhigh", "off": "oom-off"},
              "[#129] config.user.yaml profile: description + thinking levels + aliases (%s, %s)" %
              (oom.get("label"), oom.get("efforts")))
        # [#134] a built-in profile id redefined in config.user.yaml runs what that file says: labelled from the file,
        # not from the model picked on the Models page
        open(ucfg, "w").write("models:\n  stub-262k:\n    # my pinned checkpoint\n    cmd: x\n")
        _, cm = req(p.port, "/api/chat/models")
        os.remove(ucfg)
        st = next((m for m in cm["models"] if m["id"] == "stub-262k"), {})
        check(st.get("label") == "stub-262k - my pinned checkpoint (config.user.yaml)" and st.get("custom"),
              "[#134] built-in id in config.user.yaml: labelled from the file (%s)" % st.get("label"))
        _, cm = req(p.port, "/api/chat/models")
        check([m["id"] for m in cm["models"]] == ["stub-262k"], "without config.user.yaml: only the catalog's profiles")
        _, c = req(p.port, "/api/connect")
        check(c["models"] and c["models"][0]["aliases"].get("low") == "stub-low-262k", "connect: model names + thinking aliases")
        # load before the chat sends (the chat's auto-load): loading -> ready; a model that does not fit: plain error
        _, r = req(p.port, "/api/server/load", body={"model": "stub-262k"})
        t0 = time.time()
        while time.time() - t0 < 40:
            _, s = req(p.port, "/api/server")
            if s["load"]["state"] != "loading":
                break
            time.sleep(0.3)
        check(r["ok"] and s["load"]["state"] == "ready" and any(x["model"] == "stub-262k" and x["state"] == "ready"
                                                               for x in s["running"]), "load: ready (%s)" % s["load"])
        _, r = req(p.port, "/api/server/load", body={"model": "stub-oom-262k"})
        t0 = time.time()
        while time.time() - t0 < 40:
            _, s = req(p.port, "/api/server")
            if s["load"]["state"] != "loading":
                break
            time.sleep(0.3)
        check(s["load"]["state"] == "error" and "memory" in s["load"]["explain"] and s["up"],
              "load of a model that does not fit: plain error (%s)" % s["load"]["explain"])
        # streaming chat through the panel's /v1 pass-through
        body = json.dumps({"model": "stub-262k", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        rq = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % p.port, data=body,
                                    headers={"Content-Type": "application/json", "X-QEngine-Panel": "1"})
        t0 = time.time()
        first, chunks, text, think, usage = None, 0, "", "", None
        with urllib.request.urlopen(rq, timeout=120) as resp:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                usage = j.get("usage") or usage
                if not j["choices"]:
                    continue
                d = j["choices"][0]["delta"]
                if first is None:
                    first = time.time() - t0
                chunks += 1
                text += d.get("content") or ""
                think += d.get("reasoning_content") or ""
        total = time.time() - t0
        check(chunks > 20 and "```python" in text and think and first < total * 0.8,
              "chat streams (%d chunks, first after %.2f s of %.2f s, code block + thinking)" % (chunks, first, total))
        check(usage and usage["completion_tokens"] > 0, "usage chunk at the end of the stream passes through (%s)" % usage)
        _, s = req(p.port, "/api/server")
        check(any(r["model"] == "stub-262k" and r["state"] == "ready" for r in s["running"]) and "Model ready" in s["text"],
              "status names the loaded model (%s)" % s["text"])
        # monitor: the model server's own dashboard + stats through the panel, live line in the status
        _, mo = req(p.port, "/api/monitor")
        st = mo.get("stats") or {}
        check(st.get("session", {}).get("gen_tokens", 0) > 0 and st["session"]["requests"] >= 1 and "rate" in st and
              "engine" in st and st["gpus"], "monitor: stats of the loaded model (%s generated tokens)" %
              st.get("session", {}).get("gen_tokens"))
        code, page = req(p.port, "/monitor-dash/?lang=en", raw=True)
        check(code == 200 and b'<html lang="en">' in page and b"connecting" in page and b"api/stream" in page and
              b'id="lang"' not in page, "monitor: the server's dashboard.html passes through, English only")
        code, j = req(p.port, "/monitor-dash/api/stats")
        check(code == 200 and "jobs" in j, "monitor: dashboard api/stats through the panel")
        code, _ = req(p.port, "/monitor-dash/metrics", raw=True)
        check(code == 404, "monitor: only the dashboard paths are passed through (%d)" % code)
        live_rq = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % p.port, data=json.dumps(
            {"model": "stub-262k", "messages": [{"role": "user", "content": "long"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json", "X-QEngine-Panel": "1"})
        lr = urllib.request.urlopen(live_rq, timeout=60)
        for _ in range(30):
            lr.readline()
        _, s = req(p.port, "/api/server")
        _, mo = req(p.port, "/api/monitor")
        check((s.get("live") or {}).get("active") == 1 and len(mo["stats"]["jobs"]) == 1 and mo["stats"]["engine"]["slots"],
              "live line while writing: %s" % s.get("live"))
        lr.close()
        r1 = urllib.request.Request("http://127.0.0.1:%d/monitor-dash/api/reset" % p.port, data=b"", method="POST")
        try:
            urllib.request.urlopen(r1, timeout=5)
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        r2 = urllib.request.Request("http://127.0.0.1:%d/monitor-dash/api/reset" % p.port, data=b"", method="POST",
                                    headers={"Origin": "http://evil.example"})
        try:
            urllib.request.urlopen(r2, timeout=5)
            code2 = 200
        except urllib.error.HTTPError as e:
            code2 = e.code
        r3 = urllib.request.Request("http://127.0.0.1:%d/monitor-dash/api/reset" % p.port, data=b"", method="POST",
                                    headers={"Origin": "http://127.0.0.1:%d" % p.port})
        with urllib.request.urlopen(r3, timeout=5) as resp:
            code3 = resp.status
        _, mo = req(p.port, "/api/monitor")
        check(code == 403 and code2 == 403 and code3 == 200 and os.path.exists(os.path.join(state, "reset")) and
              mo["stats"]["session"]["requests"] == 0,
              "dashboard reset: only from the panel's own page (no Origin %d, foreign %d, own %d), counters cleared" %
              (code, code2, code3))
        # Stop: the client closes the stream; the model server sees the disconnect
        body = json.dumps({"model": "stub-262k", "messages": [{"role": "user", "content": "long"}], "stream": True}).encode()
        rq = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % p.port, data=body,
                                    headers={"Content-Type": "application/json", "X-QEngine-Panel": "1"})
        resp = urllib.request.urlopen(rq, timeout=60)
        for _ in range(5):
            resp.readline()
        resp.close()
        time.sleep(3)
        check(os.path.exists(os.path.join(state, "aborted")), "stop: the model server sees the closed stream")
        # [#118] the model server's output: llama-swap's upstream stream and the server's own log file (logtee)
        sdir = os.path.join(home, ".cache", "qengine", "logs")
        os.makedirs(sdir, exist_ok=True)
        open(os.path.join(sdir, "stub-old.log"), "w").write("old run\n")
        time.sleep(0.05)
        open(os.path.join(sdir, "stub-262k.log"), "w").write("2026-12-10 12:00:00.000 [qflash] persistent log line\n")
        _, lg = req(p.port, "/api/server/logs")
        check(lg["parts"] and any(x["text"] for x in lg["parts"]), "logs: %d part(s) (%s)" %
              (len(lg["parts"]), ", ".join(os.path.basename(x["name"]) for x in lg["parts"])))
        live = next((x for x in lg["parts"] if x["name"].startswith("model server")), {})
        check("[stub] model server stub-262k ready" in live.get("text", "") and "stub-262k" in live.get("name", ""),
              "[#118] logs: the model server's output (%s, %d chars)" % (live.get("name"), len(live.get("text", ""))))
        files = [x for x in lg["parts"] if x["name"].endswith(".log") and os.path.dirname(x["name"]) == sdir]
        check(len(files) == 1 and files[0]["name"].endswith("stub-262k.log") and "persistent log line" in files[0]["text"],
              "[#118] logs: the newest model server log file (%s)" % [os.path.basename(x["name"]) for x in files])
        _, r = req(p.port, "/api/models/tiny/delete", body={})
        check(not r.get("ok") and "Stop the server" in r.get("error", ""), "delete refused while the model is loaded")
        _, r = req(p.port, "/api/server/stop", body={})
        t0 = time.time()
        while time.time() - t0 < 20:
            _, s = req(p.port, "/api/server")
            if not s["up"] and not s["busy"]:
                break
            time.sleep(0.3)
        check(not s["up"], "stop: stopped")
        code, j = req(p.port, "/v1/chat/completions", body={"model": "stub-262k", "messages": []})
        check(code == 502 and "not running" in json.dumps(j), "chat while stopped: plain message (HTTP %d)" % code)
        # a port taken by another program: plain explanation
        blocker = socket.socket()
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", swap_port))
        blocker.listen(1)
        _, r = req(p.port, "/api/server/start", body={})
        t0 = time.time()
        while time.time() - t0 < 40:
            _, s = req(p.port, "/api/server")
            if not s["busy"]:
                break
            time.sleep(0.3)
        blocker.close()
        check(not s["last"]["ok"] and "port" in s["last"]["explain"].lower(),
              "port in use: start fails with a plain explanation (%s)" % s["last"]["explain"])
    finally:
        req(p.port, "/api/server/stop", body={})
        time.sleep(1)
        p.stop()


def test_aliases(py, work):
    """A model already on disk under another name (the HF repo name or a docs --local-dir name) is found by its files and
    used; a folder with only config.json (no weights) is not taken for the model; downloads keep the primary name."""
    print("== model folders under other names (aliases)")
    mdir = os.path.join(work, "models-alias")
    fn = os.path.join(mdir, "Qwen3.8-Flash-Next-QEngine")          # the HF repo name (a real Windows box)
    os.makedirs(fn)
    for n in ("config.json", "model.safetensors.index.json"):
        open(os.path.join(fn, n), "w").write("{}")
    q4 = os.path.join(mdir, "Qwen4-35B-A3B-KF4-DenseINT8-QEngine")  # half a model: config only
    os.makedirs(q4)
    open(os.path.join(q4, "config.json"), "w").write("{}")
    m5 = os.path.join(mdir, "NemoChonk-Nano-95B-A7B-Preview")        # Mistral's own layout: no config.json
    os.makedirs(m5)
    for n in ("params.json", "tekken.json", "consolidated-00001-of-00004.safetensors"):
        open(os.path.join(m5, n), "w").write("{}")
    sys.path.insert(0, os.path.dirname(PANEL))
    from qepanel import app            # noqa: E402
    shards = ["consolidated-%05d-of-00004.safetensors" % i for i in range(1, 5)]
    idx = os.path.join(m5, "consolidated.safetensors.index.json")
    open(idx, "w").write(json.dumps({"weight_map": {"t%d" % i: s for i, s in enumerate(shards)}}))
    check(not app.looks_like_model(m5), "Mistral 5 with 1 of 4 shards (an interrupted download) is not a model")
    for s in shards:
        open(os.path.join(m5, s), "w").write("{}")
    check(app.looks_like_model(m5), "Mistral 5 with 4 of 4 shards is a model")
    p = Panel(py, work, "alias", probe="win_3x3090")
    check(p.start({"modelsDir": mdir}), "panel starts")
    try:
        _, m = req(p.port, "/api/models")
        by = {e["id"]: e for e in m["models"]}
        f = by["qwen3.8-flash-next"]
        check(f["download"].get("state") == "present" and os.path.normpath(f["path"]) == os.path.normpath(fn),
              "Flash-Next found under the HF repo name %s (state %s)" % (os.path.basename(fn), f["download"].get("state")))
        check(by["qwen4-akf"]["download"].get("state") != "present", "config.json without weights is not a model")
        e = by["mistral-5-nano"]
        check(e["download"].get("state") == "present" and os.path.normpath(e["path"]) == os.path.normpath(m5),
              "Mistral 5 (params.json + tekken.json, no config.json) found on disk (state %s)" % e["download"].get("state"))
        os.remove(os.path.join(m5, "tekken.json"))
        _, m = req(p.port, "/api/models")
        check(next(x for x in m["models"] if x["id"] == "mistral-5-nano")["download"].get("state") != "present",
              "params.json without tekken.json is not a model")
        got = (json.load(open(os.path.join(p.data, "settings.json"))).get("models") or {}).get("MODEL_FN", "")
        check(os.path.normpath(got) == os.path.normpath(fn), "the launcher slot MODEL_FN points at that folder (%s)" % got)
    finally:
        p.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--llama-swap", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--work", default="")
    a = ap.parse_args()
    work = a.work or os.path.join(os.environ.get("TMPDIR", "/tmp"), "qe-panel-test")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "root"))
    open(os.path.join(work, "root", "VERSION"), "w").write("1.7.4\n")
    only = set(filter(None, a.only.split(",")))
    run = lambda n: not only or n in only     # noqa: E731
    if run("units"):
        test_units(work)
    if run("scenarios"):
        test_scenarios(a.python, work)
    if run("pages"):
        test_pages(a.python, work)
    if run("aliases"):
        test_aliases(a.python, work)
    if run("downloads"):
        test_downloads(a.python, work)
    if run("updates"):
        test_updates(a.python, work)
    if run("chat"):
        if a.llama_swap:
            test_server_chat(a.python, work, a.llama_swap)
        else:
            print("== server / chat: SKIP (no --llama-swap)")
    n_ok = sum(1 for ok, _ in results if ok)
    print("%d of %d passed" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
