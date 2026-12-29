"""A made-up computer for the setup wizard: everything is real but the cards, the downloads, the installers, the compilers and the engine.

  python3 tests/setup_fake.py 2x24:64 [--fresh] [options of start.sh]     talk to the wizard as on that computer (CARDSxGB:RAM; nothing outside a temporary folder changes)
  python3 tests/setup_fake.py 2x24:64 --build                             the questions of ./build.sh

It makes a folder that looks like QEngine: links to tools, server and src, the real server/run.sh; a build.sh that writes an empty library; and as Python of the server
this file, which reads the command line with the server's own parse_args, writes the file of the last start and answers /health. test_setup_wizard.py uses the same."""
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(HERE)
CONFIG = {"qwen27": {"model_type": "qwen3_5", "vocab_size": 1000, "max_position_embeddings": 1048576}, "flash": {"model_type": "qwen4_exp", "vocab_size": 1000}, "qwen4": {"model_type": "qwen4_moe", "vocab_size": 1000},
          "glm": {"model_type": "glm5_next", "vocab_size": 1000}, "gpt-oss": {"model_type": "gpt_oss", "vocab_size": 1000, "max_position_embeddings": 131072},
          "inkling": {"model_type": "inkling2_loop", "text_config": {"vocab_size": 1000, "model_max_length": 1048576}}, "glimmer": {"model_type": "muse_glimmer", "text_config": {"max_position_embeddings": 1048576}}}
NAMES = {8: "RTX 3070", 12: "RTX 3060", 16: "RTX 3080 Ti", 24: "RTX 3090", 32: "RTX 5090"}


def machine(text, fresh=True, arch=None, used=0.9, tools=True):
    """hw.detect() of CARDSxGB:RAM; the last card draws the screen. used: GB in use on it"""
    n, gb, ram = (int(x) for x in re.fullmatch(r"(\d)x(\d+):(\d+)", text).groups())
    arch = arch or ("12.0" if gb == 32 else "8.6")
    cards = [dict(index=i, name=NAMES.get(gb, f"{gb} GB card"), arch=arch, total_mb=gb * 1024, free_mb=int(gb * 1024 - (used if i == n - 1 else 0.3) * 1e9 / 1048576), display=i == n - 1, sms={8: 46, 12: 28, 16: 80, 24: 82, 32: 170}.get(gb)) for i in range(n)]
    t = {k: {"path": f"/usr/bin/{k}", "version": v} for k, v in (("nvcc", "13.1"), ("gxx", "14.2.0"), ("cmake", "3.31.0"), ("ninja", "1.12"), ("git", "2.50"))}
    if not tools:
        t = dict.fromkeys(t)
    return dict(cards=cards, driver="615.71.09", cuda="13.4", nvidia=True, ram_total_gb=ram * 0.98, ram_free_gb=ram * 0.8, tools={**t, "python": {"path": sys.executable, "version": "3.12.0"}},
                distro=dict(id="ubuntu", version="24.04", name="Ubuntu 24.04 LTS", like=["debian"]), wsl=False)


def tensors(path):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 2) + b"{}")


def model(key, e, folder):
    """small files that the server takes for this model"""
    d = os.path.join(folder, e["sub"]) if e.get("sub") else folder
    os.makedirs(d, exist_ok=True)

    def put(where, name, data):
        with open(os.path.join(where, name), "w") as f:
            json.dump(data, f)
    if key == "deepseek":
        def s(x): return struct.pack("<Q", len(x)) + x
        with open(d + "/x-00001-of-00001.gguf", "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + s(b"general.architecture") + struct.pack("<I", 8) + s(b"deepseek41") + s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s(b"a") + s(b"b"))
    elif key == "mistral5":
        put(d, "params.json", {"gdp": {}, "vocab_size": 1000, "max_position_embeddings": 1048576})
        put(d, "tekken.json", {})
        tensors(d + "/consolidated.safetensors")
    else:
        put(d, "config.json", CONFIG[key])
        put(d, "tokenizer.json", {})
        tensors(d + "/model.safetensors")
    for w in e.get("with") or []:
        to = folder + w["suffix"] if w.get("suffix") else folder
        os.makedirs(to, exist_ok=True)
        if w.get("suffix"):
            put(to, "config.json", {"architectures": ["DFlash2DraftModel"]})
        for n in w.get("include") or ["model.safetensors"]:
            tensors(os.path.join(to, n))


def tree(top, cards):
    """the folder that looks like QEngine; -> its path"""
    root = os.path.join(top, "QEngine")
    os.makedirs(root + "/vectors")
    for x in ("tools", "server", "src", "VERSION", "tests"):
        os.symlink(os.path.join(REAL, x), os.path.join(root, x))
    for x in os.listdir(REAL + "/vectors"):
        shutil.copy(os.path.join(REAL, "vectors", x), root + "/vectors")
    with open(root + "/build.sh", "w") as f:
        f.write(f'''#!/bin/bash
echo "build.sh $*" >> "$QE_FAKE/journal"
echo "Muster (sm_86): 3 steps"
[ ! -f "$QE_FAKE/slow-build" ] || {{ echo building; sleep 60; }}
[ ! -f "$QE_FAKE/bad-build" ] || {{ echo "FAILED: engine.cu (exit code 1)"; exit 1; }}
for i in 1 2 3; do echo "[$i/3] step $i"; done
{sys.executable} - "$@" <<'P'
import json, os, sys
m = json.load(open("tools/setup/capabilities.json"))["models"]
for x in m.values():
    if x["build"] in sys.argv[1:]:
        os.makedirs(os.path.dirname(x["lib"]), exist_ok=True)
        open(x["lib"], "w").close()
P
''')
    os.makedirs(top + "/bin")
    for name, text in (("nvidia-smi", "for i in $(seq 0 %d); do echo \"GPU $i: card\"; done" % (cards - 1)), ("python", f'exec {sys.executable} {os.path.abspath(__file__)} --server "$@"')):
        with open(os.path.join(top, "bin", name), "w") as f:
            f.write("#!/bin/bash\n" + text + "\n")
        os.chmod(os.path.join(top, "bin", name), 0o755)
    os.makedirs(top + "/home")
    return root


def env_of(top, root):
    keep = {k: v for k, v in os.environ.items() if k in ("LANG", "LC_ALL", "USER", "TERM", "NO_COLOR")}
    return {**keep, "HOME": top + "/home", "PATH": top + "/bin:/usr/bin:/bin", "PYTHON": top + "/bin/python", "QE_FAKE": top, "QE_FROM": root, "PYTHONDONTWRITEBYTECODE": "1", "QE_LIB": os.path.abspath(__file__)}


def journal(text):
    with open(os.path.join(os.environ["QE_FAKE"], "journal"), "a") as f:
        f.write(text + "\n")


def has(flag):
    return os.path.exists(os.path.join(os.environ["QE_FAKE"], flag))


def once(flag):
    p = os.path.join(os.environ["QE_FAKE"], flag)
    if os.path.exists(p):
        os.remove(p)
        return True
    return False


# ------------------------------------------------------------------------------------------------ in the wizard's process
def wizard(args):
    """stand-ins for everything that touches the computer, then the real wizard. The computer is $QE_FAKE/machine.json"""
    sys.path.insert(0, os.getcwd())
    from tools.setup import choices, hub, hw, prereq, report, wizard as w

    def load():
        with open(os.path.join(os.environ["QE_FAKE"], "machine.json")) as f:
            return json.load(f)
    hw.detect, hw.tools = load, lambda extra=(): load()["tools"]
    report.links = lambda: {(a["index"], b["index"]): (has("p2p"), "PHB") for a in load()["cards"] for b in load()["cards"] if a != b}
    report.short = lambda: [("Driver", "615.71.09"), ("Slots", "PCIe 4.0 x16")] + ([("P2P", "yes, the cards exchange data directly" if has("p2p") else "no, the cards exchange data through RAM (works too, a little slower)")] if len(load()["cards"]) > 1 else [])
    report.cards = lambda: [{"index": str(c["index"]), "name": "NVIDIA GeForce " + c["name"], "memory.total": str(c["total_mb"]), "driver_version": "615.71.09", "compute_cap": c["arch"], "pcie.link.gen.max": "4", "pcie.link.width.current": "16",
                             "display_active": "Enabled" if c["display"] else "Disabled"} for c in load()["cards"]]
    report.text = lambda *a, **k: "### Hardware report\n\nmade up"
    choices.drives = lambda: [(900.0, os.environ["QE_FAKE"] + "/big")]
    hub.free_bytes = lambda folder: 900e9 if "/big" in os.path.abspath(folder) else 10e9 if has("full-disk") else 800e9

    def download(e, folder, progress=None, stop=None):
        folder = hub.top(e, folder)
        journal(f"download {e['hfRepo']} {folder}")
        os.makedirs(folder, exist_ok=True)
        if once("bad-download"):
            raise hub.Problem("No connection to Hugging Face (made up). Check the internet connection, then start the download again.")
        n = 200 if has("slow-download") else 10
        for i in range(n):
            progress(e["sizeGB"] * 1e9 * i / n, e["sizeGB"] * 1e9, "model.safetensors")
            if has("slow-download"):
                time.sleep(0.05)
        key = next(k for k, m in choices.MODELS.items() if m["build"] == e["engine"])
        model(key, e, folder)
        progress(e["sizeGB"] * 1e9, e["sizeGB"] * 1e9, "")
        return dict(hub.state(e, folder, online=False), fetched=5, kept=0)

    def images(e, folder, progress=None):
        journal("download images")
        s = hub.images_state(e, folder)
        os.makedirs(s["folder"], exist_ok=True)
        tensors(os.path.join(s["folder"], e["images"]["file"]))
        return hub.images_state(e, folder)

    def network(*a, **k):
        raise AssertionError("a test must not use the network: " + str(a[:1]))
    def offline(*a, **k):
        journal("asked the hub")
        raise OSError("no network in a test")
    hub.download, hub.download_images, hub._open, hub.remote_files = download, images, network, offline

    def fetch(url, final, meta, *a, **k):
        journal("fetch " + url)
        open(final, "w").close()
        return True
    hub.fetch, prereq._length = fetch, lambda url: 1

    def installed(*names):
        pc = load()
        for n in names:
            pc["tools"][n] = {"path": "/usr/bin/" + n, "version": {"nvcc": "13.1", "gxx": "14.2.0", "cmake": "4.5.2", "ninja": "1.13.2"}[n]}
        with open(os.path.join(os.environ["QE_FAKE"], "machine.json"), "w") as f:
            json.dump(pc, f)

    def cuda(folder, progress, engine):
        journal(f"install_cuda {engine}")
        for i in range(5):
            progress(i * 2e8, 1e9, "cuda_nvcc")
        installed("nvcc")
    prereq.install_cuda, prereq.has_blas = cuda, lambda nvcc: True
    prereq.install_tools = lambda say=None: (journal("install_tools"), installed("cmake", "ninja"))
    prereq.run = lambda line: (journal("run " + line), installed("gxx"), True)[2]
    prereq.has_torch = lambda: has("torch")

    def torch(pc, say=None):
        journal("install_torch")
        say("Collecting torch")
        open(os.path.join(os.environ["QE_FAKE"], "torch"), "w").close()
    prereq.install_torch = torch
    w.port_busy = lambda port, host="127.0.0.1": has(f"busy-{port}")
    sys.argv = ["start.sh", *args]
    w.main()


# ------------------------------------------------------------------------------------------------ in the server's process
def server(argv):
    """python server/app.py ...: the real command line and the real file of the start, no engine"""
    import types
    sys.path.insert(0, REAL + "/server")
    sys.modules.setdefault("pynvml", types.ModuleType("pynvml"))
    import contextlib
    import io
    from core import args as A, options, replica, start_file as S
    pc = json.load(open(os.path.join(os.environ["QE_FAKE"], "machine.json")))
    replica.gpu_info = lambda fresh=False: ({str(c["index"]): {"total": float(c["total_mb"]), "used": float(c["total_mb"] - c["free_mb"]), "name": c["name"], "uuid": f"u{c['index']}"} for c in pc["cards"]}, {}, "")
    used = json.load(open(os.environ["QE_FAKE"] + "/used")) if has("used") else []     # (GB of every card that the engine takes; none: nvidia-smi does not say)
    S.cards_now = lambda *a: [dict(card=int(i), name="card", used_gb=v, free_gb=round((pc["cards"][int(i)]["free_mb"] + 400) * 1048576 / 1e9 - v, 1), total_gb=round(pc["cards"][int(i)]["total_mb"] * 1048576 / 1e9, 1)) for i, v in used]
    if any(os.path.isfile(x + "/x-00001-of-00001.gguf") for x in argv):
        os.environ["QE_DSV4_LIB"] = os.path.abspath(__file__)
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            a = A.parse_args(argv[1:])
    except SystemExit as ex:
        journal("server " + json.dumps({"argv": argv[1:], "refused": str(ex.code) + err.getvalue()}))
        S.failed(str(ex.code) if isinstance(ex.code, str) else err.getvalue())
        print(ex.code if isinstance(ex.code, str) else err.getvalue(), flush=True)
        sys.exit(2)
    with open(REAL + "/VERSION") as f:
        S.begin(a, f.read().strip(), "0123abc")
    print("[qflash] host RAM plan: made up\nengine: loading", flush=True)
    if has("slow-start"):
        time.sleep(60)
    if has("bad-start"):
        S.failed("Not enough memory on card 0: 21.0 GB are needed, 3.1 GB are free")
        print("Not enough memory on card 0", flush=True)
        sys.exit(1)
    took = {"context": int(a.max_ctx) // (2 if has("less") else 1), "pool_tokens": getattr(a.given.get("kv_pool"), "tokens", 0) or (int(open(os.path.join(os.environ["QE_FAKE"], "pool")).read()) if has("pool") else 1000000), "max_seqs": 8,
            "kv_place": "RAM" if options.Ctx(options.key_of(a.profile), os.environ, a).kv_ram() else "cards"}
    if has("pool"):
        with open(REAL + "/tools/setup/capabilities.json") as f:
            took["context"] = min(took["context"], took["pool_tokens"], json.load(f)["models"][options.key_of(a.profile)]["can"]["ctx"]["max"])
    t = S.ready(took, [os.getpid()], wait=0)
    t.join()
    d = json.load(open(os.path.expanduser("~/.cache/qengine/last-start.json")))
    journal("server " + json.dumps({"argv": argv[1:], "ignored": [x for x in a.ignored_start], "note": os.environ.get("QE_SETUP_NOTE"), "settings": d["settings"], "max_ctx": a.max_ctx}))
    print(f"[server] ready: model {a.served_name}, context {a.max_ctx}, max seats 8, kv vram, listening on {a.host}:{a.port}", flush=True)
    if has("dies"):
        time.sleep(0.5)
        print("engine: a fault", flush=True)
        os._exit(70)
    signal.signal(signal.SIGINT, lambda *x: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *x: sys.exit(0))
    try:
        while True:
            time.sleep(1)
    except SystemExit:
        journal("server ended cleanly")
        raise


def make(text, **kw):
    top = os.path.realpath(tempfile.mkdtemp(prefix="qe_setup_"))
    pc = machine(text, **kw)
    root = tree(top, len(pc["cards"]))
    with open(top + "/machine.json", "w") as f:
        json.dump(pc, f)
    return top, root


if __name__ == "__main__":
    if sys.argv[1:2] == ["--server"]:
        server(sys.argv[2:])
    elif sys.argv[1:2] == ["--wizard"]:
        wizard(sys.argv[2:])
    elif len(sys.argv) < 2 or not re.fullmatch(r"\dx\d+:\d+", sys.argv[1]):
        sys.exit(__doc__)
    else:
        rest = [x for x in sys.argv[2:] if x != "--fresh"]
        top_, root_ = make(sys.argv[1], tools="--fresh" not in sys.argv)
        try:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--wizard", *rest], cwd=root_, env={**env_of(top_, root_), "PYTHON": top_ + "/bin/python"})
        except KeyboardInterrupt:
            pass
        finally:
            shutil.rmtree(top_, ignore_errors=True)
