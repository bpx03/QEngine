"""What a person meets who sets QEngine up by hand: build.sh, server/run.sh, the model's folder, Glimmer's assistant, the page at /.
No GPU, no model, no compiler. Run: python3 tests/test_setup_by_hand.py"""
import json
import os
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "server"), ROOT]
bad = 0


def check(what, ok, more=""):
    global bad
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else f": {more}"))
    bad += not ok


T = os.path.realpath(tempfile.mkdtemp(prefix="qe_setup_"))
MODEL = os.path.join(T, "models", "muse")
os.makedirs(MODEL)
json.dump({"model_type": "muse_glimmer", "text_config": {"max_position_embeddings": 1 << 20}}, open(MODEL + "/config.json", "w"))

# ---- server/run.sh: the port in every form, a relative --model from the caller's folder
py = os.path.join(T, "python")
open(py, "w").write('#!/bin/bash\nprintf "%s\\n" "$@"\n')
os.chmod(py, 0o755)


def run_sh(*a, cwd=T):
    r = subprocess.run(["bash", os.path.join(ROOT, "server/run.sh"), *a], cwd=cwd, text=True, capture_output=True,
                       env={**os.environ, "PYTHON": py, "QE_DEVICES": "0", "PATH": "/usr/bin:/bin"})
    v = r.stdout.split("\n")
    return SimpleNamespace(rc=r.returncode, err=r.stderr, port=v[v.index("--port") + 1] if "--port" in v else None, ports=v.count("--port"),
                           model=next((v[i + 1] for i, x in enumerate(v) if x == "--model"), next((x[8:] for x in v if x.startswith("--model=")), None)), argv=v)


for a, port in ((["9000", "--model", MODEL], "9000"), (["--port", "9000", "--host", "0.0.0.0", "--model", MODEL], "9000"), (["--model", MODEL, "--port=9000"], "9000"),
                (["--model", MODEL], "8080"), ([], "8080"), (["", "--model", MODEL], "8080"), (["--model", MODEL, "8081"], "8081"),
                (["--max-ctx", "8192", "--model", MODEL], "8080"), (["9000", "--model", MODEL, "--mtp-k", "3"], "9000"),
                (["--model", MODEL, "--no-dspark", "8081"], "8081"), (["--model", MODEL, "--engine-args", "--x y", "8082"], "8082"), (["--lsa", "--model", MODEL], "8080"), (["9000", "--model", MODEL, "--lsa", "--max-ctx", "8192"], "9000"), (["--model", MODEL, "--lsa", "auto", "--metrics-port", "9091"], "8080"),
                (["--model", MODEL, "--lsa", "0"], "8080"), (["--model", MODEL, "--lsa", "1"], "8080"), (["--model", MODEL, "--lsa", "0", "8083"], "8083"), (["--model", MODEL, "--lsa", "8084"], "8084"), (["--model", MODEL, "--lsa=0", "8085"], "8085"),
                (["--model", MODEL, "--lsa", "auto", "8086"], "8086")):
    r = run_sh(*a)
    check(f"run.sh {' '.join(a).replace(T, '')}: port {port}", r.rc == 0 and r.port == port and r.ports == 1, vars(r))
for a, want in ((["--lsa", "0"], ["--lsa", "0"]), (["--lsa", "1", "8083"], ["--lsa", "1"]), (["--lsa", "8084"], ["--lsa"]), (["--lsa", "auto"], ["--lsa", "auto"])):
    v = run_sh("--model", MODEL, *a).argv
    check(f"run.sh {' '.join(a)}: a 0 or 1 is its value, any other number is the port", [x for x in v[v.index("--lsa"):] if x] == want, v)
for a in (["--model", "models/muse/"], ["--model=models/muse/"], ["8080", "--model", "models/muse"]):
    r = run_sh(*a)
    check(f"run.sh {' '.join(a)} from the folder above", r.model and os.path.samefile(r.model, MODEL), vars(r))
r = run_sh("--model", "models/muse", "--assistant", "models/muse")
check("run.sh --assistant from the folder above", os.path.isabs(r.argv[r.argv.index("--assistant") + 1]), vars(r))
r = run_sh("--model", "no/such")
check("a relative folder that is not there stays as typed", r.model == "no/such", vars(r))
for a in (["--port", "abc"], ["--port"]):
    r = run_sh(*a)
    check(f"run.sh {' '.join(a)}: refused with an example", r.rc == 2 and "server/run.sh --port 8080" in r.err, vars(r))

# ---- server/run.sh: which Python runs the server; images need one with PyTorch. Every Python here is a stand-in that knows its name and what it has
tree = os.path.join(T, "Mój silnik", "QEngine")
OTHERS = {k: os.path.join(T, "kinds", k) for k in ("qwen4_moe", "muse_glimmer", "gpt_oss")}
for k, d in OTHERS.items():
    os.makedirs(d)
    json.dump({"model_type": k}, open(d + "/config.json", "w"))
os.makedirs(tree + "/server"), os.makedirs(tree + "/.venv/bin"), os.makedirs(T + "/system"), os.makedirs(T + "/active")
subprocess.run(["cp", ROOT + "/server/run.sh", tree + "/server/"], check=True)


def pythons(**has):
    """venv, system, active: "" (starts, has nothing), "fastapi", "fastapi torch" """
    for k, p in (("venv", tree + "/.venv/bin/python"), ("system", T + "/system/python3"), ("active", T + "/active/python3")):
        open(p, "w").write(f"#!/bin/bash\nif [ \"$1\" = -c ]; then for x in fastapi torch; do case \"$2\" in *$x*) case ' {has.get(k, '')} ' in *\" $x \"*) ;; *) exit 1 ;; esac ;; esac; done; exit 0; fi\necho 'RUN {k}'\n")
        os.chmod(p, 0o755)


def runs(*a, active=False, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHON", "VIRTUAL_ENV", "CONDA_PREFIX")}
    r = subprocess.run(["bash", tree + "/server/run.sh", *a], cwd=T, text=True, capture_output=True, env={**e, "QE_DEVICES": "0", "PATH": (T + "/active:" if active else "") + T + "/system:/usr/bin:/bin", **({"VIRTUAL_ENV": T + "/active"} if active else {}), **env})
    return r.stdout.strip(), r.stderr


both, IMG = "fastapi torch", ["--vision", "1"]
for what, has, a, model, kw, want, says in (
        ("no images", dict(venv="fastapi", system=both), [], "qwen4_moe", {}, "venv", ""), ("--vision 0", dict(venv="fastapi", system=both), ["--vision", "0"], "qwen4_moe", {}, "venv", ""),
        ("images, PyTorch is in .venv", dict(venv=both, system=both), IMG, "qwen4_moe", {}, "venv", ""), ("images, PyTorch is in the user's own Python", dict(venv="fastapi", system=both), IMG, "qwen4_moe", {}, "system", T + "/system/python3, which has it"),
        ("the same as --vision=1", dict(venv="fastapi", system=both), ["--vision=1"], "qwen4_moe", {}, "system", "which has it"), ("the last --vision counts", dict(venv="fastapi", system=both), [*IMG, "--vision", "0"], "qwen4_moe", {}, "venv", ""),
        ("images, PyTorch is nowhere", dict(venv="fastapi", system="fastapi"), IMG, "qwen4_moe", {}, "venv", ".venv/bin/python -m pip install torch"), ("PyTorch in a Python without the server's packages", dict(venv="fastapi", system="torch"), IMG, "qwen4_moe", {}, "venv", "pip install"),
        ("Muse Glimmer needs no PyTorch", dict(venv="fastapi", system=both), IMG, "muse_glimmer", {}, "venv", ""), ("a model that reads text only", dict(venv="fastapi", system="fastapi"), IMG, "gpt_oss", {}, "venv", ""),
        ("PYTHON= is taken as it is", dict(venv="fastapi", system=both), IMG, "qwen4_moe", {"PYTHON": tree + "/.venv/bin/python"}, "venv", ""), ("an active environment with PyTorch", dict(venv=both, system="", active=both), IMG, "qwen4_moe", {"active": True}, "active", ""),
        ("an active environment without, .venv with PyTorch", dict(venv=both, system="", active="fastapi"), IMG, "qwen4_moe", {"active": True}, "venv", "which has it"), ("no .venv packages", dict(venv="", system="fastapi"), [], "qwen4_moe", {}, "system", "")):
    pythons(**has)
    out, err = runs("8080", "--model", OTHERS[model], *a, **kw)
    check(f"run.sh, {what}: {want} runs the server" + (", and it says so" if says else ""), out == "RUN " + want and (says in err if says else "PyTorch" not in err), (out, err))
from tools.setup import prereq  # noqa: E402
check("the command for PyTorch names the same index as the setup", f"download.pytorch.org/whl/{prereq.TORCH_CUDA} " in open(ROOT + "/server/run.sh").read())

# ---- the model's folder and the assistant
from core import args as A  # noqa: E402

os.chdir(MODEL)
for m in (MODEL, MODEL + "/", MODEL + "//", ".", "../muse/"):
    check(f"model folder {m.replace(T, '')}", A.model_folder(m) == MODEL, A.model_folder(m))
check("a name that is no folder is kept", A.model_folder("glm") == "glm")


os.makedirs(T + "/far/deep")
os.symlink(T + "/far/deep", T + "/link")
os.symlink(MODEL, T + "/far/m")
check("a path through a link and ..", A.model_folder(T + "/link/../m") == os.path.realpath(MODEL), A.model_folder(T + "/link/../m"))


def assistant(model, asked="", env=None):
    env = dict(env or {})
    a = SimpleNamespace(model=A.model_folder(model), assistant=asked)
    try:
        return A.glimmer_assistant(a, env), env.get("GLIMMER_DRAFTER"), a
    except SystemExit as ex:
        return str(ex), None, a


lines, drafter, a = assistant(MODEL + "/")
check("no assistant: the model starts without it and the log has the download", drafter == "off" and any("hf download" in x and MODEL + "-assistant" in x for x in lines) and a.no_assistant, lines)
os.makedirs(MODEL + "-assistant")
open(MODEL + "-assistant/model.safetensors", "w").close()
lines, drafter, a = assistant(MODEL + "/")
check("a slash at the end of --model finds it", (lines, drafter) == ([], MODEL + "-assistant"), (lines, drafter))
other = os.path.join(T, "elsewhere")
os.makedirs(other)
r = assistant(MODEL, other)
check("--assistant names a folder without one: refused with its path", isinstance(r[0], str) and other in r[0] and "--assistant" in r[0], r)
open(other + "/model.safetensors", "w").close()
check("--assistant wins over GLIMMER_DRAFTER", assistant(MODEL, other + "/", {"GLIMMER_DRAFTER": "off"})[1] == other)
check("GLIMMER_DRAFTER names a folder", assistant(MODEL, "", {"GLIMMER_DRAFTER": other})[1] == other)
check("--assistant off", assistant(MODEL, "off")[:2] == ([], "off"))
for argv, want in ((["--model", T + "/nothing"], T + "/nothing"), (["--model", "nothing"], MODEL)):
    try:
        A.parse_args(argv)
        check(f"--model {argv[1]}: refused", False)
    except SystemExit as ex:
        check("a model folder that is not there: said so, with the place", "not found" in str(ex.code) and want in str(ex.code), ex.code)

json.dump({"architectures": ["DFlash2DraftModel"]}, open(MODEL + "-assistant/config.json", "w"))
for m, want in ((T + "/models/muze", "Models in " + T + "/models: muse\n"), (T + "/models", "subfolders: muse"), (other, "no config.json"), (MODEL + "-assistant", "cannot run alone")):
    try:
        A.parse_args(["--model", m])
        check(f"--model {m.replace(T, '')}: refused", False)
    except SystemExit as ex:
        check(f"--model {m.replace(T, '')}: what to do", want in str(ex.code), ex.code)
from core.app import full_cards  # noqa: E402
os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
cards = {"0": {"total": 24576, "used": 300, "uuid": "a"}, "1": {"total": 24576, "used": 24000, "uuid": "b"}, "2": {"total": 24576, "used": 24100, "uuid": "c"}}
r = full_cards(SimpleNamespace(devices="0,1"), cards, [("c", "77", 23500, "python3"), ("c", "78", 100, "kwin"), ("b", "79", 23500, "blender")], 0)
check("a card that another program fills: which card and which program", len(r) == 1 and "card 2" in r[0] and "python3 (pid 77) 22.9 GB" in r[0] and "kwin" not in r[0] and "blender" not in r[0], r)
check("Glimmer with room on one card: no line", full_cards(SimpleNamespace(devices="0,1", profile=SimpleNamespace(family="glimmer")), cards, [], 0) == [])
cards["2"]["used"] = 900
check("cards with room: no line", full_cards(SimpleNamespace(devices="0,1"), cards, [], 0) == [])
del os.environ["CUDA_VISIBLE_DEVICES"]
import socket  # noqa: E402
from core.app import port_free  # noqa: E402
with socket.socket() as busy:
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    p = busy.getsockname()[1]
    check("a port in use is said before the model loads", f"server/run.sh --port {p + 1}" in port_free("127.0.0.1", p, 0) and port_free("0.0.0.0", p, 0) != "", port_free("127.0.0.1", p, 0))
check("a free port", port_free("127.0.0.1", p, 0) == "")
r = subprocess.run([sys.executable, "-I", "-c", "import sys, runpy; sys.modules['fastapi'] = None; sys.path.insert(0, sys.argv[1]); sys.argv = ['app.py']; runpy.run_path(sys.path[0] + '/app.py', run_name='__main__')",
                    ROOT + "/server"], text=True, capture_output=True)
check("a package that is missing: how to get it, no traceback", "source .venv/bin/activate" in r.stderr and "Traceback" not in r.stderr, r.stderr)
os.environ["QE_DEVICES"] = "0"
from model_profile import FAMILIES  # noqa: E402
if not os.path.exists(os.path.join(ROOT, "build_glimmer/libqglimmer.so")):
    try:
        A.parse_args(["--model", MODEL])
        check("an engine that is not built: refused", False)
    except SystemExit as ex:
        check("an engine that is not built: the command that builds it", str(ex.code).endswith("build.sh glimmer"), ex.code)
class Prof:
    family, q35 = "mistral5", False


for fam, want in (("mistral5", "build.sh mistral5"), ("dsv4", "build.sh deepseek"), ("glm53-flash", "build.sh glm")):
    Prof.family = fam
    try:
        A.engine_there(Prof, T + "/none.so")
        check(f"no engine for {fam}: refused", False)
    except SystemExit as ex:
        check(f"no engine for {fam}: the command", str(ex.code).endswith(want), ex.code)
b = open(ROOT + "/build.sh").read()
check("build.sh knows every name the server tells", set(A.BUILD_NAMES) == set(FAMILIES) and all(f"        {n})" in b for n in [*A.BUILD_NAMES.values(), "qwen4"]), (set(FAMILIES), A.BUILD_NAMES))

# ---- GET /
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from core.start_page import start_page  # noqa: E402


def page(client=("127.0.0.1", 1), accept="text/html", **kw):
    app, o = FastAPI(), SimpleNamespace(served_name="m<b>x", metrics_port=9393, metrics_host="127.0.0.1", **{})
    vars(o).update(kw)

    @app.get("/")
    async def start(req: Request):
        return start_page(req, o)
    return TestClient(app, base_url="http://titan:8080", client=client).get("/", headers={"accept": accept})


r = page()
check("/ in a browser: the address for clients and the dashboard", r.status_code == 200 and "http://titan:8080/v1" in r.text and 'href="http://titan:9393"' in r.text and "m&lt;b&gt;x" in r.text and "<b>x" not in r.text, r.text)
r = page(client=("192.168.1.5", 1))
check("/ from another computer: how to open the dashboard", "--metrics-host 0.0.0.0" in r.text and 'href="http://titan:9393"' not in r.text, r.text)
check("/ from another computer, dashboard open", 'href="http://titan:9393"' in page(client=("192.168.1.5", 1), metrics_host="0.0.0.0").text)
r = page(accept="*/*").json()
check("/ for a program: JSON", r["status"] == "ok" and r["openai_base_url"] == "http://titan:8080/v1", r)

# ---- build.sh and the lines of a build
b = subprocess.run(["bash", ROOT + "/build.sh"], cwd=T, text=True, capture_output=True)
check("build.sh alone lists the models", b.returncode == 2 and all(x in b.stdout for x in ("qwen4", "glimmer", "mistral5", "all")), b)
b = subprocess.run(["bash", ROOT + "/build.sh", "nothing"], cwd=T, text=True, capture_output=True)
check("build.sh with an unknown name", b.returncode == 2 and '"nothing"' in b.stderr, b)


def steps(body):
    return subprocess.run(["bash", "-c", f"set -e; . {ROOT}/src/common/build_steps.sh; {body}; echo END"], text=True, capture_output=True)


r = steps("steps_begin 3 tiny; step one true; step 'two words' bash -c 'echo a warning'; steps_wait; step three true; steps_wait")
check("a line for each step, with its output", r.returncode == 0 and all(x in r.stdout for x in ("tiny: 3 steps", "[ 1/3]", "[ 3/3] three", "two words", "a warning", "END")), r)
r = steps("steps_begin 2 tiny; step slow sleep 60; step broken bash -c 'echo why; exit 4'; steps_wait")
check("the first step that fails stops the build and shows why", r.returncode == 1 and "FAILED: broken (exit code 4)" in r.stdout and "why" in r.stdout and "END" not in r.stdout, r)

# whoever ends a build ends its compilers, also when one of them has just ended by itself
import signal  # noqa: E402
import time  # noqa: E402
mark = os.path.join(T, "alive")
slow = f"bash -c 'trap \"\" INT; while :; do date +%s%N > {mark}; sleep 0.05; done'"


def quiet():   # the compiler stand-in writes the time as long as it lives
    time.sleep(0.5)
    a = open(mark).read()
    time.sleep(0.3)
    return a == open(mark).read()


r = steps(f"steps_begin 3 tiny; step slow {slow}; step a false; step b false; sleep 0.5; steps_wait")
check("after a failure no compiler goes on", r.returncode == 1 and quiet(), r)
fake = os.path.join(T, "tree")   # build.sh with an engine script that runs for ever
for d in ("src/models/glimmer", "src/common"):
    os.makedirs(os.path.join(fake, d))
subprocess.run(["cp", ROOT + "/build.sh", fake], check=True)
subprocess.run(["cp", ROOT + "/src/common/build_steps.sh", fake + "/src/common/"], check=True)
open(fake + "/src/models/glimmer/build.sh", "w").write(f'cd "$(dirname "$0")"\n. ../../common/build_steps.sh\nsteps_begin 1 tiny\nstep slow {slow}\nsteps_wait\n')
os.makedirs(T + "/bin")
for x in ("nvcc", "g++"):
    open(f"{T}/bin/{x}", "w").write("#!/bin/bash\necho 14\n")
    os.chmod(f"{T}/bin/{x}", 0o755)
for sig, name in ((signal.SIGTERM, "SIGTERM"), (signal.SIGINT, "SIGINT"), (signal.SIGHUP, "SIGHUP")):
    if os.path.exists(mark):
        os.remove(mark)
    p = subprocess.Popen(["bash", fake + "/build.sh", "glimmer"], env={**os.environ, "PATH": T + "/bin:/usr/bin:/bin", "CXX": "g++"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(100):
        if os.path.exists(mark):
            break
        time.sleep(0.05)
    p.send_signal(sig)
    rc = p.wait(20)
    check(f"build.sh ended by {name}: its compilers end, too", rc == 128 + sig and quiet(), rc)

# ---- every engine in a folder with blanks and other letters, the compilers, too: stand-ins that write down their arguments and make the file of -o
BUILT = """import json, os, sys
a, name = sys.argv[1:], os.path.basename(sys.argv[0])
if a[:1] in (["-dumpversion"], ["--version"]):
    sys.exit(print("15"))
with open(os.environ["QE_CALLS"], "a") as f:
    f.write(json.dumps([name, os.getcwd(), a]) + "\\n")
lost = [x for x in a if x.endswith(".o") and a[a.index(x) - 1] != "-o" and not os.path.isfile(x)] + [x for x in a if x[:2] in ("-I", "-L") and not os.path.isdir(x[2:])]
if name == "cmake" and "--build" in a:
    made = [a[a.index("--build") + 1] + "/" + x for t in a[a.index("--target") + 1:] for x in ("lib%s.so" % t, t)]
elif name == "cmake":
    made = [a[a.index("-B") + 1] + "/CMakeCache.txt"]
else:
    made = [a[a.index("-o") + 1]]
if "-ccbin" in a and not os.path.isfile(a[a.index("-ccbin") + 1]):
    lost.append(a[a.index("-ccbin") + 1])
if lost:
    sys.exit(print("not there:", lost))
for x in made:
    os.makedirs(os.path.dirname(x) if name == "cmake" else ".", exist_ok=True)
    open(x, "w").close()
    os.chmod(x, 0o755)
"""
names = [x for x in re.search(r'^ALL="([^"]+)"', open(ROOT + "/build.sh").read(), re.M)[1].split()]
place = os.path.join(T, "Mój silnik żółw 日本", "QEngine 2")
kit = os.path.join(T, "ein Kit", "cuda 13.1")
for d in ("bin", "include", "lib64/stubs"):
    os.makedirs(os.path.join(kit, d))
for x in ("nvcc", "g++-15", "g++", "cmake", "ninja"):
    open(f"{kit}/bin/{x}", "w").write("#!/usr/bin/python3\n" + BUILT)
    os.chmod(f"{kit}/bin/{x}", 0o755)
files = subprocess.run(["bash", "-c", "ls build.sh src/common/build_steps.sh cmake/nvcc_repro.sh src/models/*/build.sh"], cwd=ROOT, text=True, capture_output=True).stdout.split()
for x in files:
    os.makedirs(os.path.dirname(os.path.join(place, x)), exist_ok=True)
    subprocess.run(["cp", os.path.join(ROOT, x), os.path.join(place, x)], check=True)


def below(top):
    return {os.path.relpath(os.path.join(d, x), top) for d, ds, fs in os.walk(top) for x in (*ds, *fs)}


for name in names:
    calls, before, others = os.path.join(T, "calls " + name), below(place), below(T)
    e = {k: v for k, v in os.environ.items() if k not in ("CXX", "ARCHS", "OUT", "EXTRA")}
    r = subprocess.run(["bash", place + "/build.sh", name, "--for", "3000"], cwd=T, text=True, capture_output=True, env={**e, "PATH": kit + "/bin:/usr/bin:/bin", "QE_CALLS": calls})
    new = below(place) - before
    stray = [x for x in new if not re.match(r"build(_\w+)?(/|$)", x)] + [x for x in below(T) - others if not x.startswith((os.path.relpath(place, T), "calls "))]
    made = re.findall(r"^  (build\S*\.so)$", r.stdout, re.M)
    ran = [json.loads(x) for x in open(calls)] if os.path.exists(calls) else []
    check(f"build.sh {name} in a folder with blanks: its library is there, nothing elsewhere", r.returncode == 0 and len(made) == 1 and os.path.isfile(os.path.join(place, made[0])) and not stray and ran, (r.returncode, stray[:4], r.stdout[-700:], r.stderr[-300:]))

print("FAILED" if bad else "test_setup_by_hand: all passed")
sys.exit(bad != 0)
