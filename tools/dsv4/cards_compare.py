#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash on 3 cards against 4 (DSV4_NC=4), on one machine, in one run.

    python3 tools/dsv4/cards_compare.py --model models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS

1. checks the cards, the host RAM, the model set and the engine build (the engine itself tests the links between the cards);
2. exact check: the same experts in VRAM on 3 and on 4 cards and nothing admitted meanwhile, so every token and every
   logit must be equal; anything else stops the run. The default settings also round sums in another order and move experts
   while they run; those parts are used in 3 and not compared;
3. soak: 4 cards decode 4,000 one-token steps and 20 replies with drafts on each way the cards can exchange data; every repeat
   must give the same tokens. A card that waits 20 s for another one stops the run, with the progress record in the result;
4. speed: 3 cards and 4 cards in turn (with peer access, 4 cards also with the exchange through host memory), each a
   fresh server: a short text and a short code reply, 4 chats at once, a prompt of about 20,000 and one of about 138,000 tokens.

It downloads and uploads nothing, changes no setting of the machine and stops only the processes it started. Result:
cards_compare_result.json in the current directory: numbers, card / CPU model names, driver version; no host name, user
name, path or text. The prompts are made from this source tree. Logs stay in the --work directory (they do hold paths).
"""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "server"))
RUN = os.path.join(ROOT, "build_dsv4", "dsv4_run")
LIB = os.path.join(ROOT, "build_dsv4", "libqdsv4.so")
TEXT = "Write a story of about 600 words about a lighthouse keeper who repairs an old radio."
CODE = "Write a Python module with a class LRUCache (get, put, resize, statistics) and unit tests for it. Code only."
CHATS = ["Explain how a suspension bridge carries its load, in about 400 words.",
         "Write a C function that parses an ISO 8601 date, with error handling.",
         "Compare merge sort and quicksort in about 400 words.",
         "Write a SQL schema for a small library and five useful queries."]
SETTINGS = ("DSV4_", "QE_")   # settings of the shell that would change an arm


def say(*a):
    print(*a, flush=True)


OUT = {"tool": 2}   # the result file: filled as the run goes, written at its end whatever happened
STEP = {"part": "check", "arm": None}


class PeerBad(Exception):
    """Peer access is there but failed the engine's start-up test: the run goes on through host memory."""


def die(msg, code="error"):
    """msg is for the screen (it may hold paths); the result file gets the part, the arm and the code only."""
    say("STOP: " + msg)
    OUT["failed"] = {"part": STEP["part"], "arm": STEP["arm"], "reason": code}
    sys.exit(1)


def why(log):
    """A fixed reason code from an engine log."""
    t = open(log, errors="replace").read()
    for pat, code in (("exchange test .*did not finish", "exchange test timed out"), ("of the exchange test are wrong", "exchange test wrong data"),
                      ("not usable for DSV4_NC|does not work reliably on this machine", "exchange test failed"),
                      ("visible GPUs, found", "too few cards"),
                      ("out of memory", "out of memory"), ("unspecified launch failure", "a card stopped (20 s wait or a failed kernel)"), ("CUDA error", "CUDA error"), ("check failed", "engine check failed")):
        if re.search(pat, t):
            return code
    return "stopped"


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def meminfo(key):
    for l in open("/proc/meminfo"):
        if l.startswith(key + ":"):
            return int(l.split()[1]) / 1048576
    return 0.0


NO_P2P = {}   # DSV4_NOP2P=1 for every arm (--no-p2p, or peer access failed the engine's test)


def environment(arm, extra=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(SETTINGS)}
    e.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
    e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    e.update(NO_P2P)
    e.update(arm.get("env", {}))
    e.update(extra or {})
    return e


def visible():
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n = len(re.findall(r"^GPU ", sh("nvidia-smi", "-L"), re.M))
    return [x.strip() for x in v.split(",") if x.strip()] if v else [str(i) for i in range(n)]


def check(a, need):
    """The machine: what is there, what is missing. Returns the facts for the result file."""
    cards = visible()
    if len(cards) < need:
        die(f"{need} cards needed, {len(cards)} visible")
    cards = cards[:need]
    q = "name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.current,driver_version"
    rows = [[x.strip() for x in l.split(",")] for l in sh("nvidia-smi", "-i", ",".join(cards), "--query-gpu=" + q,
                                                          "--format=csv,noheader,nounits").splitlines()]
    if len(rows) != need:
        die("nvidia-smi does not answer for the cards " + ",".join(cards))
    for i, r in enumerate(rows):
        say(f"card {i}: {r[0]}, {int(r[1]) / 1024:.0f} GB, {int(r[2])} MB in use, PCIe gen {r[3]} x{r[4]}")
        if int(r[1]) < 23000:
            die(f"card {i} has less than 24 GB")
        if int(r[2]) > 2000 and not a.force:
            die(f"card {i} is in use ({r[2]} MB): stop the other program first (--force runs anyway)")
    ram, av = meminfo("MemTotal"), meminfo("MemAvailable")
    say(f"host RAM: {ram:.0f} GiB, {av:.0f} GiB available")
    if av < 120 and not a.force:
        die("less than 120 GiB of host RAM available: the model would read experts from the disk (--force runs anyway)")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    if not all(os.path.exists(p) for p in (RUN, LIB)):
        die("the engine is not built: bash src/models/dsv4/build.sh")
    try:
        import dsv4_gguf
        if not dsv4_gguf.is_dsv4_dir(a.model):
            die("--model is not a DeepSeek-V4.1-Flash GGUF directory")
        tok = dsv4_gguf.load_tokenizer(a.model)[0]
    except ImportError as ex:
        die(f"python package missing: {ex} (pip install -r requirements.txt)")
    parts = [f for f in os.listdir(a.model) if f.endswith(".gguf")]
    m = re.search(r"-of-(\d+)\.gguf$", parts[0]) if parts else None
    if not m or len(parts) != int(m.group(1)):
        die(f"the model set is not complete: {len(parts)} files")
    if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.model)), "dspark", "dspark.bin")):
        die("no dspark/dspark.bin next to the model directory")
    say(f"model set: {len(parts)} files, drafter found")
    ver = open(os.path.join(ROOT, "VERSION")).read().strip() if os.path.exists(os.path.join(ROOT, "VERSION")) else "?"
    return tok, {"engine": ver, "engine_build": hashlib.sha256(open(LIB, "rb").read()).hexdigest()[:12], "cpu": cpu, "cpus": os.cpu_count(),
                 "ram_gib": round(ram), "driver": rows[0][5], "model_files": len(parts),
                 "cards": [{"name": r[0], "vram_mb": int(r[1]), "pcie_gen": r[3], "pcie_width": r[4]} for r in rows]}


# ---- processes: only our own, by the PID we got
LIVE = []


def start(cmd, env, log):
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    LIVE.append(p)
    return p


def port_free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if p in LIVE:
        LIVE.remove(p)


def tail(log, n=12):
    return "".join(open(log, errors="replace").readlines()[-n:])


# ---- prompts
def source_text():
    out = []
    for d in ("src/models/dsv4", "server"):
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            p = os.path.join(ROOT, d, f)
            if os.path.isfile(p) and f.endswith((".cuh", ".h", ".cpp", ".py")):
                out.append(f"==== {f}\n" + open(p, encoding="utf-8", errors="replace").read())
    return "\n".join(out)


def cut(tok, text, n):
    """About the first n tokens of the text."""
    ids = tok.encode(text[:n * 6], add_special_tokens=False).ids[:n]
    return tok.decode(ids)


# ---- exact check (dsv4_run): same resident experts, frozen tier, one fixed order of every sum
EXACT_ENV = {"DSV4_DSGRAPH": "1",     # one-row steps through the step graph (as with --no-dspark); tflpe and the passes run without it
             "DSV4_NOHSUM": "1",      # the helpers' partial sums group the experts by card: another rounding per card count
             "DSV4_NOCPUPF": "1"}     # which prompt experts the CPU takes depends on the cards' load
JOBS = [("code", "spec", 256), ("text", "spec", 256), ("mid", "spec", 160), ("long", "spec", 96)]


def exact_jobs(d, w, others):
    """The job file of one run in directory d; w = the shared inputs, others = directories of runs to load states from."""
    j = ["set sample_t100 0", "set dspark_tau100 50", "set car_margin1000 -1"]
    j += [f"{k} {w}/{n}.ids {c} {d}/{n}.{k}" for n, k, c in JOBS]
    j += [f"gen {w}/mid.ids 48 {d}/mid.gen", f"tflp {w}/mid.ids 24 {d}/mid.tflp", f"tflpe {w}/mid.ids 24 {d}/mid.tflpe",
          f"srows {w}/mid.ids 6 11 12 13 14 15 16 {d}/mid.srows",
          f"convs {w}/mid.ids {w}/text.ids 40 3 {d}/convs",
          f"seqsave {w}/mid.ids 40 {d}/state.bin {d}/state.out"]
    j += [f"seqload {o}/state.bin 40 {d}/state.from{i}" for i, o in enumerate(others)]
    j += [f"ppl {w}/mid.ids"]
    open(f"{d}/jobs.txt", "w").write("\n".join(j) + "\n")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "missing"


def exact_run(a, name, nc, slots, work, others, extra):
    d = os.path.join(work, "exact_" + name)
    os.makedirs(d, exist_ok=True)
    env = environment({}, dict(EXACT_ENV, DSV4_TEST_POOL_SLOTS=str(slots), **extra))
    env.update(x.split("=", 1) for x in a.exact_env)
    if nc != 3:
        env["DSV4_NC"] = str(nc)
    exact_jobs(d, work, others)
    cmd = [RUN, "--gguf", a.model, "--dspark", "1", "--dyn-window", "-1", "--chunk", str(a.exact_chunk), "--ctx", "16384",
           "--profile", os.path.join(ROOT, "data", "dsv4", "expert_profile_maya_s.txt"), "--jobs", f"{d}/jobs.txt"]
    key = hashlib.sha256(json.dumps([md5(RUN), cmd, {k: v for k, v in env.items() if k.startswith(SETTINGS)},
                                     OUT["machine"], os.environ.get("CUDA_VISIBLE_DEVICES", ""), md5(cmd[cmd.index("--profile") + 1]),
                                     md5(os.path.join(os.path.dirname(a.model), "dspark", "dspark.json")),
                                     [md5(f"{work}/{n}.ids") for n in ("text", "code", "mid", "long")], md5(f"{d}/jobs.txt"),
                                     sorted((f, os.path.getsize(os.path.join(a.model, f))) for f in os.listdir(a.model))]).encode()).hexdigest()
    if os.path.exists(f"{d}/done.json"):   # --work of an earlier run: used only for the same engine, model, inputs and settings
        old = json.load(open(f"{d}/done.json"))
        if old["key"] == key and (os.path.exists(f"{d}/state.bin") or name == "3again"):
            say(f"  {name}: result of an earlier run with the same engine, machine, model and settings")
            OUT.setdefault("reused_exact_runs", []).append(name)
            return d, old["out"]
    if a.max_loads == 0:
        say(f"  {name}: not run yet (--max-loads)")
        sys.exit(3)
    if a.max_loads:
        a.max_loads -= 1
    STEP.update(part="exact", arm=name)
    t0 = time.time()
    p = start(cmd, env, f"{d}/log.txt")
    while p.poll() is None:
        time.sleep(1)
        if time.time() - t0 > 5400:
            stop(p)
            die(f"exact check, {name}: not finished after 90 minutes. Last lines:\n{tail(f'{d}/log.txt')}", "timeout")
    rc = p.returncode
    stop(p)
    if rc:
        code = why(f"{d}/log.txt")
        if nc > 3 and code in ("exchange test wrong data", "exchange test failed") and "DSV4_NOP2P=1 exchanges" in tail(f"{d}/log.txt", 40):
            raise PeerBad(code)
        die(f"exact check, {nc} cards: the engine stopped (exit {rc}). Last lines:\n{tail(f'{d}/log.txt')}", code)
    log = open(f"{d}/log.txt", errors="replace").read()
    say(f"  {name}: {nc} cards, {slots // nc} test slots per layer and card, {time.time() - t0:.0f} s")
    out = {f: md5(f"{d}/{f}") for f in [f"{n}.{k}" for n, k, _ in JOBS] + ["mid.gen", "mid.tflp", "mid.tflpe", "mid.srows", "convs.a",
                                                                           "convs.b", "state.out"]}
    for i, _ in enumerate(others):
        out[f"state.from{i}"] = md5(f"{d}/state.from{i}")
    m = re.search(r"JOB ppl \S+ (ppl .* positions)", log)
    out["ppl"] = m.group(1) if m else "missing"
    if "REFUSED" in log or re.search(r"JOB convs .* [1-9]\d* park", log):
        die(f"exact check, {nc} cards: a saved or parked conversation did not come back:\n" + "\n".join(
            l for l in log.splitlines() if l.startswith("JOB conv") or l.startswith("JOB seq")), "conversation lost")
    short = [f for f in [f"{n}.{k}" for n, k, _ in JOBS] + ["mid.gen", "convs.a", "convs.b", "state.out"]
             if not os.path.exists(f"{d}/{f}") or len(open(f"{d}/{f}").read().split()) < 30]
    if short:   # equal outputs of one token would prove nothing
        die(f"exact check, {name}: too few tokens to compare in {', '.join(short)}", "outputs too short")
    if "decode step as one CUDA graph" not in log:
        die(f"exact check, {name}: the step graph did not run", "no step graph")
    json.dump({"key": key, "out": out}, open(f"{d}/done.json", "w"), indent=1)
    return d, out


def transport(log, want=None):
    """How the cards of a run exchanged data, from the engine's start-up lines; stops when an arm did not run as asked."""
    want = "host memory" if NO_P2P else want
    t = open(log, errors="replace").read()
    r = "host memory" if re.search(r"attention split over the .*cards through host memory", t) else \
        "peer access, decode rings in host memory" if "decode exchange rings in pinned host memory" in t else \
        "peer access" if re.search(r"attention split over the .*\(P2P\)", t) else "unknown"
    if r == "unknown" or (want and r != want):
        die(f"{STEP['arm']}: the cards exchanged data by '{r}'" + (f", not by '{want}'" if want else ""), "unexpected transport")
    return r


WANT = {"4_hostring": "peer access, decode rings in host memory", "4cards_hostring": "peer access, decode rings in host memory",
        "4_nop2p": "host memory"}


def has_p2p(log):
    return re.search(r"exchange test passed .*\(peer access", open(log, errors="replace").read()) is not None


def exact(a, work, counts, extra=None):
    extra = extra or {}
    slots = a.exact_slots
    say(f"exact check: {' / '.join(map(str, counts))} cards, {slots} experts per layer in VRAM on each count")
    d0, ref = exact_run(a, "3", 3, slots, work, [], {})
    base = transport(f"{d0}/log.txt")
    res = {"slots_per_layer": slots, "checks": len(ref), "baseline": {"cards": 3, "transport": base}, "arms": {}}
    dirs, own, extra_dirs, good = [], [], [], True
    arms = [(str(nc), nc, {}) for nc in counts if nc != 3]
    if a.no_p2p_arm:
        arms.append(("4_nop2p", 4, {"DSV4_NOP2P": "1"}))
    # the prompt is computed another way without peer access (3 cards too: parts of it run on the owner only), so its logits
    # differ in the last digits: an arm is compared with 3 cards that exchange the same way. {way: (outputs, name)}
    refs = {"host" if base == "host memory" else "peer": (ref, "3 cards")}
    for name, nc, env in arms:   # (the list grows: the host rings only where the cards reach each other)
        d, o = exact_run(a, name, nc, slots, work, [d0], dict(extra if nc != 3 else {}, **env))
        dirs.append(d)
        if name == "4" and has_p2p(f"{d}/log.txt"):
            arms.append(("4_hostring", 4, {"DSV4_XRING": "host"}))
        STEP["arm"] = name
        tr = transport(f"{d}/log.txt", WANT.get(name))
        way = "host" if tr == "host memory" else "peer"
        if way not in refs:
            if way == "peer":
                die(f"{name}: the 3 cards exchange through host memory, but these cards do not", "unexpected transport")
            d3, o3 = exact_run(a, "3_nop2p", 3, slots, work, [d0], {"DSV4_NOP2P": "1"})
            transport(f"{d3}/log.txt", "host memory")
            refs[way] = ({k: o3[k] for k in ref}, "3 cards through host memory")
            extra_dirs.append(d3)
            same = sum(o3[k] == ref[k] for k in ref)
            res["3cards_host_memory_vs_peer_access"] = {"equal": same, "of": len(ref), "must_be_equal": False}
            say(f"  for information, 3 cards through host memory against 3 cards with peer access: {same} of {len(ref)} equal")
        want, whose = refs[way]
        bad = [k for k in want if o[k] != want[k] or want[k] == "missing"]
        if o["state.from0"] != ref["state.out"]:
            bad.append("3-card state continued")
        own.append(o["state.out"])
        res["arms"][name] = {"cards": nc, "transport": tr, "compared_with": whose, "equal": len(ref) + 1 - len(bad), "of": len(ref) + 1, "different": bad}
        say(f"  {name} ({tr}): {len(ref) + 1 - len(bad)} of {len(ref) + 1} outputs equal to {whose}"
            + (": DIFFERENT " + ", ".join(bad) if bad else ""))
        good &= not bad
    if dirs:   # states saved with the other counts continued on 3 cards (the run repeated: also the noise check)
        _, o = exact_run(a, "3again", 3, slots, work, dirs, {})
        bad = [k for k in ref if o[k] != ref[k]] + [f"state of {os.path.basename(d)[6:]}" for i, d in enumerate(dirs)
                                                    if o[f"state.from{i}"] != own[i]]
        res["arms"]["3_again"] = {"equal": len(ref) + len(dirs) - len(bad), "of": len(ref) + len(dirs), "different": bad}
        say(f"  3 cards again, with the others' saved states: {len(ref) + len(dirs) - len(bad)} of {len(ref) + len(dirs)} equal"
            + (": DIFFERENT " + ", ".join(bad) if bad else ""))
        good &= not bad
    res["passed"] = good
    for d in [d0] + dirs + extra_dirs + [os.path.join(work, "exact_3again")]:   # (large: logits, states)
        for f in ("mid.tflp", "mid.tflpe", "mid.srows", "state.bin"):
            if os.path.exists(f"{d}/{f}"):
                os.unlink(f"{d}/{f}")
    return res


# ---- soak (dsv4_run): many steps on each way of exchange, the progress record of the cards switched on
def soak(a, work, arms, extra):
    out = OUT.setdefault("soak", [])
    n = max(1, (a.soak_steps + 999) // 1000)
    for name, nc, env in arms:   # (the list grows: with peer access, 4 cards also on the two other ways)
        STEP.update(part="soak", arm=name)
        d = os.path.join(work, "soak_" + name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.unlink(os.path.join(d, f))
        jobs = ["set sample_t100 0", "set dspark_tau100 50", "set car_margin1000 -1", f"spec {work}/mid.ids 64 {d}/first.spec"]
        jobs += [f"gen {work}/mid.ids 1000 {d}/one{i}.gen" for i in range(n)] + [f"spec {work}/text.ids 256 {d}/draft{i}.spec" for i in range(20)]
        open(f"{d}/jobs.txt", "w").write("\n".join(jobs) + "\n")
        e = environment({}, dict(EXACT_ENV, DSV4_XLOG="1", DSV4_TEST_POOL_SLOTS=str(a.exact_slots), **(extra if nc != 3 else {}), **env))
        e.update(x.split("=", 1) for x in a.exact_env)
        if nc != 3:
            e["DSV4_NC"] = str(nc)
        t0 = time.time()
        p = start([RUN, "--gguf", a.model, "--dspark", "1", "--dyn-window", "-1", "--chunk", str(a.exact_chunk), "--ctx", "16384", "--profile",
                   os.path.join(ROOT, "data", "dsv4", "expert_profile_maya_s.txt"), "--jobs", f"{d}/jobs.txt"], e, f"{d}/log.txt")
        while p.poll() is None and time.time() - t0 < 5400:
            time.sleep(1)
        late, rc = p.poll() is None, p.poll()
        stop(p)
        one, dr = [[md5(f"{d}/{k}{i}.{x}") for i in range(m) if os.path.exists(f"{d}/{k}{i}.{x}")] for k, x, m in (("one", "gen", n), ("draft", "spec", 20))]
        steps = sum(len(open(f"{d}/one{i}.gen").read().split()) for i in range(len(one)))
        r = {"arm": name, "cards": nc, "one_token_steps": steps, "one_token_jobs": f"{len(one)} of {n}", "draft_jobs": f"{len(dr)} of 20",
             "different_results": max(0, len(set(one)) - 1) + max(0, len(set(dr)) - 1)}
        out.append(r)
        if rc or late:   # the record names ranks, layers and messages only
            r["progress"] = [l[:300] for l in open(f"{d}/log.txt", errors="replace").read().splitlines() if re.match(r"x(ring|mark|log) ", l)][:400]
            die(f"soak, {name}: the engine stopped after {steps} one-token steps and {len(dr)} draft jobs. Last lines:\n{tail(f'{d}/log.txt')}",
                "timeout" if late else why(f"{d}/log.txt"))
        r["transport"] = transport(f"{d}/log.txt", WANT.get(name))
        if name == "4" and r["transport"] == "peer access":
            arms += [("4_hostring", 4, {"DSV4_XRING": "host"}), ("4_nop2p", 4, {"DSV4_NOP2P": "1"})]
        say(f"  soak {name} ({r['transport']}): {steps} one-token steps, {len(dr)} of 20 draft jobs, {r['different_results']} repeats different, "
            f"{time.time() - t0:.0f} s")
        if r["different_results"] or len(one) != n or len(dr) != 20:
            die(f"soak, {name}: repeats gave different tokens or are missing", "repeats differ")
        log = open(f"{d}/log.txt", errors="replace").read()   # E-M3: it must have tested something
        dt = [len(open(f"{d}/draft{i}.spec").read().split()) for i in range(20)]
        acc = re.findall(r"JOB spec \S+: .*?([\d.]+) tokens/pass", log)
        if steps < 500 * n or min(dt) < 100 or "decode step as one CUDA graph" not in log or not acc or max(map(float, acc)) <= 1.2:
            die(f"soak, {name}: too little was tested ({steps} one-token steps, {min(dt)} tokens in a draft job)", "soak too short")


# ---- speed (the server)
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy


def ask(port, content, n, res=None, key=None):
    """One greedy streamed chat: prompt tokens, reply tokens, seconds to the first token, decode tok/s, the text."""
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json"})
    t0, t1, t2, text, use = time.time(), None, None, [], {}
    with LOCAL.open(rq, timeout=3600) as r:
        for l in r:
            l = l.decode("utf-8", "replace").strip()
            if not l.startswith("data:") or l == "data: [DONE]":
                continue
            c = json.loads(l[5:])
            if c.get("error"):
                raise RuntimeError(str(c["error"])[:300])
            use = c.get("usage") or use
            for ch in c.get("choices") or []:
                d = ch.get("delta") or {}
                s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    t2 = time.time()
                    t1 = t1 or t2
                    text.append(s)
    if not t1 or not use:
        raise RuntimeError("no reply")
    k, p = use["completion_tokens"], use["prompt_tokens"]
    o = {"prompt_tokens": p, "reply_tokens": k, "first_token_s": round(t1 - t0, 3),
         "decode_tok_s": round((k - 1) / (t2 - t1), 2) if t2 > t1 and k > 1 else None, "t0": t0, "t2": t2, "text": "".join(text)}
    if res is not None:
        res[key] = o
    return o


def speed_arm(a, name, env, work, prompts, idx, o):
    """One server, its numbers into o as they come (a failed prompt keeps the earlier ones)."""
    log = os.path.join(work, f"server_{idx}_{name}.log")
    STEP.update(part="speed", arm=name)
    if not port_free(a.port):
        die(f"port {a.port} is in use: another server runs there (--port N)", "port in use")
    p = start(["bash", os.path.join(ROOT, "server", "run.sh"), str(a.port), "--model", a.model, "--log-file", "0",
               "--stats-file", os.path.join(work, "stats.json")], environment({"env": env}), log)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                die(f"{name}: the server stopped while starting (DSV4_NOP2P=1 for this script: --no-p2p). Last lines:\n{tail(log)}", why(log))
            try:
                LOCAL.open(f"http://127.0.0.1:{a.port}/health", timeout=5).read()
                if p.poll() is None:
                    break
            except OSError:
                time.sleep(2)
            if time.time() - t0 > 3600:
                die(f"{name}: the server did not start", "timeout")
        texts = {}

        def one(key, content, n):
            r = ask(a.port, content, n)
            texts[key] = r["text"]
            o[key] = {k: r[k] for k in ("prompt_tokens", "reply_tokens", "first_token_s", "decode_tok_s")}
            if r["prompt_tokens"] > 5000:
                o[key]["prefill_tok_s"] = round(r["prompt_tokens"] / r["first_token_s"], 1)
            say(f"  {name} {key}: " + ", ".join(f"{k} {v}" for k, v in o[key].items()))

        ask(a.port, "Say hello.", 16)   # warm-up, not counted
        one("text", TEXT, 512)
        one("code", CODE, 512)
        res = {}
        th = [threading.Thread(target=ask, args=(a.port, c, 384, res, i)) for i, c in enumerate(CHATS)]
        [t.start() for t in th]
        [t.join() for t in th]
        if len(res) != len(CHATS):
            die(f"{name}: {len(res)} of {len(CHATS)} parallel chats answered. Last lines:\n{tail(log)}", "chats lost")
        n = sum(r["reply_tokens"] for r in res.values())
        w = max(r["t2"] for r in res.values()) - min(r["t0"] for r in res.values())
        o["chats4"] = {"answered": len(res), "reply_tokens": n, "seconds": round(w, 2), "total_tok_s": round(n / w, 2)}
        say(f"  {name} 4 chats: {n} tokens in {w:.1f} s = {n / w:.1f} tok/s together")
        for key, t in prompts:
            one(key, t, 256)
        lg = open(log, errors="replace").read()
        o["expert_slots"] = [int(x) for x in re.findall(r"^card \d+: dynamic tier (\d+) ", lg, re.M)]
        o["transport"] = transport(log, WANT.get(name))
        if env.get("DSV4_NC"):
            o["exchange_test_passed"] = "exchange test passed" in lg
            o["peer_access"] = has_p2p(log)
        return texts
    except (OSError, RuntimeError, ValueError) as ex:
        die(f"{name}: a request failed ({type(ex).__name__}: {ex}). Last lines:\n{tail(log)}", "request failed, " + why(log))
    finally:
        stop(p)
        time.sleep(5)


def same_start(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


def speed(a, work, tok, arms):
    src = source_text()
    q = "\n\nSummarize what the code above does, file by file."
    prompts = [("prompt_20k", cut(tok, src, 20000) + q)]
    if not a.quick:
        prompts.append(("prompt_138k", cut(tok, src[200000:], 138000) + q))
    runs, texts = OUT.setdefault("speed", []), {}
    for r in range(a.rounds):
        for name, env in arms:   # (the list grows by the host rings after the first 4-card server, if it found peer access)
            say(f"round {r + 1} of {a.rounds}: {name}")
            o = {"arm": name, "round": r + 1}
            runs.append(o)
            t = speed_arm(a, name, env, work, prompts, len(runs) - 1, o)
            if name == "4cards" and r == 0 and o.get("peer_access"):
                arms.append(("4cards_hostring", {"DSV4_NC": "4", "DSV4_XRING": "host"}))
            texts.setdefault(name, t)
    first = arms[0][0]
    cmp = {}
    for name in texts:
        if name != first:
            cmp[name] = {k: {"same_first_chars": same_start(texts[first][k], t), "of": len(texts[first][k])}
                         for k, t in texts[name].items()}
    return runs, cmp


def table(runs):
    cols = [("text", "decode_tok_s"), ("code", "decode_tok_s"), ("chats4", "total_tok_s"), ("prompt_20k", "prefill_tok_s"),
            ("prompt_20k", "decode_tok_s"), ("prompt_138k", "prefill_tok_s"), ("prompt_138k", "decode_tok_s")]
    cols = [c for c in cols if any(c[0] in r for r in runs)]
    say("\ntok/s".ljust(26) + "".join(f"{a + ' ' + b.split('_')[0]:>21}" for a, b in cols))
    for r in runs:
        say(f"{r['arm']} round {r['round']}".ljust(25) + "".join(f"{r.get(x, {}).get(y) or '-':>21}" for x, y in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the model directory (UD-IQ2_XXS of the QEngine set)")
    ap.add_argument("--rounds", type=int, default=2, help="how often each arm runs (default 2)")
    ap.add_argument("--quick", action="store_true", help="without the 138,000-token prompt")
    ap.add_argument("--only", choices=["check", "exact", "soak", "speed"], help="one part only")
    ap.add_argument("--out", default="cards_compare_result.json")
    ap.add_argument("--work", help="directory for logs and temporary files (default: a new one under the temp directory)")
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--force", action="store_true", help="run although a card is in use or host RAM is short")
    ap.add_argument("--no-p2p", action="store_true", help="every run through pinned host memory, as on a machine without GPU P2P")
    ap.add_argument("--dry-arm", action="store_true", help=argparse.SUPPRESS)          # 3 cards twice instead of 3 and 4
    ap.add_argument("--exact-slots", type=int, default=24, help=argparse.SUPPRESS)
    ap.add_argument("--exact-chunk", type=int, default=2048, help=argparse.SUPPRESS)
    ap.add_argument("--no-p2p-arm", action="store_true", help=argparse.SUPPRESS)       # exact check also with DSV4_NOP2P=1
    ap.add_argument("--soak-steps", type=int, default=4000, help="one-token steps of the soak per way of exchange (default 4000)")
    ap.add_argument("--max-loads", type=int, help=argparse.SUPPRESS)   # stop after this many loads of the exact check
    ap.add_argument("--exact-env", action="append", default=[], help=argparse.SUPPRESS)   # K=V for every exact run
    ap.add_argument("--test-devs", help=argparse.SUPPRESS)                              # ranks sharing cards: exact check only
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    if sys.platform != "linux":
        die("Linux only")
    try:
        open(a.out, "a").close()   # (not only after the whole run)
    except OSError as ex:
        die(f"--out {a.out} cannot be written: {ex.strerror}")
    if a.no_p2p:
        NO_P2P["DSV4_NOP2P"] = "1"
        OUT["no_p2p"] = "asked for"
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))   # (a crashed engine holds most of the host RAM: no core of it)

    def ended(sig, _):
        OUT["failed"] = {"part": STEP["part"], "arm": STEP["arm"], "reason": "signal " + signal.Signals(sig).name}
        sys.exit(130)

    SIGS = [signal.SIGINT, signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:   # the terminal or SSH session went away (nohup: goes on)
        SIGS.append(signal.SIGHUP)
    for s in SIGS:
        signal.signal(s, ended)
    if any(k.startswith(SETTINGS) for k in os.environ):
        say("note: DSV4_* / QE_* settings of this shell are ignored here")
    real4 = not a.dry_arm and not a.test_devs
    try:
        return run(a, real4)
    except Exception as ex:   # (the type only: a message may hold a path)
        OUT.setdefault("failed", {"part": STEP["part"], "arm": STEP["arm"], "reason": "script error " + type(ex).__name__})
        raise
    finally:
        for s in SIGS:   # a second Ctrl-C must not cut the cleanup short
            signal.signal(s, signal.SIG_IGN)
        for p in list(LIVE):
            stop(p)
        json.dump(OUT, open(a.out, "w"), indent=1)
        say(f"result: {os.path.basename(a.out)} (numbers only)")


def run(a, real4):
    tok, OUT["machine"] = check(a, 4 if real4 else 3)
    out = OUT
    work = a.work or tempfile.mkdtemp(prefix="cards_compare_")
    os.makedirs(work, exist_ok=True)
    if shutil.disk_usage(work).free < 4e9:
        die("less than 4 GB free for temporary files (--work DIR)")
    say(f"logs: {work}")
    ok = True
    extra = {"DSV4_TEST_DEVS": a.test_devs} if a.test_devs else {}
    if a.only != "speed":
        src = source_text()
        import dsv4_chat   # (a bare question ends after one token: nothing to compare)
        chat = {n: dsv4_chat.encode([{"role": "user", "content": t}]) for n, t in (("text", TEXT), ("code", CODE))}
        for n, t in (("text", chat["text"]), ("code", chat["code"]), ("mid", cut(tok, src, 3500)), ("long", cut(tok, src[100000:], 9000))):
            open(f"{work}/{n}.ids", "w").write(" ".join(map(str, tok.encode(t, add_special_tokens=False).ids)))
    if a.only in (None, "exact"):
        counts = [3] if a.dry_arm else [3, 4]
        try:
            out["exact"] = exact(a, work, counts, extra)
        except PeerBad as ex:
            say("GPU P2P between these cards failed the engine's test: everything from here on runs through host memory")
            OUT["no_p2p"] = f"peer access refused: {ex}"
            NO_P2P["DSV4_NOP2P"] = "1"
            out["exact"] = exact(a, work, counts, extra)
        ok = out["exact"]["passed"]
        if not ok:
            say("STOP: 4 cards do not compute what 3 cards compute on this machine; no speed run. Please send the result file.")
    if ok and a.only in (None, "soak"):
        soak(a, work, [("3", 3, {})] if a.dry_arm else [("4", 4, {})], extra)
    if ok and a.only in (None, "speed") and not a.test_devs:
        arms = [("3cards", {}), ("3cards_b", {})] if a.dry_arm else \
            [("3cards", {}), ("4cards", {"DSV4_NC": "4"})]
        runs, out["replies_vs_3cards"] = speed(a, work, tok, arms)
        table(runs)
        say("\n(The replies may differ between 3 and 4 cards after some characters: other experts are in VRAM, so sums round "
            "differently. The exact check compares 3 and 4 cards with the same experts and the same order of every sum.)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
