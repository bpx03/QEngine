#!/usr/bin/env python3
"""./start.sh --report (tools/setup/report.py) on made-up computers: what it says, and that nothing private is in it. No card is touched. python3 tests/test_setup_report.py"""
import os
import re
import stat
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools.setup import add_result, report, share  # noqa: E402

n = bad = 0


def check(what, ok, more=""):
    global n, bad
    n += 1
    if not ok:
        bad += 1
        print("FAIL ", what, str(more)[:900])


T = tempfile.TemporaryDirectory()
SMI = T.name + "/nvidia-smi"
OLD = os.environ["PATH"]
UUID, SERIAL = "GPU-12345678-aaaa-bbbb-cccc-123456789abc", "1324520012345"


def computer(rows, bar=24576, p2p="OK", header="| NVIDIA-SMI 615.71.09   CUDA Version: 13.4 |", code=0):
    """a stand-in nvidia-smi: rows (name, MiB, MiB in use, gen, width, width now, watts, screen)"""
    k = range(len(rows))
    query = "\n".join(f"{i}, {r[0]}, 00000000:{0x41 + i:02X}:00.0, {r[1]}, {r[2]}, 615.71.09, 8.6, {r[3]}, {r[4]}, {r[5]}, {r[6]}.00, {r[7]}" for i, r in enumerate(rows))
    table = lambda w: "\t" + "\t".join(f"GPU{i}" for i in k) + "\n" + "\n".join(f"GPU{i}\t" + "\t".join("X" if i == j else w for j in k) for i in k)
    memory = "\n".join(f"GPU {UUID}\n    Serial Number : {SERIAL}\n    BAR1 Memory Usage\n        Total                             : {bar} MiB" for _ in rows)
    with open(SMI, "w") as f:
        f.write(f"#!/bin/sh\n[ {code} = 0 ] || exit {code}\ncase \"$*\" in\n*=display_attached*) printf 'No\\nYes\\nNo\\n';;\n*--query-gpu*) cat <<'E'\n{query}\nE\n;;\n*-p2p*) cat <<'E'\n{table(p2p)}\nE\n;;\n*topo*) cat <<'E'\n{table('PHB')}\nE\n;;\n"
                f"*MEMORY*) cat <<'E'\n{memory}\nE\n;;\n*) echo '{header}';;\nesac\n")
    os.chmod(SMI, 0o755)
    os.environ["PATH"] = T.name + ":" + OLD


THREE = [("NVIDIA GeForce RTX 3090", 24576, 300, 4, 16, 16, 370, "Disabled"), ("NVIDIA GeForce RTX 3090", 24576, 2200, 4, 16, 16, 370, "Enabled"), ("NVIDIA GeForce RTX 3090", 24576, 300, 4, 16, 4, 350, "Disabled")]
computer(THREE)
speed = {"h0": 26.8, "0h": 26.1, "h1": 26.8, "1h": 26.1, "skip2": 1, "01": 26.2, "10": 26.2, "p01": True, "02": 6.1, "20": 6.0}
real = report.measure
report.measure = lambda: (speed, "")
t = report.text()
rows = [x for x in t.split("\n") if x.startswith("| ")]
check("a row for every card, in order", [x[:4] for x in rows if re.match(r"\| \d: ", x)] == ["| 0:", "| 1:", "| 2:"], t)
check("memory, slot, screen", "| 24 GB | 21.9 GB | PCIe 4.0 x16 | on | - | 370 W | yes | 26.8 / 26.1 GB/s |" in t or re.search(r"1: GeForce RTX 3090 \(8\.6\) \| 24 GB \| 21\.9 GB \| PCIe 4\.0 x16 \| on \| [^|]+ \| 370 W \| yes \| 26\.8 / 26\.1 GB/s", t), t)
check("a card in a narrow slot is named", "x4 (the card can x16)" in t, t)
check("a card without free memory is not measured, and says so", "too little free memory" in t, t)
check("between cards: P2P, the way, both directions; through RAM where it was", "| 0 and 1 | PHB: through the processor | yes | 26.2 / 26.2 GB/s |" in t and "6.1 / 6.0 GB/s, through RAM" in t, t)
check("driver and CUDA", "615.71.09, CUDA 13.4" in t, t)
check("every table row has the columns of its head", all(x.count("|") == y.count("|") for a, y in enumerate(t.split("\n")) if y.startswith("|---") for x in [t.split("\n")[a - 1]]))
import getpass  # noqa: E402
import socket  # noqa: E402
secret = [UUID, SERIAL, getpass.getuser(), socket.gethostname().split(".")[0], os.path.expanduser("~"), ROOT, T.name]
private = lambda t: [s for s in secret if s and len(s) > 2 and re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", t)]
check("nothing private: no UUID, serial number, user, computer, folder", not private(t), private(t))
# ./start.sh --share takes the same facts
start = {"state": "ready", "version": "2.7.3", "build": "0123abc, tree 1", "system": "Linux", "model": {"key": "glimmer", "folder": getpass.getuser() + "-model", "served_name": socket.gethostname()}, "settings": {"steer": {"value": getpass.getuser() + ".gguf", "by": "user"}, "host": {"value": "10.1.2.3", "by": "user"}},
         "took": {"context": 262144, "pool_tokens": 3000000, "max_seqs": 32, "kv_place": "cards", "ram_gb": 11.5, "cards": [{"card": i, "name": UUID, "used_gb": 20.1, "free_gb": 4.0, "total_gb": 25.8} for i in (0, 1)]}, "warnings": [T.name], "engine_lines": [ROOT]}
r = share.collect(start, {})
t = share.markdown(r) + share.link(r)
check("--share: nothing private either", not private(t) and "10.1.2.3" not in t, private(t))
check("--share: the cards of the start with their slots, memory and P2P", "2 x RTX 3090, 24 GB" in t and "PCIe 4.0 x16; P2P: yes" in t and "| Card 1, GB |" in t, t)
check("--share: tools/setup/add_result.py takes it", add_result.read(share.markdown(r).encode()) == r)

computer([(*r[:7], "Disabled") for r in THREE])
check("the monitor sleeps: the card that it is plugged into draws the screen", [c["display_active"] for c in report.cards()] == ["Disabled", "Enabled", "Disabled"], report.cards())

computer(THREE[:2], bar=256, p2p="NS")
s = dict(report.short())
check("the wizard's lines: no P2P, Resizable BAR off", s["P2P"].startswith("no") and "Resizable BAR is off" in s["Slots"], s)
report.measure = lambda: ({}, "the driver gave no answer")
t = report.text()
check("a measurement that fails: the reason, the rest of the report stays", "Speeds: the driver gave no answer." in t and "| 0 and 1 |" in t, t)
check("fast: nothing is measured", "Speeds: not measured." in report.text(fast=True))
computer(THREE[:1])
check("one card: no table between cards", "Between cards" not in report.text(fast=True) and "P2P" not in dict(report.short()))
for what, make in (("nvidia-smi fails", lambda: computer(THREE, code=9)), ("no card", lambda: computer([]))):
    make()
    t = report.text()
    check(f"{what}: said, no crash", "No NVIDIA card found." in t and "| System |" in t and report.short() == [], t)
computer([("NVIDIA GeForce RTX 3090", 24576, 300, 4, 16, 16, "[N/A]", "[N/A]")])
try:
    t = report.text(fast=True)
    check("[N/A] in a field: no crash", "RTX 3090" in t, t)
    computer([("NVIDIA GeForce RTX 3090", 24576, 300, "[N/A]", 16, "[N/A]", 370, "[N/A]")] * 2)
    r = share.collect(start, {})
    check("[N/A] in a field: --share leaves it out", add_result.read(share.markdown(r).encode())["cards"][0]["pcie"] == "", r)
except Exception as ex:
    check("[N/A] in a field: no crash", False, repr(ex))

computer([("NVIDIA GB10", "[N/A]", "[N/A]", 5, 16, 16, "[N/A]", "Disabled"), THREE[0]])
for what, f in (("the wizard's lines", lambda: str(report.short())), ("the report", lambda: report.text(fast=True))):
    try:
        t = f()
        check(f"a card whose memory nvidia-smi does not say: {what}", "PCIe 5.0 x16" in t and (what != "the report" or "| ? | ? |" in t and "| 24 GB | 23.7 GB |" in t), t)
    except Exception as ex:
        check(f"a card whose memory nvidia-smi does not say: {what}", False, repr(ex))
try:
    share.collect(start, {})
    check("... and --share", False)
except share.No as ex:
    check("... and --share: a sentence", "does not say how much memory card 0" in str(ex), ex)
except Exception as ex:
    check("... and --share: a sentence", False, repr(ex))
computer(THREE, bar="N/A")
check("a driver that does not say the size of the BAR: it is not called off", "Resizable BAR" not in dict(report.short())["Slots"] and "| ? | " in report.text(fast=True), report.short())
computer(THREE, bar=256)
check("one that says it: off", "Resizable BAR is off" in dict(report.short())["Slots"], report.short())

# measure() itself: an error or nonsense of the other process is a reason, not a crash
report.measure = real
exe, sys.executable = sys.executable, T.name + "/python"
for body, want in (("echo '{\"h0\": 1.5}'", ({"h0": 1.5}, "")), ("echo oops >&2; exit 3", ({}, "oops")), ("echo not json", ({}, None))):
    with open(sys.executable, "w") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    os.chmod(sys.executable, os.stat(sys.executable).st_mode | stat.S_IXUSR)
    got = report.measure()
    check(f"measure(): {body}", got[0] == want[0] and (want[1] is None and got[1] or got[1] == want[1]), got)
sys.executable = exe
T.cleanup()
print(f"test_setup_report: {n - bad} of {n} checks passed")
sys.exit(bool(bad))
