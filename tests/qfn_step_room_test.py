#!/usr/bin/env python3
"""Flash-Next / Qwen4: a reply that has no room in the KV pool while a prompt is being prefilled waits; it is not launched, its rows would go into the next region. The engine's own step
loop (qe_step_batch), pool regions and preemption, cut out of src/models/qfn, over a pretended pool. CPU, g++. qfn_step_room_test.py [--src DIR] [--cxx g++] [--san address]"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = argparse.ArgumentParser()
a.add_argument("--src", default=os.path.join(root, "src"))
a.add_argument("--cxx", default="g++")
a.add_argument("--san", default="")
a = a.parse_args()


def text(name):
    return open(os.path.join(a.src, "models/qfn", name), encoding="utf-8").read()


def cut(name, *starts):
    """The pieces of a file that begin with these lines, each to the end of its block."""
    lines, out = text(name).split("\n"), []
    for s in starts:
        at = [i for i, x in enumerate(lines) if x.startswith(s)]
        assert len(at) == 1, f"{name}: {len(at)} lines begin with {s!r}"
        i = end = at[0]
        if "{" not in lines[i] or lines[i].count("{") != lines[i].count("}"):
            pad = re.match(" *", lines[i])[0]
            end = next(k for k in range(i + 1, len(lines)) if re.match(pad + r"\};?($| )", lines[k]))
        out += lines[i:end + 1]
    return "\n".join(out) + "\n"


def between(name, first, last):
    t = text(name)
    i = t.index(first)
    return t[i:t.index(last, i)]


pieces = {
    "structs.inc": cut("capi_state.inc", "struct Conv {", "struct Slot {"),
    "fe.inc": cut("capi_kv.inc", "    int periods_for(", "    void refresh_np(", "    void update_top(", "    int kv_len(", "    int find_gap(", "    void move_region(", "    void compact(", "    bool displace_above(", "    bool fits_now(",
                  "    bool ensure_region(", "    void make_room_around(", "    void rebind(", "    int prio_of(", "    static kve::Rank rank_of(", "    int idle_victim(")
    + cut("capi_kv_preempt.inc", "    bool prefilling(", "    int floor_of(", "    bool pause_slot(", "    bool unpause_slot(", "    bool paused_forever(", "    bool room_or_pause(", "    void resume_paused("),
    "step.inc": between("capi_step.inc", "        return l;\n    };\n", "    if (run.empty()) return;\n").split("};\n", 1)[1],
    "alone.inc": between("capi_step.inc", "int qe_spec_step(void* p, int* out) {", "    // idle conversations out of VRAM"),
    "admit.inc": cut("capi_control.inc", "int qe_can_admit(void* p, int n) {", "int qe_pause_for(", "void qe_pool_counters("),
    "info.inc": cut("capi_control.inc", "void qe_slot_info("),
}
with tempfile.TemporaryDirectory() as d:
    for f, t in pieces.items():
        open(os.path.join(d, f), "w", encoding="utf-8").write(t)
    exe = os.path.join(d, "t")
    san = ["-g", "-fsanitize=" + a.san] if a.san else []
    r = subprocess.run([a.cxx, "-std=c++20", "-O1", "-w", *san, "-I" + d, "-I" + a.src, os.path.join(root, "tests/qfn_step_room.cpp"), "-o", exe])
    sys.exit(r.returncode or subprocess.run([exe]).returncode)
