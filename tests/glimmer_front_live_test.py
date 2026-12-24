#!/usr/bin/env python3
"""Muse Glimmer 1.5 on three cards with GLIMMER_FRONT=1: another program takes the memory in which card 1 keeps copies of old keys (needs a running server).

  python3 tests/glimmer_front_live_test.py PORT [--tokens 60000] [--conversations 3] [--card 1]
Conversations with long histories, each with a number of its own near the beginning, then turns: with the copies, while the other program takes all that is free on
the card and more, while it holds it, and after it has given it back. Every answer must be right. Exit code 0: every case is right.
--idle SECONDS (server with GLIMMER_FRONT=1,idle=N, N looks of about a second): in place of that, after so long without a request all copies are gone, and a program that asks for
nearly all free memory of the card in one piece gets it."""
import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("port"), ap.add_argument("--tokens", type=int, default=60000), ap.add_argument("--conversations", type=int, default=3), ap.add_argument("--card", type=int, default=1), ap.add_argument("--idle", type=float)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
BAD = []


def show(name, ok, info=""):
    print(f"{'OK    ' if ok else 'FAILED'} {name}: {info}", flush=True)
    if not ok:
        BAD.append(name)


def free_mb():
    return [int(x) for x in subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).split()]


def ask(msgs):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps({"model": "x", "messages": msgs, "max_tokens": 200, "temperature": 0, "reasoning_effort": "low"}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=80) as f:
        d = json.load(f)
    return d["choices"][0]["message"]["content"] or "", d["usage"]


rng = random.Random(7)
words = "server cache kernel page window ring layer token draft graph batch slot value table queue block".split()
talks = []
for i in range(a.conversations):
    talks.append((str(48213 + 1117 * i), [{"role": "user", "content": f"The maintenance code of agent {i} is {48213 + 1117 * i}. " + " ".join(rng.choice(words) for _ in range(a.tokens)) + f" What is the maintenance code of agent {i}? Reply with the number only."}]))


def turn(name):
    t = time.time()
    with concurrent.futures.ThreadPoolExecutor(len(talks)) as ex:
        out = list(ex.map(lambda k: ask(k[1]), talks))
    right = sum(code in x for (code, _), (x, _) in zip(talks, out))
    show(name, right == len(talks), f"{right} of {len(talks)} right in {time.time() - t:.1f} s, {[u['prompt_tokens_details']['cached_tokens'] for _, u in out]} of {[u['prompt_tokens'] for _, u in out]} tokens cached; MB free {free_mb()}")
    for (code, m), (x, _) in zip(talks, out):
        m += [{"role": "assistant", "content": x}, {"role": "user", "content": " ".join(rng.choice(words) for _ in range(400)) + " Again: what is the maintenance code? Reply with the number only."}]


print(f"MB free by card before the first prompt: {free_mb()}", flush=True)
start = free_mb()[a.card]
turn("prompts are read")
turn("a turn with the copies")
before = free_mb()[a.card]
if a.idle:
    time.sleep(a.idle)
    now = free_mb()[a.card]
    show("the copies go when nobody uses them", before < start - 60 and now > start - 40, f"MB free: {start} before the first prompt, {before} with copies, {now} after {a.idle:.0f} s without a request")
    code = ("import ctypes, sys; sys.argv = ['x', '0', '--hold', '0']; c = ctypes.CDLL('libcuda.so.1'); x, d, p = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_uint64(); c.cuInit(0); c.cuDeviceGet(ctypes.byref(d), 0); "
            "c.cuCtxCreate_v2(ctypes.byref(x), 0, d); f, t = ctypes.c_size_t(), ctypes.c_size_t(); c.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)); n = f.value - (100 << 20); print(c.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(n)), n >> 20)")
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(a.card)}).stdout.split()
    show("another program gets its memory in one piece", got and got[0] == "0" and int(got[1]) > before - 300, f"{got[1] if got else '?'} MB, error {got[0] if got else '?'}")
    turn("a turn after that")
    print(f"{len(BAD)} cases failed" if BAD else "all cases passed")
    sys.exit(bool(BAD))
want = before / 1024 - 0.25                                   # with its CUDA context (about 250 MB) and the 160 MB it leaves free: more than there is, so copies have to go
hog = subprocess.Popen([sys.executable, os.path.join(HERE, "glimmer_vram_test.py"), "0", "--gb", f"{want:.2f}", "--hold", "20"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(a.card)})
hog.stdout.readline()
turn("a turn while the other program takes the memory")
got = hog.stdout.readline().split()
show("the other program gets its memory", float(got[1]) >= want * 1024 - 1, f"{got[1]} of {want * 1024:.0f} MB after {got[3]} s, {before} MB were free")
turn("a turn while it holds it")
hog.stdin.close(), hog.wait()
turn("a turn after it has given it back")
print(f"{len(BAD)} cases failed" if BAD else "all cases passed")
sys.exit(bool(BAD))
