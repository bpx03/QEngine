#!/usr/bin/env python3
"""Muse Glimmer 1.5: another program takes memory of the card while the server runs, and gives it back (needs a card and a running server).

  python3 tests/glimmer_vram_test.py PORT [--gb 2.0]        on the card(s) of CUDA_VISIBLE_DEVICES, the first one is taken
The other program asks for 128 MB at a time and tries again when it gets none, as a desktop does. Beside it a reply is written and an idle
conversation waits; afterwards both must be whole, and the pool must have its size again. Exit code 0: every case is right."""
import argparse
import ctypes
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("port"), ap.add_argument("--gb", type=float, default=2.0), ap.add_argument("--hold", type=float)
a = ap.parse_args()


def cuda():
    c = ctypes.CDLL("libcuda.so.1")
    ctx, dev = ctypes.c_void_p(), ctypes.c_int()
    assert c.cuInit(0) == 0 and c.cuDeviceGet(ctypes.byref(dev), 0) == 0 and c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
    return c


def free_mb(c):
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    c.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t))
    return f.value / 2**20


if a.hold is not None:   # the other program: takes --gb, says so, keeps it until its input ends
    c, have, t0 = cuda(), 0, time.time()
    print(f"free {free_mb(c):.0f}", flush=True)
    while have < a.gb * 1024 and time.time() - t0 < a.hold:
        p = ctypes.c_uint64()
        if free_mb(c) > 160 and c.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(128 << 20)) == 0:
            have += 128
        else:
            time.sleep(.05)
    print(f"has {have} after {time.time() - t0:.1f}", flush=True)
    sys.stdin.read()
    sys.exit(0)

BAD = []


def show(name, ok, info=""):
    print(f"{'OK    ' if ok else 'FAILED'} {name}: {info}", flush=True)
    if not ok:
        BAD.append(name)


def ask(msgs, n=300, **kw):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps({"model": "x", "messages": msgs, "max_tokens": n, "temperature": 0, **kw}).encode(),
                               {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=80) as f:
        d = json.load(f)
    return d["choices"][0]["message"]["content"] or "", d["usage"], d["choices"][0]["finish_reason"]



rng = random.Random(4)
words = "server cache kernel page window ring layer token draft graph batch slot".split()
secret = [{"role": "user", "content": "The secret number is 7421. " + " ".join(rng.choice(words) for _ in range(9000)) + " Reply with OK only."}]
x, use, _ = ask(secret, reasoning_effort="low")
secret += [{"role": "assistant", "content": x}, {"role": "user", "content": "What is the secret number? Only the number."}]
STORY = [{"role": "user", "content": "Write a long story about a mountain village in winter, at least 1,500 words."}]
alone = ask(STORY, 1500)[0]
out = {}
hog = subprocess.Popen([sys.executable, __file__, a.port, "--gb", str(a.gb), "--hold", "25"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
before = float(hog.stdout.readline().split()[1])
th = threading.Thread(target=lambda: out.update(story=ask(STORY, 1500)))
th.start()
got = hog.stdout.readline().split()
show("the other program gets its memory", float(got[1]) >= a.gb * 1024 - 1, f"{got[1]} MB after {got[3]} s, {before:.0f} MB were free")
th.join()
show("the reply beside it has the text it has alone", out.get("story", ("",))[0] == alone, f"{len(alone)} characters, {out.get('story', (0, 0, 'none'))[2]}")
x, use, _ = ask(secret, reasoning_effort="low")
show("an idle conversation goes on", "7421" in x and use["prompt_tokens_details"]["cached_tokens"] > 9000, f"{x!r}, {use['prompt_tokens_details']['cached_tokens']} of {use['prompt_tokens']} tokens from the cache")
hog.stdin.close(), hog.wait()
c, t0 = cuda(), time.time()
while free_mb(c) > before + 400 and time.time() - t0 < 20:
    time.sleep(.5)
show("the pool has the memory again", free_mb(c) <= before + 400, f"{free_mb(c):.0f} MB free after {time.time() - t0:.0f} s")
x, use, _ = ask(secret + [{"role": "assistant", "content": x}, {"role": "user", "content": "And plus 1? Only the number."}], reasoning_effort="low")
show("and the conversation goes on", "7422" in x, repr(x))
print(f"{len(BAD)} cases failed" if BAD else "all cases passed")
sys.exit(bool(BAD))
