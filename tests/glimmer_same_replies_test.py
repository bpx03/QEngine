#!/usr/bin/env python3
"""Muse Glimmer 1.5: does a switch change what long conversations say? The same conversations against two runs of the server (needs cards), then their comparison:

  python3 tests/glimmer_same_replies_test.py PORT --out A.json          the server without the switch
  python3 tests/glimmer_same_replies_test.py PORT --out B.json          the server with it
  python3 tests/glimmer_same_replies_test.py --compare A.json B.json    exit code 0: every text, every number of tokens and every log probability is the same
Two conversations with source files of this repository as their history (--tokens 110000,70000): first prompts, turns in turn, turns at once, a turn taken back, replies with log
probabilities. --image: a picture in the middle of both conversations (the tower borrows pages: others move).
With a small pool (GLIMMER_POOL_GB=0.45 for these lengths) only one of them fits on the cards: then every change goes through the copies in host memory.
The chat template writes today's date into the prompt: compare runs of one day only (the test refuses others)."""
import argparse
import base64
import concurrent.futures
import datetime
import glob
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("port", nargs="?"), ap.add_argument("--out"), ap.add_argument("--tokens", default="110000,70000"), ap.add_argument("--compare", nargs=2), ap.add_argument("--image", action="store_true")
a = ap.parse_args()

if a.compare:
    x, y = (json.load(open(f)) for f in a.compare)
    if x["day"] != y["day"]:
        sys.exit(f"runs of two days ({x['day']}, {y['day']}): the prompts hold the date")
    bad = lp = 0
    for p, q in zip(x["replies"], y["replies"]):
        what = [k for k in ("name", "prompt", "tokens", "text", "logprobs") if p[k] != q[k]]
        lp += len(p["logprobs"])
        bad += bool(what)
        print(f"{'OK    ' if not what else 'FAILED'} {p['name']}: {p['tokens']} tokens{', ' + str(len(p['logprobs'])) + ' log probabilities' if p['logprobs'] else ''}{', other ' + ', '.join(what) if what else ''}; "
              f"cached {p['cached']} / {q['cached']} of {p['prompt']}; {p['s']:.2f} / {q['s']:.2f} s")
    bad += len(x["replies"]) != len(y["replies"])
    print(f"{len(x['replies'])} replies, {lp} log probabilities: {'all the same' if not bad else f'{bad} replies differ'}")
    sys.exit(bad > 0)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = "".join(f"\n// file {os.path.relpath(f, ROOT)}\n" + open(f, errors="ignore").read() for f in sorted(glob.glob(ROOT + "/src/models/*/*.c*") + glob.glob(ROOT + "/server/**/*.py", recursive=True)))
log = []


def ask(name, msgs, n=400, seed=None, lp=False):
    body = {"model": "x", "messages": msgs, "max_tokens": n, "reasoning_effort": "low", **({"temperature": 1.0, "top_p": 0.95, "seed": seed} if seed else {"temperature": 0}), **({"logprobs": True, "top_logprobs": 5} if lp else {})}
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(r, timeout=85) as f:
        d = json.load(f)
    c, u = d["choices"][0], d["usage"]
    e = {"name": name, "prompt": u["prompt_tokens"], "tokens": u["completion_tokens"], "text": [c["message"].get("reasoning_content") or c["message"].get("reasoning") or "", c["message"].get("content") or ""],
         "logprobs": [[p["logprob"]] + [q["logprob"] for q in p["top_logprobs"]] for p in ((c.get("logprobs") or {}).get("content") or [])], "cached": u["prompt_tokens_details"]["cached_tokens"], "s": time.time() - t}
    print(f"{name}: prompt {e['prompt']}, cached {e['cached']}, {e['tokens']} tokens in {e['s']:.2f} s, {len(e['logprobs'])} log probabilities", flush=True)
    return e


talks = []
for i, n in enumerate(map(int, a.tokens.split(","))):
    at = i * 1300021 % max(1, len(SRC) - int(3.2 * n))
    talks.append([{"role": "user", "content": f"<files>\n{SRC[at:at + int(3.2 * n)]}\n</files>\n\nName three functions in these files and say in a sentence each what they do."}])


def turn(i, t, text, **kw):
    e = ask(f"conversation {i + 1}, {t}", talks[i] if text is None else talks[i] + [{"role": "user", "content": text}], **kw)
    if text is not None:
        talks[i].append({"role": "user", "content": text})
    talks[i].append({"role": "assistant", "content": e["text"][1]})
    return e


def picture(i, w=700, h=900):                                # large: many tokens, a large block of pages
    row = b"\0" + b"".join(bytes(c) * w for c in ([(220, 20, 20), (20, 180, 40), (30, 60, 220)] if i else [(240, 220, 30), (30, 60, 220), (220, 20, 20)]))

    def part(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 3 * w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(row * h)) + part(b"IEND", b"")).decode()


def more(i, t):                                              # a file more, as an agent's tool gives it
    at = (i * 50021 + t * 90001) % (len(SRC) - 4000)
    return f"<file>\n{SRC[at:at + 1900]}\n</file>\n\nWhat does this part do? Two sentences."


for i in (0, 1):
    log.append(turn(i, "first prompt", None, seed=11 + i))
for t in (1, 2):
    for i in (0, 1):
        log.append(turn(i, f"turn {t} in turn", more(i, t), seed=20 * t + i))
for i in (0, 1):
    log.append(turn(i, "log probabilities", "Quote the signature of one function of the last file and explain it in four sentences.", lp=True))
if a.image:
    for i in (0, 1):
        log.append(turn(i, "a picture", [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture(i)}}, {"type": "text", "text": "Name the colours of the squares from left to right, then say what the last file is for."}]))
        log.append(turn(i, "after the picture", more(i, 5), seed=50 + i))
with concurrent.futures.ThreadPoolExecutor(2) as ex:
    log += list(ex.map(lambda i: turn(i, "both at once", more(i, 7), seed=70 + i), (0, 1)))
for i in (0, 1):
    talks[i] = talks[i][:4]                                  # back to the end of turn 1: another question in place of the second one
    log.append(turn(i, "a turn taken back", more(i, 9), seed=90 + i))
    log.append(turn(i, "after it, log probabilities", "Explain in four sentences what the last file is for.", lp=True))
json.dump({"day": str(datetime.date.today()), "replies": log}, open(a.out, "w"), indent=1)
print(f"{len(log)} replies written")
