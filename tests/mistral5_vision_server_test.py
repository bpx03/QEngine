#!/usr/bin/env python3
"""[m5-vision] Image requests to a running Mistral 5 server started with --vision 1 (greedy): generated test images with a known content,
one image with a question about it, two images in one request, an image in an earlier turn (the second request reuses the prefix),
free VRAM of every card before the first image and after the last one. Start the server under the GPU lock, then:

  python3 tests/mistral5_vision_server_test.py [PORT]"""
import base64
import http.client
import io
import json
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18931
good = n = 0


def say(name, ok, note):
    global good, n
    n += 1
    good += bool(ok)
    print(("ok     " if ok else "FAILED ") + name + ": " + str(note)[:500].replace("\n", "\\n"), flush=True)


def post(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    d = r.read().decode()
    if r.status != 200:
        return {"status": r.status, "body": d[:400]}, time.time() - t0
    return json.loads(d), time.time() - t0


def font(size):
    for f in ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def text_image(word, w=640, h=320):
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((30, h // 2 - 60), word, fill="black", font=font(96))
    return im


def shape_image(w=448, h=448):
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).ellipse((84, 84, 364, 364), fill=(220, 20, 20))
    return im


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in o.split()]


def ask(content, history=(), max_tokens=200):
    msgs = list(history) + [{"role": "user", "content": content}]
    r, dt = post({"model": "m", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"})
    if "choices" not in r:
        return None, r, dt, msgs
    return r["choices"][0]["message"].get("content") or "", r, dt, msgs


v0 = vram()
print(f"free VRAM per card before the first image (MiB): {v0}", flush=True)
# 1. one image: what is written there
a, r, dt, _ = ask([{"type": "image_url", "image_url": {"url": png(text_image("ZEBRA 47"))}},
                   {"type": "text", "text": "What word and number are written in this image? Answer with just them."}])
say("one image, its text", a is not None and "ZEBRA" in a.upper() and "47" in a, f"{dt:.2f} s, {r.get('usage') if a is not None else r}: {a!r}")
time.sleep(2)
vf = vram()
print(f"free VRAM per card after the first image (MiB): {vf}; the encoder's first use costs {[x - y for x, y in zip(v0, vf)]} MiB once (kernels, cuBLAS)", flush=True)
# 2. two images in one request
a, r, dt, _ = ask([{"type": "text", "text": "Image 1:"}, {"type": "image_url", "image_url": {"url": png(shape_image())}},
                   {"type": "text", "text": "Image 2:"}, {"type": "image_url", "image_url": {"url": png(text_image("TIGER 85"))}},
                   {"type": "text", "text": "What shape and colour is in image 1, and what is written in image 2? Answer in one short sentence."}])
ok = a is not None and "red" in a.lower() and ("circle" in a.lower() or "circular" in a.lower() or "dot" in a.lower()) and "TIGER" in a.upper() and "85" in a
say("two images in one request", ok, f"{dt:.2f} s: {a!r}")
# 3. an image in an earlier turn; the second request reuses the prefix
q1 = [{"type": "image_url", "image_url": {"url": png(text_image("MANGO 31"))}}, {"type": "text", "text": "What is written in this image?"}]
a1, r1, dt1, msgs = ask(q1)
say("turn 1 with an image", a1 is not None and "MANGO" in a1.upper() and "31" in a1, f"{dt1:.2f} s: {a1!r}")
hist = msgs + [{"role": "assistant", "content": a1 or ""}]
a2, r2, dt2, _ = ask("Now write the number from the image times two. Answer with just the number.", history=hist)
cached = (r2.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if a2 is not None else 0
prompt = (r2.get("usage") or {}).get("prompt_tokens", 0) if a2 is not None else 0
say("turn 2, image in the history", a2 is not None and "62" in a2, f"{dt2:.2f} s: {a2!r}")
say("turn 2 reuses the prefix with the image", cached > 0 and cached >= prompt - 64, f"{cached} of {prompt} prompt tokens cached")
time.sleep(2)
v1 = vram()
print(f"free VRAM per card after the last image (MiB): {v1}", flush=True)
say("free VRAM after each later image as after the first", all(abs(x - y) <= 8 for x, y in zip(vf, v1)), f"after the first {vf}, after the last {v1}, MiB")
# the first image leaves the cuBLAS handle (8 MiB) and the kernels loaded on their first use (68 MiB) on the encoder's card for good; a few MiB elsewhere
drop = [x - y for x, y in zip(v0, v1)]
enc = drop.index(max(drop))  # the encoder's card
say("free VRAM after the images as before any, but the encoder's one-time kernels (at most 80 MiB on its card, 16 elsewhere)",
    all(0 <= d <= (80 if i == enc else 16) for i, d in enumerate(drop)), f"before {v0}, after {v1}, MiB")
print(f"vision server: {good} of {n}", flush=True)
sys.exit(0 if good == n else 1)
